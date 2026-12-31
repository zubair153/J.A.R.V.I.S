"""Central RGB state manager for Jarvis peripheral lighting.

Synchronizes LED colors/effects across selected devices with the Jarvis AI
core color. Runs in a background thread at ~30 FPS and never blocks the
GUI, audio, or PTT threads. Colors are written directly per LED through
the OpenRGB binary SDK, with a read-back verification after each write.

Priority for the effect itself: ERROR > SPEAKING > THINKING > LISTENING >
IDLE. State transitions follow the source (PTT/TTS/desktop); the ERROR
state always renders a solid red error color.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
try:
    from ..mic_level import read_mic_level as _read_mic_level
except Exception:  # pragma: no cover
    def _read_mic_level(*_a, **_k):
        return None

from .openrgb_controller import (
    OpenRGBClient,
    RGBColor,
    RGBDevice,
    RGBZone,
)
from .wled_driver import WLEDConfig, WLEDDriver
from .wled_effects import WLEDEffectRenderer

logger = logging.getLogger(__name__)


class JarvisRGBState(Enum):
    """RGB effect states, mapped from Jarvis activity states."""

    IDLE = "idle"              # slow breathing
    LISTENING = "listening"    # PTT hold - fast energy pulse
    THINKING = "thinking"      # slow flowing wave
    SPEAKING = "speaking"      # TTS audio-level driven
    ERROR = "error"            # highest priority - solid red


_STATE_PRIORITY = {
    JarvisRGBState.IDLE: 0,
    JarvisRGBState.LISTENING: 1,
    JarvisRGBState.THINKING: 2,
    JarvisRGBState.SPEAKING: 3,
    JarvisRGBState.ERROR: 4,
}


@dataclass
class RGBConfig:
    """RGB configuration."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 6742
    devices: list[str] = field(default_factory=list)  # name fragments
    base_color_hex: str = "#ef4444"  # Jarvis Core Crimson default
    global_brightness: int = 80  # 0-100
    animation_speed: float = 1.0  # 0.5 = slow, 2.0 = fast
    audio_reaction: bool = True
    test_mode: bool = False
    status_path: str = ""  # empty => user data dir rgb_status.json
    # Optional WLED DDP output.  Invalid geometry is reported through
    # wled_config_error and disables only WLED; OpenRGB keeps running.
    wled: Optional[WLEDConfig] = None
    wled_config_error: str = ""


@dataclass
class RGBEffectConfig:
    """Configuration for a specific effect (compatibility helper)."""

    name: str = "Direct"
    duration: int = 0
    speed: int = 100
    intensity: int = 100
    palette: list[RGBColor] = field(default_factory=list)


class RGBStateManager:
    """Manages RGB state and applies effects to selected devices.

    Only selected devices are controlled; other devices are untouched. A
    failure on one device is logged and isolated; the loop continues with
    the remaining devices.
    """

    def __init__(self, config: Optional[RGBConfig] = None):
        self.config = config or RGBConfig()
        self._client = OpenRGBClient(
            host=self.config.host,
            port=self.config.port,
            timeout=5.0,
        )
        self._state = JarvisRGBState.IDLE
        self._state_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._connected = False
        self._selected_devices: list[RGBDevice] = []
        self._base_color = RGBColor.from_hex(self.config.base_color_hex)
        self._update_interval = 1.0 / 60.0   # WLED may target 60 FPS
        self._openrgb_interval = 1.0 / 30.0  # OpenRGB keeps its 30 FPS cadence
        self._last_update = 0.0
        self._phase = 0.0
        self._audio_level = 0.0
        self._audio_level_smooth = 0.0
        self._last_error: Optional[str] = None
        self._last_colors: dict[int, list[RGBColor]] = {}
        self._last_verify = 0.0
        self._last_status_write = 0.0
        self._test_state: Optional[JarvisRGBState] = None
        self._test_until = 0.0
        self._running = False
        self._device_log_times: dict[int, float] = {}
        self._audio_log_time = 0.0
        self._state_entered_at = time.monotonic()
        self._frame_counter = 0
        self._write_count = 0
        self._wled_renderer = WLEDEffectRenderer()
        self._wled_config = config.wled
        self._wled_error = config.wled_config_error
        # WLED has its own master switch.  It can run with OpenRGB disabled
        # (WLED-only setup) while still sharing the same state/phase/audio
        # timebase; OpenRGB simply stays disconnected.
        self._wled_master_enabled = bool(
            config.wled is not None
            and config.wled.enabled
            and not self._wled_error
        )
        self._wled_power = bool(
            config.wled.power_enabled if config.wled is not None else False
        )
        self._wled: Optional[WLEDDriver] = None
        self._wled_lock = threading.RLock()
        self._mic_level: Optional[float] = None
        self._last_openrgb_update = 0.0
        self._last_tick = 0.0
        self._wled_resync_displayed = False
        self._last_device_refresh = time.monotonic()
        self._last_device_error_log = 0.0
        self._last_write_ok = False
        self._last_write_at = 0.0
        # Keep the driver alive even when the strip output is off so an
        # explicit power toggle can push black and a later power-on can
        # resync without rebuilding the transport.  The driver's enabled flag
        # still enforces the master checkbox.
        if config.wled is not None and not self._wled_error:
            try:
                self._wled = WLEDDriver(config.wled)
            except ValueError as exc:
                self._wled_error = str(exc)
                self._wled_master_enabled = False
                logger.warning("WLED disabled: %s", exc)
        if self._wled is not None:
            try:
                self._wled.start()
                if self._wled_master_enabled and not self._wled_power:
                    # Startup with the strip switch off: darken the WLED
                    # strip only.  OpenRGB is untouched.
                    self._wled.force_black()
            except Exception as exc:
                self._wled_error = str(exc)
                self._wled_master_enabled = False
                logger.warning("WLED start failed: %s", exc)

    # ------------------------------------------------------------------
    # Public state/color API
    # ------------------------------------------------------------------
    @property
    def state(self) -> JarvisRGBState:
        with self._state_lock:
            return self._state

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def selected_device_names(self) -> list[str]:
        return [d.name for d in self._selected_devices]

    def set_base_color(self, hex_color: str) -> None:
        """Update the Jarvis core base color and force an apply."""
        color = RGBColor.from_hex(hex_color)
        with self._state_lock:
            self._base_color = color
            self._last_update = 0.0
            self._last_verify = 0.0
        if self._wled is not None and self._wled.power_enabled:
            # A base-color change is a visual transition, not a hard frame
            # jump.  The renderer starts a cross-fade on the next WLED tick.
            self._wled_renderer.request_transition(time.monotonic(), 0.5)
        logger.debug("RGB base color set to %s", color.to_hex())

    def _wled_config_payload(self, **overrides) -> WLEDConfig:
        """Build a WLEDConfig from the current live settings plus overrides."""
        if self._wled_config is None:
            raise ValueError("WLED is not configured")
        data = {
            "enabled": self._wled_master_enabled,
            "host": self._wled_config.host,
            "port": self._wled_config.port,
            "led_count": self._wled_config.led_count,
            "segments": [
                segment.as_dict() for segment in self._wled_config.segments
            ],
            "fps": self._wled_config.fps,
            "timeout_ms": self._wled_config.timeout_ms,
            "connect_on_start": self._wled_config.connect_on_start,
            "auto_reconnect": self._wled_config.auto_reconnect,
            "power_enabled": self._wled_power,
        }
        data.update(overrides)
        return WLEDConfig.from_mapping(data)

    def _apply_wled_config(self, config: WLEDConfig) -> dict:
        """Apply a validated WLEDConfig to the live driver and renderer."""
        old = self._wled_config
        old_master = self._wled_master_enabled
        old_power = self._wled_power
        geometry_changed = (
            old is None
            or old.host != config.host
            or old.port != config.port
            or old.led_count != config.led_count
            or old.segments != config.segments
            or old.timeout_ms != config.timeout_ms
            or old.connect_on_start != config.connect_on_start
            or old.auto_reconnect != config.auto_reconnect
        )
        try:
            if self._wled is None:
                self._wled = WLEDDriver(config)
            else:
                self._wled.apply_config(config)
            self._wled_config = config
            self._wled_master_enabled = bool(config.enabled)
            self._wled_power = bool(config.power_enabled)

            if config.enabled and config.power_enabled:
                if old is None or not old_master or not old_power or geometry_changed:
                    # A master/power enable or a geometry change should not
                    # pop from black; cross-fade the WLED-only profile.
                    self._wled_renderer.fade_from_black(
                        self._current_state(), config.led_count,
                        time.monotonic(), 0.5,
                    )
                self._wled.start()
            elif config.enabled and not config.power_enabled:
                # Strip switch off: darken the WLED strip only.  OpenRGB and
                # the Jarvis state are untouched.
                self._wled.force_black()
                self._wled_renderer.fade_from_black(
                    self._current_state(), config.led_count,
                    time.monotonic(), 0.35,
                )
            # Master disabled: stop sending entirely. No black frame is sent
            # because the checkbox explicitly disables WLED output.
            self._write_status()
            return {"ok": True, "status": self.get_status()}
        except Exception as exc:
            self._wled_error = str(exc)
            logger.warning("WLED apply failed: %s", exc)
            self._write_status()
            return {
                "ok": False,
                "error": str(exc),
                "status": self.get_status(),
            }

    def set_wled_enabled(self, enabled: bool) -> dict:
        """Enable/disable the master WLED output without touching OpenRGB."""
        if self._wled_config is None:
            return {"ok": False, "error": "WLED is not configured"}
        try:
            config = self._wled_config_payload(enabled=bool(enabled))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return self._apply_wled_config(config)

    def set_wled_power(self, power_on: bool) -> dict:
        """Turn the WLED strip output on/off without affecting Jarvis/OpenRGB."""
        if self._wled_config is None:
            return {"ok": False, "error": "WLED is not configured"}
        try:
            config = self._wled_config_payload(power_enabled=bool(power_on))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return self._apply_wled_config(config)

    def test_wled(self) -> dict:
        """Send the WLED diagnostic pattern and return the resulting status."""
        if self._wled is None:
            return {"ok": False, "error": "WLED is not configured"}
        if not self._wled_master_enabled:
            return {"ok": False, "error": "WLED is disabled by the master checkbox"}
        if not self._wled_power:
            return {"ok": False, "error": "WLED strip output is off"}
        try:
            sent = self._wled.test_frame()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        self._write_status()
        return {"ok": bool(sent), "status": self.get_status()}

    def reconnect_wled(self) -> dict:
        """Force a WLED socket resync without touching OpenRGB."""
        if self._wled is None:
            return {"ok": False, "error": "WLED is not configured"}
        if not self._wled_master_enabled:
            return {"ok": False, "error": "WLED is disabled by the master checkbox"}
        try:
            self._wled.reconnect()
            self._write_status()
            return {"ok": True, "status": self.get_status()}
        except Exception as exc:
            self._wled_error = str(exc)
            self._write_status()
            return {"ok": False, "error": str(exc), "status": self.get_status()}

    def apply_wled_config(self, values: dict) -> dict:
        """Apply a settings mapping to the live WLED driver (no daemon restart)."""
        if not isinstance(values, dict):
            return {"ok": False, "error": "WLED settings must be a mapping"}
        data = dict(values)
        data.setdefault("enabled", self._wled_master_enabled)
        data.setdefault("power_enabled", self._wled_power)
        try:
            config = WLEDConfig.from_mapping(data)
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc),
                "status": self.get_status(),
            }
        return self._apply_wled_config(config)

    def build_wled_frame(
        self,
        led_count: int | None = None,
        state: Optional[JarvisRGBState] = None,
        *,
        force: bool = False,
    ) -> list:
        """Build a frame with the WLED-only effect profile.

        This is the WLED counterpart of the shared OpenRGB engine.  OpenRGB
        continues to use :meth:`_colors_for_count`; WLED never uses that
        shared profile, so the two transports can have distinct visuals while
        sharing state, phase, audio and brightness.
        """
        if self._wled is None:
            raise RuntimeError("WLED is not configured")
        count = int(
            led_count if led_count is not None else self._wled.config.led_count
        )
        if state is None:
            state = self._current_state()
        mic = self._mic_level
        if state == JarvisRGBState.LISTENING:
            try:
                mic = _read_mic_level(max_age_s=0.75)
                self._mic_level = mic
            except Exception:
                mic = None
        return self._wled_renderer.render(
            state,
            self._phase,
            self._audio_level_smooth,
            mic,
            self._base_color,
            self.config.global_brightness,
            count,
            time.monotonic(),
            dt=1.0 / 60.0,
            force=force,
        )

    def set_state(self, state: JarvisRGBState) -> None:
        """Update the RGB state (thread-safe)."""
        with self._state_lock:
            if state == self._state:
                return
            previous = self._state
            self._state = state
            self._last_update = 0.0
            self._last_verify = 0.0
            self._state_entered_at = time.monotonic()
            logger.debug("RGB state: %s", state.value)
            # State changes are cross-faded by the WLED renderer.  Do not
            # force an immediate frame here: that would skip the transition.
        print(f"[RGB-STATE] {previous.value.upper()} -> {state.value.upper()}", flush=True)

    def update_audio_level(self, level: float) -> None:
        """Update the smoothed TTS RMS level (0.0-1.0)."""
        self._audio_level = max(0.0, min(1.0, float(level)))

    def set_devices(self, device_names: list[str]) -> list[RGBDevice]:
        """Select devices by case-insensitive name/vendor fragment.

        Matching is intentionally conservative: a configured fragment must
        occur in a device name or vendor.  Unmatched devices are never
        selected, so a broad fragment cannot accidentally control unrelated
        hardware.  Returns the selected devices (also stored on the manager).
        """
        if not self.config.enabled:
            return []
        selected: list[RGBDevice] = []
        seen: set[int] = set()
        available = self._client.get_devices()
        for fragment in device_names:
            needle = " ".join(fragment.lower().split())
            if not needle:
                continue
            for device in available:
                if device.id in seen:
                    continue
                haystacks = (
                    " ".join(device.name.lower().split()),
                    " ".join((device.vendor or "").lower().split()),
                )
                if any(needle in haystack for haystack in haystacks):
                    selected.append(device)
                    seen.add(device.id)
                    break
        self._selected_devices = selected
        logger.debug(
            "RGB devices selected: %s (available: %d)",
            [d.name for d in selected],
            len(available),
        )
        return selected

    # ------------------------------------------------------------------
    # Effect computation
    # ------------------------------------------------------------------
    def _advance_phase(self) -> float:
        now = time.monotonic()
        dt = now - self._last_update if self._last_update else 0.0
        self._last_update = now
        # Clamp huge gaps (sleep/thread pause) so effects do not jump.
        dt = max(0.0, min(dt, 0.25))
        self._phase += dt * self.config.animation_speed
        return self._phase

    def _current_state(self) -> JarvisRGBState:
        """Return the active effect state, including a running test effect."""
        with self._state_lock:
            if self._test_state is not None and time.monotonic() < self._test_until:
                return self._test_state
            self._test_state = None
            return self._state

    def _colors_for_count(self, count: int,
                          state: JarvisRGBState) -> list[RGBColor]:
        """Compute per-LED colors for an arbitrary LED count.

        Both OpenRGB devices and the WLED strip use this one function with
        their own LED count, so colors, phase, audio, and timing stay shared.
        """
        if count <= 0:
            return []
        phase = self._phase
        base = self._base_color
        global_scale = max(0.0, min(1.0, self.config.global_brightness / 100.0))
        colors: list[RGBColor] = []

        if state == JarvisRGBState.ERROR:
            # Solid, prominent red; ignore the base color.
            for _ in range(count):
                colors.append(base.__class__(255, 0, 0).scaled(global_scale))
            return colors

        if state == JarvisRGBState.SPEAKING:
            audio = self._audio_level_smooth
            if self.config.audio_reaction:
                brightness = max(8, min(100, int(audio * 100 * 1.6)))
            else:
                brightness = 65
            for index in range(count):
                # Slight per-LED shimmer keeps the effect visible while the
                # overall brightness follows the TTS RMS envelope.
                shimmer = 0.92 + 0.08 * math.sin(
                    phase * math.tau * 2.0 + index * 0.7
                )
                colors.append(base.scaled(brightness / 100.0 * shimmer * global_scale))
            return colors

        if state == JarvisRGBState.THINKING:
            core = self._base_color
            white = RGBColor(0xFF, 0xFF, 0xFF)
            accent = RGBColor(0x80, 0xFF, 0xFF)
            cyan = RGBColor(0x00, 0xCF, 0xFF)
            cyan_dim = RGBColor(0x00, 0x60, 0x80)

            # Three orbs with distinct paths and sizes.
            orb1 = 0.5 + 0.40 * math.sin(phase * 0.7)
            orb2 = 0.5 + 0.30 * math.sin(phase * 0.5 + 1.3)
            orb3 = 0.5 + 0.36 * math.sin(phase * 0.9 + 2.7)
            orbs = [(orb1, 0.08), (orb2, 0.055), (orb3, 0.05)]
            orb_colors = [white, accent, cyan]

            trails = []
            for op, _ in orbs:
                tp = op - 0.045 * (1 if math.cos(phase * 0.7) >= 0 else -1)
                tp = max(0.0, min(1.0, tp))
                trails.append(tp)

            meet = 0.0
            if abs(orb1 - orb2) < 0.09:
                meet = max(meet, 1.0 - abs(orb1 - orb2) / 0.09)
            if abs(orb1 - orb3) < 0.09:
                meet = max(meet, 1.0 - abs(orb1 - orb3) / 0.09)
            if abs(orb2 - orb3) < 0.09:
                meet = max(meet, 1.0 - abs(orb2 - orb3) / 0.09)

            impulse_phase = (phase * 0.25) % 1.0
            impulse_active = impulse_phase < 0.12
            impulse_center = 0.2 + 0.6 * (0.5 + 0.5 * math.sin(phase * 0.17))
            impulse_radius = 0.1
            impulse_strength = (1.0 - impulse_phase / 0.12) if impulse_active else 0.0

            for index in range(count):
                pos = index / max(1, count - 1)

                r = int(core.r * 0.10 * global_scale)
                g = int(core.g * 0.10 * global_scale)
                b = int(core.b * 0.10 * global_scale)

                for (op, radius), col in zip(orbs, orb_colors):
                    od = abs(pos - op)
                    if od < radius:
                        # multi-layer halo
                        inner = max(0.0, 1.0 - (od / (radius * 0.35)))
                        mid = max(0.0, 1.0 - (od / (radius * 0.7)))
                        outer = max(0.0, 1.0 - (od / radius))
                        inner = inner * inner
                        mid = mid * mid * 0.7
                        outer = outer * outer * 0.4
                        layer = (inner + mid + outer) * global_scale
                        r = min(255, r + int(col.r * layer))
                        g = min(255, g + int(col.g * layer))
                        b = min(255, b + int(col.b * layer))
                        # outer cyan energy ring
                        if radius * 0.7 < od < radius:
                            ring = (1.0 - (od - radius * 0.7) / (radius * 0.3))
                            ring = ring * ring * 0.5 * global_scale
                            r = min(255, r + int(cyan.r * ring))
                            g = min(255, g + int(cyan.g * ring))
                            b = min(255, b + int(cyan.b * ring))

                for tp in trails:
                    td = abs(pos - tp)
                    if td < 0.07:
                        tr = (1.0 - (td / 0.07)) ** 2 * 0.55
                        ts = tr * global_scale
                        r = min(255, r + int(cyan_dim.r * ts))
                        g = min(255, g + int(cyan_dim.g * ts))
                        b = min(255, b + int(cyan_dim.b * ts))

                if meet > 0:
                    mid = (orb1 + orb2) / 2.0
                    md = abs(pos - mid)
                    if md < 0.14:
                        mf = (1.0 - (md / 0.14)) ** 2 * meet * 0.9
                        ms = mf * global_scale
                        r = min(255, r + int(white.r * ms))
                        g = min(255, g + int(white.g * ms))
                        b = min(255, b + int(white.b * ms))

                if impulse_active:
                    idist = abs(pos - impulse_center)
                    if idist < impulse_radius:
                        if_ = (1.0 - (idist / impulse_radius)) ** 2 * impulse_strength
                        is_ = if_ * global_scale
                        r = min(255, r + int(cyan_dim.r * is_))
                        g = min(255, g + int(cyan_dim.g * is_))
                        b = min(255, b + int(cyan_dim.b * is_))

                colors.append(RGBColor(r, g, b))
            return colors

        if state == JarvisRGBState.LISTENING:
            core = self._base_color
            red_bright = RGBColor(0xFF, 0x20, 0x20)
            red_mid = RGBColor(0xCC, 0x00, 0x00)

            mic = None
            try:
                mic = _read_mic_level(max_age_s=0.75)
            except Exception:
                mic = None
            mic_factor = 1.0
            if mic is not None:
                mic_factor = 0.7 + 0.3 * max(0.0, min(1.0, float(mic)))

            # Moving wave center (bidirectional, 25-35% faster than before).
            wave_cycle = (phase * 1.0) % 2.0
            wave_center = wave_cycle if wave_cycle < 1.0 else 2.0 - wave_cycle

            for index in range(count):
                pos = index / max(1, count - 1)

                # Very dim core background.
                r = int(core.r * 0.05 * global_scale)
                g = int(core.g * 0.05 * global_scale)
                b = int(core.b * 0.05 * global_scale)

                # Primary bright wave.
                d = abs(pos - wave_center)
                w = max(0.0, 1.0 - d * 1.6)
                w = w * w
                intensity = w * 0.95 * mic_factor * global_scale
                r = min(255, r + int(red_bright.r * intensity))
                # keep g,b low (red only)

                # Secondary softer wave offset.
                w2 = max(0.0, 1.0 - abs(pos - ((wave_center + 0.35) % 1.0)) * 2.0)
                w2 = w2 * w2 * 0.4
                r = min(255, r + int(red_mid.r * w2 * global_scale))

                # Center core pulse.
                center_dist = abs(pos - 0.5)
                if center_dist < 0.12:
                    cp = (1.0 - center_dist / 0.12) * (0.5 + 0.5 * math.sin(phase * math.tau * 0.8)) * mic_factor
                    r = min(255, r + int(red_bright.r * cp * global_scale))

                colors.append(RGBColor(r, g, b))
            return colors

        # IDLE: slow breathing with a gentle per-device gradient.
        for index in range(count):
            breathe = 0.5 + 0.5 * math.sin(
                phase * math.tau * 0.25 - index * 0.06
            )
            brightness = 18 + breathe * 32
            colors.append(base.scaled(brightness / 100.0 * global_scale))
        return colors

    def _device_colors(self, device: RGBDevice,
                       state: JarvisRGBState) -> list[RGBColor]:
        """Compute per-LED colors for one OpenRGB device."""
        return self._colors_for_count(device.total_leds, state)

    def build_frame(self, led_count: int,
                    state: Optional[JarvisRGBState] = None) -> list[RGBColor]:
        """Build a frame for an arbitrary LED count with the shared engine.

        This is the single entry point used for WLED and useful for tests and
        diagnostics.  ``state`` defaults to the current state (including an
        active 2-second test effect).
        """
        if state is None:
            state = self._current_state()
        return self._colors_for_count(int(led_count), state)

    def _apply_current_effect(
        self, *, publish_openrgb: bool = True
    ) -> None:
        state = self._current_state()

        # Advance the animation phase once per tick, not once per device.
        # The loop runs at up to 60 FPS so WLED can reach its configured
        # cadence; OpenRGB writes separately at its existing ~30 FPS.
        self._advance_phase()
        alpha = 0.3
        self._audio_level_smooth = (
            alpha * self._audio_level + (1 - alpha) * self._audio_level_smooth
        )

        # WLED uses its own effect profile, not the shared OpenRGB colors.
        # The driver still decides when a frame is due and deduplicates it.
        if self._wled is not None:
            mic = self._mic_level
            if state == JarvisRGBState.LISTENING:
                try:
                    mic = _read_mic_level(max_age_s=0.75)
                    self._mic_level = mic
                except Exception:
                    mic = None
            try:
                self._wled.publish(
                    lambda: self._wled_renderer.render(
                        state,
                        self._phase,
                        self._audio_level_smooth,
                        mic,
                        self._base_color,
                        self.config.global_brightness,
                        self._wled.config.led_count,
                        time.monotonic(),
                        dt=1.0 / 60.0,
                    )
                )
            except Exception as exc:
                # WLED must never take down OpenRGB or the state machine.
                self._last_error = f"WLED: {exc}"
                logger.warning("WLED frame failed: %s", exc)

        if not publish_openrgb:
            return
        if not (self._connected and self._selected_devices):
            return

        write_ok = bool(self._selected_devices)
        for device in self._selected_devices:
            try:
                colors = self._colors_for_count(device.total_leds, state)
                if colors:
                    self._last_colors[device.id] = colors
                    self._client.set_leds(device, colors, verify=False)
            except Exception as exc:
                write_ok = False
                self._last_error = f"{device.name}: {exc}"
                logger.warning("RGB write failed for %s: %s", device.name, exc)
        if self._selected_devices:
            self._last_write_ok = write_ok
            self._last_write_at = time.monotonic()

        # Verify periodically (and after state/color changes) without adding
        # a read-back to every frame. A mismatch is logged and retried with
        # verification so a silent write cannot go unnoticed.
        now = time.monotonic()
        if now - self._last_verify >= 2.0:
            self._last_verify = now
            verify_ok = True
            for device in self._selected_devices:
                colors = self._last_colors.get(device.id)
                if not colors:
                    continue
                try:
                    if not self._client.verify_device(device, colors):
                        verify_ok = False
                        self._last_error = f"{device.name}: read-back mismatch"
                        logger.warning("RGB read-back mismatch for %s", device.name)
                        # Force a verified rewrite on the next frame.
                        self._last_update = 0.0
                except Exception as exc:
                    verify_ok = False
                    self._last_error = f"{device.name}: verify failed: {exc}"
                    logger.warning("RGB verify failed for %s: %s", device.name, exc)
            if self._selected_devices:
                self._last_write_ok = verify_ok
                self._last_write_at = now

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _connect(self) -> bool:
        if not self.config.enabled:
            self._connected = False
            self._last_error = None
            return False
        try:
            if not self._client.connected:
                if not self._client.connect():
                    self._connected = False
                    self._last_error = (
                        self._client.last_error or "OpenRGB connection failed"
                    )
                    logger.warning("RGB connection failed: %s", self._last_error)
                    return False

            # OpenRGB may still be enumerating controllers when the socket
            # handshake completes.  Refresh in place (no re-handshake and no
            # mode reinitialization) for a few seconds before treating the
            # result as a real selection problem.
            deadline = time.monotonic() + 3.0
            delay = 0.25
            while True:
                if not self._client.connected:
                    break
                found = self._client.refresh_devices()
                available = self._client.get_devices()
                self.set_devices(self.config.devices)
                if self._selected_devices:
                    break
                if found and available:
                    # The server has devices but none matched: configuration
                    # mismatch, not a transient enumeration delay.
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(delay)
                delay = min(delay * 2.0, 2.0)

            if not self._client.connected:
                self._connected = False
                self._last_error = (
                    "OpenRGB connection lost during device discovery: "
                    f"{self._client.last_error or 'unknown error'}"
                )
                logger.warning("%s", self._last_error)
                return False

            available = self._client.get_devices()
            if not self._selected_devices:
                if available:
                    self._last_error = (
                        "No selected RGB devices matched "
                        f"{self.config.devices!r}; available: "
                        f"{[d.name for d in available]!r}"
                    )
                    logger.error(
                        "OpenRGB is reachable with %d device(s), but none "
                        "matched %r; available: %s",
                        len(available),
                        self.config.devices,
                        [d.name for d in available],
                    )
                else:
                    self._last_error = (
                        "OpenRGB device discovery failed: "
                        f"{self._client.last_error or 'no controllers reported'}"
                    )
                    logger.warning("%s", self._last_error)
                # Keep a healthy session so the next retry can refresh in
                # place instead of reconnecting/reinitializing devices.
                if not self._client.connected:
                    try:
                        self._client.disconnect()
                    except Exception:
                        pass
                self._connected = False
                return False

            self._connected = True
            self._last_error = None
            self._last_device_refresh = time.monotonic()
            logger.debug(
                "RGB connected: %d device(s) selected: %s (available: %d)",
                len(self._selected_devices),
                self.selected_device_names,
                len(available),
            )
            return True
        except Exception as exc:
            self._connected = False
            self._last_error = str(exc)
            logger.warning("RGB connection failed: %s", exc)
            return False

    def start(self) -> None:
        """Start the background update loop and the WLED output."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        if self._wled is not None:
            try:
                self._wled.start()
            except Exception as exc:
                self._wled_error = str(exc)
                logger.warning("WLED start failed: %s", exc)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _write_status(self) -> None:
        from .status import write_status

        write_status(self.get_status(), self.config.status_path or None)

    def reconnect(self) -> bool:
        """Drop the SDK connection and re-detect/select devices.

        Returns True when a new connection with at least one selected
        device is active. Safe to call from the daemon's stdin thread; the
        caller can run it in a background thread if needed.
        """
        self._connected = False
        try:
            self._client.disconnect()
        except Exception:
            pass
        ok = self._connect()
        # _connect() already selects the devices after a successful refresh.
        # WLED is independent: resync it even if OpenRGB did not reconnect.
        if self._wled is not None:
            try:
                self._wled.reconnect()
            except Exception as exc:
                logger.warning("WLED reconnect failed: %s", exc)
        self._last_verify = 0.0
        self._write_status()
        logger.debug("RGB reconnect: %s (selected=%s)", ok, self.selected_device_names)
        return ok

    def stop(self) -> None:
        """Stop the loop and disconnect from OpenRGB."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._client.disconnect(restore=True)
        except Exception:
            pass
        self._connected = False
        self._selected_devices = []
        if self._wled is not None:
            try:
                self._wled.stop()
            except Exception as exc:
                logger.debug("WLED stop failed: %s", exc)
        self._write_status()
        logger.debug("RGB state manager stopped")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        self._running = True
        logger.debug("RGB state manager loop started")
        if self.config.enabled:
            if not self._connect():
                logger.warning("RGB: initial connection failed, will retry")
        else:
            # WLED-only mode: OpenRGB is intentionally disabled, but the WLED
            # output still runs from the shared state/phase/audio timebase.
            self._connected = False

        last_retry = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            # When the TCP session is already up but the controller list is
            # still appearing, retry quickly; a full reconnect is slower.
            retry_delay = 1.0 if self._client.connected else 5.0
            if (self.config.enabled and not self._connected
                    and now - last_retry >= retry_delay):
                last_retry = now
                self._connect()

            # Periodically re-read the controller list so devices that appear
            # or disappear while Jarvis runs are picked up without
            # re-handshaking or reinitializing existing devices.
            if (self._connected and now - self._last_device_refresh >= 15.0):
                self._last_device_refresh = now
                if self._client.connected and self._client.refresh_devices():
                    self.set_devices(self.config.devices)
                    if not self._selected_devices:
                        self._connected = False
                else:
                    self._connected = False

            if (self._connected or self._wled is not None) and (
                now - self._last_update >= self._update_interval
            ):
                publish_openrgb = (
                    now - self._last_openrgb_update >= self._openrgb_interval
                )
                try:
                    self._apply_current_effect(
                        publish_openrgb=publish_openrgb
                    )
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.debug("RGB update error: %s", exc)
                finally:
                    if publish_openrgb:
                        self._last_openrgb_update = now

            if now - self._last_status_write >= 5.0:
                self._last_status_write = now
                self._write_status()

            self._stop.wait(self._update_interval)

        self._running = False
        logger.debug("RGB state manager loop stopped")

    def get_status(self) -> dict:
        """Return a detailed status snapshot for logs/UI.

        ``connected`` means the OpenRGB session is up and at least one
        configured device is selected.  The separate fields distinguish a
        reachable server, discovered devices, selected devices and the last
        successful write so an empty/partial device list is not reported as
        a healthy connection.
        """
        with self._state_lock:
            state = self._state
            base_color = self._base_color.to_hex()
        now = time.monotonic()
        available = self._client.get_devices()
        return {
            "enabled": self.config.enabled,
            "connected": self._connected,
            "running": self.is_running(),
            "state": state.value,
            "priority_order": [s.value for s in sorted(
                _STATE_PRIORITY, key=_STATE_PRIORITY.get, reverse=True
            )],
            "devices": [d.name for d in self._selected_devices],
            "device_count": len(self._selected_devices),
            "openrgb_server_reachable": self._client.connected,
            "openrgb_devices_found": len(available),
            "openrgb_available_devices": [d.name for d in available],
            "openrgb_devices_selected": len(self._selected_devices),
            "openrgb_last_error": self._client.last_error,
            "device_selection_error": (
                self._last_error
                if self._client.connected and not self._selected_devices
                else None
            ),
            "openrgb_last_write_ok": self._last_write_ok,
            "openrgb_last_write_age_s": (
                round(now - self._last_write_at, 3)
                if self._last_write_at
                else None
            ),
            "base_color": base_color,
            "phase": round(self._phase, 6),
            "audio_level": round(self._audio_level_smooth, 4),
            "last_error": self._last_error or self._client.last_error,
            "protocol_version": self._client.protocol_version,
            "wled_enabled": self._wled_master_enabled,
            "wled_power": self._wled_power,
            "wled": (
                self._wled.get_status()
                if self._wled is not None
                else {
                    "enabled": False,
                    "connected": False,
                    "power_enabled": self._wled_power,
                    "host": "",
                    "port": 0,
                    "led_count": 0,
                    "last_error": self._wled_error or None,
                }
            ),
            "wled_error": self._wled_error or None,
            "device_details": [
                {
                    "id": d.id,
                    "name": d.name,
                    "type": d.type,
                    "vendor": d.vendor,
                    "active_mode": d.active_mode,
                    "modes": d.mode_names(),
                    "zones": [
                        {
                            "name": z.name,
                            "type": z.type,
                            "leds_count": z.leds_count,
                        }
                        for z in d.zones
                    ],
                    "leds_count": d.total_leds,
                }
                for d in self._selected_devices
            ],
        }

    def test_effect(self, state: Optional[JarvisRGBState] = None) -> bool:
        """Start a non-blocking 2-second test effect.

        The background loop applies it; this method returns immediately so
        it can be called from the GUI thread.
        """
        if not self._connected and self._wled is None:
            return False
        test_state = state or self._state
        self._test_state = test_state
        self._test_until = time.monotonic() + 2.0
        self._last_update = 0.0
        logger.debug("RGB test effect started: %s", test_state.value)
        return True