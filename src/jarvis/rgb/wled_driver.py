"""WLED UDP/DDP output driver for Jarvis RGB lighting.

This module is intentionally transport-only.  It receives complete per-LED
color frames from :mod:`jarvis.rgb.rgb_state_manager`, validates them against
the configured WLED strip geometry, and sends them with WLED's DDP protocol
over UDP.  No animation, timing, audio, or state logic lives here.

DDP is the preferred transport because WLED can render the frame directly.
It does not use HTTP per frame and does not use Home Assistant as a transport.
The default WLED DDP port is 4048 (UDP realtime WARLS uses a different port,
6012, and is not used here).

DDP header (10 bytes, network byte order)::

    0  flags       0x41 = DDP v1 | PUSH
    1  sequence    1..15 (0 means unused)
    2  type        0x0B = RGB24, 8 bits per channel
    3  destination 1 = DDP_ID_DISPLAY
    4  offset      uint32 channel offset (LED index * 3), big endian
    8  length      uint16 payload length in bytes, big endian

The payload is RGB, three bytes per LED, in LED order.  WLED applies the
frame to the strip; DDP is a full-strip display protocol, so the configured
segments must tile the strip exactly (see ``WLEDConfig``).
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .openrgb_controller import RGBColor

logger = logging.getLogger(__name__)

DDP_DEFAULT_PORT = 4048
DDP_HEADER_LEN = 10
# ESPAsyncE131/WLED: 1440 channels == 480 RGB LEDs per DDP packet.
DDP_CHANNELS_PER_PACKET = 1440
DDP_MAX_LEDS_PER_PACKET = DDP_CHANNELS_PER_PACKET // 3

DDP_FLAGS_VER1 = 0x40
DDP_FLAGS_PUSH = 0x01
DDP_TYPE_RGB24 = 0x0B
DDP_ID_DISPLAY = 1

DEFAULT_WLED_FPS = 20.0
DEFAULT_WLED_TIMEOUT_MS = 500
MIN_WLED_FPS = 1.0
MAX_WLED_FPS = 60.0


@dataclass(frozen=True)
class WLEDSegment:
    """A contiguous WLED segment half-open interval ``[start, stop)``."""

    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError(
                f"invalid WLED segment [{self.start}, {self.stop}): "
                "stop must be greater than start and start must be >= 0"
            )

    @property
    def length(self) -> int:
        return self.stop - self.start

    def as_dict(self) -> dict:
        return {"start": self.start, "stop": self.stop}


@dataclass
class WLEDConfig:
    """Configuration for the WLED DDP output.

    ``segments`` must tile ``[0, led_count)`` exactly when non-empty.  An
    empty tuple means one segment covering the whole configured strip.  This
    avoids inventing LED coordinates: the caller must supply the real strip
    length and segment bounds.
    """

    enabled: bool = False
    host: str = ""
    port: int = DDP_DEFAULT_PORT
    led_count: int = 0
    segments: tuple[WLEDSegment, ...] = ()
    fps: float = DEFAULT_WLED_FPS
    timeout_ms: int = DEFAULT_WLED_TIMEOUT_MS
    connect_on_start: bool = True
    auto_reconnect: bool = True
    power_enabled: bool = True
    min_fps: float = 5.0
    # Test/extension hook; production leaves this None and uses UDP sockets.
    socket_factory: Optional[Callable[[], socket.socket]] = None

    def __post_init__(self) -> None:
        if self.led_count < 0:
            raise ValueError("wled_led_count must be >= 0")
        if not (1 <= self.port <= 65535):
            raise ValueError("wled_port must be between 1 and 65535")
        if self.enabled and not self.host.strip():
            raise ValueError("wled_host must be set when WLED is enabled")
        self.fps = self._clamp_fps(self.fps)
        self.min_fps = self._clamp_fps(self.min_fps)
        if self.min_fps > self.fps:
            self.min_fps = self.fps
        self.timeout_ms = max(100, min(60000, int(self.timeout_ms)))
        self.connect_on_start = bool(self.connect_on_start)
        self.auto_reconnect = bool(self.auto_reconnect)
        self.power_enabled = bool(self.power_enabled)

        segments: list[WLEDSegment] = []
        for item in tuple(self.segments):
            if isinstance(item, WLEDSegment):
                segments.append(item)
            elif isinstance(item, dict):
                segments.append(
                    WLEDSegment(int(item["start"]), int(item["stop"]))
                )
            else:
                raise ValueError(
                    "WLED segments must be WLEDSegment objects or mappings"
                )
        self.segments = tuple(segments)

        if not self.segments:
            if self.led_count > 0:
                self.segments = (WLEDSegment(0, self.led_count),)
            elif self.enabled:
                raise ValueError(
                    "wled_led_count must be > 0 when no segments are configured"
                )
        else:
            if self.led_count <= 0:
                # Infer the total from the last segment; this is not invented,
                # it is the maximum configured stop index.
                self.led_count = max(segment.stop for segment in self.segments)
            if self.enabled:
                _validate_segment_coverage(self.segments, self.led_count)

    @staticmethod
    def _clamp_fps(value: float) -> float:
        try:
            fps = float(value)
        except (TypeError, ValueError):
            fps = DEFAULT_WLED_FPS
        if fps != fps or fps <= 0:  # NaN or non-positive
            fps = DEFAULT_WLED_FPS
        return max(MIN_WLED_FPS, min(MAX_WLED_FPS, fps))

    @classmethod
    def from_mapping(cls, data) -> "WLEDConfig":
        """Build a config from a mapping (dict-like) with tolerant parsing.

        Unknown keys are ignored.  Invalid geometry raises ``ValueError`` so
        the caller can disable only WLED and keep OpenRGB running.
        """
        if not isinstance(data, dict):
            raise ValueError("WLED configuration must be a mapping")
        # Accept the settings UI's ``wled_*`` keys as well as the daemon's
        # plain keys (``host``, ``port``, ...), so both persistence and live
        # apply use the same parser.
        data = dict(data)
        for _key in (
            "enabled", "host", "port", "led_count", "segments", "fps",
            "timeout_ms", "connect_on_start", "auto_reconnect",
            "power_enabled", "min_fps",
        ):
            if _key not in data and f"wled_{_key}" in data:
                data[_key] = data[f"wled_{_key}"]

        def get_int(key: str, default: int) -> int:
            value = data.get(key, default)
            if isinstance(value, bool):
                return int(value)
            try:
                return int(value)
            except (TypeError, ValueError):
                raise ValueError(f"WLED {key} must be an integer")

        def get_float(key: str, default: float) -> float:
            value = data.get(key, default)
            if isinstance(value, bool):
                return float(value)
            try:
                return float(value)
            except (TypeError, ValueError):
                raise ValueError(f"WLED {key} must be a number")

        def get_bool(key: str, default: bool) -> bool:
            value = data.get(key, default)
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            if isinstance(value, (int, float)):
                return bool(value)
            raise ValueError(f"WLED {key} must be a boolean")

        raw_segments = data.get("segments") or []
        if isinstance(raw_segments, dict):
            raw_segments = [raw_segments]
        if not isinstance(raw_segments, (list, tuple)):
            raise ValueError("WLED segments must be a list")

        segments: list[WLEDSegment] = []
        for index, item in enumerate(raw_segments):
            if isinstance(item, WLEDSegment):
                segments.append(item)
                continue
            if isinstance(item, dict):
                start = item.get("start", item.get("from"))
                stop = item.get("stop", item.get("to"))
                if start is None or stop is None:
                    raise ValueError(
                        f"WLED segment {index} needs start and stop"
                    )
                segments.append(WLEDSegment(int(start), int(stop)))
                continue
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                segments.append(WLEDSegment(int(item[0]), int(item[1])))
                continue
            raise ValueError(f"WLED segment {index} is invalid")

        return cls(
            enabled=get_bool("enabled", False),
            host=str(data.get("host", "") or "").strip(),
            port=get_int("port", DDP_DEFAULT_PORT),
            led_count=get_int("led_count", 0),
            segments=tuple(segments),
            fps=get_float("fps", DEFAULT_WLED_FPS),
            timeout_ms=get_int("timeout_ms", DEFAULT_WLED_TIMEOUT_MS),
            connect_on_start=get_bool("connect_on_start", True),
            auto_reconnect=get_bool("auto_reconnect", True),
            power_enabled=get_bool(
                "power_enabled",
                data.get("wled_power_enabled", True),
            ),
            min_fps=get_float("min_fps", 5.0),
        )


def _validate_segment_coverage(
    segments: Sequence[WLEDSegment], led_count: int
) -> None:
    ordered = sorted(segments, key=lambda segment: segment.start)
    expected = 0
    for segment in ordered:
        if segment.start != expected:
            raise ValueError(
                "WLED segments must tile the strip without gaps or overlaps: "
                f"expected start {expected}, got {segment.start}"
            )
        expected = segment.stop
    if expected != led_count:
        raise ValueError(
            f"WLED segments cover {expected} LEDs but led_count is {led_count}"
        )


def encode_ddp_frame(
    colors: Sequence[RGBColor],
    *,
    offset_leds: int = 0,
    sequence: int = 1,
    push: bool = True,
) -> bytes:
    """Build one DDP packet for ``colors`` starting at LED ``offset_leds``.

    The packet contains exactly ``len(colors) * 3`` payload bytes.  The caller
    is responsible for chunking larger frames; :class:`WLEDDriver` does that.
    """
    if not colors:
        raise ValueError("DDP frame contains no LEDs")
    if offset_leds < 0:
        raise ValueError("DDP offset must be >= 0")
    if not 1 <= (sequence & 0x0F) <= 15:
        raise ValueError("DDP sequence must be 1..15")
    payload = bytearray()
    for color in colors:
        if isinstance(color, RGBColor):
            payload.extend((color.r, color.g, color.b))
        else:
            r, g, b = color  # type: ignore[misc]
            payload.extend((int(r), int(g), int(b)))
    header = bytes(
        (
            (DDP_FLAGS_VER1 | DDP_FLAGS_PUSH) if push else DDP_FLAGS_VER1,
            sequence & 0x0F,
            DDP_TYPE_RGB24,
            DDP_ID_DISPLAY,
        )
    ) + struct.pack(">I", offset_leds * 3) + struct.pack(">H", len(payload))
    return bytes(header) + bytes(payload)


class WLEDDriver:
    """Send deduplicated DDP frames to one WLED instance.

    The driver never animates and never decides the Jarvis state.  It accepts
    a frame provider, sends only when the configured cadence elapses, skips
    identical payloads within the heartbeat window, isolates UDP errors, and
    reduces the frame rate controllably after send failures.  Reconnection is
    lazy: the next due frame re-creates the UDP socket and sends the current
    Jarvis frame.

    DDP has no acknowledgment.  ``get_status()`` therefore separates the
    local transport facts (driver started, last UDP send, last send error,
    counters) from reception by the ESP8266, which is reported as
    ``wled_received: null`` because no backchannel exists.  Elapsed time
    without a *new unique* frame is not a disconnect signal; identical frames
    are retransmitted on a heartbeat cadence.
    """

    def __init__(
        self,
        config: WLEDConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        socket_factory: Optional[Callable[[], socket.socket]] = None,
    ):
        self.config = config
        self._clock = clock
        self._socket_factory = (
            socket_factory
            or config.socket_factory
            or (lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        )
        self._segments = tuple(config.segments)
        self._lock = threading.RLock()
        self._sock: Optional[socket.socket] = None
        self._last_payload = b""
        self._last_sent_at = 0.0
        self._last_success = 0.0
        self._last_send_ok = False
        # DDP is UDP and has no acknowledgement.  A frame that is identical
        # to the last one is normally skipped, but it is retransmitted as a
        # bounded heartbeat so a static animation cannot look like a silent
        # link.  Silence is never treated as evidence that WLED disappeared.
        self._current_fps = self._clamp_fps(config.fps)
        self._configured_fps = self._current_fps
        self._min_fps = self._clamp_fps(config.min_fps)
        self._heartbeat_interval = max(1.0 / self._configured_fps, 0.5)
        self._failures = 0
        self._successes = 0
        self._force_next = True
        self._resync_pending = False
        self._auto_reconnect = bool(config.auto_reconnect)
        self._needs_reconnect = False
        self._power_enabled = bool(config.power_enabled)
        self._test_frame: Optional[list[RGBColor]] = None
        self._test_until = 0.0
        self._stopped = False
        self._connected = False
        self._frames_sent = 0
        self._packets_sent = 0
        self._deduped = 0
        self._send_errors = 0
        self._resyncs = 0
        self._last_error: Optional[str] = None
        self._last_error_log = 0.0
        self._started = False

    def current_fps(self) -> float:
        with self._lock:
            return self._current_fps

    @property
    def power_enabled(self) -> bool:
        with self._lock:
            return self._power_enabled

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _clamp_fps(value: float) -> float:
        try:
            fps = float(value)
        except (TypeError, ValueError):
            fps = DEFAULT_WLED_FPS
        if fps != fps or fps <= 0:
            fps = DEFAULT_WLED_FPS
        return max(MIN_WLED_FPS, min(MAX_WLED_FPS, fps))

    def _log_error(self, message: str) -> None:
        now = self._clock()
        if self._failures == 1 or now - self._last_error_log >= 5.0:
            self._last_error_log = now
            logger.warning("WLED DDP: %s", message)

    def _set_error(self, message: str) -> None:
        self._last_error = message
        self._log_error(message)

    def _ensure_socket(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        sock = self._socket_factory()
        try:
            # UDP has no handshake; connect sets the default destination and
            # lets the OS report ICMP errors on subsequent sends.
            sock.connect((self.config.host, self.config.port))
            if hasattr(sock, "setblocking"):
                sock.setblocking(False)
            self._sock = sock
            self._last_error = None
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise
        return self._sock

    def _close_socket(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is None:
            return
        try:
            sock.close()
        except Exception:
            pass

    def _build_packets(self, payload: bytes) -> list[bytes]:
        packets: list[bytes] = []
        offset = 0
        sequence = 1
        while offset < len(payload):
            chunk = payload[offset:offset + DDP_MAX_LEDS_PER_PACKET * 3]
            is_last = offset + len(chunk) == len(payload)
            packets.append(
                encode_ddp_frame(
                    _iter_rgb_triplets(chunk),
                    offset_leds=offset // 3,
                    sequence=sequence,
                    push=is_last,
                )
            )
            offset += len(chunk)
            sequence = sequence % 15 + 1
        return packets

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Prepare the driver; the first frame is sent immediately when
        ``connect_on_start`` is true.  No background thread is created."""
        with self._lock:
            if self._stopped:
                return
            self._started = True
            if not self._power_enabled:
                self._force_next = False
                self._resync_pending = False
                self._connected = False
                self._last_send_ok = False
                self._last_sent_at = self._clock()
                return
            if self.config.connect_on_start:
                self._force_next = True
            else:
                self._force_next = False
                self._last_sent_at = self._clock()

    def apply_config(self, config: WLEDConfig) -> None:
        """Atomically replace the runtime configuration and resync.

        Used by the settings UI to apply IP/port/count/segments/FPS changes
        without restarting Jarvis or OpenRGB. The socket is closed and the
        next frame is forced, so WLED re-renders the current strip geometry.
        """
        with self._lock:
            self.config = config
            self._segments = tuple(config.segments)
            self._configured_fps = self._clamp_fps(config.fps)
            self._current_fps = self._configured_fps
            self._min_fps = self._clamp_fps(config.min_fps)
            self._auto_reconnect = bool(config.auto_reconnect)
            self._power_enabled = bool(config.power_enabled)
            self._test_frame = None
            self._test_until = 0.0
            self._last_payload = b""
            self._last_sent_at = 0.0
            self._last_success = 0.0
            self._last_send_ok = False
            self._connected = False
            self._needs_reconnect = False
            self._force_next = True
            self._resync_pending = True
            self._resyncs += 1
            self._heartbeat_interval = max(1.0 / self._configured_fps, 0.5)
            self._close_socket()
            if config.enabled and config.power_enabled:
                self.start()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._force_next = False
            self._resync_pending = False
            self._started = False
            self._last_send_ok = False
            self._connected = False
            self._close_socket()

    def request_frame(self) -> None:
        """Ask for the current Jarvis frame on the next loop tick.

        Used on state changes, base-color changes, and manual reconnects so
        WLED does not wait for the next 20 FPS boundary.
        """
        with self._lock:
            if self._needs_reconnect and not self._auto_reconnect:
                # Manual reconnect required; do not retry on state changes.
                return
            self._force_next = True

    def reconnect(self) -> None:
        """Drop the UDP socket and resync the current frame on next send."""
        with self._lock:
            self._close_socket()
            self._connected = False
            self._needs_reconnect = False
            self._force_next = True
            self._resync_pending = True
            self._last_sent_at = 0.0
            self._last_success = 0.0
            self._last_send_ok = False
            self._last_error = None
            self._resyncs += 1

    def publish(
        self,
        frame_provider: Callable[[], Optional[Sequence[RGBColor]]],
        *,
        force: bool = False,
    ) -> bool:
        """Send a frame if due.

        ``frame_provider`` is called only when a frame is actually due (or
        forced), so the manager does not compute WLED colors every tick.
        Returns True when a packet was sent.
        """
        with self._lock:
            if self._stopped or not self.config.enabled:
                return False
            if not self._power_enabled:
                return False
            if self._needs_reconnect and not self._auto_reconnect:
                # Manual reconnect required; do not retry on state changes
                # or on the normal frame cadence.
                return False
            now = self._clock()

            # DDP has no acknowledgement.  Do not infer a disconnect from
            # elapsed time: a static animation legitimately produces identical
            # frames.  Those are retransmitted as a heartbeat below, while real
            # link problems surface as UDP send errors and are handled there.

            if self._test_frame is not None and now >= self._test_until:
                # Test pattern expired: resume the current Jarvis frame.
                self._test_frame = None
                self._force_next = True

            test_active = self._test_frame is not None
            force = force or self._force_next or self._resync_pending
            if self._resync_pending:
                self._resync_pending = False

            interval = 1.0 / self._current_fps
            if not force and (now - self._last_sent_at) < interval:
                return False

            if test_active:
                colors = self._test_frame
            else:
                try:
                    colors = frame_provider()
                except Exception as exc:
                    self._set_error(f"frame provider failed: {exc}")
                    return False
                if colors is None:
                    return False

            return self._send_colors(colors, force)

    def _send_colors(self, colors: Sequence[RGBColor], force: bool = False) -> bool:
        """Encode/send one frame and update driver statistics.

        Caller holds ``self._lock`` (RLock makes re-entry from power/test
        helpers safe).
        """
        try:
            colors = list(colors)
        except TypeError:
            self._set_error("frame provider did not return a sequence")
            return False
        if len(colors) != self.config.led_count:
            self._set_error(
                f"frame has {len(colors)} LEDs, WLED expects "
                f"{self.config.led_count}"
            )
            return False

        try:
            payload = self._encode(colors)
        except (TypeError, ValueError) as exc:
            self._set_error(f"invalid frame: {exc}")
            return False

        # Identical frames are not re-sent inside the heartbeat window.
        # After that window the same payload is sent again so the strip
        # keeps receiving a fresh frame and the status can report a real
        # last-send time instead of mistaking silence for a disconnect.
        # A forced frame (power-on, reconnect, test expiry) always sends.
        now = self._clock()
        if payload == self._last_payload and not force:
            if now - self._last_sent_at >= self._heartbeat_interval:
                force = True
            else:
                self._deduped += 1
                return False

        packets = self._build_packets(payload)
        try:
            sock = self._ensure_socket()
            for packet in packets:
                try:
                    sock.send(packet)
                except BlockingIOError as exc:
                    raise OSError("WLED UDP send buffer full") from exc
        except OSError as exc:
            self._handle_send_failure(exc)
            return False

        now = self._clock()
        self._last_payload = payload
        self._last_sent_at = now
        self._last_success = now
        self._last_send_ok = True
        self._connected = True
        self._frames_sent += 1
        self._packets_sent += len(packets)
        self._force_next = False
        self._last_error = None
        self._needs_reconnect = False
        if self._current_fps < self._configured_fps:
            self._successes += 1
            if self._successes >= 20:
                self._current_fps = min(
                    self._configured_fps, self._current_fps * 2
                )
                if self._current_fps >= self._configured_fps:
                    self._successes = 0
        else:
            self._successes = 0
        return True

    def force_black(self) -> bool:
        """Send one explicit black frame without changing the power state."""
        with self._lock:
            if self._stopped:
                return False
            self._force_next = False
            self._resync_pending = False
            return self._send_colors(
                [RGBColor(0, 0, 0) for _ in range(self.config.led_count)],
                force=True,
            )

    def set_output_enabled(self, power_on: bool) -> bool:
        """Turn the strip output on/off without stopping the driver.

        Turning off immediately sends a black frame.  Turning on clears the
        reconnect latch and forces a resync of the current Jarvis frame.
        """
        with self._lock:
            if self._stopped:
                return False
            target = bool(power_on)
            if target == self._power_enabled:
                if not target:
                    # Still honor an explicit off: push black even if the
                    # driver was already off (e.g. startup/power restore).
                    return self.force_black()
                return True
            self._power_enabled = target
            if not target:
                self._force_next = False
                self._resync_pending = False
                # A power-off is explicit; report the toggle as accepted even
                # if the UDP black frame could not be delivered (status shows
                # the send error).
                return self.force_black()
            # Manual power-on: clear the latch and force a resync.  The
            # manager's renderer is responsible for fading from black.
            self._needs_reconnect = False
            self._last_success = 0.0
            self._last_sent_at = 0.0
            self._force_next = True
            self._resync_pending = True
            return True

    def test_frame(self, colors: Optional[Sequence[RGBColor]] = None,
                   duration: float = 2.0) -> bool:
        """Send a short diagnostic pattern, then resume the current frame."""
        with self._lock:
            if self._stopped or not self.config.enabled or not self._power_enabled:
                return False
            if colors is None:
                colors = self._make_test_pattern()
            else:
                try:
                    colors = list(colors)
                except TypeError:
                    self._set_error("test frame is not a sequence")
                    return False
                if len(colors) != self.config.led_count:
                    self._set_error(
                        f"test frame has {len(colors)} LEDs, WLED expects "
                        f"{self.config.led_count}"
                    )
                    return False
            self._test_frame = colors
            self._test_until = self._clock() + max(0.1, float(duration))
            self._force_next = True
            return True

    def _make_test_pattern(self) -> list[RGBColor]:
        n = max(1, self.config.led_count)
        middle = (n - 1) / 2.0
        band = max(1, int(round(n * 0.04)))
        return [
            RGBColor(255, 255, 255)
            if abs(index - middle) <= band
            else RGBColor(0, 180, 255)
            for index in range(n)
        ]

    def _handle_send_failure(self, exc: OSError) -> None:
        self._send_errors += 1
        self._failures += 1
        self._successes = 0
        self._last_send_ok = False
        self._connected = False
        self._close_socket()
        if not self._auto_reconnect:
            # The caller asked for no automatic recovery: wait for a manual
            # reconnect instead of retrying at a reduced cadence.
            self._needs_reconnect = True
            self._force_next = False
            self._last_sent_at = self._clock()
            self._set_error(
                f"WLED send failed: {exc}; auto-reconnect disabled"
            )
            return
        # Controlled rate reduction: halve the cadence, floored at min_fps.
        self._current_fps = max(self._min_fps, self._current_fps / 2.0)
        # Prevent an immediate retry storm while still forcing the
        # next frame to be attempted: a duplicate of the last frame must not
        # be silently skipped after a transport failure.
        self._last_payload = b""
        self._last_sent_at = self._clock()
        self._set_error(f"WLED send failed: {exc}")

    def _encode(self, colors: Sequence[RGBColor]) -> bytes:
        payload = bytearray()
        for color in colors:
            if isinstance(color, RGBColor):
                payload.extend((color.r, color.g, color.b))
            else:
                r, g, b = color  # type: ignore[misc]
                payload.extend((int(r), int(g), int(b)))
        return bytes(payload)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def get_status(self) -> dict:
        with self._lock:
            now = self._clock()
            last_success_age = (
                round(now - self._last_success, 3) if self._last_success else None
            )
            last_sent_age = (
                round(now - self._last_sent_at, 3) if self._last_sent_at else None
            )
            return {
                "enabled": bool(self.config.enabled and not self._stopped),
                # DDP is UDP: a successful sendto() only proves that the
                # packet left the local machine.  There is no receiver
                # acknowledgment, so wled_received stays null and
                # ack_available is false.
                "connected": bool(
                    self.config.enabled
                    and self._started
                    and not self._stopped
                    and not self._needs_reconnect
                    and self._last_send_ok
                    and self._last_sent_at > 0
                ),
                "driver_started": bool(self._started and not self._stopped),
                "udp_sent": bool(
                    self._last_send_ok and self._last_sent_at > 0
                ),
                "last_send_ok": bool(self._last_send_ok),
                "wled_received": None,
                "ack_available": False,
                "host": self.config.host,
                "port": self.config.port,
                "led_count": self.config.led_count,
                "power_enabled": self._power_enabled,
                "output_enabled": self._power_enabled,
                "test_active": (
                    self._test_frame is not None
                    and self._clock() < self._test_until
                ),
                "segments": [segment.as_dict() for segment in self._segments],
                "fps": round(self._current_fps, 2),
                "configured_fps": round(self._configured_fps, 2),
                "min_fps": round(self._min_fps, 2),
                "timeout_ms": self.config.timeout_ms,
                "last_error": self._last_error,
                "last_sent_age_s": last_sent_age,
                "last_success_age_s": last_success_age,
                "frames_sent": self._frames_sent,
                "packets_sent": self._packets_sent,
                "deduped": self._deduped,
                "send_errors": self._send_errors,
                "resyncs": self._resyncs,
                "stopped": self._stopped,
                "started": self._started,
                "auto_reconnect": self._auto_reconnect,
                "needs_reconnect": self._needs_reconnect,
            }


def _iter_rgb_triplets(payload: bytes):
    """Yield RGB tuples from a flat RGB payload."""
    for offset in range(0, len(payload), 3):
        yield (payload[offset], payload[offset + 1], payload[offset + 2])


# Re-export for convenience in tests/status code.
__all__ = [
    "DDP_DEFAULT_PORT",
    "WLEDConfig",
    "WLEDDriver",
    "WLEDSegment",
    "encode_ddp_frame",
]
