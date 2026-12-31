"""WLED-only effect profiles for Jarvis.

The OpenRGB path keeps the original renderer.  This module adds a separate
visual profile for the WLED strip, but it is driven by the same Jarvis state,
monotonic phase, TTS RMS level, base color, brightness and time base.  It is
not a second state machine and does not own audio/state logic.

All animation is deterministic (no random module): traveling pulses, particle
trails, breathing and warning scans are built from sine/Gaussian envelopes.
Transitions cross-fade between displayed frames, so state changes do not produce
black frames or hard resets.
"""
from __future__ import annotations

import math
from typing import Optional

from .openrgb_controller import RGBColor


TAU = math.tau


def _clamp(value: float, low: float = 0.0, high: float = 255.0) -> int:
    if value <= low:
        return int(low)
    if value >= high:
        return int(high)
    return int(value)


def _scale(color: RGBColor, factor: float) -> RGBColor:
    return RGBColor(
        _clamp(color.r * factor),
        _clamp(color.g * factor),
        _clamp(color.b * factor),
    )


def _mix(a: RGBColor, b: RGBColor, t: float) -> RGBColor:
    t = max(0.0, min(1.0, t))
    return RGBColor(
        int(a.r + (b.r - a.r) * t),
        int(a.g + (b.g - a.g) * t),
        int(a.b + (b.b - a.b) * t),
    )


def _blend(a: list[RGBColor], b: list[RGBColor], t: float) -> list[RGBColor]:
    t = max(0.0, min(1.0, t))
    if t <= 0.0:
        return list(a)
    if t >= 1.0:
        return list(b)
    return [_mix(x, y, t) for x, y in zip(a, b)]


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _gauss(distance: float, width: float) -> float:
    if width <= 0.0:
        return 0.0
    x = distance / width
    return math.exp(-(x * x))


def _circ_distance(a: float, b: float) -> float:
    d = abs(a - b)
    return min(d, 1.0 - d)


def _position(index: int, count: int) -> float:
    if count <= 1:
        return 0.5
    return index / (count - 1)


def _global_scale(brightness: int) -> float:
    return max(0.0, min(1.0, float(brightness) / 100.0))


def _black(count: int) -> list[RGBColor]:
    return [RGBColor(0, 0, 0) for _ in range(max(0, count))]


class WLEDEffectRenderer:
    """Stateful WLED renderer with soft state transitions.

    The renderer is updated once per WLED frame by ``RGBStateManager``.  It
    stores the last displayed frame so transitions can cross-fade without a
    second state machine.
    """

    def __init__(self) -> None:
        self._displayed: Optional[list[RGBColor]] = None
        self._prev_state: Optional[JarvisRGBState] = None
        self._transition_from: Optional[list[RGBColor]] = None
        self._transition_state: Optional[JarvisRGBState] = None
        self._transition_start = 0.0
        self._transition_duration = 0.0
        self._transition_active = False
        self._speaker_level = 0.0
        self._last_now = 0.0
        self._pending_transition: Optional[tuple[float, float]] = None

    # ------------------------------------------------------------------
    # Transitions / lifecycle
    # ------------------------------------------------------------------
    def fade_from_black(self, state: JarvisRGBState, count: int, now: float,
                       duration: float = 0.45) -> None:
        """Start a short fade from an all-black strip to ``state``."""
        black = _black(count)
        self._displayed = black
        self._prev_state = state
        self._transition_from = black
        self._transition_state = state
        self._transition_start = now
        self._transition_duration = max(0.05, float(duration))
        self._transition_active = True
        self._speaker_level = 0.0

    def reset(self, count: int, now: float, fade_from_black: bool = False,
              state: Optional[JarvisRGBState] = None) -> None:
        self._displayed = _black(count) if fade_from_black else None
        self._prev_state = state
        self._transition_from = _black(count) if fade_from_black else None
        self._transition_state = state
        self._transition_start = now
        self._transition_duration = 0.45 if fade_from_black else 0.0
        self._transition_active = fade_from_black
        self._speaker_level = 0.0

    def current_frame(self) -> Optional[list[RGBColor]]:
        return list(self._displayed) if self._displayed is not None else None

    def request_transition(self, now: float, duration: float = 0.5) -> None:
        """Request a cross-fade on the next rendered frame (e.g. base color)."""
        self._pending_transition = (max(0.0, float(now)), max(0.05, float(duration)))

    # ------------------------------------------------------------------
    # Frame generation
    # ------------------------------------------------------------------
    def render(
        self,
        state: JarvisRGBState,
        phase: float,
        audio: float,
        mic: Optional[float],
        base_color: RGBColor,
        brightness: int,
        count: int,
        now: float,
        dt: Optional[float] = None,
        *,
        force: bool = False,
    ) -> list[RGBColor]:
        if count <= 0:
            return []
        if dt is None:
            dt = 1.0 / 60.0
        dt = max(0.0, min(dt, 0.25))

        target = self._compute(
            state, phase, audio, mic, base_color, brightness, count, dt
        )

        if self._pending_transition is not None:
            start, duration = self._pending_transition
            self._pending_transition = None
            if not self._transition_active and self._displayed is not None:
                self._start_transition(self._displayed, state, start, duration)

        if force or self._displayed is None:
            self._displayed = target
            self._prev_state = state
            self._transition_active = False
            self._transition_from = None
            self._transition_state = state
            return target

        if self._transition_active:
            if state != self._transition_state:
                self._start_transition(self._displayed, state, now,
                                       self._duration_for(state))
            progress = max(0.0, min(1.0, (now - self._transition_start)
                                   / self._transition_duration))
            eased = _smoothstep(progress)
            frame = _blend(self._transition_from or self._displayed, target, eased)
            if progress >= 1.0:
                self._displayed = target
                self._prev_state = state
                self._transition_active = False
                self._transition_from = None
                self._transition_state = state
            else:
                self._displayed = frame
            return frame

        if state != self._prev_state:
            self._start_transition(self._displayed, state, now,
                                   self._duration_for(state))
            # Return the still-displayed frame; the next tick advances the
            # cross-fade.  The driver sends at its own cadence, so the first
            # post-change packet may repeat the old frame and be deduplicated.
            return self._displayed

        self._displayed = target
        self._prev_state = state
        return target

    def _start_transition(self, from_frame: list[RGBColor], state: JarvisRGBState,
                          now: float, duration: float) -> None:
        self._transition_from = list(from_frame)
        self._transition_state = state
        self._transition_start = now
        self._transition_duration = max(0.05, float(duration))
        self._transition_active = True

    @staticmethod
    def _duration_for(state: JarvisRGBState) -> float:
        # Lazy enum name lookup avoids importing the manager from this module
        # (which would be circular); annotations above are strings anyway.
        name = getattr(state, "name", str(state)).upper()
        if name == "ERROR":
            return 0.35
        if name == "IDLE":
            return 1.0
        return 0.65

    # ------------------------------------------------------------------
    # State profiles
    # ------------------------------------------------------------------
    def _compute(self, state: JarvisRGBState, phase: float, audio: float,
                 mic: Optional[float], base: RGBColor, brightness: int,
                 count: int, dt: float) -> list[RGBColor]:
        # Avoid a module-level circular import: the state enum lives in
        # rgb_state_manager, which imports this renderer.  Compare its stable
        # name so the effect profiles remain dependency-free.
        state_name = getattr(state, "name", str(state)).upper()
        scale = _global_scale(brightness)
        if state_name == "ERROR":
            return _error_frame(count, phase, base, scale)
        if state_name == "THINKING":
            return _thinking_frame(count, phase, base, scale)
        if state_name == "IDLE":
            return _idle_frame(count, phase, base, scale)
        if state_name == "LISTENING":
            return _listening_frame(count, phase, base, scale, mic)
        return _speaking_frame(
            count, phase, audio, base, scale, self, dt
        )


# ---------------------------------------------------------------------------
# Effect profiles
# ---------------------------------------------------------------------------

def _thinking_frame(count: int, phase: float, base: RGBColor,
                    scale: float) -> list[RGBColor]:
    """Energizing thought pulse with comets, trails and incommensurate surges."""
    n = max(1, count)
    # Main pulse: speed/width/surge change at different rates so long thinking
    # sessions do not become a simple loop.
    speed = 0.145 + 0.040 * math.sin(phase * 0.43) + 0.018 * math.sin(phase * 0.17 + 1.3)
    center = (phase * speed) % 1.0
    surge = max(0.0, math.sin(phase * 0.23 + 0.7)) ** 12
    surge2 = max(0.0, math.sin(phase * 0.11 + 2.1)) ** 16
    intensity = 0.72 + 0.18 * math.sin(phase * 0.9) + 0.55 * surge + 0.35 * surge2
    width = 0.052 + 0.016 * math.sin(phase * 0.61 + 0.4)

    # Secondary, counter-rotating energy body.
    center2 = (center + 0.5 + 0.06 * math.sin(phase * 0.31)) % 1.0
    width2 = width * 1.65

    # Deterministic comets behind the main pulse.  Offsets/speeds are fixed but
    # their effective motion is modulated by slow sines.
    comet_offsets = (0.018, 0.040, 0.068, 0.105, 0.150)
    comet_speeds = (0.070, 0.095, 0.125, 0.160, 0.200)
    comet_phases = (0.4, 1.9, 3.1, 4.4, 5.2)

    # A few independent sparks keep the strip alive when the main pulse is far.
    spark_offsets = (0.13, 0.37, 0.61, 0.83)
    spark_phases = (0.9, 2.7, 4.8, 6.1)

    frame: list[RGBColor] = []
    for index in range(n):
        pos = _position(index, n)

        d1 = _circ_distance(pos, center)
        d2 = _circ_distance(pos, center2)
        core = _gauss(d1, width * 0.42)
        glow = _gauss(d1, width * 1.9)
        ring = _gauss(abs(d1 - width), width * 0.9) * 0.35
        core2 = _gauss(d2, width2 * 0.50) * 0.60
        glow2 = _gauss(d2, width2 * 2.2) * 0.35

        particle_r = particle_g = particle_b = 0.0
        for k in range(len(comet_offsets)):
            head = (
                center
                - comet_offsets[k]
                + 0.010 * math.sin(phase * 0.73 + comet_phases[k])
            ) % 1.0
            # Head glow plus three decaying trail samples.
            samples = (
                (0.000, 1.00, 0.010, (230, 255, 255)),
                (0.010, 0.55, 0.014, (80, 220, 255)),
                (0.024, 0.24, 0.019, (0, 140, 220)),
            )
            for trail, alpha, trail_width, color in samples:
                d = _circ_distance(pos, (head - trail) % 1.0)
                falloff = _gauss(d, trail_width) * alpha
                particle_r += color[0] * falloff
                particle_g += color[1] * falloff
                particle_b += color[2] * falloff

        for k in range(len(spark_offsets)):
            speed = 0.045 + 0.018 * k + 0.010 * math.sin(phase * 0.31 + k)
            head = (phase * speed + spark_offsets[k]
                    + 0.018 * math.sin(phase * 0.57 + spark_phases[k])) % 1.0
            d = _circ_distance(pos, head)
            falloff = _gauss(d, 0.016) * (0.20 + 0.12 * math.sin(phase * 1.13 + k))
            particle_r += 0.0 * falloff
            particle_g += 130.0 * falloff
            particle_b += 255.0 * falloff

        base_r = 3.0 + 2.0 * math.sin(pos * TAU + phase * 0.20)
        base_g = 10.0 + 4.0 * math.sin(pos * TAU * 1.7 + phase * 0.13)
        base_b = 24.0 + 8.0 * math.sin(pos * TAU * 0.9 + phase * 0.07)

        # A trace of the Jarvis base color keeps the WLED identity tied to the
        # active core while the thinking palette stays white/cyan.
        base_r += base.r * 0.035 * scale
        base_g += base.g * 0.035 * scale
        base_b += base.b * 0.035 * scale

        r = (base_r
             + core * 255.0 * intensity
             + glow * 125.0 * intensity
             + ring * 90.0 * intensity
             + core2 * 190.0 * intensity
             + glow2 * 90.0 * intensity
             + particle_r * intensity)
        g = (base_g
             + core * 255.0 * intensity
             + glow * 210.0 * intensity
             + ring * 120.0 * intensity
             + core2 * 230.0 * intensity
             + glow2 * 220.0 * intensity
             + particle_g * intensity)
        b = (base_b
             + core * 255.0 * intensity
             + glow * 245.0 * intensity
             + ring * 170.0 * intensity
             + core2 * 255.0 * intensity
             + glow2 * 255.0 * intensity
             + particle_b * intensity)

        frame.append(RGBColor(
            _clamp(r * scale), _clamp(g * scale), _clamp(b * scale)
        ))
    return frame


def _idle_frame(count: int, phase: float, base: RGBColor,
                scale: float) -> list[RGBColor]:
    """Slow reactor breathing with an occasional slow energy pulse."""
    n = max(1, count)
    breathe = 0.5 + 0.5 * math.sin(phase * TAU * 0.10)
    # Dark but never off: a deep blue/cyan base tinted by the core color.
    base_r = (3.0 + 4.0 * breathe) + base.r * 0.10 * scale
    base_g = (13.0 + 9.0 * breathe) + base.g * 0.10 * scale
    base_b = (32.0 + 16.0 * breathe) + base.b * 0.10 * scale

    # Occasional slow pulse; the surge envelope keeps it occasional rather
    # than a constant second animation.
    speed = 0.042
    center = (phase * speed) % 1.0
    surge = max(0.0, math.sin(phase * 0.075 + 1.15)) ** 10
    width = 0.105 + 0.018 * math.sin(phase * 0.31)
    intensity = 0.10 + 0.42 * surge
    center2 = (center + 0.5) % 1.0
    width2 = width * 1.4
    intensity2 = 0.04 + 0.14 * surge

    frame: list[RGBColor] = []
    for index in range(n):
        pos = _position(index, n)
        d1 = _circ_distance(pos, center)
        d2 = _circ_distance(pos, center2)
        core = _gauss(d1, width * 0.42)
        glow = _gauss(d1, width * 2.1)
        core2 = _gauss(d2, width2 * 0.55) * 0.65
        glow2 = _gauss(d2, width2 * 2.4) * 0.35

        # Very subtle spatial breathing/gradient across the strip.
        grad = 1.0 + 0.10 * math.sin(pos * TAU * 1.3 + phase * 0.21)

        r = (base_r * grad
             + core * 70.0 * intensity
             + glow * 35.0 * intensity
             + core2 * 90.0 * intensity2
             + glow2 * 45.0 * intensity2)
        g = (base_g * grad
             + core * 150.0 * intensity
             + glow * 120.0 * intensity
             + core2 * 210.0 * intensity2
             + glow2 * 190.0 * intensity2)
        b = (base_b * grad
             + core * 220.0 * intensity
             + glow * 245.0 * intensity
             + core2 * 255.0 * intensity2
             + glow2 * 255.0 * intensity2)

        frame.append(RGBColor(
            _clamp(r * scale), _clamp(g * scale), _clamp(b * scale)
        ))
    return frame


def _listening_frame(count: int, phase: float, base: RGBColor, scale: float,
                     mic: Optional[float]) -> list[RGBColor]:
    """Clear red listening pulse with dynamic level and a soft echo."""
    n = max(1, count)
    mic_factor = 1.0
    if mic is not None:
        mic_factor = 0.72 + 0.28 * max(0.0, min(1.0, float(mic)))
    speed = 0.42 + 0.16 * math.sin(phase * 3.1)
    center = (phase * speed) % 1.0
    width = 0.070 + 0.020 * math.sin(phase * 2.3)
    intensity = 0.62 + 0.38 * mic_factor

    # Echo slightly ahead, lower intensity; both move together.
    echo_center = (center + 0.16) % 1.0
    echo_width = width * 1.7
    echo_intensity = 0.22 + 0.25 * mic_factor

    # Dark red base, tinted by the core color at a low level.
    base_r = 16.0 + base.r * 0.12 * scale
    base_g = 1.0 + base.g * 0.06 * scale
    base_b = 1.0 + base.b * 0.06 * scale

    frame: list[RGBColor] = []
    for index in range(n):
        pos = _position(index, n)
        d1 = _circ_distance(pos, center)
        d2 = _circ_distance(pos, echo_center)
        core = _gauss(d1, width * 0.42)
        glow = _gauss(d1, width * 2.2)
        echo = _gauss(d2, echo_width * 0.55) * 0.75
        echo_glow = _gauss(d2, echo_width * 2.0) * 0.35

        r = (base_r
             + core * 255.0 * intensity
             + glow * 140.0 * intensity
             + echo * 220.0 * echo_intensity
             + echo_glow * 90.0 * echo_intensity)
        g = (base_g + core * 38.0 * intensity + glow * 22.0 * intensity
             + echo * 35.0 * echo_intensity)
        b = (base_b + core * 48.0 * intensity + glow * 30.0 * intensity
             + echo * 48.0 * echo_intensity)

        frame.append(RGBColor(
            _clamp(r * scale), _clamp(g * scale), _clamp(b * scale)
        ))
    return frame


def _speaking_frame(count: int, phase: float, audio: float, base: RGBColor,
                    scale: float, renderer: "WLEDEffectRenderer",
                    dt: Optional[float]) -> list[RGBColor]:
    """Audio-reactive speech ribbon with a smooth attack/release envelope."""
    n = max(1, count)
    target = max(0.0, min(1.0, float(audio)))
    if dt is None:
        dt = 1.0 / 60.0
    if target > renderer._speaker_level:
        factor = min(1.0, max(0.0, dt * 22.0))
    else:
        factor = min(1.0, max(0.0, dt * 6.0))
    renderer._speaker_level += (target - renderer._speaker_level) * factor
    level = renderer._speaker_level

    # A slow traveling crest plus two spatial harmonics.  The RMS scales the
    # whole response; the crest keeps speech dynamics visible without strobing.
    speed = 0.75 + 0.20 * math.sin(phase * 0.67)
    crest_center = (phase * speed) % 1.0
    crest_width = 0.13 + 0.035 * math.sin(phase * 1.1)
    base_r = 2.0 + base.r * 0.30 * scale
    base_g = 4.0 + base.g * 0.30 * scale
    base_b = 12.0 + base.b * 0.30 * scale

    frame: list[RGBColor] = []
    for index in range(n):
        pos = _position(index, n)
        crest = _gauss(_circ_distance(pos, crest_center), crest_width * 0.55)
        glow = _gauss(_circ_distance(pos, crest_center), crest_width * 2.4)
        wave = 0.5 + 0.5 * math.sin(pos * TAU * 1.6 - phase * 2.4)
        wave2 = 0.5 + 0.5 * math.sin(pos * TAU * 3.1 - phase * 3.7 + 1.2)
        # Speech dynamics: louder audio raises the ribbon and crest; the waves
        # keep the pattern alive even during short pauses.
        ribbon = (0.18 + 0.82 * level) * (0.35 + 0.65 * wave) * (
            0.55 + 0.45 * wave2
        )
        crest_intensity = (0.10 + 0.90 * level) * (0.45 + 0.55 * crest)

        r = (base_r + ribbon * 120.0 + crest * 230.0 * crest_intensity)
        g = (base_g + ribbon * 120.0 + crest * 245.0 * crest_intensity)
        b = (base_b + ribbon * 150.0 + crest * 255.0 * crest_intensity)

        frame.append(RGBColor(
            _clamp(r * scale), _clamp(g * scale), _clamp(b * scale)
        ))
    return frame


def _error_frame(count: int, phase: float, base: RGBColor,
                 scale: float) -> list[RGBColor]:
    """Controlled slow red warning scan, not an uncontrolled strobe."""
    n = max(1, count)
    speed = 0.085
    center = (phase * speed) % 1.0
    width = 0.165
    scan = 0.62 + 0.25 * math.sin(phase * TAU * 0.65)
    heartbeat = 0.88 + 0.12 * math.sin(phase * TAU * 1.7)

    # A second, dimmer counter-bar gives a deliberate warning pattern.
    center2 = (center + 0.5) % 1.0
    width2 = width * 1.15

    base_r = 24.0 + base.r * 0.20 * scale
    base_g = 1.0 + base.g * 0.08 * scale
    base_b = 1.0 + base.b * 0.08 * scale

    frame: list[RGBColor] = []
    for index in range(n):
        pos = _position(index, n)
        d1 = _circ_distance(pos, center)
        d2 = _circ_distance(pos, center2)
        core = _gauss(d1, width * 0.42)
        glow = _gauss(d1, width * 2.4)
        core2 = _gauss(d2, width2 * 0.55) * 0.55
        glow2 = _gauss(d2, width2 * 2.2) * 0.30

        r = (base_r
             + core * 255.0 * scan * heartbeat
             + glow * 130.0 * scan * heartbeat
             + core2 * 190.0 * scan * heartbeat
             + glow2 * 80.0 * scan * heartbeat)
        g = (base_g + core * 42.0 * scan * heartbeat
             + glow * 24.0 * scan * heartbeat
             + core2 * 55.0 * scan * heartbeat)
        b = (base_b + core * 55.0 * scan * heartbeat
             + glow * 32.0 * scan * heartbeat
             + core2 * 70.0 * scan * heartbeat)

        frame.append(RGBColor(
            _clamp(r * scale), _clamp(g * scale), _clamp(b * scale)
        ))
    return frame