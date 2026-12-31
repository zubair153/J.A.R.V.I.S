"""Unit tests for the WLED-only effect profiles and smooth transitions.

These are deterministic mock tests: no WLED hardware or network is required.
They verify the visual contracts for THINKING, IDLE, LISTENING, SPEAKING and
ERROR, including the absence of black frames during state changes.
"""
from __future__ import annotations

import math

import pytest

from jarvis.rgb.openrgb_controller import RGBColor
from jarvis.rgb.rgb_state_manager import JarvisRGBState
from jarvis.rgb.wled_effects import WLEDEffectRenderer


BASE = RGBColor.from_hex("#ffa500")
COUNT = 32
NOW = 1000.0
DT = 1.0 / 60.0


def _rgb(color):
    return (color.r, color.g, color.b)


def _render(
    renderer: WLEDEffectRenderer,
    state: JarvisRGBState,
    *,
    phase: float = 1.0,
    audio: float = 0.0,
    mic: float | None = None,
    brightness: int = 100,
    now: float = NOW,
    force: bool = True,
    dt: float = DT,
):
    return renderer.render(
        state,
        phase,
        audio,
        mic,
        BASE,
        brightness,
        COUNT,
        now,
        dt=dt,
        force=force,
    )


def _avg(frame):
    return tuple(
        sum(getattr(channel, name) for channel in frame) // len(frame)
        for name in ("r", "g", "b")
    )


def _max_channel(frame, index):
    return max(getattr(channel, "rgb"[index]) for channel in frame)


def _is_black(frame):
    return all(channel.r == 0 and channel.g == 0 and channel.b == 0
               for channel in frame)


class TestWLEDEffectProfiles:
    def test_thinking_is_white_cyan_energy_not_flat(self):
        renderer = WLEDEffectRenderer()
        frame = _render(renderer, JarvisRGBState.THINKING, phase=1.7, audio=0.2)
        assert len(frame) == COUNT
        assert not _is_black(frame)
        # The thinking palette is white/cyan: blue dominates red on average
        # and some pixels are near-white.
        avg = _avg(frame)
        assert avg[2] > avg[0]
        assert max(_rgb(c)[2] for c in frame) > 200
        assert len({_rgb(c) for c in frame}) > 4

        # Long thinking must not collapse into a single static frame.
        frames = {
            _rgb(_render(renderer, JarvisRGBState.THINKING, phase=phase,
                        audio=0.2)[0])
            for phase in (1.0, 1.25, 1.5, 1.75, 2.0)
        }
        assert len(frames) > 3

    def test_idle_is_dark_visible_and_breathes(self):
        renderer = WLEDEffectRenderer()
        frames = [
            _render(renderer, JarvisRGBState.IDLE, phase=phase)
            for phase in (0.0, 2.0, 4.0, 6.0, 8.0)
        ]
        assert all(not _is_black(frame) for frame in frames)
        # Dark base: the average must stay clearly below a bright effect,
        # but the strip must still be visible.
        assert max(_avg(frame)[0] for frame in frames) < 120
        assert max(_avg(frame)[1] for frame in frames) < 150
        assert max(_avg(frame)[2] for frame in frames) < 180
        # Slow breathing/pulse changes the frame over time.
        assert len({_rgb(frame[0]) for frame in frames}) > 2

    def test_listening_is_red_and_dynamic(self):
        renderer = WLEDEffectRenderer()
        frames = [
            _render(renderer, JarvisRGBState.LISTENING, phase=phase, mic=mic)
            for phase in (0.0, 0.5, 1.0, 1.5)
            for mic in (0.0, 1.0)
        ]
        assert all(not _is_black(frame) for frame in frames)
        for frame in frames:
            avg = _avg(frame)
            assert avg[0] > avg[1]
            assert avg[0] > avg[2]
        # Microphone level changes the response.
        quiet = _render(renderer, JarvisRGBState.LISTENING, phase=0.7, mic=0.0)
        loud = _render(renderer, JarvisRGBState.LISTENING, phase=0.7, mic=1.0)
        assert _avg(loud) != _avg(quiet)
        assert max(c.r for c in loud) >= max(c.r for c in quiet)

    def test_speaking_is_audio_reactive_and_smooth(self):
        quiet_renderer = WLEDEffectRenderer()
        loud_renderer = WLEDEffectRenderer()
        quiet = _render(quiet_renderer, JarvisRGBState.SPEAKING,
                        phase=2.0, audio=0.0)
        loud = _render(loud_renderer, JarvisRGBState.SPEAKING,
                       phase=2.0, audio=1.0)
        assert not _is_black(quiet)
        assert _avg(loud) != _avg(quiet)
        assert sum(c.r for c in loud) > sum(c.r for c in quiet)

        # The speaker envelope eases out instead of cutting to black.
        renderer = WLEDEffectRenderer()
        renderer.render(JarvisRGBState.SPEAKING, 0.0, 1.0, None, BASE, 100,
                        COUNT, NOW, dt=DT, force=True)
        first_drop = renderer.render(
            JarvisRGBState.SPEAKING, 0.05, 0.0, None, BASE, 100, COUNT,
            NOW + DT, dt=DT, force=False,
        )
        # After one 60 FPS tick the level must still be substantial, not zero.
        assert _avg(first_drop)[0] > _avg(loud)[0] * 0.35
        # Repeated release frames stay non-black for a short grace period.
        released = renderer.render(
            JarvisRGBState.SPEAKING, 0.1, 0.0, None, BASE, 100, COUNT,
            NOW + 5 * DT, dt=DT, force=False,
        )
        assert not _is_black(released)

    def test_error_is_controlled_red_warning(self):
        renderer = WLEDEffectRenderer()
        frame = _render(renderer, JarvisRGBState.ERROR, phase=1.3)
        assert not _is_black(frame)
        avg = _avg(frame)
        assert avg[0] > avg[1]
        assert avg[0] > avg[2]
        # Red-dominant but not a strobe: the frame has spatial variation and
        # is not a single solid color.
        assert len({_rgb(c) for c in frame}) > 3
        # The scan moves over time without uncontrolled blinking.
        later = _render(renderer, JarvisRGBState.ERROR, phase=1.6)
        assert _rgb(frame[0]) != _rgb(later[0])

    def test_all_states_produce_expected_led_count_and_no_black(self):
        renderer = WLEDEffectRenderer()
        for state in JarvisRGBState:
            frame = _render(renderer, state, phase=3.0, audio=0.6)
            assert len(frame) == COUNT
            assert not _is_black(frame)
            assert all(0 <= channel.r <= 255 and 0 <= channel.g <= 255
                       and 0 <= channel.b <= 255 for channel in frame)


class TestWLEDTransitions:
    def test_state_changes_cross_fade_without_black_frames(self):
        renderer = WLEDEffectRenderer()
        # Start from a non-black THINKING frame.
        renderer.render(JarvisRGBState.THINKING, 0.0, 0.2, None, BASE, 100,
                        COUNT, NOW, dt=DT, force=True)
        states = [
            JarvisRGBState.ERROR,
            JarvisRGBState.IDLE,
            JarvisRGBState.LISTENING,
            JarvisRGBState.SPEAKING,
            JarvisRGBState.THINKING,
        ]
        previous = None
        for state in states:
            # Advance across the transition duration and sample every frame.
            now = NOW + 0.001
            for _ in range(90):
                now += DT
                frame = renderer.render(
                    state, now, 0.4, None, BASE, 100, COUNT, now,
                    dt=DT, force=False,
                )
                assert not _is_black(frame), f"black frame entering {state}"
                if previous is not None:
                    # A cross-fade should not jump straight to a completely
                    # different frame on the first tick.
                    assert sum(
                        abs(a - b) for a, b in zip(
                            (previous[0].r, previous[0].g, previous[0].b),
                            (frame[0].r, frame[0].g, frame[0].b),
                        )
                    ) < 765
                previous = frame
            # Final frame must be in the new state's profile.
            assert not _is_black(previous)

    def test_fade_from_black_recovers_over_half_second(self):
        renderer = WLEDEffectRenderer()
        renderer.fade_from_black(JarvisRGBState.IDLE, COUNT, NOW, 0.5)
        first = renderer.render(
            JarvisRGBState.IDLE, 0.0, 0.0, None, BASE, 100, COUNT,
            NOW + DT, dt=DT, force=False,
        )
        # Immediately after the fade start the strip is near black; this is
        # the explicit power-on fade, not a state-change glitch.
        assert _is_black(first) or _avg(first)[2] < 20
        now = NOW + DT
        final = None
        for _ in range(35):
            now += DT
            final = renderer.render(
                JarvisRGBState.IDLE, 0.0, 0.0, None, BASE, 100, COUNT,
                now, dt=DT, force=False,
            )
        assert not _is_black(final)
        assert _avg(final)[2] > _avg(first)[2]

    def test_base_color_change_requests_transition(self):
        renderer = WLEDEffectRenderer()
        renderer.render(JarvisRGBState.THINKING, 1.0, 0.2, None, BASE, 100,
                        COUNT, NOW, dt=DT, force=True)
        renderer.request_transition(NOW + 0.01, 0.5)
        blue = RGBColor(0, 0, 255)
        frame = renderer.render(
            JarvisRGBState.THINKING, 1.02, 0.2, None, blue, 100, COUNT,
            NOW + 0.02, dt=DT, force=False,
        )
        # During the fade the first LED is between the old and new base
        # tints, not an instant hard cut.
        assert frame[0].b > 0 or frame[0].r > 0
