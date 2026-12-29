"""Global Jarvis Energy Core voice HUD.

The HUD reuses the original ReaktorCoreWidget from the Jarvis Core screen
(EnergyCoreWindow). It does not
contain a second core renderer: the same widget class, theme configuration,
paint logic and animation timer are used. The overlay is a transparent,
top-level desktop surface; the Energy Core itself is 65% of the target monitor
height, square, uniformly scaled and centered.

The desktop app normally drives this widget through a standalone overlay
process (see voice_hud_overlay.py). The in-process VoiceHUD remains available
for tests and local debugging, but production uses the IPC overlay so the HUD
does not depend on the main Jarvis window.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QWidget

from desktop_app.reaktor_core_widget import ReaktorCoreWidget


CORE_SIZE_PERCENT = 65


def _screen_by_name(name: Optional[str]) -> Optional[object]:
    if not name:
        return None
    for screen in QGuiApplication.screens():
        if screen.name() == name:
            return screen
    return None


class VoiceHUD(QWidget):
    """Transparent full-screen overlay hosting the original AICoreWidget."""

    def __init__(self, parent: Optional[QWidget] = None, size_percent: int = CORE_SIZE_PERCENT,
                 display_mode: str = "always_large", small_position: str = "bottom_right"):
        super().__init__(parent)
        self._size_percent = max(1, min(100, int(size_percent)))
        self._display_mode = str(display_mode or "always_large")
        self._small_position = str(small_position or "bottom_right")
        self._theme: Optional[str] = None
        self._screen = None
        self._state = "HIDDEN"
        self._base_side = 0
        self._target_x = self._target_y = self._target_side = 0
        self._current_x = self._current_y = self._current_side = 0
        self._anim_from = (0, 0, 0)
        self._anim_to = (0, 0, 0)
        self._anim_start = 0.0
        self._anim_duration = 0.5
        self._animating = False
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._tick_animation)
        # On Wayland the overlay shows the transparent surface first and sets
        # this False until the native layer-shell helper has attached. The
        # core stays hidden so no ordinary-window frame with the core is shown.
        self._layer_ready = True
        # True transparent/click-through integration. On Wayland the overlay
        # asks the native layer-shell surface for an empty input region and
        # keyboard-interactivity None; on X11 the window flags above provide
        # click-through. The core never paints a background.
        self._click_through = False
        # Short-lived timer that hides after a fade-out completes.
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(400)
        self._hide_timer.timeout.connect(self._finish_hide)

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # Original Energy Core implementation from the Jarvis Core screen
        # (EnergyCoreWindow). ReaktorCoreWidget renders the current Energy
        # Core with all its themes, styles and animations.
        self._core = ReaktorCoreWidget(core_theme="classic_amber")
        self._core.setParent(self)
        # The overlay owns the size; the dashboard's minimum is irrelevant here.
        self.core.setMinimumSize(0, 0)
        self.core.setSizePolicy(self.core.sizePolicy().Policy.Ignored,
                               self.core.sizePolicy().Policy.Ignored)

    # -- public API ---------------------------------------------------------

    @property
    def core(self) -> ReaktorCoreWidget:
        return self._core

    @property
    def state(self) -> str:
        return self._state

    @property
    def screen(self):
        return self._screen

    def set_core_theme(self, theme: Optional[str]) -> None:
        if not theme:
            return
        self._theme = theme
        self.core.apply_core_theme(theme)
        if self.isVisible():
            self.core.update()

    def set_size_percent(self, percent: int) -> None:
        self._size_percent = max(1, min(100, int(percent)))
        if self.isVisible():
            self._layout_core()

    def set_display_mode(self, mode: str, position: Optional[str] = None) -> None:
        self._display_mode = str(mode or "always_large")
        if position is not None:
            self._small_position = str(position)
        if self.isVisible():
            self._update_target_geometry(animate=True)

    def set_small_position(self, position: str) -> None:
        self._small_position = str(position or "bottom_right")
        if self.isVisible():
            self._update_target_geometry(animate=True)

    def _apply_geometry(self, screen) -> None:
        self._screen = screen
        self.setGeometry(screen.availableGeometry())
        self._layout_core()
        self._update_target_geometry(animate=False)

    def _target_core_geometry(self) -> tuple[int, int, int]:
        lr = self.rect()
        if lr.width() <= 0 or lr.height() <= 0:
            return 0, 0, 1
        side = int(lr.height() * self._size_percent / 100.0)
        side = max(1, min(side, lr.width()))
        self._base_side = side
        small = max(64, int(round(side * 0.35)))
        mode = self._display_mode
        if mode == "always_small":
            use_small = True
        elif mode == "small_while_thinking" and self._state in ("PROCESSING", "THINKING"):
            use_small = True
        else:
            use_small = False
        target_side = small if use_small else side
        margin = max(40, 96)
        if use_small and self._small_position == "bottom_left":
            x = margin
        elif use_small:
            x = max(0, lr.width() - margin - target_side)
        else:
            x = max(0, (lr.width() - target_side) // 2)
        y = (max(0, (lr.height() - target_side) // 2) if not use_small
             else max(0, lr.height() - margin - target_side))
        return int(x), int(y), int(target_side)

    def _update_target_geometry(self, animate: bool = True) -> None:
        tx, ty, ts = self._target_core_geometry()
        if (tx, ty, ts) == (self._target_x, self._target_y, self._target_side):
            if not animate:
                self._apply_core_geometry()
            return
        if animate and self._current_side > 0:
            self._anim_from = (self._current_x, self._current_y, self._current_side)
            self._anim_to = (tx, ty, ts)
            import time
            self._anim_start = time.monotonic()
            self._animating = True
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            self._current_x, self._current_y, self._current_side = tx, ty, ts
            self._animating = False
        self._target_x, self._target_y, self._target_side = tx, ty, ts
        if not animate:
            self._apply_core_geometry()

    def _tick_animation(self) -> None:
        if not self._animating:
            self._anim_timer.stop()
            return
        import time
        t = min(1.0, (time.monotonic() - self._anim_start) / self._anim_duration)
        eased = t * t * (3.0 - 2.0 * t)
        fx, fy, fs = self._anim_from
        tx, ty, ts = self._anim_to
        self._current_x = int(round(fx + (tx - fx) * eased))
        self._current_y = int(round(fy + (ty - fy) * eased))
        self._current_side = max(1, int(round(fs + (ts - fs) * eased)))
        self._apply_core_geometry()
        if t >= 1.0:
            self._animating = False
            self._current_x, self._current_y, self._current_side = tx, ty, ts
            self._apply_core_geometry()
            self._anim_timer.stop()

    def _apply_core_geometry(self) -> None:
        if self._current_side <= 0:
            tx, ty, ts = self._target_core_geometry()
            self._current_x, self._current_y, self._current_side = tx, ty, ts
        self.core.setFixedSize(self._current_side, self._current_side)
        self.core.move(self._current_x, self._current_y)

    def prepare_screen(self, screen=None) -> None:
        """Apply the target screen/geometry without showing the overlay."""
        if isinstance(screen, str):
            screen = _screen_by_name(screen)
        if screen is None:
            screen = self._current_screen()
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        self._apply_geometry(screen)

    def show_for_screen(self, screen=None, show_core: bool = True) -> None:
        if isinstance(screen, str):
            screen = _screen_by_name(screen)
        if screen is None:
            screen = self._current_screen()
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        self._apply_geometry(screen)
        tx, ty, ts = self._target_core_geometry()
        self._target_x, self._target_y, self._target_side = tx, ty, ts
        self._current_x, self._current_y, self._current_side = tx, ty, ts
        self._apply_core_geometry()
        self.show()
        if not self._layer_ready:
            # Keep the transparent surface only; no core before layer attach.
            self.core.hide()
        elif show_core:
            # Original core starts its animation timer in showEvent; a child
            # of a visible overlay must be shown explicitly so the core
            # animates. On Wayland the core is shown only after layer-shell
            # attachment to avoid an ordinary-window frame.
            self.core.show()
            # Phase 70.1: smooth fade-in (the original reactor art is
            # untouched; only the widget opacity eases from 0 to 1).
            self.core.set_visibility_opacity(1.0, duration_ms=220)
        # Raise without activating; the window flags also prevent focus theft.
        self.raise_()

    def set_wayland_layer_ready(self, ready: bool) -> None:
        """Gate the core behind layer-shell attachment on Wayland."""
        self._layer_ready = bool(ready)
        if not self._layer_ready:
            self.core.hide()
        elif self.isVisible() and self._state not in ("HIDDEN", "ERROR"):
            self.core.show()

    def show_for_current_screen(self) -> None:
        from PyQt6.QtGui import QCursor

        point = QCursor.pos()
        screen = None
        try:
            screen = QGuiApplication.screenAt(point)
        except Exception:
            screen = None
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        self.show_for_screen(screen)

    def enable_wayland_click_through(self) -> None:
        """Apply true click-through after layer-shell attachment."""
        self.set_click_through(True)

    def set_click_through(self, enabled: bool) -> None:
        """Enable true click-through on Wayland via an empty input region.

        LayerShellQt does not expose an input-region API, so the native helper
        is extended to call wl_surface.set_input_region with an empty region
        after the layer surface is created. On X11 the window flag
        WindowTransparentForInput already passes clicks through.
        """
        self._click_through = bool(enabled)
        try:
            from desktop_app.voice_hud_wayland import set_input_region_empty

            if enabled:
                set_input_region_empty(self.windowHandle())
        except Exception:
            # Keep the Qt input-transparent flag as the baseline; the native
            # region is an additional guarantee on Wayland.
            pass
        self.update()

    def set_state(self, state: str) -> None:
        state = str(state).upper()
        if state == "HIDDEN":
            self._hide()
            return
        if state == "ERROR":
            # Errors are cleaned up by hiding the overlay; the voice pipeline
            # owns the error details.
            self._hide()
            return
        # Any new voice state cancels a pending fade-out and shows the core.
        self.core.set_visibility_opacity(1.0, duration_ms=120)

        self._state = state
        self.core.set_error(False)
        if state == "PREVIEW":
            self.core.clear_hud_state()
        else:
            self.core.set_hud_state(state)
        if not self._layer_ready:
            # Wayland before layer attachment: keep the transparent surface
            # available but do not show the core yet.
            if not self.isVisible():
                self.show_for_screen(self._screen, show_core=False)
            return
        if not self.isVisible() or not self.core.isVisible():
            self.show_for_screen(self._screen)
        else:
            self._update_target_geometry(animate=True)

    def shutdown(self) -> None:
        self._hide_now()

    # -- internals -----------------------------------------------------------

    def _current_screen(self):
        from PyQt6.QtGui import QCursor

        try:
            return QGuiApplication.screenAt(QCursor.pos())
        except Exception:
            return QGuiApplication.primaryScreen()

    def _hide(self) -> None:
        self._state = "HIDDEN"
        self.core.set_error(False)
        self.core.clear_hud_state()
        # Fade the core opacity out, then hide after a short grace period so
        # the disappearance is smooth. The timer lives on the overlay (not
        # the core), so hiding is deterministic.
        self.core.set_visibility_opacity(0.0, duration_ms=160)
        if not self._hide_timer.isActive():
            self._hide_timer.start()

    def _hide_now(self) -> None:
        """Hide immediately without the fade (used by shutdown/tests)."""
        self.core.set_visibility_opacity(1.0)
        self._finish_hide()

    def _finish_hide(self) -> None:
        # Hide the overlay. The reactor core is a child of the overlay and
        # hides with it; with WA_TranslucentBackground there is no rectangular
        # background, so the disappearance is clean.
        self._hide_timer.stop()
        try:
            self.core.set_visibility_opacity(1.0)
        except Exception:
            pass
        self.hide()

    def hide(self) -> None:
        """Hide the overlay (used by shutdown/tests and fade completion).

        Restores the core to full opacity so the next F9 press fades in from
        1.0, not from a stale 0 value.
        """
        try:
            self.core.set_visibility_opacity(1.0)
        except Exception:
            pass
        super().hide()

    def _layout_core(self) -> None:
        self._update_target_geometry(animate=False)