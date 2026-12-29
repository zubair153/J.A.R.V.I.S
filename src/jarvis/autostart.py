"""Linux (XDG) autostart helpers for Jarvis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _autostart_dir() -> Path:
    return Path.home() / ".config" / "autostart"


def _desktop_path() -> Path:
    return _autostart_dir() / "jarvis.desktop"


def _python_executable() -> str:
    root = _project_root()
    venv_python = root / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    return "python3"


def is_autostart_enabled() -> bool:
    return _desktop_path().exists()


def enable_autostart() -> bool:
    root = _project_root()
    _autostart_dir().mkdir(parents=True, exist_ok=True)
    python = _python_executable()
    exec_line = (
        f'/bin/bash -c \'cd "{root}" && '
        f'PYTHONPATH="{root / "src"}" JARVIS_VOICE_HUD_BACKEND=kwin '
        f'"{python}" -m desktop_app\''
    )
    content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Jarvis\n"
        "Comment=Jarvis personal AI assistant\n"
        f"Exec={exec_line}\n"
        "Terminal=false\n"
        "X-GNOME-Autostart-enabled=true\n"
    )
    _desktop_path().write_text(content, encoding="utf-8")
    return True


def disable_autostart() -> bool:
    path = _desktop_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return True


def apply_autostart_setting(enabled: bool) -> bool:
    if enabled:
        return enable_autostart()
    return disable_autostart()
