import os
from pathlib import Path

from jarvis import autostart


def test_enable_disable_autostart(tmp_path, monkeypatch):
    monkeypatch.setattr(autostart, "_autostart_dir", lambda: tmp_path / "autostart")
    assert autostart.enable_autostart() is True
    path = tmp_path / "autostart" / "jarvis.desktop"
    assert path.exists()
    content = path.read_text()
    assert "Terminal=false" in content
    assert autostart.is_autostart_enabled() is True
    assert autostart.disable_autostart() is True
    assert not path.exists()


def test_apply_setting_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(autostart, "_autostart_dir", lambda: tmp_path / "autostart")
    autostart.apply_autostart_setting(True)
    autostart.apply_autostart_setting(True)
    assert len(list((tmp_path / "autostart").glob("*.desktop"))) == 1
    autostart.apply_autostart_setting(False)
    assert not (tmp_path / "autostart" / "jarvis.desktop").exists()
