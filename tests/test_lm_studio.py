from unittest.mock import patch, MagicMock

from jarvis import lm_studio


def test_server_reachable_false():
    with patch("urllib.request.urlopen", side_effect=Exception("no")):
        assert lm_studio.server_reachable("http://127.0.0.1:9999/v1") is False


def test_ensure_disabled():
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": False, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    ok, msg = lm_studio.ensure_lm_studio_server(cfg)
    assert ok is True
    assert msg == "disabled"


def test_ensure_no_cli():
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": True, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    with patch("jarvis.lm_studio.server_reachable", return_value=False), patch("shutil.which", return_value=None):
        ok, msg = lm_studio.ensure_lm_studio_server(cfg)
    assert ok is False
    assert "lms CLI not found" in msg
