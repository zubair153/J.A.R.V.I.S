"""Tests for the LM Studio headless server auto-start helpers."""

from unittest.mock import patch, MagicMock

from jarvis import lm_studio


def test_server_reachable_false():
    with patch("urllib.request.urlopen", side_effect=Exception("no")):
        assert lm_studio.server_reachable("http://127.0.0.1:9999/v1") is False


def test_server_reachable_true():
    class FakeResp:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    with patch("urllib.request.urlopen", return_value=FakeResp()):
        assert lm_studio.server_reachable("http://127.0.0.1:1234/v1") is True


def test_ensure_disabled():
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": False, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    ok, msg = lm_studio.ensure_lm_studio_server(cfg)
    assert ok is True
    assert msg == "disabled"


def test_ensure_already_running():
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": True, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    with patch("jarvis.lm_studio.server_reachable", return_value=True):
        ok, msg = lm_studio.ensure_lm_studio_server(cfg)
    assert ok is True
    assert msg == "already running"


def test_ensure_no_cli():
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": True, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    with patch("jarvis.lm_studio.server_reachable", return_value=False), patch("shutil.which", return_value=None):
        ok, msg = lm_studio.ensure_lm_studio_server(cfg)
    assert ok is False
    assert "CLI not found" in msg


def test_ensure_cli_available():
    """cli_available() returns True when lms is on PATH, False otherwise."""
    with patch("shutil.which", return_value="/usr/bin/lms"):
        assert lm_studio.cli_available() is True
    with patch("shutil.which", return_value=None):
        assert lm_studio.cli_available() is False


def test_start_headless_server_no_cli():
    with patch("shutil.which", return_value=None):
        ok, msg = lm_studio.start_headless_server(1234)
    assert ok is False
    assert "not found" in msg


def test_start_headless_server_success():
    mock_run = MagicMock()
    with patch("shutil.which", return_value="/usr/bin/lms"), \
         patch("subprocess.run", mock_run):
        ok, msg = lm_studio.start_headless_server(1234)
    assert ok is True
    assert msg == "start command issued"
    mock_run.assert_called_once_with(
        ["/usr/bin/lms", "server", "start", "--port", "1234"],
        stdout=__import__("subprocess").DEVNULL,
        stderr=__import__("subprocess").DEVNULL,
        timeout=10,
        check=False,
    )


def test_ensure_started():
    """Server not reachable, lms available, start succeeds, server becomes reachable."""
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": True, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    with patch("jarvis.lm_studio.server_reachable", side_effect=[False, True]), \
         patch("jarvis.lm_studio.shutil.which", return_value="/usr/bin/lms"), \
         patch("jarvis.lm_studio.subprocess.run"), \
         patch("jarvis.lm_studio.time.sleep"):
        ok, msg = lm_studio.ensure_lm_studio_server(cfg, timeout_sec=5.0)
    assert ok is True
    assert msg == "started"


def test_ensure_start_fails():
    """lms available but subprocess.run raises an exception."""
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": True, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    with patch("jarvis.lm_studio.server_reachable", return_value=False), \
         patch("jarvis.lm_studio.shutil.which", return_value="/usr/bin/lms"), \
         patch("jarvis.lm_studio.subprocess.run", side_effect=OSError("no such file")):
        ok, msg = lm_studio.ensure_lm_studio_server(cfg)
    assert ok is False
    assert "failed to start LM Studio server" in msg


def test_ensure_timeout():
    """lms available, start issued, but server never becomes reachable."""
    cfg = type("Cfg", (), {"lm_studio_auto_start_server": True, "llm_base_url": "http://127.0.0.1:1234/v1"})()
    with patch("jarvis.lm_studio.server_reachable", return_value=False), \
         patch("jarvis.lm_studio.shutil.which", return_value="/usr/bin/lms"), \
         patch("jarvis.lm_studio.subprocess.run"), \
         patch("jarvis.lm_studio.time.sleep"), \
         patch("jarvis.lm_studio.time.monotonic", side_effect=[0.0, 100.0]):
        ok, msg = lm_studio.ensure_lm_studio_server(cfg, timeout_sec=5.0)
    assert ok is False
    assert "did not become reachable" in msg
