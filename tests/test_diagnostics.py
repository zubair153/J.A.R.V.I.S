"""Diagnostics must be honest, isolated and free of secrets in output."""

import json
from types import SimpleNamespace

import pytest

from jarvis import diagnostics


def _cfg(**overrides):
    base = {
        "llm_base_url": "http://localhost:1234/v1",
        "stt_engine": "vosk",
        "tts_engine": "home_assistant",
        "tts_home_assistant_url": "http://ha.local:8123",
        "home_assistant_url": "http://ha.local:8123",
        "home_assistant_token_file": "/tmp/jarvis-no-such-token",
        "rgb_host": "127.0.0.1",
        "rgb_port": 6742,
        "wled_enabled": False,
        "skills_enabled": False,
        "db_path": "/tmp/jarvis-no-such-db.sqlite",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_run_diagnostics_is_isolated_and_reports_overall():
    calls = []

    def ok(cfg, **kwargs):
        return diagnostics._result("ok", "ok", "fine", reachable=True, functional=True)

    def degraded(cfg, **kwargs):
        return diagnostics._result("degraded", "degraded", "half", reachable=True, functional=False)

    def broken(cfg, **kwargs):
        raise RuntimeError("boom")

    report = diagnostics.run_diagnostics(
        _cfg(),
        checks={"ok": ok, "degraded": degraded, "broken": broken},
    )
    assert report["overall"] == "error"
    by_name = {item["name"]: item for item in report["checks"]}
    assert by_name["ok"]["status"] == "ok"
    assert by_name["degraded"]["status"] == "degraded"
    assert by_name["broken"]["status"] == "error"
    assert "boom" in by_name["broken"]["detail"]
    assert all("latency_ms" in item for item in report["checks"])


def test_home_assistant_report_and_url_leave_token_out():
    token = "super-secret-token-value"
    captured = {}

    def fake_http(url, timeout, headers=None):
        captured["url"] = url
        captured["headers"] = headers or {}
        return 200, {}

    original = diagnostics._http_json
    diagnostics._http_json = fake_http
    try:
        import tempfile
        from pathlib import Path

        token_file = Path(tempfile.gettempdir()) / "jarvis-test-ha-token"
        token_file.write_text(token, encoding="utf-8")
        cfg = _cfg(
            home_assistant_url="http://ha.local:8123/?token=url-secret",
            home_assistant_token_file=str(token_file),
        )
        result = diagnostics.check_home_assistant(cfg, timeout=1.0)
        output = json.dumps(result, ensure_ascii=False)
        assert token not in output
        assert "url-secret" not in output
        assert "token=" not in captured["url"]
        assert captured["headers"].get("Authorization") == f"Bearer {token}"
        assert result["status"] == "ok"
    finally:
        diagnostics._http_json = original


def test_wled_check_is_honest_without_write():
    cfg = _cfg(
        wled_enabled=True,
        wled_host="192.168.178.23",
        wled_port=4048,
        wled_led_count=180,
        wled_fps=60.0,
    )
    result = diagnostics.check_wled(cfg, deep=False)
    assert result["status"] == "ok"
    assert "no acknowledgment" in result["detail"]
    assert "not confirmed" in result["detail"]


def test_memory_missing_database_is_degraded_not_crash():
    result = diagnostics.check_memory(_cfg(db_path="/tmp/definitely-missing-jarvis.db"))
    assert result["status"] == "degraded"
    assert "does not exist" in result["detail"]


def test_audio_checks_report_missing_portaudio_without_crash():
    # This environment intentionally lacks PortAudio; the check must return a
    # structured unavailable result rather than crashing the whole report.
    mic = diagnostics.check_microphone(_cfg())
    out = diagnostics.check_audio_output(_cfg())
    assert mic["status"] in {"unavailable", "degraded", "ok"}
    assert out["status"] in {"unavailable", "degraded", "ok"}
