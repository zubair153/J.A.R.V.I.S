"""A tool failure must never be reported as a successful action."""

from types import SimpleNamespace

from jarvis.memory.conversation import DialogueMemory
from jarvis.reply import engine
from jarvis.tools.types import ToolExecutionResult


def _cfg():
    from jarvis.config import get_default_config

    return SimpleNamespace(**get_default_config())


def _install(monkeypatch, result):
    calls = []

    def fake_tool(**kwargs):
        calls.append((kwargs.get("tool_name"), kwargs.get("tool_args") or {}))
        return result

    import jarvis.tools.registry as registry

    monkeypatch.setattr(engine, "run_tool_with_retries", fake_tool)
    monkeypatch.setattr(registry, "run_tool_with_retries", fake_tool)

    def forbidden_chat(*args, **kwargs):
        raise AssertionError("LLM must not run for a deterministic tool")

    monkeypatch.setattr(engine, "chat_with_messages", forbidden_chat)
    return calls


def test_failed_tool_uses_error_not_success_reply(monkeypatch):
    calls = _install(
        monkeypatch,
        ToolExecutionResult(
            False,
            reply_text="Firefox ist geöffnet.",
            error_message="Launch failed: no browser available",
        ),
    )
    reply = engine.run_reply_engine(
        db=None, cfg=_cfg(), tts=None, text="Öffne Firefox",
        dialogue_memory=DialogueMemory(), language="de", quiet=True,
    )
    assert "Launch failed" in reply
    assert "geöffnet" not in reply
    assert calls and calls[0][0] == "launchApp"


def test_failed_tool_without_error_does_not_claim_success(monkeypatch):
    _install(
        monkeypatch,
        ToolExecutionResult(False, reply_text="Erfolgreich ausgeführt."),
    )
    reply = engine.run_reply_engine(
        db=None, cfg=_cfg(), tts=None, text="Öffne Firefox",
        dialogue_memory=DialogueMemory(), language="de", quiet=True,
    )
    assert "Erfolgreich" not in reply
    assert "nicht ausgeführt" in reply


def test_successful_tool_still_returns_its_reply(monkeypatch):
    _install(
        monkeypatch,
        ToolExecutionResult(True, reply_text="Firefox wurde gestartet."),
    )
    reply = engine.run_reply_engine(
        db=None, cfg=_cfg(), tts=None, text="Öffne Firefox",
        dialogue_memory=DialogueMemory(), language="de", quiet=True,
    )
    assert reply == "Firefox wurde gestartet."
