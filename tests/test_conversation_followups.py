"""Conversation-follow-up regression tests: browser context and safe tools."""

from types import SimpleNamespace

import pytest

from jarvis.memory.conversation import DialogueMemory
from jarvis.reply import engine
from jarvis.tools.types import ToolExecutionResult


def _cfg():
    from jarvis.config import get_default_config

    return SimpleNamespace(**get_default_config())


def _install_fake_tools(monkeypatch, calls, chat_calls):
    def fake_tool(**kwargs):
        calls.append((kwargs.get("tool_name"), kwargs.get("tool_args") or {}))
        name = kwargs.get("tool_name")
        if name == "launchApp":
            return ToolExecutionResult(True, "Firefox gestartet.")
        if name == "openBrowserUrl":
            return ToolExecutionResult(
                True, f"Opened {kwargs.get('tool_args', {}).get('url')}."
            )
        return ToolExecutionResult(True, "done")

    def fake_chat(*args, **kwargs):
        chat_calls.append(kwargs)
        return {"message": {"content": "Normale Antwort."}}

    import jarvis.tools.registry as registry

    monkeypatch.setattr(engine, "run_tool_with_retries", fake_tool)
    monkeypatch.setattr(registry, "run_tool_with_retries", fake_tool)
    monkeypatch.setattr(engine, "chat_with_messages", fake_chat)


def test_browser_followup_opens_youtube_in_browser(monkeypatch):
    calls, chat_calls = [], []
    _install_fake_tools(monkeypatch, calls, chat_calls)
    memory = DialogueMemory()
    cfg = _cfg()

    first = engine.run_reply_engine(
        db=None, cfg=cfg, tts=None, text="Öffne Firefox",
        dialogue_memory=memory, language="de", quiet=True,
    )
    assert "Firefox" in first
    assert any(name == "launchApp" for name, _ in calls)

    calls.clear()
    chat_calls.clear()
    second = engine.run_reply_engine(
        db=None, cfg=cfg, tts=None, text="Und jetzt YouTube",
        dialogue_memory=memory, language="de", quiet=True,
    )
    assert "youtube.com" in second
    assert ("openBrowserUrl", {"url": "https://www.youtube.com"}) in calls
    assert chat_calls == []


def test_browser_followup_requires_previous_browser_context(monkeypatch):
    calls, chat_calls = [], []
    _install_fake_tools(monkeypatch, calls, chat_calls)
    memory = DialogueMemory()
    cfg = _cfg()

    engine.run_reply_engine(
        db=None, cfg=cfg, tts=None, text="Öffne Terminal",
        dialogue_memory=memory, language="de", quiet=True,
    )
    calls.clear()
    engine.run_reply_engine(
        db=None, cfg=cfg, tts=None, text="Und jetzt YouTube",
        dialogue_memory=memory, language="de", quiet=True,
    )
    assert not any(name == "openBrowserUrl" for name, _ in calls)


def test_open_browser_url_maps_sites_and_rejects_non_http(monkeypatch):
    from jarvis.tools.builtin.system_tools import OpenBrowserUrlTool

    opened = []

    def fake_popen(command, **kwargs):
        opened.append(command)
        return SimpleNamespace()

    monkeypatch.setattr(
        "jarvis.tools.builtin.system_tools.subprocess.Popen", fake_popen
    )
    tool = OpenBrowserUrlTool()
    context = SimpleNamespace(language="de")

    result = tool.run({"url": "YouTube"}, context)
    assert result.success is True
    assert opened[-1] == ["xdg-open", "https://www.youtube.com"]

    for bad in ("javascript:alert(1)", "file:///etc/passwd", "data:text/html,x"):
        before = len(opened)
        result = tool.run({"url": bad}, context)
        assert result.success is False
        assert len(opened) == before


def test_app_catalog_ambiguity_is_not_guessed(monkeypatch):
    import jarvis.app_catalog as app_catalog

    fake_catalog = {
        "code editor": app_catalog.AppInfo(
            key="code editor", name="Code Editor", executable="code-editor"
        ),
        "code editors": app_catalog.AppInfo(
            key="code editors", name="Code Editors", executable="code-editors"
        ),
    }
    monkeypatch.setattr(app_catalog, "build_catalog", lambda: fake_catalog)
    app, error = app_catalog.resolve_app("code editore")
    assert app is None
    assert error == "ambiguous"


def test_ambiguous_app_error_is_not_reported_as_launch(monkeypatch, mock_config):
    calls = []

    def fake_tool(**kwargs):
        calls.append((kwargs.get("tool_name"), kwargs.get("tool_args") or {}))
        return ToolExecutionResult(
            False,
            reply_text="Firefox gestartet.",
            error_message="Mehrere Anwendungen passen zu „code“; bitte spezifisch angeben.",
        )

    import jarvis.tools.registry as registry

    monkeypatch.setattr(engine, "run_tool_with_retries", fake_tool)
    monkeypatch.setattr(registry, "run_tool_with_retries", fake_tool)
    reply = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="Öffne code",
        dialogue_memory=DialogueMemory(),
        language="de",
        quiet=True,
    )
    assert "Mehrere Anwendungen" in reply
    assert "gestartet" not in reply.lower()
    assert calls and calls[0][0] == "launchApp"
