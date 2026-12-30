"""Streaming transport, fallback and turn-timing tests.

These tests exercise the real SSE/tool-call assembly logic without a live
model, plus the reply engine's controlled fallback behaviour.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests

from jarvis.llm import openai_compatible
from jarvis.llm.backend import LLMServerError
from jarvis.llm.openai_compatible import OpenAICompatibleBackend
from jarvis.performance import PerformanceRecord
from jarvis.reply import engine as engine_mod
from jarvis.reply.engine import _should_stream_reply_turn
from jarvis.reply.prompts.model_variants import ModelSize, get_system_prompts


class _FakeStreamResponse:
    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        return iter(self._lines)


def _consume(backend, lines, on_token=None):
    return backend._consume_stream(
        _FakeStreamResponse(lines),
        time.monotonic() + 5.0,
        on_token,
        "test-model",
        "test-request",
    )


def _data(payload: str) -> bytes:
    return f"data: {payload}".encode("utf-8")


def _chunk(delta, finish=None):
    choice = {"delta": delta}
    if finish is not None:
        choice["finish_reason"] = finish
    return _data(json.dumps({"choices": [choice]}))


def test_stream_text_unicode_empty_and_invalid_chunks():
    backend = OpenAICompatibleBackend("http://localhost:1234/v1")
    lines = [
        _chunk({"content": "Hallo "}),
        _chunk({}),
        b"data: not-json",
        _chunk({"content": "Wörter 😊"}),
        _chunk({}, finish="stop"),
        _data(json.dumps({"usage": {"prompt_tokens": 11, "completion_tokens": 7}})),
        b"data: [DONE]",
    ]
    chunks = []
    result = _consume(backend, lines, chunks.append)

    assert chunks == ["Hallo ", "Wörter 😊"]
    assert result["message"]["content"] == "Hallo Wörter 😊"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"] == {"prompt_tokens": 11, "completion_tokens": 7}


def test_stream_assembles_tool_calls_by_index_and_arguments():
    backend = OpenAICompatibleBackend("http://localhost:1234/v1")
    lines = [
        _chunk({"tool_calls": [
            {"index": 0, "id": "call_1", "function": {"name": "getWeather"}}
        ]}),
        _chunk({"tool_calls": [
            {"index": 0, "function": {"arguments": '{"location":'}}
        ]}),
        _chunk({"tool_calls": [
            {"index": 0, "function": {"arguments": '"Berlin"}'}}
        ]}),
        _chunk({}, finish="tool_calls"),
        b"data: [DONE]",
    ]
    chunks = []
    result = _consume(backend, lines, chunks.append)

    assert chunks == []
    call = result["message"]["tool_calls"][0]
    assert call["id"] == "call_1"
    assert call["function"]["name"] == "getWeather"
    assert call["function"]["arguments"] == {"location": "Berlin"}


def test_stream_incomplete_tool_arguments_never_return_a_call():
    backend = OpenAICompatibleBackend("http://localhost:1234/v1")
    lines = [
        _chunk({"tool_calls": [
            {"index": 0, "id": "call_1", "function": {"name": "getWeather"}}
        ]}),
        _chunk({"tool_calls": [
            {"index": 0, "function": {"arguments": '{"location":'}}
        ]}),
        _chunk({}, finish="tool_calls"),
        b"data: [DONE]",
    ]
    with pytest.raises(LLMServerError) as exc:
        _consume(backend, lines)
    assert exc.value.error_type in {"incomplete_stream", "stream_partial"}


def test_stream_partial_disconnect_raises_partial_error():
    backend = OpenAICompatibleBackend("http://localhost:1234/v1")

    def lines():
        yield _chunk({"content": "Partial"})
        raise requests.exceptions.ConnectionError("drop")

    with pytest.raises(LLMServerError) as exc:
        _consume(backend, lines())
    assert exc.value.error_type == "stream_partial"


def test_chat_stream_http_error_raises_without_tokens():
    backend = OpenAICompatibleBackend("http://localhost:1234/v1")

    class _ErrorResponse:
        status_code = 400
        text = '{"error":{"message":"bad request"}}'

        def raise_for_status(self):
            raise requests.exceptions.HTTPError(response=self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    chunks = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(openai_compatible.http, "post", lambda *a, **k: _ErrorResponse())
        with pytest.raises(LLMServerError) as exc:
            backend.chat_stream(
                "test-model",
                [{"role": "user", "content": "Hello"}],
                timeout_sec=1,
                on_token=chunks.append,
            )
    assert exc.value.error_type == "http_400"
    assert chunks == []


def test_chat_stream_timeout_raises():
    backend = OpenAICompatibleBackend("http://localhost:1234/v1")

    def _timeout(*args, **kwargs):
        raise requests.exceptions.Timeout("timeout")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(openai_compatible.http, "post", _timeout)
        with pytest.raises(LLMServerError) as exc:
            backend.chat_stream(
                "test-model",
                [{"role": "user", "content": "Hello"}],
                timeout_sec=1,
            )
    assert exc.value.error_type == "timeout"


def _reply_only_config(mock_config):
    mock_config.llm_provider = "openai_compatible"
    mock_config.llm_chat_model = "lfm2.5-1.2b-instruct"
    return mock_config


def test_stream_retries_non_streaming_before_tokens(mock_config, db, dialogue_memory):
    _reply_only_config(mock_config)
    calls = []

    def fake_chat(**kwargs):
        if kwargs.get("stream_callback") is not None:
            calls.append("stream")
            raise RuntimeError("stream unavailable")
        calls.append("plain")
        return {"message": {"role": "assistant", "content": "Plain answer"}}

    perf = PerformanceRecord(persist=False)
    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat):
        reply = engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="Was ist ein Computer?",
            dialogue_memory=dialogue_memory,
            quiet=True,
            performance=perf,
            on_token=lambda chunk: None,
        )

    assert calls == ["stream", "plain"]
    assert reply == "Plain answer"
    assert perf.llm_partial is False


def test_stream_keeps_partial_output_and_flags_partial(mock_config, db, dialogue_memory):
    _reply_only_config(mock_config)
    calls = []

    def fake_chat(**kwargs):
        if kwargs.get("stream_callback") is not None:
            calls.append("stream")
            kwargs["stream_callback"]("Hallo ")
            kwargs["stream_callback"]("Welt")
            raise RuntimeError("stream dropped")
        calls.append("plain")
        return {"message": {"role": "assistant", "content": "SHOULD NOT APPEAR"}}

    perf = PerformanceRecord(persist=False)
    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat):
        reply = engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="Was ist ein Computer?",
            dialogue_memory=dialogue_memory,
            quiet=True,
            performance=perf,
            on_token=lambda chunk: None,
        )

    assert calls == ["stream"]
    assert reply == "Hallo Welt"
    assert perf.llm_partial is True


def test_streaming_requires_reply_only_without_tools_and_token():
    cfg = SimpleNamespace(llm_provider="openai_compatible")
    token = lambda chunk: None
    assert _should_stream_reply_turn(
        reply_only_no_tools=True, tools=None, on_token=token, cfg=cfg,
    )
    assert not _should_stream_reply_turn(
        reply_only_no_tools=True,
        tools=[{"type": "function"}],
        on_token=token,
        cfg=cfg,
    )
    assert not _should_stream_reply_turn(
        reply_only_no_tools=False, tools=None, on_token=token, cfg=cfg,
    )
    assert not _should_stream_reply_turn(
        reply_only_no_tools=True, tools=None, on_token=None, cfg=cfg,
    )
    assert not _should_stream_reply_turn(
        reply_only_no_tools=True,
        tools=None,
        on_token=token,
        cfg=SimpleNamespace(llm_provider="ollama"),
    )


def test_prompt_components_omit_tool_guidance_for_reply_turns():
    small = get_system_prompts(ModelSize.SMALL)
    with_tools = "\n\n".join(small.to_list(True))
    reply_only = "\n\n".join(small.to_list(False))

    assert "ACTION REQUESTS" in with_tools
    assert "You MUST call the right tool" in with_tools
    assert "ACTION REQUESTS" not in reply_only
    assert "You MUST call the right tool" not in reply_only
    # Persona/safety/voice/inference guidance remains.
    assert "Answer questions directly when you can" in reply_only


def test_reply_only_system_prompt_omits_tool_guidance(mock_config, db, dialogue_memory):
    _reply_only_config(mock_config)
    system_texts = []

    def fake_chat(**kwargs):
        for message in kwargs.get("messages", []):
            if message.get("role") == "system":
                system_texts.append(message.get("content", ""))
        if kwargs.get("stream_callback") is not None:
            kwargs["stream_callback"]("Direct answer")
            return {"message": {"role": "assistant", "content": "Direct answer"}}
        return {"message": {"role": "assistant", "content": "Direct answer"}}

    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat):
        reply = engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="Was ist ein Computer?",
            dialogue_memory=dialogue_memory,
            quiet=True,
            on_token=lambda chunk: None,
        )

    assert reply == "Direct answer"
    assert system_texts
    final_system = system_texts[-1]
    assert "ACTION REQUESTS" not in final_system
    assert "You MUST call the right tool" not in final_system
    assert "Answer questions directly when you can" in final_system