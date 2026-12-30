"""Streaming UI tests for incremental chat display and single-row updates."""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.unit


def _window(monkeypatch):
    monkeypatch.setattr('desktop_app.chat_window.get_hot_window_messages', lambda: [])
    from desktop_app.chat_window import ChatWindow
    return ChatWindow()


def test_streaming_tokens_update_one_row_and_complete_finalizes(qapp, monkeypatch):
    win = _window(monkeypatch)
    try:
        win._on_start("question")
        win._on_token("Hallo ")
        win._on_token("Wörter 😊")

        assistant = [m for m in win._messages if m["kind"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["text"] == "Hallo Wörter 😊"

        win._on_complete("Hallo Wörter 😊")
        assistant = [m for m in win._messages if m["kind"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["text"] == "Hallo Wörter 😊"
    finally:
        win.close()


def test_non_streaming_complete_appends_one_row(qapp, monkeypatch):
    win = _window(monkeypatch)
    try:
        win._on_start("question")
        win._on_complete("Plain answer")
        assistant = [m for m in win._messages if m["kind"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["text"] == "Plain answer"
    finally:
        win.close()


def test_cancelled_stream_clears_the_partial_row(qapp, monkeypatch):
    win = _window(monkeypatch)
    try:
        win._on_start("question")
        win._on_token("Partial answer")
        win._query_cancelled = True
        win._on_complete(None)
        assert not [m for m in win._messages if m["kind"] == "assistant"]
    finally:
        win.close()


def test_late_token_after_complete_is_ignored(qapp, monkeypatch):
    win = _window(monkeypatch)
    try:
        win._on_start("question")
        win._on_token("Hello")
        win._on_complete("Hello")
        win._on_token("late chunk")
        assistant = [m for m in win._messages if m["kind"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["text"] == "Hello"
    finally:
        win.close()


def test_ipc_token_event_updates_streaming_row(qapp, monkeypatch):
    from jarvis.daemon import CHAT_IPC_PREFIX

    win = _window(monkeypatch)
    received = []
    win.signals.token.connect(received.append)
    try:
        win._on_start("question")
        win.process_ipc_line(
            f'{CHAT_IPC_PREFIX}{{"type":"token","data":"IPC text"}}'
        )
        assert received == ["IPC text"]
        assistant = [m for m in win._messages if m["kind"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["text"] == "IPC text"
    finally:
        win.close()