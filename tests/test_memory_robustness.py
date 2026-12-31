"""Memory failure must not crash a turn, and independent memories must not mix.

The engine treats a broken dialogue store as "no context available" rather
than aborting deterministic arithmetic or small-talk replies.  Write failures
are non-fatal for the in-session hot cache; read failures must not clear it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from jarvis.memory.conversation import DialogueMemory
from jarvis.reply import engine


def _cfg():
    from jarvis.config import get_default_config

    return __import__("types").SimpleNamespace(**get_default_config())


def _reply(memory, text):
    return engine.run_reply_engine(
        db=None,
        cfg=_cfg(),
        tts=None,
        text=text,
        dialogue_memory=memory,
        language="de",
        quiet=True,
    )


class _WriteFailingMemory(DialogueMemory):
    """Turn logging is broken, but the hot cache (follow-ups) still works."""

    def add_message(self, role: str, content: str) -> None:
        raise RuntimeError("disk full")


class _ReadFailingMemory(DialogueMemory):
    """The dialogue store is unavailable; reads must degrade gracefully."""

    def has_recent_messages(self) -> bool:
        raise RuntimeError("database unavailable")

    def get_recent_turns_with_tools(self, *args, **kwargs):
        raise RuntimeError("database unavailable")

    def get_recent_messages(self):
        raise RuntimeError("database unavailable")


def test_engine_survives_memory_write_failure_and_keeps_followups():
    memory = _WriteFailingMemory()
    first = _reply(memory, "2 + 2")
    assert "4" in first
    follow_up = _reply(memory, "Und jetzt mal zwanzig")
    assert "80" in follow_up


def test_engine_survives_memory_read_failure(monkeypatch):
    def forbidden_chat(*args, **kwargs):
        raise AssertionError("LLM must not run for deterministic arithmetic")

    monkeypatch.setattr(engine, "chat_with_messages", forbidden_chat)
    memory = _ReadFailingMemory()
    reply = _reply(memory, "2 + 2")
    assert "4" in reply


def test_engine_survives_read_failure_for_smalltalk(monkeypatch):
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda *args, **kwargs: {"message": {"content": "Gut, danke."}},
    )
    memory = _ReadFailingMemory()
    reply = _reply(memory, "Mir geht es gut")
    assert "Gut" in reply


def test_independent_memories_do_not_share_last_arithmetic():
    first = DialogueMemory()
    second = DialogueMemory()
    assert "4" in _reply(first, "2 + 2")
    assert "20" in _reply(second, "10 + 10")
    assert "80" in _reply(first, "Und jetzt mal zwanzig")
    assert "60" in _reply(second, "Und jetzt mal drei")


def test_concurrent_independent_conversations_do_not_race():
    barrier = Barrier(8)
    sequences = [
        [("2 + 2", "4"), ("Und jetzt mal zwanzig", "80")],
        [("10 + 10", "20"), ("Und jetzt minus 5", "15")],
        [("7 * 6", "42"), ("Und jetzt plus 4", "46")],
        [("100 - 25", "75"), ("Zieh davon 10 ab", "65")],
        [("9 + 9", "18"), ("Und jetzt mal 6", "108")],
        [("64 / 8", "8"), ("Und jetzt plus 2", "10")],
        [("3 * 7", "21"), ("Und jetzt minus 8", "13")],
        [("50 + 50", "100"), ("Und jetzt geteilt durch 4", "25")],
    ]

    def run(index):
        memory = DialogueMemory()
        barrier.wait()
        for text, expected in sequences[index]:
            reply = _reply(memory, text)
            assert expected in reply, (index, text, reply)
        return index

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sorted(pool.map(run, range(8))) == list(range(8))