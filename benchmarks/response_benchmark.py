"""Response-latency benchmarks for deterministic Jarvis follow-ups.

The harness replaces the LLM/tool execution with mocks so measurements reflect
routing/context work, not model load time.  A fake chat sleeps CHAT_SECONDS
when it is called, making an accidental LLM fallback visible in the latency
and call count.

Run from the repository root:
    PYTHONPATH=src python benchmarks/response_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from types import SimpleNamespace

from jarvis.config import get_default_config
from jarvis.memory.conversation import DialogueMemory
from jarvis.reply import engine
from jarvis.tools.types import ToolExecutionResult

CHAT_SECONDS = 0.15
REPEATS = 5


def _cfg():
    return SimpleNamespace(**get_default_config())


def _install_fakes(chat_calls, tool_calls):
    def fake_chat(*args, **kwargs):
        chat_calls.append(1)
        time.sleep(CHAT_SECONDS)
        return {"message": {"content": "LLM fallback reply."}}

    def fake_tool(**kwargs):
        tool_calls.append((kwargs.get("tool_name"), kwargs.get("tool_args") or {}))
        name = kwargs.get("tool_name")
        if name == "launchApp":
            return ToolExecutionResult(True, "App gestartet.")
        if name == "openBrowserUrl":
            return ToolExecutionResult(True, "Browser geöffnet.")
        return ToolExecutionResult(True, "Tool result.")

    import jarvis.tools.registry as registry

    engine.chat_with_messages = fake_chat
    engine.run_tool_with_retries = fake_tool
    registry.run_tool_with_retries = fake_tool


def _run_case(sequence, target_index, chat_calls, tool_calls):
    memory = DialogueMemory()
    cfg = _cfg()
    # Warm-up/first turn(s) are included only for context; the target is timed.
    for index, text in enumerate(sequence):
        started = time.perf_counter()
        reply = engine.run_reply_engine(
            db=None, cfg=cfg, tts=None, text=text,
            dialogue_memory=memory, language="de", quiet=True,
        )
        elapsed = time.perf_counter() - started
        if index == target_index:
            return elapsed, reply
    return 0.0, ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()

    chat_calls = []
    tool_calls = []
    _install_fakes(chat_calls, tool_calls)

    cases = [
        ("2+2 -> mal zwanzig", ["2 + 2", "Und jetzt mal zwanzig"], 1),
        ("488 -> Zieh davon 10 ab", ["200 + 48 mal 6", "Zieh davon 10 ab"], 1),
        ("4 -> Was ist das Ergebnis?", ["2 + 2", "Was ist das Ergebnis?"], 1),
        ("Firefox -> Und jetzt YouTube", ["Öffne Firefox", "Und jetzt YouTube"], 1),
        ("Smalltalk: Mir geht es gut", ["Mir geht es gut"], 0),
    ]

    results = []
    for label, sequence, target in cases:
        latencies = []
        calls_for_target = []
        for _ in range(args.repeats):
            chat_calls.clear()
            tool_calls.clear()
            elapsed, reply = _run_case(sequence, target, chat_calls, tool_calls)
            latencies.append(elapsed * 1000)
            calls_for_target.append(len(chat_calls))
        results.append({
            "case": label,
            "target_turn": sequence[target],
            "median_ms": round(statistics.median(latencies), 2),
            "chat_calls": max(calls_for_target),
            "reply": reply[:120],
        })
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
