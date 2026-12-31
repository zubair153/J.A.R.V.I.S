"""German number-word arithmetic and ambiguous-input clarification."""

import pytest

from jarvis.listening.intent_router import (
    arithmetic_clarification,
    arithmetic_continuation,
    arithmetic_reply,
    get_last_arithmetic,
    remember_last_arithmetic,
    strip_continuation_cue,
)
from jarvis.memory.conversation import DialogueMemory
from jarvis.reply import engine


@pytest.mark.parametrize("text,expected", [
    ("zwei mal drei", "2 * 3 ist 6."),
    ("zehn plus fünf", "10 + 5 ist 15."),
    ("hundert minus zwanzig", "100 - 20 ist 80."),
    ("rechne zwei mal zwei", "2 * 2 ist 4."),
    ("was ist drei plus vier", "3 + 4 ist 7."),
    ("wie viel ist drei plus vier", "3 + 4 ist 7."),
    ("einundzwanzig plus eine", "21 + 1 ist 22."),
])
def test_german_arithmetic_is_deterministic(text, expected):
    assert arithmetic_reply(text) == expected


@pytest.mark.parametrize("text", [
    "praxis mal mahnt zwei",
    "ich habe zwei Äpfel",
    "mach mal zwei bitte",
    "was ist die Hauptstadt von Frankreich?",
])
def test_german_arithmetic_rejects_non_expressions(text):
    # "mach mal zwei" is deliberately ambiguous; it must not execute math.
    assert arithmetic_reply(text) is None


def test_ambiguous_arithmetic_asks_for_intent():
    assert arithmetic_clarification("praxis mal mahnt zwei") is not None
    assert arithmetic_clarification("mach mal zwei") is not None
    assert arithmetic_clarification("ich habe zwei Äpfel") is None
    assert arithmetic_clarification("zwei mal drei") is None


@pytest.mark.parametrize("text", [
    "fünf mal film",
    "fünf mal schlau",
    "fünf mal vom",
])
def test_non_number_words_are_never_mapped_to_operands(text):
    # Mis-transcriptions must not be “corrected” into arithmetic.  The safe
    # behavior is to refuse execution and ask for a calculation.
    assert arithmetic_reply(text) is None
    assert arithmetic_clarification(text) is not None


def test_german_compound_decimal_and_multiplier_parsing():
    assert arithmetic_reply("ein und zwanzig plus fünf") == "21 + 5 ist 26."
    assert arithmetic_reply("fünfmal drei") == "5 * 3 ist 15."
    assert arithmetic_reply("fünfmal fünf") == "5 * 5 ist 25."
    assert arithmetic_reply("fünf Komma fünf plus eins") == "5.5 + 1 ist 6.5."
    # Mixed ASCII and German operators.
    assert arithmetic_reply("200 + 48 mal 6") == "200 + 48 * 6 ist 488."


def test_arithmetic_continuation_uses_last_result():
    last = {"expression": "200 + 48 * 6", "value": 488.0}
    expression, value, reply = arithmetic_continuation(
        "Und jetzt minus sechs", last
    )
    assert expression == "488 - 6"
    assert value == 482.0
    assert reply == "488 - 6 ist 482."


def test_arithmetic_continuation_handles_bare_operands_and_rejects_new_expressions():
    last = {"expression": "2 + 3", "value": 5.0, "operator": "+"}
    # A bare leading operator is a contextual follow-up, not a new expression.
    assert arithmetic_continuation("minus sechs", last) == (
        "5 - 6", -1.0, "5 - 6 ist -1."
    )
    assert arithmetic_continuation("minus sechs", None) is None
    # A complete expression (optionally cue-prefixed) is a new calculation,
    # not an operand appended to the previous result.
    assert arithmetic_continuation("2 + 2", last) is None
    assert arithmetic_continuation("Und jetzt 2 + 2", last) is None
    assert strip_continuation_cue("Und jetzt 2 + 2") == "2 + 2"


def test_last_arithmetic_is_conversation_scoped():
    memory = DialogueMemory()
    remember_last_arithmetic(memory, "2 + 3", 5.0)
    assert get_last_arithmetic(memory)["value"] == 5.0
    memory.clear_hot_cache()
    assert get_last_arithmetic(memory) is None


def test_engine_continues_last_calculation(monkeypatch, mock_config):
    memory = DialogueMemory()
    first = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="200 + 48 mal 6",
        dialogue_memory=memory,
        language="de",
        quiet=True,
    )
    assert "488" in first

    second = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="Und jetzt minus sechs",
        dialogue_memory=memory,
        language="de",
        quiet=True,
    )
    assert "482" in second
    assert "Rechnung" not in second

    # A complete expression after a cue is a new calculation, not an operand
    # appended to the old result.
    third = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="Und jetzt 2 + 2",
        dialogue_memory=memory,
        language="de",
        quiet=True,
    )
    assert "4" in third
    assert "490" not in third


def test_engine_arithmetic_followup_sequence(monkeypatch, mock_config):
    memory = DialogueMemory()
    steps = [
        ("2 + 2", "4"),
        ("Und jetzt mal zwanzig", "80"),
        ("Und jetzt minus zehn", "70"),
        ("Was ist das Ergebnis?", "70"),
        ("Mach das Gleiche nochmal, aber mit 30", "40"),
    ]
    for text, expected in steps:
        reply = engine.run_reply_engine(
            db=None,
            cfg=mock_config,
            tts=None,
            text=text,
            dialogue_memory=memory,
            language="de",
            quiet=True,
        )
        assert expected in reply, (text, reply)


def test_engine_verb_arithmetic_followups(monkeypatch, mock_config):
    memory = DialogueMemory()
    steps = [
        ("200 + 48 mal 6", "488"),
        ("Zieh davon 10 ab", "478"),
        ("Multipliziere das mit 20", "9560"),
        ("Teile das durch fünf", "1912"),
    ]
    for text, expected in steps:
        reply = engine.run_reply_engine(
            db=None,
            cfg=mock_config,
            tts=None,
            text=text,
            dialogue_memory=memory,
            language="de",
            quiet=True,
        )
        assert expected in reply, (text, reply)


def test_engine_clarifies_instead_of_guessing(monkeypatch, mock_config):
    def forbidden(**kwargs):
        raise AssertionError("LLM must not run for ambiguous arithmetic")

    monkeypatch.setattr(engine, "chat_with_messages", forbidden)

    def forbidden_tool(**kwargs):
        raise AssertionError("tool must not run")

    monkeypatch.setattr("jarvis.tools.registry.run_tool_with_retries", forbidden_tool)
    reply = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="praxis mal mahnt zwei",
        dialogue_memory=None,
        language="de",
        quiet=True,
    )
    assert reply is not None
    assert "Rechnung" in reply