"""Hot-window numeric/unit follow-ups, tested without audio hardware."""

from types import SimpleNamespace

from jarvis.listening.intent_router import DeterministicIntentJudge


def _judge():
    return DeterministicIntentJudge(
        SimpleNamespace(wake_word="jarvis", wake_aliases=[])
    )


def test_hot_window_accepts_numeric_answers_to_quantity_questions():
    judge = _judge()
    answer = judge.judge(
        [],
        in_hot_window=True,
        current_text="fünf",
        last_tts_text="Wie viele Minuten?",
    )
    assert answer is not None and answer.directed

    answer_long = judge.judge(
        [],
        in_hot_window=True,
        current_text="fünf Minuten",
        last_tts_text="Wie viele Minuten?",
    )
    assert answer_long is not None and answer_long.directed

    # A lone number without any quantity/time context stays ambiguous.
    ambiguous = judge.judge(
        [],
        in_hot_window=True,
        current_text="fünf",
        last_tts_text="Ein allgemeiner Satz",
    )
    assert ambiguous is not None and not ambiguous.directed
