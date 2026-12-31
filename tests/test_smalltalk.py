"""Deterministic small-talk recognition (Phase 62.1).

Phase 62.1: bare greetings get a short deterministic reply via
greeting_reply; greetings with a request reach the model. Health questions,
closings and thanks stay deterministic: the 1.2B model otherwise drifts into
formal or generic help-offer wording, and those turns need no LLM round trip.
"""

import pytest

from jarvis.reply.smalltalk import greeting_reply, is_smalltalk, smalltalk_reply


# Only closings and thanks stay deterministic.
SMALLTALK = [
    "Danke!",
    "Danke schön",
    "Vielen Dank!",
    "Thank you",
    "Tschüss!",
    "Auf Wiedersehen",
    "Goodbye",
]

# Greetings and conversational questions are not small talk. Bare greetings
# are answered by greeting_reply; questions still reach the model.
GREETINGS_NOT_SMALLTALK = [
    "Hallo!",
    "Hey!",
    "Guten Morgen!",
    "Guten Tag!",
    "Guten Abend!",
    "Moin!",
    "Servus!",
    "Grüß Gott",
    "Hi there",
    "Good morning",
    "Was machst du gerade?",
    "Wer bist du?",
    "Wie heißt du?",
    "Was kannst du?",
    "Wie war dein Tag?",
]

BARE_GREETINGS = {
    "Hallo!", "Hey!", "Guten Morgen!", "Guten Tag!", "Guten Abend!",
    "Moin!", "Servus!", "Grüß Gott", "Hi there", "Good morning",
}

# Health questions ARE intercepted: they get a short, natural, informal
# answer without an LLM call. The small model otherwise drifts into formal
# or generic help-offer wording for this turn.
HEALTH_DETERMINISTIC = [
    "Wie geht es dir?",
    "Wie geht's dir?",
    "Wie geht es dir",
]

# Answers to health questions are equally deterministic: they are social
# replies, not requests for memory, volume changes or web search.
HEALTH_ANSWERS = [
    "Mir geht es gut.",
    "Mir geht es gut",
    "Mir geht es gut, danke.",
    "Es geht gut.",
    "Es geht gut, danke.",
    "Gut, danke.",
    "Gut und dir?",
    "Gut danke und dir.",
]

NOT_SMALLTALK = [
    "Hallo, wie ist das Wetter?",
    "Hallo, ich brauche ein Wetter",
    "Was ist die Zeit?",
    "Wie ist das Wetter in Berlin?",
    "Suche Python Tutorials",
    "Danke, jetzt ruf mich an",
    "Was machst du gerade, wie ist das Wetter?",
    "Hallo, ich habe eine Frage",
    "Erzähl mir einen Witz",
    "Öffne die Fenster",
]


@pytest.mark.parametrize("text", SMALLTALK)
def test_is_smalltalk_true_for_closings_and_thanks(text):
    assert is_smalltalk(text)


@pytest.mark.parametrize("text", GREETINGS_NOT_SMALLTALK)
def test_greetings_and_questions_are_not_smalltalk(text):
    assert not is_smalltalk(text)
    if text in BARE_GREETINGS:
        assert greeting_reply(text) is not None
    else:
        assert greeting_reply(text) is None


@pytest.mark.parametrize("text", HEALTH_DETERMINISTIC)
def test_health_questions_are_deterministic(text):
    assert is_smalltalk(text)
    reply = smalltalk_reply(text)
    assert reply is not None
    assert "Mir geht es gut" in reply
    assert "Und dir?" in reply


@pytest.mark.parametrize("text", HEALTH_ANSWERS)
def test_health_answers_are_deterministic(text):
    assert is_smalltalk(text)
    reply = smalltalk_reply(text)
    assert reply is not None
    assert "Gut zu hören" in reply


@pytest.mark.parametrize("text", ["Hallo!", "Hi there", "Guten Tag", "Servus!"])
def test_bare_greetings_have_deterministic_reply(text):
    reply = greeting_reply(text)
    assert reply is not None
    lowered = reply.lower()
    assert "helfen" not in lowered
    assert "was möchtest du" not in lowered


def test_greeting_with_request_is_not_deterministic():
    assert greeting_reply("Hallo, wie ist das Wetter?") is None


@pytest.mark.parametrize("text", NOT_SMALLTALK)
def test_is_smalltalk_false_for_tasks_or_mixed_utterances(text):
    assert not is_smalltalk(text)


@pytest.mark.parametrize(
    "text,fragment",
    [
        ("Danke!", "Gerne"),
        ("Tschüss!", "Auf Wiedersehen"),
    ],
)
def test_canned_reply_for_closings(text, fragment):
    reply = smalltalk_reply(text)
    assert reply is not None
    assert fragment in reply
    lowered = reply.lower()
    assert "tool" not in lowered
    assert "plan" not in lowered


@pytest.mark.parametrize("text", GREETINGS_NOT_SMALLTALK)
def test_no_template_reply_for_greetings_or_questions(text):
    # Bare greetings use greeting_reply; smalltalk_reply must not answer
    # these from templates.
    assert smalltalk_reply(text) is None


def test_no_canned_reply_for_task_queries():
    assert smalltalk_reply("Hallo, wie ist das Wetter?") is None
    assert smalltalk_reply("Suche Python Tutorials") is None


def test_repeated_closing_normalized():
    reply = smalltalk_reply("Tschüss! Tschüss!")
    assert reply is not None
    assert reply.count("Auf Wiedersehen") == 1
