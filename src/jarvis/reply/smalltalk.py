"""Deterministic recognition of pure social turns.

Greetings, thanks, health questions and capability questions must not spend a
router call, a planner call or a memory/tool round trip.  Matching is intentionally
conservative: only complete utterances are treated as small talk, so a greeting
followed by a real request (``"Hallo, wie ist das Wetter?"``) still reaches the
normal routing path.
"""

from __future__ import annotations

import re

_GREETINGS = frozenset({
    "hallo", "hi", "hey", "yo", "howdy",
    "guten morgen", "guten tag", "guten abend", "guten nacht",
    "moin", "servus", "gruess dich", "gruess gott",
    "good morning", "good afternoon", "good evening", "good night",
    "hi there", "hey there",
    # Common non-English greetings keep the existing no-tool behaviour.
    "ni hao", "bonjour", "hola", "merhaba", "ciao", "salut", "ola",
})

_SMALLTALK = frozenset({
    # Thanks and closings only. Conversational questions (health, identity,
    # capability) are routed to Qwen for a real AI reply.
    "danke", "danke schoen", "vielen dank", "danke viel", "merci",
    "thanks", "thank you", "thank you very much",
    "bis spaeter", "goodbye", "bye", "tschuss", "tschuess",
    "auf wiedersehen", "good night",
})

# Folds German umlauts so typing "gruess" or "grüß" matches the same entry.
_UMLAUTS = str.maketrans({
    "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
    "Ä": "ae", "Ö": "oe", "Ü": "ue", "ẞ": "ss",
})

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Lowercase, fold umlauts, keep apostrophes and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    value = text.translate(_UMLAUTS).lower().strip()
    value = _PUNCT.sub(" ", value)
    value = _WHITESPACE.sub(" ", value).strip()
    # Whisper and users write "geht's" with an apostrophe; "geht es" is the
    # same question. Keep both forms in the table instead of rewriting tokens.
    return value


_THANKS = frozenset({
    "danke", "danke schoen", "vielen dank", "danke viel", "merci",
    "thanks", "thank you", "thank you very much",
})

_GOODBYE = frozenset({
    "bis spaeter", "goodbye", "bye", "tschuss", "tschuess",
    "auf wiedersehen", "good night",
})

_ACTIVITY = frozenset({
    "was machst du",
    "what are you doing", "what do you do",
})

_PLEASANT = frozenset({
    "schoen dich zu hoeren", "freut mich", "mir auch", "ganz gleichzeitig",
})

# Health questions get a short, natural, informal answer without an LLM
# round trip; the 1.2B model otherwise drifts into formal or odd phrasing.
# Answers to health questions.  These must not start a memory/tool round
# trip: “Mir geht es gut.” is a conversational reply, not a request to look
# something up or change the volume.
_HEALTH_ANSWERS = frozenset({
    "mir geht es gut",
    "mir geht es gut danke",
    "mir gut",
    "es geht gut",
    "es geht gut danke",
    "gut danke",
    "gut und dir",
    "gut und dir danke",
    "gut danke und dir",
    "ganz gut",
    "ganz gut danke",
    "miteinander gut",
    "habe es gut",
    "i'm good",
    "im good",
    "doing well",
    "pretty good",
    "not bad",
    "all good",
    "can't complain",
    "cant complain",
})

_HEALTH_QUESTIONS = frozenset({
    "wie geht es dir", "wie geht dir", "wie gehts dir", "wie gehts",
    "wie geht's dir", "wie geht's", "wie gehst du", "wie laeuft's", "wie laeuft es",
    "wie geht es ihnen", "how are you", "how do you do",
    "how is it going", "how are things",
})


def _core_reply(phrase: str, assistant_name: str) -> str | None:
    if phrase in _ACTIVITY:
        return "Bereit zu helfen."
    if phrase in _PLEASANT:
        return "Schön, dich zu hören."
    if phrase in _HEALTH_ANSWERS:
        return "Gut zu hören. Und dir?"
    if phrase in _HEALTH_QUESTIONS:
        return "Mir geht es gut, danke. Und dir?"
    if phrase in _THANKS:
        return "Gerne! Wenn du noch etwas brauchst, sag einfach Bescheid."
    if phrase in _GOODBYE:
        return "Auf Wiedersehen! Bis bald."
    return None


_GREETING_REPLIES = (
    "Hallo! Wie geht es dir?",
    "Hallo! Schön, dich zu sehen.",
    "Hallo, was geht?",
    "Guten Tag! Wie geht es dir?",
)


def greeting_reply(text: str) -> str | None:
    """Return a short natural reply for a bare greeting, else None.

    Only the entire utterance must be a greeting; a greeting followed by a
    request falls through to the model. The reply is deterministic so the
    small model cannot turn a greeting into a generic help offer.
    """
    phrase = _normalise(text)
    if not phrase or phrase not in _GREETINGS:
        return None
    if phrase in _GOODBYE or phrase in _THANKS:
        return None
    index = sum(ord(ch) for ch in phrase) % len(_GREETING_REPLIES)
    return _GREETING_REPLIES[index]


def smalltalk_reply(text: str, assistant_name: str = "Jarvis") -> str | None:
    """Return a deterministic reply for health questions, activity/pleasant
    acknowledgments, closings and thanks.

    Bare greetings use greeting_reply; greetings with a request fall through
    to the model.
    """
    phrase = _normalise(text)
    if not phrase:
        return None
    name = (assistant_name or "Jarvis").strip() or "Jarvis"

    # Repeated phrase normalization (e.g. "tschüss tschüss")
    words = phrase.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        middle = len(words) // 2
        if words[:middle] == words[middle:]:
            phrase = " ".join(words[:middle])

    return _core_reply(phrase, name)


def is_smalltalk(text: str) -> bool:
    """Return True only for deterministic small-talk replies.

    Bare greetings are handled by greeting_reply; greetings with a request and
    conversational questions are not small talk and reach the model. Health
    questions, activity/pleasant acknowledgments, closings and thanks are
    handled immediately so the user gets a short, consistent reply without
    burning an LLM call.
    """
    phrase = _normalise(text)
    if not phrase:
        return False
    # Repeated phrase normalization (e.g. "tschüss tschüss")
    words = phrase.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        middle = len(words) // 2
        if words[:middle] == words[middle:]:
            phrase = " ".join(words[:middle])
    return (phrase in _SMALLTALK or phrase in _HEALTH_QUESTIONS
            or phrase in _HEALTH_ANSWERS
            or phrase in _ACTIVITY or phrase in _PLEASANT)
