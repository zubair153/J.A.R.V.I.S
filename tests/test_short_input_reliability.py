"""Regression tests for short-input handling and conversation reliability."""

from unittest.mock import patch

from jarvis.listening.intent_router import (
    clarification_reply,
    is_incomplete_input,
    looks_reply_only,
    transcript_is_unreliable,
)
from jarvis.reply.smalltalk import is_smalltalk


class TestShortGreetings:
    def test_hallo_is_not_incomplete(self):
        assert is_incomplete_input("Hallo") is False

    def test_halo_plausible_greeting_passes(self):
        # A plausible STT variant of "Hallo" is not rejected as a fragment.
        assert is_incomplete_input("Halo") is False
        assert looks_reply_only("Halo") is True

    def test_thanks_is_not_incomplete(self):
        assert is_incomplete_input("Danke") is False

    def test_bare_greeting_gets_no_tools(self):
        assert looks_reply_only("Hallo") is True


class TestSingleWords:
    def test_bare_number_is_ambiguous(self):
        assert is_incomplete_input("Fünf") is True

    def test_bare_noun_is_ambiguous(self):
        assert is_incomplete_input("Kern") is True

    def test_yes_no_are_valid_short_replies(self):
        assert is_incomplete_input("Ja") is False
        assert is_incomplete_input("Nein") is False


class TestClarificationVariety:
    def test_clarifications_vary(self):
        first = clarification_reply("fünf")
        second = clarification_reply("fünf")
        # Consecutive clarifications must not repeat the same fallback line.
        assert first != second

    def test_english_clarification(self):
        assert "understand" in clarification_reply("what").lower()


class TestMathStaysWorking:
    def test_math_is_answerable_directly(self):
        assert looks_reply_only("Was ist zwei plus zwei?") is True
        assert looks_reply_only("Was ist 2 + 2?") is True
        assert looks_reply_only("Was ist achtundsiebzig minus fünf?") is True

    def test_math_question_not_incomplete(self):
        assert is_incomplete_input("Was ist zwei plus zwei?") is False


class TestUnreliableTranscripts:
    def test_empty_transcript_is_unreliable(self):
        assert transcript_is_unreliable("") is True

    def test_filler_only_is_unreliable(self):
        assert transcript_is_unreliable("äh ähm") is True

    def test_real_words_are_reliable(self):
        assert transcript_is_unreliable("Hallo") is False


class TestGreetingSmalltalk:
    def test_bare_greeting_has_no_canned_reply(self):
        # Greetings must reach the model, not a canned line.
        assert is_smalltalk("Hallo") is False

    def test_thanks_is_smalltalk(self):
        assert is_smalltalk("Danke") is True


class TestLmStudioWait:
    def test_wait_for_server_detects_reachable(self):
        from jarvis.lm_studio import wait_for_server
        with patch("jarvis.lm_studio.server_reachable", return_value=True):
            ok, msg = wait_for_server("http://127.0.0.1:1234/v1", timeout_sec=1.0)
        assert ok is True
        assert msg == "already running"

    def test_wait_for_server_becomes_reachable(self):
        from jarvis.lm_studio import wait_for_server
        with patch("jarvis.lm_studio.server_reachable", side_effect=[False, True]), \
             patch("jarvis.lm_studio.time.sleep"):
            ok, msg = wait_for_server("http://127.0.0.1:1234/v1", timeout_sec=5.0)
        assert ok is True
        assert msg == "started"

    def test_wait_for_server_times_out(self):
        from jarvis.lm_studio import wait_for_server
        with patch("jarvis.lm_studio.server_reachable", return_value=False), \
             patch("jarvis.lm_studio.time.sleep"), \
             patch("jarvis.lm_studio.time.monotonic", side_effect=[0.0, 100.0]):
            ok, msg = wait_for_server("http://127.0.0.1:1234/v1", timeout_sec=1.0)
        assert ok is False
        assert "did not become reachable" in msg
