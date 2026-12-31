"""Focused tests for multilingual STT resolution, audio normalization, policy
and dynamic app launching.

These are synthetic/offline tests: they do not claim real microphone, Whisper
model, TTS or hardware verification.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from jarvis.config import get_default_config
from jarvis.speech.audio import (
    normalize_for_asr,
    normalize_pcm16_for_asr,
    resample_linear,
    to_mono_float32,
)
from jarvis.speech.entities import Entity, SpeechEntityIndex, build_entity_index
from jarvis.speech.resolver import TranscriptResolver, detect_language
from jarvis.speech.service import reset_speech_entity_index


@pytest.fixture(autouse=True)
def _reset_speech_index():
    reset_speech_entity_index()
    yield
    reset_speech_entity_index()


@pytest.fixture
def cfg():
    return SimpleNamespace(**get_default_config())


def _entity(key, name, *, aliases=(), executable=None, flatpak_id=None,
            kinds=("app",), installed=True):
    extra = {}
    if executable:
        extra["executable"] = executable
    if flatpak_id:
        extra["flatpak_id"] = flatpak_id
    return Entity(
        key=key, name=name, aliases=tuple(aliases), kinds=kinds, source="test",
        installed=installed, extra=extra,
    )


@pytest.fixture
def index():
    """Deterministic app/entity catalog for resolver and tool tests."""
    return SpeechEntityIndex([
        _entity("app:brave", "Brave", executable="brave-browser"),
        _entity("app:kilo-code", "Kilo Code", aliases=["kilo code"], executable="kilo-code"),
        _entity("app:task-manager", "Task Manager", executable="task-manager"),
        _entity("app:visual-studio-code", "Visual Studio Code",
                aliases=["vscode", "code"], executable="code"),
        _entity("app:discord", "Discord", executable="discord"),
        _entity("app:openrgb", "OpenRGB", executable="openrgb"),
        _entity("app:home-assistant", "Home Assistant", executable="home-assistant"),
        _entity("sys:service", "Service", aliases=["systemd"], kinds=("system",),
                executable=None),
    ])


def test_resolver_corrects_common_spelling_without_touching_unknown_words(index):
    resolver = TranscriptResolver(index)
    result = resolver.resolve("Öffne brav", language="de")
    assert result.text == "Öffne Brave"
    assert result.action_like
    assert not result.needs_clarification
    assert result.corrections

    unknown = resolver.resolve("Öffne Xyzzyplugh", language="de")
    assert unknown.text == "Öffne Xyzzyplugh"
    assert not unknown.corrections


def test_resolver_does_not_rewrite_action_verbs_or_generic_nouns(index):
    resolver = TranscriptResolver(index)
    result = resolver.resolve("Restart den Dienst", language="de")
    # "Restart" is a command cue and "Dienst" a common noun, not the
    # "Services" system component.  The request must survive intact.
    assert result.text == "Restart den Dienst"
    assert result.action_like
    assert not result.needs_clarification
    assert not any("Service" in correction for correction in result.corrections)


def test_kilo_code_is_not_collapsed_into_visual_studio_code(index):
    resolver = TranscriptResolver(index)
    result = resolver.resolve("Starte Kilo Code", language="de")
    assert result.text == "Starte Kilo Code"
    assert "Visual Studio Code" not in result.text
    assert not any("Visual Studio" in correction for correction in result.corrections)


def test_ambiguous_app_action_requests_clarification(index):
    # Two distinct apps with the same display name: both are actionable and
    # equally plausible, so the resolver must not silently pick one.
    ambiguous = SpeechEntityIndex([
        _entity("app:task-a", "Task Manager", executable="task-a"),
        _entity("app:task-b", "Task Manager", executable="task-b"),
    ])
    result = TranscriptResolver(ambiguous).resolve("Öffne Task Manager", language="de")
    assert result.needs_clarification
    assert result.clarification
    assert "Task Manager" in result.clarification


def test_resolver_diagnostics_are_bounded_and_redacted(index):
    resolver = TranscriptResolver(index)
    secret = "bob@example.com"
    result = resolver.resolve(f"Öffne brav {secret}", language="de")
    assert secret not in str(result.diagnostic)
    assert result.diagnostic["raw_length"] == len(f"Öffne brav {secret}")
    assert result.diagnostic["text_length"] == len(result.text)


def test_language_detection_handles_german_english_and_mixed():
    assert detect_language("Öffne Brave")[0] == "de"
    assert detect_language("Open Brave")[0] == "en"
    # Technical/product terms should not force a language; function words decide.
    code, confidence, mixed = detect_language("Check mal meine GPU temperature")
    assert code in {"de", "en", "mixed"}
    assert 0.0 <= confidence <= 1.0


def test_audio_normalizes_48k_stereo_to_16k_mono_pcm16():
    sample_rate = 48000
    duration = 0.5
    t = np.arange(int(sample_rate * duration), dtype=np.float32) / sample_rate
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = -0.5 * np.sin(2 * np.pi * 440 * t)
    stereo = np.column_stack([left, right]).astype(np.float32)

    mono, rate = normalize_for_asr(stereo, sample_rate)
    assert rate == 16000
    assert mono.ndim == 1
    assert len(mono) == pytest.approx(int(16000 * duration), abs=2)

    pcm, pcm_rate = normalize_pcm16_for_asr(stereo, sample_rate)
    assert pcm_rate == 16000
    assert len(pcm) == len(mono) * 2

    # Already-normalized 16 kHz mono should not be resampled.
    same, same_rate = normalize_for_asr(mono, 16000)
    assert same_rate == 16000
    assert len(same) == len(mono)


def test_audio_conversion_handles_integer_formats_and_resampling():
    pcm16 = np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16)
    mono = to_mono_float32(pcm16)
    assert mono.dtype == np.float32
    assert mono[0] == pytest.approx(-1.0)
    assert mono[-1] == pytest.approx(32767 / 32768.0)

    resampled = resample_linear(np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32), 4000, 8000)
    assert len(resampled) == 8
    # Linear interpolation at the 8 kHz sample positions; index 2 is 6/7.
    assert resampled[2] == pytest.approx(6 / 7)


def test_whisper_kwargs_support_auto_language_prompts_hotwords_and_words():
    from jarvis.listening.listener import (
        _audio_has_energy,
        _filter_transcribe_kwargs,
        _whisper_transcribe_kwargs,
    )

    cfg = SimpleNamespace(
        whisper_language="auto",
        whisper_word_timestamps=True,
        whisper_initial_prompt="Brave, WLED, OpenRGB",
        whisper_hotwords="Brave WLED",
        whisper_vad_filter=False,
        whisper_beam_size=1,
        whisper_no_speech_threshold=0.5,
    )
    kwargs = _whisper_transcribe_kwargs(cfg, cpu_mode=True)
    assert "language" not in kwargs  # auto-detect
    assert kwargs["word_timestamps"] is True
    assert kwargs["without_timestamps"] is False
    assert kwargs["initial_prompt"] == "Brave, WLED, OpenRGB"
    assert kwargs["hotwords"] == "Brave WLED"

    # Legacy config objects without the new field keep the German default.
    legacy = SimpleNamespace(
        whisper_word_timestamps=False,
        whisper_initial_prompt="",
        whisper_hotwords="",
        whisper_vad_filter=False,
        whisper_beam_size=1,
        whisper_no_speech_threshold=0.5,
    )
    assert _whisper_transcribe_kwargs(legacy, cpu_mode=True)["language"] == "de"

    def fake_transcribe(audio, language=None, beam_size=1):
        return None

    filtered = _filter_transcribe_kwargs(
        fake_transcribe,
        {"language": "de", "beam_size": 1, "hotwords": "x", "bogus": 1},
    )
    assert filtered == {"language": "de", "beam_size": 1}

    assert _audio_has_energy(np.zeros(1600, dtype=np.float32)) is False
    assert _audio_has_energy(np.ones(1600, dtype=np.float32) * 0.1) is True


def test_config_exposes_multilingual_stt_defaults():
    default = get_default_config()
    assert default["whisper_language"] == "auto"
    assert default["whisper_word_timestamps"] is False
    assert default["whisper_initial_prompt"] == ""
    assert default["whisper_hotwords"] == ""
    assert default["stt_auto_fallback"] is True
    assert default["stt_entity_hints"] == []

    from dataclasses import fields

    from jarvis.config import Settings

    field_defaults = {field.name: field.default for field in fields(Settings)}
    assert field_defaults["whisper_language"] == "auto"
    assert field_defaults["stt_auto_fallback"] is True
    assert field_defaults["whisper_word_timestamps"] is False


def test_collected_query_carries_resolution_metadata():
    from jarvis.listening.state_manager import StateManager

    meta = SimpleNamespace(text="Öffne Brave", raw_text="Öffne brav")
    manager = StateManager()
    manager.start_collection(
        "Öffne brav", language="de", transcript_meta=meta,
    )
    assert manager.get_pending_query() == "Öffne brav"
    assert manager._pending_query.transcript_meta is meta

    manager.add_to_collection("und search nach Linux", language="en")
    assert manager._pending_query.transcript_meta is meta
    assert manager._pending_query.text == "Öffne brav und search nach Linux"


def _tool_context(cfg, language="de"):
    return SimpleNamespace(cfg=cfg, language=language)


def test_launch_app_tool_uses_dynamic_entity_index(cfg):
    index = SpeechEntityIndex([
        _entity("app:kilo-code", "Kilo Code", executable="true"),
        _entity("app:task-manager", "Task Manager", executable="true"),
    ])
    with patch("jarvis.speech.service.get_speech_entity_index", return_value=index), \
         patch("jarvis.tools.builtin.system_tools.subprocess.Popen") as popen:
        from jarvis.tools.builtin.system_tools import LaunchAppTool

        result = LaunchAppTool().run({"app": "Kilo Code"}, _tool_context(cfg))
    assert result.success
    assert result.reply_text == "Kilo Code gestartet."
    popen.assert_called_once()
    assert popen.call_args.args[0] == ["true"]


def test_launch_app_tool_reports_ambiguity_instead_of_guessing(cfg):
    index = SpeechEntityIndex([
        _entity("app:task-a", "Task Manager", executable="true"),
        _entity("app:task-b", "Task Manager", executable="true"),
    ])
    with patch("jarvis.speech.service.get_speech_entity_index", return_value=index), \
         patch("jarvis.tools.builtin.system_tools.subprocess.Popen") as popen:
        from jarvis.tools.builtin.system_tools import LaunchAppTool

        result = LaunchAppTool().run(
            {"app": "Task Manager"}, _tool_context(cfg, "en")
        )
    assert not result.success
    assert "Multiple applications match" in result.error_message
    popen.assert_not_called()


def test_launch_app_tool_reports_missing_application(cfg):
    index = SpeechEntityIndex([
        _entity("app:ghost", "Ghost App", executable="ghost", installed=False),
    ])
    with patch("jarvis.speech.service.get_speech_entity_index", return_value=index), \
         patch("jarvis.tools.builtin.system_tools.subprocess.Popen") as popen:
        from jarvis.tools.builtin.system_tools import LaunchAppTool

        result = LaunchAppTool().run(
            {"app": "Ghost App"}, _tool_context(cfg, "en")
        )
    assert not result.success
    assert "not installed" in result.error_message
    popen.assert_not_called()


def test_launch_app_tool_uses_flatpak_when_available(cfg):
    index = SpeechEntityIndex([
        _entity("app:demo", "Demo Flatpak", flatpak_id="org.example.Demo"),
    ])
    with patch("jarvis.speech.service.get_speech_entity_index", return_value=index), \
         patch("jarvis.speech.entities.shutil.which", return_value="/usr/bin/flatpak"), \
         patch("jarvis.tools.builtin.system_tools.subprocess.Popen") as popen:
        from jarvis.tools.builtin.system_tools import LaunchAppTool

        result = LaunchAppTool().run({"app": "Demo Flatpak"}, _tool_context(cfg))
    assert result.success
    popen.assert_called_once()
    assert popen.call_args.args[0] == ["flatpak", "run", "org.example.Demo"]


def test_launch_app_tool_falls_back_to_static_allowlist(cfg):
    with patch("jarvis.speech.service.get_speech_entity_index",
               return_value=SpeechEntityIndex([])), \
         patch("jarvis.tools.builtin.system_tools.shutil.which",
               return_value="/usr/bin/firefox"), \
         patch("jarvis.tools.builtin.system_tools.subprocess.Popen") as popen:
        from jarvis.tools.builtin.system_tools import LaunchAppTool

        result = LaunchAppTool().run({"app": "firefox"}, _tool_context(cfg))
    assert result.success
    popen.assert_called_once()
    assert popen.call_args.args[0] == ["/usr/bin/firefox"]


# ---------------------------------------------------------------------------
# Engine integration: policy must gate tools/memory/clarification without a
# second engine.  These use fake LLM/tool boundaries, not live models.
# ---------------------------------------------------------------------------

def _run_engine_case(text, *, meta=None, recent=(), tools=None):
    from jarvis.config import get_default_config
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.reply import engine

    cfg = SimpleNamespace(**get_default_config())
    calls = []
    chat_calls = []

    def fake_tool(**kwargs):
        calls.append((kwargs.get("tool_name"), kwargs.get("tool_args")))
        name = kwargs.get("tool_name")
        if name == "launchApp":
            return SimpleNamespace(
                success=True, reply_text="Firefox gestartet.", error_message=None,
            )
        if name == "openBrowserUrl":
            return SimpleNamespace(
                success=True,
                reply_text=f"Opened {kwargs.get('tool_args', {}).get('url')}.",
                error_message=None,
            )
        return SimpleNamespace(success=True, reply_text="tool done", error_message=None)

    def fake_chat(*args, **kwargs):
        chat_calls.append(kwargs)
        return {"message": {"content": "LLM reply."}}

    import jarvis.tools.registry as registry
    engine.run_tool_with_retries = fake_tool
    registry.run_tool_with_retries = fake_tool
    engine.chat_with_messages = fake_chat
    engine.plan_query = lambda *args, **kwargs: ["Reply to the user."]

    memory = DialogueMemory()
    for message in recent:
        memory.add_message(message["role"], message["content"])
    reply = engine.run_reply_engine(
        db=None, cfg=cfg, tts=None, text=text, dialogue_memory=memory,
        language="de", quiet=True, transcript_meta=meta,
    )
    return reply, calls, chat_calls


def test_engine_does_not_act_on_uncertain_ambiguous_transcript():
    from jarvis.speech.resolver import TranscriptResult

    meta = TranscriptResult(
        raw_text="Öffne brav", text="Öffne brav", language="de",
        language_confidence=0.4, language_mixed=False, confidence=0.4,
        uncertain=True, ambiguous=True, action_like=True,
        needs_clarification=True,
        clarification="Meintest du Brave oder Firefox?",
        corrections=(), alternatives=(), action_kinds=("app",), diagnostic={},
    )
    reply, calls, chat_calls = _run_engine_case("Öffne brav", meta=meta)
    assert reply == "Meintest du Brave oder Firefox?"
    assert calls == []
    assert chat_calls == []


def test_engine_routes_deterministic_app_action_to_tool():
    reply, calls, chat_calls = _run_engine_case("Öffne Firefox")
    assert reply == "Firefox gestartet."
    assert calls and calls[0][0] == "launchApp"
    assert calls[0][1].get("app") == "firefox"
    assert chat_calls == []


def test_engine_sends_mixed_multi_step_request_to_llm_not_single_app_launch():
    reply, calls, chat_calls = _run_engine_case(
        "Öffne Firefox und search nach Linux",
    )
    assert reply == "LLM reply."
    assert not any(name == "launchApp" for name, _ in calls)
    assert chat_calls


def test_engine_does_not_force_tools_or_memory_for_knowledge():
    reply, calls, chat_calls = _run_engine_case(
        "Erkläre mir, wie DDP funktioniert.",
    )
    assert reply == "LLM reply."
    assert calls == []
    assert chat_calls


def test_engine_applies_explicit_language_switch_to_llm_prompt():
    _, _, chat_calls = _run_engine_case("Erklär mir das auf Englisch")
    assert chat_calls
    system_messages = [
        message.get("content", "")
        for message in chat_calls[-1].get("messages", [])
        if message.get("role") == "system"
    ]
    assert any("Respond in English" in message for message in system_messages)


def test_engine_treats_restart_service_as_action_not_app_launch():
    reply, calls, chat_calls = _run_engine_case("Restart den Dienst")
    # Either a dedicated service/process tool or the LLM tool-selection path,
    # but never a bare application launch for the generic noun.
    assert not any(name == "launchApp" for name, _ in calls)
    assert reply or chat_calls
