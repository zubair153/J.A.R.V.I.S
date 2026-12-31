"""Multilingual speech-to-text and intent support for Jarvis.

The package deliberately keeps model-specific code in the listener and puts
pure, testable logic here: dynamic entity discovery, audio normalization,
transcript resolution/uncertainty, and turn-intent policy.
"""

from .audio import (
    ASR_SAMPLE_RATE,
    audio_duration_seconds,
    concat_audio,
    normalize_for_asr,
    normalize_pcm16_for_asr,
    resample_linear,
    to_mono_float32,
)
from .entities import (
    Entity,
    EntityMatch,
    SpeechEntityIndex,
    build_entity_index,
    normalise_key,
)
from .resolver import (
    ResolutionContext,
    TranscriptCandidate,
    TranscriptResolver,
    TranscriptResult,
    correct_transcript,
    detect_language,
    format_alternatives,
)

__all__ = [
    "ASR_SAMPLE_RATE",
    "Entity",
    "EntityMatch",
    "ResolutionContext",
    "SpeechEntityIndex",
    "TranscriptCandidate",
    "TranscriptResult",
    "TranscriptResolver",
    "audio_duration_seconds",
    "build_entity_index",
    "concat_audio",
    "correct_transcript",
    "detect_language",
    "format_alternatives",
    "normalize_for_asr",
    "normalize_pcm16_for_asr",
    "normalise_key",
    "resample_linear",
    "to_mono_float32",
]