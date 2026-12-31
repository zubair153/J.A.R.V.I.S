"""Audio normalization at the STT boundary.

Speech recognizers have very different input contracts: Vosk/Wyoming wants
16 kHz mono PCM16, while faster-whisper/MLX accept float audio at 16 kHz (or
their own expected rate).  Capture devices commonly deliver 44.1/48 kHz and
multiple channels, so the boundary must make the format explicit instead of
passing a device-specific stream to a model.

The functions here are dependency-light (numpy only) and deterministic so they
can be unit-tested without a microphone.  Linear interpolation is used for
resampling: it is fast, stable for speech, and sufficient when the app VAD has
already segmented the utterance.  Higher-quality resamplers can be added behind
the same helper without changing callers.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

AudioInput = Union[np.ndarray, bytes, bytearray, memoryview]
ASR_SAMPLE_RATE = 16000
PCM16_BYTES_PER_SAMPLE = 2


def _as_float32(audio: AudioInput) -> np.ndarray:
    """Convert common audio containers to a float32 numpy array.

    Integer PCM is interpreted as signed 16-bit little-endian.  Float input is
    expected to be in the familiar [-1.0, 1.0] range; values outside that are
    not silently clipped here because the caller may prefer to detect a
    misconfigured device/format instead.
    """
    if isinstance(audio, (bytes, bytearray, memoryview)):
        raw = bytes(audio)
        if not raw:
            return np.empty(0, dtype=np.float32)
        if len(raw) % PCM16_BYTES_PER_SAMPLE != 0:
            raise ValueError("PCM16 audio length must be a multiple of 2 bytes")
        samples = np.frombuffer(raw, dtype="<i2")
        return samples.astype(np.float32) / 32768.0

    arr = np.asarray(audio)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    if arr.dtype == np.uint8:
        # 8-bit PCM is unsigned with an offset of 128.
        return (arr.astype(np.float32) - 128.0) / 128.0
    if arr.dtype == np.int32:
        # Some devices/handoffs use 32-bit integer PCM.  Scale by the full
        # range rather than assuming 16-bit.
        return arr.astype(np.float32) / 2147483648.0
    if arr.dtype.kind == "f":
        return arr.astype(np.float32, copy=False)
    raise TypeError(f"Unsupported audio dtype: {arr.dtype}")


def to_mono_float32(
    audio: AudioInput,
    *,
    channels: Optional[int] = None,
) -> np.ndarray:
    """Return mono float32 audio.

    Accepts shape ``(frames,)`` or ``(frames, channels)``.  When ``channels``
    is supplied it is used to validate/interpret the second axis; when it is
    None a 2-D array is treated as ``(frames, channels)`` if the last axis is
    clearly the channel axis, otherwise as a column vector.
    """
    mono = _as_float32(audio)
    if mono.ndim == 1:
        return np.ascontiguousarray(mono, dtype=np.float32)
    if mono.ndim != 2:
        raise ValueError(f"Audio must be 1-D or 2-D, got shape {mono.shape}")

    if channels is not None:
        if channels <= 0:
            raise ValueError("channels must be positive")
        if mono.shape[1] != channels:
            # Allow a transposed (channels, frames) buffer when it is the
            # only sensible interpretation.
            if mono.shape[0] == channels:
                mono = mono.T
            else:
                raise ValueError(
                    f"Expected {channels} channel(s), got shape {mono.shape}"
                )
    else:
        # Heuristic: sounddevice/soundfile use (frames, channels).  A
        # single-column array is already mono; a tall thin array is likely
        # (channels, frames) and is transposed.
        if mono.shape[1] == 1:
            pass
        elif mono.shape[0] <= 8 and mono.shape[1] > mono.shape[0]:
            mono = mono.T
        elif mono.shape[1] <= 8:
            pass
        else:
            raise ValueError(
                f"Cannot infer channel axis for shape {mono.shape}; "
                "pass channels=..."
            )

    if mono.shape[1] == 1:
        return np.ascontiguousarray(mono[:, 0], dtype=np.float32)
    # Average channels; this is the standard downmix for speech recognition.
    return np.ascontiguousarray(mono.mean(axis=1, dtype=np.float32), dtype=np.float32)


def resample_linear(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Resample a 1-D float32 signal using linear interpolation."""
    if audio.size == 0:
        return np.empty(0, dtype=np.float32)
    source_rate = int(source_rate)
    target_rate = int(target_rate)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate:
        return np.ascontiguousarray(audio, dtype=np.float32)

    src = np.asarray(audio, dtype=np.float32).reshape(-1)
    target_count = max(1, int(round(src.size * target_rate / source_rate)))
    if target_count == src.size:
        return src
    if src.size == 1:
        return np.full(target_count, float(src[0]), dtype=np.float32)
    positions = np.linspace(0.0, src.size - 1.0, target_count, dtype=np.float64)
    resampled = np.interp(
        positions,
        np.arange(src.size, dtype=np.float64),
        src.astype(np.float64),
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def normalize_for_asr(
    audio: AudioInput,
    sample_rate: int,
    *,
    target_rate: int = ASR_SAMPLE_RATE,
    channels: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Normalize audio to mono float32 at ``target_rate``.

    This is the single helper used before Whisper/MLX.  It downmixes
    multi-channel input, converts integer/float containers, and resamples.
    Passing already-normalized 16 kHz mono audio returns it unchanged (apart
    from a contiguous float32 copy), which avoids needless resampling.
    """
    mono = to_mono_float32(audio, channels=channels)
    return resample_linear(mono, int(sample_rate), int(target_rate)), int(target_rate)


def normalize_pcm16_for_asr(
    audio: AudioInput,
    sample_rate: int,
    *,
    target_rate: int = ASR_SAMPLE_RATE,
    channels: Optional[int] = None,
) -> Tuple[bytes, int]:
    """Normalize to mono int16 PCM16 at ``target_rate`` (Wyoming/Vosk)."""
    mono, rate = normalize_for_asr(
        audio, sample_rate, target_rate=target_rate, channels=channels
    )
    pcm = np.clip(mono, -1.0, 1.0)
    pcm16 = np.round(pcm * 32767.0).astype("<i2")
    return pcm16.tobytes(), rate


def audio_duration_seconds(audio: np.ndarray, sample_rate: int) -> float:
    """Return the duration of a 1-D/2-D audio array in seconds."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    arr = np.asarray(audio)
    frames = arr.shape[0] if arr.ndim else 0
    return float(frames) / float(sample_rate)


def concat_audio(frames: list[np.ndarray]) -> Optional[np.ndarray]:
    """Concatenate mono/2-D frames, returning None for an empty list."""
    if not frames:
        return None
    return np.concatenate([np.asarray(f) for f in frames], axis=0)