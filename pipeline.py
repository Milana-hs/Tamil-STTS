"""
Tamil STT -> TTS pipeline.

STT : faster-whisper  (Whisper, small/base/large-v3)  -- transcribes Tamil speech to text
TTS : Meta MMS-TTS Tamil (facebook/mms-tts-tam, VITS) -- synthesizes Tamil text to speech

Models are loaded lazily and cached so the UI starts instantly.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache

import numpy as np
import torch

# ----------------------------------------------------------------------------
# Configuration (override with environment variables)
# ----------------------------------------------------------------------------
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")   # tiny|base|small|medium|large-v3
MMS_TTS_MODEL = os.environ.get("MMS_TTS_MODEL", "facebook/mms-tts-tam")
WHISPER_LANG = os.environ.get("WHISPER_LANG", "ta")        # "ta" = Tamil

# MMS-TTS Tamil audio is produced at 16 kHz
TTS_SAMPLE_RATE = 16000

_lock = threading.Lock()
_device = "cuda" if torch.cuda.is_available() else "cpu"


def current_device() -> str:
    return _device


# ----------------------------------------------------------------------------
# Lazy model loaders
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _stt_pipe():
    """Load the Whisper transcriber (CTranslate2). int8 on CPU, fp16 on GPU."""
    from faster_whisper import WhisperModel

    load_kwargs = {"device": _device, "compute_type": "int8" if _device == "cpu" else "float16"}
    return WhisperModel(WHISPER_MODEL, **load_kwargs)


@lru_cache(maxsize=1)
def _tts_pipe():
    """Load the MMS-TTS Tamil VITS pipeline."""
    from transformers import pipeline

    return pipeline(
        task="text-to-speech",
        model=MMS_TTS_MODEL,
        device=0 if _device == "cuda" else -1,
    )


def warmup():
    """Optionally pre-load both models (call in a background thread at startup)."""
    with _lock:
        _stt_pipe()
        _tts_pipe()


# ----------------------------------------------------------------------------
# Audio helpers
# ----------------------------------------------------------------------------
def _to_mono_float32(audio) -> tuple[np.ndarray, int]:
    """
    Normalize Gradio's audio input to a float32 mono numpy array + sample rate.

    Gradio (type="numpy") gives (sample_rate, ndarray).
    """
    if isinstance(audio, tuple) and len(audio) == 2:
        sr, data = audio
    else:  # pragma: no cover - defensive
        raise ValueError("Expected audio as (sample_rate, numpy_array).")

    data = np.asarray(data)
    if data.ndim > 1:  # stereo -> mono
        data = data.mean(axis=1)
    # int16 -> float32 if needed
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / 32768.0
    else:
        data = data.astype(np.float32, copy=False)
    return data, int(sr)


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def transcribe(audio) -> str:
    """Tamil speech (Gradio numpy audio) -> Tamil text."""
    data, sr = _to_mono_float32(audio)
    if sr != 16000:
        # faster-whisper expects 16 kHz float32 mono when given a numpy array
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    with _lock:
        model = _stt_pipe()
    segments, info = model.transcribe(
        data,
        language=WHISPER_LANG,
        beam_size=5,
        vad_filter=True,          # skip silence
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text


def synthesize(text: str) -> tuple[int, np.ndarray]:
    """Tamil text -> (sample_rate, float32 mono audio) for Gradio playback."""
    if not text or not text.strip():
        raise ValueError("Nothing to synthesize: the text is empty.")

    with _lock:
        tts = _tts_pipe()
    result = tts(text.strip())

    # The transformers TTS pipeline returns a dict whose audio key varies by
    # version ("raw_audio" in >=4.39, "audio" earlier); handle both.
    if isinstance(result, dict):
        wave = None
        for key in ("raw_audio", "audio"):
            if key in result:
                wave = np.asarray(result[key]).squeeze()
                break
        if wave is None:  # unexpected schema
            raise RuntimeError(f"Unexpected TTS output keys: {list(result)}")
        sr = int(result.get("sampling_rate", TTS_SAMPLE_RATE))
    else:
        wave = np.asarray(result).squeeze()
        sr = TTS_SAMPLE_RATE

    wave = wave.astype(np.float32, copy=False)
    # Normalize to [-1, 1]: MMS-TTS/VITS returns int16-scaled samples.
    peak = float(np.abs(wave).max())
    if peak > 1.5:
        wave = wave / 32768.0
    return sr, wave


def process(audio) -> tuple[str, tuple[int, np.ndarray]]:
    """Full end-to-end: speech in -> (transcribed text, synthesized speech out)."""
    text = transcribe(audio)
    if not text:
        raise ValueError("No speech detected in the recording.")
    audio_out = synthesize(text)
    return text, audio_out
