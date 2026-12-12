"""Smoke test: import the pipeline, run TTS on a Tamil string, and (optionally)
round-trip a synthetic audio buffer through STT. Downloads models on first run.

Usage:
    python verify.py            # TTS-only check (no microphone needed)
"""
from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pipeline

    print(f"[device] {pipeline.current_device()}")

    # --- TTS check ---
    tamil_text = "\u0ba8\u0bbe\u0ba3\u0bcd \u0ba4\u0bae\u0bbf\u0bb4\u0bcd."
    print(f"[tts] synthesizing: {tamil_text!r}")
    sr, wave = pipeline.synthesize(tamil_text)
    print(f"[tts] OK -> sample_rate={sr}, samples={wave.shape[0]}, "
          f"dur={wave.shape[0] / sr:.2f}s, peak={np.abs(wave).max():.3f}")

    # --- STT check (feed the synthesized audio back through Whisper) ---
    print("[stt] transcribing synthesized audio back to text...")
    fake_gradio_audio = (sr, wave)
    text = pipeline.transcribe(fake_gradio_audio)
    print(f"[stt] OK -> {text!r}")

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
