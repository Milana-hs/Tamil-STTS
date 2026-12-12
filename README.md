# Tamil Speech → Text → Speech (STT → TTS)

An end-to-end, browser-based pipeline for **Tamil**:

```
🎤 Tamil speech  ──▶  Whisper STT  ──▶  Tamil text  ──▶  MMS-TTS  ──▶  🔊 Tamil speech
```

| Stage | Model | Why |
|-------|-------|-----|
| **STT** | Whisper via [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (`small`) | Simplest to demo, strong multilingual (incl. Tamil), runs on CPU. |
| **TTS** | Meta **MMS-TTS Tamil** [`facebook/mms-tts-tam`](https://huggingface.co/facebook/mms-tts-tam) | Fastest to install, free, decent Tamil voice quality. |
| **UI** | [Gradio](https://www.gradio.app/) | Record/upload in the browser, play back instantly. |

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> Needs `ffmpeg` on PATH for microphone audio decoding. Install with
> `winget install Gyan.FFmpeg` (or `choco install ffmpeg`) if it is missing.

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Opens **http://127.0.0.1:7860**. First click is slower while models download/load.

Three tabs:
- **⚡ End-to-End** — record → transcribe → speak back in one click.
- **📝 Speech to Text** — transcription only.
- **🔊 Text to Speech** — type Tamil text, hear it.

## Configuration (environment variables)

| Variable | Default | Notes |
|----------|---------|-------|
| `WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`. Bigger = more accurate, slower on CPU. |
| `WHISPER_LANG` | `ta` | Set the transcription language (Tamil). |
| `MMS_TTS_MODEL` | `facebook/mms-tts-tam` | Swap for another MMS-TTS language if desired. |

Example:

```powershell
$env:WHISPER_MODEL = "base"; .\.venv\Scripts\python.exe app.py
```

## GPU (optional)

The code auto-detects CUDA. On this machine a GTX 1650 (4 GB) is present but the
installed PyTorch is CPU-only. To enable GPU, reinstall a CUDA build of PyTorch
and `Whisper` will use `float16` + the MMS-TTS pipeline runs on `cuda:0`.

## Swapping to AI4Bharat models

This project uses Whisper + MMS-TTS for a zero-friction demo. To use Tamil-specific
AI4Bharat models instead:

- **STT → Vakyansh**: replace `pipeline._stt_pipe()` / `transcribe()` with an
  AI4Bharat Vakyansh Tamil model (or the `indic-stt` / Coqui-based release).
- **TTS → Indic-TTS**: replace `_tts_pipe()` / `synthesize()` with an
  [AI4Bharat Indic-TTS](https://huggingface.co/lium-tts/Indic-TTS-ML-Tamil)
  (IndicTac / VITS) checkpoint. The `synthesize()` function only needs to return
  `(sample_rate, float32_mono_numpy)` — the UI stays unchanged.

## Project layout

```
Tamil-STTS/
├── app.py            # Gradio UI
├── pipeline.py       # STT + TTS loading & processing (swap models here)
├── requirements.txt  # Pinned dependencies
└── README.md
```
