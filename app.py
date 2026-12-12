"""
Tamil Speech-to-Text-to-Speech web app (Gradio).

Run:  python app.py
Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import threading
import time

import gradio as gr

import pipeline

# ---------------------------------------------------------------------------
# Wrapped UI functions with status text
# ---------------------------------------------------------------------------
def run_end_to_end(audio):
    if audio is None:
        raise gr.Error("Record or upload some Tamil speech first.")
    t0 = time.time()
    text, (sr, wave) = pipeline.process(audio)
    dt = time.time() - t0
    status = (
        f"Device: {pipeline.current_device().upper()}  |  "
        f"Transcribed {len(text)} chars  |  took {dt:.1f}s"
    )
    return text, (sr, wave), status


def run_stt(audio):
    if audio is None:
        raise gr.Error("Record or upload some Tamil speech first.")
    t0 = time.time()
    text = pipeline.transcribe(audio)
    dt = time.time() - t0
    return text, f"STT done in {dt:.1f}s ({pipeline.current_device().upper()})"


def run_tts(text):
    if not text or not text.strip():
        raise gr.Error("Enter some Tamil text.")
    t0 = time.time()
    sr, wave = pipeline.synthesize(text)
    dt = time.time() - t0
    return (sr, wave), f"TTS done in {dt:.1f}s ({pipeline.current_device().upper()})"


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
CSS = """
.gradio-container { max-width: 960px !important; margin: auto; }
footer { visibility: hidden; }
"""

with gr.Blocks(title="Tamil STT \u2192 TTS", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # \U0001F3A4 Tamil Speech \u2192 Text \u2192 Speech
        **STT**: Whisper (faster-whisper, `%s`)   |   **TTS**: Meta MMS-TTS Tamil (`%s`)
        Record or upload Tamil speech, watch it get transcribed, then hear it spoken back.
        """
        % (pipeline.WHISPER_MODEL, pipeline.MMS_TTS_MODEL)
    )

    status = gr.Markdown("*Models load on first use \u2014 the first request is slower.*")

    with gr.Tab("\u26a1 End-to-End"):
        with gr.Row():
            with gr.Column():
                e2e_in = gr.Audio(
                    label="1. Speak / upload Tamil",
                    sources=["microphone", "upload"],
                    type="numpy",
                )
                e2e_btn = gr.Button("Transcribe + Speak back", variant="primary")
            with gr.Column():
                e2e_text = gr.Textbox(
                    label="2. Detected text", lines=4,
                    placeholder="\u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u0bb5\u0bbe\u0bbf\u0ba9\u0bcd \u0b87\u0ba8\u0bcd\u0ba4\u0bc1 \u0ba4\u0bca\u0bb4\u0bc1\u0bb5\u0bbe\u0bb0\u0bcd\u0b95\u0bb3\u0bcd ...",
                )
                e2e_out = gr.Audio(label="3. Synthesized speech", type="numpy")

        e2e_btn.click(run_end_to_end, inputs=e2e_in, outputs=[e2e_text, e2e_out, status])

    with gr.Tab("\U0001F4DD Speech to Text"):
        stt_in = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Tamil speech")
        stt_btn = gr.Button("Transcribe", variant="primary")
        stt_text = gr.Textbox(label="Detected text", lines=4)
        stt_btn.click(run_stt, inputs=stt_in, outputs=[stt_text, status])

    with gr.Tab("\U0001F50A Text to Speech"):
        tts_text = gr.Textbox(
            label="Tamil text", lines=3,
            value="\u0ba8\u0bbe\u0ba3\u0bcd \u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u0baa\u0bcd\u0bb2\u0bae\u0bcd \u0b9a\u0bc6\u0baf\u0bcd\u0baf\u0bc1\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd\u0ba9\u0bc7\u0ba9\u0bcd.",
        )
        tts_btn = gr.Button("Speak", variant="primary")
        tts_out = gr.Audio(label="Synthesized speech", type="numpy")
        tts_btn.click(run_tts, inputs=tts_text, outputs=[tts_out, status])

    gr.Markdown(
        "<small>Tip: set env <code>WHISPER_MODEL=large-v3</code> for better accuracy "
        "(slower on CPU). %s is set as the active Whisper language.</small>" % pipeline.WHISPER_LANG
    )


if __name__ == "__main__":
    import sys

    # Avoid Windows cp1252 console crashes when echoing Tamil text.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # Pre-load models in the background so the first click is fast.
    threading.Thread(target=pipeline.warmup, daemon=True).start()
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
