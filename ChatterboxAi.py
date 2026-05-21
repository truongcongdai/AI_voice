
import gradio as gr
from chatterbox.tts import ChatterboxTTS
import torchaudio
import torch
import uuid
import subprocess
import os

# =========================
# LOAD MODEL
# =========================
model = ChatterboxTTS.from_pretrained(device="cuda")

# =========================
# PRESETS
# =========================
VOICE_PRESETS = {
    "Storytelling Mike": {
        "emotion": 0.6,
        "similarity": 0.8,
        "speed": 0.85
    },

    "Horror Narrator": {
        "emotion": 0.8,
        "similarity": 0.9,
        "speed": 0.75
    },

    "Documentary": {
        "emotion": 0.4,
        "similarity": 0.6,
        "speed": 0.95
    },

    "TikTok Fast": {
        "emotion": 0.5,
        "similarity": 0.7,
        "speed": 1.15
    },

    "Emotional Drama": {
        "emotion": 0.9,
        "similarity": 0.85,
        "speed": 0.8
    }
}

# =========================
# CHANGE SPEED
# =========================
def change_speed(input_file, output_file, speed):

    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-filter:a",
            f"atempo={speed}",
            output_file
        ],
        capture_output=True,
        text=True
    )

    print(result.stdout)
    print(result.stderr)

    if not os.path.exists(output_file):
        raise Exception("FFmpeg failed")

    return output_file


# =========================
# APPLY PRESET
# =========================
def apply_preset(preset_name):

    preset = VOICE_PRESETS[preset_name]

    return (
        preset["emotion"],
        preset["similarity"],
        preset["speed"]
    )


# =========================
# GENERATE VOICE
# =========================
def generate_voice(
    text,
    audio_prompt,
    emotion,
    similarity,
    speed
):

    try:

        # VALIDATE
        if not text.strip():
            raise gr.Error("Please enter text")

        if audio_prompt is None:
            raise gr.Error("Please upload reference voice")

        raw_output = f"{uuid.uuid4()}_raw.wav"
        final_output = f"{uuid.uuid4()}.wav"

        print("START GENERATING")

        # =========================
        # SPLIT PARAGRAPHS
        # =========================
        paragraphs = [
            p.strip()
            for p in text.split("\n\n")
            if p.strip()
        ]

        all_wavs = []

        # =========================
        # GENERATE EACH PARAGRAPH
        # =========================
        for paragraph in paragraphs:

            print("GENERATING:")
            print(paragraph)

            wav = model.generate(
                text=paragraph,
                audio_prompt_path=audio_prompt,
                exaggeration=float(emotion),
                cfg_weight=float(similarity)
            )

            # FIX TENSOR
            if wav.dim() == 3:
                wav = wav.squeeze(0)

            if wav.dim() == 1:
                wav = wav.unsqueeze(0)

            all_wavs.append(wav)

            # ADD SILENCE
            silence = torch.zeros(
                (1, int(model.sr * 0.7))
            )

            all_wavs.append(silence)

        # =========================
        # MERGE AUDIO
        # =========================
        wav = torch.cat(all_wavs, dim=1)

        print("FINAL SHAPE:", wav.shape)

        # SAVE RAW
        torchaudio.save(
            raw_output,
            wav.cpu(),
            model.sr
        )

        print("RAW SAVED")

        # CHANGE SPEED
        change_speed(
            raw_output,
            final_output,
            speed
        )

        print("SPEED APPLIED")

        # DELETE RAW
        if os.path.exists(raw_output):
            os.remove(raw_output)

        # CHECK
        if not os.path.exists(final_output):
            raise Exception("Final audio not found")

        print("DONE")

        return final_output, final_output

    except Exception as e:

        print("ERROR:", str(e))

        raise gr.Error(str(e))


# =========================
# UI
# =========================
with gr.Blocks(
    title="Chatterbox AI Voice"
) as app:

    gr.Markdown("# Chatterbox AI Storytelling")
    gr.Markdown("Local cinematic AI narrator")

    with gr.Row():

        with gr.Column():

            text_input = gr.Textbox(
                label="Story Text",
                lines=15,
                placeholder="""
Scene 1...




Scene 2...




Scene 3...
"""
            )

            audio_prompt = gr.Audio(
                label="Reference Voice",
                type="filepath"
            )

            # =========================
            # PRESET
            # =========================
            preset_dropdown = gr.Dropdown(
                choices=list(VOICE_PRESETS.keys()),
                value="Storytelling Mike",
                label="Narrator Preset"
            )

            emotion_slider = gr.Slider(
                minimum=0,
                maximum=1,
                value=0.6,
                step=0.1,
                label="Emotion"
            )

            similarity_slider = gr.Slider(
                minimum=0,
                maximum=1,
                value=0.8,
                step=0.1,
                label="Similarity"
            )

            speed_slider = gr.Slider(
                minimum=0.5,
                maximum=2.0,
                value=0.85,
                step=0.05,
                label="Speed"
            )

            generate_btn = gr.Button(
                "Generate Voice",
                variant="primary"
            )

        with gr.Column():

            audio_output = gr.Audio(
                label="Preview",
                type="filepath"
            )

            download_output = gr.File(
                label="Download WAV"
            )

    # =========================
    # PRESET EVENT
    # =========================
    preset_dropdown.change(
        fn=apply_preset,
        inputs=preset_dropdown,
        outputs=[
            emotion_slider,
            similarity_slider,
            speed_slider
        ]
    )

    # =========================
    # GENERATE EVENT
    # =========================
    generate_btn.click(
        fn=generate_voice,
        inputs=[
            text_input,
            audio_prompt,
            emotion_slider,
            similarity_slider,
            speed_slider
        ],
        outputs=[
            audio_output,
            download_output
        ]
    )

# =========================
# RUN APP
# =========================
app.launch(
    server_name="127.0.0.1",
    server_port=7861,
    share=False
)
