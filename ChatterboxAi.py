import gradio as gr
from chatterbox.tts import ChatterboxTTS
import torchaudio
import torch
import uuid
import subprocess
import os
import tempfile
import re

# ==========================================
# DEVICE
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("USING DEVICE:", DEVICE)

# ==========================================
# LOAD MODEL
# ==========================================
model = ChatterboxTTS.from_pretrained(device=DEVICE)

# ==========================================
# PRESETS
# ==========================================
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


# ==========================================
# APPLY PRESET
# ==========================================
def apply_preset(preset_name):

    preset = VOICE_PRESETS[preset_name]

    return (
        preset["emotion"],
        preset["similarity"],
        preset["speed"]
    )


# ==========================================
# CLEAN TEXT
# ==========================================
def clean_text(text):

    text = text.replace("\r", "")

    # remove too many empty lines
    text = re.sub(r'\n{4,}', '\n\n', text)

    return text.strip()


# ==========================================
# SPLIT LONG TEXT
# ==========================================
def split_text(text, max_chars=700):

    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current = ""

    for sentence in sentences:

        if len(current) + len(sentence) < max_chars:
            current += " " + sentence

        else:
            chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    return chunks


# ==========================================
# FIX REFERENCE AUDIO
# ==========================================
def fix_reference_audio(audio_prompt):

    fixed_prompt = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ).name

    ref_wav, ref_sr = torchaudio.load(audio_prompt)

    # stereo -> mono
    if ref_wav.shape[0] > 1:
        ref_wav = ref_wav.mean(dim=0, keepdim=True)

    # resample
    if ref_sr != 24000:

        resampler = torchaudio.transforms.Resample(
            ref_sr,
            24000
        )

        ref_wav = resampler(ref_wav)

    # normalize
    ref_wav = ref_wav / ref_wav.abs().max()

    torchaudio.save(
        fixed_prompt,
        ref_wav,
        24000
    )

    return fixed_prompt


# ==========================================
# CHANGE SPEED
# ==========================================
def change_speed(input_file, output_file, speed):

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-filter:a",
            f"atempo={speed}",
            output_file
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return output_file


# ==========================================
# SAFE GENERATE
# ==========================================
def safe_generate(
    text_chunk,
    fixed_prompt,
    emotion,
    similarity
):

    try:

        with torch.no_grad():

            wav = model.generate(
                text=text_chunk,
                audio_prompt_path=fixed_prompt,
                exaggeration=float(emotion),
                cfg_weight=float(similarity)
            )

        # fix tensor
        if wav.dim() == 3:
            wav = wav.squeeze(0)

        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        return wav.cpu()

    except RuntimeError as e:

        # auto recover CUDA crash
        if "CUDA" in str(e):

            print("CUDA FAILED -> RESET")

            torch.cuda.empty_cache()

            raise gr.Error(
                "CUDA memory overload.\n"
                "Try smaller text blocks (~500-700 chars)."
            )

        raise e


# ==========================================
# GENERATE VOICE
# ==========================================
def generate_voice(
    text,
    audio_prompt,
    emotion,
    similarity,
    speed
):

    try:

        # -------------------
        # VALIDATE
        # -------------------
        if not text.strip():
            raise gr.Error("Please enter text")

        if audio_prompt is None:
            raise gr.Error("Please upload reference voice")

        text = clean_text(text)

        # -------------------
        # FIX AUDIO
        # -------------------
        fixed_prompt = fix_reference_audio(audio_prompt)

        # -------------------
        # SPLIT PARAGRAPHS
        # -------------------
        paragraphs = [
            p.strip()
            for p in text.split("\n\n")
            if p.strip()
        ]

        all_wavs = []

        # -------------------
        # GENERATE
        # -------------------
        for paragraph in paragraphs:

            # split long paragraph
            chunks = split_text(
                paragraph,
                max_chars=700
            )

            for chunk in chunks:

                print("GENERATING:")
                print(chunk[:100])

                wav = safe_generate(
                    chunk,
                    fixed_prompt,
                    emotion,
                    similarity
                )

                all_wavs.append(wav)

                # silence between chunks
                silence = torch.zeros(
                    (1, int(model.sr * 0.6))
                )

                all_wavs.append(silence)

                # clear vram
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

        # -------------------
        # MERGE
        # -------------------
        final_wav = torch.cat(all_wavs, dim=1)

        raw_output = f"{uuid.uuid4()}_raw.wav"
        final_output = f"{uuid.uuid4()}.wav"

        torchaudio.save(
            raw_output,
            final_wav,
            model.sr
        )

        # -------------------
        # SPEED
        # -------------------
        change_speed(
            raw_output,
            final_output,
            speed
        )

        # cleanup
        if os.path.exists(raw_output):
            os.remove(raw_output)

        if os.path.exists(fixed_prompt):
            os.remove(fixed_prompt)

        return final_output, final_output

    except Exception as e:

        print("ERROR:", str(e))

        raise gr.Error(str(e))


# ==========================================
# UI
# ==========================================
with gr.Blocks(
    title="Chatterbox AI Voice"
) as app:

    gr.Markdown("# Chatterbox AI Storytelling")
    gr.Markdown(
        "Cinematic AI Narrator with long-text support"
    )

    with gr.Row():

        # ==================================
        # LEFT
        # ==================================
        with gr.Column():

            text_input = gr.Textbox(
                label="Story Text",
                lines=20,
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

        # ==================================
        # RIGHT
        # ==================================
        with gr.Column():

            audio_output = gr.Audio(
                label="Preview",
                type="filepath"
            )

            download_output = gr.File(
                label="Download WAV"
            )

    # ======================================
    # EVENTS
    # ======================================
    preset_dropdown.change(
        fn=apply_preset,
        inputs=preset_dropdown,
        outputs=[
            emotion_slider,
            similarity_slider,
            speed_slider
        ]
    )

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

# ==========================================
# RUN
# ==========================================
app.launch(
    server_name="127.0.0.1",
    server_port=7861,
    share=False
)