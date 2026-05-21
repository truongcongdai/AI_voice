import asyncio
import edge_tts
import gradio as gr
import uuid

VOICE_OPTIONS = {
     "Nữ Việt Nam - HoaiMy": "vi-VN-HoaiMyNeural",
    "Nam Việt Nam - NamMinh": "vi-VN-NamMinhNeural",

    # ENGLISH NORMAL
    "English Female - Jenny": "en-US-JennyNeural",
    "English Male - Guy": "en-US-GuyNeural",

    # STORYTELLING / WARM
    "Story Male - Davis": "en-US-DavisNeural",
    "Story Male - Tony": "en-US-TonyNeural",
    "Story Female - Aria": "en-US-AriaNeural",
    "Story Female - Sara": "en-US-SaraNeural",

    # DEEP / CINEMATIC
    "Deep Male - Christopher": "en-US-ChristopherNeural",
    "Deep Male - Eric": "en-US-EricNeural",

    # JAPAN
    "Japanese Female": "ja-JP-NanamiNeural",

    # KOREA
    "Korean Female": "ko-KR-SunHiNeural"
}


# FIX RATE
def safe_rate(rate):

    rate = int(rate)

    # vùng Edge TTS VN dễ lỗi
    if -15 <= rate <= 15:
        rate = 0

    return f"{rate:+d}%"


# FIX VOLUME
def safe_volume(volume):

    volume = int(volume)

    # giới hạn volume tránh crash
    if volume > 30:
        volume = 30

    return f"{volume:+d}%"


# CLEAN TEXT
def process_text(text):

    paragraphs = text.splitlines()

    cleaned = []

    for p in paragraphs:

        p = p.strip()

        if p:
            cleaned.append(p)

    return cleaned


async def generate_voice(text, voice_name, rate, volume):

    if not text.strip():
        raise Exception("Vui lòng nhập nội dung")

    voice = VOICE_OPTIONS[voice_name]

    # xử lý nhiều đoạn
    paragraphs = process_text(text)

    # pause giữa các đoạn
    final_text = " ... ".join(paragraphs)

    output_file = f"{uuid.uuid4()}.mp3"

    print("TEXT:", final_text)
    print("RATE:", safe_rate(rate))
    print("VOLUME:", safe_volume(volume))

    communicate = edge_tts.Communicate(
        text=final_text,
        voice=voice,
        rate=safe_rate(rate),
        volume=safe_volume(volume)
    )

    await communicate.save(output_file)

    return output_file


def create_voice(text, voice_name, rate, volume):

    try:

        output = asyncio.run(
            generate_voice(
                text,
                voice_name,
                rate,
                volume
            )
        )

        print("VOICE CREATED:", output)

        return output, output

    except Exception as e:

        print("ERROR:", str(e))

        raise gr.Error(str(e))


with gr.Blocks(
    title="AI Voice Generator",
    theme=gr.themes.Soft()
) as app:

    gr.Markdown("# AI Voice Generator")
    gr.Markdown("Tạo giọng đọc AI miễn phí bằng Edge TTS")

    with gr.Row():

        with gr.Column():

            text_input = gr.Textbox(
                label="Nội dung cần đọc",
                lines=14,
                placeholder="Nhập nội dung..."
            )

            voice_dropdown = gr.Dropdown(
                choices=list(VOICE_OPTIONS.keys()),
                value="Nữ Việt Nam - HoaiMy",
                label="Chọn giọng đọc"
            )

            rate_slider = gr.Slider(
                minimum=-50,
                maximum=50,
                value=0,
                step=5,
                label="Tốc độ đọc (%)"
            )

            volume_slider = gr.Slider(
                minimum=-50,
                maximum=30,
                value=0,
                step=5,
                label="Âm lượng (%)"
            )

            generate_btn = gr.Button(
                "Tạo Voice",
                variant="primary"
            )

        with gr.Column():

            audio_output = gr.Audio(
                label="Nghe thử",
                type="filepath"
            )

            download_output = gr.File(
                label="Tải file MP3"
            )

    generate_btn.click(
        fn=create_voice,
        inputs=[
            text_input,
            voice_dropdown,
            rate_slider,
            volume_slider
        ],
        outputs=[
            audio_output,
            download_output
        ]
    )

app.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False
)