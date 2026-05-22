import sys
import requests
import json
import time
import os
import glob
import subprocess
import socket
import gradio as gr

# =========================
# SETTINGS
# =========================

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
COMFY_URL = "http://127.0.0.1:8188/prompt"

# PATH COMFYUI
COMFY_PATH = r"D:\Ai_voice\ComfyUI-master"

# OUTPUT FOLDER
OUTPUT_DIR = r"D:\Ai_voice\ComfyUI-master\output"

# OLLAMA MODEL
OLLAMA_MODEL = "qwen3"

# IMAGE MODEL
CHECKPOINT_NAME = "realvisxlV50_v50LightningBakedvae.safetensors"


# =========================
# CHECK PORT
# =========================

def is_port_open(host, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect((host, port))
        s.close()
        return True
    except:
        return False


# =========================
# START COMFYUI
# =========================

def start_comfyui():
    if is_port_open("127.0.0.1", 8188):
        print("ComfyUI is already running.")
        return

    print("Starting ComfyUI...")

    # Tự động lấy đường dẫn Python hiện tại (môi trường ảo venv1 của bạn)
    current_python = sys.executable
    print(f"Using Python executable: {current_python}")

    subprocess.Popen(
        [
            current_python,
            "main.py",
            "--novram"
        ],
        cwd=COMFY_PATH
    )

    # Đợi server boot
    for i in range(60):
        if is_port_open("127.0.0.1", 8188):
            print("ComfyUI successfully started!")
            return
        time.sleep(2)

    raise Exception("ComfyUI failed to start within 120 seconds.")


# =========================
# GENERATE PROMPT
# =========================

def generate_prompt(user_input):
    prompt = f"""
You are a professional AI image prompt engineer.

Create an ultra detailed cinematic image prompt for:

{user_input}

Style:
- realistic
- ultra detailed
- cinematic lighting
- masterpiece
- 8k
- photorealistic
- high fashion
- professional photography

Only return the final image prompt.
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        data = response.json()
        return data["response"]
    except Exception as e:
        print(f"Lỗi kết nối tới Ollama: {e}")
        return user_input  # Trả về prompt gốc nếu Ollama lỗi


# =========================
# GET LATEST IMAGE
# =========================

def get_latest_image():
    files = glob.glob(os.path.join(OUTPUT_DIR, "*.png"))
    if not files:
        return None

    latest_file = max(files, key=os.path.getctime)
    return latest_file


# =========================
# GENERATE IMAGE
# =========================

def generate_image(user_input):
    final_prompt = generate_prompt(user_input)

    workflow = {
        "prompt": {
            "3": {
                "inputs": {
                    "seed": int(time.time()),
                    "steps": 20,
                    "cfg": 7,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0]
                },
                "class_type": "KSampler"
            },
            "4": {
                "inputs": {
                    "ckpt_name": CHECKPOINT_NAME
                },
                "class_type": "CheckpointLoaderSimple"
            },
            "5": {
                "inputs": {
                    "width": 768,
                    "height": 768,
                    "batch_size": 1
                },
                "class_type": "EmptyLatentImage"
            },
            "6": {
                "inputs": {
                    "text": final_prompt,
                    "clip": ["4", 1]
                },
                "class_type": "CLIPTextEncode"
            },
            "7": {
                "inputs": {
                    "text": "low quality, blurry, bad anatomy, deformed, extra fingers, cropped, worst quality, jpeg artifacts",
                    "clip": ["4", 1]
                },
                "class_type": "CLIPTextEncode"
            },
            "8": {
                "inputs": {
                    "samples": ["3", 0],
                    "vae": ["4", 2]
                },
                "class_type": "VAEDecode"
            },
            "9": {
                "inputs": {
                    "filename_prefix": "AI_Image",
                    "images": ["8", 0]
                },
                "class_type": "SaveImage"
            }
        }
    }

    try:
        # Gửi yêu cầu vẽ sang ComfyUI
        response = requests.post(COMFY_URL, json=workflow)
        # Lấy thời gian lúc bắt đầu gửi lệnh vẽ để làm mốc
        start_time = time.time()
    except Exception as e:
        return None, f"Không thể gửi yêu cầu tới ComfyUI: {e}"

    print("Đang tạo ảnh... ComfyUI đang xử lý (vui lòng đợi)...")

    # Vòng lặp thông minh: Đợi tối đa 5 phút (300 giây) hoặc đến khi có ảnh mới xuất hiện
    latest_image = None
    for _ in range(150):  # 150 lần * 2 giây = 300 giây
        time.sleep(2)

        current_latest = get_latest_image()
        if current_latest:
            # Kiểm tra xem file ảnh này được tạo ra SAU KHI chúng ta ấn nút Submit hay không
            file_creation_time = os.path.getctime(current_latest)
            if file_creation_time > start_time:
                latest_image = current_latest
                print(f"Đã tìm thấy ảnh mới sau {int(time.time() - start_time)} giây!")
                break

    if latest_image is None:
        return None, f"Quá thời gian chờ (300s) hoặc không tìm thấy ảnh output trong thư mục: {OUTPUT_DIR}"

    return latest_image, final_prompt


# =========================
# START COMFYUI AUTO
# =========================

start_comfyui()

# =========================
# UI (GRADIO)
# =========================

demo = gr.Interface(
    fn=generate_image,
    inputs=gr.Textbox(
        label="Enter image idea",
        placeholder="beautiful asian fashion model in tokyo"
    ),
    outputs=[
        gr.Image(label="Generated Image"),
        gr.Textbox(label="Final Prompt")
    ],
    title="FREE AI IMAGE GENERATOR",
    theme="soft"
)

# =========================
# RUN
# =========================

if __name__ == "__main__":
    demo.launch(
        share=False,
        allowed_paths=[OUTPUT_DIR]  # Ép Gradio cho phép đọc và hiển thị ảnh từ thư mục output của ComfyUI
    )