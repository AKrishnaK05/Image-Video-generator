import os
import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler, DiffusionPipeline, DPMSolverMultistepScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import gradio as gr
import numpy as np
from PIL import Image

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Load Image Generation Model (SDXL-Lightning 4-step)
print("Loading Image Model (SDXL-Lightning)...")
base = "stabilityai/stable-diffusion-xl-base-1.0"
repo = "ByteDance/SDXL-Lightning"
ckpt = "sdxl_lightning_4step_unet.safetensors"

unet = UNet2DConditionModel.from_config(base, subfolder="unet").to(device, dtype)
unet.load_state_dict(load_file(hf_hub_download(repo, ckpt), device=device))
image_pipe = StableDiffusionXLPipeline.from_pretrained(base, unet=unet, torch_dtype=dtype, variant="fp16").to(device)
image_pipe.scheduler = EulerDiscreteScheduler.from_config(image_pipe.scheduler.config, timestep_spacing="trailing")

# Load Video Generation Model (Zeroscope V2 XL)
print("Loading Video Model (Zeroscope)...")
video_pipe = DiffusionPipeline.from_pretrained("cerspense/zeroscope_v2_576w", torch_dtype=dtype).to(device)
video_pipe.scheduler = DPMSolverMultistepScheduler.from_config(video_pipe.scheduler.config)
video_pipe.enable_model_cpu_offload()

def generate_image(prompt):
    image = image_pipe(prompt, num_inference_steps=4, guidance_scale=0).images[0]
    return image

def generate_video(prompt):
    # Generating 16 frames for a short video
    video_frames = video_pipe(prompt, num_frames=16, num_inference_steps=25).frames[0]

    # Save video to a temporary file
    video_path = "output_video.mp4"
    from diffusers.utils import export_to_video
    export_to_video(video_frames, video_path)
    return video_path

# Gradio UI Implementation
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Fast AI Image & Video Generator")
    gr.Markdown("Generate stunning images and videos in seconds using SDXL-Lightning and Zeroscope on Google Colab.")

    with gr.Tabs():
        # Image Tab
        with gr.TabItem("🖼️ Text-to-Image"):
            with gr.Row():
                with gr.Column():
                    img_prompt = gr.Textbox(label="Prompt", placeholder="A mystical forest with glowing mushrooms...", lines=3)
                    img_btn = gr.Button("Generate Image", variant="primary")
                with gr.Column():
                    img_output = gr.Image(label="Generated Image")
            img_btn.click(fn=generate_image, inputs=img_prompt, outputs=img_output)

        # Video Tab
        with gr.TabItem("🎬 Text-to-Video"):
            with gr.Row():
                with gr.Column():
                    vid_prompt = gr.Textbox(label="Prompt", placeholder="A beautiful sunset over the ocean, cinematic motion...", lines=3)
                    vid_btn = gr.Button("Generate Video", variant="primary")
                with gr.Column():
                    vid_output = gr.Video(label="Generated Video")
            vid_btn.click(fn=generate_video, inputs=vid_prompt, outputs=vid_output)

    gr.Markdown("---")
    gr.Markdown("Built for Google Colab. Remember to use a **GPU T4** runtime.")

if __name__ == "__main__":
    # share=True is required for Colab external link
    demo.launch(share=True, debug=True)
