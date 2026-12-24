"""Optional local GPU inference. Imports are lazy so the base app works without GPU packages."""
from pathlib import Path
import uuid

def _output(ext):
    p = Path("output/motion")
    p.mkdir(parents=True, exist_ok=True)
    return str(p / (uuid.uuid4().hex + ext))

def generate_image(prompt, steps=30):
    import torch
    from diffusers import StableDiffusionXLPipeline
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local generation.")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
        variant="fp16", use_safetensors=True)
    pipe.enable_model_cpu_offload()
    image = pipe(prompt, num_inference_steps=steps).images[0]
    path = _output(".png")
    image.save(path)
    return path

def generate_video(prompt, steps=30):
    import torch
    from diffusers import WanPipeline, AutoencoderKLWan
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local generation.")
    model = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    frames = pipe(prompt=prompt, height=480, width=832, num_frames=49,
                  num_inference_steps=steps).frames[0]
    path = _output(".mp4")
    export_to_video(frames, path, fps=16)
    return path

def enhance_prompt(prompt):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local director.")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
    messages = [{"role": "user", "content": "Rewrite this as one concise cinematic video prompt describing subject, motion, camera and lighting. Return only the prompt: " + prompt}]
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(inputs, max_new_tokens=384, do_sample=False)
    result = tok.decode(out[0, inputs.shape[-1]:], skip_special_tokens=True)
    return result.split("</think>")[-1].strip() or prompt

def generate_image_video(prompt, image_path, steps=30):
    import torch
    from PIL import Image, ImageOps
    from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
    from transformers import CLIPVisionModel
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local generation.")
    model = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
    encoder = CLIPVisionModel.from_pretrained(model, subfolder="image_encoder", torch_dtype=torch.float32)
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(model, image_encoder=encoder, vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    with Image.open(image_path) as im:
        image = ImageOps.fit(im.convert("RGB"), (832, 480))
    frames = pipe(image=image, prompt=prompt, height=480, width=832,
                  num_frames=49, num_inference_steps=steps).frames[0]
    path = _output(".mp4")
    export_to_video(frames, path, fps=16)
    return path

def fit_clip(source, destination, duration, width, height):
    import os
    from renderer import run_ffmpeg, FFMPEG
    from config import FPS
    temp = destination + ".tmp.mp4"
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
          f"crop={width}:{height},setsar=1,fps={FPS},format=yuv420p")
    try:
        run_ffmpeg([FFMPEG, "-y", "-stream_loop", "-1", "-i", source,
                    "-t", str(max(0.1, float(duration))), "-vf", vf,
                    "-an", "-c:v", "libx264", "-preset", "veryfast", temp])
        os.replace(temp, destination)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
