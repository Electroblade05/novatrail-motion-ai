# Motion Studio (experimental)
 
The original app remains available via app.py. Motion Studio is a separate Streamlit page for local generation, not yet integrated into the original automatic scene pipeline.

## Local setup
Use Python 3.10 or 3.11 and an NVIDIA CUDA GPU. Install a compatible PyTorch CUDA build for your driver first (see https://pytorch.org/get-started/locally/), then:
```
pip install -r requirements-motion.txt
streamlit run app.py
```
Select Motion Studio in the sidebar. Model downloads require internet, disk space and possibly model access acceptance. GPU memory and system RAM requirements vary; CPU offloading helps but is not a guarantee. Streamlit Cloud free hosting is not a GPU worker. Do not install the GPU requirements there unless supported.

## Backends
- DeepSeek R1 Distill Qwen 1.5B: optional prompt enhancement, not a video model.
- SDXL base 1.0: text-to-image.
- Wan 2.1 T2V 1.3B: text-to-video, 49 frames at 16 fps. This is actual generated motion, not a pan/zoom.
- Existing app: narration, stock, captions, scene editing and final rendering.

Generated clips are downloadable individually. Image-to-video, automatic scene integration, remote GPU jobs and full end-to-end GPU testing are not implemented yet. GPU inference has not been verified in this environment. Check model licenses and media rights before commercial use; generated factual visuals may be inaccurate.

Upstream: https://github.com/Wan-Video/Wan2.1 ; https://github.com/deepseek-ai/DeepSeek-R1 ; https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 . Models are downloaded rather than vendored.
