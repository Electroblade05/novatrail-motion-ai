# NovaTrail Motion Studio

## Keep the main creator lightweight

The main **AI Video Creator** uses the normal image-animation, stock-media, and hybrid workflows. It does not load large GPU models or render a second set of visuals.

Experimental local GPU generation is isolated in **Motion Studio** (the separate Streamlit page). This avoids doing the normal scene render and then replacing it with another render.

## Install

1. Use a local computer with a compatible NVIDIA CUDA GPU. Hosted Streamlit and Android phones are not supported GPU backends for these models.
2. Install a PyTorch build matching your CUDA driver from https://pytorch.org/get-started/locally/.
3. Install the optional packages: `pip install -r requirements-motion.txt`.
4. Start the app with `streamlit run app.py` and open **Motion Studio** from the page navigation.

Motion Studio offers SDXL image generation, Wan 2.1 text-to-video, prompt enhancement, and Wan 2.1 image-to-video from an uploaded image. Model files download on first use and can be very large. CPU offload reduces VRAM pressure but still needs substantial system RAM and does not make the models suitable for every computer.

## Known limitations

- GPU inference has not been verified on every CUDA/GPU combination. The automated checks validate Python syntax and base-app imports; they do not claim to test model inference.
- Wan I2V 14B is especially demanding. If it fails to load, use text-to-video or image generation, or use a machine with more memory.
- Generated visuals can contain factual errors. Check scientific details before publishing.
- Check each model's current licence and terms before commercial use.
- FFmpeg is required for video rendering. Debian/Streamlit deployments install the Noto fonts listed in `packages.txt`.

Upstream model references: https://github.com/Wan-Video/Wan2.1 and https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers
