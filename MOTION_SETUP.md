# Motion Studio and scene integration

Install a compatible CUDA PyTorch build and then pip install -r requirements-motion.txt. Run streamlit run app.py locally. See https://pytorch.org/get-started/locally/ . GPU model downloads are large and may require substantial RAM and VRAM. Cloud Streamlit is not a GPU backend.

Motion Studio supports text-to-image, text-to-video, prompt enhancement and image-to-video with an uploaded image. In AI Video Creator, enable the GPU motion checkbox to replace each scene with generated video. Image-to-video requires an existing scene image (choose Image Animation); text-to-video uses the scene prompt. The existing pipeline still renders its usual visuals first, so this experimental mode does extra work. Generated clips are looped/cropped to match narration duration and aspect ratio; they are not extended by the model. Captions and audio use the existing pipeline. Errors stop generation rather than silently substituting a still image.

I2V uses Wan 2.1 14B, much larger than the 1.3B text-to-video model. CPU offload may still need substantial system RAM. Model downloads and GPU inference have not been tested here. Check model licenses and footage rights for commercial use. Generated visuals can be scientifically inaccurate.

Font: packages.txt installs fonts-noto-core on Debian/Streamlit; config.py points to the system Noto directory instead of the invalid bundled font. For local non-Debian systems install Noto Sans Devanagari and configure FONT_DIR and FONT_PATH in config.py to point to the installed font directory/file. FFmpeg needs libass for subtitles.

Upstream: https://github.com/Wan-Video/Wan2.1 ; https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers
