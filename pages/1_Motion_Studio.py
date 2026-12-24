import streamlit as st
from pathlib import Path
from motion_engine import generate_image, generate_video, enhance_prompt, generate_image_video

st.set_page_config(page_title="NovaTrail Motion Studio", layout="wide")
st.title("NovaTrail Motion Studio")
st.caption("Experimental local GPU generation. Models download on first use.")
prompt = st.text_area("Scene prompt", "A cinematic tracking shot of a spacecraft passing a planet, stars drifting in the background.")
if st.button("Enhance with DeepSeek"):
    try:
        with st.spinner("Planning scene..."):
            st.session_state.motion_prompt = enhance_prompt(prompt)
    except Exception as e:
        st.error(str(e))
if st.session_state.get("motion_prompt"):
    prompt = st.text_area("Enhanced prompt (editable)", st.session_state.motion_prompt)
steps = st.slider("Inference steps", 15, 50, 30)
mode = st.radio("Generate", ["Motion video (Wan)", "Scene image (SDXL)", "Image to video (Wan I2V)"])
upload = st.file_uploader("Source image for I2V", type=["png", "jpg", "jpeg"]) if mode.startswith("Image to video") else None
if st.button("Generate", disabled=not prompt.strip()):
    try:
        with st.spinner("Generating on GPU..."):
            if mode.startswith("Image to video"):
                if upload is None:
                    raise ValueError("Upload a source image first.")
                from PIL import Image
                import io
                from motion_engine import _output
                source = _output(".png")
                Image.open(io.BytesIO(upload.getvalue())).convert("RGB").save(source)
                path = generate_image_video(prompt, source, steps)
            elif mode.startswith("Motion"):
                path = generate_video(prompt, steps)
            else:
                path = generate_image(prompt, steps)
        st.session_state.motion_result = path
    except Exception as e:
        st.error("Generation failed: " + str(e))
path = st.session_state.get("motion_result")
if path and Path(path).exists():
    if path.endswith(".mp4"):
        st.video(path)
        mime = "video/mp4"
    else:
        st.image(path)
        mime = "image/png"
    st.download_button("Download scene", Path(path).read_bytes(), file_name=Path(path).name, mime=mime)
