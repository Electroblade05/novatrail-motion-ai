import streamlit as st
from pathlib import Path
from motion_engine import generate_image, generate_video, enhance_prompt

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
mode = st.radio("Generate", ["Motion video (Wan)", "Scene image (SDXL)"])
if st.button("Generate", disabled=not prompt.strip()):
    try:
        with st.spinner("Generating on GPU..."):
            path = generate_video(prompt, steps) if mode.startswith("Motion") else generate_image(prompt, steps)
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
