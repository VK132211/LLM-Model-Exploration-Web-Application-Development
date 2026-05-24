from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.providers import (
    hf_generate_image,
    hf_image_caption,
    hf_transcribe_audio,
    openrouter_image_description,
    openrouter_text,
    summarize_video_frames,
)
from src.utils import AppConfigError, ProviderError, extract_video_frames, uploaded_suffix, write_uploaded_file


load_dotenv()

st.set_page_config(
    page_title="Multimodal AI Assignment",
    page_icon="AI",
    layout="wide",
)


def show_error(error: Exception) -> None:
    if isinstance(error, AppConfigError):
        st.error(str(error))
        st.info("Create a .env file using .env.example, then restart Streamlit.")
    elif isinstance(error, ProviderError):
        st.error(str(error))
    else:
        st.error(f"Unexpected error: {error}")


def text_tab() -> None:
    prompt = st.text_area(
        "Prompt",
        value="Explain multimodal AI in three concise bullet points.",
        height=140,
    )
    if st.button("Generate text", type="primary"):
        with st.spinner("Calling OpenRouter text model..."):
            try:
                st.markdown(openrouter_text(prompt))
            except Exception as error:
                show_error(error)


def image_tab() -> None:
    uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "webp"])
    provider = st.radio(
        "Image understanding provider",
        ["OpenRouter vision", "Hugging Face captioning"],
        horizontal=True,
    )
    if uploaded:
        image_bytes = uploaded.getvalue()
        st.image(image_bytes, caption=uploaded.name, use_container_width=True)
        if st.button("Analyze image", type="primary"):
            with st.spinner("Analyzing image..."):
                try:
                    if provider == "OpenRouter vision":
                        result = openrouter_image_description(
                            image_bytes,
                            mime_type=uploaded.type or "image/png",
                        )
                    else:
                        result = hf_image_caption(image_bytes)
                    st.markdown(result)
                except Exception as error:
                    show_error(error)


def audio_tab() -> None:
    uploaded = st.file_uploader("Upload audio", type=["mp3", "wav", "m4a", "ogg", "flac", "webm"])
    if uploaded:
        audio_bytes = uploaded.getvalue()
        st.audio(audio_bytes)
        if st.button("Transcribe audio", type="primary"):
            with st.spinner("Transcribing audio with Hugging Face ASR..."):
                try:
                    st.markdown(hf_transcribe_audio(audio_bytes))
                except Exception as error:
                    show_error(error)


def video_tab() -> None:
    uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "avi", "mkv", "webm"])
    if uploaded:
        video_bytes = uploaded.getvalue()
        st.video(video_bytes)
        if st.button("Summarize video", type="primary"):
            suffix = uploaded_suffix(uploaded.name, ".mp4")
            video_path: Path | None = None
            frame_paths: list[Path] = []
            with st.spinner("Extracting frames and calling vision model..."):
                try:
                    video_path = write_uploaded_file(uploaded, suffix)
                    frame_paths = extract_video_frames(video_path, max_frames=3)
                    st.image([str(path) for path in frame_paths], caption=["Start", "Middle", "End"])
                    st.markdown(summarize_video_frames(frame_paths))
                except Exception as error:
                    show_error(error)
                finally:
                    if video_path:
                        video_path.unlink(missing_ok=True)
                    for frame_path in frame_paths:
                        frame_path.unlink(missing_ok=True)


def image_generation_tab() -> None:
    prompt = st.text_area(
        "Image prompt",
        value="A clean educational dashboard showing text, image, audio, and video AI workflows.",
        height=120,
    )
    if st.button("Generate image", type="primary"):
        with st.spinner("Generating image with Hugging Face..."):
            try:
                image_bytes = hf_generate_image(prompt)
                st.image(image_bytes, caption=prompt, use_container_width=True)
            except Exception as error:
                show_error(error)


st.title("Multimodal AI Model Exploration")
st.caption("Assignment 03: text, image, audio, video, and image generation workflows.")

tabs = st.tabs(["Text", "Image", "Audio", "Video", "Generate Image"])
with tabs[0]:
    text_tab()
with tabs[1]:
    image_tab()
with tabs[2]:
    audio_tab()
with tabs[3]:
    video_tab()
with tabs[4]:
    image_generation_tab()
