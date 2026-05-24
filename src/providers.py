from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from src.utils import AppConfigError, ProviderError, data_url_from_bytes, data_url_from_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HF_MODEL_URL = "https://api-inference.huggingface.co/models/{model}"

DEFAULT_TEXT_MODEL = os.getenv("OPENROUTER_TEXT_MODEL", "qwen/qwen-2.5-72b-instruct")
DEFAULT_VISION_MODEL = os.getenv("OPENROUTER_VISION_MODEL", "qwen/qwen2.5-vl-72b-instruct")
DEFAULT_ASR_MODEL = os.getenv("HF_ASR_MODEL", "openai/whisper-large-v3-turbo")
DEFAULT_IMAGE_MODEL = os.getenv(
    "HF_TEXT_TO_IMAGE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0"
)
DEFAULT_CAPTION_MODEL = os.getenv(
    "HF_IMAGE_CAPTION_MODEL", "Salesforce/blip-image-captioning-large"
)


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise AppConfigError(f"Missing {name}. Add it to your .env file.")
    return value


def _openrouter_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {_require_env('OPENROUTER_API_KEY')}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501"),
        "X-Title": os.getenv("OPENROUTER_APP_NAME", "Assignment 03 Multimodal AI"),
    }


def _hf_headers(content_type: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {_require_env('HF_TOKEN')}"}
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def _raise_for_provider(response: requests.Response) -> None:
    if response.ok:
        return
    try:
        detail: Any = response.json()
    except ValueError:
        detail = response.text
    raise ProviderError(f"Provider request failed ({response.status_code}): {detail}")

def _post(url: str, **kwargs: Any) -> requests.Response:
    try:
        return requests.post(url, **kwargs)
    except requests.RequestException as error:
        raise ProviderError(
            "Could not reach the model provider. Check your internet connection, DNS, "
            "VPN/proxy settings, or try again later. "
            f"Original error: {error}"
        ) from error
def openrouter_text(prompt: str, model: str = DEFAULT_TEXT_MODEL) -> str:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise multimodal AI demo assistant.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    response = _post(
        OPENROUTER_URL, headers=_openrouter_headers(), json=payload, timeout=90
    )
    _raise_for_provider(response)
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def openrouter_image_description(
    image: bytes | str | Path,
    prompt: str = "Describe this image clearly for an assignment demo.",
    mime_type: str = "image/png",
    model: str = DEFAULT_VISION_MODEL,
) -> str:
    image_url = (
        data_url_from_bytes(image, mime_type)
        if isinstance(image, bytes)
        else data_url_from_path(image)
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
    }
    response = _post(
        OPENROUTER_URL, headers=_openrouter_headers(), json=payload, timeout=120
    )
    _raise_for_provider(response)
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def summarize_video_frames(
    frame_paths: list[Path],
    prompt: str = "Summarize the video from these representative frames.",
    model: str = DEFAULT_VISION_MODEL,
) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for frame_path in frame_paths:
        content.append({"type": "image_url", "image_url": {"url": data_url_from_path(frame_path)}})

    payload = {"model": model, "messages": [{"role": "user", "content": content}]}
    response = _post(
        OPENROUTER_URL, headers=_openrouter_headers(), json=payload, timeout=120
    )
    _raise_for_provider(response)
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def hf_image_caption(image_bytes: bytes, model: str = DEFAULT_CAPTION_MODEL) -> str:
    response = _post(
        HF_MODEL_URL.format(model=model),
        headers=_hf_headers("application/octet-stream"),
        data=image_bytes,
        timeout=120,
    )
    _raise_for_provider(response)
    data = response.json()
    if isinstance(data, list) and data:
        return str(data[0].get("generated_text", data[0])).strip()
    return str(data).strip()


def hf_transcribe_audio(audio_bytes: bytes, model: str = DEFAULT_ASR_MODEL) -> str:
    response = _post(
        HF_MODEL_URL.format(model=model),
        headers=_hf_headers("application/octet-stream"),
        data=audio_bytes,
        timeout=180,
    )
    _raise_for_provider(response)
    data = response.json()
    if isinstance(data, dict):
        return str(data.get("text", data)).strip()
    return str(data).strip()


def hf_generate_image(prompt: str, model: str = DEFAULT_IMAGE_MODEL) -> bytes:
    response = _post(
        HF_MODEL_URL.format(model=model),
        headers=_hf_headers("application/json"),
        json={"inputs": prompt},
        timeout=240,
    )
    _raise_for_provider(response)
    content_type = response.headers.get("content-type", "")
    if "image" not in content_type:
        raise ProviderError(f"Expected image bytes, received: {response.text[:500]}")
    return response.content
