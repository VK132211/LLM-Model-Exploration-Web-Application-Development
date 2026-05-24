from __future__ import annotations

import base64
import mimetypes
import tempfile
from pathlib import Path
from typing import BinaryIO

import cv2


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"}


class AppConfigError(RuntimeError):
    """Raised when required local/API configuration is missing."""


class ProviderError(RuntimeError):
    """Raised when an upstream model provider returns an error."""


def data_url_from_bytes(data: bytes, mime_type: str = "image/png") -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def data_url_from_path(path: str | Path) -> str:
    file_path = Path(path)
    mime_type = mimetypes.guess_type(file_path.name)[0] or "image/png"
    return data_url_from_bytes(file_path.read_bytes(), mime_type)


def write_uploaded_file(uploaded_file: BinaryIO, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return Path(tmp.name)


def extract_video_frames(video_path: str | Path, max_frames: int = 3) -> list[Path]:
    """Extract representative frames from a video for vision-language summary."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ProviderError("Could not open the uploaded video file.")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count <= 0:
        capture.release()
        raise ProviderError("The video did not contain readable frames.")

    if max_frames <= 1:
        frame_indices = [frame_count // 2]
    else:
        frame_indices = sorted(
            {int(i * (frame_count - 1) / (max_frames - 1)) for i in range(max_frames)}
        )

    frame_paths: list[Path] = []
    for index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue
        frame_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        frame_file.close()
        frame_path = Path(frame_file.name)
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)

    capture.release()
    if not frame_paths:
        raise ProviderError("No readable frames could be extracted from the video.")
    return frame_paths


def uploaded_suffix(filename: str | None, default: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix or default
