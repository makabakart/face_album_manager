from __future__ import annotations

from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def media_type_for(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def _try_register_heif() -> None:
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except Exception:
        return


def probe_image(path: Path) -> tuple[int | None, int | None]:
    _try_register_heif()
    with Image.open(path) as img:
        return img.size


def probe_video(path: Path) -> tuple[int | None, int | None, float | None]:
    try:
        import cv2  # type: ignore
    except Exception:
        return None, None, None

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, None, None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frames / fps if fps > 0 and frames > 0 else None
        return width, height, duration
    finally:
        cap.release()


def probe_media(path: Path, media_type: str) -> tuple[int | None, int | None, float | None]:
    if media_type == "image":
        width, height = probe_image(path)
        return width, height, None
    if media_type == "video":
        return probe_video(path)
    return None, None, None
