from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from app.core.paths import FACE_THUMBNAIL_DIR, PROJECT_ROOT, THUMBNAIL_DIR, VIDEO_FRAME_DIR
from app.services.hash_utils import stable_key


def _try_register_heif() -> None:
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except Exception:
        return


def relative_to_project(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def resolve_project_path(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path_text


class ThumbnailService:
    def __init__(self, size: int = 300) -> None:
        self.size = size
        THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)
        FACE_THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)
        VIDEO_FRAME_DIR.mkdir(parents=True, exist_ok=True)

    def build_path(self, source: Path, size: int, mtime_ns: int) -> Path:
        key = stable_key(f"{source}|{size}|{mtime_ns}")
        return THUMBNAIL_DIR / f"{key}.webp"

    def ensure_thumbnail(self, source: Path, media_type: str, mtime_ns: int) -> str | None:
        target = self.build_path(source, self.size, mtime_ns)
        if target.exists():
            return relative_to_project(target)

        try:
            if media_type == "image":
                image = self._image_thumb(source)
            else:
                image = self._video_thumb(source)
            if image is None:
                image = self._placeholder(source, media_type)
            image.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", image.size, (242, 244, 247))
            if image.mode == "RGBA":
                canvas.paste(image, mask=image.getchannel("A"))
            else:
                canvas.paste(image.convert("RGB"))
            canvas.save(target, "WEBP", quality=82, method=4)
            return relative_to_project(target)
        except Exception:
            try:
                image = self._placeholder(source, media_type)
                image.save(target, "WEBP", quality=82, method=4)
                return relative_to_project(target)
            except Exception:
                return None

    def ensure_face_thumbnail(
        self,
        source: Path,
        media_type: str,
        mtime_ns: int,
        face_id: int,
        bbox: list[int] | tuple[int, int, int, int],
        frame_ts: float = 0.0,
    ) -> str | None:
        target = FACE_THUMBNAIL_DIR / f"face_{face_id}_{mtime_ns}.webp"
        if target.exists():
            return relative_to_project(target)
        try:
            if media_type == "video":
                image = self._video_frame(source, frame_ts) or self._placeholder(source, media_type)
            else:
                image = self._image_thumb(source) or self._placeholder(source, media_type)
            crop = self._crop_face(image, bbox)
            crop = crop.resize((self.size, self.size), Image.Resampling.LANCZOS)
            crop.convert("RGB").save(target, "WEBP", quality=84, method=4)
            return relative_to_project(target)
        except Exception:
            try:
                self._placeholder(source, media_type).save(target, "WEBP", quality=82, method=4)
                return relative_to_project(target)
            except Exception:
                return None

    def ensure_video_frame(self, source: Path, mtime_ns: int, frame_ts: float = 0.0) -> str | None:
        key = stable_key(f"{source}|{mtime_ns}|{frame_ts:.2f}|frame")
        target = VIDEO_FRAME_DIR / f"{key}.webp"
        if target.exists():
            return relative_to_project(target)
        try:
            image = self._video_frame(source, frame_ts) or self._placeholder(source, "video")
            image.thumbnail((self.size * 2, self.size * 2), Image.Resampling.LANCZOS)
            image.convert("RGB").save(target, "WEBP", quality=84, method=4)
            return relative_to_project(target)
        except Exception:
            return None

    def _image_thumb(self, source: Path) -> Image.Image | None:
        _try_register_heif()
        with Image.open(source) as img:
            return ImageOps.exif_transpose(img).copy()

    def _video_thumb(self, source: Path) -> Image.Image | None:
        try:
            import cv2  # type: ignore
        except Exception:
            return None
        cap = cv2.VideoCapture(str(source))
        try:
            ok, frame = cap.read()
            if not ok:
                return None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(np.asarray(rgb))
        finally:
            cap.release()

    def _video_frame(self, source: Path, frame_ts: float) -> Image.Image | None:
        try:
            import cv2  # type: ignore
        except Exception:
            return None
        cap = cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened():
                return None
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_ts * fps)))
            ok, frame = cap.read()
            if not ok:
                return None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(np.asarray(rgb))
        finally:
            cap.release()

    def _crop_face(self, image: Image.Image, bbox: list[int] | tuple[int, int, int, int]) -> Image.Image:
        width, height = image.size
        x1, y1, x2, y2 = [int(v) for v in bbox]
        face_w = max(1, x2 - x1)
        face_h = max(1, y2 - y1)
        pad_x = int(face_w * 0.45)
        pad_y = int(face_h * 0.62)
        left = max(0, x1 - pad_x)
        top = max(0, y1 - pad_y)
        right = min(width, x2 + pad_x)
        bottom = min(height, y2 + pad_y)
        crop_w = max(1, right - left)
        crop_h = max(1, bottom - top)
        side = max(crop_w, crop_h)
        cx = (left + right) // 2
        cy = (top + bottom) // 2
        left = max(0, min(width - side, cx - side // 2))
        top = max(0, min(height - side, cy - side // 2))
        right = min(width, left + side)
        bottom = min(height, top + side)
        return image.crop((left, top, right, bottom))

    def _placeholder(self, source: Path, media_type: str) -> Image.Image:
        image = Image.new("RGB", (self.size, self.size), (232, 237, 244))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self.size - 1, self.size - 1), outline=(187, 198, 213), width=2)
        if media_type == "video":
            points = [
                (self.size * 0.42, self.size * 0.32),
                (self.size * 0.42, self.size * 0.68),
                (self.size * 0.70, self.size * 0.50),
            ]
            draw.polygon(points, fill=(37, 99, 235))
        else:
            draw.line((self.size * 0.24, self.size * 0.62, self.size * 0.42, self.size * 0.44), fill=(22, 138, 91), width=6)
            draw.line((self.size * 0.42, self.size * 0.44, self.size * 0.76, self.size * 0.70), fill=(22, 138, 91), width=6)
            draw.ellipse((self.size * 0.28, self.size * 0.24, self.size * 0.42, self.size * 0.38), fill=(183, 121, 31))
        return image
