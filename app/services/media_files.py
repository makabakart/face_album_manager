from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Any

from app.models.database import Database


class MediaPathError(ValueError):
    pass


def _is_unsafe_path(text: str) -> bool:
    normalized = text.strip().replace("/", "\\")
    return (
        not normalized
        or normalized.startswith("\\\\")
        or normalized.startswith("\\\\.\\")
        or normalized.startswith("\\??\\")
    )


def resolve_media_file(db: Database, media_id: int) -> tuple[Path, Any]:
    row = db.get_media(int(media_id))
    if row is None:
        raise MediaPathError("media not found")
    raw = str(row["path"] or "")
    if _is_unsafe_path(raw):
        raise MediaPathError("unsafe media path")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise MediaPathError("media path must be absolute")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise MediaPathError(f"media file is not available: {exc}") from exc
    if not resolved.is_file():
        raise MediaPathError("media file is not a regular file")
    # Reject paths that only reach the file through a symlink/junction.  The
    # database path itself must point at the real file.
    real = os.path.realpath(raw)
    absolute = os.path.abspath(raw)
    if os.path.normcase(real) != os.path.normcase(absolute):
        raise MediaPathError("media path resolves through a link")
    return resolved, row


def media_content_type(path: Path) -> str:
    guessed, _encoding = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"
