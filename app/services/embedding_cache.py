from __future__ import annotations

from pathlib import Path

import numpy as np

from app.core.paths import EMBEDDING_DIR, PROJECT_ROOT
from app.services.hash_utils import stable_key


def normalize_embedding(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.astype(np.float32)


class EmbeddingCache:
    def __init__(self) -> None:
        EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

    def save(self, media_id: int, face_index: int, frame_ts: float, embedding: np.ndarray) -> str:
        key = stable_key(f"{media_id}:{face_index}:{frame_ts:.3f}")
        path = EMBEDDING_DIR / f"{key}.npy"
        if not path.exists():
            np.save(path, normalize_embedding(embedding), allow_pickle=False)
        # Store a project-relative path for portability, but keep absolute paths
        # working when FAM_CACHE_DIR points outside the project (tests, alt caches).
        try:
            return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            return str(path)

    def load(self, path_text: str) -> np.ndarray:
        path = Path(path_text)
        if not path.is_absolute():
            path = PROJECT_ROOT / path_text
        return normalize_embedding(np.load(path, allow_pickle=False))
