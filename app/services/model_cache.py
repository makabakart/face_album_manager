from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from app.core.paths import FACE_MODEL_DIR
from app.services.face_index import INDEX_FILE, MANIFEST_FILE, load_face_index
from app.services.lightweight_classifier import CLASSIFIER_FILE, classifier_status, load_lightweight_classifier


def _signature(paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
    values: list[tuple[str, int, int]] = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            values.append((str(path), 0, 0))
        else:
            values.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(values)


class ModelCache:
    """Load the face index and classifier once until their files change.

    `/api/workbench/pending-faces` previously parsed both files on every
    request, which made model-filtered queues take ~3.3 s.
    """

    def __init__(self, index_dir: Path = FACE_MODEL_DIR) -> None:
        self.index_dir = Path(index_dir)
        self._lock = threading.RLock()
        self._index: Any = None
        self._index_signature: tuple[Any, ...] | None = None
        self._classifier: Any = None
        self._classifier_signature: tuple[Any, ...] | None = None
        self._classifier_error: str | None = None
        self._classifier_checked_signature: tuple[Any, ...] | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._index = None
            self._index_signature = None
            self._classifier = None
            self._classifier_signature = None
            self._classifier_error = None
            self._classifier_checked_signature = None

    def get_index(self) -> Any:
        signature = _signature([self.index_dir / INDEX_FILE, self.index_dir / MANIFEST_FILE])
        with self._lock:
            if self._index is not None and self._index_signature == signature:
                return self._index
        index = load_face_index(self.index_dir)
        with self._lock:
            self._index = index
            self._index_signature = signature
        return index

    def get_classifier(self) -> tuple[Any, str | None]:
        signature = _signature([self.index_dir / CLASSIFIER_FILE, self.index_dir / MANIFEST_FILE])
        with self._lock:
            if self._classifier_checked_signature == signature:
                return self._classifier, self._classifier_error
        classifier = None
        error: str | None = None
        try:
            state = classifier_status(self.index_dir)
            if state.get("usable"):
                classifier = load_lightweight_classifier(self.index_dir)
            elif state.get("exists"):
                error = str(state.get("compatibility_reason") or "classifier_not_usable")
        except Exception as exc:
            error = str(exc)
        with self._lock:
            self._classifier = classifier
            self._classifier_error = error
            self._classifier_checked_signature = signature
        return classifier, error

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "index_loaded": self._index is not None,
                "classifier_loaded": self._classifier is not None,
                "classifier_error": self._classifier_error,
                "index_signature": list(self._index_signature or []),
                "classifier_signature": list(self._classifier_signature or []),
            }
