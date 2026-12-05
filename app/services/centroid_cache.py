from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.core.paths import FACE_MODEL_DIR
from app.models.database import Database
from app.services.embedding_cache import EmbeddingCache, normalize_embedding

CACHE_SCHEMA = 1
SOURCES = ("all", "weibo", "local")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


class CentroidCache:
    """Persisted, vectorised cluster centroids for fast person similarity.

    The old endpoint repeatedly loaded embedding files from disk. This cache
    loads each sampled embedding once during warm-up and then answers similarity
    queries with a single matrix multiply.
    """

    def __init__(
        self,
        db: Database,
        embeddings: EmbeddingCache,
        *,
        sample_limit: int = 12,
        cache_dir: Path = FACE_MODEL_DIR,
    ) -> None:
        self.db = db
        self.embeddings = embeddings
        self.sample_limit = max(3, min(48, int(sample_limit)))
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.npz_path = self.cache_dir / "cluster_centroids.npz"
        self.manifest_path = self.cache_dir / "cluster_centroids.json"
        self._lock = threading.RLock()
        self._build_lock = threading.Lock()
        self._data: dict[str, np.ndarray] | None = None
        self._meta: dict[str, Any] = {}
        self._loaded_generation: str | None = None
        self._building = False
        self._last_error: str | None = None
        self._last_build_seconds: float | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ state
    def generation(self) -> str:
        return str(self.db.get_meta("centroid_generation") or self.db.get_meta("db_generation") or "0")

    def _manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _load(self) -> bool:
        if not self.npz_path.exists():
            return False
        manifest = self._manifest()
        if int(manifest.get("schema_version") or 0) != CACHE_SCHEMA:
            return False
        if int(manifest.get("sample_limit") or 0) != self.sample_limit:
            return False
        if str(manifest.get("db_generation") or "") != self.generation():
            return False
        try:
            with np.load(self.npz_path, allow_pickle=False) as data:
                self._data = {key: data[key] for key in data.files}
            self._meta = manifest
            self._loaded_generation = str(manifest.get("db_generation") or "")
            return True
        except (OSError, ValueError, EOFError):
            self._data = None
            return False

    def ensure_loaded(self, *, schedule: bool = True) -> bool:
        generation = self.generation()
        with self._lock:
            if self._data is not None and self._loaded_generation == generation:
                return True
            if self._load():
                return True
        if schedule:
            self.schedule_build()
        return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": self._data is not None and self._loaded_generation == self.generation(),
                "building": self._building,
                "generation": self.generation(),
                "cached_generation": self._loaded_generation,
                "sample_limit": self.sample_limit,
                "cache_path": str(self.npz_path),
                "cache_size": self.npz_path.stat().st_size if self.npz_path.exists() else 0,
                "cluster_count": int(len(self._data.get("all_cluster_ids", []))) if self._data is not None else 0,
                "last_build_seconds": self._last_build_seconds,
                "last_error": self._last_error,
                "built_at": self._meta.get("built_at"),
            }

    def invalidate(self) -> None:
        with self._lock:
            self._data = None
            self._loaded_generation = None

    # ------------------------------------------------------------------- build
    def schedule_build(self) -> None:
        with self._lock:
            if self._building:
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._building = True
            self._thread = threading.Thread(target=self._run_build, name="fam-centroids", daemon=True)
            self._thread.start()

    def _run_build(self) -> None:
        try:
            self.build()
        except Exception as exc:  # keep the endpoint responsive and expose the error
            with self._lock:
                self._last_error = str(exc)
                self._building = False

    def warm(self, force: bool = False) -> dict[str, Any]:
        if not force and self.ensure_loaded(schedule=False):
            return self.status()
        self.build()
        return self.status()

    def build(self) -> dict[str, Any]:
        with self._build_lock:
            started = time.time()
            with self._lock:
                self._building = True
                self._last_error = None
            try:
                generation = self.generation()
                sampled = self._sampled_rows()
                counts = self._count_rows()
                accum: dict[tuple[int, str], list[np.ndarray]] = {}
                sample_ids: dict[tuple[int, str], list[int]] = {}
                loaded = 0
                for row in sampled:
                    cluster_id = int(row["cluster_id"])
                    source = str(row["source"] or "local")
                    face_id = int(row["id"])
                    try:
                        vector = self.embeddings.load(str(row["embedding_path"]))
                    except Exception:
                        continue
                    loaded += 1
                    accum.setdefault((cluster_id, source), []).append(vector)
                    sample_ids.setdefault((cluster_id, source), []).append(face_id)
                    accum.setdefault((cluster_id, "all"), []).append(vector)
                    sample_ids.setdefault((cluster_id, "all"), []).append(face_id)

                payload: dict[str, np.ndarray] = {}
                source_counts = {source: 0 for source in SOURCES}
                for source in SOURCES:
                    keys = sorted(cluster_id for (cluster_id, item_source) in accum if item_source == source)
                    if not keys:
                        payload[f"{source}_cluster_ids"] = np.zeros((0,), dtype=np.int64)
                        payload[f"{source}_centroids"] = np.zeros((0, 512), dtype=np.float32)
                        payload[f"{source}_face_counts"] = np.zeros((0,), dtype=np.int64)
                        payload[f"{source}_media_counts"] = np.zeros((0,), dtype=np.int64)
                        payload[f"{source}_sample_ids"] = np.zeros((0, self.sample_limit), dtype=np.int64)
                        continue
                    centroids: list[np.ndarray] = []
                    face_counts: list[int] = []
                    media_counts: list[int] = []
                    samples: list[list[int]] = []
                    for cluster_id in keys:
                        vectors = accum.get((cluster_id, source), [])
                        if not vectors:
                            continue
                        centroids.append(normalize_embedding(np.mean(np.vstack(vectors), axis=0)))
                        face_count, media_count = counts.get((cluster_id, source), (0, 0))
                        face_counts.append(face_count)
                        media_counts.append(media_count)
                        ids = sample_ids.get((cluster_id, source), [])[: self.sample_limit]
                        samples.append(ids + [-1] * (self.sample_limit - len(ids)))
                    payload[f"{source}_cluster_ids"] = np.asarray(keys[: len(centroids)], dtype=np.int64)
                    payload[f"{source}_centroids"] = (
                        np.vstack(centroids).astype(np.float32) if centroids else np.zeros((0, 512), dtype=np.float32)
                    )
                    payload[f"{source}_face_counts"] = np.asarray(face_counts, dtype=np.int64)
                    payload[f"{source}_media_counts"] = np.asarray(media_counts, dtype=np.int64)
                    payload[f"{source}_sample_ids"] = (
                        np.asarray(samples, dtype=np.int64) if samples else np.zeros((0, self.sample_limit), dtype=np.int64)
                    )
                    source_counts[source] = len(keys)

                temp = self.cache_dir / "cluster_centroids.tmp.npz"
                np.savez(temp, **payload)
                temp.replace(self.npz_path)
                manifest = {
                    "schema_version": CACHE_SCHEMA,
                    "db_generation": generation,
                    "sample_limit": self.sample_limit,
                    "built_at": datetime.now().isoformat(timespec="seconds"),
                    "load_seconds": round(time.time() - started, 3),
                    "embeddings_loaded": loaded,
                    "cluster_counts": source_counts,
                }
                _atomic_json(self.manifest_path, manifest)
                with self._lock:
                    self._data = payload
                    self._meta = manifest
                    self._loaded_generation = generation
                    self._last_build_seconds = round(time.time() - started, 3)
                    self._building = False
                return self.status()
            except Exception:
                with self._lock:
                    self._building = False
                raise

    def _sampled_rows(self) -> list[Any]:
        with self.db.connect() as conn:
            return list(
                conn.execute(
                    """
                    WITH ranked AS (
                        SELECT
                            face.cluster_id,
                            face.id,
                            face.embedding_path,
                            media.source,
                            ROW_NUMBER() OVER (
                                PARTITION BY face.cluster_id, media.source
                                ORDER BY face.quality_score DESC, face.id ASC
                            ) AS rn
                        FROM face
                        JOIN media ON media.id = face.media_id
                        WHERE face.cluster_id IS NOT NULL
                          AND face.embedding_path IS NOT NULL
                    )
                    SELECT cluster_id, id, embedding_path, source
                    FROM ranked
                    WHERE rn <= ?
                    ORDER BY cluster_id, source, rn
                    """,
                    (self.sample_limit,),
                )
            )

    def _count_rows(self) -> dict[tuple[int, str], tuple[int, int]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    face.cluster_id AS cluster_id,
                    media.source AS source,
                    COUNT(*) AS face_count,
                    COUNT(DISTINCT media.id) AS media_count
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE face.cluster_id IS NOT NULL
                GROUP BY face.cluster_id, media.source
                """
            ).fetchall()
            all_rows = conn.execute(
                """
                SELECT
                    face.cluster_id AS cluster_id,
                    COUNT(*) AS face_count,
                    COUNT(DISTINCT media.id) AS media_count
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE face.cluster_id IS NOT NULL
                GROUP BY face.cluster_id
                """
            ).fetchall()
        result: dict[tuple[int, str], tuple[int, int]] = {}
        for row in rows:
            source = str(row["source"] or "local")
            result[(int(row["cluster_id"]), source)] = (int(row["face_count"] or 0), int(row["media_count"] or 0))
            current = result.get((int(row["cluster_id"]), "all"), (0, 0))
            result[(int(row["cluster_id"]), "all")] = (
                current[0] + int(row["face_count"] or 0),
                current[1] + int(row["media_count"] or 0),
            )
        for row in all_rows:
            # The all-source media count is a true DISTINCT across sources, not
            # a sum of per-source counts.
            result[(int(row["cluster_id"]), "all")] = (
                int(row["face_count"] or 0),
                int(row["media_count"] or 0),
            )
        return result

    # ---------------------------------------------------------------- query
    def similar(
        self,
        cluster_id: int,
        *,
        source: str = "all",
        limit: int = 6,
        min_similarity: float = 0.42,
    ) -> list[dict[str, Any]]:
        source = source if source in SOURCES else "all"
        limit = max(1, min(20, int(limit)))
        min_similarity = max(-1.0, min(1.0, float(min_similarity)))
        if not self.ensure_loaded(schedule=True):
            return []
        with self._lock:
            data = self._data
        if data is None:
            return []
        ids = data.get(f"{source}_cluster_ids")
        matrix = data.get(f"{source}_centroids")
        if ids is None or matrix is None or len(ids) == 0:
            return []
        position = int(np.searchsorted(ids, int(cluster_id)))
        if position >= len(ids) or int(ids[position]) != int(cluster_id):
            return []
        target = matrix[position]
        scores = np.asarray(matrix @ target, dtype=np.float32)
        scores[position] = -1.0
        order = np.argsort(-scores)
        face_counts = data.get(f"{source}_face_counts")
        media_counts = data.get(f"{source}_media_counts")
        sample_ids = data.get(f"{source}_sample_ids")
        result: list[dict[str, Any]] = []
        for index in order[: max(limit * 4, limit)]:
            similarity = float(scores[index])
            if similarity < min_similarity:
                continue
            candidate_id = int(ids[index])
            if candidate_id == int(cluster_id):
                continue
            samples = []
            if sample_ids is not None and index < len(sample_ids):
                samples = [int(value) for value in sample_ids[index].tolist() if int(value) > 0][:4]
            result.append(
                {
                    "cluster_id": candidate_id,
                    "id": candidate_id,
                    "similarity": similarity,
                    "face_count": int(face_counts[index]) if face_counts is not None and index < len(face_counts) else 0,
                    "media_count": int(media_counts[index]) if media_counts is not None and index < len(media_counts) else 0,
                    "sample_face_ids": samples,
                    "cover_url": f"/api/faces/{samples[0]}/thumbnail" if samples else None,
                }
            )
            if len(result) >= limit:
                break
        return result
