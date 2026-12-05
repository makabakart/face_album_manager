from __future__ import annotations

import threading
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from app.core.config import AppConfig
from app.models.database import Database
from app.services.embedding_cache import EmbeddingCache


@dataclass(slots=True)
class ClusteringResult:
    total_faces: int
    clustered_faces: int
    clusters: int
    backend: str


@dataclass(slots=True)
class IncrementalResult:
    faces: int
    clustered_faces: int
    matched_faces: int
    new_clusters: int
    unclassified_faces: int
    backend: str


class ClusterCentroidIndex:
    """In-memory centroid index for incremental matching.

    Loading all clustered embeddings is expensive, so the index is built
    once per process and updated in place as new faces arrive. Centroids
    are kept as (count, normalized mean) so a cluster can absorb a batch
    without re-reading its embeddings from disk.
    """

    def __init__(self, db: Database, embeddings: EmbeddingCache) -> None:
        self.db = db
        self.embeddings = embeddings
        self._lock = threading.RLock()
        self._ids: list[int] = []
        self._vectors: list[np.ndarray] = []
        self._counts: list[int] = []
        self._index: dict[int, int] = {}
        self._matrix: np.ndarray | None = None
        self._dirty = True
        self._loaded = False

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            grouped: dict[int, list[np.ndarray]] = defaultdict(list)
            for row in self.db.list_cluster_embedding_paths():
                try:
                    grouped[int(row["cluster_id"])].append(self.embeddings.load(row["embedding_path"]))
                except Exception:
                    continue
            for cluster_id, vectors in grouped.items():
                if not vectors:
                    continue
                matrix = np.vstack(vectors).astype(np.float32)
                centroid = matrix.mean(axis=0)
                norm = float(np.linalg.norm(centroid))
                if norm <= 1e-8:
                    continue
                self._index[cluster_id] = len(self._ids)
                self._ids.append(cluster_id)
                self._vectors.append((centroid / norm).astype(np.float32))
                self._counts.append(len(vectors))
            self._dirty = True
            self._loaded = True

    def _matrix_now(self) -> np.ndarray | None:
        if not self._loaded:
            self.ensure_loaded()
        with self._lock:
            if not self._vectors:
                return None
            if self._dirty or self._matrix is None:
                self._matrix = np.vstack(self._vectors).astype(np.float32)
                self._dirty = False
            return self._matrix

    def best_match(self, vector: np.ndarray, threshold: float) -> int | None:
        matrix = self._matrix_now()
        if matrix is None or matrix.size == 0:
            return None
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return None
        sims = matrix @ (vec / norm)
        best = int(np.argmax(sims))
        if float(sims[best]) < threshold:
            return None
        return self._ids[best]

    def add(self, cluster_id: int, vector: np.ndarray, count: int) -> None:
        with self._lock:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-8:
                return
            self._index[cluster_id] = len(self._ids)
            self._ids.append(cluster_id)
            self._vectors.append((vec / norm).astype(np.float32))
            self._counts.append(max(1, count))
            self._dirty = True

    def absorb(self, cluster_id: int, vectors: np.ndarray) -> None:
        """Fold new face vectors into an existing centroid without a DB round-trip."""
        with self._lock:
            position = self._index.get(cluster_id)
            if position is None:
                if vectors.size == 0:
                    return
                centroid = vectors.mean(axis=0)
                self.add(cluster_id, centroid, len(vectors))
                return
            if vectors.size == 0:
                return
            added = np.asarray(vectors, dtype=np.float32)
            if added.ndim == 1:
                added = added.reshape(1, -1)
            count = self._counts[position]
            total = self._vectors[position] * float(count) + added.sum(axis=0)
            norm = float(np.linalg.norm(total))
            if norm <= 1e-8:
                return
            self._vectors[position] = (total / norm).astype(np.float32)
            self._counts[position] = count + int(added.shape[0])
            self._dirty = True

    def invalidate(self) -> None:
        with self._lock:
            self._ids.clear()
            self._vectors.clear()
            self._counts.clear()
            self._index.clear()
            self._matrix = None
            self._dirty = True
            self._loaded = False


class ClusterService:
    def __init__(self, db: Database, config: AppConfig, embeddings: EmbeddingCache) -> None:
        self.db = db
        self.config = config
        self.embeddings = embeddings
        self._centroid_index: ClusterCentroidIndex | None = None
        self._centroid_generation: str | None = None
        self._centroid_lock = threading.RLock()

    def centroid_index(self) -> ClusterCentroidIndex:
        with self._centroid_lock:
            generation = str(self.db.get_meta("db_generation") or "0")
            if self._centroid_index is not None and self._centroid_generation != generation:
                self._centroid_index.invalidate()
                self._centroid_index = None
            if self._centroid_index is None:
                self._centroid_index = ClusterCentroidIndex(self.db, self.embeddings)
                self._centroid_generation = generation
            return self._centroid_index

    def invalidate_centroid_index(self) -> None:
        with self._centroid_lock:
            if self._centroid_index is not None:
                self._centroid_index.invalidate()

    def incremental_cluster(self, face_ids: list[int]) -> IncrementalResult:
        """Cluster only the newly detected faces and merge into existing clusters.

        Unlike :meth:`recluster`, this never runs DBSCAN over the whole library.
        Faces that cannot be matched stay unclassified rather than creating a
        noise cluster.
        """
        face_ids = [int(face_id) for face_id in face_ids]
        if not face_ids:
            return IncrementalResult(0, 0, 0, 0, 0, "none")

        rows = self.db.list_faces_by_ids(face_ids)
        ids: list[int] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            try:
                vector = self.embeddings.load(row["embedding_path"])
            except Exception:
                continue
            ids.append(int(row["id"]))
            vectors.append(vector)
        if not vectors:
            return IncrementalResult(len(face_ids), 0, 0, 0, len(face_ids), "none")

        matrix = np.vstack(vectors).astype(np.float32)
        eps = float(self.config.clustering.get("dbscan_eps", 0.38))
        min_samples = int(self.config.clustering.get("min_samples", 2))
        if matrix.shape[0] >= min_samples:
            labels, backend = self.dbscan_embeddings(matrix, eps, min_samples)
        else:
            labels = np.full(matrix.shape[0], -1, dtype=int)
            backend = "incremental-single"

        threshold = float(
            self.config.clustering.get(
                "incremental_match_similarity",
                self.config.clustering.get("named_match_similarity", 0.62),
            )
        )
        index = self.centroid_index()
        index.ensure_loaded()

        grouped: dict[int, list[int]] = defaultdict(list)
        for position, label in enumerate(labels):
            grouped[int(label)].append(position)

        clustered = 0
        matched = 0
        new_clusters = 0
        unclassified = 0
        affected: set[int] = set()

        for label in sorted(position for position in grouped if position >= 0):
            positions = grouped[label]
            label_ids = [ids[position] for position in positions]
            label_vectors = matrix[positions]
            centroid = label_vectors.mean(axis=0)
            cluster_id = index.best_match(centroid, threshold)
            if cluster_id is None:
                cluster_id = self.db.create_auto_cluster()
                index.add(cluster_id, centroid, len(label_ids))
                new_clusters += 1
            else:
                index.absorb(cluster_id, label_vectors)
                matched += len(label_ids)
            self.db.set_face_cluster(label_ids, cluster_id, user_labeled=False)
            affected.add(cluster_id)
            clustered += len(label_ids)

        for position in grouped.get(-1, []):
            face_id = ids[position]
            vector = matrix[position]
            cluster_id = index.best_match(vector, threshold)
            if cluster_id is None:
                unclassified += 1
                continue
            index.absorb(cluster_id, vector.reshape(1, -1))
            self.db.set_face_cluster([face_id], cluster_id, user_labeled=False)
            affected.add(cluster_id)
            clustered += 1
            matched += 1

        for cluster_id in affected:
            self.db.update_cluster_cover(cluster_id)

        return IncrementalResult(
            faces=len(face_ids),
            clustered_faces=clustered,
            matched_faces=matched,
            new_clusters=new_clusters,
            unclassified_faces=unclassified,
            backend=backend,
        )

    def recluster(self) -> ClusteringResult:
        rows = self.db.list_faces_for_clustering()
        if not rows:
            return ClusteringResult(0, 0, 0, "none")

        face_ids: list[int] = []
        face_rows = []
        vectors: list[np.ndarray] = []
        for row in rows:
            try:
                vectors.append(self.embeddings.load(row["embedding_path"]))
                face_ids.append(int(row["id"]))
                face_rows.append(row)
            except Exception:
                continue

        if not vectors:
            return ClusteringResult(0, 0, 0, "none")

        matrix = np.vstack(vectors).astype(np.float32)
        eps = float(self.config.clustering.get("dbscan_eps", 0.38))
        min_samples = int(self.config.clustering.get("min_samples", 2))
        labels, backend = self.dbscan_embeddings(matrix, eps, min_samples)

        label_faces: dict[int, list[int]] = defaultdict(list)
        label_current_clusters: dict[int, list[int]] = defaultdict(list)
        label_indices: dict[int, list[int]] = defaultdict(list)
        for index, (row, face_id, label) in enumerate(zip(face_rows, face_ids, labels, strict=False)):
            if label < 0:
                label_faces[-1].append(face_id)
                continue
            label_faces[label].append(face_id)
            label_indices[label].append(index)
            if row["cluster_id"] is not None:
                label_current_clusters[label].append(int(row["cluster_id"]))

        used_clusters: set[int] = set()
        assigned_clusters = 0
        named_centroids = self._named_cluster_centroids()
        if label_faces.get(-1):
            self.db.set_face_cluster(label_faces[-1], None, user_labeled=False)

        for label in sorted(k for k in label_faces if k >= 0):
            cluster_id = self._matching_named_cluster(matrix[label_indices[label]], named_centroids, used_clusters)
            if cluster_id is None:
                cluster_id = self._cluster_for_label(label_current_clusters[label], used_clusters)
            used_clusters.add(cluster_id)
            ids = label_faces[label]
            self.db.set_face_cluster(ids, cluster_id, user_labeled=False)
            self.db.update_cluster_cover(cluster_id)
            assigned_clusters += 1
        self.db.normalize_auto_cluster_names()
        self.invalidate_centroid_index()

        return ClusteringResult(
            total_faces=len(face_ids),
            clustered_faces=sum(len(v) for label, v in label_faces.items() if label >= 0),
            clusters=assigned_clusters,
            backend=backend,
        )

    def _cluster_for_label(self, current_cluster_ids: list[int], used_clusters: set[int]) -> int:
        for cluster_id, _count in Counter(current_cluster_ids).most_common():
            if cluster_id not in used_clusters:
                return cluster_id
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id FROM cluster
                WHERE kind = 'auto'
                ORDER BY id ASC
                """
            ).fetchall()
        for row in rows:
            cluster_id = int(row["id"])
            if cluster_id not in used_clusters:
                return cluster_id
        return self.db.create_auto_cluster()

    def _named_cluster_centroids(self) -> dict[int, np.ndarray]:
        groups: dict[int, list[np.ndarray]] = defaultdict(list)
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT cluster.id AS cluster_id, face.embedding_path
                FROM cluster
                JOIN face ON face.cluster_id = cluster.id
                WHERE cluster.kind = 'user'
                  AND face.embedding_path IS NOT NULL
                """
            ).fetchall()
        for row in rows:
            try:
                groups[int(row["cluster_id"])].append(self.embeddings.load(row["embedding_path"]))
            except Exception:
                continue
        centroids: dict[int, np.ndarray] = {}
        for cluster_id, vectors in groups.items():
            centroid = np.mean(np.vstack(vectors).astype(np.float32), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-8:
                centroids[cluster_id] = centroid / norm
        return centroids

    def _matching_named_cluster(
        self,
        vectors: np.ndarray,
        centroids: dict[int, np.ndarray],
        used_clusters: set[int],
    ) -> int | None:
        if not centroids or vectors.size == 0:
            return None
        centroid = np.mean(vectors.astype(np.float32), axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-8:
            return None
        centroid = centroid / norm
        threshold = float(self.config.clustering.get("named_match_similarity", 0.62))
        best_cluster_id: int | None = None
        best_similarity = threshold
        for cluster_id, named_centroid in centroids.items():
            if cluster_id in used_clusters:
                continue
            similarity = float(centroid @ named_centroid)
            if similarity >= best_similarity:
                best_similarity = similarity
                best_cluster_id = cluster_id
        return best_cluster_id

    def dbscan_embeddings(self, matrix: np.ndarray, eps: float, min_samples: int) -> tuple[np.ndarray, str]:
        try:
            from sklearn.cluster import DBSCAN  # type: ignore

            model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=-1)
            return model.fit_predict(matrix).astype(int), "sklearn-dbscan"
        except Exception:
            return self._simple_dbscan(matrix, eps, min_samples), "local-dbscan"

    def _simple_dbscan(self, matrix: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
        vectors = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
        n = vectors.shape[0]
        labels = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        cluster_id = 0

        def neighbors(index: int) -> list[int]:
            sims = vectors @ vectors[index]
            distances = 1.0 - sims
            return np.where(distances <= eps)[0].astype(int).tolist()

        for idx in range(n):
            if visited[idx]:
                continue
            visited[idx] = True
            ns = neighbors(idx)
            if len(ns) < min_samples:
                labels[idx] = -1
                continue
            labels[idx] = cluster_id
            seeds = [x for x in ns if x != idx]
            while seeds:
                current = seeds.pop()
                if not visited[current]:
                    visited[current] = True
                    current_neighbors = neighbors(current)
                    if len(current_neighbors) >= min_samples:
                        for item in current_neighbors:
                            if item not in seeds:
                                seeds.append(item)
                if labels[current] == -1:
                    labels[current] = cluster_id
            cluster_id += 1
        return labels
