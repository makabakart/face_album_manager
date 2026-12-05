from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.services.clustering import ClusterService
from app.services.embedding_cache import EmbeddingCache


@dataclass(slots=True)
class SampleSelection:
    selected: list[int]
    rejected: list[int]
    reason: str
    backend: str = "none"


class TrainingSampleSelector:
    def __init__(self, embeddings: EmbeddingCache, cluster_service: ClusterService) -> None:
        self.embeddings = embeddings
        self.cluster_service = cluster_service

    def select(
        self,
        rows: list[dict[str, Any]],
        mode: str = "dominant",
        eps: float = 0.42,
        min_samples: int = 2,
        min_quality: float = 0.25,
    ) -> SampleSelection:
        if not rows:
            return SampleSelection([], [], "no_faces")
        if mode == "all":
            selected = [int(row["id"]) for row in rows if float(row.get("quality_score") or 0.0) >= min_quality]
            rejected = [int(row["id"]) for row in rows if int(row["id"]) not in set(selected)]
            return SampleSelection(selected, rejected, "all_quality_filtered")
        if mode == "top-per-media":
            selected, rejected = self.select_top_per_media(rows, min_quality)
            return SampleSelection(selected, rejected, "top_per_media")
        if mode == "manual-confirmed":
            selected = [
                int(row["id"])
                for row in rows
                if int(row.get("is_user_labeled") or 0) == 1 and float(row.get("quality_score") or 0.0) >= min_quality
            ]
            if selected:
                selected_set = set(selected)
                rejected = [int(row["id"]) for row in rows if int(row["id"]) not in selected_set]
                return SampleSelection(selected, rejected, "manual_confirmed")
        selected, rejected, backend, reason = self.select_dominant(rows, eps, min_samples, min_quality)
        return SampleSelection(selected, rejected, reason, backend=backend)

    def select_dominant(
        self,
        rows: list[dict[str, Any]],
        eps: float,
        min_samples: int,
        min_quality: float,
    ) -> tuple[list[int], list[int], str, str]:
        usable = [row for row in rows if float(row.get("quality_score") or 0.0) >= min_quality]
        if not usable:
            usable = rows
        if len(usable) < max(2, min_samples):
            selected, rejected = self.select_top_per_media(rows, min_quality)
            return selected, rejected, "fallback", "not_enough_faces_for_dominant_cluster"

        vectors: list[np.ndarray] = []
        vector_rows: list[dict[str, Any]] = []
        for row in usable:
            try:
                vectors.append(self.embeddings.load(str(row["embedding_path"])))
                vector_rows.append(row)
            except Exception:
                continue
        if len(vectors) < max(2, min_samples):
            selected, rejected = self.select_top_per_media(rows, min_quality)
            return selected, rejected, "fallback", "not_enough_embeddings_for_dominant_cluster"

        matrix = np.vstack(vectors).astype(np.float32)
        labels, backend = self.cluster_service.dbscan_embeddings(matrix, eps=eps, min_samples=min_samples)
        groups: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(labels):
            if int(label) >= 0:
                groups[int(label)].append(index)
        if not groups:
            selected, rejected = self.select_top_per_media(rows, min_quality)
            return selected, rejected, backend, "no_stable_dominant_cluster"

        def group_rank(item: tuple[int, list[int]]) -> tuple[int, float]:
            _label, indices = item
            avg_quality = float(np.mean([float(vector_rows[index]["quality_score"] or 0.0) for index in indices]))
            return (len(indices), avg_quality)

        _best_label, best_indices = max(groups.items(), key=group_rank)
        selected = {int(vector_rows[index]["id"]) for index in best_indices}
        rejected = [int(row["id"]) for row in rows if int(row["id"]) not in selected]
        return sorted(selected), rejected, backend, "dominant_cluster"

    def select_top_per_media(self, rows: list[dict[str, Any]], min_quality: float) -> tuple[list[int], list[int]]:
        best: dict[int, dict[str, Any]] = {}
        for row in rows:
            media_id = int(row["media_id"])
            quality = float(row.get("quality_score") or 0.0)
            if quality < min_quality and len(rows) > 1:
                continue
            current = best.get(media_id)
            if current is None or quality > float(current.get("quality_score") or 0.0):
                best[media_id] = row
        if not best and rows:
            row = max(rows, key=lambda item: float(item.get("quality_score") or 0.0))
            best[int(row["media_id"])] = row
        selected = {int(row["id"]) for row in best.values()}
        rejected = [int(row["id"]) for row in rows if int(row["id"]) not in selected]
        return sorted(selected), rejected
