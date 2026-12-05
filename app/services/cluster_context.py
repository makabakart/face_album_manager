from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def cluster_context_by_ids(
    db: Any,
    cluster_ids: Iterable[Any],
    *,
    samples_per_cluster: int = 0,
) -> dict[int, dict[str, Any]]:
    ids = _normalized_cluster_ids(cluster_ids)
    if not ids:
        return {}
    placeholders = ",".join(["?"] * len(ids))
    with db.connect() as conn:
        cluster_rows = conn.execute(
            f"""
            SELECT
                cluster.id,
                cluster.name,
                cluster.cover_face_id,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                cluster.confirmed_at,
                COUNT(face.id) AS face_count,
                COALESCE(SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END), 0) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                AVG(face.quality_score) AS avg_quality
            FROM cluster
            LEFT JOIN face ON face.cluster_id = cluster.id
            LEFT JOIN media ON media.id = face.media_id
            WHERE cluster.id IN ({placeholders})
            GROUP BY cluster.id
            """,
            ids,
        ).fetchall()
        sample_rows: list[Any] = []
        sample_limit = max(0, int(samples_per_cluster or 0))
        if sample_limit > 0:
            sample_rows = conn.execute(
                f"""
                WITH ranked AS (
                    SELECT
                        face.id,
                        face.media_id,
                        face.cluster_id,
                        face.quality_score,
                        face.frame_ts,
                        face.is_user_labeled,
                        media.path,
                        media.type AS media_type,
                        ROW_NUMBER() OVER (
                            PARTITION BY face.cluster_id
                            ORDER BY face.is_user_labeled DESC, face.quality_score DESC, face.id DESC
                        ) AS rn
                    FROM face
                    JOIN media ON media.id = face.media_id
                    WHERE face.cluster_id IN ({placeholders})
                )
                SELECT *
                FROM ranked
                WHERE rn <= ?
                ORDER BY cluster_id ASC, rn ASC
                """,
                [*ids, sample_limit],
            ).fetchall()

    samples_by_cluster: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        cluster_id = int(row["cluster_id"])
        media_id = int(row["media_id"])
        face_id = int(row["id"])
        samples_by_cluster[cluster_id].append(
            {
                "id": face_id,
                "media_id": media_id,
                "filename": Path(str(row["path"])).name,
                "media_type": row["media_type"],
                "face_url": f"/api/faces/{face_id}/thumbnail",
                "thumbnail_url": f"/api/media/{media_id}/thumbnail",
                "quality_score": row["quality_score"],
                "frame_ts": row["frame_ts"],
                "is_user_labeled": bool(row["is_user_labeled"]),
            }
        )

    return {
        int(row["id"]): {
            "cluster_id": int(row["id"]),
            "name": row["name"],
            "face_count": int(row["face_count"] or 0),
            "image_count": int(row["image_count"] or 0),
            "video_count": int(row["video_count"] or 0),
            "avg_quality": row["avg_quality"],
            "review_status": row["review_status"],
            "confirmed_at": row["confirmed_at"],
            "cover_face_id": row["cover_face_id"],
            "cover_url": f"/api/faces/{int(row['cover_face_id'])}/thumbnail" if row["cover_face_id"] else None,
            "samples": samples_by_cluster.get(int(row["id"]), []),
        }
        for row in cluster_rows
    }


def _normalized_cluster_ids(values: Iterable[Any]) -> list[int]:
    ids: set[int] = set()
    for value in values:
        try:
            cluster_id = int(value)
        except (TypeError, ValueError):
            continue
        if cluster_id > 0:
            ids.add(cluster_id)
    return sorted(ids)
