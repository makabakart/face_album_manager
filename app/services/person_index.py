from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.models.database import Database

VALID_SOURCES = {"all", "weibo", "local"}
VALID_KINDS = {"all", "auto", "user"}
VALID_REVIEW = {"all", "pending", "confirmed"}
VALID_SORTS = {"faces", "media", "recent", "name", "quality"}


def _source_clause(source: str, library_id: int | None, alias: str = "media") -> tuple[str, list[Any]]:
    source = (source or "all").strip().lower()
    if source not in VALID_SOURCES:
        raise ValueError("source must be all, weibo or local")
    clauses: list[str] = []
    params: list[Any] = []
    if source in {"weibo", "local"}:
        clauses.append(f"{alias}.source = ?")
        params.append(source)
    if library_id is not None:
        clauses.append(f"{alias}.library_id = ?")
        params.append(int(library_id))
    return (" AND ".join(clauses) or "1 = 1"), params


def _cover_url(face_id: Any) -> str | None:
    try:
        value = int(face_id)
    except (TypeError, ValueError):
        return None
    return f"/api/faces/{value}/thumbnail" if value else None


def _face_url(face_id: Any) -> str | None:
    try:
        value = int(face_id)
    except (TypeError, ValueError):
        return None
    return f"/api/faces/{value}/thumbnail" if value else None


def _media_thumb_url(media_id: Any) -> str | None:
    try:
        value = int(media_id)
    except (TypeError, ValueError):
        return None
    return f"/api/media/{value}/thumbnail" if value else None


def _person_id(cluster_id: Any) -> int | None:
    if cluster_id is None:
        return None
    try:
        return int(cluster_id)
    except (TypeError, ValueError):
        return None


class PersonIndex:
    """Read model for the unified all-source people workspace.

    The existing `/api/clusters` endpoint returns every cluster in one payload.
    This service keeps the same database as the source of truth but returns
    compact, source-scoped pages.  A short-lived in-process cache avoids
    rebuilding the cluster aggregate on every request; mutations bump the
    database generation and invalidate it.
    """

    def __init__(self, db: Database) -> None:
        self.db = db
        self._cache: dict[str, Any] = {}
        self._cache_generation: str | None = None

    def invalidate(self) -> None:
        self._cache.clear()
        self._cache_generation = None

    def _current_generation(self) -> str:
        return str(self.db.get_meta("db_generation") or "0")

    def overview(self, source: str = "all", library_id: int | None = None) -> dict[str, Any]:
        where_media, params_media = _source_clause(source, library_id, "media")
        where_face, params_face = _source_clause(source, library_id, "media")
        with self.db.connect() as conn:
            media = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN media.source = 'weibo' THEN 1 ELSE 0 END) AS weibo,
                    SUM(CASE WHEN media.source = 'local' THEN 1 ELSE 0 END) AS local,
                    SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS images,
                    SUM(CASE WHEN media.type = 'video' THEN 1 ELSE 0 END) AS videos
                FROM media
                WHERE {where_media}
                """,
                params_media,
            ).fetchone()
            faces = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN media.source = 'weibo' THEN 1 ELSE 0 END) AS weibo,
                    SUM(CASE WHEN media.source = 'local' THEN 1 ELSE 0 END) AS local,
                    SUM(CASE WHEN face.cluster_id IS NULL THEN 1 ELSE 0 END) AS unclassified,
                    SUM(CASE WHEN face.quality_score >= 0.72 THEN 1 ELSE 0 END) AS high,
                    SUM(CASE WHEN face.quality_score < 0.55 THEN 1 ELSE 0 END) AS low
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE {where_face}
                """,
                params_face,
            ).fetchone()
            clusters = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN cluster.kind = 'user' THEN 1 ELSE 0 END) AS named,
                    SUM(CASE WHEN COALESCE(cluster.review_status, 'pending') = 'confirmed' THEN 1 ELSE 0 END) AS confirmed,
                    SUM(CASE WHEN COALESCE(cluster.review_status, 'pending') != 'confirmed' THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN cluster.hidden = 1 THEN 1 ELSE 0 END) AS hidden
                FROM cluster
                WHERE EXISTS (
                    SELECT 1 FROM face
                    JOIN media ON media.id = face.media_id
                    WHERE face.cluster_id = cluster.id AND {where_face}
                )
                """,
                params_face,
            ).fetchone()
            reviews = conn.execute(
                f"""
                SELECT
                    SUM(CASE WHEN mr.status = 'unreviewed' OR mr.media_id IS NULL THEN 1 ELSE 0 END) AS unreviewed,
                    SUM(CASE WHEN mr.status = 'has_face' THEN 1 ELSE 0 END) AS has_face,
                    SUM(CASE WHEN mr.status = 'no_face' THEN 1 ELSE 0 END) AS no_face
                FROM media
                LEFT JOIN media_review mr ON mr.media_id = media.id
                WHERE {where_media}
                """,
                params_media,
            ).fetchone()
            cross_source = conn.execute(
                f"""
                SELECT COUNT(*) AS n FROM (
                    SELECT face.cluster_id
                    FROM face
                    JOIN media ON media.id = face.media_id
                    WHERE face.cluster_id IS NOT NULL AND {where_face}
                    GROUP BY face.cluster_id
                    HAVING COUNT(DISTINCT media.source) > 1
                )
                """,
                params_face,
            ).fetchone()
            libraries = conn.execute("SELECT COUNT(*) AS n FROM media_library").fetchone()
        return {
            "source": source,
            "library_id": library_id,
            "media": {
                "total": int(media["total"] or 0),
                "weibo": int(media["weibo"] or 0),
                "local": int(media["local"] or 0),
                "images": int(media["images"] or 0),
                "videos": int(media["videos"] or 0),
            },
            "faces": {
                "total": int(faces["total"] or 0),
                "weibo": int(faces["weibo"] or 0),
                "local": int(faces["local"] or 0),
                "unclassified": int(faces["unclassified"] or 0),
                "high": int(faces["high"] or 0),
                "low": int(faces["low"] or 0),
            },
            "clusters": {
                "total": int(clusters["total"] or 0),
                "named": int(clusters["named"] or 0),
                "pending": int(clusters["pending"] or 0),
                "confirmed": int(clusters["confirmed"] or 0),
                "hidden": int(clusters["hidden"] or 0),
                "cross_source": int(cross_source["n"] or 0),
            },
            "reviews": {
                "unreviewed": int(reviews["unreviewed"] or 0),
                "has_face": int(reviews["has_face"] or 0),
                "no_face": int(reviews["no_face"] or 0),
            },
            "libraries": int(libraries["n"] or 0),
        }

    def persons(
        self,
        *,
        source: str = "all",
        library_id: int | None = None,
        q: str = "",
        kind: str = "all",
        review: str = "all",
        sort: str = "faces",
        page: int = 1,
        per_page: int = 60,
        include_hidden: bool = False,
    ) -> dict[str, Any]:
        source = (source or "all").strip().lower()
        kind = (kind or "all").strip().lower()
        review = (review or "all").strip().lower()
        sort = (sort or "faces").strip().lower()
        if source not in VALID_SOURCES:
            raise ValueError("source must be all, weibo or local")
        if kind not in VALID_KINDS:
            raise ValueError("kind must be all, auto or user")
        if review not in VALID_REVIEW:
            raise ValueError("review must be all, pending or confirmed")
        if sort not in VALID_SORTS:
            raise ValueError("sort must be faces, media, recent, name or quality")
        page = max(1, int(page))
        per_page = max(1, min(200, int(per_page)))
        where_media, params_media = _source_clause(source, library_id, "media")
        cache_key = json.dumps(
            [source, library_id, q.strip(), kind, review, sort, page, per_page, bool(include_hidden)],
            ensure_ascii=False,
        )
        generation = self._current_generation()
        if generation != self._cache_generation:
            self.invalidate()
            self._cache_generation = generation
        if cache_key in self._cache:
            return self._cache[cache_key]

        cluster_filters: list[str] = []
        cluster_params: list[Any] = []
        if q.strip():
            cluster_filters.append("cluster.name LIKE ?")
            cluster_params.append(f"%{q.strip()}%")
        if kind == "auto":
            cluster_filters.append("cluster.kind != 'user'")
        elif kind == "user":
            cluster_filters.append("cluster.kind = 'user'")
        if review == "pending":
            cluster_filters.append("COALESCE(cluster.review_status, 'pending') != 'confirmed'")
        elif review == "confirmed":
            cluster_filters.append("COALESCE(cluster.review_status, 'pending') = 'confirmed'")
        if not include_hidden:
            cluster_filters.append("cluster.hidden = 0")
        extra_sql = (" AND " + " AND ".join(cluster_filters)) if cluster_filters else ""
        order_sql = {
            "faces": "grouped.face_count DESC, grouped.media_count DESC, cluster.id ASC",
            "media": "grouped.media_count DESC, grouped.face_count DESC, cluster.id ASC",
            "recent": "grouped.last_mtime_ns DESC, grouped.face_count DESC, cluster.id ASC",
            "name": "cluster.name COLLATE NOCASE ASC, cluster.id ASC",
            "quality": "grouped.avg_quality DESC, grouped.face_count DESC, cluster.id ASC",
        }[sort]

        base_sql = f"""
            WITH scoped AS (
                SELECT
                    face.id AS face_id,
                    face.cluster_id,
                    face.quality_score,
                    media.id AS media_id,
                    media.type,
                    media.source,
                    media.mtime_ns
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE face.cluster_id IS NOT NULL
                  AND {where_media}
            ),
            grouped AS (
                SELECT
                    scoped.cluster_id,
                    COUNT(*) AS face_count,
                    COUNT(DISTINCT scoped.media_id) AS media_count,
                    SUM(CASE WHEN scoped.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                    SUM(CASE WHEN scoped.type = 'video' THEN 1 ELSE 0 END) AS video_count,
                    SUM(CASE WHEN scoped.source = 'weibo' THEN 1 ELSE 0 END) AS weibo_faces,
                    SUM(CASE WHEN scoped.source = 'local' THEN 1 ELSE 0 END) AS local_faces,
                    COUNT(DISTINCT CASE WHEN scoped.source = 'weibo' THEN scoped.media_id END) AS weibo_media,
                    COUNT(DISTINCT CASE WHEN scoped.source = 'local' THEN scoped.media_id END) AS local_media,
                    AVG(scoped.quality_score) AS avg_quality,
                    MIN(scoped.mtime_ns) AS first_mtime_ns,
                    MAX(scoped.mtime_ns) AS last_mtime_ns
                FROM scoped
                GROUP BY scoped.cluster_id
            )
            SELECT
                grouped.*,
                cluster.name,
                cluster.kind,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                cluster.confirmed_at,
                cluster.hidden,
                cluster.cover_face_id
            FROM grouped
            JOIN cluster ON cluster.id = grouped.cluster_id
            WHERE 1 = 1 {extra_sql}
        """
        with self.db.connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) AS n FROM ({base_sql})", [*params_media, *cluster_params]).fetchone()["n"]
                or 0
            )
            rows = conn.execute(
                f"{base_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                [*params_media, *cluster_params, per_page, (page - 1) * per_page],
            ).fetchall()
        all_sources: dict[int, dict[str, dict[str, int]]] = {}
        page_ids = sorted({int(row["cluster_id"]) for row in rows})
        scoped_covers: dict[int, int] = {}
        if page_ids and (source != "all" or library_id is not None):
            # The person's canonical cover_face_id comes from the whole
            # cluster.  When the user filters to one source/library, that
            # cover may be a Weibo face and the local view would fail to
            # preview it.  Only re-pick covers that are actually outside the
            # filtered scope; re-ranking every page cluster would turn a
            # <100ms list query into a full scan of the biggest clusters.
            cover_ids = {int(row["cover_face_id"]) for row in rows if row["cover_face_id"]}
            cover_meta: dict[int, tuple[str, int | None]] = {}
            if cover_ids:
                cover_placeholders = ",".join(["?"] * len(cover_ids))
                with self.db.connect() as conn:
                    for cover_row in conn.execute(
                        f"""
                        SELECT face.id AS face_id, media.source AS source,
                               media.library_id AS library_id
                        FROM face
                        JOIN media ON media.id = face.media_id
                        WHERE face.id IN ({cover_placeholders})
                        """,
                        list(cover_ids),
                    ).fetchall():
                        cover_meta[int(cover_row["face_id"])] = (
                            str(cover_row["source"] or "local"),
                            cover_row["library_id"],
                        )
            need_scope: list[int] = []
            for row in rows:
                cover_face_id = row["cover_face_id"]
                if not cover_face_id:
                    need_scope.append(int(row["cluster_id"]))
                    continue
                meta = cover_meta.get(int(cover_face_id))
                if meta is None:
                    need_scope.append(int(row["cluster_id"]))
                    continue
                cover_source, cover_library = meta
                if source in {"weibo", "local"} and cover_source != source:
                    need_scope.append(int(row["cluster_id"]))
                elif library_id is not None and int(cover_library or -1) != int(library_id):
                    need_scope.append(int(row["cluster_id"]))
            if need_scope:
                scope_placeholders = ",".join(["?"] * len(need_scope))
                with self.db.connect() as conn:
                    cover_rows = conn.execute(
                        f"""
                        WITH ranked AS (
                            SELECT face.cluster_id AS cluster_id,
                                   face.id AS face_id,
                                   ROW_NUMBER() OVER (
                                       PARTITION BY face.cluster_id
                                       ORDER BY face.quality_score DESC, face.id ASC
                                   ) AS rn
                            FROM face
                            JOIN media ON media.id = face.media_id
                            WHERE face.cluster_id IN ({scope_placeholders})
                              AND {where_media}
                        )
                        SELECT cluster_id, face_id FROM ranked WHERE rn = 1
                        """,
                        [*need_scope, *params_media],
                    ).fetchall()
                scoped_covers = {
                    int(cover_row["cluster_id"]): int(cover_row["face_id"])
                    for cover_row in cover_rows
                }
        if page_ids:
            placeholders = ",".join(["?"] * len(page_ids))
            with self.db.connect() as conn:
                source_rows = conn.execute(
                    f"""
                    SELECT face.cluster_id AS cluster_id, media.source AS source,
                           COUNT(*) AS face_count,
                           COUNT(DISTINCT media.id) AS media_count
                    FROM face
                    JOIN media ON media.id = face.media_id
                    WHERE face.cluster_id IN ({placeholders})
                    GROUP BY face.cluster_id, media.source
                    """,
                    page_ids,
                ).fetchall()
            for source_row in source_rows:
                cluster_key = int(source_row["cluster_id"])
                source_key = str(source_row["source"] or "local")
                all_sources.setdefault(cluster_key, {})[source_key] = {
                    "faces": int(source_row["face_count"] or 0),
                    "media": int(source_row["media_count"] or 0),
                }
        persons = []
        for row in rows:
            cluster_key = int(row["cluster_id"])
            source_counts = all_sources.get(cluster_key, {})
            weibo_faces = int(source_counts.get("weibo", {}).get("faces", 0))
            local_faces = int(source_counts.get("local", {}).get("faces", 0))
            persons.append(
                {
                    "cluster_id": int(row["cluster_id"]),
                    "id": int(row["cluster_id"]),
                    "name": row["name"],
                    "kind": row["kind"] or "auto",
                    "review_status": row["review_status"],
                    "confirmed_at": row["confirmed_at"],
                    "hidden": bool(row["hidden"]),
                    "face_count": int(row["face_count"] or 0),
                    "media_count": int(row["media_count"] or 0),
                    "image_count": int(row["image_count"] or 0),
                    "video_count": int(row["video_count"] or 0),
                    "avg_quality": row["avg_quality"],
                    "first_mtime_ns": row["first_mtime_ns"],
                    "last_mtime_ns": row["last_mtime_ns"],
                    "cover_url": _cover_url(scoped_covers.get(cluster_key) or row["cover_face_id"]),
                    "cross_source": weibo_faces > 0 and local_faces > 0,
                    "sources": {
                        "weibo": {
                            "faces": weibo_faces,
                            "media": int(source_counts.get("weibo", {}).get("media", 0)),
                        },
                        "local": {
                            "faces": local_faces,
                            "media": int(source_counts.get("local", {}).get("media", 0)),
                        },
                    },
                }
            )
        result = {
            "source": source,
            "library_id": library_id,
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": (total + per_page - 1) // per_page,
            "persons": persons,
        }
        self._cache[cache_key] = result
        return result

    def person_detail(
        self,
        cluster_id: int,
        *,
        source: str = "all",
        library_id: int | None = None,
    ) -> dict[str, Any] | None:
        where_media, params_media = _source_clause(source, library_id, "media")
        with self.db.connect() as conn:
            cluster = conn.execute("SELECT * FROM cluster WHERE id = ?", (cluster_id,)).fetchone()
            if cluster is None:
                return None
            summary = conn.execute(
                f"""
                SELECT
                    COUNT(face.id) AS face_count,
                    COUNT(DISTINCT media.id) AS media_count,
                    SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                    SUM(CASE WHEN media.type = 'video' THEN 1 ELSE 0 END) AS video_count,
                    SUM(CASE WHEN media.source = 'weibo' THEN 1 ELSE 0 END) AS weibo_faces,
                    SUM(CASE WHEN media.source = 'local' THEN 1 ELSE 0 END) AS local_faces,
                    COUNT(DISTINCT CASE WHEN media.source = 'weibo' THEN media.id END) AS weibo_media,
                    COUNT(DISTINCT CASE WHEN media.source = 'local' THEN media.id END) AS local_media,
                    AVG(face.quality_score) AS avg_quality,
                    MIN(media.mtime_ns) AS first_mtime_ns,
                    MAX(media.mtime_ns) AS last_mtime_ns
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE face.cluster_id = ? AND {where_media}
                """,
                [cluster_id, *params_media],
            ).fetchone()
            media_rows = conn.execute(
                f"""
                SELECT media.id, media.path, media.type, media.mtime_ns, media.source,
                       media.width, media.height, media.duration
                FROM media
                JOIN face ON face.media_id = media.id
                WHERE face.cluster_id = ? AND {where_media}
                GROUP BY media.id
                ORDER BY media.mtime_ns DESC
                LIMIT 200
                """,
                [cluster_id, *params_media],
            ).fetchall()
            video_rows = conn.execute(
                f"""
                SELECT media.id, media.path, media.mtime_ns, media.duration
                FROM media
                JOIN face ON face.media_id = media.id
                WHERE face.cluster_id = ? AND media.type = 'video' AND {where_media}
                GROUP BY media.id
                ORDER BY media.mtime_ns DESC
                LIMIT 8
                """,
                [cluster_id, *params_media],
            ).fetchall()
            cover_face_id = cluster["cover_face_id"]
            if source != "all" or library_id is not None:
                scoped_cover = conn.execute(
                    f"""
                    SELECT face.id
                    FROM face
                    JOIN media ON media.id = face.media_id
                    WHERE face.cluster_id = ? AND {where_media}
                    ORDER BY face.quality_score DESC, face.id ASC
                    LIMIT 1
                    """,
                    [cluster_id, *params_media],
                ).fetchone()
                if scoped_cover is not None:
                    cover_face_id = scoped_cover["id"]
            operations = conn.execute(
                """
                SELECT id, action, source_cluster, target_cluster, time, undone_at
                FROM user_operation
                WHERE source_cluster = ? OR target_cluster = ?
                ORDER BY id DESC
                LIMIT 6
                """,
                (str(cluster_id), str(cluster_id)),
            ).fetchall()
            source_rows = conn.execute(
                """
                SELECT media.source AS source,
                       COUNT(face.id) AS face_count,
                       COUNT(DISTINCT media.id) AS media_count
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE face.cluster_id = ?
                GROUP BY media.source
                """,
                (cluster_id,),
            ).fetchall()
            library_rows = conn.execute(
                f"""
                SELECT media.library_id AS library_id,
                       ml.name AS library_name,
                       ml.path AS library_path,
                       COUNT(DISTINCT media.id) AS media_count,
                       COUNT(face.id) AS face_count
                FROM face
                JOIN media ON media.id = face.media_id
                LEFT JOIN media_library ml ON ml.id = media.library_id
                WHERE face.cluster_id = ? AND {where_media}
                GROUP BY media.library_id
                ORDER BY media_count DESC, media.library_id ASC
                """,
                [cluster_id, *params_media],
            ).fetchall()
        all_sources: dict[str, dict[str, int]] = {}
        for source_row in source_rows:
            source_key = str(source_row["source"] or "local")
            all_sources[source_key] = {
                "faces": int(source_row["face_count"] or 0),
                "media": int(source_row["media_count"] or 0),
            }
        directory_counts: Counter[str] = Counter()
        for row in media_rows:
            try:
                directory_counts[str(Path(row["path"]).parent)] += 1
            except (OSError, ValueError):
                continue
        weibo_faces = int(all_sources.get("weibo", {}).get("faces", 0))
        local_faces = int(all_sources.get("local", {}).get("faces", 0))
        return {
            "cluster_id": cluster_id,
            "id": cluster_id,
            "name": cluster["name"],
            "kind": cluster["kind"] or "auto",
            "review_status": cluster["review_status"] or "pending",
            "confirmed_at": cluster["confirmed_at"],
            "hidden": bool(cluster["hidden"]),
            "cover_url": _cover_url(cover_face_id),
            "face_count": int(summary["face_count"] or 0),
            "media_count": int(summary["media_count"] or 0),
            "image_count": int(summary["image_count"] or 0),
            "video_count": int(summary["video_count"] or 0),
            "avg_quality": summary["avg_quality"],
            "first_mtime_ns": summary["first_mtime_ns"],
            "last_mtime_ns": summary["last_mtime_ns"],
            "cross_source": weibo_faces > 0 and local_faces > 0,
            "sources": {
                "weibo": {
                    "faces": weibo_faces,
                    "media": int(all_sources.get("weibo", {}).get("media", 0)),
                },
                "local": {
                    "faces": local_faces,
                    "media": int(all_sources.get("local", {}).get("media", 0)),
                },
            },
            "directories": [
                {"path": path, "count": count}
                for path, count in directory_counts.most_common(6)
            ],
            "libraries": [
                {
                    "id": int(row["library_id"]) if row["library_id"] is not None else None,
                    "name": row["library_name"] or ("未归属个人库" if row["library_id"] is None else f"库 {row['library_id']}"),
                    "path": row["library_path"],
                    "exists": bool(row["library_path"]) and Path(str(row["library_path"])).is_dir(),
                    "media_count": int(row["media_count"] or 0),
                    "face_count": int(row["face_count"] or 0),
                }
                for row in library_rows
                if row["library_id"] is not None
            ],
            "videos": [
                {
                    "media_id": int(row["id"]),
                    "filename": Path(str(row["path"])).name,
                    "path": row["path"],
                    "mtime_ns": row["mtime_ns"],
                    "duration": row["duration"],
                    "frame_url": f"/api/media/{int(row['id'])}/frame",
                }
                for row in video_rows
            ],
            "operations": [dict(row) for row in operations],
        }

    def faces(
        self,
        cluster_id: int | str,
        *,
        source: str = "all",
        library_id: int | None = None,
        page: int = 1,
        per_page: int = 96,
        quality: str = "all",
        include_siblings: bool = False,
    ) -> dict[str, Any]:
        page = max(1, int(page))
        per_page = max(1, min(200, int(per_page)))
        where_media, params_media = _source_clause(source, library_id, "media")
        cluster_sql = "face.cluster_id IS NULL" if cluster_id == "unclassified" else "face.cluster_id = ?"
        cluster_params: list[Any] = [] if cluster_id == "unclassified" else [int(cluster_id)]
        quality_sql = ""
        if quality == "low":
            quality_sql = " AND face.quality_score < 0.55"
        elif quality == "high":
            quality_sql = " AND face.quality_score >= 0.72"
        elif quality == "confirmed":
            quality_sql = " AND COALESCE(cluster.review_status, 'pending') = 'confirmed'"
        elif quality not in {"all", "mixed"}:
            raise ValueError("quality must be all, low, high, mixed or confirmed")
        where_sql = f"{cluster_sql} AND {where_media}{quality_sql}"
        params = [*cluster_params, *params_media]
        with self.db.connect() as conn:
            total = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) AS n
                    FROM face
                    JOIN media ON media.id = face.media_id
                    LEFT JOIN cluster ON cluster.id = face.cluster_id
                    WHERE {where_sql}
                    """,
                    params,
                ).fetchone()["n"]
                or 0
            )
            rows = conn.execute(
                f"""
                SELECT
                    face.*,
                    media.path,
                    media.type AS media_type,
                    media.source AS media_source,
                    media.external_id,
                    media.width,
                    media.height,
                    media.duration,
                    cluster.name AS cluster_name
                FROM face
                JOIN media ON media.id = face.media_id
                LEFT JOIN cluster ON cluster.id = face.cluster_id
                WHERE {where_sql}
                ORDER BY face.quality_score DESC, face.id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, per_page, (page - 1) * per_page],
            ).fetchall()
            siblings: dict[int, list[dict[str, Any]]] = {}
            if include_siblings and rows:
                media_ids = sorted({int(row["media_id"]) for row in rows})
                placeholders = ",".join(["?"] * len(media_ids))
                sibling_rows = conn.execute(
                    f"""
                    SELECT face.id, face.media_id, face.bbox, face.cluster_id,
                           cluster.name AS cluster_name
                    FROM face
                    LEFT JOIN cluster ON cluster.id = face.cluster_id
                    WHERE face.media_id IN ({placeholders})
                    ORDER BY face.quality_score DESC, face.id ASC
                    """,
                    media_ids,
                ).fetchall()
                by_media: dict[int, list[dict[str, Any]]] = {}
                for row in sibling_rows:
                    by_media.setdefault(int(row["media_id"]), []).append(
                        {
                            "id": int(row["id"]),
                            "bbox": json.loads(row["bbox"]),
                            "cluster_id": row["cluster_id"],
                            "cluster_name": row["cluster_name"] or "未分类",
                        }
                    )
                for row in rows:
                    siblings[int(row["id"])] = by_media.get(int(row["media_id"]), [])
        faces = []
        for row in rows:
            face_id = int(row["id"])
            faces.append(
                {
                    "id": face_id,
                    "face_id": face_id,
                    "media_id": int(row["media_id"]),
                    "path": row["path"],
                    "filename": Path(str(row["path"])).name,
                    "media_type": row["media_type"],
                    "media_source": row["media_source"] or "local",
                    "external_id": row["external_id"],
                    "thumbnail_url": _media_thumb_url(row["media_id"]),
                    "face_url": _face_url(face_id),
                    "bbox": json.loads(row["bbox"]),
                    "cluster_id": row["cluster_id"],
                    "cluster_name": row["cluster_name"] or "未分类",
                    "quality_score": row["quality_score"],
                    "frame_ts": row["frame_ts"],
                    "width": row["width"],
                    "height": row["height"],
                    "duration": row["duration"],
                    "is_user_labeled": bool(row["is_user_labeled"]),
                    "media_faces": siblings.get(face_id, []),
                }
            )
        return {
            "cluster_id": cluster_id,
            "source": source,
            "library_id": library_id,
            "page": page,
            "per_page": per_page,
            "total": total,
            "faces": faces,
        }
