from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api")


@router.get("/libraries/overview")
def libraries_overview(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                library.*,
                COUNT(DISTINCT media.id) AS media_count,
                COUNT(face.id) AS face_count,
                COUNT(DISTINCT CASE WHEN media.type = 'image' THEN media.id END) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count
            FROM media_library AS library
            LEFT JOIN media ON media.library_id = library.id
            LEFT JOIN face ON face.media_id = media.id
            GROUP BY library.id
            ORDER BY library.enabled DESC, library.id ASC
            """
        ).fetchall()
    libraries = []
    for row in rows:
        libraries.append(
            {
                "id": int(row["id"]),
                "name": row["name"],
                "path": row["path"],
                "exists": Path(str(row["path"])).is_dir(),
                "enabled": bool(row["enabled"]),
                "media_count": int(row["media_count"] or 0),
                "face_count": int(row["face_count"] or 0),
                "image_count": int(row["image_count"] or 0),
                "video_count": int(row["video_count"] or 0),
                "last_scan_at": row["last_scan_at"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
        )
    return {"libraries": libraries}


@router.get("/libraries/{library_id}/stats")
def library_stats(request: Request, library_id: int) -> dict[str, Any]:
    db = request.app.state.db
    library = db.get_library(int(library_id))
    if library is None:
        raise HTTPException(status_code=404, detail="library not found")
    with db.connect() as conn:
        stats = conn.execute(
            """
            SELECT
                COUNT(DISTINCT media.id) AS media_count,
                COUNT(face.id) AS face_count,
                COUNT(DISTINCT CASE WHEN media.type = 'image' THEN media.id END) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                COUNT(DISTINCT CASE WHEN media.source = 'weibo' THEN media.id END) AS weibo_media,
                COUNT(DISTINCT CASE WHEN media.source = 'local' THEN media.id END) AS local_media,
                MIN(media.mtime_ns) AS first_mtime_ns,
                MAX(media.mtime_ns) AS last_mtime_ns
            FROM media
            LEFT JOIN face ON face.media_id = media.id
            WHERE media.library_id = ?
            """,
            (int(library_id),),
        ).fetchone()
        reviewed = conn.execute(
            """
            SELECT
                SUM(CASE WHEN mr.status = 'has_face' THEN 1 ELSE 0 END) AS has_face,
                SUM(CASE WHEN mr.status = 'no_face' THEN 1 ELSE 0 END) AS no_face,
                SUM(CASE WHEN mr.status = 'unreviewed' OR mr.media_id IS NULL THEN 1 ELSE 0 END) AS unreviewed
            FROM media
            LEFT JOIN media_review mr ON mr.media_id = media.id
            WHERE media.library_id = ?
            """,
            (int(library_id),),
        ).fetchone()
    return {
        "id": int(library["id"]),
        "name": library["name"],
        "path": library["path"],
        "enabled": bool(library["enabled"]),
        "last_scan_at": library["last_scan_at"],
        "media_count": int(stats["media_count"] or 0),
        "face_count": int(stats["face_count"] or 0),
        "image_count": int(stats["image_count"] or 0),
        "video_count": int(stats["video_count"] or 0),
        "sources": {
            "weibo": int(stats["weibo_media"] or 0),
            "local": int(stats["local_media"] or 0),
        },
        "reviews": {
            "unreviewed": int(reviewed["unreviewed"] or 0),
            "has_face": int(reviewed["has_face"] or 0),
            "no_face": int(reviewed["no_face"] or 0),
        },
        "first_mtime_ns": stats["first_mtime_ns"],
        "last_mtime_ns": stats["last_mtime_ns"],
    }
