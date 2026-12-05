from __future__ import annotations

import ipaddress
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services.media_files import MediaPathError, media_content_type, resolve_media_file

router = APIRouter(prefix="/api")


class MediaReviewItem(BaseModel):
    media_id: int | None = None
    external_id: str | None = None
    status: str
    note: str | None = None


class MediaReviewRequest(BaseModel):
    items: list[MediaReviewItem] = Field(default_factory=list)


def _loopback(request: Request) -> bool:
    host = (request.client.host if request.client else "") or ""
    if host in {"localhost", "::1"}:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback


def _media_allowed(request: Request, row: Any) -> bool:
    if str(row["source"] or "local") != "local":
        return True
    config = request.app.state.config
    if bool(getattr(config, "personal_lan_visible", False)):
        return True
    return _loopback(request)


def _media_payload(row: Any) -> dict[str, Any]:
    path = Path(str(row["path"]))
    try:
        exists = path.is_file()
    except OSError:
        exists = False
    return {
        "media_id": int(row["id"]),
        "id": int(row["id"]),
        "path": row["path"],
        "filename": path.name,
        "exists": exists,
        "source": row["source"] or "local",
        "external_id": row["external_id"],
        "type": row["type"],
        "width": row["width"],
        "height": row["height"],
        "duration": row["duration"],
        "mtime_ns": row["mtime_ns"],
        "thumbnail_url": f"/api/media/{int(row['id'])}/thumbnail",
        "review_status": row["review_status"] if "review_status" in row.keys() else "unreviewed",
        "face_count": int(row["face_count"] or 0) if "face_count" in row.keys() else 0,
        "library_id": row["library_id"] if "library_id" in row.keys() else None,
        "library_name": row["library_name"] if "library_name" in row.keys() else None,
    }


@router.get("/media/queue")
def media_queue(
    request: Request,
    source: str = "all",
    library_id: int | None = None,
    person_id: int | None = None,
    status: str = "unreviewed",
    q: str = "",
    sort: str = "recent",
    page: int = 1,
    per_page: int = 60,
) -> dict[str, Any]:
    source = (source or "all").strip().lower()
    if source not in {"all", "weibo", "local"}:
        raise HTTPException(status_code=400, detail="source must be all, weibo or local")
    status = (status or "all").strip().lower()
    if status not in {"all", "unreviewed", "has_face", "no_face"}:
        raise HTTPException(status_code=400, detail="invalid review status")
    page = max(1, int(page))
    per_page = max(1, min(200, int(per_page)))
    filters: list[str] = []
    params: list[Any] = []
    personal_visible = bool(getattr(request.app.state.config, "personal_lan_visible", False)) or _loopback(request)
    if not personal_visible:
        if source == "local":
            raise HTTPException(status_code=403, detail="个人照片库媒体仅限本机访问")
        filters.append("media.source != 'local'")
    if source in {"weibo", "local"}:
        filters.append("media.source = ?")
        params.append(source)
    if library_id is not None:
        filters.append("media.library_id = ?")
        params.append(int(library_id))
    if person_id is not None:
        # Media-level person filter: one photo appears once even if several
        # detected faces belong to the same cluster.
        filters.append(
            "EXISTS (SELECT 1 FROM face pf WHERE pf.media_id = media.id AND pf.cluster_id = ?)"
        )
        params.append(int(person_id))
    if status == "unreviewed":
        filters.append("(mr.status IS NULL OR mr.status = 'unreviewed')")
    elif status in {"has_face", "no_face"}:
        filters.append("mr.status = ?")
        params.append(status)
    if q.strip():
        filters.append("(media.path LIKE ? OR media.external_id LIKE ?)")
        like = f"%{q.strip()}%"
        params.extend([like, like])
    where_sql = " AND ".join(filters) or "1 = 1"
    db = request.app.state.db
    with db.connect() as conn:
        total = int(
            conn.execute(
                f"""
                SELECT COUNT(*) AS n
                FROM media
                LEFT JOIN media_review mr ON mr.media_id = media.id
                WHERE {where_sql}
                """,
                params,
            ).fetchone()["n"]
            or 0
        )
        order_sql = {
            "recent": "media.mtime_ns DESC, media.id DESC",
            "faces": "face_count DESC, media.mtime_ns DESC, media.id DESC",
            "name": "media.path COLLATE NOCASE ASC, media.id ASC",
        }.get(sort, "media.mtime_ns DESC, media.id DESC")
        rows = conn.execute(
            f"""
            SELECT
                media.*,
                COALESCE(mr.status, 'unreviewed') AS review_status,
                COUNT(face.id) AS face_count,
                ml.name AS library_name
            FROM media
            LEFT JOIN media_review mr ON mr.media_id = media.id
            LEFT JOIN face ON face.media_id = media.id
            LEFT JOIN media_library ml ON ml.id = media.library_id
            WHERE {where_sql}
            GROUP BY media.id
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,
            [*params, per_page, (page - 1) * per_page],
        ).fetchall()
    items = [_media_payload(row) for row in rows if _media_allowed(request, row)]
    return {
        "source": source,
        "library_id": library_id,
        "status": status,
        "page": page,
        "per_page": per_page,
        "total": total,
        "items": items,
    }


@router.get("/media/{media_id}")
def media_detail(request: Request, media_id: int) -> dict[str, Any]:
    db = request.app.state.db
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT media.*, COALESCE(mr.status, 'unreviewed') AS review_status,
                   COUNT(face.id) AS face_count
            FROM media
            LEFT JOIN media_review mr ON mr.media_id = media.id
            LEFT JOIN face ON face.media_id = media.id
            WHERE media.id = ?
            GROUP BY media.id
            """,
            (int(media_id),),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="media not found")
        if not _media_allowed(request, row):
            raise HTTPException(status_code=403, detail="personal media is available on the local machine only")
        faces = conn.execute(
            """
            SELECT face.id, face.bbox, face.quality_score, face.cluster_id,
                   cluster.name AS cluster_name
            FROM face
            LEFT JOIN cluster ON cluster.id = face.cluster_id
            WHERE face.media_id = ?
            ORDER BY face.quality_score DESC, face.id ASC
            """,
            (int(media_id),),
        ).fetchall()
    payload = _media_payload(row)
    payload["faces"] = [
        {
            "id": int(item["id"]),
            "face_id": int(item["id"]),
            "bbox": json.loads(item["bbox"]),
            "quality_score": item["quality_score"],
            "cluster_id": item["cluster_id"],
            "cluster_name": item["cluster_name"] or "未分类",
            "face_url": f"/api/faces/{int(item['id'])}/thumbnail",
        }
        for item in faces
    ]
    payload["file_url"] = f"/api/media/{int(media_id)}/file"
    return payload


@router.get("/media/{media_id}/file")
def media_file(request: Request, media_id: int, download: bool = False) -> FileResponse:
    db = request.app.state.db
    row = db.get_media(int(media_id))
    if row is None:
        raise HTTPException(status_code=404, detail="media not found")
    if not _media_allowed(request, row):
        raise HTTPException(status_code=403, detail="personal media is available on the local machine only")
    try:
        path, _row = resolve_media_file(db, int(media_id))
    except MediaPathError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    headers = {
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
    }
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return FileResponse(path, media_type=media_content_type(path), headers=headers)


@router.post("/media/review")
def set_media_review(request: Request, payload: MediaReviewRequest) -> dict[str, Any]:
    if not payload.items:
        raise HTTPException(status_code=400, detail="items required")
    db = request.app.state.db
    updated: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for item in payload.items:
        status = item.status.strip().lower()
        if status not in {"unreviewed", "has_face", "no_face"}:
            errors.append({"item": item.model_dump(), "error": "invalid status"})
            continue
        row = None
        if item.media_id is not None:
            row = db.get_media(int(item.media_id))
        elif item.external_id:
            row = db.get_media_by_external_id(item.external_id, "weibo")
            if row is None:
                row = db.get_media_by_external_id(item.external_id)
        if row is None:
            errors.append({"item": item.model_dump(), "error": "media not found"})
            continue
        db.set_media_review(int(row["id"]), status, item.note)
        updated.append(
            {
                "media_id": int(row["id"]),
                "external_id": row["external_id"],
                "status": status,
                "note": item.note,
            }
        )
    if updated:
        db.bump_generation()
    return {"ok": not errors, "updated": updated, "errors": errors}
