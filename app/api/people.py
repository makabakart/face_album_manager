from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.routes import _invalidate_person_caches, backup_before_mutation
from app.services.backup_service import list_backups
from app.services.face_engine import status_as_dict
from app.services.person_index import PersonIndex

router = APIRouter(prefix="/api")


class MergePeopleRequest(BaseModel):
    source_cluster_ids: list[int] = Field(default_factory=list)
    target_cluster_id: int
    allow_cross_source: bool = False


class MoveFacesRequest(BaseModel):
    face_ids: list[int] = Field(default_factory=list)
    target_cluster_id: int | None = None
    create_new: bool = False
    new_name: str | None = None
    allow_cross_source: bool = False


class SplitPersonRequest(BaseModel):
    face_ids: list[int] = Field(default_factory=list)
    name: str = ""
    allow_cross_source: bool = False


class RenamePersonRequest(BaseModel):
    name: str = ""


class ReviewStatusRequest(BaseModel):
    status: str = "pending"


class HiddenRequest(BaseModel):
    hidden: bool = True


class ReviewFacesRequest(BaseModel):
    face_ids: list[int] = Field(default_factory=list)
    person_id: int
    status: str


def _person_index(request: Request) -> PersonIndex:
    index = getattr(request.app.state, "person_index", None)
    if index is None:
        raise HTTPException(status_code=503, detail="person index is not ready")
    return index


def _source_counts(db: Any, cluster_ids: list[int]) -> dict[int, dict[str, int]]:
    ids = sorted({int(item) for item in cluster_ids})
    if not ids:
        return {}
    placeholders = ",".join(["?"] * len(ids))
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT face.cluster_id, media.source, COUNT(*) AS n
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE face.cluster_id IN ({placeholders})
            GROUP BY face.cluster_id, media.source
            """,
            ids,
        ).fetchall()
    result: dict[int, dict[str, int]] = {cluster_id: {} for cluster_id in ids}
    for row in rows:
        result[int(row["cluster_id"])][str(row["source"] or "local")] = int(row["n"] or 0)
    return result


def _face_source_counts(db: Any, face_ids: list[int]) -> dict[str, int]:
    ids = sorted({int(item) for item in face_ids})
    if not ids:
        return {}
    placeholders = ",".join(["?"] * len(ids))
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT media.source, COUNT(*) AS n
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE face.id IN ({placeholders})
            GROUP BY media.source
            """,
            ids,
        ).fetchall()
    return {str(row["source"] or "local"): int(row["n"] or 0) for row in rows}


def _cross_source_error(clusters: dict[int, dict[str, int]], face_counts: dict[str, int] | None = None) -> None:
    total: dict[str, int] = {}
    for counts in clusters.values():
        for source, count in counts.items():
            total[source] = total.get(source, 0) + int(count)
    if face_counts:
        for source, count in face_counts.items():
            total[source] = total.get(source, 0) + int(count)
    if len(total) > 1:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "cross_source_merge_requires_confirmation",
                "message": "这次操作会让人物同时包含微博和个人库人脸，请确认后使用 allow_cross_source=true 重试。",
                "sources": total,
                "clusters": {str(key): value for key, value in clusters.items()},
                "faces": face_counts or {},
            },
        )


@router.get("/health/ready")
def health_ready(request: Request) -> dict[str, Any]:
    engine = getattr(request.app.state, "face_engine", None)
    centroid = getattr(request.app.state, "centroid_cache", None)
    model = getattr(request.app.state, "model_cache", None)
    db = request.app.state.db
    return {
        "ready": True,
        "app": "FaceAlbumManager",
        "pid": os.getpid(),
        "database": {
            "generation": db.get_meta("db_generation"),
            "centroid_generation": db.get_meta("centroid_generation"),
        },
        "engine": status_as_dict(engine.status) if engine is not None else {"available": False},
        "centroids": centroid.status() if centroid is not None else {"ready": False},
        "models": model.status() if model is not None else {},
    }


@router.post("/warm")
def warm(request: Request, force: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    engine = getattr(request.app.state, "face_engine", None)
    if engine is not None:
        try:
            initialize = getattr(engine, "initialize", None)
            if callable(initialize):
                initialize()
        except Exception as exc:
            errors.append(f"engine: {exc}")
    centroid = getattr(request.app.state, "centroid_cache", None)
    if centroid is not None:
        try:
            centroid.warm(force=bool(force))
        except Exception as exc:
            errors.append(f"centroids: {exc}")
    model = getattr(request.app.state, "model_cache", None)
    if model is not None:
        try:
            model.get_index()
        except Exception as exc:
            errors.append(f"face index: {exc}")
        try:
            model.get_classifier()
        except Exception as exc:
            errors.append(f"classifier: {exc}")
    payload = health_ready(request)
    payload["errors"] = errors
    return payload


@router.get("/generation")
def generation(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    centroid = getattr(request.app.state, "centroid_cache", None)
    return {
        "db_generation": db.get_meta("db_generation"),
        "centroid_generation": db.get_meta("centroid_generation"),
        "centroids": centroid.status() if centroid is not None else None,
    }


@router.get("/overview")
def overview(request: Request, source: str = "all", library_id: int | None = None) -> dict[str, Any]:
    index = _person_index(request)
    try:
        payload = index.overview(source=source, library_id=library_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    tasks = getattr(request.app.state, "tasks", None)
    payload["task"] = tasks.latest() if tasks is not None else None
    backups = list_backups()
    payload["backups"] = {
        "count": backups["count"],
        "total_size": backups["total_size"],
        "directory": backups["directory"],
    }
    centroid = getattr(request.app.state, "centroid_cache", None)
    payload["centroids"] = centroid.status() if centroid is not None else {"ready": False}
    engine = getattr(request.app.state, "face_engine", None)
    payload["engine"] = status_as_dict(engine.status) if engine is not None else {"available": False}
    return payload


@router.get("/persons")
def persons(
    request: Request,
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
    index = _person_index(request)
    try:
        return index.persons(
            source=source,
            library_id=library_id,
            q=q,
            kind=kind,
            review=review,
            sort=sort,
            page=page,
            per_page=per_page,
            include_hidden=include_hidden,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/persons/{cluster_id}")
def person_detail(
    request: Request,
    cluster_id: int,
    source: str = "all",
    library_id: int | None = None,
) -> dict[str, Any]:
    index = _person_index(request)
    try:
        payload = index.person_detail(cluster_id, source=source, library_id=library_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if payload is None:
        raise HTTPException(status_code=404, detail="person not found")
    return payload


@router.get("/persons/{cluster_id}/faces")
def person_faces(
    request: Request,
    cluster_id: str,
    source: str = "all",
    library_id: int | None = None,
    page: int = 1,
    per_page: int = 96,
    quality: str = "all",
    include_siblings: bool = False,
) -> dict[str, Any]:
    index = _person_index(request)
    try:
        normalized = cluster_id if cluster_id == "unclassified" else int(cluster_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid cluster id") from exc
    try:
        return index.faces(
            normalized,
            source=source,
            library_id=library_id,
            page=page,
            per_page=per_page,
            quality=quality,
            include_siblings=include_siblings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/persons/{cluster_id}/similar")
def person_similar(
    request: Request,
    cluster_id: int,
    source: str = "all",
    library_id: int | None = None,
    limit: int = 6,
    min_similarity: float = 0.42,
) -> dict[str, Any]:
    db = request.app.state.db
    cluster = db.get_cluster(cluster_id)
    if cluster is None:
        raise HTTPException(status_code=404, detail="person not found")
    centroid = getattr(request.app.state, "centroid_cache", None)
    if centroid is None:
        return {"ready": False, "retry_after": 1, "clusters": []}
    status = centroid.status()
    if not status.get("ready"):
        centroid.ensure_loaded(schedule=True)
        return {
            "ready": False,
            "retry_after": 1,
            "building": status.get("building"),
            "clusters": [],
        }
    try:
        matches = centroid.similar(
            cluster_id,
            source=source,
            limit=limit,
            min_similarity=min_similarity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ids = [int(item["cluster_id"]) for item in matches]
    meta: dict[int, Any] = {}
    if ids:
        placeholders = ",".join(["?"] * len(ids))
        with db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, name, kind, COALESCE(review_status, 'pending') AS review_status, hidden
                FROM cluster WHERE id IN ({placeholders})
                """,
                ids,
            ).fetchall()
        meta = {int(row["id"]): row for row in rows}
    clusters = []
    for item in matches:
        row = meta.get(int(item["cluster_id"]))
        if row is None:
            continue
        samples = [
            {"id": face_id, "url": f"/api/faces/{face_id}/thumbnail"}
            for face_id in item.get("sample_face_ids", [])
        ]
        clusters.append(
            {
                **item,
                "name": row["name"],
                "kind": row["kind"] or "auto",
                "review_status": row["review_status"],
                "hidden": bool(row["hidden"]),
                "sample_faces": samples,
                "cover_url": samples[0]["url"] if samples else item.get("cover_url"),
            }
        )
    return {
        "ready": True,
        "cluster_id": cluster_id,
        "source": source,
        "library_id": library_id,
        "clusters": clusters,
    }


@router.post("/persons/merge")
def merge_persons(request: Request, payload: MergePeopleRequest) -> dict[str, Any]:
    db = request.app.state.db
    source_ids = sorted({int(item) for item in payload.source_cluster_ids if int(item) != int(payload.target_cluster_id)})
    if not source_ids:
        raise HTTPException(status_code=400, detail="source clusters required")
    if db.get_cluster(int(payload.target_cluster_id)) is None:
        raise HTTPException(status_code=404, detail="target person not found")
    for cluster_id in source_ids:
        if db.get_cluster(cluster_id) is None:
            raise HTTPException(status_code=404, detail=f"source person not found: {cluster_id}")
    sources = _source_counts(db, [*source_ids, int(payload.target_cluster_id)])
    if not payload.allow_cross_source:
        _cross_source_error(sources)
    from app.api.routes import _merge_clusters_checked

    result = _merge_clusters_checked(
        db,
        source_ids,
        int(payload.target_cluster_id),
        operation_payload={"allow_cross_source": bool(payload.allow_cross_source)},
    )
    _invalidate_person_caches(request)
    return {**result, "sources": sources}


@router.post("/persons/{cluster_id}/split")
def split_person(request: Request, cluster_id: int, payload: SplitPersonRequest) -> dict[str, Any]:
    db = request.app.state.db
    if db.get_cluster(cluster_id) is None:
        raise HTTPException(status_code=404, detail="person not found")
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="face_ids required")
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name required")
    if not payload.allow_cross_source:
        _cross_source_error({}, _face_source_counts(db, payload.face_ids))
    before = db.get_face_cluster_state(payload.face_ids)
    backup = backup_before_mutation(db, "split_person", mode="async")
    new_cluster_id = db.ensure_cluster(name, kind="user")
    db.set_face_cluster(payload.face_ids, new_cluster_id, user_labeled=True)
    for touched in {cluster_id, new_cluster_id}:
        db.update_cluster_cover(int(touched))
    operation_id = db.log_operation(
        "move_faces",
        face_ids=payload.face_ids,
        source_cluster=str(cluster_id),
        target_cluster=str(new_cluster_id),
        payload={"before": before, "target_name": name, "backup_path": backup.get("path"), "split": True},
    )
    db.bump_centroid_generation()
    _invalidate_person_caches(request)
    return {
        "ok": True,
        "operation_id": operation_id,
        "source_cluster_id": cluster_id,
        "target_cluster_id": new_cluster_id,
        "name": name,
        "backup": backup,
    }


@router.post("/persons/{cluster_id}/rename")
def rename_person(request: Request, cluster_id: int, payload: RenamePersonRequest) -> dict[str, Any]:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name required")
    db = request.app.state.db
    row = db.get_cluster(cluster_id)
    if row is None:
        raise HTTPException(status_code=404, detail="person not found")
    duplicate = db.get_cluster_by_name(name)
    if duplicate is not None and int(duplicate["id"]) != int(cluster_id):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "name_taken",
                "message": "该名称已被其他人物使用，可以改为合并到该人物",
                "name": name,
                "existing_cluster_id": int(duplicate["id"]),
                "existing_name": duplicate["name"],
            },
        )
    backup = backup_before_mutation(db, "rename_person", mode="none")
    db.rename_cluster(cluster_id, name, kind="user")
    operation_id = db.log_operation(
        "rename_cluster",
        target_cluster=str(cluster_id),
        payload={
            "old_name": row["name"],
            "old_kind": row["kind"],
            "new_name": name,
            "backup_path": backup.get("path"),
        },
    )
    _invalidate_person_caches(request)
    return {
        "ok": True,
        "operation_id": operation_id,
        "id": cluster_id,
        "name": name,
        "backup": backup,
    }


@router.post("/persons/{cluster_id}/review-status")
def review_person(request: Request, cluster_id: int, payload: ReviewStatusRequest) -> dict[str, Any]:
    status = payload.status.strip().lower()
    if status not in {"pending", "confirmed"}:
        raise HTTPException(status_code=400, detail="status must be pending or confirmed")
    db = request.app.state.db
    row = db.get_cluster(cluster_id)
    if row is None:
        raise HTTPException(status_code=404, detail="person not found")
    old = {"review_status": row["review_status"] or "pending", "confirmed_at": row["confirmed_at"]}
    backup = backup_before_mutation(db, "set_review_status", mode="none")
    db.set_cluster_review_status(cluster_id, status)
    updated = db.get_cluster(cluster_id)
    operation_id = db.log_operation(
        "set_review_status",
        target_cluster=str(cluster_id),
        payload={
            "old": old,
            "new": {
                "review_status": updated["review_status"],
                "confirmed_at": updated["confirmed_at"],
            },
            "backup_path": backup.get("path"),
        },
    )
    _invalidate_person_caches(request)
    return {
        "ok": True,
        "operation_id": operation_id,
        "id": cluster_id,
        "review_status": updated["review_status"],
        "confirmed_at": updated["confirmed_at"],
        "backup": backup,
    }


@router.post("/persons/{cluster_id}/hidden")
def hide_person(request: Request, cluster_id: int, payload: HiddenRequest) -> dict[str, Any]:
    db = request.app.state.db
    if db.get_cluster(cluster_id) is None:
        raise HTTPException(status_code=404, detail="person not found")
    db.set_cluster_hidden(cluster_id, bool(payload.hidden))
    db.bump_generation()
    _invalidate_person_caches(request)
    return {"ok": True, "id": cluster_id, "hidden": bool(payload.hidden)}


@router.post("/persons/faces/move")
def move_faces(request: Request, payload: MoveFacesRequest) -> dict[str, Any]:
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="face_ids required")
    db = request.app.state.db
    if not payload.allow_cross_source and (payload.target_cluster_id is not None or payload.create_new):
        target_sources: dict[int, dict[str, int]] = {}
        if payload.target_cluster_id is not None:
            target_sources = _source_counts(db, [int(payload.target_cluster_id)])
        _cross_source_error(target_sources, _face_source_counts(db, payload.face_ids))
    before = db.get_face_cluster_state(payload.face_ids)
    target_cluster_id = payload.target_cluster_id
    target_name: str | None = None
    backup = backup_before_mutation(db, "move_faces", mode="async")
    if payload.create_new:
        name = (payload.new_name or "").strip() or db.next_person_name()
        target_cluster_id = db.ensure_cluster(name, kind="user")
        target_name = name
    elif target_cluster_id is not None:
        row = db.get_cluster(int(target_cluster_id))
        if row is None:
            raise HTTPException(status_code=404, detail="target person not found")
        target_name = row["name"]
    else:
        target_name = "未分类"
    db.set_face_cluster(payload.face_ids, target_cluster_id, user_labeled=True)
    touched = {item["cluster_id"] for item in before.values() if item.get("cluster_id") is not None}
    if target_cluster_id is not None:
        touched.add(int(target_cluster_id))
    for cluster_id in touched:
        db.update_cluster_cover(int(cluster_id))
    operation_id = db.log_operation(
        "move_faces",
        face_ids=payload.face_ids,
        target_cluster=str(target_cluster_id) if target_cluster_id is not None else None,
        payload={"target_name": target_name, "before": before, "backup_path": backup.get("path")},
    )
    db.bump_centroid_generation()
    _invalidate_person_caches(request)
    return {
        "ok": True,
        "operation_id": operation_id,
        "target_cluster_id": target_cluster_id,
        "target_name": target_name,
        "backup": backup,
    }


@router.post("/persons/faces/review")
def review_faces(request: Request, payload: ReviewFacesRequest) -> dict[str, Any]:
    """Review only the selected detections, never the entire person's cluster."""
    status = payload.status.strip().lower()
    if status not in {"confirmed", "pending", "not_person"}:
        raise HTTPException(status_code=400, detail="status must be confirmed, pending or not_person")
    ids = sorted(set(payload.face_ids))
    if not ids or len(ids) > 200 or any(face_id <= 0 for face_id in ids):
        raise HTTPException(status_code=400, detail="1 to 200 positive face_ids required")
    db = request.app.state.db
    # Keep validation, mutation and undo history together against other writers.
    with db._lock:
        person = db.get_cluster(payload.person_id)
        if person is None:
            raise HTTPException(status_code=404, detail="person not found")
        before = db.get_face_cluster_state(ids)
        if len(before) != len(ids):
            raise HTTPException(status_code=404, detail="face not found")
        if any(item["cluster_id"] != payload.person_id for item in before.values()):
            raise HTTPException(status_code=409, detail="face membership changed; reload this album")
        backup = backup_before_mutation(db, "review_faces", mode="none")
        target = None if status == "not_person" else payload.person_id
        # Pending explicitly clears the manual label. A cluster-level confirmation
        # is separate and is intentionally not used to claim a single-face review.
        db.set_face_cluster(ids, target, user_labeled=status != "pending")
        if status == "not_person":
            db.update_cluster_cover(payload.person_id)
            db.bump_centroid_generation()
        else:
            db.bump_generation()
        operation_id = db.log_operation(
            "move_faces", face_ids=ids,
            target_cluster=str(target) if target is not None else None,
            payload={"before": before, "target_name": person["name"] if target else "未分类",
                     "review_status": status, "backup_path": backup.get("path")},
        )
    _invalidate_person_caches(request)
    return {"ok": True, "face_ids": ids, "person_id": payload.person_id,
            "status": status, "is_user_labeled": status != "pending",
            "target_cluster_id": target, "operation_id": operation_id}


@router.get("/faces/{face_id}")
def face_detail(request: Request, face_id: int) -> dict[str, Any]:
    db = request.app.state.db
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT face.*, media.path, media.type AS media_type, media.source AS media_source,
                   media.external_id, media.width, media.height, media.duration,
                   cluster.name AS cluster_name
            FROM face
            JOIN media ON media.id = face.media_id
            LEFT JOIN cluster ON cluster.id = face.cluster_id
            WHERE face.id = ?
            """,
            (face_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="face not found")
        siblings = conn.execute(
            """
            SELECT face.id, face.bbox, face.cluster_id, cluster.name AS cluster_name
            FROM face LEFT JOIN cluster ON cluster.id = face.cluster_id
            WHERE face.media_id = ?
            ORDER BY face.quality_score DESC, face.id ASC
            """,
            (int(row["media_id"]),),
        ).fetchall()
    return {
        "id": int(row["id"]),
        "face_id": int(row["id"]),
        "media_id": int(row["media_id"]),
        "path": row["path"],
        "filename": Path(str(row["path"])).name,
        "media_type": row["media_type"],
        "media_source": row["media_source"] or "local",
        "external_id": row["external_id"],
        "thumbnail_url": f"/api/media/{int(row['media_id'])}/thumbnail",
        "face_url": f"/api/faces/{int(row['id'])}/thumbnail",
        "bbox": json.loads(row["bbox"]),
        "cluster_id": row["cluster_id"],
        "cluster_name": row["cluster_name"] or "未分类",
        "quality_score": row["quality_score"],
        "frame_ts": row["frame_ts"],
        "width": row["width"],
        "height": row["height"],
        "duration": row["duration"],
        "is_user_labeled": bool(row["is_user_labeled"]),
        "media_faces": [
            {
                "id": int(item["id"]),
                "bbox": json.loads(item["bbox"]),
                "cluster_id": item["cluster_id"],
                "cluster_name": item["cluster_name"] or "未分类",
            }
            for item in siblings
        ],
    }
