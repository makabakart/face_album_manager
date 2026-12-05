from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/weibo", tags=["weibo"])


def _service(request: Request):
    service = getattr(request.app.state, "weibo_ingest", None)
    if service is None:
        raise HTTPException(status_code=503, detail="微博识别服务未初始化")
    return service


@router.get("/status")
def weibo_status(request: Request) -> dict[str, Any]:
    return {"ok": True, **_service(request).status()}


@router.post("/ingest")
def weibo_ingest(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    service = _service(request)
    if service.active_task_id():
        raise HTTPException(status_code=409, detail="已有微博识别任务在运行")
    try:
        items = service.parse_items(payload.get("items"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not items:
        raise HTTPException(status_code=400, detail="items 不能为空")
    generate_thumbnail = bool(payload.get("generate_thumbnail", False))
    tasks = request.app.state.tasks
    task = tasks.submit(
        "weibo-ingest",
        "weibo",
        lambda status: service.run(items, status, generate_thumbnail),
        metadata={"items": len(items)},
    )
    return {"ok": True, "task": task.snapshot()}


@router.get("/task/{task_id}")
def weibo_task(request: Request, task_id: str) -> dict[str, Any]:
    snapshot = request.app.state.tasks.get(task_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"ok": True, "task": snapshot}


@router.post("/manual-face")
def weibo_manual_face(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    service = _service(request)
    external_id = str(payload.get("external_id") or "").strip()
    bbox = payload.get("bbox")
    cluster_id = payload.get("cluster_id")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise HTTPException(status_code=400, detail="bbox 必须是 [x1,y1,x2,y2]")
    try:
        cluster_id = int(cluster_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="cluster_id 无效") from exc
    media_id = payload.get("media_id")
    if media_id is not None:
        try:
            media_id = int(media_id)
        except (TypeError, ValueError):
            media_id = None
    try:
        result = service.manual_face(external_id, bbox, cluster_id, media_id=media_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **result}


@router.post("/task/{task_id}/pause")
def weibo_task_pause(request: Request, task_id: str) -> dict[str, Any]:
    snapshot = request.app.state.tasks.pause(task_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"ok": True, "task": snapshot}


@router.post("/task/{task_id}/resume")
def weibo_task_resume(request: Request, task_id: str) -> dict[str, Any]:
    snapshot = request.app.state.tasks.resume(task_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"ok": True, "task": snapshot}


@router.post("/task/{task_id}/cancel")
def weibo_task_cancel(request: Request, task_id: str) -> dict[str, Any]:
    snapshot = request.app.state.tasks.cancel(task_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"ok": True, "task": snapshot}


@router.post("/stats")
def weibo_stats(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    external_ids = payload.get("external_ids")
    if not isinstance(external_ids, list):
        raise HTTPException(status_code=400, detail="external_ids 必须是数组")
    return {"ok": True, **_service(request).media_stats([str(value) for value in external_ids])}


@router.get("/marks")
def weibo_marks(request: Request) -> dict[str, Any]:
    rows = request.app.state.db.list_media_reviews("weibo")
    return {
        "ok": True,
        "items": [
            {
                "external_id": row["external_id"],
                "media_id": int(row["media_id"]),
                "status": row["status"],
                "note": row["note"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ],
    }


@router.post("/marks")
def weibo_marks_save(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    entries = payload.get("items")
    if not isinstance(entries, list):
        raise HTTPException(status_code=400, detail="items 必须是数组")
    result = _service(request).set_reviews(entries)
    if result["updated"] == 0 and result["errors"]:
        raise HTTPException(status_code=400, detail="；".join(result["errors"][:5]))
    return {"ok": True, **result}


@router.get("/faces")
def weibo_faces(request: Request, external_id: str) -> dict[str, Any]:
    return {"ok": True, **_service(request).faces_for_external_id(external_id)}


@router.get("/persons")
def weibo_persons(request: Request, limit: int = 500) -> dict[str, Any]:
    return {"ok": True, **_service(request).persons(limit)}


@router.get("/person/{cluster_id}/faces")
def weibo_person_faces(
    request: Request,
    cluster_id: int,
    page: int = 1,
    per_page: int = 48,
) -> dict[str, Any]:
    db = request.app.state.db
    if db.get_cluster(cluster_id) is None:
        raise HTTPException(status_code=404, detail="cluster not found")
    page = max(1, int(page))
    per_page = max(1, min(200, int(per_page)))
    offset = (page - 1) * per_page
    with db.connect() as conn:
        total = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE media.source = 'weibo' AND face.cluster_id = ?
            """,
            (cluster_id,),
        ).fetchone()["n"]
        rows = conn.execute(
            """
            SELECT face.id AS id,
                   face.bbox AS bbox,
                   face.quality_score AS quality_score,
                   face.cluster_id AS cluster_id,
                   COALESCE(cluster.name, '未分类') AS cluster_name,
                   face.media_id AS media_id,
                   media.external_id AS external_id
            FROM face
            JOIN media ON media.id = face.media_id
            LEFT JOIN cluster ON cluster.id = face.cluster_id
            WHERE media.source = 'weibo' AND face.cluster_id = ?
            ORDER BY face.quality_score DESC, face.id
            LIMIT ? OFFSET ?
            """,
            (cluster_id, per_page, offset),
        ).fetchall()
    import json

    faces = []
    for row in rows:
        try:
            bbox = json.loads(row["bbox"])
        except Exception:
            bbox = None
        faces.append(
            {
                "id": int(row["id"]),
                "face_url": f"/api/faces/{int(row['id'])}/thumbnail",
                "bbox": bbox,
                "quality_score": float(row["quality_score"] or 0),
                "cluster_id": row["cluster_id"],
                "cluster_name": row["cluster_name"],
                "media_id": int(row["media_id"]),
                "external_id": row["external_id"],
            }
        )
    return {
        "ok": True,
        "faces": faces,
        "total": int(total or 0),
        "page": page,
        "per_page": per_page,
    }


@router.get("/media-ids")
def weibo_media_ids(
    request: Request,
    status: str = "",
    cluster_id: int | None = None,
) -> dict[str, Any]:
    try:
        external_ids = _service(request).media_ids(status, cluster_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "external_ids": external_ids}


@router.post("/recluster")
def weibo_recluster(request: Request) -> dict[str, Any]:
    service = _service(request)
    if service.active_task_id():
        raise HTTPException(status_code=409, detail="已有微博识别任务在运行")
    cluster_service = request.app.state.cluster_service
    tasks = request.app.state.tasks

    def run(status: Any) -> None:
        status.total = 1
        status.message = "重新聚类全库人脸"
        result = cluster_service.recluster()
        status.completed = 1
        status.metadata["result"] = {
            "total_faces": result.total_faces,
            "clustered_faces": result.clustered_faces,
            "clusters": result.clusters,
            "backend": result.backend,
        }
        status.message = f"重新聚类完成：{result.clustered_faces}/{result.total_faces}"

    task = tasks.submit("weibo-recluster", "weibo", run, metadata={"scope": "all"})
    return {"ok": True, "task": task.snapshot()}
