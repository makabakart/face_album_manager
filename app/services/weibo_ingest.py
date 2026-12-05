from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.models.database import Database
from app.services.clustering import ClusterService, IncrementalResult
from app.services.scanner import ScanService
from app.tasks.task_manager import TaskStatus

REVIEW_STATUSES = {"unreviewed", "has_face", "no_face"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
MAX_ITEMS_PER_BATCH = 500


@dataclass(slots=True)
class IngestItem:
    external_id: str
    path: str
    kind: str = "image"


@dataclass(slots=True)
class IngestOutcome:
    items: int = 0
    scanned: int = 0
    skipped: int = 0
    errors: int = 0
    faces: int = 0
    clustered_faces: int = 0
    matched_faces: int = 0
    new_clusters: int = 0
    unclassified_faces: int = 0
    backend: str = "none"
    error_samples: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "scanned": self.scanned,
            "skipped": self.skipped,
            "errors": self.errors,
            "faces": self.faces,
            "clustered_faces": self.clustered_faces,
            "matched_faces": self.matched_faces,
            "new_clusters": self.new_clusters,
            "unclassified_faces": self.unclassified_faces,
            "backend": self.backend,
            "error_samples": self.error_samples[:10],
        }


class WeiboIngestService:
    """Batch ingest of Weibo stills into the existing face library.

    Only still images are accepted.  Live photos are represented by their
    still JPEG; the ``.mov`` companion is never decoded for face detection.
    """

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        scanner: ScanService,
        cluster_service: ClusterService,
    ) -> None:
        self.db = db
        self.config = config
        self.scanner = scanner
        self.cluster_service = cluster_service
        self._lock = threading.RLock()
        self._active_task_id: str | None = None

    def active_task_id(self) -> str | None:
        with self._lock:
            return self._active_task_id

    def parse_items(self, raw: Any) -> list[IngestItem]:
        if not isinstance(raw, list):
            raise ValueError("items 必须是数组")
        if len(raw) > MAX_ITEMS_PER_BATCH:
            raise ValueError(f"单批最多 {MAX_ITEMS_PER_BATCH} 项")
        items: list[IngestItem] = []
        seen: set[str] = set()
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValueError("items 中的每一项必须是对象")
            external_id = str(entry.get("external_id") or "").strip()
            path_text = str(entry.get("path") or "").strip()
            kind = str(entry.get("kind") or "image").strip().lower()
            if not external_id or not path_text:
                raise ValueError("external_id 和 path 不能为空")
            if kind not in {"image", "live"}:
                raise ValueError("kind 只能是 image 或 live")
            if external_id in seen:
                continue
            path = Path(path_text)
            if path_text.startswith("\\\\") or path_text.startswith("//"):
                raise ValueError("不接受 UNC 路径")
            if not path.is_absolute():
                raise ValueError(f"path 必须是绝对路径: {path_text}")
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"只接受静帧图片，不接受 {path.suffix or '无扩展名'} 文件")
            seen.add(external_id)
            items.append(IngestItem(external_id=external_id, path=str(path), kind=kind))
        return items

    def run(self, items: list[IngestItem], task: TaskStatus, generate_thumbnail: bool = False) -> IngestOutcome:
        with self._lock:
            if self._active_task_id is not None:
                raise RuntimeError("已有微博识别任务在运行")
            self._active_task_id = task.id
        outcome = IngestOutcome(items=len(items))
        task.total = len(items)
        task.metadata["outcome"] = outcome.as_dict()
        unclustered_face_ids: list[int] = []
        try:
            for item in items:
                task.checkpoint()
                task.current = item.external_id
                try:
                    changed = self.scanner.scan_media(
                        Path(item.path),
                        task,
                        source="weibo",
                        external_id=item.external_id,
                        generate_thumbnail=generate_thumbnail,
                    )
                    if changed:
                        outcome.scanned += 1
                    else:
                        outcome.skipped += 1
                    media = self.db.get_media_by_external_id(item.external_id, "weibo")
                    if media is not None:
                        for face_id in self.db.list_face_ids_for_media(int(media["id"])):
                            unclustered_face_ids.append(face_id)
                except Exception as exc:  # noqa: BLE001 - keep the batch going
                    outcome.errors += 1
                    if len(outcome.error_samples) < 10:
                        outcome.error_samples.append(f"{item.external_id}: {exc}")
                finally:
                    task.completed += 1
                    task.metadata["outcome"] = outcome.as_dict()
                    task.message = f"识别人脸 {task.completed}/{task.total}"

            unclustered_face_ids = self._unique_unclustered(unclustered_face_ids)
            outcome.faces = len(unclustered_face_ids)
            task.metadata["outcome"] = outcome.as_dict()
            if unclustered_face_ids:
                task.message = f"聚类 {len(unclustered_face_ids)} 张人脸"
                result: IncrementalResult = self.cluster_service.incremental_cluster(unclustered_face_ids)
                outcome.clustered_faces = result.clustered_faces
                outcome.matched_faces = result.matched_faces
                outcome.new_clusters = result.new_clusters
                outcome.unclassified_faces = result.unclassified_faces
                outcome.backend = result.backend
            task.metadata["outcome"] = outcome.as_dict()
            self.db.bump_generation()
            task.message = (
                f"完成：{outcome.scanned} 新扫描，{outcome.faces} 张新脸，"
                f"{outcome.matched_faces} 张匹配到已有簇，新建 {outcome.new_clusters} 个簇"
            )
            return outcome
        finally:
            with self._lock:
                self._active_task_id = None

    def _unique_unclustered(self, face_ids: list[int]) -> list[int]:
        if not face_ids:
            return []
        rows = self.db.list_faces_by_ids(list(dict.fromkeys(face_ids)))
        return [int(row["id"]) for row in rows if row["cluster_id"] is None]

    def status(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            media_total = conn.execute(
                "SELECT COUNT(*) AS n FROM media WHERE source = 'weibo'"
            ).fetchone()["n"]
            media_with_faces = conn.execute(
                """
                SELECT COUNT(*) AS n FROM media
                WHERE source = 'weibo'
                  AND EXISTS (SELECT 1 FROM face WHERE face.media_id = media.id)
                """
            ).fetchone()["n"]
            face_total = conn.execute(
                """
                SELECT COUNT(*) AS n FROM face
                JOIN media ON media.id = face.media_id
                WHERE media.source = 'weibo'
                """
            ).fetchone()["n"]
            cluster_total = conn.execute(
                """
                SELECT COUNT(DISTINCT face.cluster_id) AS n FROM face
                JOIN media ON media.id = face.media_id
                WHERE media.source = 'weibo' AND face.cluster_id IS NOT NULL
                """
            ).fetchone()["n"]
            named_total = conn.execute(
                """
                SELECT COUNT(DISTINCT cluster.id) AS n FROM cluster
                JOIN face ON face.cluster_id = cluster.id
                JOIN media ON media.id = face.media_id
                WHERE media.source = 'weibo' AND cluster.kind = 'user'
                """
            ).fetchone()["n"]
            reviews = {
                str(row["status"]): int(row["n"])
                for row in conn.execute(
                    """
                    SELECT media_review.status AS status, COUNT(*) AS n
                    FROM media_review
                    JOIN media ON media.id = media_review.media_id
                    WHERE media.source = 'weibo'
                    GROUP BY media_review.status
                    """
                )
            }
        return {
            "media_total": int(media_total or 0),
            "media_with_faces": int(media_with_faces or 0),
            "face_total": int(face_total or 0),
            "cluster_total": int(cluster_total or 0),
            "named_clusters": int(named_total or 0),
            "reviews": reviews,
            "active_task_id": self.active_task_id(),
        }

    def manual_face(self, external_id: str, bbox: list[Any], cluster_id: int, media_id: int | None = None) -> dict[str, Any]:
        external_id = str(external_id or "").strip()
        media = None
        if media_id is not None:
            try:
                media = self.db.get_media(int(media_id))
            except (TypeError, ValueError):
                media = None
        elif external_id:
            media = self.db.get_media_by_external_id(external_id, "weibo")
        if media is None:
            raise ValueError("找不到对应的素材")
        if str(media["type"] or "") != "image":
            raise ValueError("视频请先用「播放/返回图片」切到静帧，或直接对图片补框")
        if self.db.get_cluster(int(cluster_id)) is None:
            raise ValueError("目标人物不存在")
        path = Path(str(media["path"]))
        if not path.is_file():
            raise ValueError("原图文件不存在")
        return self.scanner.add_manual_face(int(media["id"]), path, bbox, int(cluster_id))

    def media_stats(self, external_ids: list[str]) -> dict[str, Any]:
        ids = [str(value) for value in external_ids if value][:1000]
        if not ids:
            return {"items": {}}
        placeholders = ",".join(["?"] * len(ids))
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT media.id AS media_id,
                       media.external_id AS external_id,
                       COALESCE(media_review.status, 'unreviewed') AS review_status,
                       COUNT(face.id) AS face_count
                FROM media
                LEFT JOIN media_review ON media_review.media_id = media.id
                LEFT JOIN face ON face.media_id = media.id
                WHERE media.source = 'weibo' AND media.external_id IN ({placeholders})
                GROUP BY media.id
                """,
                ids,
            ).fetchall()
            media_ids = [int(row["media_id"]) for row in rows]
            people: dict[int, list[dict[str, Any]]] = {}
            if media_ids:
                media_placeholders = ",".join(["?"] * len(media_ids))
                for person in conn.execute(
                    f"""
                    SELECT face.media_id AS media_id,
                           cluster.id AS cluster_id,
                           cluster.name AS name,
                           cluster.kind AS kind,
                           COUNT(face.id) AS face_count
                    FROM face
                    LEFT JOIN cluster ON cluster.id = face.cluster_id
                    WHERE face.media_id IN ({media_placeholders})
                      AND face.cluster_id IS NOT NULL
                    GROUP BY face.media_id, cluster.id
                    ORDER BY face_count DESC
                    """,
                    media_ids,
                ):
                    people.setdefault(int(person["media_id"]), []).append(
                        {
                            "cluster_id": int(person["cluster_id"]),
                            "name": person["name"],
                            "kind": person["kind"],
                            "face_count": int(person["face_count"]),
                        }
                    )
        items = {}
        for row in rows:
            media_id = int(row["media_id"])
            items[str(row["external_id"])] = {
                "media_id": media_id,
                "face_count": int(row["face_count"] or 0),
                "review_status": row["review_status"],
                "persons": people.get(media_id, []),
            }
        return {"items": items}

    def faces_for_external_id(self, external_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT face.id AS face_id,
                       face.bbox AS bbox,
                       face.quality_score AS quality_score,
                       face.cluster_id AS cluster_id,
                       COALESCE(cluster.name, '未分类') AS cluster_name,
                       cluster.kind AS cluster_kind,
                       face.is_user_labeled AS is_user_labeled,
                       media.id AS media_id,
                       media.external_id AS external_id
                FROM face
                JOIN media ON media.id = face.media_id
                LEFT JOIN cluster ON cluster.id = face.cluster_id
                WHERE media.source = 'weibo' AND media.external_id = ?
                ORDER BY face.quality_score DESC, face.id
                """,
                (external_id,),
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
                    "face_id": int(row["face_id"]),
                    "bbox": bbox,
                    "quality_score": float(row["quality_score"] or 0),
                    "cluster_id": row["cluster_id"],
                    "cluster_name": row["cluster_name"],
                    "cluster_kind": row["cluster_kind"],
                    "is_user_labeled": bool(row["is_user_labeled"]),
                    "thumb_url": f"/api/faces/{int(row['face_id'])}/thumbnail",
                }
            )
        return {"external_id": external_id, "faces": faces}

    def persons(self, limit: int = 500) -> dict[str, Any]:
        limit = max(1, min(2000, int(limit)))
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT cluster.id AS cluster_id,
                       cluster.name AS name,
                       cluster.kind AS kind,
                       COUNT(face.id) AS face_count,
                       COUNT(DISTINCT media.id) AS media_count,
                       MIN(media.mtime_ns) AS first_mtime_ns,
                       MAX(media.mtime_ns) AS last_mtime_ns,
                       (
                           SELECT face2.id FROM face AS face2
                           JOIN media AS media2 ON media2.id = face2.media_id
                           WHERE face2.cluster_id = cluster.id AND media2.source = 'weibo'
                           ORDER BY face2.quality_score DESC, face2.id
                           LIMIT 1
                       ) AS cover_face_id
                FROM cluster
                JOIN face ON face.cluster_id = cluster.id
                JOIN media ON media.id = face.media_id
                WHERE media.source = 'weibo'
                GROUP BY cluster.id
                ORDER BY media_count DESC, face_count DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        persons = []
        for row in rows:
            cover = row["cover_face_id"]
            persons.append(
                {
                    "cluster_id": int(row["cluster_id"]),
                    "name": row["name"],
                    "kind": row["kind"],
                    "face_count": int(row["face_count"] or 0),
                    "media_count": int(row["media_count"] or 0),
                    "first_mtime_ns": row["first_mtime_ns"],
                    "last_mtime_ns": row["last_mtime_ns"],
                    "cover_url": f"/api/faces/{int(cover)}/thumbnail" if cover else None,
                }
            )
        return {"persons": persons}

    def media_ids(self, status: str = "", cluster_id: int | None = None) -> list[str]:
        where = ["media.source = 'weibo'", "media.external_id IS NOT NULL"]
        params: list[Any] = []
        if cluster_id is not None:
            where.append(
                "EXISTS (SELECT 1 FROM face WHERE face.media_id = media.id AND face.cluster_id = ?)"
            )
            params.append(int(cluster_id))
        if status:
            if status == "unreviewed":
                where.append("COALESCE(media_review.status, 'unreviewed') = 'unreviewed'")
            elif status in {"has_face", "no_face"}:
                where.append("media_review.status = ?")
                params.append(status)
            elif status == "with_face":
                where.append("EXISTS (SELECT 1 FROM face WHERE face.media_id = media.id)")
            else:
                raise ValueError("status 只能是 unreviewed / has_face / no_face / with_face")
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT media.external_id
                FROM media
                LEFT JOIN media_review ON media_review.media_id = media.id
                WHERE {" AND ".join(where)}
                """,
                params,
            ).fetchall()
        return [str(row["external_id"]) for row in rows]

    def set_reviews(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        updated = 0
        errors: list[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                errors.append("每一项必须是对象")
                continue
            external_id = str(entry.get("external_id") or "").strip()
            status = str(entry.get("status") or "").strip()
            note = entry.get("note")
            if status not in REVIEW_STATUSES:
                errors.append(f"{external_id}: status 只能是 {sorted(REVIEW_STATUSES)}")
                continue
            media = self.db.get_media_by_external_id(external_id, "weibo")
            if media is None:
                errors.append(f"{external_id}: 未找到已摄取媒体")
                continue
            self.db.set_media_review(int(media["id"]), status, str(note) if note is not None else None)
            updated += 1
        return {"updated": updated, "errors": errors}
