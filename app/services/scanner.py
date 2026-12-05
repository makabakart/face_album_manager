from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from app.core.config import AppConfig
from app.models.database import Database
from app.services.clustering import ClusterService
from app.services.embedding_cache import EmbeddingCache, normalize_embedding
from app.services.face_engine import BaseFaceEngine
from app.services.hash_utils import sha256_file
from app.services.media_probe import SUPPORTED_EXTENSIONS, media_type_for, probe_media
from app.services.thumbnail import ThumbnailService
from app.tasks.task_manager import TaskStatus

INHERIT_MIN_IOU = 0.5
INHERIT_MIN_IOU_WITHOUT_EMBEDDING = 0.7
INHERIT_MIN_COSINE = 0.6


def bbox_iou(first: list[float], second: list[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in first)
    bx1, by1, bx2, by2 = (float(v) for v in second)
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def pick_inherited_face(
    previous: list[dict],
    bbox,
    embedding,
    used: set[int],
) -> dict | None:
    """Match a re-detected face to its previous row so cluster/label survive a re-scan.

    Requires both a positional match (IoU) and, when the old embedding is readable,
    an embedding match, so a replaced photo does not inherit somebody else's label.
    """
    if not previous:
        return None
    box = [float(v) for v in bbox]
    best_index: int | None = None
    best_iou = 0.0
    for index, old in enumerate(previous):
        if index in used:
            continue
        old_box = old.get("bbox")
        if not old_box or len(old_box) != 4:
            continue
        value = bbox_iou(old_box, box)
        if value > best_iou:
            best_iou, best_index = value, index
    if best_index is None or best_iou < INHERIT_MIN_IOU:
        return None
    old = previous[best_index]
    old_embedding = old.get("embedding")
    if old_embedding is not None:
        cosine = float(
            np.dot(
                normalize_embedding(np.asarray(old_embedding, dtype=np.float32)),
                normalize_embedding(np.asarray(embedding, dtype=np.float32)),
            )
        )
        if cosine < INHERIT_MIN_COSINE:
            return None
    elif best_iou < INHERIT_MIN_IOU_WITHOUT_EMBEDDING:
        return None
    used.add(best_index)
    if old.get("cluster_id") is None and not int(old.get("is_user_labeled") or 0):
        return None
    return {
        "cluster_id": old.get("cluster_id"),
        "is_user_labeled": int(old.get("is_user_labeled") or 0),
    }


class ScanService:
    def __init__(
        self,
        db: Database,
        config: AppConfig,
        thumbnails: ThumbnailService,
        embeddings: EmbeddingCache,
        face_engine: BaseFaceEngine,
        cluster_service: ClusterService,
    ) -> None:
        self.db = db
        self.config = config
        self.thumbnails = thumbnails
        self.embeddings = embeddings
        self.face_engine = face_engine
        self.cluster_service = cluster_service

    def scan_directory(
        self,
        root_text: str,
        task: TaskStatus,
        only_new: bool = False,
        recluster: bool | str = True,
        *,
        source: str = "local",
        library_id: int | None = None,
    ) -> None:
        self.scan_directories(
            [root_text],
            task,
            only_new=only_new,
            recluster=recluster,
            source=source,
            library_id=library_id,
        )

    def scan_directories(
        self,
        roots_text: list[str],
        task: TaskStatus,
        only_new: bool = False,
        recluster: bool | str = True,
        *,
        source: str = "local",
        library_id: int | None = None,
    ) -> None:
        roots = [Path(root_text).expanduser() for root_text in roots_text if root_text.strip()]
        for root in roots:
            if not root.exists() or not root.is_dir():
                self.db.log_task_error(task.id, task.kind, task.root, str(root), "directory does not exist")
                raise ValueError(f"directory does not exist: {root}")

        files: list[Path] = []
        for root in roots:
            files.extend(self.iter_media_files(root))
        task.total = len(files)
        task.message = "scanning new files" if only_new else "scanning"
        changed_media = 0
        changed_face_ids: list[int] = []
        libraries = self.db.list_libraries()
        for path in files:
            task.checkpoint()
            task.current = str(path)
            try:
                root_library_id = library_id or self._library_id_for_path(path, libraries)
                changed = self.scan_media(
                    path,
                    task,
                    only_new=only_new,
                    source=source,
                    library_id=root_library_id,
                )
                if not changed:
                    task.skipped += 1
                else:
                    changed_media += 1
                    row = self.db.get_media_by_path(str(path))
                    if row is not None:
                        # Only unassigned faces go to incremental clustering; inherited
                        # cluster/label assignments must not be reshuffled by a re-scan.
                        for face_row in self.db.list_faces_by_ids(
                            self.db.list_face_ids_for_media(int(row["id"]))
                        ):
                            if face_row["cluster_id"] is None and not int(face_row["is_user_labeled"] or 0):
                                changed_face_ids.append(int(face_row["id"]))
            except Exception as exc:
                task.errors += 1
                task.message = f"{path.name}: {exc}"
                self.db.log_task_error(task.id, task.kind, task.root, str(path), str(exc))
            finally:
                task.completed += 1
        task.checkpoint()

        mode = self._recluster_mode(recluster)
        task.metadata["recluster"] = mode
        task.metadata["changed_media"] = changed_media
        if mode == "never":
            task.message = "scan finished (recluster skipped)"
        elif mode == "auto" and not changed_face_ids:
            task.metadata["recluster"] = "skipped_no_changes"
            task.message = "scan finished (no face changes; recluster skipped)"
        elif mode == "auto":
            result = self.cluster_service.incremental_cluster(changed_face_ids)
            task.metadata["recluster"] = "incremental"
            task.message = (
                f"incremental clustered {result.clustered_faces}/{result.faces} new faces "
                f"({result.new_clusters} new people)"
            )
            self.db.bump_generation()
            self.db.bump_centroid_generation()
        else:
            result = self.cluster_service.recluster()
            task.metadata["recluster"] = "full"
            task.message = f"clustered {result.clustered_faces}/{result.total_faces} faces with {result.backend}"
            self.db.bump_generation()
            self.db.bump_centroid_generation()
        self.cluster_service.invalidate_centroid_index()

    @staticmethod
    def _recluster_mode(value: bool | str) -> str:
        if isinstance(value, bool):
            return "always" if value else "never"
        text = str(value or "auto").strip().lower()
        if text in {"always", "full", "true", "1", "yes"}:
            return "always"
        if text in {"never", "none", "false", "0", "no"}:
            return "never"
        return "auto"

    def _library_id_for_path(self, path: Path, libraries: list[object] | None = None) -> int | None:
        try:
            target = os.path.normcase(os.path.abspath(str(path)))
        except (OSError, ValueError):
            return None
        best: tuple[int, int] | None = None
        for row in libraries if libraries is not None else self.db.list_libraries():
            root = os.path.normcase(os.path.abspath(str(row["path"])))
            if not root:
                continue
            boundary = root.rstrip("\\/") + os.sep
            if target == root or target.startswith(boundary):
                score = len(root)
                if best is None or score > best[0]:
                    best = (score, int(row["id"]))
        return None if best is None else best[1]

    def iter_media_files(self, root: Path) -> Iterable[Path]:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield path

    def scan_media(
        self,
        path: Path,
        task: TaskStatus | None = None,
        only_new: bool = False,
        *,
        source: str | None = None,
        external_id: str | None = None,
        library_id: int | None = None,
        generate_thumbnail: bool = True,
    ) -> bool:
        stat = path.stat()
        media_type = media_type_for(path)
        if media_type is None:
            return False

        existing = self.db.get_media_by_path(str(path))
        if existing and only_new:
            if source or external_id:
                self.db.update_media_source(int(existing["id"]), source, external_id)
            if library_id is not None:
                self.db.update_media_library(int(existing["id"]), library_id)
            self.db.mark_media_seen(int(existing["id"]))
            return False
        if existing and int(existing["size"]) == stat.st_size and int(existing["mtime_ns"]) == stat.st_mtime_ns:
            existing_signature = str(existing["face_scan_signature"] or "")
            if existing_signature.endswith(f":{self.face_engine.status.name}"):
                if source or external_id:
                    self.db.update_media_source(int(existing["id"]), source, external_id)
                if library_id is not None:
                    self.db.update_media_library(int(existing["id"]), library_id)
                self.db.mark_media_seen(int(existing["id"]))
                return False

        digest = sha256_file(path)
        width, height, duration = self._probe_safe(path, media_type)
        existing_thumb = str(existing["thumbnail_path"]) if existing and existing["thumbnail_path"] else None
        if generate_thumbnail:
            thumb = self.thumbnails.ensure_thumbnail(path, media_type, stat.st_mtime_ns)
        else:
            thumb = existing_thumb
        signature = f"{digest}:{stat.st_size}:{stat.st_mtime_ns}:{self.face_engine.status.name}"
        media_id = self.db.upsert_media(
            {
                "path": str(path),
                "sha256": digest,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "type": media_type,
                "width": width,
                "height": height,
                "duration": duration,
                "thumbnail_path": thumb,
                "face_scan_signature": signature,
                "scan_status": "scanned",
                "source": source,
                "external_id": external_id,
                "library_id": library_id,
                "last_seen_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        previous_faces = self._previous_face_records(media_id)
        self.db.delete_faces_for_media(media_id)
        if media_type == "image":
            self._scan_image_faces(media_id, path, previous_faces)
        else:
            self._scan_video_faces(media_id, path, task, previous_faces)
        return True

    def _previous_face_records(self, media_id: int) -> list[dict]:
        """Snapshot old faces so a re-scan can keep their cluster/label when it re-detects them."""
        face_ids = self.db.list_face_ids_for_media(media_id)
        if not face_ids:
            return []
        records: list[dict] = []
        for row in self.db.list_faces_by_ids(face_ids):
            try:
                bbox = json.loads(row["bbox"])
            except (TypeError, ValueError):
                bbox = None
            embedding = None
            path_text = row["embedding_path"]
            if path_text:
                try:
                    embedding = self.embeddings.load(path_text)
                except Exception:
                    embedding = None
            records.append(
                {
                    "bbox": bbox,
                    "cluster_id": row["cluster_id"],
                    "is_user_labeled": int(row["is_user_labeled"] or 0),
                    "embedding": embedding,
                }
            )
        return records

    def _probe_safe(self, path: Path, media_type: str) -> tuple[int | None, int | None, float | None]:
        try:
            return probe_media(path, media_type)
        except Exception:
            return None, None, None

    def _scan_image_faces(self, media_id: int, path: Path, previous_faces: list[dict] | None = None) -> None:
        image = self._load_image_bgr(path)
        if image is None:
            return
        faces = self.face_engine.detect(image, frame_ts=0.0)
        used: set[int] = set()
        for index, face in enumerate(faces):
            inherited = pick_inherited_face(previous_faces or [], face.bbox, face.embedding, used)
            embedding_path = self.embeddings.save(media_id, index, face.frame_ts, face.embedding)
            self.db.insert_face(
                {
                    "media_id": media_id,
                    "bbox": json.dumps(face.bbox),
                    "embedding_path": embedding_path,
                    "cluster_id": inherited["cluster_id"] if inherited else None,
                    "quality_score": face.quality_score,
                    "detector": face.detector,
                    "frame_ts": face.frame_ts,
                    "is_user_labeled": inherited["is_user_labeled"] if inherited else 0,
                }
            )

    def add_manual_face(self, media_id: int, path: Path, bbox: list[float], cluster_id: int) -> dict:
        """Attach a user-drawn bbox to an existing media and target person.

        The crop is re-run through the normal detector when possible (so future
        similarity matching works); if the detector misses the crop we still
        store the manual bbox/label so the person album includes it.
        """
        image = self._load_image_bgr(path)
        if image is None:
            raise ValueError("无法读取原图")
        height, width = image.shape[:2]
        if len(bbox) != 4:
            raise ValueError("bbox 必须是 [x1,y1,x2,y2]")
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError) as exc:
            raise ValueError("bbox 必须是数字") from exc
        x1 = max(0.0, min(float(width - 1), min(x1, x2)))
        y1 = max(0.0, min(float(height - 1), min(y1, y2)))
        x2 = max(x1 + 2.0, min(float(width), max(x1, x2)))
        y2 = max(y1 + 2.0, min(float(height), max(y1, y2)))
        crop = image[int(y1):int(y2), int(x1):int(x2)]
        if crop.size == 0:
            raise ValueError("框选区域为空")

        existing_ids = self.db.list_face_ids_for_media(media_id)
        detected = None
        try:
            faces = self.face_engine.detect(crop, frame_ts=0.0)
            if faces:
                detected = max(
                    faces,
                    key=lambda face: max(0, face.bbox[2] - face.bbox[0]) * max(0, face.bbox[3] - face.bbox[1]),
                )
        except Exception:
            detected = None

        if detected is not None and getattr(detected, "embedding", None) is not None:
            fx1, fy1, fx2, fy2 = detected.bbox
            final_bbox = [
                round(x1 + float(fx1), 1),
                round(y1 + float(fy1), 1),
                round(x1 + float(fx2), 1),
                round(y1 + float(fy2), 1),
            ]
            quality = float(detected.quality_score or 0.0)
            embedding_path = self.embeddings.save(media_id, 9000 + len(existing_ids), 0.0, detected.embedding)
            detector = "manual+detector"
        else:
            final_bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            quality = 0.0
            embedding_path = None
            detector = "manual"

        # If the drawn box overlaps an existing face, re-label it instead of
        # adding a duplicate card for the same region.
        for row in self.db.list_faces_by_ids(existing_ids):
            try:
                old_bbox = json.loads(row["bbox"])
            except (TypeError, ValueError):
                continue
            if bbox_iou(old_bbox, final_bbox) >= 0.45:
                self.db.update_face_assignment(int(row["id"]), cluster_id, is_user_labeled=1)
                self.db.set_media_review(media_id, "has_face")
                self.db.update_cluster_cover(cluster_id)
                self.db.bump_generation()
                return {"face_id": int(row["id"]), "bbox": old_bbox, "quality": float(row["quality_score"] or 0), "detected": bool(detected), "updated": True}

        face_id = self.db.insert_face(
            {
                "media_id": media_id,
                "bbox": json.dumps(final_bbox),
                "embedding_path": embedding_path,
                "cluster_id": cluster_id,
                "quality_score": quality,
                "detector": detector,
                "frame_ts": 0.0,
                "is_user_labeled": 1,
            }
        )
        self.db.set_media_review(media_id, "has_face")
        self.db.update_cluster_cover(cluster_id)
        self.db.bump_generation()
        return {"face_id": face_id, "bbox": final_bbox, "quality": quality, "detected": bool(detected), "updated": False}

    def _scan_video_faces(
        self,
        media_id: int,
        path: Path,
        task: TaskStatus | None = None,
        previous_faces: list[dict] | None = None,
    ) -> None:
        try:
            import cv2  # type: ignore
        except Exception:
            return

        cap = cv2.VideoCapture(str(path))
        used: set[int] = set()
        try:
            if not cap.isOpened():
                return
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            interval = max(1, int(fps * max(0.5, self.config.frame_interval_sec)))
            frame_index = 0
            face_index = 0
            while frame_index < total_frames:
                if task is not None:
                    task.checkpoint()
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    break
                frame_ts = frame_index / fps
                faces = self.face_engine.detect(frame, frame_ts=frame_ts)
                for face in faces:
                    inherited = pick_inherited_face(previous_faces or [], face.bbox, face.embedding, used)
                    embedding_path = self.embeddings.save(media_id, face_index, face.frame_ts, face.embedding)
                    self.db.insert_face(
                        {
                            "media_id": media_id,
                            "bbox": json.dumps(face.bbox),
                            "embedding_path": embedding_path,
                            "cluster_id": inherited["cluster_id"] if inherited else None,
                            "quality_score": face.quality_score,
                            "detector": face.detector,
                            "frame_ts": face.frame_ts,
                            "is_user_labeled": inherited["is_user_labeled"] if inherited else 0,
                        }
                    )
                    face_index += 1
                frame_index += interval
        finally:
            cap.release()

    def _load_image_bgr(self, path: Path) -> np.ndarray | None:
        try:
            import cv2  # type: ignore

            data = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is not None:
                return image
        except Exception:
            pass

        try:
            with Image.open(path) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                arr = np.asarray(rgb)
                return arr[:, :, ::-1].copy()
        except Exception:
            return None
