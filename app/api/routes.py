from __future__ import annotations

import asyncio
import json
import os
import string
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.core.paths import BACKUP_DIR, EXPORT_DIR, FACE_MODEL_DIR, PROJECT_ROOT
from app.services.backup_service import AsyncSnapshotWorker, create_snapshot, logical_backup
from app.services.face_engine import status_as_dict
from app.services.face_confusion_suggestions import (
    build_confusion_suggestion,
    confusion_priority_key,
    confusion_review_priority,
    confusion_suggestion_summary,
    label_alias_groups,
)
from app.services.confusion_review_export import (
    export_confusion_review_pack,
    export_next_review_decision_kit,
    export_next_review_confusion_pack,
    list_confusion_review_exports,
)
from app.services.confusion_review_decisions import (
    apply_confusion_review_decisions,
    export_confusion_review_decision_template,
    list_confusion_decision_exports,
    preview_confusion_review_rows,
    save_confusion_review_decisions_payload,
    validate_confusion_review_consistency,
)
from app.services.face_model_readiness import build_face_model_readiness, build_face_model_status
from app.services.quality_gate_plan import build_quality_gate_plan
from app.services.quality_plan_export import export_quality_plan_snapshot, list_quality_plan_exports
from app.services.quality_repair_queue import (
    build_quality_repair_queue,
    build_quality_repair_queue_from_plan,
    build_quality_repair_queue_primary_action_preview,
    build_quality_repair_todo,
    build_quality_review_progress,
    export_quality_repair_queue_snapshot,
    export_quality_repair_todo_snapshot,
    export_quality_review_progress_snapshot,
    list_quality_repair_queue_exports,
    list_quality_repair_todo_exports,
    list_quality_review_progress_exports,
)
from app.services.media_probe import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from app.services.thumbnail import resolve_project_path
from app.services.face_index import (
    INDEX_FILE,
    MANIFEST_FILE,
    apply_calibration_report,
    classification_quality_gate,
    export_face_index,
    export_hard_negative_calibration_candidate,
    face_index_version_detail,
    list_face_index_events,
    list_face_index_timeline,
    list_face_index_versions,
    load_face_index,
    match_face,
    prototype_confusions,
    resolve_face_index_source_run,
    restore_face_index_version,
)
from app.services.face_evaluation import calibrate_labeled_folder, compare_evaluation_reports, evaluate_labeled_folder
from app.services.holdout import create_holdout_manifest
from app.services.lightweight_classifier import (
    classifier_status,
    export_lightweight_classifier,
    fuse_with_prototype_result,
    lightweight_classifier_version_detail,
    list_classifier_events,
    list_classifier_timeline,
    list_lightweight_classifier_versions,
    load_lightweight_classifier,
    match_loaded_classifier,
    restore_lightweight_classifier_version,
)
from app.services.personal_face_model import train_from_labeled_folders
from app.services.system_diagnostics import build_system_diagnostics
from app.services.training_runs import (
    CANCELLABLE_STATUSES,
    PAUSABLE_STATUSES,
    RESUME_ALLOWED_STATUSES,
    TrainingRunManager,
    TrainingSmokeTestRequired,
    TrainingRunTransitionError,
    training_event_payload as service_training_event_payload,
    training_preflight_message,
    training_run_payload as service_training_run_payload,
    training_sample_summary as service_training_sample_summary,
)


router = APIRouter(prefix="/api")
BACKGROUND_TASK_KINDS = {
    "scan",
    "library-scan",
    "cluster",
    "labeled-train",
    "face-model-export",
    "face-classifier",
    "face-evaluation",
    "face-calibration",
}

class UnlockRequest(BaseModel):
    code: str = Field(default="")


class ScanRequest(BaseModel):
    root: str
    only_new: bool = False
    recluster: bool | str = "auto"


class LibraryScanRequest(BaseModel):
    only_new: bool = False
    recluster: bool | str = "auto"


class LibraryRequest(BaseModel):
    name: str = ""
    path: str
    enabled: bool = True


class LibraryUpdateRequest(BaseModel):
    name: str | None = None
    path: str | None = None
    enabled: bool | None = None


class MoveFacesRequest(BaseModel):
    face_ids: list[int]
    target_cluster_id: int | None = None
    create_new: bool = False
    new_name: str | None = None


class MergeClustersRequest(BaseModel):
    source_cluster_ids: list[int]
    target_cluster_id: int


class RenameClusterRequest(BaseModel):
    name: str


class ReviewClusterRequest(BaseModel):
    status: str = "confirmed"


class FaceModelConfusionReviewRequest(BaseModel):
    left_cluster_id: int
    right_cluster_id: int
    decision: str = "distinct"
    model_version: str | None = None
    similarity: float | None = None
    reason: str = ""
    note: str = ""


class FaceModelConfusionReviewClearRequest(BaseModel):
    left_cluster_id: int
    right_cluster_id: int
    model_version: str | None = None


class FaceModelConfusionReviewPair(BaseModel):
    left_cluster_id: int
    right_cluster_id: int
    similarity: float | None = None
    reason: str = ""


class FaceModelConfusionAliasGroupReviewRequest(BaseModel):
    decision: str = "same_person"
    model_version: str | None = None
    canonical: str = ""
    note: str = ""
    expected_queue_fingerprint: str | None = None
    pairs: list[FaceModelConfusionReviewPair]


class FaceModelConfusionAliasGroupMergeRequest(BaseModel):
    model_version: str | None = None
    canonical: str = ""
    target_cluster_id: int
    source_cluster_ids: list[int]
    expected_queue_fingerprint: str | None = None
    pairs: list[FaceModelConfusionReviewPair]


class FaceModelQualityPlanExportRequest(BaseModel):
    confusion_limit: int = 12
    include_readiness: bool = False


class FaceModelRepairQueueExportRequest(BaseModel):
    confusion_limit: int = 12


class FaceModelReviewTodoExportRequest(BaseModel):
    confusion_limit: int = 12


class FaceModelReviewProgressExportRequest(BaseModel):
    confusion_limit: int = 12
    snapshot_limit: int = 5


class FaceModelConfusionExportRequest(BaseModel):
    limit: int = 24
    min_similarity: float = 0.82
    samples_per_side: int = 8
    base_url: str | None = None
    target_cluster_id: int | None = None
    target_name: str | None = None


class FaceModelNextReviewPackRequest(BaseModel):
    confusion_limit: int = 8
    limit: int = 24
    min_similarity: float = 0.82
    samples_per_side: int = 8
    base_url: str | None = None
    prefill: str = "none"


class FaceModelConfusionDecisionTemplateRequest(BaseModel):
    pack_name: str
    prefill: str = "none"


class FaceModelConfusionDecisionApplyRequest(BaseModel):
    decision_name: str
    dry_run: bool = True
    confirm_reviewed: bool = False


class FaceModelConfusionDecisionSaveRequest(BaseModel):
    payload: dict[str, Any]


class UndoOperationRequest(BaseModel):
    operation_id: int | None = None


class TrainingStartRequest(BaseModel):
    root: str
    max_files: int | None = None
    assign_mode: str = "dominant"
    eps: float = 0.42
    min_samples: int = 2
    min_quality: float = 0.25
    frame_interval: float | None = None
    progress_interval: float = 5.0
    export_index: bool = True
    apply_labels: bool = True
    resume: bool = True
    resume_run_id: str | None = None
    exclude_holdout_manifest: str | None = None


class ClassifierExportRequest(BaseModel):
    samples_per_person: int = 128
    min_samples_per_person: int = 2
    classifier_type: str = "sgd-logistic"


class ClassifierRestoreVersionRequest(BaseModel):
    classifier_version: str
    allow_incompatible_face_index: bool = False
    dry_run: bool = False


class FaceModelExportRequest(BaseModel):
    samples_per_person: int = 64
    source_run_id: str | None = None
    source_mode: str = "auto"


class FaceModelApplyCalibrationRequest(BaseModel):
    report: str
    allow_model_mismatch: bool = False
    allow_unsafe_quality_gate: bool = False
    allow_non_isolated_evaluation: bool = False


class FaceModelHardNegativeCandidateRequest(BaseModel):
    report: str
    allow_model_mismatch: bool = False
    allow_non_isolated_evaluation: bool = False
    require_zero_wrong: bool = True


class FaceModelRestoreVersionRequest(BaseModel):
    model_version: str
    allow_blocking_evidence: bool = False
    dry_run: bool = False


class EvaluationStartRequest(BaseModel):
    root: str = ""
    max_files: int | None = None
    threshold: float | None = None
    min_quality: float = 0.25
    model_version: str | None = None
    holdout_manifest: str | None = None


class EvaluationCalibrationRequest(BaseModel):
    root: str = ""
    max_files: int | None = None
    thresholds: list[float] | None = None
    margins: list[float] | None = None
    min_quality: float = 0.25
    model_version: str | None = None
    holdout_manifest: str | None = None


class EvaluationCompareRequest(BaseModel):
    baseline: str
    candidate: str


class HoldoutCreateRequest(BaseModel):
    root: str
    max_files: int | None = None
    source_max_files: int | None = None
    ratio: float = 0.1
    per_person: int = 2
    min_files_per_person: int = 2
    seed: str = "face-album-manager-v1"


def _json_loads(text: str | None, fallback: Any) -> Any:
    if not text:
        return fallback
    try:
        return json.loads(text)
    except Exception:
        return fallback


def _current_face_model_version(index_dir: Path = FACE_MODEL_DIR) -> str:
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.exists():
        return ""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return ""
    return str(manifest.get("model_version") or manifest.get("version") or "").strip()


def _confusion_item_pair(item: dict[str, Any]) -> tuple[int, int] | None:
    left = item.get("left") if isinstance(item, dict) else None
    right = item.get("right") if isinstance(item, dict) else None
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    left_id = left.get("cluster_id")
    right_id = right.get("cluster_id")
    if left_id is None or right_id is None:
        return None
    try:
        return tuple(sorted((int(left_id), int(right_id))))  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _face_confusion_review_payload(row: Any | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    return {
        "id": data.get("id"),
        "cluster_a_id": data.get("cluster_a_id"),
        "cluster_b_id": data.get("cluster_b_id"),
        "model_version": data.get("model_version") or None,
        "decision": data.get("decision"),
        "similarity": data.get("similarity"),
        "reason": data.get("reason") or "",
        "note": data.get("note") or "",
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
    }


def _confusion_summary(items: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "count": len(items),
        "high": sum(1 for item in items if item.get("risk") == "high"),
        "medium": sum(1 for item in items if item.get("risk") == "medium"),
        "low": sum(1 for item in items if item.get("risk") == "low"),
    }


def _latest_report_confusion_items(
    db: Any,
    *,
    model_version: str,
    existing_pairs: set[tuple[int, int]],
    limit: int = 20,
) -> list[dict[str, Any]]:
    candidates = _latest_report_confusion_candidates(model_version=model_version)
    items: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set(existing_pairs)
    for candidate in candidates:
        expected = str(candidate.get("expected") or "").strip()
        predicted = str(candidate.get("predicted") or "").strip()
        if not expected or not predicted or expected == predicted:
            continue
        left = db.get_cluster_by_name(expected)
        right = db.get_cluster_by_name(predicted)
        if left is None or right is None:
            continue
        pair = tuple(sorted((int(left["id"]), int(right["id"]))))
        if pair in seen:
            continue
        seen.add(pair)
        count = int(candidate.get("count") or 1)
        source_label = "评估报告" if candidate.get("source") == "evaluation" else "校准报告"
        reason = f"{source_label}发现 {count} 次误识别"
        items.append(
            {
                "left": {
                    "cluster_id": int(left["id"]),
                    "name": left["name"],
                    "review_status": left["review_status"] if "review_status" in left.keys() else None,
                    "prototype_id": None,
                    "prototype_sample_count": None,
                    "prototype_avg_quality": None,
                },
                "right": {
                    "cluster_id": int(right["id"]),
                    "name": right["name"],
                    "review_status": right["review_status"] if "review_status" in right.keys() else None,
                    "prototype_id": None,
                    "prototype_sample_count": None,
                    "prototype_avg_quality": None,
                },
                "similarity": None,
                "expected_margin": None,
                "default_margin": None,
                "risk": "high",
                "reasons": [reason],
                "reason": reason,
                "source": "report",
                "report_kind": candidate.get("source"),
                "report_name": candidate.get("report_name"),
                "misidentified_count": count,
            }
        )
        if len(items) >= limit:
            break
    return items


def _latest_report_confusion_candidates(*, model_version: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    evaluation = _latest_report_data(_iter_evaluation_report_files(), model_version=model_version)
    if evaluation:
        for item in evaluation.get("confusions", []) if isinstance(evaluation.get("confusions"), list) else []:
            if isinstance(item, dict):
                candidates.append({**item, "source": "evaluation", "report_name": evaluation.get("_report_name")})
    calibration = _latest_report_data(_iter_calibration_report_files(), model_version=model_version)
    if calibration:
        confusion_source, source_mode = _calibration_report_confusion_source(calibration)
        for item in confusion_source.get("confusions", []) if isinstance(confusion_source.get("confusions"), list) else []:
            if isinstance(item, dict):
                candidates.append(
                    {
                        **item,
                        "source": "calibration",
                        "report_name": calibration.get("_report_name"),
                        "calibration_confusion_source": source_mode,
                    }
                )

    best: dict[tuple[str, str], dict[str, Any]] = {}
    for item in candidates:
        expected = str(item.get("expected") or "").strip()
        predicted = str(item.get("predicted") or "").strip()
        if not expected or not predicted:
            continue
        key = tuple(sorted((expected, predicted)))
        current = best.get(key)
        if current is None or int(item.get("count") or 0) > int(current.get("count") or 0):
            best[key] = item
    return sorted(best.values(), key=lambda item: int(item.get("count") or 0), reverse=True)


def _calibration_report_confusion_source(calibration: dict[str, Any]) -> tuple[dict[str, Any], str]:
    current_index = calibration.get("current_index") if isinstance(calibration.get("current_index"), dict) else {}
    if current_index:
        return current_index, "current_index"
    recommended = calibration.get("recommended") if isinstance(calibration.get("recommended"), dict) else {}
    return recommended, "recommended"


def _latest_report_data(paths: list[Path], *, model_version: str) -> dict[str, Any] | None:
    for path in sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict) or not _report_matches_model(data, model_version):
            continue
        data["_report_name"] = path.name
        return data
    return None


def _report_matches_model(report: dict[str, Any], model_version: str) -> bool:
    report_version = str(report.get("index_model_version") or "").strip()
    return not model_version or not report_version or report_version == model_version


def _active_task_snapshot(request: Request, kinds: set[str]) -> dict[str, Any] | None:
    for task in request.app.state.tasks.list():
        if task.get("kind") in kinds and task.get("state") in {"queued", "running", "paused"}:
            return task
    return None


def _task_metadata(task: dict[str, Any]) -> dict[str, Any]:
    metadata = task.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _looks_like_holdout_manifest(value: str | None) -> bool:
    if not value:
        return False
    path = Path(value).expanduser()
    return path.exists() and path.is_file() and path.name.startswith("holdout_") and path.suffix.lower() == ".json"


def _retry_evaluation_request(task: dict[str, Any]) -> EvaluationStartRequest:
    metadata = _task_metadata(task)
    holdout_manifest = str(metadata.get("holdout_manifest") or "")
    evaluation_root = str(metadata.get("evaluation_root") or "")
    root = str(task.get("root") or "")
    if not holdout_manifest and _looks_like_holdout_manifest(root):
        holdout_manifest = root
        root = evaluation_root
    return EvaluationStartRequest(
        root=evaluation_root or ("" if holdout_manifest else root),
        max_files=metadata.get("max_files"),
        threshold=metadata.get("threshold"),
        min_quality=metadata.get("min_quality", 0.25),
        model_version=metadata.get("model_version"),
        holdout_manifest=holdout_manifest or None,
    )


def _retry_calibration_request(task: dict[str, Any]) -> EvaluationCalibrationRequest:
    metadata = _task_metadata(task)
    holdout_manifest = str(metadata.get("holdout_manifest") or "")
    evaluation_root = str(metadata.get("evaluation_root") or "")
    root = str(task.get("root") or "")
    if not holdout_manifest and _looks_like_holdout_manifest(root):
        holdout_manifest = root
        root = evaluation_root
    return EvaluationCalibrationRequest(
        root=evaluation_root or ("" if holdout_manifest else root),
        max_files=metadata.get("max_files"),
        thresholds=metadata.get("thresholds"),
        margins=metadata.get("margins"),
        min_quality=metadata.get("min_quality", 0.25),
        model_version=metadata.get("model_version"),
        holdout_manifest=holdout_manifest or None,
    )


def _retry_face_model_export_request(task: dict[str, Any]) -> FaceModelExportRequest:
    metadata = _task_metadata(task)
    return FaceModelExportRequest(
        samples_per_person=int(metadata.get("samples_per_person") or 64),
        source_run_id=metadata.get("source_run_id"),
        source_mode=str(metadata.get("source_mode_request") or metadata.get("source_mode") or "auto"),
    )


def _cluster_filter(cluster_id: str) -> tuple[str, list[Any]]:
    if cluster_id == "unclassified":
        return "face.cluster_id IS NULL", []
    if cluster_id == "all":
        return "1 = 1", []
    try:
        return "face.cluster_id = ?", [int(cluster_id)]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid cluster id") from exc


def _face_payload(row: Any, media_faces: dict[int, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    media_path = Path(row["path"])
    face_id = int(row["id"])
    sibling_faces = media_faces.get(face_id, []) if media_faces else []
    return {
        "id": face_id,
        "media_id": int(row["media_id"]),
        "path": row["path"],
        "filename": media_path.name,
        "media_type": row["media_type"],
        "thumbnail_url": f"/api/media/{row['media_id']}/thumbnail",
        "face_url": f"/api/faces/{row['id']}/thumbnail",
        "bbox": json.loads(row["bbox"]),
        "cluster_id": row["cluster_id"],
        "cluster_name": row["cluster_name"] if "cluster_name" in row.keys() and row["cluster_name"] else "未分类",
        "quality_score": row["quality_score"],
        "frame_ts": row["frame_ts"],
        "width": row["width"],
        "height": row["height"],
        "duration": row["duration"],
        "is_user_labeled": bool(row["is_user_labeled"]),
        "media_faces": sibling_faces,
    }


def _library_payload(db: Any, row: Any) -> dict[str, Any]:
    path = str(row["path"])
    prefix = path.rstrip("\\/") + "\\%"
    alt_prefix = path.rstrip("\\/") + "/%"
    with db.connect() as conn:
        media_count = conn.execute(
            "SELECT COUNT(*) AS n FROM media WHERE path = ? OR path LIKE ? OR path LIKE ?",
            (path, prefix, alt_prefix),
        ).fetchone()["n"]
    return {
        "id": int(row["id"]),
        "name": row["name"],
        "path": path,
        "enabled": bool(row["enabled"]),
        "media_count": int(media_count or 0),
        "last_scan_at": row["last_scan_at"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _operation_payload(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "action": row["action"],
        "face_ids": _json_loads(row["face_ids"], []),
        "source_cluster": row["source_cluster"],
        "target_cluster": row["target_cluster"],
        "payload": _json_loads(row["payload"], {}),
        "time": row["time"],
        "undone_at": row["undone_at"],
    }


def _task_error_payload(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "task_id": row["task_id"],
        "kind": row["kind"],
        "root": row["root"],
        "path": row["path"],
        "message": row["message"],
        "created_at": row["created_at"],
    }


def _training_run_payload(row: Any) -> dict[str, Any]:
    payload = service_training_run_payload(row)
    if payload is None:
        raise HTTPException(status_code=404, detail="training run not found")
    return payload


def _normalize_training_root_filter(root: str) -> str:
    value = root.strip()
    if not value:
        return ""
    path = Path(value).expanduser()
    if path.exists():
        try:
            return str(path.resolve())
        except OSError:
            return str(path)
    return value


def _assert_training_transition(row: Any, action: str, allowed: set[str]) -> None:
    status = str(row["status"])
    if status not in allowed:
        allowed_text = ", ".join(sorted(allowed))
        raise HTTPException(
            status_code=409,
            detail=f"cannot {action} training run {row['id']} from status {status}; allowed: {allowed_text}",
        )


def _training_sample_payload(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "run_id": row["run_id"],
        "label": row["label"],
        "media_id": row["media_id"],
        "face_id": row["face_id"],
        "embedding_path": row["embedding_path"],
        "decision": row["decision"],
        "reason": row["reason"],
        "quality_score": row["quality_score"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"] if "updated_at" in row.keys() else None,
    }


def _training_event_payload(row: Any) -> dict[str, Any]:
    return service_training_event_payload(row)


def _training_sample_summary(conn: Any, run_id: str) -> dict[str, Any]:
    return service_training_sample_summary(conn, run_id)


def _short_reason(reasons: list[str]) -> str:
    return "、".join(reasons) if reasons else "需要人工确认"


def _review_reason(avg_quality: float, min_quality: float, kind: str) -> str:
    if kind == "high":
        return "整体置信度较高，适合快速确认"
    reasons: list[str] = []
    if avg_quality < 0.72:
        reasons.append("平均置信度偏低")
    if min_quality < 0.55:
        reasons.append("存在低质量人脸")
    return _short_reason(reasons)


def _pending_face_kind(row: Any) -> str:
    if row["cluster_id"] is None:
        return "unclassified"
    if float(row["quality_score"] or 0) < 0.55:
        return "low"
    return "high"


def _pending_face_reason(row: Any) -> str:
    if row["cluster_id"] is None:
        return "未分类，适合优先确认到人物"
    if float(row["quality_score"] or 0) < 0.55:
        return "质量偏低，确认前建议放大查看"
    name = row["cluster_name"] if "cluster_name" in row.keys() and row["cluster_name"] else "当前人物"
    return f"{name} 尚未确认，可抽样核对"


def _pending_model_unavailable(reason: str, error: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"available": False, "reason": reason}
    if error:
        result["error"] = error
    return result


def _compact_pending_model_match(result: dict[str, Any]) -> dict[str, Any]:
    compact = {
        "available": bool(result.get("available", True)),
        "matched": bool(result.get("matched")),
        "status": result.get("status"),
        "cluster_id": result.get("cluster_id"),
        "name": result.get("name"),
        "best_cluster_id": result.get("best_cluster_id"),
        "best_name": result.get("best_name"),
        "second_cluster_id": result.get("second_cluster_id"),
        "second_name": result.get("second_name"),
        "similarity": result.get("similarity"),
        "second_similarity": result.get("second_similarity"),
        "margin": result.get("margin"),
        "threshold_used": result.get("threshold_used"),
        "margin_used": result.get("margin_used"),
        "reason": result.get("reason"),
        "fusion": result.get("fusion"),
        "confidence_boost": bool(result.get("confidence_boost", False)),
        "best_prototype_id": result.get("best_prototype_id"),
        "best_prototype_sample_count": result.get("best_prototype_sample_count"),
        "best_prototype_avg_quality": result.get("best_prototype_avg_quality"),
        "classifier_available": bool(result.get("classifier_available", False)),
    }
    if result.get("classifier_error"):
        compact["classifier_error"] = result.get("classifier_error")
    classifier = result.get("classifier")
    if classifier:
        compact["classifier"] = {
            "matched": bool(classifier.get("matched")),
            "status": classifier.get("status"),
            "cluster_id": classifier.get("cluster_id"),
            "name": classifier.get("name"),
            "best_cluster_id": classifier.get("best_cluster_id"),
            "best_name": classifier.get("best_name"),
            "second_cluster_id": classifier.get("second_cluster_id"),
            "second_name": classifier.get("second_name"),
            "score": classifier.get("score"),
            "second_score": classifier.get("second_score"),
            "margin": classifier.get("margin"),
            "reason": classifier.get("reason"),
            "classifier_type": classifier.get("classifier_type"),
        }
    return compact


def _pending_model_filter_match(item: dict[str, Any], model_filter: str) -> bool:
    if model_filter == "all":
        return True
    match = item.get("model_match") or {}
    available = bool(match.get("available"))
    if model_filter == "unavailable":
        return not available
    if not available:
        return False
    is_conflict = match.get("fusion") == "prototype_classifier_conflict" or match.get("reason") == "classifier_conflict"
    is_confident = bool(match.get("matched") or match.get("fusion") == "prototype_classifier_agree")
    classifier = match.get("classifier") or {}
    has_suggestion = match.get("best_cluster_id") is not None or classifier.get("best_cluster_id") is not None
    if model_filter == "confident":
        return is_confident
    if model_filter == "suggested":
        return has_suggestion and not is_conflict
    if model_filter == "conflict":
        return is_conflict
    if model_filter == "pending":
        return bool(match.get("status") == "pending_review" and not is_confident and not is_conflict)
    return True


def _attach_pending_face_model_matches(request: Request, rows: list[Any], faces: list[dict[str, Any]]) -> None:
    if not faces:
        return
    model_cache = getattr(request.app.state, "model_cache", None)
    if model_cache is not None:
        try:
            index = model_cache.get_index()
        except Exception as exc:
            for item in faces:
                item["model_match"] = _pending_model_unavailable("face_index_unavailable", str(exc))
            return
        classifier, classifier_error = model_cache.get_classifier()
    else:
        try:
            index = load_face_index(FACE_MODEL_DIR)
        except Exception as exc:
            for item in faces:
                item["model_match"] = _pending_model_unavailable("face_index_unavailable", str(exc))
            return
        classifier = None
        classifier_error = None
        try:
            classifier_state = classifier_status(FACE_MODEL_DIR)
            if classifier_state.get("usable"):
                classifier = load_lightweight_classifier(FACE_MODEL_DIR)
            elif classifier_state.get("exists"):
                classifier_error = str(classifier_state.get("compatibility_reason") or "classifier_not_usable")
        except Exception as exc:
            classifier_error = str(exc)

    embeddings = getattr(request.app.state, "embeddings", None)
    if embeddings is None:
        for item in faces:
            item["model_match"] = _pending_model_unavailable("embedding_cache_unavailable")
        return

    for row, item in zip(rows, faces):
        embedding_path = row["embedding_path"] if "embedding_path" in row.keys() else None
        if not embedding_path:
            item["model_match"] = _pending_model_unavailable("missing_embedding")
            continue
        try:
            embedding = embeddings.load(embedding_path)
            prototype_result = match_face(index, embedding)
            classifier_result = match_loaded_classifier(classifier, embedding) if classifier is not None else None
            result = fuse_with_prototype_result(prototype_result, classifier_result)
            result["available"] = True
            result["classifier_available"] = classifier is not None
            if classifier_error:
                result["classifier_error"] = classifier_error
            item["model_match"] = _compact_pending_model_match(result)
        except Exception as exc:
            item["model_match"] = _pending_model_unavailable("match_failed", str(exc))


def _embedding_centroid(embeddings: Any, paths: list[str]) -> np.ndarray | None:
    vectors = []
    for path in paths:
        try:
            vectors.append(embeddings.load(path))
        except Exception:
            continue
    if not vectors:
        return None
    centroid = np.mean(np.vstack(vectors).astype(np.float32), axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-8:
        return None
    return (centroid / norm).astype(np.float32)


def _selected_directory(value: str) -> Path:
    if not value.strip():
        raise HTTPException(status_code=400, detail="select a directory first")
    return Path(value).expanduser()


def _directory_payload(path: Path) -> dict[str, Any]:
    return {
        "name": path.name or str(path),
        "path": str(path),
    }


def _filesystem_roots() -> list[dict[str, Any]]:
    if os.name == "nt":
        roots = []
        for letter in string.ascii_uppercase:
            path = Path(f"{letter}:\\")
            if path.exists():
                roots.append({"name": f"{letter}:\\", "path": str(path)})
        return roots
    return [{"name": "/", "path": "/"}]


@router.post("/auth/unlock")
def unlock(request: Request, payload: UnlockRequest) -> dict[str, Any]:
    config = request.app.state.config
    if payload.code == config.password:
        return {"ok": True, "token": "local-unlocked"}
    return {"ok": False}


@router.get("/status")
def status(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    with db.connect() as conn:
        media_count = conn.execute("SELECT COUNT(*) AS n FROM media").fetchone()["n"]
        image_count = conn.execute("SELECT COUNT(*) AS n FROM media WHERE type = 'image'").fetchone()["n"]
        video_count = conn.execute("SELECT COUNT(*) AS n FROM media WHERE type = 'video'").fetchone()["n"]
        face_count = conn.execute("SELECT COUNT(*) AS n FROM face").fetchone()["n"]
        library_count = conn.execute("SELECT COUNT(*) AS n FROM media_library WHERE enabled = 1").fetchone()["n"]
        cluster_count = conn.execute(
            "SELECT COUNT(*) AS n FROM (SELECT cluster_id FROM face WHERE cluster_id IS NOT NULL GROUP BY cluster_id)"
        ).fetchone()["n"]
        last_scan = conn.execute("SELECT MAX(updated_at) AS value FROM media").fetchone()["value"]
    return {
        "media": media_count,
        "images": image_count,
        "videos": video_count,
        "faces": face_count,
        "clusters": cluster_count,
        "libraries": library_count,
        "last_scan_at": last_scan,
        "auto_scan_on_startup": request.app.state.config.auto_scan_on_startup,
        "face_engine": status_as_dict(request.app.state.face_engine.status),
    }


@router.get("/workbench/summary")
def workbench_summary(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(face.id) AS faces,
                SUM(CASE WHEN face.cluster_id IS NULL THEN 1 ELSE 0 END) AS unclassified,
                SUM(CASE WHEN face.cluster_id IS NULL OR COALESCE(cluster.review_status, 'pending') != 'confirmed' THEN 1 ELSE 0 END) AS pending_faces,
                SUM(CASE WHEN face.quality_score >= 0.72 AND (face.cluster_id IS NULL OR COALESCE(cluster.review_status, 'pending') != 'confirmed') THEN 1 ELSE 0 END) AS high_confidence,
                SUM(CASE WHEN face.quality_score < 0.55 AND (face.cluster_id IS NULL OR COALESCE(cluster.review_status, 'pending') != 'confirmed') THEN 1 ELSE 0 END) AS low_confidence,
                SUM(CASE WHEN COALESCE(cluster.review_status, 'pending') = 'confirmed' THEN 1 ELSE 0 END) AS confirmed_faces
            FROM face
            LEFT JOIN cluster ON cluster.id = face.cluster_id
            """
        ).fetchone()
        mixed = conn.execute(
            """
            SELECT COUNT(*) AS n FROM (
                SELECT face.cluster_id, COUNT(*) AS c, AVG(face.quality_score) AS avg_q, MIN(face.quality_score) AS min_q
                FROM face
                JOIN cluster ON cluster.id = face.cluster_id
                WHERE face.cluster_id IS NOT NULL
                  AND COALESCE(cluster.review_status, 'pending') != 'confirmed'
                GROUP BY face.cluster_id
                HAVING c >= 10 AND (avg_q < 0.84 OR min_q < 0.55)
            )
            """
        ).fetchone()["n"]
        confirmed_people = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM cluster
            WHERE COALESCE(review_status, 'pending') = 'confirmed'
              AND EXISTS (SELECT 1 FROM face WHERE face.cluster_id = cluster.id LIMIT 1)
            """
        ).fetchone()["n"]
        pending_people = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN avg_q >= 0.72 AND min_q >= 0.55 THEN 1 ELSE 0 END) AS high,
                SUM(CASE WHEN avg_q < 0.72 OR min_q < 0.55 THEN 1 ELSE 0 END) AS low
            FROM (
                SELECT cluster.id, AVG(face.quality_score) AS avg_q, MIN(face.quality_score) AS min_q
                FROM cluster
                JOIN face ON face.cluster_id = cluster.id
                WHERE COALESCE(cluster.review_status, 'pending') != 'confirmed'
                GROUP BY cluster.id
            )
            """
        ).fetchone()
    return {
        "faces": int(row["faces"] or 0),
        "unclassified": int(row["unclassified"] or 0),
        "pending_faces": int(row["pending_faces"] or 0),
        "high_confidence": int(row["high_confidence"] or 0),
        "low_confidence": int(row["low_confidence"] or 0),
        "pending_people": int(pending_people["total"] or 0),
        "high_confidence_people": int(pending_people["high"] or 0),
        "low_confidence_people": int(pending_people["low"] or 0),
        "confirmed_faces": int(row["confirmed_faces"] or 0),
        "confirmed_people": int(confirmed_people or 0),
        "suspected_mixed_clusters": int(mixed or 0),
    }


@router.get("/workbench/review-queue")
def review_queue(request: Request, kind: str = "all", limit: int = 30) -> dict[str, Any]:
    kind = kind.strip().lower()
    if kind not in {"all", "high", "low"}:
        raise HTTPException(status_code=400, detail="kind must be all, high or low")
    limit = max(1, min(100, limit))
    having = ""
    if kind == "high":
        having = "HAVING avg_quality >= 0.72 AND min_quality >= 0.55"
    elif kind == "low":
        having = "HAVING avg_quality < 0.72 OR min_quality < 0.55"
    db = request.app.state.db
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT
                cluster.id,
                cluster.name,
                cluster.cover_face_id,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                cluster.confirmed_at,
                COUNT(face.id) AS face_count,
                SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                AVG(face.quality_score) AS avg_quality,
                MIN(face.quality_score) AS min_quality,
                MAX(media.mtime_ns) AS last_mtime_ns
            FROM cluster
            JOIN face ON face.cluster_id = cluster.id
            JOIN media ON media.id = face.media_id
            WHERE COALESCE(cluster.review_status, 'pending') != 'confirmed'
            GROUP BY cluster.id
            {having}
            ORDER BY
                CASE WHEN ? = 'low' THEN avg_quality END ASC,
                CASE WHEN ? = 'high' THEN avg_quality END DESC,
                face_count DESC,
                cluster.id ASC
            LIMIT ?
            """,
            (kind, kind, limit),
        ).fetchall()
    items = []
    for row in rows:
        avg_quality = float(row["avg_quality"] or 0)
        min_quality = float(row["min_quality"] or 0)
        bucket = "high" if avg_quality >= 0.72 and min_quality >= 0.55 else "low"
        items.append(
            {
                "id": int(row["id"]),
                "name": row["name"],
                "face_count": int(row["face_count"] or 0),
                "image_count": int(row["image_count"] or 0),
                "video_count": int(row["video_count"] or 0),
                "avg_quality": avg_quality,
                "min_quality": min_quality,
                "last_mtime_ns": row["last_mtime_ns"],
                "review_status": row["review_status"],
                "confirmed_at": row["confirmed_at"],
                "kind": bucket,
                "reason": _review_reason(avg_quality, min_quality, bucket),
                "cover_url": f"/api/faces/{row['cover_face_id']}/thumbnail" if row["cover_face_id"] else None,
            }
        )
    return {"kind": kind, "clusters": items}


@router.get("/workbench/pending-faces")
@router.get("/faces/queue")
def pending_face_queue(
    request: Request,
    kind: str = "all",
    limit: int = 80,
    include_model: bool = True,
    model_filter: str = "all",
    source: str = "all",
    library_id: int | None = None,
    page: int = 1,
    per_page: int | None = None,
) -> dict[str, Any]:
    kind = kind.strip().lower()
    if kind not in {"all", "all_faces", "unclassified", "high", "low"}:
        raise HTTPException(status_code=400, detail="kind must be all, all_faces, unclassified, high or low")
    model_filter = model_filter.strip().lower()
    if model_filter not in {"all", "suggested", "confident", "conflict", "pending", "unavailable"}:
        raise HTTPException(status_code=400, detail="model_filter must be all, suggested, confident, conflict, pending or unavailable")
    source = (source or "all").strip().lower()
    if source not in {"all", "weibo", "local"}:
        raise HTTPException(status_code=400, detail="source must be all, weibo or local")
    page_size = max(1, min(200, int(per_page or limit)))
    page = max(1, int(page))
    limit = page_size
    if model_filter != "all":
        include_model = True
    fetch_limit = page_size if model_filter == "all" else min(800, max(page_size * 4, 160))
    filters: list[str] = []
    params: list[Any] = []
    if kind != "all_faces":
        filters.append("(face.cluster_id IS NULL OR COALESCE(cluster.review_status, 'pending') != 'confirmed')")
    if kind == "unclassified":
        filters.append("face.cluster_id IS NULL")
    elif kind == "high":
        filters.append("face.quality_score >= 0.72")
    elif kind == "low":
        filters.append("face.quality_score < 0.55")
    if source in {"weibo", "local"}:
        filters.append("media.source = ?")
        params.append(source)
    if library_id is not None:
        filters.append("media.library_id = ?")
        params.append(int(library_id))
    where_sql = " AND ".join(filters) or "1 = 1"
    db = request.app.state.db
    with db.connect() as conn:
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
        offset = 0 if model_filter != "all" else (page - 1) * page_size
        rows = conn.execute(
            f"""
            SELECT
                face.*,
                media.path,
                media.type AS media_type,
                media.source AS media_source,
                media.external_id,
                media.thumbnail_path,
                media.width,
                media.height,
                media.duration,
                cluster.name AS cluster_name,
                COALESCE(cluster.review_status, 'pending') AS review_status
            FROM face
            JOIN media ON media.id = face.media_id
            LEFT JOIN cluster ON cluster.id = face.cluster_id
            WHERE {where_sql}
            ORDER BY
                CASE WHEN ? = 'low' THEN face.quality_score END ASC,
                CASE WHEN face.cluster_id IS NULL THEN 0 ELSE 1 END ASC,
                CASE WHEN ? = 'high' THEN face.quality_score END DESC,
                face.quality_score DESC,
                face.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, kind, kind, fetch_limit, offset],
        ).fetchall()

    faces = []
    for row in rows:
        item = _face_payload(row)
        item["review_status"] = row["review_status"]
        item["media_source"] = row["media_source"] or "local"
        item["external_id"] = row["external_id"]
        item["pending_kind"] = _pending_face_kind(row)
        item["reason"] = _pending_face_reason(row)
        faces.append(item)
    if include_model:
        _attach_pending_face_model_matches(request, rows, faces)
    if model_filter != "all":
        faces = [item for item in faces if _pending_model_filter_match(item, model_filter)]
    faces = faces[:page_size]
    return {
        "kind": kind,
        "model_filter": model_filter,
        "source": source,
        "library_id": library_id,
        "page": page,
        "per_page": page_size,
        "total": total,
        "faces": faces,
        "candidate_count": len(rows),
    }


@router.get("/workbench/mixed-clusters")
def mixed_clusters(request: Request, limit: int = 12) -> dict[str, Any]:
    db = request.app.state.db
    limit = max(1, min(50, limit))
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                cluster.id,
                cluster.name,
                cluster.cover_face_id,
                COUNT(face.id) AS face_count,
                AVG(face.quality_score) AS avg_quality,
                MIN(face.quality_score) AS min_quality,
                COUNT(DISTINCT media.id) AS media_count,
                COUNT(DISTINCT substr(media.path, 1, length(media.path) - length(replace(media.path, '\\', '')))) AS path_diversity
            FROM cluster
            JOIN face ON face.cluster_id = cluster.id
            JOIN media ON media.id = face.media_id
            WHERE COALESCE(cluster.review_status, 'pending') != 'confirmed'
            GROUP BY cluster.id
            HAVING face_count >= 10 AND (avg_quality < 0.84 OR min_quality < 0.55)
            ORDER BY avg_quality ASC, face_count DESC
            LIMIT ?
            """,
            (limit * 3,),
        ).fetchall()
    embeddings = request.app.state.embeddings
    candidates: list[dict[str, Any]] = []
    for row in rows:
        with db.connect() as conn:
            face_rows = conn.execute(
                """
                SELECT face.id, face.embedding_path, face.quality_score
                FROM face
                WHERE face.cluster_id = ?
                  AND face.embedding_path IS NOT NULL
                ORDER BY face.quality_score ASC
                LIMIT 80
                """,
                (int(row["id"]),),
            ).fetchall()
        vectors = []
        for face_row in face_rows:
            try:
                vectors.append(embeddings.load(face_row["embedding_path"]))
            except Exception:
                continue
        mean_similarity: float | None = None
        min_similarity: float | None = None
        if len(vectors) >= 2:
            matrix = np.vstack(vectors).astype(np.float32)
            centroid = matrix.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-8:
                centroid = centroid / norm
                similarities = matrix @ centroid
                mean_similarity = float(np.mean(similarities))
                min_similarity = float(np.min(similarities))
        reasons: list[str] = []
        avg_quality = float(row["avg_quality"] or 0)
        min_quality = float(row["min_quality"] or 0)
        if avg_quality < 0.84:
            reasons.append("平均置信度低于常规")
        if min_quality < 0.45:
            reasons.append("存在低质量人脸")
        if mean_similarity is not None and mean_similarity < 0.72:
            reasons.append("同簇人脸差异偏大")
        if min_similarity is not None and min_similarity < 0.50:
            reasons.append("可能混入离群人脸")
        score = 0
        score += max(0, int((0.84 - avg_quality) * 100))
        if mean_similarity is not None:
            score += max(0, int((0.72 - mean_similarity) * 100))
        if min_similarity is not None:
            score += max(0, int((0.50 - min_similarity) * 100))
        if not reasons and score < 1:
            continue
        candidates.append(
            {
                "id": int(row["id"]),
                "name": row["name"],
                "face_count": int(row["face_count"] or 0),
                "media_count": int(row["media_count"] or 0),
                "avg_quality": avg_quality,
                "min_quality": min_quality,
                "mean_similarity": mean_similarity,
                "min_similarity": min_similarity,
                "score": score,
                "reason": _short_reason(reasons),
                "cover_url": f"/api/faces/{row['cover_face_id']}/thumbnail" if row["cover_face_id"] else None,
            }
        )
    candidates.sort(key=lambda item: (item["score"], item["face_count"]), reverse=True)
    return {"clusters": candidates[:limit]}


@router.get("/plugins")
def plugins(request: Request) -> dict[str, Any]:
    registry = request.app.state.plugins
    return {"plugins": [info.__dict__ for info in registry.list_plugins()]}


@router.get("/filesystem/roots")
def filesystem_roots() -> dict[str, Any]:
    return {"roots": _filesystem_roots()}


@router.get("/filesystem/directories")
def filesystem_directories(path: str = "") -> dict[str, Any]:
    if not path.strip():
        return {"path": "", "parent": None, "children": _filesystem_roots(), "error": None}
    clean_path = path.strip()
    if os.name == "nt" and len(clean_path) == 2 and clean_path[1] == ":":
        clean_path += "\\"
    target = Path(clean_path).expanduser()
    if not target.exists():
        raise HTTPException(status_code=404, detail="directory not found")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="path is not a directory")
    error = None
    children: list[dict[str, Any]] = []
    try:
        for child in target.iterdir():
            try:
                if child.is_dir():
                    children.append(_directory_payload(child))
            except OSError:
                continue
    except PermissionError:
        error = "permission denied"
    except OSError as exc:
        error = str(exc)
    children.sort(key=lambda item: item["name"].lower())
    parent = None if target.parent == target else str(target.parent)
    return {"path": str(target), "parent": parent, "children": children, "error": error}


@router.get("/scan/preflight")
def scan_preflight(root: str, max_entries: int = 500000) -> dict[str, Any]:
    target = _selected_directory(root)
    if not target.exists():
        raise HTTPException(status_code=404, detail="directory not found")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="path is not a directory")
    max_entries = max(1000, min(2000000, int(max_entries)))
    counts = {
        "image": 0,
        "video": 0,
        "unsupported": 0,
    }
    size_bytes = 0
    scanned_entries = 0
    errors = 0
    limited = False
    newest_mtime = 0.0
    samples: list[str] = []
    try:
        iterator = target.rglob("*")
        for path in iterator:
            scanned_entries += 1
            if scanned_entries > max_entries:
                limited = True
                break
            try:
                if not path.is_file():
                    continue
                suffix = path.suffix.lower()
                stat = path.stat()
                if suffix in IMAGE_EXTENSIONS:
                    counts["image"] += 1
                elif suffix in VIDEO_EXTENSIONS:
                    counts["video"] += 1
                else:
                    counts["unsupported"] += 1
                    continue
                size_bytes += int(stat.st_size)
                newest_mtime = max(newest_mtime, float(stat.st_mtime))
                if len(samples) < 8:
                    samples.append(str(path))
            except OSError:
                errors += 1
    except PermissionError:
        errors += 1
    total_media = counts["image"] + counts["video"]
    return {
        "root": str(target),
        "total_media": total_media,
        "images": counts["image"],
        "videos": counts["video"],
        "unsupported_files": counts["unsupported"],
        "size_bytes": size_bytes,
        "scanned_entries": scanned_entries,
        "errors": errors,
        "limited": limited,
        "max_entries": max_entries,
        "newest_mtime": datetime.fromtimestamp(newest_mtime).isoformat(timespec="seconds") if newest_mtime else None,
        "samples": samples,
    }


@router.get("/libraries")
def list_libraries(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    rows = db.list_libraries()
    return {"libraries": [_library_payload(db, row) for row in rows]}


@router.post("/libraries")
def add_library(request: Request, payload: LibraryRequest) -> dict[str, Any]:
    path = _selected_directory(payload.path)
    if not path.exists() or not path.is_dir():
        raise HTTPException(status_code=400, detail="library path must be an existing directory")
    db = request.app.state.db
    backup = backup_before_mutation(db, "add_library")
    library_id = db.ensure_library(payload.name or path.name, str(path), enabled=payload.enabled)
    row = db.get_library(library_id)
    return {"ok": True, "library": _library_payload(db, row), "backup": backup}


@router.patch("/libraries/{library_id}")
def update_library(request: Request, library_id: int, payload: LibraryUpdateRequest) -> dict[str, Any]:
    db = request.app.state.db
    if db.get_library(library_id) is None:
        raise HTTPException(status_code=404, detail="library not found")
    selected_path = None
    if payload.path is not None:
        path = _selected_directory(payload.path)
        if not path.exists() or not path.is_dir():
            raise HTTPException(status_code=400, detail="library path must be an existing directory")
        selected_path = str(path)
    backup = backup_before_mutation(db, "update_library")
    db.update_library(library_id, name=payload.name, path=selected_path, enabled=payload.enabled)
    row = db.get_library(library_id)
    return {"ok": True, "library": _library_payload(db, row), "backup": backup}


@router.post("/libraries/{library_id}/actions/scan")
def scan_library(request: Request, library_id: int, payload: LibraryScanRequest | None = None) -> dict[str, Any]:
    db = request.app.state.db
    row = db.get_library(library_id)
    if row is None:
        raise HTTPException(status_code=404, detail="library not found")
    scanner = request.app.state.scanner
    tasks = request.app.state.tasks
    only_new = payload.only_new if payload else False
    recluster_flag = payload.recluster if payload else "auto"
    backup = backup_before_mutation(db, "scan_library")

    def run(status: Any) -> None:
        status.message = f"backup created: {backup['name']}"
        scanner.scan_directory(row["path"], status, only_new=only_new, recluster=recluster_flag)
        db.mark_library_scanned(library_id)

    task = tasks.submit("scan", row["path"], run)
    data = task.snapshot()
    data["backup"] = backup
    return data


@router.post("/libraries/scan")
def scan_enabled_libraries(request: Request, payload: LibraryScanRequest | None = None) -> dict[str, Any]:
    db = request.app.state.db
    rows = db.list_libraries(enabled_only=True)
    paths = [row["path"] for row in rows]
    if not paths:
        raise HTTPException(status_code=400, detail="no enabled libraries")
    scanner = request.app.state.scanner
    tasks = request.app.state.tasks
    only_new = payload.only_new if payload else False
    recluster_flag = payload.recluster if payload else "auto"
    library_ids = [int(row["id"]) for row in rows]
    backup = backup_before_mutation(db, "scan_enabled_libraries")

    def run(status: Any) -> None:
        status.message = f"backup created: {backup['name']}"
        scanner.scan_directories(paths, status, only_new=only_new, recluster=recluster_flag)
        for item_id in library_ids:
            db.mark_library_scanned(item_id)

    task = tasks.submit("library-scan", "media libraries", run)
    data = task.snapshot()
    data["backup"] = backup
    return data


@router.post("/scan")
def start_scan(request: Request, payload: ScanRequest) -> dict[str, Any]:
    target = _selected_directory(payload.root)
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="scan path must be an existing directory")
    root = str(target)
    scanner = request.app.state.scanner
    tasks = request.app.state.tasks
    backup = backup_before_mutation(request.app.state.db, "scan")

    def run(status: Any) -> None:
        status.message = f"backup created: {backup['name']}"
        scanner.scan_directory(
            root,
            status,
            only_new=payload.only_new,
            recluster=payload.recluster,
        )

    task = tasks.submit(
        "scan",
        root,
        run,
    )
    data = task.snapshot()
    data["backup"] = backup
    return data


@router.post("/recluster")
def recluster(request: Request) -> dict[str, Any]:
    cluster_service = request.app.state.cluster_service
    tasks = request.app.state.tasks
    backup = backup_before_mutation(request.app.state.db, "recluster")

    def run(status: Any) -> None:
        status.message = f"backup created: {backup['name']}"
        result = cluster_service.recluster()
        status.total = result.total_faces
        status.completed = result.total_faces
        status.message = f"clustered {result.clustered_faces}/{result.total_faces} faces with {result.backend}"

    task = tasks.submit("cluster", None, run)
    data = task.snapshot()
    data["backup"] = backup
    return data


@router.get("/tasks")
def list_tasks(request: Request) -> dict[str, Any]:
    return {"tasks": request.app.state.tasks.list(), "latest": request.app.state.tasks.latest()}


@router.get("/tasks/latest")
def latest_task(request: Request) -> dict[str, Any]:
    return {"latest": request.app.state.tasks.latest()}


@router.get("/tasks/errors")
def list_task_errors(request: Request, task_id: str | None = None, limit: int = 100) -> dict[str, Any]:
    db = request.app.state.db
    rows = db.list_task_errors(task_id=task_id, limit=limit)
    return {
        "errors": [_task_error_payload(row) for row in rows],
        "total": db.count_task_errors(task_id=task_id),
        "task_id": task_id,
    }


@router.get("/system/diagnostics")
def system_diagnostics() -> dict[str, Any]:
    return build_system_diagnostics()


@router.get("/training/runs")
def list_training_runs(request: Request, limit: int = 20) -> dict[str, Any]:
    limit = max(1, min(200, int(limit)))
    with request.app.state.db.connect() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM training_run
            ORDER BY COALESCE(started_at, created_at) DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {"runs": [_training_run_payload(row) for row in rows]}


@router.get("/training/runs/latest")
def latest_training_run(request: Request, root: str = "") -> dict[str, Any]:
    params: list[Any] = []
    where = ""
    if root.strip():
        where = "WHERE root = ?"
        params.append(root.strip())
    with request.app.state.db.connect() as conn:
        row = conn.execute(
            f"""
            SELECT *
            FROM training_run
            {where}
            ORDER BY COALESCE(started_at, created_at) DESC
            LIMIT 1
            """,
            params,
        ).fetchone()
    return {"latest": _training_run_payload(row) if row else None}


@router.get("/training/status")
def training_status(
    request: Request,
    run_id: str | None = None,
    root: str = "",
    event_limit: int = 8,
    recent_limit: int = 5,
    log_lines: int = 0,
) -> dict[str, Any]:
    normalized_root = _normalize_training_root_filter(root)
    manager = TrainingRunManager(request.app.state.db)
    snapshot = manager.status_snapshot(
        run_id=run_id,
        root=normalized_root,
        event_limit=event_limit,
        recent_limit=recent_limit,
        log_lines=log_lines,
    )
    return {
        **snapshot,
        "root": root,
        "normalized_root": normalized_root,
    }


@router.get("/training/preflight")
def training_preflight(
    request: Request,
    root: str = "",
    max_files: int | None = None,
    exclude_holdout_manifest: str = "",
) -> dict[str, Any]:
    value = root.strip()
    holdout_value = exclude_holdout_manifest.strip()
    if not value:
        return {
            "root": "",
            "normalized_root": "",
            "exists": False,
            "allowed": False,
            "requires_smoke": False,
            "reason": "root_required",
            "exclude_holdout_manifest": holdout_value or None,
            "message": "root required",
        }
    training_root = Path(value).expanduser()
    exists = training_root.exists() and training_root.is_dir()
    normalized_root = str(training_root.resolve()) if exists else str(training_root)
    if not exists:
        return {
            "root": value,
            "normalized_root": normalized_root,
            "exists": False,
            "allowed": False,
            "requires_smoke": False,
            "reason": "root_missing",
            "exclude_holdout_manifest": holdout_value or None,
            "message": "training root must be an existing directory",
        }
    normalized_holdout = ""
    if holdout_value:
        holdout_path = Path(holdout_value).expanduser()
        holdout_exists = holdout_path.exists() and holdout_path.is_file()
        normalized_holdout = str(holdout_path.resolve()) if holdout_exists else str(holdout_path)
        if not holdout_exists:
            return {
                "root": value,
                "normalized_root": normalized_root,
                "exists": True,
                "allowed": False,
                "requires_smoke": False,
                "reason": "holdout_missing",
                "exclude_holdout_manifest": normalized_holdout,
                "holdout_exists": False,
                "holdout_applied": False,
                "excluded_holdout_files": 0,
                "message": "exclude_holdout_manifest must be an existing file",
            }
    manager = TrainingRunManager(request.app.state.db)
    result = manager.training_start_preflight(
        normalized_root,
        max_files,
        exclude_holdout_manifest=normalized_holdout or None,
    )
    return {
        **result,
        "root": value,
        "normalized_root": normalized_root,
        "exists": True,
        "message": training_preflight_message(result),
    }


@router.post("/training/start")
def start_training(request: Request, payload: TrainingStartRequest) -> dict[str, Any]:
    root = payload.root.strip()
    if not root:
        raise HTTPException(status_code=400, detail="root required")
    training_root = Path(root).expanduser().resolve()
    if not training_root.exists() or not training_root.is_dir():
        raise HTTPException(status_code=400, detail="training root must be an existing directory")
    exclude_holdout_manifest = Path(payload.exclude_holdout_manifest).expanduser().resolve() if payload.exclude_holdout_manifest else None
    if exclude_holdout_manifest is not None and (not exclude_holdout_manifest.exists() or not exclude_holdout_manifest.is_file()):
        raise HTTPException(status_code=400, detail="exclude_holdout_manifest must be an existing file")
    if payload.assign_mode not in {"dominant", "top-per-media", "all", "manual-confirmed"}:
        raise HTTPException(status_code=400, detail="invalid assign_mode")
    manager = TrainingRunManager(request.app.state.db)
    preflight = manager.training_start_preflight(
        str(training_root),
        payload.max_files,
        exclude_holdout_manifest=exclude_holdout_manifest,
    )
    if not preflight.get("allowed"):
        raise HTTPException(status_code=409, detail=training_preflight_message(preflight))
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")
    if not payload.resume and not payload.resume_run_id:
        with request.app.state.db.connect() as conn:
            active = conn.execute(
                """
                SELECT id
                FROM training_run
                WHERE status IN ('pending', 'running', 'paused')
                ORDER BY started_at DESC
                LIMIT 1
                """
            ).fetchone()
        if active is not None:
            raise HTTPException(status_code=409, detail=f"training already active: {active['id']}")

    def run(status: Any) -> None:
        status.message = "training"
        summary = train_from_labeled_folders(
            training_root,
            max_files=payload.max_files,
            assign_mode=payload.assign_mode,
            eps=payload.eps,
            min_samples=payload.min_samples,
            min_quality=payload.min_quality,
            frame_interval=payload.frame_interval,
            progress_interval=payload.progress_interval,
            export_index=payload.export_index,
            resume=payload.resume,
            resume_run_id=payload.resume_run_id,
            apply_labels=payload.apply_labels,
            exclude_holdout_manifest=exclude_holdout_manifest,
        )
        status.total = summary.total_files
        status.completed = summary.total_files
        status.message = f"training completed: {summary.run_id}"

    task = request.app.state.tasks.submit("labeled-train", root, run)
    return task.snapshot()


@router.get("/training/runs/{run_id}")
def get_training_run(request: Request, run_id: str) -> dict[str, Any]:
    with request.app.state.db.connect() as conn:
        row = conn.execute("SELECT * FROM training_run WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="training run not found")
    return {"run": _training_run_payload(row)}


@router.get("/training/runs/{run_id}/events")
def list_training_events(request: Request, run_id: str, limit: int = 30) -> dict[str, Any]:
    limit = max(1, min(200, int(limit)))
    with request.app.state.db.connect() as conn:
        run_exists = conn.execute("SELECT 1 FROM training_run WHERE id = ?", (run_id,)).fetchone()
        if run_exists is None:
            raise HTTPException(status_code=404, detail="training run not found")
        rows = conn.execute(
            """
            SELECT *
            FROM training_event
            WHERE run_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (run_id, limit),
        ).fetchall()
    return {"events": [_training_event_payload(row) for row in rows]}


@router.get("/training/runs/{run_id}/samples")
def list_training_samples(request: Request, run_id: str, decision: str = "", limit: int = 100) -> dict[str, Any]:
    limit = max(1, min(1000, int(limit)))
    params: list[Any] = [run_id]
    where = "WHERE run_id = ?"
    if decision.strip():
        where += " AND decision = ?"
        params.append(decision.strip())
    params.append(limit)
    with request.app.state.db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT *
            FROM training_sample
            {where}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        run_exists = conn.execute("SELECT 1 FROM training_run WHERE id = ?", (run_id,)).fetchone()
        if run_exists is None:
            raise HTTPException(status_code=404, detail="training run not found")
        summary = _training_sample_summary(conn, run_id)
    return {"samples": [_training_sample_payload(row) for row in rows], "summary": summary}


@router.get("/training/runs/{run_id}/log")
def training_run_log_tail(request: Request, run_id: str, lines: int = 80) -> dict[str, Any]:
    manager = TrainingRunManager(request.app.state.db)
    try:
        return {"log": manager.training_log_tail(run_id, lines=lines)}
    except ValueError as exc:
        message = str(exc)
        if "not found" in message:
            raise HTTPException(status_code=404, detail=message) from exc
        raise HTTPException(status_code=400, detail=message) from exc


@router.post("/training/runs/{run_id}/pause")
def pause_training_run(request: Request, run_id: str) -> dict[str, Any]:
    manager = TrainingRunManager(request.app.state.db)
    row = manager.get_run_row(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="training run not found")
    _assert_training_transition(row, "pause", PAUSABLE_STATUSES)
    backup = backup_before_mutation(request.app.state.db, "pause_training")
    try:
        manager.pause_run(run_id)
    except TrainingRunTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "run": _training_run_payload(manager.get_run_row(run_id)), "backup": backup}


@router.post("/training/runs/{run_id}/resume")
def resume_training_run(request: Request, run_id: str) -> dict[str, Any]:
    manager = TrainingRunManager(request.app.state.db)
    row = manager.get_run_row(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="training run not found")
    _assert_training_transition(row, "resume", RESUME_ALLOWED_STATUSES)
    backup = backup_before_mutation(request.app.state.db, "resume_training")
    try:
        manager.resume_run(run_id)
    except TrainingRunTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "run": _training_run_payload(manager.get_run_row(run_id)), "backup": backup}


@router.post("/training/runs/{run_id}/cancel")
def cancel_training_run(request: Request, run_id: str) -> dict[str, Any]:
    manager = TrainingRunManager(request.app.state.db)
    row = manager.get_run_row(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="training run not found")
    _assert_training_transition(row, "cancel", CANCELLABLE_STATUSES)
    backup = backup_before_mutation(request.app.state.db, "cancel_training")
    try:
        manager.cancel_run(run_id)
    except TrainingRunTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "run": _training_run_payload(manager.get_run_row(run_id)), "backup": backup}


@router.get("/evaluation/reports")
def list_evaluation_reports() -> dict[str, Any]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in sorted(_iter_evaluation_report_files(), key=lambda item: item.stat().st_mtime, reverse=True):
        report_summary: dict[str, Any] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            report_summary = _evaluation_report_summary(data) if isinstance(data, dict) else {}
        except Exception:
            report_summary = {}
        reports.append(
            {
                "name": path.name,
                "ref": _export_relative_ref(path),
                "path": str(path),
                "size": path.stat().st_size,
                "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                **report_summary,
            }
        )
    return {"reports": reports}


@router.get("/evaluation/holdouts")
def list_holdout_manifests() -> dict[str, Any]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in sorted(_iter_holdout_manifest_files(), key=lambda item: item.stat().st_mtime, reverse=True):
        summary: dict[str, Any] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            summary = _holdout_manifest_summary(data) if isinstance(data, dict) else {}
        except Exception:
            summary = {}
        reports.append(
            {
                "name": path.name,
                "path": str(path),
                "size": path.stat().st_size,
                "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                **summary,
            }
        )
    return {"holdouts": reports}


@router.post("/evaluation/holdout")
def create_holdout(payload: HoldoutCreateRequest) -> dict[str, Any]:
    root = payload.root.strip()
    if not root:
        raise HTTPException(status_code=400, detail="root required")
    target = Path(root).expanduser()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail="holdout root must be an existing directory")
    if payload.ratio < 0 or payload.ratio > 1:
        raise HTTPException(status_code=400, detail="ratio must be between 0 and 1")
    result = create_holdout_manifest(
        target,
        output_dir=EXPORT_DIR,
        max_files=payload.max_files,
        source_max_files=payload.source_max_files,
        ratio=payload.ratio,
        per_person=payload.per_person,
        min_files_per_person=payload.min_files_per_person,
        seed=payload.seed,
    )
    return {"ok": True, **result}


@router.get("/evaluation/calibrations")
def list_calibration_reports() -> dict[str, Any]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in sorted(_iter_calibration_report_files(), key=lambda item: item.stat().st_mtime, reverse=True):
        report_summary: dict[str, Any] = {}
        usable_evidence = False
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            report_summary = _calibration_report_summary(data) if isinstance(data, dict) else {}
            usable_evidence = _quality_report_has_usable_evidence(data) if isinstance(data, dict) else False
        except Exception:
            report_summary = {}
        reports.append(
            {
                "name": path.name,
                "path": str(path),
                "size": path.stat().st_size,
                "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                "usable_evidence": usable_evidence,
                **report_summary,
            }
        )
    return {"reports": reports}


@router.get("/evaluation/calibrations/{name}")
def get_calibration_report(name: str) -> dict[str, Any]:
    path = _calibration_report_path(name)
    return json.loads(path.read_text(encoding="utf-8-sig"))


@router.get("/evaluation/comparisons")
def list_evaluation_comparisons() -> dict[str, Any]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in sorted(_iter_evaluation_comparison_files(), key=lambda item: item.stat().st_mtime, reverse=True):
        report_summary: dict[str, Any] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            report_summary = _evaluation_comparison_summary(data) if isinstance(data, dict) else {}
        except Exception:
            report_summary = {}
        reports.append(
            {
                "name": path.name,
                "ref": _export_relative_ref(path),
                "path": str(path),
                "size": path.stat().st_size,
                "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                **report_summary,
            }
        )
    return {"reports": reports}


@router.get("/evaluation/comparisons/{name}")
def get_evaluation_comparison(name: str) -> dict[str, Any]:
    path = _evaluation_comparison_path(name)
    return json.loads(path.read_text(encoding="utf-8-sig"))


@router.get("/evaluation/reports/{name}")
def get_evaluation_report(name: str) -> dict[str, Any]:
    path = _evaluation_report_path(name)
    return json.loads(path.read_text(encoding="utf-8-sig"))


@router.post("/evaluation/compare")
def compare_evaluations(payload: EvaluationCompareRequest) -> dict[str, Any]:
    baseline_path = _evaluation_report_path(payload.baseline)
    candidate_path = _evaluation_report_path(payload.candidate)
    if baseline_path == candidate_path:
        raise HTTPException(status_code=400, detail="baseline and candidate must be different reports")
    return compare_evaluation_reports(baseline_path, candidate_path, output_dir=EXPORT_DIR)


def _evaluation_report_summary(data: dict[str, Any]) -> dict[str, Any]:
    confusions = data.get("confusions", [])
    low_quality_samples = data.get("low_quality_samples", [])
    too_few_samples = data.get("too_few_samples", [])
    action_items = data.get("action_items", [])
    return {
        "summary": data.get("summary", {}),
        "quality_gate": data.get("quality_gate", {}),
        "evaluation_mode": data.get("evaluation_mode"),
        "holdout": data.get("holdout"),
        "evaluation_root": data.get("evaluation_root"),
        "index_dir": data.get("index_dir"),
        "index_model_version": data.get("index_model_version"),
        "index_model_type": data.get("index_model_type"),
        "index_created_at": data.get("index_created_at"),
        "index_source_run_id": data.get("index_source_run_id"),
        "index_source_run": data.get("index_source_run"),
        "face_engine": data.get("face_engine"),
        "holdout_provenance": data.get("holdout_provenance"),
        "threshold": data.get("threshold"),
        "margin": data.get("margin"),
        "confusion_count": len(confusions) if isinstance(confusions, list) else 0,
        "top_confusions": confusions[:3] if isinstance(confusions, list) else [],
        "low_quality_count": len(low_quality_samples) if isinstance(low_quality_samples, list) else 0,
        "too_few_sample_count": len(too_few_samples) if isinstance(too_few_samples, list) else 0,
        "action_item_count": len(action_items) if isinstance(action_items, list) else 0,
        "top_action_items": action_items[:3] if isinstance(action_items, list) else [],
    }


def _evaluation_comparison_summary(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": data.get("format"),
        "version": data.get("version"),
        "created_at": data.get("created_at"),
        "report_path": data.get("report_path"),
        "baseline_report": data.get("baseline_report"),
        "candidate_report": data.get("candidate_report"),
        "baseline_model": data.get("baseline_model", {}),
        "candidate_model": data.get("candidate_model", {}),
        "metrics": data.get("metrics", {}),
        "verdict": data.get("verdict"),
        "action_items": data.get("action_items", [])[:6] if isinstance(data.get("action_items"), list) else [],
        "baseline_summary": data.get("baseline_summary", {}),
        "candidate_summary": data.get("candidate_summary", {}),
    }


def _calibration_report_summary(data: dict[str, Any]) -> dict[str, Any]:
    low_quality_samples = data.get("low_quality_samples", [])
    too_few_samples = data.get("too_few_samples", [])
    suggested_person_thresholds = data.get("suggested_person_thresholds", {})
    hard_negative_thresholds = data.get("hard_negative_thresholds", [])
    grid_results = data.get("grid_results", [])
    action_items = data.get("action_items", [])
    return {
        "summary": data.get("summary", {}),
        "recommended": data.get("recommended", {}),
        "current_index": data.get("current_index", {}),
        "hard_negative_candidate": data.get("hard_negative_candidate"),
        "safety_candidate": data.get("safety_candidate"),
        "minimum_risk_candidate": data.get("minimum_risk_candidate"),
        "grid_summary": data.get("grid_summary", {}),
        "quality_gate": data.get("quality_gate", {}),
        "evaluation_mode": data.get("evaluation_mode"),
        "holdout": data.get("holdout"),
        "evaluation_root": data.get("evaluation_root"),
        "index_dir": data.get("index_dir"),
        "index_model_version": data.get("index_model_version"),
        "index_model_type": data.get("index_model_type"),
        "index_created_at": data.get("index_created_at"),
        "index_source_run_id": data.get("index_source_run_id"),
        "index_source_run": data.get("index_source_run"),
        "face_engine": data.get("face_engine"),
        "holdout_provenance": data.get("holdout_provenance"),
        "default_threshold": data.get("default_threshold"),
        "default_margin": data.get("default_margin"),
        "grid_result_count": len(grid_results) if isinstance(grid_results, list) else 0,
        "low_quality_count": len(low_quality_samples) if isinstance(low_quality_samples, list) else 0,
        "too_few_sample_count": len(too_few_samples) if isinstance(too_few_samples, list) else 0,
        "suggested_person_threshold_count": len(suggested_person_thresholds) if isinstance(suggested_person_thresholds, (dict, list)) else 0,
        "hard_negative_threshold_count": len(hard_negative_thresholds) if isinstance(hard_negative_thresholds, list) else 0,
        "action_item_count": len(action_items) if isinstance(action_items, list) else 0,
        "top_action_items": action_items[:3] if isinstance(action_items, list) else [],
    }


def _quality_report_has_usable_evidence(data: dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False
    engine = data.get("face_engine") if isinstance(data.get("face_engine"), dict) else {}
    if engine and engine.get("available") is False:
        return False
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    recommended = data.get("recommended") if isinstance(data.get("recommended"), dict) else {}
    evaluated = int(summary.get("evaluated") or recommended.get("evaluated") or 0)
    return evaluated > 0


def _holdout_manifest_summary(data: dict[str, Any]) -> dict[str, Any]:
    config = data.get("config", {}) if isinstance(data.get("config"), dict) else {}
    labels = data.get("labels", [])
    selected_label_count = data.get("selected_label_count")
    if selected_label_count is None and isinstance(labels, list):
        selected_label_count = sum(
            1
            for label in labels
            if isinstance(label, dict) and int(label.get("selected_count") or 0) > 0
        )
    return {
        "format": data.get("format"),
        "source_root": data.get("source_root"),
        "selected_files": data.get("selected_files"),
        "label_count": data.get("label_count"),
        "selected_label_count": selected_label_count,
        "pre_limit_selected_files": data.get("pre_limit_selected_files"),
        "selection_limit_applied": data.get("selection_limit_applied"),
        "total_supported_files": data.get("total_supported_files"),
        "unsupported_files": data.get("unsupported_files"),
        "max_files": config.get("max_files"),
        "max_files_applies_to": config.get("max_files_applies_to"),
        "source_max_files": config.get("source_max_files"),
        "ratio": config.get("ratio"),
        "per_person": config.get("per_person"),
        "seed": config.get("seed"),
    }


@router.post("/evaluation/calibrate")
def start_calibration(request: Request, payload: EvaluationCalibrationRequest) -> dict[str, Any]:
    root = payload.root.strip()
    holdout_manifest = Path(payload.holdout_manifest).expanduser() if payload.holdout_manifest else None
    if not root and holdout_manifest is None:
        raise HTTPException(status_code=400, detail="root or holdout_manifest required")
    target = Path(root).expanduser() if root else None
    if target is not None and (not target.exists() or not target.is_dir()):
        raise HTTPException(status_code=400, detail="calibration root must be an existing directory")
    if holdout_manifest is not None and (not holdout_manifest.exists() or not holdout_manifest.is_file()):
        raise HTTPException(status_code=400, detail="holdout manifest must be an existing file")
    index_dir = _face_model_index_dir_for_version(payload.model_version)
    model_label = payload.model_version or "current"
    active_task = _active_task_snapshot(
        request,
        BACKGROUND_TASK_KINDS,
    )
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")

    def run(status: Any) -> None:
        status.message = f"calibrating face thresholds with model {model_label}"
        result = calibrate_labeled_folder(
            target,
            index_dir=index_dir,
            output_dir=EXPORT_DIR,
            max_files=payload.max_files,
            thresholds=payload.thresholds,
            margins=payload.margins,
            min_quality=payload.min_quality,
            holdout_manifest=holdout_manifest,
        )
        summary = result.get("summary", {})
        recommended = result.get("recommended", {})
        status.total = int(summary.get("files") or result.get("total_files") or 0)
        status.completed = status.total
        status.message = (
            f"calibration completed: threshold={recommended.get('threshold')}, "
            f"margin={recommended.get('margin')}, accuracy={recommended.get('accuracy')}"
        )

    task_root = str(holdout_manifest) if holdout_manifest is not None else str(target)
    task_metadata = {
        "evaluation_root": str(target) if target is not None else "",
        "holdout_manifest": str(holdout_manifest) if holdout_manifest is not None else "",
        "max_files": payload.max_files,
        "thresholds": payload.thresholds,
        "margins": payload.margins,
        "min_quality": payload.min_quality,
        "model_version": payload.model_version,
    }
    task = request.app.state.tasks.submit("face-calibration", task_root, run, metadata=task_metadata)
    return task.snapshot()


def _export_relative_ref(path: Path) -> str:
    try:
        return path.resolve().relative_to(EXPORT_DIR.resolve()).as_posix()
    except ValueError:
        return path.name


def _is_timestamped_evaluation_report_name(name: str) -> bool:
    if not name.startswith("evaluation_") or name.startswith("evaluation_compare_") or not name.endswith(".json"):
        return False
    suffix = name[len("evaluation_") : -len(".json")]
    return len(suffix) >= 8 and suffix[:8].isdigit()


def _is_timestamped_evaluation_comparison_name(name: str) -> bool:
    if not name.startswith("evaluation_compare_") or not name.endswith(".json"):
        return False
    suffix = name[len("evaluation_compare_") : -len(".json")]
    return len(suffix) >= 8 and suffix[:8].isdigit()


def _evaluation_report_path(name: str) -> Path:
    value = (name or "").strip().replace("\\", "/")
    if not value or value.startswith("/") or ":" in value:
        raise HTTPException(status_code=400, detail="invalid report name")
    relative = Path(value)
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise HTTPException(status_code=400, detail="invalid report name")
    if relative.name != relative.parts[-1] or not _is_timestamped_evaluation_report_name(relative.name):
        raise HTTPException(status_code=400, detail="invalid report name")
    path = (EXPORT_DIR / relative).resolve()
    try:
        path.relative_to(EXPORT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid report name") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="evaluation report not found")
    return path


def _evaluation_comparison_path(name: str) -> Path:
    value = (name or "").strip().replace("\\", "/")
    if not value or value.startswith("/") or ":" in value:
        raise HTTPException(status_code=400, detail="invalid comparison report name")
    relative = Path(value)
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise HTTPException(status_code=400, detail="invalid comparison report name")
    if relative.name != relative.parts[-1] or not _is_timestamped_evaluation_comparison_name(relative.name):
        raise HTTPException(status_code=400, detail="invalid comparison report name")
    path = (EXPORT_DIR / relative).resolve()
    try:
        path.relative_to(EXPORT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid comparison report name") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="evaluation comparison report not found")
    return path


def _calibration_report_path(name: str) -> Path:
    if Path(name).name != name or not name.startswith("calibration_") or not name.endswith(".json"):
        raise HTTPException(status_code=400, detail="invalid calibration report name")
    path = EXPORT_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="calibration report not found")
    return path


def _face_model_index_dir_for_version(model_version: str | None) -> Path:
    value = (model_version or "").strip()
    if not value or value == "current":
        return FACE_MODEL_DIR
    if Path(value).name != value:
        raise HTTPException(status_code=400, detail="invalid model version")
    target = FACE_MODEL_DIR / "versions" / value
    if not (target / INDEX_FILE).exists() or not (target / MANIFEST_FILE).exists():
        raise HTTPException(status_code=404, detail="model version not found")
    return target


def _iter_evaluation_report_files() -> list[Path]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    return [
        path
        for path in EXPORT_DIR.rglob("evaluation_*.json")
        if _is_timestamped_evaluation_report_name(path.name)
    ]


def _iter_evaluation_comparison_files() -> list[Path]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    return [
        path
        for path in EXPORT_DIR.glob("evaluation_compare_*.json")
        if _is_timestamped_evaluation_comparison_name(path.name)
    ]


def _iter_calibration_report_files() -> list[Path]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    return list(EXPORT_DIR.glob("calibration_*.json"))


def _iter_holdout_manifest_files() -> list[Path]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    return list(EXPORT_DIR.glob("holdout_*.json"))


@router.post("/evaluation/start")
def start_evaluation(request: Request, payload: EvaluationStartRequest) -> dict[str, Any]:
    root = payload.root.strip()
    holdout_manifest = Path(payload.holdout_manifest).expanduser() if payload.holdout_manifest else None
    if not root and holdout_manifest is None:
        raise HTTPException(status_code=400, detail="root or holdout_manifest required")
    target = Path(root).expanduser() if root else None
    if target is not None and (not target.exists() or not target.is_dir()):
        raise HTTPException(status_code=400, detail="evaluation root must be an existing directory")
    if holdout_manifest is not None and (not holdout_manifest.exists() or not holdout_manifest.is_file()):
        raise HTTPException(status_code=400, detail="holdout manifest must be an existing file")
    index_dir = _face_model_index_dir_for_version(payload.model_version)
    model_label = payload.model_version or "current"
    active_task = _active_task_snapshot(
        request,
        BACKGROUND_TASK_KINDS,
    )
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")

    def run(status: Any) -> None:
        status.message = f"evaluating face model {model_label}"
        result = evaluate_labeled_folder(
            target,
            index_dir=index_dir,
            output_dir=EXPORT_DIR,
            max_files=payload.max_files,
            threshold=payload.threshold,
            min_quality=payload.min_quality,
            holdout_manifest=holdout_manifest,
        )
        summary = result.get("summary", {})
        status.total = int(result.get("total_files") or summary.get("files") or 0)
        status.completed = status.total
        status.message = (
            f"evaluation completed: accuracy={summary.get('accuracy')}, "
            f"unknown={summary.get('unknown_rate')}, wrong={summary.get('misidentify_rate')}"
        )

    task_root = str(holdout_manifest) if holdout_manifest is not None else str(target)
    task_metadata = {
        "evaluation_root": str(target) if target is not None else "",
        "holdout_manifest": str(holdout_manifest) if holdout_manifest is not None else "",
        "max_files": payload.max_files,
        "threshold": payload.threshold,
        "min_quality": payload.min_quality,
        "model_version": payload.model_version,
    }
    task = request.app.state.tasks.submit("face-evaluation", task_root, run, metadata=task_metadata)
    return task.snapshot()


@router.get("/tasks/{task_id}")
def get_task(request: Request, task_id: str) -> dict[str, Any]:
    task = request.app.state.tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task


@router.post("/tasks/{task_id}/pause")
def pause_task(request: Request, task_id: str) -> dict[str, Any]:
    task = request.app.state.tasks.pause(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task


@router.post("/tasks/{task_id}/resume")
def resume_task(request: Request, task_id: str) -> dict[str, Any]:
    task = request.app.state.tasks.resume(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task


@router.post("/tasks/{task_id}/cancel")
def cancel_task(request: Request, task_id: str) -> dict[str, Any]:
    task = request.app.state.tasks.cancel(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task


@router.post("/tasks/{task_id}/retry")
def retry_task(request: Request, task_id: str) -> dict[str, Any]:
    task = request.app.state.tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    if task["kind"] in {"scan", "auto-scan"} and task.get("root") == "media libraries":
        return scan_enabled_libraries(request, LibraryScanRequest(only_new=False, recluster=True))
    if task["kind"] == "scan" and task.get("root"):
        return start_scan(request, ScanRequest(root=task["root"]))
    if task["kind"] == "library-scan":
        return scan_enabled_libraries(request, LibraryScanRequest(only_new=False, recluster=True))
    if task["kind"] == "cluster":
        return recluster(request)
    if task["kind"] == "face-evaluation" and task.get("root"):
        return start_evaluation(request, _retry_evaluation_request(task))
    if task["kind"] == "face-calibration" and task.get("root"):
        return start_calibration(request, _retry_calibration_request(task))
    if task["kind"] == "face-model-export":
        return export_face_model(request, _retry_face_model_export_request(task))
    raise HTTPException(status_code=400, detail="task cannot be retried")


@router.get("/events")
async def events(request: Request) -> StreamingResponse:
    async def stream() -> Any:
        while True:
            if await request.is_disconnected():
                break
            latest = request.app.state.tasks.latest()
            yield f"data: {json.dumps({'latest': latest}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.get("/clusters")
def list_clusters(request: Request, q: str = "") -> dict[str, Any]:
    db = request.app.state.db
    like = f"%{q.strip()}%"
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                cluster.id,
                cluster.name,
                cluster.kind,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                cluster.confirmed_at,
                cluster.created_at,
                cluster.cover_face_id,
                COUNT(face.id) AS face_count,
                SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                AVG(face.quality_score) AS avg_quality
            FROM cluster
            LEFT JOIN face ON face.cluster_id = cluster.id
            LEFT JOIN media ON media.id = face.media_id
            WHERE (? = '%%' OR cluster.name LIKE ?)
            GROUP BY cluster.id
            HAVING face_count > 0 OR cluster.kind != 'auto'
            ORDER BY face_count DESC, cluster.id ASC
            """,
            (like, like),
        ).fetchall()
        unclassified = conn.execute(
            """
            SELECT
                COUNT(face.id) AS face_count,
                SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                AVG(face.quality_score) AS avg_quality,
                (SELECT id FROM face WHERE cluster_id IS NULL ORDER BY quality_score DESC LIMIT 1) AS cover_face_id
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE face.cluster_id IS NULL
            """
        ).fetchone()
    clusters = [
        {
            "id": "unclassified",
            "name": "未分类",
            "kind": "system",
            "review_status": "system",
            "confirmed_at": None,
            "face_count": int(unclassified["face_count"] or 0),
            "image_count": int(unclassified["image_count"] or 0),
            "video_count": int(unclassified["video_count"] or 0),
            "avg_quality": unclassified["avg_quality"],
            "created_at": None,
            "cover_face_id": unclassified["cover_face_id"],
            "cover_url": f"/api/faces/{unclassified['cover_face_id']}/thumbnail" if unclassified["cover_face_id"] else None,
        }
    ]
    clusters.extend(
        {
            "id": int(row["id"]),
            "name": row["name"],
            "kind": row["kind"],
            "review_status": row["review_status"],
            "confirmed_at": row["confirmed_at"],
            "face_count": int(row["face_count"] or 0),
            "image_count": int(row["image_count"] or 0),
            "video_count": int(row["video_count"] or 0),
            "avg_quality": row["avg_quality"],
            "created_at": row["created_at"],
            "cover_face_id": row["cover_face_id"],
            "cover_url": f"/api/faces/{row['cover_face_id']}/thumbnail" if row["cover_face_id"] else None,
        }
        for row in rows
    )
    return {"clusters": clusters}


@router.get("/clusters/{cluster_id}/detail")
def cluster_detail(request: Request, cluster_id: str) -> dict[str, Any]:
    where_sql, params = _cluster_filter(cluster_id)
    db = request.app.state.db
    with db.connect() as conn:
        summary = conn.execute(
            f"""
            SELECT
                COUNT(face.id) AS face_count,
                COUNT(DISTINCT media.id) AS media_count,
                SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                MIN(media.mtime_ns) AS first_mtime_ns,
                MAX(media.mtime_ns) AS last_mtime_ns,
                AVG(face.quality_score) AS avg_quality
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE {where_sql}
            """,
            params,
        ).fetchone()
        rows = conn.execute(
            f"""
            SELECT
                media.id,
                media.path,
                media.type,
                media.duration,
                media.mtime_ns,
                COUNT(face.id) AS face_count,
                MIN(face.frame_ts) AS first_ts
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE {where_sql}
            GROUP BY media.id
            ORDER BY face_count DESC
            LIMIT 200
            """,
            params,
        ).fetchall()
    directory_counts: dict[str, int] = {}
    videos = []
    for row in rows:
        parent = str(Path(row["path"]).parent)
        directory_counts[parent] = directory_counts.get(parent, 0) + int(row["face_count"] or 0)
        if row["type"] == "video":
            first_ts = float(row["first_ts"] or 0)
            videos.append(
                {
                    "media_id": int(row["id"]),
                    "path": row["path"],
                    "filename": Path(row["path"]).name,
                    "face_count": int(row["face_count"] or 0),
                    "duration": row["duration"],
                    "first_ts": first_ts,
                    "frame_url": f"/api/media/{int(row['id'])}/frame?ts={first_ts:.2f}",
                }
            )
    directories = [
        {"path": path, "face_count": count}
        for path, count in sorted(directory_counts.items(), key=lambda item: item[1], reverse=True)[:6]
    ]
    return {
        "summary": dict(summary) if summary else {},
        "directories": directories,
        "videos": videos[:8],
    }


@router.get("/clusters/{cluster_id}/similar")
def similar_clusters(
    request: Request,
    cluster_id: int,
    limit: int = 6,
    samples_per_cluster: int = 12,
    min_similarity: float = 0.42,
) -> dict[str, Any]:
    limit = max(1, min(20, limit))
    samples_per_cluster = max(3, min(48, samples_per_cluster))
    min_similarity = max(-1.0, min(1.0, float(min_similarity)))
    db = request.app.state.db
    if db.get_cluster(cluster_id) is None:
        raise HTTPException(status_code=404, detail="cluster not found")
    with db.connect() as conn:
        target_paths = [
            row["embedding_path"]
            for row in conn.execute(
                """
                SELECT embedding_path
                FROM face
                WHERE cluster_id = ?
                  AND embedding_path IS NOT NULL
                ORDER BY quality_score DESC, id ASC
                LIMIT ?
                """,
                (cluster_id, samples_per_cluster),
            ).fetchall()
        ]
        rows = conn.execute(
            """
            WITH ranked_faces AS (
                SELECT
                    face.cluster_id,
                    face.embedding_path,
                    ROW_NUMBER() OVER (
                        PARTITION BY face.cluster_id
                        ORDER BY face.quality_score DESC, face.id ASC
                    ) AS rn
                FROM face
                WHERE face.cluster_id IS NOT NULL
                  AND face.cluster_id != ?
                  AND face.embedding_path IS NOT NULL
            ),
            stats AS (
                SELECT
                    cluster.id,
                    cluster.name,
                    cluster.cover_face_id,
                    cluster.kind AS kind,
                    COALESCE(cluster.review_status, 'pending') AS review_status,
                    COUNT(face.id) AS face_count,
                    SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
                    COUNT(DISTINCT CASE WHEN media.type = 'video' THEN media.id END) AS video_count,
                    AVG(face.quality_score) AS avg_quality
                FROM cluster
                JOIN face ON face.cluster_id = cluster.id
                JOIN media ON media.id = face.media_id
                WHERE cluster.id != ?
                GROUP BY cluster.id
            )
            SELECT
                stats.*,
                ranked_faces.embedding_path
            FROM stats
            JOIN ranked_faces ON ranked_faces.cluster_id = stats.id
            WHERE ranked_faces.rn <= ?
            ORDER BY stats.face_count DESC, stats.id ASC
            """,
            (cluster_id, cluster_id, samples_per_cluster),
        ).fetchall()
    embeddings = request.app.state.embeddings
    target_centroid = _embedding_centroid(embeddings, target_paths)
    if target_centroid is None:
        return {"cluster_id": cluster_id, "clusters": []}

    paths_by_cluster: dict[int, list[str]] = defaultdict(list)
    meta_by_cluster: dict[int, Any] = {}
    for row in rows:
        candidate_id = int(row["id"])
        paths_by_cluster[candidate_id].append(row["embedding_path"])
        meta_by_cluster[candidate_id] = row

    candidates = []
    for candidate_id, paths in paths_by_cluster.items():
        centroid = _embedding_centroid(embeddings, paths)
        if centroid is None:
            continue
        similarity = float(target_centroid @ centroid)
        if similarity < min_similarity:
            continue
        row = meta_by_cluster[candidate_id]
        candidates.append(
            {
                "id": candidate_id,
                "name": row["name"],
                "kind": row["kind"] or "auto",
                "face_count": int(row["face_count"] or 0),
                "image_count": int(row["image_count"] or 0),
                "video_count": int(row["video_count"] or 0),
                "avg_quality": row["avg_quality"],
                "review_status": row["review_status"],
                "similarity": similarity,
                "sample_count": len(paths),
                "cover_url": f"/api/faces/{row['cover_face_id']}/thumbnail" if row["cover_face_id"] else None,
            }
        )
    candidates.sort(key=lambda item: (item["similarity"], item["face_count"]), reverse=True)
    return {"cluster_id": cluster_id, "clusters": candidates[:limit]}


@router.get("/clusters/{cluster_id}/faces")
def list_faces(
    request: Request,
    cluster_id: str,
    page: int = 1,
    per_page: int = 80,
    q: str = "",
    quality: str = "all",
) -> dict[str, Any]:
    page = max(1, page)
    per_page = min(200, max(1, per_page))
    offset = (page - 1) * per_page
    search = f"%{q.strip()}%"
    db = request.app.state.db

    base_where, params = _cluster_filter(cluster_id)
    where = [base_where]
    if q.strip():
        where.append("(media.path LIKE ? OR media.path LIKE ?)")
        params.extend([search, search])
    if quality == "low":
        where.append("face.quality_score < 0.55")
        if cluster_id == "all":
            where.append(
                """
                (
                    face.cluster_id IS NULL
                    OR face.cluster_id IN (
                        SELECT id FROM cluster WHERE COALESCE(review_status, 'pending') != 'confirmed'
                    )
                )
                """
            )
    elif quality == "high":
        where.append("face.quality_score >= 0.72")
        if cluster_id == "all":
            where.append(
                """
                (
                    face.cluster_id IS NULL
                    OR face.cluster_id IN (
                        SELECT id FROM cluster WHERE COALESCE(review_status, 'pending') != 'confirmed'
                    )
                )
                """
            )
    elif quality == "mixed":
        where.append(
            """
            face.cluster_id IN (
                SELECT face.cluster_id
                FROM face
                JOIN cluster ON cluster.id = face.cluster_id
                WHERE face.cluster_id IS NOT NULL
                  AND COALESCE(cluster.review_status, 'pending') != 'confirmed'
                GROUP BY face.cluster_id
                HAVING COUNT(*) >= 10 AND (AVG(quality_score) < 0.84 OR MIN(quality_score) < 0.55)
            )
            """
        )
    elif quality == "confirmed":
        where.append(
            """
            face.cluster_id IN (
                SELECT id FROM cluster WHERE COALESCE(review_status, 'pending') = 'confirmed'
            )
            """
        )
    where_sql = " AND ".join(where)

    with db.connect() as conn:
        total = conn.execute(
            f"""
            SELECT COUNT(*) AS n
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE {where_sql}
            """,
            params,
        ).fetchone()["n"]
        rows = conn.execute(
            f"""
            SELECT
                face.*,
                media.path,
                media.type AS media_type,
                media.thumbnail_path,
                media.width,
                media.height,
                media.duration,
                cluster.name AS cluster_name
            FROM face
            JOIN media ON media.id = face.media_id
            LEFT JOIN cluster ON cluster.id = face.cluster_id
            WHERE {where_sql}
            ORDER BY face.quality_score DESC, face.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, per_page, offset],
        ).fetchall()
        media_faces_by_face: dict[int, list[dict[str, Any]]] = {}
        media_ids = sorted({int(row["media_id"]) for row in rows})
        if media_ids:
            placeholders = ",".join(["?"] * len(media_ids))
            sibling_rows = conn.execute(
                f"""
                SELECT
                    face.id,
                    face.media_id,
                    face.bbox,
                    face.cluster_id,
                    face.quality_score,
                    face.frame_ts,
                    media.type AS media_type,
                    cluster.name AS cluster_name
                FROM face
                JOIN media ON media.id = face.media_id
                LEFT JOIN cluster ON cluster.id = face.cluster_id
                WHERE face.media_id IN ({placeholders})
                ORDER BY face.quality_score DESC, face.id ASC
                """,
                media_ids,
            ).fetchall()
            grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for sibling in sibling_rows:
                grouped[int(sibling["media_id"])].append(
                    {
                        "id": int(sibling["id"]),
                        "bbox": json.loads(sibling["bbox"]),
                        "cluster_id": sibling["cluster_id"],
                        "cluster_name": sibling["cluster_name"] or "未分类",
                        "quality_score": sibling["quality_score"],
                        "frame_ts": sibling["frame_ts"],
                    }
                )
            for row in rows:
                face_id = int(row["id"])
                current_ts = float(row["frame_ts"] or 0)
                if row["media_type"] == "video":
                    items = [
                        item
                        for item in grouped.get(int(row["media_id"]), [])
                        if abs(float(item["frame_ts"] or 0) - current_ts) <= 0.05
                    ]
                else:
                    items = grouped.get(int(row["media_id"]), [])
                media_faces_by_face[face_id] = items
    return {"faces": [_face_payload(row, media_faces_by_face) for row in rows], "total": int(total), "page": page, "per_page": per_page}


@router.get("/media/{media_id}/thumbnail")
def media_thumbnail(request: Request, media_id: int) -> FileResponse:
    media = request.app.state.db.get_media(media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="media not found")
    path = resolve_project_path(media["thumbnail_path"])
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="thumbnail not found")
    return FileResponse(path)


@router.get("/media/{media_id}/frame")
def media_video_frame(request: Request, media_id: int, ts: float = 0.0) -> FileResponse:
    media = request.app.state.db.get_media(media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="media not found")
    if media["type"] != "video":
        raise HTTPException(status_code=400, detail="media is not a video")
    path_text = request.app.state.thumbnails.ensure_video_frame(
        Path(media["path"]),
        int(media["mtime_ns"]),
        max(0.0, float(ts or 0)),
    )
    path = resolve_project_path(path_text)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="video frame not found")
    return FileResponse(path)


@router.get("/faces/{face_id}/thumbnail")
def face_thumbnail(request: Request, face_id: int) -> FileResponse:
    db = request.app.state.db
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT face.*, media.path, media.type AS media_type, media.mtime_ns
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE face.id = ?
            """,
            (face_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="face not found")
    path_text = request.app.state.thumbnails.ensure_face_thumbnail(
        Path(row["path"]),
        row["media_type"],
        int(row["mtime_ns"]),
        face_id,
        json.loads(row["bbox"]),
        float(row["frame_ts"] or 0),
    )
    path = resolve_project_path(path_text)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="face thumbnail not found")
    return FileResponse(path)


@router.post("/faces/move")
def move_faces(request: Request, payload: MoveFacesRequest) -> dict[str, Any]:
    if not payload.face_ids:
        raise HTTPException(status_code=400, detail="face_ids required")
    db = request.app.state.db
    before = db.get_face_cluster_state(payload.face_ids)
    target_cluster_id = payload.target_cluster_id
    target_name: str | None = None
    if payload.create_new:
        backup = backup_before_mutation(db, "move_faces", mode="async")
        name = (payload.new_name or "").strip() or db.next_person_name()
        target_cluster_id = db.ensure_cluster(name, kind="user")
        target_name = name
    elif target_cluster_id is not None:
        row = db.get_cluster(target_cluster_id)
        if row is None:
            raise HTTPException(status_code=404, detail="target cluster not found")
        backup = backup_before_mutation(db, "move_faces", mode="async")
        target_name = row["name"]
    else:
        backup = backup_before_mutation(db, "move_faces", mode="async")
        target_name = "未分类"

    db.set_face_cluster(payload.face_ids, target_cluster_id, user_labeled=True)
    touched = {item["cluster_id"] for item in before.values() if item.get("cluster_id") is not None}
    if target_cluster_id is not None:
        touched.add(target_cluster_id)
    for cluster_id in touched:
        db.update_cluster_cover(int(cluster_id))
    operation_id = db.log_operation(
        "move_faces",
        face_ids=payload.face_ids,
        target_cluster=str(target_cluster_id) if target_cluster_id is not None else None,
        payload={"target_name": target_name, "before": before, "backup_path": backup["path"]},
    )
    db.bump_centroid_generation()
    _invalidate_person_caches(request)
    return {"ok": True, "operation_id": operation_id, "target_cluster_id": target_cluster_id, "target_name": target_name, "backup": backup}


@router.post("/clusters/merge")
def merge_clusters(request: Request, payload: MergeClustersRequest) -> dict[str, Any]:
    source_ids = sorted({int(item) for item in payload.source_cluster_ids if int(item) != payload.target_cluster_id})
    if not source_ids:
        raise HTTPException(status_code=400, detail="source clusters required")
    db = request.app.state.db
    target = db.get_cluster(payload.target_cluster_id)
    if target is None:
        raise HTTPException(status_code=404, detail="target cluster not found")
    for cluster_id in source_ids:
        if db.get_cluster(cluster_id) is None:
            raise HTTPException(status_code=404, detail=f"source cluster not found: {cluster_id}")
    result = _merge_clusters_checked(db, source_ids, int(payload.target_cluster_id))
    _invalidate_person_caches(request)
    return result


def _merge_clusters_checked(
    db: Any,
    source_ids: list[int],
    target_cluster_id: int,
    *,
    operation_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    face_ids = db.face_ids_in_clusters(source_ids)
    before = db.get_face_cluster_state(face_ids)
    backup = backup_before_mutation(db, "merge_clusters", mode="async")
    db.set_face_cluster(face_ids, target_cluster_id, user_labeled=True)
    db.update_cluster_cover(target_cluster_id)
    for cluster_id in source_ids:
        db.update_cluster_cover(cluster_id)
    payload = {
        "before": before,
        "source_cluster_ids": source_ids,
        "target_cluster_id": target_cluster_id,
        "backup_path": backup["path"],
    }
    if operation_payload:
        payload.update(operation_payload)
    operation_id = db.log_operation(
        "merge_clusters",
        face_ids=face_ids,
        source_cluster=",".join(str(item) for item in source_ids),
        target_cluster=str(target_cluster_id),
        payload=payload,
    )
    db.bump_centroid_generation()
    return {"ok": True, "operation_id": operation_id, "moved_faces": len(face_ids), "target_cluster_id": target_cluster_id, "backup": backup}


@router.post("/clusters/{cluster_id}/rename")
def rename_cluster(request: Request, cluster_id: int, payload: RenameClusterRequest) -> dict[str, Any]:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name required")
    db = request.app.state.db
    row = db.get_cluster(cluster_id)
    if row is None:
        raise HTTPException(status_code=404, detail="cluster not found")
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
    backup = backup_before_mutation(db, "rename_cluster", mode="none")
    db.rename_cluster(cluster_id, name, kind="user")
    operation_id = db.log_operation(
        "rename_cluster",
        target_cluster=str(cluster_id),
        payload={"old_name": row["name"], "old_kind": row["kind"], "new_name": name, "backup_path": backup["path"]},
    )
    _invalidate_person_caches(request)
    return {"ok": True, "operation_id": operation_id, "id": cluster_id, "name": name, "backup": backup}


@router.post("/clusters/{cluster_id}/review-status")
def set_cluster_review_status(request: Request, cluster_id: int, payload: ReviewClusterRequest) -> dict[str, Any]:
    status = payload.status.strip().lower()
    if status not in {"pending", "confirmed"}:
        raise HTTPException(status_code=400, detail="status must be pending or confirmed")
    db = request.app.state.db
    row = db.get_cluster(cluster_id)
    if row is None:
        raise HTTPException(status_code=404, detail="cluster not found")
    old_status = row["review_status"] or "pending"
    old_confirmed_at = row["confirmed_at"]
    backup = backup_before_mutation(db, "set_review_status", mode="none")
    db.set_cluster_review_status(cluster_id, status)
    updated = db.get_cluster(cluster_id)
    operation_id = db.log_operation(
        "set_review_status",
        target_cluster=str(cluster_id),
        payload={
            "old": {"review_status": old_status, "confirmed_at": old_confirmed_at},
            "new": {"review_status": updated["review_status"], "confirmed_at": updated["confirmed_at"]},
            "backup_path": backup["path"],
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


@router.get("/backups")
def list_backups() -> dict[str, Any]:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backups = [
        {
            "name": path.name,
            "path": str(path),
            "size": path.stat().st_size,
            "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        }
        for path in sorted(BACKUP_DIR.glob("*.db"), key=lambda item: item.stat().st_mtime, reverse=True)
    ]
    return {"backups": backups}


@router.post("/backup/database")
def backup_database(request: Request) -> dict[str, Any]:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = BACKUP_DIR / f"app-{timestamp}.db"
    request.app.state.db.backup_to(target)
    return {"ok": True, "name": target.name, "path": str(target), "size": target.stat().st_size}


_SNAPSHOT_WORKER = AsyncSnapshotWorker(BACKUP_DIR)


def _invalidate_person_caches(request: Request) -> None:
    for name in ("person_index", "centroid_cache"):
        cache = getattr(request.app.state, name, None)
        invalidate = getattr(cache, "invalidate", None)
        if callable(invalidate):
            try:
                invalidate()
            except Exception:
                pass
    cluster_service = getattr(request.app.state, "cluster_service", None)
    invalidate = getattr(cluster_service, "invalidate_centroid_index", None)
    if callable(invalidate):
        try:
            invalidate()
        except Exception:
            pass


def backup_before_mutation(db: Any, action: str, mode: str = "full") -> dict[str, Any]:
    """Create a safety snapshot according to the tiered backup policy.

    ``full`` is synchronous (used before scans and destructive batch jobs),
    ``async`` returns immediately and copies in the background, and ``none``
    relies on the precise ``user_operation`` undo row.
    """
    if mode == "none":
        return logical_backup(action)
    if mode == "async":
        return _SNAPSHOT_WORKER.schedule(db, action)
    return create_snapshot(db, action, BACKUP_DIR)


@router.get("/face-model/status")
def face_model_status(request: Request) -> dict[str, Any]:
    return build_face_model_status(request.app.state.db, index_dir=FACE_MODEL_DIR)


@router.get("/face-model/readiness")
def face_model_readiness(request: Request) -> dict[str, Any]:
    return build_face_model_readiness(request.app.state.db, index_dir=FACE_MODEL_DIR, export_dir=EXPORT_DIR)


@router.get("/face-model/classification-gate")
def face_model_classification_gate(request: Request, confusion_limit: int = 5) -> dict[str, Any]:
    return classification_quality_gate(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )


@router.get("/face-model/quality-plan")
def face_model_quality_plan(
    request: Request,
    confusion_limit: int = 5,
    include_readiness: bool = False,
    include_repair_queue: bool = True,
) -> dict[str, Any]:
    plan = build_quality_gate_plan(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=max(1, min(20, int(confusion_limit))),
        include_readiness=include_readiness,
    )
    if include_repair_queue:
        repair_queue = build_quality_repair_queue_from_plan(plan)
        plan["repair_queue"] = _compact_quality_repair_queue(repair_queue)
        plan["primary_action"] = plan["repair_queue"].get("primary_action")
        plan["primary_action_source"] = "repair_queue"
    return plan


def _compact_quality_repair_queue(queue: dict[str, Any]) -> dict[str, Any]:
    summary = queue.get("summary") if isinstance(queue.get("summary"), dict) else {}
    return {
        "format": queue.get("format"),
        "version": queue.get("version"),
        "state": queue.get("state"),
        "label": queue.get("label"),
        "safe_for_blind_auto_classification": bool(queue.get("safe_for_blind_auto_classification")),
        "model_version": queue.get("model_version"),
        "step_count": queue.get("step_count"),
        "current_step": queue.get("current_step"),
        "current_step_detail": queue.get("current_step_detail"),
        "summary": summary,
        "primary_action": queue.get("primary_action") if isinstance(queue.get("primary_action"), dict) else None,
        "confusion_review_consistency": queue.get("confusion_review_consistency")
        if isinstance(queue.get("confusion_review_consistency"), dict)
        else {},
        "steps": queue.get("steps") if isinstance(queue.get("steps"), list) else [],
        "alias_group_count": summary.get("alias_group_count"),
        "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
        "remaining_confusions": summary.get("remaining_confusions"),
        "high_remaining": summary.get("high_remaining"),
    }


@router.post("/face-model/quality-plan/export")
def export_face_model_quality_plan(
    request: Request,
    payload: FaceModelQualityPlanExportRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelQualityPlanExportRequest()
    result = export_quality_plan_snapshot(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        output_dir=EXPORT_DIR,
        confusion_limit=max(1, min(50, int(payload.confusion_limit))),
        include_readiness=bool(payload.include_readiness),
    )
    json_path = Path(str(result.get("json_path") or ""))
    markdown_path = Path(str(result.get("markdown_path") or ""))
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    result["markdown_url"] = f"/api/exports/{markdown_path.name}" if markdown_path.name else None
    return result


@router.get("/face-model/quality-plan/exports")
def face_model_quality_plan_exports(limit: int = 12) -> dict[str, Any]:
    result = list_quality_plan_exports(EXPORT_DIR, limit=max(1, min(100, int(limit))))
    for item in result.get("exports", []) if isinstance(result.get("exports"), list) else []:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("name") or "")).name
        markdown_name = Path(str(item.get("markdown_name") or "")).name
        item["json_url"] = f"/api/exports/{name}" if name else None
        item["markdown_url"] = f"/api/exports/{markdown_name}" if markdown_name else None
    return result


@router.get("/face-model/repair-queue")
def face_model_repair_queue(request: Request, confusion_limit: int = 8) -> dict[str, Any]:
    return build_quality_repair_queue(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )


@router.get("/face-model/repair-queue/primary-action/preview")
def face_model_repair_queue_primary_action_preview(request: Request, confusion_limit: int = 8) -> dict[str, Any]:
    return build_quality_repair_queue_primary_action_preview(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )


@router.get("/face-model/review-todo")
def face_model_review_todo(request: Request, confusion_limit: int = 8) -> dict[str, Any]:
    return build_quality_repair_todo(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )


@router.post("/face-model/review-todo/export")
def export_face_model_review_todo(
    request: Request,
    payload: FaceModelReviewTodoExportRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelReviewTodoExportRequest()
    result = export_quality_repair_todo_snapshot(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        output_dir=EXPORT_DIR,
        confusion_limit=max(1, min(50, int(payload.confusion_limit))),
    )
    json_path = Path(str(result.get("json_path") or ""))
    markdown_path = Path(str(result.get("markdown_path") or ""))
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    result["markdown_url"] = f"/api/exports/{markdown_path.name}" if markdown_path.name else None
    return result


@router.get("/face-model/review-todo/exports")
def face_model_review_todo_exports(limit: int = 12) -> dict[str, Any]:
    result = list_quality_repair_todo_exports(EXPORT_DIR, limit=max(1, min(100, int(limit))))
    for item in result.get("exports", []) if isinstance(result.get("exports"), list) else []:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("name") or "")).name
        markdown_name = Path(str(item.get("markdown_name") or "")).name
        item["json_url"] = f"/api/exports/{name}" if name else None
        item["markdown_url"] = f"/api/exports/{markdown_name}" if markdown_name else None
    return result


@router.get("/face-model/review-progress")
def face_model_review_progress(request: Request, confusion_limit: int = 8, snapshot_limit: int = 5) -> dict[str, Any]:
    return build_quality_review_progress(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=max(1, min(20, int(confusion_limit))),
        snapshot_limit=max(1, min(50, int(snapshot_limit))),
    )


@router.post("/face-model/review-progress/export")
def export_face_model_review_progress(
    request: Request,
    payload: FaceModelReviewProgressExportRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelReviewProgressExportRequest()
    result = export_quality_review_progress_snapshot(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        output_dir=EXPORT_DIR,
        confusion_limit=max(1, min(50, int(payload.confusion_limit))),
        snapshot_limit=max(1, min(50, int(payload.snapshot_limit))),
    )
    json_path = Path(str(result.get("json_path") or ""))
    markdown_path = Path(str(result.get("markdown_path") or ""))
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    result["markdown_url"] = f"/api/exports/{markdown_path.name}" if markdown_path.name else None
    return result


@router.get("/face-model/review-progress/exports")
def face_model_review_progress_exports(limit: int = 12) -> dict[str, Any]:
    result = list_quality_review_progress_exports(EXPORT_DIR, limit=max(1, min(100, int(limit))))
    for item in result.get("exports", []) if isinstance(result.get("exports"), list) else []:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("name") or "")).name
        markdown_name = Path(str(item.get("markdown_name") or "")).name
        item["json_url"] = f"/api/exports/{name}" if name else None
        item["markdown_url"] = f"/api/exports/{markdown_name}" if markdown_name else None
    return result


@router.post("/face-model/repair-queue/export")
def export_face_model_repair_queue(
    request: Request,
    payload: FaceModelRepairQueueExportRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelRepairQueueExportRequest()
    result = export_quality_repair_queue_snapshot(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        output_dir=EXPORT_DIR,
        confusion_limit=max(1, min(50, int(payload.confusion_limit))),
    )
    json_path = Path(str(result.get("json_path") or ""))
    markdown_path = Path(str(result.get("markdown_path") or ""))
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    result["markdown_url"] = f"/api/exports/{markdown_path.name}" if markdown_path.name else None
    return result


@router.get("/face-model/repair-queue/exports")
def face_model_repair_queue_exports(limit: int = 12) -> dict[str, Any]:
    result = list_quality_repair_queue_exports(EXPORT_DIR, limit=max(1, min(100, int(limit))))
    for item in result.get("exports", []) if isinstance(result.get("exports"), list) else []:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("name") or "")).name
        markdown_name = Path(str(item.get("markdown_name") or "")).name
        item["json_url"] = f"/api/exports/{name}" if name else None
        item["markdown_url"] = f"/api/exports/{markdown_name}" if markdown_name else None
    return result


@router.get("/face-model/confusions")
def face_model_confusions(
    request: Request,
    limit: int = 20,
    min_similarity: float = 0.82,
    samples_per_side: int = 6,
) -> dict[str, Any]:
    try:
        result = prototype_confusions(FACE_MODEL_DIR, limit=max(1, min(200, int(limit))), min_similarity=min_similarity)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    model_version = str(result.get("model_version") or _current_face_model_version(FACE_MODEL_DIR))
    items = result.setdefault("items", [])
    existing_pairs = {pair for item in items if (pair := _confusion_item_pair(item)) is not None}
    report_items = _latest_report_confusion_items(
        request.app.state.db,
        model_version=model_version,
        existing_pairs=existing_pairs,
        limit=max(0, min(50, int(limit))),
    )
    if report_items:
        items.extend(report_items)
        summary = _confusion_summary([item for item in items if isinstance(item, dict)])
        summary["prototype_count"] = int((result.get("summary") or {}).get("count") or 0)
        summary["report_count"] = len(report_items)
        result["summary"] = summary
    else:
        result.setdefault("summary", {}).setdefault("report_count", 0)
    cluster_ids = {
        int(side["cluster_id"])
        for item in result.get("items", [])
        for side in (item.get("left"), item.get("right"))
        if isinstance(side, dict) and side.get("cluster_id") is not None
    }
    cluster_context = _cluster_context_by_ids(
        request.app.state.db,
        cluster_ids,
        samples_per_cluster=max(0, min(12, int(samples_per_side))),
    )
    pairs = [pair for item in result.get("items", []) if (pair := _confusion_item_pair(item)) is not None]
    review_by_pair = request.app.state.db.face_confusion_reviews_for_pairs(pairs, model_version=model_version)
    reviewed_count = 0
    reviewed_same_person_count = 0
    reviewed_report_misidentification_count = 0
    for item in result.get("items", []):
        for side_name in ("left", "right"):
            side = item.get(side_name)
            if not isinstance(side, dict):
                continue
            context = cluster_context.get(int(side.get("cluster_id") or 0))
            if context:
                side.update(context)
        pair = _confusion_item_pair(item)
        review = review_by_pair.get(pair) if pair else None
        item["review"] = _face_confusion_review_payload(review)
        item["reviewed"] = bool(review and review.get("decision") == "distinct")
        item["reviewed_same_person"] = bool(review and review.get("decision") == "same_person")
        item["suggestion"] = build_confusion_suggestion(item)
        item["review_priority"] = confusion_review_priority(item)
        if item["reviewed"]:
            reviewed_count += 1
            if item.get("source") == "report" or item.get("suggestion", {}).get("code") == "reported_misidentification":
                reviewed_report_misidentification_count += 1
        if item["reviewed_same_person"]:
            reviewed_same_person_count += 1
    result["items"] = sorted(
        [item for item in result.get("items", []) if isinstance(item, dict)],
        key=confusion_priority_key,
    )
    summary = result.setdefault("summary", {})
    if isinstance(summary, dict):
        source_count = int(summary.get("count") or len(result.get("items", [])))
        unresolved_items = [
            item
            for item in result.get("items", [])
            if isinstance(item, dict) and not bool(item.get("reviewed"))
        ]
        summary.update(_confusion_summary(unresolved_items))
        summary["source_count"] = source_count
        summary["reviewed_distinct"] = reviewed_count
        summary["reviewed_same_person"] = reviewed_same_person_count
        summary["reviewed_report_misidentification"] = reviewed_report_misidentification_count
        summary.update(confusion_suggestion_summary([item for item in result.get("items", []) if isinstance(item, dict)]))
    result["label_hygiene_groups"] = label_alias_groups([item for item in result.get("items", []) if isinstance(item, dict)], limit=12)
    return result


@router.post("/face-model/confusions/export")
def export_face_model_confusion_report(
    request: Request,
    payload: FaceModelConfusionExportRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelConfusionExportRequest()
    base_url = (payload.base_url or "").strip() or f"{request.url.scheme}://{request.url.netloc}"
    result = export_confusion_review_pack(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        output_dir=EXPORT_DIR,
        limit=max(1, min(200, int(payload.limit))),
        min_similarity=float(payload.min_similarity),
        samples_per_side=max(0, min(24, int(payload.samples_per_side))),
        base_url=base_url,
        target_cluster_id=payload.target_cluster_id,
        target_name=payload.target_name,
    )
    html_path = Path(str(result.get("html_path") or ""))
    json_path = Path(str(result.get("json_path") or ""))
    result["html_url"] = f"/api/exports/{html_path.name}" if html_path.name else None
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    return result


@router.post("/face-model/confusions/export-next-review")
def export_face_model_next_review_confusion_pack(
    request: Request,
    payload: FaceModelNextReviewPackRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelNextReviewPackRequest()
    base_url = (payload.base_url or "").strip() or f"{request.url.scheme}://{request.url.netloc}"
    result = export_next_review_confusion_pack(
        request.app.state.db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        output_dir=EXPORT_DIR,
        confusion_limit=max(1, min(50, int(payload.confusion_limit))),
        limit=max(1, min(200, int(payload.limit))),
        min_similarity=float(payload.min_similarity),
        samples_per_side=max(0, min(24, int(payload.samples_per_side))),
        base_url=base_url,
    )
    html_path = Path(str(result.get("html_path") or ""))
    json_path = Path(str(result.get("json_path") or ""))
    result["html_url"] = f"/api/exports/{html_path.name}" if html_path.name else None
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    return result


@router.post("/face-model/confusions/export-next-review-kit")
def export_face_model_next_review_decision_kit(
    request: Request,
    payload: FaceModelNextReviewPackRequest | None = None,
) -> dict[str, Any]:
    payload = payload or FaceModelNextReviewPackRequest()
    base_url = (payload.base_url or "").strip() or f"{request.url.scheme}://{request.url.netloc}"
    try:
        result = export_next_review_decision_kit(
            request.app.state.db,
            index_dir=FACE_MODEL_DIR,
            export_dir=EXPORT_DIR,
            output_dir=EXPORT_DIR,
            confusion_limit=max(1, min(50, int(payload.confusion_limit))),
            limit=max(1, min(200, int(payload.limit))),
            min_similarity=float(payload.min_similarity),
            samples_per_side=max(0, min(24, int(payload.samples_per_side))),
            base_url=base_url,
            prefill=payload.prefill,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    pack = result.get("review_pack") if isinstance(result.get("review_pack"), dict) else result
    template = result.get("decision_template") if isinstance(result.get("decision_template"), dict) else {}
    pack_html = Path(str(pack.get("html_path") or ""))
    pack_json = Path(str(pack.get("json_path") or ""))
    template_html = Path(str(template.get("html_path") or ""))
    template_json = Path(str(template.get("json_path") or ""))
    result["pack_html_url"] = f"/api/exports/{pack_html.name}" if pack_html.name else None
    result["pack_json_url"] = f"/api/exports/{pack_json.name}" if pack_json.name else None
    result["decision_html_url"] = f"/api/exports/{template_html.name}" if template_html.name else None
    result["decision_json_url"] = f"/api/exports/{template_json.name}" if template_json.name else None
    return result


@router.get("/face-model/confusions/exports")
def face_model_confusion_report_exports(limit: int = 12) -> dict[str, Any]:
    result = list_confusion_review_exports(EXPORT_DIR, limit=max(1, min(100, int(limit))))
    for item in result.get("exports", []) if isinstance(result.get("exports"), list) else []:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("name") or "")).name
        html_name = Path(str(item.get("html_name") or "")).name
        item["json_url"] = f"/api/exports/{name}" if name else None
        item["html_url"] = f"/api/exports/{html_name}" if html_name else None
    return result


def _export_file_path(name: str) -> Path:
    clean = Path(str(name or "")).name
    if clean != str(name or "") or not clean:
        raise HTTPException(status_code=400, detail="invalid export filename")
    path = EXPORT_DIR / clean
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="export file not found")
    return path


@router.post("/face-model/confusions/decisions/template")
def create_face_model_confusion_decision_template(payload: FaceModelConfusionDecisionTemplateRequest) -> dict[str, Any]:
    pack_path = _export_file_path(payload.pack_name)
    if not pack_path.name.startswith("confusion_review_") or pack_path.suffix.lower() != ".json":
        raise HTTPException(status_code=400, detail="pack_name must be a confusion_review_*.json export")
    try:
        result = export_confusion_review_decision_template(pack_path, output_dir=EXPORT_DIR, prefill=payload.prefill)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    json_path = Path(str(result.get("json_path") or ""))
    html_path = Path(str(result.get("html_path") or ""))
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    result["html_url"] = f"/api/exports/{html_path.name}" if html_path.name else None
    return result


@router.post("/face-model/confusions/decisions/save")
def save_face_model_confusion_decisions(payload: FaceModelConfusionDecisionSaveRequest) -> dict[str, Any]:
    try:
        result = save_confusion_review_decisions_payload(payload.payload, output_dir=EXPORT_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    json_path = Path(str(result.get("json_path") or ""))
    result["json_url"] = f"/api/exports/{json_path.name}" if json_path.name else None
    return result


@router.get("/face-model/confusions/decisions/exports")
def face_model_confusion_decision_exports(request: Request, limit: int = 12) -> dict[str, Any]:
    result = list_confusion_decision_exports(
        request.app.state.db,
        EXPORT_DIR,
        limit=max(1, min(100, int(limit))),
        current_model_version=_current_face_model_version(FACE_MODEL_DIR),
    )
    for item in result.get("exports", []) if isinstance(result.get("exports"), list) else []:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("json_name") or item.get("name") or "")).name
        html_name = Path(str(item.get("html_name") or "")).name
        item["json_url"] = f"/api/exports/{name}" if name else None
        item["html_url"] = f"/api/exports/{html_name}" if html_name else None
    candidate = result.get("recommended_apply_candidate") if isinstance(result.get("recommended_apply_candidate"), dict) else None
    if candidate:
        candidate_name = Path(str(candidate.get("json_name") or candidate.get("name") or "")).name
        candidate_html = Path(str(candidate.get("html_name") or "")).name
        candidate["json_url"] = f"/api/exports/{candidate_name}" if candidate_name else None
        candidate["html_url"] = f"/api/exports/{candidate_html}" if candidate_html else None
    return result


@router.post("/face-model/confusions/decisions/apply")
def apply_face_model_confusion_decisions(
    request: Request,
    payload: FaceModelConfusionDecisionApplyRequest,
) -> dict[str, Any]:
    decision_path = _export_file_path(payload.decision_name)
    if not decision_path.name.startswith("confusion_decisions_") or decision_path.suffix.lower() != ".json":
        raise HTTPException(status_code=400, detail="decision_name must be a confusion_decisions_*.json export")
    try:
        return apply_confusion_review_decisions(
            request.app.state.db,
            decision_path,
            dry_run=bool(payload.dry_run),
            current_model_version=_current_face_model_version(FACE_MODEL_DIR),
            confirm_reviewed=bool(payload.confirm_reviewed),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/face-model/confusions/reviews/consistency")
def face_model_confusion_review_consistency(request: Request) -> dict[str, Any]:
    return validate_confusion_review_consistency(
        request.app.state.db,
        current_model_version=_current_face_model_version(FACE_MODEL_DIR),
    )


@router.get("/exports/{name}")
def exported_file(name: str) -> FileResponse:
    path = _export_file_path(name)
    return FileResponse(path, filename=path.name)


@router.post("/face-model/confusions/review")
def review_face_model_confusion(request: Request, payload: FaceModelConfusionReviewRequest) -> dict[str, Any]:
    decision = (payload.decision or "distinct").strip().lower()
    if decision not in {"distinct", "same_person"}:
        raise HTTPException(status_code=400, detail="decision must be distinct or same_person")
    if int(payload.left_cluster_id) == int(payload.right_cluster_id):
        raise HTTPException(status_code=400, detail="two different clusters are required")
    db = request.app.state.db
    left = db.get_cluster(int(payload.left_cluster_id))
    right = db.get_cluster(int(payload.right_cluster_id))
    if left is None:
        raise HTTPException(status_code=404, detail="left cluster not found")
    if right is None:
        raise HTTPException(status_code=404, detail="right cluster not found")

    model_version = (payload.model_version or "").strip() or _current_face_model_version(FACE_MODEL_DIR)
    consistency_preview = preview_confusion_review_rows(
        db,
        [
            {
                "left_cluster_id": int(payload.left_cluster_id),
                "right_cluster_id": int(payload.right_cluster_id),
                "decision": decision,
                "model_version": model_version,
                "similarity": payload.similarity,
                "reason": payload.reason.strip(),
                "note": payload.note.strip(),
            }
        ],
        current_model_version=model_version,
        input_path="api:face-model/confusions/review",
    )
    if not consistency_preview["ok"]:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "confusion review decision failed consistency preview",
                "consistency_conflict_count": consistency_preview.get("consistency_conflict_count", 0),
                "consistency_conflicts": consistency_preview.get("consistency_conflicts", [])[:5],
                "invalid": consistency_preview.get("invalid", [])[:5],
                "missing_clusters": consistency_preview.get("missing_clusters", [])[:5],
                "will_write_database": False,
            },
        )
    before = db.get_face_confusion_review_exact(
        int(payload.left_cluster_id),
        int(payload.right_cluster_id),
        model_version=model_version,
    )
    backup = backup_before_mutation(db, "review_face_confusion", mode="none")
    review_id = db.upsert_face_confusion_review(
        int(payload.left_cluster_id),
        int(payload.right_cluster_id),
        model_version=model_version,
        decision=decision,
        similarity=payload.similarity,
        reason=payload.reason.strip(),
        note=payload.note.strip(),
    )
    review = db.get_face_confusion_review(
        int(payload.left_cluster_id),
        int(payload.right_cluster_id),
        model_version=model_version,
    )
    operation_id = db.log_operation(
        "review_face_confusion",
        source_cluster=str(payload.left_cluster_id),
        target_cluster=str(payload.right_cluster_id),
        payload={
            "review_id": review_id,
            "model_version": model_version,
            "decision": decision,
            "left_cluster_id": int(payload.left_cluster_id),
            "right_cluster_id": int(payload.right_cluster_id),
            "similarity": payload.similarity,
            "reason": payload.reason.strip(),
            "note": payload.note.strip(),
            "before": _face_confusion_review_payload(before),
            "after": _face_confusion_review_payload(review),
            "backup_path": backup["path"],
        },
    )
    return {
        "ok": True,
        "operation_id": operation_id,
        "review": _face_confusion_review_payload(review),
        "consistency_preview": {
            "ok": True,
            "applyable_count": consistency_preview.get("applyable_count", 0),
            "consistency_conflict_count": consistency_preview.get("consistency_conflict_count", 0),
        },
        "backup": backup,
    }


@router.post("/face-model/confusions/review/clear")
def clear_face_model_confusion_review(request: Request, payload: FaceModelConfusionReviewClearRequest) -> dict[str, Any]:
    if int(payload.left_cluster_id) == int(payload.right_cluster_id):
        raise HTTPException(status_code=400, detail="two different clusters are required")
    db = request.app.state.db
    left = db.get_cluster(int(payload.left_cluster_id))
    right = db.get_cluster(int(payload.right_cluster_id))
    if left is None:
        raise HTTPException(status_code=404, detail="left cluster not found")
    if right is None:
        raise HTTPException(status_code=404, detail="right cluster not found")

    model_version = (payload.model_version or "").strip() or _current_face_model_version(FACE_MODEL_DIR)
    before = db.get_face_confusion_review(
        int(payload.left_cluster_id),
        int(payload.right_cluster_id),
        model_version=model_version,
    )
    if before is None:
        return {"ok": False, "message": "confusion review not found"}
    delete_model_version = str(before["model_version"] or "")
    backup = backup_before_mutation(db, "clear_face_confusion_review", mode="none")
    deleted = db.delete_face_confusion_review(
        int(payload.left_cluster_id),
        int(payload.right_cluster_id),
        model_version=delete_model_version,
    )
    operation_id = db.log_operation(
        "review_face_confusion",
        source_cluster=str(payload.left_cluster_id),
        target_cluster=str(payload.right_cluster_id),
        payload={
            "review_action": "clear",
            "model_version": delete_model_version,
            "left_cluster_id": int(payload.left_cluster_id),
            "right_cluster_id": int(payload.right_cluster_id),
            "before": _face_confusion_review_payload(before),
            "after": None,
            "backup_path": backup["path"],
        },
    )
    return {
        "ok": True,
        "operation_id": operation_id,
        "deleted": int(deleted),
        "review": None,
        "backup": backup,
    }


@router.post("/face-model/confusions/review-alias-group")
def review_face_model_confusion_alias_group(request: Request, payload: FaceModelConfusionAliasGroupReviewRequest) -> dict[str, Any]:
    decision = (payload.decision or "same_person").strip().lower()
    if decision != "same_person":
        raise HTTPException(status_code=400, detail="alias group review only supports same_person")
    if not payload.pairs:
        raise HTTPException(status_code=400, detail="at least one pair is required")
    if len(payload.pairs) > 50:
        raise HTTPException(status_code=400, detail="too many pairs in one alias group review")

    db = request.app.state.db
    model_version = (payload.model_version or "").strip() or _current_face_model_version(FACE_MODEL_DIR)
    seen_pairs: set[tuple[int, int]] = set()
    normalized_pairs: list[FaceModelConfusionReviewPair] = []
    cluster_ids: set[int] = set()
    for pair in payload.pairs:
        left_id = int(pair.left_cluster_id)
        right_id = int(pair.right_cluster_id)
        if left_id == right_id:
            continue
        cluster_a, cluster_b = db.confusion_pair(left_id, right_id)
        key = (cluster_a, cluster_b)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        normalized_pairs.append(pair)
        cluster_ids.update({left_id, right_id})
    if not normalized_pairs:
        raise HTTPException(status_code=400, detail="no valid distinct cluster pairs")
    missing = [cluster_id for cluster_id in sorted(cluster_ids) if db.get_cluster(cluster_id) is None]
    if missing:
        raise HTTPException(status_code=404, detail=f"cluster not found: {missing[0]}")

    queue_guard = _validate_repair_queue_fingerprint(
        db,
        payload.expected_queue_fingerprint,
        expected_action_code="mark_same_person",
        canonical=payload.canonical,
    )
    consistency_preview = preview_confusion_review_rows(
        db,
        [
            {
                "left_cluster_id": int(pair.left_cluster_id),
                "right_cluster_id": int(pair.right_cluster_id),
                "decision": decision,
                "model_version": model_version,
                "similarity": pair.similarity,
                "reason": pair.reason.strip() or "alias_group_review",
                "note": payload.note.strip() or f"Alias group review: {payload.canonical.strip()}".strip(),
            }
            for pair in normalized_pairs
        ],
        current_model_version=model_version,
        input_path="api:face-model/confusions/review-alias-group",
    )
    if not consistency_preview["ok"]:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "alias group review failed consistency preview",
                "consistency_conflict_count": consistency_preview.get("consistency_conflict_count", 0),
                "consistency_conflicts": consistency_preview.get("consistency_conflicts", [])[:5],
                "invalid": consistency_preview.get("invalid", [])[:5],
                "missing_clusters": consistency_preview.get("missing_clusters", [])[:5],
                "will_write_database": False,
            },
        )
    backup = backup_before_mutation(db, "review_face_confusion", mode="none")
    reviews = []
    operation_ids = []
    for pair in normalized_pairs:
        before = db.get_face_confusion_review_exact(
            int(pair.left_cluster_id),
            int(pair.right_cluster_id),
            model_version=model_version,
        )
        note = payload.note.strip() or f"Alias group review: {payload.canonical.strip()}".strip()
        review_id = db.upsert_face_confusion_review(
            int(pair.left_cluster_id),
            int(pair.right_cluster_id),
            model_version=model_version,
            decision=decision,
            similarity=pair.similarity,
            reason=pair.reason.strip() or "alias_group_review",
            note=note,
        )
        review = db.get_face_confusion_review(
            int(pair.left_cluster_id),
            int(pair.right_cluster_id),
            model_version=model_version,
        )
        operation_id = db.log_operation(
            "review_face_confusion",
            source_cluster=str(pair.left_cluster_id),
            target_cluster=str(pair.right_cluster_id),
            payload={
                "review_id": review_id,
                "model_version": model_version,
                "decision": decision,
                "left_cluster_id": int(pair.left_cluster_id),
                "right_cluster_id": int(pair.right_cluster_id),
                "similarity": pair.similarity,
                "reason": pair.reason.strip() or "alias_group_review",
                "note": note,
                "alias_group": payload.canonical.strip(),
                "batch_pair_count": len(normalized_pairs),
                "expected_queue_fingerprint": queue_guard.get("expected") if queue_guard else None,
                "actual_queue_fingerprint": queue_guard.get("actual") if queue_guard else None,
                "before": _face_confusion_review_payload(before),
                "after": _face_confusion_review_payload(review),
                "backup_path": backup["path"],
            },
        )
        operation_ids.append(operation_id)
        reviews.append(_face_confusion_review_payload(review))
    return {
        "ok": True,
        "decision": decision,
        "model_version": model_version,
        "canonical": payload.canonical.strip(),
        "review_count": len(reviews),
        "operation_ids": operation_ids,
        "reviews": reviews,
        "backup": backup,
        "queue_guard": queue_guard,
        "consistency_preview": {
            "ok": True,
            "applyable_count": consistency_preview.get("applyable_count", 0),
            "consistency_conflict_count": consistency_preview.get("consistency_conflict_count", 0),
        },
    }


@router.post("/face-model/confusions/merge-alias-group")
def merge_face_model_confusion_alias_group(request: Request, payload: FaceModelConfusionAliasGroupMergeRequest) -> dict[str, Any]:
    db = request.app.state.db
    plan = _face_model_confusion_alias_group_merge_plan(db, payload)
    if not plan["ready"]:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "all alias group pairs must be reviewed as same_person before merge",
                "unready_pairs": plan["unready_pairs"][:10],
            },
        )
    queue_guard = _validate_repair_queue_fingerprint(
        db,
        payload.expected_queue_fingerprint,
        expected_action_code="merge_group",
        canonical=payload.canonical,
    )

    result = _merge_clusters_checked(
        db,
        plan["source_cluster_ids"],
        plan["target_cluster_id"],
        operation_payload={
            "alias_group": plan["canonical"],
            "model_version": plan["model_version"],
            "review_pairs": plan["review_pairs"],
            "guard": "all_pairs_reviewed_same_person",
            "expected_queue_fingerprint": queue_guard.get("expected") if queue_guard else None,
            "actual_queue_fingerprint": queue_guard.get("actual") if queue_guard else None,
        },
    )
    return {
        **result,
        "canonical": plan["canonical"],
        "model_version": plan["model_version"],
        "source_cluster_ids": plan["source_cluster_ids"],
        "target_cluster_id": plan["target_cluster_id"],
        "review_pair_count": plan["review_pair_count"],
        "preview": plan,
        "queue_guard": queue_guard,
    }


@router.post("/face-model/confusions/merge-alias-group/preview")
def preview_face_model_confusion_alias_group_merge(request: Request, payload: FaceModelConfusionAliasGroupMergeRequest) -> dict[str, Any]:
    db = request.app.state.db
    return _face_model_confusion_alias_group_merge_plan(db, payload)


def _validate_repair_queue_fingerprint(
    db: Any,
    expected_queue_fingerprint: str | None,
    *,
    expected_action_code: str,
    canonical: str = "",
) -> dict[str, Any] | None:
    expected = (expected_queue_fingerprint or "").strip()
    if not expected:
        return None
    preview = build_quality_repair_queue_primary_action_preview(
        db,
        index_dir=FACE_MODEL_DIR,
        export_dir=EXPORT_DIR,
        confusion_limit=8,
    )
    actual = str(preview.get("queue_fingerprint") or "")
    primary_action = preview.get("primary_action") if isinstance(preview.get("primary_action"), dict) else {}
    actual_action_code = str(primary_action.get("action_code") or "")
    actual_canonical = str(primary_action.get("canonical") or "")
    canonical_value = (canonical or "").strip()
    if expected != actual or actual_action_code != expected_action_code or (canonical_value and actual_canonical != canonical_value):
        raise HTTPException(
            status_code=409,
            detail={
                "message": "repair queue changed; refresh the quality plan before writing review changes",
                "expected_queue_fingerprint": expected,
                "actual_queue_fingerprint": actual,
                "expected_action_code": expected_action_code,
                "actual_action_code": actual_action_code,
                "expected_canonical": canonical_value,
                "actual_canonical": actual_canonical,
            },
        )
    return {
        "ok": True,
        "expected": expected,
        "actual": actual,
        "action_code": actual_action_code,
        "canonical": actual_canonical,
    }


def _cluster_name_from_row(row: Any | None) -> str:
    if row is None:
        return ""
    try:
        return str(row["name"] or "")
    except (KeyError, TypeError):
        return ""


def _face_model_confusion_alias_group_merge_plan(db: Any, payload: FaceModelConfusionAliasGroupMergeRequest) -> dict[str, Any]:
    if not payload.pairs:
        raise HTTPException(status_code=400, detail="at least one reviewed pair is required")
    if len(payload.pairs) > 50:
        raise HTTPException(status_code=400, detail="too many pairs in one alias group merge")

    model_version = (payload.model_version or "").strip() or _current_face_model_version(FACE_MODEL_DIR)
    target_cluster_id = int(payload.target_cluster_id)
    source_ids = sorted({int(item) for item in payload.source_cluster_ids if int(item) != target_cluster_id})
    if not source_ids:
        raise HTTPException(status_code=400, detail="source clusters required")

    seen_pairs: set[tuple[int, int]] = set()
    normalized_pairs: list[dict[str, Any]] = []
    group_cluster_ids: set[int] = set()
    for pair in payload.pairs:
        left_id = int(pair.left_cluster_id)
        right_id = int(pair.right_cluster_id)
        if left_id == right_id:
            continue
        cluster_a, cluster_b = db.confusion_pair(left_id, right_id)
        key = (cluster_a, cluster_b)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        normalized_pairs.append(
            {
                "left_cluster_id": cluster_a,
                "right_cluster_id": cluster_b,
                "similarity": pair.similarity,
                "reason": pair.reason.strip(),
            }
        )
        group_cluster_ids.update({left_id, right_id})
    if not normalized_pairs:
        raise HTTPException(status_code=400, detail="no valid distinct cluster pairs")

    requested_cluster_ids = set(source_ids)
    requested_cluster_ids.add(target_cluster_id)
    if not requested_cluster_ids.issubset(group_cluster_ids):
        raise HTTPException(status_code=400, detail="merge clusters must come from the reviewed alias group")

    cluster_rows = {cluster_id: db.get_cluster(cluster_id) for cluster_id in sorted(requested_cluster_ids)}
    missing = [cluster_id for cluster_id, row in cluster_rows.items() if row is None]
    if missing:
        raise HTTPException(status_code=404, detail=f"cluster not found: {missing[0]}")

    unready_pairs: list[dict[str, Any]] = []
    for pair in normalized_pairs:
        left_id = int(pair["left_cluster_id"])
        right_id = int(pair["right_cluster_id"])
        review = db.get_face_confusion_review_exact(left_id, right_id, model_version=model_version)
        decision = str(review["decision"] if review else "")
        if decision != "same_person":
            unready_pairs.append(
                {
                    "left_cluster_id": left_id,
                    "right_cluster_id": right_id,
                    "left_name": _cluster_name_from_row(cluster_rows.get(left_id) or db.get_cluster(left_id)),
                    "right_name": _cluster_name_from_row(cluster_rows.get(right_id) or db.get_cluster(right_id)),
                    "decision": decision or None,
                }
            )

    face_ids = db.face_ids_in_clusters(source_ids)
    ready = not unready_pairs
    return {
        "ok": True,
        "ready": ready,
        "guard": "all_pairs_reviewed_same_person",
        "message": "ready to merge alias group" if ready else "all alias group pairs must be reviewed as same_person before merge",
        "canonical": payload.canonical.strip(),
        "model_version": model_version,
        "target_cluster_id": target_cluster_id,
        "target_name": _cluster_name_from_row(cluster_rows.get(target_cluster_id)),
        "source_cluster_ids": source_ids,
        "source_names": [_cluster_name_from_row(cluster_rows.get(cluster_id)) for cluster_id in source_ids],
        "source_count": len(source_ids),
        "moved_faces": len(face_ids),
        "review_pair_count": len(normalized_pairs),
        "unready_pair_count": len(unready_pairs),
        "unready_pairs": unready_pairs[:50],
        "review_pairs": normalized_pairs,
        "will_create_backup": True,
        "original_media_untouched": True,
    }


def _cluster_context_by_ids(db: Any, cluster_ids: set[int], samples_per_cluster: int = 6) -> dict[int, dict[str, Any]]:
    if not cluster_ids:
        return {}
    ids = sorted(cluster_ids)
    placeholders = ",".join(["?"] * len(ids))
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT
                cluster.id,
                cluster.name,
                cluster.cover_face_id,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                cluster.confirmed_at,
                COUNT(face.id) AS face_count,
                SUM(CASE WHEN media.type = 'image' THEN 1 ELSE 0 END) AS image_count,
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
        if samples_per_cluster > 0:
            sample_rows = conn.execute(
                f"""
                WITH ranked AS (
                    SELECT
                        face.*,
                        media.path,
                        media.type AS media_type,
                        media.thumbnail_path,
                        media.width,
                        media.height,
                        media.duration,
                        cluster.name AS cluster_name,
                        ROW_NUMBER() OVER (
                            PARTITION BY face.cluster_id
                            ORDER BY face.is_user_labeled DESC, face.quality_score DESC, face.id DESC
                        ) AS rn
                    FROM face
                    JOIN media ON media.id = face.media_id
                    LEFT JOIN cluster ON cluster.id = face.cluster_id
                    WHERE face.cluster_id IN ({placeholders})
                )
                SELECT *
                FROM ranked
                WHERE rn <= ?
                ORDER BY cluster_id ASC, rn ASC
                """,
                [*ids, samples_per_cluster],
            ).fetchall()
    samples_by_cluster: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sample in sample_rows:
        payload = _face_payload(sample, {})
        samples_by_cluster[int(sample["cluster_id"])].append(
            {
                "id": payload["id"],
                "media_id": payload["media_id"],
                "filename": payload["filename"],
                "media_type": payload["media_type"],
                "face_url": payload["face_url"],
                "thumbnail_url": payload["thumbnail_url"],
                "quality_score": payload["quality_score"],
                "frame_ts": payload["frame_ts"],
                "is_user_labeled": payload["is_user_labeled"],
            }
        )
    return {
        int(row["id"]): {
            "name": row["name"],
            "face_count": int(row["face_count"] or 0),
            "image_count": int(row["image_count"] or 0),
            "video_count": int(row["video_count"] or 0),
            "avg_quality": row["avg_quality"],
            "review_status": row["review_status"],
            "confirmed_at": row["confirmed_at"],
            "cover_face_id": row["cover_face_id"],
            "cover_url": f"/api/faces/{row['cover_face_id']}/thumbnail" if row["cover_face_id"] else None,
            "samples": samples_by_cluster.get(int(row["id"]), []),
        }
        for row in rows
    }


def _resolve_face_model_export_options(db: Any, payload: FaceModelExportRequest) -> dict[str, Any]:
    requested_mode = (payload.source_mode or "auto").strip().lower()
    if requested_mode not in {"auto", "database", "training-run"}:
        raise HTTPException(status_code=400, detail="source_mode must be auto, database, or training-run")
    requested_run_id = (payload.source_run_id or "").strip() or None

    source_run = resolve_face_index_source_run(db, requested_run_id)
    if requested_run_id and (not source_run or source_run.get("missing")):
        raise HTTPException(status_code=400, detail=f"training run not found: {requested_run_id}")

    resolved_mode = requested_mode
    resolved_run_id = requested_run_id
    if requested_mode == "auto":
        if source_run and not source_run.get("missing") and int(source_run.get("selected_faces") or 0) > 0:
            resolved_mode = "training-run"
            resolved_run_id = str(source_run.get("id") or "") or None
        else:
            resolved_mode = "database"
    elif requested_mode == "training-run":
        if not source_run or not str(source_run.get("id") or "").strip():
            raise HTTPException(status_code=400, detail="no completed training run is available for training-run export")
        resolved_run_id = str(source_run.get("id") or "")

    return {
        "source_mode_request": requested_mode,
        "source_mode": resolved_mode,
        "source_run_id": resolved_run_id,
        "source_run": source_run,
        "samples_per_person": max(3, min(256, int(payload.samples_per_person or 64))),
    }


@router.post("/face-model/export")
def export_face_model(request: Request, payload: FaceModelExportRequest | None = None) -> dict[str, Any]:
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")
    payload = payload or FaceModelExportRequest()
    options = _resolve_face_model_export_options(request.app.state.db, payload)

    def run(status: Any) -> None:
        status.message = "exporting private face index"
        result = export_face_index(
            FACE_MODEL_DIR,
            samples_per_person=options["samples_per_person"],
            source_run_id=options["source_run_id"],
            source_mode=options["source_mode"],
        )
        status.total = int(result.get("prototype_count") or result.get("person_count") or 0)
        status.completed = status.total
        status.metadata.update(
            {
                "model_version": result.get("model_version"),
                "version_dir": result.get("version_dir"),
                "previous_version_dir": result.get("previous_version_dir"),
                "source_run_id": result.get("source_run_id"),
                "source_mode": result.get("source_mode"),
                "source_mode_request": options["source_mode_request"],
                "person_count": result.get("person_count"),
                "prototype_count": result.get("prototype_count"),
                "vector_dim": result.get("vector_dim"),
            }
        )
        status.message = (
            f"face index exported: {result.get('model_version')} "
            f"({result.get('person_count')} people, {result.get('prototype_count')} prototypes)"
        )

    task = request.app.state.tasks.submit(
        "face-model-export",
        str(FACE_MODEL_DIR),
        run,
        metadata={
            "output_dir": str(FACE_MODEL_DIR),
            "samples_per_person": options["samples_per_person"],
            "source_run_id": options["source_run_id"],
            "source_mode": options["source_mode"],
            "source_mode_request": options["source_mode_request"],
        },
    )
    return task.snapshot()


@router.post("/face-model/apply-calibration")
def apply_face_model_calibration(request: Request, payload: FaceModelApplyCalibrationRequest) -> dict[str, Any]:
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")
    report_path = _calibration_report_path(payload.report)
    try:
        result = apply_calibration_report(
            report_path,
            index_dir=FACE_MODEL_DIR,
            allow_model_mismatch=payload.allow_model_mismatch,
            allow_unsafe_quality_gate=payload.allow_unsafe_quality_gate,
            allow_non_isolated_evaluation=payload.allow_non_isolated_evaluation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result, "status": face_model_status(request)}


@router.post("/face-model/export-hard-negative-candidate")
def export_face_model_hard_negative_candidate(
    request: Request,
    payload: FaceModelHardNegativeCandidateRequest,
) -> dict[str, Any]:
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")
    report_path = _calibration_report_path(payload.report)
    try:
        result = export_hard_negative_calibration_candidate(
            report_path,
            index_dir=FACE_MODEL_DIR,
            allow_model_mismatch=payload.allow_model_mismatch,
            allow_non_isolated_evaluation=payload.allow_non_isolated_evaluation,
            require_zero_wrong=payload.require_zero_wrong,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result, "status": face_model_status(request)}


@router.post("/face-model/restore-version")
def restore_face_model_version(request: Request, payload: FaceModelRestoreVersionRequest) -> dict[str, Any]:
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")
    try:
        result = restore_face_index_version(
            payload.model_version,
            index_dir=FACE_MODEL_DIR,
            allow_blocking_evidence=payload.allow_blocking_evidence,
            dry_run=payload.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result, "status": face_model_status(request)}


@router.get("/face-model/versions")
def face_model_versions(limit: int = 50) -> dict[str, Any]:
    return {"versions": list_face_index_versions(FACE_MODEL_DIR, limit=max(1, min(200, int(limit))))}


@router.get("/face-model/version-events")
def face_model_version_events(limit: int = 50) -> dict[str, Any]:
    return {"events": list_face_index_events(FACE_MODEL_DIR, limit=max(1, min(200, int(limit))))}


@router.get("/face-model/version-timeline")
def face_model_version_timeline(limit: int = 50, include_snapshots: bool = True) -> dict[str, Any]:
    return {
        "events": list_face_index_timeline(
            FACE_MODEL_DIR,
            limit=max(1, min(200, int(limit))),
            include_snapshots=include_snapshots,
        )
    }


@router.get("/face-model/versions/{model_version}")
def face_model_version_detail(model_version: str) -> dict[str, Any]:
    try:
        return {"version": face_index_version_detail(model_version, FACE_MODEL_DIR)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/face-model/classifier/export")
def export_face_model_classifier(request: Request, payload: ClassifierExportRequest | None = None) -> dict[str, Any]:
    options = payload or ClassifierExportRequest()
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")

    def run(status: Any) -> None:
        status.message = "training lightweight classifier"
        result = export_lightweight_classifier(
            FACE_MODEL_DIR,
            samples_per_person=options.samples_per_person,
            min_samples_per_person=options.min_samples_per_person,
            classifier_type=options.classifier_type,
        )
        status.total = int(result.get("sample_count") or 0)
        status.completed = status.total
        status.message = "classifier trained" if result.get("ok") else result.get("message", "classifier not trained")

    task = request.app.state.tasks.submit("face-classifier", str(FACE_MODEL_DIR), run)
    return task.snapshot()


@router.get("/face-model/classifier/versions")
def face_model_classifier_versions(limit: int = 50) -> dict[str, Any]:
    return {"versions": list_lightweight_classifier_versions(FACE_MODEL_DIR, limit=max(1, min(200, int(limit))))}


@router.get("/face-model/classifier/version-events")
def face_model_classifier_version_events(limit: int = 50) -> dict[str, Any]:
    return {"events": list_classifier_events(FACE_MODEL_DIR, limit=max(1, min(200, int(limit))))}


@router.get("/face-model/classifier/version-timeline")
def face_model_classifier_version_timeline(limit: int = 50, include_snapshots: bool = True) -> dict[str, Any]:
    return {
        "events": list_classifier_timeline(
            FACE_MODEL_DIR,
            limit=max(1, min(200, int(limit))),
            include_snapshots=include_snapshots,
        )
    }


@router.get("/face-model/classifier/versions/{classifier_version}")
def face_model_classifier_version_detail(classifier_version: str) -> dict[str, Any]:
    try:
        return {"version": lightweight_classifier_version_detail(classifier_version, FACE_MODEL_DIR)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/face-model/classifier/restore-version")
def restore_face_model_classifier_version(request: Request, payload: ClassifierRestoreVersionRequest) -> dict[str, Any]:
    active_task = _active_task_snapshot(request, BACKGROUND_TASK_KINDS)
    if active_task is not None:
        raise HTTPException(status_code=409, detail=f"background task already active: {active_task['kind']} {active_task['id']}")
    try:
        result = restore_lightweight_classifier_version(
            payload.classifier_version,
            FACE_MODEL_DIR,
            allow_incompatible_face_index=payload.allow_incompatible_face_index,
            dry_run=payload.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, **result, "status": face_model_status(request)}


@router.get("/export/config")
def export_config(request: Request) -> JSONResponse:
    return JSONResponse(
        request.app.state.config.portable_settings(),
        headers={
            "Content-Disposition": 'attachment; filename="FaceAlbumManager-config.json"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/export/operations")
def export_operations(request: Request, limit: int = 500) -> dict[str, Any]:
    return request.app.state.db.export_operations(limit=max(1, min(5000, limit)))


@router.get("/operations")
def list_operations(request: Request, limit: int = 100, offset: int = 0) -> dict[str, Any]:
    db = request.app.state.db
    limit = max(1, min(200, limit))
    offset = max(0, offset)
    rows = db.list_operations(limit=limit, offset=offset)
    return {
        "operations": [_operation_payload(row) for row in rows],
        "total": db.count_operations(),
        "limit": limit,
        "offset": offset,
    }


@router.get("/operations/recent")
def recent_operations(request: Request, limit: int = 10) -> dict[str, Any]:
    rows = request.app.state.db.list_recent_operations(limit=max(1, min(30, limit)))
    return {"operations": [_operation_payload(row) for row in rows]}


def _undo_operation_row(db: Any, row: Any, backup: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = _json_loads(row["payload"], {})
    action = row["action"]
    if action in {"move_faces", "merge_clusters"}:
        before = payload.get("before") or {}
        db.restore_face_cluster_state(before)
        cluster_ids = {
            item.get("cluster_id")
            for item in before.values()
            if isinstance(item, dict) and item.get("cluster_id") is not None
        }
        if row["target_cluster"]:
            try:
                cluster_ids.add(int(row["target_cluster"]))
            except ValueError:
                pass
        if row["source_cluster"]:
            for item in str(row["source_cluster"]).split(","):
                if item.strip().isdigit():
                    cluster_ids.add(int(item))
        for cluster_id in cluster_ids:
            db.update_cluster_cover(int(cluster_id))
    elif action == "rename_cluster":
        cluster_id = int(row["target_cluster"])
        old_name = payload.get("old_name")
        old_kind = payload.get("old_kind", "auto")
        if not old_name:
            raise HTTPException(status_code=400, detail="operation cannot be undone")
        db.rename_cluster(cluster_id, old_name, kind=old_kind)
    elif action == "set_review_status":
        cluster_id = int(row["target_cluster"])
        old = payload.get("old") or {}
        old_status = old.get("review_status") or "pending"
        old_confirmed_at = old.get("confirmed_at")
        db.set_cluster_review_status(cluster_id, old_status, old_confirmed_at)
    elif action == "review_face_confusion":
        before = payload.get("before")
        after = payload.get("after") if isinstance(payload.get("after"), dict) else {}
        try:
            left_cluster_id = int(payload.get("left_cluster_id") or row["source_cluster"])
            right_cluster_id = int(payload.get("right_cluster_id") or row["target_cluster"])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="operation cannot be undone") from exc
        model_version = str(
            payload.get("model_version")
            or after.get("model_version")
            or (before or {}).get("model_version")
            or ""
        )
        if isinstance(before, dict) and before.get("decision"):
            db.upsert_face_confusion_review(
                left_cluster_id,
                right_cluster_id,
                model_version=str(before.get("model_version") or ""),
                decision=str(before.get("decision") or "distinct"),
                similarity=before.get("similarity"),
                reason=str(before.get("reason") or ""),
                note=str(before.get("note") or ""),
            )
        else:
            db.delete_face_confusion_review(left_cluster_id, right_cluster_id, model_version=model_version)
    else:
        raise HTTPException(status_code=400, detail="operation cannot be undone")
    db.mark_operation_undone(int(row["id"]))
    result = {"ok": True, "undone_operation_id": int(row["id"]), "action": action, "backup": backup}
    if action == "review_face_confusion":
        result["confusion_review_consistency"] = validate_confusion_review_consistency(
            db,
            current_model_version=_current_face_model_version(FACE_MODEL_DIR),
        )
    return result


@router.post("/operations/undo")
def undo_latest_operation(request: Request, payload: UndoOperationRequest | None = None) -> dict[str, Any]:
    db = request.app.state.db
    row = db.latest_undoable_operation()
    if row is None:
        return {"ok": False, "message": "no undoable operation"}
    if payload and payload.operation_id is not None and int(row["id"]) != int(payload.operation_id):
        return {"ok": False, "message": "only the latest undoable operation can be undone first"}
    backup = backup_before_mutation(db, "undo_operation")
    return _undo_operation_row(db, row, backup)


@router.post("/operations/{operation_id}/undo")
def undo_specific_operation(request: Request, operation_id: int) -> dict[str, Any]:
    db = request.app.state.db
    row = db.latest_undoable_operation()
    if row is None:
        return {"ok": False, "message": "no undoable operation"}
    if int(row["id"]) != int(operation_id):
        return {"ok": False, "message": "only the latest undoable operation can be undone first"}
    backup = backup_before_mutation(db, "undo_operation")
    return _undo_operation_row(db, row, backup)


@router.get("/files/inside-project")
def project_files() -> dict[str, Any]:
    return {"project_root": str(PROJECT_ROOT)}
