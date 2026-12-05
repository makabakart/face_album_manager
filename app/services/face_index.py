from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.core.config import load_config
from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR, PROJECT_ROOT, ensure_project_dirs
from app.models.database import Database
from app.services.embedding_cache import EmbeddingCache, normalize_embedding
from app.services.face_engine import build_face_engine, status_as_dict
from app.services.hash_utils import sha256_file
from app.services.media_probe import IMAGE_EXTENSIONS


INDEX_FILE = "face_index.npz"
MANIFEST_FILE = "face_index_manifest.json"
EVENT_LOG_FILE = "face_index_events.jsonl"
DEFAULT_THRESHOLD = 0.50
DEFAULT_MARGIN = 0.04
PROTOTYPE_DEDUPE_MAX_SIMILARITY = 0.985
PROTOTYPE_MAX_PER_PERSON = 6
PROTOTYPE_SINGLE_CENTROID_BELOW = 12
PROTOTYPE_DBSCAN_EPS = 0.22
PROTOTYPE_DBSCAN_MIN_SAMPLES_MIN = 3
PROTOTYPE_DBSCAN_MIN_SAMPLES_MAX = 8
PROTOTYPE_DBSCAN_MIN_SAMPLES_DIVISOR = 12
PROTOTYPE_THRESHOLD_PERCENTILE = 10
PROTOTYPE_THRESHOLD_MARGIN = 0.03
PROTOTYPE_THRESHOLD_MIN = 0.45
PROTOTYPE_THRESHOLD_MAX = 0.62
BLOCKING_CALIBRATION_QUALITY_GATES = {"unsafe", "needs_review", "insufficient_data"}


class ClassificationSafetyError(ValueError):
    def __init__(self, message: str, payload: dict[str, Any]):
        super().__init__(message)
        self.payload = payload


def _prepare_windows_overwrite(path: Path) -> int | None:
    if os.name != "nt" or not path.exists():
        return None
    try:
        import ctypes

        attrs = int(ctypes.windll.kernel32.GetFileAttributesW(str(path)))
        if attrs == -1:
            return None
        file_attribute_readonly = 0x01
        file_attribute_hidden = 0x02
        writable_attrs = attrs & ~file_attribute_readonly & ~file_attribute_hidden
        if writable_attrs != attrs:
            ctypes.windll.kernel32.SetFileAttributesW(str(path), writable_attrs)
        return attrs
    except Exception:
        return None


def _restore_windows_attributes(path: Path, attrs: int | None) -> None:
    if os.name != "nt" or attrs is None or not path.exists():
        return
    try:
        import ctypes

        ctypes.windll.kernel32.SetFileAttributesW(str(path), int(attrs))
    except Exception:
        return


def _save_npz_project_file(path: Path, **arrays: Any) -> None:
    attrs = _prepare_windows_overwrite(path)
    try:
        np.savez_compressed(path, **arrays)
    finally:
        _restore_windows_attributes(path, attrs)


def _write_text_project_file(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    attrs = _prepare_windows_overwrite(path)
    try:
        path.write_text(text, encoding=encoding)
    finally:
        _restore_windows_attributes(path, attrs)


def _copy_project_file(source: Path, target: Path) -> None:
    attrs = _prepare_windows_overwrite(target)
    try:
        shutil.copy2(source, target)
    finally:
        _restore_windows_attributes(target, attrs)


def current_face_index_version(index_dir: Path = FACE_MODEL_DIR) -> str | None:
    manifest_path = index_dir.expanduser().resolve() / MANIFEST_FILE
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    version = str(manifest.get("model_version") or "").strip()
    return version or None


def file_integrity(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False, "size": 0, "sha256": ""}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": int(stat.st_size),
        "sha256": sha256_file(path),
    }


def face_index_file_integrity(index_path: Path, manifest_path: Path) -> dict[str, Any]:
    index = file_integrity(index_path)
    manifest = file_integrity(manifest_path)
    return {
        "ok": bool(index["exists"] and manifest["exists"] and index["size"] > 0 and manifest["size"] > 0),
        "index": index,
        "manifest": manifest,
    }


def validate_face_index_files(index_path: Path, manifest_path: Path) -> dict[str, Any]:
    integrity = face_index_file_integrity(index_path, manifest_path)
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {
        "integrity_ok": bool(integrity.get("ok")),
        "required_arrays": {},
        "optional_arrays": {},
    }
    if not integrity["index"]["exists"]:
        errors.append("index_file_missing")
    elif int(integrity["index"]["size"] or 0) <= 0:
        errors.append("index_file_empty")
    if not integrity["manifest"]["exists"]:
        errors.append("manifest_file_missing")
    elif int(integrity["manifest"]["size"] or 0) <= 0:
        errors.append("manifest_file_empty")

    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            errors.append("manifest_unreadable")
            checks["manifest_error"] = str(exc)

    vector_count = 0
    vector_dim = 0
    vector_key = ""
    if index_path.exists() and int(integrity["index"]["size"] or 0) > 0:
        try:
            with np.load(index_path, allow_pickle=False) as data:
                available = set(data.files)
                checks["arrays"] = sorted(available)
                if "prototypes" in available:
                    vector_key = "prototypes"
                elif "centroids" in available:
                    vector_key = "centroids"
                    warnings.append("legacy_centroids_without_prototypes")
                else:
                    errors.append("missing_prototypes")

                if vector_key:
                    vectors = np.asarray(data[vector_key])
                    checks["vector_key"] = vector_key
                    checks["vector_shape"] = list(vectors.shape)
                    if vectors.ndim != 2:
                        errors.append("prototypes_not_2d")
                    else:
                        vector_count = int(vectors.shape[0])
                        vector_dim = int(vectors.shape[1])
                        if vector_dim != 512:
                            errors.append("vector_dim_not_512")

                required_arrays = ("cluster_ids", "prototype_ids", "thresholds")
                for name in required_arrays:
                    if name not in available:
                        errors.append(f"missing_{name}")
                        checks["required_arrays"][name] = {"exists": False}
                        continue
                    array = np.asarray(data[name])
                    checks["required_arrays"][name] = {"exists": True, "shape": list(array.shape)}
                    if vector_count and int(array.shape[0]) != vector_count:
                        errors.append(f"{name}_length_mismatch")

                optional_arrays = ("prototype_sample_counts", "prototype_avg_qualities", "prototype_source_run_ids")
                for name in optional_arrays:
                    if name not in available:
                        warnings.append(f"missing_{name}")
                        checks["optional_arrays"][name] = {"exists": False}
                        continue
                    array = np.asarray(data[name])
                    checks["optional_arrays"][name] = {"exists": True, "shape": list(array.shape)}
                    if vector_count and int(array.shape[0]) != vector_count:
                        warnings.append(f"{name}_length_mismatch")
        except Exception as exc:
            errors.append("index_unreadable")
            checks["index_error"] = str(exc)

    manifest_version = str(manifest.get("model_version") or "").strip()
    if manifest and not manifest_version:
        errors.append("manifest_model_version_missing")
    manifest_model_type = str(manifest.get("model_type") or "").strip()
    if manifest and manifest_model_type != "multi_prototype_centroid":
        warnings.append("model_type_not_multi_prototype_centroid")
    manifest_vector_dim = int(manifest.get("vector_dim") or 0) if manifest else 0
    if manifest_vector_dim and vector_dim and manifest_vector_dim != vector_dim:
        errors.append("manifest_vector_dim_mismatch")
    manifest_prototype_count = int(manifest.get("prototype_count") or 0) if manifest else 0
    if manifest_prototype_count and vector_count and manifest_prototype_count != vector_count:
        errors.append("manifest_prototype_count_mismatch")

    checks["manifest"] = {
        "model_version": manifest_version,
        "model_type": manifest_model_type,
        "vector_dim": manifest_vector_dim,
        "prototype_count": manifest_prototype_count,
        "person_count": int(manifest.get("person_count") or 0) if manifest else 0,
    }
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
        "integrity": integrity,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def record_face_index_event(action: str, index_dir: Path = FACE_MODEL_DIR, **details: Any) -> dict[str, Any]:
    root = index_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    event = {
        "format": "FaceAlbumManager.face_index_event",
        "version": 1,
        "event_id": now.strftime("%Y%m%d-%H%M%S-%f"),
        "created_at": now.isoformat(),
        "action": str(action),
        **_json_safe(details),
    }
    event_path = root / EVENT_LOG_FILE
    with event_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return event


def list_face_index_events(index_dir: Path = FACE_MODEL_DIR, limit: int = 50) -> list[dict[str, Any]]:
    event_path = index_dir.expanduser().resolve() / EVENT_LOG_FILE
    if not event_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in reversed(event_path.read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except Exception as exc:
            item = {
                "format": "FaceAlbumManager.face_index_event",
                "version": 1,
                "action": "unreadable_event",
                "error": str(exc),
                "raw": line[:500],
            }
        if isinstance(item, dict):
            events.append(item)
        if len(events) >= max(1, int(limit)):
            break
    return events


def _face_index_snapshot_event(version: dict[str, Any], current_model_version: str | None) -> dict[str, Any]:
    model_version = str(version.get("model_version") or "")
    integrity = version.get("integrity") if isinstance(version.get("integrity"), dict) else {}
    validation = version.get("validation") if isinstance(version.get("validation"), dict) else {}
    return {
        "format": "FaceAlbumManager.face_index_event",
        "version": 1,
        "event_id": f"snapshot-{model_version}",
        "event_source": "version_snapshot",
        "action": "version_snapshot",
        "created_at": version.get("created_at"),
        "model_version": model_version,
        "previous_model_version": version.get("previous_model_version"),
        "model_type": version.get("model_type"),
        "source_mode": version.get("source_mode"),
        "source_run_id": version.get("source_run_id"),
        "source_run_status": version.get("source_run_status"),
        "strict_holdout_source": bool(version.get("strict_holdout_source")),
        "person_count": int(version.get("person_count") or 0),
        "prototype_count": int(version.get("prototype_count") or 0),
        "source_face_count": int(version.get("source_face_count") or 0),
        "vector_dim": int(version.get("vector_dim") or 0),
        "version_dir": version.get("version_dir"),
        "manifest_path": version.get("manifest_path"),
        "index_path": version.get("index_path"),
        "integrity": integrity,
        "validation": validation,
        "validation_ok": bool(validation.get("ok", False)),
        "index_sha256": integrity.get("index", {}).get("sha256") if isinstance(integrity.get("index"), dict) else "",
        "manifest_sha256": integrity.get("manifest", {}).get("sha256") if isinstance(integrity.get("manifest"), dict) else "",
        "is_current": bool(current_model_version and model_version == current_model_version),
    }


def list_face_index_timeline(
    index_dir: Path = FACE_MODEL_DIR,
    limit: int = 50,
    *,
    include_snapshots: bool = True,
) -> list[dict[str, Any]]:
    root = index_dir.expanduser().resolve()
    max_items = max(1, int(limit))
    events = list_face_index_events(root, limit=max(200, max_items * 4))
    for event in events:
        event.setdefault("event_source", "operation_log")
    if not include_snapshots:
        return sorted(events, key=_timeline_sort_key, reverse=True)[:max_items]

    explicit_created_versions = {
        str(event.get("model_version") or "")
        for event in events
        if event.get("action") in {"export_face_index", "apply_calibration", "export_hard_negative_calibration_candidate"} and event.get("model_version")
    }
    current_model_version = current_face_index_version(root)
    snapshots = [
        _face_index_snapshot_event(version, current_model_version)
        for version in list_face_index_versions(root, limit=1000)
        if str(version.get("model_version") or "") not in explicit_created_versions
    ]
    combined = [*events, *snapshots]
    combined.sort(key=_timeline_sort_key, reverse=True)
    return combined[:max_items]


def _timeline_sort_key(item: dict[str, Any]) -> str:
    return str(item.get("created_at") or item.get("event_id") or item.get("model_version") or "")


@dataclass(slots=True)
class LoadedFaceIndex:
    root: Path
    prototypes: np.ndarray
    cluster_ids: np.ndarray
    prototype_ids: np.ndarray
    thresholds: np.ndarray
    prototype_sample_counts: np.ndarray
    prototype_avg_qualities: np.ndarray
    prototype_source_run_ids: np.ndarray
    manifest: dict[str, Any]
    names: dict[int, str]
    threshold: float
    margin: float

    @property
    def centroids(self) -> np.ndarray:
        return self.prototypes


def safe_name(value: str, fallback: str = "unknown") -> str:
    text = "".join(ch if ch not in '<>:"/\\|?*' and ord(ch) >= 32 else "_" for ch in value.strip())
    text = text.strip(" .")
    return text[:80] or fallback


def _json_dict(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        data = json.loads(value)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _bool_config(config: dict[str, Any], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def normalize_report_path(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve()).replace("\\", "/").lower()
    except Exception:
        return text.replace("\\", "/").lower()


def report_isolation_issue(report: dict[str, Any] | None) -> str:
    if not isinstance(report, dict) or not report:
        return ""
    mode = str(report.get("evaluation_mode") or "")
    provenance = report.get("holdout_provenance") if isinstance(report.get("holdout_provenance"), dict) else {}
    if mode == "holdout_manifest":
        if provenance.get("strict_holdout") is True:
            return ""
        reason = str(provenance.get("reason") or "holdout_not_proven_isolated")
        return f"holdout 评估尚未证明已从来源训练中排除：{reason}"

    source_run = report.get("index_source_run") if isinstance(report.get("index_source_run"), dict) else {}
    evaluation_root = normalize_report_path(report.get("evaluation_root"))
    source_root = normalize_report_path(source_run.get("root"))
    if mode == "labeled_folder" and evaluation_root and source_root:
        if evaluation_root == source_root:
            return "评估目录与模型来源训练目录相同，只能作为烟测，不能证明泛化质量"
        return ""
    if mode == "labeled_folder" and evaluation_root:
        return ""
    return "报告缺少可验证的隔离评估来源"


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _training_run_sort_value(row: Any) -> str:
    return str(row["finished_at"] or row["started_at"] or row["updated_at"] or row["created_at"] or "")


def _training_run_summary(row: Any, reason: str) -> dict[str, Any]:
    config = _json_dict(row["config_json"])
    exclude_holdout = config.get("exclude_holdout_manifest")
    excluded_holdout_files = _int_or_none(config.get("excluded_holdout_files"))
    return {
        "id": str(row["id"]),
        "root": row["root"],
        "status": row["status"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "total_files": int(row["total_files"] or 0),
        "completed_files": int(row["completed_files"] or 0),
        "selected_faces": int(row["selected_faces"] or 0),
        "rejected_faces": int(row["rejected_faces"] or 0),
        "error_count": int(row["error_count"] or 0),
        "log_path": row["log_path"],
        "backup_path": row["backup_path"],
        "message": row["message"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "config": config,
        "applies_labels": _bool_config(config, "apply_labels", True),
        "exports_index": _bool_config(config, "export_index", False),
        "exclude_holdout_manifest": str(exclude_holdout) if exclude_holdout else None,
        "excluded_holdout_files": excluded_holdout_files,
        "strict_holdout_source": bool(exclude_holdout and (excluded_holdout_files or 0) > 0),
        "selection_reason": reason,
    }


def resolve_face_index_source_run(db: Database, source_run_id: str | None = None) -> dict[str, Any] | None:
    try:
        with db.connect() as conn:
            if source_run_id:
                row = conn.execute("SELECT * FROM training_run WHERE id = ?", (source_run_id,)).fetchone()
                if not row:
                    return {"id": source_run_id, "missing": True, "selection_reason": "explicit_missing"}
                return _training_run_summary(row, "explicit")
            rows = conn.execute(
                """
                SELECT *
                FROM training_run
                WHERE status = 'completed'
                ORDER BY COALESCE(finished_at, started_at, updated_at, created_at) DESC
                """
            ).fetchall()
    except Exception:
        return None

    if not rows:
        return None

    def has_completed_work(row: Any) -> bool:
        return int(row["completed_files"] or 0) > 0 and int(row["selected_faces"] or 0) > 0

    exporting_rows = [
        row
        for row in rows
        if has_completed_work(row) and _bool_config(_json_dict(row["config_json"]), "export_index", False)
    ]
    label_rows = [
        row
        for row in rows
        if has_completed_work(row) and _bool_config(_json_dict(row["config_json"]), "apply_labels", True)
    ]
    source_row = exporting_rows[0] if exporting_rows else (label_rows[0] if label_rows else rows[0])
    reason = "latest_exporting_training_run" if exporting_rows else ("latest_label_applying_training_run" if label_rows else "latest_completed_training_run")
    source = _training_run_summary(source_row, reason)
    source_time = _training_run_sort_value(source_row)
    post_source_rows = [
        row
        for row in label_rows
        if str(row["id"]) != source["id"] and _training_run_sort_value(row) > source_time
    ]
    if post_source_rows:
        source["post_source_label_runs"] = [
            _training_run_summary(row, "post_source_label_run") for row in post_source_rows[:12]
        ]
    return source


def database_source_stats(conn: Any) -> Any:
    return conn.execute(
        """
        SELECT
            (
                SELECT COUNT(*)
                FROM face
                JOIN cluster ON cluster.id = face.cluster_id
                WHERE face.cluster_id IS NOT NULL
                  AND face.embedding_path IS NOT NULL
                  AND (
                    face.is_user_labeled = 1
                    OR cluster.kind = 'user'
                    OR COALESCE(cluster.review_status, 'pending') = 'confirmed'
                  )
            ) AS face_count,
            (
                SELECT COUNT(DISTINCT face.cluster_id)
                FROM face
                JOIN cluster ON cluster.id = face.cluster_id
                WHERE face.cluster_id IS NOT NULL
                  AND face.embedding_path IS NOT NULL
                  AND (
                    face.is_user_labeled = 1
                    OR cluster.kind = 'user'
                    OR COALESCE(cluster.review_status, 'pending') = 'confirmed'
                  )
            ) AS person_count,
            (
                SELECT MAX(value)
                FROM (
                    SELECT MAX(updated_at) AS value FROM cluster
                    UNION ALL
                    SELECT MAX(updated_at) AS value FROM face
                )
            ) AS latest_updated_at
        """
    ).fetchone()


def database_export_rows(conn: Any, samples_per_person: int) -> list[Any]:
    return conn.execute(
        """
        WITH ranked_faces AS (
            SELECT
                face.cluster_id,
                face.embedding_path,
                face.quality_score,
                ROW_NUMBER() OVER (
                    PARTITION BY face.cluster_id
                    ORDER BY face.quality_score DESC, face.id ASC
                ) AS rn
            FROM face
            JOIN cluster ON cluster.id = face.cluster_id
            WHERE face.cluster_id IS NOT NULL
              AND face.embedding_path IS NOT NULL
              AND (
                face.is_user_labeled = 1
                OR cluster.kind = 'user'
                OR COALESCE(cluster.review_status, 'pending') = 'confirmed'
              )
        ),
        stats AS (
            SELECT
                cluster.id,
                cluster.name,
                cluster.kind,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                COUNT(face.id) AS face_count,
                AVG(face.quality_score) AS avg_quality
            FROM cluster
            JOIN face ON face.cluster_id = cluster.id
            WHERE face.embedding_path IS NOT NULL
              AND (
                face.is_user_labeled = 1
                OR cluster.kind = 'user'
                OR COALESCE(cluster.review_status, 'pending') = 'confirmed'
              )
            GROUP BY cluster.id
        )
        SELECT
            stats.*,
            ranked_faces.embedding_path,
            ranked_faces.quality_score
        FROM stats
        JOIN ranked_faces ON ranked_faces.cluster_id = stats.id
        WHERE ranked_faces.rn <= ?
        ORDER BY stats.id ASC, ranked_faces.quality_score DESC
        """,
        (samples_per_person,),
    ).fetchall()


def training_run_source_stats(conn: Any, run_id: str) -> Any:
    return conn.execute(
        """
        WITH selected_faces AS (
            SELECT
                face.id AS face_id,
                face.cluster_id,
                MAX(
                    COALESCE(training_sample.updated_at, ''),
                    COALESCE(face.updated_at, '')
                ) AS row_updated_at
            FROM training_sample
            JOIN face ON face.id = training_sample.face_id
            WHERE training_sample.run_id = ?
              AND training_sample.decision = 'selected'
              AND face.embedding_path IS NOT NULL
              AND face.cluster_id IS NOT NULL
        )
        SELECT
            COUNT(*) AS face_count,
            COUNT(DISTINCT cluster_id) AS person_count,
            MAX(row_updated_at) AS latest_updated_at
        FROM selected_faces
        """,
        (run_id,),
    ).fetchone()


def training_run_export_rows(conn: Any, run_id: str, samples_per_person: int) -> list[Any]:
    return conn.execute(
        """
        WITH selected_faces AS (
            SELECT
                cluster.id AS cluster_id,
                cluster.name,
                cluster.kind,
                COALESCE(cluster.review_status, 'pending') AS review_status,
                face.id AS face_id,
                face.embedding_path,
                COALESCE(training_sample.quality_score, face.quality_score) AS quality_score
            FROM training_sample
            JOIN face ON face.id = training_sample.face_id
            JOIN cluster ON cluster.id = face.cluster_id
            WHERE training_sample.run_id = ?
              AND training_sample.decision = 'selected'
              AND face.embedding_path IS NOT NULL
              AND face.cluster_id IS NOT NULL
        ),
        ranked_faces AS (
            SELECT
                selected_faces.*,
                ROW_NUMBER() OVER (
                    PARTITION BY selected_faces.cluster_id
                    ORDER BY selected_faces.quality_score DESC, selected_faces.face_id ASC
                ) AS rn
            FROM selected_faces
        ),
        stats AS (
            SELECT
                cluster_id AS id,
                name,
                kind,
                review_status,
                COUNT(face_id) AS face_count,
                AVG(quality_score) AS avg_quality
            FROM selected_faces
            GROUP BY cluster_id, name, kind, review_status
        )
        SELECT
            stats.*,
            ranked_faces.embedding_path,
            ranked_faces.quality_score
        FROM stats
        JOIN ranked_faces ON ranked_faces.cluster_id = stats.id
        WHERE ranked_faces.rn <= ?
        ORDER BY stats.id ASC, ranked_faces.quality_score DESC
        """,
        (run_id, samples_per_person),
    ).fetchall()


def export_face_index(
    output_dir: Path = FACE_MODEL_DIR,
    samples_per_person: int = 64,
    source_run_id: str | None = None,
    source_mode: str = "database",
) -> dict[str, Any]:
    ensure_project_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    db = Database()
    embeddings = EmbeddingCache()
    samples_per_person = max(3, min(256, int(samples_per_person)))
    source_mode = (source_mode or "database").strip().lower()
    if source_mode not in {"database", "training-run"}:
        raise ValueError("source_mode must be database or training-run")
    source_run = resolve_face_index_source_run(db, source_run_id)
    resolved_source_run_id = str(source_run.get("id") or "") if source_run else ""
    if source_mode == "training-run" and not resolved_source_run_id:
        raise ValueError("source_run_id is required when source_mode is training-run")
    if source_mode == "training-run" and source_run and source_run.get("missing"):
        raise ValueError(f"training run not found: {resolved_source_run_id}")
    with db.connect() as conn:
        if source_mode == "training-run":
            source_stats = training_run_source_stats(conn, resolved_source_run_id)
            rows = training_run_export_rows(conn, resolved_source_run_id, samples_per_person)
        else:
            source_stats = database_source_stats(conn)
            rows = database_export_rows(conn, samples_per_person)

    grouped: dict[int, list[np.ndarray]] = {}
    qualities: dict[int, list[float]] = {}
    meta: dict[int, dict[str, Any]] = {}
    for row in rows:
        cluster_id = int(row["id"])
        try:
            vector = embeddings.load(row["embedding_path"])
        except Exception:
            continue
        grouped.setdefault(cluster_id, []).append(vector)
        qualities.setdefault(cluster_id, []).append(float(row["quality_score"] or 0.0))
        meta[cluster_id] = {
            "cluster_id": cluster_id,
            "name": row["name"],
            "kind": row["kind"],
            "review_status": row["review_status"],
            "face_count": int(row["face_count"] or 0),
            "avg_quality": float(row["avg_quality"] or 0),
        }

    prototype_cluster_ids: list[int] = []
    prototype_ids: list[int] = []
    prototype_thresholds: list[float] = []
    prototype_sample_counts: list[int] = []
    prototype_avg_qualities: list[float] = []
    prototype_source_run_ids: list[str] = []
    prototypes: list[np.ndarray] = []
    persons: list[dict[str, Any]] = []
    next_prototype_id = 1
    for cluster_id in sorted(grouped):
        matrix = np.vstack(grouped[cluster_id]).astype(np.float32)
        quality_array = np.asarray(qualities.get(cluster_id, []), dtype=np.float32)
        if matrix.size == 0:
            continue
        deduped_matrix, deduped_quality = dedupe_embeddings(matrix, quality_array)
        person_prototypes = build_person_prototypes(deduped_matrix, deduped_quality)
        recommended_threshold = recommend_threshold(deduped_matrix, person_prototypes)
        prototype_items: list[dict[str, Any]] = []
        for item in person_prototypes:
            prototypes.append(item["vector"])
            prototype_cluster_ids.append(cluster_id)
            prototype_ids.append(next_prototype_id)
            prototype_thresholds.append(recommended_threshold)
            prototype_sample_counts.append(int(item["sample_count"]))
            prototype_avg_qualities.append(float(item["avg_quality"]))
            prototype_source_run_ids.append(resolved_source_run_id)
            prototype_items.append(
                {
                    "prototype_id": next_prototype_id,
                    "sample_count": item["sample_count"],
                    "avg_quality": item["avg_quality"],
                    "source_run_id": resolved_source_run_id,
                }
            )
            next_prototype_id += 1
        item = dict(meta[cluster_id])
        item["sample_count"] = int(deduped_matrix.shape[0])
        item["raw_sample_count"] = len(grouped[cluster_id])
        item["prototype_count"] = len(person_prototypes)
        item["recommended_threshold"] = recommended_threshold
        item["prototypes"] = prototype_items
        persons.append(item)

    prototype_matrix = np.vstack(prototypes).astype(np.float32) if prototypes else np.zeros((0, 512), dtype=np.float32)
    cluster_id_array = np.asarray(prototype_cluster_ids, dtype=np.int64)
    prototype_id_array = np.asarray(prototype_ids, dtype=np.int64)
    threshold_array = np.asarray(prototype_thresholds, dtype=np.float32)
    prototype_sample_count_array = np.asarray(prototype_sample_counts, dtype=np.int32)
    prototype_avg_quality_array = np.asarray(prototype_avg_qualities, dtype=np.float32)
    prototype_source_run_id_array = np.asarray(prototype_source_run_ids, dtype=f"<U{max(1, max((len(value) for value in prototype_source_run_ids), default=1))}")
    index_path = output_dir / INDEX_FILE
    manifest_path = output_dir / MANIFEST_FILE
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    version_dir = output_dir / "versions" / model_version
    previous_model_version = current_face_index_version(output_dir)
    previous_version_dir = preserve_current_face_index_version(output_dir)
    _save_npz_project_file(
        index_path,
        prototypes=prototype_matrix,
        centroids=prototype_matrix,
        cluster_ids=cluster_id_array,
        prototype_ids=prototype_id_array,
        thresholds=threshold_array,
        prototype_sample_counts=prototype_sample_count_array,
        prototype_avg_qualities=prototype_avg_quality_array,
        prototype_source_run_ids=prototype_source_run_id_array,
    )
    manifest = {
        "format": "FaceAlbumManager.face_index",
        "version": 2,
        "model_version": model_version,
        "model_type": "multi_prototype_centroid",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "index_file": INDEX_FILE,
        "version_dir": str(version_dir),
        "source_run_id": resolved_source_run_id,
        "source_run": source_run,
        "source_mode": source_mode,
        "threshold": DEFAULT_THRESHOLD,
        "default_threshold": DEFAULT_THRESHOLD,
        "default_margin": DEFAULT_MARGIN,
        "prototype_strategy": prototype_strategy_manifest(samples_per_person),
        "vector_dim": int(prototype_matrix.shape[1]) if prototype_matrix.size else 512,
        "person_count": len(persons),
        "prototype_count": len(prototypes),
        "source_face_count": int(source_stats["face_count"] or 0),
        "source_person_count": int(source_stats["person_count"] or 0),
        "source_latest_updated_at": source_stats["latest_updated_at"],
        "persons": persons,
    }
    _write_text_project_file(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    version_dir.mkdir(parents=True, exist_ok=True)
    _copy_project_file(index_path, version_dir / INDEX_FILE)
    _copy_project_file(manifest_path, version_dir / MANIFEST_FILE)
    result = {
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "model_version": model_version,
        "previous_model_version": previous_model_version,
        "version_dir": str(version_dir),
        "previous_version_dir": previous_version_dir,
        "source_run_id": resolved_source_run_id,
        "source_run": source_run,
        "source_mode": source_mode,
        "person_count": len(persons),
        "prototype_count": len(prototypes),
        "vector_dim": manifest["vector_dim"],
    }
    result["event"] = record_face_index_event(
        "export_face_index",
        output_dir,
        model_version=model_version,
        previous_model_version=previous_model_version,
        source_mode=source_mode,
        source_run_id=resolved_source_run_id,
        source_run_status=source_run.get("status") if isinstance(source_run, dict) else None,
        person_count=len(persons),
        prototype_count=len(prototypes),
        vector_dim=manifest["vector_dim"],
        index_path=index_path,
        manifest_path=manifest_path,
        version_dir=version_dir,
        previous_version_dir=previous_version_dir,
    )
    return result


def apply_calibration_report(
    calibration_path: Path,
    index_dir: Path = FACE_MODEL_DIR,
    allow_model_mismatch: bool = False,
    allow_unsafe_quality_gate: bool = False,
    allow_non_isolated_evaluation: bool = False,
) -> dict[str, Any]:
    ensure_project_dirs()
    root = index_dir.expanduser().resolve()
    index_path = root / INDEX_FILE
    manifest_path = root / MANIFEST_FILE
    calibration_path = calibration_path.expanduser().resolve()
    if not index_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Face index not found in {root}. Run export first.")
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration report not found: {calibration_path}")

    report = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    if report.get("format") != "FaceAlbumManager.threshold_calibration":
        raise ValueError(f"Not a threshold calibration report: {calibration_path}")
    gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    gate_status = str(gate.get("status") or "").strip().lower()
    if (not gate_status or gate_status in BLOCKING_CALIBRATION_QUALITY_GATES) and not allow_unsafe_quality_gate:
        gate_label = gate_status or "missing"
        gate_message = str(gate.get("message") or "").strip()
        detail = f" ({gate_message})" if gate_message else ""
        raise ValueError(
            f"Calibration report quality gate is {gate_label}{detail}. "
            "Review risky confusions and rerun calibration before applying, "
            "or pass allow_unsafe_quality_gate=True for an explicit manual override."
        )
    isolation_issue = report_isolation_issue(report)
    if isolation_issue and not allow_non_isolated_evaluation:
        raise ValueError(
            f"Calibration report is not based on an isolated evaluation set: {isolation_issue}. "
            "Create a holdout manifest, exclude it from training, rerun calibration, "
            "or pass allow_non_isolated_evaluation=True for an explicit manual override."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    current_version = str(manifest.get("model_version") or "")
    report_version = str(report.get("index_model_version") or "")
    if report_version and current_version and report_version != current_version and not allow_model_mismatch:
        raise ValueError(
            f"Calibration report was generated for model {report_version}, "
            f"but current model is {current_version}."
        )

    with np.load(index_path, allow_pickle=False) as data:
        prototypes = np.asarray(data["prototypes"] if "prototypes" in data.files else data["centroids"], dtype=np.float32)
        cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int64)
        prototype_ids = np.asarray(
            data["prototype_ids"] if "prototype_ids" in data.files else np.arange(1, len(cluster_ids) + 1),
            dtype=np.int64,
        )
        prototype_sample_counts = np.asarray(
            data["prototype_sample_counts"] if "prototype_sample_counts" in data.files else np.zeros(len(cluster_ids), dtype=np.int32),
            dtype=np.int32,
        )
        prototype_avg_qualities = np.asarray(
            data["prototype_avg_qualities"] if "prototype_avg_qualities" in data.files else np.zeros(len(cluster_ids), dtype=np.float32),
            dtype=np.float32,
        )
        prototype_source_run_ids = np.asarray(
            data["prototype_source_run_ids"] if "prototype_source_run_ids" in data.files else np.full(len(cluster_ids), str(manifest.get("source_run_id") or "")),
        )
    recommended = report.get("recommended", {}) if isinstance(report, dict) else {}
    default_threshold = float(recommended.get("threshold", manifest.get("default_threshold", DEFAULT_THRESHOLD)))
    default_margin = float(recommended.get("margin", manifest.get("default_margin", DEFAULT_MARGIN)))
    person_thresholds_by_name = {
        str(item.get("label")): float(item.get("recommended_threshold"))
        for item in report.get("suggested_person_thresholds", [])
        if item.get("label") is not None and item.get("recommended_threshold") is not None
    }

    cluster_thresholds: dict[int, float] = {}
    for person in manifest.get("persons", []):
        cluster_id = int(person.get("cluster_id"))
        name = str(person.get("name") or "")
        threshold = float(person_thresholds_by_name.get(name, default_threshold))
        cluster_thresholds[cluster_id] = threshold
        person["recommended_threshold"] = threshold
        person["calibrated_threshold"] = threshold
        person["threshold_source"] = "calibration" if name in person_thresholds_by_name else "calibration_default"
        for prototype in person.get("prototypes", []):
            prototype["threshold"] = threshold

    thresholds = np.asarray(
        [cluster_thresholds.get(int(cluster_id), default_threshold) for cluster_id in cluster_ids],
        dtype=np.float32,
    )
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    version_dir = root / "versions" / model_version
    updated_manifest = dict(manifest)
    updated_manifest.update(
        {
            "version": max(3, int(manifest.get("version") or 2)),
            "model_version": model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "version_dir": str(version_dir),
            "previous_model_version": current_version or None,
            "threshold": default_threshold,
            "default_threshold": default_threshold,
            "default_margin": default_margin,
            "calibrated_at": datetime.now(timezone.utc).isoformat(),
            "calibration": {
                "report_path": str(calibration_path),
                "report_model_version": report_version or None,
                "allow_model_mismatch": bool(allow_model_mismatch),
                "allow_unsafe_quality_gate": bool(allow_unsafe_quality_gate),
                "allow_non_isolated_evaluation": bool(allow_non_isolated_evaluation),
                "quality_gate": gate,
                "isolation_issue": isolation_issue or None,
                "recommended": recommended,
            },
            "persons": manifest.get("persons", []),
        }
    )

    _save_npz_project_file(
        index_path,
        prototypes=prototypes,
        centroids=prototypes,
        cluster_ids=cluster_ids,
        prototype_ids=prototype_ids,
        thresholds=thresholds,
        prototype_sample_counts=prototype_sample_counts,
        prototype_avg_qualities=prototype_avg_qualities,
        prototype_source_run_ids=prototype_source_run_ids,
    )
    _write_text_project_file(manifest_path, json.dumps(updated_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    version_dir.mkdir(parents=True, exist_ok=True)
    _copy_project_file(index_path, version_dir / INDEX_FILE)
    _copy_project_file(manifest_path, version_dir / MANIFEST_FILE)
    result = {
        "ok": True,
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "model_version": model_version,
        "previous_model_version": current_version or None,
        "version_dir": str(version_dir),
        "calibration_report": str(calibration_path),
        "default_threshold": default_threshold,
        "default_margin": default_margin,
        "person_threshold_count": len(person_thresholds_by_name),
        "prototype_count": int(prototypes.shape[0]),
    }
    result["event"] = record_face_index_event(
        "apply_calibration",
        root,
        model_version=model_version,
        previous_model_version=current_version or None,
        calibration_report=calibration_path,
        report_model_version=report_version or None,
        quality_gate=gate,
        isolation_issue=isolation_issue or None,
        default_threshold=default_threshold,
        default_margin=default_margin,
        person_threshold_count=len(person_thresholds_by_name),
        prototype_count=int(prototypes.shape[0]),
        allow_model_mismatch=bool(allow_model_mismatch),
        allow_unsafe_quality_gate=bool(allow_unsafe_quality_gate),
        allow_non_isolated_evaluation=bool(allow_non_isolated_evaluation),
        index_path=index_path,
        manifest_path=manifest_path,
        version_dir=version_dir,
    )
    return result


def export_hard_negative_calibration_candidate(
    calibration_path: Path,
    index_dir: Path = FACE_MODEL_DIR,
    allow_model_mismatch: bool = False,
    allow_non_isolated_evaluation: bool = False,
    require_zero_wrong: bool = True,
) -> dict[str, Any]:
    ensure_project_dirs()
    root = index_dir.expanduser().resolve()
    index_path = root / INDEX_FILE
    manifest_path = root / MANIFEST_FILE
    calibration_path = calibration_path.expanduser().resolve()
    if not index_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Face index not found in {root}. Run export first.")
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration report not found: {calibration_path}")

    report = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    if report.get("format") != "FaceAlbumManager.threshold_calibration":
        raise ValueError(f"Not a threshold calibration report: {calibration_path}")

    isolation_issue = report_isolation_issue(report)
    if isolation_issue and not allow_non_isolated_evaluation:
        raise ValueError(
            f"Calibration report is not based on an isolated evaluation set: {isolation_issue}. "
            "Create a holdout manifest, exclude it from training, rerun calibration, "
            "or pass allow_non_isolated_evaluation=True for an explicit manual override."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    current_version = str(manifest.get("model_version") or "")
    report_version = str(report.get("index_model_version") or "")
    if report_version and current_version and report_version != current_version and not allow_model_mismatch:
        raise ValueError(
            f"Calibration report was generated for model {report_version}, "
            f"but current model is {current_version}."
        )

    hard_negative_thresholds = report.get("hard_negative_thresholds")
    if not isinstance(hard_negative_thresholds, list) or not hard_negative_thresholds:
        raise ValueError("Calibration report does not contain hard_negative_thresholds.")
    hard_negative_candidate = report.get("hard_negative_candidate")
    if not isinstance(hard_negative_candidate, dict) or not hard_negative_candidate:
        raise ValueError("Calibration report does not contain hard_negative_candidate metrics.")
    evaluated = int(hard_negative_candidate.get("evaluated") or 0)
    candidate_wrong = int(hard_negative_candidate.get("wrong") or 0)
    if evaluated <= 0:
        raise ValueError("Hard-negative candidate has no evaluated samples.")
    if require_zero_wrong and candidate_wrong > 0:
        raise ValueError(
            f"Hard-negative candidate still has {candidate_wrong} wrong predictions. "
            "Rerun calibration after improving samples or pass require_zero_wrong=False for manual experimentation."
        )

    recommended = report.get("recommended", {}) if isinstance(report.get("recommended"), dict) else {}
    default_threshold = float(
        hard_negative_candidate.get(
            "default_threshold",
            recommended.get("threshold", manifest.get("default_threshold", DEFAULT_THRESHOLD)),
        )
    )
    default_margin = float(
        hard_negative_candidate.get(
            "margin",
            recommended.get("margin", manifest.get("default_margin", DEFAULT_MARGIN)),
        )
    )
    person_thresholds_by_name: dict[str, float] = {}
    for item in hard_negative_thresholds:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        if not label or item.get("recommended_threshold") is None:
            continue
        try:
            value = float(item.get("recommended_threshold"))
        except (TypeError, ValueError):
            continue
        person_thresholds_by_name[label] = max(0.0, min(1.0, value))
    if not person_thresholds_by_name:
        raise ValueError("Hard-negative threshold suggestions do not contain valid person thresholds.")

    with np.load(index_path, allow_pickle=False) as data:
        prototypes = np.asarray(data["prototypes"] if "prototypes" in data.files else data["centroids"], dtype=np.float32)
        cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int64)
        prototype_ids = np.asarray(
            data["prototype_ids"] if "prototype_ids" in data.files else np.arange(1, len(cluster_ids) + 1),
            dtype=np.int64,
        )
        prototype_sample_counts = np.asarray(
            data["prototype_sample_counts"] if "prototype_sample_counts" in data.files else np.zeros(len(cluster_ids), dtype=np.int32),
            dtype=np.int32,
        )
        prototype_avg_qualities = np.asarray(
            data["prototype_avg_qualities"] if "prototype_avg_qualities" in data.files else np.zeros(len(cluster_ids), dtype=np.float32),
            dtype=np.float32,
        )
        prototype_source_run_ids = np.asarray(
            data["prototype_source_run_ids"] if "prototype_source_run_ids" in data.files else np.full(len(cluster_ids), str(manifest.get("source_run_id") or "")),
        )

    candidate_manifest = json.loads(json.dumps(manifest, ensure_ascii=False))
    persons = candidate_manifest.get("persons", [])
    if not isinstance(persons, list):
        persons = []
    cluster_thresholds: dict[int, float] = {}
    changed_persons: list[dict[str, Any]] = []
    for person in persons:
        if not isinstance(person, dict) or person.get("cluster_id") is None:
            continue
        cluster_id = int(person.get("cluster_id"))
        name = str(person.get("name") or "")
        threshold = float(person_thresholds_by_name.get(name, default_threshold))
        cluster_thresholds[cluster_id] = threshold
        old_threshold = float(person.get("calibrated_threshold", person.get("recommended_threshold", default_threshold)) or default_threshold)
        person["recommended_threshold"] = threshold
        person["calibrated_threshold"] = threshold
        person["threshold_source"] = "hard_negative_calibration" if name in person_thresholds_by_name else "hard_negative_default"
        for prototype in person.get("prototypes", []):
            if isinstance(prototype, dict):
                prototype["threshold"] = threshold
        if name in person_thresholds_by_name:
            changed_persons.append(
                {
                    "cluster_id": cluster_id,
                    "name": name,
                    "previous_threshold": round(old_threshold, 4),
                    "candidate_threshold": round(threshold, 4),
                }
            )

    thresholds = np.asarray(
        [cluster_thresholds.get(int(cluster_id), default_threshold) for cluster_id in cluster_ids],
        dtype=np.float32,
    )
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    version_dir = root / "versions" / model_version
    candidate_index_path = version_dir / INDEX_FILE
    candidate_manifest_path = version_dir / MANIFEST_FILE
    now = datetime.now(timezone.utc).isoformat()
    candidate_manifest.update(
        {
            "version": max(4, int(manifest.get("version") or 2)),
            "model_version": model_version,
            "created_at": now,
            "version_dir": str(version_dir),
            "previous_model_version": current_version or None,
            "source_model_version": current_version or None,
            "threshold": default_threshold,
            "default_threshold": default_threshold,
            "default_margin": default_margin,
            "candidate": True,
            "candidate_kind": "hard_negative_person_thresholds",
            "candidate_status": "not_installed",
            "calibrated_at": now,
            "calibration": {
                "mode": "hard_negative_candidate",
                "report_path": str(calibration_path),
                "report_model_version": report_version or None,
                "allow_model_mismatch": bool(allow_model_mismatch),
                "allow_non_isolated_evaluation": bool(allow_non_isolated_evaluation),
                "require_zero_wrong": bool(require_zero_wrong),
                "quality_gate": report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {},
                "isolation_issue": isolation_issue or None,
                "recommended": recommended,
                "hard_negative_candidate": hard_negative_candidate,
                "hard_negative_threshold_count": len(person_thresholds_by_name),
                "changed_persons": changed_persons,
            },
            "persons": persons,
        }
    )

    version_dir.mkdir(parents=True, exist_ok=True)
    _save_npz_project_file(
        candidate_index_path,
        prototypes=prototypes,
        centroids=prototypes,
        cluster_ids=cluster_ids,
        prototype_ids=prototype_ids,
        thresholds=thresholds,
        prototype_sample_counts=prototype_sample_counts,
        prototype_avg_qualities=prototype_avg_qualities,
        prototype_source_run_ids=prototype_source_run_ids,
    )
    _write_text_project_file(candidate_manifest_path, json.dumps(candidate_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    validation = validate_face_index_files(candidate_index_path, candidate_manifest_path)
    result = {
        "ok": bool(validation.get("ok")),
        "installed": False,
        "current_model_version": current_version or None,
        "model_version": model_version,
        "candidate_kind": "hard_negative_person_thresholds",
        "candidate_status": "not_installed",
        "index_path": str(candidate_index_path),
        "manifest_path": str(candidate_manifest_path),
        "version_dir": str(version_dir),
        "calibration_report": str(calibration_path),
        "report_model_version": report_version or None,
        "default_threshold": default_threshold,
        "default_margin": default_margin,
        "person_threshold_count": len(person_thresholds_by_name),
        "changed_person_count": len(changed_persons),
        "prototype_count": int(prototypes.shape[0]),
        "candidate_metrics": hard_negative_candidate,
        "validation": validation,
        "will_replace_current": False,
        "will_write_database": False,
        "original_media_untouched": True,
    }
    result["event"] = record_face_index_event(
        "export_hard_negative_calibration_candidate",
        root,
        model_version=model_version,
        previous_model_version=current_version or None,
        source_model_version=current_version or None,
        candidate_kind="hard_negative_person_thresholds",
        candidate_status="not_installed",
        calibration_report=calibration_path,
        report_model_version=report_version or None,
        default_threshold=default_threshold,
        default_margin=default_margin,
        person_threshold_count=len(person_thresholds_by_name),
        changed_person_count=len(changed_persons),
        prototype_count=int(prototypes.shape[0]),
        candidate_metrics=hard_negative_candidate,
        validation=validation,
        index_path=candidate_index_path,
        manifest_path=candidate_manifest_path,
        version_dir=version_dir,
        will_replace_current=False,
        will_write_database=False,
        original_media_untouched=True,
    )
    return result


def preserve_current_face_index_version(index_dir: Path = FACE_MODEL_DIR) -> str | None:
    root = index_dir.expanduser().resolve()
    index_path = root / INDEX_FILE
    manifest_path = root / MANIFEST_FILE
    if not index_path.exists() or not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        manifest = {}
    version = str(manifest.get("model_version") or "").strip()
    if not version or Path(version).name != version:
        version = datetime.now(timezone.utc).strftime("pre-export-%Y%m%d-%H%M%S-%f")
    version_dir = root / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    version_index = version_dir / INDEX_FILE
    version_manifest = version_dir / MANIFEST_FILE
    if not version_index.exists():
        _copy_project_file(index_path, version_index)
    if not version_manifest.exists():
        _copy_project_file(manifest_path, version_manifest)
    return str(version_dir)


def refresh_face_index_source_run_snapshot(
    index_dir: Path = FACE_MODEL_DIR,
    source_run_id: str | None = None,
) -> dict[str, Any]:
    """Refresh manifest metadata after a training run reaches its final state."""
    ensure_project_dirs()
    root = index_dir.expanduser().resolve()
    manifest_path = root / MANIFEST_FILE
    if not manifest_path.exists():
        raise FileNotFoundError(f"Face index manifest not found in {root}. Run export first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    source_mode = str(manifest.get("source_mode") or "database").strip().lower()
    run_id = str(source_run_id or manifest.get("source_run_id") or "").strip()
    if source_mode != "training-run" or not run_id:
        return {
            "ok": False,
            "reason": "manifest_source_is_not_training_run",
            "source_mode": source_mode,
            "source_run_id": run_id or None,
            "manifest_path": str(manifest_path),
        }

    db = Database()
    source_run = resolve_face_index_source_run(db, run_id)
    if not source_run or source_run.get("missing"):
        raise ValueError(f"training run not found: {run_id}")
    with db.connect() as conn:
        source_stats = training_run_source_stats(conn, run_id)

    updated_manifest = dict(manifest)
    updated_manifest.update(
        {
            "source_run_id": run_id,
            "source_run": source_run,
            "source_mode": "training-run",
            "source_face_count": int(source_stats["face_count"] or 0),
            "source_person_count": int(source_stats["person_count"] or 0),
            "source_latest_updated_at": source_stats["latest_updated_at"],
            "source_run_refreshed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    _write_text_project_file(manifest_path, json.dumps(updated_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    version_dir_text = str(updated_manifest.get("version_dir") or "").strip()
    version_dir = Path(version_dir_text) if version_dir_text else root / "versions" / str(updated_manifest.get("model_version") or "")
    version_manifest_path = version_dir / MANIFEST_FILE
    if version_dir.exists():
        _write_text_project_file(version_manifest_path, json.dumps(updated_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "manifest_path": str(manifest_path),
        "version_manifest_path": str(version_manifest_path) if version_dir.exists() else None,
        "model_version": updated_manifest.get("model_version"),
        "source_run_id": run_id,
        "source_run": source_run,
        "source_run_status": source_run.get("status"),
        "source_face_count": int(source_stats["face_count"] or 0),
        "source_person_count": int(source_stats["person_count"] or 0),
    }


def classifier_restore_preview_for_model_version(model_version: str, index_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    try:
        from app.services.lightweight_classifier import classifier_restore_preview_for_face_index

        return classifier_restore_preview_for_face_index(model_version, index_dir)
    except Exception as exc:
        return {"available": False, "reason": "classifier_preview_failed", "error": str(exc)}


def restore_face_index_version(
    model_version: str,
    index_dir: Path = FACE_MODEL_DIR,
    *,
    allow_blocking_evidence: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    ensure_project_dirs()
    root = index_dir.expanduser().resolve()
    requested = str(model_version or "").strip()
    if not requested or requested in {".", ".."} or Path(requested).name != requested:
        raise ValueError("model_version must be a version directory name")

    index_path = root / INDEX_FILE
    manifest_path = root / MANIFEST_FILE
    versions_root = root / "versions"
    source_dir = versions_root / requested
    source_index = source_dir / INDEX_FILE
    source_manifest = source_dir / MANIFEST_FILE
    if not source_index.exists() or not source_manifest.exists():
        raise FileNotFoundError(f"Face index version not found: {requested}")
    if not index_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Current face index not found in {root}.")

    source_integrity = face_index_file_integrity(source_index, source_manifest)
    current_integrity = face_index_file_integrity(index_path, manifest_path)
    source_validation = validate_face_index_files(source_index, source_manifest)
    if not source_validation.get("ok"):
        errors = ", ".join(str(item) for item in source_validation.get("errors", [])[:5])
        raise ValueError(f"Restore source face index validation failed for {requested}: {errors}")
    current_validation = validate_face_index_files(index_path, manifest_path)
    source_manifest_payload = json.loads(source_manifest.read_text(encoding="utf-8-sig"))
    current_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    previous_version = str(current_manifest.get("model_version") or "")
    restored_model_version = str(source_manifest_payload.get("model_version") or requested)
    same_version_restore = bool(previous_version and previous_version == restored_model_version)
    version_detail = face_index_version_detail(requested, root)
    evidence_state = version_detail.get("evidence_state") if isinstance(version_detail.get("evidence_state"), dict) else {}
    if evidence_state.get("blocking") and not allow_blocking_evidence and not same_version_restore:
        label = str(evidence_state.get("label") or evidence_state.get("state") or "blocking")
        reasons = [str(item) for item in evidence_state.get("reasons") or [] if str(item).strip()]
        reason_text = " ".join(reasons[:3])
        suffix = f" Reasons: {reason_text}" if reason_text else ""
        raise ValueError(
            f"Restore blocked by model evidence gate: {label}.{suffix} "
            "Pass allow_blocking_evidence=True only after an explicit local confirmation."
        )

    should_preserve_current = bool(previous_version and previous_version != restored_model_version)
    previous_dir = versions_root / previous_version if should_preserve_current else None
    classifier_preview = classifier_restore_preview_for_model_version(restored_model_version, root)
    base_result = {
        "ok": True,
        "dry_run": bool(dry_run),
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "restored_model_version": restored_model_version,
        "previous_model_version": previous_version or None,
        "version_dir": str(source_dir),
        "person_count": int(source_manifest_payload.get("person_count") or 0),
        "prototype_count": int(source_manifest_payload.get("prototype_count") or 0),
        "default_threshold": source_manifest_payload.get("default_threshold", source_manifest_payload.get("threshold")),
        "default_margin": source_manifest_payload.get("default_margin"),
        "evidence_state": evidence_state,
        "restore_preview": version_detail.get("restore_preview"),
        "allow_blocking_evidence": bool(allow_blocking_evidence),
        "would_preserve_current_version": should_preserve_current,
        "preserve_version_dir": str(previous_dir) if previous_dir else None,
        "source_integrity": source_integrity,
        "current_integrity": current_integrity,
        "source_validation": source_validation,
        "current_validation": current_validation,
        "classifier_restore_preview": classifier_preview,
    }
    if dry_run:
        return base_result

    if should_preserve_current:
        previous_dir = versions_root / previous_version
        previous_dir.mkdir(parents=True, exist_ok=True)
        previous_index = previous_dir / INDEX_FILE
        previous_manifest = previous_dir / MANIFEST_FILE
        if not previous_index.exists():
            _copy_project_file(index_path, previous_index)
        if not previous_manifest.exists():
            _copy_project_file(manifest_path, previous_manifest)

    _copy_project_file(source_index, index_path)
    restored_manifest = dict(source_manifest_payload)
    if restored_manifest.get("candidate"):
        restored_manifest["candidate_status"] = "installed"
        restored_manifest["installed_at"] = datetime.now(timezone.utc).isoformat()
        restored_manifest["installed_from_version_dir"] = str(source_dir)
    restored_manifest["previous_model_version"] = previous_version or None
    _write_text_project_file(manifest_path, json.dumps(restored_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    base_result.update(
        {
            "dry_run": False,
            "restored_model_version": str(restored_manifest.get("model_version") or requested),
            "person_count": int(restored_manifest.get("person_count") or 0),
            "prototype_count": int(restored_manifest.get("prototype_count") or 0),
            "default_threshold": restored_manifest.get("default_threshold", restored_manifest.get("threshold")),
            "default_margin": restored_manifest.get("default_margin"),
        }
    )
    base_result["event"] = record_face_index_event(
        "restore_face_index_version",
        root,
        model_version=str(restored_manifest.get("model_version") or requested),
        previous_model_version=previous_version or None,
        requested_model_version=requested,
        allow_blocking_evidence=bool(allow_blocking_evidence),
        evidence_state=evidence_state,
        restore_preview=version_detail.get("restore_preview"),
        classifier_restore_preview=classifier_preview,
        classifier_will_be_stale=bool(classifier_preview.get("current_classifier_will_be_stale")),
        classifier_compatible_after_restore=bool(classifier_preview.get("current_classifier_compatible_after_restore")),
        current_classifier_version=classifier_preview.get("current_classifier_version"),
        recommended_classifier_version=classifier_preview.get("recommended_classifier_version"),
        person_count=int(restored_manifest.get("person_count") or 0),
        prototype_count=int(restored_manifest.get("prototype_count") or 0),
        default_threshold=restored_manifest.get("default_threshold", restored_manifest.get("threshold")),
        default_margin=restored_manifest.get("default_margin"),
        index_path=index_path,
        manifest_path=manifest_path,
        version_dir=source_dir,
        preserve_version_dir=previous_dir if previous_dir else None,
    )
    return base_result


def face_index_version_detail(model_version: str, index_dir: Path = FACE_MODEL_DIR, *, top_people_limit: int = 12) -> dict[str, Any]:
    root = index_dir.expanduser().resolve()
    requested = str(model_version or "").strip()
    if not requested or requested in {".", ".."} or Path(requested).name != requested:
        raise ValueError("model_version must be a version directory name")

    version_dir = root / "versions" / requested
    index_path = version_dir / INDEX_FILE
    manifest_path = version_dir / MANIFEST_FILE
    if not index_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Face index version not found: {requested}")

    integrity = face_index_file_integrity(index_path, manifest_path)
    validation = validate_face_index_files(index_path, manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    persons = manifest.get("persons", [])
    if not isinstance(persons, list):
        persons = []
    top_people = sorted(
        [item for item in persons if isinstance(item, dict)],
        key=lambda item: (
            int(item.get("sample_count") or 0),
            int(item.get("face_count") or 0),
            float(item.get("avg_quality") or 0.0),
        ),
        reverse=True,
    )[: max(1, min(50, int(top_people_limit)))]
    source_run = manifest.get("source_run") if isinstance(manifest.get("source_run"), dict) else {}
    source_config = source_run.get("config") if isinstance(source_run.get("config"), dict) else {}
    prototype_strategy = manifest.get("prototype_strategy") if isinstance(manifest.get("prototype_strategy"), dict) else {}
    match_strategy = prototype_strategy.get("match") if isinstance(prototype_strategy.get("match"), dict) else {}
    threshold_strategy = prototype_strategy.get("threshold") if isinstance(prototype_strategy.get("threshold"), dict) else {}
    evidence_reports = model_version_evidence_reports(str(manifest.get("model_version") or requested))
    evidence_state = model_version_evidence_state(evidence_reports)
    restore_preview = model_version_restore_preview(manifest, evidence_reports, root)
    classifier_preview = classifier_restore_preview_for_model_version(str(manifest.get("model_version") or requested), root)
    return {
        "model_version": str(manifest.get("model_version") or requested),
        "created_at": manifest.get("created_at"),
        "model_type": manifest.get("model_type"),
        "version": manifest.get("version"),
        "version_dir": str(version_dir),
        "manifest_path": str(manifest_path),
        "index_path": str(index_path),
        "index_size": index_path.stat().st_size,
        "manifest_size": manifest_path.stat().st_size,
        "integrity": integrity,
        "validation": validation,
        "validation_ok": bool(validation.get("ok")),
        "index_sha256": integrity["index"]["sha256"],
        "manifest_sha256": integrity["manifest"]["sha256"],
        "source_mode": manifest.get("source_mode", "database"),
        "source_run_id": manifest.get("source_run_id"),
        "source_run": source_run,
        "source_root": source_run.get("root") or None,
        "source_status": source_run.get("status") or None,
        "source_started_at": source_run.get("started_at") or None,
        "source_finished_at": source_run.get("finished_at") or None,
        "source_total_files": int(source_run.get("total_files") or 0),
        "source_completed_files": int(source_run.get("completed_files") or 0),
        "source_selected_faces": int(source_run.get("selected_faces") or 0),
        "source_rejected_faces": int(source_run.get("rejected_faces") or 0),
        "strict_holdout_source": bool(source_run.get("strict_holdout_source")),
        "exclude_holdout_manifest": source_config.get("exclude_holdout_manifest") or source_run.get("exclude_holdout_manifest"),
        "excluded_holdout_files": int(source_config.get("excluded_holdout_files") or source_run.get("excluded_holdout_files") or 0),
        "vector_dim": int(manifest.get("vector_dim") or 0),
        "person_count": int(manifest.get("person_count") or 0),
        "prototype_count": int(manifest.get("prototype_count") or 0),
        "source_face_count": int(manifest.get("source_face_count") or 0),
        "source_person_count": int(manifest.get("source_person_count") or 0),
        "default_threshold": manifest.get("default_threshold", manifest.get("threshold")),
        "default_margin": manifest.get("default_margin"),
        "match_strategy": {
            "metric": match_strategy.get("metric", "cosine"),
            "requires_top1_threshold": bool(match_strategy.get("requires_top1_threshold", True)),
            "requires_top1_top2_margin": bool(match_strategy.get("requires_top1_top2_margin", True)),
        },
        "threshold_strategy": threshold_strategy,
        "top_people": [
            {
                "cluster_id": item.get("cluster_id"),
                "name": item.get("name"),
                "review_status": item.get("review_status"),
                "face_count": int(item.get("face_count") or 0),
                "sample_count": int(item.get("sample_count") or 0),
                "prototype_count": int(item.get("prototype_count") or 0),
                "avg_quality": float(item.get("avg_quality") or 0.0),
                "recommended_threshold": item.get("recommended_threshold"),
            }
            for item in top_people
        ],
        "reports": evidence_reports,
        "evidence_state": evidence_state,
        "restore_preview": restore_preview,
        "classifier_restore_preview": classifier_preview,
    }


def model_version_restore_preview(
    selected_manifest: dict[str, Any],
    selected_reports: dict[str, Any],
    index_dir: Path = FACE_MODEL_DIR,
) -> dict[str, Any]:
    current_manifest_path = index_dir / MANIFEST_FILE
    if not current_manifest_path.exists():
        return {"available": False, "reason": "current_manifest_missing"}
    try:
        current_manifest = json.loads(current_manifest_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"available": False, "reason": "current_manifest_unreadable", "error": str(exc)}

    selected_version = str(selected_manifest.get("model_version") or "").strip()
    current_version = str(current_manifest.get("model_version") or "").strip()
    current_reports = model_version_evidence_reports(current_version) if current_version else {}
    current_state = model_version_evidence_state(current_reports) if current_reports else {}
    comparison = selected_reports.get("comparison") if isinstance(selected_reports.get("comparison"), dict) else {}
    baseline = comparison.get("baseline_model") if isinstance(comparison.get("baseline_model"), dict) else {}
    candidate = comparison.get("candidate_model") if isinstance(comparison.get("candidate_model"), dict) else {}
    comparison_versions = {
        str(baseline.get("model_version") or "").strip(),
        str(candidate.get("model_version") or "").strip(),
    }
    return {
        "available": True,
        "current_model_version": current_version or None,
        "selected_model_version": selected_version or None,
        "is_current": bool(selected_version and current_version and selected_version == current_version),
        "current_created_at": current_manifest.get("created_at"),
        "current_model_type": current_manifest.get("model_type"),
        "current_person_count": int(current_manifest.get("person_count") or 0),
        "current_prototype_count": int(current_manifest.get("prototype_count") or 0),
        "current_source_face_count": int(current_manifest.get("source_face_count") or 0),
        "person_count_delta": int(selected_manifest.get("person_count") or 0) - int(current_manifest.get("person_count") or 0),
        "prototype_count_delta": int(selected_manifest.get("prototype_count") or 0) - int(current_manifest.get("prototype_count") or 0),
        "source_face_count_delta": int(selected_manifest.get("source_face_count") or 0) - int(current_manifest.get("source_face_count") or 0),
        "current_evidence_state": current_state,
        "comparison_against_current": bool(selected_version and current_version and selected_version != current_version and {selected_version, current_version} <= comparison_versions),
        "current_role_in_comparison": (
            "baseline"
            if current_version and current_version == str(baseline.get("model_version") or "").strip()
            else ("candidate" if current_version and current_version == str(candidate.get("model_version") or "").strip() else None)
        ),
        "selected_role_in_comparison": comparison.get("role"),
    }


def model_version_evidence_reports(model_version: str, export_dir: Path = EXPORT_DIR) -> dict[str, Any]:
    version = str(model_version or "").strip()
    if not version:
        return {"evaluation": None, "calibration": None, "comparison": None}
    return {
        "evaluation": _latest_matching_report_summary(
            export_dir,
            pattern="evaluation_*.json",
            model_version=version,
            summary_builder=_evaluation_evidence_summary,
        ),
        "calibration": _latest_matching_report_summary(
            export_dir,
            pattern="calibration_*.json",
            model_version=version,
            summary_builder=_calibration_evidence_summary,
        ),
        "comparison": _latest_matching_comparison_summary(export_dir, model_version=version),
    }


def model_version_evidence_state(reports: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    state = "watch"
    label = "需要复核"

    evaluation = reports.get("evaluation") if isinstance(reports.get("evaluation"), dict) else None
    calibration = reports.get("calibration") if isinstance(reports.get("calibration"), dict) else None
    comparison = reports.get("comparison") if isinstance(reports.get("comparison"), dict) else None

    if not evaluation:
        return {
            "state": "missing",
            "label": "缺少评估",
            "blocking": True,
            "reasons": ["没有找到匹配这个模型版本的评估报告，恢复前建议先评估。"],
        }

    evaluation_gate = _quality_gate_status(evaluation)
    if evaluation_gate in BLOCKING_CALIBRATION_QUALITY_GATES:
        state = "unsafe"
        label = "评估风险"
        reasons.append(f"评估质量门为 {evaluation_gate}。")
    else:
        reasons.append(f"评估质量门为 {evaluation_gate or 'unknown'}。")

    if not _strict_holdout_report(evaluation):
        state = "unsafe" if state == "unsafe" else "watch"
        label = "需要复核" if state != "unsafe" else label
        reasons.append("评估未证明来自严格隔离的 holdout。")

    if calibration:
        calibration_gate = _quality_gate_status(calibration)
        if calibration_gate in BLOCKING_CALIBRATION_QUALITY_GATES:
            if _calibration_current_index_has_no_wrong(calibration):
                reasons.append(
                    f"校准候选质量门为 {calibration_gate}，但当前索引在校准集中 0 次误识别；不应用该候选即可。"
                )
            else:
                state = "unsafe"
                label = "校准风险"
                reasons.append(f"校准质量门为 {calibration_gate}。")
    else:
        reasons.append("没有找到匹配这个版本的校准报告。")

    if comparison:
        role = str(comparison.get("role") or "")
        verdict = str(comparison.get("verdict") or "")
        if role == "candidate" and verdict == "candidate_worse":
            state = "unsafe"
            label = "候选更差"
            reasons.append("最近比较报告判定这个版本作为候选更差。")
        elif role == "baseline" and verdict == "candidate_worse":
            if state != "unsafe":
                state = "favorable"
                label = "基线更稳"
            reasons.append("最近比较报告显示候选比这个基线差。")
        elif role == "candidate" and verdict == "candidate_better":
            if state != "unsafe":
                state = "favorable"
                label = "候选更好"
            reasons.append("最近比较报告显示这个候选优于基线。")
        elif role == "baseline" and verdict == "candidate_better":
            state = "watch" if state != "unsafe" else state
            label = "已有更优候选" if state != "unsafe" else label
            reasons.append("最近比较报告显示另一个候选优于这个基线。")
    else:
        reasons.append("没有找到匹配这个版本的比较报告。")

    return {
        "state": state,
        "label": label,
        "blocking": state in {"missing", "unsafe"},
        "reasons": reasons[:5],
    }


def _quality_gate_status(report: dict[str, Any]) -> str:
    gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    return str(gate.get("status") or "").strip()


def _strict_holdout_report(report: dict[str, Any]) -> bool:
    provenance = report.get("holdout_provenance") if isinstance(report.get("holdout_provenance"), dict) else {}
    return bool(report.get("evaluation_mode") == "holdout_manifest" and provenance.get("strict_holdout") is True)


def _calibration_current_index_has_no_wrong(report: dict[str, Any]) -> bool:
    current_index = report.get("current_index") if isinstance(report.get("current_index"), dict) else {}
    if not current_index:
        return False
    try:
        evaluated = int(current_index.get("evaluated") or 0)
        wrong = int(current_index.get("wrong") or 0)
    except (TypeError, ValueError):
        return False
    return evaluated > 0 and wrong == 0


def _latest_matching_report_summary(
    export_dir: Path,
    *,
    pattern: str,
    model_version: str,
    summary_builder: Any,
) -> dict[str, Any] | None:
    if not export_dir.exists():
        return None
    for path in sorted(export_dir.glob(pattern), key=lambda item: item.stat().st_mtime, reverse=True):
        data = _read_report_json(path)
        if not isinstance(data, dict):
            continue
        if str(data.get("index_model_version") or "").strip() != model_version:
            continue
        return summary_builder(path, data)
    return None


def _latest_matching_comparison_summary(export_dir: Path, *, model_version: str) -> dict[str, Any] | None:
    if not export_dir.exists():
        return None
    for path in sorted(export_dir.glob("evaluation_compare_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        data = _read_report_json(path)
        if not isinstance(data, dict):
            continue
        baseline = data.get("baseline_model") if isinstance(data.get("baseline_model"), dict) else {}
        candidate = data.get("candidate_model") if isinstance(data.get("candidate_model"), dict) else {}
        baseline_version = str(baseline.get("model_version") or "").strip()
        candidate_version = str(candidate.get("model_version") or "").strip()
        if model_version not in {baseline_version, candidate_version}:
            continue
        role = "baseline" if model_version == baseline_version else "candidate"
        return {
            "name": path.name,
            "path": str(path),
            "created_at": _report_created_at(path, data),
            "role": role,
            "verdict": data.get("verdict"),
            "metrics": data.get("metrics") if isinstance(data.get("metrics"), dict) else {},
            "baseline_model": baseline,
            "candidate_model": candidate,
            "action_items": data.get("action_items", [])[:3] if isinstance(data.get("action_items"), list) else [],
        }
    return None


def _evaluation_evidence_summary(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    confusions = data.get("confusions", [])
    action_items = data.get("action_items", [])
    return {
        "name": path.name,
        "path": str(path),
        "created_at": _report_created_at(path, data),
        "evaluation_mode": data.get("evaluation_mode"),
        "quality_gate": data.get("quality_gate") if isinstance(data.get("quality_gate"), dict) else {},
        "summary": data.get("summary") if isinstance(data.get("summary"), dict) else {},
        "holdout_provenance": data.get("holdout_provenance") if isinstance(data.get("holdout_provenance"), dict) else {},
        "confusion_count": len(confusions) if isinstance(confusions, list) else 0,
        "action_items": action_items[:3] if isinstance(action_items, list) else [],
    }


def _calibration_evidence_summary(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    action_items = data.get("action_items", [])
    return {
        "name": path.name,
        "path": str(path),
        "created_at": _report_created_at(path, data),
        "evaluation_mode": data.get("evaluation_mode"),
        "quality_gate": data.get("quality_gate") if isinstance(data.get("quality_gate"), dict) else {},
        "recommended": data.get("recommended") if isinstance(data.get("recommended"), dict) else {},
        "current_index": data.get("current_index") if isinstance(data.get("current_index"), dict) else {},
        "summary": data.get("summary") if isinstance(data.get("summary"), dict) else {},
        "holdout_provenance": data.get("holdout_provenance") if isinstance(data.get("holdout_provenance"), dict) else {},
        "action_items": action_items[:3] if isinstance(action_items, list) else [],
    }


def _read_report_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _report_created_at(path: Path, data: dict[str, Any]) -> str:
    created_at = str(data.get("created_at") or "").strip()
    if created_at:
        return created_at
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def prototype_strategy_manifest(samples_per_person: int) -> dict[str, Any]:
    return {
        "feature": "insightface_embedding_512",
        "dedupe": {
            "method": "quality_ordered_cosine_greedy",
            "max_similarity": PROTOTYPE_DEDUPE_MAX_SIMILARITY,
        },
        "prototype_builder": {
            "method": "dbscan_cosine_centroid",
            "fallback": "single_centroid",
            "small_sample_single_centroid_below": PROTOTYPE_SINGLE_CENTROID_BELOW,
            "max_prototypes_per_person": PROTOTYPE_MAX_PER_PERSON,
            "samples_per_person_cap": int(samples_per_person),
            "dbscan_eps": PROTOTYPE_DBSCAN_EPS,
            "dbscan_min_samples_min": PROTOTYPE_DBSCAN_MIN_SAMPLES_MIN,
            "dbscan_min_samples_max": PROTOTYPE_DBSCAN_MIN_SAMPLES_MAX,
            "dbscan_min_samples_divisor": PROTOTYPE_DBSCAN_MIN_SAMPLES_DIVISOR,
        },
        "threshold": {
            "method": "intra_person_percentile_minus_margin",
            "percentile": PROTOTYPE_THRESHOLD_PERCENTILE,
            "margin": PROTOTYPE_THRESHOLD_MARGIN,
            "min": PROTOTYPE_THRESHOLD_MIN,
            "max": PROTOTYPE_THRESHOLD_MAX,
            "default": DEFAULT_THRESHOLD,
        },
        "match": {
            "metric": "cosine",
            "default_margin": DEFAULT_MARGIN,
            "requires_top1_threshold": True,
            "requires_top1_top2_margin": True,
        },
    }


def dedupe_embeddings(matrix: np.ndarray, qualities: np.ndarray, max_similarity: float = PROTOTYPE_DEDUPE_MAX_SIMILARITY) -> tuple[np.ndarray, np.ndarray]:
    if matrix.size == 0:
        return matrix.astype(np.float32), qualities.astype(np.float32)
    vectors = np.asarray(matrix, dtype=np.float32)
    quality_array = np.asarray(qualities, dtype=np.float32)
    if quality_array.shape[0] != vectors.shape[0]:
        quality_array = np.zeros((vectors.shape[0],), dtype=np.float32)
    order = np.argsort(-quality_array)
    kept_indices: list[int] = []
    kept_vectors: list[np.ndarray] = []
    for index in order:
        vector = normalize_embedding(vectors[int(index)])
        if not kept_vectors:
            kept_indices.append(int(index))
            kept_vectors.append(vector)
            continue
        sims = np.vstack(kept_vectors) @ vector
        if float(np.max(sims)) < max_similarity:
            kept_indices.append(int(index))
            kept_vectors.append(vector)
    if not kept_vectors:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    kept_quality = quality_array[np.asarray(kept_indices, dtype=np.int64)]
    return np.vstack(kept_vectors).astype(np.float32), kept_quality.astype(np.float32)


def build_person_prototypes(matrix: np.ndarray, qualities: np.ndarray, max_prototypes: int = PROTOTYPE_MAX_PER_PERSON) -> list[dict[str, Any]]:
    vectors = np.asarray(matrix, dtype=np.float32)
    if vectors.size == 0:
        return []
    quality_array = np.asarray(qualities, dtype=np.float32)
    if quality_array.shape[0] != vectors.shape[0]:
        quality_array = np.zeros((vectors.shape[0],), dtype=np.float32)
    if vectors.shape[0] < PROTOTYPE_SINGLE_CENTROID_BELOW:
        return [prototype_from_indices(vectors, quality_array, list(range(vectors.shape[0])))]

    labels = cluster_for_prototypes(vectors)
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        if int(label) >= 0:
            groups.setdefault(int(label), []).append(index)
    if not groups:
        return [prototype_from_indices(vectors, quality_array, list(range(vectors.shape[0])))]

    ranked_groups = sorted(
        groups.values(),
        key=lambda indices: (len(indices), float(np.mean(quality_array[indices])) if indices else 0.0),
        reverse=True,
    )
    items = [prototype_from_indices(vectors, quality_array, indices) for indices in ranked_groups[:max_prototypes]]
    return [item for item in items if item["sample_count"] > 0] or [prototype_from_indices(vectors, quality_array, list(range(vectors.shape[0])))]


def cluster_for_prototypes(matrix: np.ndarray) -> np.ndarray:
    sample_count = int(matrix.shape[0])
    min_samples = max(
        PROTOTYPE_DBSCAN_MIN_SAMPLES_MIN,
        min(PROTOTYPE_DBSCAN_MIN_SAMPLES_MAX, sample_count // PROTOTYPE_DBSCAN_MIN_SAMPLES_DIVISOR),
    )
    try:
        from sklearn.cluster import DBSCAN  # type: ignore

        return DBSCAN(eps=PROTOTYPE_DBSCAN_EPS, min_samples=min_samples, metric="cosine", n_jobs=-1).fit_predict(matrix).astype(int)
    except Exception:
        vectors = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
        labels = np.full(sample_count, -1, dtype=int)
        visited = np.zeros(sample_count, dtype=bool)
        cluster_id = 0
        for index in range(sample_count):
            if visited[index]:
                continue
            visited[index] = True
            sims = vectors @ vectors[index]
            neighbors = np.where((1.0 - sims) <= PROTOTYPE_DBSCAN_EPS)[0].astype(int).tolist()
            if len(neighbors) < min_samples:
                continue
            labels[index] = cluster_id
            seeds = [item for item in neighbors if item != index]
            while seeds:
                current = seeds.pop()
                if not visited[current]:
                    visited[current] = True
                    current_sims = vectors @ vectors[current]
                    current_neighbors = np.where((1.0 - current_sims) <= PROTOTYPE_DBSCAN_EPS)[0].astype(int).tolist()
                    if len(current_neighbors) >= min_samples:
                        for item in current_neighbors:
                            if item not in seeds:
                                seeds.append(item)
                if labels[current] == -1:
                    labels[current] = cluster_id
            cluster_id += 1
        return labels


def prototype_from_indices(vectors: np.ndarray, qualities: np.ndarray, indices: list[int]) -> dict[str, Any]:
    if not indices:
        return {"vector": np.zeros((512,), dtype=np.float32), "sample_count": 0, "avg_quality": 0.0}
    matrix = vectors[np.asarray(indices, dtype=np.int64)]
    centroid = normalize_embedding(matrix.mean(axis=0))
    avg_quality = float(np.mean(qualities[np.asarray(indices, dtype=np.int64)])) if qualities.size else 0.0
    return {"vector": centroid, "sample_count": len(indices), "avg_quality": avg_quality}


def recommend_threshold(samples: np.ndarray, prototypes: list[dict[str, Any]]) -> float:
    if samples.size == 0 or not prototypes:
        return DEFAULT_THRESHOLD
    prototype_matrix = np.vstack([item["vector"] for item in prototypes]).astype(np.float32)
    scores = samples @ prototype_matrix.T
    best_scores = np.max(scores, axis=1)
    if best_scores.size < 4:
        return DEFAULT_THRESHOLD
    threshold = float(np.percentile(best_scores, PROTOTYPE_THRESHOLD_PERCENTILE) - PROTOTYPE_THRESHOLD_MARGIN)
    return max(PROTOTYPE_THRESHOLD_MIN, min(PROTOTYPE_THRESHOLD_MAX, threshold))


def latest_training_run_id(db: Database) -> str | None:
    source_run = resolve_face_index_source_run(db)
    if not source_run:
        return None
    run_id = source_run.get("id")
    return str(run_id) if run_id else None


def list_face_index_versions(index_dir: Path = FACE_MODEL_DIR, limit: int = 50) -> list[dict[str, Any]]:
    versions_root = index_dir / "versions"
    if not versions_root.exists():
        return []
    items: list[dict[str, Any]] = []
    for version_dir in versions_root.iterdir():
        if not version_dir.is_dir():
            continue
        manifest_path = version_dir / MANIFEST_FILE
        index_path = version_dir / INDEX_FILE
        if not manifest_path.exists() or not index_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            items.append({"model_version": version_dir.name, "version_dir": str(version_dir), "error": str(exc)})
            continue
        source_run = manifest.get("source_run") if isinstance(manifest.get("source_run"), dict) else {}
        integrity = face_index_file_integrity(index_path, manifest_path)
        validation = validate_face_index_files(index_path, manifest_path)
        items.append(
            {
                "model_version": manifest.get("model_version", version_dir.name),
                "created_at": manifest.get("created_at"),
                "model_type": manifest.get("model_type"),
                "previous_model_version": manifest.get("previous_model_version"),
                "source_mode": manifest.get("source_mode", "database"),
                "person_count": int(manifest.get("person_count") or 0),
                "prototype_count": int(manifest.get("prototype_count") or 0),
                "source_face_count": int(manifest.get("source_face_count") or 0),
                "vector_dim": int(manifest.get("vector_dim") or 0),
                "source_run_id": manifest.get("source_run_id"),
                "source_run_status": source_run.get("status"),
                "strict_holdout_source": bool(source_run.get("strict_holdout_source")),
                "version_dir": str(version_dir),
                "manifest_path": str(manifest_path),
                "index_path": str(index_path),
                "index_size": index_path.stat().st_size,
                "manifest_size": manifest_path.stat().st_size,
                "integrity": integrity,
                "validation": validation,
                "validation_ok": bool(validation.get("ok")),
                "index_sha256": integrity["index"]["sha256"],
                "manifest_sha256": integrity["manifest"]["sha256"],
            }
        )
    items.sort(key=lambda item: str(item.get("created_at") or item.get("model_version") or ""), reverse=True)
    return items[: max(1, int(limit))]


def load_face_index(index_dir: Path = FACE_MODEL_DIR) -> LoadedFaceIndex:
    root = index_dir.expanduser().resolve()
    index_path = root / INDEX_FILE
    manifest_path = root / MANIFEST_FILE
    if not index_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Face index not found in {root}. Run export first.")
    data = np.load(index_path, allow_pickle=False)
    prototypes = np.asarray(data["prototypes"] if "prototypes" in data.files else data["centroids"], dtype=np.float32)
    cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int64)
    prototype_ids = np.asarray(data["prototype_ids"] if "prototype_ids" in data.files else np.arange(1, len(cluster_ids) + 1), dtype=np.int64)
    thresholds = np.asarray(data["thresholds"] if "thresholds" in data.files else np.full(len(cluster_ids), DEFAULT_THRESHOLD), dtype=np.float32)
    prototype_sample_counts = np.asarray(
        data["prototype_sample_counts"] if "prototype_sample_counts" in data.files else np.zeros(len(cluster_ids), dtype=np.int32),
        dtype=np.int32,
    )
    prototype_avg_qualities = np.asarray(
        data["prototype_avg_qualities"] if "prototype_avg_qualities" in data.files else np.zeros(len(cluster_ids), dtype=np.float32),
        dtype=np.float32,
    )
    prototype_source_run_ids = np.asarray(
        data["prototype_source_run_ids"] if "prototype_source_run_ids" in data.files else np.full(len(cluster_ids), ""),
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    names = {int(item["cluster_id"]): str(item["name"]) for item in manifest.get("persons", [])}
    threshold = float(manifest.get("default_threshold", manifest.get("threshold", DEFAULT_THRESHOLD)))
    margin = float(manifest.get("default_margin", DEFAULT_MARGIN))
    if prototypes.shape[0] != cluster_ids.shape[0]:
        raise ValueError(f"Face index row mismatch: prototypes={prototypes.shape[0]}, cluster_ids={cluster_ids.shape[0]}")
    if prototype_ids.shape[0] != cluster_ids.shape[0]:
        prototype_ids = np.arange(1, len(cluster_ids) + 1, dtype=np.int64)
    if thresholds.shape[0] != cluster_ids.shape[0]:
        thresholds = np.full(cluster_ids.shape[0], threshold, dtype=np.float32)
    if prototype_sample_counts.shape[0] != cluster_ids.shape[0]:
        prototype_sample_counts = np.zeros(cluster_ids.shape[0], dtype=np.int32)
    if prototype_avg_qualities.shape[0] != cluster_ids.shape[0]:
        prototype_avg_qualities = np.zeros(cluster_ids.shape[0], dtype=np.float32)
    if prototype_source_run_ids.shape[0] != cluster_ids.shape[0]:
        prototype_source_run_ids = np.full(cluster_ids.shape[0], str(manifest.get("source_run_id") or ""))
    return LoadedFaceIndex(
        root=root,
        prototypes=prototypes,
        cluster_ids=cluster_ids,
        prototype_ids=prototype_ids,
        thresholds=thresholds,
        prototype_sample_counts=prototype_sample_counts,
        prototype_avg_qualities=prototype_avg_qualities,
        prototype_source_run_ids=prototype_source_run_ids,
        manifest=manifest,
        names=names,
        threshold=threshold,
        margin=margin,
    )


def prototype_confusions(
    index_dir: Path = FACE_MODEL_DIR,
    limit: int = 20,
    min_similarity: float = 0.82,
) -> dict[str, Any]:
    index = load_face_index(index_dir)
    limit = max(1, min(200, int(limit)))
    min_similarity = max(-1.0, min(1.0, float(min_similarity)))
    if index.prototypes.shape[0] < 2:
        return {
            "model_version": index.manifest.get("model_version"),
            "model_type": index.manifest.get("model_type"),
            "prototype_count": int(index.prototypes.shape[0]),
            "items": [],
            "summary": {"count": 0, "high": 0, "medium": 0, "low": 0},
        }

    person_meta = {int(item.get("cluster_id")): item for item in index.manifest.get("persons", []) if item.get("cluster_id") is not None}
    similarities = index.prototypes @ index.prototypes.T
    items: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    default_margin = float(index.margin)
    for left in range(index.prototypes.shape[0]):
        left_cluster = int(index.cluster_ids[left])
        for right in range(left + 1, index.prototypes.shape[0]):
            right_cluster = int(index.cluster_ids[right])
            if left_cluster == right_cluster:
                continue
            pair = tuple(sorted((left_cluster, right_cluster)))
            similarity = float(similarities[left, right])
            left_name = index.names.get(left_cluster, f"Person_{left_cluster}")
            right_name = index.names.get(right_cluster, f"Person_{right_cluster}")
            name_similarity = normalized_person_name(left_name) == normalized_person_name(right_name)
            expected_margin = 1.0 - similarity
            if similarity < min_similarity and not name_similarity:
                continue
            if pair in seen_pairs:
                # Keep the highest-similarity prototype pair for the same person pair.
                current = next((item for item in items if {item["left"]["cluster_id"], item["right"]["cluster_id"]} == set(pair)), None)
                if current is not None and float(current["similarity"]) >= similarity:
                    continue
                items = [item for item in items if {item["left"]["cluster_id"], item["right"]["cluster_id"]} != set(pair)]
            seen_pairs.add(pair)
            reasons = confusion_reasons(similarity, expected_margin, default_margin, name_similarity)
            items.append(
                {
                    "left": prototype_confusion_side(index, person_meta, left, left_cluster, left_name),
                    "right": prototype_confusion_side(index, person_meta, right, right_cluster, right_name),
                    "similarity": similarity,
                    "expected_margin": expected_margin,
                    "default_margin": default_margin,
                    "risk": confusion_risk(similarity, expected_margin, default_margin, name_similarity),
                    "reasons": reasons,
                    "reason": "；".join(reasons),
                }
            )

    risk_rank = {"high": 3, "medium": 2, "low": 1}
    items.sort(key=lambda item: (risk_rank.get(str(item["risk"]), 0), float(item["similarity"])), reverse=True)
    selected = items[:limit]
    summary = {
        "count": len(items),
        "high": sum(1 for item in items if item["risk"] == "high"),
        "medium": sum(1 for item in items if item["risk"] == "medium"),
        "low": sum(1 for item in items if item["risk"] == "low"),
    }
    return {
        "model_version": index.manifest.get("model_version"),
        "model_type": index.manifest.get("model_type"),
        "prototype_count": int(index.prototypes.shape[0]),
        "person_count": int(index.manifest.get("person_count") or 0),
        "min_similarity": min_similarity,
        "items": selected,
        "summary": summary,
    }


def prototype_confusion_side(
    index: LoadedFaceIndex,
    person_meta: dict[int, dict[str, Any]],
    prototype_index: int,
    cluster_id: int,
    name: str,
) -> dict[str, Any]:
    meta = person_meta.get(cluster_id, {})
    return {
        "cluster_id": cluster_id,
        "name": name,
        "prototype_id": int(index.prototype_ids[prototype_index]) if index.prototype_ids.size else prototype_index + 1,
        "prototype_sample_count": int(index.prototype_sample_counts[prototype_index]) if index.prototype_sample_counts.size else None,
        "prototype_avg_quality": float(index.prototype_avg_qualities[prototype_index]) if index.prototype_avg_qualities.size else None,
        "prototype_source_run_id": str(index.prototype_source_run_ids[prototype_index]) if index.prototype_source_run_ids.size else None,
        "face_count": int(meta.get("face_count") or 0),
        "sample_count": int(meta.get("sample_count") or 0),
        "review_status": meta.get("review_status"),
    }


def normalized_person_name(value: str) -> str:
    normalized = []
    for char in str(value).strip().lower():
        if char.isalnum() or "\u4e00" <= char <= "\u9fff":
            normalized.append(char)
    return "".join(normalized)


def confusion_reasons(similarity: float, expected_margin: float, default_margin: float, name_similarity: bool) -> list[str]:
    reasons: list[str] = []
    if name_similarity:
        reasons.append("名称近似")
    if similarity >= 0.98:
        reasons.append("prototype 几乎重合")
    elif similarity >= 0.92:
        reasons.append("prototype 高度相似")
    elif similarity >= 0.82:
        reasons.append("prototype 相似")
    if expected_margin < default_margin:
        reasons.append("Top1/Top2 差距低于默认 margin")
    return reasons or ["需要复核"]


def confusion_risk(similarity: float, expected_margin: float, default_margin: float, name_similarity: bool) -> str:
    if name_similarity or similarity >= 0.98 or expected_margin < default_margin:
        return "high"
    if similarity >= 0.92 or expected_margin < default_margin * 1.5:
        return "medium"
    return "low"


def match_face(
    index: LoadedFaceIndex,
    embedding: np.ndarray,
    threshold: float | None = None,
    margin: float | None = None,
) -> dict[str, Any]:
    required_margin = float(index.margin if margin is None else margin)
    if index.prototypes.size == 0:
        return {
            "cluster_id": None,
            "name": "unknown",
            "similarity": None,
            "second_similarity": None,
            "margin": None,
            "threshold_used": threshold if threshold is not None else index.threshold,
            "margin_used": required_margin,
            "matched": False,
            "reason": "empty_index",
            "second_cluster_id": None,
            "second_name": None,
            "second_prototype_id": None,
            "best_prototype_sample_count": None,
            "best_prototype_avg_quality": None,
            "best_prototype_source_run_id": None,
            "second_prototype_sample_count": None,
            "second_prototype_avg_quality": None,
            "second_prototype_source_run_id": None,
        }
    vector = normalize_embedding(embedding)
    scores = index.prototypes @ vector
    best_idx = int(np.argmax(scores))
    similarity = float(scores[best_idx])
    cluster_id = int(index.cluster_ids[best_idx])
    second_idx = second_best_different_cluster_index(scores, index.cluster_ids, cluster_id)
    second_similarity = float(scores[second_idx]) if second_idx is not None else None
    second_cluster_id = int(index.cluster_ids[second_idx]) if second_idx is not None else None
    second_prototype_id = int(index.prototype_ids[second_idx]) if second_idx is not None and index.prototype_ids.size else None
    best_sample_count = int(index.prototype_sample_counts[best_idx]) if index.prototype_sample_counts.size else None
    best_avg_quality = float(index.prototype_avg_qualities[best_idx]) if index.prototype_avg_qualities.size else None
    best_source_run_id = str(index.prototype_source_run_ids[best_idx]) if index.prototype_source_run_ids.size else None
    second_sample_count = int(index.prototype_sample_counts[second_idx]) if second_idx is not None and index.prototype_sample_counts.size else None
    second_avg_quality = float(index.prototype_avg_qualities[second_idx]) if second_idx is not None and index.prototype_avg_qualities.size else None
    second_source_run_id = str(index.prototype_source_run_ids[second_idx]) if second_idx is not None and index.prototype_source_run_ids.size else None
    actual_margin = similarity - second_similarity if second_similarity is not None else similarity
    prototype_cutoff = float(index.thresholds[best_idx])
    cutoff = prototype_cutoff if threshold is None else float(threshold)
    matched = similarity >= cutoff and actual_margin >= required_margin
    if matched:
        reason = "matched"
    elif similarity < cutoff:
        reason = "below_threshold"
    else:
        reason = "low_margin"
    return {
        "cluster_id": cluster_id if matched else None,
        "name": index.names.get(cluster_id, f"Person_{cluster_id}") if matched else "unknown",
        "similarity": similarity,
        "second_similarity": second_similarity,
        "margin": actual_margin,
        "prototype_threshold": prototype_cutoff,
        "threshold_used": cutoff,
        "margin_used": required_margin,
        "matched": matched,
        "reason": reason,
        "best_cluster_id": cluster_id,
        "best_name": index.names.get(cluster_id, f"Person_{cluster_id}"),
        "best_prototype_id": int(index.prototype_ids[best_idx]) if index.prototype_ids.size else best_idx + 1,
        "best_prototype_sample_count": best_sample_count,
        "best_prototype_avg_quality": best_avg_quality,
        "best_prototype_source_run_id": best_source_run_id,
        "second_cluster_id": second_cluster_id,
        "second_name": index.names.get(second_cluster_id, f"Person_{second_cluster_id}") if second_cluster_id is not None else None,
        "second_prototype_id": second_prototype_id,
        "second_prototype_sample_count": second_sample_count,
        "second_prototype_avg_quality": second_avg_quality,
        "second_prototype_source_run_id": second_source_run_id,
        "status": "matched" if matched else "pending_review",
    }


def classification_quality_gate(
    db: Any | None = None,
    *,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    confusion_limit: int = 5,
) -> dict[str, Any]:
    try:
        from app.services.quality_gate_plan import build_quality_gate_plan

        active_db = db or Database()
        plan = build_quality_gate_plan(
            active_db,
            index_dir=index_dir,
            export_dir=export_dir,
            confusion_limit=max(1, min(20, int(confusion_limit))),
            include_readiness=False,
        )
        summary = plan.get("summary") if isinstance(plan.get("summary"), dict) else {}
        quality_gate = plan.get("quality_gate") if isinstance(plan.get("quality_gate"), dict) else {}
        next_actions = plan.get("next_actions") if isinstance(plan.get("next_actions"), list) else []
        safe = bool(plan.get("safe_for_blind_auto_classification"))
        return {
            "format": "FaceAlbumManager.classification_quality_gate",
            "version": 1,
            "ok": True,
            "safe_for_blind_auto_classification": safe,
            "classification_allowed_by_default": safe,
            "state": plan.get("state"),
            "label": plan.get("label"),
            "model_version": summary.get("model_version"),
            "blocker_count": int(summary.get("blocker_count") or 0),
            "warning_count": int(summary.get("warning_count") or 0),
            "evaluation_gate": summary.get("evaluation_gate"),
            "calibration_gate": summary.get("calibration_gate"),
            "evaluation_report": summary.get("evaluation_report"),
            "calibration_report": summary.get("calibration_report"),
            "confusion_review_consistency_ok": summary.get("confusion_review_consistency_ok"),
            "confusion_review_consistency_conflict_count": int(summary.get("confusion_review_consistency_conflict_count") or 0),
            "next_actions": [
                {
                    "code": item.get("code"),
                    "label": item.get("label"),
                    "priority": item.get("priority"),
                    "state": item.get("state"),
                }
                for item in next_actions[:5]
                if isinstance(item, dict)
            ],
            "message": "classification allowed" if safe else "quality gate is not safe for blind automatic classification",
            "read_only": True,
            "will_write_database": False,
            "will_start_service": False,
            "original_media_untouched": True,
            "quality_gate": quality_gate,
        }
    except Exception as exc:
        return {
            "format": "FaceAlbumManager.classification_quality_gate",
            "version": 1,
            "ok": False,
            "safe_for_blind_auto_classification": False,
            "classification_allowed_by_default": False,
            "state": "unknown",
            "label": "classification gate unavailable",
            "message": "quality gate could not be evaluated; classification is blocked by default",
            "error_type": exc.__class__.__name__,
            "error": str(exc),
            "read_only": True,
            "will_write_database": False,
            "will_start_service": False,
            "original_media_untouched": True,
        }


def _assert_classification_quality_gate(
    safety: dict[str, Any],
    *,
    mode: str,
    allow_unsafe_quality_gate: bool,
) -> None:
    if mode == "manifest":
        return
    if allow_unsafe_quality_gate:
        return
    if bool(safety.get("safe_for_blind_auto_classification")):
        return
    next_actions = safety.get("next_actions") if isinstance(safety.get("next_actions"), list) else []
    action_text = ", ".join(str(item.get("code") or "") for item in next_actions if isinstance(item, dict) and item.get("code"))
    detail = f" Next actions: {action_text}." if action_text else ""
    raise ClassificationSafetyError(
        (
            "Current private face model is not safe for blind automatic classification. "
            "Use --mode manifest for a read-only preview, or pass --allow-unsafe-quality-gate "
            "only after manual review."
            + detail
        ),
        safety,
    )


def second_best_different_cluster(scores: np.ndarray, cluster_ids: np.ndarray, best_cluster_id: int) -> float | None:
    second_idx = second_best_different_cluster_index(scores, cluster_ids, best_cluster_id)
    if second_idx is None:
        return None
    return float(scores[second_idx])


def second_best_different_cluster_index(scores: np.ndarray, cluster_ids: np.ndarray, best_cluster_id: int) -> int | None:
    mask = cluster_ids != best_cluster_id
    if not np.any(mask):
        return None
    masked_indices = np.flatnonzero(mask)
    return int(masked_indices[int(np.argmax(scores[mask]))])


def classify_folder(
    input_dir: Path,
    output_dir: Path,
    index_dir: Path = FACE_MODEL_DIR,
    threshold: float | None = None,
    mode: str = "face-crops",
    max_files: int | None = None,
    allow_unsafe_quality_gate: bool = False,
    require_safe_quality_gate: bool = True,
    safety_confusion_limit: int = 5,
) -> dict[str, Any]:
    ensure_project_dirs()
    if mode not in {"face-crops", "copy", "manifest"}:
        raise ValueError("mode must be face-crops, copy or manifest")
    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    safety = (
        classification_quality_gate(
            index_dir=index_dir,
            export_dir=EXPORT_DIR,
            confusion_limit=safety_confusion_limit,
        )
        if require_safe_quality_gate
        else {
            "format": "FaceAlbumManager.classification_quality_gate",
            "version": 1,
            "ok": True,
            "safe_for_blind_auto_classification": True,
            "classification_allowed_by_default": True,
            "state": "skipped",
            "message": "quality gate check skipped by caller",
            "read_only": True,
            "will_write_database": False,
            "will_start_service": False,
            "original_media_untouched": True,
        }
    )
    _assert_classification_quality_gate(
        safety,
        mode=mode,
        allow_unsafe_quality_gate=bool(allow_unsafe_quality_gate),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    index = load_face_index(index_dir)
    config = load_config()
    engine = build_face_engine(config)
    manifest: dict[str, Any] = {
        "format": "FaceAlbumManager.classification_result",
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "index_dir": str(index.root),
        "threshold": index.threshold if threshold is None else float(threshold),
        "margin": index.margin,
        "mode": mode,
        "classification_safety": safety,
        "allow_unsafe_quality_gate": bool(allow_unsafe_quality_gate),
        "require_safe_quality_gate": bool(require_safe_quality_gate),
        "face_engine": status_as_dict(engine.status),
        "files": [],
    }
    image_paths = [path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    image_paths.sort(key=lambda item: str(item).lower())
    if max_files is not None:
        image_paths = image_paths[: max(0, int(max_files))]
    face_count = 0
    matched_count = 0
    for path in image_paths:
        image_bgr = _load_image_bgr(path)
        file_entry: dict[str, Any] = {"path": str(path), "faces": []}
        if image_bgr is None:
            file_entry["error"] = "cannot read image"
            manifest["files"].append(file_entry)
            continue
        faces = engine.detect(image_bgr, frame_ts=0.0)
        for index_in_file, face in enumerate(faces):
            face_count += 1
            match = match_face(index, face.embedding, threshold)
            if match["matched"]:
                matched_count += 1
            person_label = match["name"] if match["matched"] else "_unknown"
            person_dir = output_dir / safe_name(person_label, "_unknown")
            output_path: str | None = None
            if mode != "manifest":
                person_dir.mkdir(parents=True, exist_ok=True)
                stem = safe_name(path.stem, "image")
                if mode == "copy":
                    target = _dedupe_path(person_dir / f"{stem}{path.suffix.lower()}")
                    shutil.copy2(path, target)
                    output_path = str(target)
                else:
                    target = _dedupe_path(person_dir / f"{stem}_face{index_in_file + 1:02d}.jpg")
                    _save_face_crop(image_bgr, face.bbox, target)
                    output_path = str(target)
            file_entry["faces"].append(
                {
                    "bbox": list(face.bbox),
                    "quality_score": face.quality_score,
                    "cluster_id": match["cluster_id"],
                    "person": match["name"],
                    "matched": match["matched"],
                    "similarity": match["similarity"],
                    "second_similarity": match["second_similarity"],
                    "margin": match["margin"],
                    "threshold_used": match["threshold_used"],
                    "reason": match["reason"],
                    "best_cluster_id": match["best_cluster_id"],
                    "best_person": match["best_name"],
                    "best_prototype_id": match["best_prototype_id"],
                    "best_prototype_sample_count": match.get("best_prototype_sample_count"),
                    "best_prototype_avg_quality": match.get("best_prototype_avg_quality"),
                    "best_prototype_source_run_id": match.get("best_prototype_source_run_id"),
                    "second_cluster_id": match.get("second_cluster_id"),
                    "second_person": match.get("second_name"),
                    "second_prototype_id": match.get("second_prototype_id"),
                    "second_prototype_sample_count": match.get("second_prototype_sample_count"),
                    "second_prototype_avg_quality": match.get("second_prototype_avg_quality"),
                    "second_prototype_source_run_id": match.get("second_prototype_source_run_id"),
                    "output_path": output_path,
                }
            )
        manifest["files"].append(file_entry)
    manifest["image_count"] = len(image_paths)
    manifest["face_count"] = face_count
    manifest["matched_count"] = matched_count
    result_path = output_dir / "classification_manifest.json"
    result_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "manifest_path": str(result_path),
        "image_count": len(image_paths),
        "face_count": face_count,
        "matched_count": matched_count,
        "output_dir": str(output_dir),
        "classification_safety": safety,
        "allow_unsafe_quality_gate": bool(allow_unsafe_quality_gate),
        "require_safe_quality_gate": bool(require_safe_quality_gate),
    }


def _load_image_bgr(path: Path) -> np.ndarray | None:
    try:
        import cv2  # type: ignore

        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is not None:
            return image
    except Exception:
        pass
    try:
        from PIL import ImageOps

        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            arr = np.asarray(rgb)
            return arr[:, :, ::-1].copy()
    except Exception:
        return None


def _save_face_crop(image_bgr: np.ndarray, bbox: tuple[int, int, int, int], target: Path) -> None:
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    face_w = max(1, x2 - x1)
    face_h = max(1, y2 - y1)
    pad_x = int(face_w * 0.45)
    pad_y = int(face_h * 0.62)
    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)
    right = min(width, x2 + pad_x)
    bottom = min(height, y2 + pad_y)
    crop = image_bgr[top:bottom, left:right]
    if crop.size == 0:
        crop = image_bgr[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    rgb = crop[:, :, ::-1].copy()
    Image.fromarray(rgb).save(target, "JPEG", quality=92)


def _dedupe_path(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1
