from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.core.paths import FACE_MODEL_DIR, PROJECT_ROOT, ensure_project_dirs
from app.models.database import Database
from app.services.embedding_cache import EmbeddingCache, normalize_embedding
from app.services.face_index import DEFAULT_MARGIN, DEFAULT_THRESHOLD, MANIFEST_FILE
from app.services.hash_utils import sha256_file


CLASSIFIER_FILE = "lightweight_classifier.joblib"
CLASSIFIER_MANIFEST_FILE = "lightweight_classifier_manifest.json"
CLASSIFIER_VERSIONS_DIR = "classifier_versions"
CLASSIFIER_EVENT_LOG_FILE = "classifier_events.jsonl"
CLASSIFIER_TYPES = {"sgd-logistic", "logistic-regression", "linear-svm", "knn"}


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


@dataclass(slots=True)
class LoadedLightweightClassifier:
    classifier: Any
    classifier_type: str
    names: dict[int, str]
    threshold: float
    margin: float
    face_index_model_version: str | None = None


def classifier_file_integrity(classifier_path: Path, manifest_path: Path) -> dict[str, Any]:
    def file_info(path: Path) -> dict[str, Any]:
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        return {
            "path": str(path),
            "exists": exists,
            "size": size,
            "sha256": sha256_file(path) if exists and size > 0 else None,
        }

    classifier = file_info(classifier_path)
    manifest = file_info(manifest_path)
    return {
        "ok": bool(classifier["exists"] and classifier["size"] > 0 and manifest["exists"] and manifest["size"] > 0),
        "classifier": classifier,
        "manifest": manifest,
    }


def validate_lightweight_classifier_files(classifier_path: Path, manifest_path: Path) -> dict[str, Any]:
    integrity = classifier_file_integrity(classifier_path, manifest_path)
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {"integrity_ok": integrity["ok"]}

    if not manifest_path.exists():
        errors.append("manifest_missing")
        return {"ok": False, "errors": errors, "warnings": warnings, "checks": checks, "integrity": integrity}
    if manifest_path.stat().st_size <= 0:
        errors.append("manifest_empty")
        return {"ok": False, "errors": errors, "warnings": warnings, "checks": checks, "integrity": integrity}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        errors.append(f"manifest_unreadable:{exc}")
        return {"ok": False, "errors": errors, "warnings": warnings, "checks": checks, "integrity": integrity}

    model_type = str(manifest.get("model_type") or "").strip()
    status = str(manifest.get("status") or "").strip()
    classifier_version = str(manifest.get("classifier_version") or "").strip()
    face_index_model_version = str(manifest.get("face_index_model_version") or "").strip()
    sample_count = int(manifest.get("sample_count") or 0)
    person_count = int(manifest.get("person_count") or 0)
    persons = manifest.get("persons") if isinstance(manifest.get("persons"), list) else []
    checks["manifest"] = {
        "format": manifest.get("format"),
        "classifier_version": classifier_version or None,
        "model_type": model_type or None,
        "status": status or None,
        "face_index_model_version": face_index_model_version or None,
        "sample_count": sample_count,
        "person_count": person_count,
        "person_rows": len(persons),
    }

    if manifest.get("format") != "FaceAlbumManager.lightweight_classifier":
        errors.append("manifest_format_mismatch")
    if not classifier_version:
        errors.append("classifier_version_missing")
    if model_type not in CLASSIFIER_TYPES:
        errors.append("model_type_invalid")
    if not status:
        errors.append("status_missing")
    if not face_index_model_version:
        errors.append("face_index_model_version_missing")
    if status == "trained":
        if not classifier_path.exists():
            errors.append("classifier_missing")
        elif classifier_path.stat().st_size <= 0:
            errors.append("classifier_empty")
        if sample_count < 2:
            errors.append("sample_count_too_small")
        if person_count < 2:
            errors.append("person_count_too_small")
    elif classifier_path.exists() and classifier_path.stat().st_size > 0:
        warnings.append("classifier_file_present_for_non_trained_status")

    if persons and person_count and len(persons) != person_count:
        warnings.append("person_rows_do_not_match_person_count")
    is_version_snapshot = manifest_path.parent.parent.name == CLASSIFIER_VERSIONS_DIR
    if classifier_version and is_version_snapshot and manifest_path.parent.name != classifier_version:
        warnings.append("classifier_version_dir_mismatch")

    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks, "integrity": integrity}


def record_classifier_event(action: str, output_dir: Path = FACE_MODEL_DIR, **details: Any) -> dict[str, Any]:
    ensure_project_dirs()
    root = output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    classifier_path = Path(details.get("classifier_path") or (root / CLASSIFIER_FILE))
    manifest_path = Path(details.get("manifest_path") or (root / CLASSIFIER_MANIFEST_FILE))
    validation = validate_lightweight_classifier_files(classifier_path, manifest_path) if manifest_path.exists() else {
        "ok": False,
        "errors": ["manifest_missing"],
        "warnings": [],
        "checks": {"integrity_ok": False},
        "integrity": classifier_file_integrity(classifier_path, manifest_path),
    }
    integrity = validation["integrity"]
    event = {
        "format": "FaceAlbumManager.classifier_event",
        "version": 1,
        "event_id": now.strftime("%Y%m%d-%H%M%S-%f"),
        "event_source": "operation_log",
        "action": str(action),
        "created_at": now.isoformat(),
        "classifier_version": details.get("classifier_version"),
        "previous_classifier_version": details.get("previous_classifier_version"),
        "model_type": details.get("model_type"),
        "status": details.get("status"),
        "face_index_model_version": details.get("face_index_model_version"),
        "face_index_current_model_version": details.get("face_index_current_model_version"),
        "sample_count": details.get("sample_count"),
        "person_count": details.get("person_count"),
        "version_dir": details.get("version_dir"),
        "classifier_path": str(classifier_path),
        "manifest_path": str(manifest_path),
        "integrity": integrity,
        "validation": validation,
        "validation_ok": bool(validation.get("ok")),
        "classifier_sha256": integrity["classifier"]["sha256"],
        "manifest_sha256": integrity["manifest"]["sha256"],
    }
    for key, value in details.items():
        event.setdefault(key, value)
    event_path = root / CLASSIFIER_EVENT_LOG_FILE
    with event_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return event


def list_classifier_events(output_dir: Path = FACE_MODEL_DIR, limit: int = 50) -> list[dict[str, Any]]:
    event_path = output_dir.expanduser().resolve() / CLASSIFIER_EVENT_LOG_FILE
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
                "format": "FaceAlbumManager.classifier_event",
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


def _classifier_snapshot_event(version: dict[str, Any], current_classifier_version: str | None) -> dict[str, Any]:
    classifier_version = str(version.get("classifier_version") or "")
    integrity = version.get("integrity") if isinstance(version.get("integrity"), dict) else {}
    validation_ok = bool(version.get("validation_ok"))
    return {
        "format": "FaceAlbumManager.classifier_event",
        "version": 1,
        "event_id": f"snapshot-{classifier_version}",
        "event_source": "version_snapshot",
        "action": "version_snapshot",
        "created_at": version.get("created_at"),
        "classifier_version": classifier_version,
        "model_type": version.get("model_type"),
        "status": version.get("status"),
        "face_index_model_version": version.get("face_index_model_version"),
        "face_index_current_model_version": version.get("face_index_current_model_version"),
        "sample_count": int(version.get("sample_count") or 0),
        "person_count": int(version.get("person_count") or 0),
        "version_dir": version.get("version_dir"),
        "classifier_path": version.get("classifier_path"),
        "manifest_path": version.get("manifest_path"),
        "integrity": integrity,
        "validation_ok": validation_ok,
        "classifier_sha256": version.get("classifier_sha256"),
        "manifest_sha256": version.get("manifest_sha256"),
        "usable": bool(version.get("usable")),
        "compatibility_reason": version.get("compatibility_reason"),
        "is_current": bool(current_classifier_version and classifier_version == current_classifier_version),
    }


def list_classifier_timeline(
    output_dir: Path = FACE_MODEL_DIR,
    limit: int = 50,
    *,
    include_snapshots: bool = True,
) -> list[dict[str, Any]]:
    root = output_dir.expanduser().resolve()
    max_items = max(1, int(limit))
    events = list_classifier_events(root, limit=max(200, max_items * 4))
    for event in events:
        event.setdefault("event_source", "operation_log")
    if not include_snapshots:
        return sorted(events, key=_classifier_timeline_sort_key, reverse=True)[:max_items]
    explicit_created_versions = {
        str(event.get("classifier_version") or "")
        for event in events
        if event.get("action") == "export_lightweight_classifier" and event.get("classifier_version")
    }
    current = classifier_status(root)
    current_classifier_version = str(current.get("classifier_version") or "").strip() or None
    snapshots = [
        _classifier_snapshot_event(version, current_classifier_version)
        for version in list_lightweight_classifier_versions(root, limit=1000)
        if str(version.get("classifier_version") or "") not in explicit_created_versions
    ]
    combined = [*events, *snapshots]
    combined.sort(key=_classifier_timeline_sort_key, reverse=True)
    return combined[:max_items]


def _classifier_timeline_sort_key(item: dict[str, Any]) -> str:
    return str(item.get("created_at") or item.get("event_id") or item.get("classifier_version") or "")


def export_lightweight_classifier(
    output_dir: Path = FACE_MODEL_DIR,
    samples_per_person: int = 128,
    min_samples_per_person: int = 2,
    classifier_type: str = "sgd-logistic",
) -> dict[str, Any]:
    ensure_project_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_version = preserve_current_lightweight_classifier_version(output_dir)
    face_index = current_face_index_snapshot(output_dir)
    now = datetime.now(timezone.utc)
    classifier_version = now.strftime("%Y%m%d-%H%M%S-%f")
    version_dir = output_dir / CLASSIFIER_VERSIONS_DIR / classifier_version
    samples_per_person = max(2, min(512, int(samples_per_person)))
    min_samples_per_person = max(1, int(min_samples_per_person))
    classifier_type = normalize_classifier_type(classifier_type)
    rows = _load_source_rows(samples_per_person, min_samples_per_person)
    embeddings = EmbeddingCache()
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    names: dict[int, str] = {}
    skipped = 0
    for row in rows:
        cluster_id = int(row["cluster_id"])
        try:
            vectors.append(normalize_embedding(embeddings.load(row["embedding_path"])))
        except Exception:
            skipped += 1
            continue
        labels.append(cluster_id)
        names[cluster_id] = row["name"]

    manifest = {
        "format": "FaceAlbumManager.lightweight_classifier",
        "version": 1,
        "classifier_version": classifier_version,
        "model_type": classifier_type,
        "created_at": now.isoformat(),
        "project_root": str(PROJECT_ROOT),
        "classifier_file": CLASSIFIER_FILE,
        "version_dir": str(version_dir),
        "previous_classifier_version": previous_version.get("classifier_version") if previous_version else None,
        "face_index": face_index,
        "face_index_model_version": face_index.get("model_version"),
        "face_index_model_type": face_index.get("model_type"),
        "face_index_created_at": face_index.get("created_at"),
        "threshold": DEFAULT_THRESHOLD,
        "margin": DEFAULT_MARGIN,
        "samples_per_person": samples_per_person,
        "min_samples_per_person": min_samples_per_person,
        "sample_count": len(vectors),
        "skipped_embeddings": skipped,
        "person_count": len(set(labels)),
        "status": "insufficient_samples",
        "persons": [],
    }
    manifest_path = output_dir / CLASSIFIER_MANIFEST_FILE
    classifier_path = output_dir / CLASSIFIER_FILE
    if len(set(labels)) < 2 or len(vectors) < 2:
        manifest["message"] = "Need at least two people with usable embeddings."
        _write_text_project_file(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        version_dir.mkdir(parents=True, exist_ok=True)
        _copy_project_file(manifest_path, version_dir / CLASSIFIER_MANIFEST_FILE)
        return {"ok": False, "manifest_path": str(manifest_path), "version_manifest_path": str(version_dir / CLASSIFIER_MANIFEST_FILE), **manifest}

    x_train = np.vstack(vectors).astype(np.float32)
    y_train = np.asarray(labels, dtype=np.int64)
    from joblib import dump

    classifier = build_classifier(classifier_type, y_train)
    classifier.fit(x_train, y_train)
    classifier_attrs = _prepare_windows_overwrite(classifier_path)
    try:
        dump(
            {
                "classifier": classifier,
                "classifier_type": classifier_type,
                "names": {str(key): value for key, value in names.items()},
                "threshold": DEFAULT_THRESHOLD,
                "margin": DEFAULT_MARGIN,
                "face_index_model_version": face_index.get("model_version"),
            },
            classifier_path,
            compress=3,
        )
    finally:
        _restore_windows_attributes(classifier_path, classifier_attrs)
    manifest["status"] = "trained"
    manifest["persons"] = [
        {"cluster_id": int(cluster_id), "name": names[int(cluster_id)], "sample_count": int(count)}
        for cluster_id, count in zip(*np.unique(y_train, return_counts=True))
    ]
    _write_text_project_file(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    version_dir.mkdir(parents=True, exist_ok=True)
    _copy_project_file(classifier_path, version_dir / CLASSIFIER_FILE)
    _copy_project_file(manifest_path, version_dir / CLASSIFIER_MANIFEST_FILE)
    result = {
        "ok": True,
        "classifier_path": str(classifier_path),
        "manifest_path": str(manifest_path),
        "version_classifier_path": str(version_dir / CLASSIFIER_FILE),
        "version_manifest_path": str(version_dir / CLASSIFIER_MANIFEST_FILE),
        **manifest,
    }
    result["event"] = record_classifier_event(
        "export_lightweight_classifier",
        output_dir,
        classifier_version=classifier_version,
        previous_classifier_version=previous_version.get("classifier_version") if previous_version else None,
        model_type=classifier_type,
        status=manifest.get("status"),
        face_index_model_version=manifest.get("face_index_model_version"),
        face_index_current_model_version=manifest.get("face_index_model_version"),
        sample_count=manifest.get("sample_count"),
        person_count=manifest.get("person_count"),
        version_dir=str(version_dir),
        classifier_path=classifier_path,
        manifest_path=manifest_path,
    )
    return result


def preserve_current_lightweight_classifier_version(output_dir: Path = FACE_MODEL_DIR) -> dict[str, Any] | None:
    classifier_path = output_dir / CLASSIFIER_FILE
    manifest_path = output_dir / CLASSIFIER_MANIFEST_FILE
    if not classifier_path.exists() and not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.exists() else {}
    except Exception:
        manifest = {}
    version = str(manifest.get("classifier_version") or "").strip()
    if not version:
        version = "legacy-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    version_dir = output_dir / CLASSIFIER_VERSIONS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)
    version_classifier = version_dir / CLASSIFIER_FILE
    version_manifest = version_dir / CLASSIFIER_MANIFEST_FILE
    if classifier_path.exists() and not version_classifier.exists():
        _copy_project_file(classifier_path, version_classifier)
    if manifest_path.exists() and not version_manifest.exists():
        _copy_project_file(manifest_path, version_manifest)
    return {
        "classifier_version": version,
        "version_dir": str(version_dir),
        "classifier_path": str(version_classifier) if version_classifier.exists() else None,
        "manifest_path": str(version_manifest) if version_manifest.exists() else None,
    }


def list_lightweight_classifier_versions(output_dir: Path = FACE_MODEL_DIR, limit: int = 50) -> list[dict[str, Any]]:
    versions_root = output_dir / CLASSIFIER_VERSIONS_DIR
    if not versions_root.exists():
        return []
    items: list[dict[str, Any]] = []
    for version_dir in versions_root.iterdir():
        if not version_dir.is_dir():
            continue
        manifest_path = version_dir / CLASSIFIER_MANIFEST_FILE
        classifier_path = version_dir / CLASSIFIER_FILE
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        compatibility = classifier_face_index_compatibility(manifest, output_dir)
        integrity = classifier_file_integrity(classifier_path, manifest_path)
        validation = validate_lightweight_classifier_files(classifier_path, manifest_path)
        usable = bool(compatibility.get("usable") and validation.get("ok"))
        compatibility_reason = compatibility.get("compatibility_reason")
        if compatibility.get("face_index_compatible") and not validation.get("ok"):
            compatibility_reason = "classifier_validation_failed"
        items.append(
            {
                "classifier_version": str(manifest.get("classifier_version") or version_dir.name),
                "created_at": manifest.get("created_at"),
                "model_type": manifest.get("model_type"),
                "status": manifest.get("status"),
                "sample_count": int(manifest.get("sample_count") or 0),
                "person_count": int(manifest.get("person_count") or 0),
                "face_index_model_version": manifest.get("face_index_model_version"),
                "face_index_current_model_version": compatibility.get("face_index_current_model_version"),
                "usable": usable,
                "stale": bool(compatibility.get("stale")),
                "compatibility_reason": compatibility_reason,
                "version_dir": str(version_dir),
                "manifest_path": str(manifest_path),
                "classifier_path": str(classifier_path) if classifier_path.exists() else None,
                "classifier_size": classifier_path.stat().st_size if classifier_path.exists() else 0,
                "integrity": integrity,
                "validation_ok": bool(validation.get("ok")),
                "classifier_sha256": integrity["classifier"]["sha256"],
                "manifest_sha256": integrity["manifest"]["sha256"],
            }
        )
    items.sort(key=lambda item: str(item.get("created_at") or item.get("classifier_version") or ""), reverse=True)
    return items[: max(1, min(200, int(limit)))]


def lightweight_classifier_version_detail(classifier_version: str, output_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    requested = str(classifier_version or "").strip()
    if not requested or requested in {".", ".."} or Path(requested).name != requested:
        raise ValueError("classifier_version must be a version directory name")
    version_dir = output_dir / CLASSIFIER_VERSIONS_DIR / requested
    manifest_path = version_dir / CLASSIFIER_MANIFEST_FILE
    classifier_path = version_dir / CLASSIFIER_FILE
    if not manifest_path.exists():
        raise FileNotFoundError(f"Lightweight classifier version not found: {requested}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    compatibility = classifier_face_index_compatibility(manifest, output_dir)
    integrity = classifier_file_integrity(classifier_path, manifest_path)
    validation = validate_lightweight_classifier_files(classifier_path, manifest_path)
    usable = bool(compatibility.get("usable") and validation.get("ok"))
    compatibility_reason = compatibility.get("compatibility_reason")
    if compatibility.get("face_index_compatible") and not validation.get("ok"):
        compatibility_reason = "classifier_validation_failed"
    persons = manifest.get("persons") if isinstance(manifest.get("persons"), list) else []
    return {
        **manifest,
        **compatibility,
        "usable": usable,
        "compatibility_reason": compatibility_reason,
        "classifier_version": str(manifest.get("classifier_version") or requested),
        "version_dir": str(version_dir),
        "manifest_path": str(manifest_path),
        "classifier_path": str(classifier_path) if classifier_path.exists() else None,
        "classifier_exists": classifier_path.exists(),
        "classifier_size": classifier_path.stat().st_size if classifier_path.exists() else 0,
        "integrity": integrity,
        "validation": validation,
        "validation_ok": bool(validation.get("ok")),
        "classifier_sha256": integrity["classifier"]["sha256"],
        "manifest_sha256": integrity["manifest"]["sha256"],
        "top_people": sorted(
            [item for item in persons if isinstance(item, dict)],
            key=lambda item: int(item.get("sample_count") or 0),
            reverse=True,
        )[:12],
    }


def classifier_versions_for_face_index(
    face_index_model_version: str,
    output_dir: Path = FACE_MODEL_DIR,
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    target_version = str(face_index_model_version or "").strip()
    if not target_version:
        return []
    versions_root = output_dir / CLASSIFIER_VERSIONS_DIR
    if not versions_root.exists():
        return []
    items: list[dict[str, Any]] = []
    for version_dir in versions_root.iterdir():
        if not version_dir.is_dir():
            continue
        manifest_path = version_dir / CLASSIFIER_MANIFEST_FILE
        classifier_path = version_dir / CLASSIFIER_FILE
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        recorded = manifest.get("face_index") if isinstance(manifest.get("face_index"), dict) else {}
        bound_version = str(manifest.get("face_index_model_version") or recorded.get("model_version") or "").strip()
        if bound_version != target_version:
            continue
        compatibility = classifier_face_index_compatibility(manifest, output_dir)
        validation = validate_lightweight_classifier_files(classifier_path, manifest_path)
        trained = manifest.get("status") == "trained"
        artifact_exists = classifier_path.exists()
        items.append(
            {
                "classifier_version": str(manifest.get("classifier_version") or version_dir.name),
                "created_at": manifest.get("created_at"),
                "model_type": manifest.get("model_type"),
                "status": manifest.get("status"),
                "sample_count": int(manifest.get("sample_count") or 0),
                "person_count": int(manifest.get("person_count") or 0),
                "face_index_model_version": bound_version,
                "version_dir": str(version_dir),
                "manifest_path": str(manifest_path),
                "classifier_path": str(classifier_path) if artifact_exists else None,
                "classifier_size": classifier_path.stat().st_size if artifact_exists else 0,
                "currently_usable": bool(compatibility.get("usable")),
                "usable_if_face_index_restored": bool(trained and artifact_exists and validation.get("ok")),
                "compatibility_reason": compatibility.get("compatibility_reason"),
                "validation_ok": bool(validation.get("ok")),
                "classifier_sha256": validation["integrity"]["classifier"]["sha256"],
                "manifest_sha256": validation["integrity"]["manifest"]["sha256"],
            }
        )
    items.sort(key=lambda item: str(item.get("created_at") or item.get("classifier_version") or ""), reverse=True)
    return items[: max(1, min(50, int(limit)))]


def classifier_restore_preview_for_face_index(
    face_index_model_version: str,
    output_dir: Path = FACE_MODEL_DIR,
    *,
    limit: int = 5,
) -> dict[str, Any]:
    target_version = str(face_index_model_version or "").strip()
    if not target_version:
        return {"available": False, "reason": "missing_target_face_index_model_version"}
    current = classifier_status(output_dir)
    current_exists = bool(current.get("exists"))
    current_classifier_version = str(current.get("classifier_version") or "").strip()
    current_bound_version = str(current.get("face_index_model_version") or "").strip()
    current_status = str(current.get("status") or "").strip()
    current_compatible_after_restore = bool(
        current_exists and current.get("validation_ok") and current_status == "trained" and current_bound_version == target_version
    )
    candidates = classifier_versions_for_face_index(target_version, output_dir, limit=limit)
    recommended = None
    if not current_compatible_after_restore:
        for candidate in candidates:
            if candidate.get("usable_if_face_index_restored"):
                recommended = candidate
                break
    return {
        "available": True,
        "target_face_index_model_version": target_version,
        "current_classifier_exists": current_exists,
        "current_classifier_version": current_classifier_version or None,
        "current_classifier_face_index_model_version": current_bound_version or None,
        "current_classifier_status": current_status or None,
        "current_classifier_compatible_after_restore": current_compatible_after_restore,
        "current_classifier_will_be_stale": bool(current_exists and not current_compatible_after_restore),
        "candidate_count": len(candidates),
        "recommended_classifier_version": recommended.get("classifier_version") if recommended else None,
        "recommended_classifier": recommended,
        "candidates": candidates,
    }


def restore_lightweight_classifier_version(
    classifier_version: str,
    output_dir: Path = FACE_MODEL_DIR,
    *,
    allow_incompatible_face_index: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    requested = str(classifier_version or "").strip()
    detail = lightweight_classifier_version_detail(requested, output_dir)
    source_dir = Path(str(detail["version_dir"]))
    source_classifier = source_dir / CLASSIFIER_FILE
    source_manifest = source_dir / CLASSIFIER_MANIFEST_FILE
    if not source_classifier.exists():
        raise FileNotFoundError(f"Lightweight classifier artifact not found: {source_classifier}")
    source_validation = validate_lightweight_classifier_files(source_classifier, source_manifest)
    if not source_validation.get("ok"):
        errors = ", ".join(str(item) for item in source_validation.get("errors", [])[:5])
        raise ValueError(f"Restore source lightweight classifier validation failed for {requested}: {errors}")
    if not detail.get("usable") and not allow_incompatible_face_index:
        reason = detail.get("compatibility_reason") or "not_usable"
        classifier_index = detail.get("face_index_model_version")
        current_index = detail.get("face_index_current_model_version")
        raise ValueError(
            "Restore blocked by classifier face-index compatibility gate "
            f"({reason}; classifier={classifier_index or 'unknown'}, current={current_index or 'unknown'}). "
            "Pass allow_incompatible_face_index=True only after an explicit local confirmation."
        )
    target_classifier = output_dir / CLASSIFIER_FILE
    target_manifest = output_dir / CLASSIFIER_MANIFEST_FILE
    current_integrity = classifier_file_integrity(target_classifier, target_manifest)
    current_validation = validate_lightweight_classifier_files(target_classifier, target_manifest) if target_manifest.exists() else {
        "ok": False,
        "errors": ["manifest_missing"],
        "warnings": [],
        "checks": {"integrity_ok": current_integrity["ok"]},
        "integrity": current_integrity,
    }
    previous = classifier_status(output_dir)
    if not dry_run:
        preserve_current_lightweight_classifier_version(output_dir)
        _copy_project_file(source_classifier, target_classifier)
        _copy_project_file(source_manifest, target_manifest)
    result = {
        "ok": True,
        "dry_run": bool(dry_run),
        "restored_classifier_version": detail.get("classifier_version"),
        "previous_classifier_version": previous.get("classifier_version"),
        "classifier_path": str(target_classifier),
        "manifest_path": str(target_manifest),
        "source_dir": str(source_dir),
        "usable": bool(detail.get("usable")),
        "compatibility_reason": detail.get("compatibility_reason"),
        "face_index_model_version": detail.get("face_index_model_version"),
        "face_index_current_model_version": detail.get("face_index_current_model_version"),
        "source_integrity": source_validation["integrity"],
        "current_integrity": current_integrity,
        "source_validation": source_validation,
        "current_validation": current_validation,
    }
    if not dry_run:
        result["event"] = record_classifier_event(
            "restore_lightweight_classifier_version",
            output_dir,
            classifier_version=detail.get("classifier_version"),
            previous_classifier_version=previous.get("classifier_version"),
            model_type=detail.get("model_type"),
            status=detail.get("status"),
            face_index_model_version=detail.get("face_index_model_version"),
            face_index_current_model_version=detail.get("face_index_current_model_version"),
            sample_count=detail.get("sample_count"),
            person_count=detail.get("person_count"),
            version_dir=str(source_dir),
            source_dir=str(source_dir),
            allow_incompatible_face_index=bool(allow_incompatible_face_index),
            classifier_path=target_classifier,
            manifest_path=target_manifest,
        )
    return result


def current_face_index_snapshot(output_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    manifest_path = output_dir / MANIFEST_FILE
    if not manifest_path.exists():
        return {"exists": False, "manifest_path": str(manifest_path), "model_version": None}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"exists": False, "manifest_path": str(manifest_path), "model_version": None, "error": str(exc)}
    return {
        "exists": True,
        "manifest_path": str(manifest_path),
        "model_version": str(manifest.get("model_version") or "") or None,
        "model_type": manifest.get("model_type"),
        "created_at": manifest.get("created_at"),
        "person_count": int(manifest.get("person_count") or 0),
        "prototype_count": int(manifest.get("prototype_count") or 0),
    }


def classifier_face_index_compatibility(manifest: dict[str, Any], output_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    current = current_face_index_snapshot(output_dir)
    recorded = manifest.get("face_index") if isinstance(manifest.get("face_index"), dict) else {}
    classifier_version = str(manifest.get("face_index_model_version") or recorded.get("model_version") or "").strip()
    current_version = str(current.get("model_version") or "").strip()
    if not classifier_version:
        reason = "missing_classifier_face_index_version"
    elif not current_version:
        reason = "missing_current_face_index_version"
    elif classifier_version != current_version:
        reason = "face_index_version_mismatch"
    else:
        reason = "compatible"
    compatible = reason == "compatible"
    return {
        "face_index_current": current,
        "face_index_model_version": classifier_version or None,
        "face_index_current_model_version": current_version or None,
        "face_index_compatible": compatible,
        "usable": bool(manifest.get("status") == "trained" and compatible),
        "stale": not compatible,
        "compatibility_reason": reason,
    }


def normalize_classifier_type(value: str) -> str:
    normalized = str(value or "sgd-logistic").strip().lower().replace("_", "-")
    aliases = {
        "sgd": "sgd-logistic",
        "sgd-logreg": "sgd-logistic",
        "logistic": "logistic-regression",
        "logreg": "logistic-regression",
        "svm": "linear-svm",
        "linear-svc": "linear-svm",
        "nearest-neighbor": "knn",
        "nearest-neighbors": "knn",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in CLASSIFIER_TYPES:
        raise ValueError(f"classifier_type must be one of {', '.join(sorted(CLASSIFIER_TYPES))}")
    return normalized


def build_classifier(classifier_type: str, labels: np.ndarray) -> Any:
    classifier_type = normalize_classifier_type(classifier_type)
    if classifier_type == "sgd-logistic":
        from sklearn.linear_model import SGDClassifier

        return SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.0001,
            max_iter=1000,
            tol=0.001,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    if classifier_type == "logistic-regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    if classifier_type == "linear-svm":
        from sklearn.svm import LinearSVC

        return LinearSVC(
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )
    from sklearn.neighbors import KNeighborsClassifier

    sample_count = int(np.asarray(labels).shape[0])
    return KNeighborsClassifier(n_neighbors=max(1, min(5, sample_count)), weights="distance", metric="cosine")


def classifier_status(output_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    manifest_path = output_dir / CLASSIFIER_MANIFEST_FILE
    classifier_path = output_dir / CLASSIFIER_FILE
    integrity = classifier_file_integrity(classifier_path, manifest_path)
    if not manifest_path.exists():
        return {
            "exists": False,
            "manifest_path": str(manifest_path),
            "classifier_path": str(classifier_path),
            "integrity": integrity,
            "validation_ok": False,
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {
            "exists": classifier_path.exists(),
            "manifest_path": str(manifest_path),
            "classifier_path": str(classifier_path),
            "usable": False,
            "stale": True,
            "compatibility_reason": "manifest_unreadable",
            "error": str(exc),
            "integrity": integrity,
            "validation_ok": False,
        }
    compatibility = classifier_face_index_compatibility(manifest, output_dir)
    validation = validate_lightweight_classifier_files(classifier_path, manifest_path)
    usable = bool(compatibility.get("usable") and validation.get("ok"))
    compatibility_reason = compatibility.get("compatibility_reason")
    if compatibility.get("face_index_compatible") and not validation.get("ok"):
        compatibility_reason = "classifier_validation_failed"
    return {
        "exists": classifier_path.exists(),
        "manifest_path": str(manifest_path),
        "classifier_path": str(classifier_path),
        **manifest,
        **compatibility,
        "usable": usable,
        "compatibility_reason": compatibility_reason,
        "integrity": integrity,
        "validation": validation,
        "validation_ok": bool(validation.get("ok")),
        "classifier_sha256": integrity["classifier"]["sha256"],
        "manifest_sha256": integrity["manifest"]["sha256"],
    }


def load_lightweight_classifier(output_dir: Path = FACE_MODEL_DIR, *, require_compatible: bool = True) -> LoadedLightweightClassifier:
    status = classifier_status(output_dir)
    if require_compatible and not status.get("usable"):
        reason = status.get("compatibility_reason") or "not_usable"
        classifier_version = status.get("face_index_model_version")
        current_version = status.get("face_index_current_model_version")
        raise ValueError(
            "Lightweight classifier is not compatible with the current face index "
            f"({reason}; classifier={classifier_version or 'unknown'}, current={current_version or 'unknown'}). "
            "Retrain the classifier after exporting or restoring a face index version."
        )
    from joblib import load

    payload = load(output_dir / CLASSIFIER_FILE)
    classifier = payload["classifier"]
    return LoadedLightweightClassifier(
        classifier=classifier,
        classifier_type=payload.get("classifier_type", classifier.__class__.__name__),
        names={int(key): value for key, value in payload.get("names", {}).items()},
        threshold=float(payload.get("threshold", DEFAULT_THRESHOLD)),
        margin=float(payload.get("margin", DEFAULT_MARGIN)),
        face_index_model_version=payload.get("face_index_model_version") or status.get("face_index_model_version"),
    )


def match_loaded_classifier(
    model: LoadedLightweightClassifier,
    embedding: np.ndarray,
    output_dir: Path = FACE_MODEL_DIR,
    threshold: float | None = None,
    margin: float | None = None,
) -> dict[str, Any]:
    del output_dir
    threshold_value = float(threshold if threshold is not None else model.threshold)
    margin_value = float(margin if margin is not None else model.margin)
    vector = normalize_embedding(np.asarray(embedding, dtype=np.float32)).reshape(1, -1)
    scores = classifier_scores(model.classifier, vector)
    order = np.argsort(-scores)
    best_index = int(order[0])
    second_index = int(order[1]) if len(order) > 1 else best_index
    classes = model.classifier.classes_
    best_cluster_id = int(classes[best_index])
    second_cluster_id = int(classes[second_index])
    best_score = float(scores[best_index])
    second_score = float(scores[second_index]) if second_index != best_index else 0.0
    score_margin = best_score - second_score
    matched = best_score >= threshold_value and score_margin >= margin_value
    reason = "matched" if matched else ("below_threshold" if best_score < threshold_value else "low_margin")
    return {
        "matched": matched,
        "status": "matched" if matched else "pending_review",
        "cluster_id": best_cluster_id if matched else None,
        "name": model.names.get(best_cluster_id) if matched else None,
        "best_cluster_id": best_cluster_id,
        "best_name": model.names.get(best_cluster_id),
        "classifier_type": model.classifier_type,
        "score": best_score,
        "second_cluster_id": second_cluster_id,
        "second_name": model.names.get(second_cluster_id),
        "second_score": second_score,
        "margin": score_margin,
        "threshold_used": threshold_value,
        "margin_used": margin_value,
        "reason": reason,
    }


def match_embedding(
    embedding: np.ndarray,
    output_dir: Path = FACE_MODEL_DIR,
    threshold: float | None = None,
    margin: float | None = None,
) -> dict[str, Any]:
    model = load_lightweight_classifier(output_dir)
    return match_loaded_classifier(model, embedding, threshold=threshold, margin=margin)


def classifier_scores(classifier: Any, vector: np.ndarray) -> np.ndarray:
    if hasattr(classifier, "predict_proba"):
        return np.asarray(classifier.predict_proba(vector)[0], dtype=np.float32)
    raw = np.asarray(classifier.decision_function(vector), dtype=np.float32)
    if raw.ndim == 1 and raw.shape[0] == 1:
        raw_scores = np.asarray([-float(raw[0]), float(raw[0])], dtype=np.float32)
    elif raw.ndim == 1:
        raw_scores = raw
    else:
        raw_scores = np.asarray(raw[0], dtype=np.float32)
    raw_scores -= float(np.max(raw_scores))
    exp_scores = np.exp(raw_scores)
    return exp_scores / np.maximum(float(np.sum(exp_scores)), 1e-12)


def fuse_with_prototype_result(prototype_result: dict[str, Any], classifier_result: dict[str, Any] | None) -> dict[str, Any]:
    fused = dict(prototype_result)
    if not classifier_result:
        fused["fusion"] = "prototype_only"
        return fused
    fused["classifier"] = classifier_result
    prototype_matched = bool(prototype_result.get("matched"))
    classifier_matched = bool(classifier_result.get("matched"))
    prototype_cluster_id = prototype_result.get("cluster_id")
    classifier_cluster_id = classifier_result.get("cluster_id")
    if prototype_matched and classifier_matched and prototype_cluster_id == classifier_cluster_id:
        fused["fusion"] = "prototype_classifier_agree"
        fused["confidence_boost"] = True
        return fused
    if prototype_matched and classifier_matched and prototype_cluster_id != classifier_cluster_id:
        fused.update(
            {
                "matched": False,
                "status": "pending_review",
                "cluster_id": None,
                "name": None,
                "fusion": "prototype_classifier_conflict",
                "reason": "classifier_conflict",
            }
        )
        return fused
    if prototype_matched:
        fused["fusion"] = "prototype_only"
        return fused
    if classifier_matched:
        fused.update(
            {
                "matched": False,
                "status": "pending_review",
                "cluster_id": None,
                "name": None,
                "fusion": "classifier_only",
                "reason": "classifier_only_pending_review",
            }
        )
        return fused
    fused["fusion"] = "both_pending"
    return fused


def validate_fusion_policy() -> dict[str, Any]:
    cases = {
        "agree": fuse_with_prototype_result(
            {"matched": True, "status": "matched", "cluster_id": 1, "name": "A", "reason": "matched"},
            {"matched": True, "status": "matched", "cluster_id": 1, "name": "A", "reason": "matched"},
        ),
        "conflict": fuse_with_prototype_result(
            {"matched": True, "status": "matched", "cluster_id": 1, "name": "A", "reason": "matched"},
            {"matched": True, "status": "matched", "cluster_id": 2, "name": "B", "reason": "matched"},
        ),
        "classifier_only": fuse_with_prototype_result(
            {"matched": False, "status": "pending_review", "cluster_id": None, "name": "unknown", "reason": "low_margin"},
            {"matched": True, "status": "matched", "cluster_id": 2, "name": "B", "reason": "matched"},
        ),
        "both_pending": fuse_with_prototype_result(
            {"matched": False, "status": "pending_review", "cluster_id": None, "name": "unknown", "reason": "low_margin"},
            {"matched": False, "status": "pending_review", "cluster_id": None, "name": None, "reason": "below_threshold"},
        ),
        "prototype_only": fuse_with_prototype_result(
            {"matched": True, "status": "matched", "cluster_id": 1, "name": "A", "reason": "matched"},
            None,
        ),
    }
    expectations = {
        "agree": cases["agree"].get("matched") is True
        and cases["agree"].get("fusion") == "prototype_classifier_agree"
        and cases["agree"].get("confidence_boost") is True,
        "conflict": cases["conflict"].get("matched") is False
        and cases["conflict"].get("status") == "pending_review"
        and cases["conflict"].get("fusion") == "prototype_classifier_conflict"
        and cases["conflict"].get("reason") == "classifier_conflict",
        "classifier_only": cases["classifier_only"].get("matched") is False
        and cases["classifier_only"].get("status") == "pending_review"
        and cases["classifier_only"].get("fusion") == "classifier_only"
        and cases["classifier_only"].get("reason") == "classifier_only_pending_review",
        "both_pending": cases["both_pending"].get("matched") is False
        and cases["both_pending"].get("fusion") == "both_pending",
        "prototype_only": cases["prototype_only"].get("matched") is True
        and cases["prototype_only"].get("fusion") == "prototype_only",
    }
    return {
        "ok": all(expectations.values()),
        "expectations": expectations,
        "cases": {
            name: {
                "matched": result.get("matched"),
                "status": result.get("status"),
                "fusion": result.get("fusion"),
                "reason": result.get("reason"),
                "cluster_id": result.get("cluster_id"),
                "confidence_boost": result.get("confidence_boost", False),
            }
            for name, result in cases.items()
        },
    }


def _load_source_rows(samples_per_person: int, min_samples_per_person: int) -> list[Any]:
    db = Database()
    with db.connect() as conn:
        return conn.execute(
            """
            WITH eligible AS (
                SELECT
                    face.cluster_id,
                    cluster.name,
                    face.embedding_path,
                    face.quality_score,
                    COUNT(*) OVER (PARTITION BY face.cluster_id) AS label_count,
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
            )
            SELECT cluster_id, name, embedding_path, quality_score
            FROM eligible
            WHERE label_count >= ? AND rn <= ?
            ORDER BY cluster_id ASC, rn ASC
            """,
            (min_samples_per_person, samples_per_person),
        ).fetchall()
