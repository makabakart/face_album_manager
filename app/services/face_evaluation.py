from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import load_config
from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR, ensure_project_dirs
from app.models.database import Database
from app.services.face_engine import build_face_engine, status_as_dict
from app.services.face_index import load_face_index, match_face
from app.services.holdout import dataset_from_holdout_manifest, load_holdout_manifest
from app.services.labeled_dataset import LabeledDataset, LabeledFileGroup, scan_labeled_dataset


DEFAULT_CALIBRATION_THRESHOLDS = [0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75, 0.80]
DEFAULT_CALIBRATION_MARGINS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]


def ensure_face_engine_available(engine: Any) -> None:
    initializer = getattr(engine, "initialize", None)
    if callable(initializer):
        initializer()
    if not bool(getattr(getattr(engine, "status", None), "available", False)):
        status = getattr(engine, "status", None)
        message = getattr(status, "message", "") or "face engine is unavailable"
        raise RuntimeError(f"Face engine is unavailable; evaluation/calibration aborted: {message}")


def build_label_aliases(db: Database | None = None) -> dict[str, Any]:
    alias_data: dict[str, Any] = {
        "enabled": False,
        "source": "local_database",
        "alias_count": 0,
        "cluster_count": 0,
        "component_count": 0,
        "mappings": [],
        "_canonical_by_key": {},
    }
    try:
        database = db or Database()
        with database.connect() as conn:
            cluster_rows = conn.execute(
                """
                SELECT
                    cluster.id,
                    cluster.name,
                    COUNT(face.id) AS face_count
                FROM cluster
                LEFT JOIN face ON face.cluster_id = cluster.id
                GROUP BY cluster.id
                """
            ).fetchall()
            merge_rows = conn.execute(
                """
                SELECT source_cluster, target_cluster
                FROM user_operation
                WHERE action = 'merge_clusters'
                  AND COALESCE(undone_at, '') = ''
                ORDER BY id ASC
                """
            ).fetchall()
            same_person_rows = conn.execute(
                """
                SELECT cluster_a_id, cluster_b_id
                FROM face_confusion_review
                WHERE decision = 'same_person'
                """
            ).fetchall()
            distinct_rows = conn.execute(
                """
                SELECT cluster_a_id, cluster_b_id
                FROM face_confusion_review
                WHERE decision = 'distinct'
                """
            ).fetchall()
            rename_rows = conn.execute(
                """
                SELECT target_cluster, payload
                FROM user_operation
                WHERE action = 'rename_cluster'
                  AND COALESCE(undone_at, '') = ''
                ORDER BY id ASC
                """
            ).fetchall()
    except Exception as exc:
        alias_data["error"] = str(exc)
        return alias_data

    cluster_names: dict[int, str] = {}
    face_counts: dict[int, int] = {}
    parent: dict[int, int] = {}
    for row in cluster_rows:
        cluster_id = int(row["id"])
        cluster_names[cluster_id] = str(row["name"] or "")
        face_counts[cluster_id] = int(row["face_count"] or 0)
        parent[cluster_id] = cluster_id

    def find(value: int) -> int:
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int | None, right: int | None) -> None:
        if left is None or right is None:
            return
        if left not in cluster_names or right not in cluster_names:
            return
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[left_root] = right_root

    for row in merge_rows:
        target_id = int_or_none(row["target_cluster"])
        for source_id in parse_cluster_id_list(row["source_cluster"]):
            union(source_id, target_id)

    for row in same_person_rows:
        union(int_or_none(row["cluster_a_id"]), int_or_none(row["cluster_b_id"]))

    components: dict[int, list[int]] = defaultdict(list)
    for cluster_id in cluster_names:
        components[find(cluster_id)].append(cluster_id)

    canonical_by_cluster_id: dict[int, str] = {}
    for members in components.values():
        canonical_id = max(
            members,
            key=lambda cluster_id: (
                face_counts.get(cluster_id, 0),
                1 if cluster_names.get(cluster_id) else 0,
                -cluster_id,
            ),
        )
        canonical_name = cluster_names.get(canonical_id, "")
        for cluster_id in members:
            canonical_by_cluster_id[cluster_id] = canonical_name

    canonical_by_key: dict[str, str] = {}
    cluster_ids_by_key: dict[str, list[int]] = defaultdict(list)
    mappings: list[dict[str, Any]] = []
    for cluster_id, name in sorted(cluster_names.items()):
        key = label_key(name)
        if not key:
            continue
        cluster_ids_by_key[key].append(cluster_id)
        canonical = canonical_by_cluster_id.get(cluster_id) or name
        canonical_by_key[key] = canonical
        if canonical != name:
            mappings.append(
                {
                    "alias": name,
                    "canonical": canonical,
                    "cluster_id": cluster_id,
                    "face_count": face_counts.get(cluster_id, 0),
                }
            )

    for row in rename_rows:
        target_id = int_or_none(row["target_cluster"])
        payload = json_dict(row["payload"])
        old_name = str(payload.get("old_name") or "").strip()
        if not old_name or target_id is None:
            continue
        canonical = canonical_by_cluster_id.get(target_id) or cluster_names.get(target_id) or ""
        key = label_key(old_name)
        if key and canonical:
            cluster_ids_by_key[key].append(target_id)
            canonical_by_key[key] = canonical
            if canonical != old_name:
                mappings.append(
                    {
                        "alias": old_name,
                        "canonical": canonical,
                        "cluster_id": target_id,
                        "source": "rename_cluster",
                    }
                )

    def pair_key(left: int | None, right: int | None) -> tuple[int, int] | None:
        if left is None or right is None:
            return None
        return (left, right) if left <= right else (right, left)

    same_person_pairs = {
        pair
        for row in same_person_rows
        for pair in [pair_key(int_or_none(row["cluster_a_id"]), int_or_none(row["cluster_b_id"]))]
        if pair is not None
    }
    distinct_pairs = {
        pair
        for row in distinct_rows
        for pair in [pair_key(int_or_none(row["cluster_a_id"]), int_or_none(row["cluster_b_id"]))]
        if pair is not None
    }

    alias_data.update(
        {
            "enabled": True,
            "alias_count": len({(item["alias"], item["canonical"]) for item in mappings}),
            "cluster_count": len(cluster_names),
            "component_count": len(components),
            "mappings": mappings[:200],
            "_canonical_by_key": canonical_by_key,
            "_cluster_ids_by_key": {key: sorted(set(ids)) for key, ids in cluster_ids_by_key.items()},
            "_same_person_pairs": same_person_pairs,
            "_distinct_pairs": distinct_pairs,
        }
    )
    return alias_data


def public_label_aliases(alias_data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in alias_data.items() if not key.startswith("_")}


def label_key(value: Any) -> str:
    return str(value or "").strip().casefold()


def parse_cluster_id_list(value: Any) -> list[int]:
    ids: list[int] = []
    for item in str(value or "").replace(";", ",").split(","):
        cluster_id = int_or_none(item)
        if cluster_id is not None:
            ids.append(cluster_id)
    return ids


def int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def json_dict(value: Any) -> dict[str, Any]:
    if not value:
        return {}
    try:
        data = json.loads(str(value))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def canonical_label(value: Any, alias_data: dict[str, Any]) -> str:
    text = str(value or "").strip()
    if not text:
        return text
    canonical_by_key = alias_data.get("_canonical_by_key")
    if not isinstance(canonical_by_key, dict):
        return text
    return str(canonical_by_key.get(label_key(text)) or text)


def labels_equivalent(left: Any, right: Any, alias_data: dict[str, Any]) -> bool:
    return canonical_label(left, alias_data) == canonical_label(right, alias_data)


def reviewed_label_pair_decision(left: Any, right: Any, alias_data: dict[str, Any]) -> str:
    cluster_ids_by_key = alias_data.get("_cluster_ids_by_key")
    if not isinstance(cluster_ids_by_key, dict):
        return ""
    left_ids = cluster_ids_by_key.get(label_key(left)) or []
    right_ids = cluster_ids_by_key.get(label_key(right)) or []
    if not left_ids or not right_ids:
        return ""
    distinct_pairs = alias_data.get("_distinct_pairs") if isinstance(alias_data.get("_distinct_pairs"), set) else set()
    same_person_pairs = alias_data.get("_same_person_pairs") if isinstance(alias_data.get("_same_person_pairs"), set) else set()
    for left_id in left_ids:
        for right_id in right_ids:
            pair = (left_id, right_id) if left_id <= right_id else (right_id, left_id)
            if pair in distinct_pairs:
                return "distinct"
            if pair in same_person_pairs:
                return "same_person"
    return ""


def annotate_confusions_with_review_decisions(confusions: list[dict[str, Any]], alias_data: dict[str, Any]) -> dict[str, Any]:
    pair_summary = Counter()
    occurrence_summary = Counter()
    for item in confusions:
        if not isinstance(item, dict):
            continue
        decision = reviewed_label_pair_decision(item.get("expected"), item.get("predicted"), alias_data)
        if not decision:
            continue
        count = int(item.get("count") or 0)
        item["review_decision"] = decision
        pair_summary[decision] += 1
        occurrence_summary[decision] += max(0, count)
    return {
        "pair_count": int(sum(pair_summary.values())),
        "occurrence_count": int(sum(occurrence_summary.values())),
        "by_decision": dict(pair_summary),
        "occurrences_by_decision": dict(occurrence_summary),
    }


def evaluate_labeled_folder(
    root: Path | None,
    index_dir: Path = FACE_MODEL_DIR,
    output_dir: Path = EXPORT_DIR,
    max_files: int | None = None,
    threshold: float | None = None,
    min_quality: float = 0.25,
    holdout_manifest: Path | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    dataset, holdout_info, sampling_info = load_evaluation_dataset(root, max_files=max_files, holdout_manifest=holdout_manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = load_face_index(index_dir)
    label_aliases = build_label_aliases()
    config = load_config()
    engine = build_face_engine(config)
    ensure_face_engine_available(engine)
    holdout_provenance = build_holdout_provenance(index.manifest, holdout_info)
    report: dict[str, Any] = {
        "format": "FaceAlbumManager.evaluation",
        "version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "holdout_manifest" if holdout_info else "labeled_folder",
        "evaluation_root": str(dataset.root),
        "holdout": holdout_info,
        "sampling": sampling_info,
        "index_dir": str(index.root),
        "index_model_version": index.manifest.get("model_version"),
        "index_model_type": index.manifest.get("model_type", "single_centroid"),
        "index_created_at": index.manifest.get("created_at"),
        "index_source_run_id": index.manifest.get("source_run_id"),
        "index_source_run": index.manifest.get("source_run"),
        "holdout_provenance": holdout_provenance,
        "threshold": index.threshold if threshold is None else float(threshold),
        "margin": index.margin,
        "face_engine": status_as_dict(engine.status),
        "label_aliases": public_label_aliases(label_aliases),
        "total_files": dataset.supported_files,
        "unsupported_files": dataset.unsupported_files,
        "people": [],
        "confusions": [],
        "low_quality_samples": [],
        "too_few_samples": [],
    }
    totals = Counter()
    confusion_counter: Counter[tuple[str, str]] = Counter()
    unknown_reason_counter: Counter[str] = Counter()

    for group in dataset.groups:
        stats = Counter()
        group_canonical_label = canonical_label(group.label, label_aliases)
        label_low_quality: list[dict[str, Any]] = []
        label_unknown_reasons: Counter[str] = Counter()
        for path in group.files:
            image_bgr = load_image_bgr(path)
            stats["files"] += 1
            if image_bgr is None:
                stats["errors"] += 1
                continue
            faces = engine.detect(image_bgr, frame_ts=0.0)
            best_face = max(faces, key=lambda face: float(face.quality_score), default=None)
            if best_face is None:
                stats["no_face"] += 1
                continue
            if float(best_face.quality_score) < min_quality:
                label_low_quality.append({"label": group.label, "path": str(path), "quality_score": float(best_face.quality_score)})
            match = match_face(index, best_face.embedding, threshold=threshold)
            stats["faces"] += len(faces)
            stats["evaluated"] += 1
            if not match["matched"]:
                stats["unknown"] += 1
                reason = str(match.get("reason") or match.get("status") or "unknown")
                unknown_reason_counter[reason] += 1
                label_unknown_reasons[reason] += 1
            elif labels_equivalent(group.label, match["name"], label_aliases):
                stats["correct"] += 1
                if str(match["name"] or "").strip() != str(group.label or "").strip():
                    stats["alias_correct"] += 1
            else:
                stats["wrong"] += 1
                confusion_counter[(group.label, str(match["name"]))] += 1

        evaluated = int(stats["evaluated"])
        person = {
            "label": group.label,
            "canonical_label": group_canonical_label,
            "files": int(stats["files"]),
            "evaluated": evaluated,
            "correct": int(stats["correct"]),
            "alias_correct": int(stats["alias_correct"]),
            "unknown": int(stats["unknown"]),
            "wrong": int(stats["wrong"]),
            "no_face": int(stats["no_face"]),
            "errors": int(stats["errors"]),
            "accuracy": safe_ratio(stats["correct"], evaluated),
            "unknown_rate": safe_ratio(stats["unknown"], evaluated),
            "misidentify_rate": safe_ratio(stats["wrong"], evaluated),
            "suggested_threshold": suggest_threshold(index.threshold, stats),
            "unknown_reasons": dict(label_unknown_reasons),
        }
        report["people"].append(person)
        if evaluated < 5:
            report["too_few_samples"].append({"label": group.label, "evaluated": evaluated})
        report["low_quality_samples"].extend(label_low_quality[:20])
        totals.update(stats)

    report["summary"] = {
        "files": int(totals["files"]),
        "evaluated": int(totals["evaluated"]),
        "correct": int(totals["correct"]),
        "alias_correct": int(totals["alias_correct"]),
        "unknown": int(totals["unknown"]),
        "wrong": int(totals["wrong"]),
        "no_face": int(totals["no_face"]),
        "errors": int(totals["errors"]),
        "accuracy": safe_ratio(totals["correct"], totals["evaluated"]),
        "unknown_rate": safe_ratio(totals["unknown"], totals["evaluated"]),
        "misidentify_rate": safe_ratio(totals["wrong"], totals["evaluated"]),
        "unknown_reasons": dict(unknown_reason_counter),
    }
    report["confusions"] = [
        {"expected": expected, "predicted": predicted, "count": count}
        for (expected, predicted), count in confusion_counter.most_common(50)
    ]
    report["reviewed_confusions"] = annotate_confusions_with_review_decisions(report["confusions"], label_aliases)
    report["action_items"] = build_evaluation_action_items(report)
    report["quality_gate"] = build_quality_gate(report["summary"], report["action_items"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = output_dir / f"evaluation_{stamp}.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def calibrate_labeled_folder(
    root: Path | None,
    index_dir: Path = FACE_MODEL_DIR,
    output_dir: Path = EXPORT_DIR,
    max_files: int | None = None,
    thresholds: list[float] | None = None,
    margins: list[float] | None = None,
    min_quality: float = 0.25,
    holdout_manifest: Path | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    dataset, holdout_info, sampling_info = load_evaluation_dataset(root, max_files=max_files, holdout_manifest=holdout_manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = load_face_index(index_dir)
    label_aliases = build_label_aliases()
    config = load_config()
    engine = build_face_engine(config)
    ensure_face_engine_available(engine)
    holdout_provenance = build_holdout_provenance(index.manifest, holdout_info)
    threshold_grid = normalize_grid(thresholds, DEFAULT_CALIBRATION_THRESHOLDS, lower=0.2, upper=0.9)
    margin_grid = normalize_grid(margins, DEFAULT_CALIBRATION_MARGINS, lower=0.0, upper=0.5)
    observations: list[dict[str, Any]] = []
    totals = Counter()
    low_quality_samples: list[dict[str, Any]] = []
    too_few_samples: list[dict[str, Any]] = []
    per_label_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for group in dataset.groups:
        label_counter = per_label_counts[group.label]
        group_canonical_label = canonical_label(group.label, label_aliases)
        for path in group.files:
            totals["files"] += 1
            label_counter["files"] += 1
            image_bgr = load_image_bgr(path)
            if image_bgr is None:
                totals["errors"] += 1
                label_counter["errors"] += 1
                continue
            faces = engine.detect(image_bgr, frame_ts=0.0)
            best_face = max(faces, key=lambda face: float(face.quality_score), default=None)
            if best_face is None:
                totals["no_face"] += 1
                label_counter["no_face"] += 1
                continue
            quality = float(best_face.quality_score)
            if quality < min_quality:
                low_quality_samples.append({"label": group.label, "path": str(path), "quality_score": quality})
            raw_match = match_face(index, best_face.embedding, threshold=-1.0, margin=-1.0)
            observation = {
                "label": group.label,
                "canonical_label": group_canonical_label,
                "path": str(path),
                "quality_score": quality,
                "face_count": len(faces),
                "best_cluster_id": raw_match.get("best_cluster_id"),
                "best_name": raw_match.get("best_name"),
                "best_canonical_name": canonical_label(raw_match.get("best_name"), label_aliases)
                if raw_match.get("best_name") is not None
                else None,
                "best_prototype_id": raw_match.get("best_prototype_id"),
                "prototype_threshold": raw_match.get("prototype_threshold"),
                "similarity": raw_match.get("similarity"),
                "second_similarity": raw_match.get("second_similarity"),
                "margin": raw_match.get("margin"),
            }
            observations.append(observation)
            totals["evaluated"] += 1
            totals["faces"] += len(faces)
            label_counter["evaluated"] += 1
            label_counter["faces"] += len(faces)

    for label, counts in sorted(per_label_counts.items()):
        if int(counts["evaluated"]) < 5:
            too_few_samples.append({"label": label, "evaluated": int(counts["evaluated"]), "files": int(counts["files"])})

    grid_results = [
        summarize_calibration(observations, threshold, margin)
        for threshold in threshold_grid
        for margin in margin_grid
    ]
    current_index = summarize_calibration(observations, None, index.margin)
    recommended = max(grid_results, key=calibration_rank) if grid_results else summarize_calibration([], 0.0, 0.0)
    safety_candidate = select_safety_candidate(grid_results)
    minimum_risk_candidate = select_minimum_risk_candidate(grid_results)
    reviewed_recommended_confusions = annotate_confusions_with_review_decisions(
        recommended.get("confusions", []) if isinstance(recommended.get("confusions"), list) else [],
        label_aliases,
    )
    reviewed_current_confusions = annotate_confusions_with_review_decisions(
        current_index.get("confusions", []) if isinstance(current_index.get("confusions"), list) else [],
        label_aliases,
    )
    grid_summary = summarize_calibration_grid(grid_results)
    people = summarize_people_for_grid(observations, recommended["threshold"], recommended["margin"])
    person_thresholds = suggest_person_thresholds(observations)
    hard_negative_thresholds = suggest_hard_negative_thresholds(
        observations,
        default_threshold=float(recommended.get("threshold") or index.threshold),
        margin=float(recommended.get("margin") or index.margin),
    )
    hard_negative_candidate = summarize_hard_negative_candidate(
        observations,
        hard_negative_thresholds,
        default_threshold=float(recommended.get("threshold") or index.threshold),
        margin=float(recommended.get("margin") or index.margin),
    )
    report: dict[str, Any] = {
        "format": "FaceAlbumManager.threshold_calibration",
        "version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "holdout_manifest" if holdout_info else "labeled_folder",
        "evaluation_root": str(dataset.root),
        "holdout": holdout_info,
        "sampling": sampling_info,
        "index_dir": str(index.root),
        "index_model_version": index.manifest.get("model_version"),
        "index_model_type": index.manifest.get("model_type", "single_centroid"),
        "index_created_at": index.manifest.get("created_at"),
        "index_source_run_id": index.manifest.get("source_run_id"),
        "index_source_run": index.manifest.get("source_run"),
        "holdout_provenance": holdout_provenance,
        "default_threshold": index.threshold,
        "default_margin": index.margin,
        "threshold_grid": threshold_grid,
        "margin_grid": margin_grid,
        "face_engine": status_as_dict(engine.status),
        "label_aliases": public_label_aliases(label_aliases),
        "total_files": dataset.supported_files,
        "unsupported_files": dataset.unsupported_files,
        "summary": {
            "files": int(totals["files"]),
            "evaluated": int(totals["evaluated"]),
            "faces": int(totals["faces"]),
            "no_face": int(totals["no_face"]),
            "errors": int(totals["errors"]),
        },
        "recommended": recommended,
        "current_index": current_index,
        "people": people,
        "suggested_person_thresholds": person_thresholds,
        "hard_negative_thresholds": hard_negative_thresholds,
        "hard_negative_candidate": hard_negative_candidate,
        "grid_results": grid_results,
        "grid_summary": grid_summary,
        "safety_candidate": safety_candidate,
        "minimum_risk_candidate": minimum_risk_candidate,
        "reviewed_confusions": {
            "recommended": reviewed_recommended_confusions,
            "current_index": reviewed_current_confusions,
        },
        "low_quality_samples": low_quality_samples[:100],
        "too_few_samples": too_few_samples,
    }
    report["action_items"] = build_calibration_action_items(report)
    report["quality_gate"] = build_quality_gate(report["recommended"], report["action_items"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = output_dir / f"calibration_{stamp}.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_evaluation_dataset(
    root: Path | None,
    max_files: int | None = None,
    holdout_manifest: Path | None = None,
) -> tuple[LabeledDataset, dict[str, Any] | None, dict[str, Any]]:
    if holdout_manifest is None:
        if root is None:
            raise ValueError("evaluation root is required when no holdout manifest is provided")
        source_dataset = scan_labeled_dataset(root)
        dataset = source_dataset
        method = "all_files"
        if max_files and max_files > 0 and source_dataset.supported_files > max_files:
            dataset = limit_dataset_files(source_dataset, max_files)
            method = "balanced_by_label"
        return dataset, None, build_sampling_info(source_dataset, dataset, max_files, method)

    manifest = load_holdout_manifest(holdout_manifest)
    source_dataset = dataset_from_holdout_manifest(holdout_manifest, root=root)
    dataset = source_dataset
    method = "holdout_manifest"
    if max_files and max_files > 0 and source_dataset.supported_files > max_files:
        dataset = limit_dataset_files(source_dataset, max_files)
        method = "holdout_manifest_balanced_by_label"
    holdout_info = {
        "manifest_path": manifest.get("manifest_path"),
        "source_root": manifest.get("source_root"),
        "selected_files": manifest.get("selected_files"),
        "label_count": manifest.get("label_count"),
        "config": manifest.get("config", {}),
    }
    return dataset, holdout_info, build_sampling_info(source_dataset, dataset, max_files, method)


def build_sampling_info(
    source_dataset: LabeledDataset,
    dataset: LabeledDataset,
    max_files: int | None,
    method: str,
) -> dict[str, Any]:
    return {
        "method": method,
        "requested_max_files": int(max_files) if max_files and max_files > 0 else None,
        "source_supported_files": int(source_dataset.supported_files),
        "source_label_count": int(source_dataset.label_count),
        "selected_files": int(dataset.supported_files),
        "selected_label_count": int(dataset.label_count),
        "selected_labels": [group.label for group in dataset.groups[:100]],
    }


def build_holdout_provenance(index_manifest: dict[str, Any], holdout_info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not holdout_info:
        return None
    source_run = index_manifest.get("source_run") if isinstance(index_manifest.get("source_run"), dict) else {}
    source_config = source_run.get("config") if isinstance(source_run.get("config"), dict) else {}
    holdout_manifest = str(holdout_info.get("manifest_path") or "")
    source_exclude = str(source_run.get("exclude_holdout_manifest") or source_config.get("exclude_holdout_manifest") or "")
    excluded_files = int_or_zero(source_run.get("excluded_holdout_files", source_config.get("excluded_holdout_files")))
    post_source_runs = source_run.get("post_source_label_runs") if isinstance(source_run.get("post_source_label_runs"), list) else []
    holdout_norm = normalize_path_for_compare(holdout_manifest)
    source_exclude_norm = normalize_path_for_compare(source_exclude)
    source_matches_holdout = bool(holdout_norm and source_exclude_norm and holdout_norm == source_exclude_norm)
    post_source_label_run_count = len(post_source_runs)
    source_mode = str(index_manifest.get("source_mode") or "database")
    isolated_source = source_mode == "training-run"
    strict_holdout = source_matches_holdout and excluded_files > 0 and (isolated_source or post_source_label_run_count == 0)
    if strict_holdout:
        reason = "excluded_from_source_training"
    elif not source_run:
        reason = "missing_index_source_run"
    elif post_source_label_run_count > 0 and not isolated_source:
        reason = "post_source_label_runs_present"
    elif source_exclude and not source_matches_holdout:
        reason = "source_excluded_different_holdout"
    else:
        reason = "holdout_not_recorded_as_excluded"
    return {
        "holdout_manifest": holdout_manifest,
        "index_source_run_id": index_manifest.get("source_run_id"),
        "source_run_id": source_run.get("id"),
        "source_mode": source_mode,
        "isolated_source": isolated_source,
        "source_exclude_holdout_manifest": source_exclude,
        "source_excluded_holdout_files": excluded_files,
        "source_matches_holdout": source_matches_holdout,
        "post_source_label_run_count": post_source_label_run_count,
        "post_source_label_run_ids": [str(item.get("id") or "") for item in post_source_runs[:12] if isinstance(item, dict)],
        "strict_holdout": strict_holdout,
        "reason": reason,
    }


def normalize_path_for_compare(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve()).casefold()
    except Exception:
        return text.replace("/", "\\").casefold()


def int_or_zero(value: Any) -> int:
    if value is None or value == "":
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def limit_dataset_files(dataset: LabeledDataset, max_files: int) -> LabeledDataset:
    requested = max(0, int(max_files))
    if requested <= 0:
        raise ValueError("max_files removed every evaluation file")
    source_groups = [group for group in dataset.groups if group.files]
    selected: dict[int, list[Path]] = {index: [] for index in range(len(source_groups))}

    if requested < len(source_groups):
        for index in evenly_spaced_indices(len(source_groups), requested):
            selected[index].append(source_groups[index].files[0])
    else:
        remaining = min(requested, dataset.supported_files)
        offsets = [0 for _ in source_groups]
        while remaining > 0:
            made_progress = False
            for index, group in enumerate(source_groups):
                offset = offsets[index]
                if offset >= len(group.files):
                    continue
                selected[index].append(group.files[offset])
                offsets[index] += 1
                remaining -= 1
                made_progress = True
                if remaining <= 0:
                    break
            if not made_progress:
                break

    groups = [
        LabeledFileGroup(label=group.label, root=group.root, files=selected[index], unsupported_files=group.unsupported_files)
        for index, group in enumerate(source_groups)
        if selected[index]
    ]
    if not groups:
        raise ValueError("max_files removed every evaluation file")
    return LabeledDataset(
        root=dataset.root,
        groups=groups,
        supported_files=sum(len(group.files) for group in groups),
        unsupported_files=dataset.unsupported_files,
    )


def evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    indices = [round(index * (total - 1) / (count - 1)) for index in range(count)]
    seen: set[int] = set()
    unique: list[int] = []
    for index in indices:
        normalized = max(0, min(total - 1, int(index)))
        if normalized not in seen:
            unique.append(normalized)
            seen.add(normalized)
    if len(unique) < count:
        for index in range(total):
            if index in seen:
                continue
            unique.append(index)
            if len(unique) >= count:
                break
    return sorted(unique)


def compare_evaluation_reports(baseline_path: Path, candidate_path: Path, output_dir: Path = EXPORT_DIR) -> dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    baseline_summary = baseline.get("summary", {})
    candidate_summary = candidate.get("summary", {})
    comparison = {
        "format": "FaceAlbumManager.evaluation_comparison",
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_report": str(baseline_path),
        "candidate_report": str(candidate_path),
        "baseline_model": {
            "model_version": baseline.get("index_model_version"),
            "model_type": baseline.get("index_model_type"),
            "index_created_at": baseline.get("index_created_at"),
        },
        "candidate_model": {
            "model_version": candidate.get("index_model_version"),
            "model_type": candidate.get("index_model_type"),
            "index_created_at": candidate.get("index_created_at"),
        },
        "metrics": {
            "accuracy_delta": metric_delta(baseline_summary, candidate_summary, "accuracy"),
            "unknown_rate_delta": metric_delta(baseline_summary, candidate_summary, "unknown_rate"),
            "misidentify_rate_delta": metric_delta(baseline_summary, candidate_summary, "misidentify_rate"),
        },
        "verdict": "unknown",
        "baseline_summary": baseline_summary,
        "candidate_summary": candidate_summary,
    }
    accuracy_delta = comparison["metrics"]["accuracy_delta"]
    unknown_delta = comparison["metrics"]["unknown_rate_delta"]
    wrong_delta = comparison["metrics"]["misidentify_rate_delta"]
    if accuracy_delta > 0 and wrong_delta <= 0:
        comparison["verdict"] = "candidate_better"
    elif accuracy_delta < 0 or wrong_delta > 0.01:
        comparison["verdict"] = "candidate_worse"
    elif abs(accuracy_delta) <= 0.005 and abs(unknown_delta) <= 0.01 and abs(wrong_delta) <= 0.005:
        comparison["verdict"] = "similar"
    else:
        comparison["verdict"] = "mixed"
    comparison["action_items"] = build_comparison_action_items(comparison)

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = output_dir / f"evaluation_compare_{stamp}.json"
    comparison["report_path"] = str(output_path)
    output_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    return comparison


def build_quality_gate(summary: dict[str, Any], action_items: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = int(summary.get("evaluated") or 0)
    wrong = int(summary.get("wrong") or 0)
    unknown_rate = float(summary.get("unknown_rate") or 0.0)
    high_actions = sum(1 for item in action_items if item.get("priority") == "high")
    medium_actions = sum(1 for item in action_items if item.get("priority") == "medium")
    if evaluated == 0:
        status = "insufficient_data"
        message = "没有可评估的人脸样本，不能判断模型质量。"
    elif wrong > 0:
        status = "unsafe"
        if high_actions:
            message = "存在误识别，自动归类前需要优先复核混淆人物。"
        else:
            message = "存在误识别，但未发现未处理的高优先级复核项；需要改进训练样本、标签或阈值策略后重评。"
    elif unknown_rate >= 0.5 or high_actions:
        status = "needs_review"
        message = "unknown 或高优先级建议较多，需要先复核再全量使用。"
    elif unknown_rate >= 0.2 or medium_actions:
        status = "watch"
        message = "模型可用但仍有可优化项，建议扩大评估集后再调整阈值。"
    else:
        status = "pass"
        message = "当前评估未发现明显误识别风险。"
    return {
        "status": status,
        "message": message,
        "evaluated": evaluated,
        "high_action_count": high_actions,
        "medium_action_count": medium_actions,
    }


def build_evaluation_action_items(report: dict[str, Any]) -> list[dict[str, Any]]:
    summary = report.get("summary", {})
    people = report.get("people", [])
    action_items: list[dict[str, Any]] = []
    evaluated = int(summary.get("evaluated") or 0)
    unknown_rate = float(summary.get("unknown_rate") or 0.0)
    misidentify_rate = float(summary.get("misidentify_rate") or 0.0)
    unknown_reasons = summary.get("unknown_reasons") if isinstance(summary.get("unknown_reasons"), dict) else {}

    if evaluated < 30:
        action_items.append(
            make_action_item(
                "medium",
                "increase_evaluation_sample",
                "评估样本少，建议扩大到每人至少 5 张或总计 100 张以上再判断模型好坏。",
                {"evaluated": evaluated, "files": summary.get("files")},
            )
        )

    for item in report.get("confusions", [])[:8]:
        expected = str(item.get("expected") or "")
        predicted = str(item.get("predicted") or "")
        count = int(item.get("count") or 0)
        review_decision = str(item.get("review_decision") or "")
        if review_decision == "distinct":
            action_items.append(
                make_action_item(
                    "medium",
                    "improve_hard_negative_pair",
                    f"{expected} 与 {predicted} 已确认是不同人，但仍出现 {count} 次误识别；优先补充两人的清晰样本或提高该 pair 的分离度。",
                    {"expected": expected, "predicted": predicted, "count": count, "review_decision": review_decision},
                    labels=[expected, predicted],
                )
            )
        else:
            action_items.append(
                make_action_item(
                    "high",
                    "review_confusion_pair",
                    f"复核 {expected} 与 {predicted}，当前评估出现 {count} 次误识别。",
                    {"expected": expected, "predicted": predicted, "count": count, "review_decision": review_decision or None},
                    labels=[expected, predicted],
                )
            )

    if unknown_rate >= 0.5 and evaluated > 0:
        dominant_reason = dominant_counter_item(unknown_reasons)
        if dominant_reason and dominant_reason[0] == "low_margin":
            message = "unknown 主要来自 Top1/Top2 差距过小，优先处理易混淆人物或合并重复人物名。"
        elif dominant_reason and dominant_reason[0] == "low_similarity":
            message = "unknown 主要来自相似度不足，建议补充高质量正脸样本或检查评估目录标签。"
        else:
            message = "unknown 比例过高，建议先运行校准报告并复核样本标签。"
        action_items.append(
            make_action_item(
                "high",
                "reduce_unknown_rate",
                message,
                {"unknown_rate": unknown_rate, "unknown_reasons": unknown_reasons},
            )
        )
    elif unknown_rate >= 0.2 and evaluated > 0:
        action_items.append(
            make_action_item(
                "medium",
                "watch_unknown_rate",
                "unknown 比例偏高，建议扩大评估集后再调低阈值或 margin。",
                {"unknown_rate": unknown_rate, "unknown_reasons": unknown_reasons},
            )
        )

    reviewed_distinct_by_expected: Counter[str] = Counter()
    for item in report.get("confusions", []):
        if item.get("review_decision") == "distinct":
            reviewed_distinct_by_expected[str(item.get("expected") or "")] += int(item.get("count") or 0)

    for person in people:
        person_evaluated = int(person.get("evaluated") or 0)
        if person_evaluated <= 0:
            continue
        label = str(person.get("label") or "")
        person_unknown_rate = float(person.get("unknown_rate") or 0.0)
        person_wrong = int(person.get("wrong") or 0)
        if person_wrong > 0:
            if reviewed_distinct_by_expected[label] >= person_wrong:
                action_items.append(
                    make_action_item(
                        "medium",
                        "improve_person_separation",
                        f"{label} 的误识别主要来自已确认不同人的 pair，建议补充高质量样本或提高个人阈值。",
                        {
                            "label": label,
                            "wrong": person_wrong,
                            "evaluated": person_evaluated,
                            "reviewed_distinct_wrong": int(reviewed_distinct_by_expected[label]),
                        },
                        label=label,
                    )
                )
            else:
                action_items.append(
                    make_action_item(
                        "high",
                        "review_person_errors",
                        f"{label} 存在误识别样本，进入自动归类前需要人工复核。",
                        {
                            "label": label,
                            "wrong": person_wrong,
                            "evaluated": person_evaluated,
                            "reviewed_distinct_wrong": int(reviewed_distinct_by_expected[label]),
                        },
                        label=label,
                    )
                )
        elif person_evaluated >= 3 and person_unknown_rate >= 0.8:
            action_items.append(
                make_action_item(
                    "medium",
                    "improve_person_recall",
                    f"{label} 的 unknown 比例很高，建议补充清晰样本或检查是否与其他人物重复。",
                    {"label": label, "unknown_rate": person_unknown_rate, "evaluated": person_evaluated},
                    label=label,
                )
            )

    for item in report.get("too_few_samples", [])[:12]:
        label = str(item.get("label") or "")
        action_items.append(
            make_action_item(
                "medium",
                "collect_more_samples",
                f"{label} 可评估样本不足，建议补到至少 5 张清晰人脸。",
                {"label": label, "evaluated": item.get("evaluated"), "files": item.get("files")},
                label=label,
            )
        )

    low_quality_by_label: Counter[str] = Counter()
    for sample in report.get("low_quality_samples", []):
        low_quality_by_label[str(sample.get("label") or sample.get("path") or "unknown")] += 1
    for label, count in low_quality_by_label.most_common(8):
        action_items.append(
            make_action_item(
                "low",
                "review_low_quality_samples",
                f"{label} 有 {count} 个低质量样本，可作为清理或补样本参考。",
                {"label": label, "count": count},
                label=label,
            )
        )

    if misidentify_rate == 0 and 0 < evaluated and not action_items:
        action_items.append(
            make_action_item(
                "low",
                "keep_monitoring",
                "当前小样本评估未发现误识别，建议扩大样本继续验证。",
                {"evaluated": evaluated},
            )
        )
    return sort_action_items(action_items)[:50]


def build_calibration_action_items(report: dict[str, Any]) -> list[dict[str, Any]]:
    recommended = report.get("recommended", {})
    safety_candidate = report.get("safety_candidate") if isinstance(report.get("safety_candidate"), dict) else None
    minimum_risk_candidate = (
        report.get("minimum_risk_candidate") if isinstance(report.get("minimum_risk_candidate"), dict) else None
    )
    default_threshold = float(report.get("default_threshold") or 0.0)
    default_margin = float(report.get("default_margin") or 0.0)
    threshold = float(recommended.get("threshold") or default_threshold)
    margin = float(recommended.get("margin") or default_margin)
    action_items: list[dict[str, Any]] = []
    if int(recommended.get("evaluated") or 0) > 0 and float(recommended.get("accuracy") or 0.0) == 0.0 and float(recommended.get("unknown_rate") or 0.0) >= 0.8:
        action_items.append(
            make_action_item(
                "high",
                "calibration_uninformative",
                "校准集没有正向命中，先复核重复人物、标签或 prototype 混淆，再调整阈值。",
                {"recommended": recommended},
            )
        )
    if abs(threshold - default_threshold) >= 0.03 or abs(margin - default_margin) >= 0.02:
        action_items.append(
            make_action_item(
                "medium",
                "apply_calibration_candidate",
                "校准建议调整阈值或 margin，应用前请先比较新旧评估报告。",
                {
                    "default_threshold": default_threshold,
                    "recommended_threshold": threshold,
                    "default_margin": default_margin,
                    "recommended_margin": margin,
                },
            )
        )
    if float(recommended.get("misidentify_rate") or 0.0) > 0:
        recommended_confusions = recommended.get("confusions") if isinstance(recommended.get("confusions"), list) else []
        confusion_occurrences = sum(int(item.get("count") or 0) for item in recommended_confusions if isinstance(item, dict))
        reviewed_distinct_occurrences = sum(
            int(item.get("count") or 0)
            for item in recommended_confusions
            if isinstance(item, dict) and item.get("review_decision") == "distinct"
        )
        all_reviewed_distinct = bool(confusion_occurrences) and reviewed_distinct_occurrences >= confusion_occurrences
        if all_reviewed_distinct:
            action_items.append(
                make_action_item(
                    "medium",
                    "calibration_needs_hard_negative_improvement",
                    "推荐阈值的误识别集中在已确认不同人的 pair；不建议直接应用，先补充 hard negative 样本或提高相关人物阈值。",
                    {
                        "recommended": recommended,
                        "reviewed_distinct_occurrences": reviewed_distinct_occurrences,
                        "confusion_occurrences": confusion_occurrences,
                    },
                )
            )
            hard_negative_candidate = report.get("hard_negative_candidate") if isinstance(report.get("hard_negative_candidate"), dict) else {}
            if hard_negative_candidate and int(hard_negative_candidate.get("wrong") or 0) < int(recommended.get("wrong") or 0):
                candidate_wrong = int(hard_negative_candidate.get("wrong") or 0)
                candidate_unknown_rate = float(hard_negative_candidate.get("unknown_rate") or 0.0)
                candidate_priority = "medium" if candidate_wrong == 0 else "low"
                action_items.append(
                    make_action_item(
                        candidate_priority,
                        "hard_negative_threshold_candidate",
                        (
                            "hard negative 个人阈值候选可降低误识别；应用前需要重新导出/复评确认召回损失。"
                            if candidate_wrong
                            else "hard negative 个人阈值候选可把当前校准误识别降为 0；应用前需要重新导出/复评确认 unknown 上升是否可接受。"
                        ),
                        {
                            "recommended_wrong": recommended.get("wrong"),
                            "candidate_wrong": candidate_wrong,
                            "recommended_unknown_rate": recommended.get("unknown_rate"),
                            "candidate_unknown_rate": candidate_unknown_rate,
                            "threshold_count": len(report.get("hard_negative_thresholds", []))
                            if isinstance(report.get("hard_negative_thresholds"), list)
                            else 0,
                            "candidate": hard_negative_candidate,
                        },
                    )
                )
        else:
            action_items.append(
                make_action_item(
                    "high",
                    "calibration_has_misidentification",
                    "推荐阈值仍存在误识别，不建议直接应用到生产索引。",
                    {"recommended": recommended},
                )
            )
        if safety_candidate:
            safety_priority = "medium"
            safety_message = "存在误识别为 0 的保守阈值候选；应用前需要确认 unknown 上升是否可接受，并用隔离 holdout 重新评估。"
            if all_reviewed_distinct:
                safety_message = "存在误识别为 0 的保守阈值候选；可作为 hard negative 改进后的对照，但应用前仍需隔离 holdout 复评。"
            action_items.append(
                make_action_item(
                    safety_priority,
                    "calibration_safety_candidate_available",
                    safety_message,
                    {"recommended": recommended, "safety_candidate": safety_candidate},
                )
            )
        elif minimum_risk_candidate:
            priority = "medium" if all_reviewed_distinct else "high"
            message = (
                "当前校准网格仍找不到误识别为 0 的阈值组合；误识别 pair 已复核为不同人，先改进样本分离度。"
                if all_reviewed_distinct
                else "当前校准网格仍找不到误识别为 0 的阈值组合，必须先复核高风险混淆人物。"
            )
            action_items.append(
                make_action_item(
                    priority,
                    "calibration_no_zero_misidentify_candidate",
                    message,
                    {"recommended": recommended, "minimum_risk_candidate": minimum_risk_candidate},
                )
            )
    for item in report.get("too_few_samples", [])[:12]:
        label = str(item.get("label") or "")
        action_items.append(
            make_action_item(
                "medium",
                "collect_more_samples",
                f"{label} 校准样本不足，个人阈值建议不稳定。",
                {"label": label, "evaluated": item.get("evaluated"), "files": item.get("files")},
                label=label,
            )
        )
    if not action_items:
        action_items.append(
            make_action_item(
                "low",
                "calibration_stable",
                "校准结果与当前阈值接近，可继续用更大评估集验证。",
                {"recommended": recommended},
            )
        )
    return sort_action_items(action_items)[:50]


def build_comparison_action_items(comparison: dict[str, Any]) -> list[dict[str, Any]]:
    verdict = comparison.get("verdict")
    metrics = comparison.get("metrics", {})
    if verdict == "candidate_better":
        return [
            make_action_item(
                "low",
                "candidate_better",
                "候选模型优于基线，可考虑进入更大评估集或生产切换前复核。",
                metrics,
            )
        ]
    if verdict == "candidate_worse":
        return [
            make_action_item(
                "high",
                "candidate_worse",
                "候选模型比基线差，不建议替换当前模型。",
                metrics,
            )
        ]
    if verdict == "mixed":
        return [
            make_action_item(
                "medium",
                "candidate_mixed",
                "候选模型指标有取舍，需要查看误识别和 unknown 变化后再决定。",
                metrics,
            )
        ]
    return [
        make_action_item(
            "low",
            "candidate_similar",
            "两个评估报告差异很小，优先选择版本更新、样本来源更清晰的模型。",
            metrics,
        )
    ]


def make_action_item(
    priority: str,
    item_type: str,
    message: str,
    evidence: dict[str, Any] | None = None,
    label: str | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "priority": priority,
        "type": item_type,
        "message": message,
        "evidence": evidence or {},
    }
    if label:
        item["label"] = label
    if labels:
        item["labels"] = labels
    return item


def sort_action_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    priority_rank = {"high": 0, "medium": 1, "low": 2}
    type_rank = {
        "review_confusion_pair": 0,
        "review_person_errors": 1,
        "calibration_has_misidentification": 2,
        "calibration_no_zero_misidentify_candidate": 3,
        "improve_hard_negative_pair": 4,
        "improve_person_separation": 5,
        "calibration_needs_hard_negative_improvement": 6,
        "hard_negative_threshold_candidate": 7,
        "calibration_safety_candidate_available": 8,
        "reduce_unknown_rate": 9,
        "watch_unknown_rate": 10,
        "apply_calibration_candidate": 11,
        "collect_more_samples": 20,
        "improve_person_recall": 21,
        "review_low_quality_samples": 30,
    }
    return sorted(
        items,
        key=lambda item: (
            priority_rank.get(str(item.get("priority")), 3),
            type_rank.get(str(item.get("type")), 50),
            str(item.get("label") or ""),
        ),
    )


def dominant_counter_item(counter: dict[str, Any]) -> tuple[str, int] | None:
    if not counter:
        return None
    key, value = max(counter.items(), key=lambda item: int(item[1] or 0))
    return str(key), int(value or 0)


def summarize_calibration(observations: list[dict[str, Any]], threshold: float | None, margin: float) -> dict[str, Any]:
    stats = Counter()
    confusion_counter: Counter[tuple[str, str]] = Counter()
    for item in observations:
        stats["evaluated"] += 1
        predicted = prediction_for_observation(item, threshold, margin)
        predicted_canonical = prediction_for_observation(item, threshold, margin, canonical=True)
        expected_canonical = str(item.get("canonical_label") or item["label"])
        if predicted is None:
            stats["unknown"] += 1
        elif predicted_canonical == expected_canonical:
            stats["correct"] += 1
            if predicted != item["label"]:
                stats["alias_correct"] += 1
        else:
            stats["wrong"] += 1
            confusion_counter[(str(item["label"]), str(predicted))] += 1
    evaluated = int(stats["evaluated"])
    return {
        "threshold": None if threshold is None else round(float(threshold), 4),
        "threshold_mode": "prototype" if threshold is None else "global",
        "margin": round(float(margin), 4),
        "evaluated": evaluated,
        "correct": int(stats["correct"]),
        "alias_correct": int(stats["alias_correct"]),
        "unknown": int(stats["unknown"]),
        "wrong": int(stats["wrong"]),
        "accuracy": safe_ratio(stats["correct"], evaluated),
        "unknown_rate": safe_ratio(stats["unknown"], evaluated),
        "misidentify_rate": safe_ratio(stats["wrong"], evaluated),
        "confusions": [
            {"expected": expected, "predicted": predicted, "count": count}
            for (expected, predicted), count in confusion_counter.most_common(10)
        ],
    }


def select_safety_candidate(grid_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        item
        for item in grid_results
        if int(item.get("evaluated") or 0) > 0 and int(item.get("wrong") or 0) == 0
    ]
    if not candidates:
        return None
    return dict(
        max(
            candidates,
            key=lambda item: (
                int(item.get("correct") or 0),
                -int(item.get("unknown") or 0),
                float(item.get("accuracy") or 0.0),
                float(item.get("threshold") or 0.0),
                float(item.get("margin") or 0.0),
            ),
        )
    )


def select_minimum_risk_candidate(grid_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [item for item in grid_results if int(item.get("evaluated") or 0) > 0]
    if not candidates:
        return None
    return dict(
        min(
            candidates,
            key=lambda item: (
                int(item.get("wrong") or 0),
                -int(item.get("correct") or 0),
                int(item.get("unknown") or 0),
                -float(item.get("threshold") or 0.0),
                -float(item.get("margin") or 0.0),
            ),
        )
    )


def summarize_calibration_grid(grid_results: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [item for item in grid_results if int(item.get("evaluated") or 0) > 0]
    if not candidates:
        return {
            "count": len(grid_results),
            "has_safety_candidate": False,
            "minimum_wrong": None,
            "best_correct_at_minimum_wrong": None,
        }
    minimum_wrong = min(int(item.get("wrong") or 0) for item in candidates)
    best_at_minimum_wrong = max(
        (item for item in candidates if int(item.get("wrong") or 0) == minimum_wrong),
        key=lambda item: int(item.get("correct") or 0),
    )
    return {
        "count": len(grid_results),
        "has_safety_candidate": minimum_wrong == 0,
        "minimum_wrong": minimum_wrong,
        "best_correct_at_minimum_wrong": int(best_at_minimum_wrong.get("correct") or 0),
        "best_threshold_at_minimum_wrong": best_at_minimum_wrong.get("threshold"),
        "best_margin_at_minimum_wrong": best_at_minimum_wrong.get("margin"),
        "best_unknown_rate_at_minimum_wrong": best_at_minimum_wrong.get("unknown_rate"),
    }


def summarize_people_for_grid(observations: list[dict[str, Any]], threshold: float | None, margin: float) -> list[dict[str, Any]]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    canonical_by_label: dict[str, str] = {}
    for item in observations:
        label = str(item["label"])
        canonical_by_label[label] = str(item.get("canonical_label") or label)
        stats = grouped[label]
        stats["evaluated"] += 1
        predicted = prediction_for_observation(item, threshold, margin)
        predicted_canonical = prediction_for_observation(item, threshold, margin, canonical=True)
        if predicted is None:
            stats["unknown"] += 1
        elif predicted_canonical == canonical_by_label[label]:
            stats["correct"] += 1
            if predicted != label:
                stats["alias_correct"] += 1
        else:
            stats["wrong"] += 1
    people = []
    for label, stats in sorted(grouped.items()):
        evaluated = int(stats["evaluated"])
        people.append(
            {
                "label": label,
                "canonical_label": canonical_by_label.get(label, label),
                "evaluated": evaluated,
                "correct": int(stats["correct"]),
                "alias_correct": int(stats["alias_correct"]),
                "unknown": int(stats["unknown"]),
                "wrong": int(stats["wrong"]),
                "accuracy": safe_ratio(stats["correct"], evaluated),
                "unknown_rate": safe_ratio(stats["unknown"], evaluated),
                "misidentify_rate": safe_ratio(stats["wrong"], evaluated),
            }
        )
    return people


def prediction_for_observation(item: dict[str, Any], threshold: float | None, margin: float, *, canonical: bool = False) -> str | None:
    similarity = item.get("similarity")
    actual_margin = item.get("margin")
    if similarity is None or actual_margin is None:
        return None
    cutoff = item.get("prototype_threshold") if threshold is None else threshold
    if cutoff is None:
        return None
    if float(similarity) < float(cutoff) or float(actual_margin) < float(margin):
        return None
    key = "best_canonical_name" if canonical else "best_name"
    return str(item.get(key) or "unknown")


def calibration_rank(item: dict[str, Any]) -> tuple[float, float, float, float]:
    wrong_rate = float(item.get("misidentify_rate") or 0.0)
    accuracy = float(item.get("accuracy") or 0.0)
    unknown_rate = float(item.get("unknown_rate") or 0.0)
    threshold = float(item.get("threshold") or 0.0)
    score = accuracy - (wrong_rate * 4.0) - (unknown_rate * 0.25)
    return (score, -wrong_rate, -unknown_rate, threshold)


def suggest_person_thresholds(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = sorted({str(item["label"]) for item in observations})
    suggestions = []
    for label in labels:
        label_canonical = next(
            (str(item.get("canonical_label") or label) for item in observations if str(item["label"]) == label),
            label,
        )
        positive_scores = [
            float(item["similarity"])
            for item in observations
            if item.get("similarity") is not None
            and item.get("label") == label
            and item.get("best_canonical_name") == label_canonical
        ]
        false_positive_scores = [
            float(item["similarity"])
            for item in observations
            if item.get("similarity") is not None
            and item.get("canonical_label") != label_canonical
            and item.get("best_canonical_name") == label_canonical
        ]
        if positive_scores:
            positive_floor = float(np.percentile(np.asarray(positive_scores, dtype=np.float32), 10)) - 0.02
        else:
            positive_floor = 0.50
        false_ceiling = max(false_positive_scores) + 0.02 if false_positive_scores else 0.45
        threshold = max(0.45, min(0.68, max(positive_floor, false_ceiling)))
        suggestions.append(
            {
                "label": label,
                "canonical_label": label_canonical,
                "recommended_threshold": round(float(threshold), 4),
                "positive_count": len(positive_scores),
                "false_positive_count": len(false_positive_scores),
                "positive_p10": round(float(positive_floor + 0.02), 4) if positive_scores else None,
                "max_false_positive": round(float(max(false_positive_scores)), 4) if false_positive_scores else None,
                "status": "ok" if positive_scores else "no_positive_samples",
            }
        )
    return suggestions


def suggest_hard_negative_thresholds(
    observations: list[dict[str, Any]],
    *,
    default_threshold: float,
    margin: float,
    buffer: float = 0.02,
    upper: float = 0.86,
) -> list[dict[str, Any]]:
    labels = sorted(
        {
            str(item.get("best_canonical_name") or "")
            for item in observations
            if item.get("best_canonical_name")
        }
    )
    suggestions: list[dict[str, Any]] = []
    for label in labels:
        positive_items = [
            item
            for item in observations
            if item.get("similarity") is not None
            and str(item.get("canonical_label") or "") == label
            and str(item.get("best_canonical_name") or "") == label
        ]
        false_items = [
            item
            for item in observations
            if item.get("similarity") is not None
            and str(item.get("canonical_label") or "") != label
            and str(item.get("best_canonical_name") or "") == label
        ]
        if not false_items:
            continue
        positive_scores = [float(item["similarity"]) for item in positive_items]
        false_scores = [float(item["similarity"]) for item in false_items]
        max_false = max(false_scores)
        required_threshold = max_false + buffer
        recommended_threshold = round(float(max(default_threshold, min(upper, required_threshold))), 4)
        positive_kept = sum(
            1
            for item in positive_items
            if float(item.get("similarity") or 0.0) >= recommended_threshold and float(item.get("margin") or 0.0) >= margin
        )
        false_blocked = sum(
            1
            for item in false_items
            if float(item.get("similarity") or 0.0) < recommended_threshold or float(item.get("margin") or 0.0) < margin
        )
        examples = [
            {
                "expected": item.get("label"),
                "predicted": item.get("best_name"),
                "path": item.get("path"),
                "similarity": round(float(item.get("similarity") or 0.0), 4),
                "margin": round(float(item.get("margin") or 0.0), 4),
            }
            for item in sorted(false_items, key=lambda entry: float(entry.get("similarity") or 0.0), reverse=True)[:5]
        ]
        if not positive_items:
            status = "no_positive_samples"
        elif positive_kept < len(positive_items):
            status = "recall_tradeoff"
        elif false_blocked >= len(false_items):
            status = "blocks_false_positives"
        else:
            status = "partial"
        suggestions.append(
            {
                "label": label,
                "recommended_threshold": recommended_threshold,
                "default_threshold": round(float(default_threshold), 4),
                "required_threshold": round(float(required_threshold), 4),
                "max_false_positive": round(float(max_false), 4),
                "positive_count": len(positive_items),
                "false_positive_count": len(false_items),
                "false_positive_blocked": int(false_blocked),
                "positive_kept": int(positive_kept),
                "positive_kept_rate": safe_ratio(positive_kept, len(positive_items)),
                "status": status,
                "examples": examples,
            }
        )
    return sorted(
        suggestions,
        key=lambda item: (
            -int(item.get("false_positive_blocked") or 0),
            -float(item.get("max_false_positive") or 0.0),
            str(item.get("label") or ""),
        ),
    )


def summarize_hard_negative_candidate(
    observations: list[dict[str, Any]],
    threshold_suggestions: list[dict[str, Any]],
    *,
    default_threshold: float,
    margin: float,
) -> dict[str, Any]:
    threshold_by_label = {
        str(item.get("label") or ""): float(item.get("recommended_threshold"))
        for item in threshold_suggestions
        if item.get("label") and item.get("recommended_threshold") is not None
    }
    stats = Counter()
    confusion_counter: Counter[tuple[str, str]] = Counter()
    for item in observations:
        stats["evaluated"] += 1
        similarity = item.get("similarity")
        actual_margin = item.get("margin")
        predicted = str(item.get("best_name") or "unknown")
        predicted_canonical = str(item.get("best_canonical_name") or predicted)
        expected_canonical = str(item.get("canonical_label") or item.get("label") or "")
        cutoff = threshold_by_label.get(predicted_canonical, float(default_threshold))
        if similarity is None or actual_margin is None or float(similarity) < cutoff or float(actual_margin) < margin:
            stats["unknown"] += 1
            continue
        if predicted_canonical == expected_canonical:
            stats["correct"] += 1
            if predicted != item.get("label"):
                stats["alias_correct"] += 1
        else:
            stats["wrong"] += 1
            confusion_counter[(str(item.get("label") or ""), predicted)] += 1
    evaluated = int(stats["evaluated"])
    return {
        "threshold_mode": "person_hard_negative",
        "default_threshold": round(float(default_threshold), 4),
        "margin": round(float(margin), 4),
        "threshold_count": len(threshold_by_label),
        "evaluated": evaluated,
        "correct": int(stats["correct"]),
        "alias_correct": int(stats["alias_correct"]),
        "unknown": int(stats["unknown"]),
        "wrong": int(stats["wrong"]),
        "accuracy": safe_ratio(stats["correct"], evaluated),
        "unknown_rate": safe_ratio(stats["unknown"], evaluated),
        "misidentify_rate": safe_ratio(stats["wrong"], evaluated),
        "confusions": [
            {"expected": expected, "predicted": predicted, "count": count}
            for (expected, predicted), count in confusion_counter.most_common(20)
        ],
    }


def normalize_grid(values: list[float] | None, fallback: list[float], lower: float, upper: float) -> list[float]:
    source = fallback if values is None else values
    normalized = sorted({round(max(lower, min(upper, float(value))), 4) for value in source})
    return normalized or fallback


def metric_delta(baseline_summary: dict[str, Any], candidate_summary: dict[str, Any], key: str) -> float:
    return round(float(candidate_summary.get(key) or 0.0) - float(baseline_summary.get(key) or 0.0), 6)


def safe_ratio(value: int | float, total: int | float) -> float:
    total_value = float(total or 0)
    if total_value <= 0:
        return 0.0
    return round(float(value or 0) / total_value, 6)


def suggest_threshold(default_threshold: float, stats: Counter[str]) -> float:
    if stats["wrong"] > 0:
        return min(0.68, round(default_threshold + 0.03, 3))
    if stats["unknown"] > stats["correct"] and stats["correct"] > 0:
        return max(0.45, round(default_threshold - 0.02, 3))
    return round(default_threshold, 3)


def load_image_bgr(path: Path) -> np.ndarray | None:
    try:
        import cv2  # type: ignore

        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is not None:
            return image
    except Exception:
        pass
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            arr = np.asarray(rgb)
            return arr[:, :, ::-1].copy()
    except Exception:
        pass
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
        finally:
            cap.release()
    except Exception:
        return None
    return None
