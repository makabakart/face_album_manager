from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR
from app.services.quality_gate_plan import build_quality_gate_plan
from app.services.quality_plan_export import build_quality_plan_evidence_files


def build_quality_repair_queue(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    confusion_limit: int = 8,
) -> dict[str, Any]:
    plan = build_quality_gate_plan(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(20, int(confusion_limit))),
        include_readiness=False,
    )
    return _quality_repair_queue_from_plan(plan)


def build_quality_repair_queue_from_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Build the public repair-queue payload from an already computed quality plan."""
    return _quality_repair_queue_from_plan(plan)


def build_quality_repair_queue_primary_action_preview(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    confusion_limit: int = 8,
) -> dict[str, Any]:
    queue = build_quality_repair_queue(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )
    return _primary_action_preview_from_queue(queue)


def build_quality_repair_todo(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    confusion_limit: int = 8,
) -> dict[str, Any]:
    """Return a compact read-only operator checklist for the current quality gate."""
    queue = build_quality_repair_queue(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )
    return _quality_repair_todo_from_queue(queue)


def build_quality_review_progress(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    confusion_limit: int = 8,
    snapshot_limit: int = 5,
) -> dict[str, Any]:
    """Return a read-only progress report for human quality-gate review."""
    queue = build_quality_repair_queue(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(20, int(confusion_limit))),
    )
    todo = _quality_repair_todo_from_queue(queue)
    summary = queue.get("summary") if isinstance(queue.get("summary"), dict) else {}
    next_review = todo.get("next_review") if isinstance(todo.get("next_review"), dict) else {}
    preview = todo.get("primary_action_preview") if isinstance(todo.get("primary_action_preview"), dict) else {}
    snapshot_limit = max(1, min(50, int(snapshot_limit)))
    todo_snapshots = list_quality_repair_todo_exports(export_dir, limit=snapshot_limit)
    progress_snapshots = list_quality_review_progress_exports(export_dir, limit=snapshot_limit)
    return {
        "format": "FaceAlbumManager.quality_review_progress",
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "state": queue.get("state"),
        "label": queue.get("label"),
        "model_version": queue.get("model_version"),
        "safe_for_blind_auto_classification": bool(queue.get("safe_for_blind_auto_classification")),
        "confusion_review_consistency": queue.get("confusion_review_consistency")
        if isinstance(queue.get("confusion_review_consistency"), dict)
        else {},
        "summary": {
            "current_step": summary.get("current_step"),
            "remaining_confusions": summary.get("remaining_confusions"),
            "high_remaining": summary.get("high_remaining"),
            "confusion_review_consistency_ok": summary.get("confusion_review_consistency_ok"),
            "confusion_review_consistency_conflict_count": summary.get("confusion_review_consistency_conflict_count"),
            "alias_group_count": summary.get("alias_group_count"),
            "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
            "evaluation_gate": summary.get("evaluation_gate"),
            "calibration_gate": summary.get("calibration_gate"),
            "primary_action_code": summary.get("primary_action_code"),
            "primary_action_label": summary.get("primary_action_label"),
        },
        "review_records": _face_confusion_review_record_summary(db, str(queue.get("model_version") or "")),
        "next_review": {
            "type": next_review.get("type"),
            "label": next_review.get("canonical") or next_review.get("target_name") or next_review.get("pair_label"),
            "target_cluster_id": next_review.get("target_cluster_id"),
            "review_url": next_review.get("review_url"),
            "target_url": next_review.get("target_url"),
            "pending_pair_count": next_review.get("pending_pair_count"),
            "member_count": next_review.get("member_count"),
        },
        "primary_action_preview": {
            "action_code": preview.get("action_code"),
            "action_label": preview.get("action_label"),
            "will_write_database_if_executed": bool(preview.get("will_write_database_if_executed")),
            "will_create_backup_if_executed": bool(preview.get("will_create_backup_if_executed")),
            "queue_fingerprint": preview.get("queue_fingerprint"),
        },
        "decision_workflow": todo.get("decision_workflow") if isinstance(todo.get("decision_workflow"), dict) else {},
        "review_todo_snapshots": todo_snapshots,
        "review_progress_snapshots": progress_snapshots,
        "ok": True,
    }


def _quality_repair_todo_from_queue(queue: dict[str, Any], generated_at: datetime | None = None) -> dict[str, Any]:
    preview = _primary_action_preview_from_queue(queue)
    summary = queue.get("summary") if isinstance(queue.get("summary"), dict) else {}
    current_step = queue.get("current_step_detail") if isinstance(queue.get("current_step_detail"), dict) else {}
    primary_action = preview.get("primary_action") if isinstance(preview.get("primary_action"), dict) else {}
    execution = preview.get("execution") if isinstance(preview.get("execution"), dict) else {}
    next_review = _repair_todo_next_review(queue, primary_action)
    generated_at = generated_at or datetime.now(timezone.utc)
    return {
        "format": "FaceAlbumManager.quality_repair_todo",
        "version": 1,
        "generated_at": generated_at.isoformat(),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "state": queue.get("state"),
        "label": queue.get("label"),
        "model_version": queue.get("model_version"),
        "safe_for_blind_auto_classification": bool(queue.get("safe_for_blind_auto_classification")),
        "confusion_review_consistency": queue.get("confusion_review_consistency")
        if isinstance(queue.get("confusion_review_consistency"), dict)
        else {},
        "summary": {
            "current_step": summary.get("current_step"),
            "remaining_confusions": summary.get("remaining_confusions"),
            "high_remaining": summary.get("high_remaining"),
            "confusion_review_consistency_ok": summary.get("confusion_review_consistency_ok"),
            "confusion_review_consistency_conflict_count": summary.get("confusion_review_consistency_conflict_count"),
            "alias_group_count": summary.get("alias_group_count"),
            "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
            "evaluation_gate": summary.get("evaluation_gate"),
            "calibration_gate": summary.get("calibration_gate"),
            "primary_action_code": summary.get("primary_action_code"),
            "primary_action_label": summary.get("primary_action_label"),
        },
        "current_step": current_step,
        "next_review": next_review,
        "primary_action_preview": {
            "action_code": primary_action.get("action_code"),
            "action_label": primary_action.get("action_label"),
            "target_type": primary_action.get("target_type"),
            "target_label": primary_action.get("target_label"),
            "will_write_database_if_executed": bool(preview.get("will_write_database")),
            "will_create_backup_if_executed": bool(preview.get("will_create_backup")),
            "backup_created_by_preview": bool(preview.get("backup_created")),
            "original_media_untouched_if_executed": bool(preview.get("original_media_untouched")),
            "queue_fingerprint": preview.get("queue_fingerprint"),
            "execution": {
                "can_execute": bool(execution.get("can_execute")),
                "method": execution.get("method"),
                "path": execution.get("path"),
                "guard": execution.get("guard"),
                "requires_confirmation": bool(execution.get("requires_confirmation")),
                "payload_summary": execution.get("payload_summary") if isinstance(execution.get("payload_summary"), dict) else {},
            },
        },
        "decision_workflow": _review_decision_workflow(next_review),
        "operator_checklist": _repair_todo_checklist(queue, preview),
        "recommended_commands": queue.get("recommended_commands") if isinstance(queue.get("recommended_commands"), list) else [],
        "next_commands": [
            "face_model.bat validate-confusion-reviews",
            "face_model.bat review-todo",
            "face_model.bat review-todo --export",
            "face_model.bat review-todo-exports",
            "face_model.bat review-progress",
            "face_model.bat review-progress --export",
            "face_model.bat review-progress-exports",
            "face_model.bat next-review-kit",
            "face_model.bat next-review-kit --prefill same-canonical",
            "face_model.bat next-review-pack",
            "face_model.bat confusion-report-exports",
            "face_model.bat confusion-decisions-template --pack exports\\confusion_review_YYYYMMDD-HHMMSS.json --prefill same-canonical",
            "face_model.bat apply-confusion-decisions --input exports\\confusion_decisions_YYYYMMDD-HHMMSS.json --dry-run",
            "face_model.bat apply-confusion-decisions --input exports\\confusion_decisions_YYYYMMDD-HHMMSS.json --confirm-reviewed",
            "face_model.bat repair-queue-preview",
            "face_model.bat repair-queue --export",
        ],
        "ok": True,
    }


def _review_decision_workflow(next_review: dict[str, Any]) -> dict[str, Any]:
    review_type = str(next_review.get("type") or "none")
    target_label = (
        next_review.get("canonical")
        or next_review.get("target_name")
        or next_review.get("pair_label")
        or next_review.get("label")
        or ""
    )
    commands = [
        "face_model.bat validate-confusion-reviews",
        "face_model.bat next-review-kit",
        "face_model.bat next-review-kit --prefill same-canonical",
        "face_model.bat next-review-pack",
        "face_model.bat confusion-report-exports",
        "face_model.bat confusion-decisions-template --pack exports\\confusion_review_YYYYMMDD-HHMMSS.json --prefill same-canonical",
        "face_model.bat apply-confusion-decisions --input exports\\confusion_decisions_YYYYMMDD-HHMMSS.json --dry-run",
        "face_model.bat apply-confusion-decisions --input exports\\confusion_decisions_YYYYMMDD-HHMMSS.json --confirm-reviewed",
    ]
    return {
        "format": "FaceAlbumManager.review_decision_workflow",
        "version": 1,
        "read_only_until_apply": True,
        "target_type": review_type,
        "target_label": target_label,
        "target_cluster_id": next_review.get("target_cluster_id"),
        "review_url": next_review.get("review_url"),
        "target_url": next_review.get("target_url"),
        "commands": commands,
        "api_sequence": [
            "GET /api/face-model/confusions/reviews/consistency",
            "POST /api/face-model/confusions/export-next-review",
            "POST /api/face-model/confusions/decisions/template",
            "POST /api/face-model/confusions/decisions/apply dry_run=true",
            "POST /api/face-model/confusions/decisions/apply dry_run=false",
        ],
        "write_step": "apply-confusion-decisions without --dry-run",
        "will_write_database_only_on_apply": True,
        "will_create_backup_on_apply": True,
        "will_start_service": False,
        "original_media_untouched": True,
        "note": "Use the focused pack first, edit decisions locally, dry-run the JSON, then apply only after the preview is clean.",
    }


def _quality_repair_queue_from_plan(plan: dict[str, Any]) -> dict[str, Any]:
    review = plan.get("confusion_review") if isinstance(plan.get("confusion_review"), dict) else {}
    review_consistency = plan.get("confusion_review_consistency") if isinstance(plan.get("confusion_review_consistency"), dict) else {}
    label_hygiene = plan.get("label_hygiene") if isinstance(plan.get("label_hygiene"), dict) else {}
    next_actions = [item for item in plan.get("next_actions", []) if isinstance(item, dict)]
    top_confusions = [item for item in plan.get("top_confusions", []) if isinstance(item, dict)]
    alias_groups = [item for item in label_hygiene.get("alias_groups", []) if isinstance(item, dict)]
    model_version = (plan.get("summary") or {}).get("model_version") if isinstance(plan.get("summary"), dict) else None

    steps = _build_steps(
        plan=plan,
        review=review,
        review_consistency=review_consistency,
        alias_groups=alias_groups,
        next_actions=next_actions,
        top_confusions=top_confusions,
    )
    current_step = next((item for item in steps if item.get("state") == "current"), steps[0] if steps else None)
    alias_queue_items = [_alias_group_queue_item(group) for group in alias_groups[:8]]
    confusion_queue_items = [_confusion_queue_item(item) for item in top_confusions[:8]]
    primary_action = _primary_repair_action(
        current_step=current_step,
        alias_groups=alias_queue_items,
        next_confusions=confusion_queue_items,
    )
    if primary_action:
        primary_action["model_version"] = model_version
        primary_action = _with_primary_action_fingerprint(primary_action, alias_queue_items)
    return {
        "format": "FaceAlbumManager.quality_repair_queue",
        "version": 1,
        "state": plan.get("state"),
        "label": plan.get("label"),
        "step_count": len(steps),
        "current_step": current_step.get("code") if isinstance(current_step, dict) else None,
        "current_step_detail": _current_step_detail(current_step),
        "safe_for_blind_auto_classification": bool(plan.get("safe_for_blind_auto_classification")),
        "model_version": model_version,
        "summary": {
            "step_count": len(steps),
            "current_step": current_step.get("code") if isinstance(current_step, dict) else None,
            "remaining_confusions": int(review.get("remaining") or 0),
            "high_remaining": int(review.get("high_remaining") or 0),
            "confusion_review_consistency_ok": bool(review_consistency.get("ok", True)),
            "confusion_review_consistency_conflict_count": int(review_consistency.get("consistency_conflict_count") or 0),
            "alias_group_count": len(alias_groups),
            "pending_alias_pair_count": sum(int(group.get("pending_pair_count") or 0) for group in alias_groups),
            "evaluation_gate": (plan.get("summary") or {}).get("evaluation_gate") if isinstance(plan.get("summary"), dict) else None,
            "calibration_gate": (plan.get("summary") or {}).get("calibration_gate") if isinstance(plan.get("summary"), dict) else None,
            "primary_action_code": primary_action.get("action_code") if primary_action else None,
            "primary_action_label": primary_action.get("action_label") if primary_action else None,
        },
        "steps": steps,
        "primary_action": primary_action,
        "confusion_review_consistency": review_consistency,
        "alias_groups": alias_queue_items,
        "next_confusions": confusion_queue_items,
        "recommended_commands": plan.get("recommended_commands") if isinstance(plan.get("recommended_commands"), list) else [],
        "source": {
            "quality_plan_format": plan.get("format"),
            "quality_plan_version": plan.get("version"),
        },
    }


def _repair_todo_next_review(queue: dict[str, Any], primary_action: dict[str, Any]) -> dict[str, Any]:
    action_code = str(primary_action.get("action_code") or "")
    alias_group = _primary_action_alias_group(queue, primary_action)
    if action_code in {"mark_same_person", "merge_group", "preview_merge"} and alias_group:
        members = [item for item in alias_group.get("members", []) if isinstance(item, dict)]
        pending_pairs = _pair_items(alias_group.get("pending_pairs"))
        pairs = _pair_items(alias_group.get("pairs"))
        merge_plan = alias_group.get("merge_plan") if isinstance(alias_group.get("merge_plan"), dict) else {}
        review_evidence = alias_group.get("review_evidence") if isinstance(alias_group.get("review_evidence"), dict) else {}
        next_pair = pending_pairs[0] if pending_pairs else pairs[0] if pairs else {}
        return {
            "type": "alias_group",
            "action_code": action_code,
            "canonical": alias_group.get("canonical"),
            "target_cluster_id": alias_group.get("target_cluster_id"),
            "target_name": alias_group.get("target_name"),
            "review_url": alias_group.get("review_url"),
            "target_url": alias_group.get("target_url"),
            "member_count": alias_group.get("member_count"),
            "pending_pair_count": alias_group.get("pending_pair_count"),
            "same_person_pair_count": alias_group.get("same_person_pair_count"),
            "distinct_pair_count": alias_group.get("distinct_pair_count"),
            "all_pairs_marked_same_person": bool(alias_group.get("all_pairs_marked_same_person")),
            "members": [
                {
                    "cluster_id": item.get("cluster_id"),
                    "name": item.get("name"),
                    "face_count": item.get("face_count"),
                    "image_count": item.get("image_count"),
                    "video_count": item.get("video_count"),
                    "cover_url": item.get("cover_url"),
                    "url": item.get("url"),
                }
                for item in members[:12]
            ],
            "next_pair": _repair_todo_pair_payload(next_pair),
            "merge_plan": {
                "ready_to_merge": bool(merge_plan.get("ready_to_merge")),
                "source_cluster_ids": merge_plan.get("source_cluster_ids") if isinstance(merge_plan.get("source_cluster_ids"), list) else [],
                "moved_face_count_estimate": merge_plan.get("moved_face_count_estimate"),
                "next_action_code": merge_plan.get("next_action_code"),
                "next_action_label": merge_plan.get("next_action_label"),
                "will_create_backup": bool(merge_plan.get("will_create_backup")),
                "original_media_untouched": bool(merge_plan.get("original_media_untouched")),
            },
            "evidence": {
                "level": review_evidence.get("level"),
                "label": review_evidence.get("label"),
                "score": review_evidence.get("score"),
                "human_confirmation_required": bool(review_evidence.get("human_confirmation_required", True)),
                "automatic_merge_allowed": bool(review_evidence.get("automatic_merge_allowed")),
                "reasons": review_evidence.get("reasons") if isinstance(review_evidence.get("reasons"), list) else [],
            },
        }
    next_confusions = [item for item in queue.get("next_confusions", []) if isinstance(item, dict)]
    item = next_confusions[0] if next_confusions else {}
    return {
        "type": "confusion_pair" if item else "none",
        "action_code": action_code or primary_action.get("action_code"),
        "pair_label": item.get("pair_label"),
        "left_cluster_id": item.get("left_cluster_id"),
        "right_cluster_id": item.get("right_cluster_id"),
        "pair": _repair_todo_pair_payload(item),
        "risk": item.get("risk"),
        "source": item.get("source"),
        "suggestion_code": item.get("suggestion_code"),
        "suggestion_label": item.get("suggestion_label"),
        "review_url": item.get("review_url"),
    }


def _repair_todo_pair_payload(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict) or not item:
        return {}
    return {
        "left_cluster_id": item.get("left_cluster_id"),
        "left_name": item.get("left_name"),
        "right_cluster_id": item.get("right_cluster_id"),
        "right_name": item.get("right_name"),
        "similarity": item.get("similarity"),
        "reason": item.get("reason") or item.get("alias_basis") or item.get("suggestion_code"),
        "pair_label": item.get("pair_label"),
        "review_url": item.get("review_url"),
        "left_url": item.get("left_url"),
        "right_url": item.get("right_url"),
    }


def _face_confusion_review_record_summary(db: Any, model_version: str) -> dict[str, Any]:
    version = (model_version or "").strip()
    empty_counts = {"same_person": 0, "distinct": 0}
    try:
        with db.connect() as conn:
            total_rows = conn.execute(
                """
                SELECT decision, COUNT(*) AS rows
                FROM face_confusion_review
                GROUP BY decision
                ORDER BY rows DESC, decision ASC
                """
            ).fetchall()
            current_rows = conn.execute(
                """
                SELECT decision, COUNT(*) AS rows
                FROM face_confusion_review
                WHERE model_version = ? OR model_version = ''
                GROUP BY decision
                ORDER BY rows DESC, decision ASC
                """,
                (version,),
            ).fetchall()
            version_rows = conn.execute(
                """
                SELECT
                    CASE WHEN model_version = '' THEN 'global' ELSE model_version END AS model_version,
                    decision,
                    COUNT(*) AS rows
                FROM face_confusion_review
                GROUP BY model_version, decision
                ORDER BY rows DESC, model_version ASC, decision ASC
                LIMIT 20
                """
            ).fetchall()
            recent_rows = conn.execute(
                """
                SELECT
                    r.id,
                    r.cluster_a_id,
                    r.cluster_b_id,
                    ca.name AS cluster_a_name,
                    cb.name AS cluster_b_name,
                    r.model_version,
                    r.decision,
                    r.similarity,
                    r.reason,
                    r.note,
                    r.created_at,
                    r.updated_at
                FROM face_confusion_review r
                LEFT JOIN cluster ca ON ca.id = r.cluster_a_id
                LEFT JOIN cluster cb ON cb.id = r.cluster_b_id
                ORDER BY r.updated_at DESC, r.id DESC
                LIMIT 10
                """
            ).fetchall()
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "model_version": version,
            "total": 0,
            "by_decision": empty_counts,
            "current_model_total": 0,
            "current_model_by_decision": empty_counts,
            "by_model_version": [],
            "recent": [],
        }
    by_decision = _decision_counts(total_rows)
    current_by_decision = _decision_counts(current_rows)
    return {
        "ok": True,
        "model_version": version,
        "total": sum(by_decision.values()),
        "by_decision": by_decision,
        "current_model_total": sum(current_by_decision.values()),
        "current_model_by_decision": current_by_decision,
        "by_model_version": [dict(row) for row in version_rows],
        "recent": [dict(row) for row in recent_rows],
    }


def _decision_counts(rows: list[Any]) -> dict[str, int]:
    counts = {"same_person": 0, "distinct": 0}
    for row in rows:
        item = dict(row)
        decision = str(item.get("decision") or "").strip().lower()
        if decision:
            counts[decision] = int(item.get("rows") or 0)
    return counts


def _repair_todo_checklist(queue: dict[str, Any], preview: dict[str, Any]) -> list[dict[str, Any]]:
    safe = bool(queue.get("safe_for_blind_auto_classification"))
    consistency = queue.get("confusion_review_consistency") if isinstance(queue.get("confusion_review_consistency"), dict) else {}
    if safe:
        return [
            {
                "code": "quality_gate_ready",
                "status": "done",
                "text": "Current evidence says the private model is ready for blind automatic classification.",
            }
        ]
    action = preview.get("primary_action") if isinstance(preview.get("primary_action"), dict) else {}
    execution = preview.get("execution") if isinstance(preview.get("execution"), dict) else {}
    items = [
        {
            "code": "confusion_review_consistency",
            "status": "required" if int(consistency.get("consistency_conflict_count") or 0) else "done",
            "text": "Local face_confusion_review decisions must not contain same_person/distinct contradictions.",
        },
        {
            "code": "review_before_auto_classification",
            "status": "required",
            "text": "Do not enable blind automatic classification until the quality gate is no longer unsafe.",
        },
        {
            "code": "preview_is_read_only",
            "status": "done",
            "text": "This todo command only reads local SQLite/model/export evidence and does not write the database.",
        },
        {
            "code": "human_confirmation",
            "status": "required" if execution.get("requires_confirmation") else "watch",
            "text": "The executable repair action must be confirmed by a human in the UI or API caller.",
        },
        {
            "code": "database_backup",
            "status": "ready" if preview.get("will_create_backup") else "not_needed_for_preview",
            "text": "If the primary repair action is executed, the service is expected to create a SQLite backup first.",
        },
        {
            "code": "original_media_safety",
            "status": "done" if preview.get("original_media_untouched") else "unknown",
            "text": "Original photos and videos are not moved, deleted, renamed, or uploaded.",
        },
    ]
    if action.get("queue_fingerprint"):
        items.append(
            {
                "code": "stale_queue_guard",
                "status": "ready",
                "text": "The primary action carries a queue fingerprint so stale UI/API requests can be rejected before writes.",
            }
        )
    return items


def _primary_action_preview_from_queue(queue: dict[str, Any]) -> dict[str, Any]:
    primary_action = dict(queue.get("primary_action") if isinstance(queue.get("primary_action"), dict) else {})
    primary_action.setdefault("model_version", queue.get("model_version"))
    current_step = queue.get("current_step_detail") if isinstance(queue.get("current_step_detail"), dict) else {}
    safety = primary_action.get("safety_summary") if isinstance(primary_action.get("safety_summary"), dict) else {}
    action_code = str(primary_action.get("action_code") or "")
    alias_group = _primary_action_alias_group(queue, primary_action)
    execution = _primary_action_execution(primary_action, alias_group)
    fingerprint = _primary_action_fingerprint(primary_action, execution)
    primary_action["queue_fingerprint"] = fingerprint
    if isinstance(execution.get("request_body"), dict) and execution["request_body"]:
        execution["request_body"]["expected_queue_fingerprint"] = fingerprint
    preview = {
        "format": "FaceAlbumManager.quality_repair_queue_primary_action_preview",
        "version": 1,
        "dry_run": True,
        "state": queue.get("state"),
        "label": queue.get("label"),
        "model_version": queue.get("model_version"),
        "current_step": queue.get("current_step"),
        "current_step_detail": current_step,
        "primary_action": primary_action,
        "safety_summary": safety,
        "will_write_database": bool(primary_action.get("will_write_database")),
        "will_create_backup": bool(primary_action.get("will_create_backup")),
        "backup_created": False,
        "backup_created_when": "on execution" if primary_action.get("will_create_backup") else "",
        "original_media_untouched": bool(primary_action.get("original_media_untouched")),
        "execution": execution,
        "queue_fingerprint": fingerprint,
    }
    preview["preview_lines"] = _primary_action_preview_lines(preview)
    preview["ok"] = bool(execution.get("can_execute") or action_code in {"review_confusion_pair", "review_confusions"})
    return preview


def _with_primary_action_fingerprint(primary_action: dict[str, Any], alias_groups: list[dict[str, Any]]) -> dict[str, Any]:
    item = dict(primary_action)
    queue = {"primary_action": item, "alias_groups": alias_groups}
    alias_group = _primary_action_alias_group(queue, item)
    execution = _primary_action_execution(item, alias_group)
    item["queue_fingerprint"] = _primary_action_fingerprint(item, execution)
    item["execution_can_execute"] = bool(execution.get("can_execute"))
    return item


def _primary_action_alias_group(queue: dict[str, Any], primary_action: dict[str, Any]) -> dict[str, Any]:
    groups = queue.get("alias_groups") if isinstance(queue.get("alias_groups"), list) else []
    canonical = str(primary_action.get("canonical") or "")
    target_id = _safe_int(primary_action.get("target_cluster_id"))
    for group in groups:
        if not isinstance(group, dict):
            continue
        if canonical and str(group.get("canonical") or "") == canonical:
            return group
        if target_id and _safe_int(group.get("target_cluster_id")) == target_id:
            return group
    return groups[0] if groups and isinstance(groups[0], dict) else {}


def _primary_action_execution(primary_action: dict[str, Any], alias_group: dict[str, Any]) -> dict[str, Any]:
    action_code = str(primary_action.get("action_code") or "")
    model_version = str(primary_action.get("model_version") or "")
    if action_code == "validate_confusion_reviews":
        return {
            "can_execute": True,
            "method": "GET",
            "path": "/api/face-model/confusions/reviews/consistency",
            "guard": "read_only_consistency_check",
            "requires_confirmation": False,
            "request_body": {},
            "payload_summary": {
                "model_version": model_version,
                "recommended_command": "face_model.bat validate-confusion-reviews",
            },
        }
    if action_code == "mark_same_person":
        pairs = [_pair_request_payload(pair) for pair in _pair_items(alias_group.get("pending_pairs"))]
        can_execute = bool(pairs)
        return {
            "can_execute": can_execute,
            "method": "POST",
            "path": "/api/face-model/confusions/review-alias-group",
            "guard": "pending_alias_pairs_present",
            "requires_confirmation": True,
            "request_body": {
                "decision": "same_person",
                "model_version": model_version,
                "canonical": alias_group.get("canonical") or primary_action.get("canonical") or "",
                "note": f"Alias group marked from repair queue: {alias_group.get('canonical') or primary_action.get('canonical') or ''}".strip(),
                "pairs": pairs,
            }
            if can_execute
            else {},
            "payload_summary": {
                "model_version": model_version,
                "canonical": alias_group.get("canonical") or primary_action.get("canonical") or "",
                "pair_count": len(pairs),
                "target_cluster_id": alias_group.get("target_cluster_id") or primary_action.get("target_cluster_id"),
                "target_name": alias_group.get("target_name") or primary_action.get("target_name"),
            },
        }
    if action_code in {"merge_group", "preview_merge"}:
        merge_plan = alias_group.get("merge_plan") if isinstance(alias_group.get("merge_plan"), dict) else {}
        pairs = [_pair_request_payload(pair) for pair in _pair_items(alias_group.get("pairs"))]
        source_ids = [_safe_int(item) for item in merge_plan.get("source_cluster_ids", []) if _safe_int(item) > 0]
        target_id = _safe_int(merge_plan.get("target_cluster_id") or alias_group.get("target_cluster_id"))
        can_execute = bool(target_id and source_ids and pairs)
        path = "/api/face-model/confusions/merge-alias-group"
        if action_code == "preview_merge":
            path += "/preview"
        return {
            "can_execute": can_execute,
            "method": "POST",
            "path": path,
            "guard": "all_pairs_reviewed_same_person" if action_code == "merge_group" else "merge_payload_present",
            "requires_confirmation": action_code == "merge_group",
            "request_body": {
                "model_version": model_version,
                "canonical": alias_group.get("canonical") or primary_action.get("canonical") or "",
                "target_cluster_id": target_id,
                "source_cluster_ids": source_ids,
                "pairs": pairs,
            }
            if can_execute
            else {},
            "payload_summary": {
                "model_version": model_version,
                "canonical": alias_group.get("canonical") or primary_action.get("canonical") or "",
                "pair_count": len(pairs),
                "source_count": len(source_ids),
                "target_cluster_id": target_id,
                "moved_face_count_estimate": merge_plan.get("moved_face_count_estimate"),
            },
        }
    if action_code == "review_confusion_pair":
        return {
            "can_execute": bool(primary_action.get("review_url")),
            "method": "OPEN",
            "path": primary_action.get("review_url") or "",
            "guard": "manual_review_required",
            "requires_confirmation": False,
            "request_body": {},
            "payload_summary": {
                "pair_label": primary_action.get("pair_label"),
                "left_cluster_id": primary_action.get("left_cluster_id"),
                "right_cluster_id": primary_action.get("right_cluster_id"),
            },
        }
    return {
        "can_execute": False,
        "method": "",
        "path": "",
        "guard": "manual_step_required",
        "requires_confirmation": False,
        "request_body": {},
        "payload_summary": {},
    }


def _pair_items(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _pair_request_payload(pair: dict[str, Any]) -> dict[str, Any]:
    return {
        "left_cluster_id": _safe_int(pair.get("left_cluster_id")),
        "right_cluster_id": _safe_int(pair.get("right_cluster_id")),
        "similarity": _float_or_none(pair.get("similarity")),
        "reason": str(pair.get("alias_basis") or pair.get("suggestion_code") or "repair_queue_preview"),
    }


def _primary_action_fingerprint(primary_action: dict[str, Any], execution: dict[str, Any]) -> str:
    payload = {
        "action_code": primary_action.get("action_code"),
        "model_version": primary_action.get("model_version"),
        "target_cluster_id": primary_action.get("target_cluster_id"),
        "canonical": primary_action.get("canonical"),
        "execution": execution.get("payload_summary"),
        "path": execution.get("path"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _primary_action_preview_lines(preview: dict[str, Any]) -> list[str]:
    action = preview.get("primary_action") if isinstance(preview.get("primary_action"), dict) else {}
    safety = preview.get("safety_summary") if isinstance(preview.get("safety_summary"), dict) else {}
    execution = preview.get("execution") if isinstance(preview.get("execution"), dict) else {}
    lines = [
        f"动作：{action.get('action_label') or action.get('action_code') or '-'}",
        f"写库：{'是' if preview.get('will_write_database') else '否'}",
        f"备份：{'执行时创建 SQLite 备份' if preview.get('will_create_backup') else '不需要'}",
        "原始媒体：不移动、不删除、不改名" if preview.get("original_media_untouched") else "原始媒体策略未知",
    ]
    summary = execution.get("payload_summary") if isinstance(execution.get("payload_summary"), dict) else {}
    if summary.get("pair_count") is not None:
        lines.append(f"pair 数：{summary.get('pair_count')}")
    if execution.get("path"):
        lines.append(f"执行入口：{execution.get('method') or '-'} {execution.get('path')}")
    if safety.get("next_required"):
        lines.append(f"后续：{safety.get('next_required')}")
    return lines


def _current_step_detail(current_step: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(current_step, dict):
        return None
    return {
        "step": current_step.get("step"),
        "code": current_step.get("code"),
        "state": current_step.get("state"),
        "title": current_step.get("title"),
        "detail": current_step.get("detail"),
        "action_code": current_step.get("action_code"),
        "action_label": current_step.get("action_label"),
        "priority": current_step.get("priority"),
        "evidence": current_step.get("evidence") if isinstance(current_step.get("evidence"), dict) else {},
    }


def export_quality_repair_queue_snapshot(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path = EXPORT_DIR,
    confusion_limit: int = 12,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc)
    stamp = generated_at.strftime("%Y%m%d-%H%M%S")
    plan = build_quality_gate_plan(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(50, int(confusion_limit))),
        include_readiness=False,
    )
    queue = _quality_repair_queue_from_plan(plan)
    payload = {
        "format": "FaceAlbumManager.quality_repair_queue_export",
        "version": 1,
        "generated_at": generated_at.isoformat(),
        "index_dir": str(index_dir),
        "export_dir": str(export_dir),
        "repair_queue": queue,
        "evidence_files": build_quality_plan_evidence_files(plan, index_dir=index_dir, export_dir=export_dir),
    }
    json_path = output_dir / f"repair_queue_{stamp}.json"
    markdown_path = output_dir / f"repair_queue_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_quality_repair_queue_markdown(payload), encoding="utf-8")
    summary = queue.get("summary") if isinstance(queue.get("summary"), dict) else {}
    return {
        "ok": True,
        "format": payload["format"],
        "generated_at": payload["generated_at"],
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "state": queue.get("state"),
        "label": queue.get("label"),
        "safe_for_blind_auto_classification": queue.get("safe_for_blind_auto_classification"),
        "model_version": queue.get("model_version"),
        "current_step": summary.get("current_step"),
        "remaining_confusions": summary.get("remaining_confusions"),
        "high_confusions": summary.get("high_remaining"),
        "alias_group_count": summary.get("alias_group_count"),
        "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
        "evidence_file_count": len(payload["evidence_files"]),
    }


def export_quality_repair_todo_snapshot(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path = EXPORT_DIR,
    confusion_limit: int = 12,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc)
    stamp = generated_at.strftime("%Y%m%d-%H%M%S")
    plan = build_quality_gate_plan(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(50, int(confusion_limit))),
        include_readiness=False,
    )
    queue = _quality_repair_queue_from_plan(plan)
    todo = _quality_repair_todo_from_queue(queue, generated_at=generated_at)
    payload = {
        "format": "FaceAlbumManager.quality_repair_todo_export",
        "version": 1,
        "generated_at": generated_at.isoformat(),
        "index_dir": str(index_dir),
        "export_dir": str(export_dir),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "review_todo": todo,
        "evidence_files": build_quality_plan_evidence_files(plan, index_dir=index_dir, export_dir=export_dir),
    }
    json_path = output_dir / f"review_todo_{stamp}.json"
    markdown_path = output_dir / f"review_todo_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_quality_repair_todo_markdown(payload), encoding="utf-8")
    summary = todo.get("summary") if isinstance(todo.get("summary"), dict) else {}
    next_review = todo.get("next_review") if isinstance(todo.get("next_review"), dict) else {}
    preview = todo.get("primary_action_preview") if isinstance(todo.get("primary_action_preview"), dict) else {}
    return {
        "ok": True,
        "format": payload["format"],
        "generated_at": payload["generated_at"],
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "state": todo.get("state"),
        "label": todo.get("label"),
        "safe_for_blind_auto_classification": todo.get("safe_for_blind_auto_classification"),
        "model_version": todo.get("model_version"),
        "current_step": summary.get("current_step"),
        "next_review_type": next_review.get("type"),
        "review_url": next_review.get("review_url"),
        "target_url": next_review.get("target_url"),
        "queue_fingerprint": preview.get("queue_fingerprint"),
        "evidence_file_count": len(payload["evidence_files"]),
    }


def export_quality_review_progress_snapshot(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path = EXPORT_DIR,
    confusion_limit: int = 12,
    snapshot_limit: int = 5,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc)
    stamp = generated_at.strftime("%Y%m%d-%H%M%S")
    plan = build_quality_gate_plan(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(50, int(confusion_limit))),
        include_readiness=False,
    )
    progress = build_quality_review_progress(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(50, int(confusion_limit))),
        snapshot_limit=max(1, min(50, int(snapshot_limit))),
    )
    payload = {
        "format": "FaceAlbumManager.quality_review_progress_export",
        "version": 1,
        "generated_at": generated_at.isoformat(),
        "index_dir": str(index_dir),
        "export_dir": str(export_dir),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "review_progress": progress,
        "evidence_files": build_quality_plan_evidence_files(plan, index_dir=index_dir, export_dir=export_dir),
    }
    json_path = output_dir / f"review_progress_{stamp}.json"
    markdown_path = output_dir / f"review_progress_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_quality_review_progress_markdown(payload), encoding="utf-8")
    summary = progress.get("summary") if isinstance(progress.get("summary"), dict) else {}
    records = progress.get("review_records") if isinstance(progress.get("review_records"), dict) else {}
    next_review = progress.get("next_review") if isinstance(progress.get("next_review"), dict) else {}
    preview = progress.get("primary_action_preview") if isinstance(progress.get("primary_action_preview"), dict) else {}
    todo_snapshots = progress.get("review_todo_snapshots") if isinstance(progress.get("review_todo_snapshots"), dict) else {}
    progress_snapshots = progress.get("review_progress_snapshots") if isinstance(progress.get("review_progress_snapshots"), dict) else {}
    return {
        "ok": True,
        "format": payload["format"],
        "generated_at": payload["generated_at"],
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "state": progress.get("state"),
        "label": progress.get("label"),
        "safe_for_blind_auto_classification": progress.get("safe_for_blind_auto_classification"),
        "model_version": progress.get("model_version"),
        "current_step": summary.get("current_step"),
        "remaining_confusions": summary.get("remaining_confusions"),
        "high_confusions": summary.get("high_remaining"),
        "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
        "current_model_review_total": records.get("current_model_total"),
        "next_review_type": next_review.get("type"),
        "next_review_label": next_review.get("label"),
        "queue_fingerprint": preview.get("queue_fingerprint"),
        "review_todo_snapshot_count": todo_snapshots.get("count"),
        "review_progress_snapshot_count": progress_snapshots.get("count"),
        "evidence_file_count": len(payload["evidence_files"]),
    }


def render_quality_repair_todo_markdown(payload: dict[str, Any]) -> str:
    todo = payload.get("review_todo") if isinstance(payload.get("review_todo"), dict) else {}
    summary = todo.get("summary") if isinstance(todo.get("summary"), dict) else {}
    next_review = todo.get("next_review") if isinstance(todo.get("next_review"), dict) else {}
    preview = todo.get("primary_action_preview") if isinstance(todo.get("primary_action_preview"), dict) else {}
    execution = preview.get("execution") if isinstance(preview.get("execution"), dict) else {}
    workflow = todo.get("decision_workflow") if isinstance(todo.get("decision_workflow"), dict) else {}
    lines = [
        "# FaceAlbumManager Review Todo",
        "",
        f"- Generated: {_md_value(payload.get('generated_at') or todo.get('generated_at'))}",
        f"- Model version: {_md_value(todo.get('model_version'))}",
        f"- State: {_md_value(todo.get('state'))}",
        f"- Safe for blind automatic classification: {_md_bool(todo.get('safe_for_blind_auto_classification'))}",
        f"- Read only export: {_md_bool(payload.get('read_only'))}",
        f"- Writes SQLite now: {_md_bool(payload.get('will_write_database'))}",
        f"- Starts service: {_md_bool(payload.get('will_start_service'))}",
        f"- Original media untouched: {_md_bool(payload.get('original_media_untouched'))}",
        "",
        "## Summary",
        "",
        f"- Current step: {_md_value(summary.get('current_step'))}",
        f"- Remaining confusions: {_md_value(summary.get('remaining_confusions'))}",
        f"- High remaining: {_md_value(summary.get('high_remaining'))}",
        f"- Alias groups: {_md_value(summary.get('alias_group_count'))}",
        f"- Pending alias pairs: {_md_value(summary.get('pending_alias_pair_count'))}",
        f"- Evaluation gate: {_md_value(summary.get('evaluation_gate'))}",
        f"- Calibration gate: {_md_value(summary.get('calibration_gate'))}",
        f"- Primary action: {_md_value(summary.get('primary_action_label') or summary.get('primary_action_code'))}",
        "",
        "## Next Review",
        "",
        f"- Type: {_md_value(next_review.get('type'))}",
        f"- Canonical/target: {_md_value(next_review.get('canonical') or next_review.get('target_name'))}",
        f"- Target cluster: {_md_value(next_review.get('target_cluster_id'))}",
        f"- Review URL: {_md_value(next_review.get('review_url'))}",
        f"- Target URL: {_md_value(next_review.get('target_url'))}",
        f"- Pending pairs: {_md_value(next_review.get('pending_pair_count'))}",
        f"- Members: {_md_value(next_review.get('member_count'))}",
    ]
    members = [item for item in next_review.get("members", []) if isinstance(item, dict)] if isinstance(next_review.get("members"), list) else []
    if members:
        lines.extend(["", "### Members", ""])
        for item in members:
            lines.append(
                "- "
                + " / ".join(
                    [
                        f"name={_md_value(item.get('name'))}",
                        f"cluster={_md_value(item.get('cluster_id'))}",
                        f"faces={_md_value(item.get('face_count'))}",
                        f"images={_md_value(item.get('image_count'))}",
                        f"videos={_md_value(item.get('video_count'))}",
                        f"url={_md_value(item.get('url'))}",
                        f"cover={_md_value(item.get('cover_url'))}",
                    ]
                )
            )
    next_pair = next_review.get("next_pair") or next_review.get("pair")
    if isinstance(next_pair, dict) and next_pair:
        lines.extend(
            [
                "",
                "### Next Pair",
                "",
                f"- Left: {_md_value(next_pair.get('left_name'))} ({_md_value(next_pair.get('left_cluster_id'))})",
                f"- Right: {_md_value(next_pair.get('right_name'))} ({_md_value(next_pair.get('right_cluster_id'))})",
                f"- Similarity: {_md_value(next_pair.get('similarity'))}",
                f"- Reason: {_md_value(next_pair.get('reason'))}",
                f"- Review URL: {_md_value(next_pair.get('review_url'))}",
                f"- Left URL: {_md_value(next_pair.get('left_url'))}",
                f"- Right URL: {_md_value(next_pair.get('right_url'))}",
            ]
        )
    workflow_commands = workflow.get("commands") if isinstance(workflow.get("commands"), list) else []
    if workflow_commands:
        lines.extend(
            [
                "",
                "## Offline Decision Workflow",
                "",
                f"- Target: {_md_value(workflow.get('target_label'))}",
                f"- Read only until apply: {_md_bool(workflow.get('read_only_until_apply'))}",
                f"- Writes SQLite only on apply: {_md_bool(workflow.get('will_write_database_only_on_apply'))}",
                f"- Creates backup on apply: {_md_bool(workflow.get('will_create_backup_on_apply'))}",
                f"- Original media untouched: {_md_bool(workflow.get('original_media_untouched'))}",
                f"- Note: {_md_value(workflow.get('note'))}",
            ]
        )
        for command in workflow_commands:
            lines.append(f"- `{command}`")
    lines.extend(
        [
            "",
            "## Primary Action Preview",
            "",
            f"- Action: {_md_value(preview.get('action_label') or preview.get('action_code'))}",
            f"- Would write SQLite if executed: {_md_bool(preview.get('will_write_database_if_executed'))}",
            f"- Would create backup if executed: {_md_bool(preview.get('will_create_backup_if_executed'))}",
            f"- Backup created by this preview/export: {_md_bool(preview.get('backup_created_by_preview'))}",
            f"- Original media untouched if executed: {_md_bool(preview.get('original_media_untouched_if_executed'))}",
            f"- Queue fingerprint: {_md_value(preview.get('queue_fingerprint'))}",
            f"- Execution: {_md_value(execution.get('method'))} {_md_value(execution.get('path'))}",
            f"- Guard: {_md_value(execution.get('guard'))}",
            f"- Requires confirmation: {_md_bool(execution.get('requires_confirmation'))}",
            "",
            "## Operator Checklist",
            "",
        ]
    )
    checklist = [item for item in todo.get("operator_checklist", []) if isinstance(item, dict)] if isinstance(todo.get("operator_checklist"), list) else []
    for item in checklist:
        lines.append(f"- [{_md_value(item.get('status'))}] {_md_value(item.get('code'))}: {_md_value(item.get('text'))}")
    lines.extend(["", "## Recommended Commands", ""])
    for command in todo.get("recommended_commands", []) if isinstance(todo.get("recommended_commands"), list) else []:
        lines.append(f"- `{command}`")
    lines.extend(["", "## Evidence Files", ""])
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    for item in evidence_files:
        if isinstance(item, dict):
            lines.append(f"- {_md_value(item.get('kind'))}: {_md_value(item.get('path'))} sha256={_md_value(item.get('sha256'))}")
    lines.append("")
    return "\n".join(lines)


def _md_value(value: Any) -> str:
    if value is None or value == "":
        return "-"
    return str(value)


def _md_bool(value: Any) -> str:
    return "yes" if bool(value) else "no"


def render_quality_review_progress_markdown(payload: dict[str, Any]) -> str:
    progress = payload.get("review_progress") if isinstance(payload.get("review_progress"), dict) else {}
    summary = progress.get("summary") if isinstance(progress.get("summary"), dict) else {}
    records = progress.get("review_records") if isinstance(progress.get("review_records"), dict) else {}
    next_review = progress.get("next_review") if isinstance(progress.get("next_review"), dict) else {}
    preview = progress.get("primary_action_preview") if isinstance(progress.get("primary_action_preview"), dict) else {}
    workflow = progress.get("decision_workflow") if isinstance(progress.get("decision_workflow"), dict) else {}
    current_counts = records.get("current_model_by_decision") if isinstance(records.get("current_model_by_decision"), dict) else {}
    all_counts = records.get("by_decision") if isinstance(records.get("by_decision"), dict) else {}
    lines = [
        "# FaceAlbumManager Review Progress",
        "",
        f"- Generated: {_md_value(payload.get('generated_at') or progress.get('generated_at'))}",
        f"- Model version: {_md_value(progress.get('model_version'))}",
        f"- State: {_md_value(progress.get('state'))}",
        f"- Safe for blind automatic classification: {_md_bool(progress.get('safe_for_blind_auto_classification'))}",
        f"- Read only export: {_md_bool(payload.get('read_only'))}",
        f"- Writes SQLite now: {_md_bool(payload.get('will_write_database'))}",
        f"- Starts service: {_md_bool(payload.get('will_start_service'))}",
        f"- Original media untouched: {_md_bool(payload.get('original_media_untouched'))}",
        "",
        "## Gate Summary",
        "",
        f"- Current step: {_md_value(summary.get('current_step'))}",
        f"- Remaining confusions: {_md_value(summary.get('remaining_confusions'))}",
        f"- High remaining: {_md_value(summary.get('high_remaining'))}",
        f"- Pending alias pairs: {_md_value(summary.get('pending_alias_pair_count'))}",
        f"- Evaluation gate: {_md_value(summary.get('evaluation_gate'))}",
        f"- Calibration gate: {_md_value(summary.get('calibration_gate'))}",
        f"- Primary action: {_md_value(summary.get('primary_action_label') or summary.get('primary_action_code'))}",
        "",
        "## Review Records",
        "",
        f"- Current model total: {_md_value(records.get('current_model_total'))}",
        f"- Current model same_person: {_md_value(current_counts.get('same_person'))}",
        f"- Current model distinct: {_md_value(current_counts.get('distinct'))}",
        f"- All models total: {_md_value(records.get('total'))}",
        f"- All models same_person: {_md_value(all_counts.get('same_person'))}",
        f"- All models distinct: {_md_value(all_counts.get('distinct'))}",
        "",
        "## Next Review",
        "",
        f"- Type: {_md_value(next_review.get('type'))}",
        f"- Label: {_md_value(next_review.get('label'))}",
        f"- Target cluster: {_md_value(next_review.get('target_cluster_id'))}",
        f"- Review URL: {_md_value(next_review.get('review_url'))}",
        f"- Target URL: {_md_value(next_review.get('target_url'))}",
        f"- Pending pairs: {_md_value(next_review.get('pending_pair_count'))}",
        f"- Members: {_md_value(next_review.get('member_count'))}",
        "",
        "## Primary Action Preview",
        "",
        f"- Action: {_md_value(preview.get('action_label') or preview.get('action_code'))}",
        f"- Would write SQLite if executed: {_md_bool(preview.get('will_write_database_if_executed'))}",
        f"- Would create backup if executed: {_md_bool(preview.get('will_create_backup_if_executed'))}",
        f"- Queue fingerprint: {_md_value(preview.get('queue_fingerprint'))}",
    ]
    workflow_commands = workflow.get("commands") if isinstance(workflow.get("commands"), list) else []
    if workflow_commands:
        lines.extend(
            [
                "",
                "## Offline Decision Workflow",
                "",
                f"- Target: {_md_value(workflow.get('target_label'))}",
                f"- Read only until apply: {_md_bool(workflow.get('read_only_until_apply'))}",
                f"- Writes SQLite only on apply: {_md_bool(workflow.get('will_write_database_only_on_apply'))}",
                f"- Creates backup on apply: {_md_bool(workflow.get('will_create_backup_on_apply'))}",
                f"- Original media untouched: {_md_bool(workflow.get('original_media_untouched'))}",
            ]
        )
        for command in workflow_commands:
            lines.append(f"- `{command}`")
    recent = records.get("recent") if isinstance(records.get("recent"), list) else []
    if recent:
        lines.extend(["", "## Recent Review Records", ""])
        for item in recent[:10]:
            if not isinstance(item, dict):
                continue
            left = item.get("cluster_a_name") or item.get("cluster_a_id")
            right = item.get("cluster_b_name") or item.get("cluster_b_id")
            lines.append(f"- {left} <-> {right}: {item.get('decision')} ({item.get('updated_at') or item.get('created_at')})")
    snapshots = progress.get("review_todo_snapshots") if isinstance(progress.get("review_todo_snapshots"), dict) else {}
    snapshot_items = snapshots.get("exports") if isinstance(snapshots.get("exports"), list) else []
    if snapshot_items:
        lines.extend(["", "## Review Todo Snapshots", ""])
        for item in snapshot_items[:8]:
            if not isinstance(item, dict):
                continue
            delta = item.get("previous_delta") if isinstance(item.get("previous_delta"), dict) else {}
            lines.append(
                f"- {_md_value(item.get('generated_at'))}: "
                f"{_md_value(item.get('current_step'))} / "
                f"{_md_value(item.get('next_review_label'))} / "
                f"{_md_value(delta.get('summary'))}"
            )
    progress_snapshots = progress.get("review_progress_snapshots") if isinstance(progress.get("review_progress_snapshots"), dict) else {}
    progress_snapshot_items = progress_snapshots.get("exports") if isinstance(progress_snapshots.get("exports"), list) else []
    if progress_snapshot_items:
        lines.extend(["", "## Review Progress Snapshots", ""])
        for item in progress_snapshot_items[:8]:
            if not isinstance(item, dict):
                continue
            delta = item.get("previous_delta") if isinstance(item.get("previous_delta"), dict) else {}
            lines.append(
                f"- {_md_value(item.get('generated_at'))}: "
                f"{_md_value(item.get('current_model_review_total'))} reviewed / "
                f"{_md_value(item.get('next_review_label'))} / "
                f"{_md_value(delta.get('summary'))}"
            )
    lines.extend(["", "## Evidence Files", ""])
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    for item in evidence_files:
        if isinstance(item, dict):
            lines.append(f"- {_md_value(item.get('kind'))}: {_md_value(item.get('path'))} sha256={_md_value(item.get('sha256'))}")
    lines.append("")
    return "\n".join(lines)


def list_quality_repair_todo_exports(output_dir: Path = EXPORT_DIR, limit: int = 20) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for path in sorted(output_dir.glob("review_todo_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        summary = _repair_todo_export_summary(path)
        if summary:
            items.append(summary)
        if len(items) >= max(1, min(200, int(limit))):
            break
    _attach_repair_todo_export_deltas(items)
    return {
        "format": "FaceAlbumManager.quality_repair_todo_exports",
        "version": 1,
        "output_dir": str(output_dir),
        "count": len(items),
        "exports": items,
    }


def list_quality_review_progress_exports(output_dir: Path = EXPORT_DIR, limit: int = 20) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for path in sorted(output_dir.glob("review_progress_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        summary = _review_progress_export_summary(path)
        if summary:
            items.append(summary)
        if len(items) >= max(1, min(200, int(limit))):
            break
    _attach_review_progress_export_deltas(items)
    return {
        "format": "FaceAlbumManager.quality_review_progress_exports",
        "version": 1,
        "output_dir": str(output_dir),
        "count": len(items),
        "exports": items,
    }


def list_quality_repair_queue_exports(output_dir: Path = EXPORT_DIR, limit: int = 20) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for path in sorted(output_dir.glob("repair_queue_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        summary = _repair_queue_export_summary(path)
        if summary:
            items.append(summary)
        if len(items) >= max(1, min(200, int(limit))):
            break
    _attach_repair_queue_export_deltas(items)
    return {
        "format": "FaceAlbumManager.quality_repair_queue_exports",
        "version": 1,
        "output_dir": str(output_dir),
        "count": len(items),
        "exports": items,
    }


def _build_steps(
    *,
    plan: dict[str, Any],
    review: dict[str, Any],
    review_consistency: dict[str, Any],
    alias_groups: list[dict[str, Any]],
    next_actions: list[dict[str, Any]],
    top_confusions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    consistency_conflict_count = int(review_consistency.get("consistency_conflict_count") or 0)
    consistency_blocked = consistency_conflict_count > 0
    if consistency_blocked:
        conflicts = review_consistency.get("top_conflicts")
        if not isinstance(conflicts, list) or not conflicts:
            conflicts = review_consistency.get("consistency_conflicts") if isinstance(review_consistency.get("consistency_conflicts"), list) else []
        first_conflict = conflicts[0] if conflicts and isinstance(conflicts[0], dict) else {}
        steps.append(
            {
                "step": len(steps) + 1,
                "code": "resolve_confusion_review_consistency",
                "title": "Resolve conflicting review records",
                "state": "current",
                "priority": "high",
                "detail": (
                    f"Local face_confusion_review has {consistency_conflict_count} "
                    "same_person/distinct consistency conflict(s). Validate first, then clear or correct the conflicting row."
                ),
                "action_label": "Validate reviews",
                "action_code": "validate_confusion_reviews",
                "evidence": {
                    "current_model_version": review_consistency.get("current_model_version"),
                    "review_row_count": review_consistency.get("review_row_count"),
                    "consistency_conflict_count": consistency_conflict_count,
                    "first_conflict": first_conflict,
                    "recommended_command": "face_model.bat validate-confusion-reviews",
                },
            }
        )
    pending_alias_pairs = sum(int(group.get("pending_pair_count") or 0) for group in alias_groups)
    distinct_alias_groups = sum(1 for group in alias_groups if group.get("has_distinct_review") or int(group.get("distinct_pair_count") or 0) > 0)
    ready_alias_groups = sum(1 for group in alias_groups if _raw_alias_group_ready_to_merge(group))
    alias_work_remaining = bool(pending_alias_pairs or ready_alias_groups)
    if alias_groups:
        steps.append(
            {
                "step": len(steps) + 1,
                "code": "review_alias_groups",
                "title": "复核标签别名组",
                "state": "blocked" if consistency_blocked else ("current" if alias_work_remaining else "done"),
                "priority": "high" if alias_work_remaining else "low",
                "detail": _alias_group_step_detail(alias_groups, pending_alias_pairs, distinct_alias_groups, ready_alias_groups),
                "action_label": "复核混淆",
                "action_code": "review_confusions",
                "evidence": {
                    "alias_group_count": len(alias_groups),
                    "pending_pair_count": pending_alias_pairs,
                    "ready_to_merge_count": ready_alias_groups,
                    "distinct_group_count": distinct_alias_groups,
                    "first_group": alias_groups[0].get("canonical") if alias_groups else None,
                },
            }
        )

    remaining = int(review.get("remaining") or 0)
    reviewed_same_person = int(review.get("reviewed_same_person") or 0)
    reviewed_distinct = int(review.get("reviewed_distinct") or 0)
    if remaining or reviewed_same_person:
        steps.append(
            {
                "step": len(steps) + 1,
                "code": "review_confusions",
                "title": "复核易混淆人物",
                "state": "blocked" if consistency_blocked and remaining else ("current" if remaining and not alias_work_remaining else ("blocked" if remaining else "done")),
                "priority": "high" if remaining else "medium",
                "detail": _confusion_step_detail(review, top_confusions),
                "action_label": "打开复核",
                "action_code": "review_confusions",
                "evidence": {
                    "remaining": remaining,
                    "high_remaining": int(review.get("high_remaining") or 0),
                    "reviewed_same_person": reviewed_same_person,
                    "reviewed_distinct": reviewed_distinct,
                    "progress": review.get("progress"),
                },
            }
        )

    action_steps = [item for item in next_actions if item.get("code") not in {"review_confusions", "resolve_confusion_review_consistency"}]
    for action in action_steps:
        code = str(action.get("code") or "")
        steps.append(
            {
                "step": len(steps) + 1,
                "code": code,
                "title": action.get("label") or action.get("detail") or code,
                "state": _action_step_state(code, steps, plan),
                "priority": action.get("priority") or "medium",
                "detail": action.get("detail") or action.get("ui") or "",
                "action_label": _action_label(code),
                "action_code": code,
                "evidence": action.get("evidence") if isinstance(action.get("evidence"), dict) else {},
            }
        )

    if not steps and plan.get("safe_for_blind_auto_classification"):
        steps.append(
            {
                "step": 1,
                "code": "ready",
                "title": "质量门已通过",
                "state": "done",
                "priority": "low",
                "detail": "当前评估证据允许本地自动归类；仍建议定期抽样复核。",
                "action_label": "",
                "action_code": "",
                "evidence": {},
            }
        )
    return steps


def _primary_repair_action(
    *,
    current_step: dict[str, Any] | None,
    alias_groups: list[dict[str, Any]],
    next_confusions: list[dict[str, Any]],
) -> dict[str, Any]:
    step_code = str((current_step or {}).get("code") or "")
    if step_code == "review_alias_groups" and alias_groups:
        group = alias_groups[0]
        plan = group.get("merge_plan") if isinstance(group.get("merge_plan"), dict) else {}
        action_code = str(plan.get("next_action_code") or "review_alias_group")
        write_kind = "read_only"
        will_write_database = False
        will_create_backup = False
        if action_code == "mark_same_person":
            write_kind = "review_record"
            will_write_database = True
            will_create_backup = True
        elif action_code == "merge_group":
            write_kind = "merge_clusters"
            will_write_database = True
            will_create_backup = True
        return {
            "target_type": "alias_group",
            "action_code": action_code,
            "action_label": plan.get("next_action_label") or "复核标签别名组",
            "canonical": group.get("canonical"),
            "target_cluster_id": group.get("target_cluster_id"),
            "target_name": group.get("target_name"),
            "pending_pair_count": group.get("pending_pair_count"),
            "moved_face_count_estimate": plan.get("moved_face_count_estimate"),
            "review_url": group.get("review_url"),
            "target_url": group.get("target_url"),
            "write_kind": write_kind,
            "will_write_database": will_write_database,
            "will_create_backup": will_create_backup,
            "original_media_untouched": True,
            "safety_summary": plan.get("safety_summary")
            if isinstance(plan.get("safety_summary"), dict)
            else _repair_action_safety_summary(
                action_code=action_code,
                write_kind=write_kind,
                target_name=group.get("target_name") or group.get("canonical"),
                pending_pair_count=group.get("pending_pair_count"),
                source_count=plan.get("source_count"),
                moved_face_count_estimate=plan.get("moved_face_count_estimate"),
            ),
        }
    if step_code == "review_confusions" and next_confusions:
        item = next_confusions[0]
        return {
            "target_type": "confusion_pair",
            "action_code": "review_confusion_pair",
            "action_label": "打开下一组易混淆人物",
            "pair_label": item.get("pair_label"),
            "left_cluster_id": item.get("left_cluster_id"),
            "right_cluster_id": item.get("right_cluster_id"),
            "review_url": item.get("review_url"),
            "write_kind": "read_only",
            "will_write_database": False,
            "will_create_backup": False,
            "original_media_untouched": True,
            "safety_summary": _repair_action_safety_summary(action_code="review_confusion_pair", write_kind="read_only"),
        }
    return {
        "target_type": "step",
        "action_code": str((current_step or {}).get("action_code") or ""),
        "action_label": str((current_step or {}).get("action_label") or ""),
        "write_kind": "read_only",
        "will_write_database": False,
        "will_create_backup": False,
        "original_media_untouched": True,
        "safety_summary": _repair_action_safety_summary(action_code=str((current_step or {}).get("action_code") or ""), write_kind="read_only"),
    }


def _repair_action_safety_summary(
    *,
    action_code: str,
    write_kind: str,
    target_name: Any = "",
    pending_pair_count: Any = 0,
    source_count: Any = 0,
    moved_face_count_estimate: Any = 0,
) -> dict[str, Any]:
    code = str(action_code or "")
    kind = str(write_kind or "read_only")
    pending_count = _safe_int(pending_pair_count)
    sources = _safe_int(source_count)
    moved_faces = _safe_int(moved_face_count_estimate)
    target = str(target_name or "")

    if code == "mark_same_person":
        write_summary = f"会写入 {pending_count} 条同一人复核记录，不合并人物。"
        next_required = "复核记录写入后仍需要人工确认合并，并重新导出索引和评估。"
    elif code == "merge_group":
        target_part = f"到「{target}」" if target else ""
        write_summary = f"会合并 {sources} 个人物{target_part}，预计移动 {moved_faces} 张人脸归属。"
        next_required = "合并后需要重新导出私人特征索引并重新评估质量门。"
    elif code in {"review_confusion_pair", "review_confusions", "review_alias_group", "preview_merge", "validate_confusion_reviews"}:
        write_summary = "只打开复核或预检入口，不写数据库。"
        next_required = "人工确认后再选择标记同组、确认不同人或合并。"
    else:
        write_summary = "当前动作只读或需要人工判断后再处理。"
        next_required = "按当前步骤完成复核后再继续后续门禁动作。"

    writes_database = kind != "read_only"
    return {
        "risk_level": "database_write" if writes_database else "read_only",
        "write_kind": kind,
        "write_summary": write_summary,
        "requires_human_confirmation": bool(writes_database),
        "requires_database_backup": bool(writes_database),
        "backup_scope": "SQLite app.db" if writes_database else "",
        "undo_supported": bool(writes_database),
        "original_media_policy": "untouched",
        "original_media_untouched": True,
        "next_required": next_required,
    }


def _alias_group_step_detail(alias_groups: list[dict[str, Any]], pending_alias_pairs: int, distinct_alias_groups: int, ready_alias_groups: int = 0) -> str:
    if pending_alias_pairs:
        first = str(alias_groups[0].get("canonical") or "第一组")
        return f"还有 {pending_alias_pairs} 组别名关系未确认，先从“{first}”开始；预检只读，标记同组会写复核记录并备份。"
    if ready_alias_groups:
        first = str(alias_groups[0].get("canonical") or "first group")
        return f"{ready_alias_groups} alias group(s) are confirmed same_person and ready to merge; start with {first}."
    if distinct_alias_groups:
        return f"别名组已处理，其中 {distinct_alias_groups} 组包含确认不同人的判断；继续复核剩余混淆人物。"
    return "标签别名组已完成同组标记，可继续合并人物、更新索引并重新评估。"


def _raw_alias_group_ready_to_merge(group: dict[str, Any]) -> bool:
    if group.get("has_distinct_review") or int(group.get("distinct_pair_count") or 0) > 0:
        return False
    if not bool(group.get("all_pairs_marked_same_person")):
        return False
    members = group.get("members") if isinstance(group.get("members"), list) else []
    active_members = [
        item
        for item in members
        if isinstance(item, dict)
        and (
            int(item.get("face_count") or 0) > 0
            or int(item.get("image_count") or 0) > 0
            or int(item.get("video_count") or 0) > 0
            or bool(item.get("cover_url"))
        )
    ]
    return len(active_members) >= 2


def _confusion_step_detail(review: dict[str, Any], top_confusions: list[dict[str, Any]]) -> str:
    remaining = int(review.get("remaining") or 0)
    if not remaining:
        return "易混淆人物已无待处理项；继续更新索引并重新评估。"
    first = _confusion_pair_label(top_confusions[0]) if top_confusions else ""
    suffix = f"，下一组：{first}" if first else ""
    return f"剩余 {remaining} 组混淆，其中高风险 {int(review.get('high_remaining') or 0)} 组{suffix}。"


def _action_step_state(code: str, existing_steps: list[dict[str, Any]], plan: dict[str, Any]) -> str:
    if any(step.get("state") == "current" for step in existing_steps):
        return "blocked"
    if code in {"export_index", "run_evaluation", "rerun_evaluation", "run_calibration", "rerun_calibration"}:
        if any(step.get("state") in {"current", "blocked"} and step.get("code") in {"review_alias_groups", "review_confusions"} for step in existing_steps):
            return "blocked"
        return "current"
    if code in {"hold_calibration", "restore_baseline", "strict_holdout_source"}:
        return "current"
    if plan.get("safe_for_blind_auto_classification"):
        return "done"
    return "queued"


def _action_label(code: str) -> str:
    return {
        "resolve_confusion_review_consistency": "Validate reviews",
        "validate_confusion_reviews": "Validate reviews",
        "export_index": "更新索引",
        "run_evaluation": "生成评估",
        "rerun_evaluation": "重新评估",
        "run_calibration": "生成校准",
        "rerun_calibration": "重新校准",
        "strict_holdout_source": "应用预检",
        "train_classifier": "训练分类器",
        "restore_baseline": "恢复预检",
        "review_comparison": "查看比较",
        "hold_calibration": "暂不应用",
    }.get(code, "")


def _alias_group_queue_item(group: dict[str, Any]) -> dict[str, Any]:
    members = group.get("members") if isinstance(group.get("members"), list) else []
    pairs = group.get("pairs") if isinstance(group.get("pairs"), list) else []
    target = _alias_group_target(members, str(group.get("canonical") or ""))
    target_cluster_id = target.get("cluster_id")
    member_items = [_alias_group_member_item(member) for member in members if isinstance(member, dict)]
    pair_items = [_alias_group_pair_item(pair) for pair in pairs if isinstance(pair, dict)]
    pending_pair_items = [
        _alias_group_pair_item(pair)
        for pair in pairs
        if isinstance(pair, dict) and not str(pair.get("review_decision") or "").strip()
    ]
    merge_plan = _alias_group_merge_plan(
        group=group,
        members=member_items,
        pairs=pair_items,
        pending_pairs=pending_pair_items,
        target_cluster_id=target_cluster_id,
        target_name=target.get("name"),
    )
    review_evidence = _alias_group_review_evidence(group=group, members=member_items, pairs=pair_items)
    return {
        "canonical": group.get("canonical"),
        "member_count": int(group.get("member_count") or 0),
        "pair_count": int(group.get("pair_count") or 0),
        "pending_pair_count": int(group.get("pending_pair_count") or 0),
        "same_person_pair_count": int(group.get("same_person_pair_count") or 0),
        "distinct_pair_count": int(group.get("distinct_pair_count") or 0),
        "all_pairs_marked_same_person": bool(group.get("all_pairs_marked_same_person")),
        "has_distinct_review": bool(group.get("has_distinct_review")),
        "target_cluster_id": target_cluster_id,
        "target_name": target.get("name"),
        "review_url": _review_url(target_cluster_id),
        "target_url": _cluster_url(target_cluster_id),
        "members": member_items,
        "pairs": pair_items,
        "pending_pairs": pending_pair_items,
        "source_count": max(0, len(members) - (1 if target else 0)),
        "moved_face_count_estimate": merge_plan["moved_face_count_estimate"],
        "merge_plan": merge_plan,
        "review_evidence": review_evidence,
    }


def _alias_group_member_item(member: dict[str, Any]) -> dict[str, Any]:
    cluster_id = member.get("cluster_id")
    return {
        "cluster_id": cluster_id,
        "name": member.get("name"),
        "canonical": member.get("canonical"),
        "face_count": int(member.get("face_count") or 0),
        "image_count": int(member.get("image_count") or 0),
        "video_count": int(member.get("video_count") or 0),
        "cover_url": member.get("cover_url"),
        "generic_bucket": bool(member.get("generic_bucket")),
        "multi_person_label": bool(member.get("multi_person_label")),
        "versioned_label": bool(member.get("versioned_label")),
        "url": _cluster_url(cluster_id),
    }


def _alias_group_pair_item(pair: dict[str, Any]) -> dict[str, Any]:
    left_id = pair.get("left_cluster_id")
    right_id = pair.get("right_cluster_id")
    return {
        "left_cluster_id": left_id,
        "left_name": pair.get("left_name"),
        "right_cluster_id": right_id,
        "right_name": pair.get("right_name"),
        "risk": pair.get("risk"),
        "source": pair.get("source"),
        "similarity": pair.get("similarity"),
        "misidentified_count": int(pair.get("misidentified_count") or 0),
        "alias_basis": pair.get("alias_basis"),
        "review_decision": pair.get("review_decision") or "",
        "review_url": _review_url(left_id),
        "left_url": _cluster_url(left_id),
        "right_url": _cluster_url(right_id),
    }


def _alias_group_review_evidence(
    *,
    group: dict[str, Any],
    members: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    reasons: list[str] = []
    score = 0
    canonicals = sorted({str(item.get("canonical") or "").strip() for item in members if str(item.get("canonical") or "").strip()})
    if len(canonicals) == 1:
        score += 4
        reasons.append(f"标签规范化同为 {canonicals[0]}")
    elif canonicals:
        reasons.append("规范化标签：" + " / ".join(canonicals[:4]))

    high_pair_count = int(group.get("high_pair_count") or 0)
    report_pair_count = int(group.get("report_pair_count") or 0)
    misidentified_count = int(group.get("misidentified_count") or 0)
    if high_pair_count:
        score += min(3, high_pair_count)
        reasons.append(f"高风险 pair {high_pair_count} 个")
    if report_pair_count:
        score += 2
        reasons.append(f"评估报告命中 {report_pair_count} 个 pair")
    if misidentified_count:
        score += min(3, misidentified_count)
        reasons.append(f"评估误识别 {misidentified_count} 次")

    max_similarity = _float_or_none(group.get("max_similarity"))
    if max_similarity is not None:
        if max_similarity >= 0.985:
            score += 3
        elif max_similarity >= 0.94:
            score += 2
        reasons.append(f"最高相似度 {max_similarity:.3f}")

    versioned_count = sum(1 for item in members if item.get("versioned_label"))
    generic_count = sum(1 for item in members if item.get("generic_bucket"))
    multi_person_count = sum(1 for item in members if item.get("multi_person_label"))
    if versioned_count:
        reasons.append(f"{versioned_count} 个标签含日期/编号")
    if generic_count:
        reasons.append(f"{generic_count} 个标签偏通用")
    if multi_person_count:
        score -= 2
        reasons.append(f"{multi_person_count} 个标签疑似多人")

    if multi_person_count or generic_count:
        level = "needs_visual_check"
        label = "需要人工看样本"
    elif score >= 7:
        level = "strong"
        label = "强别名证据"
    elif score >= 4:
        level = "medium"
        label = "中等别名证据"
    else:
        level = "weak"
        label = "证据偏弱"
    return {
        "level": level,
        "label": label,
        "score": score,
        "reasons": reasons[:6],
        "canonical_labels": canonicals,
        "cover_count": sum(1 for item in members if item.get("cover_url")),
        "pair_count": len(pairs),
        "human_confirmation_required": True,
        "automatic_merge_allowed": False,
        "original_media_untouched": True,
    }


def _alias_group_merge_plan(
    *,
    group: dict[str, Any],
    members: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    pending_pairs: list[dict[str, Any]],
    target_cluster_id: Any,
    target_name: Any,
) -> dict[str, Any]:
    target_id = _safe_int(target_cluster_id)
    sources = [member for member in members if _safe_int(member.get("cluster_id")) != target_id]
    source_ids = [_safe_int(member.get("cluster_id")) for member in sources if _safe_int(member.get("cluster_id")) > 0]
    source_names = [str(member.get("name") or member.get("cluster_id") or "") for member in sources]
    pending_count = len(pending_pairs)
    distinct_count = int(group.get("distinct_pair_count") or 0)
    same_count = int(group.get("same_person_pair_count") or 0)
    has_distinct_review = bool(group.get("has_distinct_review")) or distinct_count > 0
    all_marked = bool(group.get("all_pairs_marked_same_person")) or (bool(pairs) and pending_count == 0 and not has_distinct_review)
    ready_to_merge = bool(target_id > 0 and source_ids and all_marked and not has_distinct_review)
    if has_distinct_review:
        next_action_code = "blocked_distinct_review"
        next_action_label = "已确认不同人，不能整组合并"
    elif pending_count:
        next_action_code = "mark_same_person"
        next_action_label = f"先标记 {pending_count} 个待处理 pair"
    elif ready_to_merge:
        next_action_code = "merge_group"
        next_action_label = "可以合并整组"
    elif not source_ids:
        next_action_code = "done"
        next_action_label = "无需合并"
    else:
        next_action_code = "preview_merge"
        next_action_label = "先运行预检"
    moved_face_count_estimate = sum(int(member.get("face_count") or 0) for member in sources)
    write_kind = "read_only"
    if next_action_code == "mark_same_person":
        write_kind = "review_record"
    elif next_action_code == "merge_group":
        write_kind = "merge_clusters"
    return {
        "target_cluster_id": target_id or None,
        "target_name": target_name,
        "source_cluster_ids": source_ids,
        "source_names": source_names,
        "source_count": len(source_ids),
        "moved_face_count_estimate": moved_face_count_estimate,
        "pair_count": len(pairs),
        "pending_pair_count": pending_count,
        "same_person_pair_count": same_count,
        "distinct_pair_count": distinct_count,
        "all_pairs_marked_same_person": all_marked,
        "blocked_by_distinct_review": has_distinct_review,
        "ready_to_merge": ready_to_merge,
        "will_create_backup": ready_to_merge,
        "original_media_untouched": True,
        "next_action_code": next_action_code,
        "next_action_label": next_action_label,
        "safety_summary": _repair_action_safety_summary(
            action_code=next_action_code,
            write_kind=write_kind,
            target_name=target_name,
            pending_pair_count=pending_count,
            source_count=len(source_ids),
            moved_face_count_estimate=moved_face_count_estimate,
        ),
    }


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _alias_group_target(members: list[Any], canonical: str) -> dict[str, Any]:
    items = [item for item in members if isinstance(item, dict)]
    if not items:
        return {}
    for item in items:
        if canonical and item.get("name") == canonical:
            return item
    return sorted(items, key=lambda item: (-int(item.get("face_count") or 0), str(item.get("name") or "")))[0]


def _confusion_queue_item(item: dict[str, Any]) -> dict[str, Any]:
    suggestion = item.get("suggestion") if isinstance(item.get("suggestion"), dict) else {}
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    return {
        "left_cluster_id": left.get("cluster_id"),
        "left_name": left.get("name"),
        "right_cluster_id": right.get("cluster_id"),
        "right_name": right.get("name"),
        "risk": item.get("risk"),
        "source": item.get("source"),
        "similarity": item.get("similarity"),
        "misidentified_count": int(item.get("misidentified_count") or suggestion.get("report_misidentified_count") or 0),
        "suggestion_code": suggestion.get("code"),
        "suggestion_label": suggestion.get("label"),
        "action_hint": suggestion.get("action_hint"),
        "pair_label": _confusion_pair_label(item),
        "review_url": _review_url(left.get("cluster_id")),
        "left_url": _cluster_url(left.get("cluster_id")),
        "right_url": _cluster_url(right.get("cluster_id")),
    }


def _confusion_pair_label(item: dict[str, Any]) -> str:
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    left_name = str(left.get("name") or left.get("cluster_id") or "?")
    right_name = str(right.get("name") or right.get("cluster_id") or "?")
    return f"{left_name} ↔ {right_name}"


def _cluster_url(cluster_id: Any) -> str:
    try:
        value = int(cluster_id)
    except (TypeError, ValueError):
        return ""
    if value <= 0:
        return ""
    return f"/?cluster={value}&quality=all"


def _review_url(cluster_id: Any) -> str:
    try:
        value = int(cluster_id)
    except (TypeError, ValueError):
        return "/?open=confusions"
    if value <= 0:
        return "/?open=confusions"
    return f"/?open=confusions&cluster={value}&quality=all"


def render_quality_repair_queue_markdown(payload: dict[str, Any]) -> str:
    queue = payload.get("repair_queue") if isinstance(payload.get("repair_queue"), dict) else {}
    summary = queue.get("summary") if isinstance(queue.get("summary"), dict) else {}
    lines = [
        "# FaceAlbumManager Repair Queue",
        "",
        f"- Generated: {payload.get('generated_at') or '-'}",
        f"- Model: {queue.get('model_version') or '-'}",
        f"- State: {queue.get('label') or queue.get('state') or '-'}",
        f"- Safe for blind auto classification: {queue.get('safe_for_blind_auto_classification')}",
        f"- Current step: {summary.get('current_step') or '-'}",
        f"- Remaining confusions: {summary.get('remaining_confusions') or 0}",
        f"- High-risk confusions: {summary.get('high_remaining') or 0}",
        f"- Alias groups: {summary.get('alias_group_count') or 0}",
        f"- Pending alias pairs: {summary.get('pending_alias_pair_count') or 0}",
    ]
    primary_action = queue.get("primary_action") if isinstance(queue.get("primary_action"), dict) else {}
    if primary_action:
        safety = primary_action.get("safety_summary") if isinstance(primary_action.get("safety_summary"), dict) else {}
        lines.extend(
            [
                "",
                "## Primary Action",
                "",
                f"- Target: {primary_action.get('target_type') or '-'}",
                f"- Action: {primary_action.get('action_label') or primary_action.get('action_code') or '-'}",
                f"- Writes database: {bool(primary_action.get('will_write_database'))}",
                f"- Creates backup: {bool(primary_action.get('will_create_backup'))}",
                f"- Original media untouched: {bool(primary_action.get('original_media_untouched'))}",
            ]
        )
        if safety:
            lines.extend(
                [
                    f"- Safety: {safety.get('write_summary') or '-'}",
                    f"- Requires human confirmation: {bool(safety.get('requires_human_confirmation'))}",
                    f"- Backup scope: {safety.get('backup_scope') or '-'}",
                    f"- Next required: {safety.get('next_required') or '-'}",
                ]
            )
    lines.extend(["", "## Steps", ""])
    steps = queue.get("steps") if isinstance(queue.get("steps"), list) else []
    if steps:
        for step in steps:
            if not isinstance(step, dict):
                continue
            lines.append(
                f"- {step.get('step') or '-'} [{step.get('state') or '-'} / {step.get('priority') or '-'}] "
                f"{step.get('code') or '-'}: {step.get('title') or '-'}"
            )
            detail = str(step.get("detail") or "").strip()
            if detail:
                lines.append(f"  - {detail}")
    else:
        lines.append("- None")
    lines.extend(["", "## Alias Groups", ""])
    alias_groups = queue.get("alias_groups") if isinstance(queue.get("alias_groups"), list) else []
    if alias_groups:
        for group in alias_groups:
            if isinstance(group, dict):
                lines.extend(_alias_group_markdown_lines(group))
    else:
        lines.append("- None")
    lines.extend(["", "## Next Confusions", ""])
    next_confusions = queue.get("next_confusions") if isinstance(queue.get("next_confusions"), list) else []
    if next_confusions:
        for item in next_confusions:
            if isinstance(item, dict):
                lines.append(
                    f"- {item.get('left_name') or item.get('left_cluster_id') or '-'} <-> "
                    f"{item.get('right_name') or item.get('right_cluster_id') or '-'} "
                    f"risk={item.get('risk') or '-'} similarity={item.get('similarity') or '-'} "
                    f"source={item.get('source') or '-'}"
                )
    else:
        lines.append("- None")
    lines.extend(["", "## Evidence Files", ""])
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    if evidence_files:
        for item in evidence_files:
            if isinstance(item, dict):
                lines.append(
                    f"- {item.get('role') or 'evidence'}: `{item.get('path') or '-'}` "
                    f"size={item.get('size') or 0} sha256={item.get('sha256') or '-'}"
                )
    else:
        lines.append("- None")
    lines.extend(["", "## Recommended Commands", ""])
    commands = queue.get("recommended_commands") if isinstance(queue.get("recommended_commands"), list) else []
    if commands:
        for command in commands:
            lines.append(f"```bat\n{command}\n```")
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def _alias_group_markdown_lines(group: dict[str, Any]) -> list[str]:
    merge_plan = group.get("merge_plan") if isinstance(group.get("merge_plan"), dict) else {}
    lines = [
        f"- {group.get('canonical') or '-'} target={group.get('target_name') or group.get('target_cluster_id') or '-'} "
        f"members={group.get('member_count') or 0} pending={group.get('pending_pair_count') or 0} "
        f"same={group.get('same_person_pair_count') or 0} distinct={group.get('distinct_pair_count') or 0}"
    ]
    if merge_plan:
        safety = merge_plan.get("safety_summary") if isinstance(merge_plan.get("safety_summary"), dict) else {}
        lines.append(
            "  - Merge readiness: "
            f"{merge_plan.get('next_action_label') or '-'}; "
            f"ready={bool(merge_plan.get('ready_to_merge'))}; "
            f"sources={merge_plan.get('source_count') or 0}; "
            f"moved_faces={merge_plan.get('moved_face_count_estimate') or 0}; "
            f"backup_on_merge={bool(merge_plan.get('will_create_backup'))}; "
            f"original_media_untouched={bool(merge_plan.get('original_media_untouched'))}"
        )
        if safety:
            lines.append(f"  - Safety: {safety.get('write_summary') or '-'} Next: {safety.get('next_required') or '-'}")
    evidence = group.get("review_evidence") if isinstance(group.get("review_evidence"), dict) else {}
    if evidence:
        reasons = evidence.get("reasons") if isinstance(evidence.get("reasons"), list) else []
        reason_text = "; ".join(str(item) for item in reasons if str(item).strip())
        lines.append(
            "  - Review evidence: "
            f"{evidence.get('label') or evidence.get('level') or '-'}; "
            f"score={evidence.get('score') or 0}; "
            f"human_confirmation_required={bool(evidence.get('human_confirmation_required'))}; "
            f"automatic_merge_allowed={bool(evidence.get('automatic_merge_allowed'))}"
        )
        if reason_text:
            lines.append(f"  - Evidence reasons: {reason_text}")
    members = group.get("members") if isinstance(group.get("members"), list) else []
    if members:
        names = ", ".join(str(item.get("name") or item.get("cluster_id") or "-") for item in members if isinstance(item, dict))
        lines.append(f"  - Members: {names}")
    pending_pairs = group.get("pending_pairs") if isinstance(group.get("pending_pairs"), list) else []
    if pending_pairs:
        first = pending_pairs[0] if isinstance(pending_pairs[0], dict) else {}
        lines.append(
            "  - Next pair: "
            f"{first.get('left_name') or first.get('left_cluster_id') or '-'} <-> "
            f"{first.get('right_name') or first.get('right_cluster_id') or '-'}"
        )
    return lines


def _repair_queue_export_summary(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("format") != "FaceAlbumManager.quality_repair_queue_export":
        return None
    queue = payload.get("repair_queue") if isinstance(payload.get("repair_queue"), dict) else {}
    summary = queue.get("summary") if isinstance(queue.get("summary"), dict) else {}
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    markdown_path = path.with_suffix(".md")
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "markdown_name": markdown_path.name if markdown_path.exists() else None,
        "markdown_path": str(markdown_path) if markdown_path.exists() else None,
        "generated_at": payload.get("generated_at"),
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
        "state": queue.get("state"),
        "label": queue.get("label"),
        "safe_for_blind_auto_classification": queue.get("safe_for_blind_auto_classification"),
        "model_version": queue.get("model_version"),
        "current_step": summary.get("current_step"),
        "remaining_confusions": summary.get("remaining_confusions"),
        "high_confusions": summary.get("high_remaining"),
        "alias_group_count": summary.get("alias_group_count"),
        "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
        "evidence_file_count": len(evidence_files),
        "evidence_hashes": _repair_queue_evidence_hashes(evidence_files),
    }


def _repair_todo_export_summary(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("format") != "FaceAlbumManager.quality_repair_todo_export":
        return None
    todo = payload.get("review_todo") if isinstance(payload.get("review_todo"), dict) else {}
    summary = todo.get("summary") if isinstance(todo.get("summary"), dict) else {}
    next_review = todo.get("next_review") if isinstance(todo.get("next_review"), dict) else {}
    preview = todo.get("primary_action_preview") if isinstance(todo.get("primary_action_preview"), dict) else {}
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    markdown_path = path.with_suffix(".md")
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "markdown_name": markdown_path.name if markdown_path.exists() else None,
        "markdown_path": str(markdown_path) if markdown_path.exists() else None,
        "generated_at": payload.get("generated_at") or todo.get("generated_at"),
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
        "read_only": payload.get("read_only"),
        "will_write_database": payload.get("will_write_database"),
        "will_start_service": payload.get("will_start_service"),
        "original_media_untouched": payload.get("original_media_untouched"),
        "state": todo.get("state"),
        "label": todo.get("label"),
        "safe_for_blind_auto_classification": todo.get("safe_for_blind_auto_classification"),
        "model_version": todo.get("model_version"),
        "current_step": summary.get("current_step"),
        "remaining_confusions": summary.get("remaining_confusions"),
        "high_confusions": summary.get("high_remaining"),
        "alias_group_count": summary.get("alias_group_count"),
        "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
        "primary_action_code": summary.get("primary_action_code"),
        "primary_action_label": summary.get("primary_action_label"),
        "next_review_type": next_review.get("type"),
        "next_review_label": next_review.get("canonical") or next_review.get("target_name") or next_review.get("pair_label"),
        "target_cluster_id": next_review.get("target_cluster_id"),
        "review_url": next_review.get("review_url"),
        "target_url": next_review.get("target_url"),
        "queue_fingerprint": preview.get("queue_fingerprint"),
        "evidence_file_count": len(evidence_files),
        "evidence_hashes": _repair_queue_evidence_hashes(evidence_files),
    }


def _review_progress_export_summary(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("format") != "FaceAlbumManager.quality_review_progress_export":
        return None
    progress = payload.get("review_progress") if isinstance(payload.get("review_progress"), dict) else {}
    summary = progress.get("summary") if isinstance(progress.get("summary"), dict) else {}
    records = progress.get("review_records") if isinstance(progress.get("review_records"), dict) else {}
    current_counts = records.get("current_model_by_decision") if isinstance(records.get("current_model_by_decision"), dict) else {}
    next_review = progress.get("next_review") if isinstance(progress.get("next_review"), dict) else {}
    preview = progress.get("primary_action_preview") if isinstance(progress.get("primary_action_preview"), dict) else {}
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    todo_snapshots = progress.get("review_todo_snapshots") if isinstance(progress.get("review_todo_snapshots"), dict) else {}
    progress_snapshots = progress.get("review_progress_snapshots") if isinstance(progress.get("review_progress_snapshots"), dict) else {}
    markdown_path = path.with_suffix(".md")
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "markdown_name": markdown_path.name if markdown_path.exists() else None,
        "markdown_path": str(markdown_path) if markdown_path.exists() else None,
        "generated_at": payload.get("generated_at") or progress.get("generated_at"),
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
        "read_only": payload.get("read_only"),
        "will_write_database": payload.get("will_write_database"),
        "will_start_service": payload.get("will_start_service"),
        "original_media_untouched": payload.get("original_media_untouched"),
        "state": progress.get("state"),
        "label": progress.get("label"),
        "safe_for_blind_auto_classification": progress.get("safe_for_blind_auto_classification"),
        "model_version": progress.get("model_version"),
        "current_step": summary.get("current_step"),
        "remaining_confusions": summary.get("remaining_confusions"),
        "high_confusions": summary.get("high_remaining"),
        "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
        "review_total": records.get("total"),
        "current_model_review_total": records.get("current_model_total"),
        "current_model_same_person": current_counts.get("same_person"),
        "current_model_distinct": current_counts.get("distinct"),
        "next_review_type": next_review.get("type"),
        "next_review_label": next_review.get("label"),
        "target_cluster_id": next_review.get("target_cluster_id"),
        "review_url": next_review.get("review_url"),
        "target_url": next_review.get("target_url"),
        "queue_fingerprint": preview.get("queue_fingerprint"),
        "review_todo_snapshot_count": todo_snapshots.get("count"),
        "review_progress_snapshot_count": progress_snapshots.get("count"),
        "evidence_file_count": len(evidence_files),
        "evidence_hashes": _repair_queue_evidence_hashes(evidence_files),
    }


def _attach_repair_queue_export_deltas(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        previous = items[index + 1] if index + 1 < len(items) else None
        item["previous_delta"] = _repair_queue_export_delta(item, previous) if previous else None


def _attach_repair_todo_export_deltas(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        previous = items[index + 1] if index + 1 < len(items) else None
        item["previous_delta"] = _repair_todo_export_delta(item, previous) if previous else None


def _attach_review_progress_export_deltas(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        previous = items[index + 1] if index + 1 < len(items) else None
        item["previous_delta"] = _review_progress_export_delta(item, previous) if previous else None


def _repair_queue_export_delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    delta = {
        "previous_name": previous.get("name"),
        "remaining_confusions_delta": _numeric_delta(current.get("remaining_confusions"), previous.get("remaining_confusions")),
        "high_confusions_delta": _numeric_delta(current.get("high_confusions"), previous.get("high_confusions")),
        "pending_alias_pair_delta": _numeric_delta(current.get("pending_alias_pair_count"), previous.get("pending_alias_pair_count")),
        "current_step_changed": (current.get("current_step") or None) != (previous.get("current_step") or None),
        "face_index_manifest_changed": _evidence_hash_changed(current, previous, "face_index_manifest"),
        "face_index_npz_changed": _evidence_hash_changed(current, previous, "face_index_npz"),
        "evaluation_report_changed": _evidence_hash_changed(current, previous, "evaluation_report"),
        "calibration_report_changed": _evidence_hash_changed(current, previous, "calibration_report"),
    }
    delta["face_index_changed"] = bool(delta["face_index_manifest_changed"] or delta["face_index_npz_changed"])
    delta["summary"] = _repair_queue_export_delta_summary(delta)
    return delta


def _repair_todo_export_delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    delta = {
        "previous_name": previous.get("name"),
        "remaining_confusions_delta": _numeric_delta(current.get("remaining_confusions"), previous.get("remaining_confusions")),
        "high_confusions_delta": _numeric_delta(current.get("high_confusions"), previous.get("high_confusions")),
        "pending_alias_pair_delta": _numeric_delta(current.get("pending_alias_pair_count"), previous.get("pending_alias_pair_count")),
        "current_step_changed": (current.get("current_step") or None) != (previous.get("current_step") or None),
        "next_review_changed": (
            current.get("next_review_type"),
            current.get("next_review_label"),
            current.get("target_cluster_id"),
        )
        != (
            previous.get("next_review_type"),
            previous.get("next_review_label"),
            previous.get("target_cluster_id"),
        ),
        "queue_fingerprint_changed": (current.get("queue_fingerprint") or None) != (previous.get("queue_fingerprint") or None),
        "face_index_manifest_changed": _evidence_hash_changed(current, previous, "face_index_manifest"),
        "face_index_npz_changed": _evidence_hash_changed(current, previous, "face_index_npz"),
        "evaluation_report_changed": _evidence_hash_changed(current, previous, "evaluation_report"),
        "calibration_report_changed": _evidence_hash_changed(current, previous, "calibration_report"),
    }
    delta["face_index_changed"] = bool(delta["face_index_manifest_changed"] or delta["face_index_npz_changed"])
    delta["summary"] = _repair_todo_export_delta_summary(delta)
    return delta


def _review_progress_export_delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    delta = {
        "previous_name": previous.get("name"),
        "current_model_review_total_delta": _numeric_delta(current.get("current_model_review_total"), previous.get("current_model_review_total")),
        "current_model_same_person_delta": _numeric_delta(current.get("current_model_same_person"), previous.get("current_model_same_person")),
        "current_model_distinct_delta": _numeric_delta(current.get("current_model_distinct"), previous.get("current_model_distinct")),
        "remaining_confusions_delta": _numeric_delta(current.get("remaining_confusions"), previous.get("remaining_confusions")),
        "pending_alias_pair_delta": _numeric_delta(current.get("pending_alias_pair_count"), previous.get("pending_alias_pair_count")),
        "current_step_changed": (current.get("current_step") or None) != (previous.get("current_step") or None),
        "next_review_changed": (
            current.get("next_review_type"),
            current.get("next_review_label"),
            current.get("target_cluster_id"),
        )
        != (
            previous.get("next_review_type"),
            previous.get("next_review_label"),
            previous.get("target_cluster_id"),
        ),
        "queue_fingerprint_changed": (current.get("queue_fingerprint") or None) != (previous.get("queue_fingerprint") or None),
        "face_index_manifest_changed": _evidence_hash_changed(current, previous, "face_index_manifest"),
        "face_index_npz_changed": _evidence_hash_changed(current, previous, "face_index_npz"),
        "evaluation_report_changed": _evidence_hash_changed(current, previous, "evaluation_report"),
        "calibration_report_changed": _evidence_hash_changed(current, previous, "calibration_report"),
    }
    delta["face_index_changed"] = bool(delta["face_index_manifest_changed"] or delta["face_index_npz_changed"])
    delta["summary"] = _review_progress_export_delta_summary(delta)
    return delta


def _repair_queue_export_delta_summary(delta: dict[str, Any]) -> str:
    parts = []
    confusion_delta = delta.get("remaining_confusions_delta")
    if confusion_delta is not None:
        parts.append(f"confusions {_format_signed_delta(confusion_delta)}")
    alias_delta = delta.get("pending_alias_pair_delta")
    if alias_delta is not None:
        parts.append(f"alias pairs {_format_signed_delta(alias_delta)}")
    if delta.get("current_step_changed"):
        parts.append("current step changed")
    parts.append("index changed" if delta.get("face_index_changed") else "index unchanged")
    if delta.get("evaluation_report_changed"):
        parts.append("evaluation changed")
    if delta.get("calibration_report_changed"):
        parts.append("calibration changed")
    return " / ".join(parts)


def _repair_todo_export_delta_summary(delta: dict[str, Any]) -> str:
    parts = []
    confusion_delta = delta.get("remaining_confusions_delta")
    if confusion_delta is not None:
        parts.append(f"confusions {_format_signed_delta(confusion_delta)}")
    alias_delta = delta.get("pending_alias_pair_delta")
    if alias_delta is not None:
        parts.append(f"alias pairs {_format_signed_delta(alias_delta)}")
    if delta.get("current_step_changed"):
        parts.append("current step changed")
    if delta.get("next_review_changed"):
        parts.append("next review changed")
    if delta.get("queue_fingerprint_changed"):
        parts.append("fingerprint changed")
    parts.append("index changed" if delta.get("face_index_changed") else "index unchanged")
    if delta.get("evaluation_report_changed"):
        parts.append("evaluation changed")
    if delta.get("calibration_report_changed"):
        parts.append("calibration changed")
    return " / ".join(parts)


def _review_progress_export_delta_summary(delta: dict[str, Any]) -> str:
    parts = []
    review_delta = delta.get("current_model_review_total_delta")
    if review_delta is not None:
        parts.append(f"reviewed {_format_signed_delta(review_delta)}")
    same_delta = delta.get("current_model_same_person_delta")
    if same_delta is not None and same_delta:
        parts.append(f"same {_format_signed_delta(same_delta)}")
    distinct_delta = delta.get("current_model_distinct_delta")
    if distinct_delta is not None and distinct_delta:
        parts.append(f"distinct {_format_signed_delta(distinct_delta)}")
    confusion_delta = delta.get("remaining_confusions_delta")
    if confusion_delta is not None:
        parts.append(f"confusions {_format_signed_delta(confusion_delta)}")
    alias_delta = delta.get("pending_alias_pair_delta")
    if alias_delta is not None:
        parts.append(f"alias pairs {_format_signed_delta(alias_delta)}")
    if delta.get("current_step_changed"):
        parts.append("current step changed")
    if delta.get("next_review_changed"):
        parts.append("next review changed")
    if delta.get("queue_fingerprint_changed"):
        parts.append("fingerprint changed")
    parts.append("index changed" if delta.get("face_index_changed") else "index unchanged")
    if delta.get("evaluation_report_changed"):
        parts.append("evaluation changed")
    if delta.get("calibration_report_changed"):
        parts.append("calibration changed")
    return " / ".join(parts)


def _repair_queue_evidence_hashes(evidence_files: list[Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for item in evidence_files:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip()
        digest = str(item.get("sha256") or "").strip()
        if role and digest:
            hashes[role] = digest
    return hashes


def _numeric_delta(current: Any, previous: Any) -> int | float | None:
    current_number = _to_number(current)
    previous_number = _to_number(previous)
    if current_number is None or previous_number is None:
        return None
    return current_number - previous_number


def _to_number(value: Any) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return number
    return int(number)


def _format_signed_delta(value: Any) -> str:
    number = _to_number(value)
    if number is None:
        return "--"
    if number == 0:
        return "0"
    return f"+{number:g}" if number > 0 else f"{number:g}"


def _evidence_hash_changed(current: dict[str, Any], previous: dict[str, Any], role: str) -> bool:
    current_hashes = current.get("evidence_hashes") if isinstance(current.get("evidence_hashes"), dict) else {}
    previous_hashes = previous.get("evidence_hashes") if isinstance(previous.get("evidence_hashes"), dict) else {}
    return (current_hashes.get(role) or None) != (previous_hashes.get(role) or None)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
