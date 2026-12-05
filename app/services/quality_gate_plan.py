from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR
from app.services.cluster_context import cluster_context_by_ids
from app.services.face_confusion_suggestions import confusion_priority_key, confusion_review_priority, label_alias_groups
from app.services.face_model_readiness import build_face_model_readiness


ACTION_LABELS = {
    "resolve_confusion_review_consistency": "Resolve review consistency conflicts",
    "validate_confusion_reviews": "Validate review consistency",
    "review_confusions": "复核易混淆人物",
    "strict_holdout_source": "重建隔离 holdout 证据链",
    "export_index": "更新私人特征索引",
    "improve_training_samples": "改进样本或模型策略后重评",
    "run_evaluation": "生成当前索引评估报告",
    "rerun_evaluation": "重新生成当前索引评估报告",
    "run_calibration": "评估通过后再校准阈值",
    "rerun_calibration": "重新生成校准报告",
    "hold_calibration": "暂不应用不安全校准",
    "train_classifier": "重训轻量分类器",
    "restore_baseline": "恢复更稳的历史模型",
    "review_comparison": "查看模型对比报告",
}

ACTION_UI_HINTS = {
    "resolve_confusion_review_consistency": "Run face_model.bat validate-confusion-reviews, then clear or correct conflicting review rows",
    "validate_confusion_reviews": "CLI: face_model.bat validate-confusion-reviews / API: GET /api/face-model/confusions/reviews/consistency",
    "review_confusions": "右侧 私人模型门禁 -> 复核混淆",
    "strict_holdout_source": "训练面板 -> 预检排除 holdout -> 训练 -> 导出索引",
    "export_index": "右侧 私人模型门禁 -> 更新特征索引",
    "improve_training_samples": "补充训练样本、清理标签或调整阈值策略后重新导出并评估",
    "run_evaluation": "右侧 数据安全/评估 -> 生成评估报告",
    "rerun_evaluation": "右侧 数据安全/评估 -> 重新评估",
    "run_calibration": "右侧 数据安全/评估 -> 生成校准报告",
    "rerun_calibration": "右侧 数据安全/评估 -> 重新校准",
    "hold_calibration": "保持当前阈值，不应用 unsafe/needs_review 校准",
    "train_classifier": "右侧 私人模型门禁 -> 训练轻量分类器",
    "restore_baseline": "评估对比详情 -> 恢复基线预检",
    "review_comparison": "评估对比详情 -> 查看差异",
}

ACTION_PRIORITIES = {
    "resolve_confusion_review_consistency": "high",
    "validate_confusion_reviews": "high",
    "review_confusions": "high",
    "strict_holdout_source": "high",
    "hold_calibration": "high",
    "restore_baseline": "high",
    "export_index": "medium",
    "improve_training_samples": "medium",
    "run_evaluation": "medium",
    "rerun_evaluation": "medium",
    "run_calibration": "low",
    "rerun_calibration": "low",
    "train_classifier": "low",
    "review_comparison": "medium",
}


def build_quality_gate_plan(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    confusion_limit: int = 5,
    include_readiness: bool = False,
) -> dict[str, Any]:
    readiness = build_face_model_readiness(db, index_dir=index_dir, export_dir=export_dir)
    reports = readiness.get("reports") if isinstance(readiness.get("reports"), dict) else {}
    evaluation = reports.get("evaluation") if isinstance(reports.get("evaluation"), dict) else {}
    calibration = reports.get("calibration") if isinstance(reports.get("calibration"), dict) else {}
    evaluation_gate = evaluation.get("quality_gate") if isinstance(evaluation.get("quality_gate"), dict) else {}
    calibration_gate = calibration.get("quality_gate") if isinstance(calibration.get("quality_gate"), dict) else {}
    repair_plan = readiness.get("repair_plan") if isinstance(readiness.get("repair_plan"), list) else []
    actions = readiness.get("actions") if isinstance(readiness.get("actions"), list) else []
    next_actions = _next_actions(repair_plan, actions)
    review_consistency = readiness.get("confusion_review_consistency") if isinstance(readiness.get("confusion_review_consistency"), dict) else {}
    review_consistency_payload = _confusion_review_consistency_payload(review_consistency)
    cluster_context = _confusion_cluster_context(db, readiness)
    top_confusions = _top_confusions(readiness, limit=max(1, min(20, int(confusion_limit))), cluster_context=cluster_context)
    label_hygiene = _label_hygiene_payload(readiness, cluster_context=cluster_context)
    payload = {
        "format": "FaceAlbumManager.quality_gate_plan",
        "version": 1,
        "state": readiness.get("state"),
        "label": readiness.get("label"),
        "safe_for_blind_auto_classification": _is_gate_safe(evaluation_gate) and readiness.get("state") == "ready",
        "summary": {
            "blocker_count": readiness.get("blocker_count"),
            "warning_count": readiness.get("warning_count"),
            "action_count": len(next_actions),
            "model_version": (readiness.get("model") or {}).get("model_version")
            if isinstance(readiness.get("model"), dict)
            else None,
            "evaluation_report": evaluation.get("name"),
            "evaluation_gate": evaluation_gate.get("status"),
            "calibration_report": calibration.get("name"),
            "calibration_gate": calibration_gate.get("status"),
            "confusion_review_consistency_ok": review_consistency_payload.get("ok"),
            "confusion_review_consistency_conflict_count": review_consistency_payload.get("consistency_conflict_count"),
        },
        "quality_gate": {
            "evaluation": _gate_payload(evaluation),
            "calibration": _gate_payload(calibration),
        },
        "next_actions": next_actions,
        "actions": next_actions,
        "confusion_review_consistency": review_consistency_payload,
        "confusion_review": _confusion_review_payload(readiness, top_confusions, label_hygiene),
        "label_hygiene": label_hygiene,
        "top_confusions": top_confusions,
        "strict_holdout": _strict_holdout_payload(repair_plan),
        "recommended_commands": _recommended_commands(repair_plan, evaluation, calibration),
        "readiness_summary": {
            "blockers": _item_summaries(readiness.get("blockers")),
            "warnings": _item_summaries(readiness.get("warnings")),
            "actions": _item_summaries(readiness.get("actions")),
        },
    }
    if include_readiness:
        payload["readiness"] = readiness
    return payload


def _is_gate_safe(gate: dict[str, Any]) -> bool:
    return str(gate.get("status") or "").lower() in {"safe", "ready"}


def _gate_payload(report: dict[str, Any]) -> dict[str, Any]:
    gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    current_index = report.get("current_index") if isinstance(report.get("current_index"), dict) else {}
    recommended = report.get("recommended") if isinstance(report.get("recommended"), dict) else {}
    metrics = current_index or summary
    return {
        "report": report.get("name"),
        "status": gate.get("status"),
        "message": gate.get("message"),
        "metric_source": "current_index" if current_index else "summary",
        "evaluated": metrics.get("evaluated") or summary.get("evaluated"),
        "accuracy": metrics.get("accuracy"),
        "unknown_rate": metrics.get("unknown_rate"),
        "misidentify_rate": metrics.get("misidentify_rate"),
        "confusion_count": report.get("confusion_count"),
        "action_item_count": report.get("action_item_count"),
        "current_index": current_index,
        "recommended": recommended,
    }


def _next_actions(repair_plan: list[Any], actions: list[Any]) -> list[dict[str, Any]]:
    source: list[dict[str, Any]] = [item for item in repair_plan if isinstance(item, dict)]
    if not source:
        source = [item for item in actions if isinstance(item, dict)]
    result = []
    seen: set[str] = set()
    for item in source:
        code = str(item.get("code") or item.get("action_code") or "").strip()
        if not code or code in seen:
            continue
        seen.add(code)
        result.append(
            {
                "code": code,
                "label": ACTION_LABELS.get(code, str(item.get("title") or code)),
                "priority": ACTION_PRIORITIES.get(code, "medium"),
                "state": item.get("state"),
                "ui": ACTION_UI_HINTS.get(code, ""),
                "detail": item.get("detail") or item.get("title") or "",
                "evidence": item.get("evidence") if isinstance(item.get("evidence"), dict) else {},
            }
        )
    result.sort(key=lambda item: {"high": 0, "medium": 1, "low": 2}.get(str(item.get("priority")), 1))
    return result


def _item_summaries(value: Any) -> list[dict[str, Any]]:
    items = value if isinstance(value, list) else []
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        result.append(
            {
                "code": item.get("code"),
                "title": item.get("title"),
                "detail": item.get("detail"),
                "report": item.get("report"),
            }
        )
    return result


def _confusion_review_consistency_payload(value: dict[str, Any]) -> dict[str, Any]:
    conflicts = value.get("consistency_conflicts") if isinstance(value.get("consistency_conflicts"), list) else []
    effective_versions = value.get("effective_versions") if isinstance(value.get("effective_versions"), list) else []
    return {
        "ok": bool(value.get("ok", True)),
        "format": value.get("format"),
        "current_model_version": value.get("current_model_version"),
        "review_row_count": int(value.get("review_row_count") or 0),
        "same_person_row_count": int(value.get("same_person_row_count") or 0),
        "distinct_row_count": int(value.get("distinct_row_count") or 0),
        "model_versions": value.get("model_versions") if isinstance(value.get("model_versions"), list) else [],
        "effective_versions": effective_versions[:20],
        "consistency_conflict_count": int(value.get("consistency_conflict_count") or 0),
        "top_conflicts": conflicts[:5],
        "recommended_command": "face_model.bat validate-confusion-reviews",
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def _confusion_review_payload(
    readiness: dict[str, Any],
    top_confusions: list[dict[str, Any]],
    label_hygiene: dict[str, Any] | None = None,
) -> dict[str, Any]:
    confusions = readiness.get("confusions") if isinstance(readiness.get("confusions"), dict) else {}
    summary = confusions.get("summary") if isinstance(confusions.get("summary"), dict) else {}
    remaining = int(summary.get("count") or 0)
    raw_source_count = int(summary.get("source_count") or 0)
    reviewed_distinct = int(summary.get("reviewed_distinct") or 0)
    reviewed_same_person = int(summary.get("reviewed_same_person") or 0)
    reviewed_report_misidentification = int(summary.get("reviewed_report_misidentification") or 0)
    reviewed_total = reviewed_distinct + reviewed_same_person
    source_count = max(raw_source_count, remaining + reviewed_total, remaining, 0)
    denominator = source_count
    progress = 1.0 if denominator == 0 else max(0.0, min(1.0, reviewed_total / denominator))
    next_item = top_confusions[0] if top_confusions else None
    alias_groups = []
    if isinstance(label_hygiene, dict):
        alias_groups = [group for group in label_hygiene.get("alias_groups", []) if isinstance(group, dict)]
    return {
        "remaining": remaining,
        "source_count": source_count,
        "raw_source_count": raw_source_count,
        "reviewed_total": reviewed_total,
        "reviewed_distinct": reviewed_distinct,
        "reviewed_same_person": reviewed_same_person,
        "reviewed_report_misidentification": reviewed_report_misidentification,
        "high_remaining": int(summary.get("high") or 0),
        "possible_label_alias": int(summary.get("possible_label_alias") or 0),
        "label_quality_issue": int(summary.get("label_quality_issue") or 0),
        "likely_same_person": int(summary.get("likely_same_person") or 0),
        "reported_misidentification": int(summary.get("reported_misidentification") or 0),
        "progress": round(progress, 4),
        "next_item": _confusion_next_item_payload(next_item, alias_groups=alias_groups),
    }


def _confusion_next_item_payload(
    item: dict[str, Any] | None,
    *,
    alias_groups: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    left_id = _int_or_none(left.get("cluster_id"))
    right_id = _int_or_none(right.get("cluster_id"))
    suggestion = item.get("suggestion") if isinstance(item.get("suggestion"), dict) else {}
    suggestion_code = str(suggestion.get("code") or "")
    if suggestion_code in {"possible_label_alias", "likely_same_person"}:
        recommended_action = "merge_or_mark_same_person"
    elif suggestion_code == "reported_misidentification":
        recommended_action = "mark_distinct_or_merge"
    else:
        recommended_action = "manual_review"
    return {
        "left": left,
        "right": right,
        "risk": item.get("risk"),
        "similarity": item.get("similarity"),
        "source": item.get("source"),
        "report_kind": item.get("report_kind"),
        "report_name": item.get("report_name"),
        "misidentified_count": int(item.get("misidentified_count") or suggestion.get("report_misidentified_count") or 0),
        "suggestion": suggestion,
        "recommended_action": recommended_action,
        "review_priority": confusion_review_priority(item),
        "review_url": _confusion_review_url(left_id),
        "left_url": _cluster_url(left_id),
        "right_url": _cluster_url(right_id),
        "review_context": _confusion_review_context(left_id, right_id, alias_groups or []),
    }


def _confusion_review_context(
    left_id: int | None,
    right_id: int | None,
    alias_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    alias_group = _matching_alias_group(left_id, right_id, alias_groups)
    if not alias_group:
        return {}
    members = alias_group.get("members") if isinstance(alias_group.get("members"), list) else []
    pairs = alias_group.get("pairs") if isinstance(alias_group.get("pairs"), list) else []
    return {
        "alias_group": {
            "canonical": alias_group.get("canonical"),
            "member_count": int(alias_group.get("member_count") or len(members) or 0),
            "pair_count": int(alias_group.get("pair_count") or len(pairs) or 0),
            "pending_pair_count": int(alias_group.get("pending_pair_count") or 0),
            "same_person_pair_count": int(alias_group.get("same_person_pair_count") or 0),
            "distinct_pair_count": int(alias_group.get("distinct_pair_count") or 0),
            "report_pair_count": int(alias_group.get("report_pair_count") or 0),
            "misidentified_count": int(alias_group.get("misidentified_count") or 0),
            "all_pairs_marked_same_person": bool(alias_group.get("all_pairs_marked_same_person")),
            "has_distinct_review": bool(alias_group.get("has_distinct_review")),
            "members": [
                {
                    "cluster_id": member.get("cluster_id"),
                    "name": member.get("name"),
                    "face_count": int(member.get("face_count") or 0),
                    "versioned_label": bool(member.get("versioned_label")),
                    "multi_person_label": bool(member.get("multi_person_label")),
                }
                for member in members
                if isinstance(member, dict)
            ],
        }
    }


def _matching_alias_group(
    left_id: int | None,
    right_id: int | None,
    alias_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    if left_id is None or right_id is None:
        return {}
    target_pair = {left_id, right_id}
    for group in alias_groups:
        pairs = group.get("pairs") if isinstance(group.get("pairs"), list) else []
        for pair in pairs:
            if not isinstance(pair, dict):
                continue
            pair_ids = {_int_or_none(pair.get("left_cluster_id")), _int_or_none(pair.get("right_cluster_id"))}
            if pair_ids == target_pair:
                return group
    return {}


def _label_hygiene_payload(readiness: dict[str, Any], *, cluster_context: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    confusions = readiness.get("confusions") if isinstance(readiness.get("confusions"), dict) else {}
    summary = confusions.get("summary") if isinstance(confusions.get("summary"), dict) else {}
    items = confusions.get("top_items") if isinstance(confusions.get("top_items"), list) else []
    groups = label_alias_groups(
        [_enriched_confusion_item(item, cluster_context or {}) for item in items if isinstance(item, dict)],
        limit=8,
    )
    member_count = sum(int(group.get("member_count") or 0) for group in groups)
    return {
        "possible_label_alias": int(summary.get("possible_label_alias") or 0),
        "label_quality_issue": int(summary.get("label_quality_issue") or 0),
        "group_count": len(groups),
        "member_count": member_count,
        "alias_groups": groups,
    }


def _top_confusions(
    readiness: dict[str, Any],
    limit: int,
    *,
    cluster_context: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    confusions = readiness.get("confusions") if isinstance(readiness.get("confusions"), dict) else {}
    items = confusions.get("top_items") if isinstance(confusions.get("top_items"), list) else []
    result = []
    context = cluster_context or {}
    for item in sorted((item for item in items if isinstance(item, dict)), key=confusion_priority_key):
        if not isinstance(item, dict):
            continue
        left = item.get("left") if isinstance(item.get("left"), dict) else {}
        right = item.get("right") if isinstance(item.get("right"), dict) else {}
        suggestion = item.get("suggestion") if isinstance(item.get("suggestion"), dict) else {}
        left_payload = _confusion_side_payload(left, context)
        right_payload = _confusion_side_payload(right, context)
        if not _active_confusion_side(left_payload) or not _active_confusion_side(right_payload):
            continue
        result.append(
            {
                "left": left_payload,
                "right": right_payload,
                "risk": item.get("risk"),
                "similarity": item.get("similarity"),
                "source": item.get("source"),
                "report_kind": item.get("report_kind"),
                "report_name": item.get("report_name"),
                "misidentified_count": int(item.get("misidentified_count") or suggestion.get("report_misidentified_count") or 0),
                "review_priority": confusion_review_priority(item),
                "suggestion": {
                    "code": suggestion.get("code"),
                    "label": suggestion.get("label"),
                    "action_hint": suggestion.get("action_hint"),
                    "report_misidentified_count": suggestion.get("report_misidentified_count"),
                },
            }
        )
        if len(result) >= limit:
            break
    return result


def _confusion_cluster_context(db: Any, readiness: dict[str, Any]) -> dict[int, dict[str, Any]]:
    confusions = readiness.get("confusions") if isinstance(readiness.get("confusions"), dict) else {}
    items = confusions.get("top_items") if isinstance(confusions.get("top_items"), list) else []
    cluster_ids: set[int] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        for side_key in ("left", "right"):
            side = item.get(side_key)
            if not isinstance(side, dict):
                continue
            cluster_id = _int_or_none(side.get("cluster_id"))
            if cluster_id is not None:
                cluster_ids.add(cluster_id)
    try:
        return cluster_context_by_ids(db, cluster_ids, samples_per_cluster=0)
    except Exception:
        return {}


def _enriched_confusion_item(item: dict[str, Any], cluster_context: dict[int, dict[str, Any]]) -> dict[str, Any]:
    result = dict(item)
    for side_key in ("left", "right"):
        side = item.get(side_key)
        if isinstance(side, dict):
            result[side_key] = _confusion_side_payload(side, cluster_context)
    return result


def _confusion_side_payload(side: dict[str, Any], cluster_context: dict[int, dict[str, Any]]) -> dict[str, Any]:
    cluster_id = _int_or_none(side.get("cluster_id"))
    context = cluster_context.get(cluster_id or -1, {})
    source_face_count = _int_or_none(side.get("face_count"))
    source_sample_count = _int_or_none(side.get("sample_count"))
    local_face_count = _int_or_none(context.get("face_count"))
    face_count = local_face_count if local_face_count is not None else source_face_count
    payload = {
        "cluster_id": cluster_id if cluster_id is not None else side.get("cluster_id"),
        "name": side.get("name") or context.get("name"),
        "review_status": side.get("review_status") or context.get("review_status"),
        "face_count": int(face_count or 0),
        "image_count": int(context.get("image_count") or side.get("image_count") or 0),
        "video_count": int(context.get("video_count") or side.get("video_count") or 0),
        "cover_url": context.get("cover_url") or side.get("cover_url"),
    }
    if source_face_count is not None and source_face_count != payload["face_count"]:
        payload["source_face_count"] = source_face_count
    if source_sample_count is not None:
        payload["source_sample_count"] = source_sample_count
    for key in ("prototype_id", "prototype_sample_count", "prototype_avg_quality", "prototype_source_run_id"):
        if side.get(key) is not None:
            payload[key] = side.get(key)
    return payload


def _active_confusion_side(side: dict[str, Any]) -> bool:
    return any(
        int(side.get(field) or 0) > 0
        for field in ("face_count", "image_count", "video_count")
    ) or bool(side.get("cover_url"))


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _cluster_url(cluster_id: int | None) -> str | None:
    if cluster_id is None:
        return None
    return f"/?cluster={cluster_id}&quality=all"


def _confusion_review_url(cluster_id: int | None) -> str:
    if cluster_id is None:
        return "/?open=confusions"
    return f"/?open=confusions&cluster={cluster_id}&quality=all"


def _strict_holdout_payload(repair_plan: list[Any]) -> dict[str, Any]:
    for item in repair_plan:
        if not isinstance(item, dict) or item.get("code") != "strict_holdout_source":
            continue
        evidence = item.get("evidence") if isinstance(item.get("evidence"), dict) else {}
        return {
            "required": True,
            "holdout_manifest": evidence.get("holdout_manifest"),
            "recommended_training_root": evidence.get("recommended_training_root"),
            "strict_candidates": evidence.get("strict_candidates"),
        }
    return {"required": False}


def _recommended_commands(repair_plan: list[Any], evaluation: dict[str, Any], calibration: dict[str, Any]) -> list[str]:
    commands = [
        "face_model.bat readiness",
        "face_model.bat quality-plan",
        "face_model.bat validate-confusion-reviews",
        "face_model.bat review-todo",
        "face_model.bat review-todo --export",
        "face_model.bat review-todo-exports",
        "face_model.bat review-progress",
        "face_model.bat review-progress --export",
        "face_model.bat review-progress-exports",
        "face_model.bat repair-queue-preview",
    ]
    strict = _strict_holdout_payload(repair_plan)
    holdout = str(strict.get("holdout_manifest") or "").strip()
    root = str(strict.get("recommended_training_root") or "").strip()
    if holdout and root:
        commands.extend(
            [
                f'train_faces.bat "{root}" --preflight --max-files 30 --exclude-holdout-manifest "{holdout}"',
                f'train_faces.bat "{root}" --max-files 30 --progress-interval 1 --no-export-index --no-apply-labels --exclude-holdout-manifest "{holdout}"',
                f'train_faces.bat "{root}" --exclude-holdout-manifest "{holdout}"',
            ]
        )
    elif holdout:
        commands.append(f'face_model.bat evaluate --holdout-manifest "{holdout}"')
    report_root = str(evaluation.get("evaluation_root") or calibration.get("evaluation_root") or "").strip()
    if holdout and report_root:
        commands.append(f'face_model.bat evaluate --input "{report_root}" --holdout-manifest "{holdout}"')
    return commands
