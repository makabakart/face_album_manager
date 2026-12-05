from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR
from app.services.confusion_review_decisions import validate_confusion_review_consistency
from app.services.cluster_context import cluster_context_by_ids
from app.services.face_confusion_suggestions import annotate_confusion_suggestions
from app.services.face_index import (
    INDEX_FILE,
    MANIFEST_FILE,
    model_version_evidence_reports,
    model_version_evidence_state,
    prototype_confusions,
    report_isolation_issue,
    restore_face_index_version,
    training_run_source_stats,
)
from app.services.lightweight_classifier import classifier_status


READINESS_ACTION_PRIORITY = {
    "validate_confusion_reviews": 5,
    "resolve_confusion_review_consistency": 5,
    "restore_baseline": 8,
    "review_confusions": 10,
    "review_comparison": 15,
    "export_index": 20,
    "improve_training_samples": 25,
    "run_evaluation": 30,
    "rerun_evaluation": 30,
    "run_calibration": 40,
    "rerun_calibration": 40,
    "train_classifier": 50,
}

READINESS_CONFUSION_VISIBLE_LIMIT = 24


def build_face_model_status(db: Any, index_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    stats = _face_model_source_stats(db)
    classifier = classifier_status(index_dir)
    manifest_path = index_dir / MANIFEST_FILE
    index_path = index_dir / INDEX_FILE
    if not manifest_path.exists() or not index_path.exists():
        reason = _face_model_stale_reason(False, {}, stats)
        return {
            "exists": False,
            "person_count": 0,
            "vector_dim": 512,
            "index_path": str(index_path),
            "manifest_path": str(manifest_path),
            "classifier": classifier,
            "needs_update": True,
            "stale_reason": reason,
            **stats,
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    manifest_source_stats = _face_model_manifest_source_stats(db, manifest, stats)
    reason = _face_model_stale_reason(True, manifest, stats, manifest_source_stats)
    return {
        "exists": True,
        "created_at": manifest.get("created_at"),
        "version": manifest.get("version"),
        "model_version": manifest.get("model_version"),
        "model_type": manifest.get("model_type", "single_centroid"),
        "source_mode": manifest.get("source_mode", "database"),
        "source_run_id": manifest.get("source_run_id"),
        "person_count": int(manifest.get("person_count") or 0),
        "prototype_count": int(manifest.get("prototype_count") or manifest.get("person_count") or 0),
        "source_person_count": int(manifest.get("source_person_count", manifest.get("person_count")) or 0),
        "source_face_count": int(manifest.get("source_face_count") or 0),
        "source_latest_updated_at": manifest.get("source_latest_updated_at"),
        "index_source_stats": manifest_source_stats,
        "vector_dim": int(manifest.get("vector_dim") or 512),
        "threshold": manifest.get("default_threshold", manifest.get("threshold")),
        "margin": manifest.get("default_margin"),
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "version_dir": manifest.get("version_dir"),
        "classifier": classifier,
        "index_size": index_path.stat().st_size,
        "manifest_size": manifest_path.stat().st_size,
        "needs_update": bool(reason),
        "stale_reason": reason,
        **stats,
    }


def build_face_model_readiness(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
) -> dict[str, Any]:
    status = build_face_model_status(db, index_dir=index_dir)
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []

    if not status.get("exists"):
        blockers.append(
            _readiness_item(
                "missing_index",
                "尚未生成私人特征索引",
                "先从已确认人物或训练批次导出 prototype 索引。",
            )
        )
        actions.append(_readiness_item("export_index", "生成特征索引", "使用当前本地训练结果生成可版本化模型。"))
    elif status.get("needs_update"):
        blockers.append(
            _readiness_item(
                "stale_index",
                "私人特征索引需要更新",
                status.get("stale_reason") or "数据库标签、归类或来源样本已变化。",
            )
        )
        actions.append(_readiness_item("export_index", "更新特征索引", "更新后再运行评估报告。"))

    classifier = status.get("classifier") if isinstance(status.get("classifier"), dict) else {}
    if classifier.get("exists") and not classifier.get("usable"):
        reason = classifier.get("compatibility_reason") or "not_usable"
        warnings.append(_readiness_item("stale_classifier", "轻量分类器需要重训", f"当前分类器不匹配此索引：{reason}。"))
        actions.append(_readiness_item("train_classifier", "重训轻量分类器", "使用当前 512 维 embedding 和当前模型版本重新导出。"))

    model_version = str(status.get("model_version") or "")
    review_consistency = validate_confusion_review_consistency(db, current_model_version=model_version)
    review_consistency_conflicts = int(review_consistency.get("consistency_conflict_count") or 0)
    if review_consistency_conflicts:
        blockers.append(
            _readiness_item(
                "confusion_review_consistency_conflict",
                "Conflicting face-confusion review records",
                (
                    f"Local face_confusion_review contains {review_consistency_conflicts} "
                    "same_person/distinct consistency conflict(s). Resolve them before trusting "
                    "private-model quality gates or automatic classification."
                ),
                consistency_conflict_count=review_consistency_conflicts,
            )
        )
        actions.append(
            _readiness_item(
                "validate_confusion_reviews",
                "Validate review consistency",
                "Run face_model.bat validate-confusion-reviews, then clear or correct the conflicting local review rows.",
            )
        )
    confusions: dict[str, Any] = {"summary": {"count": 0, "high": 0, "medium": 0, "low": 0}, "items": []}
    if status.get("exists"):
        try:
            confusions = prototype_confusions(index_dir, limit=200, min_similarity=0.82)
            confusions = _filter_inactive_confusions(
                db,
                confusions,
                visible_limit=READINESS_CONFUSION_VISIBLE_LIMIT,
            )
            confusions = _filter_reviewed_confusions(
                db,
                confusions,
                model_version=model_version,
                visible_limit=READINESS_CONFUSION_VISIBLE_LIMIT,
            )
            confusions = _merge_report_confusions(
                db,
                confusions,
                model_version=model_version,
                export_dir=export_dir,
                visible_limit=READINESS_CONFUSION_VISIBLE_LIMIT,
            )
            confusions = _filter_inactive_confusions(
                db,
                confusions,
                visible_limit=READINESS_CONFUSION_VISIBLE_LIMIT,
            )
            confusions = annotate_confusion_suggestions(confusions)
        except FileNotFoundError:
            confusions = {"summary": {"count": 0, "high": 0, "medium": 0, "low": 0}, "items": []}

    confusion_summary = confusions.get("summary", {}) if isinstance(confusions, dict) else {}
    high_confusions = int(confusion_summary.get("high") or 0)
    confusion_count = int(confusion_summary.get("count") or 0)
    if high_confusions:
        blockers.append(
            _readiness_item(
                "high_confusions",
                f"{high_confusions} 组高风险易混淆人物",
                "先在复核弹窗中打开两边人物，确认后合并重复人物或补充样本。",
            )
        )
        actions.append(_readiness_item("review_confusions", "复核易混淆人物", f"当前共 {confusion_count} 组风险。"))
    elif confusion_count:
        warnings.append(_readiness_item("medium_confusions", f"{confusion_count} 组易混淆人物", "建议在全量自动归类前复核。"))

    latest_evaluation = _latest_evaluation_report_summary(export_dir, model_version=model_version, index_dir=index_dir)
    latest_calibration = _latest_calibration_report_summary(export_dir, model_version=model_version, index_dir=index_dir)
    latest_comparison = _latest_evaluation_comparison_summary(export_dir)
    _apply_comparison_readiness(
        comparison=latest_comparison,
        model_version=model_version,
        index_dir=index_dir,
        blockers=blockers,
        warnings=warnings,
        actions=actions,
    )
    _apply_report_readiness(
        report=latest_evaluation,
        model_version=model_version,
        report_kind="evaluation",
        report_label="评估报告",
        open_confusion_count=confusion_count,
        blockers=blockers,
        warnings=warnings,
        actions=actions,
        required=True,
    )
    _apply_report_isolation_readiness(
        report=latest_evaluation,
        model_version=model_version,
        report_kind="evaluation",
        report_label="评估报告",
        blockers=blockers,
        actions=actions,
    )
    _apply_report_readiness(
        report=latest_calibration,
        model_version=model_version,
        report_kind="calibration",
        report_label="校准报告",
        open_confusion_count=confusion_count,
        blockers=blockers,
        warnings=warnings,
        actions=actions,
        required=False,
    )
    _apply_report_isolation_readiness(
        report=latest_calibration,
        model_version=model_version,
        report_kind="calibration",
        report_label="校准报告",
        blockers=blockers,
        actions=actions,
    )

    source_run = _read_current_face_index_source_run(index_dir)
    post_source_runs = source_run.get("post_source_label_runs", []) if isinstance(source_run, dict) else []
    if isinstance(post_source_runs, list) and post_source_runs:
        warnings.append(
            _readiness_item(
                "post_source_training_runs",
                f"模型来源之后还有 {len(post_source_runs)} 次标注训练",
                "建议确认这些训练是否应并入下一版索引。",
            )
        )

    ordered_actions = _order_readiness_actions(actions)
    repair_plan = _build_repair_plan(
        status=status,
        blockers=blockers,
        warnings=warnings,
        actions=ordered_actions,
        confusions=confusions,
        latest_evaluation=latest_evaluation,
        latest_calibration=latest_calibration,
        review_consistency=review_consistency,
        index_dir=index_dir,
        export_dir=export_dir,
    )
    primary_action = _readiness_primary_action(ordered_actions)
    if blockers:
        state = "needs_review"
        if primary_action and primary_action.get("code") == "improve_training_samples":
            label = "需要改进"
        else:
            label = "需要复核"
    elif warnings:
        state = "watch"
        label = "可用但需观察"
    else:
        state = "ready"
        label = "可用于本地识别"

    return {
        "state": state,
        "label": label,
        "blocker_count": len(blockers),
        "warning_count": len(warnings),
        "action_count": len(ordered_actions),
        "blockers": blockers,
        "warnings": warnings,
        "actions": ordered_actions,
        "primary_action": primary_action,
        "repair_plan": repair_plan,
        "model": {
            "exists": bool(status.get("exists")),
            "model_version": model_version or None,
            "model_type": status.get("model_type"),
            "needs_update": bool(status.get("needs_update")),
            "stale_reason": status.get("stale_reason"),
            "person_count": status.get("person_count"),
            "prototype_count": status.get("prototype_count"),
            "source_mode": status.get("source_mode"),
            "source_run_id": status.get("source_run_id"),
        },
        "confusions": {
            "summary": confusion_summary,
            "top_items": confusions.get("items", [])[:READINESS_CONFUSION_VISIBLE_LIMIT] if isinstance(confusions, dict) else [],
        },
        "confusion_review_consistency": review_consistency,
        "reports": {
            "evaluation": latest_evaluation,
            "calibration": latest_calibration,
            "comparison": latest_comparison,
        },
    }


def _face_model_source_stats(db: Any) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute(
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
    return {
        "db_face_count": int(row["face_count"] or 0),
        "db_person_count": int(row["person_count"] or 0),
        "db_latest_updated_at": row["latest_updated_at"],
    }


def _face_model_manifest_source_stats(db: Any, manifest: dict[str, Any], db_stats: dict[str, Any]) -> dict[str, Any]:
    source_mode = str(manifest.get("source_mode") or "database")
    if source_mode != "training-run":
        return {
            "source_mode": "database",
            "face_count": int(db_stats["db_face_count"] or 0),
            "person_count": int(db_stats["db_person_count"] or 0),
            "latest_updated_at": db_stats.get("db_latest_updated_at"),
        }

    source_run_id = str(manifest.get("source_run_id") or "").strip()
    if not source_run_id:
        return {"source_mode": "training-run", "missing": True, "reason": "missing_source_run_id"}

    with db.connect() as conn:
        run = conn.execute("SELECT id FROM training_run WHERE id = ?", (source_run_id,)).fetchone()
        if run is None:
            return {"source_mode": "training-run", "missing": True, "reason": "source_run_not_found", "source_run_id": source_run_id}
        stats = training_run_source_stats(conn, source_run_id)
    return {
        "source_mode": "training-run",
        "source_run_id": source_run_id,
        "face_count": int(stats["face_count"] or 0),
        "person_count": int(stats["person_count"] or 0),
        "latest_updated_at": stats["latest_updated_at"],
    }


def _face_model_stale_reason(
    exists: bool,
    manifest: dict[str, Any],
    stats: dict[str, Any],
    manifest_source_stats: dict[str, Any] | None = None,
) -> str:
    if not exists:
        return "尚未生成特征索引"
    source_mode = str(manifest.get("source_mode") or "database")
    if source_mode == "training-run":
        source_stats = manifest_source_stats or {}
        if source_stats.get("missing"):
            return "模型来源训练记录不存在"
        source_person_count = manifest.get("source_person_count", manifest.get("person_count"))
        if int(source_person_count or 0) != int(source_stats.get("person_count") or 0):
            return "来源训练样本人物数量已变化"
        if int(manifest.get("source_face_count") or 0) != int(source_stats.get("face_count") or 0):
            return "来源训练样本人脸数量已变化"
        if manifest.get("source_latest_updated_at") != source_stats.get("latest_updated_at"):
            return "来源训练样本已变化"
        return ""
    source_person_count = manifest.get("source_person_count", manifest.get("person_count"))
    if int(source_person_count or 0) != int(stats["db_person_count"] or 0):
        return "人物数量已变化"
    if int(manifest.get("source_face_count") or 0) != int(stats["db_face_count"] or 0):
        return "已归类人脸数量已变化"
    if manifest.get("source_latest_updated_at") != stats.get("db_latest_updated_at"):
        return "人物名称、确认状态或归类修正已变化"
    return ""


def _readiness_item(code: str, title: str, detail: str = "", **extra: Any) -> dict[str, Any]:
    return {"code": code, "title": title, "detail": detail, **extra}


def _order_readiness_actions(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(actions):
        code = str(item.get("code") or "")
        if code in seen:
            continue
        seen.add(code)
        unique.append((index, item))
    unique.sort(key=lambda pair: (READINESS_ACTION_PRIORITY.get(str(pair[1].get("code") or ""), 999), pair[0]))
    return [item for _, item in unique]


def _readiness_primary_action(actions: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not actions:
        return None
    action = dict(actions[0])
    code = str(action.get("code") or action.get("action_code") or "").strip()
    if not code:
        return None
    return {
        **action,
        "source": "readiness",
        "code": code,
        "action_code": code,
        "action_label": action.get("title") or action.get("action_label") or code,
        "write_kind": "read_only",
        "will_write_database": False,
        "will_create_backup": False,
        "original_media_untouched": True,
    }


def _build_repair_plan(
    *,
    status: dict[str, Any],
    blockers: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    confusions: dict[str, Any],
    latest_evaluation: dict[str, Any] | None,
    latest_calibration: dict[str, Any] | None,
    review_consistency: dict[str, Any] | None,
    index_dir: Path,
    export_dir: Path,
) -> list[dict[str, Any]]:
    blocker_codes = {str(item.get("code") or "") for item in blockers}
    warning_codes = {str(item.get("code") or "") for item in warnings}
    action_codes = {str(item.get("code") or "") for item in actions}
    summary = confusions.get("summary", {}) if isinstance(confusions, dict) else {}
    holdout_manifest = _latest_holdout_manifest_path(latest_evaluation, latest_calibration)
    recommended_training_root = _latest_training_root(latest_evaluation, latest_calibration)
    strict_candidate_summary = _strict_holdout_source_candidate_summary(
        index_dir=index_dir,
        export_dir=export_dir,
        holdout_manifest=holdout_manifest,
        current_model_version=str(status.get("model_version") or ""),
    )
    plan: list[dict[str, Any]] = []
    review_consistency = review_consistency if isinstance(review_consistency, dict) else {}
    consistency_conflict_count = int(review_consistency.get("consistency_conflict_count") or 0)
    if consistency_conflict_count:
        conflicts = review_consistency.get("consistency_conflicts") if isinstance(review_consistency.get("consistency_conflicts"), list) else []
        first_conflict = conflicts[0] if conflicts and isinstance(conflicts[0], dict) else {}
        plan.append(
            _repair_step(
                "resolve_confusion_review_consistency",
                "Resolve conflicting review records",
                (
                    f"Local face_confusion_review contains {consistency_conflict_count} "
                    "same_person/distinct contradiction(s). Run the read-only consistency check, "
                    "then clear or correct the conflicting review decision before continuing."
                ),
                state="current",
                action_code="validate_confusion_reviews",
                evidence={
                    "current_model_version": review_consistency.get("current_model_version"),
                    "review_row_count": review_consistency.get("review_row_count"),
                    "consistency_conflict_count": consistency_conflict_count,
                    "first_conflict": first_conflict,
                    "recommended_command": "face_model.bat validate-confusion-reviews",
                },
            )
        )

    if ("high_confusions" in blocker_codes or "review_confusions" in action_codes) and int(summary.get("count") or 0) > 0:
        count = int(summary.get("count") or 0)
        high = int(summary.get("high") or 0)
        report_count = int(summary.get("report_count") or 0)
        possible_alias = int(summary.get("possible_label_alias") or 0)
        label_issue = int(summary.get("label_quality_issue") or 0)
        likely_same = int(summary.get("likely_same_person") or 0)
        reviewed_same = int(summary.get("reviewed_same_person") or 0)
        pieces = [f"{count} 组风险", f"{high} 组高风险"]
        if report_count:
            pieces.append(f"{report_count} 组来自评估/校准报告")
        if possible_alias:
            pieces.append(f"{possible_alias} 组疑似标签别名")
        if label_issue:
            pieces.append(f"{label_issue} 组标签质量提示")
        if likely_same:
            pieces.append(f"{likely_same} 组疑似重复人物")
        if reviewed_same:
            pieces.append(f"{reviewed_same} 组已标记同一人待合并")
        plan.append(
            _repair_step(
                "review_confusions",
                "先复核高风险人物",
                "；".join(pieces) + "。重复人物请合并，确实不同的人请标记为不同人。",
                state="current" if high else "todo",
                action_code="review_confusions",
                evidence={
                    "count": count,
                    "high": high,
                    "report_count": report_count,
                    "possible_label_alias": possible_alias,
                    "label_quality_issue": label_issue,
                    "likely_same_person": likely_same,
                    "reviewed_same_person": reviewed_same,
                },
            )
        )

    if "improve_training_samples" in action_codes:
        evaluation_summary = latest_evaluation.get("summary", {}) if latest_evaluation else {}
        calibration_recommended = latest_calibration.get("recommended", {}) if latest_calibration else {}
        plan.append(
            _repair_step(
                "improve_training_samples",
                "改进样本或模型策略后重评",
                (
                    "当前没有未处理的易混淆人物，但评估/校准质量门仍不安全。"
                    "下一步应补充相关人物样本、清理训练文件夹标签，或调整 prototype/阈值策略后重新导出并评估。"
                ),
                state="current",
                action_code=None,
                evidence={
                    "open_confusion_count": int(summary.get("count") or 0),
                    "evaluation_report": latest_evaluation.get("name") if latest_evaluation else None,
                    "evaluation_wrong": evaluation_summary.get("wrong") if isinstance(evaluation_summary, dict) else None,
                    "evaluation_unknown": evaluation_summary.get("unknown") if isinstance(evaluation_summary, dict) else None,
                    "calibration_report": latest_calibration.get("name") if latest_calibration else None,
                    "calibration_wrong": calibration_recommended.get("wrong")
                    if isinstance(calibration_recommended, dict)
                    else None,
                    "calibration_unknown": calibration_recommended.get("unknown")
                    if isinstance(calibration_recommended, dict)
                    else None,
                },
            )
        )

    if "stale_index" in blocker_codes or bool(status.get("needs_update")):
        plan.append(
            _repair_step(
                "export_index",
                "复核后更新特征索引",
                str(status.get("stale_reason") or "人物标签、训练样本或归类结果已变化。"),
                state="todo",
                action_code="export_index",
                evidence={
                    "model_version": status.get("model_version"),
                    "source_run_id": status.get("source_run_id"),
                    "person_count": status.get("person_count"),
                    "prototype_count": status.get("prototype_count"),
                },
            )
        )

    if "evaluation_not_isolated" in blocker_codes or "calibration_not_isolated" in blocker_codes:
        candidate_count = int(strict_candidate_summary.get("count") or 0)
        candidates = strict_candidate_summary.get("items") if isinstance(strict_candidate_summary.get("items"), list) else []
        candidate_detail = ""
        if candidate_count:
            best = candidates[0] if candidates else {}
            gate = str(best.get("quality_gate") or "unknown")
            version = str(best.get("model_version") or "")
            verdict = str(best.get("comparison_verdict") or "")
            verdict_text = f"，最近比较 {verdict}" if verdict else ""
            recommendation = "不建议直接恢复" if best.get("evidence_blocking") else "可作为恢复候选"
            candidate_detail = f" 已找到 {candidate_count} 个排除当前 holdout 的历史/候选版本，最佳候选 {version} 的质量门为 {gate}{verdict_text}，{recommendation}。"
        else:
            candidate_detail = " 暂未找到已排除当前 holdout 的历史/候选版本。"
        retrain_detail = f" 建议在训练面板使用 {recommended_training_root} 并排除当前 holdout 先跑预检。" if recommended_training_root else ""
        plan.append(
            _repair_step(
                "strict_holdout_source",
                "重建隔离评估证据链",
                "当前模型来源没有排除最新 holdout。只重跑评估或校准不会解除这个阻断，需要用同一份 holdout 排除训练后再导出索引，或切换到已排除该 holdout 的模型版本后再评估。"
                + candidate_detail
                + retrain_detail,
                state="blocked",
                action_code="export_index" if "export_index" in action_codes else None,
                evidence={
                    "evaluation_report": latest_evaluation.get("name") if latest_evaluation else None,
                    "calibration_report": latest_calibration.get("name") if latest_calibration else None,
                    "holdout_manifest": holdout_manifest,
                    "recommended_training_root": recommended_training_root,
                    "strict_candidates": strict_candidate_summary,
                },
            )
        )
    elif any(code in blocker_codes for code in {"missing_evaluation", "stale_evaluation", "evaluation_unsafe", "evaluation_needs_review"}):
        plan.append(
            _repair_step(
                "run_evaluation",
                "生成当前索引评估报告",
                "用固定 holdout 验证新索引，重点看误识别率、unknown 率和混淆人物对。",
                state="todo",
                action_code="run_evaluation" if "run_evaluation" in action_codes or "rerun_evaluation" in action_codes else None,
                evidence={"report": latest_evaluation.get("name") if latest_evaluation else None},
            )
        )

    calibration_gate = ""
    if latest_calibration and isinstance(latest_calibration.get("quality_gate"), dict):
        calibration_gate = str(latest_calibration["quality_gate"].get("status") or "")
    if calibration_gate in {"unsafe", "needs_review"} or "calibration_unsafe" in blocker_codes:
        recommended = latest_calibration.get("recommended", {}) if latest_calibration else {}
        hard_negative_candidate = (
            latest_calibration.get("hard_negative_candidate", {}) if latest_calibration else {}
        )
        calibration_detail = (
            "校准可以降低 unknown，但仍存在误识别。先复核混淆人物，重新导出索引并通过隔离评估后再考虑应用。"
        )
        if int(summary.get("count") or 0) <= 0:
            calibration_detail = (
                "校准可以降低 unknown，但仍存在误识别。当前没有未处理混淆项，先改进训练样本、标签或模型策略，"
                "重新导出索引并通过隔离评估后再考虑应用。"
            )
        if isinstance(hard_negative_candidate, dict) and hard_negative_candidate:
            candidate_wrong = int(hard_negative_candidate.get("wrong") or 0)
            candidate_unknown_rate = float(hard_negative_candidate.get("unknown_rate") or 0.0)
            calibration_detail += (
                f" hard negative 个人阈值候选可将误识别降至 {candidate_wrong}，"
                f"unknown 约 {candidate_unknown_rate:.1%}，可作为下一轮导出前的候选策略。"
            )
        plan.append(
            _repair_step(
                "hold_calibration",
                "暂不应用校准阈值",
                calibration_detail,
                state="blocked",
                action_code=None,
                evidence={
                    "threshold": recommended.get("threshold") if isinstance(recommended, dict) else None,
                    "margin": recommended.get("margin") if isinstance(recommended, dict) else None,
                    "accuracy": recommended.get("accuracy") if isinstance(recommended, dict) else None,
                    "misidentify_rate": recommended.get("misidentify_rate") if isinstance(recommended, dict) else None,
                    "hard_negative_candidate": hard_negative_candidate if isinstance(hard_negative_candidate, dict) else None,
                },
            )
        )
    elif "stale_calibration" in warning_codes or "run_calibration" in action_codes or "rerun_calibration" in action_codes:
        plan.append(
            _repair_step(
                "run_calibration",
                "评估通过后再校准阈值",
                "校准报告只生成建议，不会自动改变生产索引；应用前仍会检查质量门。",
                state="todo",
                action_code="run_calibration" if "run_calibration" in action_codes or "rerun_calibration" in action_codes else None,
                evidence={"report": latest_calibration.get("name") if latest_calibration else None},
            )
        )

    for index, item in enumerate(plan, start=1):
        item["step"] = index
    return plan


def _repair_step(
    code: str,
    title: str,
    detail: str,
    *,
    state: str,
    action_code: str | None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "state": state,
        "title": title,
        "detail": detail,
        "action_code": action_code,
        "evidence": evidence or {},
    }


def _latest_holdout_manifest_path(*reports: dict[str, Any] | None) -> str:
    for report in reports:
        if not isinstance(report, dict):
            continue
        holdout = report.get("holdout") if isinstance(report.get("holdout"), dict) else {}
        provenance = report.get("holdout_provenance") if isinstance(report.get("holdout_provenance"), dict) else {}
        for value in (holdout.get("manifest_path"), provenance.get("holdout_manifest")):
            text = str(value or "").strip()
            if text:
                return text
    return ""


def _latest_training_root(*reports: dict[str, Any] | None) -> str:
    for report in reports:
        if not isinstance(report, dict):
            continue
        values = [report.get("evaluation_root")]
        holdout = report.get("holdout") if isinstance(report.get("holdout"), dict) else {}
        values.append(holdout.get("source_root"))
        for value in values:
            text = str(value or "").strip()
            if text:
                return text
    return ""


def _strict_holdout_source_candidate_summary(
    *,
    index_dir: Path,
    export_dir: Path,
    holdout_manifest: str,
    current_model_version: str,
    limit: int = 3,
) -> dict[str, Any]:
    requested_holdout = str(holdout_manifest or "").strip()
    if not requested_holdout:
        return {"holdout_manifest": "", "count": 0, "items": []}

    candidates: list[dict[str, Any]] = []
    seen_versions: set[str] = set()
    for manifest_path, source_kind, candidate_index_dir, version_dir in _strict_candidate_manifest_sources(index_dir):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        model_version = str(manifest.get("model_version") or version_dir.name).strip()
        if not model_version or model_version in seen_versions:
            continue
        seen_versions.add(model_version)
        source_run = manifest.get("source_run") if isinstance(manifest.get("source_run"), dict) else {}
        source_config = source_run.get("config") if isinstance(source_run.get("config"), dict) else {}
        excluded_holdout = str(source_config.get("exclude_holdout_manifest") or source_run.get("exclude_holdout_manifest") or "").strip()
        excluded_count = int(source_config.get("excluded_holdout_files") or source_run.get("excluded_holdout_files") or 0)
        if not source_run.get("strict_holdout_source") or excluded_count <= 0:
            continue
        if not _same_local_path(excluded_holdout, requested_holdout):
            continue
        reports = model_version_evidence_reports(model_version, export_dir=export_dir)
        evidence_state = model_version_evidence_state(reports)
        evaluation = reports.get("evaluation") if isinstance(reports.get("evaluation"), dict) else {}
        evaluation_summary = evaluation.get("summary") if isinstance(evaluation.get("summary"), dict) else {}
        quality_gate = evaluation.get("quality_gate") if isinstance(evaluation.get("quality_gate"), dict) else {}
        provenance = evaluation.get("holdout_provenance") if isinstance(evaluation.get("holdout_provenance"), dict) else {}
        comparison = reports.get("comparison") if isinstance(reports.get("comparison"), dict) else {}
        candidates.append(
            {
                "model_version": model_version,
                "source": source_kind,
                "index_dir": str(candidate_index_dir),
                "version_dir": str(version_dir),
                "restore_available": source_kind in {"current_index", "installed_version"},
                "is_current": bool(model_version and current_model_version and model_version == current_model_version),
                "created_at": manifest.get("created_at"),
                "source_run_id": manifest.get("source_run_id"),
                "source_finished_at": source_run.get("finished_at"),
                "person_count": int(manifest.get("person_count") or 0),
                "prototype_count": int(manifest.get("prototype_count") or 0),
                "source_face_count": int(manifest.get("source_face_count") or 0),
                "excluded_holdout_manifest": excluded_holdout,
                "excluded_holdout_files": excluded_count,
                "evaluation_report": evaluation.get("name"),
                "strict_evaluation": bool(evaluation.get("evaluation_mode") == "holdout_manifest" and provenance.get("strict_holdout") is True),
                "quality_gate": quality_gate.get("status"),
                "accuracy": evaluation_summary.get("accuracy"),
                "unknown_rate": evaluation_summary.get("unknown_rate"),
                "misidentify_rate": evaluation_summary.get("misidentify_rate"),
                "evidence_state": evidence_state.get("state"),
                "evidence_label": evidence_state.get("label"),
                "evidence_blocking": bool(evidence_state.get("blocking")),
                "comparison_report": comparison.get("name"),
                "comparison_role": comparison.get("role"),
                "comparison_verdict": comparison.get("verdict"),
            }
        )

    candidates.sort(key=_strict_candidate_sort_key)
    return {
        "holdout_manifest": requested_holdout,
        "count": len(candidates),
        "items": candidates[: max(1, int(limit))],
    }


def _strict_candidate_manifest_sources(index_dir: Path) -> list[tuple[Path, str, Path, Path]]:
    sources: list[tuple[Path, str, Path, Path]] = []
    current_manifest = index_dir / MANIFEST_FILE
    if current_manifest.exists():
        sources.append((current_manifest, "current_index", index_dir, index_dir))

    versions_root = index_dir / "versions"
    if versions_root.exists():
        for version_dir in versions_root.iterdir():
            if version_dir.is_dir():
                manifest_path = version_dir / MANIFEST_FILE
                if manifest_path.exists():
                    sources.append((manifest_path, "installed_version", index_dir, version_dir))

    candidates_root = index_dir.parent / "face_model_candidates"
    if candidates_root.exists():
        for candidate_dir in candidates_root.iterdir():
            if not candidate_dir.is_dir():
                continue
            manifest_path = candidate_dir / MANIFEST_FILE
            if not manifest_path.exists():
                continue
            version_text = ""
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                version_text = str(manifest.get("model_version") or "").strip()
            except Exception:
                pass
            version_dir = candidate_dir / "versions" / version_text if version_text else candidate_dir
            sources.append((manifest_path, "candidate_index", candidate_dir, version_dir))
    return sources


def _strict_candidate_sort_key(item: dict[str, Any]) -> tuple[int, int, float, float, float]:
    blocking_rank = 1 if item.get("evidence_blocking") else 0
    strict_rank = 0 if item.get("strict_evaluation") else 1
    try:
        accuracy = float(item.get("accuracy") or 0.0)
    except (TypeError, ValueError):
        accuracy = 0.0
    try:
        wrong = float(item.get("misidentify_rate") or 1.0)
    except (TypeError, ValueError):
        wrong = 1.0
    return (blocking_rank, strict_rank, -accuracy, wrong, -_iso_timestamp(item.get("created_at")))


def _iso_timestamp(value: Any) -> float:
    text = str(value or "").strip()
    if not text:
        return 0.0
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _same_local_path(left: str, right: str) -> bool:
    if not left or not right:
        return False
    try:
        return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except OSError:
        return Path(left).as_posix().lower() == Path(right).as_posix().lower()


def _filter_inactive_confusions(
    db: Any,
    confusions: dict[str, Any],
    *,
    visible_limit: int = 12,
) -> dict[str, Any]:
    items = [item for item in confusions.get("items", []) if isinstance(item, dict)]
    cluster_ids = _confusion_cluster_ids(items)
    if not items or not cluster_ids:
        return confusions
    try:
        cluster_context = cluster_context_by_ids(db, cluster_ids, samples_per_cluster=0)
    except Exception:
        return confusions

    filtered: list[dict[str, Any]] = []
    inactive_count = 0
    for item in items:
        left = item.get("left") if isinstance(item.get("left"), dict) else {}
        right = item.get("right") if isinstance(item.get("right"), dict) else {}
        left_payload = _current_confusion_side_payload(left, cluster_context)
        right_payload = _current_confusion_side_payload(right, cluster_context)
        if not _active_confusion_side(left_payload) or not _active_confusion_side(right_payload):
            inactive_count += 1
            continue
        filtered.append({**item, "left": left_payload, "right": right_payload})

    if inactive_count == 0:
        result = dict(confusions)
        result["items"] = filtered[: max(1, int(visible_limit))]
        return result

    original_summary = confusions.get("summary", {}) if isinstance(confusions.get("summary"), dict) else {}
    summary = _confusion_summary(filtered)
    summary["source_count"] = int(original_summary.get("source_count") or original_summary.get("count") or len(items))
    summary["inactive_cluster_pair_count"] = int(original_summary.get("inactive_cluster_pair_count") or 0) + inactive_count
    summary["reviewed_distinct"] = int(original_summary.get("reviewed_distinct") or 0)
    summary["reviewed_same_person"] = sum(
        1
        for item in filtered
        if bool(item.get("reviewed_same_person"))
        or (
            isinstance(item.get("review"), dict)
            and str(item.get("review", {}).get("decision") or "") == "same_person"
        )
    )
    summary["reviewed_report_misidentification"] = int(original_summary.get("reviewed_report_misidentification") or 0)
    report_count = sum(1 for item in filtered if _is_report_confusion_item(item))
    if report_count or "report_count" in original_summary:
        summary["report_count"] = report_count
        summary["prototype_count"] = max(0, len(filtered) - report_count)

    result = dict(confusions)
    result["items"] = filtered[: max(1, int(visible_limit))]
    result["summary"] = summary
    return result


def _confusion_cluster_ids(items: list[dict[str, Any]]) -> set[int]:
    cluster_ids: set[int] = set()
    for item in items:
        for side_key in ("left", "right"):
            side = item.get(side_key) if isinstance(item, dict) else None
            if not isinstance(side, dict):
                continue
            cluster_id = _int_or_none(side.get("cluster_id"))
            if cluster_id is not None:
                cluster_ids.add(cluster_id)
    return cluster_ids


def _current_confusion_side_payload(side: dict[str, Any], cluster_context: dict[int, dict[str, Any]]) -> dict[str, Any]:
    cluster_id = _int_or_none(side.get("cluster_id"))
    context = cluster_context.get(cluster_id or -1, {})
    source_face_count = _int_or_none(side.get("face_count"))
    local_face_count = _int_or_none(context.get("face_count"))
    face_count = local_face_count if local_face_count is not None else source_face_count
    payload = dict(side)
    payload.update(
        {
            "cluster_id": cluster_id if cluster_id is not None else side.get("cluster_id"),
            "name": context.get("name") or side.get("name"),
            "review_status": context.get("review_status") or side.get("review_status"),
            "face_count": int(face_count or 0),
            "image_count": int(context.get("image_count") or side.get("image_count") or 0),
            "video_count": int(context.get("video_count") or side.get("video_count") or 0),
            "cover_url": context.get("cover_url") or side.get("cover_url"),
            "current_cluster_present": bool(context),
        }
    )
    if source_face_count is not None and source_face_count != payload["face_count"]:
        payload["source_face_count"] = source_face_count
    return payload


def _active_confusion_side(side: dict[str, Any]) -> bool:
    if not side.get("current_cluster_present"):
        return False
    return any(
        int(side.get(field) or 0) > 0
        for field in ("face_count", "image_count", "video_count")
    ) or bool(side.get("cover_url"))


def _is_report_confusion_item(item: dict[str, Any]) -> bool:
    return str(item.get("source") or "") == "report" or int(item.get("misidentified_count") or 0) > 0


def _filter_reviewed_confusions(
    db: Any,
    confusions: dict[str, Any],
    *,
    model_version: str,
    visible_limit: int = 12,
) -> dict[str, Any]:
    items = [item for item in confusions.get("items", []) if isinstance(item, dict)]
    pairs = [pair for item in items if (pair := _confusion_item_pair(item)) is not None]
    if not pairs:
        return confusions
    try:
        reviews = db.face_confusion_reviews_for_pairs(pairs, model_version=model_version)
    except Exception:
        return confusions

    filtered: list[dict[str, Any]] = []
    reviewed_distinct = 0
    reviewed_same_person = 0
    for item in items:
        pair = _confusion_item_pair(item)
        review = reviews.get(pair) if pair else None
        if review and review.get("decision") == "distinct":
            reviewed_distinct += 1
            continue
        if review and review.get("decision") == "same_person":
            reviewed_same_person += 1
            item = dict(item)
            item["review"] = review
            item["reviewed_same_person"] = True
        filtered.append(item)

    summary = _confusion_summary(filtered)
    original_summary = confusions.get("summary", {}) if isinstance(confusions.get("summary"), dict) else {}
    summary["reviewed_distinct"] = reviewed_distinct
    summary["reviewed_same_person"] = reviewed_same_person
    summary["reviewed_report_misidentification"] = int(original_summary.get("reviewed_report_misidentification") or 0)
    summary["source_count"] = int(original_summary.get("count") or len(items))
    result = dict(confusions)
    result["items"] = filtered[: max(1, int(visible_limit))]
    result["summary"] = summary
    return result


def _merge_report_confusions(
    db: Any,
    confusions: dict[str, Any],
    *,
    model_version: str,
    export_dir: Path,
    visible_limit: int = 12,
) -> dict[str, Any]:
    items = [item for item in confusions.get("items", []) if isinstance(item, dict)]
    existing_pairs = {pair for item in items if (pair := _confusion_item_pair(item)) is not None}
    report_items = _latest_report_confusion_items(
        db,
        model_version=model_version,
        export_dir=export_dir,
        existing_pairs=existing_pairs,
        limit=visible_limit,
    )
    summary = confusions.get("summary", {}) if isinstance(confusions.get("summary"), dict) else {}
    reviewed_distinct = int(summary.get("reviewed_distinct") or 0)
    reviewed_same_person = int(summary.get("reviewed_same_person") or 0)
    reviewed_report_misidentification = int(summary.get("reviewed_report_misidentification") or 0)
    if report_items:
        report_pairs = [pair for item in report_items if (pair := _confusion_item_pair(item)) is not None]
        try:
            reviews = db.face_confusion_reviews_for_pairs(report_pairs, model_version=model_version)
        except Exception:
            reviews = {}
        filtered_report_items: list[dict[str, Any]] = []
        for item in report_items:
            pair = _confusion_item_pair(item)
            review = reviews.get(pair) if pair else None
            if review and review.get("decision") == "distinct":
                reviewed_distinct += 1
                reviewed_report_misidentification += 1
                continue
            if review and review.get("decision") == "same_person":
                reviewed_same_person += 1
                item = dict(item)
                item["review"] = review
                item["reviewed_same_person"] = True
            filtered_report_items.append(item)
        report_items = filtered_report_items
    if not report_items:
        result = dict(confusions)
        result_summary = dict(summary)
        result_summary.setdefault("prototype_count", int(summary.get("count") or len(items)))
        result_summary.setdefault("report_count", 0)
        result_summary["reviewed_distinct"] = reviewed_distinct
        result_summary["reviewed_same_person"] = reviewed_same_person
        result_summary["reviewed_report_misidentification"] = reviewed_report_misidentification
        result["summary"] = result_summary
        return result

    merged = items + report_items
    result_summary = _confusion_summary(merged)
    result_summary["prototype_count"] = int(summary.get("count") or len(items))
    result_summary["report_count"] = len(report_items)
    result_summary["reviewed_distinct"] = reviewed_distinct
    result_summary["reviewed_same_person"] = reviewed_same_person
    result_summary["reviewed_report_misidentification"] = reviewed_report_misidentification
    result_summary["source_count"] = int(summary.get("source_count") or summary.get("count") or len(items))
    result = dict(confusions)
    result["items"] = merged[: max(1, int(visible_limit))]
    result["summary"] = result_summary
    return result


def _latest_report_confusion_items(
    db: Any,
    *,
    model_version: str,
    export_dir: Path,
    existing_pairs: set[tuple[int, int]],
    limit: int,
) -> list[dict[str, Any]]:
    candidates = _latest_report_confusion_candidates(model_version=model_version, export_dir=export_dir)
    items: list[dict[str, Any]] = []
    seen = set(existing_pairs)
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
        report_kind = str(candidate.get("source") or "")
        source_label = "评估报告" if report_kind == "evaluation" else "校准报告"
        reason = f"{source_label}发现 {count} 次误识别"
        items.append(
            {
                "left": {
                    "cluster_id": int(left["id"]),
                    "name": left["name"],
                    "review_status": left["review_status"] if "review_status" in left.keys() else None,
                },
                "right": {
                    "cluster_id": int(right["id"]),
                    "name": right["name"],
                    "review_status": right["review_status"] if "review_status" in right.keys() else None,
                },
                "similarity": None,
                "expected_margin": None,
                "default_margin": None,
                "risk": "high",
                "reasons": [reason],
                "reason": reason,
                "source": "report",
                "report_kind": report_kind,
                "report_name": candidate.get("report_name"),
                "misidentified_count": count,
            }
        )
        if len(items) >= max(1, int(limit)):
            break
    return items


def _latest_report_confusion_candidates(*, model_version: str, export_dir: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    evaluation = _latest_report_data(_iter_evaluation_report_files(export_dir), model_version=model_version)
    if evaluation is not None:
        for item in evaluation.get("confusions", []) if isinstance(evaluation.get("confusions"), list) else []:
            if isinstance(item, dict):
                candidates.append({**item, "source": "evaluation", "report_name": evaluation.get("_report_name")})

    calibration = _latest_report_data(_iter_calibration_report_files(export_dir), model_version=model_version)
    if calibration is not None:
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
        if not isinstance(data, dict):
            continue
        report_version = str(data.get("index_model_version") or "").strip()
        if model_version and report_version and report_version != model_version:
            continue
        data["_report_name"] = path.name
        return data
    return None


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
        left_value = int(left_id)
        right_value = int(right_id)
    except (TypeError, ValueError):
        return None
    if left_value == right_value:
        return None
    return (left_value, right_value) if left_value < right_value else (right_value, left_value)


def _confusion_summary(items: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "count": len(items),
        "high": sum(1 for item in items if item.get("risk") == "high"),
        "medium": sum(1 for item in items if item.get("risk") == "medium"),
        "low": sum(1 for item in items if item.get("risk") == "low"),
    }


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _latest_evaluation_report_summary(
    export_dir: Path = EXPORT_DIR,
    *,
    model_version: str = "",
    index_dir: Path | None = None,
) -> dict[str, Any] | None:
    paths = sorted(_iter_evaluation_report_files(export_dir), key=lambda item: item.stat().st_mtime, reverse=True)
    return _latest_report_summary(
        paths,
        export_dir=export_dir,
        summary_builder=_evaluation_report_summary,
        model_version=model_version,
        index_dir=index_dir,
        include_ref=True,
    )


def _latest_calibration_report_summary(
    export_dir: Path = EXPORT_DIR,
    *,
    model_version: str = "",
    index_dir: Path | None = None,
) -> dict[str, Any] | None:
    paths = sorted(_iter_calibration_report_files(export_dir), key=lambda item: item.stat().st_mtime, reverse=True)
    return _latest_report_summary(
        paths,
        export_dir=export_dir,
        summary_builder=_calibration_report_summary,
        model_version=model_version,
        index_dir=index_dir,
        include_ref=False,
    )


def _latest_report_summary(
    paths: list[Path],
    *,
    export_dir: Path,
    summary_builder: Any,
    model_version: str,
    index_dir: Path | None,
    include_ref: bool,
) -> dict[str, Any] | None:
    if not paths:
        return None
    fallback: dict[str, Any] | None = None
    usable_fallback: dict[str, Any] | None = None
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            summary = summary_builder(data) if isinstance(data, dict) else {}
        except Exception:
            data = {}
            summary = {}
        usable_evidence = _report_has_usable_quality_evidence(data)
        payload = {
            "name": path.name,
            "path": str(path),
            "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
            "usable_evidence": usable_evidence,
            **summary,
        }
        if include_ref:
            payload["ref"] = _export_relative_ref(path, export_dir)
        if fallback is None:
            fallback = payload
        if usable_fallback is None and usable_evidence:
            usable_fallback = payload
        if usable_evidence and _report_matches_current_index(data, model_version=model_version, index_dir=index_dir):
            payload["current_index_match"] = True
            return payload
    if usable_fallback is not None:
        usable_fallback["current_index_match"] = False
        return usable_fallback
    if fallback is not None:
        fallback["current_index_match"] = False
    return fallback


def _report_has_usable_quality_evidence(data: dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False
    engine = data.get("face_engine") if isinstance(data.get("face_engine"), dict) else {}
    if engine and engine.get("available") is False:
        return False
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    recommended = data.get("recommended") if isinstance(data.get("recommended"), dict) else {}
    evaluated = int(summary.get("evaluated") or recommended.get("evaluated") or 0)
    return evaluated > 0


def _report_matches_current_index(data: dict[str, Any], *, model_version: str, index_dir: Path | None) -> bool:
    if not isinstance(data, dict):
        return False
    report_version = str(data.get("index_model_version") or "").strip()
    current_version = str(model_version or "").strip()
    report_index_dir = str(data.get("index_dir") or "").strip()
    if current_version:
        if not report_version or report_version != current_version:
            return False
        return _report_index_path_matches_current_version(report_index_dir, current_version, index_dir)
    if report_index_dir and index_dir is not None:
        return _same_local_path(report_index_dir, str(index_dir))
    return True


def _report_index_path_matches_current_version(
    report_index_dir: str,
    current_version: str,
    index_dir: Path | None,
) -> bool:
    if not report_index_dir or index_dir is None:
        return True
    if _same_local_path(report_index_dir, str(index_dir)):
        return True
    version_dir = index_dir / "versions" / current_version
    if _same_local_path(report_index_dir, str(version_dir)):
        return True
    try:
        manifest_path = Path(report_index_dir).expanduser() / MANIFEST_FILE
        if not manifest_path.exists():
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return False
    if not isinstance(manifest, dict):
        return False
    manifest_version = str(manifest.get("model_version") or manifest.get("version") or "").strip()
    return manifest_version == current_version


def _latest_evaluation_comparison_summary(export_dir: Path = EXPORT_DIR) -> dict[str, Any] | None:
    paths = sorted(_iter_evaluation_comparison_files(export_dir), key=lambda item: item.stat().st_mtime, reverse=True)
    if not paths:
        return None
    path = paths[0]
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        summary = _evaluation_comparison_summary(data) if isinstance(data, dict) else {}
    except Exception:
        summary = {}
    return {
        "name": path.name,
        "ref": _export_relative_ref(path, export_dir),
        "path": str(path),
        "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        **summary,
    }


def _face_index_version_exists(index_dir: Path, model_version: str) -> bool:
    requested = str(model_version or "").strip()
    if not requested or requested in {".", ".."} or Path(requested).name != requested:
        return False
    version_dir = index_dir / "versions" / requested
    return version_dir.is_dir() and (version_dir / INDEX_FILE).exists() and (version_dir / MANIFEST_FILE).exists()


def _restore_baseline_preflight(model_version: str, index_dir: Path) -> dict[str, Any]:
    requested = str(model_version or "").strip()
    if not _face_index_version_exists(index_dir, requested):
        return {"ok": False, "available": False, "reason": "version_not_found", "model_version": requested or None}
    try:
        result = restore_face_index_version(requested, index_dir=index_dir, dry_run=True)
    except Exception as exc:
        return {
            "ok": False,
            "available": True,
            "model_version": requested,
            "error_type": exc.__class__.__name__,
            "error": str(exc),
        }

    classifier_preview = result.get("classifier_restore_preview")
    if not isinstance(classifier_preview, dict):
        classifier_preview = {}
    evidence_state = result.get("evidence_state")
    if not isinstance(evidence_state, dict):
        evidence_state = {}
    return {
        "ok": bool(result.get("ok")),
        "available": True,
        "dry_run": True,
        "restored_model_version": result.get("restored_model_version"),
        "previous_model_version": result.get("previous_model_version"),
        "person_count": int(result.get("person_count") or 0),
        "prototype_count": int(result.get("prototype_count") or 0),
        "default_threshold": result.get("default_threshold"),
        "default_margin": result.get("default_margin"),
        "evidence_state": {
            "state": evidence_state.get("state"),
            "label": evidence_state.get("label"),
            "blocking": bool(evidence_state.get("blocking")),
            "reasons": [str(item) for item in (evidence_state.get("reasons") or [])[:3]],
        },
        "source_validation_ok": bool(result.get("source_validation", {}).get("ok")),
        "current_validation_ok": bool(result.get("current_validation", {}).get("ok")),
        "would_preserve_current_version": bool(result.get("would_preserve_current_version")),
        "classifier_restore_preview": {
            "available": bool(classifier_preview.get("available", False)),
            "current_classifier_exists": bool(classifier_preview.get("current_classifier_exists", False)),
            "current_classifier_version": classifier_preview.get("current_classifier_version"),
            "current_classifier_compatible_after_restore": bool(
                classifier_preview.get("current_classifier_compatible_after_restore", False)
            ),
            "current_classifier_will_be_stale": bool(classifier_preview.get("current_classifier_will_be_stale", False)),
            "recommended_classifier_version": classifier_preview.get("recommended_classifier_version"),
            "candidate_count": int(classifier_preview.get("candidate_count") or 0),
        },
    }


def _apply_comparison_readiness(
    *,
    comparison: dict[str, Any] | None,
    model_version: str,
    index_dir: Path,
    blockers: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> None:
    if not comparison or not model_version:
        return
    verdict = str(comparison.get("verdict") or "")
    baseline_model = comparison.get("baseline_model") if isinstance(comparison.get("baseline_model"), dict) else {}
    candidate_model = comparison.get("candidate_model") if isinstance(comparison.get("candidate_model"), dict) else {}
    baseline_version = str(baseline_model.get("model_version") or "")
    candidate_version = str(candidate_model.get("model_version") or "")
    metrics = comparison.get("metrics") if isinstance(comparison.get("metrics"), dict) else {}
    metric_detail = _comparison_metric_detail(metrics)
    if candidate_version == model_version and verdict == "candidate_worse":
        restore_available = _face_index_version_exists(index_dir, baseline_version)
        blockers.append(
            _readiness_item(
                "comparison_candidate_worse",
                "当前模型在最近比较中弱于基线",
                metric_detail or "建议暂缓自动归类，优先复核比较报告和混淆人物。",
                report=comparison.get("name"),
                verdict=verdict,
            )
        )
        if baseline_version and restore_available:
            actions.append(
                _readiness_item(
                    "restore_baseline",
                    "恢复较优基线",
                    metric_detail or "最近比较报告显示基线版本更稳定。",
                    report=comparison.get("name"),
                    verdict=verdict,
                    target_model_version=baseline_version,
                    restore_preflight=_restore_baseline_preflight(baseline_version, index_dir),
                )
            )
        actions.append(_readiness_item("review_comparison", "查看比较报告", "确认是否恢复旧版本或继续复核样本。"))
    elif candidate_version == model_version and verdict == "mixed":
        warnings.append(
            _readiness_item(
                "comparison_candidate_mixed",
                "当前模型相对基线有取舍",
                metric_detail or "建议查看准确率、unknown 和误识别变化后再扩大使用。",
                report=comparison.get("name"),
                verdict=verdict,
            )
        )
        actions.append(_readiness_item("review_comparison", "查看比较报告", "先确认取舍是否符合当前相册目标。"))
    elif baseline_version == model_version and verdict == "candidate_better":
        warnings.append(
            _readiness_item(
                "comparison_better_candidate_available",
                "最近比较中候选版本优于当前模型",
                metric_detail or "可以查看比较报告，再决定是否切换或重新导出索引。",
                report=comparison.get("name"),
                verdict=verdict,
            )
        )
        actions.append(_readiness_item("review_comparison", "查看比较报告", "候选版本可能更适合当前数据。"))


def _comparison_metric_detail(metrics: dict[str, Any]) -> str:
    if not metrics:
        return ""
    accuracy = _format_signed_percent(metrics.get("accuracy_delta"))
    unknown = _format_signed_percent(metrics.get("unknown_rate_delta"))
    wrong = _format_signed_percent(metrics.get("misidentify_rate_delta"))
    return f"准确 {accuracy}；unknown {unknown}；误识别 {wrong}"


def _format_signed_percent(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "--"
    rounded = round(numeric * 100)
    prefix = "+" if rounded > 0 else ""
    return f"{prefix}{rounded}%"


def _apply_report_readiness(
    *,
    report: dict[str, Any] | None,
    model_version: str,
    report_kind: str,
    report_label: str,
    open_confusion_count: int,
    blockers: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    required: bool,
) -> None:
    if not model_version:
        return
    if report is None:
        target = blockers if required else warnings
        target.append(_readiness_item(f"missing_{report_kind}", f"缺少{report_label}", "导出索引后运行本地评估。"))
        actions.append(_readiness_item(f"run_{report_kind}", f"生成{report_label}", "使用 holdout 或人物文件夹验证当前模型。"))
        return
    report_version = str(report.get("index_model_version") or "")
    if report_version and report_version != model_version:
        target = blockers if required else warnings
        target.append(
            _readiness_item(
                f"stale_{report_kind}",
                f"{report_label}不是当前模型版本",
                f"报告模型 {report_version}，当前模型 {model_version}。",
                report=report.get("name"),
            )
        )
        actions.append(_readiness_item(f"rerun_{report_kind}", f"重新生成{report_label}", "确保报告对应当前模型版本。"))
        return
    gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    gate_status = str(gate.get("status") or "")
    if gate_status in {"unsafe", "needs_review", "insufficient_data"}:
        if report_kind == "calibration" and gate_status in {"unsafe", "needs_review"} and _calibration_current_index_has_no_wrong(report):
            current_index = report.get("current_index") if isinstance(report.get("current_index"), dict) else {}
            recommended = report.get("recommended") if isinstance(report.get("recommended"), dict) else {}
            current_unknown = _format_rate(current_index.get("unknown_rate"))
            recommended_wrong = int(recommended.get("wrong") or 0)
            detail = (
                f"当前索引在校准集为 0 次误识别{current_unknown}；"
                f"但校准推荐的全局候选仍有 {recommended_wrong} 次误识别，保持当前阈值，不应用该候选。"
            )
            warnings.append(
                _readiness_item(
                    "calibration_candidate_unsafe",
                    "校准候选不建议应用",
                    detail,
                    report=report.get("name"),
                )
            )
            actions.append(
                _readiness_item(
                    "hold_calibration",
                    "暂不应用校准阈值",
                    "当前索引更安全；校准候选仅作为分析证据保留。",
                    report=report.get("name"),
                )
            )
            return
        detail = gate.get("message") or "质量证据不足，不能直接用于自动归类。"
        if gate_status in {"unsafe", "needs_review"} and open_confusion_count <= 0:
            detail = (
                f"{report_label}仍有误识别或高风险证据，但当前没有未处理的易混淆人物；"
                "需要改进训练样本、清理标签或调整模型策略后重新评估。"
            )
        blockers.append(
            _readiness_item(
                f"{report_kind}_{gate_status}",
                f"{report_label}质量门：{gate_status}",
                detail,
                report=report.get("name"),
            )
        )
        if gate_status in {"unsafe", "needs_review"}:
            if open_confusion_count > 0:
                actions.append(
                    _readiness_item(
                        "review_confusions",
                        "复核易混淆人物",
                        f"{report_label}仍有误识别或高风险项。",
                        report=report.get("name"),
                    )
                )
            else:
                actions.append(
                    _readiness_item(
                        "improve_training_samples",
                        "改进样本后重评",
                        f"{report_label}仍不安全，但当前没有未处理的易混淆人物。",
                        report=report.get("name"),
                    )
                )
    elif gate_status == "watch":
        warnings.append(
            _readiness_item(
                f"{report_kind}_watch",
                f"{report_label}需要观察",
                gate.get("message") or "建议扩大评估集后再全量使用。",
                report=report.get("name"),
            )
        )
    elif not gate_status:
        warnings.append(_readiness_item(f"{report_kind}_no_gate", f"{report_label}缺少质量门", "建议重新生成报告。", report=report.get("name")))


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


def _format_rate(value: Any) -> str:
    try:
        return f"，unknown {float(value):.1%}"
    except (TypeError, ValueError):
        return ""


def _apply_report_isolation_readiness(
    *,
    report: dict[str, Any] | None,
    model_version: str,
    report_kind: str,
    report_label: str,
    blockers: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> None:
    if not report or not model_version:
        return
    report_version = str(report.get("index_model_version") or "")
    if report_version and report_version != model_version:
        return
    issue = report_isolation_issue(report)
    if not issue:
        return
    blockers.append(
        _readiness_item(
            f"{report_kind}_not_isolated",
            f"{report_label}不是隔离评估",
            issue,
            report=report.get("name"),
        )
    )
    actions.append(
        _readiness_item(
            "run_evaluation" if report_kind == "evaluation" else "run_calibration",
            f"使用隔离 holdout 重新生成{report_label}",
            "先生成固定 holdout 清单，并用排除该 holdout 的训练批次重新导出模型后再评估。",
            report=report.get("name"),
        )
    )


def _read_current_face_index_source_run(index_dir: Path = FACE_MODEL_DIR) -> dict[str, Any]:
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    source_run = manifest.get("source_run")
    return source_run if isinstance(source_run, dict) else {}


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
    action_items = data.get("action_items", [])
    return {
        "format": data.get("format"),
        "version": data.get("version"),
        "report_path": data.get("report_path"),
        "baseline_report": data.get("baseline_report"),
        "candidate_report": data.get("candidate_report"),
        "baseline_model": data.get("baseline_model", {}),
        "candidate_model": data.get("candidate_model", {}),
        "metrics": data.get("metrics", {}),
        "verdict": data.get("verdict"),
        "action_item_count": len(action_items) if isinstance(action_items, list) else 0,
        "top_action_items": action_items[:3] if isinstance(action_items, list) else [],
    }


def _calibration_report_summary(data: dict[str, Any]) -> dict[str, Any]:
    low_quality_samples = data.get("low_quality_samples", [])
    too_few_samples = data.get("too_few_samples", [])
    suggested_person_thresholds = data.get("suggested_person_thresholds", {})
    grid_results = data.get("grid_results", [])
    action_items = data.get("action_items", [])
    return {
        "summary": data.get("summary", {}),
        "recommended": data.get("recommended", {}),
        "current_index": data.get("current_index", {}),
        "hard_negative_thresholds": data.get("hard_negative_thresholds", []),
        "hard_negative_candidate": data.get("hard_negative_candidate", {}),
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
        "action_item_count": len(action_items) if isinstance(action_items, list) else 0,
        "top_action_items": action_items[:3] if isinstance(action_items, list) else [],
    }


def _export_relative_ref(path: Path, export_dir: Path = EXPORT_DIR) -> str:
    try:
        return path.resolve().relative_to(export_dir.resolve()).as_posix()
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


def _iter_evaluation_report_files(export_dir: Path = EXPORT_DIR) -> list[Path]:
    if not export_dir.exists():
        return []
    return [
        path
        for path in export_dir.rglob("evaluation_*.json")
        if _is_timestamped_evaluation_report_name(path.name)
    ]


def _iter_evaluation_comparison_files(export_dir: Path = EXPORT_DIR) -> list[Path]:
    if not export_dir.exists():
        return []
    return [
        path
        for path in export_dir.glob("evaluation_compare_*.json")
        if _is_timestamped_evaluation_comparison_name(path.name)
    ]


def _iter_calibration_report_files(export_dir: Path = EXPORT_DIR) -> list[Path]:
    if not export_dir.exists():
        return []
    return list(export_dir.glob("calibration_*.json"))
