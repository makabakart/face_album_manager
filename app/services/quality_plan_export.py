from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR
from app.services.quality_gate_plan import build_quality_gate_plan


def export_quality_plan_snapshot(
    db: Any,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path = EXPORT_DIR,
    confusion_limit: int = 12,
    include_readiness: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc)
    stamp = generated_at.strftime("%Y%m%d-%H%M%S")
    plan = build_quality_gate_plan(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(50, int(confusion_limit))),
        include_readiness=include_readiness,
    )
    payload = {
        "format": "FaceAlbumManager.quality_plan_export",
        "version": 1,
        "generated_at": generated_at.isoformat(),
        "index_dir": str(index_dir),
        "export_dir": str(export_dir),
        "quality_plan": plan,
        "evidence_files": build_quality_plan_evidence_files(plan, index_dir=index_dir, export_dir=export_dir),
    }
    json_path = output_dir / f"quality_plan_{stamp}.json"
    markdown_path = output_dir / f"quality_plan_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_quality_plan_markdown(payload), encoding="utf-8")
    summary = plan.get("summary") if isinstance(plan.get("summary"), dict) else {}
    review = plan.get("confusion_review") if isinstance(plan.get("confusion_review"), dict) else {}
    return {
        "ok": True,
        "format": payload["format"],
        "generated_at": payload["generated_at"],
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "state": plan.get("state"),
        "label": plan.get("label"),
        "safe_for_blind_auto_classification": plan.get("safe_for_blind_auto_classification"),
        "model_version": summary.get("model_version"),
        "evaluation_gate": summary.get("evaluation_gate"),
        "calibration_gate": summary.get("calibration_gate"),
        "remaining_confusions": review.get("remaining"),
        "high_confusions": review.get("high_remaining"),
        "evidence_file_count": len(payload["evidence_files"]),
    }


def list_quality_plan_exports(output_dir: Path = EXPORT_DIR, limit: int = 20) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for path in sorted(output_dir.glob("quality_plan_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        summary = _quality_plan_export_summary(path)
        if summary:
            items.append(summary)
        if len(items) >= max(1, min(200, int(limit))):
            break
    _attach_quality_plan_export_deltas(items)
    return {
        "format": "FaceAlbumManager.quality_plan_exports",
        "version": 1,
        "output_dir": str(output_dir),
        "count": len(items),
        "exports": items,
    }


def _quality_plan_export_summary(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("format") != "FaceAlbumManager.quality_plan_export":
        return None
    plan = payload.get("quality_plan") if isinstance(payload.get("quality_plan"), dict) else {}
    summary = plan.get("summary") if isinstance(plan.get("summary"), dict) else {}
    review = plan.get("confusion_review") if isinstance(plan.get("confusion_review"), dict) else {}
    evidence_files = payload.get("evidence_files") if isinstance(payload.get("evidence_files"), list) else []
    markdown_path = path.with_suffix(".md")
    stat = path.stat()
    missing_evidence = sum(1 for item in evidence_files if isinstance(item, dict) and not item.get("exists"))
    return {
        "name": path.name,
        "path": str(path),
        "markdown_name": markdown_path.name if markdown_path.exists() else None,
        "markdown_path": str(markdown_path) if markdown_path.exists() else None,
        "generated_at": payload.get("generated_at"),
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
        "state": plan.get("state"),
        "label": plan.get("label"),
        "safe_for_blind_auto_classification": plan.get("safe_for_blind_auto_classification"),
        "model_version": summary.get("model_version"),
        "evaluation_gate": summary.get("evaluation_gate"),
        "calibration_gate": summary.get("calibration_gate"),
        "remaining_confusions": review.get("remaining"),
        "high_confusions": review.get("high_remaining"),
        "evidence_file_count": len(evidence_files),
        "missing_evidence_file_count": missing_evidence,
        "evidence_hashes": _quality_plan_evidence_hashes(evidence_files),
    }


def _attach_quality_plan_export_deltas(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        previous = items[index + 1] if index + 1 < len(items) else None
        item["previous_delta"] = _quality_plan_export_delta(item, previous) if previous else None


def _quality_plan_export_delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    delta = {
        "previous_name": previous.get("name"),
        "remaining_confusions_delta": _numeric_delta(current.get("remaining_confusions"), previous.get("remaining_confusions")),
        "high_confusions_delta": _numeric_delta(current.get("high_confusions"), previous.get("high_confusions")),
        "evidence_file_count_delta": _numeric_delta(current.get("evidence_file_count"), previous.get("evidence_file_count")),
        "missing_evidence_file_count_delta": _numeric_delta(
            current.get("missing_evidence_file_count"),
            previous.get("missing_evidence_file_count"),
        ),
        "state_changed": _value_changed(current, previous, "state"),
        "evaluation_gate_changed": _value_changed(current, previous, "evaluation_gate"),
        "calibration_gate_changed": _value_changed(current, previous, "calibration_gate"),
        "model_version_changed": _value_changed(current, previous, "model_version"),
        "face_index_manifest_changed": _evidence_hash_changed(current, previous, "face_index_manifest"),
        "face_index_npz_changed": _evidence_hash_changed(current, previous, "face_index_npz"),
        "evaluation_report_changed": _evidence_hash_changed(current, previous, "evaluation_report"),
        "calibration_report_changed": _evidence_hash_changed(current, previous, "calibration_report"),
        "holdout_manifest_changed": _evidence_hash_changed(current, previous, "holdout_manifest"),
    }
    delta["face_index_changed"] = bool(delta["face_index_manifest_changed"] or delta["face_index_npz_changed"])
    delta["summary"] = _quality_plan_export_delta_summary(delta)
    return delta


def _quality_plan_evidence_hashes(evidence_files: list[Any]) -> dict[str, str]:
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


def _value_changed(current: dict[str, Any], previous: dict[str, Any], key: str) -> bool:
    return (current.get(key) or None) != (previous.get(key) or None)


def _evidence_hash_changed(current: dict[str, Any], previous: dict[str, Any], role: str) -> bool:
    current_hashes = current.get("evidence_hashes") if isinstance(current.get("evidence_hashes"), dict) else {}
    previous_hashes = previous.get("evidence_hashes") if isinstance(previous.get("evidence_hashes"), dict) else {}
    return (current_hashes.get(role) or None) != (previous_hashes.get(role) or None)


def _quality_plan_export_delta_summary(delta: dict[str, Any]) -> str:
    parts = []
    confusion_delta = delta.get("remaining_confusions_delta")
    if confusion_delta is not None:
        parts.append(f"混淆 {_format_signed_delta(confusion_delta)}")
    high_delta = delta.get("high_confusions_delta")
    if high_delta is not None:
        parts.append(f"高风险 {_format_signed_delta(high_delta)}")
    evidence_delta = delta.get("evidence_file_count_delta")
    if evidence_delta is not None:
        parts.append(f"证据 {_format_signed_delta(evidence_delta)}")
    parts.append("索引变更" if delta.get("face_index_changed") else "索引未变")
    parts.append("评估变更" if delta.get("evaluation_report_changed") else "评估未变")
    if delta.get("calibration_report_changed"):
        parts.append("校准变更")
    return " / ".join(parts)


def _format_signed_delta(value: Any) -> str:
    number = _to_number(value)
    if number is None:
        return "--"
    if number == 0:
        return "0"
    return f"+{number:g}" if number > 0 else f"{number:g}"


def render_quality_plan_markdown(payload: dict[str, Any]) -> str:
    plan = payload.get("quality_plan") if isinstance(payload.get("quality_plan"), dict) else {}
    summary = plan.get("summary") if isinstance(plan.get("summary"), dict) else {}
    gate = plan.get("quality_gate") if isinstance(plan.get("quality_gate"), dict) else {}
    evaluation = gate.get("evaluation") if isinstance(gate.get("evaluation"), dict) else {}
    calibration = gate.get("calibration") if isinstance(gate.get("calibration"), dict) else {}
    review = plan.get("confusion_review") if isinstance(plan.get("confusion_review"), dict) else {}
    strict = plan.get("strict_holdout") if isinstance(plan.get("strict_holdout"), dict) else {}
    lines = [
        "# FaceAlbumManager Quality Plan",
        "",
        f"- Generated: {payload.get('generated_at') or '-'}",
        f"- Model: {summary.get('model_version') or '-'}",
        f"- State: {plan.get('label') or plan.get('state') or '-'}",
        f"- Safe for blind auto classification: {plan.get('safe_for_blind_auto_classification')}",
        f"- Evaluation gate: {summary.get('evaluation_gate') or '-'} ({summary.get('evaluation_report') or '-'})",
        f"- Calibration gate: {summary.get('calibration_gate') or '-'} ({summary.get('calibration_report') or '-'})",
        "",
        "## Metrics",
        "",
        _gate_line("Evaluation", evaluation),
        _gate_line("Calibration", calibration),
        "",
        "## Confusion Review",
        "",
        f"- Remaining: {review.get('remaining') or 0}",
        f"- High risk: {review.get('high_remaining') or 0}",
        f"- Possible label aliases: {review.get('possible_label_alias') or 0}",
        f"- Reported misidentifications: {review.get('reported_misidentification') or 0}",
        f"- Progress: {review.get('progress') or 0}",
    ]
    next_item = review.get("next_item") if isinstance(review.get("next_item"), dict) else {}
    if next_item:
        lines.extend(["", "### Next Pair", ""])
        lines.extend(_confusion_item_lines(next_item))
    lines.extend(["", "## Next Actions", ""])
    actions = plan.get("next_actions") if isinstance(plan.get("next_actions"), list) else []
    if actions:
        for action in actions:
            if isinstance(action, dict):
                lines.append(_action_line(action))
    else:
        lines.append("- None")
    lines.extend(["", "## Strict Holdout", ""])
    if strict.get("required"):
        lines.append(f"- Holdout manifest: `{strict.get('holdout_manifest') or '-'}`")
        lines.append(f"- Recommended training root: `{strict.get('recommended_training_root') or '-'}`")
    else:
        lines.append("- Not required by current plan")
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
    commands = plan.get("recommended_commands") if isinstance(plan.get("recommended_commands"), list) else []
    if commands:
        for command in commands:
            lines.append(f"```bat\n{command}\n```")
    else:
        lines.append("- None")
    lines.extend(["", "## Top Confusions", ""])
    top_confusions = plan.get("top_confusions") if isinstance(plan.get("top_confusions"), list) else []
    if top_confusions:
        for item in top_confusions:
            if isinstance(item, dict):
                lines.extend(_confusion_item_lines(item))
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def _gate_line(label: str, gate: dict[str, Any]) -> str:
    parts = [
        f"- {label}: {gate.get('status') or '-'}",
        f"evaluated={gate.get('evaluated')}",
        f"accuracy={_percent(gate.get('accuracy'))}",
        f"unknown={_percent(gate.get('unknown_rate'))}",
        f"misidentify={_percent(gate.get('misidentify_rate'))}",
    ]
    message = gate.get("message")
    if message:
        parts.append(str(message))
    return " · ".join(parts)


def _action_line(action: dict[str, Any]) -> str:
    label = action.get("label") or action.get("code") or "action"
    state = action.get("state") or "-"
    priority = action.get("priority") or "-"
    detail = action.get("detail") or action.get("ui") or ""
    return f"- [{priority}/{state}] {label}: {detail}"


def _confusion_item_lines(item: dict[str, Any]) -> list[str]:
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    suggestion = item.get("suggestion") if isinstance(item.get("suggestion"), dict) else {}
    left_name = left.get("name") or f"#{left.get('cluster_id') or '-'}"
    right_name = right.get("name") or f"#{right.get('cluster_id') or '-'}"
    fields = [
        f"- {left_name} <-> {right_name}",
        f"risk={item.get('risk') or '-'}",
        f"similarity={_percent(item.get('similarity'))}",
        f"suggestion={suggestion.get('label') or suggestion.get('code') or '-'}",
        f"source={item.get('report_name') or item.get('source') or '-'}",
    ]
    if item.get("misidentified_count"):
        fields.append(f"misidentified={item.get('misidentified_count')}")
    lines = [" · ".join(fields)]
    context = item.get("review_context") if isinstance(item.get("review_context"), dict) else {}
    alias_group = context.get("alias_group") if isinstance(context.get("alias_group"), dict) else {}
    if alias_group:
        lines.append(
            "- Alias group: "
            f"{alias_group.get('canonical') or '-'} "
            f"members={alias_group.get('member_count') or 0} "
            f"pending={alias_group.get('pending_pair_count') or 0} "
            f"same_person={alias_group.get('same_person_pair_count') or 0} "
            f"distinct={alias_group.get('distinct_pair_count') or 0} "
            f"misidentified={alias_group.get('misidentified_count') or 0}"
        )
    return lines


def _percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:.1%}"


def build_quality_plan_evidence_files(plan: dict[str, Any], index_dir: Path, export_dir: Path) -> list[dict[str, Any]]:
    evidence: list[tuple[str, Path]] = [
        ("face_index_manifest", index_dir / "face_index_manifest.json"),
        ("face_index_npz", index_dir / "face_index.npz"),
    ]
    summary = plan.get("summary") if isinstance(plan.get("summary"), dict) else {}
    _append_report_path(evidence, "evaluation_report", summary.get("evaluation_report"), export_dir)
    _append_report_path(evidence, "calibration_report", summary.get("calibration_report"), export_dir)
    strict = plan.get("strict_holdout") if isinstance(plan.get("strict_holdout"), dict) else {}
    _append_report_path(evidence, "holdout_manifest", strict.get("holdout_manifest"), export_dir)
    candidates = strict.get("strict_candidates") if isinstance(strict.get("strict_candidates"), dict) else {}
    for item in candidates.get("items") if isinstance(candidates.get("items"), list) else []:
        if not isinstance(item, dict):
            continue
        version = str(item.get("model_version") or "").strip()
        suffix = f"_{version}" if version else ""
        _append_report_path(evidence, f"candidate_evaluation{suffix}", item.get("evaluation_report"), export_dir)
        _append_report_path(evidence, f"candidate_comparison{suffix}", item.get("comparison_report"), export_dir)
    result = []
    seen: set[str] = set()
    for role, path in evidence:
        resolved = path.resolve()
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(_file_evidence(role, resolved))
    return result


def _append_report_path(evidence: list[tuple[str, Path]], role: str, value: Any, export_dir: Path) -> None:
    text = str(value or "").strip()
    if not text:
        return
    path = Path(text)
    if not path.is_absolute():
        path = export_dir / path
    evidence.append((role, path))


def _file_evidence(role: str, path: Path) -> dict[str, Any]:
    item: dict[str, Any] = {
        "role": role,
        "path": str(path),
        "exists": path.exists() and path.is_file(),
    }
    if not item["exists"]:
        return item
    stat = path.stat()
    item.update(
        {
            "size": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "sha256": _sha256_file(path),
        }
    )
    return item


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
