from __future__ import annotations

import html
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.paths import DATA_DIR, EXPORT_DIR, FACE_MODEL_DIR, PROJECT_ROOT
from app.models.database import Database
from app.services.cluster_context import cluster_context_by_ids
from app.services.face_confusion_suggestions import (
    build_confusion_suggestion,
    confusion_priority_key,
    confusion_review_priority,
    confusion_suggestion_summary,
    label_hygiene_for_name,
    label_alias_groups,
)
from app.services.face_index import MANIFEST_FILE, prototype_confusions
from app.services.thumbnail import ThumbnailService, resolve_project_path


NEXT_REVIEW_MIN_SEARCH_LIMIT = 50


def export_confusion_review_pack(
    db: Database,
    *,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path | None = None,
    limit: int = 24,
    min_similarity: float = 0.82,
    samples_per_side: int = 8,
    base_url: str | None = None,
    target_cluster_id: int | None = None,
    target_name: str | None = None,
) -> dict[str, Any]:
    payload = build_confusion_review_payload(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        limit=limit,
        min_similarity=min_similarity,
        samples_per_side=samples_per_side,
        base_url=base_url,
        target_cluster_id=target_cluster_id,
        target_name=target_name,
    )
    target_dir = output_dir or export_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    json_path = target_dir / f"confusion_review_{stamp}.json"
    html_path = target_dir / f"confusion_review_{stamp}.html"
    payload["local_assets"] = _materialize_review_sample_assets(
        db,
        payload,
        asset_dir=target_dir / "review_assets" / f"confusion_review_{stamp}",
        relative_to=target_dir,
    )
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_confusion_review_html(payload), encoding="utf-8")
    return {
        "format": "FaceAlbumManager.confusion_review_export",
        "version": 1,
        "created_at": payload["created_at"],
        "model_version": payload.get("model_version"),
        "summary": payload.get("summary", {}),
        "target_filter": payload.get("target_filter", {}),
        "local_assets": payload.get("local_assets", {}),
        "json_path": str(json_path),
        "html_path": str(html_path),
    }


def export_next_review_confusion_pack(
    db: Database,
    *,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path | None = None,
    confusion_limit: int = 8,
    limit: int = 24,
    min_similarity: float = 0.82,
    samples_per_side: int = 8,
    base_url: str | None = None,
) -> dict[str, Any]:
    from app.services.quality_repair_queue import build_quality_repair_todo

    todo = build_quality_repair_todo(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=max(1, min(50, int(confusion_limit))),
    )
    next_review = todo.get("next_review") if isinstance(todo.get("next_review"), dict) else {}
    target = _next_review_target(next_review)
    if not target:
        return {
            "ok": False,
            "format": "FaceAlbumManager.next_review_confusion_export",
            "version": 1,
            "read_only": True,
            "will_write_database": False,
            "will_start_service": False,
            "original_media_untouched": True,
            "reason": "no_next_review_target",
            "review_todo": _compact_review_todo_for_export(todo),
        }
    requested_limit = max(1, int(limit))
    effective_limit = max(requested_limit, NEXT_REVIEW_MIN_SEARCH_LIMIT)
    result = export_confusion_review_pack(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        output_dir=output_dir,
        limit=effective_limit,
        min_similarity=min_similarity,
        samples_per_side=samples_per_side,
        base_url=base_url,
        target_cluster_id=target.get("target_cluster_id"),
        target_name=target.get("target_name"),
    )
    return {
        **result,
        "ok": True,
        "format": "FaceAlbumManager.next_review_confusion_export",
        "version": 1,
        "pack_format": result.get("format"),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "target_source": "review_todo",
        "target": target,
        "requested_limit": requested_limit,
        "effective_search_limit": effective_limit,
        "review_todo": _compact_review_todo_for_export(todo),
    }


def export_next_review_decision_kit(
    db: Database,
    *,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    output_dir: Path | None = None,
    confusion_limit: int = 8,
    limit: int = 24,
    min_similarity: float = 0.82,
    samples_per_side: int = 8,
    base_url: str | None = None,
    prefill: str = "none",
) -> dict[str, Any]:
    from app.services.confusion_review_decisions import (
        export_confusion_review_decision_template,
        preview_confusion_review_decisions,
    )

    pack = export_next_review_confusion_pack(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        output_dir=output_dir,
        confusion_limit=confusion_limit,
        limit=limit,
        min_similarity=min_similarity,
        samples_per_side=samples_per_side,
        base_url=base_url,
    )
    if not pack.get("ok"):
        return {
            **pack,
            "format": "FaceAlbumManager.next_review_decision_kit",
            "kit_version": 1,
            "decision_template": None,
            "read_only_for_sqlite": True,
            "will_write_database": False,
            "will_start_service": False,
            "original_media_untouched": True,
        }

    pack_path = Path(str(pack.get("json_path") or ""))
    if not pack_path.exists():
        raise FileNotFoundError(f"review pack JSON was not created: {pack_path}")
    decision = export_confusion_review_decision_template(pack_path, output_dir=output_dir or export_dir, prefill=prefill)
    decision_path = Path(str(decision.get("json_path") or ""))
    local_files = _next_review_kit_local_files(pack, decision)
    decision_preview = (
        _compact_decision_preview(preview_confusion_review_decisions(db, decision_path, current_model_version=str(pack.get("model_version") or "")))
        if decision_path.exists()
        else None
    )
    return {
        "ok": True,
        "format": "FaceAlbumManager.next_review_decision_kit",
        "version": 1,
        "created_at": decision.get("created_at") or pack.get("created_at"),
        "model_version": pack.get("model_version"),
        "target": pack.get("target"),
        "target_filter": pack.get("target_filter", {}),
        "summary": pack.get("summary", {}),
        "review_pack": pack,
        "decision_template": decision,
        "local_files": local_files,
        "decision_dry_run": decision_preview,
        "read_only_for_sqlite": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "write_step": "apply-confusion-decisions without --dry-run",
        "will_create_backup_on_apply": True,
        "next_commands": _next_review_kit_commands(str(decision_path) if decision_path.exists() else ""),
    }


def _next_review_kit_local_files(pack: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    local_assets = pack.get("local_assets") if isinstance(pack.get("local_assets"), dict) else {}
    asset_dir = str(local_assets.get("asset_dir") or "")
    pack_path = Path(str(pack.get("html_path") or pack.get("json_path") or EXPORT_DIR))
    pack_dir = pack_path.parent if pack_path.suffix else pack_path
    return {
        "review_json": str(pack.get("json_path") or ""),
        "review_html": str(pack.get("html_path") or ""),
        "decision_json": str(decision.get("json_path") or ""),
        "decision_html": str(decision.get("html_path") or ""),
        "review_assets": str((pack_dir / asset_dir).resolve()) if asset_dir else "",
    }


def _next_review_kit_commands(decision_json: str) -> list[str]:
    face_model_bat = _quote_cli_arg(str((PROJECT_ROOT / "face_model.bat").resolve()))
    decision_arg = _quote_cli_arg(decision_json) if decision_json else "<decision_json>"
    return [
        f"{face_model_bat} validate-confusion-reviews",
        f"{face_model_bat} apply-confusion-decisions --input {decision_arg} --dry-run",
        f"{face_model_bat} apply-confusion-decisions --input {decision_arg} --confirm-reviewed",
    ]


def _quote_cli_arg(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def _compact_decision_preview(preview: dict[str, Any]) -> dict[str, Any]:
    confirmation = preview.get("review_confirmation") if isinstance(preview.get("review_confirmation"), dict) else {}
    impact = preview.get("apply_impact") if isinstance(preview.get("apply_impact"), dict) else {}
    source_pack_integrity = preview.get("source_pack_integrity") if isinstance(preview.get("source_pack_integrity"), dict) else {}
    return {
        "format": "FaceAlbumManager.confusion_review_decisions_preview_compact",
        "version": 1,
        "ok": bool(preview.get("ok")),
        "total_rows": int(preview.get("total_rows") or 0),
        "applyable_count": int(preview.get("applyable_count") or 0),
        "skipped_count": int(preview.get("skipped_count") or 0),
        "invalid_count": int(preview.get("invalid_count") or 0),
        "missing_cluster_count": int(preview.get("missing_cluster_count") or 0),
        "consistency_conflict_count": int(preview.get("consistency_conflict_count") or 0),
        "requires_confirmation": bool(confirmation.get("required_before_apply")),
        "review_confirmation": {
            "required_before_apply": bool(confirmation.get("required_before_apply")),
            "confirmation_field": str(confirmation.get("confirmation_field") or "confirm_reviewed"),
            "prefill_mode": str(confirmation.get("prefill_mode") or "none"),
            "prefilled_count": int(confirmation.get("prefilled_count") or 0),
            "applyable_prefilled_count": int(confirmation.get("applyable_prefilled_count") or 0),
        },
        "source_pack_integrity": {
            "status": str(source_pack_integrity.get("status") or ""),
            "ok": bool(source_pack_integrity.get("ok", True)),
            "blocks_apply": bool(source_pack_integrity.get("blocks_apply")),
            "source_pack": str(source_pack_integrity.get("source_pack") or ""),
            "resolved_path": str(source_pack_integrity.get("resolved_path") or ""),
        },
        "apply_impact": {
            "would_create_count": int(impact.get("would_create_count") or 0),
            "would_update_count": int(impact.get("would_update_count") or 0),
            "would_leave_unchanged_count": int(impact.get("would_leave_unchanged_count") or 0),
            "effective_change_count": int(impact.get("effective_change_count") or 0),
            "target_coverage": impact.get("target_coverage") if isinstance(impact.get("target_coverage"), dict) else {},
            "before": impact.get("before") if isinstance(impact.get("before"), dict) else {},
            "after_if_applied": impact.get("after_if_applied") if isinstance(impact.get("after_if_applied"), dict) else {},
            "delta": impact.get("delta") if isinstance(impact.get("delta"), dict) else {},
            "will_create_backup_on_apply": bool(impact.get("will_create_backup_on_apply")),
            "requires_revalidation_after_apply": bool(impact.get("requires_revalidation_after_apply")),
        },
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def _next_review_target(next_review: dict[str, Any]) -> dict[str, Any]:
    review_type = str(next_review.get("type") or "")
    if not review_type or review_type == "none":
        return {}
    if review_type == "alias_group":
        target_name = (
            next_review.get("canonical")
            or next_review.get("target_name")
            or next_review.get("label")
            or ""
        )
        target_cluster_id = _int_or_none(next_review.get("target_cluster_id"))
        return {
            "type": review_type,
            "target_cluster_id": target_cluster_id,
            "target_name": str(target_name or "").strip() or None,
            "review_url": next_review.get("review_url"),
            "target_url": next_review.get("target_url"),
            "pending_pair_count": next_review.get("pending_pair_count"),
            "member_count": next_review.get("member_count"),
        }
    pair = next_review.get("pair") if isinstance(next_review.get("pair"), dict) else {}
    target_cluster_id = _int_or_none(pair.get("left_cluster_id") or next_review.get("target_cluster_id"))
    target_name = pair.get("left_name") or next_review.get("target_name") or next_review.get("label") or ""
    return {
        "type": review_type,
        "target_cluster_id": target_cluster_id,
        "target_name": str(target_name or "").strip() or None,
        "review_url": next_review.get("review_url") or pair.get("review_url"),
        "pair": pair,
    }


def _compact_review_todo_for_export(todo: dict[str, Any]) -> dict[str, Any]:
    summary = todo.get("summary") if isinstance(todo.get("summary"), dict) else {}
    next_review = todo.get("next_review") if isinstance(todo.get("next_review"), dict) else {}
    preview = todo.get("primary_action_preview") if isinstance(todo.get("primary_action_preview"), dict) else {}
    return {
        "format": todo.get("format"),
        "state": todo.get("state"),
        "label": todo.get("label"),
        "model_version": todo.get("model_version"),
        "safe_for_blind_auto_classification": bool(todo.get("safe_for_blind_auto_classification")),
        "summary": {
            "current_step": summary.get("current_step"),
            "remaining_confusions": summary.get("remaining_confusions"),
            "high_remaining": summary.get("high_remaining"),
            "pending_alias_pair_count": summary.get("pending_alias_pair_count"),
            "primary_action_code": summary.get("primary_action_code"),
            "primary_action_label": summary.get("primary_action_label"),
        },
        "next_review": {
            "type": next_review.get("type"),
            "canonical": next_review.get("canonical"),
            "target_cluster_id": next_review.get("target_cluster_id"),
            "target_name": next_review.get("target_name"),
            "review_url": next_review.get("review_url"),
            "target_url": next_review.get("target_url"),
        },
        "queue_fingerprint": preview.get("queue_fingerprint"),
    }


def list_confusion_review_exports(output_dir: Path = EXPORT_DIR, limit: int = 20) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for path in sorted(output_dir.glob("confusion_review_*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        summary = _confusion_review_export_summary(path)
        if summary:
            items.append(summary)
        if len(items) >= max(1, min(200, int(limit))):
            break
    _attach_confusion_review_export_deltas(items)
    return {
        "format": "FaceAlbumManager.confusion_review_exports",
        "version": 1,
        "output_dir": str(output_dir),
        "count": len(items),
        "exports": items,
    }


def _confusion_review_export_summary(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("format") != "FaceAlbumManager.confusion_review_pack":
        return None
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    target_filter = payload.get("target_filter") if isinstance(payload.get("target_filter"), dict) else {}
    quality_plan = payload.get("quality_plan") if isinstance(payload.get("quality_plan"), dict) else {}
    html_path = path.with_suffix(".html")
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "html_name": html_path.name if html_path.exists() else None,
        "html_path": str(html_path) if html_path.exists() else None,
        "created_at": payload.get("created_at"),
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
        "html_sha256": _sha256_file(html_path) if html_path.exists() else None,
        "model_version": payload.get("model_version"),
        "model_type": payload.get("model_type"),
        "person_count": payload.get("person_count"),
        "prototype_count": payload.get("prototype_count"),
        "risk_count": summary.get("count"),
        "high_count": summary.get("high"),
        "possible_label_alias": summary.get("possible_label_alias"),
        "reported_misidentification": summary.get("reported_misidentification"),
        "reviewed_distinct": summary.get("reviewed_distinct"),
        "reviewed_same_person": summary.get("reviewed_same_person"),
        "target_requested": bool(target_filter.get("requested")),
        "target_cluster_id": target_filter.get("target_cluster_id"),
        "target_name": target_filter.get("target_name"),
        "target_names": target_filter.get("target_names") if isinstance(target_filter.get("target_names"), list) else [],
        "target_canonicals": target_filter.get("target_canonicals") if isinstance(target_filter.get("target_canonicals"), list) else [],
        "target_before_count": target_filter.get("before_count"),
        "target_after_count": target_filter.get("after_count"),
        "quality_state": quality_plan.get("state"),
        "safe_for_blind_auto_classification": quality_plan.get("safe_for_blind_auto_classification"),
    }


def _attach_confusion_review_export_deltas(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        previous = items[index + 1] if index + 1 < len(items) else None
        item["previous_delta"] = _confusion_review_export_delta(item, previous) if previous else None


def _confusion_review_export_delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    delta = {
        "previous_name": previous.get("name"),
        "risk_count_delta": _numeric_delta(current.get("risk_count"), previous.get("risk_count")),
        "high_count_delta": _numeric_delta(current.get("high_count"), previous.get("high_count")),
        "target_changed": (
            current.get("target_cluster_id"),
            current.get("target_name"),
            current.get("target_requested"),
        )
        != (
            previous.get("target_cluster_id"),
            previous.get("target_name"),
            previous.get("target_requested"),
        ),
        "model_version_changed": (current.get("model_version") or None) != (previous.get("model_version") or None),
    }
    delta["summary"] = _confusion_review_export_delta_summary(delta)
    return delta


def _confusion_review_export_delta_summary(delta: dict[str, Any]) -> str:
    parts = []
    risk_delta = delta.get("risk_count_delta")
    if risk_delta is not None:
        parts.append(f"risks {_format_signed_delta(risk_delta)}")
    high_delta = delta.get("high_count_delta")
    if high_delta is not None:
        parts.append(f"high {_format_signed_delta(high_delta)}")
    if delta.get("target_changed"):
        parts.append("target changed")
    if delta.get("model_version_changed"):
        parts.append("model changed")
    return " / ".join(parts) if parts else "no comparable change"


def _numeric_delta(current: Any, previous: Any) -> int | float | None:
    current_number = _to_number(current)
    previous_number = _to_number(previous)
    if current_number is None or previous_number is None:
        return None
    return current_number - previous_number


def _to_number(value: Any) -> int | float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def _format_signed_delta(value: int | float) -> str:
    if value > 0:
        return f"+{value:g}"
    return f"{value:g}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _materialize_review_sample_assets(
    db: Database,
    payload: dict[str, Any],
    *,
    asset_dir: Path,
    relative_to: Path,
) -> dict[str, Any]:
    face_ids = sorted(_pack_sample_face_ids(payload))
    if not face_ids:
        return {
            "enabled": True,
            "asset_dir": _relative_asset_path(asset_dir, relative_to),
            "sample_face_count": 0,
            "copied_count": 0,
            "missing_count": 0,
            "will_start_service": False,
            "original_media_untouched": True,
        }

    asset_dir.mkdir(parents=True, exist_ok=True)
    rows = _face_thumbnail_rows(db, face_ids)
    thumbnail_service = ThumbnailService(size=300)
    local_urls: dict[int, str] = {}
    copied = 0
    missing = 0
    for face_id in face_ids:
        row = rows.get(face_id)
        if row is None:
            missing += 1
            continue
        try:
            path_text = thumbnail_service.ensure_face_thumbnail(
                Path(row["path"]),
                str(row["media_type"]),
                int(row["mtime_ns"]),
                face_id,
                json.loads(row["bbox"]),
                float(row["frame_ts"] or 0),
            )
            source = resolve_project_path(path_text)
            if source is None or not source.exists():
                missing += 1
                continue
            target = asset_dir / f"face_{face_id}.webp"
            if not target.exists():
                shutil.copy2(source, target)
            local_urls[face_id] = _relative_asset_path(target, relative_to)
            copied += 1
        except Exception:
            missing += 1

    updated = _replace_pack_sample_face_urls(payload, local_urls)
    return {
        "enabled": True,
        "asset_dir": _relative_asset_path(asset_dir, relative_to),
        "sample_face_count": len(face_ids),
        "copied_count": copied,
        "updated_url_count": updated,
        "missing_count": missing,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def _pack_sample_face_ids(payload: dict[str, Any]) -> set[int]:
    ids: set[int] = set()
    for sample in _iter_pack_samples(payload):
        face_id = _sample_face_id(sample)
        if face_id is not None:
            ids.add(face_id)
    return ids


def _iter_pack_samples(payload: dict[str, Any]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        for side_name in ("left", "right"):
            side = item.get(side_name)
            if not isinstance(side, dict):
                continue
            for sample in side.get("samples", []):
                if isinstance(sample, dict):
                    samples.append(sample)
    return samples


def _sample_face_id(sample: dict[str, Any]) -> int | None:
    face_id = _int_or_none(sample.get("id"))
    if face_id is not None:
        return face_id
    face_url = str(sample.get("face_url") or "")
    marker = "/api/faces/"
    if marker not in face_url:
        return None
    tail = face_url.split(marker, 1)[1]
    return _int_or_none(tail.split("/", 1)[0])


def _face_thumbnail_rows(db: Database, face_ids: list[int]) -> dict[int, Any]:
    if not face_ids:
        return {}
    placeholders = ",".join(["?"] * len(face_ids))
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT face.id, face.bbox, face.frame_ts, media.path, media.type AS media_type, media.mtime_ns
            FROM face
            JOIN media ON media.id = face.media_id
            WHERE face.id IN ({placeholders})
            """,
            face_ids,
        ).fetchall()
    return {int(row["id"]): row for row in rows}


def _replace_pack_sample_face_urls(payload: dict[str, Any], local_urls: dict[int, str]) -> int:
    updated = 0
    for sample in _iter_pack_samples(payload):
        face_id = _sample_face_id(sample)
        if face_id is None or face_id not in local_urls:
            continue
        original_url = str(sample.get("face_url") or "")
        if original_url and original_url != local_urls[face_id]:
            sample.setdefault("api_face_url", original_url)
        sample["face_url"] = local_urls[face_id]
        sample["local_asset"] = True
        updated += 1
    return updated


def _relative_asset_path(path: Path, relative_to: Path) -> str:
    try:
        return path.relative_to(relative_to).as_posix()
    except ValueError:
        return str(path)


def build_confusion_review_payload(
    db: Database,
    *,
    index_dir: Path = FACE_MODEL_DIR,
    export_dir: Path = EXPORT_DIR,
    limit: int = 24,
    min_similarity: float = 0.82,
    samples_per_side: int = 8,
    base_url: str | None = None,
    target_cluster_id: int | None = None,
    target_name: str | None = None,
) -> dict[str, Any]:
    item_limit = max(1, min(200, int(limit)))
    sample_limit = max(0, min(24, int(samples_per_side)))
    result = prototype_confusions(index_dir, limit=item_limit, min_similarity=float(min_similarity))
    model_version = str(result.get("model_version") or _current_face_model_version(index_dir) or "")
    items = [item for item in result.get("items", []) if isinstance(item, dict)]
    existing_pairs = {pair for item in items if (pair := _confusion_item_pair(item)) is not None}
    report_items = _latest_report_confusion_items(
        db,
        export_dir=export_dir,
        model_version=model_version,
        existing_pairs=existing_pairs,
        limit=item_limit,
    )
    all_items = (items + report_items)[:item_limit]
    for item in all_items:
        item["suggestion"] = build_confusion_suggestion(item)
    all_items, target_filter = _filter_confusion_items_for_target(
        db,
        all_items,
        target_cluster_id=target_cluster_id,
        target_name=target_name,
    )
    cluster_ids = {
        int(side["cluster_id"])
        for item in all_items
        for side in (item.get("left"), item.get("right"))
        if isinstance(side, dict) and side.get("cluster_id") is not None
    }
    contexts = cluster_context_by_ids(db, cluster_ids, samples_per_cluster=sample_limit)
    review_by_pair = db.face_confusion_reviews_for_pairs(
        [pair for item in all_items if (pair := _confusion_item_pair(item)) is not None],
        model_version=model_version,
    )
    reviewed_distinct = 0
    reviewed_same_person = 0
    reviewed_report_misidentification = 0
    for item in all_items:
        for side_name in ("left", "right"):
            side = item.get(side_name)
            if not isinstance(side, dict):
                continue
            context = contexts.get(int(side.get("cluster_id") or 0))
            if context:
                side.update(context)
        pair = _confusion_item_pair(item)
        review = review_by_pair.get(pair) if pair else None
        item["review"] = _review_payload(review)
        item["reviewed"] = bool(review and review.get("decision") == "distinct")
        item["reviewed_same_person"] = bool(review and review.get("decision") == "same_person")
        if item["reviewed"]:
            reviewed_distinct += 1
        if item["reviewed_same_person"]:
            reviewed_same_person += 1
        item["suggestion"] = build_confusion_suggestion(item)
        item["review_priority"] = confusion_review_priority(item)
        if item["reviewed"] and (item.get("source") == "report" or item.get("suggestion", {}).get("code") == "reported_misidentification"):
            reviewed_report_misidentification += 1
    all_items = sorted(all_items, key=confusion_priority_key)
    unresolved_items = [item for item in all_items if not item.get("reviewed")]
    summary = _confusion_summary(unresolved_items)
    summary["source_count"] = len(all_items)
    summary["prototype_count"] = int((result.get("summary") or {}).get("count") or len(items))
    summary["report_count"] = len(report_items)
    summary["reviewed_distinct"] = reviewed_distinct
    summary["reviewed_same_person"] = reviewed_same_person
    summary["reviewed_report_misidentification"] = reviewed_report_misidentification
    summary.update(confusion_suggestion_summary(all_items))
    alias_groups = label_alias_groups(all_items, limit=12)
    quality_plan = _quality_plan_snapshot(
        db,
        index_dir=index_dir,
        export_dir=export_dir,
        confusion_limit=min(12, item_limit),
    )
    return {
        "format": "FaceAlbumManager.confusion_review_pack",
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "model_type": result.get("model_type"),
        "prototype_count": result.get("prototype_count"),
        "person_count": result.get("person_count"),
        "min_similarity": float(min_similarity),
        "samples_per_side": sample_limit,
        "base_url": _normalize_base_url(base_url),
        "target_filter": target_filter,
        "summary": summary,
        "quality_plan": quality_plan,
        "label_hygiene_groups": alias_groups,
        "items": all_items,
    }


def _filter_confusion_items_for_target(
    db: Database,
    items: list[dict[str, Any]],
    *,
    target_cluster_id: int | None = None,
    target_name: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    target_id = _int_or_none(target_cluster_id)
    names: list[str] = []
    if target_name:
        names.append(str(target_name).strip())
    if target_id is not None:
        try:
            row = db.get_cluster(target_id)
        except Exception:
            row = None
        if row is not None:
            try:
                names.append(str(row["name"] or "").strip())
            except Exception:
                pass

    target_hygiene = [label_hygiene_for_name(name) for name in names if name]
    target_canonicals = {
        str(item.get("canonical") or "").strip()
        for item in target_hygiene
        if str(item.get("canonical") or "").strip()
    }
    target_normalized = {
        str(item.get("normalized") or "").strip()
        for item in target_hygiene
        if str(item.get("normalized") or "").strip()
    }
    requested = bool(target_id is not None or target_canonicals or target_normalized)
    summary = {
        "requested": requested,
        "target_cluster_id": target_id,
        "target_name": target_name,
        "target_names": sorted({name for name in names if name}),
        "target_canonicals": sorted(target_canonicals),
        "before_count": len(items),
        "after_count": len(items),
    }
    if not requested:
        return items, summary

    filtered = [item for item in items if _confusion_item_matches_target(item, target_id, target_canonicals, target_normalized)]
    summary["after_count"] = len(filtered)
    return filtered, summary


def _confusion_item_matches_target(
    item: dict[str, Any],
    target_cluster_id: int | None,
    target_canonicals: set[str],
    target_normalized: set[str],
) -> bool:
    for side_name in ("left", "right"):
        side = item.get(side_name) if isinstance(item.get(side_name), dict) else {}
        side_id = _int_or_none(side.get("cluster_id"))
        if target_cluster_id is not None and side_id == target_cluster_id:
            return True
        hygiene = label_hygiene_for_name(str(side.get("name") or ""))
        canonical = str(hygiene.get("canonical") or "").strip()
        normalized = str(hygiene.get("normalized") or "").strip()
        if canonical and canonical in target_canonicals:
            return True
        if normalized and normalized in target_normalized:
            return True
    suggestion = item.get("suggestion") if isinstance(item.get("suggestion"), dict) else {}
    label_hygiene = suggestion.get("label_hygiene") if isinstance(suggestion.get("label_hygiene"), dict) else {}
    for side_name in ("left", "right"):
        side_hygiene = label_hygiene.get(side_name) if isinstance(label_hygiene.get(side_name), dict) else {}
        canonical = str(side_hygiene.get("canonical") or "").strip()
        normalized = str(side_hygiene.get("normalized") or "").strip()
        if canonical and canonical in target_canonicals:
            return True
        if normalized and normalized in target_normalized:
            return True
    return False


def render_confusion_review_html(payload: dict[str, Any]) -> str:
    base_url = _normalize_base_url(payload.get("base_url"))
    model_version = str(payload.get("model_version") or "")
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    target_filter = payload.get("target_filter") if isinstance(payload.get("target_filter"), dict) else {}
    quality_section = _render_quality_plan_snapshot(payload.get("quality_plan"))
    alias_groups = [group for group in payload.get("label_hygiene_groups", []) if isinstance(group, dict)]
    alias_section = _render_alias_groups(alias_groups, base_url, model_version)
    items = [item for item in payload.get("items", []) if isinstance(item, dict)]
    rows = "\n".join(_render_item(item, base_url, model_version, index + 1) for index, item in enumerate(items))
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FaceAlbumManager 混淆复核包</title>
  <style>
    :root {{ color-scheme: light; font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; }}
    body {{ margin: 0; background: #f5f7fb; color: #172033; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
    header {{ display: grid; gap: 8px; margin-bottom: 18px; }}
    h1 {{ margin: 0; font-size: 24px; }}
    .meta, .hint {{ color: #687386; font-size: 13px; line-height: 1.6; }}
    .focus {{ color: #8a4b13; font-size: 13px; font-weight: 700; }}
    .summary {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 16px 0 22px; }}
    .summary div {{ padding: 12px; border: 1px solid #dbe3ee; border-radius: 8px; background: #fff; }}
    .summary b {{ display: block; font-size: 20px; }}
    .summary span {{ color: #687386; font-size: 12px; }}
    .quality-snapshot {{ display: grid; gap: 10px; margin: 0 0 22px; padding: 14px; border: 1px solid #d8e0ec; border-radius: 8px; background: #fff; }}
    .quality-snapshot h2 {{ margin: 0; font-size: 20px; }}
    .quality-snapshot .quality-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
    .quality-snapshot .quality-grid div {{ padding: 10px; border: 1px solid #e5ebf4; border-radius: 7px; background: #f8fafc; }}
    .quality-snapshot .quality-grid b {{ display: block; font-size: 16px; }}
    .quality-snapshot .quality-grid span {{ color: #687386; font-size: 12px; }}
    .quality-actions, .quality-commands {{ display: grid; gap: 6px; margin: 0; padding: 0; list-style: none; }}
    .quality-actions li, .quality-commands li {{ padding: 8px; border: 1px solid #e5ebf4; border-radius: 7px; background: #f8fafc; color: #42526b; font-size: 12px; line-height: 1.45; }}
    .quality-actions b {{ color: #172033; }}
    .alias-groups {{ display: grid; gap: 12px; margin: 0 0 22px; }}
    .alias-groups h2 {{ margin: 0; font-size: 20px; }}
    .alias-card {{ border: 1px solid #f4d58a; border-radius: 8px; background: #fffaf0; overflow: hidden; }}
    .alias-card header {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; padding: 12px 14px; border-bottom: 1px solid #f4d58a; }}
    .alias-card header b {{ font-size: 17px; }}
    .alias-meta {{ color: #7c5b14; font-size: 12px; font-weight: 700; }}
    .alias-members {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 14px 0; }}
    .alias-members a {{ border: 1px solid #ead18b; border-radius: 999px; background: #fff; color: #6f4b07; font-size: 12px; font-weight: 700; padding: 5px 8px; text-decoration: none; }}
    .alias-pairs {{ display: grid; gap: 8px; padding: 12px 14px 14px; }}
    .alias-pair {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; align-items: center; padding: 8px; border: 1px solid #ead18b; border-radius: 7px; background: #fff; }}
    .alias-pair span {{ min-width: 0; overflow-wrap: anywhere; }}
    article {{ margin-bottom: 18px; border: 1px solid #dbe3ee; border-radius: 8px; background: #fff; overflow: hidden; }}
    .pair-head {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; padding: 14px; border-bottom: 1px solid #e5ebf4; }}
    .pair-head h2 {{ margin: 0; font-size: 18px; }}
    .badges {{ display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }}
    .badge {{ padding: 3px 7px; border-radius: 999px; background: #eef2f7; color: #42526b; font-size: 12px; font-weight: 700; }}
    .badge.high {{ background: #fff2c6; color: #a16207; }}
    .badge.merge {{ background: #ffe1df; color: #c2413a; }}
    .reason {{ padding: 0 14px 12px; color: #5f6f85; font-size: 13px; line-height: 1.55; }}
    .pair-actions {{ display: flex; flex-wrap: wrap; gap: 8px; padding: 0 14px 14px; }}
    .pair-actions a, .pair-actions button, .side-link {{ border: 1px solid #c8d4e3; border-radius: 6px; background: #fff; color: #284a73; cursor: pointer; display: inline-flex; align-items: center; font: inherit; font-size: 12px; font-weight: 700; line-height: 1; padding: 8px 10px; text-decoration: none; }}
    .pair-actions button[data-review-distinct] {{ background: #284a73; border-color: #284a73; color: #fff; }}
    .pair-actions button[data-review-same-person] {{ background: #8a4b13; border-color: #8a4b13; color: #fff; }}
    .pair-actions button:disabled {{ cursor: default; opacity: .65; }}
    article.reviewed {{ border-color: #9fc7a4; }}
    article.reviewed .pair-head {{ background: #f0f8f1; }}
    article.same-person {{ border-color: #d8a75f; }}
    article.same-person .pair-head {{ background: #fff8e9; }}
    .sides {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0; border-top: 1px solid #edf1f7; }}
    .side {{ padding: 14px; border-right: 1px solid #edf1f7; }}
    .side:last-child {{ border-right: 0; }}
    .side h3 {{ margin: 0 0 4px; font-size: 16px; }}
    .side small {{ color: #687386; }}
    .samples {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 12px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 6px; background: #e8edf4; display: block; }}
    figcaption {{ margin-top: 4px; color: #5f6f85; font-size: 11px; overflow-wrap: anywhere; }}
    @media (max-width: 860px) {{ .summary {{ grid-template-columns: repeat(2, 1fr); }} .sides {{ grid-template-columns: 1fr; }} .side {{ border-right: 0; border-bottom: 1px solid #edf1f7; }} }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>FaceAlbumManager 混淆复核包</h1>
    <div class="meta">模型 {_e(payload.get("model_version"))} · 生成时间 {_e(payload.get("created_at"))} · 本地图片服务 {_e(base_url or "(relative)")}</div>
    {_target_filter_line(target_filter)}
    <div class="hint">本报告只引用本机缓存/接口，不移动、不删除、不上传原始照片。优先处理“疑似重复人物”和“评估误识别”。</div>
  </header>
  <section class="summary">
    {_summary_box(summary, "count", "风险对")}
    {_summary_box(summary, "high", "高风险")}
    {_summary_box(summary, "possible_label_alias", "疑似标签别名")}
    {_summary_box(summary, "label_quality_issue", "标签质量提示")}
    {_summary_box(summary, "likely_same_person", "疑似重复")}
    {_summary_box(summary, "reported_misidentification", "评估误识别")}
    {_summary_box(summary, "reviewed_distinct", "已确认不同")}
    {_summary_box(summary, "reviewed_report_misidentification", "已确认误识别")}
    {_summary_box(summary, "reviewed_same_person", "已标记同一人")}
  </section>
  {quality_section}
  {alias_section}
  {rows}
</main>
<script>
{_review_script(base_url)}
</script>
</body>
</html>
"""


def _target_filter_line(target_filter: dict[str, Any]) -> str:
    if not target_filter or not target_filter.get("requested"):
        return ""
    names = ", ".join(str(item) for item in target_filter.get("target_names", []) if item)
    canonicals = ", ".join(str(item) for item in target_filter.get("target_canonicals", []) if item)
    target = names or canonicals or target_filter.get("target_cluster_id") or "-"
    before = int(target_filter.get("before_count") or 0)
    after = int(target_filter.get("after_count") or 0)
    return f'<div class="focus">聚焦复核：{_e(target)} · {after} / {before} 组风险</div>'


def _quality_plan_snapshot(
    db: Database,
    *,
    index_dir: Path,
    export_dir: Path,
    confusion_limit: int,
) -> dict[str, Any]:
    try:
        from app.services.quality_gate_plan import build_quality_gate_plan

        plan = build_quality_gate_plan(
            db,
            index_dir=index_dir,
            export_dir=export_dir,
            confusion_limit=max(1, min(20, int(confusion_limit))),
            include_readiness=False,
        )
    except Exception as exc:
        return {
            "format": "FaceAlbumManager.quality_gate_plan.snapshot",
            "version": 1,
            "error": str(exc),
        }
    summary = plan.get("summary") if isinstance(plan.get("summary"), dict) else {}
    review = plan.get("confusion_review") if isinstance(plan.get("confusion_review"), dict) else {}
    return {
        "format": "FaceAlbumManager.quality_gate_plan.snapshot",
        "version": 1,
        "state": plan.get("state"),
        "label": plan.get("label"),
        "safe_for_blind_auto_classification": bool(plan.get("safe_for_blind_auto_classification")),
        "summary": {
            "model_version": summary.get("model_version"),
            "blocker_count": summary.get("blocker_count"),
            "warning_count": summary.get("warning_count"),
            "evaluation_report": summary.get("evaluation_report"),
            "evaluation_gate": summary.get("evaluation_gate"),
            "calibration_report": summary.get("calibration_report"),
            "calibration_gate": summary.get("calibration_gate"),
        },
        "quality_gate": plan.get("quality_gate") if isinstance(plan.get("quality_gate"), dict) else {},
        "confusion_review": {
            "remaining": review.get("remaining"),
            "high_remaining": review.get("high_remaining"),
            "possible_label_alias": review.get("possible_label_alias"),
            "reported_misidentification": review.get("reported_misidentification"),
            "progress": review.get("progress"),
        },
        "next_actions": _quality_plan_action_snapshots(plan.get("next_actions")),
        "recommended_commands": [str(item) for item in plan.get("recommended_commands", []) if item][:6]
        if isinstance(plan.get("recommended_commands"), list)
        else [],
    }


def _quality_plan_action_snapshots(value: Any) -> list[dict[str, Any]]:
    actions = value if isinstance(value, list) else []
    result = []
    for action in actions[:8]:
        if not isinstance(action, dict):
            continue
        result.append(
            {
                "code": action.get("code"),
                "label": action.get("label"),
                "priority": action.get("priority"),
                "state": action.get("state"),
                "detail": action.get("detail"),
                "ui": action.get("ui"),
            }
        )
    return result


def _render_quality_plan_snapshot(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    if value.get("error"):
        return f"""
  <section class="quality-snapshot">
    <h2>质量门快照</h2>
    <div class="hint">快照读取失败：{_e(value.get("error"))}</div>
  </section>
"""
    summary = value.get("summary") if isinstance(value.get("summary"), dict) else {}
    review = value.get("confusion_review") if isinstance(value.get("confusion_review"), dict) else {}
    actions = [item for item in value.get("next_actions", []) if isinstance(item, dict)]
    commands = [str(item) for item in value.get("recommended_commands", []) if item]
    action_html = "\n".join(_render_quality_action(item) for item in actions)
    command_html = "\n".join(f"<li><code>{_e(command)}</code></li>" for command in commands)
    return f"""
  <section class="quality-snapshot">
    <h2>质量门快照</h2>
    <div class="hint">这是导出复核包时的本地质量门状态，用来追溯为什么需要复核。safe_for_blind_auto_classification = {_e(value.get("safe_for_blind_auto_classification"))}</div>
    <div class="quality-grid">
      <div><b>{_e(value.get("label") or value.get("state"))}</b><span>当前状态</span></div>
      <div><b>{_e(summary.get("evaluation_gate") or "-")}</b><span>{_e(summary.get("evaluation_report") or "评估报告")}</span></div>
      <div><b>{_e(summary.get("calibration_gate") or "-")}</b><span>{_e(summary.get("calibration_report") or "校准报告")}</span></div>
      <div><b>{int(review.get("remaining") or 0)} / {int(review.get("high_remaining") or 0)}</b><span>剩余混淆 / 高风险</span></div>
    </div>
    <ul class="quality-actions">{action_html}</ul>
    <ul class="quality-commands">{command_html}</ul>
  </section>
"""


def _render_quality_action(action: dict[str, Any]) -> str:
    title = action.get("label") or action.get("code") or "下一步"
    state = action.get("state") or "-"
    priority = action.get("priority") or "-"
    detail = action.get("detail") or action.get("ui") or ""
    return f"<li><b>{_e(title)}</b> · {_e(priority)} · {_e(state)}<br />{_e(detail)}</li>"


def _render_alias_groups(alias_groups: list[dict[str, Any]], base_url: str, model_version: str) -> str:
    if not alias_groups:
        return ""
    cards = "\n".join(_render_alias_group(group, base_url, model_version, index + 1) for index, group in enumerate(alias_groups))
    return f"""
  <section class="alias-groups">
    <h2>优先复核标签别名组</h2>
    <div class="hint">这些人物名称疑似指向同一个人，或来自同一组文件夹别名。先确认每一组关系，再决定是否合并人物；导出本身只读。</div>
    {cards}
  </section>
"""


def _render_alias_group(group: dict[str, Any], base_url: str, model_version: str, index: int) -> str:
    members = [item for item in group.get("members", []) if isinstance(item, dict)]
    pairs = [item for item in group.get("pairs", []) if isinstance(item, dict)]
    canonical = str(group.get("canonical") or f"别名组 {index}")
    member_html = "\n".join(_render_alias_member(member, base_url) for member in members)
    pair_html = "\n".join(_render_alias_pair(pair, base_url, model_version) for pair in pairs)
    return f"""
    <article class="alias-card">
      <header>
        <b>{index}. {_e(canonical)}</b>
        <span class="alias-meta">{int(group.get("pending_pair_count") or 0)} 待确认 / {int(group.get("pair_count") or 0)} 关系</span>
      </header>
      <div class="alias-members">{member_html}</div>
      <div class="alias-pairs">{pair_html}</div>
    </article>
"""


def _render_alias_member(member: dict[str, Any], base_url: str) -> str:
    cluster_id = _side_cluster_id(member)
    label = f"{member.get('name') or cluster_id or '-'} · {int(member.get('face_count') or 0)} 人脸"
    return f'<a href="{_e(_cluster_url(base_url, cluster_id))}" target="_blank" rel="noopener">{_e(label)}</a>'


def _render_alias_pair(pair: dict[str, Any], base_url: str, model_version: str) -> str:
    left_id = _int_or_none(pair.get("left_cluster_id"))
    right_id = _int_or_none(pair.get("right_cluster_id"))
    left = {"cluster_id": left_id, "name": pair.get("left_name")}
    right = {"cluster_id": right_id, "name": pair.get("right_name")}
    review = str(pair.get("review_decision") or "待确认")
    if review == "same_person":
        review = "已标记同一人"
    elif review == "distinct":
        review = "已确认不同人"
    item = {
        "left": left,
        "right": right,
        "similarity": pair.get("similarity"),
        "reason": pair.get("alias_basis") or pair.get("source") or "alias group review",
    }
    return f"""
        <div class="alias-pair">
          <span>{_e(left.get("name"))} ↔ {_e(right.get("name"))}<br /><small>{_e(review)} · {_e(pair.get("risk") or "review")} · 误识别 {int(pair.get("misidentified_count") or 0)}</small></span>
          {_render_pair_actions(item, left, right, base_url, model_version)}
        </div>
"""


def _render_item(item: dict[str, Any], base_url: str, model_version: str, index: int) -> str:
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    suggestion = item.get("suggestion") if isinstance(item.get("suggestion"), dict) else {}
    risk = str(item.get("risk") or "review")
    tone = str(suggestion.get("tone") or "neutral")
    similarity = item.get("similarity")
    similarity_text = "" if similarity is None else f" · 相似度 {float(similarity):.4f}"
    source_text = " · 来自评估报告" if item.get("source") == "report" else ""
    actions = _render_pair_actions(item, left, right, base_url, model_version)
    article_class = "reviewed" if item.get("reviewed") else "same-person" if item.get("reviewed_same_person") else ""
    return f"""
  <article class="{_e(article_class)}">
    <div class="pair-head">
      <h2>{index}. {_e(left.get("name"))} ↔ {_e(right.get("name"))}</h2>
      <div class="badges">
        <span class="badge {_e(risk)}">{_e(risk)}</span>
        <span class="badge {_e(tone)}">{_e(suggestion.get("label") or suggestion.get("code") or "review")}</span>
      </div>
    </div>
    <div class="reason">{_e(item.get("reason") or "")}{_e(similarity_text)}{_e(source_text)}<br />{_e(suggestion.get("action_hint") or "")}</div>
    {actions}
    <div class="sides">
      {_render_side(left, base_url)}
      {_render_side(right, base_url)}
    </div>
  </article>
"""


def _render_pair_actions(
    item: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    base_url: str,
    model_version: str,
) -> str:
    left_id = _side_cluster_id(left)
    right_id = _side_cluster_id(right)
    if left_id is None or right_id is None:
        return ""
    similarity = item.get("similarity")
    similarity_attr = "" if similarity is None else f' data-similarity="{_e(float(similarity))}"'
    reason = str(item.get("reason") or item.get("report_name") or "confusion review pack")
    return f"""
    <div class="pair-actions">
      <a href="{_e(_cluster_url(base_url, left_id))}" target="_blank" rel="noopener">打开左侧人物</a>
      <a href="{_e(_cluster_url(base_url, right_id))}" target="_blank" rel="noopener">打开右侧人物</a>
      <a href="{_e(_confusion_url(base_url, left_id))}" target="_blank" rel="noopener">回到复核面板</a>
      <button
        type="button"
        data-review-distinct="1"
        data-review-decision="distinct"
        data-left="{left_id}"
        data-right="{right_id}"
        data-left-name="{_e(left.get("name"))}"
        data-right-name="{_e(right.get("name"))}"
        data-model-version="{_e(model_version)}"
        data-reason="{_e(reason)}"
        {similarity_attr}
      >确认不同人</button>
      <button
        type="button"
        data-review-same-person="1"
        data-review-decision="same_person"
        data-left="{left_id}"
        data-right="{right_id}"
        data-left-name="{_e(left.get("name"))}"
        data-right-name="{_e(right.get("name"))}"
        data-model-version="{_e(model_version)}"
        data-reason="{_e(reason)}"
        {similarity_attr}
      >标记同一人</button>
    </div>
"""


def _render_side(side: dict[str, Any], base_url: str) -> str:
    samples = [sample for sample in side.get("samples", []) if isinstance(sample, dict)]
    sample_html = "\n".join(_render_sample(sample, base_url) for sample in samples)
    meta = (
        f"{int(side.get('face_count') or 0)} 人脸 · "
        f"{int(side.get('image_count') or 0)} 照片 · "
        f"{int(side.get('video_count') or 0)} 视频"
    )
    return f"""
      <section class="side">
        <h3>{_e(side.get("name"))}</h3>
        <small>{_e(meta)}</small>
        <div><a class="side-link" href="{_e(_cluster_url(base_url, _side_cluster_id(side)))}" target="_blank" rel="noopener">打开这个人物</a></div>
        <div class="samples">{sample_html}</div>
      </section>
"""


def _render_sample(sample: dict[str, Any], base_url: str) -> str:
    src = _image_url(sample.get("face_url"), base_url)
    quality = sample.get("quality_score")
    quality_text = "" if quality is None else f" · {float(quality):.0%}"
    return f"""
          <figure>
            <img src="{_e(src)}" loading="lazy" alt="" />
            <figcaption>{_e(sample.get("filename"))}{_e(quality_text)}</figcaption>
          </figure>
"""


def _side_cluster_id(side: dict[str, Any] | None) -> int | None:
    if not isinstance(side, dict):
        return None
    return _int_or_none(side.get("cluster_id"))


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _cluster_url(base_url: str, cluster_id: int | None) -> str:
    if cluster_id is None:
        return base_url or "/"
    query = f"cluster={int(cluster_id)}&quality=all"
    return f"{base_url or ''}/?{query}"


def _confusion_url(base_url: str, cluster_id: int | None) -> str:
    query_args = ["open=confusions"]
    if cluster_id is not None:
        query_args.append(f"cluster={int(cluster_id)}")
        query_args.append("quality=all")
    return f"{base_url or ''}/?{'&'.join(query_args)}"


def _review_script(base_url: str) -> str:
    api_url = f"{base_url.rstrip('/')}/api/face-model/confusions/review" if base_url else "/api/face-model/confusions/review"
    return f"""
(() => {{
  const endpoint = {_js(api_url)};
  document.addEventListener("click", async (event) => {{
    const button = event.target.closest("button[data-review-decision]");
    if (!button) return;
    const leftName = button.dataset.leftName || button.dataset.left || "";
    const rightName = button.dataset.rightName || button.dataset.right || "";
    const decision = button.dataset.reviewDecision || "distinct";
    const decisionLabel = decision === "same_person" ? "同一人/重复人物" : "不同人";
    if (!window.confirm(`确认将「${{leftName}}」和「${{rightName}}」标记为${{decisionLabel}}？此操作会写入本地数据库，并由后端先备份数据库。`)) {{
      return;
    }}
    const payload = {{
      left_cluster_id: Number(button.dataset.left),
      right_cluster_id: Number(button.dataset.right),
      model_version: button.dataset.modelVersion || null,
      decision,
      reason: button.dataset.reason || "confusion review pack",
      similarity: button.dataset.similarity ? Number(button.dataset.similarity) : null,
      note: decision === "same_person" ? "Marked as same person from exported confusion review pack" : "Marked as distinct from exported confusion review pack"
    }};
    const original = button.textContent;
    button.disabled = true;
    button.textContent = "写入中...";
    try {{
      const response = await fetch(endpoint, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      if (!response.ok) {{
        throw new Error(await response.text() || response.statusText);
      }}
      button.textContent = decision === "same_person" ? "已标记同一人" : "已确认不同人";
      button.closest("article")?.classList.add(decision === "same_person" ? "same-person" : "reviewed");
    }} catch (error) {{
      button.disabled = false;
      button.textContent = original;
      window.alert(String(error));
    }}
  }});
}})();
"""


def _js(value: Any) -> str:
    return json.dumps("" if value is None else str(value), ensure_ascii=False)


def _summary_box(summary: dict[str, Any], key: str, label: str) -> str:
    return f"<div><b>{int(summary.get(key) or 0)}</b><span>{_e(label)}</span></div>"


def _latest_report_confusion_items(
    db: Database,
    *,
    export_dir: Path,
    model_version: str,
    existing_pairs: set[tuple[int, int]],
    limit: int,
) -> list[dict[str, Any]]:
    candidates = _latest_report_confusion_candidates(export_dir=export_dir, model_version=model_version)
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


def _latest_report_confusion_candidates(*, export_dir: Path, model_version: str) -> list[dict[str, Any]]:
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
    valid_paths = [path for path in paths if path.is_file()]
    for path in sorted(valid_paths, key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        report_version = str(data.get("index_model_version") or "").strip()
        if model_version and report_version != model_version:
            continue
        if not _report_has_usable_quality_evidence(data):
            continue
        data["_report_name"] = path.name
        return data
    return None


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


def _is_timestamped_evaluation_report_name(name: str) -> bool:
    if not name.startswith("evaluation_") or name.startswith("evaluation_compare_") or not name.endswith(".json"):
        return False
    suffix = name[len("evaluation_") : -len(".json")]
    return len(suffix) >= 8 and suffix[:8].isdigit()


def _iter_evaluation_report_files(export_dir: Path) -> list[Path]:
    if not export_dir.exists():
        return []
    return [
        path
        for path in export_dir.rglob("evaluation_*.json")
        if _is_timestamped_evaluation_report_name(path.name)
    ]


def _iter_calibration_report_files(export_dir: Path) -> list[Path]:
    if not export_dir.exists():
        return []
    return list(export_dir.glob("calibration_*.json"))


def _confusion_item_pair(item: dict[str, Any]) -> tuple[int, int] | None:
    left = item.get("left") if isinstance(item, dict) else None
    right = item.get("right") if isinstance(item, dict) else None
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    try:
        left_id = int(left.get("cluster_id"))
        right_id = int(right.get("cluster_id"))
    except (TypeError, ValueError):
        return None
    if left_id == right_id:
        return None
    return (left_id, right_id) if left_id < right_id else (right_id, left_id)


def _confusion_summary(items: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "count": len(items),
        "high": sum(1 for item in items if item.get("risk") == "high"),
        "medium": sum(1 for item in items if item.get("risk") == "medium"),
        "low": sum(1 for item in items if item.get("risk") == "low"),
    }


def _review_payload(row: Any | None) -> dict[str, Any] | None:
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


def _current_face_model_version(index_dir: Path) -> str:
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.exists():
        return ""
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("model_version") or data.get("version") or "").strip()


def _normalize_base_url(value: Any) -> str:
    text = str(value or "").strip()
    if text:
        return text.rstrip("/")
    server_info = DATA_DIR / "server.json"
    try:
        data = json.loads(server_info.read_text(encoding="utf-8-sig"))
        url = str(data.get("url") or "").strip()
        if url:
            return url.rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:8765"


def _image_url(value: Any, base_url: str) -> str:
    url = str(value or "")
    if not url:
        return ""
    if url.startswith("http://") or url.startswith("https://"):
        return url
    return f"{base_url}{url}" if base_url else url


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)
