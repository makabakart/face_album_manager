from __future__ import annotations

import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.paths import BACKUP_DIR, EXPORT_DIR, FACE_MODEL_DIR, PROJECT_ROOT
from app.models.database import Database
from app.services.face_index import MANIFEST_FILE


DECISION_FORMAT = "FaceAlbumManager.confusion_review_decisions"
PACK_FORMAT = "FaceAlbumManager.confusion_review_pack"
VALID_DECISIONS = {"distinct", "same_person"}
SKIP_DECISIONS = {"", "skip", "pending", "needs_review", "unknown"}
PREFILL_MODES = {"none", "same-canonical"}


def export_confusion_review_decision_template(
    pack_path: Path,
    *,
    output_dir: Path = EXPORT_DIR,
    prefill: str = "none",
) -> dict[str, Any]:
    payload = _read_json_object(pack_path)
    template = build_confusion_review_decision_template(payload, source_path=pack_path, prefill=prefill)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_path = output_dir / f"confusion_decisions_{stamp}.json"
    html_path = output_dir / f"confusion_decisions_{stamp}.html"
    output_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_confusion_review_decision_editor(template), encoding="utf-8")
    return {
        "ok": True,
        "format": DECISION_FORMAT + "_export",
        "version": 1,
        "created_at": template["created_at"],
        "source_pack": str(pack_path),
        "json_path": str(output_path),
        "html_path": str(html_path),
        "decision_count": len(template.get("decisions", [])),
        "prefill": template.get("prefill", {}),
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def build_confusion_review_decision_template(
    pack: dict[str, Any],
    *,
    source_path: Path | None = None,
    prefill: str = "none",
) -> dict[str, Any]:
    if pack.get("format") != PACK_FORMAT:
        raise ValueError("input is not a FaceAlbumManager confusion review pack")
    decisions = _extract_pack_decision_rows(pack)
    prefill_summary = _prefill_decisions(decisions, prefill)
    source_name = source_path.name if source_path else str(pack.get("source_pack") or "")
    source_sha256 = _sha256_file(source_path) if source_path and source_path.exists() else None
    return {
        "format": DECISION_FORMAT,
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_pack": source_name,
        "source_pack_sha256": source_sha256,
        "model_version": str(pack.get("model_version") or "").strip(),
        "target_filter": pack.get("target_filter") if isinstance(pack.get("target_filter"), dict) else {},
        "quality_snapshot": _compact_quality_snapshot(pack.get("quality_plan")),
        "human_instructions": [
            "Set decision to distinct or same_person.",
            "Prefilled decisions are local suggestions only; review them before applying.",
            "Leave decision blank, skip, pending, needs_review, or unknown to ignore the row.",
            "Applying this file writes only local SQLite face_confusion_review rows after a database backup.",
            "It never moves, deletes, renames, or uploads original media files.",
        ],
        "allowed_decisions": sorted(VALID_DECISIONS),
        "allowed_prefill_modes": sorted(PREFILL_MODES),
        "prefill": prefill_summary,
        "decisions": decisions,
    }


def save_confusion_review_decisions_payload(
    payload: dict[str, Any],
    *,
    output_dir: Path = EXPORT_DIR,
) -> dict[str, Any]:
    rows = _normalize_decision_payload(payload, current_model_version=_current_face_model_version())
    output = dict(payload)
    output["format"] = DECISION_FORMAT
    output["version"] = int(output.get("version") or 1)
    output["updated_at"] = datetime.now(timezone.utc).isoformat()
    output["decisions"] = rows
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_path = output_dir / f"confusion_decisions_{stamp}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "format": DECISION_FORMAT + "_saved",
        "version": 1,
        "json_path": str(output_path),
        "name": output_path.name,
        "decision_count": len(rows),
        "applyable_hint_count": sum(1 for row in rows if str(row.get("decision") or "").strip().lower() in VALID_DECISIONS),
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def list_confusion_decision_exports(
    db: Database,
    output_dir: Path = EXPORT_DIR,
    *,
    limit: int = 20,
    current_model_version: str | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    item_limit = _bounded_limit(limit, default=20, maximum=200)
    items: list[dict[str, Any]] = []
    if output_dir.exists() and output_dir.is_dir():
        candidates = sorted(
            output_dir.glob("confusion_decisions_*.json"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            items.append(
                _confusion_decision_export_summary(
                    db,
                    path,
                    current_model_version=current_model_version,
                )
            )
            if len(items) >= item_limit:
                break
    recommended = _recommended_decision_apply_candidate(items)
    return {
        "format": "FaceAlbumManager.confusion_review_decision_exports",
        "version": 1,
        "output_dir": str(output_dir),
        "count": len(items),
        "preview_ok_count": sum(1 for item in items if item.get("preview_ok")),
        "apply_blocked_count": sum(1 for item in items if item.get("apply_blocked")),
        "needs_confirmation_count": sum(1 for item in items if item.get("requires_confirmation")),
        "applyable_count": sum(int(item.get("applyable_count") or 0) for item in items),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "recommended_apply_candidate": recommended,
        "exports": items,
    }


def render_confusion_review_decision_editor(payload: dict[str, Any]) -> str:
    title = "FaceAlbumManager Review Decisions"
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    source_pack = html.escape(str(payload.get("source_pack") or ""), quote=True)
    model_version = html.escape(str(payload.get("model_version") or ""), quote=True)
    row_count = len(payload.get("decisions", [])) if isinstance(payload.get("decisions"), list) else 0
    prefill = payload.get("prefill") if isinstance(payload.get("prefill"), dict) else {}
    prefill_mode = html.escape(str(prefill.get("mode") or "none"), quote=True)
    prefill_count = int(prefill.get("prefilled_count") or 0)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{ color-scheme: light; font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; }}
    body {{ margin: 0; background: #f6f8fb; color: #172033; }}
    main {{ max-width: 1080px; margin: 0 auto; padding: 22px; }}
    header {{ display: grid; gap: 8px; margin-bottom: 14px; }}
    h1 {{ margin: 0; font-size: 24px; }}
    .meta, .hint, .status {{ color: #667085; font-size: 13px; line-height: 1.55; }}
    .toolbar {{ position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 0 14px; background: #f6f8fb; border-bottom: 1px solid #d9e1ec; }}
    button {{ border: 1px solid #c8d4e3; border-radius: 6px; background: #fff; color: #243b53; cursor: pointer; font: inherit; font-size: 13px; font-weight: 700; padding: 8px 10px; }}
    button.primary {{ background: #234a73; border-color: #234a73; color: #fff; }}
    button.warning {{ background: #8a4b13; border-color: #8a4b13; color: #fff; }}
    button:disabled {{ cursor: default; opacity: .55; }}
    .counter {{ display: flex; flex-wrap: wrap; gap: 8px; margin-left: auto; }}
    .counter span {{ border: 1px solid #dbe3ee; border-radius: 999px; background: #fff; color: #475467; font-size: 12px; font-weight: 700; padding: 5px 8px; }}
    .list {{ display: grid; gap: 10px; margin-top: 16px; }}
    article {{ border: 1px solid #dbe3ee; border-radius: 8px; background: #fff; overflow: hidden; }}
    article.same_person {{ border-color: #d8a75f; }}
    article.distinct {{ border-color: #8db894; }}
    .row-head {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; align-items: start; padding: 12px; border-bottom: 1px solid #edf1f7; }}
    .row-head b {{ display: block; overflow-wrap: anywhere; }}
    .row-head small {{ color: #667085; }}
    .badge {{ border-radius: 999px; background: #eef2f7; color: #475467; font-size: 12px; font-weight: 700; padding: 4px 8px; }}
    .badge.high {{ background: #fff2c6; color: #9a5b00; }}
    .row-body {{ display: grid; gap: 10px; padding: 12px; }}
    .evidence {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .side {{ min-width: 0; border: 1px solid #e4eaf3; border-radius: 8px; background: #f8fafc; padding: 10px; }}
    .side h2 {{ margin: 0 0 4px; font-size: 15px; overflow-wrap: anywhere; }}
    .side small {{ color: #667085; }}
    .thumbs {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; margin-top: 8px; }}
    figure {{ margin: 0; min-width: 0; }}
    img {{ width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 6px; background: #e8edf4; display: block; }}
    figcaption {{ margin-top: 3px; color: #667085; font-size: 10px; overflow-wrap: anywhere; }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .actions button.selected {{ outline: 3px solid rgba(35, 74, 115, .18); }}
    textarea {{ box-sizing: border-box; min-height: 58px; resize: vertical; width: 100%; border: 1px solid #c8d4e3; border-radius: 6px; font: inherit; padding: 8px; }}
    pre {{ max-height: 220px; overflow: auto; border: 1px solid #dbe3ee; border-radius: 8px; background: #fff; color: #243b53; padding: 10px; white-space: pre-wrap; }}
    @media (max-width: 760px) {{ .evidence {{ grid-template-columns: 1fr; }} .thumbs {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>{title}</h1>
    <div class="meta">Source pack: {source_pack} / model: {model_version} / rows: {row_count} / prefill: {prefill_mode} ({prefill_count})</div>
    <div class="hint">Choose same_person or distinct for rows you have reviewed. Empty rows are skipped. Saving through the local API only writes an edited decisions JSON; Apply performs a dry-run/apply flow and the backend creates a SQLite backup before writing review rows.</div>
  </header>
  <section class="toolbar">
    <button class="primary" type="button" id="download-json">Download JSON</button>
    <button type="button" id="save-json">Save to exports</button>
    <button type="button" id="dry-run">Dry run saved JSON</button>
    <button class="warning" type="button" id="apply">Apply saved JSON</button>
    <button type="button" id="clear">Clear decisions</button>
    <div class="counter">
      <span id="count-same">same 0</span>
      <span id="count-distinct">distinct 0</span>
      <span id="count-pending">pending 0</span>
    </div>
  </section>
  <div class="status" id="status">Ready.</div>
  <section class="list" id="list"></section>
  <pre id="result" hidden></pre>
</main>
<script>
const initialPayload = {data_json};
const state = JSON.parse(JSON.stringify(initialPayload));
let savedName = "";
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
function setStatus(text) {{ statusEl.textContent = text; }}
function apiBase() {{ return location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8765"; }}
function cleanDecision(value) {{ return String(value || "").trim().toLowerCase(); }}
function updateCounters() {{
  const rows = Array.isArray(state.decisions) ? state.decisions : [];
  const same = rows.filter((row) => cleanDecision(row.decision) === "same_person").length;
  const distinct = rows.filter((row) => cleanDecision(row.decision) === "distinct").length;
  document.getElementById("count-same").textContent = `same ${{same}}`;
  document.getElementById("count-distinct").textContent = `distinct ${{distinct}}`;
  document.getElementById("count-pending").textContent = `pending ${{rows.length - same - distinct}}`;
}}
function rowLabel(row) {{
  return `${{row.index || ""}}. ${{row.left_name || row.left_cluster_id}} -> ${{row.right_name || row.right_cluster_id}}`;
}}
function render() {{
  const list = document.getElementById("list");
  list.innerHTML = "";
  const rows = Array.isArray(state.decisions) ? state.decisions : [];
  rows.forEach((row, index) => {{
    const article = document.createElement("article");
    article.className = cleanDecision(row.decision);
    const head = document.createElement("div");
    head.className = "row-head";
    const title = document.createElement("div");
    title.innerHTML = `<b>${{escapeHtml(rowLabel(row))}}</b><small>#${{row.left_cluster_id}} / #${{row.right_cluster_id}} / source ${{escapeHtml(row.source || "-")}} / misidentified ${{Number(row.misidentified_count || 0)}}</small>`;
    const badge = document.createElement("span");
    badge.className = `badge ${{row.risk || ""}}`;
    badge.textContent = row.risk || "review";
    head.append(title, badge);
    const body = document.createElement("div");
    body.className = "row-body";
    const evidence = document.createElement("div");
    evidence.className = "evidence";
    evidence.appendChild(sideEvidence(row, "left"));
    evidence.appendChild(sideEvidence(row, "right"));
    const actions = document.createElement("div");
    actions.className = "actions";
    [["same_person", "Same person"], ["distinct", "Different people"], ["", "Skip"]].forEach(([value, label]) => {{
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      if (cleanDecision(row.decision) === value) button.classList.add("selected");
      button.addEventListener("click", () => {{
        row.decision = value;
        savedName = "";
        render();
      }});
      actions.appendChild(button);
    }});
    const note = document.createElement("textarea");
    note.placeholder = "Optional note";
    note.value = row.note || "";
    note.addEventListener("input", () => {{ row.note = note.value; savedName = ""; }});
    const meta = document.createElement("small");
    meta.textContent = `reason: ${{row.reason || "-"}} / similarity: ${{row.similarity ?? "-"}}`;
    body.append(evidence, actions, note, meta);
    article.append(head, body);
    list.appendChild(article);
  }});
  updateCounters();
}}
function escapeHtml(value) {{
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}}[char]));
}}
function sideEvidence(row, side) {{
  const element = document.createElement("section");
  element.className = "side";
  const name = row[`${{side}}_name`] || row[`${{side}}_cluster_id`] || "-";
  const faces = Number(row[`${{side}}_face_count`] || 0);
  const images = Number(row[`${{side}}_image_count`] || 0);
  const videos = Number(row[`${{side}}_video_count`] || 0);
  element.innerHTML = `<h2>${{escapeHtml(name)}}</h2><small>#${{row[`${{side}}_cluster_id`]}} / faces ${{faces}} / images ${{images}} / videos ${{videos}}</small>`;
  const thumbs = document.createElement("div");
  thumbs.className = "thumbs";
  const samples = Array.isArray(row[`${{side}}_samples`]) ? row[`${{side}}_samples`] : [];
  samples.slice(0, 8).forEach((sample) => {{
    const figure = document.createElement("figure");
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = "";
    img.src = sampleUrl(sample.face_url);
    const caption = document.createElement("figcaption");
    caption.textContent = `${{sample.filename || ""}}${{sample.quality_score == null ? "" : " / " + Math.round(Number(sample.quality_score) * 100) + "%"}}`;
    figure.append(img, caption);
    thumbs.appendChild(figure);
  }});
  if (!samples.length) {{
    const empty = document.createElement("small");
    empty.textContent = "No sample thumbnails in this pack.";
    thumbs.appendChild(empty);
  }}
  element.appendChild(thumbs);
  return element;
}}
function sampleUrl(value) {{
  const url = String(value || "");
  if (!url || url.startsWith("http://") || url.startsWith("https://") || url.startsWith("data:")) return url;
  return url.startsWith("/") ? `${{apiBase()}}${{url}}` : url;
}}
function currentPayload() {{
  return {{ ...state, updated_at: new Date().toISOString() }};
}}
function downloadJson() {{
  const blob = new Blob([JSON.stringify(currentPayload(), null, 2)], {{ type: "application/json;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `confusion_decisions_edited_${{new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14)}}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}}
async function saveJson() {{
  setStatus("Saving decisions JSON to exports...");
  const response = await fetch(`${{apiBase()}}/api/face-model/confusions/decisions/save`, {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ payload: currentPayload() }}),
  }});
  if (!response.ok) throw new Error(await response.text() || response.statusText);
  const result = await response.json();
  savedName = result.name || (result.json_path || "").split(/[\\\\/]/).pop();
  showResult(result);
  setStatus(`Saved ${{savedName || "decisions JSON"}}. Dry run before applying.`);
  return savedName;
}}
async function runApply(dryRun) {{
  if (!savedName) await saveJson();
  if (!savedName) throw new Error("No saved decisions JSON name returned.");
  const confirmedReview = !dryRun && window.confirm("I have reviewed the saved decisions. Apply them to local SQLite after backend backup?");
  if (!dryRun && !confirmedReview) return;
  setStatus(dryRun ? "Running dry run..." : "Applying decisions...");
  const response = await fetch(`${{apiBase()}}/api/face-model/confusions/decisions/apply`, {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ decision_name: savedName, dry_run: !!dryRun, confirm_reviewed: !!confirmedReview }}),
  }});
  if (!response.ok) throw new Error(await response.text() || response.statusText);
  const result = await response.json();
  showResult(result);
  setStatus(dryRun ? `Dry run: ${{result.applyable_count || 0}} applyable.` : `Applied: ${{result.applied_count || 0}} decisions.`);
}}
function showResult(result) {{
  resultEl.hidden = false;
  resultEl.textContent = JSON.stringify(result, null, 2);
}}
document.getElementById("download-json").addEventListener("click", downloadJson);
document.getElementById("save-json").addEventListener("click", () => saveJson().catch((error) => {{ setStatus(String(error)); downloadJson(); }}));
document.getElementById("dry-run").addEventListener("click", () => runApply(true).catch((error) => setStatus(String(error))));
document.getElementById("apply").addEventListener("click", () => runApply(false).catch((error) => setStatus(String(error))));
document.getElementById("clear").addEventListener("click", () => {{
  (state.decisions || []).forEach((row) => {{ row.decision = ""; }});
  savedName = "";
  render();
}});
render();
</script>
</body>
</html>
"""


def preview_confusion_review_decisions(
    db: Database,
    decisions_path: Path,
    *,
    current_model_version: str | None = None,
) -> dict[str, Any]:
    payload = _read_json_object(decisions_path)
    normalized = _normalize_decision_payload(
        payload,
        current_model_version=(current_model_version or _current_face_model_version()).strip(),
    )
    preview = _preview_confusion_review_normalized_rows(
        db,
        normalized,
        input_path=str(decisions_path),
        model_version=str(payload.get("model_version") or current_model_version or "").strip(),
    )
    source_pack_integrity = _source_pack_integrity(payload, decisions_path)
    preview["source_pack_integrity"] = source_pack_integrity
    if source_pack_integrity.get("blocks_apply"):
        preview["ok"] = False
    preview["review_confirmation"] = _review_confirmation_summary(
        payload,
        preview.get("valid_decisions", []),
    )
    preview["apply_impact"] = _decision_apply_impact(
        db,
        payload,
        normalized,
        preview.get("valid_decisions", []),
    )
    return preview


def preview_confusion_review_rows(
    db: Database,
    rows: list[dict[str, Any]],
    *,
    current_model_version: str | None = None,
    input_path: str = "memory",
) -> dict[str, Any]:
    default_model_version = str(current_model_version or _current_face_model_version()).strip()
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(rows, start=1):
        row = dict(item)
        row["index"] = int(row.get("index") or index)
        row["decision"] = str(row.get("decision") or "").strip().lower()
        row["model_version"] = str(row.get("model_version") or default_model_version).strip()
        normalized.append(row)
    return _preview_confusion_review_normalized_rows(
        db,
        normalized,
        input_path=input_path,
        model_version=default_model_version,
    )


def _preview_confusion_review_normalized_rows(
    db: Database,
    normalized: list[dict[str, Any]],
    *,
    input_path: str,
    model_version: str,
) -> dict[str, Any]:
    valid: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    missing_clusters: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for row in normalized:
        decision = str(row.get("decision") or "").strip().lower()
        if decision in SKIP_DECISIONS:
            skipped.append({**row, "skip_reason": "empty_or_skip_decision"})
            continue
        if decision not in VALID_DECISIONS:
            invalid.append({**row, "error": "decision must be distinct or same_person"})
            continue
        try:
            left_id = int(row.get("left_cluster_id"))
            right_id = int(row.get("right_cluster_id"))
            cluster_a_id, cluster_b_id = db.confusion_pair(left_id, right_id)
        except Exception as exc:
            invalid.append({**row, "error": str(exc)})
            continue
        model_version = str(row.get("model_version") or "").strip()
        key = (cluster_a_id, cluster_b_id, model_version)
        if key in seen:
            skipped.append({**row, "skip_reason": "duplicate_pair"})
            continue
        seen.add(key)
        missing = []
        if db.get_cluster(cluster_a_id) is None:
            missing.append(cluster_a_id)
        if db.get_cluster(cluster_b_id) is None:
            missing.append(cluster_b_id)
        if missing:
            missing_clusters.append({**row, "missing_cluster_ids": missing})
            continue
        valid.append(
            {
                **row,
                "left_cluster_id": cluster_a_id,
                "right_cluster_id": cluster_b_id,
                "decision": decision,
                "model_version": model_version,
            }
        )
    consistency_conflicts = _decision_consistency_conflicts(db, valid)
    return {
        "ok": not invalid and not missing_clusters and not consistency_conflicts,
        "format": "FaceAlbumManager.confusion_review_decisions_preview",
        "version": 1,
        "input_path": input_path,
        "model_version": str(model_version or "").strip(),
        "total_rows": len(normalized),
        "applyable_count": len(valid),
        "skipped_count": len(skipped),
        "invalid_count": len(invalid),
        "missing_cluster_count": len(missing_clusters),
        "consistency_conflict_count": len(consistency_conflicts),
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "valid_decisions": valid,
        "skipped": skipped,
        "invalid": invalid,
        "missing_clusters": missing_clusters,
        "consistency_conflicts": consistency_conflicts,
    }


def apply_confusion_review_decisions(
    db: Database,
    decisions_path: Path,
    *,
    dry_run: bool = False,
    current_model_version: str | None = None,
    confirm_reviewed: bool = False,
) -> dict[str, Any]:
    preview = preview_confusion_review_decisions(
        db,
        decisions_path,
        current_model_version=current_model_version,
    )
    if not preview["ok"]:
        return {
            **preview,
            "ok": False,
            "dry_run": bool(dry_run),
            "applied_count": 0,
            "message": _preview_block_message(preview),
        }
    valid_decisions = [row for row in preview.get("valid_decisions", []) if isinstance(row, dict)]
    if dry_run or not valid_decisions:
        return {
            **preview,
            "ok": True,
            "dry_run": bool(dry_run),
            "applied_count": 0,
            "backup": None,
            "operation_ids": [],
            "message": "dry run only" if dry_run else "no applyable decisions",
        }
    if _preview_requires_review_confirmation(preview) and not confirm_reviewed:
        return {
            **preview,
            "ok": False,
            "dry_run": False,
            "applied_count": 0,
            "backup": None,
            "operation_ids": [],
            "requires_confirmation": True,
            "confirmation_field": "confirm_reviewed",
            "will_write_database": False,
            "message": "review confirmation required before applying prefilled decisions",
        }

    backup = _backup_database(db, "before-confusion-decisions")
    applied: list[dict[str, Any]] = []
    operation_ids: list[int] = []
    for row in valid_decisions:
        left_id = int(row["left_cluster_id"])
        right_id = int(row["right_cluster_id"])
        model_version = str(row.get("model_version") or "").strip()
        before = db.get_face_confusion_review_exact(left_id, right_id, model_version=model_version)
        review_id = db.upsert_face_confusion_review(
            left_id,
            right_id,
            model_version=model_version,
            decision=str(row["decision"]),
            similarity=row.get("similarity"),
            reason=str(row.get("reason") or "confusion_decisions_import"),
            note=str(row.get("note") or "Imported from local confusion review decisions file"),
        )
        after = db.get_face_confusion_review(left_id, right_id, model_version=model_version)
        operation_id = db.log_operation(
            "review_face_confusion",
            source_cluster=str(left_id),
            target_cluster=str(right_id),
            payload={
                "review_id": review_id,
                "model_version": model_version,
                "decision": str(row["decision"]),
                "left_cluster_id": left_id,
                "right_cluster_id": right_id,
                "left_name": row.get("left_name"),
                "right_name": row.get("right_name"),
                "similarity": row.get("similarity"),
                "reason": str(row.get("reason") or "confusion_decisions_import"),
                "note": str(row.get("note") or "Imported from local confusion review decisions file"),
                "import_path": str(decisions_path),
                "batch_decision_count": len(valid_decisions),
                "before": _review_payload(before),
                "after": _review_payload(after),
                "backup_path": backup["path"],
            },
        )
        operation_ids.append(operation_id)
        applied.append(
            {
                "operation_id": operation_id,
                "review_id": review_id,
                "left_cluster_id": left_id,
                "right_cluster_id": right_id,
                "decision": str(row["decision"]),
                "model_version": model_version,
            }
        )
    return {
        **preview,
        "ok": True,
        "dry_run": False,
        "applied_count": len(applied),
        "applied": applied,
        "operation_ids": operation_ids,
        "backup": backup,
        "will_write_database": True,
        "confirm_reviewed": bool(confirm_reviewed),
        "message": "applied local confusion review decisions",
    }


def _confusion_decision_export_summary(
    db: Database,
    path: Path,
    *,
    current_model_version: str | None = None,
) -> dict[str, Any]:
    stat = path.stat()
    html_path = path.with_suffix(".html")
    base: dict[str, Any] = {
        "name": path.name,
        "path": str(path),
        "json_name": path.name,
        "json_path": str(path),
        "html_name": html_path.name if html_path.exists() else None,
        "html_path": str(html_path) if html_path.exists() else None,
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256_file(path),
        "html_sha256": _sha256_file(html_path) if html_path.exists() else None,
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }
    try:
        payload = _read_json_object(path)
        if payload.get("format") != DECISION_FORMAT:
            raise ValueError("input is not a FaceAlbumManager confusion review decisions file")
        preview = preview_confusion_review_decisions(
            db,
            path,
            current_model_version=current_model_version,
        )
    except Exception as exc:
        return {
            **base,
            "ok": False,
            "preview_ok": False,
            "apply_blocked": True,
            "blockers": ["preview_error"],
            "error_type": exc.__class__.__name__,
            "error": str(exc),
            "total_rows": 0,
            "applyable_count": 0,
            "invalid_count": 0,
            "missing_cluster_count": 0,
            "consistency_conflict_count": 0,
            "requires_confirmation": False,
            "next_commands": _decision_export_commands(path),
        }

    confirmation = preview.get("review_confirmation") if isinstance(preview.get("review_confirmation"), dict) else {}
    impact = preview.get("apply_impact") if isinstance(preview.get("apply_impact"), dict) else {}
    coverage = impact.get("target_coverage") if isinstance(impact.get("target_coverage"), dict) else {}
    source_pack_integrity = preview.get("source_pack_integrity") if isinstance(preview.get("source_pack_integrity"), dict) else {}
    blockers = _decision_export_blockers(preview)
    return {
        **base,
        "ok": bool(preview.get("ok")),
        "preview_ok": bool(preview.get("ok")),
        "apply_blocked": bool(blockers),
        "blockers": blockers,
        "created_at": payload.get("created_at"),
        "updated_at": payload.get("updated_at"),
        "source_pack": payload.get("source_pack"),
        "model_version": payload.get("model_version") or preview.get("model_version"),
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
            "will_create_backup_on_apply": bool(impact.get("will_create_backup_on_apply")),
            "requires_revalidation_after_apply": bool(impact.get("requires_revalidation_after_apply")),
        },
        "target_coverage": {
            "target_requested": bool(coverage.get("target_requested")),
            "target_cluster_id": coverage.get("target_cluster_id"),
            "target_name": coverage.get("target_name"),
            "target_pair_count": int(coverage.get("target_pair_count") or 0),
            "applyable_target_pair_count": int(coverage.get("applyable_target_pair_count") or 0),
            "coverage_ratio": float(coverage.get("coverage_ratio") or 0.0),
            "all_target_pairs_applyable": bool(coverage.get("all_target_pairs_applyable")),
            "all_target_pairs_same_person": bool(coverage.get("all_target_pairs_same_person")),
            "needs_more_decisions": bool(coverage.get("needs_more_decisions")),
            "message": str(coverage.get("message") or ""),
        },
        "next_commands": _decision_export_commands(path),
    }


def _decision_export_blockers(preview: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    source_pack_integrity = preview.get("source_pack_integrity") if isinstance(preview.get("source_pack_integrity"), dict) else {}
    if source_pack_integrity.get("blocks_apply"):
        blockers.append("source_pack_integrity")
    if int(preview.get("invalid_count") or 0):
        blockers.append("invalid_rows")
    if int(preview.get("missing_cluster_count") or 0):
        blockers.append("missing_clusters")
    if int(preview.get("consistency_conflict_count") or 0):
        blockers.append("consistency_conflicts")
    return blockers


def _recommended_decision_apply_candidate(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = []
    for item in items:
        if not _decision_export_is_apply_candidate(item):
            continue
        coverage = item.get("target_coverage") if isinstance(item.get("target_coverage"), dict) else {}
        impact = item.get("apply_impact") if isinstance(item.get("apply_impact"), dict) else {}
        score = (
            1000 if coverage.get("all_target_pairs_applyable") else 0,
            500 if coverage.get("all_target_pairs_same_person") else 0,
            int(impact.get("effective_change_count") or 0),
            int(item.get("applyable_count") or 0),
            str(item.get("updated_at") or item.get("created_at") or item.get("mtime") or ""),
        )
        candidates.append((score, item))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    item = candidates[0][1]
    coverage = item.get("target_coverage") if isinstance(item.get("target_coverage"), dict) else {}
    impact = item.get("apply_impact") if isinstance(item.get("apply_impact"), dict) else {}
    source = item.get("source_pack_integrity") if isinstance(item.get("source_pack_integrity"), dict) else {}
    commands = item.get("next_commands") if isinstance(item.get("next_commands"), dict) else {}
    return {
        "format": "FaceAlbumManager.confusion_review_decision_apply_candidate",
        "version": 1,
        "name": item.get("name"),
        "path": item.get("path"),
        "json_name": item.get("json_name"),
        "html_name": item.get("html_name"),
        "json_url": item.get("json_url"),
        "html_url": item.get("html_url"),
        "model_version": item.get("model_version"),
        "source_pack": item.get("source_pack"),
        "source_pack_status": source.get("status"),
        "applyable_count": int(item.get("applyable_count") or 0),
        "requires_confirmation": bool(item.get("requires_confirmation")),
        "effective_change_count": int(impact.get("effective_change_count") or 0),
        "would_create_count": int(impact.get("would_create_count") or 0),
        "would_update_count": int(impact.get("would_update_count") or 0),
        "target_pair_count": int(coverage.get("target_pair_count") or 0),
        "applyable_target_pair_count": int(coverage.get("applyable_target_pair_count") or 0),
        "all_target_pairs_applyable": bool(coverage.get("all_target_pairs_applyable")),
        "all_target_pairs_same_person": bool(coverage.get("all_target_pairs_same_person")),
        "dry_run_command": commands.get("dry_run"),
        "apply_after_review_command": commands.get("apply_after_review"),
        "message": _decision_apply_candidate_message(item),
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def _decision_export_is_apply_candidate(item: dict[str, Any]) -> bool:
    if not item.get("preview_ok") or item.get("apply_blocked"):
        return False
    if int(item.get("applyable_count") or 0) <= 0:
        return False
    impact = item.get("apply_impact") if isinstance(item.get("apply_impact"), dict) else {}
    if int(impact.get("effective_change_count") or 0) <= 0:
        return False
    source = item.get("source_pack_integrity") if isinstance(item.get("source_pack_integrity"), dict) else {}
    if source.get("blocks_apply") or source.get("ok") is False:
        return False
    return True


def _decision_apply_candidate_message(item: dict[str, Any]) -> str:
    coverage = item.get("target_coverage") if isinstance(item.get("target_coverage"), dict) else {}
    impact = item.get("apply_impact") if isinstance(item.get("apply_impact"), dict) else {}
    parts = [
        f"{int(item.get('applyable_count') or 0)} applyable decision(s)",
        f"{int(impact.get('effective_change_count') or 0)} effective change(s)",
    ]
    if coverage.get("target_pair_count"):
        parts.append(
            f"target {int(coverage.get('applyable_target_pair_count') or 0)}/{int(coverage.get('target_pair_count') or 0)}"
        )
    if item.get("requires_confirmation"):
        parts.append("requires --confirm-reviewed after human review")
    return "; ".join(parts)


def _decision_export_commands(path: Path) -> dict[str, str]:
    face_model_bat = _quote_cli_arg(str((PROJECT_ROOT / "face_model.bat").resolve()))
    input_arg = _quote_cli_arg(str(path.resolve()))
    return {
        "dry_run": f"{face_model_bat} apply-confusion-decisions --input {input_arg} --dry-run",
        "apply_after_review": f"{face_model_bat} apply-confusion-decisions --input {input_arg} --confirm-reviewed",
    }


def _quote_cli_arg(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def _bounded_limit(value: Any, *, default: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(maximum, parsed))


def _review_confirmation_summary(payload: dict[str, Any], valid_decisions: Any) -> dict[str, Any]:
    prefill = payload.get("prefill") if isinstance(payload.get("prefill"), dict) else {}
    rows = valid_decisions if isinstance(valid_decisions, list) else []
    prefilled_rows = [
        row
        for row in rows
        if isinstance(row, dict) and str(row.get("prefill_source") or "").strip()
    ]
    required = bool(prefill.get("requires_review_before_apply")) and bool(prefill.get("prefilled_count"))
    return {
        "format": "FaceAlbumManager.confusion_review_decisions_confirmation",
        "version": 1,
        "required_before_apply": required,
        "confirmation_field": "confirm_reviewed",
        "prefill_mode": str(prefill.get("mode") or "none"),
        "prefilled_count": int(prefill.get("prefilled_count") or 0),
        "applyable_prefilled_count": len(prefilled_rows),
        "all_applyable_rows_prefilled": bool(rows) and len(prefilled_rows) == len(rows),
        "message": "review prefilled suggestions before applying" if required else "no prefilled-review confirmation required",
    }


def _preview_requires_review_confirmation(preview: dict[str, Any]) -> bool:
    confirmation = preview.get("review_confirmation") if isinstance(preview.get("review_confirmation"), dict) else {}
    return bool(confirmation.get("required_before_apply"))


def _source_pack_integrity(payload: dict[str, Any], decisions_path: Path) -> dict[str, Any]:
    source_pack = str(payload.get("source_pack") or "").strip()
    expected_sha256 = str(payload.get("source_pack_sha256") or "").strip()
    if not source_pack:
        return _source_pack_integrity_payload(
            source_pack="",
            expected_sha256=expected_sha256,
            resolved_path="",
            actual_sha256="",
            status="missing_source_pack",
            ok=True,
            blocks_apply=False,
        )
    source_path = _resolve_source_pack_path(source_pack, decisions_path)
    if source_path is None or not source_path.exists() or not source_path.is_file():
        return _source_pack_integrity_payload(
            source_pack=source_pack,
            expected_sha256=expected_sha256,
            resolved_path=str(source_path or ""),
            actual_sha256="",
            status="source_pack_not_found",
            ok=True,
            blocks_apply=False,
        )
    actual_sha256 = _sha256_file(source_path) or ""
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        return _source_pack_integrity_payload(
            source_pack=source_pack,
            expected_sha256=expected_sha256,
            resolved_path=str(source_path),
            actual_sha256=actual_sha256,
            status="source_pack_sha256_mismatch",
            ok=False,
            blocks_apply=True,
        )
    return _source_pack_integrity_payload(
        source_pack=source_pack,
        expected_sha256=expected_sha256,
        resolved_path=str(source_path),
        actual_sha256=actual_sha256,
        status="verified" if expected_sha256 else "source_pack_found_no_expected_sha256",
        ok=True,
        blocks_apply=False,
    )


def _resolve_source_pack_path(source_pack: str, decisions_path: Path) -> Path | None:
    try:
        candidate = Path(source_pack)
    except (TypeError, ValueError):
        return None
    if candidate.is_absolute():
        return candidate
    if any(part in {"", ".", ".."} for part in candidate.parts):
        return None
    return decisions_path.parent / candidate


def _source_pack_integrity_payload(
    *,
    source_pack: str,
    expected_sha256: str,
    resolved_path: str,
    actual_sha256: str,
    status: str,
    ok: bool,
    blocks_apply: bool,
) -> dict[str, Any]:
    return {
        "format": "FaceAlbumManager.confusion_review_source_pack_integrity",
        "version": 1,
        "source_pack": source_pack,
        "expected_sha256": expected_sha256 or None,
        "resolved_path": resolved_path,
        "actual_sha256": actual_sha256 or None,
        "status": status,
        "ok": bool(ok),
        "blocks_apply": bool(blocks_apply),
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def _decision_apply_impact(
    db: Database,
    payload: dict[str, Any],
    normalized_rows: list[dict[str, Any]],
    valid_decisions: Any,
) -> dict[str, Any]:
    rows = [row for row in valid_decisions if isinstance(row, dict)] if isinstance(valid_decisions, list) else []
    existing_edges = _existing_confusion_review_edges(db)
    exact_by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    for edge in existing_edges:
        key = (
            int(edge["left_cluster_id"]),
            int(edge["right_cluster_id"]),
            str(edge.get("model_version") or "").strip(),
        )
        exact_by_key[key] = edge

    create_count = 0
    update_count = 0
    unchanged_count = 0
    same_person_delta = 0
    distinct_delta = 0
    affected_pairs: list[dict[str, Any]] = []
    projected = dict(exact_by_key)
    for row in rows:
        key = (
            int(row["left_cluster_id"]),
            int(row["right_cluster_id"]),
            str(row.get("model_version") or "").strip(),
        )
        decision = str(row.get("decision") or "").strip().lower()
        existing = exact_by_key.get(key)
        previous_decision = str(existing.get("decision") or "").strip().lower() if existing else ""
        if existing is None:
            create_count += 1
            if decision == "same_person":
                same_person_delta += 1
            elif decision == "distinct":
                distinct_delta += 1
        elif previous_decision == decision:
            unchanged_count += 1
        else:
            update_count += 1
            if previous_decision == "same_person":
                same_person_delta -= 1
            elif previous_decision == "distinct":
                distinct_delta -= 1
            if decision == "same_person":
                same_person_delta += 1
            elif decision == "distinct":
                distinct_delta += 1
        projected[key] = {
            **row,
            "origin": "projected",
            "cluster_a_id": key[0],
            "cluster_b_id": key[1],
            "model_version": key[2],
            "decision": decision,
        }
        affected_pairs.append(
            {
                "left_cluster_id": key[0],
                "right_cluster_id": key[1],
                "left_name": row.get("left_name"),
                "right_name": row.get("right_name"),
                "model_version": key[2],
                "previous_decision": previous_decision or None,
                "projected_decision": decision,
                "change": "create" if existing is None else "unchanged" if previous_decision == decision else "update",
            }
        )

    before_same = sum(1 for edge in existing_edges if str(edge.get("decision") or "") == "same_person")
    before_distinct = sum(1 for edge in existing_edges if str(edge.get("decision") or "") == "distinct")
    return {
        "format": "FaceAlbumManager.confusion_review_apply_impact",
        "version": 1,
        "read_only": True,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
        "valid_decision_count": len(rows),
        "would_create_count": create_count,
        "would_update_count": update_count,
        "would_leave_unchanged_count": unchanged_count,
        "effective_change_count": create_count + update_count,
        "before": {
            "review_row_count": len(existing_edges),
            "same_person_count": before_same,
            "distinct_count": before_distinct,
        },
        "after_if_applied": {
            "review_row_count": len(projected),
            "same_person_count": before_same + same_person_delta,
            "distinct_count": before_distinct + distinct_delta,
        },
        "delta": {
            "review_row_count": create_count,
            "same_person_count": same_person_delta,
            "distinct_count": distinct_delta,
        },
        "will_create_backup_on_apply": bool(rows),
        "requires_revalidation_after_apply": bool(rows),
        "target_coverage": _decision_target_coverage(payload, normalized_rows, rows),
        "recommended_next_commands": [
            "face_model.bat validate-confusion-reviews",
            "face_model.bat review-progress",
            "face_model.bat review-todo",
            "face_model.bat evaluate --input <evaluation_root_or_holdout>",
        ],
        "affected_pairs": affected_pairs[:24],
    }


def _decision_target_coverage(
    payload: dict[str, Any],
    normalized_rows: list[dict[str, Any]],
    valid_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    target_filter = payload.get("target_filter") if isinstance(payload.get("target_filter"), dict) else {}
    requested = bool(target_filter.get("requested"))
    target_pair_count = _int_or_none(target_filter.get("after_count"))
    if target_pair_count is None:
        target_pair_count = len(normalized_rows) if requested else 0
    valid_target_rows = [row for row in valid_rows if isinstance(row, dict)]
    same_count = sum(1 for row in valid_target_rows if str(row.get("decision") or "") == "same_person")
    distinct_count = sum(1 for row in valid_target_rows if str(row.get("decision") or "") == "distinct")
    skipped_count = max(0, len(normalized_rows) - len(valid_target_rows))
    covered_count = min(len(valid_target_rows), max(0, int(target_pair_count or 0)))
    coverage_ratio = (covered_count / target_pair_count) if target_pair_count else 0.0
    return {
        "format": "FaceAlbumManager.confusion_review_target_coverage",
        "version": 1,
        "target_requested": requested,
        "target_cluster_id": target_filter.get("target_cluster_id"),
        "target_name": target_filter.get("target_name"),
        "source_pack": str(payload.get("source_pack") or ""),
        "target_pair_count": int(target_pair_count or 0),
        "decision_row_count": len(normalized_rows),
        "applyable_target_pair_count": covered_count,
        "same_person_count": same_count,
        "distinct_count": distinct_count,
        "skipped_or_pending_count": skipped_count,
        "coverage_ratio": round(float(coverage_ratio), 6),
        "all_target_pairs_applyable": bool(target_pair_count) and covered_count >= int(target_pair_count),
        "all_target_pairs_same_person": bool(target_pair_count) and covered_count >= int(target_pair_count) and same_count == int(target_pair_count),
        "has_distinct_decision": distinct_count > 0,
        "needs_more_decisions": bool(target_pair_count) and covered_count < int(target_pair_count),
        "message": _target_coverage_message(target_pair_count, covered_count, same_count, distinct_count),
    }


def _target_coverage_message(target_pair_count: int, covered_count: int, same_count: int, distinct_count: int) -> str:
    if not target_pair_count:
        return "no focused review target in this decision file"
    if covered_count < target_pair_count:
        return f"{covered_count}/{target_pair_count} target pairs have applyable decisions"
    if distinct_count:
        return f"all {target_pair_count} target pairs are decided; {distinct_count} distinct decision(s) will block same-person alias completion"
    if same_count == target_pair_count:
        return f"all {target_pair_count} target pairs are marked same_person"
    return f"all {target_pair_count} target pairs have applyable decisions"


def validate_confusion_review_consistency(
    db: Database,
    *,
    current_model_version: str | None = None,
) -> dict[str, Any]:
    existing_edges = _existing_confusion_review_edges(db)
    version = str(current_model_version or _current_face_model_version()).strip()
    check_versions = {""}
    if version:
        check_versions.add(version)
    check_versions.update(str(edge.get("model_version") or "") for edge in existing_edges)

    conflicts: list[dict[str, Any]] = []
    effective_versions: list[dict[str, Any]] = []
    for item in sorted(check_versions, key=lambda value: (value != "", value)):
        edges = _effective_confusion_edges(existing_edges, [], item)
        version_conflicts = _component_conflicts(edges, model_version=item)
        conflicts.extend(version_conflicts)
        effective_versions.append(
            {
                "model_version": item,
                "effective_review_count": len(edges),
                "same_person_count": sum(1 for edge in edges if edge.get("decision") == "same_person"),
                "distinct_count": sum(1 for edge in edges if edge.get("decision") == "distinct"),
                "consistency_conflict_count": len(version_conflicts),
            }
        )

    return {
        "ok": not conflicts,
        "format": "FaceAlbumManager.confusion_review_consistency",
        "version": 1,
        "current_model_version": version,
        "review_row_count": len(existing_edges),
        "same_person_row_count": sum(1 for edge in existing_edges if edge.get("decision") == "same_person"),
        "distinct_row_count": sum(1 for edge in existing_edges if edge.get("decision") == "distinct"),
        "model_versions": sorted({str(edge.get("model_version") or "") for edge in existing_edges}),
        "effective_versions": effective_versions,
        "consistency_conflict_count": len(conflicts),
        "consistency_conflicts": conflicts,
        "will_write_database": False,
        "will_start_service": False,
        "original_media_untouched": True,
    }


def _normalize_decision_payload(payload: dict[str, Any], *, current_model_version: str) -> list[dict[str, Any]]:
    if payload.get("format") == PACK_FORMAT:
        payload = build_confusion_review_decision_template(payload)
    if payload.get("format") != DECISION_FORMAT:
        raise ValueError("input is not a FaceAlbumManager confusion review decisions file")
    default_model_version = str(payload.get("model_version") or current_model_version or "").strip()
    rows = payload.get("decisions")
    if not isinstance(rows, list):
        raise ValueError("decision file is missing decisions[]")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(rows, start=1):
        if not isinstance(item, dict):
            normalized.append({"index": index, "decision": "", "error": "decision row must be an object"})
            continue
        row = dict(item)
        row["index"] = int(row.get("index") or index)
        row["decision"] = str(row.get("decision") or "").strip().lower()
        row["model_version"] = str(row.get("model_version") or default_model_version).strip()
        normalized.append(row)
    return normalized


def _decision_consistency_conflicts(db: Database, valid_decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not valid_decisions:
        return []
    new_edges = [_decision_edge(row, origin="new") for row in valid_decisions]
    existing_edges = _existing_confusion_review_edges(db)
    check_versions = {""}
    check_versions.update(str(edge.get("model_version") or "") for edge in existing_edges)
    check_versions.update(str(edge.get("model_version") or "") for edge in new_edges)
    conflicts: list[dict[str, Any]] = []
    for version in sorted(check_versions, key=lambda value: (value != "", value)):
        baseline_edges = _effective_confusion_edges(existing_edges, [], version)
        proposed_edges = _effective_confusion_edges(existing_edges, new_edges, version)
        baseline_keys = {_conflict_key(item) for item in _component_conflicts(baseline_edges, model_version=version)}
        for item in _component_conflicts(proposed_edges, model_version=version):
            if _conflict_key(item) not in baseline_keys:
                conflicts.append(item)
    return conflicts


def _existing_confusion_review_edges(db: Database) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                cluster_a_id,
                cluster_b_id,
                model_version,
                decision,
                similarity,
                reason,
                note,
                updated_at
            FROM face_confusion_review
            WHERE decision IN ('distinct', 'same_person')
            ORDER BY id ASC
            """
        ).fetchall()
    return [_decision_edge(dict(row), origin="existing") for row in rows]


def _decision_edge(row: dict[str, Any], *, origin: str) -> dict[str, Any]:
    left = _int_or_none(row.get("left_cluster_id", row.get("cluster_a_id")))
    right = _int_or_none(row.get("right_cluster_id", row.get("cluster_b_id")))
    if left is None or right is None:
        raise ValueError("decision edge is missing cluster ids")
    cluster_a_id, cluster_b_id = (left, right) if left < right else (right, left)
    return {
        **row,
        "origin": origin,
        "left_cluster_id": cluster_a_id,
        "right_cluster_id": cluster_b_id,
        "model_version": str(row.get("model_version") or "").strip(),
        "decision": str(row.get("decision") or "").strip().lower(),
    }


def _effective_confusion_edges(
    existing_edges: list[dict[str, Any]],
    new_edges: list[dict[str, Any]],
    model_version: str,
) -> list[dict[str, Any]]:
    version = str(model_version or "").strip()
    exact_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    generic_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    for edge in [*existing_edges, *new_edges]:
        edge_version = str(edge.get("model_version") or "").strip()
        pair = (int(edge["left_cluster_id"]), int(edge["right_cluster_id"]))
        if edge_version == "":
            generic_by_pair[pair] = edge
        elif edge_version == version:
            exact_by_pair[pair] = edge
    if version == "":
        return list(generic_by_pair.values())
    effective = dict(generic_by_pair)
    effective.update(exact_by_pair)
    return list(effective.values())


def _component_conflicts(edges: list[dict[str, Any]], *, model_version: str) -> list[dict[str, Any]]:
    parent: dict[int, int] = {}

    def find(value: int) -> int:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    same_edges: list[dict[str, Any]] = []
    distinct_edges: list[dict[str, Any]] = []
    for edge in edges:
        left = int(edge["left_cluster_id"])
        right = int(edge["right_cluster_id"])
        find(left)
        find(right)
        decision = str(edge.get("decision") or "").strip().lower()
        if decision == "same_person":
            same_edges.append(edge)
            union(left, right)
        elif decision == "distinct":
            distinct_edges.append(edge)

    component_clusters: dict[int, set[int]] = {}
    same_sources: dict[int, list[dict[str, Any]]] = {}
    for cluster_id in list(parent):
        component_clusters.setdefault(find(cluster_id), set()).add(cluster_id)
    for edge in same_edges:
        root = find(int(edge["left_cluster_id"]))
        same_sources.setdefault(root, []).append(edge)

    conflicts: list[dict[str, Any]] = []
    for edge in distinct_edges:
        left = int(edge["left_cluster_id"])
        right = int(edge["right_cluster_id"])
        root = find(left)
        if root != find(right):
            continue
        cluster_ids = sorted(component_clusters.get(root, {left, right}))
        sources = same_sources.get(root, [])
        conflicts.append(
            {
                "model_version": str(model_version or "").strip(),
                "left_cluster_id": left,
                "right_cluster_id": right,
                "error": "distinct decision conflicts with same_person component",
                "component_cluster_ids": cluster_ids[:50],
                "component_cluster_id_count": len(cluster_ids),
                "same_person_source_count": len(sources),
                "distinct_edge": _edge_summary(edge),
                "same_person_sources": [_edge_summary(item) for item in sources[:12]],
            }
        )
    return conflicts


def _edge_summary(edge: dict[str, Any]) -> dict[str, Any]:
    summary = {
        "origin": edge.get("origin"),
        "left_cluster_id": edge.get("left_cluster_id"),
        "right_cluster_id": edge.get("right_cluster_id"),
        "model_version": edge.get("model_version") or "",
        "decision": edge.get("decision"),
    }
    for key in ("id", "index", "left_name", "right_name", "similarity", "reason", "note", "updated_at"):
        if edge.get(key) not in (None, ""):
            summary[key] = edge.get(key)
    return summary


def _conflict_key(item: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(item.get("model_version") or ""),
        int(item.get("left_cluster_id") or 0),
        int(item.get("right_cluster_id") or 0),
    )


def _preview_block_message(preview: dict[str, Any]) -> str:
    problems: list[str] = []
    source_pack_integrity = preview.get("source_pack_integrity") if isinstance(preview.get("source_pack_integrity"), dict) else {}
    if source_pack_integrity.get("blocks_apply"):
        problems.append("source pack integrity mismatch")
    if int(preview.get("invalid_count") or 0):
        problems.append("invalid rows")
    if int(preview.get("missing_cluster_count") or 0):
        problems.append("missing clusters")
    if int(preview.get("consistency_conflict_count") or 0):
        problems.append("same_person/distinct consistency conflicts")
    if not problems:
        problems.append("preview did not pass")
    return "decision file has " + ", ".join(problems) + "; no database writes were made"


def _extract_pack_decision_rows(pack: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    item_by_pair = _confusion_items_by_pair(pack)
    member_by_cluster = _alias_members_by_cluster(pack)

    for group in pack.get("label_hygiene_groups", []) if isinstance(pack.get("label_hygiene_groups"), list) else []:
        if not isinstance(group, dict):
            continue
        canonical = str(group.get("canonical") or "").strip()
        for pair in group.get("pairs", []) if isinstance(group.get("pairs"), list) else []:
            if not isinstance(pair, dict):
                continue
            row = _row_from_alias_pair(
                pair,
                pack,
                canonical=canonical,
                evidence_item=item_by_pair.get(_pair_key(pair.get("left_cluster_id"), pair.get("right_cluster_id"))),
                member_by_cluster=member_by_cluster,
            )
            if row and _remember_pair(row, seen):
                rows.append(row)

    for item in pack.get("items", []) if isinstance(pack.get("items"), list) else []:
        if not isinstance(item, dict):
            continue
        row = _row_from_confusion_item(item, pack)
        if row and _remember_pair(row, seen):
            rows.append(row)

    for index, row in enumerate(rows, start=1):
        row["index"] = index
    return rows


def _prefill_decisions(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    clean_mode = str(mode or "none").strip().lower().replace("_", "-")
    if clean_mode not in PREFILL_MODES:
        raise ValueError(f"prefill must be one of: {', '.join(sorted(PREFILL_MODES))}")
    if clean_mode == "none":
        return {
            "mode": clean_mode,
            "prefilled_count": 0,
            "will_write_database": False,
            "requires_review_before_apply": True,
        }

    prefilled = 0
    for row in rows:
        if str(row.get("decision") or "").strip():
            continue
        if clean_mode == "same-canonical" and _row_is_same_canonical_alias(row):
            row["decision"] = "same_person"
            row["prefill_source"] = clean_mode
            row["prefill_reason"] = "same canonical label or alias-group evidence"
            prefilled += 1
    return {
        "mode": clean_mode,
        "prefilled_count": prefilled,
        "will_write_database": False,
        "requires_review_before_apply": True,
    }


def _row_is_same_canonical_alias(row: dict[str, Any]) -> bool:
    source = str(row.get("source") or "").strip().lower()
    reason = str(row.get("reason") or "").strip().lower()
    note = str(row.get("note") or "").strip().lower()
    return (
        source == "alias_group"
        or reason in {"same_canonical_label", "alias_group_review"}
        or note.startswith("alias group:")
    )


def _row_from_alias_pair(
    pair: dict[str, Any],
    pack: dict[str, Any],
    *,
    canonical: str,
    evidence_item: dict[str, Any] | None = None,
    member_by_cluster: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    left_id = _int_or_none(pair.get("left_cluster_id"))
    right_id = _int_or_none(pair.get("right_cluster_id"))
    if left_id is None or right_id is None or left_id == right_id:
        return None
    left_side = _evidence_side(evidence_item, left_id) or (member_by_cluster or {}).get(left_id) or {}
    right_side = _evidence_side(evidence_item, right_id) or (member_by_cluster or {}).get(right_id) or {}
    return {
        "left_cluster_id": left_id,
        "right_cluster_id": right_id,
        "left_name": pair.get("left_name") or "",
        "right_name": pair.get("right_name") or "",
        "left_face_count": _side_int(left_side, "face_count"),
        "right_face_count": _side_int(right_side, "face_count"),
        "left_image_count": _side_int(left_side, "image_count"),
        "right_image_count": _side_int(right_side, "image_count"),
        "left_video_count": _side_int(left_side, "video_count"),
        "right_video_count": _side_int(right_side, "video_count"),
        "left_samples": _sample_payloads(left_side.get("samples")),
        "right_samples": _sample_payloads(right_side.get("samples")),
        "model_version": str(pack.get("model_version") or "").strip(),
        "decision": "",
        "similarity": pair.get("similarity"),
        "risk": pair.get("risk") or "",
        "source": pair.get("source") or "alias_group",
        "reason": pair.get("alias_basis") or "alias_group_review",
        "note": f"Alias group: {canonical}".strip(),
        "misidentified_count": int(pair.get("misidentified_count") or 0),
    }


def _row_from_confusion_item(item: dict[str, Any], pack: dict[str, Any]) -> dict[str, Any] | None:
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    left_id = _int_or_none(left.get("cluster_id"))
    right_id = _int_or_none(right.get("cluster_id"))
    if left_id is None or right_id is None or left_id == right_id:
        return None
    return {
        "left_cluster_id": left_id,
        "right_cluster_id": right_id,
        "left_name": left.get("name") or "",
        "right_name": right.get("name") or "",
        "left_face_count": _side_int(left, "face_count"),
        "right_face_count": _side_int(right, "face_count"),
        "left_image_count": _side_int(left, "image_count"),
        "right_image_count": _side_int(right, "image_count"),
        "left_video_count": _side_int(left, "video_count"),
        "right_video_count": _side_int(right, "video_count"),
        "left_samples": _sample_payloads(left.get("samples")),
        "right_samples": _sample_payloads(right.get("samples")),
        "model_version": str(pack.get("model_version") or "").strip(),
        "decision": "",
        "similarity": item.get("similarity"),
        "risk": item.get("risk") or "",
        "source": item.get("source") or "prototype",
        "reason": item.get("reason") or item.get("report_name") or "confusion_review_pack",
        "note": "",
        "misidentified_count": int(item.get("misidentified_count") or 0),
    }


def _remember_pair(row: dict[str, Any], seen: set[tuple[int, int]]) -> bool:
    try:
        left_id = int(row["left_cluster_id"])
        right_id = int(row["right_cluster_id"])
    except Exception:
        return False
    pair = (left_id, right_id) if left_id < right_id else (right_id, left_id)
    if pair in seen:
        return False
    seen.add(pair)
    return True


def _confusion_items_by_pair(pack: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    result: dict[tuple[int, int], dict[str, Any]] = {}
    for item in pack.get("items", []) if isinstance(pack.get("items"), list) else []:
        if not isinstance(item, dict):
            continue
        left = item.get("left") if isinstance(item.get("left"), dict) else {}
        right = item.get("right") if isinstance(item.get("right"), dict) else {}
        key = _pair_key(left.get("cluster_id"), right.get("cluster_id"))
        if key is not None and key not in result:
            result[key] = item
    return result


def _alias_members_by_cluster(pack: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for group in pack.get("label_hygiene_groups", []) if isinstance(pack.get("label_hygiene_groups"), list) else []:
        if not isinstance(group, dict):
            continue
        for member in group.get("members", []) if isinstance(group.get("members"), list) else []:
            if not isinstance(member, dict):
                continue
            cluster_id = _int_or_none(member.get("cluster_id"))
            if cluster_id is not None:
                result[cluster_id] = member
    return result


def _evidence_side(item: dict[str, Any] | None, cluster_id: int) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    for side_name in ("left", "right"):
        side = item.get(side_name) if isinstance(item.get(side_name), dict) else {}
        if _int_or_none(side.get("cluster_id")) == int(cluster_id):
            return side
    return None


def _pair_key(left: Any, right: Any) -> tuple[int, int] | None:
    left_id = _int_or_none(left)
    right_id = _int_or_none(right)
    if left_id is None or right_id is None or left_id == right_id:
        return None
    return (left_id, right_id) if left_id < right_id else (right_id, left_id)


def _side_int(side: dict[str, Any], key: str) -> int:
    try:
        return int(side.get(key) or 0)
    except (TypeError, ValueError):
        return 0


def _sample_payloads(value: Any, limit: int = 8) -> list[dict[str, Any]]:
    samples = value if isinstance(value, list) else []
    result: list[dict[str, Any]] = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        result.append(
            {
                "face_url": sample.get("face_url") or "",
                "filename": sample.get("filename") or "",
                "quality_score": sample.get("quality_score"),
            }
        )
        if len(result) >= max(0, int(limit)):
            break
    return result


def _compact_quality_snapshot(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    summary = value.get("summary") if isinstance(value.get("summary"), dict) else {}
    review = value.get("confusion_review") if isinstance(value.get("confusion_review"), dict) else {}
    return {
        "state": value.get("state"),
        "label": value.get("label"),
        "safe_for_blind_auto_classification": bool(value.get("safe_for_blind_auto_classification")),
        "evaluation_report": summary.get("evaluation_report"),
        "evaluation_gate": summary.get("evaluation_gate"),
        "remaining_confusions": review.get("remaining"),
        "high_remaining": review.get("high_remaining"),
    }


def _backup_database(db: Database, prefix: str) -> dict[str, Any]:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = BACKUP_DIR / f"{prefix}-{stamp}.db"
    db.backup_to(target)
    return {
        "path": str(target),
        "name": target.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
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


def _current_face_model_version() -> str:
    path = FACE_MODEL_DIR / MANIFEST_FILE
    if not path.exists():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("model_version") or data.get("version") or "").strip()


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(str(path))
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("JSON root must be an object")
    return data


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
