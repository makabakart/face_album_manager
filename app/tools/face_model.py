from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.core.runtime import bootstrap_project_runtime

bootstrap_project_runtime()

from app.core.paths import EXPORT_DIR, FACE_MODEL_DIR
from app.models.database import Database
from app.services import face_index
from app.services.face_evaluation import calibrate_labeled_folder, compare_evaluation_reports, evaluate_labeled_folder
from app.services.face_model_readiness import build_face_model_readiness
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
    PREFILL_MODES,
    validate_confusion_review_consistency,
)
from app.services.holdout import create_holdout_manifest
from app.services.lightweight_classifier import CLASSIFIER_TYPES, export_lightweight_classifier
from app.services.lightweight_classifier import (
    lightweight_classifier_version_detail,
    list_classifier_events,
    list_classifier_timeline,
    list_lightweight_classifier_versions,
    restore_lightweight_classifier_version,
)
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


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export, evaluate, and use the local private face model.")
    sub = parser.add_subparsers(dest="command", required=True)

    export_parser = sub.add_parser("export", help="Export confirmed/user-labeled faces into a reusable prototype index.")
    export_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Index output directory.")
    export_parser.add_argument("--samples-per-person", type=int, default=64)
    export_parser.add_argument("--source-run-id", default=None, help="Training run id recorded as the source of exported prototypes.")
    export_parser.add_argument("--source-mode", choices=["database", "training-run"], default="database", help="Use current labeled DB faces or selected samples from source run.")

    classify_parser = sub.add_parser("classify", help="Classify a folder with an exported face index.")
    classify_parser.add_argument("--input", type=Path, required=True, help="Input image folder.")
    classify_parser.add_argument("--output", type=Path, default=EXPORT_DIR / "classified_faces", help="Result output folder.")
    classify_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    classify_parser.add_argument("--threshold", type=float, default=None)
    classify_parser.add_argument("--mode", choices=["face-crops", "copy", "manifest"], default="face-crops")
    classify_parser.add_argument("--max-files", type=int, default=None, help="Optional smoke-test limit for large folders.")
    classify_parser.add_argument(
        "--allow-unsafe-quality-gate",
        action="store_true",
        help="Allow face-crops/copy classification even when the quality gate is unsafe. Use --mode manifest for preview instead.",
    )

    classification_gate_parser = sub.add_parser("classification-gate", help="Read-only gate for blind automatic classification safety.")
    classification_gate_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    classification_gate_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    classification_gate_parser.add_argument("--confusion-limit", type=int, default=5, help="Maximum top confusions to inspect.")

    holdout_parser = sub.add_parser("holdout", help="Create a deterministic local holdout manifest from labeled person folders.")
    holdout_parser.add_argument("--input", type=Path, required=True, help="Root folder with one subfolder per person.")
    holdout_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Manifest output directory.")
    holdout_parser.add_argument("--max-files", type=int, default=None, help="Maximum selected holdout files after balanced per-person sampling.")
    holdout_parser.add_argument("--source-max-files", type=int, default=None, help="Optional source dataset limit before holdout sampling.")
    holdout_parser.add_argument("--ratio", type=float, default=0.1, help="Holdout ratio per person.")
    holdout_parser.add_argument("--per-person", type=int, default=2, help="Maximum holdout files per person when > 0.")
    holdout_parser.add_argument("--min-files-per-person", type=int, default=2, help="Skip labels with fewer files than this.")
    holdout_parser.add_argument("--seed", default="face-album-manager-v1", help="Stable seed for reproducible selection.")

    eval_parser = sub.add_parser("evaluate", help="Evaluate an exported face index with labeled person folders or a holdout manifest.")
    eval_parser.add_argument("--input", type=Path, default=None, help="Evaluation root with one subfolder per person.")
    eval_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Report output directory.")
    eval_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    eval_parser.add_argument("--threshold", type=float, default=None)
    eval_parser.add_argument("--min-quality", type=float, default=0.25)
    eval_parser.add_argument("--max-files", type=int, default=None, help="Optional smoke-test limit.")
    eval_parser.add_argument("--holdout-manifest", type=Path, default=None, help="Evaluate only files listed in a holdout_*.json manifest.")

    calibrate_parser = sub.add_parser("calibrate", help="Sweep threshold/margin grids on labeled folders or a holdout manifest.")
    calibrate_parser.add_argument("--input", type=Path, default=None, help="Evaluation root with one subfolder per person.")
    calibrate_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Report output directory.")
    calibrate_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    calibrate_parser.add_argument("--thresholds", default="", help="Comma-separated thresholds, e.g. 0.45,0.5,0.55.")
    calibrate_parser.add_argument("--margins", default="", help="Comma-separated Top1/Top2 margins, e.g. 0.02,0.04,0.06.")
    calibrate_parser.add_argument("--min-quality", type=float, default=0.25)
    calibrate_parser.add_argument("--max-files", type=int, default=None, help="Optional smoke-test limit.")
    calibrate_parser.add_argument("--holdout-manifest", type=Path, default=None, help="Calibrate only files listed in a holdout_*.json manifest.")

    apply_calibration_parser = sub.add_parser("apply-calibration", help="Apply a calibration report to the current face index thresholds.")
    apply_calibration_parser.add_argument("--report", type=Path, required=True, help="Path to exports/calibration_*.json.")
    apply_calibration_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    apply_calibration_parser.add_argument("--allow-model-mismatch", action="store_true", help="Apply even if the report was generated for a different model version.")
    apply_calibration_parser.add_argument("--allow-unsafe-quality-gate", action="store_true", help="Apply even if the report quality gate is unsafe or needs review.")
    apply_calibration_parser.add_argument("--allow-non-isolated-evaluation", action="store_true", help="Apply even if the calibration report was produced from a non-isolated smoke/evaluation set.")

    hard_negative_parser = sub.add_parser(
        "export-hard-negative-candidate",
        help="Export a non-installed face-index candidate from hard-negative per-person calibration thresholds.",
    )
    hard_negative_parser.add_argument("--report", type=Path, required=True, help="Path to exports/calibration_*.json.")
    hard_negative_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    hard_negative_parser.add_argument("--allow-model-mismatch", action="store_true", help="Export even if the report was generated for a different model version.")
    hard_negative_parser.add_argument("--allow-non-isolated-evaluation", action="store_true", help="Export even if the report was produced from a non-isolated smoke/evaluation set.")
    hard_negative_parser.add_argument("--allow-nonzero-wrong", action="store_true", help="Export even if the hard-negative candidate still has wrong predictions.")

    versions_parser = sub.add_parser("versions", help="List local face index version snapshots.")
    versions_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    versions_parser.add_argument("--limit", type=int, default=20, help="Maximum versions to return.")

    version_detail_parser = sub.add_parser("version-detail", help="Show local evidence and restore preview for one model version.")
    version_detail_parser.add_argument("--version", required=True, help="Model version directory name to inspect.")
    version_detail_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    version_detail_parser.add_argument("--top-people-limit", type=int, default=12, help="Largest-source people to include in the detail output.")

    events_parser = sub.add_parser("events", help="List recent local face-index version operation events.")
    events_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    events_parser.add_argument("--limit", type=int, default=20, help="Maximum events to return.")

    timeline_parser = sub.add_parser("timeline", help="List face-index operation events plus inferred historical version snapshots.")
    timeline_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    timeline_parser.add_argument("--limit", type=int, default=20, help="Maximum timeline entries to return.")
    timeline_parser.add_argument("--no-snapshots", action="store_true", help="Only show explicit operation events.")

    restore_parser = sub.add_parser("restore-version", help="Restore the current face index from data/face_model/versions/<model_version>.")
    restore_parser.add_argument("--version", required=True, help="Model version directory name to restore.")
    restore_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    restore_parser.add_argument("--allow-blocking-evidence", action="store_true", help="Restore even if local evaluation evidence is missing or unsafe.")
    restore_parser.add_argument("--dry-run", action="store_true", help="Validate the restore without copying face index files.")

    compare_parser = sub.add_parser("compare-evaluations", help="Compare two evaluation JSON reports.")
    compare_parser.add_argument("--baseline", type=Path, required=True)
    compare_parser.add_argument("--candidate", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Comparison output directory.")

    classifier_parser = sub.add_parser("train-classifier", help="Train an optional lightweight local classifier.")
    classifier_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Classifier output directory.")
    classifier_parser.add_argument("--samples-per-person", type=int, default=128)
    classifier_parser.add_argument("--min-samples-per-person", type=int, default=2)
    classifier_parser.add_argument("--classifier-type", choices=sorted(CLASSIFIER_TYPES), default="sgd-logistic")

    classifier_versions_parser = sub.add_parser("classifier-versions", help="List local lightweight classifier version snapshots.")
    classifier_versions_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Classifier output directory.")
    classifier_versions_parser.add_argument("--limit", type=int, default=20, help="Maximum versions to return.")

    classifier_events_parser = sub.add_parser("classifier-events", help="List recent local lightweight classifier operation events.")
    classifier_events_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Classifier output directory.")
    classifier_events_parser.add_argument("--limit", type=int, default=20, help="Maximum events to return.")

    classifier_timeline_parser = sub.add_parser("classifier-timeline", help="List lightweight classifier operation events plus inferred version snapshots.")
    classifier_timeline_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Classifier output directory.")
    classifier_timeline_parser.add_argument("--limit", type=int, default=20, help="Maximum timeline entries to return.")
    classifier_timeline_parser.add_argument("--no-snapshots", action="store_true", help="Only show explicit operation events.")

    classifier_detail_parser = sub.add_parser("classifier-version-detail", help="Show one lightweight classifier version snapshot.")
    classifier_detail_parser.add_argument("--version", required=True, help="Classifier version directory name.")
    classifier_detail_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Classifier output directory.")

    restore_classifier_parser = sub.add_parser("restore-classifier-version", help="Restore the current lightweight classifier from a version snapshot.")
    restore_classifier_parser.add_argument("--version", required=True, help="Classifier version directory name.")
    restore_classifier_parser.add_argument("--output", type=Path, default=FACE_MODEL_DIR, help="Classifier output directory.")
    restore_classifier_parser.add_argument("--allow-incompatible-face-index", action="store_true", help="Restore even if the classifier was trained for a different face-index version.")
    restore_classifier_parser.add_argument("--dry-run", action="store_true", help="Validate the restore without copying files.")

    readiness_parser = sub.add_parser("readiness", help="Print the local private face model readiness gate.")
    readiness_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    readiness_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")

    quality_plan_parser = sub.add_parser("quality-plan", help="Print the next safe actions for the private model quality gate.")
    quality_plan_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    quality_plan_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    quality_plan_parser.add_argument("--confusion-limit", type=int, default=5, help="Maximum top confusion pairs to include.")
    quality_plan_parser.add_argument("--include-readiness", action="store_true", help="Include the full readiness payload.")
    quality_plan_parser.add_argument("--include-repair-queue", action="store_true", help="Include the compact repair queue and primary safe action.")
    quality_plan_parser.add_argument("--export", action="store_true", help="Write timestamped JSON/Markdown quality-plan evidence files.")
    quality_plan_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory when --export is used.")

    quality_plan_exports_parser = sub.add_parser("quality-plan-exports", help="List timestamped quality-plan evidence snapshots.")
    quality_plan_exports_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory.")
    quality_plan_exports_parser.add_argument("--limit", type=int, default=20, help="Maximum snapshots to return.")

    repair_queue_parser = sub.add_parser("repair-queue", help="Print the ordered local repair queue for the private model quality gate.")
    repair_queue_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    repair_queue_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    repair_queue_parser.add_argument("--confusion-limit", type=int, default=8, help="Maximum top confusion pairs to include.")
    repair_queue_parser.add_argument("--export", action="store_true", help="Write timestamped JSON/Markdown repair-queue evidence files.")
    repair_queue_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory when --export is used.")

    repair_queue_preview_parser = sub.add_parser("repair-queue-preview", help="Read-only preview of the repair queue primary action.")
    repair_queue_preview_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    repair_queue_preview_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    repair_queue_preview_parser.add_argument("--confusion-limit", type=int, default=8, help="Maximum top confusion pairs to inspect.")

    review_todo_parser = sub.add_parser("review-todo", help="Read-only operator checklist for the current private-model quality gate.")
    review_todo_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    review_todo_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    review_todo_parser.add_argument("--confusion-limit", type=int, default=8, help="Maximum top confusion pairs to inspect.")
    review_todo_parser.add_argument("--export", action="store_true", help="Write timestamped JSON/Markdown review-todo evidence files.")
    review_todo_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory when --export is used.")

    review_todo_exports_parser = sub.add_parser("review-todo-exports", help="List timestamped review-todo evidence snapshots.")
    review_todo_exports_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory.")
    review_todo_exports_parser.add_argument("--limit", type=int, default=20, help="Maximum snapshots to return.")

    review_progress_parser = sub.add_parser("review-progress", help="Read-only progress report for human quality-gate review.")
    review_progress_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    review_progress_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    review_progress_parser.add_argument("--confusion-limit", type=int, default=8, help="Maximum top confusion pairs to inspect.")
    review_progress_parser.add_argument("--snapshot-limit", type=int, default=5, help="Maximum review-todo snapshots to include.")
    review_progress_parser.add_argument("--export", action="store_true", help="Write timestamped JSON/Markdown review-progress evidence files.")
    review_progress_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory when --export is used.")

    review_progress_exports_parser = sub.add_parser("review-progress-exports", help="List timestamped review-progress evidence snapshots.")
    review_progress_exports_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory.")
    review_progress_exports_parser.add_argument("--limit", type=int, default=20, help="Maximum snapshots to return.")

    repair_queue_exports_parser = sub.add_parser("repair-queue-exports", help="List timestamped repair-queue evidence snapshots.")
    repair_queue_exports_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Evidence output directory.")
    repair_queue_exports_parser.add_argument("--limit", type=int, default=20, help="Maximum snapshots to return.")

    confusion_report_parser = sub.add_parser("confusion-report", help="Export a local HTML/JSON review pack for risky face confusions.")
    confusion_report_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    confusion_report_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    confusion_report_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Report output directory.")
    confusion_report_parser.add_argument("--limit", type=int, default=24, help="Maximum confusion pairs to include.")
    confusion_report_parser.add_argument("--min-similarity", type=float, default=0.82, help="Minimum prototype similarity for model-derived pairs.")
    confusion_report_parser.add_argument("--samples-per-side", type=int, default=8, help="Maximum sample thumbnails per person side.")
    confusion_report_parser.add_argument("--base-url", default=None, help="Local app URL used by HTML image links, e.g. http://127.0.0.1:8765.")
    confusion_report_parser.add_argument("--target-cluster-id", type=int, default=None, help="Only include confusion pairs involving this cluster or its canonical label group.")
    confusion_report_parser.add_argument("--target-name", default=None, help="Only include confusion pairs involving this person name or canonical label group.")

    next_review_pack_parser = sub.add_parser("next-review-pack", help="Export a focused local review pack for the current next review target.")
    next_review_pack_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    next_review_pack_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    next_review_pack_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Report output directory.")
    next_review_pack_parser.add_argument("--confusion-limit", type=int, default=8, help="Maximum top confusion pairs to inspect when finding the next target.")
    next_review_pack_parser.add_argument("--limit", type=int, default=24, help="Maximum confusion pairs to include in the focused pack.")
    next_review_pack_parser.add_argument("--min-similarity", type=float, default=0.82, help="Minimum prototype similarity for model-derived pairs.")
    next_review_pack_parser.add_argument("--samples-per-side", type=int, default=8, help="Maximum sample thumbnails per person side.")
    next_review_pack_parser.add_argument("--base-url", default=None, help="Local app URL used by HTML image links, e.g. http://127.0.0.1:8765.")

    next_review_kit_parser = sub.add_parser("next-review-kit", help="Export the next review pack and a matching editable decision template.")
    next_review_kit_parser.add_argument("--index", type=Path, default=FACE_MODEL_DIR, help="Exported index directory.")
    next_review_kit_parser.add_argument("--exports", type=Path, default=EXPORT_DIR, help="Evaluation/calibration report directory.")
    next_review_kit_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Kit output directory.")
    next_review_kit_parser.add_argument("--confusion-limit", type=int, default=8, help="Maximum top confusion pairs to inspect when finding the next target.")
    next_review_kit_parser.add_argument("--limit", type=int, default=24, help="Maximum confusion pairs to include in the focused pack.")
    next_review_kit_parser.add_argument("--min-similarity", type=float, default=0.82, help="Minimum prototype similarity for model-derived pairs.")
    next_review_kit_parser.add_argument("--samples-per-side", type=int, default=8, help="Maximum sample thumbnails per person side.")
    next_review_kit_parser.add_argument("--base-url", default=None, help="Local app URL used by HTML image links, e.g. http://127.0.0.1:8765.")
    next_review_kit_parser.add_argument("--prefill", choices=sorted(PREFILL_MODES), default="none", help="Optionally prefill local decision suggestions without writing SQLite.")

    confusion_report_exports_parser = sub.add_parser("confusion-report-exports", help="List timestamped confusion-review HTML/JSON packs.")
    confusion_report_exports_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Report output directory.")
    confusion_report_exports_parser.add_argument("--limit", type=int, default=20, help="Maximum review packs to return.")

    confusion_decisions_template_parser = sub.add_parser(
        "confusion-decisions-template",
        help="Create an editable local decisions JSON from a confusion-review pack.",
    )
    confusion_decisions_template_parser.add_argument("--pack", type=Path, required=True, help="Path to exports/confusion_review_*.json.")
    confusion_decisions_template_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Decision template output directory.")
    confusion_decisions_template_parser.add_argument("--prefill", choices=sorted(PREFILL_MODES), default="none", help="Optionally prefill local decision suggestions without writing SQLite.")

    apply_confusion_decisions_parser = sub.add_parser(
        "apply-confusion-decisions",
        help="Validate and optionally apply edited local confusion-review decisions.",
    )
    apply_confusion_decisions_parser.add_argument("--input", type=Path, required=True, help="Path to confusion_decisions_*.json.")
    apply_confusion_decisions_parser.add_argument("--dry-run", action="store_true", help="Validate without writing SQLite.")
    apply_confusion_decisions_parser.add_argument(
        "--confirm-reviewed",
        action="store_true",
        help="Required for applying prefilled decision suggestions after human review.",
    )

    confusion_decisions_exports_parser = sub.add_parser(
        "confusion-decisions-exports",
        help="List local confusion_decisions_*.json files with read-only dry-run status.",
    )
    confusion_decisions_exports_parser.add_argument("--output", type=Path, default=EXPORT_DIR, help="Decision export directory.")
    confusion_decisions_exports_parser.add_argument("--limit", type=int, default=20, help="Maximum decision files to inspect.")

    sub.add_parser(
        "validate-confusion-reviews",
        help="Read-only consistency check for local face_confusion_review decisions.",
    )
    return parser


def run_command(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "export":
        return face_index.export_face_index(
            args.output,
            samples_per_person=args.samples_per_person,
            source_run_id=args.source_run_id,
            source_mode=args.source_mode,
        )
    if args.command == "holdout":
        return create_holdout_manifest(
            args.input,
            output_dir=args.output,
            max_files=args.max_files,
            source_max_files=args.source_max_files,
            ratio=args.ratio,
            per_person=args.per_person,
            min_files_per_person=args.min_files_per_person,
            seed=args.seed,
        )
    if args.command == "classify":
        return face_index.classify_folder(
            args.input,
            args.output,
            index_dir=args.index,
            threshold=args.threshold,
            mode=args.mode,
            max_files=args.max_files,
            allow_unsafe_quality_gate=bool(args.allow_unsafe_quality_gate),
        )
    if args.command == "classification-gate":
        return face_index.classification_quality_gate(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            confusion_limit=max(1, min(20, int(args.confusion_limit))),
        )
    if args.command == "evaluate":
        return evaluate_labeled_folder(
            args.input,
            index_dir=args.index,
            output_dir=args.output,
            max_files=args.max_files,
            threshold=args.threshold,
            min_quality=args.min_quality,
            holdout_manifest=args.holdout_manifest,
        )
    if args.command == "calibrate":
        return calibrate_labeled_folder(
            args.input,
            index_dir=args.index,
            output_dir=args.output,
            max_files=args.max_files,
            thresholds=parse_float_list(args.thresholds),
            margins=parse_float_list(args.margins),
            min_quality=args.min_quality,
            holdout_manifest=args.holdout_manifest,
        )
    if args.command == "apply-calibration":
        return face_index.apply_calibration_report(
            args.report,
            index_dir=args.index,
            allow_model_mismatch=args.allow_model_mismatch,
            allow_unsafe_quality_gate=args.allow_unsafe_quality_gate,
            allow_non_isolated_evaluation=args.allow_non_isolated_evaluation,
        )
    if args.command == "export-hard-negative-candidate":
        return face_index.export_hard_negative_calibration_candidate(
            args.report,
            index_dir=args.index,
            allow_model_mismatch=args.allow_model_mismatch,
            allow_non_isolated_evaluation=args.allow_non_isolated_evaluation,
            require_zero_wrong=not args.allow_nonzero_wrong,
        )
    if args.command == "versions":
        return {
            "versions": face_index.list_face_index_versions(
                args.index,
                limit=max(1, min(200, int(args.limit))),
            )
        }
    if args.command == "version-detail":
        return {
            "version": face_index.face_index_version_detail(
                args.version,
                index_dir=args.index,
                top_people_limit=max(1, min(50, int(args.top_people_limit))),
            )
        }
    if args.command == "events":
        return {
            "events": face_index.list_face_index_events(
                args.index,
                limit=max(1, min(200, int(args.limit))),
            )
        }
    if args.command == "timeline":
        return {
            "events": face_index.list_face_index_timeline(
                args.index,
                limit=max(1, min(200, int(args.limit))),
                include_snapshots=not args.no_snapshots,
            )
        }
    if args.command == "restore-version":
        return face_index.restore_face_index_version(
            args.version,
            index_dir=args.index,
            allow_blocking_evidence=args.allow_blocking_evidence,
            dry_run=args.dry_run,
        )
    if args.command == "compare-evaluations":
        return compare_evaluation_reports(args.baseline, args.candidate, output_dir=args.output)
    if args.command == "train-classifier":
        return export_lightweight_classifier(
            args.output,
            samples_per_person=args.samples_per_person,
            min_samples_per_person=args.min_samples_per_person,
            classifier_type=args.classifier_type,
        )
    if args.command == "classifier-versions":
        return {"versions": list_lightweight_classifier_versions(args.output, limit=max(1, min(200, int(args.limit))))}
    if args.command == "classifier-events":
        return {"events": list_classifier_events(args.output, limit=max(1, min(200, int(args.limit))))}
    if args.command == "classifier-timeline":
        return {
            "events": list_classifier_timeline(
                args.output,
                limit=max(1, min(200, int(args.limit))),
                include_snapshots=not args.no_snapshots,
            )
        }
    if args.command == "classifier-version-detail":
        return {"version": lightweight_classifier_version_detail(args.version, output_dir=args.output)}
    if args.command == "restore-classifier-version":
        return restore_lightweight_classifier_version(
            args.version,
            output_dir=args.output,
            allow_incompatible_face_index=args.allow_incompatible_face_index,
            dry_run=args.dry_run,
        )
    if args.command == "readiness":
        return build_face_model_readiness(Database(), index_dir=args.index, export_dir=args.exports)
    if args.command == "quality-plan":
        if args.export:
            return export_quality_plan_snapshot(
                Database(),
                index_dir=args.index,
                export_dir=args.exports,
                output_dir=args.output,
                confusion_limit=max(1, min(50, int(args.confusion_limit))),
                include_readiness=args.include_readiness,
            )
        plan = build_quality_gate_plan(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            confusion_limit=max(1, min(20, int(args.confusion_limit))),
            include_readiness=args.include_readiness,
        )
        if args.include_repair_queue:
            repair_queue = build_quality_repair_queue_from_plan(plan)
            summary = repair_queue.get("summary") if isinstance(repair_queue.get("summary"), dict) else {}
            plan["repair_queue"] = {
                "state": repair_queue.get("state"),
                "label": repair_queue.get("label"),
                "step_count": repair_queue.get("step_count"),
                "current_step": repair_queue.get("current_step"),
                "current_step_detail": repair_queue.get("current_step_detail"),
                "summary": summary,
                "primary_action": repair_queue.get("primary_action") if isinstance(repair_queue.get("primary_action"), dict) else None,
            }
            plan["primary_action"] = plan["repair_queue"].get("primary_action")
            plan["primary_action_source"] = "repair_queue"
        return plan
    if args.command == "quality-plan-exports":
        return list_quality_plan_exports(args.output, limit=max(1, min(200, int(args.limit))))
    if args.command == "repair-queue":
        if args.export:
            return export_quality_repair_queue_snapshot(
                Database(),
                index_dir=args.index,
                export_dir=args.exports,
                output_dir=args.output,
                confusion_limit=max(1, min(50, int(args.confusion_limit))),
            )
        return build_quality_repair_queue(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            confusion_limit=max(1, min(20, int(args.confusion_limit))),
        )
    if args.command == "repair-queue-preview":
        return build_quality_repair_queue_primary_action_preview(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            confusion_limit=max(1, min(20, int(args.confusion_limit))),
        )
    if args.command == "review-todo":
        if args.export:
            return export_quality_repair_todo_snapshot(
                Database(),
                index_dir=args.index,
                export_dir=args.exports,
                output_dir=args.output,
                confusion_limit=max(1, min(50, int(args.confusion_limit))),
            )
        return build_quality_repair_todo(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            confusion_limit=max(1, min(20, int(args.confusion_limit))),
        )
    if args.command == "review-todo-exports":
        return list_quality_repair_todo_exports(args.output, limit=max(1, min(200, int(args.limit))))
    if args.command == "review-progress":
        if args.export:
            return export_quality_review_progress_snapshot(
                Database(),
                index_dir=args.index,
                export_dir=args.exports,
                output_dir=args.output,
                confusion_limit=max(1, min(50, int(args.confusion_limit))),
                snapshot_limit=max(1, min(50, int(args.snapshot_limit))),
            )
        return build_quality_review_progress(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            confusion_limit=max(1, min(20, int(args.confusion_limit))),
            snapshot_limit=max(1, min(50, int(args.snapshot_limit))),
        )
    if args.command == "review-progress-exports":
        return list_quality_review_progress_exports(args.output, limit=max(1, min(200, int(args.limit))))
    if args.command == "repair-queue-exports":
        return list_quality_repair_queue_exports(args.output, limit=max(1, min(200, int(args.limit))))
    if args.command == "confusion-report":
        return export_confusion_review_pack(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            output_dir=args.output,
            limit=max(1, min(200, int(args.limit))),
            min_similarity=float(args.min_similarity),
            samples_per_side=max(0, min(24, int(args.samples_per_side))),
            base_url=args.base_url,
            target_cluster_id=args.target_cluster_id,
            target_name=args.target_name,
        )
    if args.command == "next-review-pack":
        return export_next_review_confusion_pack(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            output_dir=args.output,
            confusion_limit=max(1, min(50, int(args.confusion_limit))),
            limit=max(1, min(200, int(args.limit))),
            min_similarity=float(args.min_similarity),
            samples_per_side=max(0, min(24, int(args.samples_per_side))),
            base_url=args.base_url,
        )
    if args.command == "next-review-kit":
        return export_next_review_decision_kit(
            Database(),
            index_dir=args.index,
            export_dir=args.exports,
            output_dir=args.output,
            confusion_limit=max(1, min(50, int(args.confusion_limit))),
            limit=max(1, min(200, int(args.limit))),
            min_similarity=float(args.min_similarity),
            samples_per_side=max(0, min(24, int(args.samples_per_side))),
            base_url=args.base_url,
            prefill=args.prefill,
        )
    if args.command == "confusion-report-exports":
        return list_confusion_review_exports(args.output, limit=max(1, min(200, int(args.limit))))
    if args.command == "confusion-decisions-template":
        return export_confusion_review_decision_template(args.pack, output_dir=args.output, prefill=args.prefill)
    if args.command == "apply-confusion-decisions":
        return apply_confusion_review_decisions(
            Database(),
            args.input,
            dry_run=bool(args.dry_run),
            confirm_reviewed=bool(args.confirm_reviewed),
        )
    if args.command == "confusion-decisions-exports":
        return list_confusion_decision_exports(
            Database(),
            args.output,
            limit=max(1, min(200, int(args.limit))),
        )
    if args.command == "validate-confusion-reviews":
        return validate_confusion_review_consistency(Database())
    raise ValueError(f"Unsupported command: {args.command}")


def parse_float_list(value: str) -> list[float] | None:
    text = (value or "").strip()
    if not text:
        return None
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_command(args)
    except (FileNotFoundError, ValueError) as exc:
        payload = {"ok": False, "error_type": exc.__class__.__name__, "error": str(exc)}
        extra_payload = getattr(exc, "payload", None)
        if isinstance(extra_payload, dict):
            payload["payload"] = extra_payload
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
