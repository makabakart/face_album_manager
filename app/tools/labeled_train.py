from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.core.runtime import bootstrap_project_runtime

bootstrap_project_runtime()

from app.models.database import Database
from app.services.personal_face_model import train_from_labeled_folders
from app.services.training_runs import TrainingRunManager, training_preflight_message


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train/update local face labels from person-named folders.")
    parser.add_argument("root", type=Path, nargs="?", help="Root folder containing one subfolder per person.")
    parser.add_argument("--preflight", action="store_true", help="Check whether the requested training can start without writing training state.")
    parser.add_argument("--status", action="store_true", help="Print a read-only training status snapshot and exit.")
    parser.add_argument("--run-id", default=None, help="Training run id for --status.")
    parser.add_argument("--status-limit", type=int, default=8, help="Recent event count for --status.")
    parser.add_argument("--pause-run", default=None, help="Request pause for an active training_run id after creating a DB backup.")
    parser.add_argument("--cancel-run", default=None, help="Request cancel for an active training_run id after creating a DB backup.")
    parser.add_argument("--max-files", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument(
        "--assign-mode",
        choices=["dominant", "top-per-media", "all", "manual-confirmed"],
        default="dominant",
        help="How to choose training faces inside each labeled folder.",
    )
    parser.add_argument("--eps", type=float, default=0.42, help="Cosine DBSCAN eps for dominant-face selection.")
    parser.add_argument("--min-samples", type=int, default=2, help="Minimum samples for a dominant face cluster.")
    parser.add_argument("--min-quality", type=float, default=0.25, help="Minimum detector quality before training selection.")
    parser.add_argument("--frame-interval", type=float, default=None, help="Override video frame sampling interval in seconds.")
    parser.add_argument("--progress-interval", type=float, default=5.0, help="Seconds between progress lines.")
    parser.add_argument("--no-export-index", action="store_true", help="Do not export data/face_model after training.")
    parser.add_argument("--no-apply-labels", action="store_true", help="Record training samples without changing face cluster assignments.")
    parser.add_argument("--resume-run", default=None, help="Resume a specific training_run id.")
    parser.add_argument("--no-resume", action="store_true", help="Always create a new training run.")
    parser.add_argument("--exclude-holdout-manifest", type=Path, default=None, help="Skip files listed in a holdout_*.json manifest during training.")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    mode_count = sum(1 for value in (args.preflight, args.status, args.pause_run, args.cancel_run) if value)
    if mode_count > 1:
        parser.error("--preflight, --status, --pause-run, and --cancel-run are mutually exclusive")

    if args.preflight:
        if args.root is None:
            parser.error("root is required for --preflight")
        training_root = args.root.expanduser()
        exists = training_root.exists() and training_root.is_dir()
        normalized_root = str(training_root.resolve()) if exists else str(training_root)
        result: dict[str, object]
        if exists:
            manager = TrainingRunManager(Database())
            result = manager.training_start_preflight(
                normalized_root,
                args.max_files,
                exclude_holdout_manifest=args.exclude_holdout_manifest,
            )
            result.update({"root": str(args.root), "normalized_root": normalized_root, "exists": True})
            result["message"] = training_preflight_message(result)
        else:
            result = {
                "root": str(args.root),
                "normalized_root": normalized_root,
                "exists": False,
                "allowed": False,
                "requires_smoke": False,
                "reason": "root_missing",
                "message": "training root must be an existing directory",
            }
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.pause_run or args.cancel_run:
        action = "pause" if args.pause_run else "cancel"
        run_id = args.pause_run or args.cancel_run
        if not run_id:
            parser.error(f"--{action}-run requires a run id")
        manager = TrainingRunManager(Database())
        try:
            backup_path = manager.backup_database()
            if action == "pause":
                manager.pause_run(run_id)
            else:
                manager.cancel_run(run_id)
            result = {
                "ok": True,
                "action": action,
                "run_id": run_id,
                "backup_path": backup_path,
                "status": manager.status_snapshot(run_id=run_id, event_limit=args.status_limit),
            }
        except Exception as exc:
            print(f"training {action} failed: {exc}", file=sys.stderr, flush=True)
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.status:
        root = str(args.root.resolve()) if args.root and args.root.exists() else (str(args.root) if args.root else "")
        manager = TrainingRunManager(Database())
        result = manager.status_snapshot(
            run_id=args.run_id or args.resume_run,
            root=root,
            event_limit=args.status_limit,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.root is None:
        parser.error("root is required unless --preflight, --status, or a control command is used")

    try:
        summary = train_from_labeled_folders(
            root=args.root,
            max_files=args.max_files,
            assign_mode=args.assign_mode,
            eps=args.eps,
            min_samples=args.min_samples,
            min_quality=args.min_quality,
            frame_interval=args.frame_interval,
            progress_interval=args.progress_interval,
            export_index=not args.no_export_index,
            resume=not args.no_resume,
            resume_run_id=args.resume_run,
            apply_labels=not args.no_apply_labels,
            exclude_holdout_manifest=args.exclude_holdout_manifest,
        )
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
