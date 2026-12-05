from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import load_config
from app.core.paths import FACE_MODEL_DIR, LOG_DIR, ensure_project_dirs
from app.models.database import Database
from app.services.clustering import ClusterService
from app.services.embedding_cache import EmbeddingCache
from app.services.face_engine import build_face_engine, status_as_dict
from app.services.face_index import LoadedFaceIndex, export_face_index, load_face_index, match_face, refresh_face_index_source_run_snapshot
from app.services.holdout import filter_dataset_excluding_paths, holdout_paths_from_manifest
from app.services.labeled_dataset import LabeledDataset, limit_labeled_dataset, scan_labeled_dataset
from app.services.lightweight_classifier import classifier_status, fuse_with_prototype_result, match_embedding
from app.services.scanner import ScanService
from app.services.thumbnail import ThumbnailService
from app.services.training_runs import TrainingCancelled, TrainingRunLock, TrainingRunManager
from app.services.training_sample_selector import TrainingSampleSelector
from app.tasks.task_manager import TaskStatus


@dataclass(slots=True)
class LabelTrainingStats:
    label: str
    files: int = 0
    scanned: int = 0
    skipped: int = 0
    errors: int = 0
    faces: int = 0
    selected_faces: int = 0
    rejected_faces: int = 0
    cluster_id: int | None = None
    status: str = "completed"


@dataclass(slots=True)
class PersonalTrainingSummary:
    run_id: str
    root: str
    total_files: int
    unsupported_files: int = 0
    labels: list[LabelTrainingStats] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    backup_path: str | None = None
    log_path: str | None = None
    index: dict[str, Any] | None = None
    holdout_manifest: str | None = None
    excluded_holdout_files: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "root": self.root,
            "total_files": self.total_files,
            "unsupported_files": self.unsupported_files,
            "labels": [asdict(label) for label in self.labels],
            "errors": self.errors[:20],
            "error_count": len(self.errors),
            "backup_path": self.backup_path,
            "log_path": self.log_path,
            "index": self.index,
            "holdout_manifest": self.holdout_manifest,
            "excluded_holdout_files": self.excluded_holdout_files,
        }


class ProgressReporter:
    def __init__(self, log_path: Path, interval_sec: float = 5.0) -> None:
        self.log_path = log_path
        self.interval_sec = max(1.0, interval_sec)
        self.started_at = time.time()
        self._last_emit = 0.0
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, message: str, force: bool = False) -> None:
        if should_skip_legacy_training_log(message):
            return
        now = time.time()
        if not force and now - self._last_emit < self.interval_sec:
            return
        self._last_emit = now
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def progress(
        self,
        completed: int,
        total: int,
        faces: int,
        selected_faces: int,
        skipped: int,
        errors: int,
        current_label: str,
        current_path: Path,
    ) -> None:
        elapsed = max(0.001, time.time() - self.started_at)
        speed = completed / elapsed
        remaining = max(0, total - completed)
        eta = remaining / speed if speed > 0 else None
        percent = completed / total * 100 if total else 0.0
        self.emit(
            (
                f"{completed}/{total} {percent:.2f}% | "
                f"{speed:.2f} files/s | ETA {format_eta(eta)} | "
                f"faces {faces} | selected {selected_faces} | "
                f"skipped {skipped} | errors {errors} | "
                f"{current_label} / {current_path.name}"
            )
        )


def should_skip_legacy_training_log(message: str) -> bool:
    markers = (
        "训练集：",
        "人物文件夹：",
        "已排除 holdout",
        "已备份数据库",
        "识别引擎：",
        "开始导出可复用",
        "索引已更新：",
        "索引来源快照",
        "训练完成 |",
        "训练已取消：",
        "训练失败：",
        "跳过已完成的人物：",
        "开始人物：",
        "完成人物：",
        "锛",
        "歿",
        "鏂",
        "璁",
        "绱",
        "閿",
        "鑴",
        "寮€",
        "妫€",
        "淇�",
        "绉?",
        "鍒�",
    )
    return any(marker in message for marker in markers)


def load_private_model(index_dir: Path = FACE_MODEL_DIR) -> LoadedFaceIndex:
    return load_face_index(index_dir)


def match_private_face(
    embedding: Any,
    index: LoadedFaceIndex | None = None,
    index_dir: Path = FACE_MODEL_DIR,
    threshold: float | None = None,
    use_classifier: bool = True,
) -> dict[str, Any]:
    loaded_index = index or load_private_model(index_dir)
    prototype_result = match_face(loaded_index, embedding, threshold=threshold)
    classifier = classifier_status(index_dir)
    if not use_classifier or not classifier.get("exists"):
        prototype_result["fusion"] = "prototype_only"
        return prototype_result
    if not classifier.get("usable"):
        prototype_result["fusion"] = "prototype_only"
        prototype_result["classifier_error"] = classifier.get("compatibility_reason") or "classifier_not_usable"
        prototype_result["classifier_available"] = False
        return prototype_result
    try:
        classifier_result = match_embedding(embedding, output_dir=index_dir, threshold=threshold)
    except Exception as exc:
        prototype_result["fusion"] = "prototype_only"
        prototype_result["classifier_error"] = str(exc)
        return prototype_result
    return fuse_with_prototype_result(prototype_result, classifier_result)


def train_from_labeled_folders(
    root: Path,
    max_files: int | None = None,
    assign_mode: str = "dominant",
    eps: float = 0.42,
    min_samples: int = 2,
    min_quality: float = 0.25,
    frame_interval: float | None = None,
    progress_interval: float = 5.0,
    export_index: bool = True,
    resume: bool = True,
    resume_run_id: str | None = None,
    apply_labels: bool = True,
    exclude_holdout_manifest: Path | None = None,
) -> PersonalTrainingSummary:
    with TrainingRunLock(root) as training_lock:
        summary = _train_from_labeled_folders_unlocked(
            root=root,
            max_files=max_files,
            assign_mode=assign_mode,
            eps=eps,
            min_samples=min_samples,
            min_quality=min_quality,
            frame_interval=frame_interval,
            progress_interval=progress_interval,
            export_index=export_index,
            resume=resume,
            resume_run_id=resume_run_id,
            apply_labels=apply_labels,
            exclude_holdout_manifest=exclude_holdout_manifest,
            training_lock=training_lock,
        )
        return summary


def _train_from_labeled_folders_unlocked(
    root: Path,
    max_files: int | None = None,
    assign_mode: str = "dominant",
    eps: float = 0.42,
    min_samples: int = 2,
    min_quality: float = 0.25,
    frame_interval: float | None = None,
    progress_interval: float = 5.0,
    export_index: bool = True,
    resume: bool = True,
    resume_run_id: str | None = None,
    apply_labels: bool = True,
    exclude_holdout_manifest: Path | None = None,
    training_lock: TrainingRunLock | None = None,
) -> PersonalTrainingSummary:
    ensure_project_dirs()
    dataset = scan_labeled_dataset(root, max_files=None)
    excluded_holdout_files = 0
    if exclude_holdout_manifest is not None:
        dataset, excluded_holdout_files = filter_dataset_excluding_paths(dataset, holdout_paths_from_manifest(exclude_holdout_manifest))
    dataset = limit_labeled_dataset(dataset, max_files=max_files)
    log_path = LOG_DIR / f"labeled-train-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    reporter = ProgressReporter(log_path, interval_sec=progress_interval)
    config = load_config()
    if frame_interval is not None:
        config.frame_interval_sec = max(0.5, float(frame_interval))
    run_config = {
        "assign_mode": assign_mode,
        "eps": eps,
        "min_samples": min_samples,
        "min_quality": min_quality,
        "frame_interval_sec": config.frame_interval_sec,
        "max_files": max_files,
        "training_file_count": dataset.supported_files,
        "training_label_count": dataset.label_count,
        "training_sampling_method": "balanced_by_label" if max_files and max_files > 0 else "all_files",
        "training_selected_labels": [group.label for group in dataset.groups[:100]],
        "export_index": export_index,
        "apply_labels": apply_labels,
        "exclude_holdout_manifest": str(exclude_holdout_manifest) if exclude_holdout_manifest else None,
        "excluded_holdout_files": excluded_holdout_files,
        "model_layer": "private_prototype_training",
    }

    db = Database()
    runs = TrainingRunManager(db)
    runs.require_smoke_test_before_full_training(str(dataset.root), max_files, expected_label_count=dataset.label_count)
    run = runs.create_or_resume_run(
        dataset.root,
        dataset.supported_files,
        config=run_config,
        log_path=log_path,
        resume_run_id=resume_run_id,
        resume=resume,
    )
    if training_lock is not None:
        training_lock.set_run_id(run.id)
    summary = PersonalTrainingSummary(
        run_id=run.id,
        root=str(dataset.root),
        total_files=dataset.supported_files,
        unsupported_files=dataset.unsupported_files,
        backup_path=run.backup_path,
        log_path=str(log_path),
        holdout_manifest=str(exclude_holdout_manifest) if exclude_holdout_manifest else None,
        excluded_holdout_files=excluded_holdout_files,
    )
    reporter.emit(f"Training dataset: {dataset.root}", force=True)
    reporter.emit(f"run_id: {run.id}", force=True)
    reporter.emit(
        f"Labels: {dataset.label_count} | media files: {dataset.supported_files} | unsupported files: {dataset.unsupported_files}",
        force=True,
    )
    if excluded_holdout_files:
        reporter.emit(f"Excluded holdout files: {excluded_holdout_files} | manifest={exclude_holdout_manifest}", force=True)
    if run.backup_path:
        reporter.emit(f"Database backup: {run.backup_path}", force=True)

    reporter.emit(f"训练集：{dataset.root}", force=True)
    reporter.emit(f"run_id：{run.id}", force=True)
    reporter.emit(f"人物文件夹：{dataset.label_count}，媒体文件：{dataset.supported_files}，不支持文件：{dataset.unsupported_files}", force=True)
    if excluded_holdout_files:
        reporter.emit(f"已排除 holdout 文件：{excluded_holdout_files}，manifest={exclude_holdout_manifest}", force=True)
    if run.backup_path:
        reporter.emit(f"已备份数据库：{run.backup_path}", force=True)

    embeddings = EmbeddingCache()
    thumbnails = ThumbnailService(size=config.thumbnail_size)
    engine = build_face_engine(config)
    reporter.emit(f"Face engine: {json.dumps(status_as_dict(engine.status), ensure_ascii=False)}", force=True)
    reporter.emit(f"识别引擎：{json.dumps(status_as_dict(engine.status), ensure_ascii=False)}", force=True)
    if not engine.status.available:
        runs.finish_run(run.id, "failed", engine.status.message)
        raise RuntimeError(f"local face engine unavailable: {engine.status.message}")

    cluster_service = ClusterService(db, config, embeddings)
    scanner = ScanService(db, config, thumbnails, embeddings, engine, cluster_service)
    selector = TrainingSampleSelector(embeddings, cluster_service)
    task = TaskStatus(id=run.id, kind="labeled-train", root=str(dataset.root), total=dataset.supported_files)
    global_stats = {
        "completed": run.completed_files,
        "faces": 0,
        "selected_faces": run.selected_faces,
        "skipped": 0,
        "errors": run.error_count,
    }

    try:
        for group in dataset.groups:
            label_stats = train_label_group(
                dataset=dataset,
                group_label=group.label,
                group_files=group.files,
                db=db,
                runs=runs,
                run_id=run.id,
                scanner=scanner,
                selector=selector,
                task=task,
                assign_mode=assign_mode,
                eps=eps,
                min_samples=min_samples,
                min_quality=min_quality,
                reporter=reporter,
                global_stats=global_stats,
                summary=summary,
                apply_labels=apply_labels,
            )
            summary.labels.append(label_stats)
            runs.checkpoint(run.id)

        if export_index:
            runs.checkpoint(run.id)
            reporter.emit("Exporting reusable private face index", force=True)
            reporter.emit("开始导出可复用人脸特征索引", force=True)
            summary.index = export_face_index(source_run_id=run.id, source_mode="training-run")
            reporter.emit(f"Face index updated: {json.dumps(summary.index, ensure_ascii=False)}", force=True)
            reporter.emit(f"索引已更新：{json.dumps(summary.index, ensure_ascii=False)}", force=True)
        runs.finish_run(run.id, "completed", "completed")
        if export_index and summary.index:
            refreshed = refresh_face_index_source_run_snapshot(source_run_id=run.id)
            summary.index["source_run"] = refreshed.get("source_run", summary.index.get("source_run"))
            summary.index["source_run_refreshed"] = refreshed
            reporter.emit(f"Face index source snapshot refreshed: {json.dumps(refreshed, ensure_ascii=False)}", force=True)
            reporter.emit(f"索引来源快照已刷新：{json.dumps(refreshed, ensure_ascii=False)}", force=True)
        reporter.emit(
            (
                f"训练完成 | run_id {run.id} | 人物 {len(summary.labels)} | 文件 {dataset.supported_files} | "
                f"检测人脸 {global_stats['faces']} | 训练采用 {global_stats['selected_faces']} | "
                f"跳过 {global_stats['skipped']} | 错误 {global_stats['errors']} | 日志 {log_path}"
            ),
            force=True,
        )
        reporter.emit(
            (
                f"Training completed | run_id {run.id} | labels {len(summary.labels)} | files {dataset.supported_files} | "
                f"faces {global_stats['faces']} | selected {global_stats['selected_faces']} | "
                f"skipped {global_stats['skipped']} | errors {global_stats['errors']} | log {log_path}"
            ),
            force=True,
        )
        return summary
    except TrainingCancelled as exc:
        runs.finish_run(run.id, "cancelled", str(exc))
        reporter.emit(f"Training cancelled: {exc}", force=True)
        reporter.emit(f"训练已取消：{exc}", force=True)
        raise
    except Exception as exc:
        runs.finish_run(run.id, "failed", str(exc))
        reporter.emit(f"Training failed: {exc}", force=True)
        reporter.emit(f"训练失败：{exc}", force=True)
        raise


def train_label_group(
    dataset: LabeledDataset,
    group_label: str,
    group_files: list[Path],
    db: Database,
    runs: TrainingRunManager,
    run_id: str,
    scanner: ScanService,
    selector: TrainingSampleSelector,
    task: TaskStatus,
    assign_mode: str,
    eps: float,
    min_samples: int,
    min_quality: float,
    reporter: ProgressReporter,
    global_stats: dict[str, int],
    summary: PersonalTrainingSummary,
    apply_labels: bool = True,
) -> LabelTrainingStats:
    label_stats = LabelTrainingStats(label=group_label, files=len(group_files))
    if apply_labels:
        cluster_id = db.ensure_cluster(group_label, kind="user")
        mark_cluster_as_user_label(db, cluster_id)
    else:
        row = db.get_cluster_by_name(group_label)
        cluster_id = int(row["id"]) if row else None
    label_stats.cluster_id = cluster_id

    if runs.label_is_completed(run_id, group_label, expected_media_count=len(group_files)):
        stored = runs.label_sample_summary(run_id, group_label)
        label_stats.status = "skipped_completed"
        label_stats.skipped = len(group_files)
        label_stats.faces = stored["face_rows"]
        label_stats.selected_faces = stored["selected_faces"]
        label_stats.rejected_faces = stored["rejected_faces"]
        label_stats.errors = stored["errors"]
        reporter.emit(
            (
                f"Skipped completed label: {group_label} | files {len(group_files)} | cluster_id={cluster_id} | "
                f"faces {label_stats.faces} | selected {label_stats.selected_faces} | "
                f"rejected {label_stats.rejected_faces} | errors {label_stats.errors}"
            ),
            force=True,
        )
        reporter.emit(
            (
                f"跳过已完成的人物：{group_label}，文件 {len(group_files)}，cluster_id={cluster_id} | "
                f"历史人脸 {label_stats.faces} | 已采用 {label_stats.selected_faces} | "
                f"已排除 {label_stats.rejected_faces} | 错误 {label_stats.errors}"
            ),
            force=True,
        )
        return label_stats

    processed_media_ids = runs.processed_media_ids(run_id, group_label)
    label_face_rows = runs.pending_face_rows_for_label(run_id, group_label)
    label_stats.faces = len(label_face_rows)
    global_stats["faces"] += len(label_face_rows)
    reporter.emit(f"Start label: {group_label} | files {len(group_files)} | cluster_id={cluster_id}", force=True)
    reporter.emit(f"开始人物：{group_label}，文件 {len(group_files)}，cluster_id={cluster_id}", force=True)

    for path in group_files:
        runs.checkpoint(run_id)
        existing = db.get_media_by_path(str(path))
        if existing is not None and int(existing["id"]) in processed_media_ids:
            label_stats.skipped += 1
            global_stats["skipped"] += 1
            continue
        task.current = str(path)
        runs.update_run(run_id, current_label=group_label, current_path=str(path), message="scanning")
        try:
            changed = scanner.scan_media(path, task, only_new=False)
            if changed:
                label_stats.scanned += 1
            else:
                label_stats.skipped += 1
                global_stats["skipped"] += 1
            media = db.get_media_by_path(str(path))
            if media is not None:
                rows = runs.face_rows_for_media(int(media["id"]))
                runs.record_pending_faces(run_id, group_label, int(media["id"]), rows)
                processed_media_ids.add(int(media["id"]))
                label_face_rows.extend(rows)
                label_stats.faces += len(rows)
                global_stats["faces"] += len(rows)
        except Exception as exc:
            message = str(exc)
            label_stats.errors += 1
            summary.errors.append({"label": group_label, "path": str(path), "error": message})
            runs.record_file_error(run_id, group_label, path, message)
            db.log_task_error(run_id, "labeled-train", str(dataset.root), str(path), message)
            runs.increment_progress(run_id, completed_delta=1, error_delta=1, current_label=group_label, current_path=str(path), message=message)
            global_stats["completed"] += 1
            global_stats["errors"] += 1
        else:
            runs.increment_progress(run_id, completed_delta=1, current_label=group_label, current_path=str(path), message="scanned")
            global_stats["completed"] += 1
        finally:
            reporter.progress(
                completed=global_stats["completed"],
                total=dataset.supported_files,
                faces=global_stats["faces"],
                selected_faces=global_stats["selected_faces"],
                skipped=global_stats["skipped"],
                errors=global_stats["errors"],
                current_label=group_label,
                current_path=path,
            )

    runs.checkpoint(run_id)
    selection = selector.select(
        label_face_rows,
        mode=assign_mode,
        eps=eps,
        min_samples=max(2, int(min_samples)),
        min_quality=float(min_quality),
    )
    if apply_labels and cluster_id is not None and selection.selected:
        db.set_face_cluster(selection.selected, cluster_id, user_labeled=True)
        db.update_cluster_cover(cluster_id)
    if apply_labels and selection.rejected:
        db.set_face_cluster(selection.rejected, None, user_labeled=False)
    runs.mark_selection(run_id, selection.selected, selection.rejected, selection.reason)
    runs.increment_progress(run_id, selected_delta=len(selection.selected), rejected_delta=len(selection.rejected), current_label=group_label, message="label_completed")
    runs.checkpoint(run_id)
    label_stats.selected_faces = len(selection.selected)
    label_stats.rejected_faces = len(selection.rejected)
    global_stats["selected_faces"] += len(selection.selected)
    reporter.emit(
        (
            f"Completed label: {group_label} | files {label_stats.files} | "
            f"scanned/rescanned {label_stats.scanned} | cached/skipped {label_stats.skipped} | "
            f"faces {label_stats.faces} | selected {label_stats.selected_faces} | "
            f"rejected {label_stats.rejected_faces} | errors {label_stats.errors} | "
            f"selector {selection.reason}/{selection.backend}"
        ),
        force=True,
    )
    reporter.emit(
        (
            f"完成人物：{group_label} | 文件 {label_stats.files} | "
            f"新增/重扫 {label_stats.scanned} | 缓存跳过 {label_stats.skipped} | "
            f"检测人脸 {label_stats.faces} | 训练采用 {label_stats.selected_faces} | "
            f"保留未分类 {label_stats.rejected_faces} | 错误 {label_stats.errors} | "
            f"策略 {selection.reason}/{selection.backend}"
        ),
        force=True,
    )
    return label_stats


def mark_cluster_as_user_label(db: Database, cluster_id: int) -> None:
    with db.connect() as conn:
        conn.execute(
            """
            UPDATE cluster
            SET kind = 'user',
                review_status = 'confirmed',
                confirmed_at = COALESCE(confirmed_at, CURRENT_TIMESTAMP),
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (cluster_id,),
        )


def format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return f"{hours}h{minutes:02d}m"
