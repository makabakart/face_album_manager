from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover - Windows path
    fcntl = None

try:
    import msvcrt  # type: ignore
except ImportError:  # pragma: no cover - POSIX path
    msvcrt = None

from app.core.paths import BACKUP_DIR, DATA_DIR, LOG_DIR
from app.models.database import Database
from app.services.holdout import filter_dataset_excluding_paths, holdout_paths_from_manifest
from app.services.labeled_dataset import limit_labeled_dataset, scan_labeled_dataset


RESUMABLE_STATUSES = {"pending", "running", "paused", "failed"}
AUTO_RESUMABLE_STATUSES = {"pending", "running", "paused"}
PAUSABLE_STATUSES = {"pending", "running"}
RESUME_ALLOWED_STATUSES = {"paused"}
CANCELLABLE_STATUSES = {"pending", "running", "paused"}
TRAINING_SMOKE_MAX_FILES = 30
TRAINING_SMOKE_MIN_LABELS = 2
TRAINING_LOCK_PATH = DATA_DIR / "training.lock"
TRAINING_LOCK_STATUS_PATH = DATA_DIR / "training.lock.json"


class TrainingCancelled(RuntimeError):
    pass


class TrainingLockError(RuntimeError):
    pass


class TrainingRunTransitionError(ValueError):
    def __init__(self, run_id: str, action: str, status: str, allowed: set[str]) -> None:
        allowed_text = ", ".join(sorted(allowed))
        super().__init__(f"cannot {action} training run {run_id} from status {status}; allowed: {allowed_text}")
        self.run_id = run_id
        self.action = action
        self.status = status
        self.allowed = set(allowed)


class TrainingSmokeTestRequired(ValueError):
    def __init__(
        self,
        root: str,
        max_files: int | None,
        smoke_max_files: int = TRAINING_SMOKE_MAX_FILES,
        required_label_count: int | None = None,
        latest_label_count: int | None = None,
    ) -> None:
        requested = "full" if max_files is None else str(max_files)
        label_requirement = ""
        if required_label_count and required_label_count > 1:
            latest = f"; latest smoke covered {latest_label_count or 0} labels" if latest_label_count is not None else ""
            label_requirement = f" covering at least {required_label_count} labels{latest}"
        super().__init__(
            f"full training for {root} requires a completed <= {smoke_max_files}-file smoke test{label_requirement} first; "
            f"requested max_files={requested}"
        )
        self.root = root
        self.max_files = max_files
        self.smoke_max_files = smoke_max_files
        self.required_label_count = required_label_count
        self.latest_label_count = latest_label_count


class TrainingRunLock:
    def __init__(
        self,
        root: Path | str,
        lock_path: Path = TRAINING_LOCK_PATH,
        status_path: Path = TRAINING_LOCK_STATUS_PATH,
    ) -> None:
        self.root = str(root)
        self.lock_path = lock_path
        self.status_path = status_path
        self.pid = os.getpid()
        self._fh: Any | None = None
        self._locked = False

    def __enter__(self) -> "TrainingRunLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def acquire(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._fh = self.lock_path.open("a+", encoding="utf-8")
        existing_snapshot = self.snapshot()
        try:
            self._lock_file()
        except OSError as exc:
            self._fh.close()
            self._fh = None
            snapshot = existing_snapshot or self.snapshot()
            raise TrainingLockError(self._format_lock_error(snapshot)) from exc
        self._locked = True
        self._write_payload({"status": "running", "pid": self.pid, "root": self.root, "started_at": utc_now()})

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if self._locked:
                payload = self.snapshot()
                payload.update({"status": "released", "pid": self.pid, "root": self.root, "released_at": utc_now()})
                self._write_payload(payload)
                self._unlock_file()
        finally:
            self._locked = False
            self._fh.close()
            self._fh = None

    def snapshot(self) -> dict[str, Any]:
        errors: list[str] = []
        texts: list[str] = []
        try:
            if self._fh is not None:
                self._fh.seek(0)
                texts.append(self._fh.read())
        except Exception as exc:
            errors.append(str(exc))
        for path in (self.lock_path, self.status_path):
            try:
                if path.exists():
                    texts.append(path.read_text(encoding="utf-8-sig", errors="replace"))
            except Exception as exc:
                errors.append(str(exc))
        for text in texts:
            if not text.strip():
                continue
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    return data
                return {"raw": text[:500]}
            except Exception as exc:
                errors.append(str(exc))
        return {"error": "; ".join(errors)} if errors else {}

    def set_run_id(self, run_id: str) -> None:
        if not self._locked:
            return
        payload = self.snapshot()
        payload.update({"status": "running", "pid": self.pid, "root": self.root, "run_id": run_id, "updated_at": utc_now()})
        self._write_payload(payload)

    def _lock_file(self) -> None:
        if self._fh is None:
            raise OSError("lock file is not open")
        self._fh.seek(0)
        if msvcrt is not None:
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
        elif fcntl is not None:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_file(self) -> None:
        if self._fh is None:
            return
        self._fh.seek(0)
        if msvcrt is not None:
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        elif fcntl is not None:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)

    def _write_payload(self, payload: dict[str, Any]) -> None:
        if self._fh is None:
            return
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    def _format_lock_error(self, snapshot: dict[str, Any]) -> str:
        pid = snapshot.get("pid") or "unknown"
        root = snapshot.get("root") or "unknown"
        run_id = snapshot.get("run_id") or "unknown"
        started_at = snapshot.get("started_at") or snapshot.get("updated_at") or "unknown"
        return f"another labeled training process is already running: pid={pid}, run_id={run_id}, root={root}, started_at={started_at}"


@dataclass(slots=True)
class TrainingRunRecord:
    id: str
    root: str
    status: str
    total_files: int
    completed_files: int
    selected_faces: int
    rejected_faces: int
    error_count: int
    log_path: str | None
    backup_path: str | None


class TrainingRunManager:
    def __init__(self, db: Database) -> None:
        self.db = db

    def backup_database(self) -> str | None:
        if not self.db.path.exists():
            return None
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        target = BACKUP_DIR / f"before-labeled-train-{datetime.now().strftime('%Y%m%d-%H%M%S')}.db"
        self.db.backup_to(target)
        return str(target)

    def create_or_resume_run(
        self,
        root: Path,
        total_files: int,
        config: dict[str, Any],
        log_path: Path,
        resume_run_id: str | None = None,
        resume: bool = True,
    ) -> TrainingRunRecord:
        root_text = str(root)
        if resume_run_id:
            row = self.get_run_row(resume_run_id)
            if row is None:
                raise ValueError(f"training run not found: {resume_run_id}")
            if str(row["status"]) not in RESUMABLE_STATUSES:
                raise ValueError(f"training run cannot be resumed from status {row['status']}: {resume_run_id}")
        elif resume:
            row = self.latest_resumable_run(root_text)
        else:
            row = None
        if row is not None:
            backup_path = self.backup_database()
            self.update_run(
                str(row["id"]),
                status="running",
                total_files=total_files,
                log_path=str(log_path),
                backup_path=backup_path or row["backup_path"],
                message="resumed",
                started_at=str(row["started_at"] or utc_now()),
                finished_at=None,
            )
            updated = self.get_run_row(str(row["id"]))
            self.record_event(str(row["id"]), "resumed", "resumed")
            return self.row_to_record(updated)

        backup_path = self.backup_database()
        run_id = uuid.uuid4().hex
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO training_run (
                    id, root, status, started_at, total_files, completed_files,
                    selected_faces, rejected_faces, error_count, config_json,
                    log_path, backup_path, message
                )
                VALUES (?, ?, 'running', ?, ?, 0, 0, 0, 0, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    root_text,
                    now,
                    int(total_files),
                    json.dumps(config, ensure_ascii=False, sort_keys=True),
                    str(log_path),
                    backup_path,
                    "started",
                ),
            )
        self.record_event(run_id, "started", "started")
        row = self.get_run_row(run_id)
        return self.row_to_record(row)

    def latest_resumable_run(self, root: str) -> Any | None:
        placeholders = ",".join("?" for _ in AUTO_RESUMABLE_STATUSES)
        with self.db.connect() as conn:
            return conn.execute(
                f"""
                SELECT *
                FROM training_run
                WHERE root = ?
                  AND status IN ({placeholders})
                ORDER BY started_at DESC, created_at DESC
                LIMIT 1
                """,
                (root, *sorted(AUTO_RESUMABLE_STATUSES)),
            ).fetchone()

    def smoke_test_run_for_root(
        self,
        root: str,
        smoke_max_files: int = TRAINING_SMOKE_MAX_FILES,
        required_label_count: int | None = None,
    ) -> Any | None:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM training_run
                WHERE root = ?
                  AND status = 'completed'
                ORDER BY COALESCE(finished_at, started_at, updated_at, created_at) DESC
                """,
                (root,),
            ).fetchall()
            for row in rows:
                if not _is_smoke_candidate_row(row, smoke_max_files):
                    continue
                label_count = _training_sample_label_count(conn, str(row["id"]))
                if required_label_count and label_count < required_label_count:
                    continue
                return row
        return None

    def latest_smoke_candidate_for_root(self, root: str, smoke_max_files: int = TRAINING_SMOKE_MAX_FILES) -> Any | None:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM training_run
                WHERE root = ?
                  AND status = 'completed'
                ORDER BY COALESCE(finished_at, started_at, updated_at, created_at) DESC
                """,
                (root,),
            ).fetchall()
        for row in rows:
            if _is_smoke_candidate_row(row, smoke_max_files):
                return row
        return None

    def smoke_label_count(self, run_id: str) -> int:
        with self.db.connect() as conn:
            return _training_sample_label_count(conn, run_id)

    def require_smoke_test_before_full_training(
        self,
        root: str,
        max_files: int | None,
        smoke_max_files: int = TRAINING_SMOKE_MAX_FILES,
        expected_label_count: int | None = None,
    ) -> Any | None:
        if not _requires_smoke_test(max_files, smoke_max_files):
            return None
        required_label_count = _required_smoke_label_count(expected_label_count, smoke_max_files)
        row = self.smoke_test_run_for_root(
            root,
            smoke_max_files=smoke_max_files,
            required_label_count=required_label_count,
        )
        if row is None:
            latest = self.latest_smoke_candidate_for_root(root, smoke_max_files=smoke_max_files)
            latest_label_count = self.smoke_label_count(str(latest["id"])) if latest is not None else None
            raise TrainingSmokeTestRequired(
                root,
                max_files,
                smoke_max_files,
                required_label_count=required_label_count,
                latest_label_count=latest_label_count,
            )
        return row

    def training_start_preflight(
        self,
        root: str,
        max_files: int | None,
        smoke_max_files: int = TRAINING_SMOKE_MAX_FILES,
        exclude_holdout_manifest: str | Path | None = None,
    ) -> dict[str, Any]:
        holdout = _training_holdout_preflight(root, max_files, exclude_holdout_manifest)
        expected_label_count = _int_or_none(holdout.get("training_label_count") or holdout.get("post_holdout_label_count"))
        required_label_count = _required_smoke_label_count(expected_label_count, smoke_max_files)
        requires_smoke = _requires_smoke_test(max_files, smoke_max_files)
        smoke_row = (
            self.smoke_test_run_for_root(
                root,
                smoke_max_files=smoke_max_files,
                required_label_count=required_label_count,
            )
            if requires_smoke
            else None
        )
        latest_smoke_row = self.latest_smoke_candidate_for_root(root, smoke_max_files=smoke_max_files) if requires_smoke else None
        allowed = not requires_smoke or smoke_row is not None
        requested = "full" if max_files is None else int(max_files)
        reason = "ready"
        if not requires_smoke:
            reason = "small_sample_allowed"
        elif smoke_row is None:
            reason = "missing_smoke_test"
        if holdout.get("holdout_error"):
            allowed = False
            reason = str(holdout.get("holdout_reason") or "holdout_error")
        if smoke_row is None and latest_smoke_row is not None and reason == "missing_smoke_test":
            latest_label_count = self.smoke_label_count(str(latest_smoke_row["id"]))
            if latest_label_count < required_label_count:
                reason = "missing_representative_smoke_test"
        return {
            "root": root,
            "max_files": max_files,
            "requested": requested,
            "smoke_max_files": smoke_max_files,
            "requires_smoke": requires_smoke,
            "allowed": allowed,
            "reason": reason,
            "smoke_required_label_count": required_label_count if requires_smoke else 0,
            "smoke_run": self._training_run_brief_with_labels(smoke_row) if smoke_row is not None else None,
            "latest_smoke_candidate": self._training_run_brief_with_labels(latest_smoke_row) if smoke_row is None and latest_smoke_row is not None else None,
            **holdout,
        }

    def _training_run_brief_with_labels(self, row: Any | None) -> dict[str, Any] | None:
        if row is None:
            return None
        payload = _training_run_brief(row)
        payload["label_count"] = self.smoke_label_count(str(row["id"]))
        return payload

    def latest_run_row(self, root: str = "") -> Any | None:
        params: list[Any] = []
        where = ""
        if root.strip():
            where = "WHERE root = ?"
            params.append(root.strip())
        with self.db.connect() as conn:
            return conn.execute(
                f"""
                SELECT *
                FROM training_run
                {where}
                ORDER BY COALESCE(started_at, created_at) DESC
                LIMIT 1
                """,
                params,
            ).fetchone()

    def list_run_rows(self, limit: int = 20, root: str = "") -> list[Any]:
        limit = max(1, min(200, int(limit)))
        params: list[Any] = []
        where = ""
        if root.strip():
            where = "WHERE root = ?"
            params.append(root.strip())
        params.append(limit)
        with self.db.connect() as conn:
            return conn.execute(
                f"""
                SELECT *
                FROM training_run
                {where}
                ORDER BY COALESCE(started_at, created_at) DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

    def event_rows(self, run_id: str, limit: int = 30) -> list[Any]:
        limit = max(1, min(200, int(limit)))
        with self.db.connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM training_event
                WHERE run_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()

    def status_snapshot(
        self,
        run_id: str | None = None,
        root: str = "",
        event_limit: int = 8,
        recent_limit: int = 5,
        log_lines: int = 0,
    ) -> dict[str, Any]:
        target_run = self.get_run_row(run_id) if run_id else self.latest_run_row(root)
        target_run_id = str(target_run["id"]) if target_run is not None else ""
        with self.db.connect() as conn:
            sample_summary = training_sample_summary(conn, target_run_id) if target_run_id else {}
        snapshot = {
            "run": training_run_payload(target_run) if target_run is not None else None,
            "progress": training_progress_payload(target_run) if target_run is not None else {},
            "events": [training_event_payload(row) for row in self.event_rows(target_run_id, event_limit)] if target_run_id else [],
            "sample_summary": sample_summary,
            "recent_runs": [training_run_payload(row) for row in self.list_run_rows(recent_limit, root)],
            "lock": TrainingRunLock(root or (str(target_run["root"]) if target_run is not None else "")).snapshot(),
        }
        if target_run_id and int(log_lines or 0) > 0:
            snapshot["log"] = self.training_log_tail(target_run_id, lines=log_lines)
        return snapshot

    def training_log_tail(self, run_id: str, lines: int = 80, max_bytes: int = 262144) -> dict[str, Any]:
        row = self.get_run_row(run_id)
        if row is None:
            raise ValueError(f"training run not found: {run_id}")
        line_limit = max(1, min(500, int(lines or 80)))
        byte_limit = max(4096, min(2 * 1024 * 1024, int(max_bytes or 262144)))
        raw_path = str(row["log_path"] or "").strip()
        if not raw_path:
            return {"run_id": run_id, "path": "", "exists": False, "lines": [], "line_count": 0, "reason": "missing_log_path"}
        log_path = Path(raw_path).expanduser()
        if not log_path.is_absolute():
            log_path = LOG_DIR / log_path
        try:
            resolved = log_path.resolve()
            log_root = LOG_DIR.resolve()
        except OSError as exc:
            return {"run_id": run_id, "path": str(log_path), "exists": False, "lines": [], "line_count": 0, "reason": str(exc)}
        if not _path_is_relative_to(resolved, log_root):
            raise ValueError(f"training log path is outside logs directory: {resolved}")
        if not resolved.exists() or not resolved.is_file():
            return {"run_id": run_id, "path": str(resolved), "exists": False, "lines": [], "line_count": 0, "reason": "log_file_missing"}
        stat = resolved.stat()
        text, truncated = _read_tail_text(resolved, max_bytes=byte_limit)
        tail_lines = text.splitlines()[-line_limit:]
        return {
            "run_id": run_id,
            "path": str(resolved),
            "exists": True,
            "size": int(stat.st_size),
            "max_lines": line_limit,
            "line_count": len(tail_lines),
            "truncated": truncated,
            "lines": tail_lines,
        }

    def get_run_row(self, run_id: str) -> Any | None:
        with self.db.connect() as conn:
            return conn.execute("SELECT * FROM training_run WHERE id = ?", (run_id,)).fetchone()

    def row_to_record(self, row: Any | None) -> TrainingRunRecord:
        if row is None:
            raise ValueError("training run not found")
        return TrainingRunRecord(
            id=str(row["id"]),
            root=str(row["root"]),
            status=str(row["status"]),
            total_files=int(row["total_files"] or 0),
            completed_files=int(row["completed_files"] or 0),
            selected_faces=int(row["selected_faces"] or 0),
            rejected_faces=int(row["rejected_faces"] or 0),
            error_count=int(row["error_count"] or 0),
            log_path=row["log_path"],
            backup_path=row["backup_path"],
        )

    def update_run(self, run_id: str, **fields: Any) -> None:
        allowed = {
            "status",
            "started_at",
            "finished_at",
            "total_files",
            "completed_files",
            "current_label",
            "current_path",
            "selected_faces",
            "rejected_faces",
            "error_count",
            "config_json",
            "log_path",
            "backup_path",
            "message",
        }
        updates: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            updates.append(f"{key} = ?")
            params.append(value)
        if not updates:
            return
        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.append(run_id)
        with self.db.connect() as conn:
            conn.execute(f"UPDATE training_run SET {', '.join(updates)} WHERE id = ?", params)

    def increment_progress(
        self,
        run_id: str,
        completed_delta: int = 0,
        selected_delta: int = 0,
        rejected_delta: int = 0,
        error_delta: int = 0,
        current_label: str | None = None,
        current_path: str | None = None,
        message: str | None = None,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE training_run
                SET completed_files = completed_files + ?,
                    selected_faces = selected_faces + ?,
                    rejected_faces = rejected_faces + ?,
                    error_count = error_count + ?,
                    current_label = COALESCE(?, current_label),
                    current_path = COALESCE(?, current_path),
                    message = COALESCE(?, message),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    int(completed_delta),
                    int(selected_delta),
                    int(rejected_delta),
                    int(error_delta),
                    current_label,
                    current_path,
                    message,
                    run_id,
                ),
            )

    def finish_run(self, run_id: str, status: str, message: str = "") -> None:
        self.update_run(run_id, status=status, finished_at=utc_now(), message=message)
        self.record_event(run_id, status, message)

    def pause_run(self, run_id: str) -> None:
        self._require_transition(run_id, "pause", PAUSABLE_STATUSES)
        self.update_run(run_id, status="paused", message="pause requested")
        self.record_event(run_id, "paused", "pause requested")

    def resume_run(self, run_id: str) -> None:
        self._require_transition(run_id, "resume", RESUME_ALLOWED_STATUSES)
        self.update_run(run_id, status="running", message="resumed")
        self.record_event(run_id, "resumed", "resumed")

    def cancel_run(self, run_id: str) -> None:
        self._require_transition(run_id, "cancel", CANCELLABLE_STATUSES)
        self.update_run(run_id, status="cancelled", message="cancel requested")
        self.record_event(run_id, "cancelled", "cancel requested")

    def _require_transition(self, run_id: str, action: str, allowed: set[str]) -> None:
        row = self.get_run_row(run_id)
        if row is None:
            raise ValueError(f"training run not found: {run_id}")
        status = str(row["status"])
        if status not in allowed:
            raise TrainingRunTransitionError(run_id, action, status, allowed)

    def record_event(self, run_id: str, event: str, message: str = "") -> None:
        row = self.get_run_row(run_id)
        if row is None:
            return
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO training_event (
                    run_id, event, status, completed_files, selected_faces,
                    rejected_faces, error_count, message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    event,
                    row["status"],
                    int(row["completed_files"] or 0),
                    int(row["selected_faces"] or 0),
                    int(row["rejected_faces"] or 0),
                    int(row["error_count"] or 0),
                    message or row["message"],
                ),
            )

    def checkpoint(self, run_id: str) -> None:
        while True:
            row = self.get_run_row(run_id)
            if row is None:
                return
            status = str(row["status"])
            if status == "cancelled":
                raise TrainingCancelled("training cancelled")
            if status != "paused":
                return
            time.sleep(0.5)

    def processed_media_ids(self, run_id: str, label: str) -> set[int]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT media_id
                FROM training_sample
                WHERE run_id = ?
                  AND label = ?
                  AND media_id IS NOT NULL
                """,
                (run_id, label),
            ).fetchall()
        return {int(row["media_id"]) for row in rows}

    def label_is_completed(self, run_id: str, label: str, expected_media_count: int | None = None) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT media_id) AS media_count,
                    SUM(CASE WHEN decision = 'error' THEN 1 ELSE 0 END) AS error_count,
                    SUM(CASE WHEN decision = 'pending' THEN 1 ELSE 0 END) AS pending_count,
                    COUNT(*) AS sample_count
                FROM training_sample
                WHERE run_id = ?
                  AND label = ?
                """,
                (run_id, label),
            ).fetchone()
        pending_count = int(row["pending_count"] or 0)
        processed_count = int(row["media_count"] or 0) + int(row["error_count"] or 0)
        if expected_media_count is not None:
            return pending_count == 0 and processed_count >= int(expected_media_count)
        return pending_count == 0 and int(row["sample_count"] or 0) > 0

    def record_pending_faces(self, run_id: str, label: str, media_id: int, rows: list[dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            if not rows:
                conn.execute(
                    """
                    INSERT INTO training_sample (
                        run_id, label, media_id, face_id, embedding_path,
                        decision, reason, quality_score
                    )
                    VALUES (?, ?, ?, NULL, NULL, 'rejected', 'no_faces', NULL)
                    """,
                    (run_id, label, media_id),
                )
                return
            for row in rows:
                conn.execute(
                    """
                    INSERT INTO training_sample (
                        run_id, label, media_id, face_id, embedding_path,
                        decision, reason, quality_score
                    )
                    VALUES (?, ?, ?, ?, ?, 'pending', 'scanned', ?)
                    ON CONFLICT(run_id, face_id) DO UPDATE SET
                        media_id = excluded.media_id,
                        embedding_path = excluded.embedding_path,
                        decision = excluded.decision,
                        reason = excluded.reason,
                        quality_score = excluded.quality_score,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        run_id,
                        label,
                        int(media_id),
                        int(row["id"]),
                        row.get("embedding_path"),
                        row.get("quality_score"),
                    ),
                )

    def mark_selection(self, run_id: str, selected: list[int], rejected: list[int], reason: str) -> None:
        with self.db.connect() as conn:
            if selected:
                placeholders = ",".join("?" for _ in selected)
                conn.execute(
                    f"""
                    UPDATE training_sample
                    SET decision = 'selected',
                        reason = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE run_id = ?
                      AND face_id IN ({placeholders})
                    """,
                    (reason, run_id, *selected),
                )
            if rejected:
                placeholders = ",".join("?" for _ in rejected)
                conn.execute(
                    f"""
                    UPDATE training_sample
                    SET decision = 'rejected',
                        reason = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE run_id = ?
                      AND face_id IN ({placeholders})
                    """,
                    (reason, run_id, *rejected),
                )

    def record_file_error(self, run_id: str, label: str, path: Path, message: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO training_sample (
                    run_id, label, media_id, face_id, embedding_path,
                    decision, reason, quality_score
                )
                VALUES (?, ?, NULL, NULL, NULL, 'error', ?, NULL)
                """,
                (run_id, label, f"{path}: {message}"),
            )

    def face_rows_for_media(self, media_id: int) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    face.id,
                    face.media_id,
                    face.embedding_path,
                    face.cluster_id,
                    face.is_user_labeled,
                    face.quality_score,
                    face.frame_ts,
                    media.path
                FROM face
                JOIN media ON media.id = face.media_id
                WHERE face.media_id = ?
                  AND face.embedding_path IS NOT NULL
                ORDER BY face.quality_score DESC, face.id ASC
                """,
                (media_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def pending_face_rows_for_label(self, run_id: str, label: str) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    face.id,
                    face.media_id,
                    face.embedding_path,
                    face.cluster_id,
                    face.is_user_labeled,
                    face.quality_score,
                    face.frame_ts,
                    media.path
                FROM training_sample
                JOIN face ON face.id = training_sample.face_id
                JOIN media ON media.id = face.media_id
                WHERE training_sample.run_id = ?
                  AND training_sample.label = ?
                  AND training_sample.decision = 'pending'
                ORDER BY face.quality_score DESC, face.id ASC
                """,
                (run_id, label),
            ).fetchall()
        return [dict(row) for row in rows]

    def label_sample_summary(self, run_id: str, label: str) -> dict[str, int]:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT media_id) AS media_count,
                    SUM(CASE WHEN face_id IS NOT NULL THEN 1 ELSE 0 END) AS face_rows,
                    SUM(CASE WHEN decision = 'selected' AND face_id IS NOT NULL THEN 1 ELSE 0 END) AS selected_faces,
                    SUM(CASE WHEN decision = 'rejected' AND face_id IS NOT NULL THEN 1 ELSE 0 END) AS rejected_faces,
                    SUM(CASE WHEN decision = 'error' THEN 1 ELSE 0 END) AS errors,
                    SUM(CASE WHEN decision = 'rejected' AND face_id IS NULL THEN 1 ELSE 0 END) AS rejected_files
                FROM training_sample
                WHERE run_id = ?
                  AND label = ?
                """,
                (run_id, label),
            ).fetchone()
        return {
            "media_count": int(row["media_count"] or 0),
            "face_rows": int(row["face_rows"] or 0),
            "selected_faces": int(row["selected_faces"] or 0),
            "rejected_faces": int(row["rejected_faces"] or 0),
            "errors": int(row["errors"] or 0),
            "rejected_files": int(row["rejected_files"] or 0),
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dict(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        data = json.loads(value)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_smoke_candidate_row(row: Any, smoke_max_files: int = TRAINING_SMOKE_MAX_FILES) -> bool:
    config = _json_dict(row["config_json"])
    config_max_files = _int_or_none(config.get("max_files"))
    total_files = int(row["total_files"] or 0)
    completed_files = int(row["completed_files"] or 0)
    selected_faces = int(row["selected_faces"] or 0)
    error_count = int(row["error_count"] or 0)
    return (
        config_max_files is not None
        and 0 < config_max_files <= smoke_max_files
        and 0 < total_files <= smoke_max_files
        and completed_files == total_files
        and selected_faces > 0
        and error_count == 0
    )


def _training_sample_label_count(conn: Any, run_id: str) -> int:
    row = conn.execute(
        """
        SELECT COUNT(DISTINCT label) AS labels
        FROM training_sample
        WHERE run_id = ?
          AND COALESCE(label, '') <> ''
        """,
        (run_id,),
    ).fetchone()
    return int(row["labels"] if isinstance(row, dict) else row[0] or 0)


def _required_smoke_label_count(expected_label_count: int | None, smoke_max_files: int = TRAINING_SMOKE_MAX_FILES) -> int:
    if expected_label_count is None or expected_label_count <= 0:
        return TRAINING_SMOKE_MIN_LABELS
    return max(1, min(int(expected_label_count), int(smoke_max_files)))


def _requires_smoke_test(max_files: int | None, smoke_max_files: int = TRAINING_SMOKE_MAX_FILES) -> bool:
    if max_files is None:
        return True
    try:
        return int(max_files) > smoke_max_files
    except (TypeError, ValueError):
        return True


def training_preflight_message(result: dict[str, Any]) -> str:
    holdout_message = _training_holdout_message(result)
    if not result.get("requires_smoke"):
        base = "small sample training is allowed"
        return f"{base}; {holdout_message}" if holdout_message else base
    smoke = result.get("smoke_run")
    if smoke:
        label_count = int(smoke.get("label_count") or 0)
        required = int(result.get("smoke_required_label_count") or 0)
        label_part = f" covering {label_count}/{required} labels" if required > 1 else ""
        base = f"full training allowed after smoke run {smoke.get('id')}{label_part}"
        return f"{base}; {holdout_message}" if holdout_message else base
    required = int(result.get("smoke_required_label_count") or 0)
    latest = result.get("latest_smoke_candidate") if isinstance(result.get("latest_smoke_candidate"), dict) else None
    if latest and required > 1:
        base = (
            "full training requires a representative <= 30-file smoke test first; "
            f"latest smoke covered {int(latest.get('label_count') or 0)}/{required} labels"
        )
    elif required > 1:
        base = f"full training requires a completed <= 30-file smoke test covering at least {required} labels first"
    else:
        base = "full training requires a completed <= 30-file smoke test first"
    return f"{base}; {holdout_message}" if holdout_message else base


def _training_holdout_preflight(
    root: str,
    max_files: int | None,
    exclude_holdout_manifest: str | Path | None,
) -> dict[str, Any]:
    if exclude_holdout_manifest is None or not str(exclude_holdout_manifest).strip():
        return {
            "exclude_holdout_manifest": None,
            "holdout_exists": False,
            "holdout_applied": False,
            "excluded_holdout_files": 0,
        }
    manifest_path = Path(exclude_holdout_manifest).expanduser()
    try:
        normalized_manifest = manifest_path.resolve()
    except OSError:
        normalized_manifest = manifest_path
    base: dict[str, Any] = {
        "exclude_holdout_manifest": str(normalized_manifest),
        "holdout_exists": normalized_manifest.exists() and normalized_manifest.is_file(),
        "holdout_applied": False,
        "excluded_holdout_files": 0,
    }
    if not base["holdout_exists"]:
        return {
            **base,
            "holdout_error": "exclude_holdout_manifest must be an existing file",
            "holdout_reason": "holdout_missing",
        }
    try:
        source_dataset = scan_labeled_dataset(Path(root), max_files=None)
        filtered_dataset, excluded_count = filter_dataset_excluding_paths(
            source_dataset,
            holdout_paths_from_manifest(normalized_manifest),
        )
        limited_dataset = limit_labeled_dataset(filtered_dataset, max_files=max_files)
    except Exception as exc:
        return {
            **base,
            "holdout_error": str(exc),
            "holdout_reason": "holdout_preflight_failed",
        }
    return {
        **base,
        "holdout_applied": True,
        "pre_holdout_files": source_dataset.supported_files,
        "pre_holdout_label_count": source_dataset.label_count,
        "excluded_holdout_files": excluded_count,
        "post_holdout_files": filtered_dataset.supported_files,
        "post_holdout_label_count": filtered_dataset.label_count,
        "training_file_count": limited_dataset.supported_files,
        "training_label_count": limited_dataset.label_count,
        "training_sampling_method": "balanced_by_label" if max_files and max_files > 0 and filtered_dataset.supported_files > max_files else "all_files",
        "training_selected_labels": [group.label for group in limited_dataset.groups[:100]],
        "max_files_applied_after_holdout": bool(max_files and max_files > 0 and filtered_dataset.supported_files > max_files),
    }


def _training_holdout_message(result: dict[str, Any]) -> str:
    manifest = result.get("exclude_holdout_manifest")
    if not manifest:
        return ""
    if result.get("holdout_error"):
        return f"holdout preflight failed: {result.get('holdout_error')}"
    if not result.get("holdout_applied"):
        return ""
    excluded = int(result.get("excluded_holdout_files") or 0)
    remaining = int(result.get("training_file_count") or result.get("post_holdout_files") or 0)
    label_count = int(result.get("training_label_count") or 0)
    label_part = f" across {label_count} labels" if label_count else ""
    return f"holdout excluded {excluded} files; training set has {remaining} files{label_part}"


def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _read_tail_text(path: Path, max_bytes: int) -> tuple[str, bool]:
    size = path.stat().st_size
    if size <= 0:
        return "", False
    read_size = min(size, max_bytes)
    with path.open("rb") as fh:
        fh.seek(size - read_size)
        data = fh.read(read_size)
    return data.decode("utf-8-sig", errors="replace"), size > read_size


def _parse_training_time(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _training_progress_end_time(row: Any, status: str) -> datetime | None:
    terminal = {"completed", "failed", "cancelled"}
    if status in terminal:
        return _parse_training_time(row["finished_at"] or row["updated_at"] or row["created_at"])
    if status == "running":
        return datetime.now(timezone.utc)
    return _parse_training_time(row["updated_at"] or row["created_at"])


def training_progress_payload(row: Any | None) -> dict[str, Any]:
    if row is None:
        return {}
    status = str(row["status"] or "")
    total = int(row["total_files"] or 0)
    completed = int(row["completed_files"] or 0)
    remaining = max(0, total - completed)
    percent = round(completed / total * 100, 2) if total > 0 else 0.0
    started = _parse_training_time(row["started_at"] or row["created_at"])
    ended = _training_progress_end_time(row, status)
    elapsed = None
    if started is not None and ended is not None:
        elapsed = max(0.0, (ended - started).total_seconds())
    speed = None
    if elapsed and elapsed > 0 and completed > 0:
        speed = completed / elapsed
    eta = None
    if remaining == 0 and total > 0:
        eta = 0.0
    elif speed and speed > 0:
        eta = remaining / speed
    return {
        "status": status,
        "total_files": total,
        "completed_files": completed,
        "remaining_files": remaining,
        "percent": percent,
        "elapsed_seconds": round(elapsed, 3) if elapsed is not None else None,
        "files_per_second": round(speed, 3) if speed is not None else None,
        "eta_seconds": round(eta, 3) if eta is not None else None,
        "updated_at": row["updated_at"],
    }


def _training_run_brief(row: Any) -> dict[str, Any]:
    config = _json_dict(row["config_json"])
    return {
        "id": str(row["id"]),
        "status": row["status"],
        "total_files": int(row["total_files"] or 0),
        "completed_files": int(row["completed_files"] or 0),
        "selected_faces": int(row["selected_faces"] or 0),
        "rejected_faces": int(row["rejected_faces"] or 0),
        "error_count": int(row["error_count"] or 0),
        "max_files": _int_or_none(config.get("max_files")),
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


def training_run_payload(row: Any | None) -> dict[str, Any] | None:
    if row is None:
        return None
    keys = set(row.keys()) if hasattr(row, "keys") else set()
    return {
        "id": row["id"],
        "root": row["root"],
        "status": row["status"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "total_files": int(row["total_files"] or 0),
        "completed_files": int(row["completed_files"] or 0),
        "current_label": row["current_label"],
        "current_path": row["current_path"],
        "selected_faces": int(row["selected_faces"] or 0),
        "rejected_faces": int(row["rejected_faces"] or 0),
        "error_count": int(row["error_count"] or 0),
        "config": _json_dict(row["config_json"]),
        "log_path": row["log_path"],
        "backup_path": row["backup_path"],
        "message": row["message"] if "message" in keys else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def training_event_payload(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "run_id": row["run_id"],
        "event": row["event"],
        "status": row["status"],
        "completed_files": int(row["completed_files"] or 0),
        "selected_faces": int(row["selected_faces"] or 0),
        "rejected_faces": int(row["rejected_faces"] or 0),
        "error_count": int(row["error_count"] or 0),
        "message": row["message"],
        "created_at": row["created_at"],
    }


def training_sample_summary(conn: Any, run_id: str) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT
            decision,
            reason,
            COUNT(*) AS rows,
            SUM(CASE WHEN face_id IS NOT NULL THEN 1 ELSE 0 END) AS face_rows,
            SUM(CASE WHEN face_id IS NULL THEN 1 ELSE 0 END) AS file_rows
        FROM training_sample
        WHERE run_id = ?
        GROUP BY decision, reason
        ORDER BY decision, reason
        """,
        (run_id,),
    ).fetchall()
    face_decisions: dict[str, int] = defaultdict(int)
    file_decisions: dict[str, int] = defaultdict(int)
    reasons = []
    total_rows = 0
    total_face_rows = 0
    total_file_rows = 0
    for row in rows:
        decision = str(row["decision"] or "unknown")
        reason = str(row["reason"] or "")
        row_count = int(row["rows"] or 0)
        face_count = int(row["face_rows"] or 0)
        file_count = int(row["file_rows"] or 0)
        total_rows += row_count
        total_face_rows += face_count
        total_file_rows += file_count
        face_decisions[decision] += face_count
        file_decisions[decision] += file_count
        reasons.append(
            {
                "decision": decision,
                "reason": reason,
                "rows": row_count,
                "face_rows": face_count,
                "file_rows": file_count,
            }
        )
    return {
        "total_rows": total_rows,
        "face_rows": total_face_rows,
        "file_rows": total_file_rows,
        "face_decisions": dict(face_decisions),
        "file_decisions": dict(file_decisions),
        "reasons": reasons,
    }
