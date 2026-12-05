from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.paths import BACKUP_DIR


def _safe_action(action: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in action)[:48] or "mutation"


def _backup_rows(backup_dir: Path) -> list[dict[str, Any]]:
    backup_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for path in backup_dir.glob("*.db"):
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append(
            {
                "name": path.name,
                "path": str(path),
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            }
        )
    rows.sort(key=lambda item: float(item["mtime"]), reverse=True)
    return rows


def list_backups(backup_dir: Path = BACKUP_DIR) -> dict[str, Any]:
    rows = _backup_rows(backup_dir)
    return {
        "backups": rows,
        "count": len(rows),
        "total_size": sum(int(row["size"]) for row in rows),
        "directory": str(backup_dir),
    }


def create_snapshot(db: Any, action: str, backup_dir: Path = BACKUP_DIR) -> dict[str, Any]:
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    target = backup_dir / f"before-{_safe_action(action)}-{timestamp}.db"
    db.backup_to(target)
    stat = target.stat()
    return {
        "name": target.name,
        "path": str(target),
        "size": stat.st_size,
        "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "pending": False,
        "mode": "full",
    }


def logical_backup(action: str) -> dict[str, Any]:
    """Metadata-only operations are protected by user_operation undo rows."""
    return {
        "name": None,
        "path": None,
        "size": 0,
        "pending": False,
        "mode": "logical",
        "action": action,
    }


class AsyncSnapshotWorker:
    """One background snapshot at a time; callers never block on a 120MB copy."""

    def __init__(self, backup_dir: Path = BACKUP_DIR) -> None:
        self.backup_dir = backup_dir
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {"running": False, "last": None}

    def schedule(self, db: Any, action: str) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return {
                    "name": None,
                    "path": None,
                    "size": 0,
                    "pending": True,
                    "mode": "async",
                    "message": "a snapshot is already running",
                }
            self._state = {"running": True, "action": action, "started_at": datetime.now().isoformat(timespec="seconds")}
            thread = threading.Thread(
                target=self._run,
                args=(db, action),
                name="fam-snapshot",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        return {
            "name": None,
            "path": None,
            "size": 0,
            "pending": True,
            "mode": "async",
            "action": action,
        }

    def _run(self, db: Any, action: str) -> None:
        try:
            result = create_snapshot(db, action, self.backup_dir)
            with self._lock:
                self._state = {"running": False, "last": result, "finished_at": datetime.now().isoformat(timespec="seconds")}
        except Exception as exc:
            with self._lock:
                self._state = {
                    "running": False,
                    "last": {"ok": False, "error": str(exc), "action": action},
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)


def _keep_set(rows: list[dict[str, Any]], keep_daily: int, keep_weekly: int) -> set[str]:
    if not rows:
        return set()
    keep: set[str] = {str(rows[0]["name"])}  # always keep the newest snapshot
    seen_days: list[str] = []
    seen_weeks: list[str] = []
    for row in rows:
        stamp = datetime.fromtimestamp(float(row["mtime"]))
        day = stamp.strftime("%Y-%m-%d")
        week = stamp.strftime("%G-W%V")
        if len(seen_days) < keep_daily and day not in seen_days:
            seen_days.append(day)
            keep.add(str(row["name"]))
        if len(seen_weeks) < keep_weekly and week not in seen_weeks:
            seen_weeks.append(week)
            keep.add(str(row["name"]))
    return keep


def prune_backups(
    backup_dir: Path = BACKUP_DIR,
    *,
    keep_daily: int = 7,
    keep_weekly: int = 4,
    dry_run: bool = True,
) -> dict[str, Any]:
    keep_daily = max(1, int(keep_daily))
    keep_weekly = max(1, int(keep_weekly))
    rows = _backup_rows(backup_dir)
    keep = _keep_set(rows, keep_daily, keep_weekly)
    removable = [row for row in rows if str(row["name"]) not in keep]
    removed: list[dict[str, Any]] = []
    reclaimed = 0
    root = backup_dir.resolve()
    for row in removable:
        path = Path(str(row["path"]))
        try:
            resolved = path.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            continue
        if dry_run:
            removed.append({"name": path.name, "size": int(row["size"])})
            reclaimed += int(row["size"])
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            removed.append({"name": path.name, "size": size})
            reclaimed += size
        except OSError as exc:
            removed.append({"name": path.name, "error": str(exc)})
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "keep_daily": keep_daily,
        "keep_weekly": keep_weekly,
        "kept": sorted(keep),
        "removed": removed,
        "removed_count": len(removed),
        "reclaimed_bytes": reclaimed,
        "remaining_count": len(rows) - (0 if dry_run else len([r for r in removed if "error" not in r])),
        "total_size": sum(int(row["size"]) for row in rows),
    }
