from __future__ import annotations

import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from threading import RLock
from typing import Any, Callable


class TaskCancelled(RuntimeError):
    pass


@dataclass(slots=True)
class TaskStatus:
    id: str
    kind: str
    state: str = "queued"
    root: str | None = None
    total: int = 0
    completed: int = 0
    skipped: int = 0
    errors: int = 0
    current: str = ""
    message: str = ""
    pause_requested: bool = False
    cancel_requested: bool = False
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        data = asdict(self)
        elapsed = max(0.001, (self.finished_at or time.time()) - self.started_at)
        data["elapsed"] = elapsed
        data["speed"] = self.completed / elapsed
        remaining = max(0, self.total - self.completed)
        data["eta"] = remaining / data["speed"] if data["speed"] > 0 else None
        data["percent"] = (self.completed / self.total * 100) if self.total else 0
        return data

    def checkpoint(self) -> None:
        if self.cancel_requested:
            self.state = "cancelled"
            self.message = "cancelled"
            raise TaskCancelled()
        while self.pause_requested:
            self.state = "paused"
            self.message = "paused"
            time.sleep(0.25)
            if self.cancel_requested:
                self.state = "cancelled"
                self.message = "cancelled"
                raise TaskCancelled()
        if self.state == "paused":
            self.state = "running"
            self.message = "resumed"


class TaskManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fam-task")
        self._tasks: dict[str, TaskStatus] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._lock = RLock()

    def submit(
        self,
        kind: str,
        root: str | None,
        fn: Callable[[TaskStatus], Any],
        metadata: dict[str, Any] | None = None,
    ) -> TaskStatus:
        task = TaskStatus(id=uuid.uuid4().hex, kind=kind, root=root, metadata=metadata or {})
        with self._lock:
            self._tasks[task.id] = task
        future = self._executor.submit(self._run, task, fn)
        with self._lock:
            self._futures[task.id] = future
        return task

    def _run(self, task: TaskStatus, fn: Callable[[TaskStatus], Any]) -> None:
        task.state = "running"
        task.started_at = time.time()
        try:
            fn(task)
            if task.state not in {"failed", "cancelled"}:
                task.state = "completed"
                task.message = task.message or "done"
        except TaskCancelled:
            task.state = "cancelled"
            task.message = "cancelled"
        except Exception as exc:
            task.state = "failed"
            task.errors += 1
            task.message = str(exc)
        finally:
            task.finished_at = time.time()

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return task.snapshot() if task else None

    def pause(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.state in {"queued", "running"}:
                task.pause_requested = True
                task.message = "pause requested"
            return task.snapshot()

    def resume(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            task.pause_requested = False
            if task.state == "paused":
                task.state = "running"
                task.message = "resumed"
            return task.snapshot()

    def cancel(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            task.cancel_requested = True
            task.pause_requested = False
            task.message = "cancel requested"
            future = self._futures.get(task_id)
            if future and future.cancel():
                task.state = "cancelled"
                task.finished_at = time.time()
            return task.snapshot()

    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._tasks:
                return None
            task = max(self._tasks.values(), key=lambda item: item.started_at)
            return task.snapshot()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [task.snapshot() for task in sorted(self._tasks.values(), key=lambda item: item.started_at, reverse=True)]
