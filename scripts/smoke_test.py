"""Headless API smoke test for CI and fresh checkouts.

The uvicorn subprocess uses a disposable home (including an empty Pictures
folder) and fresh runtime paths. HTTP probes use the standard library.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def isolated_environment(root: Path) -> dict[str, str]:
    """Build child settings before importing any app code, never from a real library."""
    home = root / "home"
    (home / "Pictures").mkdir(parents=True)
    env = os.environ.copy()
    env.pop("FAM_EXTRA_LIBRARY", None)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        FAM_DATA_DIR=str(root / "data"),
        FAM_CACHE_DIR=str(root / "cache"),
        FAM_CONFIG_PATH=str(root / "config" / "config.json"),
        FAM_DB_PATH=str(root / "data" / "app.db"),
        FAM_BACKUP_DIR=str(root / "data" / "backups"),
        FAM_FACE_MODEL_DIR=str(root / "data" / "face_model"),
        FAM_LOG_DIR=str(root / "logs"),
        FAM_MODEL_DIR=str(root / "models"),
        FAM_EXPORT_DIR=str(root / "exports"),
        FAM_DISABLE_AUTO_SCAN="1",
        FAM_DISABLE_WARM="1",
        FAM_PASSWORD=f"{secrets.randbelow(1_000_000):06d}",
        PYTHONPATH=os.pathsep.join(filter(None, (str(PROJECT_ROOT), env.get("PYTHONPATH")))),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    if os.name == "nt":
        env["HOMEDRIVE"], env["HOMEPATH"] = os.path.splitdrive(str(home))
    return env


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request(url: str, payload: dict | None = None, timeout: float = 5.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    # Local CI probes must not pass through a proxy from the caller's environment.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        return response.status, response.read(), response.headers.get("Content-Type", "")


def wait_until_ready(base_url: str, proc: subprocess.Popen, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            status, body, _ = request(base_url + "/api/health", timeout=2.0)
            if status == 200:
                return json.loads(body)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            last_error = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"server did not become ready: {last_error}")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def check_empty_status(body: bytes, root: Path) -> None:
    payload = json.loads(body)
    # The sandbox token also occurs in any absolute media/model path under it,
    # including a path accidentally embedded in the face engine's status text.
    if "default_scan_dir" in payload or root.name in body.decode("utf-8"):
        raise AssertionError("/api/status exposed a local path")
    if payload["auto_scan_on_startup"] is not False or payload["last_scan_at"] is not None:
        raise AssertionError("unexpected scan state on first startup")
    if any(payload[key] != 0 for key in ("libraries", "media", "images", "videos", "faces", "clusters")):
        raise AssertionError("new library is not empty in /api/status")


def check_empty_database(path: Path) -> None:
    # Status counts enabled libraries and nonempty clusters; verify *all* rows.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        for table in ("media_library", "media", "face", "cluster"):
            if conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]:
                raise AssertionError(f"unexpected rows in {table} after startup")


def run_smoke(root: Path) -> int:
    env = isolated_environment(root)
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env)
    try:
        health = wait_until_ready(base, proc)
        if not health.get("ok"):
            print(f"FAIL health payload: {health}")
            return 1

        checks = []
        for path in ("/api/health", "/api/status", "/api/tasks", "/", "/static/app.js", "/static/styles.css"):
            status, body, content_type = request(base + path)
            if status != 200 or not body:
                print(f"FAIL {path} -> {status}")
                return 1
            if path == "/api/status":
                check_empty_status(body, root)
            elif path == "/api/tasks" and any("scan" in task["kind"] for task in json.loads(body)["tasks"]):
                raise AssertionError("startup enqueued a scan without a registered library")
            checks.append((path, status, content_type))

        status, body, _ = request(base + "/api/auth/unlock", {"code": env["FAM_PASSWORD"]})
        if status != 200 or json.loads(body).get("ok") is not True:
            print(f"FAIL unlock -> {status}")
            return 1
        check_empty_database(Path(env["FAM_DB_PATH"]))

        for path, status, content_type in checks:
            print(f"OK   {path:24} {status} {content_type}")
        print(f"Smoke test passed on {base}.")
        return 0
    finally:
        stop(proc)


def main() -> int:
    # Stop the child (including on failed checks) before deleting its open files.
    with tempfile.TemporaryDirectory(prefix="fam-smoke-") as directory:
        return run_smoke(Path(directory).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
