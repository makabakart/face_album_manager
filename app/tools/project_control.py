from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

from app.core.runtime import bootstrap_project_runtime

bootstrap_project_runtime()

from app.services.system_diagnostics import build_system_diagnostics


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def status_report() -> dict[str, Any]:
    diagnostics = build_system_diagnostics(log_limit=2, log_tail_bytes=1024)
    runtime = diagnostics.get("server_info_runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    health = runtime_health(runtime)
    return {
        "format": "FaceAlbumManager.project_control.status",
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": diagnostics.get("project_root"),
        "server_info_path": diagnostics.get("server_info_path"),
        "server_info_runtime": runtime,
        "health": health,
        "ports": diagnostics.get("ports") or [],
    }


def runtime_health(runtime: dict[str, Any]) -> dict[str, Any]:
    port = safe_int(runtime.get("port"))
    host = str(runtime.get("host") or "127.0.0.1")
    if not port:
        return {"ok": False, "message": "no recorded server port", "host": host, "port": port}
    if not runtime.get("connectable") and not runtime.get("listener_pids"):
        return {"ok": False, "message": "port is not listening", "host": host, "port": port}
    return probe_health(host, port)


def stop_project(timeout_seconds: float = 10.0, force: bool = True) -> dict[str, Any]:
    report = status_report()
    runtime = report.get("server_info_runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    host = str(runtime.get("host") or "127.0.0.1")
    port = safe_int(runtime.get("port"))
    health = report.get("health") if isinstance(report.get("health"), dict) else {}

    if not port:
        return {**report, "stop": {"status": "noop", "message": "no recorded server port"}}
    if not health.get("ok"):
        return {
            **report,
            "stop": {
                "status": "noop",
                "message": "no reachable FaceAlbumManager health endpoint was found",
            },
        }

    pid = safe_int(health.get("pid")) or safe_int(runtime.get("expected_pid"))
    if not pid:
        return {**report, "stop": {"status": "failed", "message": "health endpoint did not expose a valid pid"}}
    if pid == os.getpid():
        return {**report, "stop": {"status": "failed", "message": "refusing to stop the control process itself"}}

    before = probe_health(host, port)
    if not before.get("ok") or before.get("app") != "FaceAlbumManager":
        return {
            **report,
            "stop": {
                "status": "failed",
                "message": "port no longer belongs to a verified FaceAlbumManager service",
            },
        }

    kill_result = terminate_pid(pid, force=force)
    stopped = wait_until_stopped(host, port, pid, timeout_seconds=timeout_seconds)
    status = "stopped" if stopped else "stop_requested"
    return {
        **report,
        "stop": {
            "status": status,
            "pid": pid,
            "host": host,
            "port": port,
            "force": force,
            "timeout_seconds": timeout_seconds,
            "terminate_result": kill_result,
            "message": "FaceAlbumManager service is stopped" if stopped else "stop was requested but the port is still reachable",
        },
    }


def probe_health(host: str, port: int | None, timeout: float = 1.5) -> dict[str, Any]:
    if not port:
        return {"ok": False, "message": "no port"}
    connection = None
    try:
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        body = response.read(4096).decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException) as exc:
        return {"ok": False, "message": str(exc), "host": host, "port": port}
    finally:
        if connection is not None:
            connection.close()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return {
            "ok": False,
            "message": "health response was not JSON",
            "status_code": response.status,
            "host": host,
            "port": port,
        }
    ok = response.status == 200 and payload.get("app") == "FaceAlbumManager" and payload.get("status") == "ready"
    return {
        "ok": ok,
        "message": "ready" if ok else f"unexpected health response HTTP {response.status}",
        "status_code": response.status,
        "host": host,
        "port": port,
        **payload,
    }


def terminate_pid(pid: int, force: bool) -> dict[str, Any]:
    if os.name == "nt":
        command = ["taskkill", "/PID", str(pid), "/T"]
        if force:
            command.append("/F")
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "command": command, "message": str(exc)}
        return {
            "ok": result.returncode == 0,
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return {"ok": False, "command": ["kill", str(pid)], "message": str(exc)}
    return {"ok": True, "command": ["kill", str(pid)], "returncode": 0}


def wait_until_stopped(host: str, port: int, pid: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + max(0.5, timeout_seconds)
    while time.monotonic() < deadline:
        health = probe_health(host, port, timeout=0.5)
        if not health.get("ok"):
            return True
        if safe_int(health.get("pid")) != pid:
            return True
        time.sleep(0.25)
    return False


def print_human_status(report: dict[str, Any]) -> None:
    runtime = report.get("server_info_runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    health = report.get("health")
    health = health if isinstance(health, dict) else {}
    print("FaceAlbumManager status", flush=True)
    print(f"Project: {report.get('project_root')}", flush=True)
    print(f"Last URL: {runtime.get('url') or '(none)'}", flush=True)
    print(f"Runtime: {runtime.get('current_state') or 'unknown'} - {runtime.get('message') or ''}", flush=True)
    if health.get("ok"):
        print(f"Health: ready, pid={health.get('pid')}, host={health.get('host')}, port={health.get('port')}", flush=True)
    else:
        print(f"Health: not reachable ({health.get('message') or 'unknown'})", flush=True)
    stop = report.get("stop") if isinstance(report.get("stop"), dict) else None
    if stop:
        print(f"Stop: {stop.get('status')} - {stop.get('message')}", flush=True)
        if stop.get("pid"):
            print(f"Stopped PID: {stop.get('pid')}", flush=True)


def safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local status/stop controls for FaceAlbumManager.")
    subparsers = parser.add_subparsers(dest="command")
    status = subparsers.add_parser("status", help="Show current local runtime status.")
    status.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    stop = subparsers.add_parser("stop", help="Stop the verified local FaceAlbumManager service.")
    stop.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    stop.add_argument("--timeout", type=float, default=10.0, help="Seconds to wait for the port to become unreachable.")
    stop.add_argument("--no-force", action="store_true", help="Do not pass /F to taskkill on Windows.")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "stop":
        report = stop_project(timeout_seconds=args.timeout, force=not args.no_force)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        else:
            print_human_status(report)
        stop = report.get("stop") if isinstance(report.get("stop"), dict) else {}
        return 0 if stop.get("status") in {"stopped", "noop", "stop_requested"} else 1
    report = status_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    else:
        print_human_status(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
