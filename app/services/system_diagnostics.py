from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.paths import DATA_DIR, LOG_DIR, PROJECT_ROOT


SERVER_INFO_PATH = DATA_DIR / "server.json"
DEFAULT_DIAGNOSTIC_PORTS = (8765, 8766, 8788)


def build_system_diagnostics(log_limit: int = 3, log_tail_bytes: int = 2048) -> dict[str, Any]:
    server_info = _read_json(SERVER_INFO_PATH)
    selected_port = _safe_int(server_info.get("port"))
    diagnostic_ports = _diagnostic_ports(server_info, selected_port)
    listeners = _tcp_listeners_for_ports(diagnostic_ports)
    port_statuses = [_port_status(port, listeners.get(port, [])) for port in diagnostic_ports]
    current_listener = listeners.get(selected_port or -1, [])
    server_info_runtime = _server_info_runtime_status(server_info, selected_port, current_listener, port_statuses)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "python": sys.executable,
        "process": {
            "pid": os.getpid(),
            "ppid": os.getppid() if hasattr(os, "getppid") else None,
        },
        "server_info_path": str(SERVER_INFO_PATH),
        "server_info_exists": SERVER_INFO_PATH.exists(),
        "server_info": server_info,
        "server_info_runtime": server_info_runtime,
        "selected_port": selected_port,
        "selected_url": server_info.get("url") or (f"http://127.0.0.1:{selected_port}" if selected_port else ""),
        "current_listener": current_listener[0] if current_listener else None,
        "ports": port_statuses,
        "recent_logs": _recent_logs(limit=log_limit, tail_bytes=log_tail_bytes),
    }


def _diagnostic_ports(server_info: dict[str, Any], selected_port: int | None) -> list[int]:
    ports = set(DEFAULT_DIAGNOSTIC_PORTS)
    if selected_port:
        ports.add(selected_port)
    for item in server_info.get("port_checks") or []:
        if isinstance(item, dict):
            port = _safe_int(item.get("port"))
            if port:
                ports.add(port)
    return sorted(ports)


def _port_status(port: int, listeners: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "port": port,
        "connectable": _can_connect("127.0.0.1", port),
        "listeners": listeners,
        "state": "listening" if listeners else "free",
    }


def _server_info_runtime_status(
    server_info: dict[str, Any],
    selected_port: int | None,
    current_listeners: list[dict[str, Any]],
    port_statuses: list[dict[str, Any]],
) -> dict[str, Any]:
    if not server_info:
        return {"current": False, "current_state": "missing", "message": "no previous server record"}
    host = str(server_info.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    port = selected_port or _safe_int(server_info.get("port"))
    url = str(server_info.get("url") or (f"http://{host}:{port}" if port else "")).strip()
    expected_pid = _safe_int(server_info.get("pid"))
    base = {
        "url": url,
        "host": host,
        "port": port,
        "expected_pid": expected_pid,
        "last_status": server_info.get("status"),
        "last_updated_at": server_info.get("updated_at"),
    }
    if port is None:
        return {**base, "current": False, "current_state": "invalid", "message": "previous server record has no valid port"}
    port_row = next((item for item in port_statuses if _safe_int(item.get("port")) == port), {})
    connectable = bool(port_row.get("connectable"))
    listener_pids = [
        pid
        for pid in (_safe_int(item.get("pid")) for item in current_listeners)
        if pid is not None
    ]
    if not current_listeners:
        return {
            **base,
            "current": False,
            "current_state": "stale_or_stopped",
            "connectable": connectable,
            "listener_pids": [],
            "message": "previous server port is currently free",
        }
    if expected_pid and expected_pid in listener_pids and connectable and server_info.get("status") == "ready":
        return {
            **base,
            "current": True,
            "current_state": "current_ready",
            "connectable": connectable,
            "listener_pids": listener_pids,
            "message": "previous server record matches the current listener",
        }
    return {
        **base,
        "current": False,
        "current_state": "stale_or_reused_port",
        "connectable": connectable,
        "listener_pids": listener_pids,
        "message": "previous server port is now owned by a different or unverified listener",
    }


def _tcp_listeners_for_ports(ports: list[int]) -> dict[int, list[dict[str, Any]]]:
    if os.name != "nt":
        return {port: [] for port in ports}
    try:
        result = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {port: [] for port in ports}
    wanted = set(ports)
    listeners: dict[int, list[dict[str, Any]]] = {port: [] for port in ports}
    pids: set[int] = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        local_address, state, pid_text = parts[1], parts[3].upper(), parts[4]
        if state != "LISTENING":
            continue
        port = _parse_netstat_port(local_address)
        if port not in wanted:
            continue
        pid = _safe_int(pid_text)
        if pid:
            pids.add(pid)
        listeners.setdefault(port, []).append(
            {
                "local_address": local_address,
                "pid": pid,
                "state": state.lower(),
            }
        )
    process_names = _process_names_for_pids(pids)
    for rows in listeners.values():
        for row in rows:
            pid = _safe_int(row.get("pid"))
            row["process_name"] = process_names.get(pid or -1, "")
    return listeners


def _parse_netstat_port(local_address: str) -> int | None:
    value = local_address.strip()
    if value.startswith("[") and "]:" in value:
        return _safe_int(value.rsplit("]:", 1)[-1])
    if ":" not in value:
        return None
    return _safe_int(value.rsplit(":", 1)[-1])


def _can_connect(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def _recent_logs(limit: int, tail_bytes: int) -> list[dict[str, Any]]:
    if not LOG_DIR.exists():
        return []
    files = sorted(
        [path for path in LOG_DIR.glob("*.log") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    logs = []
    for path in files[: max(0, min(limit, 10))]:
        stat = path.stat()
        logs.append(
            {
                "name": path.name,
                "path": str(path),
                "size": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "tail": _tail_text(path, max_bytes=max(512, min(tail_bytes, 64 * 1024))),
            }
        )
    return logs


def _tail_text(path: Path, max_bytes: int) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            data = handle.read(max_bytes)
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace").strip()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _process_names_for_pids(pids: set[int]) -> dict[int, str]:
    names: dict[int, str] = {}
    for pid in sorted(pids):
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        text = result.stdout.strip()
        if not text.startswith('"'):
            continue
        name = text.split('","', 1)[0].strip('"')
        if name:
            names[pid] = name
    return names
