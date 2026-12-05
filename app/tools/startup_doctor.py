from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.runtime import bootstrap_project_runtime

bootstrap_project_runtime()

from app.core.paths import DATA_DIR, PROJECT_ROOT
from app.serve import (
    SERVER_INFO_PATH,
    alternate_urls_for,
    describe_listeners,
    listener_details_for_port,
    port_is_free,
    probe_existing_facealbum,
    validate_frontend,
)


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def build_startup_report(host: str, start_port: int, stop_port: int, limit: int = 12) -> dict[str, Any]:
    start_port = max(1, min(65535, int(start_port)))
    stop_port = max(start_port, min(65535, int(stop_port)))
    inspected_stop = min(stop_port, start_port + max(1, int(limit)) - 1)
    ports = []
    recommendation: dict[str, Any] | None = None
    for port in range(start_port, inspected_stop + 1):
        item: dict[str, Any] = {"port": port, "host": host}
        if port_is_free(host, port):
            item.update({"bind_test": "free", "state": "free", "action": "start_new"})
            if recommendation is None:
                recommendation = {
                    "port": port,
                    "url": f"http://{host}:{port}",
                    "action": "start_new",
                    "reason": "port passed bind test",
                }
            ports.append(item)
            continue
        listeners = listener_details_for_port(port)
        if listeners:
            item["listeners"] = listeners
        ready, message, payload = probe_existing_facealbum(host, port)
        item.update(
            {
                "bind_test": "busy",
                "state": "facealbum" if ready else "busy_other",
                "health_probe": message,
                "pid": payload.get("pid") if isinstance(payload, dict) else None,
            }
        )
        if ready:
            frontend_ready, frontend_message, _frontend_payload = validate_frontend(host, port)
            item.update({"frontend_ready": frontend_ready, "frontend_probe": frontend_message})
            if recommendation is None and frontend_ready:
                item["action"] = "reuse_existing"
                recommendation = {
                    "port": port,
                    "url": f"http://{host}:{port}",
                    "action": "reuse_existing",
                    "reason": "existing FaceAlbumManager is reachable",
                }
        else:
            item["action"] = "skip_busy"
        ports.append(item)
    server_info = _read_json(SERVER_INFO_PATH)
    server_info_current = _probe_server_info_current(server_info)
    return {
        "format": "FaceAlbumManager.startup_doctor",
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "server_info_path": str(SERVER_INFO_PATH),
        "server_info_label": "last_known_server_record",
        "server_info": server_info,
        "server_info_current": server_info_current,
        "host": host,
        "start_port": start_port,
        "stop_port": stop_port,
        "inspected_stop_port": inspected_stop,
        "ports": ports,
        "recommendation": recommendation,
        "alternate_urls": alternate_urls_for(host, int(recommendation["port"])) if recommendation else [],
        "ok": recommendation is not None,
    }


def print_human_report(report: dict[str, Any]) -> None:
    print("Startup preflight: testing configured local ports before launch.", flush=True)
    print(f"Project: {report.get('project_root')}", flush=True)
    print(f"Host: {report.get('host')}", flush=True)
    server_probe = report.get("server_info_current") if isinstance(report.get("server_info_current"), dict) else {}
    if server_probe:
        print(
            "Last recorded server: "
            f"{server_probe.get('url') or '(none)'} "
            f"current={server_probe.get('current_state')} "
            f"({server_probe.get('message')})",
            flush=True,
        )
    for item in report.get("ports", []):
        if not isinstance(item, dict):
            continue
        port = item.get("port")
        bind_test = item.get("bind_test")
        state = item.get("state")
        action = item.get("action")
        detail = item.get("frontend_probe") or item.get("health_probe") or item.get("reason") or ""
        print(f"  port {port}: bind={bind_test}, state={state}, action={action}, {detail}", flush=True)
        listeners = item.get("listeners")
        if isinstance(listeners, list) and listeners:
            print(f"    listener: {describe_listeners(listeners)}", flush=True)
    recommendation = report.get("recommendation") if isinstance(report.get("recommendation"), dict) else None
    if recommendation:
        print(
            f"Selected by preflight: {recommendation.get('url')} "
            f"({recommendation.get('action')}: {recommendation.get('reason')})",
            flush=True,
        )
        for alternate in report.get("alternate_urls", []):
            print(f"Alternate URL after launch: {alternate}", flush=True)
    else:
        print("No usable port was found in the inspected range.", flush=True)
    print("", flush=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _probe_server_info_current(server_info: dict[str, Any]) -> dict[str, Any]:
    if not server_info:
        return {"current_state": "missing", "message": "no previous server record"}
    host = str(server_info.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    port = _safe_int(server_info.get("port"))
    url = str(server_info.get("url") or (f"http://{host}:{port}" if port else "")).strip()
    probe = {
        "url": url,
        "host": host,
        "port": port,
        "last_status": server_info.get("status"),
        "last_updated_at": server_info.get("updated_at"),
    }
    if port is None:
        return {**probe, "current_state": "invalid", "message": "previous server record has no valid port"}
    if port_is_free(host, port):
        return {
            **probe,
            "bind_test": "free",
            "current_state": "stale_or_stopped",
            "message": "previous server port is currently free",
        }
    ready, message, payload = validate_frontend(host, port)
    return {
        **probe,
        "bind_test": "busy",
        "current_state": "current_ready" if ready else "stale_or_unreachable",
        "message": message,
        "pid": payload.get("pid") if isinstance(payload, dict) else None,
    }


def _safe_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only startup preflight for FaceAlbumManager.")
    parser.add_argument("--host", default=os.environ.get("FAM_HOST", "127.0.0.1"))
    parser.add_argument("--start-port", type=int, default=env_int("FAM_PORT", 8765))
    parser.add_argument("--stop-port", "--end-port", dest="stop_port", type=int, default=env_int("FAM_PORT_END", 8799))
    parser.add_argument("--limit", type=int, default=12, help="Maximum ports to inspect in the preflight output.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    args = build_parser().parse_args(argv)
    report = build_startup_report(
        host=(args.host or "127.0.0.1").strip() or "127.0.0.1",
        start_port=args.start_port,
        stop_port=args.stop_port,
        limit=max(1, min(100, int(args.limit))),
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    else:
        print_human_report(report)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
