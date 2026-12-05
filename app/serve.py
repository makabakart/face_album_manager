from __future__ import annotations

import json
import http.client
import os
import re
import socket
import subprocess
import threading
import time
import webbrowser
from datetime import datetime, timezone

from app.core.runtime import bootstrap_project_runtime
from app.core.paths import DATA_DIR, LOG_DIR, ensure_project_dirs

bootstrap_project_runtime()

import uvicorn


SERVER_INFO_PATH = DATA_DIR / "server.json"
STARTUP_LOG_PATH = LOG_DIR / "startup.log"
PORT_CHECKS: list[dict[str, object]] = []
PROCESS_NAME_CACHE: dict[int, str] = {}


def alternate_urls_for(host: str, port: int) -> list[str]:
    if host == "127.0.0.1":
        return [f"http://localhost:{port}"]
    if host.lower() == "localhost":
        return [f"http://127.0.0.1:{port}"]
    return []


def log_startup(message: str) -> None:
    ensure_project_dirs()
    line = f"{datetime.now(timezone.utc).isoformat()} {message}\n"
    try:
        with STARTUP_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass


def console(message: str) -> None:
    print(message, flush=True)
    log_startup(message)


def process_name_for_pid(pid: int | None) -> str:
    if not pid:
        return ""
    if pid in PROCESS_NAME_CACHE:
        return PROCESS_NAME_CACHE[pid]
    name = ""
    if os.name == "nt":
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
            result = None
        if result is not None and result.stdout:
            match = re.search(r'^"([^"]+)"', result.stdout.strip())
            if match:
                name = match.group(1)
    PROCESS_NAME_CACHE[pid] = name
    return name


def listener_details_for_port(port: int) -> list[dict[str, object]]:
    if os.name != "nt":
        return []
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
        return []
    listeners: list[dict[str, object]] = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        local_address, state, pid_text = parts[1], parts[3].upper(), parts[4]
        if state != "LISTENING" or _netstat_port(local_address) != port:
            continue
        pid = _safe_int(pid_text)
        listeners.append(
            {
                "local_address": local_address,
                "pid": pid,
                "process_name": process_name_for_pid(pid),
                "state": state.lower(),
            }
        )
    return listeners


def describe_listeners(listeners: list[dict[str, object]]) -> str:
    parts = []
    for item in listeners:
        pid = item.get("pid") or "?"
        name = item.get("process_name") or "unknown"
        address = item.get("local_address") or ""
        parts.append(f"PID {pid} {name} {address}".strip())
    return "; ".join(parts)


def _netstat_port(local_address: str) -> int | None:
    value = local_address.strip()
    if value.startswith("[") and "]:" in value:
        return _safe_int(value.rsplit("]:", 1)[-1])
    if ":" not in value:
        return None
    return _safe_int(value.rsplit(":", 1)[-1])


def _safe_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError:
        print(f"Ignoring invalid {name}={value!r}; using {default}.", flush=True)
        return default
    return max(minimum, min(maximum, parsed))


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.settimeout(0.5)
        try:
            sock.bind((host, port))
            sock.listen(1)
            return True
        except OSError:
            return False


def probe_existing_facealbum(host: str, port: int, timeout: float = 1.5) -> tuple[bool, str, dict[str, object]]:
    connection = None
    try:
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        body = response.read().decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException) as exc:
        return False, str(exc), {}
    finally:
        if connection is not None:
            connection.close()
    if response.status != 200:
        return False, f"HTTP {response.status}", {}
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return False, "health response was not JSON", {}
    if payload.get("app") != "FaceAlbumManager":
        return False, "port is used by another service", payload
    if payload.get("status") != "ready":
        return False, f"FaceAlbumManager status is {payload.get('status')!r}", payload
    return True, "ready", payload


def request_local_path(host: str, port: int, path: str, timeout: float = 2.0, max_bytes: int = 4096) -> tuple[int, bytes, str]:
    connection = None
    try:
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read(max_bytes)
        return response.status, body, response.reason
    finally:
        if connection is not None:
            connection.close()


def validate_frontend(host: str, port: int) -> tuple[bool, str, dict[str, object]]:
    ready, message, payload = probe_existing_facealbum(host, port, timeout=2)
    if not ready:
        return False, message, payload
    try:
        index_status, index_body, index_reason = request_local_path(host, port, "/", timeout=3, max_bytes=64 * 1024)
    except (OSError, http.client.HTTPException) as exc:
        return False, f"frontend index request failed: {exc}", payload
    if index_status != 200:
        return False, f"frontend index returned HTTP {index_status} {index_reason}", payload
    index_text = index_body.decode("utf-8", errors="replace")
    if "FaceAlbumManager" not in index_text or 'id="app"' not in index_text:
        return False, "frontend index did not look like FaceAlbumManager", payload
    asset_paths = sorted(
        {
            item
            for item in re.findall(r"""(?:href|src)=["']([^"']+)["']""", index_text)
            if item.startswith("/static/")
        }
    )
    if not asset_paths:
        return False, "frontend index did not reference static assets", payload
    checked_assets = 0
    for asset_path in asset_paths:
        try:
            asset_status, asset_body, asset_reason = request_local_path(host, port, asset_path, timeout=3, max_bytes=512)
        except (OSError, http.client.HTTPException) as exc:
            return False, f"static asset {asset_path} request failed: {exc}", payload
        if asset_status != 200:
            return False, f"static asset {asset_path} returned HTTP {asset_status} {asset_reason}", payload
        if not asset_body:
            return False, f"static asset {asset_path} returned an empty response", payload
        checked_assets += 1
    return True, f"verified health, index, and {checked_assets} static assets", payload


def validated_access_urls(host: str, port: int, primary_message: str = "") -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    candidates = [(f"http://{host}:{port}", host)]
    for alternate in alternate_urls_for(host, port):
        alternate_host = "localhost" if "localhost" in alternate else "127.0.0.1"
        candidates.append((alternate, alternate_host))
    seen: set[str] = set()
    for url, candidate_host in candidates:
        if url in seen:
            continue
        seen.add(url)
        if candidate_host == host and primary_message:
            items.append({"url": url, "host": candidate_host, "ok": True, "message": primary_message})
            continue
        ready, message, _payload = validate_frontend(candidate_host, port)
        items.append({"url": url, "host": candidate_host, "ok": ready, "message": message})
    return items


def wait_for_existing_facealbum(host: str, port: int, timeout_seconds: float = 4.0) -> tuple[bool, str, dict[str, object]]:
    deadline = time.monotonic() + timeout_seconds
    last_message = ""
    last_payload: dict[str, object] = {}
    while time.monotonic() < deadline:
        ready, message, payload = probe_existing_facealbum(host, port)
        if ready:
            return True, message, payload
        last_message = message
        last_payload = payload
        time.sleep(0.5)
    return False, last_message, last_payload


def find_port(
    host: str = "127.0.0.1",
    start: int = 8765,
    stop: int = 8799,
    reuse_wait_seconds: int = 90,
) -> tuple[int, bool, dict[str, object]]:
    busy = []
    for port in range(start, stop + 1):
        check_item: dict[str, object] = {"port": port, "host": host}
        PORT_CHECKS.append(check_item)
        console(f"Checking port {port}...")
        if port_is_free(host, port):
            check_item.update({"bind_test": "free", "selected": True, "action": "start_new"})
            if busy:
                console(f"Skipped busy ports: {', '.join(str(item) for item in busy)}")
            console(f"Port {port} passed the local bind test; selected as free.")
            return port, False, {}
        check_item["bind_test"] = "busy"
        console(f"Port {port} is already in use; checking whether it is FaceAlbumManager.")
        listeners = listener_details_for_port(port)
        if listeners:
            check_item["listeners"] = listeners
            console(f"Port {port} listener: {describe_listeners(listeners)}")
        ready, message, payload = probe_existing_facealbum(host, port)
        check_item["health_probe"] = message
        if ready:
            check_item.update({"selected": True, "action": "reuse_existing", "pid": health_payload_pid(payload)})
            console(f"Reusing existing FaceAlbumManager on port {port}.")
            return port, True, payload
        if message.startswith("HTTP ") or message in {"health response was not JSON", "port is used by another service"}:
            check_item.update({"selected": False, "action": "skip_busy"})
            busy.append(f"{port} ({message})")
            continue
        wait_seconds = reuse_wait_seconds if port == start else min(10, reuse_wait_seconds)
        console(f"Port {port} is busy; waiting up to {wait_seconds}s for FaceAlbumManager health...")
        ready, message, payload = wait_for_existing_facealbum(host, port, timeout_seconds=wait_seconds)
        check_item["wait_probe"] = message
        if ready:
            check_item.update({"selected": True, "action": "reuse_existing_after_wait", "pid": health_payload_pid(payload)})
            console(f"Reusing existing FaceAlbumManager on port {port}.")
            return port, True, payload
        check_item.update({"selected": False, "action": "skip_after_wait"})
        busy.append(f"{port} ({message or 'busy'})")
    raise RuntimeError(f"No free port in {start}-{stop}")


def wait_for_http_ready(host: str, port: int, timeout_seconds: float = 180.0) -> tuple[bool, str, dict[str, object]]:
    deadline = time.monotonic() + timeout_seconds
    last_error = ""
    last_payload: dict[str, object] = {}
    while time.monotonic() < deadline:
        ready, message, payload = validate_frontend(host, port)
        if ready:
            return True, message, payload
        last_error = message
        last_payload = payload
        time.sleep(0.75)
    return False, last_error, last_payload


def health_payload_pid(payload: dict[str, object]) -> int | None:
    pid = payload.get("pid")
    return pid if isinstance(pid, int) else None


def previous_server_pid(url: str) -> int | None:
    try:
        payload = json.loads(SERVER_INFO_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if payload.get("url") != url:
        return None
    pid = payload.get("pid")
    return pid if isinstance(pid, int) else None


def write_status_text(path, text: str, *, encoding: str = "utf-8") -> tuple[bool, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    first_error = ""
    if path.exists():
        try:
            # Windows can reject CREATE_ALWAYS writes to hidden files. Updating
            # the existing handle preserves attributes and avoids launcher death.
            with path.open("r+", encoding=encoding) as handle:
                handle.seek(0)
                handle.write(text)
                handle.truncate()
            return True, ""
        except OSError as exc:
            first_error = str(exc)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        temporary_path.write_text(text, encoding=encoding)
        os.replace(temporary_path, path)
        return True, ""
    except OSError as exc:
        if first_error:
            return False, f"{first_error}; fallback replace failed: {exc}"
        return False, str(exc)


def write_server_info(
    url: str,
    host: str,
    port: int,
    status: str,
    message: str = "",
    *,
    pid: int | None = None,
    validated_urls: list[dict[str, object]] | None = None,
) -> None:
    ensure_project_dirs()
    payload = {
        "app": "FaceAlbumManager",
        "url": url,
        "health_url": url + "/api/health" if url else "",
        "alternate_urls": alternate_urls_for(host, port),
        "validated_urls": validated_urls or [],
        "host": host,
        "port": port,
        "status": status,
        "message": message,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "pid": pid if pid is not None else os.getpid(),
        "launcher_pid": os.getpid(),
        "port_checks": PORT_CHECKS[-20:],
    }
    ok, error = write_status_text(SERVER_INFO_PATH, json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if ok:
        log_startup(f"server_info status={status} url={url} pid={payload['pid']} message={message}")
    else:
        log_startup(
            f"server_info write_failed path={SERVER_INFO_PATH} status={status} "
            f"url={url} pid={payload['pid']} error={error}"
        )


def open_browser_url(url: str) -> None:
    if os.environ.get("FAM_NO_BROWSER", "").strip() in {"1", "true", "TRUE", "yes", "YES"}:
        console("Auto browser open is disabled by FAM_NO_BROWSER. Use the Manual URL above.")
        return
    opened = False
    if os.name == "nt" and hasattr(os, "startfile"):
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            opened = True
        except OSError as exc:
            console(f"Could not open browser automatically: {exc}")
    if not opened:
        opened = webbrowser.open(url)
    if not opened:
        console("Browser did not report a successful open. Use the Manual URL above.")


def print_ready_urls(
    url: str,
    host: str,
    port: int,
    message: str = "",
    validated_urls: list[dict[str, object]] | None = None,
    *,
    owns_server: bool = True,
) -> None:
    if message:
        console(f"Verified: {message}")
    console("")
    console("FaceAlbumManager is reachable.")
    console(f"Verified URL: {url}")
    console(f"Manual URL: {url}")
    for item in validated_urls or []:
        item_url = str(item.get("url") or "")
        if not item_url or item_url == url:
            continue
        state = "OK" if item.get("ok") else "FAILED"
        console(f"Alternate URL: {item_url} [{state}: {item.get('message') or ''}]")
    if owns_server:
        console("Keep the server window open while using the app. Closing it stops the local service.")
    else:
        console("This launcher reused an already running FaceAlbumManager service.")
        console("If the page later becomes unreachable, close stale FaceAlbumManager windows and run run.bat again.")


def open_browser_when_ready(url: str, host: str, port: int) -> None:
    console("Waiting for FaceAlbumManager to finish startup...")
    ready, message, payload = wait_for_http_ready(host, port)
    if not ready:
        error = f"Startup timed out. Last error: {message or 'unknown'}"
        write_server_info(url, host, port, "timeout", error)
        console(error)
        return
    validated_urls = validated_access_urls(host, port, primary_message=message)
    write_server_info(url, host, port, "ready", message, pid=health_payload_pid(payload), validated_urls=validated_urls)
    print_ready_urls(url, host, port, message, validated_urls=validated_urls, owns_server=True)
    open_browser_url(url)


def main() -> None:
    host = os.environ.get("FAM_HOST", "127.0.0.1").strip() or "127.0.0.1"
    start_port = env_int("FAM_PORT", 8765, 1, 65535)
    stop_port = env_int("FAM_PORT_END", max(8799, start_port), start_port, 65535)
    reuse_wait_seconds = env_int("FAM_REUSE_WAIT_SECONDS", 90, 0, 600)
    console("Launcher will test each port before selecting it, then verify the page before opening the browser.")
    try:
        port, reuse_existing, existing_payload = find_port(
            host=host,
            start=start_port,
            stop=stop_port,
            reuse_wait_seconds=reuse_wait_seconds,
        )
    except RuntimeError as exc:
        url = "http://" + host + ":" + str(start_port)
        write_server_info(url, host, start_port, "failed", str(exc))
        console(str(exc))
        raise
    url = "http://" + host + ":" + str(port)
    if reuse_existing:
        frontend_ready, frontend_message, frontend_payload = wait_for_http_ready(host, port, timeout_seconds=15)
        validated_urls = validated_access_urls(host, port, primary_message=frontend_message if frontend_ready else "")
        write_server_info(
            url,
            host,
            port,
            "ready" if frontend_ready else "frontend_failed",
            frontend_message if frontend_ready else f"Existing service is not fully reachable: {frontend_message}",
            pid=health_payload_pid(frontend_payload or existing_payload) or previous_server_pid(url),
            validated_urls=validated_urls,
        )
        if not frontend_ready:
            raise RuntimeError(f"Existing FaceAlbumManager health responded, but the page is not reachable: {frontend_message}")
        print_ready_urls(
            url,
            host,
            port,
            f"reused existing service; {frontend_message}",
            validated_urls=validated_urls,
            owns_server=False,
        )
        open_browser_url(url)
        return
    write_server_info(url, host, port, "starting")
    console(f"Starting FaceAlbumManager at {url}")
    threading.Thread(target=open_browser_when_ready, args=(url, host, port), daemon=True).start()
    try:
        uvicorn.run("app.main:app", host=host, port=port, reload=False)
    finally:
        write_server_info(url, host, port, "stopped")


if __name__ == "__main__":
    main()
