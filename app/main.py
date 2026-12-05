from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.core.runtime import bootstrap_project_runtime

bootstrap_project_runtime()

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.libraries_api import router as libraries_router
from app.api.media_review import router as media_router
from app.api.people import router as people_router
from app.api.routes import router
from app.api.system_api import router as system_router
from app.api.weibo import router as weibo_router
from app.core.config import load_config
from app.core.paths import BACKUP_DIR, FACE_MODEL_DIR, STATIC_DIR, ensure_project_dirs
from app.models.database import Database
from app.plugins.base import PluginInfo, PluginRegistry
from app.services.centroid_cache import CentroidCache
from app.services.clustering import ClusterService
from app.services.embedding_cache import EmbeddingCache
from app.services.face_engine import build_face_engine
from app.services.model_cache import ModelCache
from app.services.person_index import PersonIndex
from app.services.scanner import ScanService
from app.services.thumbnail import ThumbnailService
from app.services.weibo_ingest import WeiboIngestService
from app.tasks.task_manager import TaskManager


def create_app() -> FastAPI:
    ensure_project_dirs()
    bootstrap_project_runtime()
    config = load_config()
    db = Database()
    embeddings = EmbeddingCache()
    thumbnails = ThumbnailService(size=config.thumbnail_size)
    face_engine = build_face_engine(config)
    cluster_service = ClusterService(db, config, embeddings)
    scanner = ScanService(db, config, thumbnails, embeddings, face_engine, cluster_service)
    tasks = TaskManager(max_workers=config.max_workers)
    weibo_ingest = WeiboIngestService(db, config, scanner, cluster_service)
    person_index = PersonIndex(db)
    centroid_cache = CentroidCache(
        db,
        embeddings,
        sample_limit=config.centroid_sample_limit,
    )
    model_cache = ModelCache(FACE_MODEL_DIR)
    plugins = PluginRegistry()
    plugins.register(_PlaceholderPlugin("photo-dedupe", "future-photo-duplicate-detection"))
    plugins.register(_PlaceholderPlugin("video-dedupe", "future-video-duplicate-detection"))
    plugins.register(_PlaceholderPlugin("ocr", "future-local-ocr"))
    plugins.register(_PlaceholderPlugin("object-detection", "future-local-object-detection"))

    app = FastAPI(title="FaceAlbumManager", version="1.0.0")
    app.state.config = config
    app.state.db = db
    app.state.embeddings = embeddings
    app.state.thumbnails = thumbnails
    app.state.face_engine = face_engine
    app.state.cluster_service = cluster_service
    app.state.scanner = scanner
    app.state.tasks = tasks
    app.state.weibo_ingest = weibo_ingest
    app.state.person_index = person_index
    app.state.centroid_cache = centroid_cache
    app.state.model_cache = model_cache
    app.state.plugins = plugins

    app.include_router(router)
    app.include_router(weibo_router)
    app.include_router(people_router)
    app.include_router(media_router)
    app.include_router(libraries_router)
    app.include_router(system_router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "ok": True,
            "app": "FaceAlbumManager",
            "status": "ready",
            "pid": os.getpid(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.on_event("startup")
    def auto_scan_libraries() -> None:
        if not config.auto_scan_on_startup:
            return
        libraries = [
            row for row in db.list_libraries(enabled_only=True)
            if row["path"] and row["path"].strip() and Path(row["path"]).is_dir()
        ]
        if not libraries:
            return
        paths = [row["path"] for row in libraries]
        library_ids = [int(row["id"]) for row in libraries]
        backup = backup_before_auto_scan(db)

        def run(status: object) -> None:
            if hasattr(status, "message"):
                status.message = f"backup created: {backup.name}"
            scanner.scan_directories(paths, status, only_new=False, recluster="auto")
            for library_id in library_ids:
                db.mark_library_scanned(library_id)

        if tasks.latest() is None:
            tasks.submit("auto-scan", "media libraries", run)

    @app.on_event("startup")
    def warm_face_stack() -> None:
        if not config.warm_on_start:
            return
        if os.environ.get("FAM_DISABLE_WARM", "").strip().lower() in {"1", "true", "yes", "on"}:
            return

        def run() -> None:
            try:
                initialize = getattr(face_engine, "initialize", None)
                if callable(initialize):
                    initialize()
            except Exception:
                pass
            try:
                centroid_cache.warm()
            except Exception:
                pass
            try:
                model_cache.get_index()
            except Exception:
                pass
            try:
                model_cache.get_classifier()
            except Exception:
                pass

        threading.Thread(target=run, name="fam-warm", daemon=True).start()

    @app.get("/{path:path}")
    def spa(path: str) -> FileResponse:
        candidate = (STATIC_DIR / path).resolve()
        try:
            candidate.relative_to(STATIC_DIR.resolve())
        except ValueError:
            candidate = STATIC_DIR / "index.html"
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(STATIC_DIR / "index.html")

    return app


def backup_before_auto_scan(db: Database) -> Path:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    target = BACKUP_DIR / f"before-auto-scan-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.db"
    db.backup_to(target)
    return target


class _PlaceholderPlugin:
    def __init__(self, name: str, capability: str) -> None:
        self.info = PluginInfo(name=name, version="reserved", capability=capability)

    def is_enabled(self) -> bool:
        return True


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8765, reload=False)
