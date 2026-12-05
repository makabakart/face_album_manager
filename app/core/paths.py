import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = PROJECT_ROOT / "app"
DATA_DIR = Path(os.environ.get("FAM_DATA_DIR") or (PROJECT_ROOT / "data"))
CACHE_DIR = Path(os.environ.get("FAM_CACHE_DIR") or (PROJECT_ROOT / "cache"))
THUMBNAIL_DIR = CACHE_DIR / "thumbnails"
FACE_THUMBNAIL_DIR = CACHE_DIR / "face_thumbnails"
VIDEO_FRAME_DIR = CACHE_DIR / "video_frames"
EMBEDDING_DIR = CACHE_DIR / "embeddings"
CONFIG_DIR = PROJECT_ROOT / "config"
LOG_DIR = Path(os.environ.get("FAM_LOG_DIR") or (PROJECT_ROOT / "logs"))
MODEL_DIR = Path(os.environ.get("FAM_MODEL_DIR") or (PROJECT_ROOT / "models"))
EXPORT_DIR = Path(os.environ.get("FAM_EXPORT_DIR") or (PROJECT_ROOT / "exports"))
FACE_MODEL_DIR = Path(os.environ.get("FAM_FACE_MODEL_DIR") or (DATA_DIR / "face_model"))
STATIC_DIR = APP_DIR / "ui" / "static"
DB_PATH = Path(os.environ.get("FAM_DB_PATH") or (DATA_DIR / "app.db"))
BACKUP_DIR = Path(os.environ.get("FAM_BACKUP_DIR") or (DATA_DIR / "backups"))
CONFIG_PATH = Path(os.environ.get("FAM_CONFIG_PATH") or (CONFIG_DIR / "config.json"))


def ensure_project_dirs() -> None:
    for path in (
        DATA_DIR,
        BACKUP_DIR,
        FACE_MODEL_DIR,
        CACHE_DIR,
        THUMBNAIL_DIR,
        FACE_THUMBNAIL_DIR,
        VIDEO_FRAME_DIR,
        EMBEDDING_DIR,
        CONFIG_DIR,
        LOG_DIR,
        MODEL_DIR,
        EXPORT_DIR,
        STATIC_DIR,
        STATIC_DIR / "vendor",
    ):
        path.mkdir(parents=True, exist_ok=True)
