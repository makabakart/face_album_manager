from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _backup_before_migration(db_path: Path) -> Path | None:
    if not db_path or not db_path.exists() or db_path.stat().st_size == 0:
        return None
    # Keep the snapshot next to the database it belongs to.  The live app uses
    # data/app.db, so this is data/backups/; a test or alternate DB stays in its
    # own directory instead of writing into the project root.
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    target = backup_dir / f"before-migration-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.db"
    source = sqlite3.connect(str(db_path), timeout=30)
    try:
        dest = sqlite3.connect(str(target), timeout=30)
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    return target


def _ensure_meta(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migration (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            description TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_meta (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def _meta_get(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row[0])


def _meta_set(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        """
        INSERT INTO app_meta(key, value, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = CURRENT_TIMESTAMP
        """,
        (key, str(value)),
    )


def _normalize_library_path(path: str) -> str:
    text = os.path.normpath(os.path.expanduser(str(path)))
    return os.path.normcase(text).rstrip("\\/")


def _path_is_inside(path: str, root: str) -> bool:
    normalized_path = _normalize_library_path(path)
    normalized_root = _normalize_library_path(root)
    if not normalized_root:
        return False
    return normalized_path == normalized_root or normalized_path.startswith(normalized_root + os.sep)


def _backfill_library_ids(conn: sqlite3.Connection) -> None:
    libraries = [
        (int(row[0]), str(row[1]))
        for row in conn.execute("SELECT id, path FROM media_library").fetchall()
    ]
    if not libraries:
        return
    # Longest root wins, so nested libraries do not get the wrong owner.
    libraries.sort(key=lambda item: len(_normalize_library_path(item[1])), reverse=True)
    rows = conn.execute(
        """
        SELECT id, path FROM media
        WHERE source = 'local'
          AND (library_id IS NULL OR library_id = 0)
        """
    ).fetchall()
    by_library: dict[int, list[int]] = {}
    for media_id, path in rows:
        for library_id, root in libraries:
            if _path_is_inside(str(path), root):
                by_library.setdefault(library_id, []).append(int(media_id))
                break
    for library_id, media_ids in by_library.items():
        conn.executemany(
            "UPDATE media SET library_id = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            [(library_id, media_id) for media_id in media_ids],
        )


def _add_indexes(conn: sqlite3.Connection) -> None:
    statements = (
        "CREATE INDEX IF NOT EXISTS idx_face_cluster_quality ON face(cluster_id, quality_score DESC, id ASC)",
        "CREATE INDEX IF NOT EXISTS idx_face_cluster_embedding ON face(cluster_id, embedding_path)",
        "CREATE INDEX IF NOT EXISTS idx_face_media_quality ON face(media_id, quality_score DESC, id ASC)",
        "CREATE INDEX IF NOT EXISTS idx_face_unclassified_quality ON face(quality_score DESC, id DESC) WHERE cluster_id IS NULL",
        "CREATE INDEX IF NOT EXISTS idx_media_source_type_mtime ON media(source, type, mtime_ns DESC)",
        "CREATE INDEX IF NOT EXISTS idx_media_source_library_mtime ON media(source, library_id, mtime_ns DESC)",
        "CREATE INDEX IF NOT EXISTS idx_media_review_status ON media_review(status)",
        "CREATE INDEX IF NOT EXISTS idx_user_operation_undo ON user_operation(undone_at, id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_task_error_task_created ON task_error(task_id, id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_cluster_hidden_review_kind ON cluster(hidden, review_status, kind)",
    )
    for sql in statements:
        conn.execute(sql)


def run_migrations(conn: sqlite3.Connection, db_path: Path | None = None) -> dict[str, Any]:
    """Apply idempotent schema upgrades.

    The function is intentionally small and self-contained so it can run from
    both the real application and a synthetic test database.  A physical backup
    is taken before the first upgrade of an existing database.
    """
    _ensure_meta(conn)
    current = int(_meta_get(conn, "schema_version") or 0)
    if current >= SCHEMA_VERSION:
        return {"from": current, "to": current, "applied": False}

    conn.commit()
    backup = _backup_before_migration(db_path) if db_path is not None else None

    media_columns = _table_columns(conn, "media")
    if "library_id" not in media_columns:
        conn.execute("ALTER TABLE media ADD COLUMN library_id INTEGER")
    cluster_columns = _table_columns(conn, "cluster")
    if "hidden" not in cluster_columns:
        conn.execute("ALTER TABLE cluster ADD COLUMN hidden INTEGER NOT NULL DEFAULT 0")

    # Existing local rows were stored with source=NULL before the Weibo
    # integration.  Weibo rows already carry source='weibo' and are untouched.
    conn.execute(
        """
        UPDATE media
        SET source = 'local', updated_at = CURRENT_TIMESTAMP
        WHERE source IS NULL OR TRIM(source) = ''
        """
    )

    _backfill_library_ids(conn)
    _add_indexes(conn)

    _meta_set(conn, "schema_version", SCHEMA_VERSION)
    db_generation = int(_meta_get(conn, "db_generation") or 1)
    _meta_set(conn, "db_generation", db_generation)
    centroid_generation = int(_meta_get(conn, "centroid_generation") or 0) or db_generation
    _meta_set(conn, "centroid_generation", centroid_generation)
    conn.execute(
        "INSERT OR IGNORE INTO schema_migration(version, description) VALUES (?, ?)",
        (SCHEMA_VERSION, "source/library normalization, hidden clusters, hot-path indexes"),
    )
    conn.commit()
    try:
        conn.execute("PRAGMA optimize")
    except sqlite3.DatabaseError:
        pass
    return {
        "from": current,
        "to": SCHEMA_VERSION,
        "applied": True,
        "backup": None if backup is None else str(backup),
    }
