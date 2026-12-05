from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from app.core.paths import DB_PATH, ensure_project_dirs
from app.models.migrations import run_migrations


CONFUSION_REVIEW_DECISIONS = {"distinct", "same_person"}


class Database:
    def __init__(self, path: Path = DB_PATH) -> None:
        ensure_project_dirs()
        self.path = path
        self._lock = threading.RLock()
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA cache_size = -65536")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA mmap_size = 268435456")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._lock, self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS media (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL UNIQUE,
                    sha256 TEXT,
                    size INTEGER NOT NULL DEFAULT 0,
                    mtime_ns INTEGER NOT NULL DEFAULT 0,
                    type TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    duration REAL,
                    thumbnail_path TEXT,
                    face_scan_signature TEXT,
                    scan_status TEXT NOT NULL DEFAULT 'pending',
                    source TEXT,
                    external_id TEXT,
                    library_id INTEGER,
                    last_seen_at TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS media_review (
                    media_id INTEGER PRIMARY KEY REFERENCES media(id) ON DELETE CASCADE,
                    status TEXT NOT NULL DEFAULT 'unreviewed',
                    note TEXT,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS cluster (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    cover_face_id INTEGER,
                    kind TEXT NOT NULL DEFAULT 'auto',
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    confirmed_at TEXT,
                    hidden INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS face (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
                    bbox TEXT NOT NULL,
                    embedding_path TEXT,
                    cluster_id INTEGER REFERENCES cluster(id) ON DELETE SET NULL,
                    quality_score REAL NOT NULL DEFAULT 0,
                    detector TEXT,
                    frame_ts REAL NOT NULL DEFAULT 0,
                    is_user_labeled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS user_operation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    face_ids TEXT,
                    source_cluster TEXT,
                    target_cluster TEXT,
                    payload TEXT,
                    undone_at TEXT,
                    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS media_library (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_scan_at TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS task_error (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    kind TEXT,
                    root TEXT,
                    path TEXT,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS training_run (
                    id TEXT PRIMARY KEY,
                    root TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    started_at TEXT,
                    finished_at TEXT,
                    total_files INTEGER NOT NULL DEFAULT 0,
                    completed_files INTEGER NOT NULL DEFAULT 0,
                    current_label TEXT,
                    current_path TEXT,
                    selected_faces INTEGER NOT NULL DEFAULT 0,
                    rejected_faces INTEGER NOT NULL DEFAULT 0,
                    error_count INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT,
                    log_path TEXT,
                    backup_path TEXT,
                    message TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS training_sample (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES training_run(id) ON DELETE CASCADE,
                    label TEXT NOT NULL,
                    media_id INTEGER REFERENCES media(id) ON DELETE SET NULL,
                    face_id INTEGER REFERENCES face(id) ON DELETE SET NULL,
                    embedding_path TEXT,
                    decision TEXT NOT NULL DEFAULT 'pending',
                    reason TEXT,
                    quality_score REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(run_id, face_id)
                );

                CREATE TABLE IF NOT EXISTS training_event (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES training_run(id) ON DELETE CASCADE,
                    event TEXT NOT NULL,
                    status TEXT,
                    completed_files INTEGER,
                    selected_faces INTEGER,
                    rejected_faces INTEGER,
                    error_count INTEGER,
                    message TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS face_confusion_review (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cluster_a_id INTEGER NOT NULL REFERENCES cluster(id) ON DELETE CASCADE,
                    cluster_b_id INTEGER NOT NULL REFERENCES cluster(id) ON DELETE CASCADE,
                    model_version TEXT NOT NULL DEFAULT '',
                    decision TEXT NOT NULL,
                    similarity REAL,
                    reason TEXT,
                    note TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CHECK(cluster_a_id < cluster_b_id),
                    UNIQUE(cluster_a_id, cluster_b_id, model_version)
                );

                CREATE INDEX IF NOT EXISTS idx_media_path ON media(path);
                CREATE INDEX IF NOT EXISTS idx_media_hash ON media(sha256);
                CREATE INDEX IF NOT EXISTS idx_face_media ON face(media_id);
                CREATE INDEX IF NOT EXISTS idx_face_cluster ON face(cluster_id);
                CREATE INDEX IF NOT EXISTS idx_face_user_labeled ON face(is_user_labeled);
                CREATE INDEX IF NOT EXISTS idx_media_library_enabled ON media_library(enabled);
                CREATE INDEX IF NOT EXISTS idx_task_error_task ON task_error(task_id);
                CREATE INDEX IF NOT EXISTS idx_training_run_root_status ON training_run(root, status);
                CREATE INDEX IF NOT EXISTS idx_training_sample_run ON training_sample(run_id);
                CREATE INDEX IF NOT EXISTS idx_training_sample_run_label ON training_sample(run_id, label);
                CREATE INDEX IF NOT EXISTS idx_training_sample_decision ON training_sample(decision);
                CREATE INDEX IF NOT EXISTS idx_training_event_run ON training_event(run_id, id);
                CREATE INDEX IF NOT EXISTS idx_face_confusion_review_pair ON face_confusion_review(cluster_a_id, cluster_b_id);
                CREATE INDEX IF NOT EXISTS idx_face_confusion_review_model ON face_confusion_review(model_version);
                """
            )
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(user_operation)").fetchall()}
            if "undone_at" not in columns:
                conn.execute("ALTER TABLE user_operation ADD COLUMN undone_at TEXT")
            cluster_columns = {row["name"] for row in conn.execute("PRAGMA table_info(cluster)").fetchall()}
            if "review_status" not in cluster_columns:
                conn.execute("ALTER TABLE cluster ADD COLUMN review_status TEXT NOT NULL DEFAULT 'pending'")
            if "confirmed_at" not in cluster_columns:
                conn.execute("ALTER TABLE cluster ADD COLUMN confirmed_at TEXT")
            training_run_columns = {row["name"] for row in conn.execute("PRAGMA table_info(training_run)").fetchall()}
            if "message" not in training_run_columns:
                conn.execute("ALTER TABLE training_run ADD COLUMN message TEXT")
            training_sample_columns = {row["name"] for row in conn.execute("PRAGMA table_info(training_sample)").fetchall()}
            if "updated_at" not in training_sample_columns:
                conn.execute("ALTER TABLE training_sample ADD COLUMN updated_at TEXT")
            media_columns = {row["name"] for row in conn.execute("PRAGMA table_info(media)").fetchall()}
            if "source" not in media_columns:
                conn.execute("ALTER TABLE media ADD COLUMN source TEXT")
            if "external_id" not in media_columns:
                conn.execute("ALTER TABLE media ADD COLUMN external_id TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_media_external ON media(source, external_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_media_source ON media(source)")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            run_migrations(conn, self.path)
            # Existing databases migrated before centroid_generation was
            # introduced start at 0; align it with db_generation once.
            conn.execute(
                """
                UPDATE app_meta
                SET value = (SELECT value FROM app_meta WHERE key = 'db_generation'),
                    updated_at = CURRENT_TIMESTAMP
                WHERE key = 'centroid_generation'
                  AND (value IS NULL OR value = '0' OR value = '')
                """
            )

    @staticmethod
    def confusion_pair(cluster_left_id: int, cluster_right_id: int) -> tuple[int, int]:
        left = int(cluster_left_id)
        right = int(cluster_right_id)
        if left == right:
            raise ValueError("confusion pair requires two different clusters")
        return (left, right) if left < right else (right, left)

    def ensure_library(self, name: str, path: str, enabled: bool = True) -> int:
        normalized = str(Path(path).expanduser())
        clean_name = name.strip() or Path(normalized).name or normalized
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO media_library(name, path, enabled)
                VALUES (?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name = excluded.name,
                    enabled = excluded.enabled,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (clean_name, normalized, 1 if enabled else 0),
            )
            row = conn.execute("SELECT id FROM media_library WHERE path = ?", (normalized,)).fetchone()
            return int(row["id"])

    def list_libraries(self, enabled_only: bool = False) -> list[sqlite3.Row]:
        sql = "SELECT * FROM media_library"
        params: list[Any] = []
        if enabled_only:
            sql += " WHERE enabled = ?"
            params.append(1)
        sql += " ORDER BY enabled DESC, id ASC"
        with self._lock, self.connect() as conn:
            return list(conn.execute(sql, params))

    def get_library(self, library_id: int) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute("SELECT * FROM media_library WHERE id = ?", (library_id,)).fetchone()

    def update_library(self, library_id: int, name: str | None = None, path: str | None = None, enabled: bool | None = None) -> None:
        updates: list[str] = []
        params: list[Any] = []
        if name is not None:
            updates.append("name = ?")
            params.append(name.strip())
        if path is not None:
            updates.append("path = ?")
            params.append(str(Path(path).expanduser()))
        if enabled is not None:
            updates.append("enabled = ?")
            params.append(1 if enabled else 0)
        if not updates:
            return
        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.append(library_id)
        with self._lock, self.connect() as conn:
            conn.execute(f"UPDATE media_library SET {', '.join(updates)} WHERE id = ?", params)

    def mark_library_scanned(self, library_id: int) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE media_library
                SET last_scan_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (library_id,),
            )

    def log_task_error(
        self,
        task_id: str,
        kind: str | None,
        root: str | None,
        path: str | None,
        message: str,
    ) -> int:
        with self._lock, self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_error(task_id, kind, root, path, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, kind, root, path, message),
            )
            return int(cur.lastrowid)

    def list_task_errors(self, task_id: str | None = None, limit: int = 100) -> list[sqlite3.Row]:
        limit = max(1, min(500, int(limit)))
        with self._lock, self.connect() as conn:
            if task_id:
                return list(
                    conn.execute(
                        """
                        SELECT *
                        FROM task_error
                        WHERE task_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (task_id, limit),
                    )
                )
            return list(
                conn.execute(
                    """
                    SELECT *
                    FROM task_error
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def count_task_errors(self, task_id: str | None = None) -> int:
        with self._lock, self.connect() as conn:
            if task_id:
                row = conn.execute("SELECT COUNT(*) AS n FROM task_error WHERE task_id = ?", (task_id,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS n FROM task_error").fetchone()
            return int(row["n"] or 0)

    def get_media_by_path(self, path: str) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute("SELECT * FROM media WHERE path = ?", (path,)).fetchone()

    def get_media(self, media_id: int) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()

    def get_media_by_external_id(self, external_id: str, source: str | None = None) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            if source is None:
                return conn.execute(
                    "SELECT * FROM media WHERE external_id = ?", (external_id,)
                ).fetchone()
            return conn.execute(
                "SELECT * FROM media WHERE external_id = ? AND source = ?", (external_id, source)
            ).fetchone()

    def update_media_source(self, media_id: int, source: str | None, external_id: str | None) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE media
                SET source = CASE
                        WHEN source = 'weibo' AND ? = 'local' THEN source
                        ELSE COALESCE(?, source)
                    END,
                    external_id = COALESCE(?, external_id),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (source, source, external_id, media_id),
            )

    def update_media_library(self, media_id: int, library_id: int | None) -> None:
        if library_id is None:
            return
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE media
                SET library_id = COALESCE(library_id, ?), updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (int(library_id), media_id),
            )

    def list_face_ids_for_media(self, media_id: int) -> list[int]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM face WHERE media_id = ? ORDER BY id", (media_id,)
            ).fetchall()
        return [int(row["id"]) for row in rows]

    def list_faces_by_ids(self, face_ids: list[int]) -> list[sqlite3.Row]:
        if not face_ids:
            return []
        rows: list[sqlite3.Row] = []
        unique = list(dict.fromkeys(int(face_id) for face_id in face_ids))
        with self._lock, self.connect() as conn:
            for start in range(0, len(unique), 500):
                chunk = unique[start:start + 500]
                placeholders = ",".join(["?"] * len(chunk))
                rows.extend(
                    conn.execute(
                        f"""
                        SELECT face.*, media.path AS media_path
                        FROM face
                        JOIN media ON media.id = face.media_id
                        WHERE face.id IN ({placeholders})
                          AND face.embedding_path IS NOT NULL
                        ORDER BY face.id
                        """,
                        chunk,
                    )
                )
        return rows

    def set_media_review(self, media_id: int, status: str, note: str | None = None) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO media_review(media_id, status, note, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(media_id) DO UPDATE SET
                    status = excluded.status,
                    note = excluded.note,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (media_id, status, note),
            )

    def list_media_reviews(self, source: str | None = "weibo") -> list[sqlite3.Row]:
        with self._lock, self.connect() as conn:
            if source is None:
                return list(
                    conn.execute(
                        """
                        SELECT media_review.*, media.source, media.external_id, media.path
                        FROM media_review
                        JOIN media ON media.id = media_review.media_id
                        ORDER BY media_review.updated_at DESC
                        """
                    )
                )
            return list(
                conn.execute(
                    """
                    SELECT media_review.*, media.source, media.external_id, media.path
                    FROM media_review
                    JOIN media ON media.id = media_review.media_id
                    WHERE media.source = ?
                    ORDER BY media_review.updated_at DESC
                    """,
                    (source,),
                )
            )

    def list_cluster_embedding_paths(self) -> list[sqlite3.Row]:
        with self._lock, self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT face.cluster_id AS cluster_id, face.embedding_path AS embedding_path
                    FROM face
                    JOIN cluster ON cluster.id = face.cluster_id
                    WHERE face.cluster_id IS NOT NULL
                      AND face.embedding_path IS NOT NULL
                    """
                )
            )

    def list_embedding_paths_for_cluster(self, cluster_id: int) -> list[str]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                """
                SELECT embedding_path FROM face
                WHERE cluster_id = ? AND embedding_path IS NOT NULL
                """,
                (cluster_id,),
            ).fetchall()
        return [str(row["embedding_path"]) for row in rows]

    def upsert_media(self, record: dict[str, Any]) -> int:
        fields = (
            "path",
            "sha256",
            "size",
            "mtime_ns",
            "type",
            "width",
            "height",
            "duration",
            "thumbnail_path",
            "face_scan_signature",
            "scan_status",
            "source",
            "external_id",
            "library_id",
            "last_seen_at",
        )
        values = [record.get(field) for field in fields]
        with self._lock, self.connect() as conn:
            conn.execute(
                f"""
                INSERT INTO media ({",".join(fields)})
                VALUES ({",".join(["?"] * len(fields))})
                ON CONFLICT(path) DO UPDATE SET
                    sha256 = excluded.sha256,
                    size = excluded.size,
                    mtime_ns = excluded.mtime_ns,
                    type = excluded.type,
                    width = excluded.width,
                    height = excluded.height,
                    duration = excluded.duration,
                    thumbnail_path = excluded.thumbnail_path,
                    face_scan_signature = excluded.face_scan_signature,
                    scan_status = excluded.scan_status,
                    source = CASE
                        WHEN media.source = 'weibo' AND excluded.source = 'local' THEN media.source
                        ELSE COALESCE(excluded.source, media.source)
                    END,
                    external_id = COALESCE(excluded.external_id, media.external_id),
                    library_id = COALESCE(excluded.library_id, media.library_id),
                    last_seen_at = excluded.last_seen_at,
                    updated_at = CURRENT_TIMESTAMP
                """,
                values,
            )
            row = conn.execute("SELECT id FROM media WHERE path = ?", (record["path"],)).fetchone()
            return int(row["id"])

    def mark_media_seen(self, media_id: int) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE media SET last_seen_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (media_id,),
            )

    def delete_faces_for_media(self, media_id: int) -> None:
        with self._lock, self.connect() as conn:
            conn.execute("DELETE FROM face WHERE media_id = ?", (media_id,))

    def insert_face(self, record: dict[str, Any]) -> int:
        fields = (
            "media_id",
            "bbox",
            "embedding_path",
            "cluster_id",
            "quality_score",
            "detector",
            "frame_ts",
            "is_user_labeled",
        )
        values = [record.get(field) for field in fields]
        with self._lock, self.connect() as conn:
            cur = conn.execute(
                f"INSERT INTO face ({','.join(fields)}) VALUES ({','.join(['?'] * len(fields))})",
                values,
            )
            return int(cur.lastrowid)

    def update_face_assignment(self, face_id: int, cluster_id: int | None, *, is_user_labeled: int = 1) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE face SET cluster_id = ?, is_user_labeled = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (cluster_id, int(is_user_labeled), int(face_id)),
            )

    def list_faces_for_clustering(self) -> list[sqlite3.Row]:
        with self._lock, self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT face.*, media.path AS media_path
                    FROM face
                    JOIN media ON media.id = face.media_id
                    WHERE face.embedding_path IS NOT NULL
                      AND face.is_user_labeled = 0
                    ORDER BY face.id
                    """
                )
            )

    def ensure_cluster(self, name: str, kind: str = "auto") -> int:
        with self._lock, self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO cluster(name, kind) VALUES (?, ?)",
                (name, kind),
            )
            row = conn.execute("SELECT id FROM cluster WHERE name = ?", (name,)).fetchone()
            return int(row["id"])

    def create_auto_cluster(self) -> int:
        """Atomically create an auto cluster named Person_NNN.

        ``next_person_name`` + ``ensure_cluster`` could race: two clustering
        threads may pick the same name, and ``INSERT OR IGNORE`` would silently
        merge two different groups.  Start from the current maximum suffix and
        retry on the unique constraint instead.
        """
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(CAST(SUBSTR(name, 8) AS INTEGER)) AS n "
                "FROM cluster WHERE name GLOB 'Person_[0-9]*'").fetchone()
            index = int(row["n"] or 0) + 1
            while True:
                name = f"Person_{index:03d}"
                try:
                    cur = conn.execute(
                        "INSERT INTO cluster(name, kind) VALUES (?, 'auto')", (name,))
                    return int(cur.lastrowid)
                except sqlite3.IntegrityError:
                    index += 1

    def next_person_name(self) -> str:
        with self._lock, self.connect() as conn:
            rows = conn.execute("SELECT name FROM cluster WHERE name LIKE 'Person_%'").fetchall()
        used = {row["name"] for row in rows}
        index = 1
        while True:
            name = f"Person_{index:03d}"
            if name not in used:
                return name
            index += 1

    def normalize_auto_cluster_names(self) -> None:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                """
                SELECT cluster.id, cluster.name, COUNT(face.id) AS face_count
                FROM cluster
                LEFT JOIN face ON face.cluster_id = cluster.id
                WHERE cluster.kind = 'auto'
                GROUP BY cluster.id
                ORDER BY cluster.id
                """
            ).fetchall()
            # 把“所有”簇名都算进占用集合，避免与已命名人物/人工改名撞名
            names = {str(row["name"]) for row in conn.execute("SELECT name FROM cluster")}

            def free_name() -> str:
                index = 1
                while True:
                    candidate = f"Person_{index:03d}"
                    if candidate not in names:
                        names.add(candidate)
                        return candidate
                    index += 1

            for row in rows:
                name = str(row["name"])
                if int(row["face_count"] or 0) <= 0 or re.fullmatch(r"Person_\d+", name):
                    continue
                for _ in range(1000):
                    candidate = free_name()
                    try:
                        conn.execute(
                            "UPDATE cluster SET name = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                            (candidate, int(row["id"])),
                        )
                        break
                    except sqlite3.IntegrityError:
                        # 另一个连接刚占用了这个名字：换下一个
                        names.discard(candidate)
                        continue

    def set_face_cluster(self, face_ids: list[int], cluster_id: int | None, user_labeled: bool) -> None:
        if not face_ids:
            return
        placeholders = ",".join(["?"] * len(face_ids))
        with self._lock, self.connect() as conn:
            conn.execute(
                f"""
                UPDATE face
                SET cluster_id = ?,
                    is_user_labeled = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id IN ({placeholders})
                """,
                [cluster_id, 1 if user_labeled else 0, *face_ids],
            )

    def get_face_cluster_state(self, face_ids: list[int]) -> dict[str, dict[str, Any]]:
        if not face_ids:
            return {}
        placeholders = ",".join(["?"] * len(face_ids))
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, cluster_id, is_user_labeled
                FROM face
                WHERE id IN ({placeholders})
                """,
                face_ids,
            ).fetchall()
        return {
            str(row["id"]): {
                "cluster_id": row["cluster_id"],
                "is_user_labeled": int(row["is_user_labeled"] or 0),
            }
            for row in rows
        }

    def restore_face_cluster_state(self, state: dict[str, dict[str, Any]]) -> None:
        if not state:
            return
        with self._lock, self.connect() as conn:
            for face_id_text, item in state.items():
                conn.execute(
                    """
                    UPDATE face
                    SET cluster_id = ?,
                        is_user_labeled = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (item.get("cluster_id"), int(item.get("is_user_labeled", 0)), int(face_id_text)),
                )

    def face_ids_in_clusters(self, cluster_ids: list[int]) -> list[int]:
        if not cluster_ids:
            return []
        placeholders = ",".join(["?"] * len(cluster_ids))
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                f"SELECT id FROM face WHERE cluster_id IN ({placeholders}) ORDER BY id",
                cluster_ids,
            ).fetchall()
        return [int(row["id"]) for row in rows]

    def update_cluster_cover(self, cluster_id: int) -> None:
        with self._lock, self.connect() as conn:
            row = conn.execute(
                """
                SELECT id FROM face
                WHERE cluster_id = ?
                ORDER BY quality_score DESC, id ASC
                LIMIT 1
                """,
                (cluster_id,),
            ).fetchone()
            conn.execute(
                "UPDATE cluster SET cover_face_id = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (row["id"] if row else None, cluster_id),
            )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else str(row["value"])

    def set_meta(self, key: str, value: str | int | float | None) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_meta(key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, "" if value is None else str(value)),
            )

    def bump_generation(self) -> int:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT value FROM app_meta WHERE key = 'db_generation'").fetchone()
            value = int(row["value"]) if row and str(row["value"]).isdigit() else 0
            value += 1
            conn.execute(
                """
                INSERT INTO app_meta(key, value, updated_at)
                VALUES ('db_generation', ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (str(value),),
            )
            return value

    def bump_centroid_generation(self) -> int:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT value FROM app_meta WHERE key = 'centroid_generation'").fetchone()
            db_row = conn.execute("SELECT value FROM app_meta WHERE key = 'db_generation'").fetchone()
            value = int(row["value"]) if row and str(row["value"]).isdigit() else 0
            if value <= 0:
                value = int(db_row["value"]) if db_row and str(db_row["value"]).isdigit() else 0
            value += 1
            conn.execute(
                """
                INSERT INTO app_meta(key, value, updated_at)
                VALUES ('centroid_generation', ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (str(value),),
            )
            return value

    def get_cluster(self, cluster_id: int) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute("SELECT * FROM cluster WHERE id = ?", (cluster_id,)).fetchone()

    def set_cluster_hidden(self, cluster_id: int, hidden: bool) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE cluster SET hidden = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (1 if hidden else 0, cluster_id),
            )

    def get_cluster_by_name(self, name: str) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute("SELECT * FROM cluster WHERE name = ?", (name,)).fetchone()

    def rename_cluster(self, cluster_id: int, name: str, kind: str = "user") -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE cluster SET name = ?, kind = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (name, kind, cluster_id),
            )

    def set_cluster_review_status(self, cluster_id: int, status: str, confirmed_at: str | None = None) -> None:
        if status not in {"pending", "confirmed"}:
            raise ValueError("invalid review status")
        timestamp = confirmed_at if status == "confirmed" else None
        if status == "confirmed" and timestamp is None:
            timestamp = datetime.now().isoformat(timespec="seconds")
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE cluster
                SET review_status = ?,
                    confirmed_at = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (status, timestamp, cluster_id),
            )

    def upsert_face_confusion_review(
        self,
        cluster_left_id: int,
        cluster_right_id: int,
        *,
        model_version: str | None = None,
        decision: str = "distinct",
        similarity: float | None = None,
        reason: str | None = None,
        note: str | None = None,
    ) -> int:
        decision = (decision or "").strip().lower()
        if decision not in CONFUSION_REVIEW_DECISIONS:
            raise ValueError("invalid confusion review decision")
        cluster_a_id, cluster_b_id = self.confusion_pair(cluster_left_id, cluster_right_id)
        version = (model_version or "").strip()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO face_confusion_review(
                    cluster_a_id,
                    cluster_b_id,
                    model_version,
                    decision,
                    similarity,
                    reason,
                    note
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cluster_a_id, cluster_b_id, model_version) DO UPDATE SET
                    decision = excluded.decision,
                    similarity = excluded.similarity,
                    reason = excluded.reason,
                    note = excluded.note,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (cluster_a_id, cluster_b_id, version, decision, similarity, reason or "", note or ""),
            )
            row = conn.execute(
                """
                SELECT id
                FROM face_confusion_review
                WHERE cluster_a_id = ? AND cluster_b_id = ? AND model_version = ?
                """,
                (cluster_a_id, cluster_b_id, version),
            ).fetchone()
            return int(row["id"])

    def get_face_confusion_review(
        self,
        cluster_left_id: int,
        cluster_right_id: int,
        *,
        model_version: str | None = None,
    ) -> sqlite3.Row | None:
        cluster_a_id, cluster_b_id = self.confusion_pair(cluster_left_id, cluster_right_id)
        version = (model_version or "").strip()
        with self._lock, self.connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM face_confusion_review
                WHERE cluster_a_id = ?
                  AND cluster_b_id = ?
                  AND (model_version = ? OR model_version = '')
                ORDER BY
                    CASE WHEN model_version = ? THEN 0 ELSE 1 END,
                    updated_at DESC,
                    id DESC
                LIMIT 1
                """,
                (cluster_a_id, cluster_b_id, version, version),
            ).fetchone()

    def get_face_confusion_review_exact(
        self,
        cluster_left_id: int,
        cluster_right_id: int,
        *,
        model_version: str | None = None,
    ) -> sqlite3.Row | None:
        cluster_a_id, cluster_b_id = self.confusion_pair(cluster_left_id, cluster_right_id)
        version = (model_version or "").strip()
        with self._lock, self.connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM face_confusion_review
                WHERE cluster_a_id = ?
                  AND cluster_b_id = ?
                  AND model_version = ?
                LIMIT 1
                """,
                (cluster_a_id, cluster_b_id, version),
            ).fetchone()

    def face_confusion_reviews_for_pairs(
        self,
        pairs: list[tuple[int, int]] | set[tuple[int, int]],
        *,
        model_version: str | None = None,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        version = (model_version or "").strip()
        normalized = sorted({self.confusion_pair(left, right) for left, right in pairs})
        if not normalized:
            return {}
        reviews: dict[tuple[int, int], dict[str, Any]] = {}
        with self._lock, self.connect() as conn:
            for cluster_a_id, cluster_b_id in normalized:
                row = conn.execute(
                    """
                    SELECT *
                    FROM face_confusion_review
                    WHERE cluster_a_id = ?
                      AND cluster_b_id = ?
                      AND (model_version = ? OR model_version = '')
                    ORDER BY
                        CASE WHEN model_version = ? THEN 0 ELSE 1 END,
                        updated_at DESC,
                        id DESC
                    LIMIT 1
                    """,
                    (cluster_a_id, cluster_b_id, version, version),
                ).fetchone()
                if row is not None:
                    reviews[(cluster_a_id, cluster_b_id)] = dict(row)
        return reviews

    def delete_face_confusion_review(
        self,
        cluster_left_id: int,
        cluster_right_id: int,
        *,
        model_version: str | None = None,
    ) -> int:
        cluster_a_id, cluster_b_id = self.confusion_pair(cluster_left_id, cluster_right_id)
        version = (model_version or "").strip()
        with self._lock, self.connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM face_confusion_review
                WHERE cluster_a_id = ?
                  AND cluster_b_id = ?
                  AND model_version = ?
                """,
                (cluster_a_id, cluster_b_id, version),
            )
            return int(cur.rowcount or 0)

    def log_operation(
        self,
        action: str,
        face_ids: list[int] | None = None,
        source_cluster: str | None = None,
        target_cluster: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> int:
        with self._lock, self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO user_operation(action, face_ids, source_cluster, target_cluster, payload)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    action,
                    json.dumps(face_ids or [], ensure_ascii=False),
                    source_cluster,
                    target_cluster,
                    json.dumps(payload or {}, ensure_ascii=False),
                ),
            )
            operation_id = int(cur.lastrowid)
        self.bump_generation()
        return operation_id

    def list_recent_operations(self, limit: int = 10) -> list[sqlite3.Row]:
        with self._lock, self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT *
                    FROM user_operation
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def list_operations(self, limit: int = 100, offset: int = 0) -> list[sqlite3.Row]:
        with self._lock, self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT *
                    FROM user_operation
                    ORDER BY id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                )
            )

    def count_operations(self) -> int:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM user_operation").fetchone()
            return int(row["n"] or 0)

    def latest_undoable_operation(self) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM user_operation
                WHERE undone_at IS NULL
                  AND action IN ('move_faces', 'merge_clusters', 'rename_cluster', 'set_review_status', 'review_face_confusion')
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

    def mark_operation_undone(self, operation_id: int) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE user_operation SET undone_at = CURRENT_TIMESTAMP WHERE id = ?",
                (operation_id,),
            )

    def get_operation(self, operation_id: int) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute("SELECT * FROM user_operation WHERE id = ?", (operation_id,)).fetchone()

    def latest_undoable_operation_before(self, operation_id: int) -> sqlite3.Row | None:
        with self._lock, self.connect() as conn:
            return conn.execute(
                """
                SELECT *
                FROM user_operation
                WHERE undone_at IS NULL
                  AND id <= ?
                  AND action IN ('move_faces', 'merge_clusters', 'rename_cluster', 'set_review_status', 'review_face_confusion')
                ORDER BY id DESC
                LIMIT 1
                """,
                (operation_id,),
            ).fetchone()

    def backup_to(self, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            source = sqlite3.connect(self.path, timeout=30)
            try:
                target = sqlite3.connect(destination, timeout=30)
                try:
                    source.backup(target)
                finally:
                    target.close()
            finally:
                source.close()

    def export_operations(self, limit: int = 500) -> dict[str, Any]:
        rows = self.list_recent_operations(limit=limit)
        return {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "operations": [dict(row) for row in rows],
        }
