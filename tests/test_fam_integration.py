from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from app.models.database import Database
from app.models.migrations import run_migrations
from app.services.backup_service import prune_backups, list_backups
from app.services.centroid_cache import CentroidCache
from app.services.embedding_cache import EmbeddingCache, normalize_embedding
from app.services.person_index import PersonIndex


class MigrationTests(unittest.TestCase):
    def test_migrates_sources_libraries_and_indexes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "app.db"
            library = root / "photos"
            library.mkdir()
            photo = library / "a.jpg"
            photo.write_bytes(b"x")
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE media (id INTEGER PRIMARY KEY, path TEXT UNIQUE, type TEXT,
                    mtime_ns INTEGER DEFAULT 0, source TEXT, external_id TEXT,
                    size INTEGER DEFAULT 0, updated_at TEXT);
                CREATE TABLE media_library (id INTEGER PRIMARY KEY, name TEXT, path TEXT UNIQUE,
                    enabled INTEGER DEFAULT 1, last_scan_at TEXT, created_at TEXT, updated_at TEXT);
                CREATE TABLE cluster (id INTEGER PRIMARY KEY, name TEXT, kind TEXT DEFAULT 'auto',
                    review_status TEXT DEFAULT 'pending', confirmed_at TEXT, created_at TEXT, updated_at TEXT);
                CREATE TABLE face (id INTEGER PRIMARY KEY, media_id INTEGER, bbox TEXT,
                    embedding_path TEXT, cluster_id INTEGER, quality_score REAL DEFAULT 0,
                    detector TEXT, frame_ts REAL DEFAULT 0, is_user_labeled INTEGER DEFAULT 0,
                    created_at TEXT, updated_at TEXT);
                CREATE TABLE media_review (media_id INTEGER PRIMARY KEY, status TEXT, note TEXT, updated_at TEXT);
                CREATE TABLE user_operation (id INTEGER PRIMARY KEY, action TEXT, face_ids TEXT,
                    source_cluster TEXT, target_cluster TEXT, payload TEXT, undone_at TEXT, time TEXT);
                CREATE TABLE task_error (id INTEGER PRIMARY KEY, task_id TEXT, kind TEXT, root TEXT,
                    path TEXT, message TEXT, created_at TEXT);
                """
            )
            conn.execute("INSERT INTO media_library(name,path,enabled) VALUES('lib',?,1)", (str(library),))
            conn.execute(
                "INSERT INTO media(path,type,source) VALUES(?, 'image', NULL)", (str(photo),)
            )
            result = run_migrations(conn, db_path)
            self.assertTrue(result["applied"])
            row = conn.execute("SELECT source, library_id FROM media").fetchone()
            self.assertEqual(row[0], "local")
            self.assertIsNotNone(row[1])
            columns = {item[1] for item in conn.execute("PRAGMA table_info(cluster)")}
            self.assertIn("hidden", columns)
            indexes = {item[0] for item in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            self.assertIn("idx_face_cluster_quality", indexes)
            self.assertIn("idx_media_source_type_mtime", indexes)
            # idempotent
            again = run_migrations(conn, db_path)
            self.assertFalse(again["applied"])
            conn.close()


class PersonIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "app.db")
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO media_library(name,path,enabled) VALUES('lib',?,1)",
                (str(Path(self.tmp.name) / "lib"),),
            )
            lib_id = conn.execute("SELECT id FROM media_library").fetchone()["id"]
            conn.execute(
                "INSERT INTO media(path,type,source,library_id) VALUES(?, 'image', 'weibo', NULL)",
                (str(Path(self.tmp.name) / "w.jpg"),),
            )
            conn.execute(
                "INSERT INTO media(path,type,source,library_id) VALUES(?, 'image', 'local', ?)",
                (str(Path(self.tmp.name) / "l.jpg"), lib_id),
            )
            weibo_id = conn.execute("SELECT id FROM media WHERE source='weibo'").fetchone()["id"]
            local_id = conn.execute("SELECT id FROM media WHERE source='local'").fetchone()["id"]
            conn.execute("INSERT INTO cluster(name,kind) VALUES('Alice','user')")
            conn.execute("INSERT INTO cluster(name,kind) VALUES('Bob','auto')")
            alice = conn.execute("SELECT id FROM cluster WHERE name='Alice'").fetchone()["id"]
            bob = conn.execute("SELECT id FROM cluster WHERE name='Bob'").fetchone()["id"]
            conn.execute(
                "INSERT INTO face(media_id,bbox,cluster_id,quality_score) VALUES(?, '[]', ?, 0.9)",
                (weibo_id, alice),
            )
            conn.execute(
                "INSERT INTO face(media_id,bbox,cluster_id,quality_score) VALUES(?, '[]', ?, 0.8)",
                (local_id, alice),
            )
            conn.execute(
                "INSERT INTO face(media_id,bbox,cluster_id,quality_score) VALUES(?, '[]', ?, 0.7)",
                (local_id, bob),
            )
        self.index = PersonIndex(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_counts_and_source_filters(self):
        overview = self.index.overview("all")
        self.assertEqual(overview["media"]["weibo"], 1)
        self.assertEqual(overview["media"]["local"], 1)
        self.assertEqual(overview["faces"]["total"], 3)
        self.assertEqual(overview["clusters"]["cross_source"], 1)
        self.assertEqual(self.index.persons(source="weibo")["total"], 1)
        self.assertEqual(self.index.persons(source="local")["total"], 2)
        people = self.index.persons(source="weibo")["persons"]
        self.assertEqual(people[0]["name"], "Alice")
        self.assertEqual(people[0]["sources"]["weibo"]["faces"], 1)
        self.assertEqual(people[0]["sources"]["local"]["faces"], 1)
        self.assertTrue(people[0]["cross_source"])

    def test_hide_and_pagination(self):
        with self.db.connect() as conn:
            conn.execute("UPDATE cluster SET hidden=1 WHERE name='Bob'")
        self.db.bump_generation()
        self.assertEqual(self.index.persons(source="local")["total"], 1)
        self.assertEqual(self.index.persons(source="local", include_hidden=True)["total"], 2)
        self.assertEqual(self.index.persons(source="local", per_page=1)["persons"][0]["name"], "Alice")

    def test_cover_follows_source_filter(self):
        # The cluster's canonical cover is the Weibo face (quality 0.9).
        # A local-only view must not keep pointing at that Weibo face; the
        # old behaviour made local previews fail when the Weibo item was gone.
        with self.db.connect() as conn:
            weibo_face = conn.execute(
                """
                SELECT face.id FROM face JOIN media ON media.id = face.media_id
                WHERE media.source = 'weibo' ORDER BY face.quality_score DESC LIMIT 1
                """
            ).fetchone()["id"]
            local_face = conn.execute(
                """
                SELECT face.id FROM face JOIN media ON media.id = face.media_id
                WHERE media.source = 'local' ORDER BY face.quality_score DESC LIMIT 1
                """
            ).fetchone()["id"]
            conn.execute("UPDATE cluster SET cover_face_id=? WHERE name='Alice'", (weibo_face,))
        self.db.bump_generation()
        self.index.invalidate()

        def cover_id(person):
            return int(person["cover_url"].split("/")[3])

        all_person = self.index.persons(source="all")["persons"][0]
        local_person = self.index.persons(source="local")["persons"][0]
        weibo_person = self.index.persons(source="weibo")["persons"][0]
        self.assertEqual(cover_id(all_person), weibo_face)
        self.assertEqual(cover_id(local_person), local_face)
        self.assertEqual(cover_id(weibo_person), weibo_face)

        detail = self.index.person_detail(all_person["cluster_id"], source="local")
        self.assertEqual(cover_id(detail), local_face)


class CentroidCacheTests(unittest.TestCase):
    def test_build_and_query(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = Database(root / "app.db")
            emb_dir = root / "emb"
            emb_dir.mkdir()
            with db.connect() as conn:
                conn.execute("INSERT INTO cluster(name) VALUES('A')")
                conn.execute("INSERT INTO cluster(name) VALUES('B')")
                a = conn.execute("SELECT id FROM cluster WHERE name='A'").fetchone()["id"]
                b = conn.execute("SELECT id FROM cluster WHERE name='B'").fetchone()["id"]
                conn.execute("INSERT INTO media(path,type,source) VALUES(?, 'image', 'local')", (str(root / "a.jpg"),))
                conn.execute("INSERT INTO media(path,type,source) VALUES(?, 'image', 'local')", (str(root / "b.jpg"),))
                ma = conn.execute("SELECT id FROM media WHERE path=?", (str(root / "a.jpg"),)).fetchone()["id"]
                mb = conn.execute("SELECT id FROM media WHERE path=?", (str(root / "b.jpg"),)).fetchone()["id"]
                vector_a = normalize_embedding(np.ones(512, dtype=np.float32))
                vector_b = np.ones(512, dtype=np.float32)
                vector_b[::2] = -1.0
                vector_b = normalize_embedding(vector_b)
                path_a = emb_dir / "a.npy"
                path_b = emb_dir / "b.npy"
                np.save(path_a, vector_a)
                np.save(path_b, vector_b)
                conn.execute(
                    "INSERT INTO face(media_id,bbox,embedding_path,cluster_id,quality_score) VALUES(?, '[]', ?, ?, 0.9)",
                    (ma, str(path_a), a),
                )
                conn.execute(
                    "INSERT INTO face(media_id,bbox,embedding_path,cluster_id,quality_score) VALUES(?, '[]', ?, ?, 0.8)",
                    (mb, str(path_b), b),
                )
            cache = CentroidCache(db, EmbeddingCache(), cache_dir=root / "model")
            status = cache.build()
            self.assertTrue(status["ready"])
            self.assertTrue(cache.ensure_loaded())
            matches = cache.similar(a, source="local", limit=2, min_similarity=-1.0)
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["cluster_id"], b)


class BackupServiceTests(unittest.TestCase):
    def test_prune_keeps_latest_and_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            now = time.time()
            names = ["app-1.db", "app-2.db", "app-3.db"]
            for index, name in enumerate(names):
                path = root / name
                path.write_bytes(b"x" * 10)
                stamp = now - (len(names) - index) * 86400
                os.utime(path, (stamp, stamp))
            preview = prune_backups(root, keep_daily=1, keep_weekly=1, dry_run=True)
            self.assertTrue(preview["dry_run"])
            self.assertEqual(len(list_backups(root)["backups"]), 3)
            result = prune_backups(root, keep_daily=1, keep_weekly=1, dry_run=False)
            self.assertGreaterEqual(result["removed_count"], 1)
            remaining = list_backups(root)["backups"]
            self.assertTrue(remaining)
            self.assertEqual(remaining[0]["name"], "app-3.db")


if __name__ == "__main__":
    unittest.main()
