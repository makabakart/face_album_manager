# Data model

SQLite database at `data/app.db` (override with `FAM_DB_PATH`). Schema version
is tracked in `app_meta.schema_version`; upgrades live in
`app/models/migrations.py` and are idempotent.

## Tables

### `media`

One row per scanned file.

| Column | Notes |
| --- | --- |
| `id` | Primary key |
| `path` | Absolute path, unique |
| `sha256` | Content hash, used to skip unchanged files |
| `size`, `mtime_ns` | Cheap change detection |
| `type` | `image` or `video` |
| `width`, `height`, `duration` | Probed metadata |
| `thumbnail_path` | Relative path under `cache/thumbnails/` |
| `face_scan_signature` | Fingerprint of the scan configuration + file state |
| `scan_status` | `pending`, `done`, `error`, ... |
| `source` | `local` or `weibo` |
| `external_id` | Source-specific id for non-local media |
| `library_id` | Owning `media_library` row |
| `last_seen_at` | Last time the file existed on disk |

### `media_library`

Configured roots (`name`, `path`, `enabled`, `last_scan_at`). Paths are unique.

### `cluster`

A person / group of faces.

| Column | Notes |
| --- | --- |
| `name` | Unique label, `Person_###` until renamed |
| `cover_face_id` | Face used as the avatar |
| `kind` | `auto` or `user` |
| `review_status` | `pending` or `confirmed` |
| `confirmed_at` | When a human confirmed the person |
| `hidden` | Hide junk clusters from the workbench |

### `face`

One row per detected face.

| Column | Notes |
| --- | --- |
| `media_id` | Parent media (cascade delete) |
| `bbox` | JSON `[x1, y1, x2, y2]` in pixels |
| `embedding_path` | Relative `.npy` path under `cache/embeddings/` |
| `cluster_id` | Assigned person or `NULL` |
| `quality_score` | Detector confidence |
| `detector` | `insightface` or `opencv-haar` |
| `frame_ts` | Timestamp for video frames |
| `is_user_labeled` | 1 when a human confirmed/rejected this detection |

### `media_review`

Per-media review state for the review queue: `unreviewed`, `has_face`,
`no_face`, plus an optional note.

### `user_operation`

Audit log for membership changes (`merge`, `move`, `split`, `rename`, ...).
`face_ids`, `source_cluster`, `target_cluster` and `payload` capture enough state
to undo the action; `undone_at` marks reverted rows.

### `task_error`

Per-file scan failures (`task_id`, `kind`, `root`, `path`, `message`). Surfaced
in the UI through `/api/tasks/errors`.

### Training tables

| Table | Purpose |
| --- | --- |
| `training_run` | One labeled-folder run: root, status, counters, log path, config |
| `training_sample` | Selected face per file with `label`, `decision`, `reason` |
| `training_event` | Append-only progress events for the run timeline |

### `face_confusion_review`

Human decisions about confusing person pairs: `cluster_a_id`, `cluster_b_id`,
`model_version`, `decision` (`same_person`, `different_person`, `unsure`, ...),
`similarity`, `reason`, `note`.

### `app_meta` / `schema_migration`

Key/value runtime metadata (schema version, db generation, centroid generation)
and applied migration records.

## Indexes

Hot paths are covered by partial/compound indexes created in migrations:

- `face(cluster_id, quality_score DESC, id)`
- `face(cluster_id, embedding_path)`
- `face(media_id, quality_score DESC, id)`
- `face(quality_score DESC, id) WHERE cluster_id IS NULL`
- `media(source, type, mtime_ns DESC)`
- `media(source, library_id, mtime_ns DESC)`
- `media_review(status)`
- `user_operation(undone_at, id DESC)`
- `cluster(hidden, review_status, kind)`

## Files outside the database

| Path | Content |
| --- | --- |
| `cache/embeddings/<hash>.npy` | 512-D float32, L2-normalized ArcFace embedding |
| `cache/thumbnails/` | Media thumbnails |
| `cache/face_thumbnails/` | Face crops |
| `cache/video_frames/` | Sampled video frames |
| `data/face_model/versions/<id>/` | Index snapshots (prototypes + manifest) |
| `data/face_model/classifiers/<id>.joblib` | Lightweight classifier snapshots |
| `data/face_model/*_events.jsonl` | Append-only version/operation history |
| `data/backups/` | SQLite snapshots (`before-*.db`, timestamped) |

## Migrations

```python
# app/models/migrations.py
SCHEMA_VERSION = 1

def run_migrations(conn, db_path=None) -> dict:
    ...
```

Rules for contributors:

1. Bump `SCHEMA_VERSION`.
2. Add columns with `ALTER TABLE ... ADD COLUMN` guarded by a `PRAGMA
   table_info` check.
3. Backfill data in the same pass.
4. Create indexes with `IF NOT EXISTS`.
5. A physical backup is taken automatically before the first upgrade of an
   existing database (`data/backups/before-migration-*.db`).
