# Architecture

## Overview

FaceAlbumManager is a single-process, local-first web application. A FastAPI
backend owns the SQLite database, the filesystem scanner and the face engine; a
Vue 3 single-page app is served from the same process. There is no external
service, no message broker and no network dependency at runtime.

```text
┌────────────────────────────────────────────────────────────────────┐
│ Browser (Vue 3 + Element Plus, app/ui/static)                      │
│   calculator unlock  ·  workbench  ·  people  ·  review  ·  model  │
└───────────────▲────────────────────────────────────────────────────┘
                │ HTTP /api/* (localhost only)
┌───────────────┴────────────────────────────────────────────────────┐
│ FastAPI app (app/main.py)                                          │
│                                                                    │
│  api/          routes · people · media_review · libraries · system │
│  services/     scanner · face_engine · clustering · person_index   │
│                thumbnail · evaluation · training · backups         │
│  tasks/        TaskManager (thread pool, pause/resume/cancel)      │
│  models/       Database (SQLite) + migrations                      │
│  core/         config · paths · runtime (DLL/PYTHONPATH bootstrap) │
└───────┬──────────────────────┬──────────────────────┬──────────────┘
        │                      │                      │
   SQLite app.db          cache/ (thumbnails,      models/buffalo_l
   data/backups/          embeddings, frames)      ONNX via InsightFace
```

## Request lifecycle

1. `app.serve` probes a free port, starts uvicorn and writes `data/server.json`.
2. `create_app()` builds the database, caches and services once per process and
   stores them on `app.state`.
3. Endpoints read `request.app.state.*`; long jobs are submitted to
   `TaskManager` and polled through `/api/tasks`.
4. The SPA calls `/api/*` and renders the workbench. Media bytes are streamed
   through `/api/media/{id}/file`, never exposed by static file serving.

## Scanning pipeline

A new database has no media libraries. Startup does not discover photo folders.
A startup scan is scheduled only when the user has opted in and there is a
registered, enabled library; otherwise scanning waits for a manual request.

```text
library root
   │  walk (skip hidden/system folders)
   ▼
media row (path, sha256, size, mtime, type, library_id)
   │  already scanned? compare face_scan_signature
   ▼
thumbnail + optional video frame sampling (frame_interval_sec)
   ▼
face detection (InsightFace SCRFD, 640x640, or OpenCV Haar fallback)
   ▼
quality score + 512-D normalized embedding → cache/embeddings/*.npy
   ▼
clustering: DBSCAN over new embeddings, then centroid matching
   ▼
cluster (person) rows with review_status = pending / confirmed
```

Key invariants:

- Re-scanning is incremental: unchanged files keep their faces.
- Face rows are rebuilt only when the scan signature changes; manual labels
  (`is_user_labeled`) are preserved.
- Embeddings live on disk as `.npy` files and are referenced by path, keeping
  the database small and portable.

## Clustering

- **Batch**: DBSCAN on cosine distance (`dbscan_eps`, `min_samples`).
- **Incremental**: new faces are matched against per-cluster centroids
  (`named_match_similarity`, `centroid_sample_limit`), then leftovers fall into
  DBSCAN. The centroid index is built once per process and updated in place.
- **Naming**: clusters get `Person_###` names until a human renames or merges
  them. Confirmed clusters feed the private model index.

## Human-in-the-loop review

Two review surfaces share the same database:

- **Person review** (`/api/persons/*`): confirm/reject single detections, move
  faces between people, merge or split clusters, hide junk clusters.
- **Confusion review** (`/api/face-model/confusions/*`): pairs of people the
  model confuses, exported as HTML/JSON packs, annotated in an editable decision
  file, then applied back with a dry-run first.

Every mutation that changes membership writes a `user_operation` row, which
makes most actions undoable.

## Private face model

The "private model" is a local index of confirmed faces plus an optional
lightweight classifier trained on cached embeddings:

```text
confirmed faces ──► face index version (data/face_model/versions/<id>)
                                │
                                ├─► evaluate / calibrate / holdout reports
                                └─► classifier (joblib) bound to index version
```

`readiness` aggregates the evidence (index version, holdout isolation,
calibration risk, classifier staleness) into a gate with an ordered repair
queue. Restores of an index or classifier are previewed first, and a classifier
is never silently restored together with an index.

## Storage layout

| Path | Contents | In git |
| --- | --- | --- |
| `data/app.db` | SQLite: media, faces, clusters, training, operations | no |
| `data/backups/` | timestamped database snapshots | no |
| `data/face_model/` | index versions, classifier artifacts, event logs | no |
| `cache/` | thumbnails, face crops, video frames, embeddings | no |
| `exports/` | evaluation, calibration, review packs | no |
| `logs/` | launcher and training logs | no |
| `models/` | ONNX model packs | README only |
| `config/config.json` | local settings and access code | no |

## Concurrency model

- One uvicorn worker, one process.
- `TaskManager` runs scan/training jobs on a small thread pool (`max_workers`).
- SQLite runs in WAL mode with a 5 s busy timeout; writes are serialized by a
  process-wide re-entrant lock in `Database`, and connections are opened per
  operation.

## Failure behaviour

| Failure | Behaviour |
| --- | --- |
| Model pack missing | Engine reports unavailable; OpenCV fallback detects boxes only, no clustering |
| Port busy | Launcher probes up to `FAM_PORT_END`; reuses a healthy instance |
| Scan error on one file | Recorded in `task_error`, scan continues |
| Crash during scan | Re-running the scan is safe; processed files are skipped by signature |
| Stale centroid cache | Rebuilt from the database on demand |
