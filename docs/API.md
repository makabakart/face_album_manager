# HTTP API

All endpoints are JSON unless noted. The API is mounted under `/api` (Weibo
batch ingest under `/api/weibo`). It is a local, single-user API: the unlock
endpoint returns a UI gate only, there are no sessions or roles.

Interactive schema: `http://127.0.0.1:8765/docs` (Swagger UI) and
`http://127.0.0.1:8765/openapi.json`.

## System

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness probe with pid and status |
| GET | `/api/status` | Counts for media, faces, clusters, libraries, last scan |
| GET | `/api/system/diagnostics` | Ports, listeners, recent logs, runtime info (read-only) |
| GET | `/api/events` | Server-sent event stream for task progress |
| GET | `/api/plugins` | Registered plugin slots |
| POST | `/api/auth/unlock` | `{code}` → UI gate |

## Libraries and scanning

A fresh database starts with no registered libraries. To include a folder in
startup scans, register its path explicitly, enable the library, and opt in to
`auto_scan_on_startup`. Neither registration nor enabling a library starts a scan.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/libraries` | List libraries |
| POST | `/api/libraries` | Add a library `{name, path, enabled}` |
| PATCH | `/api/libraries/{id}` | Rename, enable/disable, change path |
| GET | `/api/libraries/overview` | Aggregated library statistics |
| GET | `/api/libraries/{id}/stats` | Per-library counts and last scan |
| POST | `/api/libraries/{id}/actions/scan` | Scan one library |
| POST | `/api/libraries/scan` | Scan all enabled libraries |
| POST | `/api/scan` | Start a one-time scan of an explicitly supplied `{root}`; this does not register a library |
| GET | `/api/scan/preflight` | Estimated work before scanning |
| POST | `/api/recluster` | Re-run clustering |
| GET | `/api/filesystem/roots` | Drives / mount points |
| GET | `/api/filesystem/directories` | Directory browser for the UI |

## Tasks

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/tasks` | Recent tasks |
| GET | `/api/tasks/latest` | Latest task |
| GET | `/api/tasks/{id}` | Task status |
| POST | `/api/tasks/{id}/pause` · `/resume` · `/cancel` · `/retry` | Control a task |
| GET | `/api/tasks/errors` | Per-file errors recorded during scans |

## People and faces

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/clusters` | List people/clusters (paged, filterable) |
| GET | `/api/clusters/{id}/detail` | Cluster detail with counts |
| GET | `/api/clusters/{id}/faces` | Faces in a cluster |
| GET | `/api/clusters/{id}/similar` | Similar clusters |
| POST | `/api/clusters/merge` | Merge clusters |
| POST | `/api/clusters/{id}/rename` | Rename a person |
| POST | `/api/clusters/{id}/review-status` | Set `pending` / `confirmed` |
| POST | `/api/faces/move` | Move faces between people |
| GET | `/api/faces/queue` | Unassigned face queue |
| GET | `/api/faces/{id}/thumbnail` | Face crop (JPEG) |
| GET | `/api/faces/{id}` | Face metadata |

`/api/persons/*` mirrors the cluster endpoints used by the people page
(`overview`, `persons`, `persons/{id}`, `merge`, `split`, `rename`,
`review-status`, `hidden`, `faces/move`, `faces/review`). Both prefixes are
served; the UI uses `/api/persons` for the people view.

## Media

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/media/{id}` | Media metadata |
| GET | `/api/media/{id}/file` | Original file bytes |
| GET | `/api/media/{id}/thumbnail` | Thumbnail (JPEG) |
| GET | `/api/media/{id}/frame` | Sampled video frame |
| GET | `/api/workbench/review-queue` | Items waiting for review |
| GET | `/api/workbench/pending-faces` | Faces without a person |
| GET | `/api/workbench/mixed-clusters` | Clusters likely to mix people |
| POST | `/api/media/review` | Mark media `unreviewed` / `has_face` / `no_face` |

## Face model

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/face-model/status` | Engine, providers, index and classifier state |
| GET | `/api/face-model/readiness` | Private-model gate with repair plan |
| GET | `/api/face-model/classification-gate` | Whether blind auto-classification is safe |
| GET | `/api/face-model/quality-plan` | Next actions for the quality gate |
| POST | `/api/face-model/quality-plan/export` | Write a timestamped plan |
| GET | `/api/face-model/repair-queue` | Ordered repair steps |
| GET | `/api/face-model/repair-queue/primary-action/preview` | Read-only preview |
| GET | `/api/face-model/review-todo` | Human review checklist |
| GET | `/api/face-model/review-progress` | Review coverage |
| POST | `/api/face-model/export` | Export a face index version |
| GET | `/api/face-model/versions` | Index version list |
| GET | `/api/face-model/versions/{version}` | Version detail with restore preview |
| GET | `/api/face-model/version-events` | Operation log |
| GET | `/api/face-model/version-timeline` | Events plus inferred snapshots |
| POST | `/api/face-model/restore-version` | Restore an index version |
| POST | `/api/face-model/apply-calibration` | Apply a calibration report |
| POST | `/api/face-model/export-hard-negative-candidate` | Export hard negatives |
| POST | `/api/face-model/classifier/export` | Train/export the lightweight classifier |
| GET | `/api/face-model/classifier/versions` | Classifier version list |
| GET | `/api/face-model/classifier/versions/{version}` | Classifier detail |
| POST | `/api/face-model/classifier/restore-version` | Restore a classifier |

### Confusion review

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/face-model/confusions` | Confusing person pairs with suggestions |
| POST | `/api/face-model/confusions/export` | Export an HTML/JSON review pack |
| POST | `/api/face-model/confusions/export-next-review` | Export the next focused pack |
| POST | `/api/face-model/confusions/export-next-review-kit` | Pack + editable decision template |
| POST | `/api/face-model/confusions/review` | Record a decision |
| POST | `/api/face-model/confusions/review/clear` | Remove a decision |
| POST | `/api/face-model/confusions/review-alias-group` | Mark names as aliases |
| POST | `/api/face-model/confusions/merge-alias-group` | Merge an alias group |
| POST | `/api/face-model/confusions/merge-alias-group/preview` | Preview the merge |
| POST | `/api/face-model/confusions/decisions/template` | Generate a decision template |
| POST | `/api/face-model/confusions/decisions/save` | Save edited decisions |
| POST | `/api/face-model/confusions/decisions/apply` | Apply decisions (dry-run first) |
| GET | `/api/face-model/confusions/reviews/consistency` | Validate the decision set |

## Evaluation and training

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/evaluation/reports` | Evaluation reports |
| GET | `/api/evaluation/reports/{name}` | One report |
| GET | `/api/evaluation/holdouts` | Holdout manifests |
| POST | `/api/evaluation/holdout` | Create a deterministic holdout |
| POST | `/api/evaluation/start` | Run evaluation |
| GET | `/api/evaluation/calibrations` | Calibration sweeps |
| POST | `/api/evaluation/calibrate` | Run a calibration sweep |
| GET | `/api/evaluation/comparisons` | Report comparisons |
| POST | `/api/evaluation/compare` | Compare two reports |
| GET | `/api/training/status` | Training status snapshot |
| GET | `/api/training/preflight` | Check whether training can start |
| POST | `/api/training/start` | Start labeled-folder training |
| GET | `/api/training/runs` | Training runs |
| GET | `/api/training/runs/{id}` | Run detail |
| GET | `/api/training/runs/{id}/events` | Run events |
| GET | `/api/training/runs/{id}/samples` | Selected samples |
| GET | `/api/training/runs/{id}/log` | Log tail |
| POST | `/api/training/runs/{id}/pause` · `/resume` · `/cancel` | Control a run |

## Backups and operations

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/backups` | Snapshot list |
| POST | `/api/backup/database` | Create a snapshot now |
| GET | `/api/backups/policy` | Current retention policy |
| POST | `/api/backups/prune` | Apply retention |
| GET | `/api/operations/recent` | Recent membership operations |
| POST | `/api/operations/{id}/undo` | Undo an operation |
| GET | `/api/export/config` | Download portable numeric settings and switches only; omits the access code, local paths and custom strings |
| GET | `/api/export/operations` | Export the operation log |
| GET | `/api/exports/{name}` | Download an export file |

## Weibo batch ingest

`/api/weibo/*` accepts already-downloaded Weibo stills in batches (no network
calls are made by the server):

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/weibo/status` | Ingest state |
| POST | `/api/weibo/ingest` | Ingest a batch of `{items: [{external_id, path, kind}]}` |
| GET | `/api/weibo/task/{id}` | Batch task status |
| POST | `/api/weibo/manual-face` | Manually add a face region |
| GET | `/api/weibo/marks` · POST | Bookmark items |
| GET | `/api/weibo/faces` | Faces from ingested items |
| GET | `/api/weibo/persons` | Person view over ingested items |
| GET | `/api/weibo/media-ids` | Media id list |
| POST | `/api/weibo/recluster` | Recluster after ingest |

## Conventions

- Errors use FastAPI's `{"detail": ...}` shape with 4xx status codes.
- Destructive operations (`apply-confusion-decisions`, restore endpoints) accept
  a dry-run flag and require `confirm`/`confirm-reviewed` before writing.
- Pagination uses `limit` / `offset`; list endpoints echo the applied values.
- All timestamps are ISO-8601 UTC strings.
