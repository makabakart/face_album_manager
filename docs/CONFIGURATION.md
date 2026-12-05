# Configuration

Settings live in `config/config.json`. The file is created on first start from
`app/core/config.py::DEFAULT_CONFIG` and is **not** committed — see
`config/config.example.json` for a complete template.

```bash
cp config/config.example.json config/config.json   # optional: start from the template
```

If `config.json` is missing, the app generates one with a random six-digit
access code and prints it once:

```text
================================================================
FaceAlbumManager generated a new access code.
  Access code: <generated six-digit code>
Type it on the calculator screen and press '=' to unlock.
================================================================
```

## Keys

### Access and startup

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `password` | string | random on first run | Code typed into the calculator screen. Empty values are replaced with a new random code. |
| `auto_scan_on_startup` | bool | `false` | Opt in to scanning registered, enabled libraries at startup. With no enabled libraries, no scan starts. |
| `warm_on_start` | bool | `true` | Preload the face engine, centroid cache and model index in a background thread. |
| `personal_lan_visible` | bool | `false` | Reserved for LAN discovery; currently not used by the API. |

A new database has no libraries. Open **Libraries** (媒体库) and manually select
or enter a folder to add it. Adding a library does not start a scan. Enable it
to include it in bulk scans; turn on `auto_scan_on_startup` separately if you
also want startup scans. No folder is discovered or registered at startup.

If an older configuration contains a default library folder, the app removes
that setting and turns startup scanning off. Existing registered libraries are
kept. Review them before choosing whether to turn startup scanning on again.

### Scanning

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `frame_interval_sec` | float | `3.0` | Seconds between sampled frames for videos. |
| `thumbnail_size` | int | `300` | Longest edge of generated thumbnails, in pixels. |
| `max_workers` | int | `2` | Background worker threads for scan/training tasks. |
| `batch_size` | int | `32` | Faces processed per embedding/clustering batch. |

### Clustering

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `clustering.backend` | string | `auto` | `auto` uses scikit-learn DBSCAN; falls back to a single-link pass when embeddings are few. |
| `clustering.dbscan_eps` | float | `0.38` | Cosine-distance epsilon. Lower = more, tighter clusters. |
| `clustering.min_samples` | int | `2` | Minimum faces to form a cluster. |
| `clustering.named_match_similarity` | float | `0.62` | Cosine similarity required to attach a new face to an existing named person. |
| `centroid_sample_limit` | int | `12` | Faces sampled per cluster to build the centroid used for incremental matching (3–48). |

### Face engine

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `insightface.enabled` | bool | `true` | Use InsightFace when the model pack exists. |
| `insightface.model_name` | string | `buffalo_l` | Subfolder name under the model root. |
| `insightface.models_root` | string | unset | Optional local override for the model directory. When unset, the app uses `FAM_MODEL_DIR` or the project's `models/` folder. |
| `insightface.det_size` | `[w, h]` | `[640, 640]` | Detector input size. Larger detects smaller faces, slower. |
| `insightface.providers` | string[] | `["CUDAExecutionProvider", "CPUExecutionProvider"]` | ONNX Runtime providers in priority order. Unavailable ones are skipped. |
| `insightface.allowed_modules` | string[] | `["detection", "recognition"]` | Modules loaded by InsightFace. Add `landmark_2d_106`, `genderage`, `landmark_3d_68` only if you need them. |

### Backups

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `backup_policy` | string | `tiered` | `tiered` keeps recent daily snapshots plus weekly ones. |
| `backup_keep_daily` | int | `7` | Daily snapshots to keep. |
| `backup_keep_weekly` | int | `4` | Weekly snapshots to keep. |

Backups are written to `data/backups/` before scans, migrations, training runs
and destructive review operations.

## Environment variables

Environment variables win over the stored config for the current process.

### Runtime paths

| Variable | Default | Purpose |
| --- | --- | --- |
| `FAM_DATA_DIR` | `./data` | Database, backups, face-model versions |
| `FAM_DB_PATH` | `$FAM_DATA_DIR/app.db` | SQLite file |
| `FAM_BACKUP_DIR` | `$FAM_DATA_DIR/backups` | Snapshot directory |
| `FAM_FACE_MODEL_DIR` | `$FAM_DATA_DIR/face_model` | Index/classifier versions |
| `FAM_CACHE_DIR` | `./cache` | Thumbnails, face crops, frames, embeddings |
| `FAM_LOG_DIR` | `./logs` | Launcher and training logs |
| `FAM_MODEL_DIR` | `./models` | Default InsightFace model root |
| `FAM_EXPORT_DIR` | `./exports` | Evaluation/calibration/review exports |
| `FAM_CONFIG_PATH` | `./config/config.json` | Settings file |
| `FAM_PASSWORD` | — | Override the access code without editing the file |

### Launcher

| Variable | Default | Purpose |
| --- | --- | --- |
| `FAM_HOST` | `127.0.0.1` | Bind address. Keep loopback unless you really need LAN access. |
| `FAM_PORT` | `8765` | First port to probe |
| `FAM_PORT_END` | `8799` | Last port to probe |
| `FAM_REUSE_WAIT_SECONDS` | `90` | How long to wait for an existing instance to become healthy |
| `FAM_NO_BROWSER` | — | `1` disables auto-opening the browser |
| `FAM_KEEP_WINDOW` | `1` | `0` closes the console when the launcher exits |
| `FAM_DISABLE_AUTO_SCAN` | — | `1` forces `auto_scan_on_startup=false` |
| `FAM_DISABLE_WARM` | — | `1` skips the background warm-up |
| `FAM_SERVICE_HOST` / `FAM_SERVICE_PORT` | `127.0.0.1` / `8765` | Used by `service.bat` |

### Legacy dependency bootstrap

`app/core/runtime.py` adds `./.deps` and `./.cuda-deps` to `sys.path`/DLL search
paths when those folders exist. Old portable installs used them; a normal
virtualenv does not need them.

## Example: separate data disk

```bash
export FAM_DATA_DIR=/mnt/bigdisk/fam-data
export FAM_CACHE_DIR=/mnt/bigdisk/fam-cache
./run.sh
```

On Windows:

```bat
set FAM_DATA_DIR=E:\fam-data
set FAM_CACHE_DIR=E:\fam-cache
run.bat
```
