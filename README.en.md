<div align="center">
  <img src="docs/assets/banner.svg" alt="FaceAlbumManager" width="100%" />
</div>

# FaceAlbumManager

**A local-first, GPU-accelerated face album manager with human-in-the-loop review.**

Turn folders of family photos, videos and archives into a searchable "people
album": detect faces locally, cluster them into people, correct mistakes by hand,
and turn those corrections into an evaluable, rollback-safe private model.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%7C%20CPU-005ced?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)

[中文 README](README.md) · [Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [CLI](docs/CLI.md) · [FAQ](docs/FAQ.md)

## Why

Cloud face albums own your data and hide their mistakes. FaceAlbumManager does
the opposite:

- **Nothing leaves the machine.** No account, no telemetry, no outbound requests.
- **The human stays in the loop.** Clustering is a suggestion; confirm, reject,
  merge, split and rename — most actions are undoable.
- **The model is measurable.** Every export is a versioned index snapshot with
  holdouts, calibration sweeps and comparison reports.
- **Mistakes are visible.** Confusing person pairs are exported as review packs
  and applied back only after a dry-run.

## Features

- Multiple media libraries, incremental rescans (content hash + mtime), per-file
  error tracking.
- Images (`jpg`, `jpeg`, `png`, `webp`, `bmp`, `heic`) and videos (`mp4`, `mkv`,
  `avi`, `mov`) with configurable frame sampling.
- InsightFace `buffalo_l` (SCRFD + ArcFace 512-D), CUDA or CPU; OpenCV Haar
  fallback when the model pack is absent.
- DBSCAN batch clustering plus centroid-based incremental matching.
- Person merge/split/rename/hide, face moves, review states, unassigned queue.
- Confusion review packs, editable decision files, dry-run apply.
- Private-model readiness gate, quality plan, repair queue, review TODO/progress.
- Versioned face index and lightweight classifier with independent restore.
- Deterministic holdouts, threshold calibration, report comparison, hard negatives.
- Tiered SQLite backups, undoable operations, pausable background tasks.
- Launcher with port probing, health verification and `data/server.json`.
- Calculator-styled unlock screen (shoulder-surfing protection, not auth).

## Quick start

Requirements: Python 3.10–3.12, Windows 10/11, Linux or macOS. NVIDIA GPU optional.

### Windows

```bat
git clone <your-fork-url> face-album-manager
cd face-album-manager
setup.bat        :: or setup-gpu.bat for CUDA
run.bat
```

### Linux / macOS

```bash
git clone <your-fork-url> face-album-manager
cd face-album-manager
chmod +x setup.sh run.sh
./setup.sh
./run.sh
```

### Model pack

Weights are not shipped. Download InsightFace `buffalo_l` and extract it to
`models/buffalo_l/` so `det_10g.onnx` and `w600k_r50.onnx` sit directly inside.
See [models/README.md](models/README.md).

### First run

A fresh install starts with an empty library list. The app does not look for
photo folders on your machine, and starting it does not scan any media.

1. Open `http://127.0.0.1:8765` — you get a calculator.
2. Type the six-digit access code printed in the console and press `=`.
3. Open **Libraries** (媒体库), choose or enter the folder you want to index, and click **Add** (添加). Select **Enable** (启用) to include it in bulk scans.
4. Click **Scan** (扫描) next to the library and confirm. After the scan, review people and unassigned faces.
5. Export a face index, evaluate it, and check the readiness gate.

## Configuration

Settings live in `config/config.json` (generated on first run, gitignored).
Startup scanning is off by default (`auto_scan_on_startup: false`). After adding
and enabling a library, set this option to `true` only if you want it scanned on
startup. With no enabled libraries, startup never launches a scan.
`config/config.example.json` documents every key; `docs/CONFIGURATION.md`
explains defaults and environment variables such as `FAM_DATA_DIR`,
`FAM_PASSWORD`, `FAM_PORT` and `FAM_HOST`.

## Install profiles

| Profile | Command | Use |
| --- | --- | --- |
| Core only | `pip install -r requirements.txt` | Browse/scan without the face stack |
| Face stack (CPU) | `pip install -r requirements-face.txt` | Most users |
| GPU (Windows) | `setup-gpu.bat` | NVIDIA, faster scanning |
| Development | `pip install -r requirements-dev.txt` | Tests and tooling |

## Architecture

```mermaid
flowchart LR
    B["Browser<br/>Vue 3 + Element Plus"] -->|"/api/*"| A["FastAPI"]
    A --> S["Services<br/>scanner · face_engine · clustering<br/>person_index · evaluation · training"]
    S --> D[("SQLite app.db")]
    S --> C["cache/ embeddings + thumbnails"]
    S --> M["models/buffalo_l ONNX"]
    S --> X["exports/ reports"]
```

Single process, single user, no external services. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the scan pipeline, clustering
invariants and concurrency model.

## Privacy

`data/`, `cache/`, `exports/`, `logs/`, `models/*.onnx` and
`config/config.json` are gitignored. The app only reads your media; it never
moves, renames or deletes originals. See [SECURITY.md](SECURITY.md).

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md)
first, then run:

```bash
python -m unittest discover -s tests -t . -v
python scripts/smoke_test.py
```

## License

[MIT](LICENSE). Model weights belong to the InsightFace project and keep their
own upstream license.
