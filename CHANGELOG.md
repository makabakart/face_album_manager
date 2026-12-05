# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-05

First public release. The codebase was extracted from a personal deployment,
stripped of user data and rebuilt as a self-contained, reproducible repository.

### Added

- Local FastAPI backend with a Vue 3 + Element Plus single-page UI.
- Library management: multiple media folders, enable/disable, per-library stats.
- Incremental scanner for images (`jpg`, `jpeg`, `png`, `webp`, `bmp`, `heic`) and
  videos (`mp4`, `mkv`, `avi`, `mov`) with frame sampling.
- InsightFace `buffalo_l` engine (CUDA or CPU providers) with an OpenCV Haar
  fallback when the model pack is absent.
- DBSCAN + centroid-based incremental clustering, person merge/split/rename,
  hidden clusters and review states.
- Human-in-the-loop review: face-level confirm / reject / move, media review
  queue, confusion-pair review with decision export/apply.
- Private-model tooling: face-index version snapshots, restore previews,
  lightweight classifier training, readiness gate, quality plan, repair queue,
  review TODO/progress reports.
- Evaluation pipeline: deterministic holdouts, threshold calibration, report
  comparison, hard-negative candidate export.
- Tiered SQLite backups (daily/weekly retention) plus manual snapshots.
- Undoable user operations, background task manager with pause/resume/cancel.
- Launcher (`app.serve`) with port probing, health verification and
  `data/server.json` status file; read-only `startup_doctor` diagnostics.
- One-command setup for Windows (CPU/GPU) and Linux/macOS.

### Changed

- Configuration is generated on first run with a random six-digit access code
  instead of a shipped default password.
- New installations start with an empty library list. Choose media folders
  explicitly; scanning on startup is opt-in for enabled libraries.
- Configuration downloads omit access codes and local paths.
- Runtime data (`data/`, `cache/`, `logs/`, `exports/`, `models/`) is excluded
  from version control by default.

### Removed

- All personal media paths, recognition results, training labels and the
  original deployment's audit scripts.
