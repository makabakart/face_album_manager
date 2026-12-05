# Contributing

Thanks for taking the time to improve FaceAlbumManager. This project is
local-first software: every feature must keep working offline and must never
upload media, embeddings or names anywhere.

## Development setup

```bash
git clone <your-fork-url> face-album-manager
cd face-album-manager
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -r requirements-face.txt   # optional, needed for real face detection
python -m unittest discover -s tests -t .
```

Model weights are not committed. See [`models/README.md`](models/README.md).

## Before opening a pull request

1. `python -m unittest discover -s tests -t .` passes.
2. `ruff check .` passes (or only reports pre-existing vendor files).
3. No new absolute paths, credentials, personal names or database files are
   added. `data/`, `cache/`, `logs/`, `exports/` and `models/*.onnx` stay out of git.
4. UI changes were checked in a browser at `http://127.0.0.1:8765` with a small
   test library.
5. Schema changes ship with a migration in `app/models/migrations.py` and a test
   that proves the migration is idempotent.

## Code style

- Python 3.10+, `from __future__ import annotations`, type hints on public
  functions.
- No new heavy imports at module import time: `insightface`, `onnxruntime`,
  `cv2`, `joblib` are imported lazily so the app boots without the face stack.
- Frontend code lives in `app/ui/static/app.js` (Vue 3 global build). Keep it
  dependency-free apart from the vendored `element-plus` and `vue` bundles.
- Chinese UI copy and English identifiers are the norm. Keep log messages in
  English.

## Commit messages

Use a short imperative subject, then a body that explains the why:

```text
fix: keep holdout manifests stable across rescans

The holdout sampler used mtime ordering, so touching a file silently changed
the evaluation set. Sort by relative path instead.
```

## Reporting bugs

Open an issue with:

- OS and Python version
- whether the InsightFace pack is installed, and the providers reported by
  `GET /api/face-model/status`
- the relevant lines from `logs/startup.log` (redact file paths)
- reproduction steps that do not include private photos

## Feature proposals

Open an issue first for anything larger than a bug fix. The roadmap in the
README lists the directions that fit the project best.
