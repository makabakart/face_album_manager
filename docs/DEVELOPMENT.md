# Development

## Layout

```text
app/
├── api/            FastAPI routers (routes, people, media_review, libraries, system, weibo)
├── core/           config, path constants, runtime bootstrap (DLL + sys.path)
├── models/         Database wrapper, schema and migrations
├── plugins/        Plugin registry stub
├── services/       scanner, face_engine, clustering, person_index, thumbnails,
│                   embedding/centroid caches, evaluation, training, review packs,
│                   backups, diagnostics
├── tasks/          Thread-pool task manager
├── tools/          CLI entry points (face_model, labeled_train, project_control,
│                   startup_doctor)
└── ui/static/      Single-page app: app.js (Vue 3), styles.css, vendored libs
tests/              unittest suites (isolated temp databases)
scripts/            smoke_test.py
docs/               architecture, API, CLI, configuration, data model, FAQ
```

## Quick loop

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# CPU face stack (optional but recommended for realistic testing)
pip install -r requirements-face.txt

FAM_DISABLE_AUTO_SCAN=1 python -m app.serve
```

The frontend is **not** built. `app/ui/static` ships plain files and is served
directly by FastAPI; edit `app.js` / `styles.css` and refresh the browser. Vue
and Element Plus are vendored under `app/ui/static/vendor/`.

## Tests

```bash
python -m unittest discover -s tests -t . -v
python scripts/smoke_test.py
```

The [GitHub Actions template](examples/github-actions-ci.yml) runs these checks
on Linux and Windows. It is not an active workflow in this release. To enable
it, a repository maintainer can place it at `.github/workflows/ci.yml`.

`smoke_test.py` redirects every runtime path (`FAM_DATA_DIR`, `FAM_CACHE_DIR`,
`FAM_CONFIG_PATH`, ...) to a temporary directory, imports the app and exercises
`/api/health`, `/api/status`, the SPA shell and static assets. It therefore runs
on CI without a model pack and never touches your real database.

Rules for tests:

- Use `tempfile.TemporaryDirectory()` and pass an explicit `Database(path)`.
- Never rely on the developer's `data/app.db`.
- Patch backups and cache invalidation when a router function is called
  directly (see `tests/test_face_review.py`).

## Manual QA checklist

- [ ] `run.bat` prints a free port and opens the browser
- [ ] Calculator unlock accepts the code from `config/config.json`
- [ ] A fresh database has no libraries or scan tasks; opening the directory picker with an empty field does not select a folder
- [ ] Manually add a test folder as a library, request its scan, and watch task progress
- [ ] Confirm a face, rename the person, merge two people
- [ ] Undo a merge from the operations panel
- [ ] Video file produces frames and faces
- [ ] `stop.bat` stops the service, `status.bat` reports it
- [ ] Restart reuses the recorded URL instead of starting a second instance

## Code conventions

- Lazy-import heavy optional dependencies (`insightface`, `onnxruntime`, `cv2`,
  `joblib`) inside functions so the core app boots without them.
- Every mutation that changes face membership must write a `user_operation` row.
- New endpoints go under `/api` and must be added to `docs/API.md`.
- Keep database access inside a `with db.connect() as conn:` block.
- Timestamps are UTC ISO-8601; use the helpers already in `app/models`.

## Adding a new service

1. Create `app/services/<name>.py` with a small class or functions that receive
   `Database`, `AppConfig` and caches via the constructor.
2. Instantiate it once in `create_app()` and expose it on `app.state`.
3. Add routes in `app/api/`, register the router in `app/main.py`.
4. Add a test with a temp database.

## Debugging

| Symptom | Where to look |
| --- | --- |
| Launcher exits early | `logs/startup.log`, console output, `data/server.json` |
| Port already in use | `python -m app.tools.startup_doctor --json` |
| Engine unavailable | `GET /api/face-model/status`, model folder contents |
| Scan errors | `GET /api/tasks/errors`, `task_error` table |
| Slow scans | `max_workers`, `frame_interval_sec`, disk throughput |
| Stale people list | `POST /api/recluster`, then refresh |

## Packaging notes

- `requirements.txt` = core (boots without face stack)
- `requirements-face.txt` = InsightFace CPU stack
- `requirements-cuda.txt` = NVIDIA DLL wheels, installed into `.cuda-deps`
- `requirements-dev.txt` = tests and tooling

Do not add model weights or databases to the repository.
