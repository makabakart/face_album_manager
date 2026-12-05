# FAQ

### Does FaceAlbumManager upload my photos or faces?

No. The server makes no outbound calls. All state stays in `data/`, `cache/` and
`exports/`. The only network activity is what you do yourself to download the
InsightFace model pack.

### The UI says the face engine is unavailable

The model pack is missing or the provider list does not match your runtime.

1. Check `models/buffalo_l/*.onnx` exists (see [`models/README.md`](../models/README.md)).
2. Run `face_model.bat readiness` or `GET /api/face-model/status`.
3. Ensure `insightface` and `onnxruntime` are installed in the same environment
   that runs the app.

Without the pack the app still scans media and detects boxes with OpenCV Haar,
but it cannot produce embeddings, so clustering is disabled.

### CUDA is configured but CPU is used

- `onnxruntime-gpu` must be installed instead of `onnxruntime`.
- `onnxruntime.get_available_providers()` must list `CUDAExecutionProvider`.
- The CUDA/cuDNN DLL versions must match what your `onnxruntime-gpu` build
  expects; `setup-gpu.bat` installs matching `nvidia-*` wheels into `.cuda-deps`.
- Update the NVIDIA driver, then restart the app.

```bash
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

### The launcher says no free port

```bash
python -m app.tools.startup_doctor --host 127.0.0.1 --start-port 8765 --stop-port 8799
```

Close the process holding the port, or run with `set FAM_PORT=8800` /
`FAM_PORT_END=8899`. If a healthy FaceAlbumManager already listens, the launcher
reuses it instead of starting a duplicate.

### I forgot the access code

Open `config/config.json` and read `password`. Change it there, or set
`FAM_PASSWORD` to a code of your choice for the current process. Deleting the
config file generates a new random code on the next start (your data is untouched).

### Can I access it from my phone?

The API has no authentication beyond the UI gate. If you set
`FAM_HOST=0.0.0.0`, anyone on the network can browse your library. Only do that
on a trusted network, and put an authenticating reverse proxy in front of it.

### How do I rebuild the library from scratch?

1. `stop.bat`
2. Delete `data/app.db`, `data/face_model/`, `cache/` (keep `data/backups/` if
   you want a rollback).
3. Start again. The library list is empty: manually add the folder you want to index, then start its scan.

This loses names, confirmations and undo history. For a selective rebuild, use
`POST /api/recluster` instead.

### Why are some faces unassigned?

Clustering requires at least `min_samples` similar faces. One-off faces,
profiles, blurry crops and duplicates of an already-assigned person stay in the
unassigned queue until you move them manually or lower `dbscan_eps`.

### Videos are slow to scan

Frames are sampled every `frame_interval_sec` seconds (default 3). Raise it to
5–10 for long videos, and lower `max_workers` if the disk is the bottleneck.

### Does it support HEIC/HEIF?

Yes, through `pillow-heif`, which is part of the core requirements.

### Does it support multiple users?

No. It is a single-operator local app: one access code, no roles, no per-user
data separation.

### Can two people open the UI at once?

Yes, the browser clients share the same backend and database. Avoid running
destructive actions (restore, apply decisions) from two windows at the same
time.

### How do I back up my library metadata?

`POST /api/backup/database` or `GET /api/backups` for the list. Snapshots are
plain SQLite files; copy them anywhere. Media files themselves are never copied
or modified by the app.

### Is there a Docker image?

Not yet — GPU/CUDA passthrough and model mounting deserve a dedicated, tested
setup. It is on the roadmap.

### The people list looks stale after a merge

The UI caches counts; refresh the page or call `POST /api/recluster`. If the
merge itself failed, check `GET /api/operations/recent`.
