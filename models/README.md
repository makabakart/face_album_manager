# Model files

FaceAlbumManager does **not** ship face-recognition weights. Drop an
[InsightFace](https://github.com/deepinsight/insightface) model pack here before
starting the app with the InsightFace engine enabled.

Expected layout:

```text
models/
└── buffalo_l/
    ├── det_10g.onnx      # SCRFD face detector
    ├── w600k_r50.onnx    # ArcFace recognition embedding (512-D)
    ├── 2d106det.onnx     # optional landmark model
    ├── genderage.onnx    # optional attribute model
    └── 1k3d68.onnx       # optional 3D landmark model
```

Only `det_10g.onnx` and `w600k_r50.onnx` are required. The default config keeps
`insightface.allowed_modules = ["detection", "recognition"]`, so the optional
models are never loaded and cost no startup time.

## Where to get them

Download the `buffalo_l` pack from the official InsightFace model zoo
(`buffalo_l.zip`, ~280 MB) and extract it so the `.onnx` files sit directly in
`models/buffalo_l/`. Keep the download offline-friendly: copy the folder to an
air-gapped machine if needed.

## License note

The weights are published by the InsightFace project and carry their own
license terms; this repository only references them. Check the upstream license
before any commercial use.

## Verify

```bash
python -c "from app.services.face_engine import build_face_engine; print('ok')"
face_model.bat readiness
```

If the folder is missing, the app still starts: the engine reports
`insightface unavailable` and falls back to OpenCV Haar detection (no
embeddings, therefore no clustering) until the model pack is installed.
