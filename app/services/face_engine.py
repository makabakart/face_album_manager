from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import numpy as np

from app.core.config import AppConfig
from app.core.paths import MODEL_DIR
from app.core.runtime import add_project_dll_directories, bootstrap_project_runtime
from app.services.embedding_cache import normalize_embedding


@dataclass(slots=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray
    quality_score: float
    detector: str
    frame_ts: float = 0.0


@dataclass(slots=True)
class EngineStatus:
    name: str
    available: bool
    gpu: bool
    providers: list[str]
    message: str


class BaseFaceEngine:
    status = EngineStatus("none", False, False, [], "No engine loaded")

    def detect(self, image_bgr: np.ndarray, frame_ts: float = 0.0) -> list[DetectedFace]:
        return []


def _resolve_model_paths(configured_root: Path, model_name: str) -> tuple[Path, Path]:
    configured_root = configured_root.expanduser().resolve()
    direct_model_path = configured_root / model_name
    if configured_root.name.lower() == "models":
        return direct_model_path, configured_root.parent
    return configured_root / "models" / model_name, configured_root


class InsightFaceEngine(BaseFaceEngine):
    def __init__(self, config: AppConfig) -> None:
        add_project_dll_directories()
        import insightface  # type: ignore
        import onnxruntime as ort  # type: ignore

        face_cfg = config.insightface
        model_name = str(face_cfg.get("model_name", "buffalo_l"))
        configured_root = Path(str(face_cfg.get("models_root") or MODEL_DIR))
        model_path, insightface_root = _resolve_model_paths(configured_root, model_name)
        if not model_path.exists() or not any(model_path.glob("*.onnx")):
            raise RuntimeError(
                "InsightFace model pack not found. Install the ONNX files in the configured model directory."
            )

        providers = [str(p) for p in face_cfg.get("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])]
        available_providers = ort.get_available_providers()
        selected = [p for p in providers if p in available_providers]
        if not selected:
            selected = ["CPUExecutionProvider"]

        # Only detection + recognition are consumed by detect(); the alignment/attribute
        # models cost ~4-5 ms per face and are skipped unless explicitly re-enabled with
        # insightface.allowed_modules in config.json.
        allowed_modules = list(face_cfg.get("allowed_modules") or ["detection", "recognition"])
        self._app = insightface.app.FaceAnalysis(
            name=model_name,
            root=str(insightface_root),
            providers=selected,
            allowed_modules=allowed_modules,
        )
        det_size = tuple(int(x) for x in face_cfg.get("det_size", [640, 640]))
        ctx_id = 0 if "CUDAExecutionProvider" in selected else -1
        self._app.prepare(ctx_id=ctx_id, det_size=det_size)
        actual_providers = self._actual_session_providers()
        gpu_active = any("CUDAExecutionProvider" == provider for provider in actual_providers)
        self.status = EngineStatus(
            f"insightface/{model_name}",
            True,
            gpu_active,
            actual_providers or selected,
            "InsightFace initialized with local model pack",
        )

    def _actual_session_providers(self) -> list[str]:
        providers: list[str] = []
        for model in self._app.models.values():
            session = getattr(model, "session", None)
            if session is None:
                continue
            for provider in session.get_providers():
                if provider not in providers:
                    providers.append(provider)
        return providers

    def detect(self, image_bgr: np.ndarray, frame_ts: float = 0.0) -> list[DetectedFace]:
        faces = self._app.get(image_bgr)
        result: list[DetectedFace] = []
        for face in faces:
            x1, y1, x2, y2 = [int(round(v)) for v in face.bbox.tolist()]
            embedding = normalize_embedding(np.asarray(face.embedding, dtype=np.float32))
            score = float(getattr(face, "det_score", 0.0) or 0.0)
            result.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    embedding=embedding,
                    quality_score=score,
                    detector="insightface",
                    frame_ts=frame_ts,
                )
            )
        return result


class OpenCVFallbackFaceEngine(BaseFaceEngine):
    def __init__(self) -> None:
        import cv2  # type: ignore

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cv2 = cv2
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError("OpenCV Haar cascade is not available")
        self.status = EngineStatus(
            "opencv-haar-local-fallback",
            True,
            False,
            [],
            "InsightFace unavailable; using local OpenCV fallback detector",
        )

    def detect(self, image_bgr: np.ndarray, frame_ts: float = 0.0) -> list[DetectedFace]:
        cv2 = self._cv2
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        height, width = gray.shape[:2]
        result: list[DetectedFace] = []
        for (x, y, w, h) in faces:
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, int(x + w))
            y2 = min(height, int(y + h))
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            resized = cv2.resize(crop, (32, 16), interpolation=cv2.INTER_AREA)
            embedding = normalize_embedding(resized.astype(np.float32).reshape(512))
            area_ratio = ((x2 - x1) * (y2 - y1)) / max(1, width * height)
            contrast = float(np.std(crop) / 128.0)
            quality = max(0.0, min(1.0, 0.4 + area_ratio * 8 + contrast * 0.2))
            result.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    embedding=embedding,
                    quality_score=quality,
                    detector="opencv-fallback",
                    frame_ts=frame_ts,
                )
            )
        return result


class NullFaceEngine(BaseFaceEngine):
    def __init__(self, reason: str) -> None:
        self.status = EngineStatus("none", False, False, [], reason)


class LazyFaceEngine(BaseFaceEngine):
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._engine: BaseFaceEngine | None = None
        self._lock = threading.Lock()
        self._status = self._initial_status(config)

    @property
    def status(self) -> EngineStatus:
        if self._engine is not None:
            return self._engine.status
        return self._status

    def initialize(self) -> BaseFaceEngine:
        return self._initialize()

    def detect(self, image_bgr: np.ndarray, frame_ts: float = 0.0) -> list[DetectedFace]:
        return self._initialize().detect(image_bgr, frame_ts=frame_ts)

    def _initialize(self) -> BaseFaceEngine:
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                self._status = EngineStatus("initializing", False, False, [], "Initializing local face engine")
                self._engine = _build_face_engine_now(self._config)
                self._status = self._engine.status
        return self._engine

    def _initial_status(self, config: AppConfig) -> EngineStatus:
        face_cfg = config.insightface
        model_name = str(face_cfg.get("model_name", "buffalo_l"))
        configured_root = Path(str(face_cfg.get("models_root") or MODEL_DIR))
        model_path, _ = _resolve_model_paths(configured_root, model_name)
        providers = [str(p) for p in face_cfg.get("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])]
        gpu_configured = "CUDAExecutionProvider" in providers
        if not model_path.exists() or not any(model_path.glob("*.onnx")):
            return EngineStatus(
                f"insightface/{model_name}",
                False,
                gpu_configured,
                providers,
                "Local model pack not found in the configured model directory",
            )
        return EngineStatus(
            f"insightface/{model_name}",
            True,
            gpu_configured,
            providers,
            "Local face engine ready to initialize on first scan",
        )


def _build_face_engine_now(config: AppConfig) -> BaseFaceEngine:
    errors: list[str] = []
    if config.insightface.get("enabled", True):
        try:
            return InsightFaceEngine(config)
        except Exception as exc:
            errors.append(f"InsightFace: {type(exc).__name__}")
    try:
        return OpenCVFallbackFaceEngine()
    except Exception as exc:
        errors.append(f"OpenCV fallback: {type(exc).__name__}")
    return NullFaceEngine("; ".join(errors) if errors else "No local detector available")


def build_face_engine(config: AppConfig) -> BaseFaceEngine:
    bootstrap_project_runtime()
    return LazyFaceEngine(config)


def status_as_dict(status: EngineStatus) -> dict[str, Any]:
    # User-configured pack names and providers can contain local paths.
    name = status.name
    if name.startswith("insightface/") and name.removeprefix("insightface/") not in {
        "buffalo_l", "buffalo_m", "buffalo_s", "buffalo_sc", "antelopev2",
    }:
        name = "insightface/custom"
    return {
        "name": name,
        "available": status.available,
        "gpu": status.gpu,
        "providers": [p for p in status.providers if p.isascii() and p.isalnum() and p.endswith("ExecutionProvider")],
        "message": status.message,
    }
