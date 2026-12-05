from __future__ import annotations

import os
import sys
from pathlib import Path

from app.core.paths import PROJECT_ROOT


_DLL_HANDLES: list[object] = []
_DLL_PATHS_ADDED: set[str] = set()
_PYTHON_PATHS_ADDED: set[str] = set()


def bootstrap_project_runtime() -> None:
    """Expose project-local Python packages and CUDA DLLs for direct CLI use."""
    add_project_python_paths()
    add_project_dll_directories()


def add_project_python_paths() -> None:
    candidates = [PROJECT_ROOT, PROJECT_ROOT / ".deps", PROJECT_ROOT / ".cuda-deps"]
    for path in reversed(candidates):
        if path.exists():
            add_python_path(path)


def add_python_path(path: Path) -> None:
    path_text = str(path.resolve())
    key = os.path.normcase(path_text)
    if key in _PYTHON_PATHS_ADDED or any(os.path.normcase(str(item)) == key for item in sys.path):
        _PYTHON_PATHS_ADDED.add(key)
        return
    sys.path.insert(0, path_text)
    _PYTHON_PATHS_ADDED.add(key)


def add_project_dll_directories() -> None:
    """Expose project-local CUDA DLLs to onnxruntime without changing PATH."""
    if os.name != "nt":
        return

    nvidia_roots = [PROJECT_ROOT / ".cuda-deps" / "nvidia", PROJECT_ROOT / ".deps" / "nvidia"]
    candidates = []
    for root in nvidia_roots:
        candidates.extend(
            [
                root / "cuda_runtime" / "bin",
                root / "cuda_nvrtc" / "bin",
                root / "cublas" / "bin",
                root / "cufft" / "bin",
                root / "curand" / "bin",
                root / "cusolver" / "bin",
                root / "cusparse" / "bin",
                root / "cudnn" / "bin",
                root / "nvjitlink" / "bin",
            ]
        )
    candidates.append(PROJECT_ROOT / ".deps" / "onnxruntime" / "capi")
    for path in candidates:
        if path.exists():
            path_text = str(path.resolve())
            key = os.path.normcase(path_text)
            if key in _DLL_PATHS_ADDED:
                continue
            current_path = os.environ.get("PATH", "")
            if not env_path_contains(current_path, path_text):
                os.environ["PATH"] = path_text + os.pathsep + current_path
            handle = os.add_dll_directory(str(path))
            _DLL_HANDLES.append(handle)
            _DLL_PATHS_ADDED.add(key)


def env_path_contains(current_path: str, target: str) -> bool:
    target_key = os.path.normcase(str(Path(target).resolve()))
    for item in current_path.split(os.pathsep):
        if not item:
            continue
        try:
            item_key = os.path.normcase(str(Path(item).resolve()))
        except Exception:
            item_key = os.path.normcase(item)
        if item_key == target_key:
            return True
    return False
