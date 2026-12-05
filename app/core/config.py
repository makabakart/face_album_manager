from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.paths import CONFIG_PATH, ensure_project_dirs


def generate_access_code() -> str:
    """Create a six-digit access code for the calculator-style unlock screen."""
    return f"{secrets.randbelow(1_000_000):06d}"


DEFAULT_CONFIG: dict[str, Any] = {
    "password": "",
    "frame_interval_sec": 3.0,
    "thumbnail_size": 300,
    "max_workers": 2,
    "batch_size": 32,
    "auto_scan_on_startup": False,
    "backup_policy": "tiered",
    "backup_keep_daily": 7,
    "backup_keep_weekly": 4,
    "personal_lan_visible": False,
    "warm_on_start": True,
    "centroid_sample_limit": 12,
    "insightface": {
        "enabled": True,
        "model_name": "buffalo_l",
        "det_size": [640, 640],
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "allowed_modules": ["detection", "recognition"],
    },
    "clustering": {
        "backend": "auto",
        "dbscan_eps": 0.38,
        "min_samples": 2,
        "named_match_similarity": 0.62,
    },
}


@dataclass(slots=True)
class AppConfig:
    password: str
    frame_interval_sec: float
    thumbnail_size: int
    max_workers: int
    batch_size: int
    auto_scan_on_startup: bool
    backup_policy: str = "tiered"
    backup_keep_daily: int = 7
    backup_keep_weekly: int = 4
    personal_lan_visible: bool = False
    warm_on_start: bool = True
    centroid_sample_limit: int = 12
    insightface: dict[str, Any] = field(default_factory=dict)
    clustering: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        merged = DEFAULT_CONFIG | data
        merged["insightface"] = DEFAULT_CONFIG["insightface"] | data.get("insightface", {})
        merged["clustering"] = DEFAULT_CONFIG["clustering"] | data.get("clustering", {})
        return cls(
            password=str(merged["password"]),
            frame_interval_sec=float(merged["frame_interval_sec"]),
            thumbnail_size=int(merged["thumbnail_size"]),
            max_workers=max(1, int(merged["max_workers"])),
            batch_size=max(1, int(merged["batch_size"])),
            auto_scan_on_startup=merged["auto_scan_on_startup"] is True,
            backup_policy=str(merged.get("backup_policy") or "tiered"),
            backup_keep_daily=max(1, int(merged.get("backup_keep_daily", 7))),
            backup_keep_weekly=max(1, int(merged.get("backup_keep_weekly", 4))),
            personal_lan_visible=bool(merged.get("personal_lan_visible", False)),
            warm_on_start=bool(merged.get("warm_on_start", True)),
            centroid_sample_limit=max(3, min(48, int(merged.get("centroid_sample_limit", 12)))),
            insightface=dict(merged["insightface"]),
            clustering=dict(merged["clustering"]),
        )

    def portable_settings(self) -> dict[str, Any]:
        """Export only known tuning values and switches, never arbitrary text or paths."""
        engine: dict[str, Any] = {"enabled": bool(self.insightface.get("enabled", True))}
        size = self.insightface.get("det_size")
        if isinstance(size, list) and len(size) == 2 and all(type(n) is int for n in size):
            engine["det_size"] = size.copy()
        return {
            "frame_interval_sec": self.frame_interval_sec,
            "thumbnail_size": self.thumbnail_size,
            "max_workers": self.max_workers,
            "batch_size": self.batch_size,
            "auto_scan_on_startup": self.auto_scan_on_startup,
            "backup_keep_daily": self.backup_keep_daily,
            "backup_keep_weekly": self.backup_keep_weekly,
            "personal_lan_visible": self.personal_lan_visible,
            "warm_on_start": self.warm_on_start,
            "centroid_sample_limit": self.centroid_sample_limit,
            "insightface": engine,
            "clustering": {
                key: self.clustering[key]
                for key in ("dbscan_eps", "min_samples", "named_match_similarity", "incremental_match_similarity")
                if type(self.clustering.get(key)) in (int, float)
            },
        }


def _announce_access_code(code: str) -> None:
    print("=" * 64)
    print("FaceAlbumManager generated a new access code.")
    print(f"  Access code: {code}")
    print("Type it on the calculator screen and press '=' to unlock.")
    print("Change it at any time in config.json or via FAM_PASSWORD.")
    print("=" * 64)


def _write_config(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    """Create local settings on first run. Apply environment overrides in memory only."""
    ensure_project_dirs()
    env_password = os.environ.get("FAM_PASSWORD", "").strip()
    needs_write = not path.exists()
    if needs_write:
        data = dict(DEFAULT_CONFIG)
    else:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

    # Earlier releases inferred a library on first run. Forget that hint and
    # require an explicit opt-in before scanning any existing libraries again.
    if "default_scan_dir" in data:
        del data["default_scan_dir"]
        data["auto_scan_on_startup"] = False
        needs_write = True

    generated = None
    if not str(data.get("password") or "").strip() and not env_password:
        generated = generate_access_code()
        data["password"] = generated
        needs_write = True
    if needs_write:
        _write_config(path, data)
    if generated is not None:
        _announce_access_code(generated)

    if env_password:
        data["password"] = env_password
    if os.environ.get("FAM_DISABLE_AUTO_SCAN", "").strip().lower() in {"1", "true", "yes", "on"}:
        data["auto_scan_on_startup"] = False
    return AppConfig.from_dict(data)
