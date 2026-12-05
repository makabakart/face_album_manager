from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.paths import EXPORT_DIR, ensure_project_dirs
from app.services.labeled_dataset import LabeledDataset, LabeledFileGroup, scan_labeled_dataset


HOLDOUT_FORMAT = "FaceAlbumManager.holdout_manifest"


def create_holdout_manifest(
    root: Path,
    output_dir: Path = EXPORT_DIR,
    max_files: int | None = None,
    source_max_files: int | None = None,
    ratio: float = 0.1,
    per_person: int = 2,
    min_files_per_person: int = 2,
    seed: str = "face-album-manager-v1",
) -> dict[str, Any]:
    ensure_project_dirs()
    dataset = scan_labeled_dataset(root, max_files=source_max_files)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_items: list[dict[str, Any]] = []
    label_items: list[dict[str, Any]] = []
    skipped_labels: list[dict[str, Any]] = []
    for group in dataset.groups:
        files = list(group.files)
        if len(files) < max(1, int(min_files_per_person)):
            skipped_labels.append({"label": group.label, "files": len(files), "reason": "too_few_files"})
            label_items.append({"label": group.label, "total_files": len(files), "selected_count": 0, "items": []})
            continue
        target_count = holdout_count(len(files), ratio=ratio, per_person=per_person)
        ranked = sorted(files, key=lambda path: stable_file_score(group.label, path, seed))
        chosen = ranked[:target_count]
        items = [manifest_item(dataset.root, group.label, path) for path in chosen]
        selected_items.extend(items)
        label_items.append(
            {
                "label": group.label,
                "total_files": len(files),
                "selected_count": len(items),
                "items": items,
            }
        )

    pre_limit_selected_files = len(selected_items)
    selected_items, label_items = apply_holdout_file_limit(
        selected_items,
        label_items,
        max_files=max_files,
        seed=seed,
    )
    selected_label_count = sum(1 for item in label_items if int(item.get("selected_count") or 0) > 0)
    manifest = {
        "format": HOLDOUT_FORMAT,
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(dataset.root),
        "config": {
            "max_files": max_files,
            "max_files_applies_to": "selected_holdout_files",
            "source_max_files": source_max_files,
            "ratio": float(ratio),
            "per_person": int(per_person),
            "min_files_per_person": int(min_files_per_person),
            "seed": seed,
        },
        "label_count": dataset.label_count,
        "selected_label_count": selected_label_count,
        "total_supported_files": dataset.supported_files,
        "unsupported_files": dataset.unsupported_files,
        "pre_limit_selected_files": pre_limit_selected_files,
        "selection_limit_applied": bool(max_files and max_files > 0 and pre_limit_selected_files > max_files),
        "selected_files": len(selected_items),
        "skipped_labels": skipped_labels,
        "labels": label_items,
        "items": selected_items,
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = output_dir / f"holdout_{stamp}.json"
    manifest["manifest_path"] = str(path)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def apply_holdout_file_limit(
    selected_items: list[dict[str, Any]],
    label_items: list[dict[str, Any]],
    max_files: int | None,
    seed: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if max_files is None or max_files <= 0 or len(selected_items) <= max_files:
        return selected_items, label_items

    label_order = sorted(
        range(len(label_items)),
        key=lambda index: stable_label_score(str(label_items[index].get("label") or ""), seed),
    )
    queues = {index: list(label_items[index].get("items") or []) for index in label_order}
    selected_by_label: dict[int, list[dict[str, Any]]] = {index: [] for index in label_order}
    limited_items: list[dict[str, Any]] = []

    while len(limited_items) < max_files:
        added = False
        for index in label_order:
            if len(limited_items) >= max_files:
                break
            queue = queues[index]
            if not queue:
                continue
            item = queue.pop(0)
            limited_items.append(item)
            selected_by_label[index].append(item)
            added = True
        if not added:
            break

    limited_label_items: list[dict[str, Any]] = []
    for index, label_item in enumerate(label_items):
        items = selected_by_label.get(index, [])
        updated = dict(label_item)
        updated["pre_limit_selected_count"] = int(label_item.get("selected_count") or 0)
        updated["selected_count"] = len(items)
        updated["items"] = items
        limited_label_items.append(updated)
    return limited_items, limited_label_items


def load_holdout_manifest(path: Path) -> dict[str, Any]:
    manifest_path = path.expanduser().resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if data.get("format") != HOLDOUT_FORMAT:
        raise ValueError(f"not a FaceAlbumManager holdout manifest: {manifest_path}")
    data["manifest_path"] = str(manifest_path)
    return data


def dataset_from_holdout_manifest(path: Path, root: Path | None = None) -> LabeledDataset:
    manifest = load_holdout_manifest(path)
    source_root = (root or Path(str(manifest.get("source_root") or ""))).expanduser().resolve()
    if not source_root.exists() or not source_root.is_dir():
        raise ValueError(f"holdout source root does not exist: {source_root}")
    grouped: dict[str, list[Path]] = {}
    for item in manifest_items(manifest):
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        path_value = Path(str(item.get("path") or ""))
        media_path = path_value if path_value.is_absolute() else source_root / path_value
        grouped.setdefault(label, []).append(media_path)
    groups = [
        LabeledFileGroup(label=label, root=source_root / label, files=sorted(paths, key=lambda item: str(item).lower()))
        for label, paths in sorted(grouped.items(), key=lambda item: item[0].lower())
        if paths
    ]
    if not groups:
        raise ValueError(f"holdout manifest has no media items: {path}")
    return LabeledDataset(
        root=source_root,
        groups=groups,
        supported_files=sum(len(group.files) for group in groups),
        unsupported_files=0,
    )


def holdout_paths_from_manifest(path: Path) -> set[Path]:
    manifest = load_holdout_manifest(path)
    source_root = Path(str(manifest.get("source_root") or "")).expanduser().resolve()
    paths: set[Path] = set()
    for item in manifest_items(manifest):
        path_value = Path(str(item.get("path") or ""))
        media_path = path_value if path_value.is_absolute() else source_root / path_value
        paths.add(media_path.expanduser().resolve())
    return paths


def filter_dataset_excluding_paths(dataset: LabeledDataset, excluded_paths: set[Path]) -> tuple[LabeledDataset, int]:
    if not excluded_paths:
        return dataset, 0
    excluded = {path.expanduser().resolve() for path in excluded_paths}
    groups: list[LabeledFileGroup] = []
    excluded_count = 0
    supported_files = 0
    for group in dataset.groups:
        kept = []
        for path in group.files:
            if path.expanduser().resolve() in excluded:
                excluded_count += 1
            else:
                kept.append(path)
        if kept:
            groups.append(replace(group, files=kept))
            supported_files += len(kept)
    if not groups:
        raise ValueError("holdout exclusion removed every labeled training file")
    return (
        LabeledDataset(
            root=dataset.root,
            groups=groups,
            supported_files=supported_files,
            unsupported_files=dataset.unsupported_files,
        ),
        excluded_count,
    )


def holdout_count(file_count: int, ratio: float, per_person: int) -> int:
    if file_count <= 0:
        return 0
    ratio_count = int(math.ceil(file_count * max(0.0, float(ratio))))
    if per_person > 0:
        target = min(int(per_person), ratio_count if ratio_count > 0 else int(per_person))
    else:
        target = ratio_count
    return max(1, min(file_count - 1 if file_count > 1 else 1, target))


def stable_file_score(label: str, path: Path, seed: str) -> str:
    source = f"{seed}\0{label}\0{str(path).lower()}"
    return hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).hexdigest()


def stable_label_score(label: str, seed: str) -> str:
    source = f"{seed}\0{label}"
    return hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).hexdigest()


def manifest_item(root: Path, label: str, path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "label": label,
        "path": str(path),
        "relative_path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "path_hash": hashlib.sha256(str(path).lower().encode("utf-8", errors="surrogatepass")).hexdigest(),
    }


def manifest_items(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    items = manifest.get("items")
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    flattened: list[dict[str, Any]] = []
    for label in manifest.get("labels", []):
        if not isinstance(label, dict):
            continue
        for item in label.get("items", []):
            if isinstance(item, dict):
                flattened.append(item)
    return flattened
