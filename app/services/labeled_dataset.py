from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.services.media_probe import SUPPORTED_EXTENSIONS


@dataclass(slots=True)
class LabeledFileGroup:
    label: str
    root: Path
    files: list[Path] = field(default_factory=list)
    unsupported_files: int = 0


@dataclass(slots=True)
class LabeledDataset:
    root: Path
    groups: list[LabeledFileGroup]
    supported_files: int
    unsupported_files: int

    @property
    def label_count(self) -> int:
        return len(self.groups)


def scan_labeled_dataset(root: Path, max_files: int | None = None) -> LabeledDataset:
    root = root.expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"training root does not exist: {root}")

    groups: list[LabeledFileGroup] = []
    supported_total = 0
    unsupported_total = 0
    remaining = max_files if max_files and max_files > 0 else None
    label_dirs = sorted((item for item in root.iterdir() if item.is_dir()), key=lambda item: item.name.lower())
    for label_dir in label_dirs:
        group = LabeledFileGroup(label=label_dir.name, root=label_dir)
        for path in sorted(label_dir.rglob("*"), key=lambda item: str(item).lower()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                group.unsupported_files += 1
                unsupported_total += 1
                continue
            group.files.append(path)
            supported_total += 1
            if remaining is not None:
                remaining -= 1
                if remaining <= 0:
                    break
        if group.files:
            groups.append(group)
        if remaining is not None and remaining <= 0:
            break
    if not groups:
        raise ValueError(f"no labeled media folders found under {root}")
    return LabeledDataset(root=root, groups=groups, supported_files=supported_total, unsupported_files=unsupported_total)


def limit_labeled_dataset(dataset: LabeledDataset, max_files: int | None = None) -> LabeledDataset:
    if max_files is None or max_files <= 0 or dataset.supported_files <= max_files:
        return dataset

    requested = max(0, int(max_files))
    source_groups = [group for group in dataset.groups if group.files]
    selected: dict[int, list[Path]] = {index: [] for index in range(len(source_groups))}
    if requested < len(source_groups):
        for index in _evenly_spaced_indices(len(source_groups), requested):
            selected[index].append(source_groups[index].files[0])
    else:
        remaining = min(requested, dataset.supported_files)
        offsets = [0 for _ in source_groups]
        while remaining > 0:
            made_progress = False
            for index, group in enumerate(source_groups):
                offset = offsets[index]
                if offset >= len(group.files):
                    continue
                selected[index].append(group.files[offset])
                offsets[index] += 1
                remaining -= 1
                made_progress = True
                if remaining <= 0:
                    break
            if not made_progress:
                break

    groups: list[LabeledFileGroup] = []
    for index, group in enumerate(source_groups):
        files = selected[index]
        if files:
            groups.append(LabeledFileGroup(label=group.label, root=group.root, files=files, unsupported_files=group.unsupported_files))
    if not groups:
        raise ValueError(f"no labeled media folders found under {dataset.root}")
    return LabeledDataset(
        root=dataset.root,
        groups=groups,
        supported_files=sum(len(group.files) for group in groups),
        unsupported_files=sum(group.unsupported_files for group in groups),
    )


def _evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    indices = [round(index * (total - 1) / (count - 1)) for index in range(count)]
    seen: set[int] = set()
    unique: list[int] = []
    for index in indices:
        normalized = max(0, min(total - 1, int(index)))
        if normalized not in seen:
            unique.append(normalized)
            seen.add(normalized)
    if len(unique) < count:
        for index in range(total):
            if index in seen:
                continue
            unique.append(index)
            if len(unique) >= count:
                break
    return sorted(unique)
