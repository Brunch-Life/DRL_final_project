from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    remidi_root: Path
    pianomime_root: Path
    resources_root: Path
    outputs_root: Path


def get_paths() -> ProjectPaths:
    remidi_root = Path(os.environ.get("REMIDI_ROOT", Path.cwd())).resolve()
    pianomime_root = Path(
        os.environ.get("PIANOMIME_ROOT", remidi_root / "external" / "pianomime")
    ).resolve()
    resources_root = Path(
        os.environ.get("REMIDI_RESOURCE_ROOT", remidi_root / "resources")
    ).resolve()
    outputs_root = Path(
        os.environ.get("REMIDI_OUTPUT_ROOT", remidi_root / "outputs")
    ).resolve()
    return ProjectPaths(remidi_root, pianomime_root, resources_root, outputs_root)


def require_path(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path

