from __future__ import annotations

import os
import sys
from pathlib import Path

from .paths import get_paths, require_path


def configure_imports() -> Path:
    paths = get_paths()
    require_path(paths.pianomime_root, "PianoMime root")
    overlay = paths.remidi_root / "remidi" / "pianomime_ext" / "single_task"
    entries = [
        overlay,
        paths.pianomime_root,
        paths.pianomime_root / "single_task",
        paths.pianomime_root / "multi_task",
    ]
    for entry in reversed(entries):
        s = str(entry)
        if s not in sys.path:
            sys.path.insert(0, s)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    return paths.pianomime_root

