#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local ReMIDI/PianoMime resources.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    root = args.root.resolve()
    checks = {
        "PianoMime repo": root / "external" / "pianomime" / "README.md",
        "PianoMime dataset": root / "resources" / "pianomime_dataset",
        "PianoMime checkpoints": root / "resources" / "pianomime_checkpoints",
        "Public MIDI snippets": root / "resources" / "midi",
    }
    missing = []
    for name, path in checks.items():
        ok = path.exists()
        print(f"[{'ok' if ok else 'missing'}] {name}: {path}")
        if not ok:
            missing.append(name)

    ckpts = [
        "checkpoint_ae.ckpt",
        "checkpoint_high_level.ckpt",
        "checkpoint_low_level.ckpt",
    ]
    for ckpt in ckpts:
        path = root / "resources" / "pianomime_checkpoints" / ckpt
        ok = path.exists()
        print(f"[{'ok' if ok else 'missing'}] {ckpt}: {path}")
        if not ok:
            missing.append(ckpt)

    if missing:
        raise SystemExit("Missing resources: " + ", ".join(missing))


if __name__ == "__main__":
    main()

