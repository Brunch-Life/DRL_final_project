from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from remidi.pianomime_bridge.paths import get_paths, require_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate or render ReMIDI policies.")
    parser.add_argument("--song-name", required=True)
    parser.add_argument("--policy", choices=["resrl", "dp"], default="resrl")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_paths()
    require_path(paths.pianomime_root / "README.md", "PianoMime checkout")
    out_dir = args.out_dir or (paths.outputs_root / "eval" / args.policy / args.song_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if args.policy == "dp":
        ckpt = args.checkpoint or (paths.resources_root / "remidi_checkpoints" / "checkpoint_low_level_remidi.ckpt")
        cmd = [
            sys.executable,
            str(paths.remidi_root / "remidi" / "eval" / "evaluate_low_level_dp.py"),
            args.song_name,
            str(ckpt),
            str(out_dir),
            str(args.seed),
        ]
    else:
        ckpt = args.checkpoint or (
            paths.pianomime_root / "robopianist_rl" / "ckpts" / f"PPO-{args.song_name}_best.zip"
        )
        cmd = [
            sys.executable,
            str(paths.remidi_root / "remidi" / "pianomime_ext" / "single_task" / "eval_ppo.py"),
            "--mimic-task",
            args.song_name,
            "--pretrained",
            str(ckpt),
            "--record-dir",
            str(out_dir),
            "--use-note-trajectory",
            "--residual-action",
            "--deepmimic",
        ]
    subprocess.run(cmd, cwd=paths.pianomime_root, env=env, check=True)


if __name__ == "__main__":
    main()

