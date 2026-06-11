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
    parser.add_argument("--residual-factor", type=float, default=0.05)
    return parser.parse_args()


def _latest(paths: list[Path]) -> Path | None:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def _default_resrl_checkpoint(paths, song_name: str) -> Path:
    ckpt_dir = paths.resources_root / "remidi_checkpoints"
    resource_candidates = [
        ckpt_dir / f"PPO-{song_name}_best",
        ckpt_dir / f"PPO-{song_name}_best.zip",
        ckpt_dir / f"{song_name}_resrl_best",
        ckpt_dir / f"{song_name}_resrl_best.zip",
    ]
    resource_candidates.extend(ckpt_dir.glob(f"*{song_name}*_best*"))
    found = _latest(resource_candidates)
    if found is not None:
        return found

    runtime_candidates = list((paths.outputs_root / "runtime" / "resrl" / song_name).glob(
        f"seed*/robopianist_rl/ckpts/PPO-{song_name}-*_best*"
    ))
    fallback = paths.pianomime_root / "robopianist_rl" / "ckpts" / f"PPO-{song_name}_best.zip"
    found = _latest(runtime_candidates + [fallback])
    if found is None:
        raise FileNotFoundError(f"Residual-RL checkpoint not found for {song_name}")
    return found


def _default_dp_checkpoint(paths) -> Path:
    preferred = paths.resources_root / "remidi_checkpoints" / "checkpoint_low_level_remidi.ckpt"
    if preferred.exists():
        return preferred
    candidates = []
    candidates.extend(paths.outputs_root.glob("dp_finetune*/checkpoint_*final.ckpt"))
    candidates.extend(paths.outputs_root.glob("dp_finetune*/checkpoint_*.ckpt"))
    found = _latest(candidates)
    if found is None:
        raise FileNotFoundError("Low-level DP checkpoint not found")
    return found


def _prepare_runtime(paths, policy: str, song_name: str) -> Path:
    runtime_dir = paths.outputs_root / "runtime" / "eval" / policy / song_name
    runtime_dir.mkdir(parents=True, exist_ok=True)
    dataset_target = require_path(
        paths.resources_root / "pianomime_dataset" / "dataset",
        "PianoMime dataset",
    )
    dataset_link = runtime_dir / "dataset"
    if dataset_link.is_symlink():
        if dataset_link.resolve() != dataset_target.resolve():
            dataset_link.unlink()
    elif dataset_link.exists():
        raise RuntimeError(f"Runtime dataset path already exists and is not a symlink: {dataset_link}")
    if not dataset_link.exists():
        dataset_link.symlink_to(dataset_target, target_is_directory=True)

    traj_target = dataset_target / "high_level_trajectories"
    traj_parent = runtime_dir / "pianomime" / "multi_task"
    traj_parent.mkdir(parents=True, exist_ok=True)
    traj_link = traj_parent / "trajectories"
    if traj_link.is_symlink():
        if traj_link.resolve() != traj_target.resolve():
            traj_link.unlink()
    elif traj_link.exists():
        raise RuntimeError(f"Runtime trajectory path already exists and is not a symlink: {traj_link}")
    if not traj_link.exists():
        traj_link.symlink_to(traj_target, target_is_directory=True)
    return runtime_dir


def main() -> None:
    args = parse_args()
    paths = get_paths()
    require_path(paths.pianomime_root / "README.md", "PianoMime checkout")
    out_dir = args.out_dir or (paths.outputs_root / "eval" / args.policy / args.song_name)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = _prepare_runtime(paths, args.policy, args.song_name)

    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if args.policy == "dp":
        ckpt = (args.checkpoint or _default_dp_checkpoint(paths)).resolve()
        cmd = [
            sys.executable,
            str(paths.remidi_root / "remidi" / "eval" / "evaluate_low_level_dp.py"),
            args.song_name,
            str(ckpt),
            str(out_dir),
            str(args.seed),
        ]
    else:
        ckpt = (args.checkpoint or _default_resrl_checkpoint(paths, args.song_name)).resolve()
        video_out = out_dir / f"{args.song_name}_resrl.mp4"
        cmd = [
            sys.executable,
            str(paths.remidi_root / "remidi" / "pianomime_ext" / "single_task" / "render_best.py"),
            "--mimic-task",
            args.song_name,
            "--environment-name",
            args.song_name,
            "--pretrained",
            str(ckpt),
            "--record-dir",
            str(out_dir / "raw"),
            "--out",
            str(video_out),
            "--metrics-out",
            str(out_dir / f"{args.song_name}_resrl_metrics.txt"),
            "--residual-factor",
            str(args.residual_factor),
            "--use-note-trajectory",
        ]
    print(f"Using checkpoint: {ckpt}")
    print(f"Writing outputs to: {out_dir}")
    subprocess.run(cmd, cwd=runtime_dir, env=env, check=True)


if __name__ == "__main__":
    main()

