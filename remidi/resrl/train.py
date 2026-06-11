from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from remidi.pianomime_bridge.paths import get_paths, require_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ReMIDI residual-RL expert.")
    parser.add_argument("--song-name", required=True)
    parser.add_argument("--reward-preset", default="remidi_smooth", choices=["baseline", "remidi_smooth"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--total-iters", type=int, default=2000)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--residual-factor", type=float, default=0.05)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--extra-arg", action="append", default=[], help="Forward one extra CLI argument to train_ppo_trick.py.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_paths()
    require_path(paths.pianomime_root / "README.md", "PianoMime checkout")

    run_dir = paths.outputs_root / "resrl" / args.song_name / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    runtime_dir = paths.outputs_root / "runtime" / "resrl" / args.song_name / f"seed{args.seed}"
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

    trained_song_dir = runtime_dir / "trained_songs" / args.song_name
    trained_song_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(paths.remidi_root / "remidi" / "pianomime_ext" / "single_task" / "train_ppo_trick.py"),
        "--root-dir", str(run_dir),
        "--warmstart-steps", "5000",
        "--max-steps", "1000000",
        "--discount", "0.99",
        "--trim-silence",
        "--gravity-compensation",
        "--control-timestep", "0.05",
        "--n-steps-lookahead", "0",
        "--disable_fingering_reward",
        "--disable_hand_collisions",
        "--disable_forearm_reward",
        "--no-tqdm-bar",
        "--eval-episodes", "1",
        "--camera-id", "piano/back",
        "--midi-start-from", "0",
        "--residual-action",
        "--frame-stack", "4",
        "--num-envs", str(args.num_envs),
        "--initial-lr", "3e-4",
        "--lr-decay-rate", "0.999",
        "--n-steps", str(args.n_steps),
        "--mimic-task", args.song_name,
        "--environment-name", args.song_name,
        "--use-note-trajectory",
        "--total-iters", str(args.total_iters),
        "--residual-factor", str(args.residual_factor),
        "--deepmimic",
        "--seed", str(args.seed),
        "--save-every-iters", "100",
    ]
    if args.reward_preset == "remidi_smooth":
        cmd.extend([
            "--smooth-key-reward",
            "--residual-ramp-iters", "0",
            "--residual-scale-init", "1.0",
            "--residual-scale-final", "1.0",
            "--style-anneal-iters", "500",
            "--style-weight-init", "1.0",
            "--style-weight-final", "0.3",
        ])
    cmd.extend(args.extra_arg)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
        env["MUJOCO_EGL_DEVICE_ID"] = args.gpu

    subprocess.run(cmd, cwd=runtime_dir, env=env, check=True)


if __name__ == "__main__":
    main()

