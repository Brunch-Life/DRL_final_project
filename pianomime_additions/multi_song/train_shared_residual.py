"""Shared residual PPO trainer over multiple songs.

Strategy: round-robin assign each SubprocVecEnv worker a distinct song. PPO
collects rollouts from a mix of songs every iter; learnt policy must generalize.

Reuses `single_task/get_env(args)` per worker, only varying `args.mimic_task`.
No edits to PianoMime wrappers needed.

Usage:
    cd repos/pianomime
    PYTHONPATH=.:single_task python multi_song/train_shared_residual.py \
        --root-dir runs/phase2/shared \
        --songs Stay_1 Petrunko_3 ImagineDragons_1 Adieu_0 Hello_1 Coldplay_1 \
        --num-envs 16 --n-steps 512 --total-iters 200 ...
"""
import sys
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass, replace
from copy import copy
import os
import time
import random
import pickle
import shutil

import numpy as np
import torch
import tyro

import logging_callback
import lr_scheduler

from utils import get_env, make_envs

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor


@dataclass(frozen=True)
class Args:
    root_dir: str = "/tmp/robopianist_multisong"
    seed: int = 42
    max_steps: int = 3_000_000  # not used by training loop itself; informational
    warmstart_steps: int = 5_000
    log_interval: int = 1_000
    eval_interval: int = 10_000
    eval_episodes: int = 1
    batch_size: int = 256
    discount: float = 0.99
    tqdm_bar: bool = False
    replay_capacity: int = 1_000_000
    project: str = "robopianist"
    name: str = ""
    mode: str = "disabled"
    songs: Tuple[str, ...] = ("Stay_1", "Petrunko_3", "ImagineDragons_1",
                              "Adieu_0", "Hello_1", "Coldplay_1")
    # The "environment name" used for eval logging. Eval runs on the first song.
    eval_song: str = "Petrunko_3"
    n_steps_lookahead: int = 0
    trim_silence: bool = True
    gravity_compensation: bool = True
    reduced_action_space: bool = False
    control_timestep: float = 0.05
    stretch_factor: float = 1.0
    shift_factor: int = 0
    wrong_press_termination: bool = False
    disable_fingering_reward: bool = True
    disable_forearm_reward: bool = True
    disable_colorization: bool = False
    disable_hand_collisions: bool = True
    primitive_fingertip_collisions: bool = False
    frame_stack: int = 4
    clip: bool = True
    record_dir: Optional[Path] = None
    record_every: int = 1
    record_resolution: Tuple[int, int] = (480, 640)
    camera_id: Optional[str] = "piano/back"
    action_reward_observation: bool = False
    deepmimic: bool = True
    midi_start_from: int = 0
    residual_action: bool = True
    num_envs: int = 16
    pretrained: Optional[Path] = None
    initial_lr: float = 3e-4
    lr_decay_rate: float = 0.999
    residual_factor: float = 0.03
    n_steps: int = 512
    use_note_trajectory: bool = True
    mimic_z_axis: bool = False
    rsi: bool = False
    curriculum: bool = False
    total_iters: int = 200
    # eval frequency: run eval every N PPO iters
    eval_every_iters: int = 5
    # save checkpoint every M iters (besides best)
    save_every_iters: int = 25


def _build_per_worker_args(args: Args, rank: int) -> Args:
    """Round-robin assign a song to this worker rank."""
    song = args.songs[rank % len(args.songs)]
    return replace(args, songs=(song,))  # keep .songs for record but unused after


def _make_env_factory(args: Args, song: str, rank: int):
    """Return a 0-arg callable that SB3 will invoke in the subprocess."""
    # args.mimic_task is consumed by get_env via attribute access.
    worker_args = replace(args)
    object.__setattr__(worker_args, "mimic_task", song)  # bypass frozen
    object.__setattr__(worker_args, "environment_name", song)

    def _init():
        env = get_env(worker_args)
        env = Monitor(env)
        env.reset(seed=args.seed + rank)
        return env
    return _init


def main(args: Args) -> None:
    if args.name:
        run_name = args.name
    else:
        run_name = f"sharedPPO-{len(args.songs)}songs-{args.seed}-{int(time.time())}"

    experiment_dir = Path(args.root_dir) / run_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "config.txt").write_text(repr(args))

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Build vec env with one song per worker (round-robin).
    factories = []
    assignment = []
    for r in range(args.num_envs):
        song = args.songs[r % len(args.songs)]
        assignment.append(song)
        factories.append(_make_env_factory(args, song, r))
    print(f"[multi-song] worker->song assignment:")
    for i, s in enumerate(assignment):
        print(f"  worker {i:2d}  ->  {s}")
    vec_env = SubprocVecEnv(factories, start_method="fork")

    # Eval env: a single in-process env on `eval_song` for periodic scoring.
    eval_args = replace(args)
    object.__setattr__(eval_args, "mimic_task", args.eval_song)
    object.__setattr__(eval_args, "environment_name", args.eval_song)
    object.__setattr__(eval_args, "rsi", False)
    eval_env = get_env(eval_args, record_dir=experiment_dir / "eval")

    lr_inst = lr_scheduler.LR_Scheduler(initial_lr=args.initial_lr,
                                        decay_rate=args.lr_decay_rate)
    policy_kwargs = dict(activation_fn=torch.nn.GELU,
                         net_arch=dict(pi=[1024, 256], vf=[1024, 256]))

    if args.pretrained is not None:
        print(f"[multi-song] loading pretrained from {args.pretrained}")
        custom_objects = {"learning_rate": lr_inst.lr_schedule}
        model = PPO.load(args.pretrained, env=vec_env, custom_objects=custom_objects)
    else:
        model = PPO("MlpPolicy", vec_env,
                    n_epochs=10,
                    n_steps=args.n_steps,
                    batch_size=1024,
                    learning_rate=lr_inst.lr_schedule,
                    policy_kwargs=policy_kwargs,
                    verbose=2,
                    tensorboard_log=str(experiment_dir / "tb"))

    best_f1 = -np.inf
    ckpt_dir = experiment_dir / "ckpts"
    ckpt_dir.mkdir(exist_ok=True)
    try:
        for i in range(args.total_iters):
            t0 = time.time()
            model.learn(total_timesteps=args.n_steps * args.num_envs,
                        progress_bar=args.tqdm_bar,
                        reset_num_timesteps=False,
                        callback=None)
            dt = time.time() - t0

            if (i + 1) % args.eval_every_iters == 0 or i == args.total_iters - 1:
                obs, _ = eval_env.reset()
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, term, trunc, info = eval_env.step(action)
                    if term or trunc:
                        break
                metrics = eval_env.env.get_musical_metrics()
                f1 = metrics["f1"]
                env_steps = (i + 1) * args.n_steps * args.num_envs
                print(f"[iter {i+1:4d}] env_steps={env_steps}  eval[{args.eval_song}].f1={f1:.4f}  iter_time={dt:.1f}s")
                if f1 > best_f1:
                    print(f"  best_f1: {best_f1:.4f} -> {f1:.4f}, saving")
                    best_f1 = f1
                    model.save(str(ckpt_dir / f"{run_name}_best"))
                try:
                    eval_env.env.latest_filename.unlink()
                except Exception:
                    pass

            if (i + 1) % args.save_every_iters == 0:
                model.save(str(ckpt_dir / f"{run_name}_iter{i+1:04d}"))
    except KeyboardInterrupt:
        print("[multi-song] interrupted, saving last")
    finally:
        model.save(str(ckpt_dir / f"{run_name}_final"))
        print(f"[multi-song] saved final to {ckpt_dir / (run_name + '_final')}")


if __name__ == "__main__":
    main(tyro.cli(Args, description=__doc__))
