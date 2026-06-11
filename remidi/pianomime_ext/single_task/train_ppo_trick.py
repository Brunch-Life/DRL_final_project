import sys
directory = 'pianomime'
if directory not in sys.path:
    sys.path.append(directory)
from pathlib import Path
from typing import Optional, Tuple
import tyro
from dataclasses import dataclass, asdict
import wandb
import time
import random
import numpy as np
from tqdm import tqdm
import torch
from copy import copy
from dataclasses import dataclass, replace

import logging_callback
import lr_scheduler

import os
from mujoco_utils import composer_utils
import gymnasium as gym
from utils import get_env, make_envs

from stable_baselines3 import PPO
from wandb.integration.sb3 import WandbCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

import pickle
import shutil


@dataclass(frozen=True)
class Args:
    root_dir: str = "/tmp/robopianist"
    seed: int = 42
    max_steps: int = 1_000_000
    warmstart_steps: int = 5_000
    log_interval: int = 1_000
    eval_interval: int = 10_000
    eval_episodes: int = 1
    batch_size: int = 256
    discount: float = 0.99
    tqdm_bar: bool = False
    replay_capacity: int = 1_000_000
    project: str = "robopianist"
    entity: str = ""
    name: str = ""
    tags: str = ""
    notes: str = ""
    mode: str = "disabled"
    environment_name: str = "RoboPianist-debug-TwinkleTwinkleRousseau-v0"
    n_steps_lookahead: int = 10
    trim_silence: bool = False
    gravity_compensation: bool = False
    reduced_action_space: bool = False
    control_timestep: float = 0.05
    stretch_factor: float = 1.0
    shift_factor: int = 0
    wrong_press_termination: bool = False
    disable_fingering_reward: bool = False
    disable_forearm_reward: bool = False
    disable_colorization: bool = False
    disable_hand_collisions: bool = False
    primitive_fingertip_collisions: bool = False
    frame_stack: int = 1
    clip: bool = True
    record_dir: Optional[Path] = None
    record_every: int = 1
    record_resolution: Tuple[int, int] = (480, 640)
    camera_id: Optional[str | int] = "piano/back"
    action_reward_observation: bool = False
    deepmimic: bool = False
    mimic_task: str = "TwinkleTwinkleRousseau"
    midi_start_from: int = 0    
    residual_action: bool = False
    num_envs: int = 16
    pretrained: Optional[Path] = None
    initial_lr: float = 3e-4
    lr_decay_rate: float = 0.99
    residual_factor: float = 0.02
    n_steps: int = 512
    use_note_trajectory: bool = False
    mimic_z_axis: bool = False
    disable_hand_collisions: bool = True
    rsi: bool = False
    curriculum: bool = False
    total_iters: int = 1000
    # Extensions for Phase 5 analysis
    save_every_iters: int = 100        # save snapshot every N iters (in addition to _best)
    metrics_csv: str = "metrics.csv"   # written under experiment_dir
    # --- Trick 2: residual-scale curriculum ramp (arXiv 2412.13630, w/o stochastic dropout) ---
    residual_ramp_iters: int = 500     # linearly ramp residual scale init->final over this many iters
    residual_scale_init: float = 0.0   # residual scale at iter 0
    residual_scale_final: float = 1.0  # residual scale after ramp
    # --- Trick 3: style (mimic) reward annealing ---
    style_anneal_iters: int = 500      # linearly anneal style weight init->final over this many iters
    style_weight_init: float = 1.0     # style-reward multiplier at iter 0 (1.0 = original)
    style_weight_final: float = 0.3    # style-reward multiplier after annealing
    # --- Trick 4: smooth (recall-first) key-press reward ---
    smooth_key_reward: bool = False    # use _compute_key_press_reward_smooth instead of hard FP term

def prefix_dict(prefix: str, d: dict) -> dict:
    return {f"{prefix}/{k}": v for k, v in d.items()}


def _action_rms(actions: np.ndarray) -> dict:
    """Compute RMS stats over a (T, 47) action array (post-policy.predict, in [-1,1])."""
    a = np.asarray(actions)
    return {
        "rms_overall": float(np.sqrt(np.mean(a ** 2))),
        "rms_hand": float(np.sqrt(np.mean(a[:, :46] ** 2))),
        "rms_sustain": float(np.sqrt(np.mean(a[:, 46] ** 2))),
        "mean_abs_overall": float(np.mean(np.abs(a))),
        "T": int(a.shape[0]),
    }

def main(args: Args) -> None:
    if args.name:
        run_name = args.name
    else:
        run_name = f"PPO-{args.environment_name}-{args.seed}-{time.time()}"

    # Create experiment directory.
    experiment_dir = Path(args.root_dir) / run_name
    experiment_dir.mkdir(parents=True)

    # Seed RNGs.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # wandb.login()

    # wandb.init(
    #     project=args.project,
    #     config=asdict(args),
    #     name=run_name,
    #     sync_tensorboard=True,
    # )
    eval_args = copy(args)
    eval_args = replace(eval_args, rsi=False)
    eval_env = get_env(eval_args, record_dir=experiment_dir / "eval")
    def make_env():
        env = get_env(args)
        return Monitor(env)
    # Parallel environments
    vec_env = SubprocVecEnv([make_envs(make_env, i, args.seed) for i in range(args.num_envs)], start_method="fork")

    lr_scheduler_instance = lr_scheduler.LR_Scheduler(initial_lr=args.initial_lr,
                                                      decay_rate=args.lr_decay_rate,)

    policy_kwargs = dict(activation_fn=torch.nn.GELU,
                     net_arch=dict(pi=[1024, 256], vf=[1024, 256]))
    model = PPO("MlpPolicy",
                vec_env,
                n_epochs=10,
                n_steps=args.n_steps,
                batch_size=1024,
                learning_rate=lr_scheduler_instance.lr_schedule,
                policy_kwargs=policy_kwargs,
                verbose=2,
                tensorboard_log="./robopianist_rl/tensorboard/{}".format(run_name),
                seed=args.seed,
                )
    if args.pretrained is not None:
        # Reload learning rate scheduler
        custom_objects = { 'learning_rate': lr_scheduler_instance.lr_schedule}
        model = PPO.load(args.pretrained, env=vec_env, custom_objects=custom_objects)
    best_f1 = -np.inf

    # ---- Phase 5 extension: metrics CSV + periodic snapshot ----
    import csv as _csv
    metrics_path = experiment_dir / args.metrics_csv
    csv_fields = [
        "iter", "env_steps", "f1", "precision", "recall",
        "rms_overall", "rms_hand", "rms_sustain", "mean_abs_overall",
        "ep_rew_mean",  # SB3 training running mean from ep_info_buffer
        "residual_scale", "style_weight",  # trick curriculum values for this iter
        "is_new_best",
        "wall_seconds",
    ]
    with metrics_path.open("w", newline="") as fh:
        _csv.writer(fh).writerow(csv_fields)
    t_start = time.time()
    ckpt_dir = Path("./robopianist_rl/ckpts")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _ramp(i, n, a, b):
        """Linear ramp from a (at iter 0) to b (at iter >= n)."""
        if n <= 0:
            return b
        frac = min(1.0, max(0.0, i / float(n)))
        return a + (b - a) * frac

    def _apply_curriculum(i):
        rs = _ramp(i, args.residual_ramp_iters, args.residual_scale_init, args.residual_scale_final)
        sw = _ramp(i, args.style_anneal_iters, args.style_weight_init, args.style_weight_final)
        # Push to all SubprocVecEnv workers + the in-process eval env.
        try:
            vec_env.env_method("set_residual_scale", rs)
            vec_env.env_method("set_style_weight", sw)
        except Exception as e:
            print(f"[warn] vec_env curriculum set failed: {e}")
        try:
            eval_env.set_residual_scale(rs)
            eval_env.set_style_weight(sw)
        except Exception as e:
            print(f"[warn] eval_env curriculum set failed: {e}")
        return rs, sw

    try:
        for i in range(args.total_iters):
            # Apply curriculum (residual ramp + style anneal) for THIS iter's rollouts
            cur_residual_scale, cur_style_weight = _apply_curriculum(i)
            # Training
            model.learn(total_timesteps=args.n_steps*args.num_envs,
                        progress_bar=False,
                        reset_num_timesteps=False,
                        callback= None)
            # Evaluation — collect action sequence too for RMS
            obs, _ = eval_env.reset()
            eval_actions = []
            while True:
                action, _state = model.predict(obs, deterministic=True)
                eval_actions.append(np.asarray(action, dtype=np.float32))
                obs, reward, done, _, info = eval_env.step(action)
                if done == True:
                    break
            eval_actions = np.stack(eval_actions) if eval_actions else np.zeros((0, 47), dtype=np.float32)
            rms = _action_rms(eval_actions) if eval_actions.shape[0] > 0 else \
                {"rms_overall": 0, "rms_hand": 0, "rms_sustain": 0, "mean_abs_overall": 0, "T": 0}

            mm = eval_env.env.get_musical_metrics()
            f1 = mm["f1"]
            is_new_best = f1 > best_f1

            # SB3 training running reward mean
            if model.ep_info_buffer is not None and len(model.ep_info_buffer) > 0:
                ep_rew_mean = float(np.mean([e["r"] for e in model.ep_info_buffer]))
            else:
                ep_rew_mean = float("nan")

            env_steps = (i + 1) * args.n_steps * args.num_envs
            wall = time.time() - t_start
            print(f"[iter {i+1:4d}/{args.total_iters}]  env_steps={env_steps}  f1={f1:.4f}  "
                  f"rms_hand={rms['rms_hand']:.4f}  rms_sustain={rms['rms_sustain']:.4f}  "
                  f"res_scale={cur_residual_scale:.3f}  style_w={cur_style_weight:.3f}  "
                  f"ep_rew_mean={ep_rew_mean:.1f}  wall={wall:.0f}s"
                  + ("  *NEW BEST*" if is_new_best else ""))
            sys.stdout.flush()

            with metrics_path.open("a", newline="") as fh:
                _csv.writer(fh).writerow([
                    i + 1, env_steps,
                    f1, mm.get("precision"), mm.get("recall"),
                    rms["rms_overall"], rms["rms_hand"], rms["rms_sustain"], rms["mean_abs_overall"],
                    ep_rew_mean,
                    cur_residual_scale, cur_style_weight,
                    int(is_new_best),
                    wall,
                ])

            if is_new_best:
                print("best_f1:{}->{}".format(best_f1, f1))
                best_f1 = f1
                model.save(str(ckpt_dir / f"{run_name}_best"))

            # Periodic snapshot
            if (i + 1) % args.save_every_iters == 0:
                snap_path = ckpt_dir / f"{run_name}_iter{i+1:04d}"
                model.save(str(snap_path))
                print(f"[snapshot] saved {snap_path}.zip")
                sys.stdout.flush()

            try:
                eval_env.env.latest_filename.unlink()
            except Exception:
                pass
    except KeyboardInterrupt:
        pass

    # model.save("./robopianist_rl/ckpts/{}".format(run_name))

    # Evaluate the trained model
    model = PPO.load("./robopianist_rl/ckpts/{}_best".format(run_name), env=vec_env)

    obs, _ = eval_env.reset()
    actions = []
    rewards = 0
    while True:
        action, _states = model.predict(obs, deterministic=True)
        actions.append(action)
        obs, reward, done, _, info = eval_env.step(action)
        rewards += reward
        if done:
            break
    print(f"Total reward: {rewards}")
    print(eval_env.env.latest_filename)
    print(eval_env.env.get_musical_metrics())
    actions = np.array(actions)
    np.save("./trained_songs/{}/actions_{}".format(args.mimic_task, args.mimic_task), actions)

    del model # remove to demonstrate saving and loading

if __name__ == "__main__":
    main(tyro.cli(Args, description=__doc__))