#!/usr/bin/env python
"""Render one deterministic episode of a trained residual-PPO expert to mp4 (with piano audio).

Env config mirrors phase8 training so the policy sees the exact obs/action it was trained on.
"""
import sys, argparse, shutil
directory = "pianomime"
if directory not in sys.path:
    sys.path.append(directory)
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from utils import get_env
from train_ppo_trick import Args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--mimic-task", required=True)
    ap.add_argument("--environment-name", required=True)
    ap.add_argument("--residual-factor", type=float, default=0.05)
    ap.add_argument("--record-dir", required=True)
    ap.add_argument("--out", required=True, help="final mp4 path to copy the recording to")
    ap.add_argument("--metrics-out", default=None, help="optional metrics text path")
    ap.add_argument("--use-note-trajectory", action="store_true")
    a = ap.parse_args()

    args = Args(
        seed=42,
        environment_name=a.environment_name,
        mimic_task=a.mimic_task,
        n_steps_lookahead=0,
        trim_silence=True,
        gravity_compensation=True,
        control_timestep=0.05,
        disable_fingering_reward=True,
        disable_forearm_reward=True,
        disable_hand_collisions=True,
        frame_stack=4,
        camera_id="piano/back",
        deepmimic=True,
        midi_start_from=0,
        residual_action=True,
        residual_factor=a.residual_factor,
        use_note_trajectory=a.use_note_trajectory,
        rsi=False,
        record_every=1,
    )

    rd = Path(a.record_dir)
    rd.mkdir(parents=True, exist_ok=True)
    env = get_env(args, record_dir=rd)
    model = PPO.load(a.pretrained, env=None)

    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        if done:
            break

    metrics = env.env.get_musical_metrics()
    video = Path(str(env.env.latest_filename))
    print("METRICS:", metrics)
    metrics_out = Path(a.metrics_out) if a.metrics_out else Path(a.out).with_name(Path(a.out).stem + "_metrics.txt")
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w") as fh:
        for key, value in metrics.items():
            fh.write(f"{key}: {value}\n")
    print("METRICS_OUT:", metrics_out)
    print("VIDEO_RAW:", video)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if video.exists():
        shutil.copy(str(video), str(out))
        print("VIDEO_OUT:", out)
    else:
        print("WARN: recorded video not found at", video)


if __name__ == "__main__":
    main()
