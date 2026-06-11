#!/usr/bin/env python3
"""Phase 4 Step 3.3: eval a LL DP ckpt on one song. Adapted from
multi_task/eval_low_level.py so the ckpt path can be passed via CLI.

Usage (from repos/pianomime/):
    python ../../scripts/phase4_eval_ll.py <song> <ll_ckpt_path> <out_dir>
"""
import sys
import os
from pathlib import Path

# Make pianomime imports work: add repo root + multi_task to sys.path
REPO = Path(os.environ.get("PIANOMIME_ROOT", os.getcwd())).resolve()
RESOURCES = Path(os.environ.get("REMIDI_RESOURCE_ROOT", REPO.parent / "resources")).resolve()
DATASET = RESOURCES / "pianomime_dataset" / "dataset"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "multi_task"))

import collections
import time
import numpy as np
import torch
import zarr
from tqdm import tqdm
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from network import ConditionalUnet1D, ConvEncoder, VariationalConvMlpEncoder
from dataset import RoboPianistDataset, read_dataset, unnormalize_data, normalize_data
import goal_auto_encoder.network
from utils import get_diffusion_obs, Args, get_env_ll, get_flattend_obs


def main():
    song = sys.argv[1]
    ll_ckpt = sys.argv[2]
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pred_horizon = 4
    action_horizon = 4
    obs_horizon = 1
    obs_dim = 404
    action_dim = 46

    dataset_path = str(REPO / "dataset_ll.zarr")  # source for stats normalization
    device = torch.device("cuda")
    dataloader, stats = read_dataset(
        pred_horizon=pred_horizon, obs_horizon=obs_horizon,
        action_horizon=action_horizon, dataset_path=dataset_path,
        normalization=True,
    )

    # Goal AE encoder
    ae = goal_auto_encoder.network.Autoencoder(latent_dim=16, cond_dim=64).to(device)
    ae.load_state_dict(torch.load(RESOURCES / "pianomime_checkpoints" / "checkpoint_ae.ckpt", map_location=device))
    encoder = ae.encoder

    # LL DP network (same arch as multi_task/train_low_level.py)
    def create_midi_encoder():
        return ConvEncoder(
            in_channels=52, mid_channels=64, out_channels=128,
            horizon=4, noise_fingering=0, noise_ft=0,
        ).to(device)

    noise_pred_net = ConditionalUnet1D(
        input_dim=action_dim,
        global_cond_dim=obs_dim * obs_horizon,
        midi_dim=208,
        midi_cond_dim=0,
        midi_encoder=create_midi_encoder,
        freeze_encoder=False,
    ).to(device)
    print(f"[eval] seed={seed}")
    print(f"[eval] loading LL ckpt: {ll_ckpt}")
    state_dict = torch.load(ll_ckpt, map_location=device)
    noise_pred_net.load_state_dict(state_dict)

    # Build env from pseudo HL trajectories
    lh = np.load(DATASET / "high_level_trajectories" / f"{song}_left_hand_action_list.npy")
    rh = np.load(DATASET / "high_level_trajectories" / f"{song}_right_hand_action_list.npy")
    max_steps = lh.shape[0]
    env = get_env_ll(
        task_name=song, enable_ik=False, lookahead=10,
        record_dir=str(out_dir), use_fingering_emb=False, use_midi=False,
    )
    timestep = env.reset()
    lh_cur, rh_cur = env.get_fingertip_pos()
    step_idx = 0
    current_fingertip = np.concatenate((lh_cur, rh_cur), axis=0).flatten()

    obs = get_flattend_obs(
        timestep, lookahead=3,
        exclude_keys=["fingering", "prior_action"],
        encoder=encoder, sampling=False,
        concatenate_keys=["goal", "demo"],
    )
    obs_deque = collections.deque([obs] * obs_horizon, maxlen=obs_horizon)

    num_diffusion_iters = 50
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=num_diffusion_iters,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True, prediction_type="epsilon",
    )

    with tqdm(total=max_steps, desc=f"Eval[{song}]") as pbar:
        while not timestep.last():
            B = 1
            nobs = np.stack(obs_deque)
            nobs = normalize_data(nobs, stats["obs"])
            nobs = torch.from_numpy(nobs).to(device, dtype=torch.float32)
            with torch.no_grad():
                obs_cond = nobs.unsqueeze(0).flatten(start_dim=1)
                noisy_action = torch.randn((B, pred_horizon, action_dim), device=device)
                naction = noisy_action
                noise_scheduler.set_timesteps(num_diffusion_iters)
                for k in noise_scheduler.timesteps:
                    noise_pred = noise_pred_net(sample=naction, timestep=k, global_cond=obs_cond)
                    naction = noise_scheduler.step(model_output=noise_pred, timestep=k, sample=naction).prev_sample
            naction = naction.detach().to("cpu").numpy()
            # (B, pred_horizon, action_dim) — take first batch, take action_horizon steps
            naction = naction[0]  # (pred_horizon, action_dim)
            start = obs_horizon - 1
            end = start + action_horizon
            actions_seg = naction[start:end, :]  # (action_horizon, action_dim)
            for i in range(len(actions_seg)):
                actions_seg[i] = unnormalize_data(actions_seg[i], stats["action"])
                a_full = np.append(actions_seg[i], 0.0)  # sustain pedal off
                timestep = env.step(a_full)
                obs = get_flattend_obs(
                    timestep, lookahead=3,
                    exclude_keys=["fingering", "prior_action"],
                    encoder=encoder, sampling=False,
                    concatenate_keys=["goal", "demo"],
                )
                obs_deque.append(obs)
                step_idx += 1
                pbar.update(1)
                if timestep.last():
                    break

    # Read final metrics from env wrappers
    m = env.get_musical_metrics()
    print(f"\nSong: {song}")
    print(f"Precision: {m['precision']}")
    print(f"Recall: {m['recall']}")
    print(f"F1: {m['f1']}")
    # Persist as text in out_dir
    with open(out_dir / f"{song}_metrics.txt", "w") as fh:
        for k, v in m.items():
            fh.write(f"{k}: {v}\n")
    videos = sorted(out_dir.glob("*.mp4"))
    if videos:
        print(f"Video: {videos[-1]}")


if __name__ == "__main__":
    main()
