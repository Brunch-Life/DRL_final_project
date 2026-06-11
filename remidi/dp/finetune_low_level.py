#!/usr/bin/env python3
"""Phase 4 Step 3.2 — DDP training/fine-tuning of LL DP on dataset_ll.zarr.

Launch from repos/pianomime, for example:
  torchrun --standalone --nproc_per_node=4 \
    ../../scripts/phase4_train_ll_ddp.py dataset_ll_phase9_f1ge075_custom4.zarr 200 \
    ../../runs/phase9/ll_dp_finetune \
    --init-ckpt ../checkpoint_low_level.ckpt \
    --norm-stats-dataset dataset_ll.zarr \
    --lr 1e-5

The three positional arguments remain compatible with the original from-scratch script:
  ../../scripts/phase4_train_ll_ddp.py <dataset.zarr> <num_epochs> <out_dir>
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler


def parse_args():
    parser = argparse.ArgumentParser(description="Train or fine-tune PianoMime low-level DP with DDP.")
    parser.add_argument("dataset_path", help="Training dataset zarr path, relative to repos/pianomime or absolute.")
    parser.add_argument("num_epochs", nargs="?", type=int, default=800)
    parser.add_argument("out_dir", nargs="?", type=Path, default=Path("diffusion/ckpts"))
    parser.add_argument("--init-ckpt", type=Path, default=None,
                        help="Optional EMA low-level DP checkpoint to initialize from, e.g. ../checkpoint_low_level.ckpt.")
    parser.add_argument("--norm-stats-dataset", default=None,
                        help="Optional zarr dataset whose min/max stats are used for normalization.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--per-rank-batch-size", type=int, default=64,
                        help="Batch size per DDP rank. Global batch = this value * world_size.")
    parser.add_argument("--run-name-suffix", default=None,
                        help="Optional suffix appended to checkpoint run name.")
    parser.add_argument("--max-train-steps", type=int, default=None,
                        help="Optional smoke-test cap on optimizer steps across all epochs.")
    return parser.parse_args()


def setup():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup():
    dist.destroy_process_group()


def load_init_checkpoint(model, ckpt_path, device):
    state_dict = torch.load(ckpt_path, map_location=device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[len("module."):]: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return len(state_dict)


def main():
    args = parse_args()
    dataset_path = args.dataset_path
    num_epochs = args.num_epochs
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Allow imports from PianoMime's multi_task code while keeping the process cwd
    # in a ReMIDI runtime/output directory.
    repo = Path(os.environ.get("PIANOMIME_ROOT", os.getcwd())).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "multi_task"))

    rank, world_size, local_rank = setup()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}")

    if is_main:
        print(f"[DDP] world_size={world_size}, num_epochs={num_epochs}, dataset={dataset_path}")
        print(f"[DDP] lr={args.lr}, weight_decay={args.weight_decay}, save_every={args.save_every}")
        print(f"[DDP] per_rank_batch_size={args.per_rank_batch_size}")
        if args.max_train_steps is not None:
            print(f"[DDP] max_train_steps={args.max_train_steps}")
        if args.init_ckpt is not None:
            print(f"[DDP] init_ckpt={args.init_ckpt}")
        if args.norm_stats_dataset is not None:
            print(f"[DDP] norm_stats_dataset={args.norm_stats_dataset}")

    from network import ConditionalUnet1D, ConvEncoder
    from dataset import RoboPianistDataset

    # Hyperparams matching PianoMime train_low_level.py.
    pred_horizon = 4
    action_horizon = 4
    obs_horizon = 1
    obs_dim = 404
    action_dim = 46

    # Build dataset. If norm_stats_dataset is set, samples still come from
    # dataset_path, but min/max normalization follows the reference dataset.
    dataset_kwargs = dict(
        dataset_path=dataset_path,
        pred_horizon=pred_horizon,
        obs_horizon=obs_horizon,
        action_horizon=action_horizon,
        normalization=True,
    )
    try:
        dataset = RoboPianistDataset(
            **dataset_kwargs,
            stats_dataset_path=args.norm_stats_dataset,
        )
    except TypeError as exc:
        if "stats_dataset_path" not in str(exc):
            raise
        if is_main and args.norm_stats_dataset is not None:
            print("[DDP] warning: RoboPianistDataset does not support stats_dataset_path; "
                  "using training dataset stats")
        dataset = RoboPianistDataset(**dataset_kwargs)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                  shuffle=True, drop_last=False)
    # Global batch size is per_rank_batch_size * world_size.
    per_rank_bs = args.per_rank_batch_size
    loader = DataLoader(
        dataset, batch_size=per_rank_bs, sampler=sampler,
        num_workers=8, pin_memory=True, persistent_workers=True,
    )

    def create_midi_encoder():
        return ConvEncoder(in_channels=52, mid_channels=64, out_channels=128,
                           horizon=4, noise_fingering=0, noise_ft=0).to(device)

    net = ConditionalUnet1D(
        input_dim=action_dim,
        global_cond_dim=obs_dim * obs_horizon,
        midi_dim=208,
        midi_cond_dim=0,
        midi_encoder=create_midi_encoder,
        freeze_encoder=False,
    ).to(device)

    if args.init_ckpt is not None:
        key_count = load_init_checkpoint(net, args.init_ckpt, device)
        if is_main:
            print(f"[DDP] loaded init checkpoint ({key_count} tensors)")

    net = DDP(net, device_ids=[local_rank], find_unused_parameters=False)

    # EMA must be initialized after optional checkpoint load so the saved model is
    # an EMA of the fine-tuned official weights instead of an average with random init.
    if is_main:
        ema = EMAModel(model=net.module, power=0.75)

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(loader) * num_epochs
    if args.max_train_steps is not None:
        total_steps = max(1, min(total_steps, args.max_train_steps))
    lr_scheduler = get_scheduler(name="cosine", optimizer=optimizer,
                                  num_warmup_steps=0, num_training_steps=total_steps)

    num_diffusion_iters = 100
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=num_diffusion_iters,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )

    run_name = f"DF-LL-{Path(dataset_path).stem}"
    if args.run_name_suffix:
        run_name = f"{run_name}-{args.run_name_suffix}"
    elif args.init_ckpt is not None:
        run_name = f"{run_name}-finetune"
    if is_main:
        print(f"[DDP] run_name={run_name}, len(loader)={len(loader)}, total_steps={total_steps}")

    t_start = time.time()
    global_step = 0
    stop_training = False
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        epoch_loss = []
        for nbatch in loader:
            nobs = nbatch["obs"].to(device, non_blocking=True)
            naction = nbatch["action"].to(device, non_blocking=True)
            batch_size = nobs.shape[0]

            obs_cond = nobs[:, :obs_horizon, :].flatten(start_dim=1)
            noise = torch.randn(naction.shape, device=device)
            timesteps = torch.randint(0, num_diffusion_iters, (batch_size,), device=device).long()
            noisy_actions = noise_scheduler.add_noise(naction, noise, timesteps)
            noise_pred = net(noisy_actions, timesteps, global_cond=obs_cond)
            loss = nn.functional.mse_loss(noise_pred, noise)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()

            if is_main:
                ema.step(net.module)

            global_step += 1
            epoch_loss.append(loss.detach())
            if is_main and args.max_train_steps is not None:
                print(f"[step {global_step:4d}/{args.max_train_steps}] loss={loss.detach().item():.6f}")
                sys.stdout.flush()
            if args.max_train_steps is not None and global_step >= args.max_train_steps:
                stop_training = True
                break

        if not epoch_loss:
            break
        epoch_loss_t = torch.stack(epoch_loss).mean()
        dist.all_reduce(epoch_loss_t, op=dist.ReduceOp.AVG)
        if is_main:
            elapsed = time.time() - t_start
            print(f"[epoch {epoch+1:4d}/{num_epochs}] avg_loss={epoch_loss_t.item():.6f}  elapsed={elapsed:.0f}s")
            sys.stdout.flush()
            if (epoch + 1) % args.save_every == 0 or (epoch + 1) == num_epochs:
                ema_state = ema.averaged_model.state_dict()
                save_path = out_dir / f"checkpoint_{run_name}_epoch{epoch+1:04d}.ckpt"
                torch.save(ema_state, save_path)
                print(f"[ckpt] saved {save_path}")
        if stop_training:
            break

    if is_main:
        ema_state = ema.averaged_model.state_dict()
        save_path = out_dir / f"checkpoint_{run_name}_final.ckpt"
        torch.save(ema_state, save_path)
        print(f"[ckpt] final saved {save_path}")

    cleanup()


if __name__ == "__main__":
    main()
