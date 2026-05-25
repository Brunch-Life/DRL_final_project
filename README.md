# Multi-Song Residual Warm-Start for Dexterous Piano Playing

THU 2026 Spring Deep Reinforcement Learning · Final Project · Dexterous Piano Track.

This repository contains experiments built on top of [PianoMime](https://github.com/sNiper-Qian/pianomime) (Qian et al., 2024) that investigate two ideas:

1. **Multi-song residual warm-start** — pretrain a single residual PPO policy across multiple songs, then fine-tune per song; compare against the original PianoMime per-song from-scratch baseline.
2. **DP-generated pseudo-demonstration** — for unseen songs that have no human video, use the generalist high-level diffusion policy as an offline pseudo demonstrator and run residual RL refinement against it.

## TL;DR results

| Experiment | What we tested | Outcome |
|---|---|---|
| Phase 1 — Reproduce PianoMime | 3 training songs × 3 seeds × 1M env steps residual PPO + generalist DP on 5 unseen songs | F1 0.69 / 0.72 / 0.75 single-song; mean 0.65 generalist |
| Phase 2 — In-pool warm-start | 6-song pretrain, fine-tune on 3 songs that were in the pretrain pool | Final F1 +2.5–4.3% over scratch; **capability ceiling broken on the hard song**; std=0 across seeds |
| Phase 2C — Pretrain budget scan | Pretrain length 204K / 410K / 819K, 50-iter fine-tune | Sweet-spot at iter100: 17% fewer total steps, 2/3 songs still ≥ scratch |
| Phase 2D — OOD warm-start | Fine-tune on 3 songs whose **stem is NOT in the pretrain pool** | **Negative transfer**: warm-start drops initial F1 by 0.04–0.17, loses 2/3 finals → shared policy memorizes, does not generalize |
| Phase 3 — DP pseudo-demo + residual RL | On 2 unseen test songs, use high-level DP rollout as pseudo demo, run residual PPO | Final F1 +6.3% / +10.7% over generalist DP rollout on both songs |

Detailed write-ups: `results/phaseN/SUMMARY.md`.

## Repository structure

```
.
├── README.md                      # this file
├── 中文版Proposal.md              # original Chinese proposal
├── 想法草稿可行性讨论.md          # feasibility analysis (Chinese)
├── env_lock.txt                   # `pip freeze` snapshot
├── configs/
│   └── songs.yaml                 # frozen song selection
├── pianomime_additions/
│   └── multi_song/                # our additions to the PianoMime repo
│       └── train_shared_residual.py   # the multi-song residual PPO trainer
├── scripts/                       # all launch + aggregation scripts
│   ├── env.sh                     # environment variables (MUJOCO_GL=egl, JAX_PLATFORMS=cpu, ...)
│   ├── phase0_smoke.sh            # 1-min end-to-end pipeline smoke test
│   ├── phase1_*                   # Phase 1: PianoMime baseline reproduction
│   ├── phase2_*                   # Phase 2: in-pool warm-start
│   ├── phase2c_*                  # Phase 2C: pretrain budget scan
│   ├── phase2d_*                  # Phase 2D: out-of-pool warm-start
│   ├── phase3_*                   # Phase 3: DP pseudo-demo + residual RL
│   └── aggregate_phase*.py        # parse logs and produce CSV / plots
└── results/                       # CSVs, learning curves, SUMMARYs per phase
```

Videos, checkpoints, and the PianoMime dataset are intentionally omitted from this repo (regenerate them by running the scripts).

## How to reproduce

### 1. Prerequisites

* Linux + NVIDIA GPU with EGL (any CUDA-capable card; we used A800-80GB but a 24 GB card is plenty — this workload is CPU-bound).
* Python 3.10.
* `apt`: `fluidsynth libfluidsynth-dev portaudio19-dev libportaudio2 libasound2-dev ffmpeg python3.10-venv`.

### 2. Clone PianoMime side-by-side

```bash
mkdir -p ~/dexpiano && cd ~/dexpiano
git clone https://github.com/sNiper-Qian/pianomime.git
git clone <this-repo-url> mscr   # or whatever name
```

### 3. Drop our trainer into the PianoMime tree

```bash
cp -r mscr/pianomime_additions/multi_song pianomime/
```

### 4. Build the venv & install deps

```bash
python3.10 -m venv envs/pianomime
envs/pianomime/bin/pip install -U pip wheel setuptools
envs/pianomime/bin/pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
envs/pianomime/bin/pip install -r pianomime/requirements.txt
envs/pianomime/bin/pip install 'huggingface_hub<0.24' 'numpy<2'
envs/pianomime/bin/pip install 'jax[cuda12]==0.4.23' 'flax==0.7.5' 'orbax-checkpoint==0.4.4'
# Force-pin torch's CUDA libs back after jax installed newer versions:
envs/pianomime/bin/pip install --force-reinstall --no-deps \
  nvidia-cublas-cu12==12.1.3.1 nvidia-cuda-cupti-cu12==12.1.105 \
  nvidia-cuda-runtime-cu12==12.1.105 nvidia-cufft-cu12==11.0.2.54 \
  nvidia-cusolver-cu12==11.4.5.107 nvidia-cusparse-cu12==12.1.0.106
```

(`env_lock.txt` is a reference snapshot of the exact versions we used.)

### 5. Download the PianoMime dataset & checkpoints

Follow the instructions in [pianomime/README.md](https://github.com/sNiper-Qian/pianomime#step-3-download-the-dataset-and-checkpoints) (Google Drive links). Extract `dataset/` into the `pianomime/` root and symlink/copy `checkpoint_ae.ckpt`, `checkpoint_high_level.ckpt`, `checkpoint_low_level.ckpt` into the parent of `pianomime/`.

### 6. Edit the absolute paths in `scripts/env.sh`

The scripts use a few absolute paths under `/mnt/public/chenyinuo/DRL/final_project/`. Edit `scripts/env.sh` to point at your install location.

### 7. Run

```bash
# Smoke test (1 minute, confirms the pipeline works end-to-end)
bash scripts/phase0_smoke.sh

# Phase 1 baseline reproduction (~1 hour wall-clock on 4 GPUs)
bash scripts/phase1_launch_all.sh
bash scripts/phase1_generalist_eval.sh
python scripts/aggregate_phase1.py

# Phase 2 main result (~80 min)
bash scripts/phase2_pretrain_shared.sh
bash scripts/phase2_launch_warmstart_all.sh
python scripts/aggregate_phase2.py

# Phase 2D OOD ablation (~55 min)
bash scripts/phase2d_ood_5wide.sh
python scripts/aggregate_phase2d.py

# Phase 3 pseudo-demo experiment (~50 min)
bash scripts/phase3_pseudo_demo.sh
python scripts/aggregate_phase3.py
```

## Key implementation notes

* **Multi-song trainer** (`pianomime_additions/multi_song/train_shared_residual.py`): zero-modification approach — each SubprocVecEnv worker is bound to a different song via per-worker `args.mimic_task`. PPO sees a rollout-mix automatically.
* **Wave-based scheduler**: 9 concurrent jobs × 16 envs = 144 workers blows up on 56 vCPUs (we hit SIGKILL once). The launchers run in 5-job waves with explicit GPU pinning.
* **Pretrain-budget scan**: we save snapshots every 25 iters during pretrain, so the budget scan re-uses snapshots instead of re-training.
* **Warm-start loads optimizer state** via `PPO.load(...)`; the `total_timesteps` counter carries over from the pretrain so we manually subtract it when accounting fine-tune cost.

## Attribution

* **PianoMime** by Qian, Urain, Zakka, Peters (TUM / TUD / UC Berkeley) — [paper](https://arxiv.org/abs/2407.18178), [code](https://github.com/sNiper-Qian/pianomime).
* **RoboPianist** environment by Zakka et al. — [paper](https://arxiv.org/abs/2304.04150).

This work neither modifies PianoMime's core code nor redistributes its dataset / checkpoints. All of our additions are in `pianomime_additions/` and `scripts/`.

## License

Released under the MIT License (see `LICENSE`).
