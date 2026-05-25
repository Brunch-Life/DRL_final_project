#!/bin/bash
# Source this before running any PianoMime training/eval command.
# Usage:  source scripts/env.sh

export PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
export REPO=$PROJECT_ROOT/repos/pianomime
export VENV=$PROJECT_ROOT/envs/pianomime
export PYBIN=$VENV/bin/python

export PYTHONPATH=$REPO:$REPO/single_task:$REPO/multi_task:${PYTHONPATH:-}

# Headless MuJoCo rendering on NVIDIA via EGL.
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}

# Keep JAX on CPU so it doesn't fight torch for GPU memory; we only need it for module imports.
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# wandb off by default; flip when running real experiments.
export WANDB_MODE=${WANDB_MODE:-disabled}
export WANDB_DIR=${WANDB_DIR:-$PROJECT_ROOT/logs/wandb}
mkdir -p "$WANDB_DIR"

# PianoMime hard-codes ./trained_songs/<task>/ as a write path at end of train_ppo.py.
# Pre-create on demand inside the launch script.
