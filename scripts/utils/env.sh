#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REMIDI_ROOT="${REMIDI_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PIANOMIME_ROOT="${PIANOMIME_ROOT:-$REMIDI_ROOT/external/pianomime}"
export REMIDI_RESOURCE_ROOT="${REMIDI_RESOURCE_ROOT:-$REMIDI_ROOT/resources}"
export REMIDI_OUTPUT_ROOT="${REMIDI_OUTPUT_ROOT:-$REMIDI_ROOT/outputs}"
export PYBIN="${PYBIN:-python}"

export REMIDI_PIANOMIME_EXT="$REMIDI_ROOT/remidi/pianomime_ext/single_task"
export PYTHONPATH="$REMIDI_ROOT:$REMIDI_PIANOMIME_EXT:$PIANOMIME_ROOT:$PIANOMIME_ROOT/single_task:$PIANOMIME_ROOT/multi_task:${PYTHONPATH:-}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DIR="${WANDB_DIR:-$REMIDI_OUTPUT_ROOT/wandb}"

mkdir -p "$REMIDI_OUTPUT_ROOT" "$WANDB_DIR"

