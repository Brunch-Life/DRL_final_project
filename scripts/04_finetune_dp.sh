#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils/env.sh"

DATASET="${DATASET:-dataset_ll_remidi_augmented.zarr}"
NUM_EPOCHS="${NUM_EPOCHS:-200}"
OUT_DIR="${OUT_DIR:-$REMIDI_OUTPUT_ROOT/dp_finetune}"
INIT_CKPT="${INIT_CKPT:-$REMIDI_RESOURCE_ROOT/pianomime_checkpoints/checkpoint_low_level.ckpt}"
NORM_STATS_DATASET="${NORM_STATS_DATASET:-dataset_ll.zarr}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
PER_RANK_BS="${PER_RANK_BS:-64}"
LR="${LR:-1e-5}"

cd "$PIANOMIME_ROOT"
torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" \
  "$REMIDI_ROOT/remidi/dp/finetune_low_level.py" \
  "$DATASET" "$NUM_EPOCHS" "$OUT_DIR" \
  --init-ckpt "$INIT_CKPT" \
  --norm-stats-dataset "$NORM_STATS_DATASET" \
  --lr "$LR" \
  --per-rank-batch-size "$PER_RANK_BS"

