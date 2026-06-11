#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils/env.sh"

DATASET="${DATASET:-$REMIDI_RESOURCE_ROOT/generated_datasets/dataset_ll_remidi_augmented.zarr}"
NUM_EPOCHS="${NUM_EPOCHS:-200}"
OUT_DIR="${OUT_DIR:-$REMIDI_OUTPUT_ROOT/dp_finetune}"
INIT_CKPT="${INIT_CKPT:-$REMIDI_RESOURCE_ROOT/pianomime_checkpoints/checkpoint_low_level.ckpt}"
NORM_STATS_DATASET="${NORM_STATS_DATASET:-$PIANOMIME_ROOT/dataset_ll.zarr}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
PER_RANK_BS="${PER_RANK_BS:-64}"
LR="${LR:-1e-5}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-}"
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX:-}"
RUNTIME_DIR="$REMIDI_OUTPUT_ROOT/runtime/dp_finetune"
mkdir -p "$RUNTIME_DIR"

extra_args=()
if [[ -n "$MAX_TRAIN_STEPS" ]]; then
  extra_args+=(--max-train-steps "$MAX_TRAIN_STEPS")
fi
if [[ -n "$RUN_NAME_SUFFIX" ]]; then
  extra_args+=(--run-name-suffix "$RUN_NAME_SUFFIX")
fi

cd "$RUNTIME_DIR"
"$PYBIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" \
  "$REMIDI_ROOT/remidi/dp/finetune_low_level.py" \
  "$DATASET" "$NUM_EPOCHS" "$OUT_DIR" \
  --init-ckpt "$INIT_CKPT" \
  --norm-stats-dataset "$NORM_STATS_DATASET" \
  --lr "$LR" \
  --per-rank-batch-size "$PER_RANK_BS" \
  "${extra_args[@]}"

