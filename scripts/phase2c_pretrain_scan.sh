#!/bin/bash
# Phase 2C: scan pretrain budgets {iter25, iter50, iter100} × 3 songs × 1 seed.
# Tests whether shorter pretrain still gives a useful warm-start
# and (more importantly) whether total cost ratio against scratch reverses.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
CKPT_DIR=$PROJECT_ROOT/runs/phase2/shared_pretrain/sharedPPO-6songs-42-1779185001/ckpts

SONGS=(Stay_1 Petrunko_3 ImagineDragons_1)
SEED=42
N_ITERS=${N_ITERS:-50}    # 50 fine-tune iters = 410K env steps; enough to see steps→F1=0.70

BUDGETS=(
  "iter25  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0025"
  "iter50  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0050"
  "iter100 $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0100"
)

gpu=0
for spec in "${BUDGETS[@]}"; do
  read -r TAG CKPT <<< "$spec"
  for SONG in "${SONGS[@]}"; do
    SESSION="ph2c_${TAG}_${SONG}"
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "[skip] $SESSION already running"
      gpu=$(( (gpu + 1) % 4 ))
      continue
    fi
    echo "[launch] $SESSION on GPU $gpu  ckpt=$(basename "$CKPT")"
    tmux new-session -d -s "$SESSION" \
      "TASK=$SONG SEED=$SEED GPU=$gpu NUM_ENVS=16 \
       PRETRAINED='$CKPT' \
       TOTAL_ITERS=$N_ITERS \
       RUN_TAG=warm_${TAG} \
       bash $PROJECT_ROOT/scripts/phase2_finetune.sh"
    gpu=$(( (gpu + 1) % 4 ))
  done
done

echo
echo "--- live ph2c_* sessions ---"
tmux ls 2>/dev/null | grep ^ph2c_
