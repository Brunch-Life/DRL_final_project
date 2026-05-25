#!/bin/bash
# Phase 2: launch all 9 warm-start fine-tune runs (3 songs x 3 seeds), packed 5-wide on 4 GPUs.
# Requires PRETRAINED ckpt path as env var or first positional.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
PRETRAINED=${PRETRAINED:-${1:?PRETRAINED ckpt path required as $1 or env var}}
[ -f "${PRETRAINED}.zip" ] || [ -f "$PRETRAINED" ] || { echo "no such ckpt $PRETRAINED"; exit 1; }

# (song, seed, gpu) — same pattern as Phase 1 Wave 2: GPU 0 holds two of the late jobs.
JOBS=(
  "Stay_1 42 0"
  "Stay_1 123 1"
  "Stay_1 2026 2"
  "Petrunko_3 42 3"
  "Petrunko_3 123 0"
  "Petrunko_3 2026 1"
  "ImagineDragons_1 42 2"
  "ImagineDragons_1 123 3"
  "ImagineDragons_1 2026 0"
)

for spec in "${JOBS[@]}"; do
  read -r SONG SEED GPU <<< "$spec"
  SESSION="ph2_${SONG}_s${SEED}"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[skip] $SESSION already running"
    continue
  fi
  echo "[launch] $SESSION on GPU $GPU"
  tmux new-session -d -s "$SESSION" \
    "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 PRETRAINED='$PRETRAINED' bash $PROJECT_ROOT/scripts/phase2_finetune.sh"
done

echo
tmux ls 2>/dev/null | grep ^ph2_
