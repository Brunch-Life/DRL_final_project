#!/bin/bash
# Phase 1 Wave 2 (packed): all 5 remaining baseline runs at once, 2-per-GPU packing.
# Launch only AFTER Wave 1 finishes; Wave 1 already covered (Stay_1 x 3 seeds, Petrunko_3 seed42).

set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project

# (song, seed, gpu) triples. 5 jobs onto 4 GPUs -> GPU 0 holds two.
JOBS=(
  "Petrunko_3 123 0"
  "Petrunko_3 2026 1"
  "ImagineDragons_1 42 2"
  "ImagineDragons_1 123 3"
  "ImagineDragons_1 2026 0"
)

for spec in "${JOBS[@]}"; do
  read -r SONG SEED GPU <<< "$spec"
  SESSION="ph1_${SONG}_s${SEED}"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[skip] $SESSION already running"
    continue
  fi
  echo "[launch] $SESSION on GPU $GPU"
  tmux new-session -d -s "$SESSION" \
    "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 bash $PROJECT_ROOT/scripts/phase1_single_song.sh"
done

echo
echo "--- live ph1_* sessions ---"
tmux ls 2>/dev/null | grep ^ph1_
