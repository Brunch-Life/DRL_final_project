#!/bin/bash
# Phase 2D: OOD warm-start test.
# 3 OOD songs (stem NOT in pretrain pool): Arcade_1, Hymn_1, GlimpseOfUs_1
# For each: scratch (100 iter) + warm-start from iter100 ckpt (50 iter)
# = 6 jobs total. 5-wide waves.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
CKPT=$PROJECT_ROOT/runs/phase2/shared_pretrain/sharedPPO-6songs-42-1779185001/ckpts/sharedPPO-6songs-42-1779185001_iter0100

SONGS=(Arcade_1 Hymn_1 GlimpseOfUs_1)
SEED=42

WAVE1=(
  # scratch  song              gpu
  "scratch Arcade_1         0"
  "scratch Hymn_1           1"
  "scratch GlimpseOfUs_1    2"
  "warm    Arcade_1         3"
  "warm    Hymn_1           0"
)
WAVE2=(
  "warm    GlimpseOfUs_1    1"
)

launch_wave() {
  local wave_name=$1; shift
  echo "============= $wave_name ============="
  for spec in "$@"; do
    read -r KIND SONG GPU <<< "$spec"
    SESSION="ph2d_${KIND}_${SONG}"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    echo "[launch] $SESSION on GPU $GPU"
    if [ "$KIND" = "scratch" ]; then
      tmux new-session -d -s "$SESSION" \
        "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 \
         TOTAL_ITERS=100 \
         RUN_TAG=ood_scratch \
         bash $PROJECT_ROOT/scripts/phase1_single_song.sh"
    else
      tmux new-session -d -s "$SESSION" \
        "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 \
         PRETRAINED='$CKPT' TOTAL_ITERS=50 \
         RUN_TAG=ood_warm \
         bash $PROJECT_ROOT/scripts/phase2_finetune.sh"
    fi
  done
  while true; do
    alive=0
    for spec in "$@"; do
      read -r KIND SONG _ <<< "$spec"
      tmux has-session -t "ph2d_${KIND}_${SONG}" 2>/dev/null && alive=$((alive+1))
    done
    [ $alive -eq 0 ] && break
    echo "  ... $wave_name: $alive sessions alive ($(date +%H:%M:%S))"
    sleep 60
  done
  echo "$wave_name done."
}

launch_wave "WAVE 1 (5 jobs: 3 scratch + 2 warm)" "${WAVE1[@]}"
launch_wave "WAVE 2 (1 job)" "${WAVE2[@]}"
echo "ALL PHASE 2D DONE."
