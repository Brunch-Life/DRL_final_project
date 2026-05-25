#!/bin/bash
# Phase 3: residual RL with DP-generated pseudo fingertip trajectory as demonstrator.
# 2 unseen test-set songs: NoTimeToDie_1 (high DP baseline), EyesClosed_1 (low DP baseline).
# scratch residual PPO (no warm-start), 100 iter. Demo files are symlinks to DP rollout npys.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project

JOBS=(
  "NoTimeToDie_1   0"
  "EyesClosed_1    1"
)
SEED=42

launch_wave() {
  for spec in "$@"; do
    read -r SONG GPU <<< "$spec"
    SESSION="ph3_${SONG}"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    echo "[launch] $SESSION on GPU $GPU"
    tmux new-session -d -s "$SESSION" \
      "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 \
       TOTAL_ITERS=100 \
       RUN_TAG=phase3_pseudo \
       bash $PROJECT_ROOT/scripts/phase1_single_song.sh"
  done
  while true; do
    alive=0
    for spec in "$@"; do
      read -r SONG _ <<< "$spec"
      tmux has-session -t "ph3_${SONG}" 2>/dev/null && alive=$((alive+1))
    done
    [ $alive -eq 0 ] && break
    echo "  ... phase3: $alive sessions alive ($(date +%H:%M:%S))"
    sleep 60
  done
  echo "Phase 3 done."
}

launch_wave "${JOBS[@]}"
echo "ALL PHASE 3 DONE."
