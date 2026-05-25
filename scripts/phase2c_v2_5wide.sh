#!/bin/bash
# Phase 2C v2: 9 fine-tunes (3 pretrain budgets × 3 songs × 1 seed), 5-wide waves
# to avoid CPU overload that caused SIGKILL on previous 9-wide attempt.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
CKPT_DIR=$PROJECT_ROOT/runs/phase2/shared_pretrain/sharedPPO-6songs-42-1779185001/ckpts

# (tag, ckpt, song, gpu)  — wave 1 (5 jobs) + wave 2 (4 jobs)
WAVE1=(
  "iter25  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0025  Stay_1            0"
  "iter25  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0025  Petrunko_3        1"
  "iter25  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0025  ImagineDragons_1  2"
  "iter50  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0050  Stay_1            3"
  "iter50  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0050  Petrunko_3        0"
)
WAVE2=(
  "iter50  $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0050  ImagineDragons_1  0"
  "iter100 $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0100  Stay_1            1"
  "iter100 $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0100  Petrunko_3        2"
  "iter100 $CKPT_DIR/sharedPPO-6songs-42-1779185001_iter0100  ImagineDragons_1  3"
)

SEED=42
N_ITERS=50  # 50 fine-tune iters = 410K env steps

launch_wave() {
  local wave_name=$1; shift
  echo "============= $wave_name ============="
  for spec in "$@"; do
    read -r TAG CKPT SONG GPU <<< "$spec"
    SESSION="ph2c_${TAG}_${SONG}"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    echo "[launch] $SESSION on GPU $GPU"
    tmux new-session -d -s "$SESSION" \
      "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 \
       PRETRAINED='$CKPT' TOTAL_ITERS=$N_ITERS \
       RUN_TAG=warm_${TAG} \
       bash $PROJECT_ROOT/scripts/phase2_finetune.sh"
  done
  # wait until all this wave's sessions are gone
  while true; do
    alive=0
    for spec in "$@"; do
      read -r TAG _ SONG _ <<< "$spec"
      tmux has-session -t "ph2c_${TAG}_${SONG}" 2>/dev/null && alive=$((alive+1))
    done
    [ $alive -eq 0 ] && break
    echo "  ... $wave_name: $alive sessions alive ($(date +%H:%M:%S))"
    sleep 60
  done
  echo "$wave_name done."
}

launch_wave "WAVE 1 (5 jobs)" "${WAVE1[@]}"
launch_wave "WAVE 2 (4 jobs)" "${WAVE2[@]}"
echo "ALL PHASE 2C DONE."
