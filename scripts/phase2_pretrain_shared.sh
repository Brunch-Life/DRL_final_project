#!/bin/bash
# Phase 2: pretrain shared residual policy over 6 songs.
# 200 iters x 16 envs x 512 n_steps = 1.64M env steps (~split across 6 songs => ~270K per song).
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
source "$PROJECT_ROOT/scripts/env.sh"

SEED=${SEED:-42}
GPU=${GPU:-0}
NUM_ENVS=${NUM_ENVS:-16}
N_STEPS=${N_STEPS:-512}
TOTAL_ITERS=${TOTAL_ITERS:-200}
RUN_DIR=${RUN_DIR:-$PROJECT_ROOT/runs/phase2/shared_pretrain}
LOG=$PROJECT_ROOT/logs/phase2_shared_pretrain_seed${SEED}.log

mkdir -p "$RUN_DIR" "$(dirname "$LOG")"
cd "$REPO"

CUDA_VISIBLE_DEVICES=$GPU \
MUJOCO_EGL_DEVICE_ID=$GPU \
"$PYBIN" multi_song/train_shared_residual.py \
  --root-dir "$RUN_DIR" \
  --seed "$SEED" \
  --num-envs "$NUM_ENVS" \
  --n-steps "$N_STEPS" \
  --total-iters "$TOTAL_ITERS" \
  --eval-every-iters 5 \
  --save-every-iters 25 \
  --residual-action \
  --deepmimic \
  --use-note-trajectory \
  --residual-factor 0.03 \
  --frame-stack 4 \
  --initial-lr 3e-4 \
  --lr-decay-rate 0.999 \
  --trim-silence \
  --gravity-compensation \
  --disable-hand-collisions \
  --disable-forearm-reward \
  --disable-fingering-reward \
  --camera-id "piano/back" \
  --songs Stay_1 Petrunko_3 ImagineDragons_1 Adieu_0 Hello_1 Coldplay_1 \
  --eval-song Petrunko_3 2>&1 | tee "$LOG"
