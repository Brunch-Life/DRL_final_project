#!/bin/bash
# Phase 2: fine-tune from shared residual checkpoint on a single song.
# Same hyperparams as Phase 1 phase1_single_song.sh, plus --pretrained.
# Outputs go under runs/phase2/warmstart/<song>/seed<N>.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
source "$PROJECT_ROOT/scripts/env.sh"

TASK=${TASK:?TASK required}
SEED=${SEED:-42}
GPU=${GPU:-0}
NUM_ENVS=${NUM_ENVS:-16}
N_STEPS=${N_STEPS:-512}
TOTAL_ITERS=${TOTAL_ITERS:-100}
PRETRAINED=${PRETRAINED:?PRETRAINED ckpt path required (no .zip suffix in SB3 load)}
RUN_TAG=${RUN_TAG:-warmstart}

RUN_DIR=$PROJECT_ROOT/runs/phase2/${RUN_TAG}/${TASK}/seed${SEED}
LOG=$PROJECT_ROOT/logs/phase2_${RUN_TAG}_${TASK}_seed${SEED}.log
mkdir -p "$RUN_DIR" "$REPO/trained_songs/$TASK" "$(dirname "$LOG")"
cd "$REPO"

CUDA_VISIBLE_DEVICES=$GPU \
MUJOCO_EGL_DEVICE_ID=$GPU \
"$PYBIN" single_task/train_ppo.py \
    --root-dir "$RUN_DIR" \
    --warmstart-steps 5000 \
    --max-steps 1000000 \
    --discount 0.99 \
    --trim-silence \
    --gravity-compensation \
    --control-timestep 0.05 \
    --n-steps-lookahead 0 \
    --disable_fingering_reward \
    --disable_hand_collisions \
    --disable_forearm_reward \
    --no-tqdm-bar \
    --eval-episodes 1 \
    --camera-id "piano/back" \
    --midi-start-from 0 \
    --residual-action \
    --frame-stack 4 \
    --num-envs "$NUM_ENVS" \
    --initial-lr 3e-4 \
    --lr-decay-rate 0.999 \
    --n-steps "$N_STEPS" \
    --mimic-task "$TASK" \
    --environment-name "$TASK" \
    --use-note-trajectory \
    --total-iters "$TOTAL_ITERS" \
    --residual-factor 0.03 \
    --deepmimic \
    --seed "$SEED" \
    --pretrained "$PRETRAINED" 2>&1 | tee "$LOG"
