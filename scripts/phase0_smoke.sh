#!/bin/bash
# Phase 0 smoke test: confirm PianoMime residual PPO can train end-to-end.
# 3 iters x 8 envs x 256 n_steps = 6144 env steps, ~10s on 1 A800.
# Verified: F1 climbs 0.597 -> 0.608 on Petrunko_3 with default residual+IK prior.

set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
source "$PROJECT_ROOT/scripts/env.sh"

TASK=${TASK:-Petrunko_3}
SEED=${SEED:-42}
NUM_ENVS=${NUM_ENVS:-8}
TOTAL_ITERS=${TOTAL_ITERS:-3}
N_STEPS=${N_STEPS:-256}
RUN_DIR=${RUN_DIR:-$PROJECT_ROOT/runs/phase0_smoke}

mkdir -p "$RUN_DIR" "$REPO/trained_songs/$TASK"
cd "$REPO"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
"$PYBIN" single_task/train_ppo.py \
    --root-dir "$RUN_DIR" \
    --warmstart-steps 1000 \
    --max-steps 20000 \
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
    --seed "$SEED"
