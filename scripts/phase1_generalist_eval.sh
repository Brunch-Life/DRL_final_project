#!/bin/bash
# Phase 1.3: evaluate PianoMime generalist DP (high-level + low-level) on N unseen songs.
# For each task:
#   1. eval_high_level.py <task>  -> writes pianomime/multi_task/trajectories/<task>_*.npy
#   2. eval_low_level.py  <task>  -> rolls out robot, records video + prints metrics
#
# Both scripts:
#   - must be launched from REPOS_DIR (parent of `pianomime/`)
#   - load checkpoint_*.ckpt from cwd (we symlinked them into REPOS_DIR earlier)
#   - need MUJOCO_GL=egl, JAX_PLATFORMS=cpu (jax must not grab GPU)

set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project
source "$PROJECT_ROOT/scripts/env.sh"

REPOS_DIR=$PROJECT_ROOT/repos
RESULT_DIR=$PROJECT_ROOT/results/phase1/generalist
LOG_DIR=$PROJECT_ROOT/logs
mkdir -p "$RESULT_DIR" "$LOG_DIR"

TASKS=(Alone_1 EyesClosed_1 NoTimeToDie_1 Paradise_1 SomewhereOnlyWeKnow_1)
GPU=${GPU:-0}

# Sanity: checkpoints present
for f in checkpoint_ae.ckpt checkpoint_high_level.ckpt checkpoint_low_level.ckpt; do
  [ -e "$REPOS_DIR/$f" ] || { echo "missing $REPOS_DIR/$f"; exit 1; }
done

cd "$REPOS_DIR"
export CUDA_VISIBLE_DEVICES=$GPU
export MUJOCO_EGL_DEVICE_ID=$GPU

for TASK in "${TASKS[@]}"; do
  HL_LOG=$LOG_DIR/phase1_generalist_hl_${TASK}.log
  LL_LOG=$LOG_DIR/phase1_generalist_ll_${TASK}.log
  TASK_RESULT_DIR=$RESULT_DIR/$TASK
  mkdir -p "$TASK_RESULT_DIR"

  echo
  echo "=== [$TASK] high-level rollout ==="
  "$PYBIN" pianomime/multi_task/eval_high_level.py "$TASK" 2>&1 | tee "$HL_LOG"

  echo "=== [$TASK] low-level rollout ==="
  "$PYBIN" pianomime/multi_task/eval_low_level.py "$TASK" 2>&1 | tee "$LL_LOG"

  # Move any video and trajectory artifacts into per-task result folder
  find "$REPOS_DIR" -maxdepth 2 -name "*.mp4" -newer "$HL_LOG" -exec mv {} "$TASK_RESULT_DIR/" \; 2>/dev/null
  cp -f "pianomime/multi_task/trajectories/${TASK}_left_hand_action_list.npy"  "$TASK_RESULT_DIR/" 2>/dev/null || true
  cp -f "pianomime/multi_task/trajectories/${TASK}_right_hand_action_list.npy" "$TASK_RESULT_DIR/" 2>/dev/null || true
done

echo
echo "=== Done. Logs in $LOG_DIR/phase1_generalist_*.log ==="
echo "=== Videos / trajectories in $RESULT_DIR/<task>/ ==="
