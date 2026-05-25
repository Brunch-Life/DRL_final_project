#!/bin/bash
# Launch all 9 Phase 1 single-song baseline runs across 4 GPUs in waves.
# 3 songs (Stay_1, Petrunko_3, ImagineDragons_1) x 3 seeds (42, 123, 2026).
#
# Hardware: 4x A800 80GB, 56 vCPU. Each PPO run uses ~5GB GPU and 16 worker procs.
# 4 concurrent runs = 64 workers, fits in 56 vCPU with mild oversubscription.
#
# Strategy: launch 4 at once (one per GPU), wait for ALL to finish, then next wave.
# Total wall-clock estimate: 3 waves x ~25 min = ~75 min.

set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project

SONGS=(Stay_1 Petrunko_3 ImagineDragons_1)
SEEDS=(42 123 2026)

# Build a list of (song, seed) jobs in song-major order.
JOBS=()
for SONG in "${SONGS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    JOBS+=("$SONG $SEED")
  done
done

NUM_JOBS=${#JOBS[@]}
WAVE_SIZE=4
echo "Total jobs: $NUM_JOBS, wave size: $WAVE_SIZE"

wave_idx=0
for ((i=0; i<NUM_JOBS; i+=WAVE_SIZE)); do
  wave_idx=$((wave_idx + 1))
  echo
  echo "=================  WAVE $wave_idx  =================="
  PIDS=()
  for ((j=0; j<WAVE_SIZE && i+j<NUM_JOBS; j++)); do
    IFS=' ' read -r SONG SEED <<< "${JOBS[$((i+j))]}"
    GPU=$j
    SESSION="ph1_${SONG}_s${SEED}"
    LOG=$PROJECT_ROOT/logs/phase1_baseline_${SONG}_seed${SEED}.log
    echo "[launch] GPU $GPU  $SONG  seed=$SEED  ->  tmux $SESSION  log=$LOG"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" \
      "TASK=$SONG SEED=$SEED GPU=$GPU NUM_ENVS=16 bash $PROJECT_ROOT/scripts/phase1_single_song.sh"
  done
  # Wait until all sessions in this wave have ended.
  while true; do
    ALIVE=0
    for ((j=0; j<WAVE_SIZE && i+j<NUM_JOBS; j++)); do
      IFS=' ' read -r SONG SEED <<< "${JOBS[$((i+j))]}"
      SESSION="ph1_${SONG}_s${SEED}"
      tmux has-session -t "$SESSION" 2>/dev/null && ALIVE=$((ALIVE+1))
    done
    [ "$ALIVE" -eq 0 ] && break
    echo "  ... wave $wave_idx: $ALIVE sessions alive ($(date +%H:%M:%S))"
    sleep 60
  done
  echo "Wave $wave_idx complete."
done

echo
echo "All Phase 1 runs done."
echo "Logs:   ls $PROJECT_ROOT/logs/phase1_baseline_*.log"
echo "Runs:   ls $PROJECT_ROOT/runs/phase1/baseline/"
