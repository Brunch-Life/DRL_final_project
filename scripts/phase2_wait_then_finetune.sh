#!/bin/bash
# Wait until phase2 shared pretrain finishes, locate the best checkpoint,
# then auto-launch all 9 warm-start fine-tune jobs.
set -e
PROJECT_ROOT=/mnt/public/chenyinuo/DRL/final_project

echo "[$(date +%H:%M:%S)] waiting for ph2_pretrain to finish..."
while tmux has-session -t ph2_pretrain 2>/dev/null; do sleep 20; done
echo "[$(date +%H:%M:%S)] pretrain finished. locating best ckpt..."

CKPT=$(ls -t $PROJECT_ROOT/runs/phase2/shared_pretrain/sharedPPO-*/ckpts/*_best.zip 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then
  # fall back to final if no best
  CKPT=$(ls -t $PROJECT_ROOT/runs/phase2/shared_pretrain/sharedPPO-*/ckpts/*_final.zip 2>/dev/null | head -1)
fi
if [ -z "$CKPT" ]; then
  echo "[$(date +%H:%M:%S)] FATAL: no checkpoint found under runs/phase2/shared_pretrain/"
  exit 1
fi
# SB3 PPO.load wants path without .zip
CKPT_NOZIP=${CKPT%.zip}
echo "[$(date +%H:%M:%S)] using ckpt: $CKPT_NOZIP"

PRETRAINED=$CKPT_NOZIP bash $PROJECT_ROOT/scripts/phase2_launch_warmstart_all.sh
echo "[$(date +%H:%M:%S)] 9 warm-start fine-tunes launched."
