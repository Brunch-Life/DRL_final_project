#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils/env.sh"

usage() {
  cat <<'EOF'
Usage: bash scripts/01b_pkl_to_high_level.sh --song-name SONG [--gpu GPU]

Generate PianoMime high-level fingertip trajectories from an existing note pkl.
Outputs are copied to:
  resources/pianomime_dataset/dataset/high_level_trajectories/<SONG>_{left,right}_hand_action_list.npy
EOF
}

SONG_NAME=""
GPU="${GPU:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --song-name)
      SONG_NAME="${2:?--song-name requires a value}"
      shift 2
      ;;
    --gpu)
      GPU="${2:?--gpu requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$SONG_NAME" ]]; then
  echo "Missing required --song-name" >&2
  usage >&2
  exit 2
fi

DATASET_ROOT="$REMIDI_RESOURCE_ROOT/pianomime_dataset/dataset"
NOTES_PKL="$DATASET_ROOT/notes/${SONG_NAME}.pkl"
HL_OUT_DIR="$DATASET_ROOT/high_level_trajectories"
RUNTIME_ROOT="$REMIDI_OUTPUT_ROOT/runtime/high_level_dp"
RUNTIME_PIANOMIME="$RUNTIME_ROOT/pianomime"
RUNTIME_TRAJ_DIR="$RUNTIME_PIANOMIME/multi_task/trajectories"

if [[ ! -f "$NOTES_PKL" ]]; then
  echo "Missing note pkl: $NOTES_PKL" >&2
  echo "Run scripts/01a_midi_to_resrl_data.sh first." >&2
  exit 1
fi

mkdir -p "$HL_OUT_DIR" "$RUNTIME_ROOT"

# Build a small runtime overlay so PianoMime's script can keep using its
# relative paths without writing generated files into external/pianomime.
if [[ -L "$RUNTIME_PIANOMIME" ]]; then
  unlink "$RUNTIME_PIANOMIME"
elif [[ -e "$RUNTIME_PIANOMIME" && ! -d "$RUNTIME_PIANOMIME" ]]; then
  echo "Unexpected runtime path: $RUNTIME_PIANOMIME" >&2
  exit 1
fi
mkdir -p "$RUNTIME_TRAJ_DIR"
ln -sfn "$DATASET_ROOT" "$RUNTIME_ROOT/dataset"
ln -sfn "$PIANOMIME_ROOT/dataset_hl.zarr" "$RUNTIME_PIANOMIME/dataset_hl.zarr"
ln -sfn "$PIANOMIME_ROOT/goal_auto_encoder" "$RUNTIME_PIANOMIME/goal_auto_encoder"
ln -sfn "$REMIDI_RESOURCE_ROOT/pianomime_checkpoints/checkpoint_ae.ckpt" "$RUNTIME_ROOT/checkpoint_ae.ckpt"
ln -sfn "$REMIDI_RESOURCE_ROOT/pianomime_checkpoints/checkpoint_high_level.ckpt" "$RUNTIME_ROOT/checkpoint_high_level.ckpt"

if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
  export MUJOCO_EGL_DEVICE_ID="$GPU"
fi

(
  cd "$RUNTIME_ROOT"
  "$PYBIN" "$PIANOMIME_ROOT/multi_task/eval_high_level.py" "$SONG_NAME"
)

LEFT_SRC="$RUNTIME_TRAJ_DIR/${SONG_NAME}_left_hand_action_list.npy"
RIGHT_SRC="$RUNTIME_TRAJ_DIR/${SONG_NAME}_right_hand_action_list.npy"
LEFT_DST="$HL_OUT_DIR/${SONG_NAME}_left_hand_action_list.npy"
RIGHT_DST="$HL_OUT_DIR/${SONG_NAME}_right_hand_action_list.npy"

if [[ ! -f "$LEFT_SRC" || ! -f "$RIGHT_SRC" ]]; then
  echo "High-level DP did not produce expected trajectory files for $SONG_NAME" >&2
  exit 1
fi

cp -f "$LEFT_SRC" "$LEFT_DST"
cp -f "$RIGHT_SRC" "$RIGHT_DST"

echo "[ok] high-level trajectories written:"
echo "  $LEFT_DST"
echo "  $RIGHT_DST"
