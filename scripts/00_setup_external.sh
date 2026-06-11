#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p external
if [ ! -d external/pianomime/.git ]; then
  git clone https://github.com/sNiper-Qian/pianomime.git external/pianomime
else
  echo "[skip] external/pianomime already exists"
fi

echo "Next: download PianoMime dataset/checkpoints. See external/README.md."

