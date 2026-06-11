#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils/env.sh"

"$PYBIN" -m remidi.dp_data.build_augmented_low_level_dataset "$@"

