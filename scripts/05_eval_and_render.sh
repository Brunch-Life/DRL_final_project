#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/utils/env.sh"

"$PYBIN" -m remidi.eval.evaluate "$@"

