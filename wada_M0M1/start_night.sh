#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${TASK_PYTHON:-python}" -u night_run.py --cpus 120 --gpus 0 1 --hours "${NIGHT_HOURS:-8}" --out "${NIGHT_OUT:-night_results}" "$@"
