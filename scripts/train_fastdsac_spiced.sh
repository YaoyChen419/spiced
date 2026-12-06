#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" -m pufferlib.pufferl train puffer_drive \
  --config configs/training.ini --agent fastdsac "$@"
