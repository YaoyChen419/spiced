#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
# Compatibility shortcut only; all parameters live in the project INI.
exec "${PYTHON:-python}" -m pufferlib.pufferl train puffer_drive --agent fastdsac "$@"
