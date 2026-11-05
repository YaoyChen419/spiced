#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test -d resources/drive/binaries/training
test -d resources/drive/binaries/validation
exec python -m examples.train_bc_policy train \
  --action-type continuous --dynamics delta_local \
  --map-dir resources/drive/binaries/training --num-maps 200
