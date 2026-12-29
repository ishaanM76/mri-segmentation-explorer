#!/bin/bash
# Recreate everything the app needs: downloads (about 95 MB), six GPU predictions, scores, overlays.
# Run ./scripts/setup.sh first. Uses about 650 MB of disk and overwrites the files in outputs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
./scripts/fetch_data.sh
$PY scripts/fetch_cases.py
for c in 457 047 023 427 024 273; do   # one at a time, so timing and memory are not distorted
  $PY scripts/run_inference.py --device mps --case BRATS_$c
done
$PY scripts/evaluate_cases.py
$PY -m pytest
