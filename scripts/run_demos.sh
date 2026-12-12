#!/bin/bash
# Run the four PlyGate demo configs on the RTX 5090 and collect example outputs.
set -uo pipefail
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
export PYVISTA_OFF_SCREEN=true
PY=/home/sunkencity999/builds/nedo/.venv/bin/python
REPO=/home/sunkencity999/projects/plygate
cd "$REPO"
mkdir -p "$REPO/results"
for cfg in sane-laminate extreme-anisotropy stiff-bond-transient hybrid-rescue; do
  echo "================ $cfg ================"
  "$PY" -m plygate.cli check "configs/$cfg.yaml" --out "$REPO/results"
  echo "---- exit code: $? ----"
done
