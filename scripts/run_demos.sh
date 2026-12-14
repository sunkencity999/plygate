#!/usr/bin/env bash
# Re-run every example config and refresh the committed outputs under examples/.
#
#   scripts/run_demos.sh                 # uses `plygate` from the active environment
#   PLYGATE_GPU=<uuid> scripts/run_demos.sh   # pin the drape runs to one GPU
#
# The design-screen and zone examples take milliseconds.  The four drape previews take
# about 10 s each on an NVIDIA GPU and a few minutes each on CPU.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(dirname "$here")"
cd "$repo"
[[ -n "${PLYGATE_GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="$PLYGATE_GPU"
export PYVISTA_OFF_SCREEN=true
command -v plygate >/dev/null 2>&1 || { echo "plygate not found: activate the environment first (source .venv/bin/activate)" >&2; exit 4; }

out="$repo/examples"
status=0
for cfg in configs/screen/*.yaml configs/zones/*.yaml configs/zones/*.csv \
           configs/sane-laminate.yaml configs/extreme-anisotropy.yaml \
           configs/stiff-bond-transient.yaml configs/hybrid-rescue.yaml; do
  [[ -f "$cfg" ]] || continue
  echo "================ $cfg ================"
  if [[ "$cfg" == *.csv ]]; then
    plygate zones "$cfg" --out "$out"      # a ply table with zone columns
  else
    plygate check "$cfg" --out "$out"
  fi
  code=$?
  echo "---- exit code: $code ----"
  # 4 (ERROR) and 5 (INVALID_CONFIG) mean the run itself broke
  [[ $code -ge 4 ]] && status=$code
done
# keep the committed examples small: pack each final mesh into one compact file
# for the site's 3D viewer, then drop the raw position dumps
for dump in "$out"/*/positions_after.npy; do
  [[ -f "$dump" ]] || continue
  python "$here/pack_mesh.py" "$(dirname "$dump")" || status=4
done
find "$out" -name '*.npy' -delete
exit $status
