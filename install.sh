#!/usr/bin/env bash
# PlyGate bootstrap installer — Linux and macOS.
#
# Creates a local virtual environment (.venv) next to this script, installs
# PyTorch matched to your hardware (CUDA wheel when an NVIDIA GPU is present,
# CPU wheel otherwise), installs PlyGate, and runs a smoke test.
#
# Usage:   ./install.sh            # auto-detect GPU vs CPU
#          ./install.sh --cpu      # force the CPU-only torch wheel
#
# Everything stays local: no telemetry, no uploads. Your laminate configs and
# results never leave this machine.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"

say()  { printf '\033[1;36m[plygate]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[plygate]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[plygate]\033[0m %s\n' "$*" >&2; exit 1; }

force_cpu=false
[[ "${1:-}" == "--cpu" ]] && force_cpu=true

# ---- 1. Python 3.10+ --------------------------------------------------------
python=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
            python="$cand"
            break
        fi
    fi
done
[[ -n "$python" ]] || die "Python 3.10+ not found. Install it (e.g. 'sudo apt install python3.12-venv' or 'brew install python@3.12') and re-run."
say "using $("$python" --version) at $(command -v "$python")"

# ---- 2. Pick the torch flavor -----------------------------------------------
# CUDA wheel when nvidia-smi reports a GPU; CPU wheel otherwise (or --cpu).
torch_index=""
if $force_cpu; then
    warn "--cpu requested: installing the CPU-only torch wheel."
    torch_index="https://download.pytorch.org/whl/cpu"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    say "NVIDIA GPU detected: $(nvidia-smi -L | head -1)"
    say "installing torch with CUDA support (default PyPI wheel, bundles CUDA runtime)."
    # The default PyPI linux wheel ships CUDA; no custom index needed.
else
    warn "No NVIDIA GPU detected — installing the CPU-only torch wheel."
    warn "The design screen is unaffected. The drape preview works on CPU (same"
    warn "physics, same thresholds) but is slower: the demo that takes ~9 s on an"
    warn "RTX-class GPU took a measured 17 minutes on a 24-core x86 CPU and about"
    warn "2 minutes on an Apple M4 Max."
    torch_index="https://download.pytorch.org/whl/cpu"
fi

# macOS note: there are no CUDA wheels for macOS; the plain PyPI wheel is CPU
# (+ MPS, which PlyGate does not use).
if [[ "$(uname -s)" == "Darwin" ]]; then
    warn "macOS: the drape preview runs on CPU (no CUDA on macOS). Measured on an"
    warn "Apple M4 Max: about 2 minutes for the full demo. The design screen is"
    warn "unaffected — it runs in milliseconds everywhere."
    torch_index=""   # default PyPI wheel is the right one on macOS
fi

# ---- 3. Virtual environment ---------------------------------------------------
if [[ ! -d .venv ]]; then
    say "creating .venv ..."
    "$python" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip

# ---- 4. Install ----------------------------------------------------------------
say "installing torch (this is the big download) ..."
if [[ -n "$torch_index" ]]; then
    pip install --index-url "$torch_index" torch
else
    pip install torch
fi
say "installing PlyGate + remaining dependencies ..."
pip install .

# ---- 5. Smoke test --------------------------------------------------------------
# A real run of each screen, not just `--help`: v0.1 reported success on
# platforms where every solve then crashed on import.
smoke="$(mktemp -d)"
trap 'rm -rf "$smoke"' EXIT

say "smoke test 1/3: reproduce the published benchmarks (plygate validate)"
plygate validate >/dev/null || die "the validation suite failed — see 'plygate validate' for details."

say "smoke test 2/3: design screen"
plygate screen configs/screen/skin-panel-pass.yaml --out "$smoke" >/dev/null
code=$?
[[ $code -eq 0 ]] || die "design screen smoke test returned exit code $code (expected 0 PASS)."

say "smoke test 3/3: drape preview (small mesh; a minute or so on CPU)"
set +e
plygate drape configs/smoke.yaml --out "$smoke" --no-render >"$smoke/drape.log" 2>&1
code=$?
set -e
# The smoke config is deliberately off the validated mesh, so MARGINAL (2) is
# the expected verdict; 4 or 5 means the solver itself did not run.
if [[ $code -ne 2 && $code -ne 0 ]]; then
    tail -20 "$smoke/drape.log" >&2
    die "drape preview smoke test returned exit code $code (expected 2 MARGINAL)."
fi
say "all smoke tests passed."

cat <<'EOT'

  PlyGate installed. Next steps:

    source .venv/bin/activate
    plygate screen configs/screen/skin-panel-pass.yaml --out results/
    plygate drape  configs/sane-laminate.yaml --out results/

  Exit codes: 0 PASS · 1 FAIL · 2 MARGINAL · 3 OUT_OF_ENVELOPE   (about the laminate)
              4 ERROR · 5 INVALID_CONFIG                         (about the run)
  Each run writes results/<name>/screening_report.json and a readable
  report.html next to it.

  Reminder: PlyGate output is never FAA certification evidence — it is a
  pre-screen that protects validated-FEA capacity.
EOT
