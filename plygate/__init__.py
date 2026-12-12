"""PlyGate — a go/no-go pre-screen for composite laminate layup configurations.

Preview-grade simulation that protects the validated FEA capacity that produces FAA certification evidence.
PlyGate output is NEVER certification evidence.

Engine: the hybrid solver proven in nedo-experiments 005 — a pretrained
learned optimizer (NeDO, vendored under Apache-2.0) runs the dynamic drape
transient, then a quasi-static L-BFGS polish drives the configuration to an
fp32 static fixed point whose residual, interlayer gap, and energy constancy
are certified against the empirically measured thresholds of experiments
002/003/004/005.
"""
import sys
from pathlib import Path

__version__ = "0.1.0"

# Make the vendored NeDO package importable as `nedo`.
_VENDOR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

DEFAULT_CHECKPOINT = _VENDOR / "checkpoints" / "2026-12-05.pt"
