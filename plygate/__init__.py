"""PlyGate — a go/no-go pre-screen for composite laminate layups.

Two screens, one report format:

* ``plygate screen``  — the design screen.  Classical laminate theory in real
  engineering units: layup design rules, first-ply-failure margins under the
  load cases you give it, and simply supported panel buckling.  Deterministic,
  runs anywhere in milliseconds, and every formula is checked against
  published reference solutions (``plygate validate``).
* ``plygate drape``   — the drape preview.  A pretrained learned optimizer
  (NeDO, vendored under Apache-2.0) runs a gravity drape, then a quasi-static
  L-BFGS polish drives it to an fp32 static fixed point.  Guarded by the
  operating envelope measured in nedo-experiments 002–005.

PlyGate output is a screening report.  It is NEVER FAA certification evidence;
it exists to keep doomed candidates out of the validated-FEA queue.
"""
import sys
from pathlib import Path

__version__ = "0.2.0"

# Make the vendored NeDO package importable as `nedo`.
_VENDOR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

DEFAULT_CHECKPOINT = _VENDOR / "checkpoints" / "2026-12-05.pt"
PACKAGE_ROOT = Path(__file__).resolve().parent
