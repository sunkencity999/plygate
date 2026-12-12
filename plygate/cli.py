"""PlyGate CLI.

    plygate check <config.yaml> --out results/

Exit codes: 0 PASS · 1 FAIL · 2 MARGINAL · 3 OUT_OF_ENVELOPE · 4 ERROR
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

from . import __version__, DEFAULT_CHECKPOINT
from .config import load_spec
from .envelope import evaluate_envelope
from . import certificate as certmod

BANNER = f"PlyGate {__version__} — preview-grade laminate pre-screen (never FAA certification evidence)"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="plygate", description=BANNER)
    sub = parser.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="screen a laminate config and emit a screening report (certificate.json)")
    chk.add_argument("config", type=Path, help="laminate config YAML")
    chk.add_argument("--out", type=Path, default=Path("results"),
                     help="output directory (default: results/)")
    chk.add_argument("--weights", type=Path, default=None,
                     help=f"NeDO checkpoint (default: vendored {DEFAULT_CHECKPOINT.name})")
    chk.add_argument("--no-render", action="store_true",
                     help="skip before/after frame rendering")
    args = parser.parse_args(argv)

    print(BANNER)
    spec = load_spec(args.config)
    out_dir = args.out / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"config: {spec.name}  (plies={spec.plies}, angles={spec.angles_deg}, "
          f"E1/E2={spec.anisotropy_ratio:.0f}:1, bond k={spec.bond_stiffness:g}, "
          f"bending={spec.bending_stiffness:g}, polish={spec.polish})")

    # ---- envelope guard: refuse confidently-wrong answers up front -----------
    env = evaluate_envelope(spec)
    for f in env.findings:
        print(f"  envelope[{f['severity']}] {f['check']}: {f['message']}")
    summary = None
    if env.status == "reject":
        print("verdict: OUT_OF_ENVELOPE — no solve attempted (the solver's answer "
              "could not be trusted here)")
    else:
        for k, v in env.adjustments.items():
            setattr(spec, k, v)
        from .engine import run_check  # deferred: imports torch/warp
        print(f"solving: learned transient ({spec.iterations} it/step)"
              + ("" if spec.polish == "none"
                 else f" -> quasi-static L-BFGS polish @ t={spec.switch_time_s:g}s"))
        summary = run_check(spec, out_dir, weights_path=args.weights)

    cert = certmod.evaluate(spec, env, summary)
    path = certmod.write(cert, out_dir)

    if summary is not None and not args.no_render and summary.get("status") == "complete":
        try:
            from .render import render_frames
            frames = render_frames(out_dir, spec.pin_height_m, spec.plies)
            print("frames: " + ", ".join(str(p) for p in frames))
        except Exception as err:  # rendering must never change the verdict
            print(f"frame rendering failed (verdict unaffected): {err}")

    print(f"\n==== VERDICT: {cert['verdict']} ====")
    for r in cert.get("reasons", []):
        print(f"  - {r}")
    print(f"screening report: {path}")
    return cert["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
