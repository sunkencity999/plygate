"""Compare a fresh set of example runs with a baseline set.

    python scripts/compare_examples.py <baseline-dir> <new-dir> [--markdown out.md]

Used to check another platform against the committed examples: every verdict
and exit code must match (exit 1 if one does not). The measured values are
printed side by side. Design-screen values are closed-form and should agree to
the printed digits; drape values come from a learned solver in 32-bit floats and
differ in detail between processors, so they are reported and not required.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _min(values):
    values = [v for v in values if v is not None]
    return min(values) if values else None


def key_numbers(report: dict) -> dict:
    checks = report.get("checks") or {}
    if report.get("kind") == "design_screen" or "strength" in checks:
        strength = (checks.get("strength") or {}).get("load_cases") or []
        buckling = (checks.get("buckling") or {}).get("load_cases") or []
        return {
            "min strength margin": _min(c.get("margin_of_safety") for c in strength),
            "min buckling margin": _min(c.get("margin_of_safety") for c in buckling),
        }
    gap = checks.get("interlayer_gap") or {}
    energy = checks.get("energy_constancy") or {}
    probe = checks.get("stability_probe") or {}
    return {
        "gap max mm": gap.get("max_mm"),
        "gap growth mm/s": gap.get("growth_mm_per_s"),
        "elastic drift J": energy.get("elastic_drift_J"),
        "probe recovered": probe.get("recovered"),
        "wall clock s": (report.get("runtime") or {}).get("wallclock_s"),
    }


def fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def compare(baseline: Path, new: Path):
    rows, mismatches = [], []
    names = sorted(p.parent.name for p in baseline.glob("*/screening_report.json"))
    for name in names:
        old = json.loads((baseline / name / "screening_report.json").read_text(encoding="utf-8"))
        path = new / name / "screening_report.json"
        if not path.exists():
            mismatches.append(f"{name}: no report was produced")
            rows.append((name, old["verdict"], "missing", "", ""))
            continue
        got = json.loads(path.read_text(encoding="utf-8"))
        if (old["verdict"], old["exit_code"]) != (got["verdict"], got["exit_code"]):
            mismatches.append(f"{name}: baseline {old['verdict']} ({old['exit_code']}), "
                              f"this run {got['verdict']} ({got['exit_code']})")
        a, b = key_numbers(old), key_numbers(got)
        rows.append((name, old["verdict"], got["verdict"],
                     "; ".join(f"{k} {fmt(v)}" for k, v in a.items() if v is not None),
                     "; ".join(f"{k} {fmt(v)}" for k, v in b.items() if v is not None)))
    platform = ""
    for name in names:
        path = new / name / "screening_report.json"
        if path.exists():
            prov = json.loads(path.read_text(encoding="utf-8")).get("provenance", {})
            platform = f"{prov.get('platform', '?')}, Python {prov.get('python', '?')}, commit {prov.get('git_commit', '?')}"
            break
    return rows, mismatches, platform


def markdown(rows, mismatches, platform) -> str:
    lines = [f"### Example runs on this platform ({platform})", "",
             "| example | baseline verdict | this run | baseline values | this run's values |",
             "|---|---|---|---|---|"]
    lines += [f"| `{n}` | {a} | {b} | {x} | {y} |" for n, a, b, x, y in rows]
    lines += ["", ("**Every verdict and exit code matches the baseline.**" if not mismatches
                   else "**Mismatches:** " + "; ".join(mismatches))]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--markdown", type=Path, help="also append the table to this file")
    args = parser.parse_args(argv)
    rows, mismatches, platform = compare(args.baseline, args.new)
    if not rows:
        print(f"no screening_report.json found under {args.baseline}", file=sys.stderr)
        return 1
    text = markdown(rows, mismatches, platform)
    sys.stdout.buffer.write(text.encode("utf-8"))
    if args.markdown:
        with args.markdown.open("a", encoding="utf-8") as fh:
            fh.write(text)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
