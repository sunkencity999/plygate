"""Run the benchmark suite and report computed-versus-published."""
import json
import math
from pathlib import Path

from .. import __version__
from ..common import EXIT_CODES, ERROR, PASS, provenance

RESULTS_FILENAME = "validation_results.json"
CATEGORY_TITLES = {
    "published": "Published solutions reproduced",
    "measured": "Compared with laboratory measurements",
    "limit": "Where thin-laminate theory stops (information)",
}


def collect_results() -> dict:
    """Run every benchmark; return a JSON-ready dict."""
    from .benchmarks import ALL
    benchmarks = [make().to_dict() for make in ALL]
    rows = [r for b in benchmarks for r in b["rows"]]
    checked = [r for r in rows if r["status"] != "info"]
    return {
        "plygate_version": __version__,
        "provenance": provenance(None),
        "summary": {
            "benchmarks": len(benchmarks),
            "values_compared": len(rows),
            "values_checked": len(checked),
            "values_passed": sum(r["status"] == "pass" for r in checked),
            "values_failed": sum(r["status"] == "fail" for r in checked),
            "sources": len({b["source"] for b in benchmarks}),
        },
        "status": "fail" if any(r["status"] == "fail" for r in checked) else "pass",
        "benchmarks": benchmarks,
    }


def _fmt(x):
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1e5 or ax < 1e-3:
        return f"{x:.4g}"
    return f"{x:.5g}"


def print_results(results, verbose=True):
    for cat, title in CATEGORY_TITLES.items():
        group = [b for b in results["benchmarks"] if b["category"] == cat]
        if not group:
            continue
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
        for b in group:
            tally = (f"{b['passed']}/{b['checked']} within tolerance"
                     if b["checked"] else "information only")
            print(f"\n[{b['status'].upper():4s}] {b['id']}: {b['title']}  ({tally})")
            if not verbose:
                continue
            print(f"       source: {b['source']}")
            for r in b["rows"]:
                dev = r["deviation_pct"]
                dev_s = f"{dev:+7.2f}%" if math.isfinite(dev) else "    n/a"
                mark = {"pass": "ok ", "fail": "MISS", "info": "   "}[r["status"]]
                print(f"   {mark:4s} {r['quantity'][:62]:62s} ref {_fmt(r['reference']):>10s}  "
                      f"got {_fmt(r['computed']):>10s} {r['unit']:5s} {dev_s}")
    s = results["summary"]
    print(f"\n{s['values_compared']} values compared across {s['benchmarks']} benchmarks; "
          f"{s['values_passed']} of {s['values_checked']} checked values within tolerance, "
          f"{s['values_compared'] - s['values_checked']} reported for information.")
    print("VALIDATION: " + ("PASS" if results["status"] == "pass" else "FAIL"))


def run_validation(out=None, quiet=False, verbose=True) -> int:
    results = collect_results()
    if not quiet:
        print_results(results, verbose=verbose)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / RESULTS_FILENAME
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if not quiet:
            print(f"results: {path}")
    return EXIT_CODES[PASS] if results["status"] == "pass" else EXIT_CODES[ERROR]
