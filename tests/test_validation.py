"""The published benchmarks, as tests: one test per benchmark."""
import pytest

from plygate.validation.benchmarks import ALL
from plygate.validation.runner import collect_results


@pytest.mark.parametrize("make", ALL, ids=lambda f: f.__name__)
def test_benchmark(make):
    bench = make()
    misses = [f"{r.quantity}: reference {r.reference:g}, computed {r.computed:g} "
              f"({r.deviation_pct:+.2f}%)" for r in bench.rows if r.status == "fail"]
    assert not misses, f"{bench.id} ({bench.source}):\n  " + "\n  ".join(misses)
    assert bench.source and bench.url.startswith("https://")


def test_results_document():
    res = collect_results()
    assert res["status"] == "pass"
    assert res["summary"]["values_failed"] == 0
    assert res["summary"]["values_checked"] >= 130
    assert {b["category"] for b in res["benchmarks"]} == {"published", "measured", "limit"}
