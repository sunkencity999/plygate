"""Published reference results that PlyGate's design screen is checked against.

`plygate validate` runs every benchmark and prints computed-versus-published
for each number.  See benchmarks.py for the sources.
"""
from .runner import run_validation, collect_results  # noqa: F401
