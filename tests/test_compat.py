"""The Triton stand-in that lets the vendored solver import off Linux."""
import sys

import pytest

from plygate import _compat


def test_ensure_triton_makes_the_import_work():
    real = _compat.ensure_triton()
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    import triton.language.extra.cuda.libdevice as libdevice  # noqa: F401
    assert real == (not getattr(sys.modules["triton"], "__plygate_standin__", False))


def test_standin_kernels_refuse_to_run():
    if _compat.ensure_triton():
        pytest.skip("real triton is installed")
    import triton

    @triton.jit
    def kernel(x):
        return x

    assert triton.cdiv(10, 4) == 3 and triton.next_power_of_2(5) == 8
    with pytest.raises(_compat.TritonUnavailableError):
        kernel[(1,)](0)
    with pytest.raises(_compat.TritonUnavailableError):
        kernel(0)


def test_vendored_solver_imports():
    pytest.importorskip("torch")
    pytest.importorskip("warp")
    import plygate.engine  # noqa: F401  (installs the stand-in, then imports nedo)
    import nedo  # noqa: F401
