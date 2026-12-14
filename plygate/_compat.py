"""Platform compatibility for the vendored NeDO package.

Upstream NeDO imports ``triton`` at module import time (collision hashing,
the fused network path and CUDA-graph capture).  Triton publishes wheels for
Linux only, so on macOS and native Windows ``import nedo`` fails before any
PlyGate code runs.  None of those Triton kernels are reached on PlyGate's
host/CPU path (``cuda_graph`` is off, cloth contact is disabled, and
``FusedOptimizer.supports`` reports unsupported on CPU).

``ensure_triton()`` therefore installs a small stand-in module when the real
package is missing.  The stand-in lets the imports succeed and raises a clear
error if a Triton kernel is ever actually launched, so a missing GPU feature
can never silently produce numbers.  When the real ``triton`` is installed
(Linux + CUDA, the validated path) this function does nothing.
"""
import importlib.util
import sys
import types

_MESSAGE = ("a Triton GPU kernel was launched, but Triton is not installed on "
            "this platform (it ships for Linux only). PlyGate's CPU path should "
            "never reach this; please report the configuration that did.")


class TritonUnavailableError(RuntimeError):
    pass


class _Placeholder:
    """Stands in for anything looked up on ``triton.language`` at import time
    (type annotations such as ``tl.constexpr``)."""

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)  # keep inspect/copy/pickle protocols sane
        return _Placeholder()

    def __call__(self, *args, **kwargs):
        return _Placeholder()


class _Kernel:
    """What ``@triton.jit`` returns without Triton: importable, never runnable."""

    def __init__(self, fn):
        self.__name__ = getattr(fn, "__name__", "triton_kernel")

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            raise TritonUnavailableError(f"{self.__name__}: {_MESSAGE}")
        return launch

    def __call__(self, *args, **kwargs):
        raise TritonUnavailableError(f"{self.__name__}: {_MESSAGE}")


def _jit(fn=None, **kwargs):
    if fn is None:
        return lambda f: _Kernel(f)
    return _Kernel(fn)


def _cdiv(a, b):
    return (a + b - 1) // b


def _next_power_of_2(n):
    n = int(n)
    p = 1
    while p < n:
        p *= 2
    return p


def _module_getattr(attr):
    if attr.startswith("__") and attr.endswith("__"):
        raise AttributeError(attr)  # e.g. __file__, __wrapped__: not placeholders
    return _Placeholder()


def _placeholder_module(name):
    mod = types.ModuleType(name)
    mod.__getattr__ = _module_getattr  # PEP 562 module __getattr__
    mod.__path__ = []  # mark as a package so submodule imports resolve
    return mod


def triton_available() -> bool:
    if "triton" in sys.modules:
        return not getattr(sys.modules["triton"], "__plygate_standin__", False)
    return importlib.util.find_spec("triton") is not None


def ensure_triton() -> bool:
    """Make ``import triton`` succeed.  Returns True when the real package is
    present, False when the stand-in was installed."""
    if triton_available():
        return True
    if "triton" in sys.modules:  # stand-in already installed
        return False
    root = types.ModuleType("triton")
    root.__plygate_standin__ = True
    root.__path__ = []
    root.jit = _jit
    root.cdiv = _cdiv
    root.next_power_of_2 = _next_power_of_2
    sys.modules["triton"] = root
    for name in ("triton.language", "triton.language.extra",
                 "triton.language.extra.cuda",
                 "triton.language.extra.cuda.libdevice"):
        mod = _placeholder_module(name)
        sys.modules[name] = mod
        parent, _, child = name.rpartition(".")
        setattr(sys.modules[parent], child, mod)
    return False
