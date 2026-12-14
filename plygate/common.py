"""Shared pieces: verdicts, exit codes, config validation helpers, provenance."""
import functools
import datetime as _dt
import difflib
import hashlib
import json
import math
import platform
import subprocess
import sys
import uuid
from importlib import metadata
from pathlib import Path

from . import PACKAGE_ROOT, __version__

SCHEMA_VERSION = "2.0"
REPORT_FILENAME = "screening_report.json"

PASS, MARGINAL, FAIL = "PASS", "MARGINAL", "FAIL"
OUT_OF_ENVELOPE, ERROR, INVALID_CONFIG = "OUT_OF_ENVELOPE", "ERROR", "INVALID_CONFIG"

# 0-3 are verdicts about the laminate; 4 and 5 are about the run itself, so an
# automation gate can never mistake a crash or a typo for a design FAIL.
EXIT_CODES = {PASS: 0, FAIL: 1, MARGINAL: 2, OUT_OF_ENVELOPE: 3, ERROR: 4,
              INVALID_CONFIG: 5}
# worst-first ordering used when several results are combined (batch runs)
SEVERITY_ORDER = [ERROR, INVALID_CONFIG, FAIL, OUT_OF_ENVELOPE, MARGINAL, PASS]

DISCLAIMER = ("PlyGate is a preview-grade pre-screen that protects the "
              "validated FEA tools and analyst workflows that produce FAA "
              "certification evidence. This screening report is NEVER FAA "
              "certification evidence.")


class ConfigError(ValueError):
    """The config file is malformed, has unknown keys, or holds a value that is
    not a usable number.  Reported as INVALID_CONFIG (exit code 5)."""


def worst(verdicts):
    """The most severe verdict in an iterable (PASS when empty)."""
    seen = set(verdicts)
    for v in SEVERITY_ORDER:
        if v in seen:
            return v
    return PASS


# ---- strict config helpers ---------------------------------------------------
def check_keys(mapping, allowed, where):
    """Reject unknown keys.  A silently ignored typo would screen a different
    laminate from the one the engineer wrote down."""
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ConfigError(f"{where}: expected a mapping of keys, got "
                          f"{type(mapping).__name__}")
    for key in mapping:
        if key not in allowed:
            guess = difflib.get_close_matches(str(key), list(allowed), n=1)
            hint = f" Did you mean '{guess[0]}'?" if guess else ""
            raise ConfigError(f"{where}: unknown key '{key}'.{hint} Allowed keys: "
                              f"{', '.join(sorted(allowed))}.")
    return mapping


def number(value, where, *, minimum=None, maximum=None, exclusive_min=False,
           integer=False):
    """Coerce to a finite number and range-check it.  Accepts numeric strings
    (YAML 1.1 reads `5e-4` as a string)."""
    if isinstance(value, bool) or value is None:
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: expected a number, got {value!r}") from None
    if not math.isfinite(x):
        raise ConfigError(f"{where}: must be a finite number, got {value!r}")
    if integer:
        if x != int(x):
            raise ConfigError(f"{where}: expected a whole number, got {value!r}")
        x = int(x)
    if minimum is not None:
        if exclusive_min and not x > minimum:
            raise ConfigError(f"{where}: must be greater than {minimum:g}, got {x:g}")
        if not exclusive_min and x < minimum:
            raise ConfigError(f"{where}: must be at least {minimum:g}, got {x:g}")
    if maximum is not None and x > maximum:
        raise ConfigError(f"{where}: must be at most {maximum:g}, got {x:g}")
    return x


def read_text_any(path) -> str:
    """Read a text file a person saved, whatever their tool wrote.

    Excel's "CSV" on Windows is in the ANSI code page (cp1252), its "CSV UTF-8"
    carries a byte order mark, and its "Unicode text" is UTF-16.  A degree sign
    in an angle column is a different byte sequence in each.  Order: a byte
    order mark decides; then UTF-8 if the bytes are valid UTF-8; then cp1252.
    """
    data = Path(path).read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def load_yaml(path):
    import yaml
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(read_text_any(path))
    except yaml.YAMLError as err:
        raise ConfigError(f"{path.name}: not valid YAML ({err})") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: the top level must be a mapping of keys")
    return raw


# ---- provenance --------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def _git_commit():
    # one answer per process: a batch or a search stamps many reports
    root = PACKAGE_ROOT.parent
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        commit = out.stdout.strip()
        if out.returncode != 0 or not commit:
            return None
        # "dirty" is about the code that produced the result: changed outputs
        # (examples/, docs/, results/) do not count
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                                "--untracked-files=no", "--", "plygate", "pyproject.toml"],
                               capture_output=True, text=True, timeout=5)
        return commit + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


@functools.lru_cache(maxsize=None)
def _pkg_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def provenance(config_path=None, packages=("numpy", "scipy", "PyYAML")):
    """Who/what/when for a report: enough to reproduce the run and to tell two
    reports apart.  No user names, host names or absolute paths."""
    info = {
        "run_id": uuid.uuid4().hex,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plygate_version": __version__,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "packages": {p: _pkg_version(p) for p in packages},
    }
    if config_path is not None:
        p = Path(config_path)
        info["config_file"] = p.name
        info["config_sha256"] = sha256_file(p)
    return info


def base_report(kind, name, config_dict, config_path=None, packages=("numpy", "scipy", "PyYAML")):
    return {
        "schema_version": SCHEMA_VERSION,
        "report_type": "plygate.screening_report",
        "kind": kind,
        "disclaimer": DISCLAIMER,
        "config_name": name,
        "provenance": provenance(config_path, packages),
        "config": config_dict,
    }


def write_report(report: dict, out_dir) -> Path:
    path = Path(out_dir) / REPORT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return path


def _json_default(obj):
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return obj.name
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def eprint(*args):
    print(*args, file=sys.stderr)
