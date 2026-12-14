"""Stacking-sequence notation -> list of ply angles (degrees).

Convention: the FIRST ply listed is at the bottom surface (z = -h/2); plies
stack upward in the order written.

Supported notation
------------------
    [45/-45/0/90]s        symmetric: mirrored about the midplane
    [0/90]2s              repeat the bracket twice, then mirror
    [0/90]s2              mirror, then repeat twice
    [0_2/±45/90]s         0_2 = two 0-degree plies; ±45 = +45 then -45
    [(0/90)3/45]T         a parenthesised group with a repeat count; T = total
    [0/45/90b]s           'b' marks a mid-ply that is NOT repeated in the mirror
    [0, 45, -45, 90]      a plain YAML list is taken as written (total layup)

`±θ_n` means the pair (+θ/-θ) repeated n times.  `∓` or `-+` gives (-θ/+θ).
"""
import re

from ..common import ConfigError

_PM = ("±", "+-", "+/-")
_MP = ("∓", "-+", "-/+")


def normalize_angle(theta: float) -> float:
    """Map an angle to (-90, 90] degrees (fiber directions are axial)."""
    t = ((float(theta) + 90.0) % 180.0) - 90.0
    return 90.0 if abs(t + 90.0) < 1e-9 else (0.0 if abs(t) < 1e-9 else t)


def _split_top(text, sep="/"):
    """Split on `sep` outside parentheses."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ConfigError(f"layup: unbalanced ')' in '{text}'")
        if ch == sep and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if depth != 0:
        raise ConfigError(f"layup: unbalanced '(' in '{text}'")
    parts.append(cur)
    return parts


def _parse_item(item):
    """One slash-separated item -> (angles, has_midply_flag)."""
    item = item.strip()
    if not item:
        raise ConfigError("layup: empty entry (check for a doubled '/')")
    if item.startswith("("):
        m = re.fullmatch(r"\((.*)\)\s*_?(\d+)?", item)
        if not m:
            raise ConfigError(f"layup: cannot read group '{item}'")
        inner = _parse_items(m.group(1))
        if any(mid for _, mid in inner):
            raise ConfigError("layup: a mid-ply marker 'b' cannot appear inside a group")
        angles = [a for seq, _ in inner for a in seq]
        return angles * int(m.group(2) or 1), False
    sign = None
    for tok in _PM:
        if item.startswith(tok):
            sign, item = "pm", item[len(tok):]
            break
    else:
        for tok in _MP:
            if item.startswith(tok):
                sign, item = "mp", item[len(tok):]
                break
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(b)?\s*(?:_(\d+))?", item)
    if not m:
        raise ConfigError(f"layup: cannot read ply '{item}' — expected an angle "
                          f"such as 45, -45, ±45 or 0_2")
    theta = float(m.group(1))
    mid = bool(m.group(2))
    count = int(m.group(3) or 1)
    if count < 1:
        raise ConfigError(f"layup: repeat count must be at least 1 in '{item}'")
    if sign == "pm":
        seq = [theta, -theta] * count
    elif sign == "mp":
        seq = [-theta, theta] * count
    else:
        seq = [theta] * count
    if mid and (sign or count != 1):
        raise ConfigError(f"layup: mid-ply marker 'b' applies to a single ply, got '{item}'")
    return seq, mid


def _parse_items(text):
    return [_parse_item(p) for p in _split_top(text)]


def parse_layup(spec):
    """Return the full list of ply angles in degrees, bottom to top."""
    if isinstance(spec, (list, tuple)):
        if not spec:
            raise ConfigError("layup: the list is empty")
        out = []
        for i, a in enumerate(spec):
            if isinstance(a, bool) or not isinstance(a, (int, float)):
                raise ConfigError(f"layup[{i}]: expected an angle in degrees, got {a!r}")
            out.append(normalize_angle(a))
        return out
    if not isinstance(spec, str):
        raise ConfigError("layup: expected a notation string such as '[45/-45/0/90]s' "
                          "or a list of angles")
    text = spec.strip().replace(" ", "").replace(",", "/")
    m = re.fullmatch(r"\[(.*)\](\d+)?([sStT])?(\d+)?", text)
    if not m:
        raise ConfigError(f"layup: cannot read '{spec}' — expected brackets with an "
                          f"optional suffix, e.g. '[45/-45/0/90]s' or '[0/90]2s'")
    body, pre, mode, post = m.group(1), m.group(2), m.group(3), m.group(4)
    items = _parse_items(body)
    mids = [i for i, (_, mid) in enumerate(items) if mid]
    symmetric = bool(mode) and mode.lower() == "s"
    if mids:
        if not symmetric or mids != [len(items) - 1]:
            raise ConfigError("layup: the mid-ply marker 'b' is only valid on the last "
                              "ply of a symmetric layup, e.g. '[0/45/90b]s'")
        if pre or post:
            raise ConfigError("layup: a mid-ply marker cannot be combined with a "
                              "repeat count")
    half = [a for seq, _ in items for a in seq]
    half = half * int(pre or 1)
    if symmetric:
        mirror = half[:-1] if mids else half
        full = half + mirror[::-1]
    else:
        full = half
    full = full * int(post or 1)
    if not full:
        raise ConfigError("layup: no plies")
    return [normalize_angle(a) for a in full]


def describe(angles):
    """Compact run-length description, e.g. '45/-45/0_2/90'."""
    out, i = [], 0
    while i < len(angles):
        j = i
        while j + 1 < len(angles) and angles[j + 1] == angles[i]:
            j += 1
        n = j - i + 1
        a = f"{angles[i]:g}"
        out.append(a if n == 1 else f"{a}_{n}")
        i = j + 1
    return "/".join(out)


def is_symmetric(angles):
    n = len(angles)
    return n > 1 and all(abs(angles[i] - angles[n - 1 - i]) < 1e-9 for i in range(n // 2))


def to_notation(angles):
    """A notation string that `parse_layup` reads back to the same plies."""
    angles = [float(a) for a in angles]
    n = len(angles)
    if is_symmetric(angles):
        half = angles[: n // 2]
        if n % 2:
            body = (describe(half) + "/" if half else "") + f"{angles[n // 2]:g}b"
        else:
            body = describe(half)
        return f"[{body}]s"
    return f"[{describe(angles)}]T"
