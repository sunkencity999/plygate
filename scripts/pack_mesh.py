#!/usr/bin/env python
"""Pack a drape run's final mesh into one small JSON file for the site's 3D viewer.

    python scripts/pack_mesh.py <run folder> [<output folder>]

Reads positions_after.npy and faces.npy (written by `plygate drape`) and
writes mesh.json.  The bottom ply is stored as 16-bit positions inside its
bounding box (15 micrometres on a 1 m sheet).  The top ply is stored as its
separation vector from the bottom ply, scaled to its own range, so a
0.2 mm interlayer gap keeps four significant figures.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

FORMAT = "plygate-mesh-1"


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def pack(run_dir: Path):
    after = np.load(run_dir / "positions_after.npy").astype(np.float64)
    faces = np.load(run_dir / "faces.npy")
    half = len(faces) // 2
    v = len(after) // 2
    two_plies = (len(after) % 2 == 0 and len(faces) % 2 == 0
                 and np.array_equal(faces[half:], faces[:half] + v))
    if not two_plies:
        v, half = len(after), len(faces)
    if v > 65535:
        raise SystemExit(f"{run_dir}: {v} vertices per ply is more than a 16-bit index holds")
    bottom = after[:v]
    lo, hi = bottom.min(axis=0), bottom.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    out = {
        "format": FORMAT,
        "up_axis": "y",
        "plies": 2 if two_plies else 1,
        "vertices_per_ply": int(v),
        "bottom": {"min": lo.tolist(), "max": hi.tolist(),
                   "u16": b64(np.round((bottom - lo) / span * 65535).astype("<u2"))},
        "faces": {"count": int(half), "u16": b64(faces[:half].astype("<u2"))},
    }
    if two_plies:
        sep = after[v:] - bottom
        scale = float(np.abs(sep).max()) or 1.0
        out["separation"] = {"scale_m": scale,
                             "i16": b64(np.round(sep / scale * 32767).astype("<i2"))}
        out["gap_max_mm"] = float(np.linalg.norm(sep, axis=1).max() * 1000)
    return out


def main(argv):
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    run_dir = Path(argv[1])
    dest = Path(argv[2]) if len(argv) == 3 else run_dir
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "mesh.json").write_text(json.dumps(pack(run_dir), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {dest / 'mesh.json'}")


if __name__ == "__main__":
    main(sys.argv)
