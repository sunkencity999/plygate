"""Headless before/after frame rendering (PyVista, off-screen).

Set PYVISTA_OFF_SCREEN=true in the environment; the CLI does this before
importing pyvista.  Laminate 'after' frames show the top ply displaced by 20x
its true separation from the bottom ply and coloured by interlayer gap (the
visualization convention from nedo-experiments 004/005).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

GAP_EXAGGERATION = 20.0
GAP_SCALE_MIN_MM = 1.0   # the gap pass bar (drape_report.GAP_PASS_MM)


def _plotter(pv):
    plot = pv.Plotter(window_size=(1100, 850), off_screen=True)
    plot.set_background("#ffffff")
    return plot


def _camera(plot, height):
    center = np.array([0.0, height * 0.65, 0.0])
    plot.camera_position = [center + np.array([1.6, 1.1, 1.6]), center, (0, 1, 0)]
    plot.enable_anti_aliasing("ssaa")


def render_frames(out_dir, height, n_plies):
    """Render before.png / after.png from the saved position snapshots."""
    import pyvista as pv

    out_dir = Path(out_dir)
    faces = np.load(out_dir / "faces.npy")
    before = np.load(out_dir / "positions_before.npy")
    after = np.load(out_dir / "positions_after.npy")
    written = []

    if n_plies == 2:
        V = len(before) // 2
        fb = faces[: len(faces) // 2]
        cells = np.column_stack([np.full(len(fb), 3), fb]).ravel()
        gap_after = np.linalg.norm(after[V:] - after[:V], axis=1) * 1000  # mm
        # One surface only.  v0.1 drew both plies; where the gap is ~0 the two
        # coincident surfaces z-fought and a healthy laminate rendered with
        # black speckle.  The colour scale always spans at least the 1 mm pass
        # bar, so a healthy laminate is pale and colours compare across runs.
        clim = [0.0, max(float(gap_after.max()), GAP_SCALE_MIN_MM)]
        for name, p, gap in (("before", before, None), ("after", after, gap_after)):
            plot = _plotter(pv)
            if gap is None:
                plot.add_mesh(pv.PolyData(p[V:].copy(), cells), color="#c9d6e3",
                              smooth_shading=True, show_edges=False)
            else:
                top = pv.PolyData(p[:V] + (p[V:] - p[:V]) * GAP_EXAGGERATION, cells)
                top["gap_mm"] = gap
                plot.add_mesh(top, scalars="gap_mm", cmap="YlOrRd", clim=clim,
                              smooth_shading=True,
                              scalar_bar_args={"title": f"interlayer gap [mm] "
                                               f"(separation shown x{GAP_EXAGGERATION:g})",
                                               "color": "black"})
            _camera(plot, height)
            path = out_dir / f"{name}.png"
            plot.screenshot(str(path))
            plot.close()
            written.append(path)
    else:
        cells = np.column_stack([np.full(len(faces), 3), faces]).ravel()
        for name, p in (("before", before), ("after", after)):
            plot = _plotter(pv)
            mesh = pv.PolyData(p.copy(), cells)
            mesh["sag_m"] = height - p[:, 1]
            plot.add_mesh(mesh, scalars="sag_m", cmap="viridis",
                          smooth_shading=True,
                          scalar_bar_args={"title": "sag below pins [m]"})
            _camera(plot, height)
            path = out_dir / f"{name}.png"
            plot.screenshot(str(path))
            plot.close()
            written.append(path)
    return written


class RenderUnavailable(RuntimeError):
    """The frames could not be drawn on this machine."""


def render_frames_isolated(out_dir, height, n_plies, timeout=600):
    """Render the frames in a child process and return the files written.

    On a machine with no usable OpenGL (a Windows server with no GPU, for
    example) VTK does not raise a Python exception: it ends the process with an
    access violation.  Drawing in a child keeps that from taking the run, its
    report and its exit code down with it.
    """
    out_dir = Path(out_dir)
    for name in ("before.png", "after.png"):       # never leave frames of an older run
        (out_dir / name).unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "plygate.render", str(out_dir), repr(float(height)),
           str(int(n_plies))]
    env = {**os.environ, "PYVISTA_OFF_SCREEN": "true"}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              env=env, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        raise RenderUnavailable(f"the renderer did not finish in {timeout} s") from None
    written = [out_dir / n for n in ("before.png", "after.png") if (out_dir / n).exists()]
    if proc.returncode != 0 or len(written) < 2:
        for path in written:                        # a half-drawn pair helps nobody
            path.unlink(missing_ok=True)
        lines = [ln for ln in (proc.stderr or "").strip().splitlines() if ln.strip()]
        detail = f": {lines[-1][:200]}" if lines else ""
        raise RenderUnavailable(
            f"the renderer stopped with code {proc.returncode}, which usually means "
            f"this machine has no usable OpenGL{detail}")
    return written


if __name__ == "__main__":
    for _path in render_frames(sys.argv[1], float(sys.argv[2]), int(sys.argv[3])):
        print(_path)
