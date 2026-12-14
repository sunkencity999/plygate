"""Headless before/after frame rendering (PyVista, off-screen).

Set PYVISTA_OFF_SCREEN=true in the environment; the CLI does this before
importing pyvista.  Laminate 'after' frames show the top ply displaced by 20x
its true separation from the bottom ply and coloured by interlayer gap (the
visualization convention from nedo-experiments 004/005).
"""
import os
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
