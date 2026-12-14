"""Frame rendering runs in a child process, so a renderer that crashes (VTK on a
machine with no OpenGL ends the process, it does not raise) cannot take the run,
its report or its exit code with it."""
import subprocess

import numpy as np
import pytest

from plygate import render


def snapshot(folder):
    x, z = np.meshgrid(np.linspace(-0.2, 0.2, 5), np.linspace(-0.2, 0.2, 5))
    points = np.column_stack([x.ravel(), np.full(25, 0.5), z.ravel()])
    faces = []
    for i in range(4):
        for j in range(4):
            a = i * 5 + j
            faces += [[a, a + 1, a + 5], [a + 1, a + 6, a + 5]]
    sagged = points.copy()
    sagged[:, 1] -= 0.05 * (1 - (points[:, 0] / 0.2) ** 2)
    np.save(folder / "faces.npy", np.array(faces))
    np.save(folder / "positions_before.npy", points)
    np.save(folder / "positions_after.npy", sagged)


def test_a_crashing_renderer_is_reported_not_fatal(tmp_path, monkeypatch):
    snapshot(tmp_path)
    (tmp_path / "after.png").write_bytes(b"frame of an older run")

    def crash(cmd, **kw):
        (tmp_path / "before.png").write_bytes(b"half")       # died after one frame
        return subprocess.CompletedProcess(cmd, 3221225477, "", "vtkWin32OpenGLRenderWindow: "
                                           "failed to get valid pixel format.\n")
    monkeypatch.setattr(render.subprocess, "run", crash)
    with pytest.raises(render.RenderUnavailable, match="no usable OpenGL.*pixel format"):
        render.render_frames_isolated(tmp_path, 0.5, 1)
    assert not (tmp_path / "before.png").exists() and not (tmp_path / "after.png").exists()


def test_a_renderer_error_in_the_child_is_reported(tmp_path):
    # no snapshot files: the child fails with an ordinary exception
    with pytest.raises(render.RenderUnavailable, match="stopped with code 1"):
        render.render_frames_isolated(tmp_path, 0.5, 1)


def test_a_hung_renderer_is_reported(tmp_path, monkeypatch):
    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(render.subprocess, "run", hang)
    with pytest.raises(render.RenderUnavailable, match="did not finish"):
        render.render_frames_isolated(tmp_path, 0.5, 1, timeout=1)


def test_frames_are_drawn_where_the_machine_can(tmp_path):
    snapshot(tmp_path)
    try:
        frames = render.render_frames_isolated(tmp_path, 0.5, 1)
    except render.RenderUnavailable as err:
        pytest.skip(f"this machine cannot draw off screen: {err}")
    assert [p.name for p in frames] == ["before.png", "after.png"]
    assert all(p.stat().st_size > 2000 for p in frames)
