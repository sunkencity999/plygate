"""Scene builders: single orthotropic ply or bonded two-ply laminate.

Adapted from nedo-experiments 001 (run_sheet.build_sheet) and 003 (laminate.py):
two coincident square sheets bonded by NeDO's StitchEnergy used as a dense
inter-ply cohesive bond (row (i, j, k, r) with r = 0 degenerates to a pure
vertex-vertex zero-rest-length spring).  Plies are built coincident so bond
energy is exactly zero at rest; cloth self-contact is disabled for laminates
(the bond replaces contact as the interface model).

Composition order matters for NeDO's CUDA-graph path and is kept here for
consistency even though PlyGate runs host-path: Stitch(PerFaceOrtho(base)).
"""
import math

import numpy as np
import torch

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import StitchEnergy
from nedo.model import ModelBuilder
from nedo.warp_utils import from_torch

from .ortho_energy import OrthoMembraneEnergy, fiber_frame_dm


class PerFaceThetaOrthoEnergy(OrthoMembraneEnergy):
    """OrthoMembraneEnergy with a per-face ply angle (radians, tensor (F,)).

    fiber_frame_dm broadcasts a per-face theta tensor, so ONE energy term
    covers multiple plies with different fiber angles at zero extra kernel
    cost (nedo-experiments 003)."""

    def __init__(self, base, model, *, e1, e2, nu12, g12, theta_face_rad,
                 fiber_dir_world=(1.0, 0.0, 0.0)):
        super().__init__(base, model, e1=e1, e2=e2, nu12=nu12, g12=g12,
                         fiber_dir_world=fiber_dir_world, theta_ply_deg=0.0)
        self._dm_eff = fiber_frame_dm(model, fiber_dir_world, theta_face_rad).contiguous()
        self._dm_wp = from_torch(self._dm_eff)


def build_sheet(n: int, side: float, height: float, device):
    """Square cloth grid in the xz-plane at y=height, pinned at its 4 corners."""
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    rest_np = np.stack((x, np.full_like(x, height), z), axis=-1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(tri, dtype=torch.long, device=device)
    pin_ids = [0, n - 1, n * (n - 1), n * n - 1]
    pin_mask = torch.zeros(n * n, dtype=torch.bool, device=device)
    pin_mask[pin_ids] = True
    return rest, faces, pin_mask


def build_scene(spec, device):
    """Build the model + energies described by a validated PlyGate spec.

    Returns (model, solver_cfg, pin_targets, theta_face_rad, bond, V) where
    bond is None or (stitch_indices, stitch_ratios, stiffness) and V is the
    per-ply vertex count (None for a single ply).
    """
    n, side, height = spec.mesh_n, spec.side_m, spec.pin_height_m
    rest, faces, pin_mask = build_sheet(n, side, height, device)
    V, F = len(rest), len(faces)

    material = Material(density=spec.density, tri_ke=0.0, tri_ka=0.0,
                        edge_ke=spec.bending_stiffness, friction=0.6)
    physics = PhysicsConfig(dt=spec.dt, gravity=9.81, damping_rate=2.0,
                            body_contact_stiffness=0.0,
                            cloth_contact_stiffness=0.0)
    solver_cfg = SolverConfig(iterations=spec.iterations, cuda_graph=False)

    if spec.plies == 1:
        model = ModelBuilder(rest, faces, pinned=pin_mask).build(
            material, physics, filter_rings=solver_cfg.filter_rings)
        theta = torch.full((F,), math.radians(spec.angles_deg[0]),
                           dtype=rest.dtype, device=device)
        pin_targets = rest[pin_mask].clone()
        return model, solver_cfg, pin_targets, theta, None, None

    # Two coincident plies, 8 pinned corners, dense r=0 vertex-vertex bond.
    rest2 = torch.cat([rest, rest.clone()])
    faces2 = torch.cat([faces, faces + V])
    pin_mask2 = torch.cat([pin_mask, pin_mask])
    pin_targets = rest2[pin_mask2].clone()
    model = ModelBuilder(rest2, faces2, pinned=pin_mask2).build(
        material, physics, filter_rings=solver_cfg.filter_rings)

    theta = torch.full((2 * F,), math.radians(spec.angles_deg[0]),
                       dtype=rest.dtype, device=device)
    theta[F:] = math.radians(spec.angles_deg[1])

    idx = torch.arange(V, device=device)
    k = torch.where(idx + 1 < V, idx + 1, idx - 1)  # r=0 -> k inert, any valid index
    stitch_indices = torch.stack([idx + V, idx, k], dim=1).to(torch.long)
    stitch_ratios = torch.zeros(V, dtype=rest.dtype, device=device)
    bond = (stitch_indices, stitch_ratios, float(spec.bond_stiffness))
    return model, solver_cfg, pin_targets, theta, bond, V


def compose_energy(solver, model, spec, theta, bond, device):
    """solver.energy = Stitch(PerFaceOrtho(base)); StitchEnergy outermost."""
    energy = PerFaceThetaOrthoEnergy(
        solver.energy, model, theta_face_rad=theta,
        e1=spec.e1, e2=spec.e2, nu12=spec.nu12, g12=spec.g12)
    if bond is not None and bond[2] > 0.0:
        empty_ids = torch.empty(0, dtype=torch.long, device=device)
        energy = StitchEnergy(energy, bond[0], bond[1], bond[2], empty_ids, 0.0)
    solver.energy = energy
    return energy


def ply_separation(positions: torch.Tensor, V: int):
    """Inter-ply bond gap statistics: distance between paired vertices (m)."""
    d = (positions[V:] - positions[:V]).norm(dim=-1)
    return float(d.max()), float(d.mean())


def sag_metrics(positions: torch.Tensor, n: int, height: float, V=None):
    """Drape sanity metrics on the (bottom) ply: center sag and edge-sag ratio.

    Edge-sag ratio = (drop of fiber-direction edge midpoint) / (drop of the
    transverse edge midpoint); 1.0 = quasi-isotropic (nedo-experiments 001/003).
    Informational only — never a PASS/FAIL criterion."""
    p = positions[:V] if V else positions
    grid = p.reshape(n, n, 3)
    center = grid[n // 2, n // 2]
    mid_x_edge = grid[n // 2, 0]       # midpoint of an edge running along x
    mid_z_edge = grid[0, n // 2]       # midpoint of an edge running along z
    drop_x = height - float(mid_x_edge[1])
    drop_z = height - float(mid_z_edge[1])
    ratio = drop_x / drop_z if abs(drop_z) > 1e-9 else float("nan")
    return {"center_sag_m": round(height - float(center[1]), 5),
            "edge_sag_ratio": round(ratio, 4)}
