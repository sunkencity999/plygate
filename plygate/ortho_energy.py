"""Orthotropic St. Venant-Kirchhoff membrane energy as a pluggable NeDO Warp energy.

Follows the repo's TetEnergy wrapper pattern (nedo/energy/tet.py): analytic value +
gradient Warp kernels (enable_backward=False, module="unique"), composed around the
base `Energy` after Solver construction via `solver.energy = OrthoMembraneEnergy(...)`.

Formulation
-----------
Per triangle, F = [f0 f1] in R^{3x2} is the deformation gradient expressed directly in
the *fiber frame*: we bake the ply rotation into an effective per-face shape matrix

    Dm_eff = Dm_inverse @ R(theta_f),   R = [[c, -s], [s, c]]

where Dm_inverse is the repo's per-face 2x2 inverse rest-shape matrix (local frame with
basis0 = normalized first edge) and theta_f is the angle of the fiber direction in that
local frame. Then f0 is the deformed image of the fiber direction (material axis 1) and
f1 of the transverse direction (axis 2).

Green strain (membrane, plane stress):
    E11 = (f0.f0 - 1)/2,  E22 = (f1.f1 - 1)/2,  E12 = f0.f1/2

Energy density (thickness-integrated, units N/m like the repo's tri_ke/tri_ka):
    psi = 1/2 C11 E11^2 + 1/2 C22 E22^2 + C12 E11 E22 + 2 G12 E12^2

with plane-stress orthotropic stiffness:
    nu21 = nu12 E2/E1, D = 1 - nu12 nu21
    C11 = E1/D, C22 = E2/D, C12 = nu12 E2 / D, C66 = G12
(the shear term is 1/2 C66 gamma^2 with engineering shear gamma = 2 E12 = 2 G12 E12^2... 
 written out: 1/2 G12 (2 E12)^2 = 2 G12 E12^2).

Analytic gradient (PK1 in fiber frame):
    S1  = C11 E11 + C12 E22      (dpsi/dE11)
    S2  = C22 E22 + C12 E11      (dpsi/dE22)
    S12 = 2 G12 E12              (so dpsi/df0 = S1 f0 + S12 f1, dpsi/df1 = S2 f1 + S12 f0)
    P = area * [S1 f0 + S12 f1,  S2 f1 + S12 f0]
    vertex forces via the same Dm_eff chain rule the stock `stretching` kernel uses.

Isotropy check: E1=E2=E, nu12=nu, G12=E/(2(1+nu)) satisfies C66=(C11-C12)/2 exactly.
"""
import torch
import warp as wp

from nedo.warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def _membrane_f(x: wp.array(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32),
                dm: wp.array3d(dtype=float), t: int):
    i, j, k = faces[t, 0], faces[t, 1], faces[t, 2]
    a = x[j] - x[i]
    b = x[k] - x[i]
    f0 = a * dm[t, 0, 0] + b * dm[t, 1, 0]
    f1 = a * dm[t, 0, 1] + b * dm[t, 1, 1]
    return i, j, k, f0, f1


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _ortho_energy(
    x: wp.array(dtype=wp.vec3),
    faces: wp.array2d(dtype=wp.int32),
    dm: wp.array3d(dtype=float),
    area: wp.array(dtype=float),
    c11: float,
    c22: float,
    c12: float,
    g12: float,
    values: wp.array(dtype=float),
):
    t = wp.tid()
    _i, _j, _k, f0, f1 = _membrane_f(x, faces, dm, t)
    e11 = 0.5 * (wp.dot(f0, f0) - 1.0)
    e22 = 0.5 * (wp.dot(f1, f1) - 1.0)
    e12 = 0.5 * wp.dot(f0, f1)
    psi = 0.5 * c11 * e11 * e11 + 0.5 * c22 * e22 * e22 + c12 * e11 * e22 + 2.0 * g12 * e12 * e12
    values[t] = area[t] * psi


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _ortho_gradient(
    x: wp.array(dtype=wp.vec3),
    faces: wp.array2d(dtype=wp.int32),
    dm: wp.array3d(dtype=float),
    area: wp.array(dtype=float),
    c11: float,
    c22: float,
    c12: float,
    g12: float,
    gradient: wp.array(dtype=wp.vec3),
):
    t = wp.tid()
    i, j, k, f0, f1 = _membrane_f(x, faces, dm, t)
    e11 = 0.5 * (wp.dot(f0, f0) - 1.0)
    e22 = 0.5 * (wp.dot(f1, f1) - 1.0)
    e12 = 0.5 * wp.dot(f0, f1)
    s1 = c11 * e11 + c12 * e22
    s2 = c22 * e22 + c12 * e11
    s12 = 2.0 * g12 * e12
    p0 = area[t] * (s1 * f0 + s12 * f1)
    p1 = area[t] * (s2 * f1 + s12 * f0)
    g1 = p0 * dm[t, 0, 0] + p1 * dm[t, 0, 1]
    g2 = p0 * dm[t, 1, 0] + p1 * dm[t, 1, 1]
    wp.atomic_add(gradient, i, -g1 - g2)
    wp.atomic_add(gradient, j, g1)
    wp.atomic_add(gradient, k, g2)


def plane_stress_stiffness(e1: float, e2: float, nu12: float, g12: float):
    """Plane-stress orthotropic stiffness constants (thickness-integrated, N/m)."""
    nu21 = nu12 * e2 / e1
    d = 1.0 - nu12 * nu21
    if d <= 0:
        raise ValueError(f"non-physical material: 1 - nu12*nu21 = {d}")
    return e1 / d, e2 / d, nu12 * e2 / d, g12


def fiber_frame_dm(model, fiber_dir_world, theta_ply_rad: float) -> torch.Tensor:
    """Per-face effective shape matrix Dm_inverse @ R(theta_f) for a global fiber direction.

    theta_f = (angle of fiber_dir_world projected into the face's local rest frame) + theta_ply.
    The repo's local frame per face: basis0 = normalized first edge, basis1 = n x basis0.
    We recompute those bases exactly as ModelBuilder._build_geometry does.
    """
    rest, faces = model.rest, model.faces
    tri = rest[faces]
    first = tri[:, 1] - tri[:, 0]
    second = tri[:, 2] - tri[:, 0]
    normal = torch.nn.functional.normalize(torch.cross(first, second, dim=-1), dim=-1)
    basis0 = torch.nn.functional.normalize(first, dim=-1)
    basis1 = torch.nn.functional.normalize(torch.cross(normal, basis0, dim=-1), dim=-1)
    d = torch.as_tensor(fiber_dir_world, dtype=rest.dtype, device=rest.device)
    d = d / d.norm()
    theta = torch.atan2(basis1 @ d, basis0 @ d) + theta_ply_rad
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.stack(
        (torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2
    )  # (F, 2, 2), columns = fiber/transverse axes in local frame
    return (model.dm_inverse @ rot).contiguous()


class OrthoMembraneEnergy:
    """Add an orthotropic StVK membrane to the base physical objective (TetEnergy pattern)."""

    TERM = "ortho_membrane"

    def __init__(self, base, model, *, e1, e2, nu12, g12, fiber_dir_world=(1.0, 0.0, 0.0),
                 theta_ply_deg: float = 0.0):
        wp.init()
        self.base = base
        self.model = model
        self.params = dict(e1=e1, e2=e2, nu12=nu12, g12=g12, theta_ply_deg=theta_ply_deg)
        self.c11, self.c22, self.c12, self.g12 = plane_stress_stiffness(e1, e2, nu12, g12)
        self.launcher = KernelLauncher()
        import math
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._dm_eff = fiber_frame_dm(model, fiber_dir_world, math.radians(theta_ply_deg))
        self._area = model.face_area.contiguous()
        self._faces_wp = from_torch(self._faces_i32)
        self._dm_wp = from_torch(self._dm_eff)
        self._area_wp = from_torch(self._area)

    # Forward StitchEnergy-style attribute passthrough so solver checks keep working.
    @property
    def solver_config(self):
        return self.base.solver_config

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_empty(len(self._faces_i32))
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _ortho_energy,
                len(self._faces_i32),
                inputs=[
                    (candidate, wp.vec3), self._faces_wp, self._dm_wp, self._area_wp,
                    self.c11, self.c22, self.c12, self.g12, values,
                ],
            )
        elastic = values.sum()
        terms[self.TERM] = elastic
        return value + elastic, terms

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _ortho_gradient,
                len(self._faces_i32),
                inputs=[
                    (candidate, wp.vec3), self._faces_wp, self._dm_wp, self._area_wp,
                    self.c11, self.c22, self.c12, self.g12, (gradient, wp.vec3),
                ],
            )
        return gradient
