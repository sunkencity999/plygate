"""Classical laminate theory (CLT).  SI base units throughout.

Sign and ordering conventions
-----------------------------
* x is the 0-degree direction; ply angle θ is measured from x toward y.
* z runs from -h/2 (bottom, first ply listed) to +h/2 (top).
* Strain vector is [εx, εy, γxy] with ENGINEERING shear strain.
* N = [Nx, Ny, Nxy] in N/m (tension positive); M = [Mx, My, Mxy] in N·m/m.
* [N; M] = [[A, B], [B, D]] [ε0; κ]
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ply:
    angle_deg: float
    thickness: float      # m
    e1: float             # Pa
    e2: float
    g12: float
    nu12: float
    material: str = ""
    alpha1: float = 0.0   # 1/K
    alpha2: float = 0.0
    gap_below: float = 0.0   # m of empty space under this ply (a sandwich core)


def reduced_stiffness(e1, e2, g12, nu12):
    """Plane-stress reduced stiffness Q in material axes (3x3)."""
    nu21 = nu12 * e2 / e1
    d = 1.0 - nu12 * nu21
    if d <= 0:
        raise ValueError(f"non-physical lamina: 1 - nu12*nu21 = {d:g}")
    return np.array([[e1 / d, nu12 * e2 / d, 0.0],
                     [nu12 * e2 / d, e2 / d, 0.0],
                     [0.0, 0.0, g12]])


def transformed_stiffness(q, angle_deg):
    """Qbar: reduced stiffness rotated to laminate axes."""
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    q11, q12, q22, q66 = q[0, 0], q[0, 1], q[1, 1], q[2, 2]
    c2, s2 = c * c, s * s
    qb11 = q11 * c2 * c2 + 2 * (q12 + 2 * q66) * s2 * c2 + q22 * s2 * s2
    qb12 = (q11 + q22 - 4 * q66) * s2 * c2 + q12 * (s2 * s2 + c2 * c2)
    qb22 = q11 * s2 * s2 + 2 * (q12 + 2 * q66) * s2 * c2 + q22 * c2 * c2
    qb16 = (q11 - q12 - 2 * q66) * s * c2 * c + (q12 - q22 + 2 * q66) * s2 * s * c
    qb26 = (q11 - q12 - 2 * q66) * s2 * s * c + (q12 - q22 + 2 * q66) * s * c2 * c
    qb66 = (q11 + q22 - 2 * q12 - 2 * q66) * s2 * c2 + q66 * (s2 * s2 + c2 * c2)
    return np.array([[qb11, qb12, qb16], [qb12, qb22, qb26], [qb16, qb26, qb66]])


def interfaces(plies):
    """z-coordinates of the ply interfaces, bottom to top (len = n + 1), for a
    stack with no gaps."""
    t = np.array([p.thickness for p in plies])
    h = t.sum()
    return np.concatenate(([0.0], np.cumsum(t))) - h / 2.0


def bounds(plies):
    """(z_bottom, z_top) of every ply, measured from the middle of the whole
    stack.  A ply's `gap_below` is space under it that carries no in-plane load:
    the core of a sandwich."""
    z0, z1, z = [], [], 0.0
    for p in plies:
        z += p.gap_below
        z0.append(z)
        z += p.thickness
        z1.append(z)
    return np.array(z0) - z / 2.0, np.array(z1) - z / 2.0


def abd(plies):
    """Return (A, B, D) in N/m, N, N·m."""
    zb, zt = bounds(plies)
    A = np.zeros((3, 3)); B = np.zeros((3, 3)); D = np.zeros((3, 3))
    for k, p in enumerate(plies):
        qb = transformed_stiffness(reduced_stiffness(p.e1, p.e2, p.g12, p.nu12),
                                   p.angle_deg)
        z0, z1 = zb[k], zt[k]
        A += qb * (z1 - z0)
        B += qb * (z1 ** 2 - z0 ** 2) / 2.0
        D += qb * (z1 ** 3 - z0 ** 3) / 3.0
    return A, B, D


def abd_matrix(A, B, D):
    return np.block([[A, B], [B, D]])


def midplane_response(A, B, D, N, M):
    """Midplane strains ε0 and curvatures κ for loads N (N/m), M (N·m/m)."""
    sol = np.linalg.solve(abd_matrix(A, B, D), np.concatenate((N, M)))
    return sol[:3], sol[3:]


def to_material_stress(sig, angle_deg):
    """Rotate [σx, σy, τxy] to material axes [σ1, σ2, τ12]."""
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    sx, sy, txy = sig
    return np.array([c * c * sx + s * s * sy + 2 * s * c * txy,
                     s * s * sx + c * c * sy - 2 * s * c * txy,
                     -s * c * sx + s * c * sy + (c * c - s * s) * txy])


def to_material_strain(eps, angle_deg):
    """Rotate [εx, εy, γxy] (engineering shear) to [ε1, ε2, γ12]."""
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    ex, ey, gxy = eps
    return np.array([c * c * ex + s * s * ey + s * c * gxy,
                     s * s * ex + c * c * ey - s * c * gxy,
                     -2 * s * c * ex + 2 * s * c * ey + (c * c - s * s) * gxy])


def free_thermal_strain(ply, delta_t=1.0):
    """Unrestrained thermal strain [εx, εy, γxy] of one ply for a temperature
    change, in laminate axes (engineering shear)."""
    t = np.radians(ply.angle_deg)
    c, s = np.cos(t), np.sin(t)
    a1, a2 = ply.alpha1 * delta_t, ply.alpha2 * delta_t
    return np.array([a1 * c * c + a2 * s * s, a1 * s * s + a2 * c * c,
                     2.0 * (a1 - a2) * s * c])


def thermal_resultants(plies, delta_t=1.0):
    """Equivalent thermal force and moment resultants (N_T, M_T) for a uniform
    temperature change: the loads that would produce the same strains."""
    zb, zt = bounds(plies)
    n_t = np.zeros(3); m_t = np.zeros(3)
    for k, p in enumerate(plies):
        qb = transformed_stiffness(reduced_stiffness(p.e1, p.e2, p.g12, p.nu12),
                                   p.angle_deg)
        force = qb @ free_thermal_strain(p, delta_t)
        n_t += force * (zt[k] - zb[k])
        m_t += force * (zt[k] ** 2 - zb[k] ** 2) / 2.0
    return n_t, m_t


def ply_states(plies, eps0, kappa, delta_t=0.0):
    """Stress and strain at the bottom and top of every ply.

    With a temperature change, eps0 and kappa are the total strains and the
    stress comes from the part of the strain that is not free thermal expansion.

    Returns a list of dicts with laminate-axis and material-axis values."""
    zb, zt = bounds(plies)
    out = []
    for k, p in enumerate(plies):
        qb = transformed_stiffness(reduced_stiffness(p.e1, p.e2, p.g12, p.nu12),
                                   p.angle_deg)
        free = free_thermal_strain(p, delta_t) if delta_t else 0.0
        for where, zz in (("bottom", zb[k]), ("top", zt[k])):
            eps = eps0 + zz * kappa
            sig = qb @ (eps - free)
            out.append({
                "ply": k + 1, "angle_deg": p.angle_deg, "location": where, "z": zz,
                "strain_xy": eps, "stress_xy": sig,
                "strain_12": to_material_strain(eps, p.angle_deg),
                "stress_12": to_material_stress(sig, p.angle_deg),
            })
    return out


def engineering_constants(A, B, D, h):
    """Effective in-plane and flexural constants of the laminate.

    Uses the full ABD inverse, so coupling in unsymmetric laminates is
    accounted for (values then describe the free, curvature-unrestrained
    response)."""
    inv = np.linalg.inv(abd_matrix(A, B, D))
    a, d = inv[:3, :3], inv[3:, 3:]
    return {
        "Ex": 1.0 / (h * a[0, 0]), "Ey": 1.0 / (h * a[1, 1]),
        "Gxy": 1.0 / (h * a[2, 2]), "nuxy": -a[0, 1] / a[0, 0],
        "Ex_flex": 12.0 / (h ** 3 * d[0, 0]), "Ey_flex": 12.0 / (h ** 3 * d[1, 1]),
    }


def principal_strains(eps):
    """(max principal, min principal, max engineering shear) of [εx, εy, γxy]."""
    ex, ey, gxy = eps
    centre = 0.5 * (ex + ey)
    radius = np.hypot(0.5 * (ex - ey), 0.5 * gxy)
    return centre + radius, centre - radius, 2.0 * radius


def rotated_stiffness(C, angle_deg):
    """A 3x3 plane stiffness (Q, A or D, engineering shear, bend-twist terms
    included) expressed in axes turned by `angle_deg` from the axes it is given
    in: C' = T C T^T with T the stress transformation."""
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    T = np.array([[c * c, s * s, 2 * s * c],
                  [s * s, c * c, -2 * s * c],
                  [-s * c, s * c, c * c - s * s]])
    return T @ np.asarray(C, dtype=float) @ T.T
