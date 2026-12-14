import numpy as np
import pytest

from plygate.laminate import clt
from plygate.laminate.layup import parse_layup

E1, E2, G12, NU12, T = 140e9, 10e9, 5e9, 0.3, 0.125e-3


def plies(layup, t=T):
    return [clt.Ply(a, t, E1, E2, G12, NU12) for a in parse_layup(layup)]


def test_unidirectional_laminate_recovers_lamina_constants():
    p = plies("[0_8]T")
    A, B, D = clt.abd(p)
    ec = clt.engineering_constants(A, B, D, 8 * T)
    assert ec["Ex"] == pytest.approx(E1, rel=1e-12)
    assert ec["Ey"] == pytest.approx(E2, rel=1e-12)
    assert ec["Gxy"] == pytest.approx(G12, rel=1e-12)
    assert ec["nuxy"] == pytest.approx(NU12, rel=1e-12)
    assert ec["Ex_flex"] == pytest.approx(E1, rel=1e-12)


def test_ninety_degree_laminate_swaps_axes():
    A0, _, _ = clt.abd(plies("[0_4]T"))
    A90, _, _ = clt.abd(plies("[90_4]T"))
    assert A90[0, 0] == pytest.approx(A0[1, 1])
    assert A90[1, 1] == pytest.approx(A0[0, 0])
    assert abs(A90[0, 2]) < 1e-6 * A0[0, 0]


def test_symmetric_laminate_has_no_coupling():
    A, B, D = clt.abd(plies("[45/-45/0/90]s"))
    assert np.abs(B).max() < 1e-9 * np.abs(A).max() * 8 * T


def test_antisymmetric_cross_ply_coupling():
    A, B, D = clt.abd(plies("[0/90]T"))
    assert B[0, 0] == pytest.approx(-B[1, 1])
    assert abs(B[0, 0]) > 0
    assert abs(B[0, 1]) < 1e-9 * abs(B[0, 0])
    # closed form: B11 = (Q22 - Q11) t^2 / 2 for bottom 0 / top 90
    q = clt.reduced_stiffness(E1, E2, G12, NU12)
    assert B[0, 0] == pytest.approx((q[1, 1] - q[0, 0]) * T ** 2 / 2)


@pytest.mark.parametrize("layup", ["[0/45/-45/90]s", "[0/60/-60]s", "[0/45/90/-45]2s"])
def test_quasi_isotropic_laminates_are_isotropic_in_plane(layup):
    A, _, _ = clt.abd(plies(layup))
    assert A[0, 0] == pytest.approx(A[1, 1], rel=1e-12)
    assert A[2, 2] == pytest.approx((A[0, 0] - A[0, 1]) / 2, rel=1e-12)
    assert abs(A[0, 2]) < 1e-9 * A[0, 0] and abs(A[1, 2]) < 1e-9 * A[0, 0]


@pytest.mark.parametrize("theta", [0, 15, 30, 45, 60, 75, 90, -30])
def test_rotation_invariants_of_qbar(theta):
    q = clt.reduced_stiffness(E1, E2, G12, NU12)
    qb = clt.transformed_stiffness(q, theta)
    # Tsai-Pagano invariants of the plane-stress stiffness
    assert qb[0, 0] + qb[1, 1] + 2 * qb[0, 1] == pytest.approx(q[0, 0] + q[1, 1] + 2 * q[0, 1])
    assert qb[2, 2] - qb[0, 1] == pytest.approx(q[2, 2] - q[0, 1])


def test_qbar_matches_tensor_rotation():
    """Independent check: Qbar = T^-1 Q R T R^-1 with explicit matrices."""
    q = clt.reduced_stiffness(E1, E2, G12, NU12)
    for theta in (20.0, -37.0, 64.0):
        c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
        Tm = np.array([[c * c, s * s, 2 * s * c], [s * s, c * c, -2 * s * c],
                       [-s * c, s * c, c * c - s * s]])
        R = np.diag([1.0, 1.0, 2.0])
        qb = np.linalg.inv(Tm) @ q @ R @ Tm @ np.linalg.inv(R)
        assert np.allclose(clt.transformed_stiffness(q, theta), qb, rtol=1e-12, atol=1e-3)


def test_ply_stress_and_strain_are_consistent_in_material_axes():
    p = plies("[30/-45/0/90]T")
    A, B, D = clt.abd(p)
    eps0, kappa = clt.midplane_response(A, B, D, np.array([1e5, -4e4, 2e4]),
                                        np.array([10.0, -5.0, 3.0]))
    q = clt.reduced_stiffness(E1, E2, G12, NU12)
    for st in clt.ply_states(p, eps0, kappa):
        assert np.allclose(st["stress_12"], q @ st["strain_12"], rtol=1e-10, atol=1e-3)


def test_stress_resultants_integrate_back_to_the_applied_loads():
    p = plies("[30/-45/0/90/15]T")
    A, B, D = clt.abd(p)
    N = np.array([1.2e5, -3e4, 4e4]); M = np.array([12.0, -7.0, 2.5])
    eps0, kappa = clt.midplane_response(A, B, D, N, M)
    states = clt.ply_states(p, eps0, kappa)
    n_int = np.zeros(3); m_int = np.zeros(3)
    for bottom, top in zip(states[0::2], states[1::2]):
        z0, z1 = bottom["z"], top["z"]
        s0, s1 = bottom["stress_xy"], top["stress_xy"]
        n_int += (s0 + s1) / 2 * (z1 - z0)             # stress is linear in z per ply
        m_int += ((s0 * (2 * z0 + z1) + s1 * (z0 + 2 * z1)) / 6) * (z1 - z0)
    assert np.allclose(n_int, N, rtol=1e-10)
    assert np.allclose(m_int, M, rtol=1e-10)


def test_first_ply_listed_is_at_the_bottom():
    p = plies("[0/90]T")
    z = clt.interfaces(p)
    assert z[0] == pytest.approx(-T) and z[-1] == pytest.approx(T)
    states = clt.ply_states(p, np.zeros(3), np.array([1.0, 0, 0]))
    assert states[0]["angle_deg"] == 0 and states[0]["z"] == pytest.approx(-T)


def test_non_physical_poisson_ratio_is_rejected():
    with pytest.raises(ValueError):
        clt.reduced_stiffness(10e9, 140e9, 5e9, 0.3 * 14 * 1.1)


def test_principal_strains():
    e1, e2, g = clt.principal_strains(np.array([0.0, 0.0, 2e-3]))
    assert (e1, e2, g) == pytest.approx((1e-3, -1e-3, 2e-3))
