import math

import numpy as np
import pytest

from plygate.laminate import buckling as bk
from plygate.laminate import clt
from plygate.laminate.layup import parse_layup

E, NU, H = 70e9, 0.3, 2e-3
D_ISO = E * H ** 3 / (12 * (1 - NU ** 2))


def iso_d():
    return np.array([[D_ISO, NU * D_ISO, 0], [NU * D_ISO, D_ISO, 0],
                     [0, 0, (1 - NU) / 2 * D_ISO]])


def k_factor(a, b, **load):
    lam = bk.buckling_factor(iso_d(), a, b, **load)
    return lam * b * b / (math.pi ** 2 * D_ISO)


# Classical isotropic plate coefficients, N_cr = k pi^2 D / b^2
def test_isotropic_square_uniaxial_k_is_4():
    assert k_factor(0.3, 0.3, nx=-1.0) == pytest.approx(4.0, rel=1e-9)


def test_isotropic_long_plate_uniaxial_k_is_4():
    assert k_factor(0.9, 0.3, nx=-1.0) == pytest.approx(4.0, rel=1e-9)


def test_isotropic_square_biaxial_k_is_2():
    assert k_factor(0.3, 0.3, nx=-1.0, ny=-1.0) == pytest.approx(2.0, rel=1e-9)


def test_isotropic_square_shear_k():
    # Timoshenko & Gere: 9.34; converged series value 9.325
    assert k_factor(0.3, 0.3, nxy=1.0) == pytest.approx(9.325, rel=2e-3)


def test_isotropic_shear_is_sign_independent():
    assert k_factor(0.5, 0.3, nxy=1.0) == pytest.approx(k_factor(0.5, 0.3, nxy=-1.0), rel=1e-9)


def test_tension_cannot_buckle():
    assert math.isinf(bk.buckling_factor(iso_d(), 0.3, 0.3, nx=1.0))
    assert math.isinf(bk.buckling_factor(iso_d(), 0.3, 0.3, nx=1.0, ny=2.0))
    assert math.isinf(bk.buckling_factor(iso_d(), 0.3, 0.3))


def test_transverse_tension_stabilises():
    assert k_factor(0.3, 0.3, nx=-1.0, ny=0.5) > 4.0


def test_load_factor_scales_inversely_with_load():
    one = bk.buckling_factor(iso_d(), 0.4, 0.3, nx=-1.0, nxy=0.3)
    ten = bk.buckling_factor(iso_d(), 0.4, 0.3, nx=-10.0, nxy=3.0)
    assert ten == pytest.approx(one / 10.0, rel=1e-9)


def _laminate_d(layup):
    plies = [clt.Ply(a, 0.125e-3, 140e9, 10e9, 5e9, 0.3) for a in parse_layup(layup)]
    return clt.abd(plies)[2]


@pytest.mark.parametrize("a, b", [(0.3, 0.3), (0.6, 0.2), (0.2, 0.5)])
@pytest.mark.parametrize("load", [dict(nx=-1.0), dict(ny=-1.0), dict(nx=-1.0, ny=-0.4),
                                  dict(nx=-1.0, ny=0.3)])
def test_ritz_matches_the_exact_orthotropic_closed_form(a, b, load):
    D = _laminate_d("[0/90]2s")
    assert bk.buckling_factor(D, a, b, **load) == pytest.approx(
        bk.orthotropic_closed_form(D, a, b, **load), rel=1e-9)


def test_bend_twist_coupling_lowers_compression_buckling():
    D = _laminate_d("[45/-45]s")            # D16, D26 are not zero
    D_ortho = D.copy(); D_ortho[0, 2] = D_ortho[2, 0] = D_ortho[1, 2] = D_ortho[2, 1] = 0
    assert bk.buckling_factor(D, 0.3, 0.3, nx=-1.0) < bk.buckling_factor(D_ortho, 0.3, 0.3, nx=-1.0)


def test_bend_twist_coupling_makes_shear_direction_matter():
    D = _laminate_d("[45/-45]s")
    pos = bk.buckling_factor(D, 0.3, 0.3, nxy=1.0)
    neg = bk.buckling_factor(D, 0.3, 0.3, nxy=-1.0)
    assert abs(pos - neg) / min(pos, neg) > 0.05


def test_series_has_converged_for_an_anisotropic_panel():
    D = _laminate_d("[45/-45/0/90]s")
    coarse = bk.buckling_factor(D, 0.6, 0.2, nx=-1.0, nxy=0.5)
    fine = bk.buckling_factor(D, 0.6, 0.2, nx=-1.0, nxy=0.5, terms=(30, 20))
    assert coarse == pytest.approx(fine, rel=0.01)
    assert coarse >= fine * (1 - 1e-9)       # Ritz converges from above
