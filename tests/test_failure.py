import math

import pytest

from plygate.laminate import failure as f

ST = f.Strengths(xt=1500e6, xc=1200e6, yt=50e6, yc=200e6, s=70e6)
E1, E2, G12 = 140e9, 10e9, 5e9


def all_ratios(sig):
    eps = (sig[0] / E1, sig[1] / E2, sig[2] / G12)  # nu ignored: used for uniaxial cases only
    return {
        "max_stress": f.max_stress(sig, ST)[0],
        "tsai_hill": f.tsai_hill(sig, ST)[0],
        "tsai_wu": f.tsai_wu(sig, ST)[0],
        "hashin": f.hashin(sig, ST)[0],
    }


@pytest.mark.parametrize("sig", [
    (1500e6, 0, 0), (-1200e6, 0, 0), (0, 50e6, 0), (0, -200e6, 0), (0, 0, 70e6), (0, 0, -70e6),
])
def test_every_criterion_gives_ratio_one_at_a_uniaxial_strength(sig):
    for name, r in all_ratios(sig).items():
        assert r == pytest.approx(1.0, rel=1e-9), name


def test_max_strain_at_uniaxial_strain_limits():
    assert f.max_strain((1500e6 / E1, 0, 0), ST, E1, E2, G12)[0] == pytest.approx(1.0)
    assert f.max_strain((0, -200e6 / E2, 0), ST, E1, E2, G12)[0] == pytest.approx(1.0)
    assert f.max_strain((0, 0, -70e6 / G12), ST, E1, E2, G12)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("crit", [f.max_stress, f.tsai_hill, f.tsai_wu, f.hashin])
@pytest.mark.parametrize("sig", [(400e6, 20e6, 30e6), (-600e6, -80e6, 25e6), (300e6, -50e6, -40e6)])
def test_ratio_scales_inversely_with_load(crit, sig):
    r1 = crit(sig, ST)[0]
    r2 = crit(tuple(2.5 * s for s in sig), ST)[0]
    assert r2 == pytest.approx(r1 / 2.5, rel=1e-9)


@pytest.mark.parametrize("sig", [(400e6, 20e6, 30e6), (-600e6, -80e6, 25e6), (300e6, -50e6, -40e6)])
def test_tsai_wu_ratio_puts_the_stress_on_the_failure_surface(sig):
    r = f.tsai_wu(sig, ST)[0]
    s1, s2, t = (r * s for s in sig)
    f1 = 1 / ST.xt - 1 / ST.xc; f2 = 1 / ST.yt - 1 / ST.yc
    f11 = 1 / (ST.xt * ST.xc); f22 = 1 / (ST.yt * ST.yc); f66 = 1 / ST.s ** 2
    f12 = -0.5 * math.sqrt(f11 * f22)
    assert (f1 * s1 + f2 * s2 + f11 * s1 ** 2 + f22 * s2 ** 2 + f66 * t ** 2
            + 2 * f12 * s1 * s2) == pytest.approx(1.0, rel=1e-9)


def test_modes_are_named():
    assert f.max_stress((1e9, 0, 0), ST)[1] == "fiber tension"
    assert f.max_stress((0, -1e8, 0), ST)[1] == "matrix compression"
    assert f.hashin((0, 30e6, 60e6), ST)[1] == "matrix tension"
    assert f.hashin((-1e9, 0, 0), ST)[1] == "fiber compression"


def test_zero_stress_never_fails():
    for name, r in all_ratios((0.0, 0.0, 0.0)).items():
        assert math.isinf(r), name


def test_knockdown_scales_strengths():
    s = ST.scaled(0.8)
    assert f.max_stress((1500e6, 0, 0), s)[0] == pytest.approx(0.8)


def test_dispatch_rejects_unknown_criterion():
    with pytest.raises(ValueError):
        f.strength_ratio("puck", {"stress_12": (1, 0, 0), "strain_12": (1, 0, 0)}, ST, None)
