"""Sandwich panels: the core gap in laminate theory, buckling with core shear,
and the face and core checks."""
import math

import numpy as np
import pytest

from plygate.cli import main
from plygate.common import ConfigError
from plygate.html_report import render_html
from plygate.laminate import buckling as bk, clt, sandwich as sw, screen

BASE = {
    "name": "sw", "material": "IM7/8552", "layup": "[45/-45/0/90]",
    "sandwich": {"core": "HRH10-3.0-1/8", "core_thickness_mm": 12.7},
    "panel": {"a_mm": 600, "b_mm": 400},
    "loads": [{"name": "comp", "nx": -100}],
}


def spec_of(**changes):
    raw = {**BASE, **changes}
    return screen.ScreenSpec(raw)


def iso(t, e=70e9, nu=0.33, **kw):
    return clt.Ply(0.0, t, e, e, e / (2 * (1 + nu)), nu, **kw)


# ---- laminate theory with a core gap ---------------------------------------------
def test_two_faces_apart_follow_the_parallel_axis_rule():
    t, gap, e, nu = 0.5e-3, 25.4e-3, 70e9, 0.33
    plies = [iso(t), iso(t, gap_below=gap)]
    A, B, D = clt.abd(plies)
    q11 = e / (1 - nu * nu)
    d = (gap + t) / 2                       # each face's middle from the stack's middle
    assert A[0, 0] == pytest.approx(2 * q11 * t)
    assert np.abs(B).max() < 1e-9 * A[0, 0] * gap
    assert D[0, 0] == pytest.approx(2 * (q11 * t ** 3 / 12 + q11 * t * d * d), rel=1e-12)
    zb, zt = clt.bounds(plies)
    assert zb[0] == pytest.approx(-(gap / 2 + t)) and zt[1] == pytest.approx(gap / 2 + t)
    assert zt[0] == pytest.approx(-gap / 2) and zb[1] == pytest.approx(gap / 2)
    # bending puts the faces in equal and opposite membrane stress, M / (d_faces t)
    eps0, kappa = clt.midplane_response(A, B, D, np.zeros(3), np.array([1000.0, 0, 0]))
    states = clt.ply_states(plies, eps0, kappa)
    top_mid = 0.5 * (states[2]["stress_xy"][0] + states[3]["stress_xy"][0])
    assert top_mid == pytest.approx(1000.0 / ((gap + t) * t), rel=2e-3)


def test_no_gap_is_the_ordinary_laminate():
    plies = [iso(1e-3), iso(1e-3), iso(1e-3)]
    zb, zt = clt.bounds(plies)
    z = clt.interfaces(plies)
    assert np.allclose(zb, z[:-1]) and np.allclose(zt, z[1:])


def test_rotated_stiffness():
    C = np.array([[5.0, 1.0, 0.3], [1.0, 3.0, 0.2], [0.3, 0.2, 1.5]])
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    along = (C[0, 0] * c ** 4 + 2 * (C[0, 1] + 2 * C[2, 2]) * s * s * c * c + C[1, 1] * s ** 4
             + 4 * C[0, 2] * c ** 3 * s + 4 * C[1, 2] * c * s ** 3)
    assert clt.rotated_stiffness(C, 30)[0, 0] == pytest.approx(along)
    quarter = clt.rotated_stiffness(C, 90)
    assert quarter[0, 0] == pytest.approx(C[1, 1]) and quarter[1, 1] == pytest.approx(C[0, 0])
    assert np.allclose(clt.rotated_stiffness(clt.rotated_stiffness(C, 25), -25), C)
    # agrees with the ply transformation for an orthotropic stiffness
    q = clt.reduced_stiffness(150e9, 9e9, 5e9, 0.3)
    assert np.allclose(clt.rotated_stiffness(q, -40), clt.transformed_stiffness(q, 40))


# ---- buckling with transverse shear ------------------------------------------------
D_ORTHO = np.array([[1200.0, 300.0, 0.0], [300.0, 800.0, 0.0], [0.0, 0.0, 350.0]])
D_FULL = np.array([[1200.0, 300.0, 90.0], [300.0, 800.0, 60.0], [90.0, 60.0, 350.0]])
SHEAR = (4.0e5, 2.5e5)


@pytest.mark.parametrize("load", [(-1, 0), (-1, -0.5), (0, -1), (-1, 0.3)])
def test_shear_panel_matches_the_exact_orthotropic_solution(load):
    lam = bk.ShearPanel(D_ORTHO, SHEAR, 0.6, 0.4).factor(load[0], load[1], 0.0)
    exact = bk.shear_deformable_closed_form(D_ORTHO, SHEAR, 0.6, 0.4, load[0], load[1])
    assert lam == pytest.approx(exact, rel=1e-9)
    assert lam < bk.orthotropic_closed_form(D_ORTHO, 0.6, 0.4, load[0], load[1])


@pytest.mark.parametrize("load", [(-1, 0, 0), (0, 0, 1), (-1, -0.3, 0.7)])
def test_a_rigid_core_gives_the_thin_plate_result(load):
    stiff = bk.ShearPanel(D_FULL, (4e9, 4e9), 0.6, 0.4).factor(*load)
    thin = bk.Panel(D_FULL, 0.6, 0.4).factor(*load)
    assert stiff == pytest.approx(thin, rel=2e-4) and stiff <= thin
    soft = bk.ShearPanel(D_FULL, SHEAR, 0.6, 0.4).factor(*load)
    assert soft < thin
    assert soft <= bk.crimping_factor(SHEAR, *load) * (1 + 1e-9)   # crimping bounds it


def test_shear_panel_cannot_buckle_in_tension():
    assert math.isinf(bk.ShearPanel(D_ORTHO, SHEAR, 0.6, 0.4).factor(1.0, 0.5, 0.0))


def test_crimping_limits():
    assert bk.crimping_factor(SHEAR, nx=-1.0) == pytest.approx(SHEAR[0])
    assert bk.crimping_factor(SHEAR, ny=-1.0) == pytest.approx(SHEAR[1])
    assert bk.crimping_factor(SHEAR, nxy=1.0) == pytest.approx(math.sqrt(SHEAR[0] * SHEAR[1]))
    assert bk.crimping_factor(SHEAR, nxy=-1.0) == pytest.approx(math.sqrt(SHEAR[0] * SHEAR[1]))
    assert math.isinf(bk.crimping_factor(SHEAR, nx=1.0, ny=2.0))
    # equal biaxial compression on an isotropic core crimps at N = S, not S/2
    assert bk.crimping_factor((3e5, 3e5), nx=-1.0, ny=-1.0) == pytest.approx(3e5)


def test_wide_column():
    d, s, length = 11740.0, 5.8e6, 2.0
    euler = math.pi ** 2 * d / length ** 2
    assert bk.wide_column_load(d, s, length) == pytest.approx(1 / (1 / euler + 1 / s))
    # the same thing as the plate solution with no variation across the width
    assert bk.wide_column_load(d, 1e30, length) == pytest.approx(euler)


# ---- cores ---------------------------------------------------------------------------
def test_core_library():
    core = sw.resolve_core("nomex-3.0-1/8")
    assert core.name == "HRH10-3.0-1/8" and core.kind == "honeycomb"
    assert (core.ec, core.gl, core.gw) == (138e6, 40e6, 25e6)
    assert (core.fsl, core.fsw, core.fc) == (1.25e6, 0.73e6, 2.4e6)
    assert core.cell_size == pytest.approx(3.175e-3) and core.density == 48
    assert len(sw.unique_cores()) >= 6
    assert all(c.source and c.basis for c in sw.unique_cores())
    with pytest.raises(ConfigError, match="not in the core library"):
        sw.resolve_core("unobtainium")


def test_inline_core():
    foam = sw.resolve_core({"name": "foam-75", "type": "foam", "ec_mpa": 90, "g_mpa": 30,
                            "fs_mpa": 1.2, "density_kg_m3": 75})
    assert foam.kind == "foam" and foam.gl == foam.gw == 30e6 and foam.fsl == foam.fsw == 1.2e6
    with pytest.raises(ConfigError, match="missing 'ec_mpa'"):
        sw.resolve_core({"type": "foam", "g_mpa": 30})
    with pytest.raises(ConfigError, match="either g_mpa"):
        sw.resolve_core({"ec_mpa": 90, "g_mpa": 30, "gl_mpa": 40, "gw_mpa": 20})
    with pytest.raises(ConfigError, match="type"):
        sw.resolve_core({"type": "balsa", "ec_mpa": 90, "g_mpa": 30})


def test_cores_command(capsys):
    assert main(["cores"]) == 0
    assert "HRH10-3.0-1/8" in capsys.readouterr().out
    assert main(["cores", "Al-3003-5.2-1/4"]) == 0
    assert "Hexcel" in capsys.readouterr().out


# ---- face stability ------------------------------------------------------------------
def geometry(kind="honeycomb", t_f=0.5e-3, t_c=25.4e-3, ribbon="x"):
    core = sw.Core("c", kind, 1000e6, 440e6, 220e6, 2.4e6, 1.5e6, 4.6e6, 6.35e-3)
    faces = (sw.make_face("bottom", [iso(t_f)], 0), sw.make_face("top", [iso(t_f)], 1))
    return sw.Geometry(core, t_c, ribbon, faces, sw.WRINKLING_FACTOR[kind], sw.DIMPLING_FACTOR)


def test_isotropic_face_formulas():
    g = geometry()
    face = g.faces[0]
    e, nu, t_f, t_c = 70e9, 0.33, 0.5e-3, 25.4e-3
    for angle in (0, 30, 90):              # an isotropic face has no direction
        assert face.modulus(angle) == pytest.approx(e, rel=1e-9)
        assert face.plate_modulus(angle) == pytest.approx(e / (1 - nu * nu), rel=1e-9)
    assert g.wrinkling_stress(face, 0) == pytest.approx(
        0.33 * e * math.sqrt(1000e6 * t_f / (e * t_c)))
    assert g.dimpling_stress(face, 0) == pytest.approx(
        2.0 * e / (1 - nu * nu) * (t_f / 6.35e-3) ** 2)
    foam = geometry("foam")
    assert foam.wrinkling_stress(face, 0) == pytest.approx(0.5 * (e * 1000e6 * 440e6) ** (1 / 3))
    assert foam.wrinkling_stress(face, 90) == pytest.approx(0.5 * (e * 1000e6 * 220e6) ** (1 / 3))
    assert foam.dimpling_stress(face, 0) is None
    assert g.h == pytest.approx(t_c + t_f)
    assert g.shear_stiffness == pytest.approx((g.h ** 2 / t_c * 440e6, g.h ** 2 / t_c * 220e6))
    assert geometry(ribbon="y").shear_stiffness[0] == pytest.approx(g.h ** 2 / t_c * 220e6)


def test_face_stability_interaction():
    g = geometry()
    face = g.faces[0]
    allow = g.wrinkling_stress(face, 0)
    t = face.thickness
    # one direction: factor = allowable / stress
    r = sw.face_stability(g, face, np.array([-0.4 * allow * t, 0, 0]))
    assert r["wrinkling_factor"] == pytest.approx(2.5) and r["direction_deg"] == 0.0
    # tension: nothing to check
    r = sw.face_stability(g, face, np.array([0.4 * allow * t, 0.1 * allow * t, 0]))
    assert math.isinf(r["wrinkling_factor"]) and math.isinf(r["dimpling_factor"])
    # pure shear: compression of the same size on a 45 degree diagonal
    r = sw.face_stability(g, face, np.array([0, 0, 0.5 * allow * t]))
    assert r["wrinkling_factor"] == pytest.approx(2.0) and abs(r["direction_deg"]) == 45.0
    # biaxial compression: R_minor^3 + R_major = 1 (major = greatest compression)
    r = sw.face_stability(g, face, np.array([-0.3 * allow * t, -0.6 * allow * t, 0]))
    lam = r["wrinkling_factor"]
    assert (lam * 0.3) ** 3 + lam * 0.6 == pytest.approx(1.0, abs=1e-9)
    assert r["direction_deg"] in (90.0, -90.0)
    # dimpling: straight-line interaction
    dimp = g.dimpling_stress(face, 0)
    r = sw.face_stability(g, face, np.array([-0.2 * dimp * t, -0.3 * dimp * t, 0]))
    assert r["dimpling_factor"] == pytest.approx(2.0)


def test_core_shear():
    g = geometry()
    lam, stress = sw.core_shear_factor(g, 12000.0, 0.0)
    assert stress["tau_xz_mpa"] == pytest.approx(12000.0 / g.h / 1e6, abs=1e-4)
    assert lam == pytest.approx(2.4e6 / (12000.0 / g.h))
    lam, _ = sw.core_shear_factor(geometry(ribbon="y"), 12000.0, 0.0)
    assert lam == pytest.approx(1.5e6 / (12000.0 / g.h))          # W direction is weaker
    lam, _ = sw.core_shear_factor(g, 12000.0, 9000.0)
    r = math.hypot(12000.0 / g.h / 2.4e6, 9000.0 / g.h / 1.5e6)
    assert lam == pytest.approx(1 / r)


# ---- the screen ------------------------------------------------------------------------
def test_sandwich_stack_and_summary():
    spec = spec_of()
    assert [p.angle_deg for p in spec.plies] == [45, -45, 0, 90, 90, 0, -45, 45]
    assert spec.plies[4].gap_below == pytest.approx(12.7e-3)
    assert sum(p.gap_below for p in spec.plies) == pytest.approx(12.7e-3)
    report = screen.evaluate(spec)
    lam = report["laminate"]
    assert lam["ply_count"] == 8
    assert lam["thickness_mm"] == pytest.approx(12.7 + 8 * 0.1829, abs=1e-3)
    assert lam["stacking_sequence"] == "45/-45/0/90 / core 12.7 mm / 90/0/-45/45"
    assert lam["sandwich"]["distance_between_face_midsurfaces_mm"] == pytest.approx(
        12.7 + 4 * 0.1829, abs=1e-3)
    # areal mass: eight plies and the core
    assert lam["areal_mass_kg_m2"] == pytest.approx(8 * 0.1829e-3 * 1580 + 48 * 12.7e-3, rel=1e-3)
    rules = {r["id"]: r for r in report["checks"]["design_rules"]["rules"]}
    assert rules["symmetric"]["status"] == "pass"
    # the two 90 degree plies face each other across the core: not a block of two
    assert rules["max_contiguous"]["data"]["longest_run"] == 1
    assert report["config"]["sandwich"]["core"]["name"] == "HRH10-3.0-1/8"
    assert report["config"]["sandwich"]["top_face"] == "mirror of the bottom face"
    assert any("sandwich:" in line for line in report["not_covered"])


def test_sandwich_check_numbers():
    spec = spec_of(loads=[{"name": "comp", "nx": -100}, {"name": "lateral", "qx": 6, "qy": 2},
                          {"name": "tension", "nx": 100}])
    report = screen.evaluate(spec)
    check = report["checks"]["sandwich"]
    comp, lateral, tension = check["load_cases"]
    geom = spec.state(None).geometry
    face = geom.faces[0]
    # a symmetric sandwich under Nx: each face carries half
    stress = 50e3 / face.thickness
    w = comp["modes"]["wrinkling"]
    assert w["compression_mpa"] == pytest.approx(stress / 1e6, rel=1e-3)
    assert w["allowable_mpa"] == pytest.approx(geom.wrinkling_stress(face, 0) / 1e6, abs=0.01)
    assert w["load_factor"] == pytest.approx(geom.wrinkling_stress(face, 0) / stress, rel=1e-3)
    assert w["margin_of_safety"] == pytest.approx(w["load_factor"] / 1.5 - 1, abs=1e-3)
    assert comp["modes"]["crimping"]["load_factor"] == pytest.approx(
        geom.shear_stiffness[0] / 100e3, rel=1e-3)
    assert comp["modes"]["core_shear"]["status"] == "not_evaluated"
    assert comp["critical_mode"] == "wrinkling"
    cs = lateral["modes"]["core_shear"]
    r = math.hypot(6e3 / geom.h / 1.25e6, 2e3 / geom.h / 0.73e6)
    assert cs["load_factor"] == pytest.approx(1 / r, rel=1e-3)
    assert lateral["critical_mode"] == "core_shear"
    assert tension["status"] == "pass" and tension["margin_of_safety"] is None
    assert tension["modes"]["wrinkling"]["note"] == "no face is in compression"
    assert check["governing"]["name"] in ("comp", "lateral")
    assert check["governing"]["mode"] in sw.METHODS or check["governing"]["mode"] in screen.SANDWICH_MODES
    # buckling carries the core's shear flexibility and says what it cost
    bcase = report["checks"]["buckling"]["load_cases"][0]
    assert "transverse shear" in report["checks"]["buckling"]["method"]
    assert bcase["load_factor"] < bcase["load_factor_without_core_shear"]
    assert bcase["load_factor"] <= comp["modes"]["crimping"]["load_factor"]
    html = render_html(report)
    assert "Sandwich: faces and core" in html and "Factor if the core did not shear" in html


def test_sandwich_failure_is_a_fail_with_a_reason():
    report = screen.evaluate(spec_of(loads=[{"name": "hard", "nx": -400}]))
    assert report["verdict"] == "FAIL"
    assert any(r.startswith("sandwich: load case 'hard' fails face wrinkling")
               for r in report["reasons"])
    mild = screen.evaluate(spec_of(loads=[{"name": "easy", "nx": -40}]))
    assert mild["checks"]["sandwich"]["status"] == "pass"
    assert mild["verdict"] == "PASS"
    assert "sandwich face wrinkling" in mild["reasons"][0]


def test_top_face_and_ribbon_direction():
    spec = spec_of(sandwich={"core": "HRH10-3.0-1/8", "core_thickness_mm": 10,
                             "top_face": "[0/90]", "ribbon_direction": "y"})
    # top face is written outer ply first, so the stack ends with its 0 degree ply
    assert [p.angle_deg for p in spec.plies] == [45, -45, 0, 90, 90, 0]
    assert spec.plies[4].gap_below == pytest.approx(10e-3)
    report = screen.evaluate(spec)
    assert report["laminate"]["sandwich"]["face_plies"] == {"bottom": 4, "top": 2}
    stiff = report["laminate"]["sandwich"]["core_shear_stiffness_N_per_mm"]
    assert stiff["y"] > stiff["x"]                    # the L direction now lies along y
    rules = {r["id"]: r for r in report["checks"]["design_rules"]["rules"]}
    assert rules["symmetric"]["status"] != "pass"     # unequal faces


def test_foam_core_and_missing_strengths():
    foam = {"name": "foam", "type": "foam", "ec_mpa": 90, "g_mpa": 30}
    report = screen.evaluate(spec_of(
        sandwich={"core": foam, "core_thickness_mm": 15},
        loads=[{"name": "comp", "nx": -60, "qx": 3}]))
    case = report["checks"]["sandwich"]["load_cases"][0]
    assert case["modes"]["dimpling"]["note"] == "does not apply to this core"
    assert case["modes"]["core_shear"]["note"] == "the core has no shear strengths"
    assert report["verdict"] == "MARGINAL"            # shear given, cannot be checked
    assert any("no shear strengths" in r for r in report["reasons"])
    # factor override
    spec = spec_of(sandwich={"core": foam, "core_thickness_mm": 15, "wrinkling_factor": 0.4})
    assert spec.state(None).geometry.wrinkling_factor == 0.4


def test_sandwich_config_errors():
    with pytest.raises(ConfigError, match="missing 'core_thickness_mm'"):
        spec_of(sandwich={"core": "HRH10-3.0-1/8"})
    with pytest.raises(ConfigError, match="ribbon_direction"):
        spec_of(sandwich={"core": "HRH10-3.0-1/8", "core_thickness_mm": 10,
                          "ribbon_direction": "z"})
    with pytest.raises(ConfigError, match="simply supported edges only"):
        spec_of(panel={"a_mm": 600, "b_mm": 400, "edges": "clamped"})
    with pytest.raises(ConfigError, match="unknown key 'core_thicknes_mm'"):
        spec_of(sandwich={"core": "HRH10-3.0-1/8", "core_thicknes_mm": 10})


def test_transverse_shear_on_a_solid_laminate_is_reported_not_used():
    raw = {"name": "solid", "material": "IM7/8552", "layup": "[45/-45/0/90]s",
           "loads": [{"name": "lc", "nx": 50, "qx": 5}]}
    report = screen.evaluate(screen.ScreenSpec(raw))
    assert "sandwich" not in report["checks"]
    assert any(f["check"] == "transverse_shear" for f in report["envelope"]["findings"])


def test_example_config_runs(tmp_path):
    from pathlib import Path
    config = Path(__file__).parent.parent / "configs" / "screen" / "floor-panel-sandwich.yaml"
    assert main(["screen", str(config), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "floor-panel-sandwich" / "report.html").exists()
