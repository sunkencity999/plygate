"""Stiffened panels: section properties, load share, stiffener stability and the
discrete-stiffener buckling model."""
import math
from pathlib import Path

import numpy as np
import pytest

from plygate import suggest as sg
from plygate.cli import main
from plygate.common import ConfigError
from plygate.html_report import render_html
from plygate.laminate import buckling as bk, clt, screen, stiffened as sf
from plygate.validation import benchmarks

CONFIGS = Path(__file__).parent.parent / "configs" / "screen"

BLADE = {"type": "blade", "height_mm": 38, "layup": "[45/-45/0_3/90/0_3/-45/45]s"}
BASE = {
    "name": "st", "material": "IM7/8552", "layup": "[45/-45/0/90/45/-45/0/90]s",
    "stiffened": {"pitch_mm": 150, "length_mm": 600, "stiffener_count": 4,
                  "stiffener": BLADE},
    "loads": [{"name": "comp", "nx": -300}],
}


def spec_of(stiffener=None, **changes):
    raw = {**BASE, **{k: v for k, v in changes.items() if k != "stiffened"}}
    raw["stiffened"] = {**BASE["stiffened"], **changes.get("stiffened", {})}
    if stiffener is not None:
        raw["stiffened"]["stiffener"] = stiffener
    return screen.ScreenSpec(raw)


def iso(t, e=70e9, nu=0.3):
    return [clt.Ply(0.0, t, e, e, e / (2 * (1 + nu)), nu)]


def iso_section(ts=2e-3, tb=3e-3, h=30e-3, pitch=0.1, length=0.5, e=70e9, nu=0.3, **kw):
    skin, blade = iso(ts, e, nu), iso(tb, e, nu)
    A, _, D = clt.abd(skin)
    wall = sf.Wall("blade", h, blade, [None], "free", ts / 2 + h / 2, 90.0)
    return sf.Section("blade", [wall], pitch, length, A, D, ts, **kw), wall


# ---- the section ---------------------------------------------------------------------
def test_isotropic_blade_section_by_hand():
    ts, tb, h, pitch, e, nu = 2e-3, 3e-3, 30e-3, 0.1, 70e9, 0.3
    sec, wall = iso_section(ts, tb, h, pitch)
    a_skin, a_blade = pitch * ts, h * tb
    assert sec.EA == pytest.approx(e * (a_skin + a_blade), rel=1e-9)
    zc = ts / 2 + h / 2
    zbar = a_blade * zc / (a_skin + a_blade)
    assert sec.zbar == pytest.approx(zbar, rel=1e-9)
    ei = (e * a_skin * zbar ** 2 + e * a_blade * (zc - zbar) ** 2 + e * tb * h ** 3 / 12
          + e * ts ** 3 / (12 * (1 - nu ** 2)) * pitch)
    assert sec.EI == pytest.approx(ei, rel=1e-9)
    assert sec.stiffener_ei == pytest.approx(ei - e * ts ** 3 / (12 * (1 - nu ** 2)) * pitch)
    # torsion of a thin open strip: G b t^3 / 3
    g = e / (2 * (1 + nu))
    assert sec.torsion_stiffness() == pytest.approx(g * h * tb ** 3 / 3, rel=1e-9)
    assert sec.stiffener_modulus == pytest.approx(e, rel=1e-9)


def test_axial_load_is_shared_at_uniform_strain():
    sec, wall = iso_section()
    nx = -250e3
    skin, blade = sec.skin_load(nx), sec.wall_load(wall, nx)
    assert skin * sec.pitch + blade * wall.width == pytest.approx(nx * sec.pitch, rel=1e-12)
    assert skin * sec.pitch + sec.stiffener_force(nx) == pytest.approx(nx * sec.pitch)
    assert sec.skin_share == pytest.approx(0.1 * 2e-3 / (0.1 * 2e-3 + 30e-3 * 3e-3))
    # same material: same stress in skin and blade
    assert skin / 2e-3 == pytest.approx(blade / 3e-3, rel=1e-12)


def test_wall_buckling_and_crippling_formulas():
    sec, wall = iso_section()
    D, b, length = wall.D, wall.width, 0.5
    assert wall.local_buckling_load(length) == pytest.approx(
        12 * D[2, 2] / b ** 2 + math.pi ** 2 * D[0, 0] / length ** 2)
    assert wall.crippling_ratio() == pytest.approx(1.63 * 10.0 ** -0.717)     # b/t = 10
    supported = sf.Wall("web", 60e-3, iso(3e-3), [None], "supported", 0.03, 90.0)
    assert supported.crippling_ratio() == pytest.approx(11.0 * 20.0 ** -1.124)
    Ds = supported.D
    assert supported.local_buckling_load(1.0) == pytest.approx(
        2 * math.pi ** 2 / 0.06 ** 2 * (math.sqrt(Ds[0, 0] * Ds[1, 1]) + Ds[0, 1]
                                        + 2 * Ds[2, 2]))
    stocky = sf.Wall("web", 6e-3, iso(3e-3), [None], "supported", 0.03, 90.0)
    assert stocky.crippling_ratio() == 1.0                # never above the material strength
    foot = sf.Wall("foot", 20e-3, iso(3e-3), [None], "attached", 0.0, 0.0)
    assert foot.crippling_ratio() == 1.0 and math.isinf(foot.local_buckling_load(1.0))


def test_column_is_euler_or_johnson():
    sec, _ = iso_section(fcu_override=5e9)                # crippling far above Euler
    load, kind, euler, crush = sec.column()
    assert kind == "euler" and load == pytest.approx(math.pi ** 2 * sec.EI / 0.5 ** 2)
    sec, wall = iso_section(fcu_override=300e6)
    load, kind, euler, crush = sec.column()
    fcc = wall.crippling_ratio() * 300e6
    assert crush == pytest.approx(fcc / 70e9 * sec.EA)
    assert kind == "johnson" and crush <= 2 * euler
    assert load == pytest.approx(crush * (1 - crush / (4 * euler)))
    assert load < min(euler, crush)
    # the two branches meet where the crippling load is twice the Euler load
    fixed, _ = iso_section(fcu_override=300e6, end_fixity=4.0)
    assert fixed.column()[2] == pytest.approx(4 * euler)
    no_strength, _ = iso_section()
    assert no_strength.column()[1] == "euler, no crippling data"


def test_fiber_compression_strength_of_a_wall():
    spec = spec_of()
    wall = spec.state(None).section.walls[0]
    fcu = wall.fiber_compression_strength()
    # between the laminate with no 0° plies and a unidirectional one
    xc = wall.strengths[0].xc
    assert 0.3 * xc < fcu < xc
    zero, angle = wall.share_of_45_and_0()
    assert zero == pytest.approx(12 / 22) and angle == pytest.approx(8 / 22)


# ---- the panel model -------------------------------------------------------------------
def test_no_stiffeners_is_the_plain_plate():
    plies = [clt.Ply(a, 0.15e-3, 150e9, 9e9, 5e9, 0.3) for a in (45, -45, 0, 90, 90, 0, -45, 45)]
    _, _, D = clt.abd(plies)
    panel = bk.StiffenedPanel(D, 0.5, 0.4, [0.1, 0.2, 0.3], 0.0, 0.0, terms=(12, 12))
    plain = bk.Panel(D, 0.5, 0.4, terms=(12, 12))
    for load in [(-1e3, 0, 0), (0, 0, 1e3), (-1e3, -200.0, 500.0)]:
        assert panel.factor(*load) == pytest.approx(plain.factor(*load), rel=1e-9)
    assert math.isinf(panel.factor(1e3, 0, 0))
    assert math.isinf(panel.factor())


def test_stiff_stiffeners_leave_skin_buckling_between_them():
    _, _, D = clt.abd(iso(2e-3))
    pitch, a = 0.1, 0.5
    # a long simply supported strip one pitch wide: N = 4 pi^2 D / b^2
    strip = 4 * math.pi ** 2 * D[0, 0] / pitch ** 2
    # equal bays: every bay is that strip
    equal = bk.StiffenedPanel(D, a, 4 * pitch, [pitch, 2 * pitch, 3 * pitch], 1e9, 0.0)
    assert equal.factor(-1.0) == pytest.approx(strip, rel=1e-3)
    # the screen's layout has half-width bays at the sides, which restrain the rest
    positions = [(i + 0.5) * pitch for i in range(4)]
    panel = bk.StiffenedPanel(D, a, 4 * pitch, positions, 1e9, 0.0)
    lam = panel.factor(-1.0)
    assert 1.05 * strip < lam < 1.15 * strip
    more = bk.StiffenedPanel(D, a, 8 * pitch, [(i + 0.5) * pitch for i in range(8)], 1e9, 0.0)
    assert strip < more.factor(-1.0) < 1.04 * strip           # less so in a wider panel
    # converged
    fine = bk.StiffenedPanel(D, a, 4 * pitch, positions, 1e9, 0.0, terms=(16, 60))
    assert fine.factor(-1.0) == pytest.approx(lam, rel=1e-3)
    # torsional stiffness restrains the skin at the stiffener lines and raises it
    clamped = bk.StiffenedPanel(D, a, 4 * pitch, positions, 1e9, 1e3)
    assert clamped.factor(-1.0) > 1.2 * lam


def test_stiffener_force_alone_gives_the_euler_column():
    """A skin too thin to matter, one stiffener at mid-width: the panel buckles when
    the stiffener reaches its Euler load."""
    _, _, D = clt.abd(iso(0.05e-3))
    a, width, ei = 0.5, 0.1, 50.0
    panel = bk.StiffenedPanel(D, a, width, [width / 2], ei, 0.0)
    euler = math.pi ** 2 * ei / a ** 2
    assert panel.factor(0.0, 0.0, 0.0, -1.0) == pytest.approx(euler, rel=0.01)


def test_published_stiffened_panels():
    bm = benchmarks.stiffened_tp2215().to_dict()
    assert bm["status"] == "pass" and bm["checked"] == 27
    factors = [r for r in bm["rows"] if "buckling load factor" in r["quantity"]]
    assert len(factors) == 18
    assert max(abs(r["deviation_pct"]) for r in factors) < 6.5
    smeared = [r for r in bm["rows"] if "smeared" in r["quantity"]]
    assert max(r["deviation_pct"] for r in smeared) > 40      # why it is not used


# ---- the screen --------------------------------------------------------------------------
def test_screen_reports_every_mode():
    report = screen.evaluate(spec_of())
    assert report["verdict"] == "PASS"
    lam = report["laminate"]["stiffened"]
    assert lam["stiffener"] == "blade" and lam["width_mm"] == 600
    assert 0 < lam["skin_share_of_axial_load"] < 1
    st = report["checks"]["stiffened"]
    case = st["load_cases"][0]
    assert set(case["modes"]) == set(screen.STIFFENED_MODES)
    assert all(m["margin_of_safety"] is not None for m in case["modes"].values())
    assert st["governing"]["mode"] == case["critical_mode"]
    # skin and stiffeners together carry the applied load
    total = case["skin_load_n_mm"] * 150 + case["stiffener_force_kn"] * 1e3
    assert total == pytest.approx(-300 * 150, rel=1e-4)
    bkl = report["checks"]["buckling"]
    assert bkl["stiffeners_modelled"] == 4 and bkl["load_cases"][0]["load_factor"] > 1.5
    assert any(f["check"] == "stiffened_method" for f in report["envelope"]["findings"])
    assert any("postbuckling" in x for x in report["not_covered"])
    html = render_html(report)
    for text in ("Stiffened panel", "Stiffeners", "Crippling", "Column", "Wall buckling"):
        assert text in html


def test_skin_strength_uses_the_skin_share():
    spec = spec_of()
    report = screen.evaluate(spec)
    share = report["laminate"]["stiffened"]["skin_share_of_axial_load"]
    plain = {k: v for k, v in BASE.items() if k != "stiffened"}
    plain["loads"] = [{"name": "comp", "nx": -300 * share}]
    alone = screen.evaluate(screen.ScreenSpec(plain))
    assert (report["checks"]["strength"]["load_cases"][0]["strength_ratio"]
            == pytest.approx(alone["checks"]["strength"]["load_cases"][0]["strength_ratio"],
                             rel=2e-3))


def test_tension_and_shear_do_not_load_the_stability_checks():
    report = screen.evaluate(spec_of(loads=[{"name": "tension", "nx": 300},
                                            {"name": "shear", "nxy": 60}]))
    tension, shear = report["checks"]["stiffened"]["load_cases"]
    assert tension["modes"]["stiffener_strength"]["margin_of_safety"] is not None
    for mode in ("stiffener_buckling", "crippling", "column"):
        assert tension["modes"][mode]["margin_of_safety"] is None
        assert shear["modes"][mode]["margin_of_safety"] is None
    cases = report["checks"]["buckling"]["load_cases"]
    assert cases[0]["load_factor"] is None            # tension along the stiffeners
    assert cases[1]["load_factor"] is not None         # shear buckles the skin


def test_a_heavier_load_fails_and_names_the_mode():
    report = screen.evaluate(spec_of(loads=[{"name": "comp", "nx": -900}]))
    assert report["verdict"] == "FAIL"
    assert any(r.startswith(("stiffened panel:", "buckling:")) for r in report["reasons"])
    assert report["exit_code"] != 0


def test_fcu_override_sets_the_crippling_strength():
    low = screen.evaluate(spec_of(stiffener={**BLADE, "fcu_mpa": 400}))
    crip = low["checks"]["stiffened"]["crippling"]
    assert crip["walls"][0]["fcu_mpa"] == 400
    assert crip["fcc_mpa"] == pytest.approx(400 * crip["walls"][0]["fcc_over_fcu"], rel=1e-3)
    default = screen.evaluate(spec_of())["checks"]["stiffened"]["crippling"]
    assert default["fcc_mpa"] > crip["fcc_mpa"]


def test_tee_and_hat_stiffeners():
    tee = screen.evaluate(spec_of(stiffener={
        "type": "tee", "height_mm": 35, "flange_width_mm": 24,
        "layup": "[45/-45/0_2/90/0_2/-45/45]s", "cap_layup": "[45/-45/0_4/-45/45]s"}))
    names = [w["name"] for w in tee["laminate"]["stiffened"]["walls"]]
    assert names == ["web", "cap flange"]
    assert tee["laminate"]["stiffened"]["walls"][1]["count"] == 2
    assert len(tee["checks"]["stiffened"]["crippling"]["walls"]) == 2
    assert tee["verdict"] in ("PASS", "MARGINAL", "FAIL")

    hat = screen.evaluate(spec_of(stiffener={
        "type": "hat", "height_mm": 30, "crown_width_mm": 25, "web_angle_deg": 75,
        "foot_width_mm": 30, "layup": "[45/-45/0/90/0/-45/45]s"}))
    walls = {w["name"]: w for w in hat["laminate"]["stiffened"]["walls"]}
    assert set(walls) == {"crown", "web", "foot"}
    assert walls["web"]["width_mm"] == pytest.approx(30 / math.sin(math.radians(75)), rel=1e-3)
    assert walls["foot"]["edges"] == "bonded to the skin"
    assert any(f["check"] == "stiffened_hat" for f in hat["envelope"]["findings"])
    # the feet are not crippling walls
    assert {w["wall"] for w in hat["checks"]["stiffened"]["crippling"]["walls"]} == {
        "crown", "web"}
    # a closed hat is far stiffer in torsion than the same walls open
    sec = spec_of(stiffener={"type": "hat", "height_mm": 30, "crown_width_mm": 25,
                             "layup": "[45/-45/0/90/0/-45/45]s"}).state(None).section
    open_walls = sum(4 * w.D[2, 2] * w.width * w.count for w in sec.walls)
    assert sec.torsion_stiffness() > 50 * open_walls


def test_a_foot_adds_stiffness_at_the_skin():
    bare = spec_of().state(None).section
    footed = spec_of(stiffener={**BLADE, "foot_width_mm": 40}).state(None).section
    assert footed.EA > bare.EA and footed.area_stiffener > bare.area_stiffener
    assert footed.zbar < bare.zbar                 # material added near the skin
    assert footed.skin_share < bare.skin_share


def test_findings_for_what_is_not_modelled():
    wide = screen.evaluate(spec_of(stiffened={"stiffener_count": 12}))
    assert wide["checks"]["buckling"]["stiffeners_modelled"] == screen.MAX_STIFFENERS_MODELLED
    assert any(f["check"] == "stiffened_width" for f in wide["envelope"]["findings"])
    bent = screen.evaluate(spec_of(loads=[{"name": "b", "nx": -100, "mx": 20}]))
    finding = next(f for f in bent["envelope"]["findings"] if f["check"] == "stiffened_moments")
    assert finding["severity"] == "marginal" and bent["verdict"] != "PASS"
    soft = screen.evaluate(spec_of(stiffener={**BLADE, "layup": "[45/-45/90/45/-45]s"}))
    assert any(f["check"] == "stiffened_crippling_range"
               for f in soft["envelope"]["findings"])
    close = screen.evaluate(spec_of(stiffened={"pitch_mm": 100}))
    assert any(f["check"] == "buckling_thin_plate" for f in close["envelope"]["findings"])


def test_width_or_count():
    assert spec_of(stiffened={"stiffener_count": None, "width_mm": 450}).stiffened["count"] == 3
    with pytest.raises(ConfigError, match="whole number of pitches"):
        spec_of(stiffened={"stiffener_count": None, "width_mm": 500})
    with pytest.raises(ConfigError, match="either width_mm"):
        spec_of(stiffened={"width_mm": 600})
    with pytest.raises(ConfigError, match="either width_mm"):
        spec_of(stiffened={"stiffener_count": None})


def test_config_errors():
    with pytest.raises(ConfigError, match="missing 'pitch_mm'"):
        spec_of(stiffened={"pitch_mm": None})
    with pytest.raises(ConfigError, match="leave `panel` out"):
        spec_of(panel={"a_mm": 600, "b_mm": 400})
    with pytest.raises(ConfigError, match="either `sandwich` or `stiffened`"):
        spec_of(sandwich={"core": "HRH10-3.0-1/8", "core_thickness_mm": 10})
    with pytest.raises(ConfigError, match="must be one of blade, tee, hat"):
        spec_of(stiffener={**BLADE, "type": "zee"})
    with pytest.raises(ConfigError, match="a blade has no cap"):
        spec_of(stiffener={**BLADE, "cap_layup": "[0/90]s"})
    with pytest.raises(ConfigError, match="does not apply to a blade"):
        spec_of(stiffener={**BLADE, "flange_width_mm": 20})
    with pytest.raises(ConfigError, match="a hat stiffener needs 'crown_width_mm'"):
        spec_of(stiffener={"type": "hat", "height_mm": 30, "layup": "[45/-45/0]s"})
    with pytest.raises(ConfigError, match="needs 'layup'"):
        spec_of(stiffener={"type": "blade", "height_mm": 30})
    with pytest.raises(ConfigError, match="wider than the pitch"):
        spec_of(stiffener={"type": "hat", "height_mm": 30, "crown_width_mm": 140,
                           "foot_width_mm": 20, "layup": "[45/-45/0]s"})
    with pytest.raises(ConfigError, match="unknown key 'pitch'"):
        spec_of(stiffened={"pitch": 100})


def test_suggest_changes_the_skin_and_keeps_the_stiffeners():
    spec = spec_of(layup="[45/-45/0/90]s", loads=[{"name": "comp", "nx": -260},
                                                  {"name": "shear", "nxy": 60}])
    assert screen.evaluate(spec)["verdict"] == "FAIL"
    result = sg.suggest(spec, max_evaluations=1500)
    assert result["status"] in ("found", "improved_only")
    better = spec.with_layup(result["suggestion"]["angles"])
    assert better.stiffened["web_angles"] == spec.stiffened["web_angles"]
    assert len(better.plies) > len(spec.plies)
    if result["status"] == "found":
        assert screen.evaluate(better)["verdict"] == "PASS"


def test_example_config_runs(tmp_path):
    config = CONFIGS / "stiffened-skin-blade.yaml"
    assert main(["screen", str(config), "--out", str(tmp_path)]) == 0
    html = (tmp_path / "stiffened-skin-blade" / "report.html").read_text()
    assert "Stiffeners" in html and "Force per stiffener" in html
