"""Load tables, environmental conditions and thermal residual stress."""
import json
import math

import numpy as np
import pytest
import yaml

from plygate.cli import main
from plygate.common import ConfigError
from plygate.laminate import clt, loads, screen

MAT = {"name": "test-tape", "e1_gpa": 150.0, "e2_gpa": 9.0, "g12_gpa": 5.0, "nu12": 0.3,
       "ply_thickness_mm": 0.2, "xt_mpa": 2400.0, "xc_mpa": 1500.0, "yt_mpa": 60.0,
       "yc_mpa": 200.0, "s12_mpa": 90.0, "alpha1_per_c": -0.5e-6, "alpha2_per_c": 30e-6,
       "condition": "RTD",
       "conditions": {"ETW": {"temperature_c": 121.0, "e2_gpa": 7.5, "g12_gpa": 3.8,
                              "xc_mpa": 1100.0, "yt_mpa": 50.0, "s12_mpa": 70.0,
                              "design_strain": {"compression": 3200, "tension": 4500}}}}


def base(**over):
    cfg = {"name": "P101", "material": dict(MAT), "layup": "[45/-45/0/90]2s",
           "panel": {"a_mm": 500, "b_mm": 200},
           "loads": [{"name": "LC1", "nx": -120, "nxy": 30}]}
    cfg.update(over)
    return cfg


def evaluate(cfg, **kw):
    return screen.evaluate(screen.ScreenSpec(cfg, **kw))


TABLE = """# exported from the wing model, element forces in material axes
panel,load_case,type,nx,ny,nxy,mx
P101,LC1 pull-up,limit,-120,,30,
P101,LC2 gust,limit,-60,-20,55,
P101,LC3 crash,ultimate,-150,0,0,2.5
P102,LC1 pull-up,limit,-400,0,0,
"""


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "wing_loads.csv"
    path.write_text(TABLE, encoding="utf-8")
    return path


# ---- loads table -------------------------------------------------------------
def test_table_rows_become_load_cases_for_the_named_panel(table):
    cases, source = loads.load_cases(table, panel="P101")
    assert [c["name"] for c in cases] == ["LC1 pull-up", "LC2 gust", "LC3 crash"]
    assert cases[0] == {"name": "LC1 pull-up", "type": "limit", "nx": -120.0, "nxy": 30.0}
    assert cases[2]["type"] == "ultimate" and cases[2]["mx"] == 2.5
    assert source["rows_used"] == 3 and source["rows_in_file"] == 4
    assert source["panel"] == "P101" and len(source["sha256"]) == 64


def test_a_table_gives_the_same_report_as_the_same_loads_written_inline(table):
    inline = evaluate(base(loads=[
        {"name": "LC1 pull-up", "nx": -120, "nxy": 30},
        {"name": "LC2 gust", "nx": -60, "ny": -20, "nxy": 55},
        {"name": "LC3 crash", "type": "ultimate", "nx": -150, "mx": 2.5}]))
    cfg = base(loads_file=str(table))
    del cfg["loads"]
    from_table = evaluate(cfg)
    assert from_table["verdict"] == inline["verdict"]
    for check in ("strength", "buckling"):
        a = [c["margin_of_safety"] for c in inline["checks"][check]["load_cases"]]
        b = [c["margin_of_safety"] for c in from_table["checks"][check]["load_cases"]]
        assert a == b
    assert from_table["config"]["loads_file"]["file"] == "wing_loads.csv"
    assert from_table["checks"]["buckling"]["governing"]["name"] in (
        "LC1 pull-up", "LC2 gust", "LC3 crash")


def test_the_panel_defaults_to_the_config_name_and_can_be_overridden(table):
    cfg = base(loads_file=str(table))
    del cfg["loads"]
    assert len(screen.ScreenSpec(cfg).loads) == 3
    assert len(screen.ScreenSpec(cfg, loads_panel="P102").loads) == 1
    cfg["loads_file"] = {"path": str(table), "panel": "P102"}
    assert screen.ScreenSpec(cfg).loads[0]["input"]["nx"] == -400


def test_pound_inch_tables_are_converted(tmp_path):
    path = tmp_path / "loads.csv"
    path.write_text("load_case,nx,mx\nLC1,-1000,10\n", encoding="utf-8")
    cases, source = loads.load_cases(path, units="lbf_in")
    assert cases[0]["nx"] == pytest.approx(-175.1268352)
    assert cases[0]["mx"] == pytest.approx(44.482216153)
    assert source["units"] == "lbf/in and lbf" and source["panel"] is None


@pytest.mark.parametrize("text, message", [
    ("panel,load_case,nx\nP9,LC1,-1\n", "no rows for panel 'P101'"),
    ("load_case,nx,nz\nLC1,-1,2\n", "unknown column 'nz'"),
    ("load_case,nx\nLC1,-1\nLC1,-2\n", "appears more than once"),
    ("load_case,nx\nLC1,abc\n", "expected a number"),
    ("nx,ny\n-1,0\n", "needs a 'load_case' column"),
    ("load_case,type\nLC1,limit\n", "no load columns"),
    ("load_case,nx\n", "no rows"),
    ("load_case,nx\n,-5\n", "has no name"),
])
def test_a_bad_table_is_an_error_that_says_what_is_wrong(tmp_path, text, message):
    path = tmp_path / "loads.csv"
    path.write_text(text, encoding="utf-8")
    cfg = base(loads_file=str(path))
    del cfg["loads"]
    with pytest.raises(ConfigError, match=message):
        screen.ScreenSpec(cfg)


def test_a_table_with_panels_needs_to_know_which_panel(table):
    with pytest.raises(ConfigError, match="say which panel"):
        loads.load_cases(table)


def test_many_failing_load_cases_do_not_flood_the_reasons(tmp_path):
    path = tmp_path / "loads.csv"
    rows = "\n".join(f"LC{i},{-300 - i}" for i in range(40))
    path.write_text("load_case,nx\n" + rows + "\n", encoding="utf-8")
    cfg = base(loads_file=str(path))
    del cfg["loads"]
    report = evaluate(cfg)
    buckling = [r for r in report["reasons"] if r.startswith("buckling:")]
    assert len(buckling) == screen.MAX_REASONS_PER_CHECK + 1
    assert "LC39" in buckling[0]                      # the lowest margin comes first
    assert "35 more load cases" in buckling[-1]
    assert report["checks"]["buckling"]["load_case_count"] == 40
    assert report["checks"]["buckling"]["governing"]["name"] == "LC39"


def test_command_line_loads_and_batch_over_all_panels(table, tmp_path, capsys):
    cfg = base()
    del cfg["loads"]
    config = tmp_path / "skin.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    code = main(["screen", str(config), "--out", str(out), "--loads", str(table),
                 "--loads-panel", "P102"])
    report = json.loads((out / "P101" / "screening_report.json").read_text(encoding="utf-8"))
    assert code == report["exit_code"]
    assert report["config"]["loads_file"]["panel"] == "P102"
    assert "wing_loads.csv" in (out / "P101" / "report.html").read_text(encoding="utf-8")

    batch = tmp_path / "batch"
    main(["batch", str(config), "--out", str(batch), "--loads", str(table), "--all-panels"])
    summary = json.loads((batch / "batch_summary.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in summary["results"]] == ["P101@P101", "P101@P102"]
    for row in summary["results"]:
        assert (batch / row["report"]).exists()
    assert summary["results"][1]["verdict"] == "FAIL"    # P102 carries 400 N/mm
    capsys.readouterr()
    assert main(["batch", str(config), "--out", str(batch), "--all-panels"]) == 5


# ---- environmental conditions ---------------------------------------------------
def test_a_condition_uses_that_conditions_properties():
    report = evaluate(base(condition="ETW"))
    wet = dict(MAT, **MAT["conditions"]["ETW"])
    for key in ("conditions", "condition", "temperature_c", "design_strain"):
        wet.pop(key, None)
    same = evaluate(base(material=wet))
    a = report["checks"]["strength"]["load_cases"][0]
    b = same["checks"]["strength"]["load_cases"][0]
    assert a["margin_of_safety"] == b["margin_of_safety"]
    assert (report["checks"]["buckling"]["load_cases"][0]["load_factor"]
            == same["checks"]["buckling"]["load_cases"][0]["load_factor"])
    assert report["laminate"]["condition"] == "ETW"


def test_each_load_case_can_have_its_own_condition():
    report = evaluate(base(loads=[{"name": "dry", "nx": -120, "nxy": 30},
                                  {"name": "wet", "nx": -120, "nxy": 30,
                                   "condition": "ETW"}]))
    dry, wet = report["checks"]["strength"]["load_cases"]
    assert wet["condition"] == "ETW" and "condition" not in dry
    assert wet["margin_of_safety"] < dry["margin_of_safety"]
    bd, bw = report["checks"]["buckling"]["load_cases"]
    assert bw["load_factor"] < bd["load_factor"]          # the wet matrix is softer
    assert "ETW" in report["laminate"]["by_condition"]


def test_an_unknown_condition_is_an_error_that_lists_the_ones_available():
    with pytest.raises(ConfigError, match="no data for condition 'CTD'. It has: RTD, ETW"):
        screen.ScreenSpec(base(condition="CTD"))
    with pytest.raises(ConfigError, match=r"loads\[0\].condition"):
        screen.ScreenSpec(base(loads=[{"name": "x", "nx": -1, "condition": "hot"}]))


def test_design_strain_from_the_material_applies_per_condition_and_the_config_wins():
    cfg = base(loads=[{"name": "dry", "nx": -400}, {"name": "wet", "nx": -400,
                                                     "condition": "ETW"}], panel=None)
    report = evaluate(cfg)
    ds = report["checks"]["design_strain"]
    assert [c["name"] for c in ds["load_cases"]] == ["wet"]      # RTD has no cutoff
    assert ds["source"] == "material data"
    assert ds["load_cases"][0]["allowable_microstrain"]["compression"] == 3200
    assert ds["load_cases"][0]["governing"] == "compression"

    cfg["criteria"] = {"design_strain": {"compression": 2000}}
    ds = evaluate(cfg)["checks"]["design_strain"]
    assert [c["name"] for c in ds["load_cases"]] == ["dry", "wet"]
    assert ds["source"] == "config"
    assert all(c["allowable_microstrain"] == {"compression": 2000} for c in ds["load_cases"])


# ---- thermal residual stress ------------------------------------------------------
def q_matrix():
    e1, e2, g12, nu12 = 150e9, 9e9, 5e9, 0.3
    d = 1 - nu12 * nu12 * e2 / e1
    return e1 / d, e2 / d, nu12 * e2 / d


def cross_ply_strain(delta_t):
    """Free strain of a [0/90]s laminate with equal 0 and 90 thickness, from the
    force balance of the two ply groups written out by hand."""
    q11, q22, q12 = q_matrix()
    a1, a2 = -0.5e-6, 30e-6
    return (a1 * (q11 + q12) + a2 * (q22 + q12)) * delta_t / (q11 + q22 + 2 * q12)


def test_a_unidirectional_laminate_expands_freely_with_no_residual_stress():
    report = evaluate(base(layup="[0]8", loads=[], panel=None,
                           thermal={"delta_t_c": -150},
                           rules={"ten_percent": "off", "max_contiguous": "off"}))
    thermal = report["laminate"]["thermal"]
    assert thermal["laminate_cte_per_c"]["x"] == pytest.approx(-0.5e-6)
    assert thermal["laminate_cte_per_c"]["y"] == pytest.approx(30e-6)
    assert not thermal["residual"][0]["residual_strength_usage"]


def test_cross_ply_residual_stress_matches_the_hand_force_balance():
    delta_t = -150.0
    spec = screen.ScreenSpec(base(layup="[0/90]s", loads=[], panel=None,
                                  thermal={"delta_t_c": delta_t}))
    state = spec.state(None)
    eps0, kappa, unit = state.thermal_unit()
    e = cross_ply_strain(1.0)
    assert eps0[0] == pytest.approx(e, rel=1e-12)
    assert eps0[1] == pytest.approx(e, rel=1e-12)
    assert np.abs(kappa).max() < 1e-12
    q11, q22, q12 = q_matrix()
    a1, a2 = -0.5e-6, 30e-6
    sigma2 = (q12 * (e - a1) + q22 * (e - a2)) * delta_t       # transverse, in a 0 ply
    sigma1 = (q11 * (e - a1) + q12 * (e - a2)) * delta_t
    zero_ply = unit[0]["stress_12"] * delta_t
    assert zero_ply[1] == pytest.approx(sigma2, rel=1e-10)
    assert zero_ply[0] == pytest.approx(sigma1, rel=1e-10)
    assert sigma2 > 30e6                 # tension across the fibers after cooling
    # the two ply groups balance: no net force
    total = sum(s["stress_xy"] for s in unit[::2])
    assert np.abs(total).max() < 1e-6 * abs(sigma2 / delta_t)
    report = screen.evaluate(spec)
    residual = report["laminate"]["thermal"]["residual"][0]
    assert residual["delta_t_c"] == delta_t
    assert residual["residual_critical"]["stress_12_mpa"][1] == pytest.approx(sigma2 / 1e6,
                                                                               abs=1e-3)
    assert 0.3 < residual["residual_strength_usage"] < 1.0
    assert any(f["check"] == "residual_stress" for f in report["envelope"]["findings"])


def test_residual_stress_takes_margin_from_the_applied_load():
    """Maximum stress, cross-ply in tension: the 90 plies crack when the applied
    transverse stress reaches Yt minus the residual tension."""
    cfg = base(layup="[0/90]s", panel=None, loads=[{"name": "pull", "nx": 100}],
               criteria={"failure": "max_stress", "factor_of_safety": 1.0})
    cold = evaluate(dict(cfg, thermal={"delta_t_c": -150}))
    plain = evaluate(cfg)
    case_cold = cold["checks"]["strength"]["load_cases"][0]
    case_plain = plain["checks"]["strength"]["load_cases"][0]
    assert case_cold["critical"]["angle_deg"] == 90 and case_cold["critical"]["mode"] == "matrix tension"
    applied = case_plain["critical"]["stress_12_mpa"][1]               # MPa at load factor 1
    residual = case_cold["critical"]["residual_stress_12_mpa"][1]
    assert case_plain["strength_ratio"] == pytest.approx(60.0 / applied, rel=1e-3)
    assert case_cold["strength_ratio"] == pytest.approx((60.0 - residual) / applied, rel=1e-3)
    assert case_cold["delta_t_c"] == -150
    assert case_cold["strength_ratio"] < 0.5 * case_plain["strength_ratio"]


@pytest.mark.parametrize("criterion", ["tsai_wu", "max_stress", "max_strain", "tsai_hill",
                                       "hashin"])
def test_with_no_temperature_change_every_criterion_is_unchanged(criterion):
    cfg = base(criteria={"failure": criterion})
    a = evaluate(cfg)["checks"]["strength"]["load_cases"][0]
    b = evaluate(dict(cfg, thermal={"delta_t_c": 1e-9}))["checks"]["strength"]["load_cases"][0]
    assert a["strength_ratio"] == pytest.approx(b["strength_ratio"], rel=1e-6)


def test_a_quasi_isotropic_laminate_expands_equally_in_every_direction():
    thermal = evaluate(base(thermal={"delta_t_c": -100}))["laminate"]["thermal"]
    cte = thermal["laminate_cte_per_c"]
    assert cte["x"] == pytest.approx(cte["y"], rel=1e-9)
    assert abs(cte["xy"]) < 1e-12
    assert thermal["residual"][0]["residual_curvature_per_m"] == [0.0, 0.0, 0.0]
    assert "warp_estimate_mm" not in thermal["residual"][0]


def test_an_unsymmetric_laminate_warps_when_it_cools():
    report = evaluate(base(layup="[0_4/90_4]", thermal={"delta_t_c": -150}))
    residual = report["laminate"]["thermal"]["residual"][0]
    kx, ky, kxy = residual["residual_curvature_per_m"]
    assert kx == pytest.approx(-ky, rel=1e-6) and abs(kx) > 0.5       # a saddle
    assert residual["warp_estimate_mm"] > 5
    assert any(f["check"] == "warp" for f in report["envelope"]["findings"])


def test_cure_and_condition_temperatures_set_the_temperature_change():
    cfg = base(thermal={"cure_temperature_c": 177, "service_temperature_c": 21},
               loads=[{"name": "dry", "nx": -100}, {"name": "wet", "nx": -100,
                                                    "condition": "ETW"},
                      {"name": "own", "nx": -100, "delta_t_c": -230}])
    spec = screen.ScreenSpec(cfg)
    assert [lc["delta_t"] for lc in spec.loads] == [-156.0, -56.0, -230.0]
    assert spec.default_delta_t() == -156.0
    report = screen.evaluate(spec)
    residual = report["laminate"]["thermal"]["residual"]
    assert [(c["condition"], c["delta_t_c"]) for c in residual] == [
        ("RTD", -156.0), ("ETW", -56.0), ("RTD", -230.0)]
    assert "Temperature change from stress-free" in __import__(
        "plygate.html_report", fromlist=["render_html"]).render_html(report)


@pytest.mark.parametrize("thermal, message", [
    ({"delta_t_c": -100, "cure_temperature_c": 177}, "either delta_t_c or"),
    ({"service_temperature_c": 20}, "needs cure_temperature_c"),
    ({"cure_temp_c": 177}, "unknown key 'cure_temp_c'"),
])
def test_thermal_settings_are_checked(thermal, message):
    with pytest.raises(ConfigError, match=message):
        screen.ScreenSpec(base(thermal=thermal))


def test_a_temperature_change_needs_expansion_coefficients():
    mat = {k: v for k, v in MAT.items() if not k.startswith("alpha")}
    mat.pop("conditions")
    with pytest.raises(ConfigError, match="alpha1_per_c and alpha2_per_c are missing"):
        screen.ScreenSpec(base(material=mat, thermal={"delta_t_c": -100}))
    with pytest.raises(ConfigError, match="give both alpha1_per_c and alpha2_per_c"):
        screen.ScreenSpec(base(material=dict(mat, alpha1_per_c=1e-6)))
    with pytest.raises(ConfigError, match="no service temperature"):
        screen.ScreenSpec(base(material=dict(mat, alpha1_per_c=0, alpha2_per_c=3e-5),
                               thermal={"cure_temperature_c": 177}))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_loads_table_in_the_encodings_excel_writes(tmp_path, encoding):
    path = tmp_path / "loads.csv"
    path.write_bytes("load_case,nx,nxy\nLC1 80 °C soak,-52,14\nLC2,38,-9\n".encode(encoding))
    rows, columns = loads.read_table(path)
    assert columns == ["name", "nx", "nxy"]
    assert [r["name"] for r in rows] == ["LC1 80 °C soak", "LC2"]
    assert rows[0]["nx"] == -52


def test_config_saved_in_the_windows_code_page(tmp_path):
    """Notepad's ANSI encoding: a degree sign in a note must not break the run."""
    path = tmp_path / "ansi.yaml"
    path.write_bytes('name: ansi\nmaterial: IM7/8552\nlayup: "[45/-45/0/90]s"\n'
                     'notes: cured at 177 °C\n'.encode("cp1252"))
    assert main(["screen", str(path), "--out", str(tmp_path / "out"), "--no-html"]) == 0
    report = json.loads((tmp_path / "out" / "ansi" / "screening_report.json")
                        .read_text(encoding="utf-8"))
    assert report["config"]["notes"] == "cured at 177 °C"
