"""The in-browser design screen (scripts/site/plymath.js) against the Python tool.

The interactive pages of the site recompute the screen in JavaScript.  These
tests run that file under Node and require it to agree with plygate.laminate:
same ply sequence, same verdict, same margins, same buckling load factor.
Skipped when Node.js is not installed.
"""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from plygate.common import ConfigError
from plygate.laminate import screen
from plygate.laminate.layup import parse_layup
from plygate.laminate.materials import resolve

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

JS = Path(__file__).resolve().parents[1] / "scripts" / "site" / "plymath.js"

DRIVER = """
const P = require(process.argv[1]);
const req = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};
out.layups = req.layups.map(function (text) {
  try { return {angles: P.parseLayup(text)}; } catch (e) { return {error: e.message}; }
});
out.screens = req.screens.map(function (cfg) {
  const r = P.screen(cfg);
  const b = r.buckling || {}, s = r.strength || {};
  const fin = function (v) { return (v === undefined || !isFinite(v)) ? null : v; };
  return {verdict: r.verdict, angles: r.angles, thickness_mm: r.thickness_mm,
          A: r.A, D: r.D, rules: r.rules.map(function (x) { return [x.id, x.status]; }),
          strength_status: s.status, strength_ratio: fin(s.strength_ratio),
          fiber_ratio: fin(s.fiber_strength_ratio),
          critical: s.critical ? [s.critical.angle_deg, s.critical.mode_class] : null,
          buckling_status: b.status || null, load_factor: fin(b.load_factor),
          findings: r.findings.map(function (f) { return f.check; }).sort()};
});
out.yaml = req.screens.map(function (cfg) { return P.toYaml(cfg, null); });
out.library_yaml = P.toYaml(req.screens[1], "IM7/8552");
console.log(JSON.stringify(out));
"""

MATERIAL_FIELDS = ("e1_gpa", "e2_gpa", "g12_gpa", "nu12", "ply_thickness_mm",
                   "xt_mpa", "xc_mpa", "yt_mpa", "yc_mpa", "s12_mpa")
TEST_CARBON = {"e1_gpa": 140, "e2_gpa": 10, "g12_gpa": 5, "nu12": 0.3,
               "ply_thickness_mm": 0.125, "xt_mpa": 2000, "xc_mpa": 1200,
               "yt_mpa": 50, "yc_mpa": 200, "s12_mpa": 80}


def library(name):
    m = resolve(name)
    return {"e1_gpa": m.e1 / 1e9, "e2_gpa": m.e2 / 1e9, "g12_gpa": m.g12 / 1e9,
            "nu12": m.nu12, "ply_thickness_mm": m.ply_thickness * 1e3,
            "xt_mpa": m.xt / 1e6, "xc_mpa": m.xc / 1e6, "yt_mpa": m.yt / 1e6,
            "yc_mpa": m.yc / 1e6, "s12_mpa": m.s12 / 1e6}


def case(layup, a=600, b=200, edges="simply_supported", nx=0.0, ny=0.0, nxy=0.0,
         material=None, fos=1.5, knockdown=1.0, panel=True):
    return {"material": material or TEST_CARBON, "layup": layup,
            "panel": {"a_mm": a, "b_mm": b, "edges": edges} if panel else None,
            "load": {"nx": nx, "ny": ny, "nxy": nxy},
            "factor_of_safety": fos, "strength_knockdown": knockdown}


SCREENS = {
    "pass": case("[45/-45/0/90]2s", nx=-15, nxy=4),
    "library-pass": case("[45/-45/0/90]2s", nx=-60, nxy=20, material=library("IM7/8552")),
    "buckling-fail": case("[45/-45/0/90]2s", nx=-160, nxy=20, material=library("IM7/8552")),
    "tension": case("[45/-45/0/90]2s", nx=300, material=library("IM7/8552")),
    "strength-fail": case("[45/-45/0/90]s", nx=900, panel=False),
    "matrix-crack": case("[0/90]2s", nx=260, panel=False),
    "pure-shear": case("[45/-45/0/90]2s", nxy=40),
    "negative-shear": case("[45/-45/0/90]2s", nxy=-40),
    "biaxial": case("[45/-45/0/90]2s", a=300, b=300, nx=-20, ny=-10, nxy=7),
    "clamped": case("[45/-45/0/90]2s", edges="clamped", nx=-60, nxy=10),
    "clamped-x": case("[45/-45/0/90]2s", edges="clamped_x_ends", nx=-40),
    "clamped-y": case("[45/-45/0/90]2s", a=200, b=500, edges="clamped_y_ends", ny=-30),
    "long-panel": case("[45/-45/0/90]2s", a=1500, b=150, nx=-80),
    "rule-violations": case("[45/-45/0_6]s", nx=-20),
    "unsymmetric": case("[0/90/45/-45/0/90/0/90]T", a=400, b=300, nx=-4),
    "angle-ply": case("[30/-30]4s", a=400, b=250, nx=-25, nxy=8),
    "unbalanced": case("[45/0/90/45]s", nx=-8),
    "thick": case("[45/-45/0/90]5s", a=120, b=90, nx=-200),
    "moderately-thick": case("[45/-45/0/90]3s", a=300, b=120, nx=-100),
    "fiber-compression": case("[0_4/45/-45/90/0]s", nx=-900, panel=False),
    "knockdown": case("[0_4/45/-45/90/0]s", nx=-900, knockdown=0.8, panel=False),
    "no-factor": case("[45/-45/0/90]2s", nx=-30, nxy=10, fos=1.0),
}

LAYUPS = ["[45/-45/0/90]s", "[0/90]2s", "[0/90]s2", "[0_2/±45/90]s", "[(0/90)3/45]T",
          "[0/45/90b]s", "[±45_2/0_3/90]s", "[∓30/0]s", "[+-45/0]s", "[-+45/0]s",
          "[0, 45, -45, 90]", "[(±45)2/0_2]s", "[135/-135/180]", "[22.5/-22.5]2s",
          "[ 0 / 90 ]S", "[0/90]3", "[(0/90)_2]s",
          # malformed: both sides must refuse
          "0/90", "[0//90]s", "[0/90b/45]s", "[0/(90]s", "[abc]", "[]", "[0/90b]2s",
          "[0_0]"]


@pytest.fixture(scope="module")
def js():
    proc = subprocess.run([NODE, "-e", DRIVER, str(JS)],
                          input=json.dumps({"layups": LAYUPS,
                                            "screens": list(SCREENS.values())}),
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    return {"layups": dict(zip(LAYUPS, out["layups"])),
            "screens": dict(zip(SCREENS, out["screens"])),
            "yaml": dict(zip(SCREENS, out["yaml"])), "library_yaml": out["library_yaml"]}


@pytest.mark.parametrize("text", LAYUPS)
def test_layup_notation_matches(js, text):
    got = js["layups"][text]
    try:
        expected = parse_layup(text)
    except ConfigError:
        assert "error" in got, f"JavaScript accepted {text!r}: {got}"
        return
    assert got.get("angles") == pytest.approx(expected), got


def reference(cfg):
    config = {"name": "case", "material": {"name": "m", **cfg["material"]},
              "layup": cfg["layup"],
              "loads": [{"name": "LC1", "type": "limit", **cfg["load"]}],
              "criteria": {"factor_of_safety": cfg["factor_of_safety"],
                           "strength_knockdown": cfg["strength_knockdown"]}}
    if cfg["panel"]:
        config["panel"] = cfg["panel"]
    return screen.evaluate(screen.ScreenSpec(config))


@pytest.mark.parametrize("name", list(SCREENS))
def test_screen_matches(js, name):
    got, ref = js["screens"][name], reference(SCREENS[name])
    assert got["verdict"] == ref["verdict"]
    assert got["thickness_mm"] == pytest.approx(ref["laminate"]["thickness_mm"], rel=1e-9)
    assert [[r["id"], r["status"]] for r in ref["checks"]["design_rules"]["rules"]] == got["rules"]
    for i in range(3):
        for j in range(3):
            assert got["A"][i][j] / 1e3 == pytest.approx(
                ref["laminate"]["A_N_per_mm"][i][j], rel=1e-6, abs=2e-3)
            assert got["D"][i][j] * 1e3 == pytest.approx(
                ref["laminate"]["D_N_mm"][i][j], rel=1e-6, abs=2e-3)

    lc = ref["checks"]["strength"]["load_cases"][0]
    assert got["strength_status"] == lc["status"]
    assert got["strength_ratio"] == pytest.approx(lc["strength_ratio"], rel=1e-4)
    assert got["fiber_ratio"] == pytest.approx(lc["fiber_strength_ratio"], rel=1e-4)
    crit = lc["critical"]
    # plies at one angle carry identical stress under membrane load, so which of
    # them is named is a rounding tie: compare the angle and the mode
    assert got["critical"] == [crit["angle_deg"], crit["mode_class"]]

    buckling = ref["checks"]["buckling"]
    assert got["buckling_status"] == buckling["status"]
    if buckling["status"] != "not_evaluated":
        expected = buckling["load_cases"][0]["load_factor"]
        if expected is None:
            assert got["load_factor"] is None
        else:
            assert got["load_factor"] == pytest.approx(expected, rel=1e-4)
    assert got["findings"] == sorted(f["check"] for f in ref["envelope"]["findings"])


def test_the_suite_exercises_every_verdict_and_both_buckling_outcomes(js):
    verdicts = {r["verdict"] for r in js["screens"].values()}
    assert verdicts == {"PASS", "MARGINAL", "FAIL"}
    factors = [r["load_factor"] for r in js["screens"].values() if r["load_factor"]]
    assert any(f < 1.5 for f in factors) and any(f > 1.5 for f in factors)
    assert all(math.isfinite(f) for f in factors)


@pytest.mark.parametrize("name", list(SCREENS))
def test_the_config_the_page_writes_gives_the_same_verdict_from_the_tool(js, name):
    """The playground shows a YAML config 'for the command line': it must load
    in the strict loader and screen to the verdict the page displayed."""
    config = yaml.safe_load(js["yaml"][name])
    report = screen.evaluate(screen.ScreenSpec(config))
    assert report["verdict"] == js["screens"][name]["verdict"]


def test_the_config_can_name_a_library_material(js):
    config = yaml.safe_load(js["library_yaml"])
    assert config["material"] == "IM7/8552"
    report = screen.evaluate(screen.ScreenSpec(config))
    assert report["verdict"] == js["screens"]["library-pass"]["verdict"]
