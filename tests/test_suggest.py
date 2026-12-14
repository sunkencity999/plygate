"""`plygate suggest`: a greedy search for the lightest layup change that passes."""
from pathlib import Path

import pytest
import yaml

from plygate import suggest as sg
from plygate.cli import main
from plygate.common import ConfigError
from plygate.laminate import screen
from plygate.laminate.layup import is_symmetric, parse_layup, to_notation

CONFIGS = Path(__file__).parent.parent / "configs" / "screen"


@pytest.mark.parametrize("angles", [
    [45, -45, 0, 90, 90, 0, -45, 45], [45, -45, 0, 0, 90, 0, 0, -45, 45], [0, 45, 90],
    [0], [0, 0, 0, 0], [45, -45, 0, 90, 0, 90, -45, 45, 45, -45, 90, 0, 90, 0, -45, 45],
    [30, -30, 0, 0, 0, -30, 30], [12.5, -12.5]])
def test_notation_round_trip(angles):
    text = to_notation(angles)
    assert parse_layup(text) == [float(a) for a in angles]
    assert text.endswith("]s") == is_symmetric(angles)


def balanced(angles):
    return all(angles.count(a) == angles.count(-a) for a in angles if a not in (0, 90))


def test_buckling_failure_gets_a_passing_layup(tmp_path):
    result = sg.run_suggest(CONFIGS / "skin-panel-buckling-fail.yaml", tmp_path, quiet=True)
    assert result["status"] == "found" and result["exit_code"] == 0
    assert result["original"]["verdict"] == "FAIL"
    s = result["suggestion"]
    assert s["verdict"] == "PASS" and s["plies_added"] > 0
    assert s["plies"] == result["original"]["plies"] + s["plies_added"]
    assert is_symmetric(s["angles"]) and balanced(s["angles"])
    assert s["ply_mass_kg_m2"] > result["original"]["ply_mass_kg_m2"]
    assert "not proven" in result["note"]
    # the config it wrote is the same screen with the new layup, and it passes
    written = yaml.safe_load(Path(result["suggested_config"]).read_text(encoding="utf-8"))
    original = yaml.safe_load((CONFIGS / "skin-panel-buckling-fail.yaml").read_text())
    assert written["layup"] == s["layup"] and parse_layup(written["layup"]) == s["angles"]
    assert written["loads"] == original["loads"] and written["panel"] == original["panel"]
    assert screen.evaluate(screen.load_spec(result["suggested_config"]))["verdict"] == "PASS"
    assert Path(result["suggested_report"]).exists()
    assert Path(result["suggestion_file"]).exists()
    # taking any more plies out would stop it passing: remove one 0 or 90 from the half
    spec = screen.load_spec(CONFIGS / "skin-panel-buckling-fail.yaml")
    half = s["angles"][: len(s["angles"]) // 2]
    for i, a in enumerate(half):
        if a in (0, 90):
            lighter = half[:i] + half[i + 1:]
            report = screen.evaluate(spec.with_layup(lighter + lighter[::-1]))
            assert report["verdict"] != "PASS"


def test_rule_violations_are_fixed_without_adding_weight(tmp_path):
    result = sg.run_suggest(CONFIGS / "spar-cap-rule-violations.yaml", tmp_path, quiet=True)
    s = result["suggestion"]
    assert result["status"] == "found" and s["verdict"] == "PASS"
    assert s["plies_added"] <= 0
    assert set(s["moduli_gpa"]) == {"Ex", "Ey", "Gxy"}
    assert s["plies_by_angle"].get("90", 0) >= 2            # the 10% rule needed 90s


def test_search_is_repeatable():
    spec = screen.load_spec(CONFIGS / "skin-panel-buckling-fail.yaml")
    assert sg.suggest(spec) == sg.suggest(spec)


def test_a_passing_layup_is_left_alone():
    result = sg.suggest(screen.load_spec(CONFIGS / "skin-panel-pass.yaml"))
    assert result["status"] == "already_passes" and "suggestion" not in result
    assert result["search"]["layups_evaluated"] == 1


def test_a_verdict_that_is_not_about_the_layup():
    result = sg.suggest(screen.load_spec(CONFIGS / "thick-fitting-out-of-range.yaml"))
    assert result["status"] == "none" and "suggestion" not in result
    assert "limits of the method" in result["note"]


def test_unsymmetric_layup_is_made_symmetric():
    raw = {"name": "u", "material": "IM7/8552", "layup": "[0/45/90/-45/0/45/90/-45]T",
           "loads": [{"name": "lc", "nx": 100}]}
    result = sg.suggest(screen.ScreenSpec(raw))
    assert result["original"]["verdict"] != "PASS"
    assert result["status"] == "found"
    assert is_symmetric(result["suggestion"]["angles"]) and balanced(result["suggestion"]["angles"])
    assert result["suggestion"]["plies"] <= 8


def test_sandwich_faces_are_searched_and_stay_mirrored():
    raw = {"name": "sw", "material": "IM7/8552", "layup": "[45/-45/0/90]",
           "sandwich": {"core": "HRH10-3.0-1/8", "core_thickness_mm": 12.7},
           "panel": {"a_mm": 600, "b_mm": 400},
           "loads": [{"name": "comp", "nx": -260}]}
    spec = screen.ScreenSpec(raw)
    result = sg.suggest(spec)
    assert result["original"]["verdict"] == "FAIL"
    assert result["original"]["plies"] == 8                  # both faces
    assert "bottom face" in result["search"]["design_variable"]
    assert result["status"] == "found"
    face = result["suggestion"]["angles"]
    assert len(face) > 4 and result["suggestion"]["plies"] == 2 * len(face)
    final = spec.with_layup(face)
    assert [p.angle_deg for p in final.plies] == face + face[::-1]
    assert final.plies[len(face)].gap_below == pytest.approx(12.7e-3)
    assert screen.evaluate(final)["verdict"] == "PASS"


def test_limits_are_reported():
    spec = screen.load_spec(CONFIGS / "skin-panel-buckling-fail.yaml")
    short = sg.suggest(spec, max_evaluations=20)
    assert short["search"]["stopped_at_evaluation_limit"] is True
    assert short["search"]["layups_evaluated"] == 20
    assert short["status"] in ("improved_only", "none")
    capped = sg.suggest(spec, max_added=1)
    assert capped["status"] != "found"


def test_out_of_envelope_is_not_searched():
    raw = {"name": "bad", "layup": "[0/90]s",
           "material": {"name": "m", "e1_gpa": 10, "e2_gpa": 100, "g12_gpa": 5, "nu12": 0.9,
                        "ply_thickness_mm": 0.2}}
    result = sg.suggest(screen.ScreenSpec(raw))
    assert result["status"] == "not_searched"


def test_configs_that_cannot_be_searched(tmp_path):
    cfg = tmp_path / "mixed.yaml"
    cfg.write_text("name: mixed\nmaterial: IM7/8552\nplies:\n  - {angle: 0}\n"
                   "  - {angle: 90, thickness_mm: 0.3}\n")
    with pytest.raises(ConfigError, match="`layup`"):
        sg.run_suggest(cfg, tmp_path, quiet=True)
    spec = screen.ScreenSpec({"name": "s", "material": "IM7/8552", "layup": "[45/-45]",
                              "sandwich": {"core": "HRH10-3.0-1/8", "core_thickness_mm": 10,
                                           "top_face": "[0/90]"}})
    with pytest.raises(ConfigError, match="mirrors the bottom face"):
        spec.with_layup([0, 90])


def test_command_and_loads_table(tmp_path, capsys):
    # the loads-table example passes as shipped; with a thinner layup it does not
    cfg = tmp_path / "thin.yaml"
    raw = yaml.safe_load((CONFIGS / "wing-skin-loads-table.yaml").read_text(encoding="utf-8"))
    raw["layup"] = "[45/-45/0/90]s"
    raw["loads_file"] = {"path": str(CONFIGS / "wing-skin-loads.csv"),
                         "panel": "wing-skin-loads-table"}
    raw["name"] = "thin"
    cfg.write_text(yaml.safe_dump(raw, sort_keys=False))
    code = main(["suggest", str(cfg), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "original:" in out and "suggested:" in out and "plies by direction" in out
    assert code in (0, 1, 2)
    result = yaml.safe_load((tmp_path / "out" / "thin" / "suggestion.json").read_text())
    if result["status"] == "found":
        assert code == 0
        written = yaml.safe_load(Path(result["suggested_config"]).read_text(encoding="utf-8"))
        assert written["loads_file"]["panel"] == "wing-skin-loads-table"
        assert Path(written["loads_file"]["path"]).is_absolute()
