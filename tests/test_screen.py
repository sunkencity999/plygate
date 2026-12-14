import json

import pytest

from plygate.cli import main
from plygate.common import ConfigError
from plygate.laminate import screen

MAT = {"name": "test-carbon", "e1_gpa": 140, "e2_gpa": 10, "g12_gpa": 5, "nu12": 0.3,
       "ply_thickness_mm": 0.125, "xt_mpa": 2000, "xc_mpa": 1200, "yt_mpa": 50,
       "yc_mpa": 200, "s12_mpa": 80}


def base(**over):
    cfg = {"name": "panel", "material": dict(MAT), "layup": "[45/-45/0/90]2s",
           "panel": {"a_mm": 600, "b_mm": 200},
           "loads": [{"name": "LC1", "type": "limit", "nx": -15, "nxy": 4}]}
    cfg.update(over)
    return cfg


def evaluate(cfg):
    return screen.evaluate(screen.ScreenSpec(cfg))


def test_good_panel_passes():
    r = evaluate(base())
    assert r["verdict"] == "PASS" and r["exit_code"] == 0
    assert r["kind"] == "design_screen" and r["schema_version"] == "2.0"
    assert r["checks"]["buckling"]["status"] == "pass"
    assert r["laminate"]["ply_count"] == 16
    assert r["laminate"]["thickness_mm"] == pytest.approx(2.0)


def test_report_carries_provenance_and_scope():
    r = evaluate(base())
    assert r["provenance"]["plygate_version"]
    assert r["provenance"]["run_id"]
    assert r["not_covered"]
    assert "never" in r["disclaimer"].lower() or "not" in r["disclaimer"].lower()


def test_overloaded_panel_fails_on_buckling():
    r = evaluate(base(loads=[{"name": "big", "nx": -400}]))
    assert r["verdict"] == "FAIL" and r["exit_code"] == 1
    assert r["checks"]["buckling"]["status"] == "fail"
    assert any("buckl" in reason for reason in r["reasons"])


def test_overloaded_panel_fails_on_strength():
    r = evaluate(base(panel=None, loads=[{"name": "tension", "nx": 2000}]))
    assert r["verdict"] == "FAIL"
    lc = r["checks"]["strength"]["load_cases"][0]
    assert lc["margin_of_safety"] < 0
    assert lc["critical"]["mode_class"] == "matrix"       # 90° plies crack first
    assert lc["fiber_strength_ratio"] > lc["strength_ratio"]


def test_matrix_failure_policy_downgrades_only_matrix_modes_with_fiber_margin():
    loads = [{"name": "tension", "nx": 700}]
    strict = evaluate(base(panel=None, loads=loads))
    lenient = evaluate(base(panel=None, loads=loads,
                            criteria={"matrix_failure": "marginal"}))
    assert strict["verdict"] == "FAIL"
    assert lenient["verdict"] == "MARGINAL"
    assert lenient["checks"]["strength"]["load_cases"][0]["fiber_margin_of_safety"] >= 0
    # when the fibers themselves have no margin, the policy changes nothing
    broken = evaluate(base(panel=None, loads=[{"name": "tension", "nx": 5000}],
                           criteria={"matrix_failure": "marginal"}))
    assert broken["verdict"] == "FAIL"


def test_limit_loads_carry_the_factor_of_safety_and_ultimate_loads_do_not():
    limit = evaluate(base(panel=None, loads=[{"name": "a", "type": "limit", "nx": 300}]))
    ultimate = evaluate(base(panel=None, loads=[{"name": "a", "type": "ultimate", "nx": 300}]))
    ms_l = limit["checks"]["strength"]["load_cases"][0]["margin_of_safety"]
    ms_u = ultimate["checks"]["strength"]["load_cases"][0]["margin_of_safety"]
    assert (ms_u + 1) == pytest.approx(1.5 * (ms_l + 1), rel=1e-3)


def test_thin_margin_is_marginal():
    probe = evaluate(base(panel=None, loads=[{"name": "a", "type": "ultimate", "nx": 100}]))
    ratio = probe["checks"]["strength"]["load_cases"][0]["strength_ratio"]
    r = evaluate(base(panel=None, loads=[{"name": "a", "type": "ultimate",
                                          "nx": 100 * ratio / 1.05}]))
    assert r["verdict"] == "MARGINAL" and r["exit_code"] == 2


def test_knockdown_reduces_the_margin_proportionally():
    full = evaluate(base(panel=None))
    cut = evaluate(base(panel=None, criteria={"strength_knockdown": 0.8}))
    a = full["checks"]["strength"]["load_cases"][0]["strength_ratio"]
    b = cut["checks"]["strength"]["load_cases"][0]["strength_ratio"]
    assert b == pytest.approx(0.8 * a, rel=1e-3)


def test_design_rule_violation_is_marginal_by_default_and_fail_when_configured():
    assert evaluate(base(layup="[45/-45/0_4]s", panel=None, loads=[]))["verdict"] == "MARGINAL"
    assert evaluate(base(layup="[45/-45/0_4]s", panel=None, loads=[],
                         rules={"ten_percent": "fail"}))["verdict"] == "FAIL"


def test_rules_only_screen_says_what_was_not_checked():
    r = evaluate(base(panel=None, loads=[]))
    assert r["verdict"] == "PASS"
    assert r["checks"]["strength"]["status"] == "not_evaluated"
    assert any(f["check"] == "loads" for f in r["envelope"]["findings"])


def test_thick_panel_buckling_is_refused_not_guessed():
    r = evaluate(base(panel={"a_mm": 60, "b_mm": 30}))        # span/thickness = 15
    assert r["checks"]["buckling"]["status"] == "not_evaluated"
    assert r["verdict"] == "MARGINAL"
    assert any("span-to-thickness" in reason for reason in r["reasons"])


def test_moderately_thick_panel_is_marginal():
    r = evaluate(base(panel={"a_mm": 200, "b_mm": 80}, loads=[{"name": "s", "nx": -5}]))
    assert r["checks"]["buckling"]["span_to_thickness"] == pytest.approx(40.0)
    assert r["verdict"] == "MARGINAL"


def test_unsymmetric_laminate_buckling_uses_reduced_stiffness_and_is_marginal():
    r = evaluate(base(layup="[45/-45/0/90/0/90/45/-45]T", loads=[{"name": "s", "nx": -2}]))
    assert r["checks"]["buckling"]["bending_stiffness"].startswith("reduced")
    assert r["verdict"] == "MARGINAL"


def test_clamped_edges_raise_the_buckling_load_and_are_reported():
    ss = evaluate(base())
    cl = evaluate(base(panel={"a_mm": 600, "b_mm": 200, "edges": "clamped"}))
    f_ss = ss["checks"]["buckling"]["load_cases"][0]["load_factor"]
    f_cl = cl["checks"]["buckling"]["load_cases"][0]["load_factor"]
    assert f_cl > 1.3 * f_ss
    assert any(f["check"] == "buckling_edges" for f in cl["envelope"]["findings"])


def test_tension_only_cannot_buckle():
    r = evaluate(base(loads=[{"name": "t", "nx": 50}]))
    assert r["checks"]["buckling"]["load_cases"][0]["load_factor"] is None
    assert r["checks"]["buckling"]["status"] == "pass"


def test_design_strain_cutoff():
    ok = evaluate(base(panel=None, criteria={"design_strain": {"compression": 4000}}))
    assert ok["checks"]["design_strain"]["status"] == "pass"
    bad = evaluate(base(panel=None, loads=[{"name": "c", "nx": -700}],
                        criteria={"design_strain": {"compression": 4000}}))
    assert bad["checks"]["design_strain"]["status"] == "fail"
    assert bad["checks"]["design_strain"]["load_cases"][0]["governing"] == "compression"


def test_non_physical_material_is_out_of_envelope():
    mat = dict(MAT, e1_gpa=10, e2_gpa=140, nu12=1.2)
    r = evaluate(base(material=mat))
    assert r["verdict"] == "OUT_OF_ENVELOPE" and r["exit_code"] == 3


def test_fiber_compression_without_knockdown_gets_a_caution():
    r = evaluate(base(layup="[0_4/45/-45/90/0]s", panel=None,
                      loads=[{"name": "c", "nx": -900}]))
    assert any(f["check"] == "compression_strength" for f in r["envelope"]["findings"])


def test_compression_caution_is_silent_with_a_large_margin_or_a_knockdown():
    def cautioned(**over):
        r = evaluate(base(layup="[0_4/45/-45/90/0]s", panel=None, **over))
        return any(f["check"] == "compression_strength" for f in r["envelope"]["findings"])

    assert not cautioned(loads=[{"name": "c", "nx": -50}])
    assert not cautioned(loads=[{"name": "c", "nx": -900}],
                         criteria={"strength_knockdown": 0.8})


def test_library_material_and_hybrid_plies():
    cfg = {"name": "hybrid",
           "plies": [{"angle": 0, "material": "IM7/8552"},
                     {"angle": 90, "material": dict(MAT)},
                     {"angle": 90, "material": dict(MAT)},
                     {"angle": 0, "material": "im7-8552"}]}
    r = evaluate(cfg)
    assert set(r["config"]["materials"]) == {"IM7/8552", "test-carbon"}
    assert r["config"]["materials"]["IM7/8552"]["source"].startswith("NCAMP")


@pytest.mark.parametrize("mutate, fragment", [
    (lambda c: c.update(layupp="[0/90]s"), "layupp"),
    (lambda c: c.pop("material"), "material"),
    (lambda c: c.update(material="unobtainium"), "not in the material library"),
    (lambda c: c.update(layup="[0/90"), "layup"),
    (lambda c: c["panel"].update(a_mm=-5), "a_mm"),
    (lambda c: c["panel"].update(edges="glued"), "edges"),
    (lambda c: c["loads"][0].update(nx="lots"), "nx"),
    (lambda c: c["loads"][0].update(type="proof"), "type"),
    (lambda c: c.update(criteria={"failure": "puck"}), "failure"),
    (lambda c: c.update(criteria={"factor_of_safety": 0.5}), "factor_of_safety"),
    (lambda c: c.update(rules={"symmetric": "maybe"}), "symmetric"),
    (lambda c: c.update(plies=[{"angle": 0}]), "not both"),
    (lambda c: c["material"].pop("xt_mpa"), "strengths are incomplete"),
    (lambda c: c.update(material="T300/5208"), "ply thickness"),
])
def test_bad_configs_are_rejected_with_a_pointer(mutate, fragment):
    cfg = base()
    mutate(cfg)
    with pytest.raises(ConfigError) as err:
        screen.ScreenSpec(cfg)
    assert fragment in str(err.value)


def test_typo_gets_a_suggestion():
    cfg = base()
    cfg["panle"] = cfg.pop("panel")
    with pytest.raises(ConfigError) as err:
        screen.ScreenSpec(cfg)
    assert "panel" in str(err.value)


# ---- through the command line ----------------------------------------------------------
def test_cli_exit_codes_and_files(write_config, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["screen", str(write_config(base())), "--out", str(out)]) == 0
    report = json.loads((out / "panel" / "screening_report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "PASS"
    assert report["provenance"]["config_sha256"]
    assert (out / "panel" / "report.html").read_text(encoding="utf-8").lower().startswith("<!doctype html>")

    fail = write_config(base(name="over", loads=[{"name": "big", "nx": -400}]), "over.yaml")
    assert main(["check", str(fail), "--out", str(out)]) == 1

    bad = write_config(base(name="bad", layupp="x"), "bad.yaml")
    assert main(["screen", str(bad), "--out", str(out)]) == 5
    assert "INVALID_CONFIG" in capsys.readouterr().err
    assert not (out / "bad").exists()

    assert main(["screen", str(tmp_path / "missing.yaml"), "--out", str(out)]) == 5


def test_cli_refuses_a_drape_config_on_the_screen_command(write_config, drape_base, tmp_path):
    assert main(["screen", str(write_config(drape_base)), "--out", str(tmp_path)]) == 5


def test_cli_materials_and_validate(capsys):
    assert main(["materials"]) == 0
    assert "NOT design allowables" in capsys.readouterr().out
    assert main(["materials", "IM7/8552"]) == 0
    assert "NCAMP" in capsys.readouterr().out
    assert main(["validate", "--summary"]) == 0
    assert "VALIDATION: PASS" in capsys.readouterr().out


def test_batch_summary(write_config, tmp_path):
    cfgs = tmp_path / "cfgs"
    cfgs.mkdir()
    import yaml
    (cfgs / "a.yaml").write_text(yaml.safe_dump(base(name="a")), encoding="utf-8")
    (cfgs / "b.yaml").write_text(yaml.safe_dump(base(name="b", loads=[{"name": "x", "nx": -400}])), encoding="utf-8")
    (cfgs / "c.yaml").write_text("layupp: nope\n", encoding="utf-8")
    out = tmp_path / "out"
    code = main(["batch", str(cfgs), "--out", str(out)])
    summary = json.loads((out / "batch_summary.json").read_text(encoding="utf-8"))
    verdicts = {r["name"]: r["verdict"] for r in summary["results"]}
    assert verdicts["a"] == "PASS" and verdicts["b"] == "FAIL"
    assert "INVALID_CONFIG" in verdicts.values()
    assert code == 5                       # the worst outcome in the batch
    assert (out / "batch_summary.csv").exists() and (out / "batch_summary.html").exists()


def test_batch_retrospective_tally(tmp_path):
    import yaml
    cfgs = tmp_path / "cfgs"
    cfgs.mkdir()
    heavy = [{"name": "x", "nx": -400}]
    cases = {
        "caught": base(name="caught", loads=heavy, known_outcome={"verdict": "FAIL", "source": "SR-1"}),
        "missed": base(name="missed", known_outcome={"verdict": "FAIL"}),
        "good": base(name="good", known_outcome="PASS"),
        "alarm": base(name="alarm", loads=heavy, known_outcome={"verdict": "PASS"}),
        "review": base(name="review", layup="[45/-45/0_4]s", panel=None, known_outcome={"verdict": "FAIL"}),
        "unknown": base(name="unknown"),
    }
    for name, cfg in cases.items():
        (cfgs / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    main(["batch", str(cfgs), "--out", str(out), "--no-html"])
    summary = json.loads((out / "batch_summary.json").read_text(encoding="utf-8"))
    assert summary["retrospective"] == {
        "configs_with_known_outcome": 5, "caught": 1, "missed": 1, "false_alarm": 1,
        "correct_pass": 1, "flagged": 1}
    assert "known failure" in (out / "batch_summary.html").read_text(encoding="utf-8")


def test_bad_known_outcome_is_a_config_error(tmp_path):
    import yaml
    cfgs = tmp_path / "cfgs"
    cfgs.mkdir()
    (cfgs / "a.yaml").write_text(yaml.safe_dump(base(name="a", known_outcome="MAYBE")), encoding="utf-8")
    assert main(["batch", str(cfgs), "--out", str(tmp_path / "out")]) == 5


def test_output_survives_a_stream_that_is_not_utf8(write_config, tmp_path):
    """On Windows a redirected stdout is cp1252, which has no σ, ν or −."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    for argv in (["validate"], ["materials"],
                 ["screen", str(write_config(base())), "--out", str(tmp_path / "out")]):
        proc = subprocess.run([sys.executable, "-m", "plygate.cli", *argv],
                              capture_output=True, env=env, timeout=300)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-600:]
        proc.stdout.decode("utf-8")
