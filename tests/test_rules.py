import pytest

from plygate.laminate import clt, rules
from plygate.laminate.layup import parse_layup


def run(layup, settings=None, t=0.125e-3):
    plies = [clt.Ply(a, t, 140e9, 10e9, 5e9, 0.3, "m") for a in parse_layup(layup)]
    A, B, D = clt.abd(plies)
    return {r["id"]: r for r in rules.evaluate(plies, A, B, D, settings)}


def test_a_textbook_quasi_isotropic_layup_passes_every_default_rule():
    res = run("[45/-45/0/90]2s")
    assert {k: v["status"] for k, v in res.items()} == {
        "symmetric": "pass", "balanced": "pass", "ten_percent": "pass",
        "max_contiguous": "pass", "max_percent": "pass", "outer_plies_45": "pass"}


def test_angle_step_is_off_by_default_and_can_be_enabled():
    assert "angle_step" not in run("[45/-45/0/90]s")
    res = run("[45/-45/0/90]s", {"angle_step": "info"})
    assert res["angle_step"]["status"] == "info"          # 45 -> -45 is a 90° step
    assert res["angle_step"]["data"]["largest_step_deg"] == 90


def test_unsymmetric_layup_is_flagged():
    res = run("[0/90/45/-45]T")
    assert res["symmetric"]["status"] == "marginal"
    assert res["symmetric"]["data"]["b_coupling_ratio"] > 1e-3


def test_unbalanced_layup_is_flagged():
    res = run("[45/0/90/0/45]T")
    assert res["balanced"]["status"] == "marginal"
    assert "+45" in res["balanced"]["message"]


def test_missing_ninety_fails_the_ten_percent_rule():
    res = run("[45/-45/0_4]s")
    assert res["ten_percent"]["status"] == "marginal"
    assert "90°: 0.0%" in res["ten_percent"]["message"]


def test_ten_percent_rule_is_not_applied_to_other_angle_families():
    res = run("[30/-30/0/90]s")
    assert res["ten_percent"]["status"] == "info"
    assert "not evaluated" in res["ten_percent"]["message"]


def test_contiguous_limit():
    assert run("[45/-45/0_2/90]s")["max_contiguous"]["status"] == "pass"   # 0_2, mirrored 90_2
    res = run("[45/-45/90/0_3]s")                                           # 6 zeros at midplane
    assert res["max_contiguous"]["status"] == "marginal"
    assert res["max_contiguous"]["data"]["longest_run"] == 6


def test_max_percent_rule():
    res = run("[45/-45/90/0_7]s")           # 70% zeros
    assert res["max_percent"]["status"] == "info"
    assert res["max_percent"]["data"]["largest_share_percent"] == pytest.approx(70.0)


def test_outer_ply_rule():
    assert run("[0/45/-45/90]s")["outer_plies_45"]["status"] == "info"


def test_severity_and_limits_are_configurable():
    res = run("[45/-45/0_3/90]s", {"max_contiguous": "fail", "max_contiguous_plies": 2,
                                   "symmetric": "off"})
    assert res["max_contiguous"]["status"] == "fail"
    assert "symmetric" not in res


def test_every_rule_names_its_source():
    for r in run("[45/-45/0/90]s", {"angle_step": "info"}).values():
        assert r["source"]
