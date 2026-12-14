"""Verdict logic of the drape preview, driven by synthetic run summaries."""
import copy

import pytest

from plygate import drape_report
from plygate.config import LaminateSpec
from plygate.envelope import EnvelopeResult

W = 4.647e-4  # mean free-vertex weight on the validated scene, N


def summary(**over):
    base = {
        "status": "complete", "failure": None, "polish": "qs-lbfgs",
        "mean_free_vertex_weight_N": W, "res_tol_N_rms": 0.25 * W,
        "fp32_floor_N_rms": 0.20 * W, "final_residual_rms_N": 0.21 * W,
        "residual_hold_peak_N_rms": 0.21 * W, "n_bonds": 4225,
        "final_gap_max_mm": 0.19, "final_gap_mean_mm": 0.003,
        "gap_growth_mm_per_s": 0.0, "gap_hold_peak_mm": 0.19,
        "elastic_drift_window_J": 0.0, "elastic_peak_rise_window_J": 0.0,
        "hold_window_s": 3.1, "max_displacement_last_step_m": 0.0,
        "final_max_velocity_m_s": 0.0, "wallclock_s": 9.5, "n_vertices": 8450,
        "learned_iterations_per_step": 50, "polish_inner_iterations_total": 1,
        "hold_static": True, "polish_inner_iterations_in_window": 0,
        "stability_probe": {
            "amplitude_m": 5e-4, "seed": 1, "steps": 4, "inner_iterations": 80,
            "recovered": True, "before": {"residual_rms": 0.21 * W, "gap_max_mm": 0.19,
                                          "elastic_energy": 0.167},
            "kicked": {"gap_max_mm": 3.1, "residual_rms": 1.2},
            "after": {"residual_rms": 0.2 * W, "gap_max_mm": 0.2, "elastic_energy": 0.166},
            "elastic_change_J": -0.001, "distance_rms_m": 4e-4, "distance_max_m": 9e-4},
    }
    base.update(over)
    return base


def verdict(**over):
    rep = drape_report.evaluate(LaminateSpec(name="t"), EnvelopeResult(), summary(**over))
    return rep


def test_clean_run_passes():
    rep = verdict()
    assert rep["verdict"] == "PASS" and rep["exit_code"] == 0
    assert rep["schema_version"] == "2.0" and rep["kind"] == "drape_preview"
    assert rep["hold"]["static"] is True
    assert "FAA" in rep["disclaimer"] and "certified" not in rep["disclaimer"].lower()


@pytest.mark.parametrize("over, expected, check", [
    ({"final_residual_rms_N": 0.4 * W}, "MARGINAL", "static_residual"),
    ({"final_residual_rms_N": 40 * W}, "FAIL", "static_residual"),
    ({"final_residual_rms_N": float("nan")}, "FAIL", "static_residual"),
    ({"final_gap_max_mm": 2.0, "gap_hold_peak_mm": 2.0}, "MARGINAL", "interlayer_gap"),
    ({"final_gap_max_mm": 18.3, "gap_hold_peak_mm": 18.3, "gap_growth_mm_per_s": 2.68}, "FAIL", "interlayer_gap"),
    ({"final_gap_max_mm": 0.2, "gap_hold_peak_mm": 5.0}, "FAIL", "interlayer_gap"),
    ({"elastic_drift_window_J": 7.3, "elastic_peak_rise_window_J": 7.3}, "FAIL", "energy_constancy"),
    ({"elastic_drift_window_J": 0.0, "elastic_peak_rise_window_J": 2.8}, "FAIL", "energy_constancy"),
    ({"elastic_drift_window_J": 0.3, "elastic_peak_rise_window_J": 0.3}, "MARGINAL", "energy_constancy"),
])
def test_measured_bad_territory(over, expected, check):
    rep = verdict(**over)
    assert rep["verdict"] == expected
    assert rep["checks"][check]["status"] == expected.lower()


@pytest.mark.parametrize("drift", [-5.0, -50.0])
def test_energy_constancy_is_two_sided(drift):
    """v0.1 passed any negative drift: a state still relaxing looked static."""
    rep = verdict(elastic_drift_window_J=drift, elastic_peak_rise_window_J=0.0)
    assert rep["checks"]["energy_constancy"]["status"] == "marginal"
    assert rep["verdict"] == "MARGINAL"


def test_failed_probe_lowers_to_marginal_never_fail():
    s = summary()
    s["stability_probe"] = copy.deepcopy(s["stability_probe"])
    s["stability_probe"]["recovered"] = False
    s["stability_probe"]["after"]["gap_max_mm"] = 4.0
    rep = drape_report.evaluate(LaminateSpec(name="t"), EnvelopeResult(), s)
    assert rep["verdict"] == "MARGINAL"
    assert rep["checks"]["stability_probe"]["status"] == "marginal"


def test_transient_only_failure_is_attributed_to_the_solver():
    rep = verdict(polish="none", stability_probe=None, hold_static=False,
                  final_gap_max_mm=18.3, gap_hold_peak_mm=18.3, gap_growth_mm_per_s=2.68,
                  elastic_drift_window_J=7.3, elastic_peak_rise_window_J=7.3,
                  final_residual_rms_N=3700 * W)
    assert rep["verdict"] == "FAIL"
    assert rep["attribution"] == "solver_artifact_possible"
    assert any("solver artifact" in r for r in rep["reasons"])


def test_envelope_reject_and_solver_failure():
    env = EnvelopeResult()
    env.add("reject", "anisotropy", "too anisotropic")
    rep = drape_report.evaluate(LaminateSpec(name="t"), env, None)
    assert rep["verdict"] == "OUT_OF_ENVELOPE" and rep["exit_code"] == 3
    rep = drape_report.evaluate(LaminateSpec(name="t"), EnvelopeResult(),
                                {"status": "failed", "failure": "NaN positions"})
    assert rep["verdict"] == "ERROR" and rep["exit_code"] == 4


def test_envelope_marginal_caps_the_verdict():
    env = EnvelopeResult()
    env.add("marginal", "drape_scenario", "other mesh")
    rep = drape_report.evaluate(LaminateSpec(name="t"), env, summary())
    assert rep["verdict"] == "MARGINAL"
