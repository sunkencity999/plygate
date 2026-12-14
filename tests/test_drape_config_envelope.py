"""The drape-preview config loader and envelope guard.

Each case here was a hole in v0.1: the config was accepted (or silently
changed) and a verdict was produced for something that had never been
validated.
"""
import copy

import pytest

from plygate.common import ConfigError
from plygate.config import load_spec
from plygate.envelope import evaluate_envelope


def _spec(write_config, base, mutate):
    data = copy.deepcopy(base)
    mutate(data)
    return load_spec(write_config(data))


def test_demo_config_is_inside_the_envelope(write_config, drape_base):
    env = evaluate_envelope(_spec(write_config, drape_base, lambda d: None))
    assert env.status == "ok"
    assert not [f for f in env.findings if f["severity"] != "info"]


@pytest.mark.parametrize("mutate, fragment", [
    (lambda d: d["laminate"].__setitem__("bond_stifness", 5.0), "bond_stiffness"),
    (lambda d: d.__setitem__("laminat", d.pop("laminate")), "laminate"),
    (lambda d: d["drape"].__setitem__("mesh", 65), "mesh_n"),
    (lambda d: d["solver"].__setitem__("polsh", "none"), "polish"),
])
def test_misspelled_keys_are_rejected_with_a_suggestion(write_config, drape_base, mutate, fragment):
    with pytest.raises(ConfigError) as err:
        _spec(write_config, drape_base, mutate)
    assert "unknown key" in str(err.value) and fragment in str(err.value)


@pytest.mark.parametrize("mutate", [
    lambda d: d["laminate"]["ply"].__setitem__("e1", "stiff"),
    lambda d: d["laminate"]["ply"].__setitem__("g12", 0.0),
    lambda d: d["laminate"]["ply"].__setitem__("e2", -40.0),
    lambda d: d["laminate"].__setitem__("bond_stiffness", -50.0),
    lambda d: d["laminate"].__setitem__("angles_deg", [float("nan"), 90]),
    lambda d: d["laminate"].__setitem__("angles_deg", [0, 45, 90]),
    lambda d: d["laminate"].__setitem__("density", 0.0),
    lambda d: d["drape"].__setitem__("duration_s", float("inf")),
    lambda d: d["drape"].__setitem__("mesh_n", 64.5),
    lambda d: d["solver"].__setitem__("polish", "newton"),
])
def test_unusable_values_are_config_errors(write_config, drape_base, mutate):
    with pytest.raises(ConfigError):
        _spec(write_config, drape_base, mutate)


def test_scientific_notation_strings_are_accepted(write_config, drape_base):
    spec = _spec(write_config, drape_base,
                 lambda d: d["laminate"].__setitem__("bending_stiffness", "5e-4"))
    assert spec.bending_stiffness == pytest.approx(5e-4)


def test_real_carbon_ply_units_are_refused(write_config, drape_base):
    """v0.1 accepted this, then returned a false FAIL when the solve did not
    converge.  It is 28,000x the only stiffness scale ever validated."""
    def cfrp(d):
        d["laminate"]["ply"].update(e1=1.69e7, e2=1.13e6, g12=6.25e5)
    env = evaluate_envelope(_spec(write_config, drape_base, cfrp))
    assert env.status == "reject"
    assert any(f["check"] == "stiffness_scale" and f["severity"] == "reject"
               for f in env.findings)


@pytest.mark.parametrize("mutate, check, severity", [
    (lambda d: d["laminate"]["ply"].update(e1=400.0, e2=80.0, g12=40.0), "stiffness_scale", "marginal"),
    (lambda d: d["laminate"]["ply"].update(g12=1.0e6), "shear_stiffness", "reject"),
    (lambda d: d["laminate"]["ply"].update(g12=30.0), "shear_stiffness", "marginal"),
    (lambda d: d["laminate"].__setitem__("density", 200.0), "density", "reject"),
    (lambda d: d["laminate"].__setitem__("density", 0.3), "density", "marginal"),
    (lambda d: d["laminate"]["ply"].update(nu12=-0.9), "poisson", "reject"),
    (lambda d: d["laminate"]["ply"].update(nu12=0.25), "poisson", "marginal"),
    (lambda d: d["drape"].__setitem__("duration_s", 3.0), "hold", "marginal"),
    (lambda d: d["solver"].__setitem__("switch_time_s", 20.0), "hold", "marginal"),
    (lambda d: d["drape"].__setitem__("mesh_n", 33), "drape_scenario", "marginal"),
    (lambda d: d["laminate"]["ply"].update(e1=4000.0), "anisotropy", "reject"),
    (lambda d: d["laminate"].__setitem__("bond_stiffness", 5000.0), "bond_stiffness", "reject"),
    (lambda d: d["laminate"].__setitem__("bending_stiffness", 2.0), "bending_stiffness", "reject"),
])
def test_envelope_findings(write_config, drape_base, mutate, check, severity):
    env = evaluate_envelope(_spec(write_config, drape_base, mutate))
    assert any(f["check"] == check and f["severity"] == severity for f in env.findings), env.findings


def test_three_plies_are_out_of_envelope(write_config, drape_base):
    def three(d):
        d["laminate"]["plies"] = 3
        d["laminate"]["angles_deg"] = [0, 45, 90]
    assert evaluate_envelope(_spec(write_config, drape_base, three)).status == "reject"


def test_transient_only_runs_are_labelled_as_solver_screens(write_config, drape_base):
    env = evaluate_envelope(_spec(write_config, drape_base,
                                  lambda d: d["solver"].__setitem__("polish", "none")))
    assert any(f["check"] == "solver_attribution" for f in env.findings)
