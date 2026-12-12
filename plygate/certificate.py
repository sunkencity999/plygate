"""Screening report (certificate.json): turn an envelope result + run summary
into PASS/MARGINAL/FAIL
with reasons, faithful to the thresholds measured in nedo-experiments 002-005.

Verdicts
--------
PASS                all checks inside measured-good territory
MARGINAL            bounded but near a measured threshold, or envelope warnings
FAIL                a check lands in measured-bad territory
OUT_OF_ENVELOPE     the config left the validated envelope; no solve was run
                    (an honest "we cannot know" instead of a confident wrong answer)
ERROR               the solve itself failed (NaN / exception) — recorded honestly

The 'velocity is a liar' rule (005): velocity is NEVER a settledness or pass
criterion.  A dead line search masquerades as settled — velocity collapses to
mm/s while the residual is orders of magnitude off and blisters regrow.
The verdict uses static residual + interlayer gap + energy constancy.
"""
import json
from pathlib import Path

from . import __version__

EXIT_CODES = {"PASS": 0, "FAIL": 1, "MARGINAL": 2, "OUT_OF_ENVELOPE": 3, "ERROR": 4}

DISCLAIMER = ("PlyGate is a preview-grade pre-screen that protects the "
              "validated FEA tools and analyst workflows that produce FAA "
              "certification evidence. This screening report is NEVER FAA "
              "certification evidence.")

VELOCITY_NOTE = ("Velocity is reported for information only and is NEVER a "
                 "pass criterion: nedo-experiments 004/005 measured states with "
                 "mm/s velocities ('looks settled') whose static residual was "
                 "3,700x the per-vertex load and whose interlayer gap was "
                 "growing at +2.2 mm/s. The verdict uses static residual + "
                 "gap + energy constancy.")

# ---- gap thresholds (mm) ----------------------------------------------------
GAP_PASS_MM = 1.0        # 004's success criterion: max gap < 1 mm
GAP_MARGINAL_MM = 3.6    # 003: k=100 @ 50it bounded at 3.6 mm max — bounded
                         # but visibly compliant territory
GAP_RATE_PASS = 0.1      # mm/s; 004: healthy holds fit +-0.00x mm/s, the
GAP_RATE_FAIL = 0.5      # injection signature is +1.8..+2.7 mm/s

# ---- elastic-energy drift over the hold window (J) ---------------------------
DRIFT_PASS_J = 0.02      # 005: clean qs fixed point drifts 0.000 (|<=3.4e-4|);
DRIFT_FAIL_J = 1.0       # the injection signature is +5.4..+8.4 J (003/004/005)


def evaluate(spec, envelope, summary):
    """Build the screening-report dict (written as certificate.json; the
    filename is kept for compatibility). summary may be None for envelope
    rejects."""
    cert = {
        "tool": f"plygate {__version__}",
        "disclaimer": DISCLAIMER,
        "config_name": spec.name,
        "config": spec.to_dict(),
        "envelope": envelope.to_dict(),
        "checks": {},
        "velocity_note": VELOCITY_NOTE,
    }

    if envelope.status == "reject":
        cert["verdict"] = "OUT_OF_ENVELOPE"
        cert["reasons"] = [f["message"] for f in envelope.findings
                           if f["severity"] == "reject"]
        cert["exit_code"] = EXIT_CODES["OUT_OF_ENVELOPE"]
        return cert

    if summary is None or summary.get("status") == "failed":
        cert["verdict"] = "ERROR"
        cert["reasons"] = [summary.get("failure", "solve failed")
                           if summary else "solve failed"]
        cert["exit_code"] = EXIT_CODES["ERROR"]
        return cert

    reasons = []
    statuses = []

    # ---- check 1: static residual vs the measured fp32 floor -----------------
    res = summary["final_residual_rms_N"]
    floor = summary["fp32_floor_N_rms"]
    tol = summary["res_tol_N_rms"]
    w = summary["mean_free_vertex_weight_N"]
    frac = res / w if res is not None else None
    if res is None:
        s = "fail"; reasons.append("static residual was never measured")
    elif res <= tol:
        s = "pass"
    elif res <= 2 * tol:
        s = "marginal"
        reasons.append(f"static residual {res:.3g} N RMS is above tolerance "
                       f"{tol:.3g} but within 2x — near the fp32 floor")
    else:
        s = "fail"
        reasons.append(f"static residual {res:.3g} N RMS is {res / tol:.0f}x the "
                       f"tolerance ({tol:.3g} N RMS = 25% of mean per-vertex "
                       f"load) — the configuration did not reach a trustworthy "
                       f"static state")
    res_peak = summary.get("residual_hold_peak_N_rms")
    if s == "pass" and res_peak is not None and res_peak > 100 * tol:
        s = "marginal"
        reasons.append(f"static residual spiked to {res_peak:.3g} N RMS "
                       f"({res_peak / tol:.0f}x tolerance) DURING the hold before "
                       f"returning to tolerance — the state passed through a "
                       f"strongly non-static excursion")
    statuses.append(s)
    cert["checks"]["static_residual"] = {
        "status": s,
        "value_N_rms": res,
        "hold_peak_N_rms": res_peak,
        "fp32_floor_N_rms": floor,
        "tolerance_N_rms": tol,
        "fraction_of_mean_vertex_load": None if frac is None else round(frac, 4),
        "note": ("fp32 floor: no fp32 method, learned or classical, can be trusted "
                 "a static residual much below ~20% of the per-vertex gravity "
                 "load (experiment 005, frozen-step probe). True engineering "
                 "statics (<<1% load) needs fp64/Newton — outside PlyGate's "
                 "preview scope."),
    }

    # ---- check 2: interlayer gap (delamination, 2-ply only) -------------------
    if summary.get("n_bonds"):
        gmax = summary["final_gap_max_mm"]
        gmean = summary["final_gap_mean_mm"]
        rate = summary["gap_growth_mm_per_s"]
        gpeak = summary.get("gap_hold_peak_mm")
        # judge size on the WORST gap seen during the hold, not just the final
        # frame — a blister can inflate and pop mid-hold (004: injection
        # switches on/off with execution-order noise), leaving a quiet endpoint
        gjudge = max(v for v in (gmax, gpeak) if v is not None) if gmax is not None else None
        if gjudge is None:
            s = "fail"; reasons.append("interlayer gap was never measured")
        else:
            size_ok = gjudge < GAP_PASS_MM
            size_marginal = gjudge < GAP_MARGINAL_MM
            rate_ok = rate is None or abs(rate) <= GAP_RATE_PASS
            rate_fail = rate is not None and abs(rate) > GAP_RATE_FAIL
            if size_ok and rate_ok:
                s = "pass"
            elif rate_fail or not size_marginal:
                s = "fail"
                if rate_fail:
                    verb = "GROWING" if rate > 0 else "UNSTABLE (swinging)"
                    reasons.append(
                        f"interlayer gap is {verb} at {rate:+.2f} mm/s during "
                        f"what should be a static hold — the optimizer-injected "
                        f"delamination signature measured in experiments 003/004 "
                        f"(blisters grow at +1.8..+2.7 mm/s and can pop and "
                        f"re-form with execution-order noise)")
                if not size_marginal:
                    reasons.append(
                        f"interlayer gap reached {gjudge:.2f} mm during the hold "
                        f"(final {gmax:.2f} mm), above the bounded-compliance "
                        f"ceiling ({GAP_MARGINAL_MM} mm, experiment 003) — "
                        f"delamination")
            else:
                s = "marginal"
                reasons.append(
                    f"interlayer gap reached {gjudge:.2f} mm (final {gmax:.2f} "
                    f"mm) — above the 1 mm success bar (experiment 004) but "
                    f"bounded (<= {GAP_MARGINAL_MM} mm) and not growing — a "
                    f"compliant but intact interface")
        statuses.append(s)
        cert["checks"]["interlayer_gap"] = {
            "status": s,
            "max_mm": gmax,
            "mean_mm": gmean,
            "hold_peak_mm": gpeak,
            "growth_mm_per_s": rate,
            "pass_threshold_mm": GAP_PASS_MM,
            "marginal_ceiling_mm": GAP_MARGINAL_MM,
            "growth_fail_threshold_mm_per_s": GAP_RATE_FAIL,
        }

    # ---- check 3: energy constancy at the fixed point -------------------------
    drift = summary["elastic_drift_window_J"]
    peak_rise = summary.get("elastic_peak_rise_window_J")
    # judge on the worse of endpoint drift and mid-hold peak rise: energy
    # injected into a blister that later pops leaves a flat endpoint drift
    # but a large excursion (the demo-run lesson, consistent with 004)
    worst = drift
    if drift is not None and peak_rise is not None:
        worst = max(drift, peak_rise)
    if worst is None:
        s = "marginal"
        reasons.append("elastic-energy drift could not be measured (hold window "
                       "too short)")
    elif worst <= DRIFT_PASS_J:
        s = "pass"
    elif worst <= DRIFT_FAIL_J:
        s = "marginal"
        reasons.append(f"elastic energy moved {worst:+.3f} J over the hold — "
                       f"small but not constant (clean fixed points measure "
                       f"0.000, experiment 005)")
    else:
        s = "fail"
        detail = (f"rose {worst:+.2f} J mid-hold before collapsing back "
                  f"(endpoint drift {drift:+.2f} J) — an injected blister that "
                  f"popped" if peak_rise is not None and drift is not None
                  and peak_rise > drift + DRIFT_PASS_J
                  else f"ROSE {worst:+.2f} J over the hold window")
        reasons.append(f"elastic energy {detail}, with no physical source — the "
                       f"energy-injection signature measured in experiments "
                       f"003/004/005 (gravity flat while elastic terms climb)")
    statuses.append(s)
    cert["checks"]["energy_constancy"] = {
        "status": s,
        "elastic_drift_J": drift,
        "elastic_peak_rise_J": peak_rise,
        "hold_window_s": summary["hold_window_s"],
        "pass_threshold_J": DRIFT_PASS_J,
        "fail_threshold_J": DRIFT_FAIL_J,
    }

    # ---- informational: fixed point + velocity (never criteria) ---------------
    cert["checks"]["fixed_point"] = {
        "status": "info",
        "max_displacement_last_step_m": summary["max_displacement_last_step_m"],
        "note": ("at an exact quasi-static fixed point the positions stop "
                 "changing (displacement = 0); velocity is derived as "
                 "displacement/dt and reads 0 there"),
    }
    cert["checks"]["velocity_informational"] = {
        "status": "info",
        "final_max_velocity_m_s": summary["final_max_velocity_m_s"],
    }
    if "drape" in summary:
        cert["checks"]["drape_sanity"] = {"status": "info", **summary["drape"]}

    # ---- envelope marginals cap the verdict -----------------------------------
    for f in envelope.findings:
        if f["severity"] == "marginal":
            statuses.append("marginal")
            reasons.append(f"envelope: {f['message']}")

    if "fail" in statuses:
        verdict = "FAIL"
    elif "marginal" in statuses:
        verdict = "MARGINAL"
    else:
        verdict = "PASS"
        reasons = ["all checks passed: static residual at/below tolerance, "
                   + ("interlayer gap within the 1 mm bar, " if summary.get("n_bonds") else "")
                   + "elastic energy constant over the hold"]

    cert["verdict"] = verdict
    cert["reasons"] = [r for r in reasons if r]
    cert["exit_code"] = EXIT_CODES[verdict]
    cert["runtime"] = {
        "wallclock_s": summary["wallclock_s"],
        "device": summary["device"],
        "n_vertices": summary["n_vertices"],
        "polish": summary["polish"],
        "learned_iterations_per_step": summary["learned_iterations_per_step"],
        "polish_inner_iterations_total": summary["polish_inner_iterations_total"],
    }
    return cert


def write(cert: dict, out_dir: Path) -> Path:
    path = Path(out_dir) / "certificate.json"
    path.write_text(json.dumps(cert, indent=2))
    return path
