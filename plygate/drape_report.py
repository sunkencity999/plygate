"""Drape-preview screening report: turn an envelope result + run summary into
PASS / MARGINAL / FAIL with reasons, faithful to the thresholds measured in
nedo-experiments 002-005.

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
The verdict uses static residual + interlayer gap + energy constancy, plus the
stability probe when the hold turned out to be a frozen state.
"""
from .common import ERROR, EXIT_CODES, FAIL, MARGINAL, OUT_OF_ENVELOPE, PASS, base_report

VELOCITY_NOTE = ("Velocity is reported for information only and is NEVER a "
                 "pass criterion: nedo-experiments 004/005 measured states with "
                 "mm/s velocities ('looks settled') whose static residual was "
                 "3,700x the per-vertex load and whose interlayer gap was "
                 "growing at +2.2 mm/s. The verdict uses static residual + "
                 "gap + energy constancy.")

SOLVER_ATTRIBUTION = ("This run used the learned optimizer alone (polish: none). "
                      "Experiments 003/004 proved that optimizer injects energy "
                      "during long holds, so this failure may be a solver "
                      "artifact, not a property of the laminate. Re-run with the "
                      "default quasi-static polish before drawing a design "
                      "conclusion.")

# ---- gap thresholds (mm) ----------------------------------------------------
GAP_PASS_MM = 1.0        # 004's success criterion: max gap < 1 mm
GAP_MARGINAL_MM = 3.6    # 003: k=100 @ 50it bounded at 3.6 mm max — bounded
                         # but visibly compliant territory
GAP_RATE_PASS = 0.1      # mm/s; 004: healthy holds fit +-0.00x mm/s, the
GAP_RATE_FAIL = 0.5      # injection signature is +1.8..+2.7 mm/s

# ---- elastic-energy drift over the hold window (J) ---------------------------
DRIFT_PASS_J = 0.02      # 005: clean qs fixed point drifts 0.000 (|<=3.4e-4|);
DRIFT_FAIL_J = 1.0       # the injection signature is +5.4..+8.4 J (003/004/005)


def evaluate(spec, envelope, summary, config_path=None):
    """Build the screening-report dict.  summary may be None for envelope
    rejects."""
    report = base_report("drape_preview", spec.name, spec.to_dict(), config_path,
                         packages=("numpy", "scipy", "PyYAML", "torch", "warp-lang"))
    report["envelope"] = envelope.to_dict()
    report["checks"] = {}
    report["velocity_note"] = VELOCITY_NOTE

    if envelope.status == "reject":
        report["verdict"] = OUT_OF_ENVELOPE
        report["reasons"] = [f["message"] for f in envelope.findings
                             if f["severity"] == "reject"]
        report["exit_code"] = EXIT_CODES[OUT_OF_ENVELOPE]
        return report

    if summary is None or summary.get("status") == "failed":
        report["verdict"] = ERROR
        report["reasons"] = [summary.get("failure", "solve failed")
                             if summary else "solve failed"]
        report["exit_code"] = EXIT_CODES[ERROR]
        return report

    reasons = []
    statuses = []
    transient_only = summary["polish"] == "none"

    # ---- check 1: static residual vs the measured fp32 floor -----------------
    res = summary["final_residual_rms_N"]
    floor = summary["fp32_floor_N_rms"]
    tol = summary["res_tol_N_rms"]
    w = summary["mean_free_vertex_weight_N"]
    frac = res / w if res is not None else None
    if res is None:
        s = "fail"; reasons.append("static residual was never measured")
    elif not res == res:  # NaN
        s = "fail"; reasons.append("static residual is not a number — the solve "
                                   "broke down")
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
                       f"load) — the solve did not reach a trustworthy static "
                       f"state")
    res_peak = summary.get("residual_hold_peak_N_rms")
    if s == "pass" and res_peak is not None and res_peak > 100 * tol:
        s = "marginal"
        reasons.append(f"static residual spiked to {res_peak:.3g} N RMS "
                       f"({res_peak / tol:.0f}x tolerance) DURING the hold before "
                       f"returning to tolerance — the state passed through a "
                       f"strongly non-static excursion")
    statuses.append(s)
    report["checks"]["static_residual"] = {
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

    # ---- check 2: interlayer gap (2-ply only) ---------------------------------
    if summary.get("n_bonds"):
        gmax = summary["final_gap_max_mm"]
        gmean = summary["final_gap_mean_mm"]
        rate = summary["gap_growth_mm_per_s"]
        gpeak = summary.get("gap_hold_peak_mm")
        # judge size on the worst gap seen in the judged window (the last 40% of
        # the hold), not just the final frame — a blister can inflate and pop
        # (004: injection switches on/off with execution-order noise)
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
                    verb = "GROWING" if rate > 0 else "still CHANGING"
                    cause = ("the optimizer-injected signature measured in "
                             "experiments 003/004 (blisters grow at +1.8..+2.7 "
                             "mm/s and can pop and re-form)" if transient_only
                             else "the interface has not come to rest")
                    reasons.append(
                        f"interlayer gap is {verb} at {rate:+.2f} mm/s during "
                        f"what should be a static hold — {cause}")
                if not size_marginal:
                    reasons.append(
                        f"interlayer gap reached {gjudge:.2f} mm in the judged "
                        f"window (final {gmax:.2f} mm), above the "
                        f"bounded-compliance ceiling ({GAP_MARGINAL_MM} mm, "
                        f"experiment 003) — the plies have separated")
            else:
                s = "marginal"
                reasons.append(
                    f"interlayer gap reached {gjudge:.2f} mm (final {gmax:.2f} "
                    f"mm) — above the 1 mm success bar (experiment 004) but "
                    f"bounded (<= {GAP_MARGINAL_MM} mm) and not growing — a "
                    f"compliant but intact interface")
        statuses.append(s)
        report["checks"]["interlayer_gap"] = {
            "status": s,
            "max_mm": gmax,
            "mean_mm": gmean,
            "hold_peak_mm": gpeak,
            "growth_mm_per_s": rate,
            "pass_threshold_mm": GAP_PASS_MM,
            "marginal_ceiling_mm": GAP_MARGINAL_MM,
            "growth_fail_threshold_mm_per_s": GAP_RATE_FAIL,
        }

    # ---- check 3: energy constancy over the judged window ---------------------
    drift = summary["elastic_drift_window_J"]
    peak_rise = summary.get("elastic_peak_rise_window_J")
    # rising energy with no source is the injection signature; judge on the
    # worse of endpoint drift and mid-window peak rise (a blister that pops
    # leaves a flat endpoint drift but a large excursion)
    rise = drift
    if drift is not None and peak_rise is not None:
        rise = max(drift, peak_rise)
    if rise is None:
        s = "marginal"
        reasons.append("elastic-energy drift could not be measured (hold window "
                       "too short)")
    elif rise > DRIFT_FAIL_J:
        s = "fail"
        detail = (f"rose {rise:+.2f} J mid-window before collapsing back "
                  f"(endpoint drift {drift:+.2f} J) — an injected blister that "
                  f"popped" if peak_rise is not None and drift is not None
                  and peak_rise > drift + DRIFT_PASS_J
                  else f"ROSE {rise:+.2f} J over the judged window")
        reasons.append(f"elastic energy {detail}, with no physical source — the "
                       f"energy-injection signature measured in experiments "
                       f"003/004/005 (gravity flat while elastic terms climb)")
    elif rise > DRIFT_PASS_J:
        s = "marginal"
        reasons.append(f"elastic energy moved {rise:+.3f} J over the judged "
                       f"window — small but not constant (clean fixed points "
                       f"measure 0.000, experiment 005)")
    elif drift is not None and drift < -DRIFT_PASS_J:
        # constancy is two-sided: falling energy is a state still relaxing
        s = "marginal"
        reasons.append(f"elastic energy fell {drift:+.3f} J over the judged "
                       f"window — the state was still relaxing, not at rest")
    else:
        s = "pass"
    statuses.append(s)
    report["checks"]["energy_constancy"] = {
        "status": s,
        "elastic_drift_J": drift,
        "elastic_peak_rise_J": peak_rise,
        "hold_window_s": summary["hold_window_s"],
        "pass_threshold_J": DRIFT_PASS_J,
        "fail_threshold_J": DRIFT_FAIL_J,
    }

    # ---- check 4: stability probe (kick the settled state, let it recover) ----
    probe = summary.get("stability_probe")
    hold_static = bool(summary.get("hold_static"))
    if probe is not None:
        if "error" in probe:
            s = "marginal"
            reasons.append(f"stability probe could not run: {probe['error']}")
            report["checks"]["stability_probe"] = {"status": s, **probe}
        else:
            gap_after = probe["after"].get("gap_max_mm")
            recovered = probe["recovered"]
            gap_ok = gap_after is None or gap_after < GAP_PASS_MM
            if recovered and gap_ok:
                s = "pass"
            else:
                s = "marginal"
                if not recovered:
                    reasons.append(
                        f"stability probe: after a {probe['amplitude_m'] * 1000:.2f} "
                        f"mm kick the polish did not return to tolerance within "
                        f"{probe['steps']} steps (residual "
                        f"{probe['after']['residual_rms']:.3g} N RMS) — the "
                        f"resting state is not robustly stable")
                if not gap_ok:
                    reasons.append(
                        f"stability probe: after the kick the interlayer gap "
                        f"settled at {gap_after:.2f} mm, above the 1 mm bar — the "
                        f"bond did not pull the plies back together")
            report["checks"]["stability_probe"] = {
                "status": s,
                **probe,
                "note": ("New in 0.2 and characterized on the validated scene "
                         "only: the settled state is kicked by a small random "
                         "displacement and the polish must bring it back. It can "
                         "lower a verdict to MARGINAL but never to FAIL."),
            }
        statuses.append(s)
    report["hold"] = {
        "static": hold_static,
        "polish_inner_iterations_in_window": summary.get("polish_inner_iterations_in_window"),
        "note": ("The polish made no moves during the judged window, so the state "
                 "was frozen: constant energy and zero gap growth follow by "
                 "construction. The static-residual, gap-size and stability-probe "
                 "checks carry the evidence." if hold_static else
                 "The state was still being updated during the judged window; "
                 "energy and gap-growth checks are measurements of that motion."),
    }

    # ---- informational: fixed point + velocity (never criteria) ---------------
    report["checks"]["fixed_point"] = {
        "status": "info",
        "max_displacement_last_step_m": summary["max_displacement_last_step_m"],
        "note": ("at an exact quasi-static fixed point the positions stop "
                 "changing (displacement = 0); velocity is derived as "
                 "displacement/dt and reads 0 there"),
    }
    report["checks"]["velocity_informational"] = {
        "status": "info",
        "final_max_velocity_m_s": summary["final_max_velocity_m_s"],
    }
    if "drape" in summary:
        report["checks"]["drape_sanity"] = {"status": "info", **summary["drape"]}

    # ---- envelope marginals cap the verdict -----------------------------------
    for f in envelope.findings:
        if f["severity"] == "marginal":
            statuses.append("marginal")
            reasons.append(f"envelope: {f['message']}")

    if "fail" in statuses:
        verdict = FAIL
        if transient_only:
            reasons.append(SOLVER_ATTRIBUTION)
            report["attribution"] = "solver_artifact_possible"
    elif "marginal" in statuses:
        verdict = MARGINAL
    else:
        verdict = PASS
        reasons = ["all checks passed: static residual at/below tolerance, "
                   + ("interlayer gap within the 1 mm bar, " if summary.get("n_bonds") else "")
                   + "elastic energy constant over the judged window"
                   + (", and the settled state recovered from the stability probe"
                      if probe is not None else "")]

    report["verdict"] = verdict
    report["reasons"] = [r for r in reasons if r]
    report["exit_code"] = EXIT_CODES[verdict]
    report["runtime"] = {
        "wallclock_s": summary["wallclock_s"],
        "environment": summary.get("environment"),
        "checkpoint": summary.get("checkpoint"),
        "checkpoint_sha256": summary.get("checkpoint_sha256"),
        "n_vertices": summary["n_vertices"],
        "polish": summary["polish"],
        "learned_iterations_per_step": summary["learned_iterations_per_step"],
        "polish_inner_iterations_total": summary["polish_inner_iterations_total"],
    }
    return report
