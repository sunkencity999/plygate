"""The PlyGate engine: learned transient -> quasi-static L-BFGS polish.

One trajectory per check (no branching): the pretrained NeDO optimizer runs
the dynamic drape until `switch_time_s`, then (unless polish is "none") the
quasi-static L-BFGS polisher drives the SAME incremental potential to an fp32
static fixed point — the hybrid proven in nedo-experiments 005 (gap 0.19 mm,
elastic exactly constant, 0.25x learned-only wall-clock on the k=1000 stock-
bending laminate).

Everything runs host-path (cuda_graph off), matching the code path all the
measured thresholds were taken on.

After the hold, a stability probe (new in 0.2) kicks the settled state and
lets the polish bring it back.  Experiment 005 found the 2 s learned state is
often already within tolerance once momentum is dropped, so the polish does
nothing and the hold is a frozen state: constant energy and zero gap growth
then follow by construction.  The probe is the check that still carries
information in that case.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import DEFAULT_CHECKPOINT
from ._compat import ensure_triton
from .common import sha256_file
from .config import LaminateSpec

ensure_triton()  # must precede any `nedo` import (see _compat.py)

from .scenes import build_scene, compose_energy, ply_separation, sag_metrics  # noqa: E402
from .steppers import learned_step, qs_lbfgs_step  # noqa: E402

# fp32 residual floor (experiment 005, frozen-step probe): no fp32 method,
# learned or classical, can verify a static residual much below ~20% of the
# per-vertex gravity load.  res_tol = 25% sits just above the floor.
FP32_FLOOR_FRAC = 0.20
RES_TOL_FRAC = 0.25

# Stability probe: random kick of the free vertices, RMS amplitude per
# coordinate = PROBE_AMPLITUDE_EDGE_FRAC x mesh edge length (0.5 mm on the
# validated 65x65, 1 m scene), then up to PROBE_MAX_STEPS polish steps.
PROBE_AMPLITUDE_EDGE_FRAC = 0.032
PROBE_MAX_STEPS = 60
PROBE_SEED = 20261213


def elastic_energy(terms: dict) -> float:
    """Elastic part of the recorded energy terms (everything that is neither
    the inertia proximal term nor the gravity potential)."""
    return sum(v for k, v in terms.items() if k not in ("inertia", "gravity"))


def _resolve_device(log=print) -> "torch.device":
    """CUDA when available (the validated path — all demo evidence and wall-clock
    numbers come from an RTX 5090). Falls back to CPU with a loud warning:
    identical physics and thresholds, but expect solve times orders of
    magnitude slower (warp runs its kernels on the CPU backend)."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    log("WARNING: no CUDA GPU detected — running on CPU. Same physics, same "
        "thresholds, but solves that take ~10 s on a modern NVIDIA GPU can "
        "take many minutes on CPU. All validation evidence was gathered on "
        "GPU (Linux + RTX 5090).")
    return torch.device("cpu")


def environment(device) -> dict:
    """Software and hardware the solve ran on (recorded in the report)."""
    import warp as wp
    info = {"device": str(device), "torch": torch.__version__,
            "warp": wp.config.version, "triton": ensure_triton()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info


def stability_probe(solver, state, control, spec, res_tol, V, log=print):
    """Kick the settled state and let the quasi-static polish bring it back.

    Returns a dict of before/after measurements.  The state is restored to its
    pre-probe positions afterwards, so the probe never changes what is
    reported or rendered."""
    pinned = solver.model.pinned
    x0 = state.positions.clone()
    terms0, extra0 = qs_lbfgs_step(solver, state, control, spec.lbfgs_iter_cap,
                                   res_tol, compute_energy=True, ls_state={},
                                   history=spec.lbfgs_history)
    x_base = state.positions.clone()
    base = {"residual_rms": extra0["residual_rms"],
            "elastic_energy": elastic_energy(terms0)}
    if V is not None:
        base["gap_max_mm"] = ply_separation(x_base, V)[0] * 1000

    edge = spec.side_m / (spec.mesh_n - 1)
    amplitude = PROBE_AMPLITUDE_EDGE_FRAC * edge
    gen = torch.Generator().manual_seed(PROBE_SEED)
    kick = (torch.randn(x_base.shape, generator=gen) * amplitude).to(x_base)
    kick[pinned] = 0.0
    state.positions = x_base + kick
    kicked = {}
    if V is not None:
        kicked["gap_max_mm"] = ply_separation(state.positions, V)[0] * 1000

    steps = inner = 0
    terms, extra, ls_state = {}, {"residual_rms": None}, {}
    for steps in range(1, PROBE_MAX_STEPS + 1):
        terms, extra = qs_lbfgs_step(solver, state, control, spec.lbfgs_iter_cap,
                                     res_tol, compute_energy=True, ls_state=ls_state,
                                     history=spec.lbfgs_history)
        inner += extra["inner_iters"]
        if steps == 1:
            kicked["residual_rms"] = extra.get("residual_rms_start")
        if extra["residual_rms"] <= res_tol and extra["inner_iters"] == 0:
            break
    after = {"residual_rms": extra["residual_rms"],
             "elastic_energy": elastic_energy(terms)}
    if V is not None:
        after["gap_max_mm"] = ply_separation(state.positions, V)[0] * 1000
    free = ~pinned
    dist = (state.positions - x_base)[free].norm(dim=-1)
    result = {
        "amplitude_m": amplitude,
        "seed": PROBE_SEED,
        "steps": steps,
        "inner_iterations": inner,
        "recovered": bool(after["residual_rms"] <= res_tol),
        "before": base,
        "kicked": kicked,
        "after": after,
        "elastic_change_J": after["elastic_energy"] - base["elastic_energy"],
        "distance_rms_m": float(dist.pow(2).mean().sqrt()),
        "distance_max_m": float(dist.max()),
    }
    log(f"  [probe] kick {amplitude * 1000:.2f} mm -> {steps} steps, "
        f"{inner} iterations, res={after['residual_rms']:.3g}"
        + (f", gap {kicked.get('gap_max_mm', 0):.2f} -> {after['gap_max_mm']:.3f} mm"
           if V is not None else ""))
    state.positions = x0
    state.velocity.zero_()
    return result


def run_check(spec: LaminateSpec, out_dir: Path, weights_path=None, log=print):
    """Run the hybrid screen; returns a summary dict and writes metrics.jsonl
    plus before/after position snapshots into out_dir."""
    from nedo.config import inference_weights, load_checkpoint
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    weights_path = Path(weights_path or DEFAULT_CHECKPOINT)
    device = _resolve_device(log)
    torch.manual_seed(0)

    model, solver_cfg, pin_targets, theta, bond, V = build_scene(spec, device)
    weights = inference_weights(load_checkpoint(weights_path.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    empty_faces = torch.empty((0, 3), dtype=torch.long, device=device)
    solver = Solver(model, network, empty_faces, config=solver_cfg,
                    prescribe_pins=True)
    compose_energy(solver, model, spec, theta, bond, device)

    empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
    control = Control(empty_body, empty_body, pin_targets)
    dt = model.config.dt
    steps_total = int(round(spec.duration_s / dt))
    switch_step = (steps_total if spec.polish == "none"
                   else min(int(round(spec.switch_time_s / dt)), steps_total))

    free = ~model.pinned
    mean_weight = float(model.vertex_mass[free].mean()) * model.config.gravity
    res_tol = RES_TOL_FRAC * mean_weight
    fp32_floor = FP32_FLOOR_FRAC * mean_weight

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")  # a re-run must not append to an old timeline
    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    rest_np = model.rest.cpu().numpy().copy()

    rows = []
    ls_state = {}
    started = time.monotonic()
    wall_learned = wall_polish = 0.0
    inner_polish_total = 0
    max_disp_last = None
    failure = None

    def measure(phase, terms, extra, step):
        row = {
            "phase": phase,
            "step": step,
            "time": round(step * dt, 6),
            "wallclock_s": round(time.monotonic() - started, 3),
            "max_velocity": float(state.velocity.norm(dim=-1).max()),
            "residual_rms": extra.get("residual_rms"),
            "inner_iters": extra.get("inner_iters"),
            "polish_inner_cumulative": inner_polish_total,
            "energy": terms,
            "elastic_energy": round(elastic_energy(terms), 6) if terms else None,
        }
        ratio = model.edge_ratios(state.positions)
        row["edge_p99"] = float(torch.quantile(ratio, 0.99))
        row["bad_edge_fraction"] = float((ratio > 4).float().mean())
        if V is not None:
            smax, smean = ply_separation(state.positions, V)
            row["gap_max_mm"] = round(smax * 1000, 4)
            row["gap_mean_mm"] = round(smean * 1000, 6)
        if max_disp_last is not None:
            row["max_displacement_step_m"] = max_disp_last
        rows.append(row)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"  [{phase}] t={row['time']:.2f}s res={row['residual_rms']}"
            + (f" gap={row.get('gap_max_mm')}mm" if V is not None else ""))

    try:
        # ---- phase 1: learned transient -------------------------------------
        t0 = time.monotonic()
        for s in range(1, switch_step + 1):
            m = (s % spec.check_stride == 0) or s == switch_step
            terms, extra = learned_step(solver, state, control, spec.iterations,
                                        compute_energy=m, measure_residual=m)
            if np.isnan(state.positions.detach().cpu().numpy()).any():
                failure = f"NaN positions at t={s * dt:.3f}s (learned phase)"
                break
            if m:
                measure("learned", terms, extra, s)
        wall_learned = time.monotonic() - t0

        # ---- phase 2: quasi-static L-BFGS polish -----------------------------
        if failure is None and spec.polish == "qs-lbfgs":
            t0 = time.monotonic()
            for s in range(switch_step + 1, steps_total + 1):
                m = (s % spec.check_stride == 0) or s == steps_total
                x_prev = state.positions.clone()
                terms, extra = qs_lbfgs_step(solver, state, control,
                                             spec.lbfgs_iter_cap, res_tol,
                                             compute_energy=m, ls_state=ls_state,
                                             history=spec.lbfgs_history)
                inner_polish_total += extra["inner_iters"]
                max_disp_last = float((state.positions - x_prev).norm(dim=-1).max())
                if m:
                    measure("qs-polish", terms, extra, s)
            wall_polish = time.monotonic() - t0
    except Exception as err:  # honest failure is a result
        failure = f"{type(err).__name__}: {err}"
        import os as _os, traceback as _tb
        if _os.environ.get("PLYGATE_DEBUG"):
            _tb.print_exc()

    elapsed = time.monotonic() - started
    final_np = state.positions.detach().cpu().numpy().copy()

    # ---- stability probe (after the snapshot; never alters the reported state)
    probe = None
    if (failure is None and spec.polish == "qs-lbfgs" and spec.stability_probe
            and switch_step < steps_total):
        t0 = time.monotonic()
        try:
            probe = stability_probe(solver, state, control, spec, res_tol, V, log)
            probe["wallclock_s"] = round(time.monotonic() - t0, 2)
        except Exception as err:
            probe = {"error": f"{type(err).__name__}: {err}"}
    np.save(out_dir / "positions_before.npy", rest_np)
    np.save(out_dir / "positions_after.npy", final_np)
    np.save(out_dir / "faces.npy", model.faces.cpu().numpy())

    # ---- distill the trajectory into screening-report inputs ----------------------
    meas = [r for r in rows if r.get("residual_rms") is not None]
    final = meas[-1] if meas else {}
    hold = [r for r in rows if r["phase"] == ("qs-polish" if spec.polish == "qs-lbfgs"
                                              else "learned")]
    window = hold[max(0, int(len(hold) * 0.6)):]  # last 40% of the hold
    drift = gap_rate = gap_peak = elastic_peak_rise = res_peak = None
    if len(window) >= 2 and window[0].get("elastic_energy") is not None:
        elas = [r["elastic_energy"] for r in window if r.get("elastic_energy") is not None]
        drift = window[-1]["elastic_energy"] - window[0]["elastic_energy"]
        # peak RISE above the window's start: a popped-and-healed blister leaves
        # a flat endpoint-to-endpoint drift but a large mid-hold excursion
        # (004: injection switches on/off with execution-order noise)
        elastic_peak_rise = max(elas) - elas[0] if elas else None
        res_vals = [r["residual_rms"] for r in window if r.get("residual_rms") is not None]
        res_peak = max(res_vals) if res_vals else None
    if V is not None and len(window) >= 3:
        t = np.array([r["time"] for r in window])
        gm = np.array([r["gap_max_mm"] for r in window])
        gap_rate = float(np.polyfit(t, gm, 1)[0])  # mm/s
        gap_peak = float(gm.max())

    # A hold in which the polish never moved anything is a frozen state: constant
    # energy and zero gap growth follow by construction, not as evidence.
    window_inner = None
    hold_static = False
    if spec.polish == "qs-lbfgs" and len(window) >= 2:
        window_inner = (window[-1]["polish_inner_cumulative"]
                        - window[0]["polish_inner_cumulative"])
        moved = max((r.get("max_displacement_step_m") or 0.0) for r in window)
        hold_static = window_inner == 0 and moved == 0.0

    summary = {
        "name": spec.name,
        "status": "failed" if failure else "complete",
        "failure": failure,
        "device": str(device),
        "environment": environment(device),
        "checkpoint": weights_path.name,
        "checkpoint_sha256": sha256_file(weights_path),
        "n_vertices": len(model.rest),
        "n_free": int(free.sum()),
        "n_bonds": None if V is None else int(V),
        "dt": dt,
        "duration_s": spec.duration_s,
        "learned_iterations_per_step": spec.iterations,
        "polish": spec.polish,
        "switch_time_s": None if spec.polish == "none" else spec.switch_time_s,
        "polish_inner_iterations_total": inner_polish_total,
        "wallclock_s": round(elapsed, 2),
        "wallclock_learned_s": round(wall_learned, 2),
        "wallclock_polish_s": round(wall_polish, 2),
        "mean_free_vertex_weight_N": mean_weight,
        "res_tol_N_rms": res_tol,
        "fp32_floor_N_rms": fp32_floor,
        "final_residual_rms_N": final.get("residual_rms"),
        "final_max_velocity_m_s": final.get("max_velocity"),
        "final_gap_max_mm": final.get("gap_max_mm"),
        "final_gap_mean_mm": final.get("gap_mean_mm"),
        "gap_growth_mm_per_s": gap_rate,
        "gap_hold_peak_mm": gap_peak,
        "elastic_drift_window_J": None if drift is None else round(drift, 6),
        "elastic_peak_rise_window_J": (None if elastic_peak_rise is None
                                       else round(elastic_peak_rise, 6)),
        "residual_hold_peak_N_rms": res_peak,
        "hold_window_s": (None if len(window) < 2
                          else round(window[-1]["time"] - window[0]["time"], 3)),
        "max_displacement_last_step_m": max_disp_last,
        "bad_edge_fraction_final": final.get("bad_edge_fraction"),
        "hold_static": hold_static,
        "polish_inner_iterations_in_window": window_inner,
        "stability_probe": probe,
    }
    if not failure:
        summary["drape"] = sag_metrics(state.positions, spec.mesh_n,
                                       spec.pin_height_m, V)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
