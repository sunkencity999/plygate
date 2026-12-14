"""Time steppers: learned transient + quasi-static L-BFGS polish.

Adapted from nedo-experiments 005 (src/hybrid_steppers.py, src/probe_convergence.py).
Both steppers advance ONE implicit time step of the same incremental potential
(IP = inertia + elastic + gravity + bond) through the identical
solver.prepare/finish host path (cuda_graph off).

fp32 plateau handling (the expensive lesson from 005): the IP energy is a Warp
fp32 sum, ulp ~1e-7..1e-6 J — energy-only line searches go blind long before
statics-grade residuals.  The polish therefore uses plateau-aware acceptance:
accept on measurable energy decrease, else (within one ulp) accept on residual
decrease.  Even so the polish floors at ~20% of per-vertex gravity load — the
fp32 residual floor PlyGate reports on every screening report.

GD is deliberately NOT offered as a polisher: 005 showed it caps out on stiff
laminate potentials at 2.8-3.8x the L-BFGS cost and leaves >1 m/s velocity.

Residual convention: grad_rms = ||g_free||_2 / sqrt(N_free)  [N per vertex, RMS]
at the accepted candidate.  At rest this equals the static force residual.
"""
from collections import deque
import math

import torch

from nedo.state import State


def total_energy(solver, state, candidate):
    value, terms = solver.energy.evaluate(
        candidate, state.inertial, state.positions, state.body_contact,
        cloth_pairs=state.collision_snapshot.contacts,
    )
    return float(value), {k: float(v) for k, v in terms.items()}


def gradient_at(solver, state, candidate):
    return solver.energy.gradient(
        candidate, state.inertial, state.positions, state.body_contact,
        cloth_pairs=state.collision_snapshot.contacts,
    )


def snapshot_state(state):
    s = State(state.positions.clone(), state.velocity.clone())
    s.previous_velocity = None if state.previous_velocity is None else state.previous_velocity.clone()
    s.history = None if state.history is None else state.history.clone()
    s.frame = state.frame
    return s


def _free_grad(solver, state, x, pinned, nfree):
    g = gradient_at(solver, state, x).clone()
    g[pinned] = 0.0
    return g, float(g.norm()) / math.sqrt(nfree)


def residual_at(solver, state, x):
    pinned = solver.model.pinned
    nfree = int((~pinned).sum())
    _, res = _free_grad(solver, state, x, pinned, nfree)
    return res


@torch.no_grad()
def learned_step(solver, state, control, iters, compute_energy, measure_residual=False):
    """Plain (no cuda graph) learned step with an explicit iteration count."""
    solver.prepare(state, control)
    terms = {}
    result = None
    for it in range(iters):
        last = it == iters - 1
        result = solver.iterate(state, control, compute_energy=last and compute_energy)
        solver.accept(state, result)
    if compute_energy and result is not None and result.terms is not None:
        terms = {k: float(v) for k, v in result.terms.items()}
    res = residual_at(solver, state, state.candidate) if measure_residual else None
    solver.finish(state)
    return terms, {"residual_rms": res, "inner_iters": iters}


def _plateau_ls(solver, state, x, energy, terms, g, res, d, alpha, pinned, nfree,
                max_backtracks=40):
    """Backtracking line search along d with plateau-aware acceptance (005)."""
    tolE = 2e-7 * abs(energy) + 1e-12
    backtracks = 0
    for _ in range(max_backtracks):
        trial = x + alpha * d
        te, tt = total_energy(solver, state, trial)
        if te < energy - tolE:
            gn, resn = _free_grad(solver, state, trial, pinned, nfree)
            return True, trial, te, tt, gn, resn, alpha, backtracks
        if te <= energy + tolE:
            gn, resn = _free_grad(solver, state, trial, pinned, nfree)
            if resn < res:
                return True, trial, te, tt, gn, resn, alpha, backtracks
        alpha *= 0.5
        backtracks += 1
    return False, x, energy, terms, g, res, alpha, backtracks


def _two_loop(g, S, Y, rho):
    """Standard L-BFGS two-loop recursion; returns the direction -H g."""
    q = g.clone()
    alphas = []
    for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
        a = r * (s * q).sum()
        alphas.append(a)
        q -= a * y
    if S:
        s, y = S[-1], Y[-1]
        gamma = (s * y).sum() / (y * y).sum().clamp_min(1e-30)
        q *= gamma
    for (s, y, r), a in zip(zip(S, Y, rho), reversed(alphas)):
        b = r * (y * q).sum()
        q += (a - b) * s
    return -q


@torch.no_grad()
def qs_lbfgs_step(solver, state, control, iter_cap, tol, compute_energy, ls_state,
                  history=8):
    """One QUASI-STATIC polish step: momentum is zeroed, then the IP is
    minimized by two-loop L-BFGS with plateau-aware backtracking.

    Zeroing velocity (and previous_velocity) before prepare makes the inertial
    target equal the current positions, so each step is a proximal-point
    iteration on the STATIC energy — the trajectory converges to a true static
    fixed point (005's key result: exact fp32 fixed point, gap 0.19 mm,
    elastic exactly constant, at 0.25x learned-only wall-clock).
    finish() recomputes velocity as displacement/dt, so the reported
    max-velocity measures progress and reads 0 at the fixed point."""
    state.velocity.zero_()
    if state.previous_velocity is not None:
        state.previous_velocity.zero_()
    solver.prepare(state, control)
    pinned = solver.model.pinned
    nfree = int((~pinned).sum())
    x = state.candidate.detach().clone()
    energy, terms = total_energy(solver, state, x)
    g, res = _free_grad(solver, state, x, pinned, nfree)
    res_start = res
    S, Y, rho = deque(maxlen=history), deque(maxlen=history), deque(maxlen=history)
    used = 0
    backtracks = 0
    fails = 0
    alpha0 = ls_state.get("alpha", 1e-4)
    for _ in range(iter_cap):
        if res <= tol:
            break
        used += 1
        d = _two_loop(g, S, Y, rho)
        if float((g * d).sum()) >= 0.0:  # not a descent direction
            d = -g
        x_old, g_old = x, g
        alpha = 1.0 if S else min(alpha0 * 2.0, 1.0)
        ok, x, energy, terms, g, res, alpha, bt = _plateau_ls(
            solver, state, x, energy, terms, g, res, d, alpha, pinned, nfree)
        backtracks += bt
        if not ok and S:
            S.clear(); Y.clear(); rho.clear()
            ok, x, energy, terms, g, res, alpha, bt = _plateau_ls(
                solver, state, x, energy, terms, g, res, -g, alpha0, pinned, nfree)
            backtracks += bt
        if not ok:
            fails += 1
            break  # converged to line-search precision (fp32 floor)
        if not S:
            ls_state["alpha"] = max(alpha, 1e-10)
        s_vec = x - x_old
        y_vec = g - g_old
        sy = float((s_vec * y_vec).sum())
        if sy > 1e-12:
            S.append(s_vec)
            Y.append(y_vec)
            rho.append(1.0 / sy)
    # On total line-search failure x is unchanged from the prepared candidate's
    # accepted value — never the raw inertial prediction (005's floor-probe
    # cautionary tale); in qs mode prediction == positions anyway.
    state.candidate = x
    solver.finish(state)
    extra = {"residual_rms": res, "residual_rms_start": res_start,
             "inner_iters": used, "lbfgs_backtracks": backtracks,
             "lbfgs_ls_fail": fails}
    return (terms if compute_energy else {}), extra
