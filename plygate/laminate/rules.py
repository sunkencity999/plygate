"""Layup design-rule checks.

These are the general laminate design guidelines used across aerospace for
preliminary layup design.  They are guidelines, not physics: each rule has a
severity you can set per program (`fail`, `marginal`, `info` or `off`), and
the numeric limits are settings.

Sources (both public):
  [MH17]   MIL-HDBK-17-3F, Composite Materials Handbook vol. 3 (2002),
           section 5.6.5.2 and chapter 12 guidelines A-18 to A-24.
  [Bailie] Bailie, Ley, Pasricha, "A Summary and Review of Composite Laminate
           Design Guidelines", NASA contract NAS1-19347 Task 22 (1997).

Rule ids
--------
symmetric        mirrored about the midplane                [MH17 5.6.5.2.1(4); Bailie G1]
balanced         every +θ ply has a -θ partner              [MH17 5.6.5.2.1(4); Bailie G2]
ten_percent      at least 10% of plies in each of 0, +45,
                 -45 and 90                                 [MH17 5.6.5.2.1(2), A-18; Bailie G4]
max_contiguous   no more than 4 adjacent plies of one
                 orientation                                [MH17 5.6.5.2.1(3), A-21; Bailie G13]
max_percent      no more than 60% of plies in one direction [Bailie G17]
outer_plies_45   ±45 plies on both outer surfaces           [MH17 A-24; Bailie G7]
angle_step       limit on the angle change between adjacent
                 plies.  OFF by default: it is stated in the
                 optimisation literature as industry practice
                 but is not in either handbook, and with a 45°
                 limit it conflicts with MH17's advice to
                 alternate +θ and -θ plies.
"""
import numpy as np

SEVERITIES = ("fail", "marginal", "info", "off")

DEFAULTS = {
    "symmetric": "marginal",
    "balanced": "marginal",
    "ten_percent": "marginal",
    "max_contiguous": "marginal",
    "max_percent": "info",
    "outer_plies_45": "info",
    "angle_step": "off",
    # numeric settings
    "min_percent": 10.0,
    "max_percent_limit": 60.0,
    "max_contiguous_plies": 4,
    "max_angle_step_deg": 45.0,
}
NUMERIC = {"min_percent", "max_percent_limit", "max_contiguous_plies", "max_angle_step_deg"}
SOURCES = {
    "symmetric": "MIL-HDBK-17-3F 5.6.5.2.1(4); Bailie et al. Guideline 1",
    "balanced": "MIL-HDBK-17-3F 5.6.5.2.1(4); Bailie et al. Guideline 2",
    "ten_percent": "MIL-HDBK-17-3F 5.6.5.2.1(2) and A-18; Bailie et al. Guideline 4",
    "max_contiguous": "MIL-HDBK-17-3F 5.6.5.2.1(3) and A-21; Bailie et al. Guideline 13",
    "max_percent": "Bailie et al. Guideline 17",
    "outer_plies_45": "MIL-HDBK-17-3F A-24; Bailie et al. Guideline 7",
    "angle_step": "industry practice as listed in the optimisation literature; not in either handbook",
}
STANDARD_ANGLES = (0.0, 45.0, -45.0, 90.0)
_TOL = 1e-6


def _angle_diff(a, b):
    """Smallest angle between two fiber directions (0..90 degrees)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def direction_shares(plies):
    """Thickness share (%) of each distinct ply angle."""
    total = sum(p.thickness for p in plies)
    shares = {}
    for p in plies:
        shares[p.angle_deg] = shares.get(p.angle_deg, 0.0) + p.thickness
    return {a: 100.0 * t / total for a, t in sorted(shares.items())}


def longest_run(plies):
    best_len, best_angle, run = 0, None, 0
    prev = None
    for p in plies:
        # plies on the two sides of a sandwich core are not adjacent
        same = prev is not None and abs(p.angle_deg - prev) < _TOL and not p.gap_below
        run = run + 1 if same else 1
        prev = p.angle_deg
        if run > best_len:
            best_len, best_angle = run, p.angle_deg
    return best_len, best_angle


def evaluate(plies, A, B, D, settings):
    """Return a list of rule results: dicts with id, status, message, data.

    status is 'pass' or the configured severity ('fail'/'marginal'/'info');
    rules set to 'off' are omitted."""
    cfg = {**DEFAULTS, **(settings or {})}
    n = len(plies)
    h = sum(p.thickness for p in plies)
    out = []

    def add(rule, ok, message, data=None, not_applicable=False):
        sev = cfg[rule]
        if sev == "off":
            return
        status = "pass" if ok else sev
        if not_applicable:
            status = "info"
        out.append({"id": rule, "status": status, "message": message,
                    "source": SOURCES[rule], "data": data or {}})

    # ---- symmetric -----------------------------------------------------------
    mirror = all(abs(plies[i].angle_deg - plies[n - 1 - i].angle_deg) < _TOL
                 and abs(plies[i].thickness - plies[n - 1 - i].thickness) < 1e-12
                 and plies[i].material == plies[n - 1 - i].material
                 for i in range(n // 2))
    b_ratio = float(np.abs(B).max() / (np.abs(A).max() * h)) if h > 0 else 0.0
    add("symmetric", mirror,
        "symmetric about the midplane" if mirror else
        "not symmetric about the midplane: stretching and bending are coupled "
        "(B is non-zero), so the part will warp on cool-down from cure and "
        "bend under in-plane load",
        {"b_coupling_ratio": b_ratio})

    # ---- balanced ------------------------------------------------------------
    shares = direction_shares(plies)
    unbalanced = []
    for angle, share in shares.items():
        if abs(angle) < _TOL or abs(abs(angle) - 90.0) < _TOL:
            continue
        partner = shares.get(-angle, 0.0)
        if abs(partner - share) > 1e-6 and angle > 0:
            unbalanced.append(f"+{angle:g}: {share:.1f}% vs -{angle:g}: {partner:.1f}%")
        elif angle < 0 and -angle not in shares:
            unbalanced.append(f"-{-angle:g}: {share:.1f}% has no +{-angle:g} partner")
    balanced = not unbalanced
    add("balanced", balanced,
        "balanced: every +θ ply has a -θ partner" if balanced else
        "not balanced (" + "; ".join(unbalanced) + "): in-plane loads produce "
        "shear distortion (A16, A26 are non-zero)",
        {"a16_over_a11": float(A[0, 2] / A[0, 0]), "a26_over_a22": float(A[1, 2] / A[1, 1])})

    # ---- ten-percent rule ----------------------------------------------------
    standard = all(any(abs(a - s) < _TOL for s in STANDARD_ANGLES) for a in shares)
    min_pct = float(cfg["min_percent"])
    by_dir = {f"{s:g}": next((v for a, v in shares.items() if abs(a - s) < _TOL), 0.0)
              for s in STANDARD_ANGLES}
    if standard:
        short = [f"{d}°: {v:.1f}%" for d, v in by_dir.items() if v < min_pct - 1e-9]
        add("ten_percent", not short,
            f"at least {min_pct:g}% of plies in each of 0, +45, -45 and 90" if not short
            else f"fewer than {min_pct:g}% of plies in: " + ", ".join(short) +
            " — the laminate has little fiber-dominated strength in that direction "
            "and relies on the matrix for secondary and unplanned loads",
            {"percent_by_direction": by_dir, "min_percent": min_pct})
    else:
        add("ten_percent", True,
            "not evaluated: the layup uses angles outside the 0/±45/90 family",
            {"percent_by_angle": {f"{a:g}": v for a, v in shares.items()}},
            not_applicable=True)

    # ---- contiguous plies ----------------------------------------------------
    limit = int(cfg["max_contiguous_plies"])
    run, run_angle = longest_run(plies)
    add("max_contiguous", run <= limit,
        f"no more than {limit} adjacent plies of one orientation (longest run: {run})"
        if run <= limit else
        f"{run} adjacent plies at {run_angle:g}° (limit {limit}): thick blocks of "
        f"one orientation raise interlaminar stresses and promote matrix "
        f"cracking and edge splitting",
        {"longest_run": run, "angle_deg": run_angle, "limit": limit})

    # ---- maximum share in one direction --------------------------------------
    cap = float(cfg["max_percent_limit"])
    top_angle, top_share = max(shares.items(), key=lambda kv: kv[1])
    add("max_percent", top_share <= cap + 1e-9,
        f"no more than {cap:g}% of plies in any one direction (largest: "
        f"{top_share:.1f}% at {top_angle:g}°)" if top_share <= cap + 1e-9 else
        f"{top_share:.1f}% of plies are at {top_angle:g}° (guideline: at most "
        f"{cap:g}% in any one direction): highly directional laminates are "
        f"weak off-axis and split easily, especially at fastened joints",
        {"largest_share_percent": top_share, "angle_deg": top_angle, "limit": cap})

    # ---- outer plies ---------------------------------------------------------
    outer_ok = all(abs(abs(plies[i].angle_deg) - 45.0) < _TOL for i in (0, n - 1))
    add("outer_plies_45", outer_ok,
        "±45 plies on both outer surfaces" if outer_ok else
        f"outer plies are {plies[0].angle_deg:g}° and {plies[-1].angle_deg:g}°; "
        f"a ±45 pair at each surface is preferred: it shields the primary "
        f"load-carrying plies from surface damage and raises buckling "
        f"resistance",
        {"bottom_deg": plies[0].angle_deg, "top_deg": plies[-1].angle_deg})

    # ---- angle step ----------------------------------------------------------
    max_step = float(cfg["max_angle_step_deg"])
    steps = [_angle_diff(plies[i].angle_deg, plies[i + 1].angle_deg) for i in range(n - 1)
             if not plies[i + 1].gap_below] or [0.0]
    worst = max(steps) if steps else 0.0
    add("angle_step", worst <= max_step + _TOL,
        f"angle change between adjacent plies is at most {max_step:g}°"
        if worst <= max_step + _TOL else
        f"adjacent plies change direction by up to {worst:g}° (guideline "
        f"{max_step:g}°): large angle changes raise interlaminar shear between "
        f"those plies",
        {"largest_step_deg": worst, "limit_deg": max_step})
    return out
