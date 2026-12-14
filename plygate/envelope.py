"""The envelope guard — PlyGate's differentiating feature.

Before any solve, the requested configuration is validated against the
OPERATING ENVELOPE empirically mapped by nedo-experiments 002/003/004/005.
Out-of-envelope configs get an honest "outside validated envelope" verdict
instead of a confident wrong answer.

Every threshold below is a measured number from the experiment reports, with
its provenance in the adjacent comment.  Do not tune these without new data.
"""
from dataclasses import dataclass, field

from .config import LaminateSpec, STOCK_BENDING

# ---- anisotropy (experiment 002: E1/E2 swept 5:1 .. 10^4:1) -----------------
ANISO_SETTLE_5IT = 20.0   # 002: quasi-static settling cliff sits between 20:1
                          # and 50:1 at the paper's 5 it/step
ANISO_MAX = 50.0          # 002 verdict: "the practical zero-shot envelope for
                          # composite-ply work at paper settings is E1/E2 <~ 50";
                          # advantage over classical GD+LS collapses at 50-100:1
ANISO_DIVERGENCE = 100.0  # 002: a true divergence cliff (NaN within 30 steps)
                          # sits between 100:1 and 1000:1 once the iteration
                          # budget exposes it; 005: the hybrid polish does NOT
                          # rescue 100:1 cheaply (caps at 60 it/step, 6.8x cost)

# ---- inter-ply bond (experiments 003/004/005: k swept {10, 100, 1000}) ------
BOND_MAX = 1000.0         # validated ceiling; k=1000 is 004/005's worst case,
                          # solvable only with qs polish or heavy bending
BOND_SOFT = 10.0          # 003: k=10 settles but the interface is visibly
                          # compliant (2.8 mm steady gap) — partial delamination
                          # by under-stiffness; the gap check will judge it

# ---- bending stiffness (experiment 004: edge_ke swept 4 decades at k=1000) --
BEND_MIN = 5.0e-5         # 0.1x stock: gap stays small but the sheet NEVER
                          # settles (0.17 m/s perpetual jitter) — flatness there
                          # is jitter-masked, not an operating point
BEND_MARGINAL_LO = 10 * STOCK_BENDING   # 004: the 10-32x stock band is
BEND_MARGINAL_HI = 32 * STOCK_BENDING   # MARGINAL — injection switches on/off
                                        # with execution-order noise (32x
                                        # delaminated again at +1.9 mm/s)
BEND_ROBUST = 0.16        # 004: edge_ke >= 0.16 (>=320x stock) robustly
                          # suppresses the blister mode with sag ratio 1.000
BEND_MAX = 0.5            # validated ceiling of the 004 sweep

# ---- drape scenario (all experiments: one validated scene) ------------------
MESH_N_VALIDATED = 65     # 002 caveat: cliff locations may shift with mesh
SIDE_VALIDATED = 1.0      # resolution/scale — flag other values as unvalidated

# ---- material scale (experiments 001-005: ONE material scale was ever run) ---
# Every experiment used transverse stiffness E2 = 40 N/m, G12 = 20 N/m,
# nu12 = 0.3 and areal density 0.2 kg/m^2; only E1 was swept.  The anisotropy
# ratio alone therefore does not describe the validated region: absolute
# stiffness relative to weight sets the conditioning of the solve.
E_MIN_VALIDATED = 40.0    # N/m, thickness-integrated transverse stiffness
G12_OVER_EMIN_VALIDATED = 0.5
NU12_VALIDATED = 0.3
DENSITY_VALIDATED = 0.2   # kg/m^2
NEARBY_TOL = 0.02         # within 2% counts as "the validated value"
SCALE_REJECT_FACTOR = 10.0  # more than a decade from the validated value:
                          # refuse.  PlyGate v0.2 probe (2026-12-13, 17x17 CPU):
                          # a real carbon/epoxy ply in real units (E2 ~ 1.1e6
                          # N/m, 28,000x the validated scale) passed the v0.1
                          # guard and then failed to converge, static residual
                          # 163x tolerance — a false FAIL of a sound laminate.

# ---- hold length (004/005: drift and growth were fitted over 4 s holds) ------
HOLD_MIN_S = 4.0


@dataclass
class EnvelopeResult:
    status: str = "ok"                    # ok | marginal | reject
    findings: list = field(default_factory=list)
    adjustments: dict = field(default_factory=dict)

    def add(self, severity, check, message):
        self.findings.append({"severity": severity, "check": check,
                              "message": message})
        if severity == "reject":
            self.status = "reject"
        elif severity == "marginal" and self.status != "reject":
            self.status = "marginal"

    def to_dict(self):
        return {"status": self.status, "findings": self.findings,
                "adjustments": self.adjustments}


def evaluate_envelope(spec: LaminateSpec) -> EnvelopeResult:
    r = EnvelopeResult()
    ratio = spec.anisotropy_ratio

    # --- ply count ------------------------------------------------------------
    if spec.plies not in (1, 2):
        r.add("reject", "plies",
              f"{spec.plies} plies requested; the validated envelope covers 1 "
              f"and 2 plies only (experiments 001-005). Stacks of 3+ plies are "
              f"untested — no verdict can be trusted.")

    # --- anisotropy ratio (002) -----------------------------------------------
    if ratio > ANISO_MAX:
        detail = (f"fiber anisotropy E1/E2 = {ratio:.0f}:1 exceeds the validated "
                  f"envelope of {ANISO_MAX:.0f}:1. Experiment 002: the learned "
                  f"optimizer's advantage over classical methods collapses at "
                  f"50-100:1, quasi-static settling fails, and a hard divergence "
                  f"cliff (NaN) sits between 100:1 and 1000:1 once the iteration "
                  f"budget exposes it. Experiment 005: the hybrid polish does not "
                  f"rescue 100:1 cheaply (L-BFGS caps at 60 it/step, ~6.8x cost, "
                  f"never meets tolerance). Above the cliff, under-resolved solves "
                  f"show ARTIFICIAL COMPLIANCE — the result looks plausible and is "
                  f"wrong. PlyGate refuses to pretend otherwise.")
        r.add("reject", "anisotropy", detail)
    elif ratio > ANISO_SETTLE_5IT:
        r.adjustments["iterations"] = 50
        r.add("info", "anisotropy",
              f"E1/E2 = {ratio:.0f}:1 is above the 5-iteration settling cliff "
              f"(20:1, experiment 002); the learned budget is raised to 50 "
              f"iterations/step (002's verified fix).")

    # --- bond stiffness (003/004/005) ------------------------------------------
    if spec.plies == 2:
        k = spec.bond_stiffness
        if k > BOND_MAX:
            r.add("reject", "bond_stiffness",
                  f"bond stiffness k = {k:g} N/m exceeds the validated ceiling of "
                  f"{BOND_MAX:g} (experiments 003/004/005 swept k in {{10, 100, "
                  f"1000}}). Stiffer bonds add an untested stiff mode; no verdict "
                  f"can be trusted.")
        elif k == 0:
            r.add("info", "bond_stiffness",
                  "bond stiffness is 0: the plies are unbonded and there is no "
                  "contact model between them, so they will separate freely. "
                  "Expect the gap check to fail.")
        elif 0 < k < BOND_SOFT:
            r.add("info", "bond_stiffness",
                  f"bond stiffness k = {k:g} N/m is below the softest validated "
                  f"value ({BOND_SOFT:g}); experiment 003 measured a visibly "
                  f"compliant interface at k=10 (2.8 mm steady gap). The gap "
                  f"check will judge the result.")
        # laminates always use the 50-iteration budget (003: k>=100 at 5 it/step
        # never settles — the bond adds a stiff mode on top of ply anisotropy)
        r.adjustments["iterations"] = 50
        if (k >= 1000.0 and spec.bending_stiffness < BEND_ROBUST
                and spec.polish == "none"):
            r.add("info", "delamination_risk",
                  f"stiff bond (k = {k:g}) at low bending stiffness "
                  f"({spec.bending_stiffness:g} < {BEND_ROBUST}) with no polish: "
                  f"experiments 003/004 measured optimizer-injected delamination "
                  f"(~2.2-2.7 mm/s gap growth) in exactly this regime. The run "
                  f"proceeds; expect the gap and energy checks to fail.")

    # --- bending stiffness (004) -----------------------------------------------
    b = spec.bending_stiffness
    if b < BEND_MIN or b > BEND_MAX:
        r.add("reject", "bending_stiffness",
              f"bending stiffness edge_ke = {b:g} is outside the validated range "
              f"[{BEND_MIN:g}, {BEND_MAX:g}] swept in experiment 004.")
    elif b <= BEND_MIN * 1.01:
        r.add("marginal", "bending_stiffness",
              f"edge_ke = {b:g} (0.1x stock): experiment 004 found this regime "
              f"never settles (0.17 m/s perpetual jitter) — a quiet gap there is "
              f"jitter-masked, not an operating point.")
    elif spec.plies == 2 and BEND_MARGINAL_LO <= b <= BEND_MARGINAL_HI:
        r.add("marginal", "bending_stiffness",
              f"edge_ke = {b:g} sits in the 10-32x-stock MARGINAL band mapped by "
              f"experiment 004: blister injection switches on and off with "
              f"execution-order noise there (32x delaminated at +1.9 mm/s while "
              f"10x was bounded). 'Raise bending a little' is not safe — raise "
              f"it a lot (>= {BEND_ROBUST}) or rely on the quasi-static polish.")

    # --- drape scenario --------------------------------------------------------
    if spec.mesh_n != MESH_N_VALIDATED or abs(spec.side_m - SIDE_VALIDATED) > 1e-9:
        r.add("marginal", "drape_scenario",
              f"mesh {spec.mesh_n}x{spec.mesh_n}, side {spec.side_m} m differs "
              f"from the validated scene (65x65, 1.0 m). Experiment 002's caveat: "
              f"cliff locations may shift with mesh resolution and scale — "
              f"verdicts here are capped at MARGINAL.")

    # --- material sanity -------------------------------------------------------
    nu21 = spec.nu12 * spec.e2 / spec.e1
    if 1.0 - spec.nu12 * nu21 <= 0:
        r.add("reject", "material",
              f"non-physical ply: 1 - nu12*nu21 = {1.0 - spec.nu12 * nu21:g} <= 0 "
              f"(plane-stress stiffness matrix not positive).")

    # --- material scale: only one was ever validated ---------------------------
    e_min = min(spec.e1, spec.e2)
    _scale_check(r, "stiffness_scale", "transverse (lower) ply stiffness",
                 e_min, E_MIN_VALIDATED, "N/m",
                 "Real structural plies are orders of magnitude stiffer than the "
                 "validated cloth-scale sheet; use `plygate screen` (classical "
                 "laminate theory, real units) for those.")
    _scale_check(r, "shear_stiffness", "shear-to-transverse stiffness ratio G12/E_min",
                 spec.g12 / e_min, G12_OVER_EMIN_VALIDATED, "")
    _scale_check(r, "density", "areal density", spec.density, DENSITY_VALIDATED,
                 "kg/m^2")
    if not 0.0 <= spec.nu12 < 0.5:
        r.add("reject", "poisson",
              f"nu12 = {spec.nu12:g} is outside [0, 0.5); every experiment used "
              f"nu12 = {NU12_VALIDATED}. No verdict can be trusted.")
    elif abs(spec.nu12 - NU12_VALIDATED) > 0.01:
        r.add("marginal", "poisson",
              f"nu12 = {spec.nu12:g} differs from the only validated value "
              f"({NU12_VALIDATED}); verdicts here are capped at MARGINAL.")

    # --- hold length -----------------------------------------------------------
    if spec.polish == "qs-lbfgs" and spec.switch_time_s >= spec.duration_s:
        r.add("marginal", "hold",
              f"switch_time_s ({spec.switch_time_s:g}) is not before duration_s "
              f"({spec.duration_s:g}): the quasi-static polish never runs, so no "
              f"static state is reached.")
    else:
        hold = spec.duration_s - (spec.switch_time_s if spec.polish == "qs-lbfgs" else 0.0)
        if hold < HOLD_MIN_S:
            r.add("marginal", "hold",
                  f"the hold is {hold:g} s; experiments 004/005 fitted gap growth "
                  f"and energy drift over holds of at least {HOLD_MIN_S:g} s. A "
                  f"shorter hold cannot show slow drift.")

    # --- transient-only screens measure the solver, not the laminate -----------
    if spec.polish == "none":
        r.add("info", "solver_attribution",
              "polish is 'none': this run uses the learned optimizer alone. "
              "Experiments 003/004 proved that optimizer injects energy during "
              "long holds, so a FAIL here can be a solver artifact rather than a "
              "property of the laminate. Re-run with the default polish before "
              "drawing a design conclusion.")

    return r


def _scale_check(r, check, label, value, validated, unit, extra=""):
    """One-material-scale guard: the validated value passes, anything else
    within a decade is unvalidated (MARGINAL), anything further is refused."""
    ratio = value / validated
    unit = f" {unit}" if unit else ""
    if abs(ratio - 1.0) <= NEARBY_TOL:
        return
    if ratio > SCALE_REJECT_FACTOR or ratio < 1.0 / SCALE_REJECT_FACTOR:
        r.add("reject", check,
              f"{label} = {value:g}{unit} is {ratio:.3g}x the only value the "
              f"experiment series validated ({validated:g}{unit}); more than "
              f"{SCALE_REJECT_FACTOR:g}x away, the solver's behaviour is unmapped "
              f"and a v0.2 probe at real carbon-ply stiffness failed to converge. "
              f"No verdict can be trusted. {extra}".strip())
    else:
        r.add("marginal", check,
              f"{label} = {value:g}{unit} differs from the only validated value "
              f"({validated:g}{unit}); the experiment series never varied it, so "
              f"verdicts here are capped at MARGINAL.")
