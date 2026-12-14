"""The design screen: layup rules, first-ply-failure margins, panel buckling.

Config (all quantities in the units engineers write down):

    name: skin-panel-A
    material: IM7/8552            # library name, or an inline mapping
    layup: "[45/-45/0/90]2s"      # first ply listed is the bottom surface
    panel: {a_mm: 600, b_mm: 200} # a is along x (the 0-degree direction)
    loads:
      - name: LC1 compression + shear
        type: limit               # limit | ultimate
        nx: -150                  # N/mm, tension positive
        nxy: 40
    criteria:
      failure: tsai_wu
      factor_of_safety: 1.5       # applied to limit load cases

Everything here is closed-form classical laminate theory.  It is fast and
deterministic, and it is checked against published reference solutions
(`plygate validate`).  It is still a pre-screen: see NOT_COVERED.
"""
import math
from pathlib import Path

import numpy as np

from ..common import (ConfigError, EXIT_CODES, FAIL, MARGINAL, OUT_OF_ENVELOPE,
                      PASS, base_report, check_keys, load_yaml, number)
from . import buckling as buck
from . import clt, failure, rules as rules_mod
from .layup import describe, normalize_angle, parse_layup
from .materials import Material, resolve

_TOP = {"name", "kind", "material", "material_file", "layup", "plies",
        "ply_thickness_mm", "panel", "loads", "criteria", "rules", "notes",
        "known_outcome"}
_PANEL = {"a_mm", "b_mm", "edges"}
_LOAD = {"name", "type", "nx", "ny", "nxy", "mx", "my", "mxy"}
_CRITERIA = {"failure", "factor_of_safety", "buckling_factor_of_safety",
             "strength_knockdown", "marginal_margin", "design_strain",
             "matrix_failure"}
_DESIGN_STRAIN = {"tension", "compression", "shear"}
_PLY = {"angle", "material", "thickness_mm"}

# ---- applicability envelope of thin-plate theory for buckling ----------------
# Classical plate theory ignores transverse shear, so it over-predicts the
# buckling load of thick panels.  Published shear-deformable results for a
# simply supported [0/90/90/0] plate with E1/E2 = 40 (Phan, Virginia Tech
# 1984, Table 14; validation benchmark "buckling-thickness-limit") put the
# over-prediction at 0.6% at a span-to-thickness ratio of 100, 2.3% at 50,
# 14% at 20 and 54% at 10.
SPAN_THICKNESS_OK = 50.0        # at or above: thin-plate buckling is trusted
SPAN_THICKNESS_MIN = 20.0       # below: buckling is not evaluated at all

NOT_COVERED = [
    "notches, holes and bolted joints (bearing, bypass, open-hole strength)",
    "impact damage and damage tolerance (compression after impact)",
    "environment and statistical basis, beyond the single strength_knockdown factor",
    "ply drops, tapers and free-edge interlaminar stresses",
    "curved panels, stiffener interaction and postbuckling",
    "transverse shear and through-thickness stresses",
    "fatigue, creep and manufacturing defects",
    "progressive failure after the first ply fails",
]


class ScreenSpec:
    """Validated design-screen input."""

    def __init__(self, raw: dict, default_name="unnamed", base_dir=None):
        check_keys(raw, _TOP, "config")
        kind = raw.get("kind", "screen")
        if kind != "screen":
            raise ConfigError(f"config: kind is '{kind}', but this is the design "
                              f"screen. Use `plygate drape` for drape-preview configs.")
        self.name = str(raw.get("name", default_name))
        self.notes = str(raw.get("notes", ""))
        material_file = raw.get("material_file")
        if material_file is not None:
            material_file = Path(material_file)
            if not material_file.is_absolute() and base_dir is not None:
                material_file = Path(base_dir) / material_file
        self.material_file = material_file

        if ("layup" in raw) == ("plies" in raw):
            raise ConfigError("config: give the stacking sequence as either `layup` "
                              "(notation or list of angles) or `plies` (explicit "
                              "list), not both and not neither")
        default_mat = None
        if "material" in raw:
            default_mat = resolve(raw["material"], material_file, "material")
        t_override = (number(raw["ply_thickness_mm"], "ply_thickness_mm", minimum=0,
                             exclusive_min=True) * 1e-3
                      if raw.get("ply_thickness_mm") is not None else None)

        self.plies = []
        self.materials = {}
        if "layup" in raw:
            if default_mat is None:
                raise ConfigError("config: `material` is required with `layup`")
            self.layup_text = raw["layup"] if isinstance(raw["layup"], str) else None
            for angle in parse_layup(raw["layup"]):
                self._add_ply(angle, default_mat, t_override)
        else:
            self.layup_text = None
            if not isinstance(raw["plies"], list) or not raw["plies"]:
                raise ConfigError("plies: expected a non-empty list")
            for i, item in enumerate(raw["plies"]):
                where = f"plies[{i}]"
                check_keys(item, _PLY, where)
                if "angle" not in item:
                    raise ConfigError(f"{where}: missing 'angle'")
                mat = (resolve(item["material"], material_file, f"{where}.material")
                       if "material" in item else default_mat)
                if mat is None:
                    raise ConfigError(f"{where}: no material (set `material` at the "
                                      f"top level or on the ply)")
                t = (number(item["thickness_mm"], f"{where}.thickness_mm", minimum=0,
                            exclusive_min=True) * 1e-3
                     if item.get("thickness_mm") is not None else t_override)
                self._add_ply(normalize_angle(number(item["angle"], f"{where}.angle")),
                              mat, t)
        if len(self.plies) > 400:
            raise ConfigError(f"layup: {len(self.plies)} plies is more than the "
                              f"400-ply limit")

        # ---- panel ------------------------------------------------------------
        self.panel = None
        self.edges = "simply_supported"
        if raw.get("panel") is not None:
            panel = check_keys(raw["panel"], _PANEL, "panel")
            for key in ("a_mm", "b_mm"):
                if key not in panel:
                    raise ConfigError(f"panel: missing '{key}'")
            self.panel = (number(panel["a_mm"], "panel.a_mm", minimum=0, exclusive_min=True) * 1e-3,
                          number(panel["b_mm"], "panel.b_mm", minimum=0, exclusive_min=True) * 1e-3)
            self.edges = str(panel.get("edges", "simply_supported")).lower()
            if self.edges not in buck.EDGES:
                raise ConfigError(f"panel.edges: must be one of {', '.join(buck.EDGES)}; "
                                  f"got {self.edges!r}")

        # ---- loads ------------------------------------------------------------
        self.loads = []
        loads = raw.get("loads") or []
        if not isinstance(loads, list):
            raise ConfigError("loads: expected a list of load cases")
        for i, lc in enumerate(loads):
            where = f"loads[{i}]"
            check_keys(lc, _LOAD, where)
            ltype = str(lc.get("type", "limit")).lower()
            if ltype not in ("limit", "ultimate"):
                raise ConfigError(f"{where}.type: must be 'limit' or 'ultimate', got {ltype!r}")
            vals = {k: number(lc.get(k, 0.0), f"{where}.{k}") for k in
                    ("nx", "ny", "nxy", "mx", "my", "mxy")}
            self.loads.append({
                "name": str(lc.get("name", f"LC{i + 1}")), "type": ltype,
                # N/mm -> N/m ; N·mm/mm is numerically N·m/m
                "N": np.array([vals["nx"], vals["ny"], vals["nxy"]]) * 1e3,
                "M": np.array([vals["mx"], vals["my"], vals["mxy"]]),
                "input": vals,
            })

        # ---- criteria -----------------------------------------------------------
        crit = check_keys(raw.get("criteria") or {}, _CRITERIA, "criteria")
        self.criterion = str(crit.get("failure", "tsai_wu")).lower()
        if self.criterion not in failure.CRITERIA:
            raise ConfigError(f"criteria.failure: must be one of "
                              f"{', '.join(failure.CRITERIA)}; got {self.criterion!r}")
        self.fos = number(crit.get("factor_of_safety", 1.5), "criteria.factor_of_safety",
                          minimum=1.0, maximum=10.0)
        self.buckling_fos = number(crit.get("buckling_factor_of_safety", self.fos),
                                   "criteria.buckling_factor_of_safety",
                                   minimum=1.0, maximum=10.0)
        self.knockdown = number(crit.get("strength_knockdown", 1.0),
                                "criteria.strength_knockdown", minimum=0,
                                exclusive_min=True, maximum=1.0)
        self.marginal_margin = number(crit.get("marginal_margin", 0.10),
                                      "criteria.marginal_margin", minimum=0, maximum=5.0)
        self.matrix_failure = str(crit.get("matrix_failure", "fail")).lower()
        if self.matrix_failure not in ("fail", "marginal"):
            raise ConfigError(f"criteria.matrix_failure: must be 'fail' or 'marginal'; "
                              f"got {self.matrix_failure!r}")
        self.design_strain = None
        if crit.get("design_strain") is not None:
            ds = check_keys(crit["design_strain"], _DESIGN_STRAIN, "criteria.design_strain")
            if not ds:
                raise ConfigError("criteria.design_strain: give at least one of "
                                  "tension, compression, shear (microstrain)")
            self.design_strain = {k: number(v, f"criteria.design_strain.{k}", minimum=0,
                                            exclusive_min=True) * 1e-6
                                  for k, v in ds.items()}

        # ---- rules --------------------------------------------------------------
        rcfg = check_keys(raw.get("rules") or {}, set(rules_mod.DEFAULTS), "rules")
        self.rules = {}
        for key, val in rcfg.items():
            if key in rules_mod.NUMERIC:
                self.rules[key] = number(val, f"rules.{key}", minimum=0)
            else:
                if val is False:  # YAML reads a bare `off` as boolean false
                    val = "off"
                val = str(val).lower()
                if val not in rules_mod.SEVERITIES:
                    raise ConfigError(f"rules.{key}: must be one of "
                                      f"{', '.join(rules_mod.SEVERITIES)}; got {val!r}")
                self.rules[key] = val

        if self.loads and not all(m.has_strengths for m in self.materials.values()):
            missing = [m.name for m in self.materials.values() if not m.has_strengths]
            raise ConfigError(f"material: load cases are given but strengths "
                              f"(xt, xc, yt, yc, s12) are missing for "
                              f"{', '.join(missing)}")

    def _add_ply(self, angle, mat: Material, thickness):
        t = thickness if thickness is not None else mat.ply_thickness
        if not t or t <= 0:
            raise ConfigError(f"material '{mat.name}' has no ply thickness; set "
                              f"`ply_thickness_mm`")
        self.materials[mat.name] = mat
        self.plies.append(clt.Ply(angle_deg=angle, thickness=t, e1=mat.e1, e2=mat.e2,
                                  g12=mat.g12, nu12=mat.nu12, material=mat.name))

    def to_dict(self):
        return {
            "name": self.name,
            "layup": self.layup_text,
            "stacking_sequence_deg": [p.angle_deg for p in self.plies],
            "ply_thickness_mm": [round(p.thickness * 1e3, 6) for p in self.plies],
            "ply_material": [p.material for p in self.plies],
            "materials": {n: m.to_report() for n, m in self.materials.items()},
            "panel_mm": None if self.panel is None else
                        {"a": self.panel[0] * 1e3, "b": self.panel[1] * 1e3,
                         "edges": self.edges},
            "loads": [{"name": lc["name"], "type": lc["type"], **lc["input"]}
                      for lc in self.loads],
            "criteria": {"failure": self.criterion, "factor_of_safety": self.fos,
                         "buckling_factor_of_safety": self.buckling_fos,
                         "strength_knockdown": self.knockdown,
                         "marginal_margin": self.marginal_margin,
                         "matrix_failure": self.matrix_failure,
                         "design_strain_microstrain": None if self.design_strain is None
                         else {k: v * 1e6 for k, v in self.design_strain.items()}},
            "rules": {**rules_mod.DEFAULTS, **self.rules},
            "notes": self.notes,
        }


def load_spec(path) -> ScreenSpec:
    path = Path(path)
    return ScreenSpec(load_yaml(path), default_name=path.stem, base_dir=path.parent)


# ---- helpers -----------------------------------------------------------------
def _margin_status(ms, marginal_margin):
    if ms < 0:
        return "fail"
    if ms < marginal_margin:
        return "marginal"
    return "pass"


def _worst_status(statuses):
    for s in ("fail", "marginal"):
        if s in statuses:
            return s
    return "pass"


def _finite(x, digits=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), digits)


def _strengths(mat: Material, knockdown):
    return failure.Strengths(mat.xt, mat.xc, mat.yt, mat.yc, mat.s12).scaled(knockdown)


def laminate_summary(spec: ScreenSpec, A, B, D):
    h = sum(p.thickness for p in spec.plies)
    ec = clt.engineering_constants(A, B, D, h)
    areal = sum(p.thickness * spec.materials[p.material].density for p in spec.plies)
    return {
        "ply_count": len(spec.plies),
        "thickness_mm": round(h * 1e3, 6),
        "stacking_sequence": describe([p.angle_deg for p in spec.plies]),
        "percent_by_angle": {f"{a:g}": round(v, 2) for a, v in
                             rules_mod.direction_shares(spec.plies).items()},
        "areal_mass_kg_m2": round(areal, 4) if areal > 0 else None,
        "engineering_constants": {
            "Ex_gpa": round(ec["Ex"] / 1e9, 4), "Ey_gpa": round(ec["Ey"] / 1e9, 4),
            "Gxy_gpa": round(ec["Gxy"] / 1e9, 4), "nuxy": round(ec["nuxy"], 4),
            "Ex_flexural_gpa": round(ec["Ex_flex"] / 1e9, 4),
            "Ey_flexural_gpa": round(ec["Ey_flex"] / 1e9, 4),
        },
        "A_N_per_mm": (A / 1e3).round(3).tolist(),
        "B_N": B.round(6).tolist(),
        "D_N_mm": (D * 1e3).round(3).tolist(),
    }


def _mode_class(stress_12, strengths):
    """'fiber' or 'matrix': which strength the stress state uses most."""
    s1, s2, t12 = (float(v) for v in stress_12)
    fiber = s1 / strengths.xt if s1 >= 0 else -s1 / strengths.xc
    matrix = max(s2 / strengths.yt if s2 >= 0 else -s2 / strengths.yc,
                 abs(t12) / strengths.s)
    return "fiber" if fiber >= matrix else "matrix"


def strength_check(spec: ScreenSpec, A, B, D):
    """First-ply failure for every load case.

    Two numbers are reported per case: the strength ratio by the selected
    criterion (first failure of any kind), and the fiber strength ratio (first
    fiber-direction failure by maximum stress, from the same linear analysis
    with no stiffness loss after matrix cracking)."""
    cases, statuses, reasons = [], [], []
    for lc in spec.loads:
        fos = spec.fos if lc["type"] == "limit" else 1.0
        eps0, kappa = clt.midplane_response(A, B, D, lc["N"], lc["M"])
        states = clt.ply_states(spec.plies, eps0, kappa)
        best = {c: (math.inf, None, None, None) for c in failure.CRITERIA}
        fiber_ratio = math.inf
        for st in states:
            ply = spec.plies[st["ply"] - 1]
            strengths = _strengths(spec.materials[ply.material], spec.knockdown)
            for c in failure.CRITERIA:
                ratio, mode = failure.strength_ratio(c, st, strengths, ply)
                if ratio < best[c][0]:
                    best[c] = (ratio, mode, st, strengths)
            s1 = float(st["stress_12"][0])
            if s1 > 0:
                fiber_ratio = min(fiber_ratio, strengths.xt / s1)
            elif s1 < 0:
                fiber_ratio = min(fiber_ratio, strengths.xc / -s1)
        ratio, mode, st, strengths = best[spec.criterion]
        if math.isinf(ratio):
            cases.append({"name": lc["name"], "type": lc["type"], "status": "pass",
                          "strength_ratio": None, "margin_of_safety": None,
                          "note": "no stress in any ply for this load case"})
            statuses.append("pass")
            continue
        ms = ratio / fos - 1.0
        fiber_ms = fiber_ratio / fos - 1.0
        mode_class = _mode_class(st["stress_12"], strengths)
        status = _margin_status(ms, spec.marginal_margin)
        downgraded = False
        if (status == "fail" and mode_class == "matrix" and fiber_ms >= 0
                and spec.matrix_failure == "marginal"):
            status, downgraded = "marginal", True
        statuses.append(status)
        crit_ply = {"ply": st["ply"], "angle_deg": st["angle_deg"],
                    "location": st["location"], "mode": mode, "mode_class": mode_class,
                    "stress_12_mpa": [round(float(v) / 1e6, 3) for v in st["stress_12"]],
                    "strain_12_microstrain": [round(float(v) * 1e6, 1) for v in st["strain_12"]]}
        cases.append({
            "name": lc["name"], "type": lc["type"], "status": status,
            "factor_of_safety": fos,
            "strength_ratio": _finite(ratio), "margin_of_safety": _finite(ms),
            "fiber_strength_ratio": _finite(fiber_ratio),
            "fiber_margin_of_safety": _finite(fiber_ms),
            "critical": crit_ply,
            "strength_ratio_by_criterion": {c: _finite(best[c][0]) for c in failure.CRITERIA},
            "midplane_strain_microstrain": [round(float(v) * 1e6, 2) for v in eps0],
            "curvature_per_m": [round(float(v), 6) for v in kappa],
        })
        if status != "pass":
            where = (f"critical ply {st['ply']} ({st['angle_deg']:g}°, {st['location']}), "
                     f"{mode}")
            numbers = (f"margin of safety {ms:+.2f} (strength ratio {ratio:.2f} against "
                       f"a factor of {fos:g})")
            crit = spec.criterion.replace("_", "-")
            if downgraded:
                reasons.append(
                    f"strength: load case '{lc['name']}' reaches first-ply failure by "
                    f"{crit} in a matrix-dominated mode: {numbers}; {where}. The fibers "
                    f"keep a margin of {fiber_ms:+.2f}, and this config sets "
                    f"matrix_failure: marginal, so matrix cracking is flagged rather "
                    f"than failed")
            else:
                verb = "fails" if status == "fail" else "has a thin margin on"
                extra = ""
                if status == "fail" and mode_class == "matrix" and fiber_ms >= 0:
                    extra = (f". This is a matrix-dominated mode (onset of matrix "
                             f"cracking, not rupture): the fibers keep a margin of "
                             f"{fiber_ms:+.2f}")
                reasons.append(f"strength: load case '{lc['name']}' {verb} first-ply "
                               f"failure by {crit}: {numbers}; {where}{extra}")
    return {"status": _worst_status(statuses), "criterion": spec.criterion,
            "strength_knockdown": spec.knockdown, "matrix_failure": spec.matrix_failure,
            "load_cases": cases}, reasons


def design_strain_check(spec: ScreenSpec, A, B, D):
    h = sum(p.thickness for p in spec.plies)
    cases, statuses, reasons = [], [], []
    for lc in spec.loads:
        fos = spec.fos if lc["type"] == "limit" else 1.0
        eps0, kappa = clt.midplane_response(A, B, D, lc["N"], lc["M"])
        worst = {"tension": 0.0, "compression": 0.0, "shear": 0.0}
        for z in (-h / 2, 0.0, h / 2):
            e_max, e_min, g_max = clt.principal_strains(eps0 + z * kappa)
            worst["tension"] = max(worst["tension"], e_max)
            worst["compression"] = max(worst["compression"], -e_min)
            worst["shear"] = max(worst["shear"], g_max)
        margins = {}
        for mode, allow in spec.design_strain.items():
            applied = worst[mode] * fos
            margins[mode] = math.inf if applied <= 0 else allow / applied - 1.0
        mode = min(margins, key=margins.get)
        ms = margins[mode]
        status = "pass" if math.isinf(ms) else _margin_status(ms, spec.marginal_margin)
        statuses.append(status)
        cases.append({"name": lc["name"], "status": status, "governing": mode,
                      "margin_of_safety": _finite(ms),
                      "applied_microstrain": {k: round(v * fos * 1e6, 1)
                                              for k, v in worst.items()},
                      "allowable_microstrain": {k: v * 1e6
                                                for k, v in spec.design_strain.items()}})
        if status != "pass":
            reasons.append(
                f"design strain: load case '{lc['name']}' "
                f"{'exceeds' if status == 'fail' else 'is close to'} the {mode} strain "
                f"cutoff: {worst[mode] * fos * 1e6:.0f} against "
                f"{spec.design_strain[mode] * 1e6:.0f} microstrain "
                f"(margin {ms:+.2f})")
    return {"status": _worst_status(statuses), "load_cases": cases}, reasons


def buckling_check(spec: ScreenSpec, A, B, D, symmetric):
    """Returns (check dict, reasons, envelope findings)."""
    a, b = spec.panel
    h = sum(p.thickness for p in spec.plies)
    span_thickness = min(a, b) / h
    findings, reasons = [], []
    check = {"span_to_thickness": round(span_thickness, 2),
             "edges": spec.edges, "edges_description": buck.EDGE_LABELS[spec.edges],
             "method": "Rayleigh-Ritz, classical plate theory"}
    if spec.edges != "simply_supported":
        findings.append({
            "severity": "info", "check": "buckling_edges",
            "message": f"buckling assumes {buck.EDGE_LABELS[spec.edges]}. Real "
                       f"supports are never fully clamped, so this is an upper "
                       f"estimate; simply supported edges give the conservative one"})
    if span_thickness < SPAN_THICKNESS_MIN:
        msg = (f"panel span-to-thickness ratio is {span_thickness:.1f}; thin-plate "
               f"theory over-predicts the buckling load of panels this thick (by 14% "
               f"at a ratio of 20 and 54% at 10 in published shear-deformable "
               f"results for a carbon cross-ply plate), so the buckling check was "
               f"not evaluated. Buckling of this panel needs shear-deformable "
               f"analysis.")
        findings.append({"severity": "marginal", "check": "buckling_thin_plate",
                         "message": msg})
        check.update(status="not_evaluated", note=msg)
        return check, reasons, findings
    statuses = []
    if span_thickness < SPAN_THICKNESS_OK:
        msg = (f"panel span-to-thickness ratio is {span_thickness:.1f}, below "
               f"{SPAN_THICKNESS_OK:g}: thin-plate theory over-predicts the buckling "
               f"load here (by about 2% at 50, rising to 14% at 20, in published "
               f"shear-deformable results for a carbon cross-ply plate), so "
               f"buckling margins are optimistic")
        findings.append({"severity": "marginal", "check": "buckling_thin_plate",
                         "message": msg})
    D_eff = D
    if not symmetric:
        D_eff = D - B @ np.linalg.solve(A, B)
        msg = ("the laminate is not symmetric: buckling uses the reduced bending "
               "stiffness D - B A^-1 B, an approximation that ignores the "
               "prebuckling bending an unsymmetric laminate undergoes")
        findings.append({"severity": "marginal", "check": "buckling_unsymmetric",
                         "message": msg})
        check["bending_stiffness"] = "reduced (D - B A^-1 B)"
    gamma = float(D_eff[0, 2] / (D_eff[0, 0] ** 3 * D_eff[1, 1]) ** 0.25)
    delta = float(D_eff[1, 2] / (D_eff[0, 0] * D_eff[1, 1] ** 3) ** 0.25)
    check["bend_twist_parameters"] = {"gamma": round(gamma, 4), "delta": round(delta, 4)}
    cases = []
    for lc in spec.loads:
        fos = spec.buckling_fos if lc["type"] == "limit" else 1.0
        nx, ny, nxy = (float(v) for v in lc["N"])
        lam = buck.buckling_factor(D_eff, a, b, nx, ny, nxy, edges=spec.edges)
        entry = {"name": lc["name"], "type": lc["type"], "factor_of_safety": fos}
        if math.isinf(lam):
            entry.update(status="pass", load_factor=None, margin_of_safety=None,
                         note="no compressive or shear in-plane load: cannot buckle")
            statuses.append("pass")
        else:
            ms = lam / fos - 1.0
            status = _margin_status(ms, spec.marginal_margin)
            statuses.append(status)
            entry.update(status=status, load_factor=_finite(lam),
                         margin_of_safety=_finite(ms))
            if np.any(lc["M"] != 0):
                entry["note"] = "applied moments are ignored by the buckling check"
            if status != "pass":
                reasons.append(
                    f"buckling: load case '{lc['name']}' "
                    f"{'buckles' if status == 'fail' else 'has a thin buckling margin'}"
                    f": the panel buckles at {lam:.2f}x the applied load against a "
                    f"factor of {fos:g} (margin of safety {ms:+.2f})")
        cases.append(entry)
    check.update(status=_worst_status(statuses), load_cases=cases)
    return check, reasons, findings


def evaluate(spec: ScreenSpec, config_path=None):
    """Run the design screen and return the screening-report dict."""
    report = base_report("design_screen", spec.name, spec.to_dict(), config_path)
    findings, reasons, statuses = [], [], []

    # ---- envelope: material sanity ------------------------------------------
    reject = False
    for mat in spec.materials.values():
        nu21 = mat.nu12 * mat.e2 / mat.e1
        if 1.0 - mat.nu12 * nu21 <= 0:
            findings.append({"severity": "reject", "check": "material",
                             "message": f"material '{mat.name}' is non-physical: "
                                        f"1 - nu12*nu21 = {1.0 - mat.nu12 * nu21:g} <= 0"})
            reject = True
        elif mat.e2 > mat.e1:
            findings.append({"severity": "info", "check": "material",
                             "message": f"material '{mat.name}' has E2 > E1; check "
                                        f"that direction 1 is the fiber direction"})
    if reject:
        report["envelope"] = {"status": "reject", "findings": findings}
        report["checks"] = {}
        report["verdict"] = OUT_OF_ENVELOPE
        report["reasons"] = [f["message"] for f in findings if f["severity"] == "reject"]
        report["exit_code"] = EXIT_CODES[OUT_OF_ENVELOPE]
        return report

    A, B, D = clt.abd(spec.plies)
    report["laminate"] = laminate_summary(spec, A, B, D)
    checks = {}

    # ---- design rules ---------------------------------------------------------
    rule_results = rules_mod.evaluate(spec.plies, A, B, D, spec.rules)
    rule_status = _worst_status([r["status"] for r in rule_results])
    checks["design_rules"] = {"status": rule_status, "rules": rule_results}
    statuses.append(rule_status)
    for r in rule_results:
        if r["status"] in ("fail", "marginal"):
            reasons.append(f"design rule '{r['id']}': {r['message']}")
    symmetric = next((r["status"] == "pass" for r in rule_results
                      if r["id"] == "symmetric"), None)
    if symmetric is None:  # rule switched off: decide from B directly
        h = sum(p.thickness for p in spec.plies)
        symmetric = bool(np.abs(B).max() <= 1e-9 * np.abs(A).max() * h)

    # ---- strength ---------------------------------------------------------------
    if spec.loads:
        checks["strength"], rs = strength_check(spec, A, B, D)
        statuses.append(checks["strength"]["status"])
        reasons += rs
        # only worth saying when the margin is thin enough for 7-8% to matter
        if any(c.get("critical", {}).get("mode_class") == "fiber"
               and c["critical"]["stress_12_mpa"][0] < 0
               and c["margin_of_safety"] < 0.25
               for c in checks["strength"]["load_cases"]) and spec.knockdown >= 1.0:
            findings.append({
                "severity": "info", "check": "compression_strength",
                "message": "a load case is governed by fiber compression and no "
                           "strength_knockdown is set. With mean lamina strengths, "
                           "first-ply failure exceeded the measured compression "
                           "strength of two of three public IM7/8552 laminates by 7 to "
                           "8% (validation benchmark 'strength-vs-tests'): apply the "
                           "knockdown or design strain cutoff your stress group uses"})
        if spec.design_strain:
            checks["design_strain"], rs = design_strain_check(spec, A, B, D)
            statuses.append(checks["design_strain"]["status"])
            reasons += rs
    else:
        checks["strength"] = {"status": "not_evaluated",
                              "note": "no load cases given; only the design rules "
                                      "were checked"}
        findings.append({"severity": "info", "check": "loads",
                         "message": "no load cases were given, so strength and "
                                    "buckling were not evaluated; a PASS here means "
                                    "only that the layup follows the design rules"})

    # ---- buckling ---------------------------------------------------------------
    if spec.panel and spec.loads:
        checks["buckling"], rs, fs = buckling_check(spec, A, B, D, symmetric)
        if checks["buckling"]["status"] != "not_evaluated":
            statuses.append(checks["buckling"]["status"])
        reasons += rs
        findings += fs
    elif spec.loads:
        checks["buckling"] = {"status": "not_evaluated",
                              "note": "no panel dimensions given"}
        if any((lc["N"][0] < 0) or (lc["N"][1] < 0) or (lc["N"][2] != 0)
               for lc in spec.loads):
            findings.append({"severity": "info", "check": "buckling",
                             "message": "compressive or shear loads are present but "
                                        "no `panel` dimensions were given, so "
                                        "buckling was not checked"})

    for f in findings:
        if f["severity"] == "marginal":
            statuses.append("marginal")
            reasons.append(f"envelope: {f['message']}")

    env_status = "marginal" if any(f["severity"] == "marginal" for f in findings) else "ok"
    report["envelope"] = {"status": env_status, "findings": findings}
    report["checks"] = checks
    report["not_covered"] = NOT_COVERED
    if "fail" in statuses:
        verdict = FAIL
    elif "marginal" in statuses:
        verdict = MARGINAL
    else:
        verdict = PASS
        done = ["layup design rules"]
        if spec.loads:
            done.append(f"first-ply failure ({spec.criterion.replace('_', '-')}) for "
                        f"{len(spec.loads)} load case(s)")
            if spec.design_strain:
                done.append("design strain cutoffs")
            if checks.get("buckling", {}).get("status") == "pass":
                done.append("panel buckling")
        reasons = ["all checks passed: " + ", ".join(done)]
    report["verdict"] = verdict
    report["reasons"] = reasons
    report["exit_code"] = EXIT_CODES[verdict]
    return report
