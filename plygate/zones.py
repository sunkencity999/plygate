"""Zone-to-zone rules: what happens to the plies where two laminates meet.

A part is a set of zones, each with its own laminate, and the plies that one
zone has and its neighbour lacks have to end somewhere between them.  This
check takes the laminates and which of them touch, works out which plies are
dropped at each boundary, and holds the result against the published ply
drop-off guidelines:

    continuity        every ply of the thinner zone carries on into the thicker
                      one (plies are only added or only dropped at a boundary)
    surface_plies     the outer plies are continuous (MIL-HDBK-17-3F A-15;
                      Bailie et al. Guideline 35)
    adjacent_drops    dropped plies are not next to each other in the stack
                      (MIL-HDBK-17-3F A-25)
    angle_pairs       a +θ ply is dropped together with a -θ ply (Bailie et al.
                      Guideline 34)
    symmetry          a symmetric laminate stays symmetric (MIL-HDBK-17-3F A-15,
                      A-26)
    poisson_mismatch  Poisson's ratios of the two laminates differ by less than
                      0.1 (MIL-HDBK-17-3F 5.6.5.2.2 item 8; Bailie et al.
                      Guideline 14)
    taper             the transition is long enough: 20:1 across the primary
                      load direction, 10:1 across a secondary one (Bailie et al.
                      Guideline 33), at most two plies and 0.25 mm per drop,
                      drops at least 5.1 mm apart (MIL-HDBK-17-3F A-25, A-26)

Neither handbook states the continuity rule in so many words; it is how the
guidelines above are usually read ("add between continuous plies").  Whether
it is a failure or a warning is a setting.

Which ply is which.  A ply table and PCOMPG cards name each ply, so the dropped
plies are known.  Plain stacking sequences do not: there the plies are matched
in order, and where several matches are possible the one that best satisfies
the rules is taken (the most favourable reading of the drawing).
"""
import math
from dataclasses import dataclass
from pathlib import Path

from .common import (ConfigError, EXIT_CODES, FAIL, MARGINAL, PASS, base_report,
                     check_keys, load_yaml, number, write_report)
from .laminate import clt
from .laminate import rules as rules_mod
from .laminate.layup import is_symmetric, normalize_angle, to_notation

SEVERITIES = ("fail", "marginal", "info", "off")
DEFAULTS = {
    "continuity": "fail",
    "surface_plies": "fail",
    "adjacent_drops": "marginal",
    "angle_pairs": "marginal",
    "symmetry": "marginal",
    "poisson_mismatch": "marginal",
    "taper": "marginal",
    # numeric settings
    "max_poisson_mismatch": 0.1,
    "taper_ratio_primary": 20.0,
    "taper_ratio_secondary": 10.0,
    "max_plies_per_drop": 2,
    "max_drop_thickness_mm": 0.25,
    "min_drop_spacing_mm": 5.1,
}
NUMERIC = {"max_poisson_mismatch", "taper_ratio_primary", "taper_ratio_secondary",
           "max_plies_per_drop", "max_drop_thickness_mm", "min_drop_spacing_mm"}
RULES = ("continuity", "surface_plies", "adjacent_drops", "angle_pairs", "symmetry",
         "poisson_mismatch", "taper")
TITLES = {"continuity": "ply continuity", "surface_plies": "continuous surface plies",
          "adjacent_drops": "no adjacent drops", "angle_pairs": "angle plies dropped in pairs",
          "symmetry": "symmetry kept", "poisson_mismatch": "Poisson's ratio mismatch",
          "taper": "transition length"}
SOURCES = {
    "continuity": "common reading of MIL-HDBK-17-3F A-15 (add between continuous plies); "
                  "not stated as a rule in either handbook",
    "surface_plies": "MIL-HDBK-17-3F A-15; Bailie et al. Guideline 35",
    "adjacent_drops": "MIL-HDBK-17-3F A-25",
    "angle_pairs": "Bailie et al. Guideline 34",
    "symmetry": "MIL-HDBK-17-3F A-15 and A-26",
    "poisson_mismatch": "MIL-HDBK-17-3F 5.6.5.2.2 item 8; Bailie et al. Guideline 14",
    "taper": "Bailie et al. Guideline 33; MIL-HDBK-17-3F A-25 and A-26",
}
NOT_COVERED = [
    "where on the part the drops are: not in fastener patterns (MIL-HDBK-17-3F A-16) and "
    "not across spar, rib or frame flanges (A-27)",
    "interlaminar stress and delamination at the drops: this is a rules check, not an "
    "analysis",
    "the order in which the plies are dropped along the transition and the shape of each "
    "ply boundary",
    "the layup design rules of each zone: they are listed here for information and "
    "get their own verdict from the design screen (plygate screen)",
]
DIRECTIONS = ("primary", "secondary")
MAX_ZONES_IN_MAP = 14
_TOP = {"kind", "name", "notes", "material", "material_file", "ply_thickness_mm", "zones",
        "transitions", "rules"}
_ZONE = {"layup", "plies", "config", "material", "ply_thickness_mm"}
_TRANSITION = {"between", "length_mm", "direction"}


@dataclass
class Zone:
    name: str
    angles: list
    keys: list                  # what makes two plies "the same" when they have no ids
    plies: list                 # clt.Ply, for stiffness
    thickness_mm: list = None   # per ply; None when the deck's units are not known
    ids: list = None            # explicit ply identities (ply table rows, PCOMPG ids)
    labels: list = None         # what to call each ply in messages
    source: str = ""

    def label(self, i):
        if self.labels and self.labels[i]:
            return f"{self.labels[i]} ({self.angles[i]:g}°)"
        return f"ply {i + 1} ({self.angles[i]:g}°)"

    @property
    def total_mm(self):
        return None if self.thickness_mm is None else sum(self.thickness_mm)


@dataclass
class Transition:
    a: str
    b: str
    length_mm: float = None
    direction: str = "primary"
    note: str = ""


# ---- matching the plies of two stacks ----------------------------------------------------
def align(thick, thin):
    """Match two stacks of keys in order.  Returns (pairs, dropped, unmatched):
    index pairs that are the same ply, indices of `thick` with no partner, and
    indices of `thin` with no partner.

    The match keeps as many plies as possible; among equal matches it prefers
    not to drop surface plies and not to drop neighbours."""
    n, m = len(thick), len(thin)
    best = [[[None, None] for _ in range(m + 1)] for _ in range(n + 1)]
    back = [[[None, None] for _ in range(m + 1)] for _ in range(n + 1)]
    best[0][0][0] = (0, 0)
    for i in range(n + 1):
        row = best[i]
        for j in range(m + 1):
            for d in (0, 1):
                cur = row[j][d]
                if cur is None:
                    continue
                matches, score = cur
                if i < n:
                    cand = (matches, score - (1 if d else 0) - (10 if i in (0, n - 1) else 0))
                    if best[i + 1][j][1] is None or cand > best[i + 1][j][1]:
                        best[i + 1][j][1] = cand
                        back[i + 1][j][1] = (i, j, d, "drop")
                if j < m:
                    cand = (matches, score - 100)
                    if row[j + 1][d] is None or cand > row[j + 1][d]:
                        row[j + 1][d] = cand
                        back[i][j + 1][d] = (i, j, d, "skip")
                if i < n and j < m and thick[i] == thin[j]:
                    cand = (matches + 1, score)
                    if best[i + 1][j + 1][0] is None or cand > best[i + 1][j + 1][0]:
                        best[i + 1][j + 1][0] = cand
                        back[i + 1][j + 1][0] = (i, j, d, "match")
    ends = [d for d in (0, 1) if best[n][m][d] is not None]
    d = max(ends, key=lambda k: best[n][m][k])
    i, j = n, m
    pairs, dropped, unmatched = [], [], []
    while (i, j) != (0, 0):
        pi, pj, pd, step = back[i][j][d]
        if step == "match":
            pairs.append((pi, pj))
        elif step == "drop":
            dropped.append(pi)
        else:
            unmatched.append(pj)
        i, j, d = pi, pj, pd
    return pairs[::-1], dropped[::-1], unmatched[::-1]


def _match(thick: Zone, thin: Zone):
    """(pairs, dropped, unmatched, how the plies were identified)."""
    if thick.ids is not None and thin.ids is not None:
        return align(thick.ids, thin.ids) + ("ply ids",)
    return align(thick.keys, thin.keys) + ("stacking order",)


def _runs(indices):
    """Consecutive runs in a sorted list of integers."""
    runs, start = [], None
    for k, i in enumerate(indices):
        if start is None:
            start = i
        if k + 1 == len(indices) or indices[k + 1] != i + 1:
            runs.append((start, i))
            start = None
    return runs


def _constants(zone: Zone):
    A, B, D = clt.abd(zone.plies)
    h = sum(p.thickness for p in zone.plies)
    return clt.engineering_constants(A, B, D, h), (A, B, D)


def _balanced(angles):
    counts = {}
    for a in angles:
        if abs(a) < 1e-6 or abs(abs(a) - 90) < 1e-6:
            continue
        counts[round(a, 6)] = counts.get(round(a, 6), 0) + 1
    return all(counts.get(-a, 0) == n for a, n in counts.items())


# ---- one boundary ---------------------------------------------------------------------------
def check_transition(za: Zone, zb: Zone, tr: Transition, settings):
    cfg = {**DEFAULTS, **(settings or {})}
    ta, tb = za.total_mm, zb.total_mm
    if ta is not None and tb is not None and abs(ta - tb) > 1e-9:
        thick, thin = (za, zb) if ta > tb else (zb, za)
    else:
        thick, thin = (za, zb) if len(za.angles) >= len(zb.angles) else (zb, za)
    pairs, dropped, unmatched, how = _match(thick, thin)
    out = {"between": [tr.a, tr.b], "thicker": thick.name, "thinner": thin.name,
           "plies": {thick.name: len(thick.angles), thin.name: len(thin.angles)},
           "plies_dropped": len(dropped), "plies_not_continuous": len(unmatched),
           "matched_by": how,
           "dropped": [{"ply": i + 1, "angle_deg": thick.angles[i],
                        "label": thick.label(i)} for i in dropped],
           "not_continuous": [{"ply": j + 1, "angle_deg": thin.angles[j],
                               "label": thin.label(j)} for j in unmatched]}
    if tr.note:
        out["note"] = tr.note
    results = []

    def add(rule, ok, message, **data):
        severity = cfg[rule]
        if severity == "off":
            return
        results.append({"id": rule, "status": "pass" if ok else severity,
                        "message": message, "source": SOURCES[rule], **data})

    same = not dropped and not unmatched
    if same:
        out["note"] = (out.get("note", "") + " the two zones have the same laminate").strip()

    # continuity
    if unmatched:
        names = ", ".join(thin.label(j) for j in unmatched[:6])
        more = f" and {len(unmatched) - 6} more" if len(unmatched) > 6 else ""
        add("continuity", False,
            f"{len(unmatched)} of the {len(thin.angles)} plies of '{thin.name}' do not "
            f"continue into '{thick.name}' ({names}{more}): plies end on both sides of "
            f"this boundary")
    else:
        add("continuity", True,
            "the two laminates are the same" if same else
            f"every ply of '{thin.name}' continues into '{thick.name}'; "
            f"{len(dropped)} {'ply is' if len(dropped) == 1 else 'plies are'} dropped")

    # surface plies
    last = len(thick.angles) - 1
    surface = [i for i in dropped if i in (0, last)]
    if surface:
        add("surface_plies", False,
            f"{' and '.join(thick.label(i) for i in surface)} of '{thick.name}' "
            f"{'is a surface ply and is' if len(surface) == 1 else 'are surface plies and are'} "
            f"dropped: the outer plies should cover the drop-offs")
    else:
        add("surface_plies", True, "the surface plies are continuous")

    # adjacent drops
    groups = [(a, b) for a, b in _runs(dropped) if b > a]
    if groups:
        text = "; ".join(f"plies {a + 1} to {b + 1}" for a, b in groups[:4])
        pairs_only = all(b == a + 1 and abs(thick.angles[a] + thick.angles[b]) < 1e-6
                         and abs(thick.angles[a]) > 1e-6 for a, b in groups)
        add("adjacent_drops", False,
            f"dropped plies are next to each other in '{thick.name}': {text}"
            + (f" and {len(groups) - 4} more groups" if len(groups) > 4 else "")
            + (". Each group is a +θ/-θ pair: dropping the pair together follows Bailie "
               "Guideline 34, but MIL-HDBK-17 A-25 wants a continuous ply between "
               "dropped plies" if pairs_only else ""),
            groups=[[a + 1, b + 1] for a, b in groups])
    else:
        add("adjacent_drops", True, "no two dropped plies are next to each other")

    # angle plies in pairs
    counts = {}
    for i in dropped:
        a = thick.angles[i]
        if abs(a) < 1e-6 or abs(abs(a) - 90) < 1e-6:
            continue
        counts[round(a, 6)] = counts.get(round(a, 6), 0) + 1
    odd = sorted({abs(a) for a, n in counts.items() if counts.get(-a, 0) != n})
    if odd:
        text = "; ".join(f"{counts.get(a, 0)} at +{a:g}° and {counts.get(-a, 0)} at -{a:g}°"
                         for a in odd)
        add("angle_pairs", False,
            f"angle plies are not dropped in pairs ({text}): the laminate is locally "
            f"unbalanced")
    else:
        add("angle_pairs", True,
            "angle plies are dropped in +θ/-θ pairs" if counts else "no angle plies are dropped")

    # symmetry
    sym_thick, sym_thin = is_symmetric(thick.angles), is_symmetric(thin.angles)
    if sym_thick != sym_thin:
        lost, kept = (thin, thick) if sym_thick else (thick, thin)
        add("symmetry", False,
            f"'{kept.name}' is symmetric and '{lost.name}' is not: the drops are not "
            f"symmetric about the mid-plane")
    else:
        add("symmetry", True, "both laminates are symmetric" if sym_thick else
            "neither laminate is symmetric (see the layup rules of each zone)")

    # Poisson's ratio mismatch
    nu_a, nu_b = (_constants(z)[0]["nuxy"] for z in (za, zb))
    diff = abs(nu_a - nu_b)
    add("poisson_mismatch", diff <= cfg["max_poisson_mismatch"] + 1e-12,
        f"Poisson's ratio {nu_a:.3f} in '{za.name}' and {nu_b:.3f} in '{zb.name}': "
        f"a difference of {diff:.3f} against a limit of {cfg['max_poisson_mismatch']:g}",
        difference=round(diff, 4))

    # transition length
    if cfg["taper"] != "off" and not same:
        ratio = cfg["taper_ratio_" + tr.direction]
        t_drop = (None if thick.thickness_mm is None
                  else [thick.thickness_mm[i] for i in dropped])
        if t_drop is None or thin.total_mm is None:
            results.append({"id": "taper", "status": "info", "source": SOURCES["taper"],
                            "message": "the deck's units are not known, so no transition "
                                       "length was worked out (give --units)"})
        else:
            change = abs(thick.total_mm - thin.total_mm)
            thickest = max(t_drop) if t_drop else 0.0
            per_drop = max(1, min(int(cfg["max_plies_per_drop"]),
                                  int(cfg["max_drop_thickness_mm"] / thickest + 1e-9)
                                  if thickest else 1))
            stations = math.ceil(len(dropped) / per_drop) if dropped else 0
            by_taper = ratio * change
            by_spacing = stations * cfg["min_drop_spacing_mm"]
            needed = max(by_taper, by_spacing)
            data = {"thickness_change_mm": round(change, 4), "drop_stations": stations,
                    "plies_per_drop": per_drop, "taper_ratio_required": ratio,
                    "length_needed_mm": round(needed, 2), "direction": tr.direction}
            out["taper"] = data
            basis = (f"{by_taper:.1f} mm for {ratio:g}:1 on a thickness change of "
                     f"{change:.3g} mm across the {tr.direction} load direction, and "
                     f"{by_spacing:.1f} mm for {stations} drop station"
                     f"{'' if stations == 1 else 's'} of at most {per_drop} "
                     f"{'ply' if per_drop == 1 else 'plies'} set "
                     f"{cfg['min_drop_spacing_mm']:g} mm apart")
            if tr.length_mm is None:
                results.append({"id": "taper", "status": "info", "source": SOURCES["taper"],
                                "message": f"needs a transition at least {needed:.1f} mm "
                                           f"long: {basis}. Give the length to have it "
                                           f"checked", **data})
            else:
                data["length_mm"] = tr.length_mm
                data["taper_ratio"] = round(tr.length_mm / change, 2) if change else None
                add("taper", tr.length_mm >= needed - 1e-9,
                    f"the transition is {tr.length_mm:g} mm long"
                    + (f" ({tr.length_mm / change:.1f}:1)" if change else "")
                    + f" and needs at least {needed:.1f} mm: {basis}", **data)
    out["rules"] = results
    bad = [r["status"] for r in results if r["status"] in ("fail", "marginal")]
    out["status"] = "fail" if "fail" in bad else "marginal" if bad else "pass"
    return out


# ---- which ply is where: the map ------------------------------------------------------------------
def ply_map(zones):
    """Rows of a ply table for all zones: [{angle, label, present: {zone: bool}}],
    bottom ply first.  With ply ids the rows are the plies; without, plies are
    matched in stacking order, thickest zone first."""
    use_ids = all(z.ids is not None for z in zones)
    order = sorted(zones, key=lambda z: -len(z.angles))
    master = []                               # [key, angle, label, {zone: True}]
    for z in order:
        keys = z.ids if use_ids else z.keys
        pairs, _, unmatched = align([row[0] for row in master], keys)
        for mi, zi in pairs:
            master[mi][3][z.name] = True
        # plies of this zone that the map does not hold yet go in after the last
        # matched ply below them
        position = {zi: mi for mi, zi in pairs}
        for zi in unmatched:
            below = [position[k] for k in position if k < zi]
            at = (max(below) + 1) if below else 0
            master.insert(at, [keys[zi], z.angles[zi],
                               z.labels[zi] if z.labels else None, {z.name: True}])
            position = {k: (v + 1 if v >= at else v) for k, v in position.items()}
            position[zi] = at
    return [{"ply": n + 1, "angle_deg": row[1], "label": row[2],
             "present": {z.name: bool(row[3].get(z.name)) for z in zones}}
            for n, row in enumerate(master)]


# ---- the whole check --------------------------------------------------------------------------------
def evaluate(name, zones, transitions, settings=None, zone_rules=None, config=None,
             config_path=None, notes=()):
    """Run every transition.  `zones`: list of Zone; `transitions`: list of
    Transition.  Returns the report dict."""
    settings = settings or {}
    by_name = {z.name: z for z in zones}
    report = base_report("zone_check", name, config or {}, config_path)
    zone_rows = []
    for z in zones:
        ec, (A, B, D) = _constants(z)
        found = [r for r in rules_mod.evaluate(z.plies, A, B, D, zone_rules)
                 if r["status"] != "pass"]
        row = {"name": z.name, "ply_count": len(z.angles),
               "thickness_mm": None if z.total_mm is None else round(z.total_mm, 4),
               "stacking_sequence": to_notation(z.angles),
               "symmetric": is_symmetric(z.angles), "balanced": _balanced(z.angles),
               "nuxy": round(float(ec["nuxy"]), 4),
               "layup_rule_findings": [{"id": r["id"], "status": r["status"],
                                        "message": r["message"]} for r in found]}
        if z.source:
            row["source"] = z.source
        zone_rows.append(row)
    results, reasons = [], []
    for tr in transitions:
        za, zb = by_name[tr.a], by_name[tr.b]
        res = check_transition(za, zb, tr, settings)
        results.append(res)
        for r in res["rules"]:
            if r["status"] in ("fail", "marginal"):
                reasons.append((0 if r["status"] == "fail" else 1,
                                f"{tr.a} to {tr.b}: {r['message']}"))
    statuses = [r["status"] for r in results]
    verdict = FAIL if "fail" in statuses else MARGINAL if "marginal" in statuses else PASS
    findings = [{"severity": "info", "check": "zones_input", "message": n} for n in notes]
    if any(r["matched_by"] == "stacking order" and (r["plies_dropped"] or
                                                    r["plies_not_continuous"])
           for r in results):
        findings.append({
            "severity": "info", "check": "ply_identity",
            "message": "the plies carry no names, so they were matched between zones in "
                       "stacking order. Where several plies of the same angle could be "
                       "the one dropped, the choice that best satisfies the rules was "
                       "assumed. A ply table or PCOMPG cards remove the guess"})
    untouched = sorted(set(by_name) - {t.a for t in transitions} - {t.b for t in transitions})
    if untouched and transitions:
        findings.append({"severity": "info", "check": "zones_not_checked",
                         "message": f"no boundary was given for: {', '.join(untouched)}"})
    counts = {s: statuses.count(s) for s in ("pass", "marginal", "fail")}
    if verdict == PASS:
        text = (f"all {len(results)} zone boundaries follow the ply drop-off rules"
                if results else "no zone boundaries to check")
        reason_list = [text]
    else:
        reason_list = [text for _, text in sorted(reasons, key=lambda x: x[0])]
    report.update(
        zones=zone_rows, transitions=results,
        ply_map=(ply_map(zones) if len(zones) <= MAX_ZONES_IN_MAP else None),
        checks={"transitions": {"status": {"PASS": "pass", "MARGINAL": "marginal",
                                           "FAIL": "fail"}[verdict],
                                "count": len(results), **counts}},
        rules={k: settings.get(k, v) for k, v in DEFAULTS.items()},
        envelope={"status": "ok", "findings": findings},
        not_covered=NOT_COVERED, verdict=verdict, reasons=reason_list,
        exit_code=EXIT_CODES[verdict])
    return report


# ---- inputs -----------------------------------------------------------------------------------------
def _settings(raw, where="rules"):
    cfg = check_keys(raw or {}, set(DEFAULTS), where)
    out = {}
    for key, val in cfg.items():
        if key in NUMERIC:
            out[key] = number(val, f"{where}.{key}", minimum=0, exclusive_min=True)
        else:
            if val is False:
                val = "off"
            val = str(val).lower()
            if val not in SEVERITIES:
                raise ConfigError(f"{where}.{key}: must be one of {', '.join(SEVERITIES)}; "
                                  f"got {val!r}")
            out[key] = val
    return out


def zone_from_spec(name, spec, ids=None, labels=None, source=""):
    """A Zone from a design-screen spec (its plies, or the skin of a stiffened one)."""
    if spec.sandwich is not None:
        raise ConfigError(f"zone '{name}': a sandwich laminate cannot be a zone; give its "
                          f"faces")
    angles = [a for a, _, _ in spec.ply_defs]
    keys = [(m.name, round(t * 1e9), round(a, 6)) for a, m, t in spec.ply_defs]
    return Zone(name, angles, keys, list(spec.plies),
                thickness_mm=[t * 1e3 for _, _, t in spec.ply_defs], ids=ids, labels=labels,
                source=source)


def _pairs(names, raw, where):
    """Transitions from a config list; consecutive zones when none are given."""
    if raw is None:
        return [Transition(a, b) for a, b in zip(names, names[1:])]
    if not isinstance(raw, list):
        raise ConfigError(f"{where}: expected a list of zone pairs")
    out = []
    for i, item in enumerate(raw):
        w = f"{where}[{i}]"
        if isinstance(item, (list, tuple)):
            item = {"between": list(item)}
        check_keys(item, _TRANSITION, w)
        pair = item.get("between")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ConfigError(f"{w}: `between` must name two zones")
        a, b = (str(x) for x in pair)
        for z in (a, b):
            if z not in names:
                raise ConfigError(f"{w}: no zone '{z}'. Zones: {', '.join(names)}")
        if a == b:
            raise ConfigError(f"{w}: a zone cannot border itself")
        direction = str(item.get("direction", "primary")).lower()
        if direction not in DIRECTIONS:
            raise ConfigError(f"{w}.direction: must be primary or secondary; got "
                              f"{direction!r}")
        length = (number(item["length_mm"], f"{w}.length_mm", minimum=0, exclusive_min=True)
                  if item.get("length_mm") is not None else None)
        out.append(Transition(a, b, length, direction))
    return out


def load_zones_config(path):
    """A `kind: zones` YAML -> (name, zones, transitions, settings, config dict)."""
    from .laminate import screen
    path = Path(path)
    raw = load_yaml(path)
    check_keys(raw, _TOP, "config")
    if raw.get("kind") != "zones":
        raise ConfigError(f"{path.name}: a zones config starts with `kind: zones`")
    zones_raw = raw.get("zones")
    if not isinstance(zones_raw, dict) or len(zones_raw) < 2:
        raise ConfigError("zones: expected a mapping of at least two zone names to layups")
    zones = []
    for zname, body in zones_raw.items():
        zname = str(zname)
        where = f"zones.{zname}"
        if not isinstance(body, dict):
            body = {"layup": body}
        check_keys(body, _ZONE, where)
        given = [k for k in ("layup", "plies", "config") if body.get(k) is not None]
        if len(given) != 1:
            raise ConfigError(f"{where}: give one of layup, plies or config")
        if "config" in body:
            target = Path(str(body["config"]))
            if not target.is_absolute():
                target = path.parent / target
            spec = screen.load_spec(target)
            source = target.name
        else:
            cfg = {"name": zname, given[0]: body[given[0]]}
            for key in ("material", "ply_thickness_mm"):
                value = body.get(key, raw.get(key))
                if value is not None:
                    cfg[key] = value
            if raw.get("material_file") is not None:
                cfg["material_file"] = raw["material_file"]
            try:
                spec = screen.ScreenSpec(cfg, base_dir=path.parent)
            except ConfigError as err:
                raise ConfigError(f"{where}: {err}") from None
            source = ""
        zones.append(zone_from_spec(zname, spec, source=source))
    names = [z.name for z in zones]
    transitions = _pairs(names, raw.get("transitions"), "transitions")
    settings = _settings(raw.get("rules"))
    config = {"zones": {z.name: to_notation(z.angles) for z in zones},
              "transitions": [{"between": [t.a, t.b], "length_mm": t.length_mm,
                               "direction": t.direction} for t in transitions],
              "rules": settings}
    return str(raw.get("name", path.stem)), zones, transitions, settings, config


def _adjacent(names, pairs, where="--adjacent"):
    out = []
    for item in pairs:
        a, sep, b = str(item).partition(":")
        if not sep or not a or not b:
            raise ConfigError(f"{where}: expected ZONE:ZONE, got '{item}'")
        for z in (a, b):
            if z not in names:
                raise ConfigError(f"{where}: no zone '{z}'. Zones: {', '.join(names)}")
        out.append(Transition(a, b))
    return out


def load_zones_table(path, material=None, adjacent=None, **table_options):
    """A ply table with zone columns -> (name, zones, transitions, notes)."""
    from .laminate import exchange, screen
    path = Path(path)
    table = exchange.read_ply_table(path, **{k: v for k, v in table_options.items()
                                             if k != "ply_thickness_mm"})
    if len(table.zones) < 2:
        raise ConfigError(f"{path.name}: a zone check needs at least two zone columns "
                          f"(cells marked x where the ply is in the zone); found "
                          f"{len(table.zones)}")
    index = {id(p): n for n, p in enumerate(table.plies)}
    zones = []
    for zname in table.zones:
        stack = table.stack(zname)
        if not stack:
            raise ConfigError(f"{path.name}: zone '{zname}' has no plies")
        config, _ = exchange.table_config(
            table, zname, material=material, zone=zname,
            ply_thickness_mm=table_options.get("ply_thickness_mm"))
        try:
            spec = screen.ScreenSpec(config)
        except ConfigError as err:
            raise ConfigError(f"{path.name}, zone '{zname}': {err}") from None
        zones.append(zone_from_spec(
            zname, spec, ids=[index[id(p)] for p in stack],
            labels=[p.name or f"row {index[id(p)] + 1}" for p in stack], source=path.name))
    names = [z.name for z in zones]
    transitions = (_adjacent(names, adjacent) if adjacent else
                   [Transition(a, b) for a, b in zip(names, names[1:])])
    notes = list(table.notes)
    if not adjacent:
        notes.append("zones were taken to touch in the order of their columns; say which "
                     "ones touch with --adjacent A:B")
    return path.stem, zones, transitions, notes


def load_zones_deck(path, units=None, adjacent=None):
    """A Nastran deck: every PCOMP/PCOMPG the shell elements use is a zone, and
    two zones touch where their elements share an edge."""
    from .laminate import exchange
    path = Path(path)
    deck = exchange.read_deck(path, elements=True)
    if not deck.laminates:
        raise ConfigError(f"{path.name}: no PCOMP or PCOMPG cards found")
    notes = list(deck.notes)
    used = [pid for pid in sorted({pid for _, pid, _ in deck.elements})
            if pid in deck.laminates] if deck.elements else sorted(deck.laminates)
    if deck.elements:
        other = sorted({pid for _, pid, _ in deck.elements} - set(deck.laminates))
        if other:
            notes.append("1 shell property is not a composite laminate and was left out"
                         if len(other) == 1 else
                         f"{len(other)} shell properties are not composite laminates and "
                         f"were left out")
    length = exchange.UNITS[units][0] * 1e3 if units else None
    zones, name_of = [], {}
    for pid in used:
        lam = deck.laminates[pid]
        missing = sorted({p.mid for p in lam.plies} - set(deck.materials))
        if missing:
            raise ConfigError(f"{lam.where}: material {', '.join(map(str, missing))} is "
                              f"not defined in the file as MAT8 or MAT1")
        plies, keys = [], []
        for p in lam.plies:
            m = deck.materials[p.mid]
            if not m.g12:
                raise ConfigError(f"{m.where}: G12 is blank")
            angle = normalize_angle(p.theta)
            plies.append(clt.Ply(angle, p.thickness, m.e1, m.e2, m.g12, m.nu12))
            keys.append((p.mid, round(p.thickness, 12), round(angle, 6)))
        zname = f"{lam.card} {pid}"
        name_of[pid] = zname
        has_ids = lam.card == "PCOMPG" and all(p.ply_id is not None for p in lam.plies)
        zones.append(Zone(
            zname, [normalize_angle(p.theta) for p in lam.plies], keys, plies,
            thickness_mm=[p.thickness * length for p in lam.plies] if length else None,
            ids=[p.ply_id for p in lam.plies] if has_ids else None,
            labels=[f"ply id {p.ply_id}" for p in lam.plies] if has_ids else None,
            source=lam.where))
        notes.extend(f"{zname}: {n}" for n in lam.notes)
    if not all(z.ids is not None for z in zones):
        for z in zones:                       # ids only help when every zone has them
            z.ids = None
    names = [z.name for z in zones]
    if adjacent:
        fixed = []
        for item in adjacent:
            a, _, b = str(item).partition(":")
            fixed.append(":".join(name_of.get(int(x), x) if x.strip().isdigit() else x
                                  for x in (a, b)))
        transitions = _adjacent(names, fixed)
    else:
        if not deck.elements:
            raise ConfigError(f"{path.name}: no shell elements, so the file does not say "
                              f"which laminates touch. Name the pairs with --adjacent "
                              f"PID:PID")
        edges = {}
        for _, pid, corners in deck.elements:
            if pid not in name_of:
                continue
            for k in range(len(corners)):
                edge = frozenset((corners[k], corners[(k + 1) % len(corners)]))
                edges.setdefault(edge, set()).add(pid)
        shared = {}
        for pids in edges.values():
            for a in pids:
                for b in pids:
                    if a < b:
                        shared[(a, b)] = shared.get((a, b), 0) + 1
        transitions = [Transition(name_of[a], name_of[b],
                                  note=f"{n} shared element edge{'' if n == 1 else 's'}")
                       for (a, b), n in sorted(shared.items())]
        if not transitions:
            notes.append("no two composite properties share an element edge")
    if units is None:
        notes.append("no --units given: thickness and transition lengths are left out")
    return path.stem, zones, transitions, notes


# ---- command ----------------------------------------------------------------------------------------
BULK_SUFFIXES = (".bdf", ".dat", ".nas", ".blk", ".bulk", ".inc")


def run_zones(path, out="results", material=None, units=None, adjacent=None, html=True,
              quiet=False, name=None, **table_options):
    """Check the zone boundaries described by a zones config, a ply table or a
    Nastran deck; write the report; return it."""
    path = Path(path)
    suffix = path.suffix.lower()
    settings, config, notes, config_path = {}, {}, [], None
    if suffix in (".yaml", ".yml"):
        if adjacent or material or units:
            raise ConfigError("--adjacent, --material and --units apply to ply tables and "
                              "Nastran decks; a zones config says these itself")
        default_name, zones, transitions, settings, config = load_zones_config(path)
        config_path = path
    elif suffix in (".csv", ".tsv", ".txt"):
        default_name, zones, transitions, notes = load_zones_table(
            path, material=material, adjacent=adjacent, **table_options)
        config = {"ply_table": path.name, "material": material}
        config_path = path
    else:
        default_name, zones, transitions, notes = load_zones_deck(path, units=units,
                                                                  adjacent=adjacent)
        config = {"deck": path.name, "units": units}
        config_path = path
    report_name = name or default_name
    if not quiet:
        print(f"zone check: {report_name}  ({len(zones)} zones, {len(transitions)} "
              f"boundar{'y' if len(transitions) == 1 else 'ies'})")
    report = evaluate(report_name, zones, transitions, settings, config=config,
                      config_path=config_path, notes=notes)
    from .cli import _folder_name, _print_verdict, _write_html
    out_dir = Path(out) / _folder_name(report_name)
    written = write_report(report, out_dir)
    if html:
        _write_html(report, out_dir, quiet)
    if not quiet:
        for f in report["envelope"]["findings"]:
            print(f"  note: {f['message']}")
        _print_verdict(report, written)
    return report
