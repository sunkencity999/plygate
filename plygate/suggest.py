"""`plygate suggest`: the lightest change to a layup that makes the screen pass.

The search changes the stacking sequence only: the material, ply thickness,
panel, loads and every setting stay as the config has them.  It is a greedy
search, not an optimizer:

1. reorder at the same ply count (swap two plies; a symmetric layup stays
   symmetric because the search works on its half);
2. if that is not enough, add the ply or balanced ± pair that helps most per
   ply added, reorder again, and repeat;
3. once a layup passes, take plies back out for as long as it still passes.

Every candidate is judged by the full screen, so "passes" means the same thing
as it does for `plygate screen`: the design rules, first-ply failure, design
strain, buckling and, for a sandwich, the face and core checks.  The result is
the lightest layup this search found.  It is not proven to be the lightest
there is, and it is a starting point for the engineer, not a design.
"""
import json
import math
from pathlib import Path

from .common import EXIT_CODES, FAIL, MARGINAL, OUT_OF_ENVELOPE, PASS, ConfigError
from .laminate import screen
from .laminate.layup import is_symmetric, to_notation

_RANK = {PASS: 3, MARGINAL: 2, FAIL: 1, OUT_OF_ENVELOPE: 0}
_MARGIN_CHECKS = ("strength", "design_strain", "buckling", "sandwich")


class Search:
    def __init__(self, spec, max_evaluations=4000):
        self.spec = spec
        self.sandwich = spec.sandwich is not None
        full = spec.design_layup
        # a symmetric solid laminate is searched through its lower half
        self.symmetric = (not self.sandwich) and is_symmetric(full)
        self.mid = full[len(full) // 2] if self.symmetric and len(full) % 2 else None
        self.start = tuple(full[: len(full) // 2] if self.symmetric else full)
        self.cache = {}
        self.evaluations = 0
        self.max_evaluations = max_evaluations
        self.budget_hit = False
        angles = {abs(a) for a in full}
        # what may be added: a single 0 or 90, or a balanced pair of an angle in use
        self.groups = [(0.0,), (90.0,)] + [g for a in sorted(angles | {45.0})
                                           if 0 < a < 90 for g in ((a, -a), (-a, a))]

    # ---- the laminate behind a design list -------------------------------------
    def full(self, design):
        if not self.symmetric:
            return list(design)
        mid = [] if self.mid is None else [self.mid]
        return list(design) + mid + list(reversed(design))

    def plies(self, design):
        n = len(self.full(design))
        return 2 * n if self.sandwich else n

    def evaluate(self, design):
        design = tuple(design)
        if design not in self.cache:
            if self.evaluations >= self.max_evaluations:
                self.budget_hit = True
                return None
            self.evaluations += 1
            report = screen.evaluate(self.spec.with_layup(self.full(design)))
            self.cache[design] = _score(report)
        return self.cache[design]

    # ---- moves --------------------------------------------------------------------
    def reorder(self, design, passes=12):
        """Best-improvement swaps of two plies until none helps."""
        design = tuple(design)
        best = self.evaluate(design)
        for _ in range(passes):
            if best is None or best["verdict"] == PASS:
                break
            candidate, candidate_score = None, best
            for i in range(len(design)):
                for j in range(i + 1, len(design)):
                    if design[i] == design[j]:
                        continue
                    trial = list(design)
                    trial[i], trial[j] = trial[j], trial[i]
                    score = self.evaluate(trial)
                    if score is not None and _better(score, candidate_score):
                        candidate, candidate_score = tuple(trial), score
            if candidate is None:
                break
            design, best = candidate, candidate_score
        return design

    def grow(self, design, allowance):
        """Add the group that helps most per ply added, within `allowance` plies;
        None when nothing fits."""
        base = self.evaluate(design)
        best, best_key = None, None
        per_ply = 2 if (self.symmetric or self.sandwich) else 1
        for group in self.groups:
            if len(group) * per_ply > allowance:
                continue
            for pos in range(len(design) + 1):
                trial = tuple(design[:pos]) + group + tuple(design[pos:])
                score = self.evaluate(trial)
                if score is None:
                    continue
                gain = (min(score["margin"], 1e6) - min(base["margin"], 1e6)) / len(group)
                key = (score["rank"], -score["bad"], -score["soft"], gain)
                if best_key is None or key > best_key:
                    best, best_key = trial, key
        return best

    def prune(self, design):
        """Take out single plies or ± pairs while the layup still passes."""
        design = tuple(design)
        while len(design) > 1:
            options = []
            for i in range(len(design)):
                options.append(design[:i] + design[i + 1:])
                for j in range(i + 1, len(design)):
                    if design[i] == -design[j] and design[i] != 0:
                        options.append(design[:i] + design[i + 1:j] + design[j + 1:])
            passing = []
            for trial in dict.fromkeys(options):
                if not trial:
                    continue
                score = self.evaluate(trial)
                if score is not None and score["verdict"] == PASS:
                    passing.append((len(trial), score["soft"], -score["margin"], trial))
            if not passing:
                break
            design = min(passing)[3]   # fewest plies, then guidelines, then margin
        return design


def _score(report):
    checks = report.get("checks") or {}
    margins = []
    for name in _MARGIN_CHECKS:
        g = (checks.get(name) or {}).get("governing")
        if g and g.get("margin_of_safety") is not None:
            margins.append(g["margin_of_safety"])
    rules = (checks.get("design_rules") or {}).get("rules") or []
    bad = sum(r["status"] in ("fail", "marginal") for r in rules)
    bad += sum((checks.get(name) or {}).get("status") in ("fail", "marginal")
               for name in _MARGIN_CHECKS)
    # guidelines the config reports for information only (outer plies at ±45, a
    # cap on one direction): not part of the verdict, used to choose between
    # layups that are otherwise equal
    soft = sum(r["status"] == "info" for r in rules)
    return {"verdict": report["verdict"], "rank": _RANK[report["verdict"]], "bad": bad,
            "soft": soft, "margin": min(margins) if margins else math.inf,
            "reasons": report["reasons"]}


def _better(a, b):
    """Is score a better than b?  Verdict first, then fewer failing checks and
    rules, then the larger governing margin."""
    return _key(a) > _key(b)


def suggest(spec, max_added=None, max_evaluations=4000):
    """Search for a passing layup.  Returns a dict describing the outcome."""
    search = Search(spec, max_evaluations)
    original = search.evaluate(search.start)
    n0 = search.plies(search.start)
    if max_added is None:
        max_added = max(8, n0 // 2)
    out = {"original": _describe(search, search.start, original),
           "search": {"design_variable": ("the bottom face of the sandwich (the top "
                                          "face mirrors it)" if search.sandwich else
                                          "the lower half of the symmetric layup"
                                          if search.symmetric else "the whole layup"),
                      "max_added_plies": max_added}}
    if original["verdict"] == OUT_OF_ENVELOPE:
        out.update(status="not_searched",
                   note="the screen rejects this input before any layup check, so "
                        "there is nothing a layup change can fix")
        return _finish(out, search)
    if original["verdict"] == PASS:
        out.update(status="already_passes",
                   note="the layup already passes the screen; no change is suggested")
        return _finish(out, search)
    if original["bad"] == 0:
        out.update(status="none",
                   note="every rule and check passes; the verdict comes from findings "
                        "about the limits of the method (listed above), which a "
                        "change of stacking sequence does not address")
        return _finish(out, search)

    starts = [search.start]
    if not search.sandwich and not search.symmetric and len(search.start) % 2 == 0:
        # an unsymmetric layup: also try the two symmetric layups its halves make
        half = len(search.start) // 2
        starts += [tuple(search.start[:half]) + tuple(reversed(search.start[:half])),
                   tuple(reversed(search.start[half:])) + tuple(search.start[half:])]
    design = max(starts, key=lambda d: _key(search.evaluate(d)))
    design = search.reorder(design)
    best = design
    while (search.evaluate(design) is not None
           and search.evaluate(design)["verdict"] != PASS
           and search.plies(design) - n0 < max_added and not search.budget_hit):
        grown = search.grow(design, max_added - (search.plies(design) - n0))
        if grown is None:
            break
        design = search.reorder(grown)
        if _better(search.evaluate(design) or original, search.evaluate(best)):
            best = design
    final = search.evaluate(design) or search.evaluate(best)
    if final["verdict"] == PASS:
        design = search.prune(design)
    else:
        design = best
    final = search.evaluate(design)
    out["suggestion"] = _describe(search, design, final)
    out["suggestion"]["plies_added"] = search.plies(design) - n0
    if final["verdict"] == PASS:
        out["status"] = "found"
        out["note"] = ("the lightest passing layup this greedy search found; it is not "
                       "proven to be the lightest there is")
    elif _better(final, original):
        out["status"] = "improved_only"
        out["note"] = ("no passing layup was found within the limits of the search. The "
                       "best one found is shown; what still stops it is listed with it")
    else:
        out["status"] = "none"
        out["note"] = ("no layup change the search tried improves on the original. The "
                       "reasons it fails are probably not about the stacking sequence")
        out.pop("suggestion")
    return _finish(out, search)


def _key(score):
    return (score["rank"], -score["bad"], -score["soft"], min(score["margin"], 1e6))


def _describe(search, design, score):
    full = search.full(design)
    spec = search.spec.with_layup(full)
    shares = {}
    for a in (full + full[::-1]) if search.sandwich else full:
        shares[f"{a:g}"] = shares.get(f"{a:g}", 0) + 1
    areal = sum(p.thickness * spec.materials[p.material].density for p in spec.plies)
    try:
        ec = screen.laminate_summary(spec, spec.state(spec.condition))["engineering_constants"]
        moduli = {k: ec[f"{k}_gpa"] for k in ("Ex", "Ey", "Gxy")}
    except ValueError:                       # a non-physical material: nothing to report
        moduli = None
    return {"layup": spec.layup_text, "angles": full, "plies": search.plies(design),
            "plies_by_angle": shares,
            "moduli_gpa": moduli,
            "ply_mass_kg_m2": round(areal, 4) if areal > 0 else None,
            "verdict": score["verdict"],
            "governing_margin": None if math.isinf(score["margin"]) else score["margin"],
            "reasons": score["reasons"]}


def _finish(out, search):
    out["search"]["layups_evaluated"] = search.evaluations
    out["search"]["stopped_at_evaluation_limit"] = search.budget_hit
    return out


def run_suggest(config, out, loads_file=None, loads_panel=None, max_added=None,
                max_evaluations=4000, quiet=False):
    """Run the search for one config, write `suggestion.json` and, when there is
    a suggestion, a config for it and its full report.  Returns the result dict
    (with `exit_code`)."""
    import yaml
    from .cli import _folder_name, run_screen
    config = Path(config)
    spec = screen.load_spec(config, loads_file=loads_file, loads_panel=loads_panel)
    if "layup" not in (yaml.safe_load(config.read_text(encoding="utf-8")) or {}):
        raise ConfigError("suggest: the config must give its stacking sequence as "
                          "`layup` (one material, one ply thickness)")
    spec.with_layup(spec.design_layup)          # raises if the layup cannot be swapped
    result = suggest(spec, max_added=max_added, max_evaluations=max_evaluations)
    out_dir = Path(out) / _folder_name(spec.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict = result["original"]["verdict"]
    if "suggestion" in result:
        s = result["suggestion"]
        verdict = s["verdict"]
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        raw["name"] = f"{spec.name}-suggested"
        raw["layup"] = s["layup"]
        # paths in the config are relative to the config's folder
        for key in ("material_file", "loads_file"):
            val = raw.get(key)
            if isinstance(val, str) and not Path(val).is_absolute():
                raw[key] = str((config.parent / val).resolve())
            elif isinstance(val, dict) and val.get("path") and not Path(
                    str(val["path"])).is_absolute():
                val["path"] = str((config.parent / str(val["path"])).resolve())
        if loads_file is not None and "loads_file" not in raw:
            raw["loads_file"] = {"path": str(Path(loads_file).resolve()),
                                 "panel": loads_panel or spec.name}
        elif isinstance(raw.get("loads_file"), (str, dict)) and spec.loads_source \
                and spec.loads_source.get("panel"):
            entry = raw["loads_file"] if isinstance(raw["loads_file"], dict) \
                else {"path": raw["loads_file"]}
            entry.setdefault("panel", spec.loads_source["panel"])
            raw["loads_file"] = entry
        header = (f"# Written by `plygate suggest` from {config.name}: the same screen "
                  f"with another layup.\n# {result['note']}.\n")
        suggested = out_dir / f"{_folder_name(spec.name)}-suggested.yaml"
        suggested.write_text(header + yaml.safe_dump(raw, sort_keys=False,
                                                     allow_unicode=True), encoding="utf-8")
        result["suggested_config"] = str(suggested)
        run_screen(suggested, out_dir, quiet=True)
        result["suggested_report"] = str(out_dir / _folder_name(raw["name"])
                                         / "report.html")
    result["exit_code"] = EXIT_CODES[verdict]
    (out_dir / "suggestion.json").write_text(json.dumps(result, indent=2),
                                             encoding="utf-8")
    result["suggestion_file"] = str(out_dir / "suggestion.json")
    if not quiet:
        _print(result)
    return result


def _print(result):
    o = result["original"]
    print(f"original:  {o['layup']}  ({o['plies']} plies)  {o['verdict']}")
    for r in o["reasons"][:4]:
        print(f"    - {r[:200]}")
    if "suggestion" in result:
        s = result["suggestion"]
        added = s["plies_added"]
        change = ("same ply count" if added == 0 else
                  f"{abs(added)} plies {'more' if added > 0 else 'fewer'}")
        print(f"suggested: {s['layup']}  ({s['plies']} plies, {change})  {s['verdict']}")
        angles = sorted(set(o["plies_by_angle"]) | set(s["plies_by_angle"]), key=float)
        print("    plies by direction: " + ", ".join(
            f"{a}°: {o['plies_by_angle'].get(a, 0)}"
            + (f" -> {s['plies_by_angle'].get(a, 0)}"
               if s["plies_by_angle"].get(a, 0) != o["plies_by_angle"].get(a, 0) else "")
            for a in angles))
        if o["moduli_gpa"] and s["moduli_gpa"]:
            moduli = ", ".join(f"{k} {o['moduli_gpa'][k]:.1f} -> {s['moduli_gpa'][k]:.1f}"
                               for k in ("Ex", "Ey", "Gxy"))
            print(f"    in-plane moduli, GPa: {moduli}  (the search keeps the checks "
                  f"passing, not your stiffness targets)")
        if o.get("ply_mass_kg_m2") and s.get("ply_mass_kg_m2"):
            print(f"    ply mass {o['ply_mass_kg_m2']:.3f} -> {s['ply_mass_kg_m2']:.3f} kg/m2")
        if s["governing_margin"] is not None:
            print(f"    lowest margin of safety {s['governing_margin']:+.2f}")
        if s["verdict"] != PASS:
            for r in s["reasons"][:4]:
                print(f"    - still: {r[:200]}")
        print(f"    config: {result['suggested_config']}")
        print(f"    report: {result['suggested_report']}")
    print(f"{result['note']}.")
    n = result["search"]["layups_evaluated"]
    print(f"({n} layups screened"
          + ("; stopped at the evaluation limit" if
             result["search"]["stopped_at_evaluation_limit"] else "") + ")")
