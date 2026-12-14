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

Optional:

    loads_file: wing_loads.csv    # load cases from a table (see laminate/loads.py)
    condition: ETW                # environmental condition of the material data;
                                  # a load case may set its own
    thermal:
      cure_temperature_c: 177     # stress-free temperature
      service_temperature_c: 21   # residual stress from the difference is included

Everything here is closed-form classical laminate theory.  It is fast and
deterministic, and it is checked against published reference solutions
(`plygate validate`).  It is still a pre-screen: see NOT_COVERED.
"""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..common import (ConfigError, EXIT_CODES, FAIL, MARGINAL, OUT_OF_ENVELOPE,
                      PASS, base_report, check_keys, load_yaml, number)
from . import buckling as buck
from . import clt, failure, loads as loads_mod, rules as rules_mod
from . import sandwich as sw
from . import stiffened as sf
from .layup import describe, normalize_angle, parse_layup, to_notation
from .materials import Material, resolve

_TOP = {"name", "kind", "material", "material_file", "layup", "plies",
        "ply_thickness_mm", "panel", "loads", "loads_file", "condition", "thermal",
        "sandwich", "stiffened", "criteria", "rules", "notes", "known_outcome"}
_STIFFENED = {"pitch_mm", "length_mm", "width_mm", "stiffener_count", "end_fixity",
              "stiffener"}
_STIFFENER = {"type", "layup", "cap_layup", "material", "ply_thickness_mm", "height_mm",
              "flange_width_mm", "crown_width_mm", "web_angle_deg", "foot_width_mm",
              "fcu_mpa"}
MAX_STIFFENERS_MODELLED = 8
_SANDWICH = {"core", "core_file", "core_thickness_mm", "ribbon_direction", "top_face",
             "wrinkling_factor", "dimpling_factor"}
_PANEL = {"a_mm", "b_mm", "edges"}
_LOAD = {"name", "type", "nx", "ny", "nxy", "mx", "my", "mxy", "qx", "qy",
         "condition", "delta_t_c"}
_LOADS_FILE = {"path", "panel", "units"}
_THERMAL = {"cure_temperature_c", "service_temperature_c", "delta_t_c"}
# with more failing load cases than this, the report lists the worst and counts the rest
MAX_REASONS_PER_CHECK = 5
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

_UNSTIFFENED_ONLY = "curved panels, stiffener interaction and postbuckling"
NOT_COVERED = [
    "notches, holes and bolted joints (bearing, bypass, open-hole strength), "
    "except through the design strain cutoffs you supply",
    "impact damage and damage tolerance, except through the design strain cutoffs "
    "you supply",
    "moisture swelling, and any environment the material data has no condition for",
    "ply drops and tapers (`plygate zones` applies the drop-off rules between "
    "zones; nothing computes the stresses there) and free-edge interlaminar stresses",
    _UNSTIFFENED_ONLY,
    "transverse shear and through-thickness stresses",
    "fatigue, creep and manufacturing defects",
    "progressive failure after the first ply fails",
]
STIFFENED_NOT_COVERED = [
    "stiffened panel: postbuckling (a skin that buckles is a failure here), "
    "skin-stiffener separation and pull-off, stiffener run-outs",
    "stiffened panel: rolling and distortion of the stiffener cross-section, and "
    "the restraint the walls give each other",
    "stiffened panel: bending and pressure loads, curvature, and the frames or ribs "
    "that support the panel",
]
SANDWICH_NOT_COVERED = [
    "sandwich: core crushing and face denting under local loads, flatwise tension "
    "and the face-to-core bond, inserts, ramps and edge closeouts",
    "sandwich: core properties at temperature and after moisture uptake (one set of "
    "core data is used for every condition), and the fall of honeycomb shear "
    "strength with core thickness",
    "sandwich: curved panels, where faces in bending load the core through the "
    "thickness",
]


class ScreenSpec:
    """Validated design-screen input."""

    def __init__(self, raw: dict, default_name="unnamed", base_dir=None,
                 loads_file=None, loads_panel=None):
        """`loads_file` and `loads_panel` are command-line overrides of the
        config's own `loads_file` entry."""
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
        self.ply_defs = []            # (angle, base material, thickness) per ply
        self.materials = {}
        self._states = {}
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
        # ---- sandwich: the plies so far are the bottom face, outer ply first -----
        self.sandwich = None
        self.gaps = {}                # ply index -> empty space below it, m
        if raw.get("sandwich") is not None:
            self._add_sandwich(raw["sandwich"], default_mat, t_override, base_dir)
        if len(self.plies) > 400:
            raise ConfigError(f"layup: {len(self.plies)} plies is more than the "
                              f"400-ply limit")

        # ---- stiffened panel: the plies are the skin -----------------------------
        self.stiffened = None
        if raw.get("stiffened") is not None:
            if self.sandwich is not None:
                raise ConfigError("config: give either `sandwich` or `stiffened`, not both")
            if raw.get("panel") is not None:
                raise ConfigError("config: with `stiffened`, leave `panel` out: the "
                                  "panel is described by stiffened.length_mm and "
                                  "stiffened.width_mm")
            self._add_stiffened(raw["stiffened"], default_mat, t_override, material_file)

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
            if self.sandwich is not None and self.edges != "simply_supported":
                raise ConfigError("panel.edges: sandwich panel buckling is solved for "
                                  "simply supported edges only")

        # ---- environment and temperature ----------------------------------------
        self.condition = (str(raw["condition"]) if raw.get("condition") is not None
                          else None)
        if self.condition is not None:
            for mat in self.materials.values():
                mat.at(self.condition, "condition")
        thermal = check_keys(raw.get("thermal") or {}, _THERMAL, "thermal")
        temp = dict(minimum=-273.15, maximum=1000.0)
        self.cure_temperature = (number(thermal["cure_temperature_c"],
                                        "thermal.cure_temperature_c", **temp)
                                 if thermal.get("cure_temperature_c") is not None else None)
        self.service_temperature = (number(thermal["service_temperature_c"],
                                           "thermal.service_temperature_c", **temp)
                                    if thermal.get("service_temperature_c") is not None
                                    else None)
        self.thermal_delta = (number(thermal["delta_t_c"], "thermal.delta_t_c",
                                     minimum=-1500, maximum=1500)
                              if thermal.get("delta_t_c") is not None else None)
        if self.thermal_delta is not None and (self.cure_temperature is not None
                                               or self.service_temperature is not None):
            raise ConfigError("thermal: give either delta_t_c or the cure and service "
                              "temperatures, not both")
        if self.service_temperature is not None and self.cure_temperature is None:
            raise ConfigError("thermal: service_temperature_c needs cure_temperature_c")
        self.thermal_given = bool(thermal)

        # ---- loads ------------------------------------------------------------
        self.loads = []
        self.loads_source = None
        loads = raw.get("loads") or []
        if not isinstance(loads, list):
            raise ConfigError("loads: expected a list of load cases")
        for i, lc in enumerate(loads):
            self._add_load(lc, f"loads[{i}]", i)
        table = raw.get("loads_file")
        if loads_file is not None:          # command line wins over the config
            table = {**(table if isinstance(table, dict) else {}), "path": loads_file}
        if table is not None:
            if not isinstance(table, dict):
                table = {"path": table}
            check_keys(table, _LOADS_FILE, "loads_file")
            if "path" not in table:
                raise ConfigError("loads_file: missing 'path'")
            path = Path(str(table["path"]))
            if not path.is_absolute() and base_dir is not None and loads_file is None:
                path = Path(base_dir) / path
            panel = loads_panel if loads_panel is not None else table.get("panel", self.name)
            rows, self.loads_source = loads_mod.load_cases(
                path, panel=panel, units=table.get("units", "n_mm"))
            start = len(self.loads)
            for i, lc in enumerate(rows):
                self._add_load(lc, f"{path.name}, load case '{lc['name']}'", start + i)
        names = [lc["name"] for lc in self.loads]
        if len(set(names)) != len(names):
            dup = next(n for n in names if names.count(n) > 1)
            raise ConfigError(f"loads: two load cases are named '{dup}'")
        if (any(lc["delta_t"] for lc in self.loads) or self.thermal_given):
            lacking = [m.name for m in self.materials.values() if not m.has_cte]
            if lacking:
                raise ConfigError(f"thermal: a temperature change is given but "
                                  f"alpha1_per_c and alpha2_per_c are missing for "
                                  f"{', '.join(lacking)}")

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

    def _add_stiffened(self, raw, default_mat, t_override, material_file):
        cfg = check_keys(raw, _STIFFENED, "stiffened")
        for key in ("pitch_mm", "length_mm", "stiffener"):
            if cfg.get(key) is None:
                raise ConfigError(f"stiffened: missing '{key}'")
        pos = dict(minimum=0, exclusive_min=True)
        pitch = number(cfg["pitch_mm"], "stiffened.pitch_mm", **pos) * 1e-3
        length = number(cfg["length_mm"], "stiffened.length_mm", **pos) * 1e-3
        if (cfg.get("width_mm") is None) == (cfg.get("stiffener_count") is None):
            raise ConfigError("stiffened: give either width_mm (the panel width between "
                              "its side supports) or stiffener_count")
        if cfg.get("stiffener_count") is not None:
            count = int(number(cfg["stiffener_count"], "stiffened.stiffener_count",
                               minimum=1, maximum=200, integer=True))
        else:
            width = number(cfg["width_mm"], "stiffened.width_mm", **pos) * 1e-3
            count = int(round(width / pitch))
            if count < 1 or abs(count * pitch - width) > 1e-6 * width:
                raise ConfigError(f"stiffened.width_mm: must be a whole number of "
                                  f"pitches (the stiffeners sit half a pitch from each "
                                  f"side and one pitch apart); {width * 1e3:g} mm is "
                                  f"{width / pitch:.3g} pitches")
        fixity = number(cfg.get("end_fixity", 1.0), "stiffened.end_fixity", minimum=1.0,
                        maximum=4.0)
        st = check_keys(cfg["stiffener"], _STIFFENER, "stiffened.stiffener")
        kind = str(st.get("type", "blade")).lower()
        if kind not in sf.TYPES:
            raise ConfigError(f"stiffened.stiffener.type: must be one of "
                              f"{', '.join(sf.TYPES)}; got {kind!r}")
        needed = {"blade": ("height_mm",), "tee": ("height_mm", "flange_width_mm"),
                  "hat": ("height_mm", "crown_width_mm")}[kind]
        allowed = set(needed) | {"type", "layup", "cap_layup", "material",
                                 "ply_thickness_mm", "foot_width_mm", "fcu_mpa"}
        if kind == "hat":
            allowed.add("web_angle_deg")
        for key in st:
            if key not in allowed:
                raise ConfigError(f"stiffened.stiffener.{key}: does not apply to a "
                                  f"{kind} stiffener")
        for key in needed + ("layup",):
            if st.get(key) is None:
                raise ConfigError(f"stiffened.stiffener: a {kind} stiffener needs '{key}'")
        if kind == "blade" and st.get("cap_layup") is not None:
            raise ConfigError("stiffened.stiffener.cap_layup: a blade has no cap")
        mat = (resolve(st["material"], material_file, "stiffened.stiffener.material")
               if st.get("material") is not None else default_mat)
        if mat is None:
            raise ConfigError("stiffened.stiffener: no material (set `material` at the "
                              "top level or on the stiffener)")
        t_ply = (number(st["ply_thickness_mm"], "stiffened.stiffener.ply_thickness_mm",
                        **pos) * 1e-3 if st.get("ply_thickness_mm") is not None
                 else t_override or mat.ply_thickness)
        if not t_ply:
            raise ConfigError(f"material '{mat.name}' has no ply thickness; set "
                              f"stiffened.stiffener.ply_thickness_mm")
        dims = {"height": number(st["height_mm"], "stiffened.stiffener.height_mm",
                                 **pos) * 1e-3}
        for key, name in (("flange_width_mm", "flange_width"),
                          ("crown_width_mm", "crown_width"), ("foot_width_mm", "foot_width")):
            if st.get(key) is not None:
                dims[name] = number(st[key], f"stiffened.stiffener.{key}", **pos) * 1e-3
        if st.get("web_angle_deg") is not None:
            dims["web_angle"] = number(st["web_angle_deg"],
                                       "stiffened.stiffener.web_angle_deg",
                                       minimum=30.0, maximum=90.0)
        base = sf.base_width(kind, dims)
        if base + dims.get("foot_width", 0.0) >= pitch:
            raise ConfigError("stiffened: the stiffener is wider than the pitch")
        web = parse_layup(st["layup"])
        cap = parse_layup(st["cap_layup"]) if st.get("cap_layup") is not None else web
        self.materials.setdefault(mat.name, mat)
        self.stiffened = {
            "pitch": pitch, "length": length, "count": count, "width": count * pitch,
            "end_fixity": fixity, "type": kind, "dims": dims, "material": mat,
            "ply_thickness": t_ply, "web_angles": web, "cap_angles": cap,
            "web_text": st["layup"] if isinstance(st["layup"], str) else to_notation(web),
            "cap_text": (st["cap_layup"] if isinstance(st.get("cap_layup"), str) else None),
            "base": base,
            "fcu": (number(st["fcu_mpa"], "stiffened.stiffener.fcu_mpa", **pos) * 1e6
                    if st.get("fcu_mpa") is not None else None)}

    def skin_resultant(self, lc, state):
        """The running load the skin itself carries in a load case: all of it, or
        for a stiffened panel the skin's share of the axial load."""
        if self.stiffened is None:
            return lc["N"]
        n = np.array(lc["N"], dtype=float)
        n[0] = state.section.skin_load(n[0])
        return n

    def _add_sandwich(self, raw, default_mat, t_override, base_dir):
        cfg = check_keys(raw, _SANDWICH, "sandwich")
        for key in ("core", "core_thickness_mm"):
            if cfg.get(key) is None:
                raise ConfigError(f"sandwich: missing '{key}'")
        core_file = cfg.get("core_file")
        if core_file is not None:
            core_file = Path(core_file)
            if not core_file.is_absolute() and base_dir is not None:
                core_file = Path(base_dir) / core_file
        core = sw.resolve_core(cfg["core"], core_file)
        t_core = number(cfg["core_thickness_mm"], "sandwich.core_thickness_mm",
                        minimum=0, exclusive_min=True, maximum=500) * 1e-3
        ribbon = str(cfg.get("ribbon_direction", "x")).lower()
        if ribbon not in ("x", "y"):
            raise ConfigError(f"sandwich.ribbon_direction: must be 'x' or 'y'; got "
                              f"{ribbon!r}")
        bottom = list(self.ply_defs)
        if cfg.get("top_face") is not None:
            if default_mat is None:
                raise ConfigError("sandwich.top_face: needs a top-level `material`")
            # written like `layup`: outer ply first.  The stack runs bottom to top,
            # so the top face goes in from the core outward.
            for angle in reversed(parse_layup(cfg["top_face"])):
                self._add_ply(angle, default_mat, t_override)
        else:
            for angle, mat, t in reversed(bottom):
                self._add_ply(angle, mat, t)
        n_bottom = len(bottom)
        self.gaps[n_bottom] = t_core
        self.plies[n_bottom] = replace(self.plies[n_bottom], gap_below=t_core)
        factor = {}
        for key, default in (("wrinkling_factor", sw.WRINKLING_FACTOR[core.kind]),
                             ("dimpling_factor", sw.DIMPLING_FACTOR)):
            factor[key] = (number(cfg[key], f"sandwich.{key}", minimum=0,
                                  exclusive_min=True, maximum=5.0)
                           if cfg.get(key) is not None else default)
        self.sandwich = {"core": core, "core_thickness": t_core, "ribbon": ribbon,
                         "n_bottom": n_bottom,
                         "top_face": cfg.get("top_face") if isinstance(
                             cfg.get("top_face"), str) else None,
                         "mirrored": cfg.get("top_face") is None, **factor}

    def with_layup(self, angles):
        """A copy of this screen with another stacking sequence: the same
        material and ply thickness, the same panel, loads and settings.  For a
        sandwich, `angles` is the bottom face and the top face is its mirror."""
        if (len({m.name for _, m, _ in self.ply_defs}) != 1
                or len({t for _, _, t in self.ply_defs}) != 1):
            raise ConfigError("a layup can be swapped only when every ply has the same "
                              "material and thickness")
        if self.sandwich is not None and not self.sandwich["mirrored"]:
            raise ConfigError("a layup can be swapped only when the top face of the "
                              "sandwich mirrors the bottom face")
        import copy
        _, mat, t = self.ply_defs[0]
        new = copy.copy(self)
        new.plies, new.ply_defs, new._states, new.gaps = [], [], {}, {}
        angles = [normalize_angle(a) for a in angles]
        for a in angles:
            new._add_ply(a, mat, t)
        if self.sandwich is not None:
            for a in reversed(angles):
                new._add_ply(a, mat, t)
            new.sandwich = {**self.sandwich, "n_bottom": len(angles)}
            new.gaps[len(angles)] = self.sandwich["core_thickness"]
            new.plies[len(angles)] = replace(new.plies[len(angles)],
                                             gap_below=self.sandwich["core_thickness"])
            new.layup_text = "[" + describe(angles) + "]"
        else:
            new.layup_text = to_notation(angles)
        return new

    @property
    def design_layup(self):
        """The plies a layup change acts on: the whole stack, or for a sandwich
        the bottom face."""
        angles = [p.angle_deg for p in self.plies]
        return angles[: self.sandwich["n_bottom"]] if self.sandwich is not None else angles

    @property
    def total_thickness(self):
        return sum(p.thickness + p.gap_below for p in self.plies)

    def _add_ply(self, angle, mat: Material, thickness):
        t = thickness if thickness is not None else mat.ply_thickness
        if not t or t <= 0:
            raise ConfigError(f"material '{mat.name}' has no ply thickness; set "
                              f"`ply_thickness_mm`")
        self.materials[mat.name] = mat
        self.ply_defs.append((angle, mat, t))
        self.plies.append(_ply(angle, mat, t))

    def _add_load(self, lc, where, index):
        check_keys(lc, _LOAD, where)
        ltype = str(lc.get("type", "limit")).lower()
        if ltype not in ("limit", "ultimate"):
            raise ConfigError(f"{where}.type: must be 'limit' or 'ultimate', got {ltype!r}")
        vals = {k: number(lc.get(k, 0.0), f"{where}.{k}") for k in
                ("nx", "ny", "nxy", "mx", "my", "mxy", "qx", "qy")}
        condition = (str(lc["condition"]) if lc.get("condition") not in (None, "")
                     else self.condition)
        for mat in self.materials.values():
            mat.at(condition, f"{where}.condition")
        # temperature change from the stress-free state, most specific source first
        delta_t = 0.0
        if lc.get("delta_t_c") is not None:
            delta_t = number(lc["delta_t_c"], f"{where}.delta_t_c", minimum=-1500,
                             maximum=1500)
        elif self.cure_temperature is not None:
            temps = {m.at(condition).temperature_c for m in self.materials.values()}
            temps.discard(None)
            if len(temps) > 1:
                raise ConfigError(f"{where}: the materials give different temperatures "
                                  f"for condition '{condition}'; set delta_t_c on the "
                                  f"load case")
            if temps:
                delta_t = round(temps.pop() - self.cure_temperature, 6)
            elif self.service_temperature is not None:
                delta_t = self.service_temperature - self.cure_temperature
            else:
                raise ConfigError(
                    f"{where}: thermal.cure_temperature_c is set but there is no "
                    f"service temperature: give thermal.service_temperature_c, a "
                    f"temperature_c on the material condition, or delta_t_c on the "
                    f"load case")
        elif self.thermal_delta is not None:
            delta_t = self.thermal_delta
        self.loads.append({
            "name": str(lc.get("name", f"LC{index + 1}")), "type": ltype,
            # N/mm -> N/m ; N·mm/mm is numerically N·m/m
            "N": np.array([vals["nx"], vals["ny"], vals["nxy"]]) * 1e3,
            "M": np.array([vals["mx"], vals["my"], vals["mxy"]]),
            "Q": np.array([vals["qx"], vals["qy"]]) * 1e3,
            "condition": condition, "delta_t": float(delta_t),
            "input": vals,
        })

    def state(self, condition):
        """The laminate with the material data of one environmental condition."""
        key = condition if condition is not None else ""
        if key not in self._states:
            self._states[key] = ConditionState(self, condition)
        return self._states[key]

    @property
    def conditions_used(self):
        seen = []
        for c in [self.condition] + [lc["condition"] for lc in self.loads]:
            if c not in seen:
                seen.append(c)
        return seen

    def default_delta_t(self):
        """Temperature change used for the laminate-level thermal summary."""
        if self.thermal_delta is not None:
            return self.thermal_delta
        if self.cure_temperature is not None and self.service_temperature is not None:
            return self.service_temperature - self.cure_temperature
        deltas = [lc["delta_t"] for lc in self.loads if lc["delta_t"]]
        return min(deltas, key=lambda d: -abs(d)) if deltas else 0.0

    def to_dict(self):
        return {
            "name": self.name,
            "layup": self.layup_text,
            "stacking_sequence_deg": [p.angle_deg for p in self.plies],
            "ply_thickness_mm": [round(p.thickness * 1e3, 6) for p in self.plies],
            "ply_material": [p.material for p in self.plies],
            "materials": {n: m.to_report() for n, m in self.materials.items()},
            "materials_by_condition": {
                c: {n: m.at(c).to_report() for n, m in self.materials.items()}
                for c in self.conditions_used if c is not None} or None,
            "panel_mm": None if self.panel is None else
                        {"a": self.panel[0] * 1e3, "b": self.panel[1] * 1e3,
                         "edges": self.edges},
            "loads": [{"name": lc["name"], "type": lc["type"], **lc["input"],
                       **({"condition": lc["condition"]} if lc["condition"] else {}),
                       **({"delta_t_c": lc["delta_t"]} if lc["delta_t"] else {})}
                      for lc in self.loads],
            "loads_file": self.loads_source,
            "condition": self.condition,
            "sandwich": None if self.sandwich is None else {
                "core": self.sandwich["core"].to_report(),
                "core_thickness_mm": round(self.sandwich["core_thickness"] * 1e3, 6),
                "ribbon_direction": self.sandwich["ribbon"],
                "bottom_face_plies": self.sandwich["n_bottom"],
                "top_face_plies": len(self.plies) - self.sandwich["n_bottom"],
                "top_face": "mirror of the bottom face" if self.sandwich["mirrored"]
                            else self.sandwich["top_face"],
                "wrinkling_factor": self.sandwich["wrinkling_factor"],
                "dimpling_factor": self.sandwich["dimpling_factor"]},
            "stiffened": None if self.stiffened is None else {
                "pitch_mm": round(self.stiffened["pitch"] * 1e3, 6),
                "length_mm": round(self.stiffened["length"] * 1e3, 6),
                "width_mm": round(self.stiffened["width"] * 1e3, 6),
                "stiffener_count": self.stiffened["count"],
                "end_fixity": self.stiffened["end_fixity"],
                "stiffener": {
                    "type": self.stiffened["type"],
                    "material": self.stiffened["material"].name,
                    "ply_thickness_mm": round(self.stiffened["ply_thickness"] * 1e3, 6),
                    "layup": self.stiffened["web_text"],
                    "cap_layup": self.stiffened["cap_text"],
                    **{f"{k}_mm" if k != "web_angle" else "web_angle_deg":
                       (round(v * 1e3, 6) if k != "web_angle" else v)
                       for k, v in self.stiffened["dims"].items()},
                    "fcu_mpa": None if self.stiffened["fcu"] is None
                               else self.stiffened["fcu"] / 1e6}},
            "thermal": ({"cure_temperature_c": self.cure_temperature,
                         "service_temperature_c": self.service_temperature,
                         "delta_t_c": self.thermal_delta}
                        if self.thermal_given else None),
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


def load_spec(path, loads_file=None, loads_panel=None) -> ScreenSpec:
    path = Path(path)
    return ScreenSpec(load_yaml(path), default_name=path.stem, base_dir=path.parent,
                      loads_file=loads_file, loads_panel=loads_panel)


def _ply(angle, mat: Material, thickness):
    return clt.Ply(angle_deg=angle, thickness=thickness, e1=mat.e1, e2=mat.e2,
                   g12=mat.g12, nu12=mat.nu12, material=mat.name,
                   alpha1=mat.alpha1 or 0.0, alpha2=mat.alpha2 or 0.0)


class ConditionState:
    """Plies, stiffness and strengths for one environmental condition."""

    def __init__(self, spec: ScreenSpec, condition):
        self.condition = condition
        self.mats = [mat.at(condition) for _, mat, _ in spec.ply_defs]
        self.plies = [_ply(angle, m, t) for (angle, _, t), m in zip(spec.ply_defs, self.mats)]
        for index, gap in spec.gaps.items():
            self.plies[index] = replace(self.plies[index], gap_below=gap)
        self.A, self.B, self.D = clt.abd(self.plies)
        self.geometry = None
        if spec.sandwich is not None:
            n = spec.sandwich["n_bottom"]
            self.geometry = sw.Geometry(
                core=spec.sandwich["core"], core_thickness=spec.sandwich["core_thickness"],
                ribbon=spec.sandwich["ribbon"],
                faces=(sw.make_face("bottom", self.plies[:n], 0),
                       sw.make_face("top", self.plies[n:], n)),
                wrinkling_factor=spec.sandwich["wrinkling_factor"],
                dimpling_factor=spec.sandwich["dimpling_factor"])
        self.strengths = [_strengths(m, spec.knockdown) if m.has_strengths else None
                          for m in self.mats]
        self.label = condition or next((m.condition for m in self.mats if m.condition), "")
        # laminate strain cutoffs: the config's, else the lowest any ply material gives
        if spec.design_strain is not None:
            self.design_strain = dict(spec.design_strain)
            self.design_strain_source = "config"
        else:
            merged = {}
            for m in self.mats:
                for mode, value in m.design_strain:
                    merged[mode] = min(merged.get(mode, math.inf), value)
            self.design_strain = merged or None
            self.design_strain_source = "material data" if merged else None
        self._thermal = None
        self._panels = {}
        self.section = None
        if spec.stiffened is not None:
            cfg = spec.stiffened
            mat = cfg["material"].at(condition)
            strengths = _strengths(mat, spec.knockdown) if mat.has_strengths else None

            def laminate(angles):
                return [_ply(a, mat, cfg["ply_thickness"]) for a in angles]
            web, cap = laminate(cfg["web_angles"]), laminate(cfg["cap_angles"])
            walls = sf.walls_for(cfg["type"], cfg["dims"], web, [strengths] * len(web),
                                 cap, [strengths] * len(cap),
                                 skin_offset=0.5 * sum(p.thickness for p in self.plies))
            sym = bool(np.abs(self.B).max() <= 1e-9 * np.abs(self.A).max()
                       * sum(p.thickness for p in self.plies))
            skin_D = self.D if sym else self.D - self.B @ np.linalg.solve(self.A, self.B)
            self.section = sf.Section(cfg["type"], walls, cfg["pitch"], cfg["length"],
                                      self.A, skin_D,
                                      sum(p.thickness for p in self.plies),
                                      base=cfg["base"], end_fixity=cfg["end_fixity"],
                                      fcu_override=cfg["fcu"])

    def thermal_unit(self):
        """Residual state per kelvin of temperature change: (ε0, κ, ply states)."""
        if self._thermal is None:
            n_t, m_t = clt.thermal_resultants(self.plies, 1.0)
            eps0, kappa = clt.midplane_response(self.A, self.B, self.D, n_t, m_t)
            self._thermal = (eps0, kappa, clt.ply_states(self.plies, eps0, kappa, 1.0))
        return self._thermal

    def stiffened_panel(self, spec):
        """The discrete-stiffener buckling model of this panel (built once)."""
        if "stiffened" not in self._panels:
            cfg, sec = spec.stiffened, self.section
            count = min(cfg["count"], MAX_STIFFENERS_MODELLED)
            positions = [(i + 0.5) * cfg["pitch"] for i in range(count)]
            self._panels["stiffened"] = buck.StiffenedPanel(
                sec.skin_D, cfg["length"], count * cfg["pitch"], positions,
                sec.stiffener_ei, sec.torsion_stiffness())
        return self._panels["stiffened"]

    def thin_panel(self, D_eff, a, b):
        """The same panel by thin-plate theory, to show what core shear costs."""
        key = (a, b, "thin")
        if key not in self._panels:
            self._panels[key] = buck.Panel(D_eff, a, b)
        return self._panels[key]

    def panel(self, D_eff, a, b, edges):
        key = (a, b, edges)
        if key not in self._panels:
            if self.geometry is not None:
                self._panels[key] = buck.ShearPanel(D_eff, self.geometry.shear_stiffness,
                                                    a, b)
            else:
                self._panels[key] = buck.Panel(D_eff, a, b, edges=edges)
        return self._panels[key]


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


def laminate_summary(spec: ScreenSpec, state: "ConditionState"):
    A, B, D = state.A, state.B, state.D
    h = sum(p.thickness for p in spec.plies)
    ec = clt.engineering_constants(A, B, D, h)
    areal = sum(p.thickness * spec.materials[p.material].density for p in spec.plies)
    if spec.sandwich is not None:
        # membrane constants per unit of face thickness, bending ones per unit of
        # the whole depth
        flex = clt.engineering_constants(A, B, D, spec.total_thickness)
        ec = {**ec, "Ex_flex": flex["Ex_flex"], "Ey_flex": flex["Ey_flex"]}
        core = spec.sandwich["core"]
        areal = (areal + core.density * spec.sandwich["core_thickness"]
                 if areal > 0 and core.density else 0.0)
    out = {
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
    if state.label:
        out["condition"] = state.label
    if spec.stiffened is not None:
        sec, cfg = state.section, spec.stiffened
        rho = cfg["material"].density
        extra = rho * sec.area_stiffener / cfg["pitch"] if rho and areal > 0 else None
        out["stiffened"] = {
            "stiffener": cfg["type"], "pitch_mm": round(cfg["pitch"] * 1e3, 6),
            "length_mm": round(cfg["length"] * 1e3, 6),
            "width_mm": round(cfg["width"] * 1e3, 6), "stiffener_count": cfg["count"],
            "walls": [{"name": w.name, "count": w.count,
                       "width_mm": round(w.width * 1e3, 4),
                       "thickness_mm": round(w.thickness * 1e3, 4),
                       "b_over_t": round(w.width / w.thickness, 2),
                       "edges": {"free": "one edge free", "supported": "both edges supported",
                                 "attached": "bonded to the skin"}[w.edges]}
                      for w in sec.walls],
            "skin_share_of_axial_load": round(sec.skin_share, 4),
            "axial_stiffness_per_pitch_MN": round(sec.EA / 1e6, 4),
            "bending_stiffness_per_pitch_N_m2": round(sec.EI, 3),
            "neutral_axis_above_skin_midsurface_mm": round(sec.zbar * 1e3, 4),
            "stiffener_torsion_stiffness_N_m2": round(sec.torsion_stiffness(), 4),
            "smeared_D11_N_mm": round(sec.EI / cfg["pitch"] * 1e3, 1),
            "areal_mass_with_stiffeners_kg_m2": (round(areal + extra, 4)
                                                 if extra is not None else None),
            "note": "the ply count, thickness and moduli above describe the skin"}
    if spec.sandwich is not None:
        g = state.geometry
        out["thickness_mm"] = round(spec.total_thickness * 1e3, 6)
        n = spec.sandwich["n_bottom"]
        angles = [f"{p.angle_deg:g}" for p in spec.plies]
        out["stacking_sequence"] = (f"{'/'.join(angles[:n])} / core "
                                    f"{g.core_thickness * 1e3:g} mm / {'/'.join(angles[n:])}")
        out["sandwich"] = {
            "core": g.core.name, "core_type": g.core.kind,
            "core_thickness_mm": round(g.core_thickness * 1e3, 6),
            "face_thickness_mm": {f.name: round(f.thickness * 1e3, 6) for f in g.faces},
            "face_plies": {f.name: f.count for f in g.faces},
            "distance_between_face_midsurfaces_mm": round(g.h * 1e3, 6),
            "core_shear_stiffness_N_per_mm": {
                "x": round(g.shear_stiffness[0] / 1e3, 3),
                "y": round(g.shear_stiffness[1] / 1e3, 3)},
            "note": "membrane constants are per unit of face thickness; flexural "
                    "constants and thickness are for the whole depth"}
    return out


def _mode_class(stress_12, strengths):
    """'fiber' or 'matrix': which strength the stress state uses most."""
    s1, s2, t12 = (float(v) for v in stress_12)
    fiber = s1 / strengths.xt if s1 >= 0 else -s1 / strengths.xc
    matrix = max(s2 / strengths.yt if s2 >= 0 else -s2 / strengths.yc,
                 abs(t12) / strengths.s)
    return "fiber" if fiber >= matrix else "matrix"


def _limit_reasons(entries, check):
    """Reasons for one check, worst margin first, cut off after a few."""
    entries = sorted(entries, key=lambda e: e[0])
    texts = [text for _, text in entries]
    if len(texts) > MAX_REASONS_PER_CHECK + 1:
        rest = len(texts) - MAX_REASONS_PER_CHECK
        texts = texts[:MAX_REASONS_PER_CHECK] + [
            f"{check}: {rest} more load cases also fail or are marginal on this check "
            f"(the lowest margins are listed above; all are in the report)"]
    return texts


def _governing(cases):
    with_margin = [c for c in cases if c.get("margin_of_safety") is not None]
    if not with_margin:
        return None
    worst = min(with_margin, key=lambda c: c["margin_of_safety"])
    return {"name": worst["name"], "margin_of_safety": worst["margin_of_safety"],
            "status": worst["status"]}


def thermal_summary(spec: ScreenSpec):
    """What temperature alone does to the laminate: its expansion coefficients,
    and for every (condition, temperature change) in use the residual stress as a
    fraction of first-ply strength and the curvature of an unsymmetric stack."""
    base = spec.state(spec.condition)
    eps0, _, _ = base.thermal_unit()
    out = {
        "laminate_cte_per_c": {"x": float(eps0[0]), "y": float(eps0[1]),
                               "xy": float(eps0[2])},
        "note": "laminate coefficients of thermal expansion are the midplane strains "
                "of the free laminate per degree",
    }
    pairs = []
    for lc in spec.loads:
        if lc["delta_t"] and (lc["condition"], lc["delta_t"]) not in pairs:
            pairs.append((lc["condition"], lc["delta_t"]))
    if not pairs and spec.default_delta_t():
        pairs.append((spec.condition, spec.default_delta_t()))
    cases = []
    for condition, delta_t in pairs:
        state = spec.state(condition)
        _, kappa, unit_states = state.thermal_unit()
        usage, where = 0.0, None
        for st in unit_states:
            strengths = state.strengths[st["ply"] - 1]
            if strengths is None:
                continue
            ply = state.plies[st["ply"] - 1]
            index, mode = failure._index(spec.criterion,
                                         tuple(st["stress_12"] * delta_t), strengths, ply)
            if index > usage:
                usage, where = index, (st, mode)
        curvature = kappa * delta_t
        case = {"condition": condition or state.label or None, "delta_t_c": delta_t,
                "residual_curvature_per_m": [round(float(v), 6) + 0.0 for v in curvature],
                "residual_strength_usage": round(usage, 4) if where is not None else None}
        if where is not None:
            st, mode = where
            case["residual_critical"] = {
                "ply": st["ply"], "angle_deg": st["angle_deg"], "mode": mode,
                "stress_12_mpa": [round(float(v) * delta_t / 1e6, 3) + 0.0
                                  for v in st["stress_12"]]}
        if spec.panel is not None and np.abs(curvature).max() * max(spec.panel) > 1e-6:
            a, b = spec.panel
            bow = (abs(curvature[0]) * a * a + abs(curvature[1]) * b * b) / 8.0 \
                + abs(curvature[2]) * a * b / 8.0
            case["warp_estimate_mm"] = round(float(bow) * 1e3, 3)
        cases.append(case)
    if cases:
        out["residual"] = cases
    return out


def strength_check(spec: ScreenSpec):
    """First-ply failure for every load case.

    Two numbers are reported per case: the strength ratio by the selected
    criterion (first failure of any kind), and the fiber strength ratio (first
    fiber-direction failure by maximum stress, from the same linear analysis
    with no stiffness loss after matrix cracking).

    With a temperature change the residual stress is held fixed and the ratio
    is the factor on the applied load alone."""
    cases, statuses, entries = [], [], []
    for lc in spec.loads:
        state = spec.state(lc["condition"])
        fos = spec.fos if lc["type"] == "limit" else 1.0
        eps0, kappa = clt.midplane_response(state.A, state.B, state.D,
                                            spec.skin_resultant(lc, state), lc["M"])
        states = clt.ply_states(state.plies, eps0, kappa)
        delta_t = lc["delta_t"]
        residual = state.thermal_unit()[2] if delta_t else None
        best = {c: (math.inf, None, None, None, None) for c in failure.CRITERIA}
        fiber_ratio = math.inf
        for k, st in enumerate(states):
            ply = state.plies[st["ply"] - 1]
            strengths = state.strengths[st["ply"] - 1]
            res = (tuple(float(v) * delta_t for v in residual[k]["stress_12"])
                   if residual is not None else None)
            for c in failure.CRITERIA:
                if res is None:
                    ratio, mode = failure.strength_ratio(c, st, strengths, ply)
                else:
                    ratio, mode = failure.preloaded_ratio(c, res, st["stress_12"],
                                                          strengths, ply)
                if ratio < best[c][0]:
                    best[c] = (ratio, mode, st, strengths, res)
            s1 = float(st["stress_12"][0])
            r1 = res[0] if res is not None else 0.0
            if s1 > 0:
                fiber_ratio = min(fiber_ratio, max(0.0, (strengths.xt - r1) / s1))
            elif s1 < 0:
                fiber_ratio = min(fiber_ratio, max(0.0, (strengths.xc + r1) / -s1))
        ratio, mode, st, strengths, res = best[spec.criterion]
        entry = {"name": lc["name"], "type": lc["type"]}
        if lc["condition"]:
            entry["condition"] = lc["condition"]
        if delta_t:
            entry["delta_t_c"] = delta_t
        if math.isinf(ratio):
            entry.update(status="pass", strength_ratio=None, margin_of_safety=None,
                         note="no stress in any ply for this load case")
            cases.append(entry)
            statuses.append("pass")
            continue
        ms = ratio / fos - 1.0
        fiber_ms = fiber_ratio / fos - 1.0
        at_failure = np.asarray(st["stress_12"], dtype=float) * ratio
        if res is not None:
            at_failure = at_failure + np.asarray(res)
        mode_class = _mode_class(at_failure if ratio > 0 else
                                 (res if res is not None else st["stress_12"]), strengths)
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
        if res is not None:
            crit_ply["residual_stress_12_mpa"] = [round(v / 1e6, 3) for v in res]
        entry.update({
            "status": status,
            "factor_of_safety": fos,
            "strength_ratio": _finite(ratio), "margin_of_safety": _finite(ms),
            "fiber_strength_ratio": _finite(fiber_ratio),
            "fiber_margin_of_safety": _finite(fiber_ms),
            "critical": crit_ply,
            "strength_ratio_by_criterion": {c: _finite(best[c][0]) for c in failure.CRITERIA},
            "midplane_strain_microstrain": [round(float(v) * 1e6, 2) for v in eps0],
            "curvature_per_m": [round(float(v), 6) for v in kappa],
        })
        cases.append(entry)
        if status != "pass":
            where = (f"critical ply {st['ply']} ({st['angle_deg']:g}°, {st['location']}), "
                     f"{mode}")
            numbers = (f"margin of safety {ms:+.2f} (strength ratio {ratio:.2f} against "
                       f"a factor of {fos:g})")
            crit = spec.criterion.replace("_", "-")
            tag = f" [{lc['condition']}]" if lc["condition"] else ""
            if res is not None and ratio == 0:
                text = (f"strength: load case '{lc['name']}'{tag}: the residual stress "
                        f"from the {delta_t:+g} °C temperature change alone reaches "
                        f"first-ply failure by {crit} ({where}), before any load is "
                        f"applied")
            elif downgraded:
                text = (
                    f"strength: load case '{lc['name']}'{tag} reaches first-ply failure by "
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
                text = (f"strength: load case '{lc['name']}'{tag} {verb} first-ply "
                        f"failure by {crit}: {numbers}; {where}{extra}")
            entries.append((ms, text))
    return {"status": _worst_status(statuses), "criterion": spec.criterion,
            "strength_knockdown": spec.knockdown, "matrix_failure": spec.matrix_failure,
            "load_case_count": len(cases), "governing": _governing(cases),
            "load_cases": cases}, _limit_reasons(entries, "strength")


def design_strain_check(spec: ScreenSpec):
    """Laminate strain cutoffs (notched and damage-tolerance design values).

    Returns None when no load case has a cutoff to check against."""
    h = spec.total_thickness
    cases, statuses, entries, sources = [], [], [], set()
    for lc in spec.loads:
        state = spec.state(lc["condition"])
        if not state.design_strain:
            continue
        sources.add(state.design_strain_source)
        fos = spec.fos if lc["type"] == "limit" else 1.0
        eps0, kappa = clt.midplane_response(state.A, state.B, state.D,
                                            spec.skin_resultant(lc, state), lc["M"])
        worst = {"tension": 0.0, "compression": 0.0, "shear": 0.0}
        for z in (-h / 2, 0.0, h / 2):
            e_max, e_min, g_max = clt.principal_strains(eps0 + z * kappa)
            worst["tension"] = max(worst["tension"], e_max)
            worst["compression"] = max(worst["compression"], -e_min)
            worst["shear"] = max(worst["shear"], g_max)
        margins = {}
        for mode, allow in state.design_strain.items():
            applied = worst[mode] * fos
            margins[mode] = math.inf if applied <= 0 else allow / applied - 1.0
        mode = min(margins, key=margins.get)
        ms = margins[mode]
        status = "pass" if math.isinf(ms) else _margin_status(ms, spec.marginal_margin)
        statuses.append(status)
        entry = {"name": lc["name"], "status": status, "governing": mode,
                 "margin_of_safety": _finite(ms),
                 "applied_microstrain": {k: round(v * fos * 1e6, 1)
                                         for k, v in worst.items()},
                 "allowable_microstrain": {k: round(v * 1e6, 1)
                                           for k, v in state.design_strain.items()}}
        if lc["condition"]:
            entry["condition"] = lc["condition"]
        cases.append(entry)
        if status != "pass":
            tag = f" [{lc['condition']}]" if lc["condition"] else ""
            entries.append((ms, (
                f"design strain: load case '{lc['name']}'{tag} "
                f"{'exceeds' if status == 'fail' else 'is close to'} the {mode} strain "
                f"cutoff: {worst[mode] * fos * 1e6:.0f} against "
                f"{state.design_strain[mode] * 1e6:.0f} microstrain "
                f"(margin {ms:+.2f})")))
    if not cases:
        return None, []
    return {"status": _worst_status(statuses), "source": " and ".join(sorted(sources)),
            "load_case_count": len(cases), "governing": _governing(cases),
            "load_cases": cases}, _limit_reasons(entries, "design strain")


def buckling_check(spec: ScreenSpec, symmetric):
    """Returns (check dict, reasons, envelope findings)."""
    a, b = spec.panel
    h = spec.total_thickness
    span_thickness = min(a, b) / h
    findings, entries = [], []
    check = {"span_to_thickness": round(span_thickness, 2),
             "edges": spec.edges, "edges_description": buck.EDGE_LABELS[spec.edges],
             "method": "Rayleigh-Ritz, classical plate theory"}
    if spec.sandwich is not None:
        check["method"] = ("Rayleigh-Ritz with the transverse shear flexibility of "
                           "the core (first-order shear deformation)")
        # the thin-plate thickness limits below do not apply: shear is in the model
        span_thickness = math.inf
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
        return check, [], findings
    statuses = []
    if span_thickness < SPAN_THICKNESS_OK:
        msg = (f"panel span-to-thickness ratio is {span_thickness:.1f}, below "
               f"{SPAN_THICKNESS_OK:g}: thin-plate theory over-predicts the buckling "
               f"load here (by about 2% at 50, rising to 14% at 20, in published "
               f"shear-deformable results for a carbon cross-ply plate), so "
               f"buckling margins are optimistic")
        findings.append({"severity": "marginal", "check": "buckling_thin_plate",
                         "message": msg})
    if not symmetric:
        msg = ("the laminate is not symmetric: buckling uses the reduced bending "
               "stiffness D - B A^-1 B, an approximation that ignores the "
               "prebuckling bending an unsymmetric laminate undergoes")
        findings.append({"severity": "marginal", "check": "buckling_unsymmetric",
                         "message": msg})
        check["bending_stiffness"] = "reduced (D - B A^-1 B)"

    def bending(state):
        return state.D if symmetric else state.D - state.B @ np.linalg.solve(state.A, state.B)

    D_eff = bending(spec.state(spec.condition))
    gamma = float(D_eff[0, 2] / (D_eff[0, 0] ** 3 * D_eff[1, 1]) ** 0.25)
    delta = float(D_eff[1, 2] / (D_eff[0, 0] * D_eff[1, 1] ** 3) ** 0.25)
    check["bend_twist_parameters"] = {"gamma": round(gamma, 4), "delta": round(delta, 4)}
    cases = []
    thermal_noted = False
    for lc in spec.loads:
        state = spec.state(lc["condition"])
        fos = spec.buckling_fos if lc["type"] == "limit" else 1.0
        nx, ny, nxy = (float(v) for v in lc["N"])
        lam = state.panel(bending(state), a, b, spec.edges).factor(nx, ny, nxy)
        entry = {"name": lc["name"], "type": lc["type"], "factor_of_safety": fos}
        if lc["condition"]:
            entry["condition"] = lc["condition"]
        if lc["delta_t"] and not thermal_noted:
            thermal_noted = True
            findings.append({
                "severity": "info", "check": "buckling_thermal",
                "message": "the buckling check takes the panel as free to expand: a "
                           "uniform temperature change then adds no in-plane load. A "
                           "panel restrained by cooler or stiffer structure sees "
                           "thermal compression that is not included here"})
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
            if spec.sandwich is not None:
                thin = state.thin_panel(bending(state), a, b).factor(nx, ny, nxy)
                if math.isfinite(thin):
                    entry["load_factor_without_core_shear"] = _finite(thin)
            if np.any(lc["M"] != 0):
                entry["note"] = "applied moments are ignored by the buckling check"
            if status != "pass":
                tag = f" [{lc['condition']}]" if lc["condition"] else ""
                entries.append((ms, (
                    f"buckling: load case '{lc['name']}'{tag} "
                    f"{'buckles' if status == 'fail' else 'has a thin buckling margin'}"
                    f": the panel buckles at {lam:.2f}x the applied load against a "
                    f"factor of {fos:g} (margin of safety {ms:+.2f})")))
        cases.append(entry)
    check.update(status=_worst_status(statuses), load_case_count=len(cases),
                 governing=_governing(cases), load_cases=cases)
    return check, _limit_reasons(entries, "buckling"), findings


def stiffened_buckling_check(spec: ScreenSpec):
    """Buckling of a stiffened panel by the discrete-stiffener model.
    Returns (check dict, reasons, envelope findings)."""
    cfg = spec.stiffened
    findings, entries, cases, statuses = [], [], [], []
    modelled = min(cfg["count"], MAX_STIFFENERS_MODELLED)
    check = {"edges": "simply_supported",
             "edges_description": "all four edges of the panel simply supported",
             "span_to_thickness": round(cfg["pitch"] / sum(p.thickness for p in spec.plies), 2),
             "method": sf.METHODS["panel_buckling"],
             "panel_mm": {"length": round(cfg["length"] * 1e3, 3),
                          "width": round(modelled * cfg["pitch"] * 1e3, 3)},
             "stiffeners_modelled": modelled}
    if modelled < cfg["count"]:
        findings.append({
            "severity": "info", "check": "stiffened_width",
            "message": f"the panel has {cfg['count']} stiffeners; panel buckling is "
                       f"solved for a panel {modelled} pitches wide, simply supported at "
                       f"its sides. Skin buckling between stiffeners is the same in the "
                       f"wider panel. Overall buckling is not: the side supports help the "
                       f"narrower model more, so rely on the column check for it, which "
                       f"takes no support from the sides"})
    if check["span_to_thickness"] < SPAN_THICKNESS_OK:
        findings.append({
            "severity": "marginal", "check": "buckling_thin_plate",
            "message": f"the skin between stiffeners has a width-to-thickness ratio of "
                       f"{check['span_to_thickness']:.1f}, below {SPAN_THICKNESS_OK:g}: "
                       f"thin-plate theory over-predicts its buckling load, so the "
                       f"buckling margins are optimistic"})
    if cfg["type"] == "hat":
        findings.append({
            "severity": "info", "check": "stiffened_hat",
            "message": "a hat stiffener is attached to the skin along one line in the "
                       "buckling model, with its closed-cell torsional stiffness. The "
                       "skin under the hat and the support its two feet give are not "
                       "modelled separately"})
    for lc in spec.loads:
        state = spec.state(lc["condition"])
        sec = state.section
        fos = spec.buckling_fos if lc["type"] == "limit" else 1.0
        nx, ny, nxy = (float(v) for v in lc["N"])
        lam = state.stiffened_panel(spec).factor(sec.skin_load(nx), ny, nxy,
                                                 sec.stiffener_force(nx))
        entry = {"name": lc["name"], "type": lc["type"], "factor_of_safety": fos}
        if lc["condition"]:
            entry["condition"] = lc["condition"]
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
            if status != "pass":
                tag = f" [{lc['condition']}]" if lc["condition"] else ""
                entries.append((ms, (
                    f"buckling: load case '{lc['name']}'{tag} "
                    f"{'buckles' if status == 'fail' else 'has a thin buckling margin'}"
                    f": the stiffened panel buckles at {lam:.2f}x the applied load "
                    f"against a factor of {fos:g} (margin of safety {ms:+.2f})")))
        cases.append(entry)
    check.update(status=_worst_status(statuses), load_case_count=len(cases),
                 governing=_governing(cases), load_cases=cases)
    return check, _limit_reasons(entries, "buckling"), findings


STIFFENED_MODES = ("stiffener_strength", "stiffener_buckling", "crippling", "column")
_STIFFENED_TEXT = {"stiffener_strength": "stiffener first-ply failure",
                   "stiffener_buckling": "buckling of a stiffener wall",
                   "crippling": "stiffener crippling",
                   "column": "column buckling of the stiffener with its skin"}


def stiffened_check(spec: ScreenSpec):
    """Stiffener strength, wall buckling, crippling and column buckling for every
    load case.  Returns (check dict, reasons, envelope findings)."""
    cfg = spec.stiffened
    cases, statuses, entries, findings = [], [], [], []
    base = spec.state(spec.condition).section
    fcc, details = base.crippling_stress()
    critical, mode, euler, crush = base.column()
    for lc in spec.loads:
        state = spec.state(lc["condition"])
        sec = state.section
        fos_stab = spec.buckling_fos if lc["type"] == "limit" else 1.0
        fos_str = spec.fos if lc["type"] == "limit" else 1.0
        nx = float(lc["N"][0])
        strain = sec.strain(nx)
        entry = {"name": lc["name"], "type": lc["type"],
                 "axial_strain_microstrain": round(strain * 1e6, 1),
                 "skin_load_n_mm": round(sec.skin_load(nx) / 1e3, 3),
                 "stiffener_force_kn": round(sec.stiffener_force(nx) / 1e3, 4)}
        if lc["condition"]:
            entry["condition"] = lc["condition"]
        modes = {}
        # strength of the stiffener laminates
        best = (math.inf, None, None)
        seen = set()
        for w in sec.walls:
            key = tuple(p.angle_deg for p in w.plies)
            if key in seen or any(x is None for x in w.strengths) or nx == 0:
                continue
            seen.add(key)
            A, B, D = clt.abd(w.plies)
            eps0, kappa = clt.midplane_response(A, B, D, np.array([w.ea * strain, 0, 0]),
                                                np.zeros(3))
            for st in clt.ply_states(w.plies, eps0, kappa):
                ratio, fmode = failure.strength_ratio(
                    spec.criterion, st, w.strengths[st["ply"] - 1], w.plies[st["ply"] - 1])
                if ratio < best[0]:
                    best = (ratio, f"{w.name}, ply {st['ply']} ({st['angle_deg']:g}°)", fmode)
        if math.isinf(best[0]):
            modes["stiffener_strength"] = {"status": "pass", "margin_of_safety": None,
                                           "note": "no axial load" if nx == 0
                                           else "no strengths for the stiffener material"}
        else:
            ms = best[0] / fos_str - 1.0
            modes["stiffener_strength"] = {
                "status": _margin_status(ms, spec.marginal_margin),
                "margin_of_safety": _finite(ms), "load_factor": _finite(best[0]),
                "factor_of_safety": fos_str, "where": best[1], "mode": best[2]}
        if nx >= 0:
            for m in ("stiffener_buckling", "crippling", "column"):
                modes[m] = {"status": "pass", "margin_of_safety": None,
                            "note": "the stiffeners are not in compression"}
        else:
            lam, wall = sec.local_buckling(nx)
            ms = lam / fos_stab - 1.0
            modes["stiffener_buckling"] = {
                "status": _margin_status(ms, spec.marginal_margin),
                "margin_of_safety": _finite(ms), "load_factor": _finite(lam),
                "factor_of_safety": fos_stab, "where": wall}
            fcc_c, _ = sec.crippling_stress()
            if fcc_c is None:
                modes["crippling"] = {"status": "not_evaluated", "margin_of_safety": None,
                                      "note": "no compression strength for the stiffener"}
            else:
                stress = -strain * sec.stiffener_modulus
                lam = fcc_c / stress
                ms = lam / fos_stab - 1.0
                modes["crippling"] = {
                    "status": _margin_status(ms, spec.marginal_margin),
                    "margin_of_safety": _finite(ms), "load_factor": _finite(lam),
                    "factor_of_safety": fos_stab,
                    "stress_mpa": round(stress / 1e6, 2),
                    "allowable_mpa": round(fcc_c / 1e6, 2)}
            p_cr, kind, _, _ = sec.column()
            lam = p_cr / (-nx * cfg["pitch"])
            ms = lam / fos_stab - 1.0
            modes["column"] = {
                "status": _margin_status(ms, spec.marginal_margin),
                "margin_of_safety": _finite(ms), "load_factor": _finite(lam),
                "factor_of_safety": fos_stab, "formula": kind,
                "critical_load_kn": round(p_cr / 1e3, 3),
                "applied_load_kn": round(-nx * cfg["pitch"] / 1e3, 3)}
        rated = {m: v for m, v in modes.items() if v["margin_of_safety"] is not None}
        entry["modes"] = modes
        if rated:
            worst = min(rated, key=lambda m: rated[m]["margin_of_safety"])
            r = rated[worst]
            entry.update(status=r["status"], margin_of_safety=r["margin_of_safety"],
                         critical_mode=worst)
            if r["status"] != "pass":
                tag = f" [{lc['condition']}]" if lc["condition"] else ""
                where = f" ({r['where']})" if r.get("where") else ""
                entries.append((r["margin_of_safety"], (
                    f"stiffened panel: load case '{lc['name']}'{tag} "
                    f"{'fails' if r['status'] == 'fail' else 'has a thin margin in'} "
                    f"{_STIFFENED_TEXT[worst]}{where}: it is reached at "
                    f"{r['load_factor']:.2f}x the applied load against a factor of "
                    f"{r['factor_of_safety']:g} (margin of safety "
                    f"{r['margin_of_safety']:+.2f})")))
        else:
            entry.update(status="pass", margin_of_safety=None, critical_mode=None)
        statuses.append(entry["status"])
        cases.append(entry)

    findings.append({
        "severity": "info", "check": "stiffened_method",
        "message": "nx is taken as the running load of the whole panel and is shared "
                   "between skin and stiffeners at uniform strain; ny and nxy act on "
                   "the skin. Stiffener walls are treated as simply supported where "
                   "they join, which is conservative, and crippling uses the "
                   "MIL-HDBK-17 preliminary-design curves with an estimated "
                   "compression strength unless fcu_mpa is given"})
    if fcc is not None:
        for w in base.walls:
            zero, angle = w.share_of_45_and_0()
            if w.edges in sf.CRIPPLING and (zero < 0.25 or angle < 0.25):
                findings.append({
                    "severity": "marginal", "check": "stiffened_crippling_range",
                    "message": f"the {w.name} laminate has {zero * 100:.0f}% of 0° and "
                               f"{angle * 100:.0f}% of ±45° plies; the crippling curves "
                               f"are recommended for laminates with at least 25% of "
                               f"each"})
                break
    if any(np.any(lc["M"] != 0) for lc in spec.loads):
        findings.append({
            "severity": "marginal", "check": "stiffened_moments",
            "message": "bending moments are given, but a stiffened panel in bending "
                       "is not covered: the moments were applied to the skin laminate "
                       "alone, which is not how the panel carries them"})
    if any(lc["delta_t"] for lc in spec.loads):
        findings.append({
            "severity": "info", "check": "stiffened_thermal",
            "message": "thermal residual stress is included in the skin strength check "
                       "only: not in the stiffeners and not in any buckling check"})
    check = {"status": _worst_status(statuses), "load_case_count": len(cases),
             "governing": _governing(cases), "methods": sf.METHODS,
             "crippling": {"fcc_mpa": None if fcc is None else round(fcc / 1e6, 2),
                           "walls": details},
             "column": {"formula": mode, "euler_load_kn": round(euler / 1e3, 3),
                        "crippling_load_kn": None if crush is None else round(crush / 1e3, 3),
                        "critical_load_kn": round(critical / 1e3, 3),
                        "effective_length_mm": round(cfg["length"] / math.sqrt(
                            cfg["end_fixity"]) * 1e3, 3)},
             "load_cases": cases}
    g = check["governing"]
    if g is not None:
        g["mode"] = next(c["critical_mode"] for c in cases if c["name"] == g["name"])
    return check, _limit_reasons(entries, "stiffened panel"), findings


SANDWICH_MODES = ("wrinkling", "dimpling", "crimping", "core_shear")
_MODE_TEXT = {"wrinkling": "face wrinkling", "dimpling": "intracell buckling (dimpling)",
              "crimping": "shear crimping", "core_shear": "core shear"}


def sandwich_check(spec: ScreenSpec):
    """Face wrinkling, intracell buckling, shear crimping and core shear for
    every load case.  Returns (check dict, reasons, envelope findings).

    The instabilities are checked against the buckling factor of safety and
    core shear against the strength one.  Only the applied load is used: thermal
    residual stress is left out."""
    cases, statuses, entries, findings = [], [], [], []
    any_shear = any(np.any(lc["Q"] != 0) for lc in spec.loads)
    core = spec.sandwich["core"]
    for lc in spec.loads:
        state = spec.state(lc["condition"])
        geom = state.geometry
        fos_stab = spec.buckling_fos if lc["type"] == "limit" else 1.0
        fos_str = spec.fos if lc["type"] == "limit" else 1.0
        eps0, kappa = clt.midplane_response(state.A, state.B, state.D, lc["N"], lc["M"])
        states = clt.ply_states(state.plies, eps0, kappa)
        entry = {"name": lc["name"], "type": lc["type"]}
        if lc["condition"]:
            entry["condition"] = lc["condition"]
        modes = {}
        # faces
        per_face = [sw.face_stability(geom, f, sw.face_resultant(f, states, state.plies))
                    for f in geom.faces]
        for mode, key, allow_key in (("wrinkling", "wrinkling_factor", "wrinkling_stress_mpa"),
                                     ("dimpling", "dimpling_factor", "dimpling_stress_mpa")):
            worst = min(per_face, key=lambda r: r[key])
            if math.isinf(worst[key]):
                note = ("no face is in compression" if all(r["compression_mpa"] == 0
                                                           for r in per_face)
                        else "does not apply to this core")
                modes[mode] = {"status": "pass", "margin_of_safety": None, "note": note}
                continue
            ms = worst[key] / fos_stab - 1.0
            modes[mode] = {
                "status": _margin_status(ms, spec.marginal_margin),
                "margin_of_safety": _finite(ms), "load_factor": _finite(worst[key]),
                "factor_of_safety": fos_stab, "face": worst["face"],
                "compression_mpa": worst["compression_mpa"],
                "direction_deg": worst["direction_deg"],
                "allowable_mpa": worst.get(allow_key)}
        # crimping
        lam = buck.crimping_factor(geom.shear_stiffness, *(float(v) for v in lc["N"]))
        if math.isinf(lam):
            modes["crimping"] = {"status": "pass", "margin_of_safety": None,
                                 "note": "no compressive or shear in-plane load"}
        else:
            ms = lam / fos_stab - 1.0
            modes["crimping"] = {"status": _margin_status(ms, spec.marginal_margin),
                                 "margin_of_safety": _finite(ms),
                                 "load_factor": _finite(lam), "factor_of_safety": fos_stab}
        # core shear
        qx, qy = (float(v) for v in lc["Q"])
        if qx == 0.0 and qy == 0.0:
            modes["core_shear"] = {"status": "not_evaluated", "margin_of_safety": None,
                                   "note": "no transverse shear (qx, qy) in this load case"}
        else:
            lam, stress = sw.core_shear_factor(geom, qx, qy)
            if lam is None:
                modes["core_shear"] = {"status": "not_evaluated", "margin_of_safety": None,
                                       "note": "the core has no shear strengths", **stress}
            else:
                ms = lam / fos_str - 1.0
                modes["core_shear"] = {"status": _margin_status(ms, spec.marginal_margin),
                                       "margin_of_safety": _finite(ms),
                                       "load_factor": _finite(lam),
                                       "factor_of_safety": fos_str, **stress}
        rated = {m: v for m, v in modes.items() if v["margin_of_safety"] is not None}
        entry["modes"] = modes
        if rated:
            mode = min(rated, key=lambda m: rated[m]["margin_of_safety"])
            ms = rated[mode]["margin_of_safety"]
            status = rated[mode]["status"]
            entry.update(status=status, margin_of_safety=ms, critical_mode=mode)
            if status != "pass":
                tag = f" [{lc['condition']}]" if lc["condition"] else ""
                r = rated[mode]
                if mode in ("wrinkling", "dimpling"):
                    detail = (f"the {r['face']} face carries {r['compression_mpa']:.0f} MPa "
                              f"of compression at {r['direction_deg']:g}° against an "
                              f"allowable of {r['allowable_mpa']:.0f} MPa")
                elif mode == "crimping":
                    detail = (f"the in-plane load is {1 / r['load_factor']:.2f} of the "
                              f"core's shear stiffness")
                else:
                    detail = (f"core shear stress is {abs(r['tau_xz_mpa']):.2f} MPa (xz) "
                              f"and {abs(r['tau_yz_mpa']):.2f} MPa (yz)")
                entries.append((ms, (
                    f"sandwich: load case '{lc['name']}'{tag} "
                    f"{'fails' if status == 'fail' else 'has a thin margin in'} "
                    f"{_MODE_TEXT[mode]}: {detail}; it is reached at "
                    f"{r['load_factor']:.2f}x the applied load against a factor of "
                    f"{r['factor_of_safety']:g} (margin of safety {ms:+.2f})")))
        else:
            entry.update(status="pass", margin_of_safety=None, critical_mode=None)
        statuses.append(entry["status"])
        cases.append(entry)

    kind = core.kind
    findings.append({
        "severity": "info", "check": "sandwich_method",
        "message": f"face wrinkling uses the lower-bound coefficient "
                   f"{spec.sandwich['wrinkling_factor']:g} for a {kind} core "
                   f"(NASA CR-1457), with the face's own bending stiffness in the "
                   f"direction of its principal compression. Wrinkling strength "
                   f"depends on face waviness and on the bond, so the coefficient is "
                   f"a setting for your stress group, and the core data in the "
                   f"built-in library are typical values, not design values"})
    if kind == "honeycomb" and not core.cell_size:
        findings.append({"severity": "info", "check": "sandwich_dimpling",
                         "message": "the core has no cell_size_mm, so intracell "
                                    "buckling was not checked"})
    if not any_shear:
        findings.append({"severity": "info", "check": "sandwich_core_shear",
                         "message": "no load case gives transverse shear (qx, qy), so "
                                    "core shear was not checked. Panels under pressure "
                                    "or lateral load need it"})
    elif not (core.fsl and core.fsw):
        findings.append({"severity": "marginal", "check": "sandwich_core_shear",
                         "message": "transverse shear loads are given but the core has "
                                    "no shear strengths (fsl_mpa, fsw_mpa), so core "
                                    "shear was not checked"})
    if any(lc["delta_t"] for lc in spec.loads):
        findings.append({"severity": "info", "check": "sandwich_thermal",
                         "message": "the sandwich stability checks use the applied "
                                    "load only: thermal residual stress in the faces is "
                                    "not added to them, and the core is taken as not "
                                    "expanding"})
    check = {"status": _worst_status(statuses), "load_case_count": len(cases),
             "governing": _governing(cases), "methods": sw.METHODS,
             "load_cases": cases}
    g = check["governing"]
    if g is not None:
        g["mode"] = next(c["critical_mode"] for c in cases if c["name"] == g["name"])
    return check, _limit_reasons(entries, "sandwich"), findings


def evaluate(spec: ScreenSpec, config_path=None):
    """Run the design screen and return the screening-report dict."""
    report = base_report("design_screen", spec.name, spec.to_dict(), config_path)
    findings, reasons, statuses = [], [], []

    # ---- envelope: material sanity ------------------------------------------
    reject = False
    for base in spec.materials.values():
        for cond in spec.conditions_used:
            mat = base.at(cond)
            label = f"material '{mat.name}'" + (f" ({cond})" if cond else "")
            nu21 = mat.nu12 * mat.e2 / mat.e1
            if 1.0 - mat.nu12 * nu21 <= 0:
                findings.append({"severity": "reject", "check": "material",
                                 "message": f"{label} is non-physical: "
                                            f"1 - nu12*nu21 = {1.0 - mat.nu12 * nu21:g} <= 0"})
                reject = True
            elif mat.e2 > mat.e1:
                findings.append({"severity": "info", "check": "material",
                                 "message": f"{label} has E2 > E1; check "
                                            f"that direction 1 is the fiber direction"})
    if reject:
        report["envelope"] = {"status": "reject", "findings": findings}
        report["checks"] = {}
        report["verdict"] = OUT_OF_ENVELOPE
        report["reasons"] = [f["message"] for f in findings if f["severity"] == "reject"]
        report["exit_code"] = EXIT_CODES[OUT_OF_ENVELOPE]
        return report

    state = spec.state(spec.condition)
    A, B, D = state.A, state.B, state.D
    report["laminate"] = laminate_summary(spec, state)
    others = [c for c in spec.conditions_used if c != spec.condition]
    if others:
        report["laminate"]["by_condition"] = {
            (c or "base"): laminate_summary(spec, spec.state(c))["engineering_constants"]
            for c in others}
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

    # ---- temperature ------------------------------------------------------------
    if all(m.has_cte for m in spec.materials.values()):
        thermal = thermal_summary(spec)
        report["laminate"]["thermal"] = thermal
        cases = thermal.get("residual") or []
        rated = [c for c in cases if c["residual_strength_usage"]]
        if rated:
            worst = max(rated, key=lambda c: c["residual_strength_usage"])
            crit = worst["residual_critical"]
            tag = f" with {worst['condition']} properties" if worst["condition"] else ""
            findings.append({
                "severity": "info", "check": "residual_stress",
                "message": f"a temperature change of {worst['delta_t_c']:+g} °C from the "
                           f"stress-free state{tag} uses "
                           f"{worst['residual_strength_usage'] * 100:.0f}% of first-ply "
                           f"strength before any load is applied (ply {crit['ply']}, "
                           f"{crit['angle_deg']:g}°, {crit['mode']}). This is a linear "
                           f"thermoelastic estimate from the stated stress-free "
                           f"temperature with unidirectional strengths: stress "
                           f"relaxation, moisture and the higher in-situ strength of "
                           f"embedded plies all make the real state less severe"})
        warped = [c for c in cases if c.get("warp_estimate_mm")]
        if warped:
            worst = max(warped, key=lambda c: c["warp_estimate_mm"])
            findings.append({
                "severity": "info", "check": "warp",
                "message": f"the laminate is not symmetric, so a temperature change of "
                           f"{worst['delta_t_c']:+g} °C curves it: about "
                           f"{worst['warp_estimate_mm']:.1f} mm out of flat over the "
                           f"panel by the small-deflection estimate. Thin unsymmetric "
                           f"laminates actually snap to a cylindrical shape, so treat "
                           f"this as an order of magnitude"})

    # ---- strength ---------------------------------------------------------------
    if spec.loads:
        checks["strength"], rs = strength_check(spec)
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
        ds, rs = design_strain_check(spec)
        if ds is not None:
            checks["design_strain"] = ds
            statuses.append(ds["status"])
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
    if spec.stiffened is not None and spec.loads:
        checks["buckling"], rs, fs = stiffened_buckling_check(spec)
        statuses.append(checks["buckling"]["status"])
        reasons += rs
        findings += fs
        checks["stiffened"], rs, fs = stiffened_check(spec)
        statuses.append(checks["stiffened"]["status"])
        reasons += rs
        findings += fs
    elif spec.panel and spec.loads:
        checks["buckling"], rs, fs = buckling_check(spec, symmetric)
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

    # ---- sandwich ---------------------------------------------------------------
    if spec.sandwich is not None and spec.loads:
        checks["sandwich"], rs, fs = sandwich_check(spec)
        statuses.append(checks["sandwich"]["status"])
        reasons += rs
        findings += fs
    elif spec.loads and any(np.any(lc["Q"] != 0) for lc in spec.loads):
        findings.append({"severity": "info", "check": "transverse_shear",
                         "message": "transverse shear loads (qx, qy) are given, but a "
                                    "solid laminate screen does not check interlaminar "
                                    "shear: they were not used"})

    for f in findings:
        if f["severity"] == "marginal":
            statuses.append("marginal")
            reasons.append(f"envelope: {f['message']}")

    env_status = "marginal" if any(f["severity"] == "marginal" for f in findings) else "ok"
    report["envelope"] = {"status": env_status, "findings": findings}
    report["checks"] = checks
    # a stiffened panel's own list says what about stiffeners is and is not covered
    base = [("curved panels" if spec.stiffened is not None and x is _UNSTIFFENED_ONLY else x)
            for x in NOT_COVERED]
    report["not_covered"] = (base
                             + (SANDWICH_NOT_COVERED if spec.sandwich is not None else [])
                             + (STIFFENED_NOT_COVERED if spec.stiffened is not None else []))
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
            if "design_strain" in checks:
                done.append("design strain cutoffs")
            if checks.get("buckling", {}).get("status") == "pass":
                done.append("panel buckling")
            if "stiffened" in checks:
                done.append("stiffener strength, wall buckling, crippling and column "
                            "buckling")
            if "sandwich" in checks:
                done.append("sandwich face wrinkling, intracell buckling, shear "
                            "crimping" + (" and core shear" if any(
                                c["modes"]["core_shear"]["margin_of_safety"] is not None
                                for c in checks["sandwich"]["load_cases"]) else ""))
            if any(lc["delta_t"] for lc in spec.loads):
                done.append("with thermal residual stress")
        reasons = ["all checks passed: " + ", ".join(done)]
    report["verdict"] = verdict
    report["reasons"] = reasons
    report["exit_code"] = EXIT_CODES[verdict]
    return report
