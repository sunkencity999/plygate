"""Lamina material data: the built-in public library and inline definitions.

The built-in values are PUBLISHED TYPICAL VALUES, each with its source.  They
are for screening and for reproducing published benchmarks.  They are not
design allowables: a certification program screens with its own controlled
material data (statistical basis, environment, knockdowns).  Point PlyGate at
your own file with `material_file:` or define the material inline.
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from .. import PACKAGE_ROOT
from ..common import ConfigError, check_keys, load_yaml, number

LIBRARY_FILE = PACKAGE_ROOT / "data" / "materials.yaml"

_PROPERTY_FIELDS = {"e1_gpa", "e2_gpa", "g12_gpa", "nu12",
                    "xt_mpa", "xc_mpa", "yt_mpa", "yc_mpa", "s12_mpa",
                    "alpha1_per_c", "alpha2_per_c", "design_strain", "temperature_c",
                    "description", "source", "basis"}
_FIELDS = _PROPERTY_FIELDS | {"ply_thickness_mm", "density_kg_m3", "aliases",
                              "condition", "conditions"}
_STRENGTHS = ("xt_mpa", "xc_mpa", "yt_mpa", "yc_mpa", "s12_mpa")
_DESIGN_STRAIN = ("tension", "compression", "shear")


@dataclass(frozen=True)
class Material:
    name: str
    e1: float                 # Pa
    e2: float
    g12: float
    nu12: float
    ply_thickness: float      # m (0 when not given)
    xt: float = 0.0           # Pa, positive magnitudes; 0 when not given
    xc: float = 0.0
    yt: float = 0.0
    yc: float = 0.0
    s12: float = 0.0
    density: float = 0.0      # kg/m^3
    description: str = ""
    source: str = ""
    basis: str = ""
    alpha1: float = None      # 1/K, coefficient of thermal expansion along the fibers
    alpha2: float = None      # 1/K, transverse
    condition: str = ""       # label of this property set (e.g. RTD, ETW); "" = unlabelled
    temperature_c: float = None           # test temperature of this property set
    design_strain: tuple = ()             # ((mode, strain), ...): laminate strain cutoffs
    conditions: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def has_strengths(self):
        return all(v > 0 for v in (self.xt, self.xc, self.yt, self.yc, self.s12))

    @property
    def has_cte(self):
        return self.alpha1 is not None and self.alpha2 is not None

    @property
    def condition_names(self):
        """Every condition this material has data for, the base set first."""
        return [self.condition or "base"] + list(self.conditions)

    def at(self, condition, where="condition"):
        """The property set for an environmental condition (None = the base set)."""
        root = getattr(self, "_base", self)
        if condition is None or _key(condition) == _key(root.condition or "base"):
            return root
        for name, mat in root.conditions.items():
            if _key(name) == _key(condition):
                return mat
        raise ConfigError(f"{where}: material '{self.name}' has no data for condition "
                          f"'{condition}'. It has: {', '.join(root.condition_names)}. "
                          f"Add a `conditions:` entry to the material definition.")

    def to_report(self):
        return {
            "name": self.name,
            "e1_gpa": self.e1 / 1e9, "e2_gpa": self.e2 / 1e9, "g12_gpa": self.g12 / 1e9,
            "nu12": self.nu12, "ply_thickness_mm": self.ply_thickness * 1e3,
            "xt_mpa": self.xt / 1e6, "xc_mpa": self.xc / 1e6, "yt_mpa": self.yt / 1e6,
            "yc_mpa": self.yc / 1e6, "s12_mpa": self.s12 / 1e6,
            "density_kg_m3": self.density, "description": self.description,
            "source": self.source, "basis": self.basis,
            "alpha1_per_c": self.alpha1, "alpha2_per_c": self.alpha2,
            "condition": self.condition or None, "temperature_c": self.temperature_c,
            "design_strain_microstrain": ({k: round(v * 1e6, 3)
                                           for k, v in self.design_strain} or None),
            "conditions_available": getattr(self, "_base", self).condition_names,
        }


def _design_strain(raw, where):
    ds = check_keys(raw, set(_DESIGN_STRAIN), where)
    if not ds:
        raise ConfigError(f"{where}: give at least one of tension, compression, shear "
                          f"(microstrain)")
    return tuple((k, number(v, f"{where}.{k}", minimum=0, exclusive_min=True) * 1e-6)
                 for k, v in ds.items())


def material_from_dict(name, raw, where) -> Material:
    check_keys(raw, _FIELDS, where)
    for key in ("e1_gpa", "e2_gpa", "g12_gpa", "nu12"):
        if key not in raw:
            raise ConfigError(f"{where}: missing required field '{key}'")
    pos = dict(minimum=0, exclusive_min=True)
    strengths = {k: number(raw[k], f"{where}.{k}", **pos) * 1e6
                 for k in _STRENGTHS if raw.get(k) is not None}
    if strengths and len(strengths) != len(_STRENGTHS):
        missing = [k for k in _STRENGTHS if k not in strengths]
        raise ConfigError(f"{where}: strengths are incomplete, missing {', '.join(missing)}")
    alphas = [raw.get("alpha1_per_c"), raw.get("alpha2_per_c")]
    if (alphas[0] is None) != (alphas[1] is None):
        raise ConfigError(f"{where}: give both alpha1_per_c and alpha2_per_c, or neither")
    base = Material(
        name=name,
        e1=number(raw["e1_gpa"], f"{where}.e1_gpa", **pos) * 1e9,
        e2=number(raw["e2_gpa"], f"{where}.e2_gpa", **pos) * 1e9,
        g12=number(raw["g12_gpa"], f"{where}.g12_gpa", **pos) * 1e9,
        nu12=number(raw["nu12"], f"{where}.nu12", minimum=0, maximum=1.5),
        ply_thickness=(number(raw["ply_thickness_mm"], f"{where}.ply_thickness_mm", **pos) * 1e-3
                       if raw.get("ply_thickness_mm") is not None else 0.0),
        xt=strengths.get("xt_mpa", 0.0), xc=strengths.get("xc_mpa", 0.0),
        yt=strengths.get("yt_mpa", 0.0), yc=strengths.get("yc_mpa", 0.0),
        s12=strengths.get("s12_mpa", 0.0),
        density=(number(raw["density_kg_m3"], f"{where}.density_kg_m3", **pos)
                 if raw.get("density_kg_m3") is not None else 0.0),
        description=str(raw.get("description", "")),
        source=str(raw.get("source", "")),
        basis=str(raw.get("basis", "")),
        alpha1=(number(alphas[0], f"{where}.alpha1_per_c", minimum=-1e-3, maximum=1e-3)
                if alphas[0] is not None else None),
        alpha2=(number(alphas[1], f"{where}.alpha2_per_c", minimum=-1e-3, maximum=1e-3)
                if alphas[1] is not None else None),
        condition=str(raw.get("condition", "") or ""),
        temperature_c=(number(raw["temperature_c"], f"{where}.temperature_c",
                              minimum=-273.15, maximum=1000.0)
                       if raw.get("temperature_c") is not None else None),
        design_strain=(_design_strain(raw["design_strain"], f"{where}.design_strain")
                       if raw.get("design_strain") is not None else ()),
    )
    conditions = raw.get("conditions") or {}
    if not isinstance(conditions, dict):
        raise ConfigError(f"{where}.conditions: expected a mapping of condition name "
                          f"to the properties that differ")
    for cname, body in conditions.items():
        cwhere = f"{where}.conditions.{cname}"
        check_keys(body, _PROPERTY_FIELDS, cwhere)
        # a condition overrides any subset of the base properties; the rest carry over
        merged = {k: raw[k] for k in _PROPERTY_FIELDS
                  if k in raw and k not in ("design_strain", "temperature_c",
                                            "description", "basis")}
        merged.update(body)
        for key in ("ply_thickness_mm", "density_kg_m3"):
            if key in raw:
                merged[key] = raw[key]
        cmat = material_from_dict(name, merged, cwhere)
        base.conditions[str(cname)] = replace(cmat, condition=str(cname))
    for cmat in base.conditions.values():
        # every set of one material can reach every other
        object.__setattr__(cmat, "conditions", base.conditions)
        object.__setattr__(cmat, "_base", base)
    return base


def load_library(path=None) -> dict:
    """name -> Material, with aliases resolved (keys are case-insensitive)."""
    return dict(_load_library(str(path or LIBRARY_FILE)))


@lru_cache(maxsize=8)
def _load_library(path):
    raw = load_yaml(path)
    mats = raw.get("materials", raw)
    if not isinstance(mats, dict):
        raise ConfigError(f"{Path(path).name}: expected a 'materials:' mapping")
    out = {}
    for name, body in mats.items():
        mat = material_from_dict(str(name), body, f"{Path(path).name}:{name}")
        out[_key(name)] = mat
        for alias in (body.get("aliases") or []):
            out[_key(alias)] = mat
    return tuple(out.items())


def _key(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def resolve(spec, material_file=None, where="material") -> Material:
    """A library name or an inline mapping -> Material."""
    if isinstance(spec, dict):
        name = str(spec.get("name", "inline"))
        body = {k: v for k, v in spec.items() if k != "name"}
        return material_from_dict(name, body, where)
    if not isinstance(spec, str):
        raise ConfigError(f"{where}: expected a library name or an inline mapping")
    library = load_library(material_file)
    mat = library.get(_key(spec))
    if mat is None:
        names = sorted({m.name for m in library.values()})
        raise ConfigError(f"{where}: '{spec}' is not in the material library. "
                          f"Available: {', '.join(names)}. Or define it inline.")
    return mat


def unique_materials(path=None):
    seen, out = set(), []
    for mat in load_library(path).values():
        if mat.name not in seen:
            seen.add(mat.name)
            out.append(mat)
    return out
