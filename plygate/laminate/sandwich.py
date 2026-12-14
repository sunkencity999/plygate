"""Sandwich panels: two laminated faces on a honeycomb or foam core.

What is checked, per load case (sources in `METHODS`):

* face wrinkling: the face buckles into the core over a short wavelength;
* intracell buckling (dimpling): the face buckles within one honeycomb cell;
* shear crimping: the core shears through under in-plane load;
* core shear: transverse shear stress in the core against its strength.

Face strength is the ordinary first-ply failure check, run on the faces at their
true distance apart; panel buckling is `buckling.ShearPanel`, which includes
the shear flexibility of the core.

The wrinkling and dimpling formulas were written for isotropic faces loaded in
one direction.  For laminated faces under combined load this module (a) uses
the modulus 12 (1 - ν²) D_f / t_f³ built from the face's own bending stiffness
in the direction of the stress, as Ley, Lin and Mbanefo recommend, and (b)
works in the principal directions of the face's mean stress, as NASA CR-1457
recommends when in-plane shear is present.  Applying (a) in a principal
direction that is not a laminate axis is this module's extension, not something
either source states.
"""
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import PACKAGE_ROOT
from ..common import ConfigError, check_keys, load_yaml, number
from . import clt

CORE_LIBRARY = PACKAGE_ROOT / "data" / "cores.yaml"
KINDS = ("honeycomb", "foam")
_CORE_FIELDS = {"type", "description", "density_kg_m3", "cell_size_mm", "ec_mpa", "fc_mpa",
                "gl_mpa", "gw_mpa", "fsl_mpa", "fsw_mpa", "g_mpa", "fs_mpa", "aliases",
                "basis", "source", "name"}
# lower-bound coefficients recommended by NASA CR-1457 when the initial waviness
# of the faces is not known
WRINKLING_FACTOR = {"honeycomb": 0.33, "foam": 0.50}
DIMPLING_FACTOR = 2.0

METHODS = {
    "wrinkling_honeycomb": "σ = k E_f sqrt(E_c t_f / (E_f t_c)), k = 0.33: NASA CR-1457 "
                           "Eq. 2.2-14 (lower bound for honeycomb when face waviness is "
                           "unknown; the theoretical value is 0.82)",
    "wrinkling_foam": "σ = Q (E_f E_c G_c)^(1/3), Q = 0.50: NASA CR-1457 Eq. 2.2-5 lower "
                      "bound, in the form of Ley et al. NASA/CR-1999-208994 Eq. 16",
    "wrinkling_interaction": "R_minor³ + R_major = 1 on the principal face stresses: "
                             "NASA CR-1457 Eq. 2.2-6 and 2.2-15",
    "face_modulus": "E_f = 12 (1 - ν²) D_f / t_f³ from the face laminate's bending "
                    "stiffness in the stress direction: Ley et al. NASA/CR-1999-208994",
    "dimpling": "σ = 2.0 (12 D_f / t_f³) (t_f / s)², which is 2 E_f / (1 - ν²) (t_f / s)² "
                "for an isotropic face: NASA CR-1457 Eq. 2.1-4. The source says its "
                "coefficient is a fit to tests and not a lower bound. Interaction "
                "R_x + R_y = 1 (Eq. 2.1-6)",
    "crimping": "the in-plane load reaches the core shear stiffness h² G_c / t_c in some "
                "direction: NASA CR-1457 Eq. 2.3-10 and 2.3-11",
    "core_shear": "τ = Q / h with h the distance between the face mid-surfaces (Hexcel, "
                  "HexWeb Honeycomb Sandwich Design Technology); the two directions are "
                  "combined as sqrt(R_L² + R_W²), an assumption of this screen",
    "panel_buckling": "Rayleigh-Ritz with first-order transverse shear, shear "
                      "stiffness h² G_c / t_c, simply supported edges",
}


@dataclass(frozen=True)
class Core:
    name: str
    kind: str
    ec: float                 # Pa, through-thickness compressive modulus
    gl: float                 # Pa, shear modulus, ribbon direction
    gw: float                 # Pa, shear modulus, transverse direction
    fsl: float = 0.0          # Pa, shear strengths (0 when not given)
    fsw: float = 0.0
    fc: float = 0.0           # Pa, stabilized compressive strength
    cell_size: float = 0.0    # m (honeycomb)
    density: float = 0.0      # kg/m^3
    description: str = ""
    basis: str = ""
    source: str = ""

    def to_report(self):
        out = {"name": self.name, "type": self.kind,
               "ec_mpa": self.ec / 1e6, "gl_mpa": self.gl / 1e6, "gw_mpa": self.gw / 1e6}
        for key, val, scale in (("fsl_mpa", self.fsl, 1e6), ("fsw_mpa", self.fsw, 1e6),
                                ("fc_mpa", self.fc, 1e6),
                                ("cell_size_mm", self.cell_size, 1e-3),
                                ("density_kg_m3", self.density, 1.0)):
            if val:
                out[key] = round(val / scale, 6)
        for key in ("description", "basis", "source"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        return out


def core_from_dict(name, body, where):
    check_keys(body, _CORE_FIELDS, where)
    kind = str(body.get("type", "honeycomb")).lower()
    if kind not in KINDS:
        raise ConfigError(f"{where}.type: must be one of {', '.join(KINDS)}; got {kind!r}")

    def val(key, required=False, scale=1e6):
        if body.get(key) is None:
            if required:
                raise ConfigError(f"{where}: missing '{key}'")
            return 0.0
        return number(body[key], f"{where}.{key}", minimum=0, exclusive_min=True) * scale

    if body.get("g_mpa") is not None and (body.get("gl_mpa") is not None
                                          or body.get("gw_mpa") is not None):
        raise ConfigError(f"{where}: give either g_mpa (one shear modulus) or gl_mpa "
                          f"and gw_mpa, not both")
    if body.get("g_mpa") is not None:
        gl = gw = val("g_mpa")
    else:
        gl, gw = val("gl_mpa", required=True), val("gw_mpa", required=True)
    if body.get("fs_mpa") is not None:
        fsl = fsw = val("fs_mpa")
    else:
        fsl, fsw = val("fsl_mpa"), val("fsw_mpa")
    return Core(name=str(name), kind=kind, ec=val("ec_mpa", required=True), gl=gl, gw=gw,
                fsl=fsl, fsw=fsw, fc=val("fc_mpa"),
                cell_size=val("cell_size_mm", scale=1e-3),
                density=val("density_kg_m3", scale=1.0),
                description=str(body.get("description", "")),
                basis=str(body.get("basis", "")), source=str(body.get("source", "")))


def _key(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


@lru_cache(maxsize=8)
def _load(path):
    raw = load_yaml(path)
    cores = raw.get("cores", raw)
    if not isinstance(cores, dict):
        raise ConfigError(f"{Path(path).name}: expected a 'cores:' mapping")
    out = {}
    for name, body in cores.items():
        core = core_from_dict(name, body, f"{Path(path).name}:{name}")
        out[_key(name)] = core
        for alias in (body.get("aliases") or []):
            out[_key(alias)] = core
    return tuple(out.items())


def core_library(path=None):
    return dict(_load(str(path or CORE_LIBRARY)))


def unique_cores(path=None):
    seen, out = set(), []
    for core in core_library(path).values():
        if core.name not in seen:
            seen.add(core.name)
            out.append(core)
    return out


def resolve_core(spec, core_file=None, where="sandwich.core"):
    if isinstance(spec, dict):
        return core_from_dict(spec.get("name", "inline core"), spec, where)
    if not isinstance(spec, str):
        raise ConfigError(f"{where}: expected a core library name or an inline mapping")
    library = core_library(core_file)
    core = library.get(_key(spec))
    if core is None:
        names = sorted({c.name for c in library.values()})
        raise ConfigError(f"{where}: '{spec}' is not in the core library. Available: "
                          f"{', '.join(names)}. Or define it inline.")
    return core


# ---- mechanics -----------------------------------------------------------------
@dataclass
class Face:
    """One facesheet as a laminate about its own middle surface."""
    name: str                 # 'bottom' or 'top'
    first: int                # index of its first ply in the whole stack
    count: int
    thickness: float
    A: np.ndarray
    D: np.ndarray             # reduced bending stiffness D - B A^-1 B

    def modulus(self, angle_deg):
        """Ley's wrinkling modulus in the direction `angle_deg`."""
        a = clt.rotated_stiffness(self.A, angle_deg)
        d = clt.rotated_stiffness(self.D, angle_deg)
        nu = a[0, 1] / a[1, 1]
        return 12.0 * (1.0 - nu * nu) * d[0, 0] / self.thickness ** 3

    def plate_modulus(self, angle_deg):
        """12 D11 / t³: E / (1 - ν²) for an isotropic face."""
        d = clt.rotated_stiffness(self.D, angle_deg)
        return 12.0 * d[0, 0] / self.thickness ** 3


def make_face(name, plies, first):
    plies = [clt.Ply(**{**p.__dict__, "gap_below": 0.0}) for p in plies]
    A, B, D = clt.abd(plies)
    return Face(name, first, len(plies), sum(p.thickness for p in plies), A,
                D - B @ np.linalg.solve(A, B))


@dataclass
class Geometry:
    core: Core
    core_thickness: float
    ribbon: str               # 'x' or 'y': the direction of the core's L axis
    faces: tuple              # (bottom Face, top Face)
    wrinkling_factor: float
    dimpling_factor: float

    @property
    def h(self):
        """Distance between the middle surfaces of the two faces."""
        return self.core_thickness + 0.5 * (self.faces[0].thickness + self.faces[1].thickness)

    @property
    def g_xz(self):
        return self.core.gl if self.ribbon == "x" else self.core.gw

    @property
    def g_yz(self):
        return self.core.gw if self.ribbon == "x" else self.core.gl

    @property
    def shear_stiffness(self):
        """(Sx, Sy) in N/m: h² G / t_c."""
        k = self.h ** 2 / self.core_thickness
        return k * self.g_xz, k * self.g_yz

    def core_modulus(self, angle_deg):
        """Core shear modulus in the vertical plane at `angle_deg` from x."""
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        return self.g_xz * c * c + self.g_yz * s * s

    def wrinkling_stress(self, face: Face, angle_deg):
        e_f = face.modulus(angle_deg)
        if self.core.kind == "honeycomb":
            return self.wrinkling_factor * e_f * math.sqrt(
                self.core.ec * face.thickness / (e_f * self.core_thickness))
        return self.wrinkling_factor * (e_f * self.core.ec
                                        * self.core_modulus(angle_deg)) ** (1.0 / 3.0)

    def dimpling_stress(self, face: Face, angle_deg):
        if self.core.kind != "honeycomb" or not self.core.cell_size:
            return None
        return (self.dimpling_factor * face.plate_modulus(angle_deg)
                * (face.thickness / self.core.cell_size) ** 2)


def face_resultant(face: Face, states, plies):
    """Running load carried by one face, N/m (3,), from the ply stresses (the
    stress is linear through a ply, so the mean of its bottom and top values
    times the thickness is exact)."""
    total = np.zeros(3)
    for st in states:
        k = st["ply"] - 1
        if face.first <= k < face.first + face.count:
            total += 0.5 * st["stress_xy"] * plies[k].thickness
    return total


def principal(sx, sy, txy):
    """((major, angle_deg), (minor, angle_deg)): major is the larger (more
    tensile) principal value; angles are measured from x."""
    mean, half = 0.5 * (sx + sy), 0.5 * (sx - sy)
    r = math.hypot(half, txy)
    theta = 0.5 * math.degrees(math.atan2(txy, half)) if r > 0 else 0.0
    return (mean + r, theta), (mean - r, theta + 90.0)


def _cubic_factor(r_minor, r_major):
    """λ with (λ r_minor)³ + λ r_major = 1."""
    if r_major <= 0 and r_minor <= 0:
        return math.inf
    if r_minor <= 0:
        return 1.0 / r_major
    lo, hi = 0.0, 1.0 / max(r_major, r_minor)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (mid * r_minor) ** 3 + mid * r_major > 1.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def face_stability(geom: Geometry, face: Face, n_face):
    """Wrinkling and dimpling load factors for one face under the running load
    `n_face` (N/m).  Returns a dict; factors are math.inf when the face is not
    in compression."""
    sx, sy, txy = (float(v) / face.thickness for v in n_face)
    (p_major, th_major), (p_minor, th_minor) = principal(sx, sy, txy)
    noise = 1e-9 * max(abs(sx), abs(sy), abs(txy))     # round-off is not compression
    p_minor = 0.0 if abs(p_minor) <= noise else p_minor
    p_major = 0.0 if abs(p_major) <= noise else p_major
    out = {"face": face.name, "mean_stress_mpa": [round(v / 1e6, 3) for v in (sx, sy, txy)],
           "compression_mpa": round(max(-p_minor, 0.0) / 1e6, 3),
           "direction_deg": round(((th_minor + 90.0) % 180.0) - 90.0, 1) + 0.0}
    if p_minor >= 0:
        out.update(wrinkling_factor=math.inf, dimpling_factor=math.inf)
        return out
    # the direction of greatest compression is CR-1457's "y"
    allow = geom.wrinkling_stress(face, th_minor)
    r_major = -p_minor / allow
    r_minor = (-p_major / geom.wrinkling_stress(face, th_major)) if p_major < 0 else 0.0
    out["wrinkling_stress_mpa"] = round(allow / 1e6, 2)
    out["wrinkling_factor"] = _cubic_factor(r_minor, r_major)
    dimp = geom.dimpling_stress(face, th_minor)
    if dimp is None:
        out["dimpling_factor"] = math.inf
    else:
        r = -p_minor / dimp
        if p_major < 0:
            r += -p_major / geom.dimpling_stress(face, th_major)
        out["dimpling_stress_mpa"] = round(dimp / 1e6, 2)
        out["dimpling_factor"] = 1.0 / r
    return out


def core_shear_factor(geom: Geometry, qx, qy):
    """Load factor on (Qx, Qy) (N/m) against the core shear strengths, with the
    stresses; None when the core has no shear strengths."""
    fx = geom.core.fsl if geom.ribbon == "x" else geom.core.fsw
    fy = geom.core.fsw if geom.ribbon == "x" else geom.core.fsl
    tx, ty = qx / geom.h, qy / geom.h
    stress = {"tau_xz_mpa": round(tx / 1e6, 4), "tau_yz_mpa": round(ty / 1e6, 4)}
    if not fx or not fy:
        return None, stress
    r = math.hypot(tx / fx, ty / fy)
    return (1.0 / r if r > 0 else math.inf), stress
