"""Layup exchange: Nastran bulk data and ply tables, in and out.

Reading
    * Nastran bulk data: PCOMP and PCOMPG laminates with the MAT8 and MAT1
      materials they point to, in small-field, large-field or free-field form,
      with continuation lines and INCLUDE files.  Shell elements are read too,
      so the zone check knows which laminates touch.
    * A ply table saved as CSV: one row per ply with at least an angle; the
      columns are matched by name.

Writing
    * PCOMP and MAT8 cards for a PlyGate laminate.
    * A ply table CSV.

Ply 1 is the bottom ply in both PlyGate and Nastran (the -Z side of the
element), so the order is kept as it is.

A Nastran deck carries no units.  The caller says which system it is in:
`si` (m, N, Pa, kg/m³), `mm` (mm, N, MPa, t/mm³) or `in` (in, lbf, psi).
"""
import csv
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..common import ConfigError
from .layup import is_symmetric, normalize_angle, to_notation

UNITS = {
    # name: (length in m, stress in Pa, density in kg/m³, description)
    "si": (1.0, 1.0, 1.0, "m, N, Pa, kg/m³"),
    "mm": (1e-3, 1e6, 1e12, "mm, N, MPa, t/mm³"),
    "in": (0.0254, 6894.757, None, "in, lbf, psi"),
}
SLINCH_PER_IN3 = 1.0686895e7        # lbf·s²/in⁴ in kg/m³
LB_PER_IN3 = 27679.905              # lb/in³ in kg/m³
SHELLS = {"CQUAD4": 4, "CQUADR": 4, "CQUAD8": 8, "CQUAD": 9, "CTRIA3": 3, "CTRIAR": 3,
          "CTRIA6": 6}
SHELL_CORNERS = {"CQUAD4": 4, "CQUADR": 4, "CQUAD8": 4, "CQUAD": 4, "CTRIA3": 3,
                 "CTRIAR": 3, "CTRIA6": 3}
MAX_INCLUDE_DEPTH = 10

_REAL_NO_E = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")
_INCLUDE = re.compile(r"^\s*INCLUDE\s+['\"]?([^'\"]+?)['\"]?\s*$", re.IGNORECASE)


# ---- fields ------------------------------------------------------------------------
def parse_real(text, where="field"):
    """A Nastran real: 1.5, .5, 7., 1.5E7, 1.5+7, 1.5-3, 1.D7.  None when blank."""
    if text is None:
        return None
    t = text.strip()
    if not t:
        return None
    u = t.upper().replace("D", "E")
    m = _REAL_NO_E.match(u)
    if m:
        u = f"{m.group(1)}E{m.group(2)}"
    try:
        value = float(u)
    except ValueError:
        raise ConfigError(f"{where}: '{t}' is not a number") from None
    if not math.isfinite(value):
        raise ConfigError(f"{where}: '{t}' is not a finite number")
    return value


def parse_int(text, where="field"):
    if text is None or not text.strip():
        return None
    try:
        return int(text.strip())
    except ValueError:
        raise ConfigError(f"{where}: '{text.strip()}' is not an integer") from None


def format_real(x, width=8, max_digits=10):
    """The most precise Nastran real that fits in `width` characters (at most
    `max_digits` significant digits)."""
    if x == 0:
        return "0."
    for digits in range(max_digits, 0, -1):
        s = f"{x:.{digits}g}"
        if "e" in s:
            mant, exp = s.split("e")
            if "." not in mant:
                mant += "."
            s = f"{mant}{int(exp):+d}"
        else:
            if "." not in s:
                s += "."
            if s.startswith("0."):
                s = s[1:]
            elif s.startswith("-0."):
                s = "-" + s[2:]
        if len(s) <= width:
            return s
    raise ValueError(f"cannot write {x!r} in {width} characters")


# ---- reading cards -------------------------------------------------------------------
@dataclass
class Card:
    name: str
    data: list                 # data fields after the card name, None where blank
    file: str
    line: int

    def where(self, index=None):
        text = f"{self.file}, line {self.line}, {self.name}"
        return text if index is None else f"{text}, field {index + 2}"

    def get(self, index):
        return self.data[index] if index < len(self.data) else None

    def real(self, index):
        return parse_real(self.get(index), self.where(index))

    def integer(self, index):
        return parse_int(self.get(index), self.where(index))

    def text(self, index):
        v = self.get(index)
        return v.strip().upper() if v and v.strip() else None


def _split_line(line):
    """(first field, data fields, True when it is a continuation line)."""
    if "," in line:
        tokens = [t.strip() for t in line.split(",")]
        head, rest = tokens[0], tokens[1:]
        data = []
        while rest:
            chunk, rest = rest[:8], rest[8:]
            if rest and (not rest[0] or rest[0][0] in "+*"):
                rest = rest[1:]                    # field 10: a continuation marker
                if rest and rest[0] and rest[0][0] in "+*":
                    rest = rest[1:]                # and the marker opening the next line
            data.extend(chunk + [""] * (8 - len(chunk)))
        if not data:
            data = [""] * 8
    else:
        line = line.expandtabs(8)
        head = line[:8].strip()
        if "*" in head:
            data = [line[8 + 16 * i:24 + 16 * i] for i in range(4)]
        else:
            data = [line[8 + 8 * i:16 + 8 * i] for i in range(8)]
    continuation = (not head) or head[0] in "+*"
    return head, [d if d.strip() else None for d in data], continuation


def read_cards(path, wanted=None, _depth=0, _notes=None, _seen=None):
    """The bulk data cards of a Nastran file as `Card`s, INCLUDE files followed.

    `wanted`: card names to keep (upper case); None keeps all.  Returns
    (cards, notes)."""
    path = Path(path)
    notes = [] if _notes is None else _notes
    seen = set() if _seen is None else _seen
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as err:
        raise ConfigError(f"{path}: cannot read ({err.strerror or err})") from None
    seen.add(path.resolve())
    lines = text.splitlines()
    has_bulk = any(l.strip().upper().startswith("BEGIN") and "BULK" in l.upper()
                   for l in lines)
    in_bulk = not has_bulk or _depth > 0
    cards, current, keep = [], None, False
    for number, raw in enumerate(lines, 1):
        line = raw.split("$", 1)[0].rstrip()
        if not line.strip():
            continue
        upper = line.strip().upper()
        if not in_bulk:
            if upper.startswith("BEGIN") and "BULK" in upper:
                in_bulk = True
            continue
        if upper.startswith("ENDDATA"):
            break
        inc = _INCLUDE.match(line)
        if inc:
            current = None
            target = Path(inc.group(1).strip())
            if not target.is_absolute():
                target = path.parent / target
            if _depth >= MAX_INCLUDE_DEPTH:
                notes.append(f"{path.name}, line {number}: INCLUDE nesting is deeper than "
                             f"{MAX_INCLUDE_DEPTH}; '{target.name}' was not read")
            elif not target.exists():
                notes.append(f"{path.name}, line {number}: INCLUDE file "
                             f"'{inc.group(1).strip()}' was not found and was not read")
            elif target.resolve() in seen:
                notes.append(f"{path.name}, line {number}: INCLUDE file '{target.name}' "
                             f"was already read; skipped")
            else:
                more, _ = read_cards(target, wanted, _depth + 1, notes, seen)
                cards.extend(more)
            continue
        head, data, continuation = _split_line(line)
        if continuation:
            if current is not None and keep:
                current.data.extend(data)
            continue
        name = head.rstrip("*").strip().upper()
        keep = wanted is None or name in wanted
        current = Card(name, data, path.name, number)
        if keep:
            cards.append(current)
    return cards, notes


# ---- laminates and materials of a deck ---------------------------------------------------
@dataclass
class DeckMaterial:
    mid: int
    card: str                   # MAT8 | MAT1
    e1: float
    e2: float
    nu12: float
    g12: float
    g1z: float = None
    g2z: float = None
    rho: float = None
    a1: float = None
    a2: float = None
    strengths: tuple = None     # (Xt, Xc, Yt, Yc, S) in the deck's units, or None
    strain_allowables: bool = False
    where: str = ""


@dataclass
class DeckPly:
    mid: int
    thickness: float
    theta: float
    ply_id: int = None          # PCOMPG global ply id


@dataclass
class DeckLaminate:
    pid: int
    card: str                   # PCOMP | PCOMPG
    plies: list                 # as stacked, bottom first (LAM = SYM already mirrored)
    lam: str = None
    z0: float = None
    nsm: float = None
    ft: str = None
    where: str = ""
    notes: list = field(default_factory=list)

    @property
    def thickness(self):
        return sum(p.thickness for p in self.plies)


def _mat8(card):
    mid = card.integer(0)
    e1, e2, nu12, g12 = card.real(1), card.real(2), card.real(3), card.real(4)
    if mid is None or e1 is None:
        raise ConfigError(f"{card.where()}: MID and E1 are required")
    allow = [card.real(i) for i in (11, 12, 13, 14, 15)]        # Xt Xc Yt Yc S
    if allow[1] is None:
        allow[1] = allow[0]                                    # Nastran's defaults
    if allow[3] is None:
        allow[3] = allow[2]
    strengths = (tuple(abs(v) for v in allow)
                 if all(v is not None and v != 0 for v in allow) else None)
    strn = card.real(18)
    return DeckMaterial(mid, "MAT8", e1, e2 if e2 is not None else e1,
                        nu12 if nu12 is not None else 0.0, g12,
                        g1z=card.real(5), g2z=card.real(6), rho=card.real(7),
                        a1=card.real(8), a2=card.real(9), strengths=strengths,
                        strain_allowables=bool(strn and strn == 1.0), where=card.where())


def _mat1(card):
    mid = card.integer(0)
    e, g, nu = card.real(1), card.real(2), card.real(3)
    if mid is None or (e is None and g is None):
        raise ConfigError(f"{card.where()}: MID and E or G are required")
    if nu is None:
        nu = e / (2.0 * g) - 1.0 if e is not None and g is not None else 0.0
    if e is None:
        e = 2.0 * g * (1.0 + nu)
    if g is None:
        g = e / (2.0 * (1.0 + nu))
    st, sc, ss = card.real(8), card.real(9), card.real(10)
    strengths = ((abs(st), abs(sc), abs(st), abs(sc), abs(ss))
                 if all(v is not None and v != 0 for v in (st, sc, ss)) else None)
    a = card.real(5)
    return DeckMaterial(mid, "MAT1", e, e, nu, g, rho=card.real(4), a1=a, a2=a,
                        strengths=strengths, where=card.where())


def _laminate(card):
    pid = card.integer(0)
    if pid is None:
        raise ConfigError(f"{card.where()}: PID is missing")
    lam = card.text(7)
    plies = []
    last_mid = last_t = None
    step = 4 if card.name == "PCOMP" else 8
    body = card.data[8:]
    for n in range(0, len(body), step):
        group = body[n:n + step] + [None] * step
        ply_id = None
        if card.name == "PCOMPG":
            if all(v is None for v in group[:5]):
                continue
            ply_id = parse_int(group[0], f"{card.where()}, ply {len(plies) + 1} id")
            group = group[1:]
        elif all(v is None for v in group[:4]):
            continue
        where = f"{card.where()}, ply {len(plies) + 1}"
        mid = parse_int(group[0], where + " MID")
        t = parse_real(group[1], where + " T")
        theta = parse_real(group[2], where + " THETA")
        mid = last_mid if mid is None else mid
        t = last_t if t is None else t
        if mid is None or t is None:
            raise ConfigError(f"{where}: the first ply needs a material and a thickness")
        if t <= 0:
            raise ConfigError(f"{where}: thickness {t:g} is not positive")
        last_mid, last_t = mid, t
        plies.append(DeckPly(mid, t, 0.0 if theta is None else theta, ply_id))
    if not plies:
        raise ConfigError(f"{card.where()}: no plies")
    out = DeckLaminate(pid, card.name, plies, lam=lam, z0=card.real(1), nsm=card.real(2),
                       ft=card.text(4), where=card.where())
    if lam == "SYM":
        centre = plies[-1]
        others = [p.thickness for p in plies[:-1] if p.mid == centre.mid]
        if others and any(abs(centre.thickness - 0.5 * t) <= 1e-3 * t for t in others):
            # Nastran's way of writing an odd number of plies: the centre ply is listed
            # at half thickness
            mirrored = plies[:-1] + [DeckPly(centre.mid, 2.0 * centre.thickness,
                                             centre.theta, centre.ply_id)]
            out.plies = mirrored + [DeckPly(p.mid, p.thickness, p.theta, p.ply_id)
                                    for p in reversed(plies[:-1])]
            out.notes.append("LAM = SYM with a half-thickness centre ply: read as an odd "
                             "number of plies with one centre ply")
        else:
            out.plies = plies + [DeckPly(p.mid, p.thickness, p.theta, p.ply_id)
                                 for p in reversed(plies)]
            out.notes.append("LAM = SYM: the listed plies were mirrored about the "
                             "mid-plane")
    elif lam:
        out.notes.append(f"LAM = {lam}: the solver ignores the stacking order for this "
                         f"property; PlyGate reads the plies as listed")
    if out.z0 is not None and abs(out.z0 + 0.5 * out.thickness) > 1e-6 * out.thickness:
        out.notes.append(f"Z0 = {out.z0:g} puts the reference plane off the laminate's "
                         f"mid-plane (offset). PlyGate screens the laminate about its own "
                         f"mid-plane")
    return out


@dataclass
class Deck:
    laminates: dict             # pid -> DeckLaminate
    materials: dict             # mid -> DeckMaterial
    elements: list              # (eid, pid, corner grid ids)
    notes: list
    path: Path = None


def read_deck(path, elements=False):
    """Composite properties, their materials and (optionally) the shell elements."""
    wanted = {"PCOMP", "PCOMPG", "MAT8", "MAT1"} | (set(SHELLS) if elements else set())
    cards, notes = read_cards(path, wanted)
    laminates, materials, shells = {}, {}, []
    for card in cards:
        if card.name in ("PCOMP", "PCOMPG"):
            lam = _laminate(card)
            if lam.pid in laminates:
                raise ConfigError(f"{card.where()}: property {lam.pid} is defined twice "
                                  f"(first at {laminates[lam.pid].where})")
            laminates[lam.pid] = lam
        elif card.name in ("MAT8", "MAT1"):
            mat = _mat8(card) if card.name == "MAT8" else _mat1(card)
            if mat.mid in materials:
                raise ConfigError(f"{card.where()}: material {mat.mid} is defined twice "
                                  f"(first at {materials[mat.mid].where})")
            materials[mat.mid] = mat
        else:
            eid, pid = card.integer(0), card.integer(1)
            corners = [card.integer(2 + i) for i in range(SHELL_CORNERS[card.name])]
            if eid is None or any(g is None for g in corners):
                raise ConfigError(f"{card.where()}: element id or grid points missing")
            shells.append((eid, eid if pid is None else pid, tuple(corners)))
    return Deck(laminates, materials, shells, notes, Path(path))


# ---- deck -> PlyGate ----------------------------------------------------------------------
def guess_units(materials):
    """The unit system the stiffest modulus suggests, or None."""
    stiffest = max((m.e1 for m in materials if m.e1), default=None)
    if stiffest is None:
        return None
    if 5e9 <= stiffest <= 1e12:
        return "si"
    if 5e3 <= stiffest <= 1e6:
        return "mm"
    if 1e6 < stiffest < 5e9:
        return "in"
    return None


def material_dict(mat, units, thickness=None):
    """A PlyGate inline material from a deck material; (mapping, notes)."""
    length, stress, density, _ = UNITS[units]
    notes = []
    gpa = stress / 1e9
    out = {"name": f"{mat.card}-{mat.mid}",
           "e1_gpa": _sig(mat.e1 * gpa), "e2_gpa": _sig(mat.e2 * gpa),
           "g12_gpa": _sig(mat.g12 * gpa) if mat.g12 else None, "nu12": _sig(mat.nu12)}
    if out["g12_gpa"] is None:
        raise ConfigError(f"{mat.where}: G12 is blank; PlyGate needs the in-plane shear "
                          f"modulus")
    if not 0.01 <= out["e1_gpa"] <= 2000:
        hint = guess_units([mat])
        raise ConfigError(
            f"{mat.where}: E1 = {mat.e1:g} is {out['e1_gpa']:g} GPa in '{units}' units, "
            f"which is not a ply material"
            + (f". The value looks like '{hint}' units: try --units {hint}" if hint
               and hint != units else ""))
    if thickness:
        out["ply_thickness_mm"] = _sig(thickness * length * 1e3)
    if mat.rho:
        if density is not None:
            rho = mat.rho * density
        elif mat.rho > 1e-3:
            rho = mat.rho * LB_PER_IN3
            notes.append(f"{out['name']}: density {mat.rho:g} read as lb/in³ (weight "
                         f"density)")
        else:
            rho = mat.rho * SLINCH_PER_IN3
            notes.append(f"{out['name']}: density {mat.rho:g} read as lbf·s²/in⁴ (mass "
                         f"density)")
        if 10 <= rho <= 25000:
            out["density_kg_m3"] = _sig(rho)
        else:
            notes.append(f"{out['name']}: density {mat.rho:g} is {rho:.3g} kg/m³ in "
                         f"'{units}' units, which is not a material density; left out")
    if mat.strain_allowables:
        notes.append(f"{out['name']}: the allowables on the card are strains (STRN = 1); "
                     f"PlyGate's strengths are stresses, so they were not imported")
    elif mat.strengths:
        mpa = stress / 1e6
        if all(v * mpa < 1e7 for v in mat.strengths):
            for key, v in zip(("xt_mpa", "xc_mpa", "yt_mpa", "yc_mpa", "s12_mpa"),
                              mat.strengths):
                out[key] = _sig(v * mpa)
        else:
            notes.append(f"{out['name']}: the allowables on the card are placeholders "
                         f"(very large numbers); not imported")
    else:
        notes.append(f"{out['name']}: no complete set of allowables on the card. Before "
                     f"screening with load cases, add the strengths to the material "
                     f"(xt_mpa, xc_mpa, yt_mpa, yc_mpa, s12_mpa) or import with "
                     f"--material")
    if mat.a1 is not None and mat.a2 is not None and (mat.a1 or mat.a2):
        if units == "in":
            notes.append(f"{out['name']}: thermal expansion not imported (the "
                         f"temperature unit of an inch-pound deck is not known)")
        else:
            out["alpha1_per_c"], out["alpha2_per_c"] = mat.a1, mat.a2
    out["source"] = f"imported from {mat.where}"
    return out, notes


def _sig(x, digits=7):
    return float(f"{x:.{digits}g}")


def find_core(lam, materials):
    """Indices of plies that look like a sandwich core: far thicker than the
    thinnest ply and far softer in-plane than the stiffest."""
    thinnest = min(p.thickness for p in lam.plies)
    stiffest = max((materials[p.mid].e1 for p in lam.plies if p.mid in materials),
                   default=0.0)
    return [i for i, p in enumerate(lam.plies)
            if p.thickness >= 5.0 * thinnest and p.mid in materials
            and materials[p.mid].e1 <= 0.05 * stiffest]


def laminate_config(lam, deck_materials, units, name=None, material=None):
    """A PlyGate design-screen config for one deck laminate.

    `material`: a PlyGate library name to use for every ply in place of the
    deck's materials.  Returns (config mapping, materials mapping for a
    companion library file or None, notes, core description or None)."""
    if units not in UNITS:
        raise ConfigError(f"units: must be one of {', '.join(UNITS)}; got {units!r}")
    length = UNITS[units][0]
    notes = list(lam.notes)
    plies = lam.plies
    core = find_core(lam, deck_materials)
    core_note = None
    if core:
        first, last = core[0], core[-1]
        if core != list(range(first, last + 1)) or first == 0 or last == len(plies) - 1:
            notes.append("some plies look like a sandwich core but are not one block "
                         "inside the laminate; imported as ordinary plies")
        else:
            t_core = sum(plies[i].thickness for i in core) * length * 1e3
            mat = deck_materials[plies[first].mid]
            stress = UNITS[units][1] / 1e6
            core_note = {
                "core_thickness_mm": _sig(t_core),
                "gl_mpa": _sig(mat.g1z * stress) if mat.g1z else None,
                "gw_mpa": _sig(mat.g2z * stress) if mat.g2z else None,
                "top_face_plies": len(plies) - last - 1}
            notes.append(
                f"plies {first + 1} to {last + 1} are a sandwich core "
                f"({t_core:g} mm of material {mat.mid}). Only the bottom face "
                f"({first} plies) was imported: add a `sandwich:` section with the core "
                f"from its data sheet (the deck gives its shear moduli "
                f"G1Z = {core_note['gl_mpa']} MPa, G2Z = {core_note['gw_mpa']} MPa, but "
                f"not the through-thickness modulus PlyGate needs)"
                + ("" if _mirror(plies[:first], plies[last + 1:]) else
                   ". The top face is not the mirror of the bottom face: give it as "
                   "sandwich.top_face"))
            plies = plies[:first]
    used = []
    for p in plies:
        if p.mid not in used:
            used.append(p.mid)
    missing = [m for m in used if m not in deck_materials]
    if missing and material is None:
        raise ConfigError(f"{lam.where}: material {', '.join(map(str, missing))} is not "
                          f"defined in the file as MAT8 or MAT1. Name a PlyGate material "
                          f"to use instead with --material")
    angles = [normalize_angle(p.theta) for p in plies]
    thicknesses = [p.thickness * length * 1e3 for p in plies]
    uniform_t = max(thicknesses) - min(thicknesses) <= 1e-4 * max(thicknesses)
    config = {"name": name or f"{lam.card.lower()}-{lam.pid}"}
    library = None
    if material is not None:
        config["material"] = material
        names = {mid: material for mid in used}
        used = used[:1]
        notes.append(f"every ply uses the PlyGate material '{material}', not the "
                     f"materials of the deck")
    else:
        mats, names = {}, {}
        for mid in used:
            body, more = material_dict(deck_materials[mid], units)
            notes.extend(more)
            names[mid] = body.pop("name")
            mats[names[mid]] = body
        if len(used) == 1:
            config["material"] = {"name": names[used[0]], **mats[names[used[0]]]}
        else:
            library = mats
    if len(used) == 1 and uniform_t:
        config["ply_thickness_mm"] = _sig(thicknesses[0])
        config["layup"] = to_notation(angles)
    else:
        config["plies"] = []
        for p, a, t in zip(plies, angles, thicknesses):
            item = {"angle": a, "thickness_mm": _sig(t)}
            if len(used) > 1:
                item["material"] = names[p.mid]
            config["plies"].append(item)
    return config, library, notes, core_note


def _mirror(bottom, top):
    key = lambda p: (p.mid, round(p.thickness, 12), normalize_angle(p.theta))
    return [key(p) for p in bottom] == [key(p) for p in reversed(top)]


# ---- ply tables ----------------------------------------------------------------------------
_ALIASES = {
    "angle": ("angle", "angledeg", "orientation", "orientationdeg", "orient", "theta",
              "direction", "fiberangle", "plyangle", "ang"),
    "material": ("material", "mat", "materialname", "materialid", "matl"),
    "thickness": ("thickness", "thicknessmm", "t", "curedthickness", "plythickness",
                  "curedplythickness", "thk", "thick"),
    "ply": ("ply", "plyid", "plyname", "name", "id", "plynumber", "plyno"),
    "sequence": ("sequence", "seq", "step", "rank", "order", "layer", "stackingorder",
                 "sequenceid"),
}
_THICKNESS_UNITS = {"mm": 1.0, "m": 1e3, "in": 25.4}
_MARKS_YES = {"x", "1", "y", "yes", "true", "●", "•", "✓", "✔"}
_MARKS_NO = {"", "0", "n", "no", "false", "-", "—"}


def _mark(cell):
    """True / False for a zone mark, None when the cell is something else."""
    c = cell.strip().lower()
    return True if c in _MARKS_YES else False if c in _MARKS_NO else None


def _norm(text):
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


@dataclass
class TablePly:
    angle: float
    material: str = None
    thickness_mm: float = None
    name: str = None
    zones: dict = field(default_factory=dict)       # zone name -> present?


@dataclass
class PlyTable:
    plies: list
    zones: list                 # zone column names, in file order
    columns: dict               # role -> header text
    notes: list
    path: Path = None

    def stack(self, zone=None):
        """The plies of one zone (all of them when the table has no zones)."""
        if zone is None:
            return list(self.plies)
        if zone not in self.zones:
            raise ConfigError(f"{self.path.name if self.path else 'ply table'}: no zone "
                              f"'{zone}'. Zones: {', '.join(self.zones)}")
        return [p for p in self.plies if p.zones[zone]]


def read_ply_table(path, thickness_units="mm", reverse=False, columns=None):
    """A ply table: a header row, then one row per ply.

    Needs an angle column.  Material, thickness, ply name and sequence columns
    are used when present.  Any other column whose cells are marks (x, 1, yes
    or blank) is a zone: the ply is in that zone where the cell is marked.
    Rows are stacked bottom to top in file order, or in the order of the
    sequence column when it holds numbers; `reverse` flips the result.
    `columns` maps a role (angle, material, thickness, ply, sequence) to a
    header name, for tables whose headers are not recognised."""
    path = Path(path)
    if thickness_units not in _THICKNESS_UNITS:
        raise ConfigError(f"thickness units: must be one of "
                          f"{', '.join(_THICKNESS_UNITS)}; got {thickness_units!r}")
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as err:
        raise ConfigError(f"{path}: cannot read ({err.strerror or err})") from None
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) < 2:
        raise ConfigError(f"{path.name}: expected a header row and at least one ply")
    delimiter = max(",;\t|", key=lambda d: lines[0].count(d))
    rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter))
    header = [h.strip() for h in rows[0]]
    roles = {}
    for role, header_name in (columns or {}).items():
        if role not in _ALIASES:
            raise ConfigError(f"column role '{role}' is not one of "
                              f"{', '.join(_ALIASES)}")
        matches = [i for i, h in enumerate(header) if _norm(h) == _norm(header_name)]
        if not matches:
            raise ConfigError(f"{path.name}: no column named '{header_name}'. Columns: "
                              f"{', '.join(header)}")
        roles[role] = matches[0]
    for role, aliases in _ALIASES.items():
        if role in roles:
            continue
        for i, h in enumerate(header):
            if i not in roles.values() and _norm(h) in aliases:
                roles[role] = i
                break
    if "angle" not in roles:
        raise ConfigError(f"{path.name}: no angle column. Looked for a header such as "
                          f"'angle' or 'orientation' among: {', '.join(header)}. Name "
                          f"it with --column angle=HEADER")
    body = [[c.strip() for c in r] + [""] * (len(header) - len(r)) for r in rows[1:]]
    zone_cols, notes = [], []
    for i, h in enumerate(header):
        if i in roles.values() or not h:
            continue
        marks = [_mark(r[i]) for r in body]
        if all(m is not None for m in marks) and any(marks):
            zone_cols.append(i)
        else:
            notes.append(f"column '{h}' was not used")
    plies = []
    for n, r in enumerate(body, 2):
        where = f"{path.name}, row {n}"
        raw_angle = r[roles["angle"]].replace("°", "").replace("deg", "").strip()
        try:
            angle = float(raw_angle)
        except ValueError:
            raise ConfigError(f"{where}: angle '{r[roles['angle']]}' is not a number") \
                from None
        t = None
        if "thickness" in roles and r[roles["thickness"]]:
            try:
                t = float(r[roles["thickness"]]) * _THICKNESS_UNITS[thickness_units]
            except ValueError:
                raise ConfigError(f"{where}: thickness '{r[roles['thickness']]}' is not "
                                  f"a number") from None
            if not t > 0:
                raise ConfigError(f"{where}: thickness must be positive")
        seq = r[roles["sequence"]] if "sequence" in roles else None
        ply = TablePly(normalize_angle(angle),
                       material=(r[roles["material"]] or None) if "material" in roles
                       else None,
                       thickness_mm=t,
                       name=(r[roles["ply"]] or None) if "ply" in roles else None,
                       zones={header[i]: bool(_mark(r[i])) for i in zone_cols})
        plies.append((seq, n, ply))
    if "sequence" in roles:
        try:
            plies.sort(key=lambda item: (float(item[0]), item[1]))
            notes.append(f"plies ordered by the '{header[roles['sequence']]}' column, "
                         f"lowest at the bottom")
        except (TypeError, ValueError):
            notes.append(f"the '{header[roles['sequence']]}' column is not all numbers; "
                         f"plies kept in file order")
    stack = [p for _, _, p in plies]
    if reverse:
        stack.reverse()
    return PlyTable(stack, [header[i] for i in zone_cols],
                    {role: header[i] for role, i in roles.items()}, notes, path)


def table_config(table, name, material=None, zone=None, ply_thickness_mm=None):
    """A PlyGate config for a ply table (or one zone of it).  `material`
    overrides the table's material column; (config, notes)."""
    plies = table.stack(zone)
    if not plies:
        raise ConfigError(f"ply table: zone '{zone}' has no plies")
    notes = list(table.notes)
    mats = []
    for p in plies:
        m = material or p.material
        if m is None:
            raise ConfigError("ply table: no material column; name a PlyGate material "
                              "with --material")
        if m not in mats:
            mats.append(m)
    thicknesses = {p.thickness_mm for p in plies}
    if ply_thickness_mm is not None:
        thicknesses = {ply_thickness_mm}
    config = {"name": name}
    angles = [p.angle for p in plies]
    single_t = len(thicknesses) == 1
    if len(mats) == 1 and single_t:
        config["material"] = mats[0]
        t = next(iter(thicknesses))
        if t is not None:
            config["ply_thickness_mm"] = _sig(t)
        config["layup"] = to_notation(angles)
    else:
        if len(mats) == 1:
            config["material"] = mats[0]
        config["plies"] = []
        for p in plies:
            item = {"angle": p.angle}
            t = ply_thickness_mm if ply_thickness_mm is not None else p.thickness_mm
            if t is not None:
                item["thickness_mm"] = _sig(t)
            if len(mats) > 1:
                item["material"] = material or p.material
            config["plies"].append(item)
    return config, notes


# ---- writing ----------------------------------------------------------------------------------
def _line(fields, width):
    return "".join(f"{f:<{width}}" for f in fields).rstrip()


def _card(name, data, large=False):
    """Bulk data lines for a card: `data` is the flat list of fields after the
    name (strings, '' for blank), eight per small-field line."""
    data = list(data)
    while data and data[-1] == "":
        data.pop()
    lines = []
    per = 4 if large else 8
    width = 16 if large else 8
    for n in range(0, max(len(data), 1), per):
        chunk = data[n:n + per]
        if n == 0:
            head = f"{name + '*' if large else name:<8}"
        else:
            head = f"{'*' if large else '':<8}"
        lines.append((head + _line(chunk, width)).rstrip())
    return lines


def nastran_cards(spec, units="mm", pid=1, mid=1, large=False, condition=None):
    """PCOMP and MAT8 lines for the laminate of a design-screen spec."""
    if units not in UNITS:
        raise ConfigError(f"units: must be one of {', '.join(UNITS)}; got {units!r}")
    if spec.sandwich is not None:
        raise ConfigError("export: a sandwich config cannot be written as one PCOMP yet. "
                          "Export the faces from a config without `sandwich:` and add "
                          "the core ply in your pre-processor")
    length, stress, density, text = UNITS[units]
    width = 16 if large else 8
    real = lambda x: format_real(x, width)
    condition = condition if condition is not None else spec.condition
    mids, order = {}, []
    for _, base, _ in spec.ply_defs:
        if base.name not in mids:
            mids[base.name] = mid + len(order)
            order.append(base)
    text = text.replace("³", "3")
    lines = [f"$ PlyGate laminate '{spec.name}': {len(spec.ply_defs)} plies, "
             f"{sum(t for _, _, t in spec.ply_defs) * 1e3:.4g} mm",
             f"$ units: {text}" + ("; density in lbf-s2/in4" if units == "in" else ""),
             "$ Ply 1 is the bottom ply (-Z of the element). Z0 is blank: the reference",
             "$ plane is the mid-plane. SB and FT are blank: set the failure theory and",
             "$ the interlaminar allowable your analysis uses.",
             "$ Screening values, NOT design allowables, unless your own library says so."]
    if spec.stiffened is not None:
        lines.append("$ Skin only: the stiffeners of this config are not written.")
    data = [str(pid), "", "", "", "", "", "", ""]
    for angle, base, t in spec.ply_defs:
        data += [str(mids[base.name]), real(t / length), real(angle), "YES"]
    lines += _card("PCOMP", data, large)
    for base in order:
        m = base.at(condition, "condition") if condition else base
        label = f" [{m.condition}]" if m.condition else ""
        lines.append(f"$ material {mids[base.name]}: {base.name}{label}")
        g = real(m.g12 / stress)
        rho = ""
        if m.density:
            rho = real(m.density / (density if density is not None else SLINCH_PER_IN3))
        data = [str(mids[base.name]), real(m.e1 / stress), real(m.e2 / stress),
                real(m.nu12), g, "", "", rho]
        second = ["", "", ""]
        if m.has_cte and units != "in":
            second = [real(m.alpha1), real(m.alpha2), ""]
        if m.has_strengths:
            second += [real(v / stress) for v in (m.xt, m.xc, m.yt, m.yc, m.s12)]
        if any(second):
            data += second + [""] * (8 - len(second))
        lines += _card("MAT8", data, large)
        if m.has_cte and units == "in":
            lines.append("$ thermal expansion not written: PlyGate holds it per degree C")
    return lines


def ply_table_rows(spec):
    """Header and rows of a ply table for a design-screen spec."""
    rows = [("ply", "angle_deg", "material", "thickness_mm")]
    for i, (angle, base, t) in enumerate(spec.ply_defs, 1):
        rows.append((i, f"{angle:g}", base.name, f"{t * 1e3:.6g}"))
    return rows


def write_ply_table(spec, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        fh.write(f"# PlyGate ply table for '{spec.name}': ply 1 is the bottom ply\n")
        csv.writer(fh).writerows(ply_table_rows(spec))
    return path


def stack_summary(angles):
    """Short text for a list of angles: notation and whether it is symmetric."""
    return to_notation(angles), is_symmetric(angles)


# ---- commands ---------------------------------------------------------------------------------
TABLE_SUFFIXES = (".csv", ".tsv", ".txt")
_LOADS_HINT = """
# Add the load cases and, for buckling, the panel; then
#     plygate screen {file} --out results/
# loads:
#   - name: case 1
#     nx: -100          # N/mm
# panel:
#   a_mm: 600
#   b_mm: 400
"""


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_.@+" else "_" for ch in str(name)) or "layup"


def _dump(mapping):
    import yaml
    return yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True, width=100,
                          default_flow_style=False)


def _write_config(out_dir, config, header, library=None, core=None):
    """Write one imported config (and its material library); check that it loads."""
    from . import screen
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe(config["name"])
    path = out_dir / f"{stem}.yaml"
    body = dict(config)
    if library:
        lib_path = out_dir / f"{stem}-materials.yaml"
        lib_path.write_text("# Materials imported with the laminate below. Check them "
                            "against your own data before use.\n"
                            + _dump({"materials": library}), encoding="utf-8")
        body = {"name": body.pop("name"), "material_file": lib_path.name, **body}
    text = "".join(f"# {line}\n" for line in header) + _dump(body)
    if core:
        text += ("\n# The deck holds a sandwich core here. Uncomment and complete from "
                 "the core's data sheet:\n"
                 "# sandwich:\n"
                 f"#   core_thickness_mm: {core['core_thickness_mm']:g}\n"
                 "#   core:\n"
                 "#     type: honeycomb\n"
                 "#     ec_mpa: ?          # through-thickness modulus, not in the deck\n"
                 f"#     gl_mpa: {core['gl_mpa']}\n"
                 f"#     gw_mpa: {core['gw_mpa']}\n")
    text += _LOADS_HINT.format(file=path.name)
    path.write_text(text, encoding="utf-8")
    spec = screen.load_spec(path)                 # an import that does not load is a bug
    return path, spec


def run_import(path, out="imported", units=None, pids=None, zones=None, material=None,
               name=None, list_only=False, reverse=False, thickness_units="mm",
               ply_thickness_mm=None, columns=None, quiet=False):
    """Read laminates from a Nastran file or a ply table and write one design-screen
    config for each.  Returns a list of {name, path, plies, ...}."""
    path = Path(path)
    log = (lambda *a: None) if quiet else print
    results = []
    if path.suffix.lower() in TABLE_SUFFIXES:
        table = read_ply_table(path, thickness_units=thickness_units, reverse=reverse,
                               columns=columns)
        chosen = list(zones) if zones else (table.zones or [None])
        log(f"ply table {path.name}: {len(table.plies)} plies"
            + (f", zones: {', '.join(table.zones)}" if table.zones else "")
            + f"; columns used: "
            + ", ".join(f"{role} = '{h}'" for role, h in table.columns.items()))
        for zone in chosen:
            stem = name or path.stem
            cfg_name = f"{stem}-{zone}" if zone is not None and len(chosen) > 1 or (
                zone is not None and not name) else stem
            config, notes = table_config(table, _safe(cfg_name), material=material,
                                         zone=zone, ply_thickness_mm=ply_thickness_mm)
            angles = [p.angle for p in table.stack(zone)]
            entry = {"name": config["name"], "zone": zone, "plies": len(angles),
                     "layup": to_notation(angles), "symmetric": is_symmetric(angles),
                     "notes": notes}
            if not list_only:
                header = [f"Imported by PlyGate from the ply table {path.name}"
                          + (f", zone {zone}" if zone is not None else "") + ".",
                          "Ply 1 is the bottom ply."]
                entry["path"], spec = _write_config(out, config, header)
                entry["thickness_mm"] = round(sum(t for _, _, t in spec.ply_defs) * 1e3, 6)
            results.append(entry)
    else:
        deck = read_deck(path)
        if not deck.laminates:
            raise ConfigError(f"{path.name}: no PCOMP or PCOMPG cards found"
                              + ("" if not deck.notes else " (" + "; ".join(deck.notes) + ")"))
        for note in deck.notes:
            log(f"  note: {note}")
        chosen = list(pids) if pids else sorted(deck.laminates)
        unknown = [p for p in chosen if p not in deck.laminates]
        if unknown:
            raise ConfigError(f"{path.name}: no PCOMP or PCOMPG with PID "
                              f"{', '.join(map(str, unknown))}. Properties in the file: "
                              f"{', '.join(map(str, sorted(deck.laminates)))}")
        if units is None and not list_only:
            guess = guess_units(deck.materials.values())
            raise ConfigError(
                "a Nastran deck carries no units: say which system it is in with "
                "--units si (m, Pa), --units mm (mm, MPa) or --units in (in, psi)"
                + (f". The moduli in this file look like '{guess}'" if guess else ""))
        if name and len(chosen) > 1:
            raise ConfigError("--name needs a single laminate: add --pid")
        first_with = {}
        for pid in chosen:
            lam = deck.laminates[pid]
            key = tuple((p.mid, round(p.thickness, 12), normalize_angle(p.theta))
                        for p in lam.plies)
            angles = [normalize_angle(p.theta) for p in lam.plies]
            entry = {"name": name or f"{lam.card.lower()}-{pid}", "pid": pid,
                     "card": lam.card, "plies": len(lam.plies),
                     "layup": to_notation(angles), "symmetric": is_symmetric(angles),
                     "materials": sorted({p.mid for p in lam.plies}),
                     "same_as": first_with.get(key), "notes": list(lam.notes)}
            first_with.setdefault(key, pid)
            if units is not None:
                entry["thickness_mm"] = round(lam.thickness * UNITS[units][0] * 1e3, 6)
            if not list_only:
                config, library, notes, core = laminate_config(
                    lam, deck.materials, units, name=entry["name"], material=material)
                header = [f"Imported by PlyGate from {lam.where}; units read as "
                          f"{UNITS[units][3]}.",
                          "Ply 1 is the bottom ply (-Z of the element).",
                          "The material values are the deck's: check what they are "
                          "(typical, B-basis, knocked down) before relying on a margin."]
                entry["notes"] = notes
                entry["path"], spec = _write_config(out, config, header, library, core)
                if core:                          # only the bottom face was written
                    angles = [a for a, _, _ in spec.ply_defs]
                    entry.update(plies=len(angles), layup=to_notation(angles),
                                 symmetric=is_symmetric(angles),
                                 thickness_mm=round(sum(t for _, _, t in spec.ply_defs)
                                                    * 1e3, 6))
            results.append(entry)
    for e in results:
        tag = e.get("pid", e.get("zone"))
        tag = f"{e.get('card', 'zone')} {tag}" if tag is not None else "table"
        thick = f", {e['thickness_mm']:g} mm" if e.get("thickness_mm") is not None else ""
        same = f"  (same stack as {e['same_as']})" if e.get("same_as") else ""
        log(f"{tag}: {e['plies']} plies{thick}  {e['layup']}{same}")
        for note in e["notes"]:
            log(f"    note: {note}")
        if e.get("path"):
            log(f"    wrote {e['path']}")
    if not list_only and not quiet and results:
        print("Add load cases to a config, then: plygate screen <config> --out results/")
    return results


def run_export(config, to="nastran", out=None, units="mm", pid=1, mid=1, large=False,
               condition=None, quiet=False):
    """Write the laminate of a design-screen config as PCOMP + MAT8 cards or as a
    ply table.  Returns the path written."""
    from . import screen
    spec = screen.load_spec(config)
    if to == "nastran":
        lines = nastran_cards(spec, units=units, pid=pid, mid=mid, large=large,
                              condition=condition)
        path = Path(out) if out else Path(f"{_safe(spec.name)}.bdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        # a Nastran deck is plain ASCII
        path.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    elif to == "csv":
        path = write_ply_table(spec, Path(out) if out else Path(f"{_safe(spec.name)}-plies.csv"))
    else:
        raise ConfigError(f"export: unknown format '{to}' (nastran or csv)")
    if not quiet:
        what = (f"PCOMP {pid} and its MAT8 cards ({UNITS[units][3]})" if to == "nastran"
                else "ply table")
        print(f"{spec.name}: {len(spec.ply_defs)} plies -> {what}: {path}")
    return path
