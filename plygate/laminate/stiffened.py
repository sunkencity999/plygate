"""Stiffened panels: a skin with equally spaced blade, tee or hat stiffeners.

The panel is loaded along the stiffeners.  Each load case's `nx` is the running
load of the whole panel (skin and stiffeners together, per unit of panel
width); `ny` and `nxy` act on the skin.

What is computed (sources in `METHODS`):

* how the axial load divides between skin and stiffener (uniform strain);
* local buckling of the stiffener's own walls;
* crippling of the stiffener;
* column buckling of one stiffener with its strip of skin (Euler-Johnson);
* buckling of the panel: the skin as a plate with the stiffeners as discrete
  lines of bending and torsional stiffness (`buckling.StiffenedPanel`), which
  covers skin buckling between stiffeners, overall buckling and the mixed
  modes shear produces.

The strength of the skin is the ordinary first-ply-failure check, run with the
skin's share of the load.

Limits.  No postbuckling: a skin that buckles is a failure here.  The
stiffener walls are treated as plates simply supported where they join, with
no account of how they restrain each other, which is conservative.  A hat is
attached along one line in the panel model, not along its two feet.

Smearing the stiffeners into an orthotropic plate is NOT used for the check:
against NASA TP-2215 it over-predicts the shear buckling load of two of three
blade-stiffened panels by 26 to 50%.  `smeared_D` remains for comparison.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import clt

TYPES = ("blade", "tee", "hat")

METHODS = {
    "load_share": "uniform axial strain; each wall carries N = ε / a11 of its laminate "
                  "(no transverse load in the walls), as in NASA TP-2215",
    "stiffener_buckling": "long plate formulas of MIL-HDBK-17-3F: a wall with one edge "
                          "free, N = 12 D66/b² + π² D11/L² (Eq. 5.7.1.5); a wall "
                          "supported on both edges, N = (2π²/b²)[sqrt(D11 D22) + D12 + "
                          "2 D66] (Eq. 5.7.1.3)",
    "crippling": "MIL-HDBK-17-3F curves recommended for preliminary design: "
                 "Fcc/Fcu = 1.63 (b/t)^-0.717 with one edge free and 11.0 (b/t)^-1.124 "
                 "with none (Fig. 5.7.2(f), (h)), never above 1; the stiffener value is "
                 "the area-weighted mean of its walls (Eq. 5.7.2.4). Fcu is the "
                 "compression strength of the wall laminate at first fiber failure "
                 "unless the config gives fcu_mpa",
    "column": "Euler load of one stiffener with its strip of skin, with the Johnson "
              "parabola down to the crippling load: MIL-HDBK-17-3F Eq. 5.7.2.6",
    "panel_buckling": "Rayleigh-Ritz on the skin plate with each stiffener a line of "
                      "bending stiffness EI and torsional stiffness GJ carrying its own "
                      "axial force; simply supported on four edges. Within -1% to +6% of "
                      "the finite-element results of NASA TP-2215 for three "
                      "blade-stiffened panels",
    "stiffener_strength": "first-ply failure of each stiffener laminate under its share "
                          "of the axial load",
}
CRIPPLING = {"free": (1.63, -0.717), "supported": (11.00, -1.124)}


@dataclass
class Wall:
    """One flat wall of a stiffener."""
    name: str
    width: float              # m
    plies: list
    strengths: list           # failure.Strengths per ply (or None)
    edges: str                # 'free' (one edge free), 'supported' (none), 'attached'
    z: float                  # height of its centre above the skin mid-surface, m
    incline_deg: float        # 0 = parallel to the skin, 90 = normal to it
    count: int = 1            # identical walls (two webs of a hat, two half-flanges)
    A: np.ndarray = field(init=False)
    D: np.ndarray = field(init=False)
    thickness: float = field(init=False)
    ea: float = field(init=False)          # axial stiffness per unit width, N/m

    def __post_init__(self):
        self.A, B, D = clt.abd(self.plies)
        self.D = D - B @ np.linalg.solve(self.A, B)
        self.thickness = sum(p.thickness for p in self.plies)
        self.ea = 1.0 / np.linalg.inv(self.A)[0, 0]

    @property
    def area(self):
        return self.width * self.thickness * self.count

    def local_buckling_load(self, length):
        """Compressive running load (N/m) at which the wall buckles on its own."""
        D, b = self.D, self.width
        if self.edges == "free":
            return 12.0 * D[2, 2] / b ** 2 + math.pi ** 2 * D[0, 0] / length ** 2
        if self.edges == "supported":
            return 2.0 * math.pi ** 2 / b ** 2 * (math.sqrt(D[0, 0] * D[1, 1])
                                                  + D[0, 1] + 2.0 * D[2, 2])
        return math.inf

    def crippling_ratio(self):
        """Fcc / Fcu of the wall."""
        if self.edges not in CRIPPLING:
            return 1.0
        c, m = CRIPPLING[self.edges]
        return min(1.0, c * (self.width / self.thickness) ** m)

    def fiber_compression_strength(self):
        """Stress (Pa) at first fiber failure under axial compression, by maximum
        stress in the fiber direction.  None when strengths are missing."""
        if any(s is None for s in self.strengths):
            return None
        eps0, kappa = clt.midplane_response(self.A, np.zeros((3, 3)), self.D,
                                            np.array([-1.0, 0.0, 0.0]), np.zeros(3))
        best = math.inf
        for st in clt.ply_states(self.plies, eps0, kappa):
            s1 = float(st["stress_12"][0])
            strengths = self.strengths[st["ply"] - 1]
            if s1 < 0:
                best = min(best, strengths.xc / -s1)
            elif s1 > 0:
                best = min(best, strengths.xt / s1)
        return best / self.thickness

    def share_of_45_and_0(self):
        t = self.thickness
        zero = sum(p.thickness for p in self.plies if abs(p.angle_deg) < 1e-6) / t
        angle = sum(p.thickness for p in self.plies if abs(abs(p.angle_deg) - 45) < 1e-6) / t
        return zero, angle


def walls_for(kind, dims, web_plies, web_strengths, cap_plies, cap_strengths,
              skin_offset=0.0):
    """The walls of one stiffener.  `dims` holds lengths in metres.

    `height` is measured from the surface of the skin to the top of the web (for
    a tee or a hat, to the mid-surface of the cap or crown); `skin_offset` is the
    distance from the skin's mid-surface to that surface (half the skin
    thickness).  `foot_width` is the total width of the flange bonded to the
    skin, taken as the web laminate, half on each side."""
    h = dims["height"]
    z0 = skin_offset
    walls = []
    if kind == "blade":
        walls.append(Wall("blade", h, web_plies, web_strengths, "free", z0 + h / 2, 90.0))
    elif kind == "tee":
        walls.append(Wall("web", h, web_plies, web_strengths, "supported", z0 + h / 2, 90.0))
        walls.append(Wall("cap flange", dims["flange_width"] / 2, cap_plies, cap_strengths,
                          "free", z0 + h, 0.0, count=2))
    elif kind == "hat":
        angle = dims.get("web_angle", 90.0)
        walls.append(Wall("crown", dims["crown_width"], cap_plies, cap_strengths,
                          "supported", z0 + h, 0.0))
        walls.append(Wall("web", h / math.sin(math.radians(angle)), web_plies, web_strengths,
                          "supported", z0 + h / 2, angle, count=2))
    else:
        raise ValueError(f"unknown stiffener type '{kind}'")
    foot = dims.get("foot_width") or 0.0
    if foot:
        t_foot = sum(p.thickness for p in web_plies)
        walls.append(Wall("foot", foot / 2, web_plies, web_strengths, "attached",
                          z0 + t_foot / 2, 0.0, count=2))
    return walls


def base_width(kind, dims):
    """Width of skin under a hat, between the feet of its webs (0 for open
    stiffeners)."""
    if kind != "hat":
        return 0.0
    angle = dims.get("web_angle", 90.0)
    if angle >= 90.0:
        return dims["crown_width"]
    return dims["crown_width"] + 2.0 * dims["height"] / math.tan(math.radians(angle))


@dataclass
class Section:
    """One stiffener and one pitch of skin."""
    kind: str
    walls: list
    pitch: float
    length: float             # between ribs or frames
    skin_A: np.ndarray
    skin_D: np.ndarray
    skin_thickness: float
    base: float = 0.0         # hat: skin width closed by the hat
    end_fixity: float = 1.0
    fcu_override: float = None

    def __post_init__(self):
        self.skin_ea = 1.0 / np.linalg.inv(self.skin_A)[0, 0]
        ea_skin = self.skin_ea * self.pitch
        parts = [(ea_skin, 0.0)] + [(w.ea * w.width * w.count, w.z) for w in self.walls]
        self.EA = sum(ea for ea, _ in parts)
        self.EA_stiffener = self.EA - ea_skin
        self.zbar = sum(ea * z for ea, z in parts) / self.EA
        ei = sum(ea * (z - self.zbar) ** 2 for ea, z in parts)
        ei += self.skin_D[0, 0] * self.pitch            # the skin bends as a plate
        for w in self.walls:
            sin2 = math.sin(math.radians(w.incline_deg)) ** 2
            ei += w.count * (w.ea * w.width ** 3 / 12.0 * sin2
                             + (1.0 / np.linalg.inv(w.D)[0, 0]) * w.width * (1.0 - sin2))
        self.EI = ei
        self.area_stiffener = sum(w.area for w in self.walls)

    # ---- load sharing ---------------------------------------------------------
    def strain(self, nx_panel):
        """Axial strain under a panel running load (N/m)."""
        return nx_panel * self.pitch / self.EA

    def skin_load(self, nx_panel):
        return self.skin_ea * self.strain(nx_panel)

    def wall_load(self, wall, nx_panel):
        return wall.ea * self.strain(nx_panel)

    @property
    def skin_share(self):
        return self.skin_ea * self.pitch / self.EA

    # ---- torsion and the smeared plate -------------------------------------------
    def torsion_stiffness(self):
        """GJ of one stiffener, N·m²."""
        open_walls = sum(4.0 * w.D[2, 2] * w.width * w.count for w in self.walls
                         if w.edges != "attached")
        if self.kind != "hat":
            return open_walls
        crown = next(w for w in self.walls if w.name == "crown")
        web = next(w for w in self.walls if w.name == "web")
        height = web.width * math.sin(math.radians(web.incline_deg))
        cell = 0.5 * (crown.width + self.base) * height
        path = (crown.width / crown.A[2, 2] + 2.0 * web.width / web.A[2, 2]
                + self.base / self.skin_A[2, 2])
        return 4.0 * cell ** 2 / path + open_walls

    def smeared_D(self):
        """Bending stiffness of the equivalent orthotropic plate."""
        D = np.array(self.skin_D, dtype=float)
        D[0, 0] = self.EI / self.pitch
        D[0, 2] = D[2, 0] = D[1, 2] = D[2, 1] = 0.0
        # the twisting term of the plate is D12 + 2 D66; a stiffener adds GJ / (2 pitch)
        D[2, 2] = self.skin_D[2, 2] + self.torsion_stiffness() / (4.0 * self.pitch)
        return D

    # ---- stiffener stability -------------------------------------------------------
    def local_buckling(self, nx_panel):
        """(load factor, wall name) for the first stiffener wall to buckle."""
        best = (math.inf, None)
        for w in self.walls:
            load = -self.wall_load(w, nx_panel)
            if load <= 0 or w.edges == "attached":
                continue
            lam = w.local_buckling_load(self.length) / load
            if lam < best[0]:
                best = (lam, w.name)
        return best

    def crippling_stress(self):
        """(Fcc of the stiffener in Pa, details per wall); None when a wall has no
        compression strength."""
        total, area, details = 0.0, 0.0, []
        for w in self.walls:
            if w.edges == "attached":
                continue
            fcu = self.fcu_override or w.fiber_compression_strength()
            if fcu is None:
                return None, []
            fcc = w.crippling_ratio() * fcu
            total += fcc * w.area
            area += w.area
            details.append({"wall": w.name, "b_over_t": round(w.width / w.thickness, 2),
                            "fcu_mpa": round(fcu / 1e6, 1),
                            "fcc_over_fcu": round(w.crippling_ratio(), 4),
                            "fcc_mpa": round(fcc / 1e6, 1)})
        return total / area, details

    @property
    def stiffener_modulus(self):
        """Mean axial modulus of the stiffener's walls, Pa."""
        return self.EA_stiffener / self.area_stiffener

    def column(self):
        """Critical compressive load of one stiffener with its skin, N:
        (load, 'euler' | 'johnson' | 'euler, no crippling data', Euler load,
        crippling load or None)."""
        effective = self.length / math.sqrt(self.end_fixity)
        euler = math.pi ** 2 * self.EI / effective ** 2
        fcc, _ = self.crippling_stress()
        if fcc is None:
            return euler, "euler, no crippling data", euler, None
        crush = fcc / self.stiffener_modulus * self.EA     # all walls at the crippling strain
        if crush <= 2.0 * euler:
            return crush * (1.0 - crush / (4.0 * euler)), "johnson", euler, crush
        return euler, "euler", euler, crush

    @property
    def stiffener_ei(self):
        """Bending stiffness one stiffener adds to the skin plate, N·m²: the
        stiffened section's EI less the skin's own plate stiffness."""
        return self.EI - self.skin_D[0, 0] * self.pitch

    def stiffener_force(self, nx_panel):
        """Axial force in one stiffener (N) under a panel running load (N/m)."""
        return (nx_panel - self.skin_load(nx_panel)) * self.pitch
