"""Drape-preview config: readable YAML in, validated LaminateSpec out.

Example config:

    name: sane-laminate
    laminate:
      plies: 2                 # 1 or 2
      angles_deg: [0, 90]      # fiber angle per ply
      ply:                     # thickness-integrated stiffnesses, N/m
        e1: 200.0
        e2: 40.0
        nu12: 0.3
        g12: 20.0
      bond_stiffness: 1000.0   # inter-ply cohesive bond k (N/m); 0 = unbonded
      bending_stiffness: 0.5   # hinge edge_ke (series stock value: 5.0e-4)
    drape:
      mesh_n: 65               # grid resolution per ply (65 = validated)
      side_m: 1.0
      pin_height_m: 0.8
      duration_s: 10.0
    solver:
      polish: qs-lbfgs         # qs-lbfgs (default) | none (transient-only screen)
      switch_time_s: 2.0       # learned -> polish handoff

The loader is strict: an unknown or misspelled key is an error (exit code 5),
never a silent fall-back to a default — otherwise a typo would screen a
different laminate from the one written down.

YAML 1.1 trap (from the experiment series): `5e-4` parses as a STRING;
scientific notation needs the decimal point (`5.0e-4`).  PlyGate coerces
numeric fields explicitly so both spellings work.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .common import ConfigError, check_keys, load_yaml, number

STOCK_BENDING = 5.0e-4  # the experiment series' stock hinge edge_ke

_TOP = {"name", "kind", "laminate", "drape", "solver", "known_outcome"}
_LAMINATE = {"plies", "angles_deg", "ply", "bond_stiffness", "bending_stiffness",
             "density"}
_PLY = {"e1", "e2", "nu12", "g12"}
_DRAPE = {"mesh_n", "side_m", "pin_height_m", "duration_s"}
_SOLVER = {"polish", "switch_time_s", "iterations", "stability_probe"}


@dataclass
class LaminateSpec:
    name: str = "unnamed"
    # laminate
    plies: int = 2
    angles_deg: list = field(default_factory=lambda: [0.0, 90.0])
    e1: float = 200.0
    e2: float = 40.0
    nu12: float = 0.3
    g12: float = 20.0
    bond_stiffness: float = 1000.0
    bending_stiffness: float = STOCK_BENDING
    density: float = 0.2            # kg/m^2 (areal)
    # drape scenario
    mesh_n: int = 65
    side_m: float = 1.0
    pin_height_m: float = 0.8
    duration_s: float = 10.0
    dt: float = 1.0 / 300.0
    # solver
    polish: str = "qs-lbfgs"        # "qs-lbfgs" | "none"
    switch_time_s: float = 2.0
    iterations: int = 50            # learned iterations/step; may be set by envelope
    lbfgs_iter_cap: int = 60
    lbfgs_history: int = 8
    check_stride: int = 30
    stability_probe: bool = True    # perturb-and-recover test after the polish

    @property
    def anisotropy_ratio(self) -> float:
        lo = min(self.e1, self.e2)
        return float("inf") if lo <= 0 else max(self.e1, self.e2) / lo

    def to_dict(self):
        return asdict(self)


def spec_from_dict(raw: dict, default_name="unnamed") -> LaminateSpec:
    check_keys(raw, _TOP, "config")
    kind = raw.get("kind", "drape")
    if kind != "drape":
        raise ConfigError(f"config: kind is '{kind}', but this is the drape "
                          f"preview. Use `plygate screen` for design-screen configs.")
    lam = check_keys(raw.get("laminate") or {}, _LAMINATE, "laminate")
    drape = check_keys(raw.get("drape") or {}, _DRAPE, "drape")
    solver = check_keys(raw.get("solver") or {}, _SOLVER, "solver")
    ply = check_keys(lam.get("ply") or {}, _PLY, "laminate.ply")

    plies = number(lam.get("plies", 2), "laminate.plies", minimum=1, integer=True)
    angles = lam.get("angles_deg", [0.0, 90.0] if plies == 2 else [0.0])
    if not isinstance(angles, (list, tuple)):
        raise ConfigError("laminate.angles_deg: expected a list, e.g. [0, 90]")
    angles = [number(a, f"laminate.angles_deg[{i}]") for i, a in enumerate(angles)]
    if len(angles) != plies:
        raise ConfigError(f"laminate.angles_deg: {plies} plies need exactly {plies} "
                          f"angle(s), got {len(angles)}")

    polish = str(solver.get("polish", "qs-lbfgs"))
    if polish not in ("qs-lbfgs", "none"):
        raise ConfigError(f"solver.polish: must be 'qs-lbfgs' or 'none', got {polish!r}")
    probe = solver.get("stability_probe", True)
    if not isinstance(probe, bool):
        raise ConfigError("solver.stability_probe: must be true or false")

    spec = LaminateSpec(
        name=str(raw.get("name", default_name)),
        plies=plies,
        angles_deg=angles,
        e1=number(ply.get("e1", 200.0), "laminate.ply.e1", minimum=0, exclusive_min=True),
        e2=number(ply.get("e2", 40.0), "laminate.ply.e2", minimum=0, exclusive_min=True),
        nu12=number(ply.get("nu12", 0.3), "laminate.ply.nu12"),
        g12=number(ply.get("g12", 20.0), "laminate.ply.g12", minimum=0, exclusive_min=True),
        bond_stiffness=number(lam.get("bond_stiffness", 1000.0),
                              "laminate.bond_stiffness", minimum=0),
        bending_stiffness=number(lam.get("bending_stiffness", STOCK_BENDING),
                                 "laminate.bending_stiffness", minimum=0,
                                 exclusive_min=True),
        density=number(lam.get("density", 0.2), "laminate.density", minimum=0,
                       exclusive_min=True),
        mesh_n=number(drape.get("mesh_n", 65), "drape.mesh_n", minimum=5,
                      maximum=513, integer=True),
        side_m=number(drape.get("side_m", 1.0), "drape.side_m", minimum=0,
                      exclusive_min=True),
        pin_height_m=number(drape.get("pin_height_m", 0.8), "drape.pin_height_m"),
        duration_s=number(drape.get("duration_s", 10.0), "drape.duration_s",
                          minimum=0, exclusive_min=True, maximum=120.0),
        polish=polish,
        switch_time_s=number(solver.get("switch_time_s", 2.0), "solver.switch_time_s",
                             minimum=0, exclusive_min=True),
        stability_probe=probe,
    )
    if "iterations" in solver:
        spec.iterations = number(solver["iterations"], "solver.iterations",
                                 minimum=1, maximum=500, integer=True)
    return spec


def load_spec(path) -> LaminateSpec:
    raw = load_yaml(path)
    return spec_from_dict(raw, default_name=Path(path).stem)
