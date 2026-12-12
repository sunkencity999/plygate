"""PlyGate config: readable YAML in, validated LaminateSpec out.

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

YAML 1.1 trap (from the experiment series): `5e-4` parses as a STRING;
scientific notation needs the decimal point (`5.0e-4`).  PlyGate coerces
numeric fields explicitly so both spellings work.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

STOCK_BENDING = 5.0e-4  # the experiment series' stock hinge edge_ke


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

    @property
    def anisotropy_ratio(self) -> float:
        lo = min(self.e1, self.e2)
        return float("inf") if lo <= 0 else max(self.e1, self.e2) / lo

    def to_dict(self):
        return asdict(self)


def _num(x):
    return float(x) if isinstance(x, str) else x


def load_spec(path) -> LaminateSpec:
    raw = yaml.safe_load(Path(path).read_text())
    lam = raw.get("laminate", {})
    drape = raw.get("drape", {})
    solver = raw.get("solver", {})
    ply = lam.get("ply", {})

    spec = LaminateSpec(
        name=str(raw.get("name", Path(path).stem)),
        plies=int(lam.get("plies", 2)),
        angles_deg=[float(a) for a in lam.get("angles_deg", [0.0, 90.0])],
        e1=_num(ply.get("e1", 200.0)),
        e2=_num(ply.get("e2", 40.0)),
        nu12=_num(ply.get("nu12", 0.3)),
        g12=_num(ply.get("g12", 20.0)),
        bond_stiffness=_num(lam.get("bond_stiffness", 1000.0)),
        bending_stiffness=_num(lam.get("bending_stiffness", STOCK_BENDING)),
        density=_num(lam.get("density", 0.2)),
        mesh_n=int(drape.get("mesh_n", 65)),
        side_m=_num(drape.get("side_m", 1.0)),
        pin_height_m=_num(drape.get("pin_height_m", 0.8)),
        duration_s=_num(drape.get("duration_s", 10.0)),
        polish=str(solver.get("polish", "qs-lbfgs")),
        switch_time_s=_num(solver.get("switch_time_s", 2.0)),
    )
    if "iterations" in solver:
        spec.iterations = int(solver["iterations"])
    if spec.plies == 1 and len(spec.angles_deg) < 1:
        raise ValueError("plies: 1 requires one entry in angles_deg")
    if spec.plies == 2 and len(spec.angles_deg) != 2:
        raise ValueError("plies: 2 requires exactly two entries in angles_deg")
    if spec.polish not in ("qs-lbfgs", "none"):
        raise ValueError(f"solver.polish must be 'qs-lbfgs' or 'none', got {spec.polish!r}")
    return spec
