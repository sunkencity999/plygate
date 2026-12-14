"""Benchmark definitions: published numbers and the PlyGate calculation of each.

Three categories:

  published   A textbook, benchmark-standard or agency analysis result that the
              same theory should reproduce.  A miss beyond the tolerance fails
              `plygate validate`.
  measured    Laboratory test results (NASA, NCAMP/FAA programs).  These show
              how far thin-laminate theory is from physical panels; the
              tolerance is a regression band around the observed difference.
  limit       Three-dimensional or shear-deformable reference solutions for
              cases outside thin-plate theory.  Reported for information: they
              are where the envelope thresholds come from.

Every reference value below was read in the cited public document.  Numbers
are quoted in the document's own units; conversions are done in code.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from ..laminate import buckling as bk
from ..laminate import clt
from ..laminate import failure as fl
from ..laminate.layup import parse_layup

PSI = 6894.757
KSI = 6.894757e6
MSI = 6.894757e9
INCH = 0.0254
LBF = 4.4482216


@dataclass
class Row:
    quantity: str
    reference: float
    computed: float
    unit: str = ""
    tol_pct: float = None          # None -> information only
    kind: str = "match"            # match | below (computed must not exceed reference) | info
    note: str = ""

    @property
    def deviation_pct(self):
        if self.reference == 0:
            return 0.0 if self.computed == 0 else math.inf
        return 100.0 * (self.computed / self.reference - 1.0)

    @property
    def status(self):
        if self.kind == "info" or (self.kind == "match" and self.tol_pct is None):
            return "info"
        if self.kind == "below":
            return "pass" if self.computed <= self.reference * (1.0 + 1e-9) else "fail"
        return "pass" if abs(self.deviation_pct) <= self.tol_pct else "fail"

    def to_dict(self):
        return {"quantity": self.quantity, "reference": self.reference,
                "computed": self.computed, "unit": self.unit,
                "deviation_pct": round(self.deviation_pct, 3),
                "tolerance_pct": self.tol_pct, "kind": self.kind,
                "status": self.status, "note": self.note}


@dataclass
class Benchmark:
    id: str
    title: str
    category: str
    source: str
    url: str
    setup: str
    rows: list = field(default_factory=list)
    notes: str = ""

    def to_dict(self):
        rows = [r.to_dict() for r in self.rows]
        checked = [r for r in rows if r["status"] != "info"]
        devs = [abs(r["deviation_pct"]) for r in rows if math.isfinite(r["deviation_pct"])]
        return {"id": self.id, "title": self.title, "category": self.category,
                "source": self.source, "url": self.url, "setup": self.setup,
                "notes": self.notes, "rows": rows,
                "checked": len(checked),
                "passed": sum(r["status"] == "pass" for r in checked),
                "max_abs_deviation_pct": round(max(devs), 3) if devs else None,
                "status": ("fail" if any(r["status"] == "fail" for r in rows) else
                           "pass" if checked else "info")}


# ---- helpers -----------------------------------------------------------------
def _lam(layup, t, e1, e2, g12, nu12):
    angles = layup if isinstance(layup, list) else parse_layup(layup)
    return [clt.Ply(float(a), t, e1, e2, g12, nu12) for a in angles]


def _ex(plies):
    A, B, D = clt.abd(plies)
    return clt.engineering_constants(A, B, D, sum(p.thickness for p in plies))["Ex"]


def _navier(plies, a, b, q0, uniform_terms=0):
    """Centre deflection and centre curvature amplitudes of a simply supported,
    specially orthotropic plate (Navier solution).  Sinusoidal load unless
    `uniform_terms` > 0, which sums the double series for uniform pressure."""
    D = clt.abd(plies)[2]
    terms = ([(1, 1, q0)] if not uniform_terms else
             [(m, n, 16.0 * q0 / (math.pi ** 2 * m * n))
              for m in range(1, uniform_terms + 1, 2) for n in range(1, uniform_terms + 1, 2)])
    w = kx = ky = kxy = 0.0
    for m, n, q in terms:
        al, be = m * math.pi / a, n * math.pi / b
        amp = q / (D[0, 0] * al ** 4 + 2 * (D[0, 1] + 2 * D[2, 2]) * al ** 2 * be ** 2
                   + D[1, 1] * be ** 4)
        sign = math.sin(m * math.pi / 2) * math.sin(n * math.pi / 2)
        w += amp * sign
        kx += amp * al ** 2 * sign
        ky += amp * be ** 2 * sign
        kxy += 2.0 * amp * al * be          # magnitude at the plate corner
    return w, kx, ky, kxy


def _first_failure(plies, strengths, n_unit):
    """Laminate stress (Pa) at first-ply failure by each criterion, and at
    first fiber failure, for a load direction n_unit (N/m per unit)."""
    A, B, D = clt.abd(plies)
    h = sum(p.thickness for p in plies)
    eps0, kappa = clt.midplane_response(A, B, D, np.asarray(n_unit, float) * h, np.zeros(3))
    states = clt.ply_states(plies, eps0, kappa)
    out = {c: min(fl.strength_ratio(c, s, strengths, plies[s["ply"] - 1])[0] for s in states)
           for c in fl.CRITERIA}
    fiber = math.inf
    for s in states:
        s1 = float(s["stress_12"][0])
        if s1 > 0:
            fiber = min(fiber, strengths.xt / s1)
        elif s1 < 0:
            fiber = min(fiber, strengths.xc / -s1)
    out["fiber"] = fiber
    return out


# ---- published: textbook laminate analysis ------------------------------------------
KAW = ("Kaw, Mechanics of Composite Materials, 2nd ed. (CRC, 2006)")
KAW_MAT = dict(e1=181e9, e2=10.3e9, g12=7.17e9, nu12=0.28)


def kaw_abd():
    plies = _lam([0, 30, -45], 5e-3, **KAW_MAT)
    A, B, D = clt.abd(plies)
    ref = {
        "A": ([1.739e9, 3.884e8, 5.663e7, 4.533e8, -1.141e8, 4.525e8], A, "Pa·m"),
        "B": ([-3.129e6, 9.855e5, -1.072e6, 1.158e6, -1.072e6, 9.855e5], B, "Pa·m²"),
        "D": ([3.343e4, 6.461e3, -5.240e3, 9.320e3, -5.596e3, 7.663e3], D, "Pa·m³"),
    }
    idx = [(0, 0, "11"), (0, 1, "12"), (0, 2, "16"), (1, 1, "22"), (1, 2, "26"), (2, 2, "66")]
    rows = []
    for name, (vals, mat, unit) in ref.items():
        for (i, j, lab), v in zip(idx, vals):
            rows.append(Row(f"{name}{lab}", v, float(mat[i, j]), unit, 0.1))
    return Benchmark(
        "kaw-abd", "Stiffness matrices of an unsymmetric [0/30/-45] laminate", "published",
        f"{KAW}, Example 4.2", "https://www.routledge.com/9780849313431",
        "Three 5 mm graphite/epoxy plies (E1 181 GPa, E2 10.3 GPa, G12 7.17 GPa, "
        "ν12 0.28). All 18 independent terms of A, B and D.",
        rows,
        "The book prints B16 and B26 as -1.972e6 in one place and -1.072e6 in another; "
        "-1.072e6 is the consistent value and is used here.")


def kaw_response():
    plies = _lam([0, 30, -45], 5e-3, **KAW_MAT)
    A, B, D = clt.abd(plies)
    eps0, kappa = clt.midplane_response(A, B, D, np.array([1000.0, 1000.0, 0.0]), np.zeros(3))
    st = clt.ply_states(plies, eps0, kappa)   # [ply1 bottom, ply1 top, ply2 bottom, ...]
    rows = [Row(n, r, float(v), u, 0.2) for n, r, v, u in (
        ("midplane strain εx", 3.123e-7, eps0[0], ""),
        ("midplane strain εy", 3.492e-6, eps0[1], ""),
        ("midplane strain γxy", -7.598e-7, eps0[2], ""),
        ("curvature κx", 2.971e-5, kappa[0], "1/m"),
        ("curvature κy", -3.285e-4, kappa[1], "1/m"),
        ("curvature κxy", 4.101e-4, kappa[2], "1/m"),
    )]
    # The book's "top" of a ply is the surface nearer z = -h/2 (PlyGate's "bottom").
    table = [
        ("0° ply, z = -7.5 mm", st[0]["stress_xy"], (3.351e4, 6.188e4, -2.750e4), "σx σy τxy"),
        ("30° ply, z = -2.5 mm", st[2]["stress_12"], (9.973e4, 4.348e4, 1.890e4), "σ1 σ2 τ12"),
        ("-45° ply, z = +2.5 mm", st[4]["stress_12"], (2.586e5, 2.123e4, -1.638e4), "σ1 σ2 τ12"),
        ("-45° ply, z = +7.5 mm", st[5]["stress_12"], (-6.285e4, 1.898e4, -3.533e3), "σ1 σ2 τ12"),
    ]
    for where, got, ref, names in table:
        for name, g, r in zip(names.split(), got, ref):
            rows.append(Row(f"{name} in {where}", r, float(g), "Pa", 0.2))
    return Benchmark(
        "kaw-response", "Strains, curvatures and ply stresses under Nx = Ny = 1000 N/m",
        "published", f"{KAW}, Example 4.3 and Tables 4.1-4.4",
        "https://www.routledge.com/9780849313431",
        "The same [0/30/-45] laminate under biaxial tension. Midplane strains, "
        "curvatures and ply stresses in laminate and material axes.", rows)


def kaw_failure():
    ply = _lam([60], 1e-3, **KAW_MAT)
    strengths = fl.Strengths(1500e6, 1500e6, 40e6, 246e6, 68e6)
    # applied stress (2, -3, 4) MPa per unit S -> strength ratio is S in MPa
    res = _first_failure(ply, strengths, [2e6, -3e6, 4e6])
    rows = [
        Row("maximum stress: S at failure", 16.33, res["max_stress"], "MPa", 0.1),
        Row("maximum strain: S at failure", 16.33, res["max_strain"], "MPa", 0.1),
        Row("Tsai-Hill with strengths chosen by stress sign: S at failure", 16.06,
            res["tsai_hill"], "MPa", 0.1,
            note="the book calls this the modified Tsai-Hill theory"),
        Row("Tsai-Wu (F12 = -0.5·sqrt(F11·F22)): S at failure", 22.39, res["tsai_wu"],
            "MPa", 0.1),
    ]
    return Benchmark(
        "kaw-failure", "Four failure theories on a 60° lamina under combined stress",
        "published", f"{KAW}, Examples 2.13, 2.17, 2.18, 2.19",
        "https://www.routledge.com/9780849313431",
        "One graphite/epoxy ply at 60° under σx = 2S, σy = -3S, τxy = 4S. Strengths "
        "1500/1500/40/246/68 MPa. The largest S before failure by each theory.", rows)


def nafems_strength():
    plies = _lam([90, -45, 45, 0], 0.05e-3, 207e9, 7.6e9, 5e9, 0.3)
    strengths = fl.Strengths(500e6, 350e6, 5e6, 75e6, 35e6)
    A, B, D = clt.abd(plies)
    eps0, kappa = clt.midplane_response(A, B, D, np.array([1500.0, 0, 0]), np.zeros(3))
    st = clt.ply_states(plies, eps0, kappa)
    rows = [Row(n, r, float(v), "", 0.1) for n, r, v in (
        ("midplane strain εx", 3.176e-4, eps0[0]),
        ("midplane strain εy", -1.447e-4, eps0[1]),
        ("midplane strain γxy", 1.108e-4, eps0[2]))]
    tsai_wu = (1.1223, 2.53671, 14.304, 31.879)
    hill = (1.1325, 2.4748, 15.157, 27.124)
    for i in range(4):
        mid = (st[2 * i]["stress_12"] + st[2 * i + 1]["stress_12"]) / 2.0
        ang = plies[i].angle_deg
        rows.append(Row(f"Tsai-Wu reserve factor, ply {i + 1} ({ang:g}°)", tsai_wu[i],
                        fl.tsai_wu(mid, strengths)[0], "", 0.1))
        last = i == 3
        rows.append(Row(
            f"Tsai-Hill reserve factor, ply {i + 1} ({ang:g}°)", hill[i],
            fl.tsai_hill(mid, strengths)[0], "", None if last else 0.1,
            kind="info" if last else "match",
            note=("convention difference: for mixed-sign stresses the reference uses "
                  "the compressive strength in the σ1·σ2 term; PlyGate uses the "
                  "strength matching the sign of σ1") if last else ""))
    return Benchmark(
        "nafems-strength", "NAFEMS laminated-shell strength benchmark (reserve factors)",
        "published",
        "Hopkins, NAFEMS composite benchmarks; theory values as tabulated in the Altair "
        "OptiStruct verification manual, problem OS-V: 0531",
        "https://www.help.altair.com/2021/hwsolvers/os/topics/solvers/os/"
        "nafems_laminated_shell_strength_analysis_mechanical_load_1_r.htm",
        "Unsymmetric [90/-45/45/0] laminate, 0.05 mm plies (E1 207 GPa, E2 7.6 GPa, "
        "G12 5.0 GPa, ν12 0.3; strengths 500/350/5/75/35 MPa) under Nx = 1500 N/m. "
        "Reserve factors at ply mid-thickness.", rows)


def navier_bending():
    rows = []
    mat = dict(e1=25.0, e2=1.0, g12=0.5, nu12=0.25)
    q = clt.reduced_stiffness(**mat)
    a = 100.0
    for name, angles, z_y, sy_ref in (("[0/90/0]", [0, 90, 0], 1 / 6, None),
                                      ("[0/90/90/0]", [0, 90, 90, 0], 1 / 4, 0.2694)):
        plies = _lam(angles, 1.0 / len(angles), **mat)
        w, kx, ky, kxy = _navier(plies, a, a, 1.0)
        rows.append(Row(f"{name}: centre deflection 100·w·E2·h³/(q·a⁴)", 0.4313,
                        100.0 * w / a ** 4, "", 0.05))
        rows.append(Row(f"{name}: σx at the surface, ·h²/(q·a²)", 0.5387,
                        (q[0, 0] * kx + q[0, 1] * ky) * 0.5 / a ** 2, "", 0.05))
        if sy_ref:
            rows.append(Row(f"{name}: σy in the 90° ply at z = h/4", sy_ref,
                            (q[0, 0] * ky + q[0, 1] * kx) * z_y / a ** 2, "", 0.05))
            rows.append(Row(f"{name}: τxy at the corner, surface", 0.0213,
                            q[2, 2] * kxy * 0.5 / a ** 2, "", 0.2))
    return Benchmark(
        "plate-bending", "Cross-ply plates under sinusoidal pressure (classical plate theory)",
        "published",
        "Classical-plate-theory values of Reddy, as tabulated in Phan, 'Linear Analysis of "
        "Laminated Composite Plates Using a Higher-Order Shear Deformation Theory', MS "
        "thesis, Virginia Tech (1984), Tables 1-2; and in Bacciocchi & Tarantino, "
        "Materials 14 (2021), Table 1",
        "https://vtechworks.lib.vt.edu/items/c5f52f4d-f943-48a1-99c1-cc9897ce28f0",
        "Simply supported square plates, E1/E2 = 25, G12/E2 = 0.5, ν12 = 0.25, "
        "load q·sin(πx/a)·sin(πy/a). Checks the bending stiffness D and stress "
        "recovery through the thickness.", rows)


def ansys_vm82():
    plies = _lam([0, 90, 90, 0], 0.025, 25e6, 1e6, 0.5e6, 0.25)
    w = _navier(plies, 10.0, 10.0, 1.0, uniform_terms=199)[0]
    return Benchmark(
        "vm82", "Simply supported cross-ply plate under uniform pressure", "published",
        "Ansys Mechanical APDL Verification Manual, VM82 (reference: Reddy, ASCE J. Eng. "
        "Mech. 110(5), 1984)",
        "https://ansyshelp.ansys.com/public/views/secured/corp/v252/en/ans_vm/Hlp_V_VM82.html",
        "[0/90/90/0] square plate, a = 10 m, h = 0.1 m (span/thickness 100), pressure "
        "1 N/m². The target is a shear-deformable result; thin-plate theory should "
        "sit just below it.",
        [Row("centre deflection", 0.0683, w, "m", 1.0)])


def nafems_strip():
    t = [0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1]
    plies = [clt.Ply(a, ti * 1e-3, 100e9, 5e9, 3e9, 0.4)
             for a, ti in zip([0, 90, 0, 90, 0, 90, 0], t)]
    D = clt.abd(plies)[2]
    d = np.linalg.inv(D)
    load, span = 10e3, 0.030                    # N per metre of width; m
    moment = load * span / 4.0
    q = clt.reduced_stiffness(100e9, 5e9, 3e9, 0.4)
    kx, ky = d[0, 0] * moment, d[0, 1] * moment
    sigma = (q[0, 0] * kx + q[0, 1] * ky) * 0.5e-3
    defl = load * span ** 3 * d[0, 0] / 48.0
    return Benchmark(
        "nafems-r0031-1", "NAFEMS R0031/1: laminated strip in three-point bending",
        "published",
        "NAFEMS R0031 test 1; target values as tabulated in the Abaqus Benchmarks Guide "
        "4.9.1 and the Altair OptiStruct verification manual OS-V: 0500",
        "https://www.help.altair.com/2021/hwsolvers/os/topics/solvers/os/"
        "nafems_composites_laminated_strip_r.htm",
        "Seven-ply 0/90 strip, 1 mm thick, 30 mm span, line load 10 N/mm at midspan "
        "(E1 100 GPa, E2 5 GPa, ν12 0.4). The targets come from a 3-D solution.",
        [Row("bending stress σ11 at the bottom surface, midspan", 684.0, sigma / 1e6,
             "MPa", 0.5),
         Row("midspan deflection", 1.06, defl * 1e3, "mm", None, kind="info",
             note="the target includes transverse-shear deflection, which thin-laminate "
                  "theory leaves out (span/thickness is 30)")],
        "The benchmark's third target, interlaminar shear stress, is outside what "
        "PlyGate computes.")


# ---- published: buckling ---------------------------------------------------------------
PHAN = ("Phan, 'Linear Analysis of Laminated Composite Plates Using a Higher-Order Shear "
        "Deformation Theory', MS thesis (advisor J. N. Reddy), Virginia Tech (1984)")
PHAN_URL = "https://vtechworks.lib.vt.edu/items/c5f52f4d-f943-48a1-99c1-cc9897ce28f0"


def _nd_buckling(plies, reduced=False):
    A, B, D = clt.abd(plies)
    if reduced:
        D = D - B @ np.linalg.solve(A, B)
    a = 100.0 * sum(p.thickness for p in plies)
    h = sum(p.thickness for p in plies)
    return bk.buckling_factor(D, a, a, nx=-1.0) * a * a / (plies[0].e2 * h ** 3)


def buckling_crossply():
    rows = []
    for ratio, ref in ((3, 5.754), (10, 11.492), (20, 19.712), (30, 27.936), (40, 36.160)):
        plies = _lam([0, 90, 90, 0], 0.25, float(ratio), 1.0, 0.6, 0.25)
        rows.append(Row(f"E1/E2 = {ratio}: Ncr·a²/(E2·h³)", ref, _nd_buckling(plies), "", 0.05))
    return Benchmark(
        "buckling-crossply", "Uniaxial buckling of a simply supported [0/90/90/0] plate",
        "published", f"{PHAN}, Tables 14-15 (classical plate theory column)", PHAN_URL,
        "Square plate, G12/E2 = 0.6, ν12 = 0.25, five modulus ratios. NASA TN D-8044 "
        "(Noor & Mathers, 1975) prints the same classical value, 36.1597, for "
        "E1/E2 = 40.", rows)


def buckling_angleply():
    rows = []
    table = {5: (32.220, 36.563), 30: (20.543, 55.350), 45: (21.709, 62.455)}
    for theta, refs in table.items():
        for n, ref in zip((2, 6), refs):
            angles = [theta if i % 2 == 0 else -theta for i in range(n)]
            plies = _lam(angles, 1.0 / n, 40.0, 1.0, 0.6, 0.25)
            rows.append(Row(f"θ = {theta}°, {n} layers: Ncr·a²/(E2·h³)", ref,
                            _nd_buckling(plies, reduced=True), "", 12.0, kind="below"))
    return Benchmark(
        "buckling-unsymmetric",
        "Unsymmetric (antisymmetric angle-ply) laminates: the reduced-stiffness approximation",
        "published", f"{PHAN}, Table 16 (classical plate theory row)", PHAN_URL,
        "Square simply supported [θ/-θ/...] plates, E1/E2 = 40. These laminates couple "
        "bending and stretching. PlyGate handles any unsymmetric laminate with the "
        "reduced bending stiffness D - B·A⁻¹·B; the published values are the exact "
        "solution. The check is that the approximation never exceeds the exact value.",
        rows,
        "The approximation is essentially exact for six layers and conservative by up "
        "to 12% for two layers, where the coupling is strongest. PlyGate still marks "
        "every unsymmetric laminate MARGINAL.")


def buckling_shear():
    table = {
        0.2: {1.0: 26.28, 0.8: 21.43, 0.6: 17.33, 0.5: 15.36, 0.4: 13.77, 0.2: 11.55},
        0.4: {1.0: 15.78, 0.8: 12.98, 0.6: 10.86, 0.5: 9.93, 0.4: 9.29, 0.2: 8.21},
        1.0: {1.0: 9.31, 0.8: 7.68, 0.6: 6.91, 0.4: 6.22, 0.2: 5.49},
        2.5: {1.0: 6.65, 0.8: 5.66, 0.6: 5.32, 0.4: 4.77, 0.2: 4.32},
        5.0: {1.0: 5.74, 0.8: 4.94, 0.6: 4.78, 0.4: 4.27, 0.2: 3.90},
    }
    rows = []
    for theta, row in table.items():
        for bpar, ref in row.items():
            d22, a, b = 1.0, 1.0, 1.0
            d11 = (bpar * a / b) ** 4 * d22
            d3 = math.sqrt(d11 * d22) / theta
            D = np.array([[d11, d3 / 3, 0], [d3 / 3, d22, 0], [0, 0, d3 / 3]])
            lam = bk.buckling_factor(D, a, b, nxy=1.0, terms=(24, 24))
            ks = lam * b * b / (math.pi ** 2 * (d11 * d22 ** 3) ** 0.25)
            rows.append(Row(f"Θ = {theta:g}, B = {bpar:g}: shear coefficient ks", ref, ks,
                            "", 3.5))
    return Benchmark(
        "buckling-shear", "Shear buckling of simply supported orthotropic panels",
        "published",
        "Housner & Stein, 'Numerical Analysis and Parametric Studies of the Buckling of "
        "Composite Orthotropic Compression and Shear Panels', NASA TN D-7996 (1975), Table 1",
        "https://ntrs.nasa.gov/citations/19750025358",
        "Shear buckling coefficient ks = Nxy·b²/(π²·(D11·D22³)^¼) over a grid of the "
        "stiffness parameter Θ = sqrt(D11·D22)/(D12 + 2·D66) and the aspect parameter "
        "B = (b/a)·(D11/D22)^¼. Θ = 1, B = 1 is the isotropic square plate.",
        rows,
        "The NASA values are finite-difference results quoted to three figures; the "
        "isotropic square entry (9.31) sits 0.15% under the converged series value "
        "(9.325). PlyGate's series converges from above, so where it falls below the "
        "table the difference is the table's discretisation error.")


# ---- NASA TP-3007: analysis and tests on the same plates ----------------------------------
NEMETH = ("Nemeth, 'Buckling and Postbuckling Behavior of Compression-Loaded Isotropic and "
          "Laminated-Composite Square Plates With Central Circular Cutouts', NASA TP-3007 "
          "(1990)")
NEMETH_URL = "https://ntrs.nasa.gov/citations/19900016761"
NEMETH_CASES = [   # layup, nominal thickness (in), NASA analysis (lb), test (lb), specimen
    ("[0_10]s", 0.1100, 9272, 9256, "B1"),
    ("[90_10]s", 0.1100, 2473, 2292, "C1"),
    ("[(0/90)5]s", 0.1100, 6544, 6950, "D1"),
    ("[(±30)6]s", 0.1176, 9898, 10105, "E1"),
    ("[(±45)6]s", 0.1300, 10962, 9651, "F1"),
    ("[(±60)6]s", 0.1176, 5944, 5790, "G1"),
]


def _nemeth_load(layup, thickness_in, edges="clamped_x_ends"):
    angles = parse_layup(layup)
    t = thickness_in * INCH / len(angles)
    plies = [clt.Ply(a, t, 18.5e6 * PSI, 1.6e6 * PSI, 0.832e6 * PSI, 0.35) for a in angles]
    D = clt.abd(plies)[2]
    side = 9.5 * INCH
    return bk.buckling_factor(D, side, side, nx=-1.0, edges=edges, terms=(16, 16)) * side / LBF


def nemeth_analysis():
    rows = [Row(f"{layup}: buckling load", ana, _nemeth_load(layup, h), "lb", 1.0)
            for layup, h, ana, _, _ in NEMETH_CASES]
    return Benchmark(
        "nasa-tp3007-analysis", "NASA buckling analysis of six AS4/3502 laminates",
        "published", f"{NEMETH}, Table 8", NEMETH_URL,
        "9.5 in square plates, loaded edges clamped, unloaded edges simply supported, "
        "uniaxial compression (E1 18.5 Msi, E2 1.6 Msi, G12 0.832 Msi, ν12 0.35). "
        "NASA's own buckling-program predictions for the plates it then tested.",
        rows,
        "PlyGate is 0.3 to 0.5% under NASA's figures for the three angle-ply laminates "
        "because it keeps the bend-twist stiffnesses D16 and D26; with those set to "
        "zero the two analyses agree to 4 figures.")


def nemeth_tests():
    rows = [Row(f"{layup} (specimen {spec}): buckling load", test, _nemeth_load(layup, h),
                "lb", 15.0,
                note="test value estimated from out-of-plane displacements" if spec == "F1" else "")
            for layup, h, _, test, spec in NEMETH_CASES]
    rows += [Row(f"{layup}: with all edges simply supported instead", test,
                 _nemeth_load(layup, h, edges="simply_supported"), "lb", None, kind="info",
                 note="the default edge assumption, shown to make its conservatism visible")
             for layup, h, _, test, spec in NEMETH_CASES]
    return Benchmark(
        "nasa-tp3007-tests", "Measured buckling loads of six AS4/3502 plates (NASA Langley)",
        "measured", f"{NEMETH}, Tables 2-7 (plates without cutouts)", NEMETH_URL,
        "The same plates, tested in compression with clamped loaded ends and "
        "knife-edge side supports. One specimen per laminate.",
        rows,
        "Predicted minus measured ranges from -6% to +13%; NASA attributes its own "
        "similar differences to imperfect clamping and knife-edge supports. The "
        "second group of rows shows the same panels with PlyGate's default "
        "simply-supported edges: 11 to 69% below the test, which is the price of "
        "not knowing the real edge restraint.")


# ---- measured: laminate stiffness ----------------------------------------------------------
def garber_moduli():
    mat = dict(e1=129.4e9, e2=10.85e9, g12=5.65e9, nu12=0.3118)
    cases = [("[45/0/-45/90]s", 48.97, 51.36), ("[45/90/-45/0]s", 52.05, 51.36),
             ("[0/90]2s", 72.45, 70.54), ("[±45]2s", 19.88, 19.61),
             ("[0/45/0/-45]s", 76.25, 75.29), ("[0_2/45/0_2/-45/0_2]s", 105.4, 102.8)]
    rows = []
    for layup, measured, analysis in cases:
        ex = _ex(_lam(layup, 0.14e-3, **mat)) / 1e9
        rows.append(Row(f"{layup}: Ex, measured", measured, ex, "GPa", 6.0))
    for layup, measured, analysis in cases:
        ex = _ex(_lam(layup, 0.14e-3, **mat)) / 1e9
        rows.append(Row(f"{layup}: Ex, the report's own laminate analysis", analysis, ex,
                        "GPa", 0.1))
    return Benchmark(
        "nasa-cr3592-moduli", "Measured tensile modulus of six T300/5208 laminates",
        "measured",
        "Garber, 'Tensile Stress-Strain Behavior of Graphite/Epoxy Laminates', NASA "
        "CR-3592 (1982), Table V",
        "https://ntrs.nasa.gov/citations/19820022692",
        "Room-temperature tension coupons, four replicates per laminate. Lamina "
        "constants measured on the same lot (E1 129.4 GPa, E2 10.85 GPa, G12 5.65 GPa, "
        "ν12 0.3118).", rows,
        "Predicted minus measured: -2.5% to +4.9%. PlyGate also reproduces the "
        "report's own laminate-analysis column.")


NCAMP = ("NCAMP NCP-RP-2009-028 Rev B (2019), Hexcel 8552 IM7 unidirectional prepreg "
         "statistical analysis report (approved for public release)")
NCAMP_URL = ("https://www.wichita.edu/industry_and_defense/NIAR/Documents/"
             "NCP-RP-2009-028-Rev-B-HEXCEL-8552-IM7-Uni-SAR-4-16-2019.pdf")
NCAMP_T = 0.0072 * INCH
NCAMP_LAM = {"quasi-isotropic (25/50/25)": ("[45/0/-45/90]2s", "[45/0/-45/90]2s"),
             "soft (10/80/10)": ("[45/-45/0/45/-45/90/45/-45/45/-45]s",) * 2,
             "hard (50/40/10)": ("[0/45/0/90/0/-45/0/45/0/-45]s",
                                 "[45/0/90/0/-45/0/45/0/-45/0]s")}


def ncamp_moduli():
    tension = dict(e1=22.99 * MSI, e2=1.30 * MSI, g12=0.68 * MSI, nu12=0.316)
    compression = dict(tension, e1=20.04 * MSI)
    measured = {"quasi-isotropic (25/50/25)": (8.39, 7.86), "soft (10/80/10)": (5.22, 4.90),
                "hard (50/40/10)": (13.15, 11.90)}
    rows = []
    for name, (lay_t, lay_c) in NCAMP_LAM.items():
        mt, mc = measured[name]
        rows.append(Row(f"{name}: tension modulus", mt * MSI / 1e9,
                        _ex(_lam(lay_t, NCAMP_T, **tension)) / 1e9, "GPa", 6.0))
        rows.append(Row(f"{name}: compression modulus (with E1 in compression)",
                        mc * MSI / 1e9, _ex(_lam(lay_c, NCAMP_T, **compression)) / 1e9,
                        "GPa", 6.0))
    return Benchmark(
        "ncamp-im7-8552-moduli", "Measured modulus of three IM7/8552 laminates (NCAMP)",
        "measured", f"{NCAMP}; laminate definitions from NCAMP CAM-RP-2009-015 Rev A", NCAMP_URL,
        "Unnotched tension (ASTM D3039) and compression (ASTM D6641) coupons, room "
        "temperature dry, multi-batch means. Lamina constants from the same program.",
        rows,
        "Fiber-direction modulus is about 13% lower in compression than in tension "
        "for this material (20.04 against 22.99 Msi). Thin-laminate theory takes one "
        "value, so a compression-critical screen should use the compression modulus.")


def ncamp_environment():
    """The library's cold-dry and hot-wet property sets against laminate tests."""
    from ..laminate.materials import resolve
    mat = resolve("IM7/8552")
    names = list(NCAMP_LAM)
    modulus_t = {"CTD": (8.35, 5.52, 13.11), "ETW": (7.99, 4.47, 13.14)}      # Msi
    modulus_c = {"ETW": (7.13, 4.10, 11.77)}
    e1c = {"ETW": 20.37 * MSI}
    unt = {"CTD": (99.35, 70.22, 174.18), "ETW": (112.46, 54.17, 187.43)}     # ksi
    unc = {"ETW": (57.68, 40.61, 79.42)}
    oht = {"RTD": (59.00, 43.65, 86.59), "ETW": (66.97, 38.39, 114.86)}
    ohc = {"RTD": (49.37, 38.80, 63.24), "ETW": (35.52, 25.76, 46.42)}
    ohc_layups = {"quasi-isotropic (25/50/25)": "[45/0/-45/90]3s",
                  "soft (10/80/10)": NCAMP_LAM["soft (10/80/10)"][0],
                  "hard (50/40/10)": NCAMP_LAM["hard (50/40/10)"][0]}
    labels = {"CTD": "cold dry (-65 F)", "RTD": "room temperature dry",
              "ETW": "hot wet (250 F)"}
    rows = []

    def plies(layup, c, e1=None):
        return _lam(layup, NCAMP_T, e1 or c.e1, c.e2, c.g12, c.nu12)

    def strengths(c):
        return fl.Strengths(c.xt, c.xc, c.yt, c.yc, c.s12)

    for cond in ("CTD", "ETW"):
        c = mat.at(cond)
        for i, name in enumerate(names):
            lay_t, lay_c = NCAMP_LAM[name]
            rows.append(Row(f"{labels[cond]}, {name}: tension modulus",
                            modulus_t[cond][i] * MSI / 1e9, _ex(plies(lay_t, c)) / 1e9,
                            "GPa", 8.0))
            if cond in modulus_c:
                rows.append(Row(f"{labels[cond]}, {name}: compression modulus "
                                f"(with E1 in compression)",
                                modulus_c[cond][i] * MSI / 1e9,
                                _ex(plies(lay_c, c, e1c[cond])) / 1e9, "GPa", 8.0))
    for cond in ("CTD", "ETW"):
        c = mat.at(cond)
        for i, name in enumerate(names):
            lay_t, lay_c = NCAMP_LAM[name]
            res = _first_failure(plies(lay_t, c), strengths(c), [1.0, 0, 0])
            rows.append(Row(f"{labels[cond]}, {name}: first-ply failure vs measured "
                            f"tension ultimate", unt[cond][i] * KSI / 1e6,
                            res["tsai_wu"] / 1e6, "MPa", None, kind="below"))
            if cond in unc:
                res = _first_failure(plies(lay_c, c), strengths(c), [-1.0, 0, 0])
                rows.append(Row(f"{labels[cond]}, {name}: first-ply failure vs measured "
                                f"compression strength", unc[cond][i] * KSI / 1e6,
                                res["tsai_wu"] / 1e6, "MPa", None, kind="info"))
    for cond in ("RTD", "ETW"):
        c = mat.at(cond)
        for i, name in enumerate(names):
            res = _first_failure(plies(NCAMP_LAM[name][0], c), strengths(c), [1.0, 0, 0])
            rows.append(Row(f"{labels[cond]}, {name}: first fiber failure of the "
                            f"UNNOTCHED laminate vs measured OPEN-HOLE tension strength",
                            oht[cond][i] * KSI / 1e6, res["fiber"] / 1e6, "MPa", None,
                            kind="info"))
            res = _first_failure(plies(ohc_layups[name], c), strengths(c), [-1.0, 0, 0])
            rows.append(Row(f"{labels[cond]}, {name}: first-ply failure of the "
                            f"UNNOTCHED laminate vs measured OPEN-HOLE compression strength",
                            ohc[cond][i] * KSI / 1e6, res["tsai_wu"] / 1e6, "MPa", None,
                            kind="info"))
    return Benchmark(
        "ncamp-im7-8552-environment",
        "Cold-dry and hot-wet laminates, and open-hole strength (NCAMP)", "measured",
        f"{NCAMP}, Tables 3-3 and 3-4; laminate definitions from NCAMP CAM-RP-2009-015 Rev A",
        NCAMP_URL,
        "The three NCAMP laminates tested at -65 F dry and at 250 F after moisture "
        "conditioning, analysed with the library's CTD and ETW property sets for "
        "IM7/8552 (lamina means from the same program). Open-hole coupons have a "
        "0.25 in hole in a 1.5 in width.",
        rows,
        "Stiffness: the condition property sets predict the measured laminate modulus "
        "within 7% cold and hot-wet. Strength without a hole: in tension, first-ply "
        "failure stays below the measured ultimate in every case; in hot-wet "
        "compression it exceeded the measured strength of two of the three laminates "
        "(by 11% and 15%), as it does at room temperature. Open hole: the strength "
        "check knows nothing about holes. The unnotched fiber-failure estimate is 1.4 "
        "to 2.4 times the measured open-hole tension strength, and unnotched first-ply "
        "failure is 1.0 to 2.0 times the measured open-hole compression strength. A "
        "laminate with fastener holes must be screened against notched design values: "
        "give the screen your program's design strain "
        "cutoffs (criteria.design_strain, or design_strain in the material data).")


# ---- published: thermal residual stress ----------------------------------------------------
def _thermal_state(plies, delta_t):
    """(N_T, M_T, eps0, kappa, ply states) of a free laminate after a temperature change."""
    A, B, D = clt.abd(plies)
    n_t, m_t = clt.thermal_resultants(plies, delta_t)
    eps0, kappa = clt.midplane_response(A, B, D, n_t, m_t)
    return n_t, m_t, eps0, kappa, clt.ply_states(plies, eps0, kappa, delta_t)


def thermal_nettles():
    props = dict(e1=20.01e6 * PSI, e2=1.301e6 * PSI, g12=1.001e6 * PSI, nu12=0.3,
                 alpha1=-0.072e-6, alpha2=32.4e-6)          # expansion per deg F
    t = 0.005 * INCH
    # the report's +45 ply is on top (z > 0); the first ply listed here is the bottom
    plies = [clt.Ply(a, t, **props) for a in (90.0, 0.0, 45.0)]
    n_t, m_t, eps0, kappa, states = _thermal_state(plies, -280.0)
    lbf_in = LBF / INCH
    rows = []
    for name, ref, got in (("N_T x", -112.6, n_t[0] / lbf_in), ("N_T y", -112.6, n_t[1] / lbf_in),
                           ("N_T xy", 21.91, n_t[2] / lbf_in)):
        rows.append(Row(f"thermal force resultant {name}", ref, got, "lb/in", 1.5))
    for name, ref, got in (("M_T x", 0.1093, m_t[0] / LBF), ("M_T y", -0.1084, m_t[1] / LBF),
                           ("M_T xy", 0.1095, m_t[2] / LBF)):
        rows.append(Row(f"thermal moment resultant {name}", ref, got, "lb", 1.5))
    for name, ref, got in (("εx", -0.0009731, eps0[0]), ("εy", -0.002794, eps0[1]),
                           ("γxy", 0.002383, eps0[2])):
        rows.append(Row(f"midplane strain {name}", ref * 1e6, got * 1e6, "microstrain", 1.5))
    for name, ref, got in (("κx", 0.1371, kappa[0] * INCH), ("κy", -0.4733, kappa[1] * INCH),
                           ("κxy", 0.6130, kappa[2] * INCH)):
        rows.append(Row(f"curvature {name}", ref, got, "1/in", 1.5))
    by = {(s_["ply"], s_["location"]): s_ for s_ in states}
    published = [  # (ply number bottom-up, location, label, component index, ksi)
        (3, "top", "top of the +45 ply: σx", 0, 11.80),
        (2, "top", "top of the 0 ply: σx", 0, -11.09),
        (2, "top", "top of the 0 ply: σy", 1, 6.41),
        (2, "bottom", "bottom of the 0 ply: σx", 0, -24.0),
        (2, "bottom", "bottom of the 0 ply: σy", 1, 9.24),
        (1, "top", "top of the 90 ply: σy", 1, -29.8),
        (1, "top", "top of the 90 ply: σx", 0, 9.51),
        (1, "bottom", "bottom of the 90 ply: σy", 1, 17.6),
        (1, "bottom", "bottom of the 90 ply: σx", 0, 9.55),
    ]
    for ply, loc, label, comp, ksi in published:
        rows.append(Row(f"residual stress, {label}", ksi,
                        float(by[(ply, loc)]["stress_xy"][comp]) / KSI, "ksi", 3.0))
    return Benchmark(
        "thermal-nettles-rp1351", "Cure residual stress in an unsymmetric laminate", "published",
        "Nettles, 'Basic Mechanics of Laminated Composite Plates', NASA RP-1351 (1994), "
        "Example 9, Eqs. E9.12 to E9.30 and the stress table on p. 86",
        "https://ntrs.nasa.gov/api/citations/19950009349/downloads/19950009349.pdf",
        "AS4/3501-6 [+45/0/90]T plate cured at 350 F and cooled to 70 F with no load: "
        "thermal resultants, the strains and curvatures of the free laminate, and ply "
        "stresses.",
        rows,
        "The report carries four significant figures through a hand inversion, so its "
        "strains differ from a double-precision solution by up to 1.2%; the tolerance "
        "allows for that. Stresses below 4 ksi are not compared, because the report's "
        "rounding is a large fraction of them.")


def thermal_tsai_hahn():
    materials = {  # name: (eL %, eT %, EL, ET, GLT in GN/m2, nuLT, Y, S in MN/m2)
        "boron/epoxy": (0.118, 0.451, 201.0, 21.7, 5.4, 0.17, 56.0, 62.3),
        "boron/polyimide": (0.081, 0.443, 222.0, 14.5, 7.7, 0.16, 10.8, 25.9),
        "glass/epoxy": (0.072, 0.530, 60.7, 24.8, 12.0, 0.23, 46.0, 45.0),
    }
    calculated = {  # -e0 %, -e90 %, -e45 %, transverse stress / Y, shear stress / S (45 ply)
        "boron/epoxy": (0.109, 0.259, 0.184, 0.99, 0.13),
        "boron/polyimide": (0.075, 0.186, 0.131, 4.09, 0.33),
        "glass/epoxy": (0.117, 0.361, 0.239, 1.39, 0.65),
    }
    measured = {"boron/epoxy": (0.123, 0.234, 0.171), "boron/polyimide": (0.100, 0.214, 0.163),
                "glass/epoxy": (0.105, 0.260, 0.182)}
    rows = []
    for name, (e_l, e_t, el, et, glt, nu, y, s_) in materials.items():
        # the free lamina strains on cooling are minus the tabulated curing strains
        plies = [clt.Ply(a, 0.125e-3, el * 1e9, et * 1e9, glt * 1e9, nu,
                         alpha1=-e_l / 100.0, alpha2=-e_t / 100.0)
                 for a in parse_layup("[0_2/45/-45]s")]
        _, _, eps0, _, states = _thermal_state(plies, 1.0)
        e0, e90 = -eps0[0] * 100.0, -eps0[1] * 100.0
        e45 = -(0.5 * (eps0[0] + eps0[1]) + 0.5 * eps0[2]) * 100.0
        ply45 = next(st for st in states if st["angle_deg"] == 45.0)
        ref = calculated[name]
        rows += [
            Row(f"{name}: laminate strain along 0°", ref[0], e0, "%", 1.0),
            Row(f"{name}: laminate strain along 90°", ref[1], e90, "%", 1.0),
            Row(f"{name}: laminate strain along 45°", ref[2], e45, "%", 1.0),
            Row(f"{name}: residual transverse stress in the 45° ply / transverse strength",
                ref[3], float(ply45["stress_12"][1]) / (y * 1e6), "", 1.0),
            Row(f"{name}: residual shear stress in the 45° ply / shear strength",
                ref[4], abs(float(ply45["stress_12"][2])) / (s_ * 1e6), "", 4.0),
        ]
        for label, got, meas in (("0°", e0, measured[name][0]), ("90°", e90, measured[name][1]),
                                 ("45°", e45, measured[name][2])):
            rows.append(Row(f"{name}: MEASURED laminate strain along {label}", meas, got, "%",
                            None, kind="info"))
    return Benchmark(
        "thermal-tsai-hahn", "Curing strains and residual stress in [0₂/±45]s laminates",
        "published",
        "Tsai & Hahn, Composite Materials Workbook, AFML-TR-78-33 (1978), Tables 63 to 65 "
        "(data of Daniel & Liber, NASA CR-134828)",
        "https://archive.org/details/DTIC_ADA058534",
        "Symmetric [0₂/±45] laminates of three material systems, free lamina curing "
        "strains imposed: laminate strains in three directions and the residual stress "
        "in the 45° ply as a fraction of the lamina strength. The table's calculated "
        "values are checked; its strain-gauge measurements are shown for information.",
        rows,
        "The workbook's graphite/epoxy and graphite/polyimide rows are left out: the "
        "printed results for those two do not follow from the printed inputs. Note the "
        "published ratios above 1: thin-laminate theory predicts that curing stress "
        "alone exceeds the transverse strength of these 1970s systems, and the "
        "measured strains are 10 to 30% away from the calculated ones.")


def thermal_cross_ply():
    props = dict(e1=181e9, e2=10.3e9, g12=7.17e9, nu12=0.28, alpha1=0.02e-6, alpha2=22.5e-6)
    plies = [clt.Ply(a, 5e-3, **props) for a in (0.0, 90.0)]
    n_t, m_t, eps0, kappa, states = _thermal_state(plies, -75.0)
    top = states[-1]
    rows = [
        Row("thermal force resultant N_T x", -1.131238e5, n_t[0], "Pa·m", 0.01),
        Row("thermal moment resultant M_T x", -153.7776, m_t[0], "Pa·m²", 0.01),
        Row("thermal moment resultant M_T y", 153.7776, m_t[1], "Pa·m²", 0.01),
        Row("midplane strain εx", -390.7152, eps0[0] * 1e6, "microstrain", 0.01),
        Row("midplane strain εy", -390.7152, eps0[1] * 1e6, "microstrain", 0.01),
        Row("curvature κx", -0.1276476, kappa[0], "1/m", 0.01),
        Row("curvature κy", 0.1276476, kappa[1], "1/m", 0.01),
        Row("stress σx at the outer surface of the 90° ply", 7.5348,
            float(top["stress_xy"][0]) / 1e6, "MPa", 0.01),
        Row("stress σy at the outer surface of the 90° ply", 47.183,
            float(top["stress_xy"][1]) / 1e6, "MPa", 0.01),
    ]
    return Benchmark(
        "thermal-cross-ply", "Residual stress in a [0/90] laminate cooled by 75 °C", "published",
        "S. Dağ, METU ME 451 course worksheet 'Example on residual stresses in the [0/90] "
        "laminate' (File 6.4), a worked symbolic-algebra solution",
        "https://users.metu.edu.tr/sdag/ME451/File_6_4.pdf",
        "Two 5 mm graphite/epoxy plies, [0/90], cooled by 75 °C with no load: thermal "
        "resultants, midplane strains, curvatures and the stress at the outer surface.",
        rows,
        "A university course worksheet, not a refereed source: it is used because it "
        "prints seven significant figures, which the handbook example above does not.")


# ---- measured: strength -----------------------------------------------------------------
def strength_onset():
    rows = []

    def add(label, plies, strengths, measured_mpa, compression=False):
        res = _first_failure(plies, strengths, [-1.0 if compression else 1.0, 0, 0])
        onset, fiber = res["tsai_wu"] / 1e6, res["fiber"] / 1e6
        if compression:
            rows.append(Row(f"{label}: first-ply failure (Tsai-Wu) vs measured strength",
                            measured_mpa, onset, "MPa", None, kind="info"))
        else:
            rows.append(Row(f"{label}: first-ply failure (Tsai-Wu) vs measured ultimate",
                            measured_mpa, onset, "MPa", None, kind="below"))
            rows.append(Row(f"{label}: first fiber failure vs measured ultimate",
                            measured_mpa, fiber, "MPa", None, kind="info"))

    ncamp = dict(e1=22.99 * MSI, e2=1.30 * MSI, g12=0.68 * MSI, nu12=0.316)
    s_ncamp = fl.Strengths(362.69 * KSI, 248.94 * KSI, 9.29 * KSI, 41.44 * KSI, 13.22 * KSI)
    ult_t = {"quasi-isotropic (25/50/25)": 104.69, "soft (10/80/10)": 67.01,
             "hard (50/40/10)": 175.63}
    ult_c = {"quasi-isotropic (25/50/25)": 87.05, "soft (10/80/10)": 66.44,
             "hard (50/40/10)": 120.84}
    for name, (lay_t, lay_c) in NCAMP_LAM.items():
        add(f"IM7/8552 {name}, tension", _lam(lay_t, NCAMP_T, **ncamp), s_ncamp,
            ult_t[name] * KSI / 1e6)
    for name, (lay_t, lay_c) in NCAMP_LAM.items():
        add(f"IM7/8552 {name}, compression", _lam(lay_c, NCAMP_T, **ncamp), s_ncamp,
            ult_c[name] * KSI / 1e6, compression=True)

    cam = dict(e1=171.42e9, e2=9.08e9, g12=5.29e9, nu12=0.32)
    add("IM7/8552 [90/0/±45]3s (Camanho et al.), tension",
        _lam("[90/0/45/-45]3s", 0.131e-3, **cam),
        fl.Strengths(2326.2e6, 1200.1e6, 62.3e6, 199.8e6, 92.3e6), 845.1)

    as4 = dict(e1=153.7e9, e2=11.0e9, g12=6.9e9, nu12=0.32)
    s_as4 = fl.Strengths(2171.0e6, 2013.0e6, 67.0e6, 206.8e6, 110.3e6)
    for layup, ult in (("[0/45/-45/90]s", 765.0), ("[0/45/-45]s", 883.0),
                       ("[90/0/90/0]s", 1126.0), ("[90/30/-30]s", 966.0)):
        add(f"AS4/3501-6 {layup} (FAA AR-95/109), tension", _lam(layup, 0.13e-3, **as4),
            s_as4, ult)
    return Benchmark(
        "strength-vs-tests", "First-ply failure against measured laminate strength",
        "measured",
        f"{NCAMP}; Camanho, Maimi & Davila, NASA NTRS 20070035071; Sun, Quinn & Tao, "
        "DOT/FAA/AR-95/109 (1996), Table 10",
        NCAMP_URL,
        "Eleven unnotched coupon results from three public programs, each analysed "
        "with the mean lamina strengths published by the same program. No factor of "
        "safety and no knockdown: this is the raw comparison.",
        rows,
        "Tension: first-ply failure is the onset of matrix cracking and falls at 39 "
        "to 65% of the measured ultimate, while the first-fiber-failure estimate "
        "overshoots it by 3 to 30%. The measured strength lies between the two in "
        "all eight cases. Compression: first-ply failure EXCEEDED the measured "
        "strength of two of the three NCAMP laminates (by 8% and 7%), so with mean "
        "lamina strengths the screen is not conservative in compression. Use design "
        "strain cutoffs or a strength_knockdown approved by your stress group; do "
        "not read a first-ply margin as a strength prediction.")


# ---- limits of the theory ----------------------------------------------------------------
def buckling_thickness_limit():
    plies = _lam([0, 90, 90, 0], 0.25, 40.0, 1.0, 0.6, 0.25)
    thin = _nd_buckling(plies)
    rows = [Row(f"span/thickness = {ratio}: shear-deformable buckling load", ref, thin, "",
                None, kind="info")
            for ratio, ref in ((100, 35.955), (50, 35.356), (20, 31.707), (10, 23.453),
                               (5, 11.575))]
    rows.append(Row("span/thickness = 10: 3-D elasticity (Noor)", 22.8807, thin, "", None,
                    kind="info"))
    return Benchmark(
        "buckling-thickness-limit", "How thick is too thick for thin-plate buckling",
        "limit", f"{PHAN}, Tables 14-15 (first-order shear deformation and 3-D columns)",
        PHAN_URL,
        "The [0/90/90/0] plate again (E1/E2 = 40). Thin-plate theory gives 36.16 at "
        "every thickness; the reference values include transverse shear. The "
        "deviation column is the amount by which thin-plate theory over-predicts.",
        rows,
        "This is the basis of the envelope: at span/thickness of 50 or more PlyGate "
        "trusts thin-plate buckling (over-prediction about 2%); between 20 and 50 "
        "it reports MARGINAL (up to 14%); below 20 it does not evaluate buckling.")


def buckling_shear_deformable():
    """The solver used for sandwich panels, against published first-order
    shear-deformation results for a thick solid laminate."""
    plies = _lam([0, 90, 90, 0], 0.25, 40.0, 1.0, 0.6, 0.25)
    _, _, D = clt.abd(plies)
    h = 1.0
    # G13 = G12 = 0.6 E2 and G23 = 0.5 E2; the 0 and 90 degree plies swap them, so
    # both laminate shear stiffnesses are K h (G13 + G23) / 2 with K = 5/6
    shear = (5.0 / 6.0) * h * (0.6 + 0.5) / 2.0
    rows = []
    for ratio, ref in ((100, 35.955), (50, 35.356), (20, 31.707), (10, 23.453)):
        a = ratio * h
        lam = bk.ShearPanel(D, (shear, shear), a, a).factor(-1.0)
        rows.append(Row(f"span/thickness = {ratio}", ref, lam * a * a / h ** 3, "", 0.05))
    a = 5.0
    lam = bk.ShearPanel(D, (shear, shear), a, a).factor(-1.0)
    rows.append(Row("span/thickness = 5", 11.575, lam * a * a / h ** 3, "", None, kind="info",
                    note="the series finds a lower load in a short-wave mode near the "
                         "shear crimping limit, 11.46"))
    return Benchmark(
        "buckling-shear-deformable", "Buckling with transverse shear: thick cross-ply plate",
        "published",
        f"{PHAN}, Tables 14-15 (first-order shear deformation column)", PHAN_URL,
        "Simply supported square [0/90/90/0] plate, E1/E2 = 40, G12 = G13 = 0.6 E2, "
        "G23 = 0.5 E2, shear correction factor 5/6, uniaxial compression. Values are "
        "N a² / (E2 h³). This checks the shear-deformable solver that the sandwich "
        "panel check uses.",
        rows,
        "Thin-plate theory gives 36.16 at every thickness.")


def sandwich_hexcel():
    """The worked example of the Hexcel sandwich design handbook."""
    from ..laminate import sandwich as sw
    e, nu, t_f, t_c = 70e9, 0.33, 0.5e-3, 25.4e-3
    face = clt.Ply(0.0, t_f, e, e, e / (2 * (1 + nu)), nu)
    plies = [face, clt.Ply(0.0, t_f, e, e, e / (2 * (1 + nu)), nu, gap_below=t_c)]
    A, B, D = clt.abd(plies)
    core = sw.resolve_core("Al-3003-5.2-1/4")
    faces = (sw.make_face("bottom", plies[:1], 0), sw.make_face("top", plies[1:], 1))
    # the handbook spans the beam in the core's W direction: ribbon along y
    geom = sw.Geometry(core, t_c, "y", faces, sw.WRINKLING_FACTOR["honeycomb"],
                       sw.DIMPLING_FACTOR)
    solid = sw.Geometry(sw.Core("same core, solid-core formula", "foam", core.ec, core.gl,
                                core.gw), t_c, "y", faces, 0.5, sw.DIMPLING_FACTOR)
    width, span = 0.5, 2.0
    d_beam = 1.0 / np.linalg.inv(D)[0, 0]            # bending stiffness per unit width
    s_x = geom.shear_stiffness[0]

    def face_stress(n=(0.0, 0.0, 0.0), m=(0.0, 0.0, 0.0)):
        eps0, kappa = clt.midplane_response(A, B, D, np.array(n), np.array(m))
        states = clt.ply_states(plies, eps0, kappa)
        return max(abs(sw.face_resultant(f, states, plies)[0]) / f.thickness for f in faces)

    load = 1500.0                                     # N at mid-span
    moment = load * span / 4.0 / width                # N·m per m
    shear_force = load / 2.0 / width                  # N per m
    tau = abs(sw.core_shear_factor(geom, shear_force, 0.0)[1]["tau_xz_mpa"])
    rows = [
        Row("bending stiffness of the 0.5 m wide beam", 5869.6, d_beam * width, "N·m²", 0.1),
        Row("shear stiffness of the beam", 2849e3, s_x * width, "N", 2.5,
            note="the handbook uses G h b; PlyGate uses G h² b / t_c (NASA CR-1457), "
                 "2% higher here"),
        Row("facing stress, 1500 N at mid-span", 115.8, face_stress(m=(moment, 0, 0)) / 1e6,
            "MPa", 0.2),
        Row("core shear stress, 1500 N at mid-span", 0.06, tau, "MPa", 5.0,
            note="the handbook prints one significant figure"),
        Row("facing stress, end load 20 kN/m", 20.0, face_stress(n=(-20e3, 0, 0)) / 1e6,
            "MPa", 0.1),
        Row("buckling load of the 2 m panel as a wide column", 14413.0,
            bk.wide_column_load(d_beam, s_x, span) * width, "N", 0.2),
        Row("shear crimping load", 2.79e6, s_x * width, "N", 5.0,
            note="the handbook uses t_c G b; PlyGate uses h² G b / t_c (NASA CR-1457), "
                 "4% higher here"),
        Row("face wrinkling stress by the solid-core formula", 1244.0,
            solid.wrinkling_stress(faces[0], 0.0) / 1e6, "MPa", 0.2,
            note="0.5 (E_f E_c G_c)^(1/3), which the handbook applies to honeycomb"),
        Row("face wrinkling stress by PlyGate's honeycomb default", 1244.0,
            geom.wrinkling_stress(faces[0], 0.0) / 1e6, "MPa", None, kind="info",
            note="0.33 E_f sqrt(E_c t_f / (E_f t_c)), the NASA CR-1457 lower bound for "
                 "honeycomb: far below the handbook's figure"),
        Row("intracell buckling stress", 854.0, geom.dimpling_stress(faces[0], 0.0) / 1e6,
            "MPa", None, kind="info",
            note="the handbook uses 2 E_f (t_f/s)² with s = 6.4 mm; PlyGate uses the "
                 "NASA form with 1/(1 - ν²) and s = 6.35 mm, 14% higher"),
    ]
    return Benchmark(
        "sandwich-hexcel-example", "Sandwich panel: the Hexcel handbook worked example",
        "published",
        "Hexcel Composites, HexWeb Honeycomb Sandwich Design Technology (AGU 075b, 2000), "
        "worked example, pp. 12-19",
        "https://hexcel.com/wp-content/uploads/2026/01/Honeycomb_Sandwich_Design_Technology.pdf",
        "Aluminium faces 0.5 mm (E = 70 GPa, ν = 0.33) on 25.4 mm of 5.2-1/4-3003 "
        "aluminium honeycomb, spanning 2 m in the core's W direction, 0.5 m wide: a "
        "centre load of 1500 N, and an end load of 20 kN/m.",
        rows,
        "The stiffness, stress and column-buckling figures follow from the same "
        "mechanics. For face wrinkling and intracell buckling PlyGate follows the NASA "
        "sandwich design manual (CR-1457) and gives different numbers from the "
        "handbook; both are shown so the difference is visible. Which wrinkling "
        "coefficient to design to is a decision for your stress group.")


def _tp2215_panel(example):
    """One of the three blade-stiffened panels of NASA TP-2215, in inches and
    pounds as printed: (section, discrete-stiffener panel, smeared plate)."""
    from ..laminate import stiffened as sf
    gr = dict(e1=19e6, e2=1.89e6, g12=0.93e6, nu12=0.38)

    def sym(half):                       # half laminate, outside in
        plies = [clt.Ply(a, t, gr["e1"], gr["e2"], gr["g12"], gr["nu12"]) for a, t in half]
        return plies + plies[::-1]

    def metal(t):
        return [clt.Ply(0.0, t, 10.5e6, 10.5e6, 10.5e6 / (2 * 1.32), 0.32)]

    angle = [(45, 1), (-45, 1), (-45, 1), (45, 1)]
    if example == 1:
        skin = sym([(a, 0.0055) for a, _ in angle] + [(0, 0.0055), (90, 0.0495)])
        blade, depth = sym([(a, 0.0055) for a, _ in angle] + [(0, 0.011)]), 1.352
    elif example == 2:
        skin, blade, depth = metal(0.084), metal(0.058), 1.352
    else:
        skin = sym([(a, 0.00637) for a, _ in angle] + [(0, 0.0249), (90, 0.0416)])
        blade, depth = sym([(a, 0.00823) for a, _ in angle] + [(0, 0.0675)]), 1.970
    A, _, D = clt.abd(skin)
    # the report joins the plates at their mid-surfaces: no offset for the skin thickness
    wall = sf.Wall("blade", depth, blade, [None] * len(blade), "free", depth / 2.0, 90.0)
    sec = sf.Section("blade", [wall], 5.0, 30.0, A, D, sum(p.thickness for p in skin))
    panel = bk.StiffenedPanel(D, 30.0, 30.0, [5.0 * (i + 0.5) for i in range(6)],
                              sec.stiffener_ei, sec.torsion_stiffness())
    smeared = bk.Panel(sec.smeared_D(), 30.0, 30.0)
    return sec, wall, panel, smeared


def stiffened_tp2215():
    """Blade-stiffened panels under compression and shear: NASA TP-2215."""
    printed = {
        1: dict(name="composite panel", d11=81614.0, skin=811.35, blade=697.67, cases=[
            (0, 1.5525, 1.4683), (200, 1.3985, 1.3098), (500, 1.2060, 1.1222),
            (1000, 0.8397, 0.8222), (2000, 0.4764, 0.4690), (None, 1.0030, 0.9970)]),
        2: dict(name="aluminium panel", d11=89074.0, skin=842.67, blade=581.84, cases=[
            (0, 0.8138, 0.9823), (400, 0.7195, 0.8423), (1000, 0.6061, 0.6879),
            (2000, 0.4444, 0.4637), (5000, 0.1929, 0.1975), (None, 0.9759, 0.9969)]),
        3: dict(name="heavily loaded composite panel", d11=958850.0, skin=559.71,
                blade=1117.50, cases=[
            (0, 6.4424, 9.2435), (500, 5.753, 8.0628), (1000, 5.1630, 6.7945),
            (2000, 4.124, 4.8627), (4000, 2.4543, 2.6424), (None, 10.076, 10.7300)]),
    }
    rows = []
    for ex, ref in printed.items():
        sec, wall, panel, smeared = _tp2215_panel(ex)
        tag = f"example {ex}, {ref['name']}"
        rows.append(Row(f"{tag}: bending stiffness per unit width along the stiffeners",
                        ref["d11"], sec.EI / sec.pitch, "lb·in", 0.1))
        rows.append(Row(f"{tag}: running load in the skin at Nx = 1000 lb/in",
                        ref["skin"], sec.skin_load(1000.0), "lb/in", 0.1))
        rows.append(Row(f"{tag}: running load in the blade at Nx = 1000 lb/in",
                        ref["blade"], sec.wall_load(wall, 1000.0), "lb/in", 0.1))
        for nx, eal, printed_smeared in ref["cases"]:
            if nx is None:
                nx, nxy, label = 1000.0, 0.0, "Nx = 1000, no shear"
            else:
                nxy, label = 1000.0, f"Nx = {nx:g}, Nxy = 1000"
            lam = panel.factor(sec.skin_load(-nx), 0.0, nxy, sec.stiffener_force(-nx))
            rows.append(Row(f"{tag}: buckling load factor, {label}", eal, lam, "", 7.0,
                            note="reference: the report's EAL finite-element model"))
            lam_s = smeared.factor(-nx, 0.0, nxy)
            rows.append(Row(f"{tag}: the same with the stiffeners smeared into the plate, "
                            f"{label}", eal, lam_s, "", None, kind="info",
                            note=f"not used for the check; the report's own smeared "
                                 f"solution gives {printed_smeared:g}"))
    return Benchmark(
        "stiffened-tp2215", "Stiffened panels: buckling under compression and shear",
        "published",
        "Stroud, Greene and Anderson, Buckling Loads of Stiffened Panels Subjected to "
        "Combined Longitudinal Compression and Shear: Results Obtained With PASCO, EAL, "
        "and STAGS Computer Programs, NASA TP-2215 (1984), Tables III to IX",
        "https://ntrs.nasa.gov/citations/19840008517",
        "Three 30 in square panels, each with six blade stiffeners at 5 in pitch, simply "
        "supported on four edges: a graphite-epoxy panel, an aluminium panel and a "
        "heavily loaded graphite-epoxy panel. Six combinations of compression and shear "
        "each. The reference factors are from the report's EAL finite-element models "
        "(blades modelled as plates), which its STAGS models confirm within 0.5%.",
        rows,
        "PlyGate's discrete-stiffener model treats each blade as a line of bending and "
        "torsional stiffness with a rigid cross-section, so it runs a little above the "
        "finite-element result where the blade itself deforms (up to 6% here). Smearing "
        "the stiffeners into an orthotropic plate is shown for comparison: it is close "
        "in compression but up to 50% too high in shear, which is why PlyGate does not "
        "use it. The section stiffness and the load share agree to four figures.")


def bending_thickness_limit():
    mat = dict(e1=25.0, e2=1.0, g12=0.5, nu12=0.25)
    plies = _lam([0, 90, 90, 0], 0.25, **mat)
    a = 100.0
    q = clt.reduced_stiffness(**mat)
    w, kx, ky, _ = _navier(plies, a, a, 1.0)
    wbar = 100.0 * w / a ** 4
    sx = (q[0, 0] * kx + q[0, 1] * ky) * 0.5 / a ** 2
    rows = []
    for ratio, w3d, s3d in ((100, 0.4347, 0.539), (50, 0.4446, 0.539), (20, 0.5128, 0.543),
                            (10, 0.7370, 0.559), (4, 1.9367, 0.720)):
        rows.append(Row(f"span/thickness = {ratio}: centre deflection (3-D elasticity)",
                        w3d, wbar, "", None, kind="info"))
        rows.append(Row(f"span/thickness = {ratio}: surface stress σx (3-D elasticity)",
                        s3d, sx, "", None, kind="info"))
    return Benchmark(
        "bending-thickness-limit", "How thick is too thick for thin-laminate stresses",
        "limit",
        f"{PHAN}, Tables 1-2 (3-D elasticity values of Pagano & Hatfield)", PHAN_URL,
        "[0/90/90/0] square plate under sinusoidal pressure (E1/E2 = 25). Thin-plate "
        "values against the exact three-dimensional solution.",
        rows,
        "In-plane stress, which is what the strength check uses, is within 1% down "
        "to span/thickness 20 and 4% at 10. Deflection is far more sensitive: 16% low "
        "at 20 and 41% low at 10. Later papers quote slightly different 3-D "
        "deflections for this case (0.743 and 0.517 at ratios 10 and 20).")


ALL = [kaw_abd, kaw_response, kaw_failure, nafems_strength, navier_bending, ansys_vm82,
       nafems_strip, buckling_crossply, buckling_angleply, buckling_shear,
       thermal_nettles, thermal_tsai_hahn, thermal_cross_ply,
       nemeth_analysis, nemeth_tests, garber_moduli, ncamp_moduli, ncamp_environment,
       strength_onset, buckling_shear_deformable, sandwich_hexcel, stiffened_tp2215,
       buckling_thickness_limit, bending_thickness_limit]
