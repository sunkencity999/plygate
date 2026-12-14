"""Ply failure criteria -> strength ratio.

The strength ratio R is the factor by which the applied load must be
multiplied to reach failure by the given criterion (R > 1: not failed).
Stresses are in material axes [σ1, σ2, τ12]; strengths are positive
magnitudes (Xt, Xc, Yt, Yc, S).
"""
import math
from dataclasses import dataclass

INF = float("inf")


@dataclass(frozen=True)
class Strengths:
    xt: float
    xc: float
    yt: float
    yc: float
    s: float

    def scaled(self, factor):
        return Strengths(self.xt * factor, self.xc * factor, self.yt * factor,
                         self.yc * factor, self.s * factor)


def _quadratic_ratio(a, b):
    """Positive root R of a R^2 + b R - 1 = 0 (a >= 0)."""
    if a <= 0:
        return 1.0 / b if b > 0 else INF
    return (-b + math.sqrt(b * b + 4.0 * a)) / (2.0 * a)


def max_stress(sig, st: Strengths):
    s1, s2, t12 = sig
    cands = [
        (st.xt / s1 if s1 > 0 else INF, "fiber tension"),
        (st.xc / -s1 if s1 < 0 else INF, "fiber compression"),
        (st.yt / s2 if s2 > 0 else INF, "matrix tension"),
        (st.yc / -s2 if s2 < 0 else INF, "matrix compression"),
        (st.s / abs(t12) if t12 != 0 else INF, "in-plane shear"),
    ]
    return min(cands, key=lambda c: c[0])


def max_strain(eps, st: Strengths, e1, e2, g12):
    """Maximum-strain criterion with ultimate strains taken as strength/modulus."""
    e_1, e_2, g_12 = eps
    cands = [
        ((st.xt / e1) / e_1 if e_1 > 0 else INF, "fiber tension strain"),
        ((st.xc / e1) / -e_1 if e_1 < 0 else INF, "fiber compression strain"),
        ((st.yt / e2) / e_2 if e_2 > 0 else INF, "matrix tension strain"),
        ((st.yc / e2) / -e_2 if e_2 < 0 else INF, "matrix compression strain"),
        ((st.s / g12) / abs(g_12) if g_12 != 0 else INF, "in-plane shear strain"),
    ]
    return min(cands, key=lambda c: c[0])


def tsai_hill(sig, st: Strengths):
    s1, s2, t12 = sig
    x = st.xt if s1 >= 0 else st.xc
    y = st.yt if s2 >= 0 else st.yc
    lhs = (s1 / x) ** 2 - s1 * s2 / x ** 2 + (s2 / y) ** 2 + (t12 / st.s) ** 2
    return (1.0 / math.sqrt(lhs) if lhs > 0 else INF), "Tsai-Hill interaction"


def tsai_wu(sig, st: Strengths, f12_star=-0.5):
    """Tsai-Wu with F12 = f12_star * sqrt(F11 F22) (default -0.5)."""
    s1, s2, t12 = sig
    f1 = 1.0 / st.xt - 1.0 / st.xc
    f2 = 1.0 / st.yt - 1.0 / st.yc
    f11 = 1.0 / (st.xt * st.xc)
    f22 = 1.0 / (st.yt * st.yc)
    f66 = 1.0 / st.s ** 2
    f12 = f12_star * math.sqrt(f11 * f22)
    a = f11 * s1 * s1 + f22 * s2 * s2 + f66 * t12 * t12 + 2.0 * f12 * s1 * s2
    b = f1 * s1 + f2 * s2
    return _quadratic_ratio(a, b), "Tsai-Wu interaction"


def hashin(sig, st: Strengths, s_transverse=None):
    """Hashin (1980) plane-stress criteria.  The transverse shear strength
    defaults to Yc/2, the usual assumption when it is not measured."""
    s1, s2, t12 = sig
    st_t = s_transverse if s_transverse else st.yc / 2.0
    shear = (t12 / st.s) ** 2
    cands = []
    if s1 >= 0:
        lhs = (s1 / st.xt) ** 2 + shear
        cands.append((1.0 / math.sqrt(lhs) if lhs > 0 else INF, "fiber tension"))
    else:
        cands.append((st.xc / -s1, "fiber compression"))
    if s2 >= 0:
        lhs = (s2 / st.yt) ** 2 + shear
        cands.append((1.0 / math.sqrt(lhs) if lhs > 0 else INF, "matrix tension"))
    else:
        a = (s2 / (2.0 * st_t)) ** 2 + shear
        b = ((st.yc / (2.0 * st_t)) ** 2 - 1.0) * s2 / st.yc
        cands.append((_quadratic_ratio(a, b), "matrix compression"))
    return min(cands, key=lambda c: c[0])


CRITERIA = ("tsai_wu", "max_stress", "max_strain", "tsai_hill", "hashin")


def strength_ratio(criterion, state, st: Strengths, ply):
    """Dispatch on criterion name.  `state` is one entry from clt.ply_states."""
    if criterion == "max_stress":
        return max_stress(state["stress_12"], st)
    if criterion == "max_strain":
        return max_strain(state["strain_12"], st, ply.e1, ply.e2, ply.g12)
    if criterion == "tsai_hill":
        return tsai_hill(state["stress_12"], st)
    if criterion == "tsai_wu":
        return tsai_wu(state["stress_12"], st)
    if criterion == "hashin":
        return hashin(state["stress_12"], st)
    raise ValueError(f"unknown failure criterion '{criterion}'")


# ---- residual stress: the applied load scales, the residual stress does not ------
def _linear_bounds(base, rate, bounds):
    """Smallest R >= 0 at which base + R * rate reaches a bound.

    bounds: (index, positive-side limit, negative-side limit, mode+, mode-)."""
    best = (INF, "")
    for i, hi, lo, mode_hi, mode_lo in bounds:
        if base[i] >= hi:
            return 0.0, mode_hi
        if base[i] <= -lo:
            return 0.0, mode_lo
        if rate[i] > 0:
            cand = ((hi - base[i]) / rate[i], mode_hi)
        elif rate[i] < 0:
            cand = ((-lo - base[i]) / rate[i], mode_lo)
        else:
            continue
        if cand[0] < best[0]:
            best = cand
    return best


def _material_strain(sig, e1, e2, g12, nu12):
    s1, s2, t12 = sig
    return (s1 / e1 - nu12 * s2 / e1, s2 / e2 - nu12 * s1 / e1, t12 / g12)


def _index(criterion, sig, st, ply):
    """Failure index: 1 / (strength ratio) of a stress state on its own."""
    state = {"stress_12": sig,
             "strain_12": _material_strain(sig, ply.e1, ply.e2, ply.g12, ply.nu12)}
    ratio, mode = strength_ratio(criterion, state, st, ply)
    return (0.0 if math.isinf(ratio) else 1.0 / ratio), mode


def preloaded_ratio(criterion, residual, applied, st: Strengths, ply):
    """Factor R on the applied stress at which  residual + R * applied  fails.

    `residual` and `applied` are material-axis stresses [σ1, σ2, τ12]; the
    residual (cure) stress stays fixed while the applied stress scales.
    Returns (R, mode).  R is 0 when the residual stress alone has failed."""
    r0 = tuple(float(v) for v in residual)
    r1 = tuple(float(v) for v in applied)
    if not any(r1):
        return INF, ""
    if criterion == "max_stress":
        return _linear_bounds(r0, r1, (
            (0, st.xt, st.xc, "fiber tension", "fiber compression"),
            (1, st.yt, st.yc, "matrix tension", "matrix compression"),
            (2, st.s, st.s, "in-plane shear", "in-plane shear")))
    if criterion == "max_strain":
        e0 = _material_strain(r0, ply.e1, ply.e2, ply.g12, ply.nu12)
        e1 = _material_strain(r1, ply.e1, ply.e2, ply.g12, ply.nu12)
        return _linear_bounds(e0, e1, (
            (0, st.xt / ply.e1, st.xc / ply.e1, "fiber tension strain",
             "fiber compression strain"),
            (1, st.yt / ply.e2, st.yc / ply.e2, "matrix tension strain",
             "matrix compression strain"),
            (2, st.s / ply.g12, st.s / ply.g12, "in-plane shear strain",
             "in-plane shear strain")))
    if criterion == "tsai_wu":
        f1 = 1.0 / st.xt - 1.0 / st.xc
        f2 = 1.0 / st.yt - 1.0 / st.yc
        f11 = 1.0 / (st.xt * st.xc)
        f22 = 1.0 / (st.yt * st.yc)
        f66 = 1.0 / st.s ** 2
        f12 = -0.5 * math.sqrt(f11 * f22)

        def quad(u, v):
            return (f11 * u[0] * v[0] + f22 * u[1] * v[1] + f66 * u[2] * v[2]
                    + f12 * (u[0] * v[1] + u[1] * v[0]))

        def lin(u):
            return f1 * u[0] + f2 * u[1]

        c = quad(r0, r0) + lin(r0) - 1.0
        if c >= 0:
            return 0.0, "Tsai-Wu interaction"
        a = quad(r1, r1)
        b = 2.0 * quad(r0, r1) + lin(r1)
        if a <= 0:
            return (-c / b if b > 0 else INF), "Tsai-Wu interaction"
        return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a), "Tsai-Wu interaction"
    # Tsai-Hill and Hashin switch strengths with the sign of the stress, so the
    # index along the load path is found numerically.
    def index(r):
        return _index(criterion, tuple(a + r * b for a, b in zip(r0, r1)), st, ply)

    start, mode = index(0.0)
    if start >= 1.0:
        return 0.0, mode
    hi = 1.0
    for _ in range(200):
        if index(hi)[0] >= 1.0:
            break
        hi *= 2.0
    else:
        return INF, ""
    lo = 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if index(mid)[0] >= 1.0:
            hi = mid
        else:
            lo = mid
    return hi, index(hi)[1]
