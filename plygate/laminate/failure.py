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
