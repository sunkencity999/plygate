"""Buckling of a flat rectangular laminated panel (Rayleigh-Ritz).

The deflection is a double series  w(x, y) = sum_mn a_mn X_m(x) Y_n(y)  whose
1-D functions satisfy the edge conditions:

    simply supported edge pair   X_m = sin(m pi x / a)
    clamped edge pair            X_m = sin(pi x / a) sin(m pi x / a)

The formulation keeps the bend-twist terms D16/D26 and the shear load Nxy, so
it covers combined compression + shear on laminates that are not specially
orthotropic.

For a specially orthotropic, simply supported panel (D16 = D26 = 0) under
Nx/Ny the modes decouple and the result is the exact closed form
    N_cr = pi^2 [D11 (m/a)^4 + 2 (D12 + 2 D66)(m/a)^2 (n/b)^2 + D22 (n/b)^4]
           / [ (m/a)^2 * (-Nx) + (n/b)^2 * (-Ny) ] .

Known limits (reported as envelope findings by the caller):
* classical thin-plate theory — no transverse shear, so unconservative for
  thick panels;
* with D16/D26 present the sine series does not satisfy the natural boundary
  conditions term by term, so convergence is from above (slightly
  unconservative);
* flat panels, uniform prebuckling state, no postbuckling;
* real edges are neither perfectly simply supported nor perfectly clamped:
  simply supported is the conservative choice.
"""
import math

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

# edge-condition name -> (condition on the x = 0, a edge pair, on the y = 0, b pair)
EDGES = {
    "simply_supported": ("s", "s"),
    "clamped_x_ends": ("c", "s"),      # edges x = 0 and x = a clamped
    "clamped_y_ends": ("s", "c"),      # edges y = 0 and y = b clamped
    "clamped": ("c", "c"),
}
EDGE_LABELS = {
    "simply_supported": "all four edges simply supported",
    "clamped_x_ends": "edges x = 0, a clamped; edges y = 0, b simply supported",
    "clamped_y_ends": "edges y = 0, b clamped; edges x = 0, a simply supported",
    "clamped": "all four edges clamped",
}


def _basis(kind, n_terms, length, x):
    """Values, first and second derivatives of the 1-D functions at x.

    Returns three arrays of shape (n_terms, len(x))."""
    k = np.arange(1, n_terms + 1)[:, None]
    w = math.pi / length
    th = w * x[None, :]
    if kind == "s":
        return np.sin(k * th), k * w * np.cos(k * th), -(k * w) ** 2 * np.sin(k * th)
    if kind == "c":
        # sin(th) sin(k th) = [cos((k-1) th) - cos((k+1) th)] / 2 : zero value
        # and zero slope at both ends
        lo, hi = k - 1, k + 1
        f = 0.5 * (np.cos(lo * th) - np.cos(hi * th))
        d1 = 0.5 * w * (-lo * np.sin(lo * th) + hi * np.sin(hi * th))
        d2 = 0.5 * w * w * (-lo ** 2 * np.cos(lo * th) + hi ** 2 * np.cos(hi * th))
        return f, d1, d2
    raise ValueError(f"unknown edge condition '{kind}'")


def _one_d(kind, n_terms, length):
    """I[p][q][i, k] = integral over [0, length] of f_i^(p) f_k^(q), p, q in 0..2."""
    nodes, weights = np.polynomial.legendre.leggauss(6 * n_terms + 48)
    x = 0.5 * length * (nodes + 1.0)
    wts = 0.5 * length * weights
    f = _basis(kind, n_terms, length, x)
    return [[(f[p] * wts) @ f[q].T for q in range(3)] for p in range(3)]


def default_terms(a, b):
    """Enough half-waves along each side for long panels."""
    mx = int(min(24, max(10, math.ceil(3.0 * a / b) + 6)))
    ny = int(min(24, max(10, math.ceil(3.0 * b / a) + 6)))
    return mx, ny


def stiffness_matrices(D, a, b, nx, ny, nxy, terms=None, edges="simply_supported"):
    """Bending stiffness K and geometric matrix G for the series basis.

    2 U = a^T K a   and   2 W = a^T G a  with
    U = 1/2 ∫∫ [D11 w,xx² + 2 D12 w,xx w,yy + D22 w,yy² + 4 D66 w,xy²
                + 4 D16 w,xx w,xy + 4 D26 w,yy w,xy]
    W = 1/2 ∫∫ [Nx w,x² + Ny w,y² + 2 Nxy w,x w,y]   (tension positive)."""
    if edges not in EDGES:
        raise ValueError(f"unknown edges '{edges}'; expected one of {', '.join(EDGES)}")
    kind_x, kind_y = EDGES[edges]
    mx, my = terms or default_terms(a, b)
    X = _one_d(kind_x, mx, a)
    Y = _one_d(kind_y, my, b)
    kron = np.kron
    d11, d12, d16 = D[0, 0], D[0, 1], D[0, 2]
    d22, d26, d66 = D[1, 1], D[1, 2], D[2, 2]
    K = (d11 * kron(X[2][2], Y[0][0])
         + d12 * (kron(X[2][0], Y[0][2]) + kron(X[0][2], Y[2][0]))
         + d22 * kron(X[0][0], Y[2][2])
         + 4.0 * d66 * kron(X[1][1], Y[1][1])
         + 2.0 * d16 * (kron(X[2][1], Y[0][1]) + kron(X[1][2], Y[1][0]))
         + 2.0 * d26 * (kron(X[0][1], Y[2][1]) + kron(X[1][0], Y[1][2])))
    G = (nx * kron(X[1][1], Y[0][0])
         + ny * kron(X[0][0], Y[1][1])
         + nxy * (kron(X[1][0], Y[0][1]) + kron(X[0][1], Y[1][0])))
    return 0.5 * (K + K.T), 0.5 * (G + G.T)


def buckling_factor(D, a, b, nx=0.0, ny=0.0, nxy=0.0, terms=None,
                    edges="simply_supported"):
    """Smallest positive load factor λ such that λ·(Nx, Ny, Nxy) buckles the
    panel.  Returns math.inf when the loading cannot buckle it (e.g. tension).

    D in N·m, a and b in m, loads in N/m (tension positive)."""
    if nx == 0.0 and ny == 0.0 and nxy == 0.0:
        return math.inf
    K, G = stiffness_matrices(D, a, b, nx, ny, nxy, terms, edges)
    L = cholesky(K, lower=True)
    C = solve_triangular(L, solve_triangular(L, -G, lower=True).T, lower=True)
    mu = eigh(0.5 * (C + C.T), eigvals_only=True)
    mu_max = float(mu[-1])
    scale = float(np.abs(mu).max())
    if mu_max <= 1e-9 * max(scale, 1e-300):
        return math.inf
    return 1.0 / mu_max


class Panel:
    """One panel and bending stiffness, solved for many load cases.

    The series integrals and the factorisation of the bending matrix do not
    depend on the load, so they are computed once."""

    def __init__(self, D, a, b, terms=None, edges="simply_supported"):
        if edges not in EDGES:
            raise ValueError(f"unknown edges '{edges}'; expected one of {', '.join(EDGES)}")
        kind_x, kind_y = EDGES[edges]
        mx, my = terms or default_terms(a, b)
        X = _one_d(kind_x, mx, a)
        Y = _one_d(kind_y, my, b)
        kron = np.kron
        d11, d12, d16 = D[0, 0], D[0, 1], D[0, 2]
        d22, d26, d66 = D[1, 1], D[1, 2], D[2, 2]
        K = (d11 * kron(X[2][2], Y[0][0])
             + d12 * (kron(X[2][0], Y[0][2]) + kron(X[0][2], Y[2][0]))
             + d22 * kron(X[0][0], Y[2][2])
             + 4.0 * d66 * kron(X[1][1], Y[1][1])
             + 2.0 * d16 * (kron(X[2][1], Y[0][1]) + kron(X[1][2], Y[1][0]))
             + 2.0 * d26 * (kron(X[0][1], Y[2][1]) + kron(X[1][0], Y[1][2])))
        self._L = cholesky(0.5 * (K + K.T), lower=True)
        self._gx = kron(X[1][1], Y[0][0])
        self._gy = kron(X[0][0], Y[1][1])
        gxy = kron(X[1][0], Y[0][1]) + kron(X[0][1], Y[1][0])
        self._gxy = gxy
        self._cache = {}

    def factor(self, nx=0.0, ny=0.0, nxy=0.0):
        """Smallest positive load factor on (Nx, Ny, Nxy); math.inf if none."""
        key = (float(nx), float(ny), float(nxy))
        if key not in self._cache:
            self._cache[key] = self._solve(*key)
        return self._cache[key]

    def _solve(self, nx, ny, nxy):
        if nx == 0.0 and ny == 0.0 and nxy == 0.0:
            return math.inf
        G = nx * self._gx + ny * self._gy + nxy * self._gxy
        G = 0.5 * (G + G.T)
        L = self._L
        C = solve_triangular(L, solve_triangular(L, -G, lower=True).T, lower=True)
        mu = eigh(0.5 * (C + C.T), eigvals_only=True)
        mu_max = float(mu[-1])
        scale = float(np.abs(mu).max())
        if mu_max <= 1e-9 * max(scale, 1e-300):
            return math.inf
        return 1.0 / mu_max


def orthotropic_closed_form(D, a, b, nx=0.0, ny=0.0, max_waves=40):
    """Exact λ for a specially orthotropic simply supported panel under
    Nx/Ny (compression negative).  Used as an independent cross-check."""
    best = math.inf
    for m in range(1, max_waves + 1):
        for n in range(1, max_waves + 1):
            am, bn = m / a, n / b
            demand = -(nx * am * am + ny * bn * bn)
            if demand <= 0:
                continue
            cap = math.pi ** 2 * (D[0, 0] * am ** 4
                                  + 2.0 * (D[0, 1] + 2.0 * D[2, 2]) * am * am * bn * bn
                                  + D[1, 1] * bn ** 4)
            best = min(best, cap / demand)
    return best
