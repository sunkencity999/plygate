/* PlyGate in-browser design screen.
 *
 * A JavaScript copy of the calculations in plygate/laminate/ (layup notation,
 * classical laminate theory, Tsai-Wu first-ply failure, the layup design
 * rules, Rayleigh-Ritz panel buckling) for the interactive pages of the site.
 * It covers one material, one limit load case and the default settings.
 *
 * tests/test_site_demo.py runs this file under Node and compares it with the
 * Python tool.  The Python tool is the reference; its report is the record.
 *
 * Units at the interface: GPa, MPa, mm, N/mm.  SI internally.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.PlyMath = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var TOL = 1e-6;
  var SPAN_THICKNESS_OK = 50.0, SPAN_THICKNESS_MIN = 20.0;
  var STANDARD_ANGLES = [0, 45, -45, 90];
  var EDGES = {
    simply_supported: ["s", "s"], clamped_x_ends: ["c", "s"],
    clamped_y_ends: ["s", "c"], clamped: ["c", "c"]
  };
  var EDGE_LABELS = {
    simply_supported: "all four edges simply supported",
    clamped_x_ends: "edges x = 0, a clamped; edges y = 0, b simply supported",
    clamped_y_ends: "edges y = 0, b clamped; edges x = 0, a simply supported",
    clamped: "all four edges clamped"
  };

  function LayupError(message) { this.name = "LayupError"; this.message = message; }
  LayupError.prototype = Object.create(Error.prototype);

  // ---- layup notation (plygate/laminate/layup.py) -----------------------------
  function normalizeAngle(theta) {
    var t = ((((theta + 90) % 180) + 180) % 180) - 90;
    if (Math.abs(t + 90) < 1e-9) return 90;
    if (Math.abs(t) < 1e-9) return 0;
    return t;
  }

  function splitTop(text) {
    var parts = [], depth = 0, cur = "";
    for (var i = 0; i < text.length; i++) {
      var ch = text[i];
      if (ch === "(") depth++;
      else if (ch === ")") {
        depth--;
        if (depth < 0) throw new LayupError("layup: unbalanced ')' in '" + text + "'");
      }
      if (ch === "/" && depth === 0) { parts.push(cur); cur = ""; }
      else cur += ch;
    }
    if (depth !== 0) throw new LayupError("layup: unbalanced '(' in '" + text + "'");
    parts.push(cur);
    return parts;
  }

  function repeat(seq, count) {
    var out = [];
    for (var i = 0; i < count; i++) out = out.concat(seq);
    return out;
  }

  var PM = ["±", "+-", "+/-"], MP = ["∓", "-+", "-/+"];

  function parseItem(item) {
    item = item.trim();
    if (!item) throw new LayupError("layup: empty entry (check for a doubled '/')");
    var m, i;
    if (item[0] === "(") {
      m = /^\((.*)\)\s*_?(\d+)?$/.exec(item);
      if (!m) throw new LayupError("layup: cannot read group '" + item + "'");
      var inner = parseItems(m[1]);
      var angles = [];
      for (i = 0; i < inner.length; i++) {
        if (inner[i].mid) throw new LayupError("layup: a mid-ply marker 'b' cannot appear inside a group");
        angles = angles.concat(inner[i].seq);
      }
      return { seq: repeat(angles, parseInt(m[2] || "1", 10)), mid: false };
    }
    var sign = null;
    for (i = 0; i < PM.length && !sign; i++) {
      if (item.indexOf(PM[i]) === 0) { sign = "pm"; item = item.slice(PM[i].length); }
    }
    for (i = 0; i < MP.length && !sign; i++) {
      if (item.indexOf(MP[i]) === 0) { sign = "mp"; item = item.slice(MP[i].length); }
    }
    m = /^([+-]?\d+(?:\.\d+)?)\s*(b)?\s*(?:_(\d+))?$/.exec(item);
    if (!m) {
      throw new LayupError("layup: cannot read ply '" + item + "' — expected an angle " +
                           "such as 45, -45, ±45 or 0_2");
    }
    var theta = parseFloat(m[1]), mid = !!m[2], count = parseInt(m[3] || "1", 10);
    if (count < 1) throw new LayupError("layup: repeat count must be at least 1 in '" + item + "'");
    var seq;
    if (sign === "pm") seq = repeat([theta, -theta], count);
    else if (sign === "mp") seq = repeat([-theta, theta], count);
    else seq = repeat([theta], count);
    if (mid && (sign || count !== 1)) {
      throw new LayupError("layup: mid-ply marker 'b' applies to a single ply, got '" + item + "'");
    }
    return { seq: seq, mid: mid };
  }

  function parseItems(text) { return splitTop(text).map(parseItem); }

  /** Full list of ply angles in degrees, bottom to top. */
  function parseLayup(spec) {
    if (typeof spec !== "string") throw new LayupError("layup: expected a notation string such as '[45/-45/0/90]s'");
    var text = spec.trim().replace(/ /g, "").replace(/,/g, "/");
    var m = /^\[(.*)\](\d+)?([sStT])?(\d+)?$/.exec(text);
    if (!m) {
      throw new LayupError("layup: cannot read '" + spec + "' — expected brackets with an " +
                           "optional suffix, e.g. '[45/-45/0/90]s' or '[0/90]2s'");
    }
    var items = parseItems(m[1]), pre = m[2], mode = m[3], post = m[4];
    var mids = [], i;
    for (i = 0; i < items.length; i++) if (items[i].mid) mids.push(i);
    var symmetric = !!mode && mode.toLowerCase() === "s";
    if (mids.length) {
      if (!symmetric || mids.length !== 1 || mids[0] !== items.length - 1) {
        throw new LayupError("layup: the mid-ply marker 'b' is only valid on the last " +
                             "ply of a symmetric layup, e.g. '[0/45/90b]s'");
      }
      if (pre || post) throw new LayupError("layup: a mid-ply marker cannot be combined with a repeat count");
    }
    var half = [];
    for (i = 0; i < items.length; i++) half = half.concat(items[i].seq);
    half = repeat(half, parseInt(pre || "1", 10));
    var full = half;
    if (symmetric) {
      var mirror = (mids.length ? half.slice(0, -1) : half.slice()).reverse();
      full = half.concat(mirror);
    }
    full = repeat(full, parseInt(post || "1", 10));
    if (!full.length) throw new LayupError("layup: no plies");
    if (full.length > 400) throw new LayupError("layup: " + full.length + " plies is more than the 400-ply limit");
    return full.map(normalizeAngle);
  }

  function fmtAngle(a) { return String(Math.round(a * 1e6) / 1e6); }

  /** Compact run-length description, e.g. '45/-45/0_2/90'. */
  function describe(angles) {
    var out = [], i = 0;
    while (i < angles.length) {
      var j = i;
      while (j + 1 < angles.length && angles[j + 1] === angles[i]) j++;
      var n = j - i + 1;
      out.push(n === 1 ? fmtAngle(angles[i]) : fmtAngle(angles[i]) + "_" + n);
      i = j + 1;
    }
    return out.join("/");
  }

  // ---- small dense linear algebra ------------------------------------------------
  function zeros3() { return [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; }

  function matVec3(m, v) {
    return [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]];
  }

  /** Solve M x = rhs by Gaussian elimination with partial pivoting (M: array of rows). */
  function solve(M, rhs) {
    var n = rhs.length, a = M.map(function (r) { return r.slice(); }), b = rhs.slice(), i, j, k;
    for (k = 0; k < n; k++) {
      var piv = k;
      for (i = k + 1; i < n; i++) if (Math.abs(a[i][k]) > Math.abs(a[piv][k])) piv = i;
      if (a[piv][k] === 0) throw new Error("singular matrix");
      if (piv !== k) { var t = a[k]; a[k] = a[piv]; a[piv] = t; var tb = b[k]; b[k] = b[piv]; b[piv] = tb; }
      for (i = k + 1; i < n; i++) {
        var f = a[i][k] / a[k][k];
        if (f === 0) continue;
        for (j = k; j < n; j++) a[i][j] -= f * a[k][j];
        b[i] -= f * b[k];
      }
    }
    var x = new Array(n);
    for (i = n - 1; i >= 0; i--) {
      var s = b[i];
      for (j = i + 1; j < n; j++) s -= a[i][j] * x[j];
      x[i] = s / a[i][i];
    }
    return x;
  }

  // ---- classical laminate theory (plygate/laminate/clt.py) -----------------------
  function reducedStiffness(e1, e2, g12, nu12) {
    var nu21 = nu12 * e2 / e1, d = 1.0 - nu12 * nu21;
    if (d <= 0) throw new Error("non-physical lamina: 1 - nu12*nu21 = " + d);
    return [[e1 / d, nu12 * e2 / d, 0], [nu12 * e2 / d, e2 / d, 0], [0, 0, g12]];
  }

  function transformedStiffness(q, angleDeg) {
    var t = angleDeg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    var q11 = q[0][0], q12 = q[0][1], q22 = q[1][1], q66 = q[2][2];
    var c2 = c * c, s2 = s * s;
    var qb11 = q11 * c2 * c2 + 2 * (q12 + 2 * q66) * s2 * c2 + q22 * s2 * s2;
    var qb12 = (q11 + q22 - 4 * q66) * s2 * c2 + q12 * (s2 * s2 + c2 * c2);
    var qb22 = q11 * s2 * s2 + 2 * (q12 + 2 * q66) * s2 * c2 + q22 * c2 * c2;
    var qb16 = (q11 - q12 - 2 * q66) * s * c2 * c + (q12 - q22 + 2 * q66) * s2 * s * c;
    var qb26 = (q11 - q12 - 2 * q66) * s2 * s * c + (q12 - q22 + 2 * q66) * s * c2 * c;
    var qb66 = (q11 + q22 - 2 * q12 - 2 * q66) * s2 * c2 + q66 * (s2 * s2 + c2 * c2);
    return [[qb11, qb12, qb16], [qb12, qb22, qb26], [qb16, qb26, qb66]];
  }

  function toMaterialStress(sig, angleDeg) {
    var t = angleDeg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    return [c * c * sig[0] + s * s * sig[1] + 2 * s * c * sig[2],
            s * s * sig[0] + c * c * sig[1] - 2 * s * c * sig[2],
            -s * c * sig[0] + s * c * sig[1] + (c * c - s * s) * sig[2]];
  }

  /** A (N/m), B (N), D (N m) for plies of one material and thickness. */
  function abd(angles, t, q) {
    var n = angles.length, h = n * t;
    var A = zeros3(), B = zeros3(), D = zeros3(), qbars = [], z = [];
    for (var k = 0; k <= n; k++) z.push(k * t - h / 2);
    for (k = 0; k < n; k++) {
      var qb = transformedStiffness(q, angles[k]);
      qbars.push(qb);
      var z0 = z[k], z1 = z[k + 1];
      for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) {
        A[i][j] += qb[i][j] * (z1 - z0);
        B[i][j] += qb[i][j] * (z1 * z1 - z0 * z0) / 2;
        D[i][j] += qb[i][j] * (z1 * z1 * z1 - z0 * z0 * z0) / 3;
      }
    }
    return { A: A, B: B, D: D, z: z, qbars: qbars, h: h };
  }

  function abdMatrix(A, B, D) {
    var M = [];
    for (var i = 0; i < 3; i++) M.push(A[i].concat(B[i]));
    for (i = 0; i < 3; i++) M.push(B[i].concat(D[i]));
    return M;
  }

  function inverse(M) {
    var n = M.length, cols = [], i, j;
    for (j = 0; j < n; j++) {
      var e = new Array(n).fill(0); e[j] = 1;
      cols.push(solve(M, e));
    }
    var out = [];
    for (i = 0; i < n; i++) { out.push([]); for (j = 0; j < n; j++) out[i].push(cols[j][i]); }
    return out;
  }

  // ---- Tsai-Wu (plygate/laminate/failure.py) -------------------------------------
  function quadraticRatio(a, b) {
    if (a <= 0) return b > 0 ? 1.0 / b : Infinity;
    return (-b + Math.sqrt(b * b + 4.0 * a)) / (2.0 * a);
  }

  function tsaiWu(sig, st) {
    var s1 = sig[0], s2 = sig[1], t12 = sig[2];
    var f1 = 1 / st.xt - 1 / st.xc, f2 = 1 / st.yt - 1 / st.yc;
    var f11 = 1 / (st.xt * st.xc), f22 = 1 / (st.yt * st.yc), f66 = 1 / (st.s * st.s);
    var f12 = -0.5 * Math.sqrt(f11 * f22);
    var a = f11 * s1 * s1 + f22 * s2 * s2 + f66 * t12 * t12 + 2 * f12 * s1 * s2;
    return quadraticRatio(a, f1 * s1 + f2 * s2);
  }

  function modeClass(sig, st) {
    var s1 = sig[0], s2 = sig[1], t12 = sig[2];
    var fiber = s1 >= 0 ? s1 / st.xt : -s1 / st.xc;
    var matrix = Math.max(s2 >= 0 ? s2 / st.yt : -s2 / st.yc, Math.abs(t12) / st.s);
    return fiber >= matrix ? "fiber" : "matrix";
  }

  // ---- layup design rules (plygate/laminate/rules.py, default settings) ----------
  function pct(v) { return v.toFixed(1); }

  function evaluateRules(angles) {
    var n = angles.length, out = [], i;
    function add(id, severity, ok, message, notApplicable) {
      out.push({ id: id, status: notApplicable ? "info" : (ok ? "pass" : severity), message: message });
    }
    var mirror = true;
    for (i = 0; i < Math.floor(n / 2); i++) {
      if (Math.abs(angles[i] - angles[n - 1 - i]) >= TOL) { mirror = false; break; }
    }
    add("symmetric", "marginal", mirror, mirror ? "symmetric about the midplane" :
        "not symmetric about the midplane: stretching and bending are coupled " +
        "(B is non-zero), so the part will warp on cool-down from cure and bend under in-plane load");

    var keys = [], share = {};
    angles.forEach(function (a) {
      if (!(a in share)) { share[a] = 0; keys.push(a); }
      share[a] += 100 / n;
    });
    keys.sort(function (p, q) { return p - q; });
    var unbalanced = [];
    keys.forEach(function (a) {
      if (Math.abs(a) < TOL || Math.abs(Math.abs(a) - 90) < TOL) return;
      var partner = (-a in share) ? share[-a] : 0;
      if (Math.abs(partner - share[a]) > 1e-6 && a > 0) {
        unbalanced.push("+" + fmtAngle(a) + ": " + pct(share[a]) + "% vs -" + fmtAngle(a) + ": " + pct(partner) + "%");
      } else if (a < 0 && !(-a in share)) {
        unbalanced.push("-" + fmtAngle(-a) + ": " + pct(share[a]) + "% has no +" + fmtAngle(-a) + " partner");
      }
    });
    add("balanced", "marginal", !unbalanced.length, !unbalanced.length ?
        "balanced: every +θ ply has a -θ partner" :
        "not balanced (" + unbalanced.join("; ") + "): in-plane loads produce shear distortion (A16, A26 are non-zero)");

    var standard = keys.every(function (a) {
      return STANDARD_ANGLES.some(function (s) { return Math.abs(a - s) < TOL; });
    });
    if (standard) {
      var short = [];
      STANDARD_ANGLES.forEach(function (s) {
        var v = 0;
        keys.forEach(function (a) { if (Math.abs(a - s) < TOL) v = share[a]; });
        if (v < 10 - 1e-9) short.push(fmtAngle(s) + "°: " + pct(v) + "%");
      });
      add("ten_percent", "marginal", !short.length, !short.length ?
          "at least 10% of plies in each of 0, +45, -45 and 90" :
          "fewer than 10% of plies in: " + short.join(", ") + " — the laminate has little " +
          "fiber-dominated strength in that direction and relies on the matrix for secondary and unplanned loads");
    } else {
      add("ten_percent", "marginal", true,
          "not evaluated: the layup uses angles outside the 0/±45/90 family", true);
    }

    var best = 0, bestAngle = null, run = 0, prev = null;
    angles.forEach(function (a) {
      run = (prev !== null && Math.abs(a - prev) < TOL) ? run + 1 : 1;
      prev = a;
      if (run > best) { best = run; bestAngle = a; }
    });
    add("max_contiguous", "marginal", best <= 4, best <= 4 ?
        "no more than 4 adjacent plies of one orientation (longest run: " + best + ")" :
        best + " adjacent plies at " + fmtAngle(bestAngle) + "° (limit 4): thick blocks of one " +
        "orientation raise interlaminar stresses and promote matrix cracking and edge splitting");

    var topAngle = keys[0], topShare = share[keys[0]];
    keys.forEach(function (a) { if (share[a] > topShare) { topShare = share[a]; topAngle = a; } });
    add("max_percent", "info", topShare <= 60 + 1e-9, topShare <= 60 + 1e-9 ?
        "no more than 60% of plies in any one direction (largest: " + pct(topShare) + "% at " + fmtAngle(topAngle) + "°)" :
        pct(topShare) + "% of plies are at " + fmtAngle(topAngle) + "° (guideline: at most 60% in any one " +
        "direction): highly directional laminates are weak off-axis and split easily, especially at fastened joints");

    var outerOk = Math.abs(Math.abs(angles[0]) - 45) < TOL && Math.abs(Math.abs(angles[n - 1]) - 45) < TOL;
    add("outer_plies_45", "info", outerOk, outerOk ? "±45 plies on both outer surfaces" :
        "outer plies are " + fmtAngle(angles[0]) + "° and " + fmtAngle(angles[n - 1]) + "°; a ±45 pair at " +
        "each surface is preferred: it shields the primary load-carrying plies from surface damage and raises buckling resistance");
    return { rules: out, shares: share, angles: keys };
  }

  // ---- symmetric eigenproblem: Householder tridiagonalisation + implicit QL ------
  /** Eigenvalues d and eigenvectors (columns of z, row-major n x n) of a symmetric matrix. */
  function symEig(input, n) {
    var a = Float64Array.from(input), z = new Float64Array(n * n);
    var v = new Float64Array(n), p = new Float64Array(n), i, j, k, r;
    for (i = 0; i < n; i++) z[i * n + i] = 1;
    for (k = 0; k < n - 2; k++) {
      var norm2 = 0;
      for (i = k + 1; i < n; i++) norm2 += a[i * n + k] * a[i * n + k];
      var norm = Math.sqrt(norm2);
      if (norm === 0) continue;
      var alpha = a[(k + 1) * n + k] > 0 ? -norm : norm, vn2 = 0;
      for (i = k + 1; i < n; i++) v[i] = a[i * n + k];
      v[k + 1] -= alpha;
      for (i = k + 1; i < n; i++) vn2 += v[i] * v[i];
      if (vn2 === 0) continue;
      var inv = 1 / Math.sqrt(vn2), kk = 0;
      for (i = k + 1; i < n; i++) v[i] *= inv;
      for (i = k + 1; i < n; i++) {
        var s = 0;
        for (j = k + 1; j < n; j++) s += a[i * n + j] * v[j];
        p[i] = s; kk += v[i] * s;
      }
      for (i = k + 1; i < n; i++) p[i] -= kk * v[i];
      for (i = k + 1; i < n; i++) for (j = k + 1; j < n; j++) {
        a[i * n + j] -= 2 * (v[i] * p[j] + p[i] * v[j]);
      }
      a[(k + 1) * n + k] = a[k * n + k + 1] = alpha;
      for (i = k + 2; i < n; i++) a[i * n + k] = a[k * n + i] = 0;
      for (r = 0; r < n; r++) {
        var q = 0;
        for (j = k + 1; j < n; j++) q += z[r * n + j] * v[j];
        q *= 2;
        for (j = k + 1; j < n; j++) z[r * n + j] -= q * v[j];
      }
    }
    var d = new Float64Array(n), e = new Float64Array(n);
    for (i = 0; i < n; i++) { d[i] = a[i * n + i]; e[i] = i < n - 1 ? a[(i + 1) * n + i] : 0; }
    var EPS = 2.220446049250313e-16;
    for (var l = 0; l < n; l++) {
      var iter = 0, m;
      do {
        for (m = l; m < n - 1; m++) {
          if (Math.abs(e[m]) <= EPS * (Math.abs(d[m]) + Math.abs(d[m + 1]))) break;
        }
        if (m !== l) {
          if (iter++ === 80) throw new Error("eigenvalue iteration did not converge");
          var g = (d[l + 1] - d[l]) / (2 * e[l]);
          var rr = Math.hypot(g, 1);
          g = d[m] - d[l] + e[l] / (g + (g >= 0 ? Math.abs(rr) : -Math.abs(rr)));
          var sn = 1, c = 1, pp = 0, f, b;
          for (i = m - 1; i >= l; i--) {
            f = sn * e[i]; b = c * e[i];
            rr = Math.hypot(f, g);
            e[i + 1] = rr;
            if (rr === 0) { d[i + 1] -= pp; e[m] = 0; break; }
            sn = f / rr; c = g / rr;
            g = d[i + 1] - pp;
            rr = (d[i] - g) * sn + 2 * c * b;
            pp = sn * rr;
            d[i + 1] = g + pp;
            g = c * rr - b;
            for (k = 0; k < n; k++) {
              f = z[k * n + i + 1];
              z[k * n + i + 1] = sn * z[k * n + i] + c * f;
              z[k * n + i] = c * z[k * n + i] - sn * f;
            }
          }
          if (rr === 0 && i >= l) continue;
          d[l] -= pp; e[l] = g; e[m] = 0;
        }
      } while (m !== l);
    }
    return { values: d, vectors: z };
  }

  // ---- panel buckling (plygate/laminate/buckling.py) ---------------------------------
  var glCache = {};
  function gaussLegendre(n) {
    if (glCache[n]) return glCache[n];
    var x = new Float64Array(n), w = new Float64Array(n);
    for (var i = 0; i < Math.floor((n + 1) / 2); i++) {
      var z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), z1, pp;
      do {
        var p1 = 1, p2 = 0;
        for (var j = 1; j <= n; j++) { var p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
        pp = n * (z * p1 - p2) / (z * z - 1);
        z1 = z; z = z1 - p1 / pp;
      } while (Math.abs(z - z1) > 1e-15);
      x[i] = -z; x[n - 1 - i] = z;
      w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
    }
    return (glCache[n] = { x: x, w: w });
  }

  /** f, f', f'' of 1-D basis function k (1-based) at x. */
  function basis(kind, k, length, x) {
    var w = Math.PI / length, th = w * x;
    if (kind === "s") {
      return [Math.sin(k * th), k * w * Math.cos(k * th), -(k * w) * (k * w) * Math.sin(k * th)];
    }
    var lo = k - 1, hi = k + 1;
    return [0.5 * (Math.cos(lo * th) - Math.cos(hi * th)),
            0.5 * w * (-lo * Math.sin(lo * th) + hi * Math.sin(hi * th)),
            0.5 * w * w * (-lo * lo * Math.cos(lo * th) + hi * hi * Math.cos(hi * th))];
  }

  /** I[p][q][i*n + k] = integral of f_i^(p) f_k^(q) over [0, length]. */
  function oneD(kind, n, length) {
    var gl = gaussLegendre(6 * n + 48), np = gl.x.length, vals = [[], [], []], p, q, i, k, g;
    for (i = 0; i < n; i++) {
      var f = [new Float64Array(np), new Float64Array(np), new Float64Array(np)];
      for (g = 0; g < np; g++) {
        var b = basis(kind, i + 1, length, 0.5 * length * (gl.x[g] + 1));
        f[0][g] = b[0]; f[1][g] = b[1]; f[2][g] = b[2];
      }
      for (p = 0; p < 3; p++) vals[p].push(f[p]);
    }
    var I = [];
    for (p = 0; p < 3; p++) {
      I.push([]);
      for (q = 0; q < 3; q++) {
        var M = new Float64Array(n * n);
        for (i = 0; i < n; i++) for (k = 0; k < n; k++) {
          var s = 0, fi = vals[p][i], fk = vals[q][k];
          for (g = 0; g < np; g++) s += fi[g] * 0.5 * length * gl.w[g] * fk[g];
          M[i * n + k] = s;
        }
        I[p].push(M);
      }
    }
    return I;
  }

  function defaultTerms(a, b) {
    return [Math.min(24, Math.max(10, Math.ceil(3.0 * a / b) + 6)),
            Math.min(24, Math.max(10, Math.ceil(3.0 * b / a) + 6))];
  }

  function addKron(out, coef, X, mx, Y, my) {
    if (coef === 0) return;
    var n = mx * my;
    for (var i = 0; i < mx; i++) for (var k = 0; k < mx; k++) {
      var xv = coef * X[i * mx + k];
      if (xv === 0) continue;
      for (var j = 0; j < my; j++) {
        var row = (i * my + j) * n + k * my;
        for (var l = 0; l < my; l++) out[row + l] += xv * Y[j * my + l];
      }
    }
  }

  function symmetrize(M, n) {
    for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) {
      var v = 0.5 * (M[i * n + j] + M[j * n + i]);
      M[i * n + j] = M[j * n + i] = v;
    }
    return M;
  }

  /** Prepared panel: stiffness factorised once, loads applied afterwards. */
  function prepareBuckling(D, a, b, edges, terms) {
    var kinds = EDGES[edges];
    if (!kinds) throw new Error("unknown edges '" + edges + "'");
    var t = terms || defaultTerms(a, b), mx = t[0], my = t[1], n = mx * my;
    var X = oneD(kinds[0], mx, a), Y = oneD(kinds[1], my, b);
    var K = new Float64Array(n * n);
    addKron(K, D[0][0], X[2][2], mx, Y[0][0], my);
    addKron(K, D[0][1], X[2][0], mx, Y[0][2], my);
    addKron(K, D[0][1], X[0][2], mx, Y[2][0], my);
    addKron(K, D[1][1], X[0][0], mx, Y[2][2], my);
    addKron(K, 4 * D[2][2], X[1][1], mx, Y[1][1], my);
    addKron(K, 2 * D[0][2], X[2][1], mx, Y[0][1], my);
    addKron(K, 2 * D[0][2], X[1][2], mx, Y[1][0], my);
    addKron(K, 2 * D[1][2], X[0][1], mx, Y[2][1], my);
    addKron(K, 2 * D[1][2], X[1][0], mx, Y[1][2], my);
    symmetrize(K, n);
    // Cholesky K = L L^T (lower, row-major)
    var L = new Float64Array(n * n), i, j, k, s;
    for (j = 0; j < n; j++) {
      s = K[j * n + j];
      for (k = 0; k < j; k++) s -= L[j * n + k] * L[j * n + k];
      if (s <= 0) throw new Error("bending stiffness is not positive definite");
      var ljj = Math.sqrt(s);
      L[j * n + j] = ljj;
      for (i = j + 1; i < n; i++) {
        s = K[i * n + j];
        for (k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
        L[i * n + j] = s / ljj;
      }
    }
    // C_g = L^-1 (-G_g) L^-T for the unit geometric matrices of Nx, Ny, Nxy
    function reduce(G) {
      symmetrize(G, n);
      var W = new Float64Array(n * n), C = new Float64Array(n * n), c, r;
      for (c = 0; c < n; c++) {           // W = L^-1 (-G)
        for (r = 0; r < n; r++) {
          s = -G[r * n + c];
          for (k = 0; k < r; k++) s -= L[r * n + k] * W[k * n + c];
          W[r * n + c] = s / L[r * n + r];
        }
      }
      for (r = 0; r < n; r++) {           // C = W L^-T  (solve L C^T = W^T row by row)
        for (c = 0; c < n; c++) {
          s = W[r * n + c];
          for (k = 0; k < c; k++) s -= L[c * n + k] * C[r * n + k];
          C[r * n + c] = s / L[c * n + c];
        }
      }
      return symmetrize(C, n);
    }
    var Gx = new Float64Array(n * n), Gy = new Float64Array(n * n), Gxy = new Float64Array(n * n);
    addKron(Gx, 1, X[1][1], mx, Y[0][0], my);
    addKron(Gy, 1, X[0][0], mx, Y[1][1], my);
    addKron(Gxy, 1, X[1][0], mx, Y[0][1], my);
    addKron(Gxy, 1, X[0][1], mx, Y[1][0], my);
    return { n: n, mx: mx, my: my, a: a, b: b, kinds: kinds, L: L,
             Cx: reduce(Gx), Cy: reduce(Gy), Cxy: reduce(Gxy) };
  }

  /** Smallest positive load factor and its mode for loads in N/m (tension positive). */
  function solveBuckling(prep, nx, ny, nxy) {
    if (nx === 0 && ny === 0 && nxy === 0) return { factor: Infinity, mode: null };
    var n = prep.n, C = new Float64Array(n * n), i, k;
    for (i = 0; i < n * n; i++) C[i] = nx * prep.Cx[i] + ny * prep.Cy[i] + nxy * prep.Cxy[i];
    var eig = symEig(C, n), best = 0, scale = 0;
    for (i = 0; i < n; i++) {
      if (eig.values[i] > eig.values[best]) best = i;
      scale = Math.max(scale, Math.abs(eig.values[i]));
    }
    var mu = eig.values[best];
    if (mu <= 1e-9 * Math.max(scale, 1e-300)) return { factor: Infinity, mode: null };
    // mode coefficients: solve L^T coef = y
    var coef = new Float64Array(n), L = prep.L;
    for (i = n - 1; i >= 0; i--) {
      var s = eig.vectors[i * n + best];
      for (k = i + 1; k < n; k++) s -= L[k * n + i] * coef[k];
      coef[i] = s / L[i * n + i];
    }
    return { factor: 1 / mu, mode: { coef: coef, mx: prep.mx, my: prep.my, a: prep.a, b: prep.b, kinds: prep.kinds } };
  }

  /** Mode shape sampled on a (nxPts x nyPts) grid, scaled so the largest deflection is +1. */
  function modeShape(mode, nxPts, nyPts) {
    var fx = [], fy = [], i, j, m, n;
    for (m = 0; m < mode.mx; m++) {
      fx.push(new Float64Array(nxPts));
      for (i = 0; i < nxPts; i++) fx[m][i] = basis(mode.kinds[0], m + 1, mode.a, mode.a * i / (nxPts - 1))[0];
    }
    for (n = 0; n < mode.my; n++) {
      fy.push(new Float64Array(nyPts));
      for (j = 0; j < nyPts; j++) fy[n][j] = basis(mode.kinds[1], n + 1, mode.b, mode.b * j / (nyPts - 1))[0];
    }
    var w = new Float32Array(nxPts * nyPts), peak = 0, peakAbs = 0;
    for (i = 0; i < nxPts; i++) for (j = 0; j < nyPts; j++) {
      var s = 0;
      for (m = 0; m < mode.mx; m++) {
        var xv = fx[m][i];
        if (xv === 0) continue;
        for (n = 0; n < mode.my; n++) s += mode.coef[m * mode.my + n] * xv * fy[n][j];
      }
      w[i * nyPts + j] = s;
      if (Math.abs(s) > peakAbs) { peakAbs = Math.abs(s); peak = s; }
    }
    if (peakAbs > 0) for (i = 0; i < w.length; i++) w[i] /= peak;
    return w;
  }

  // ---- the screen (plygate/laminate/screen.py, default settings) ---------------------
  function marginStatus(ms, marginal) { return ms < 0 ? "fail" : (ms < marginal ? "marginal" : "pass"); }
  function worst(statuses) {
    return statuses.indexOf("fail") >= 0 ? "fail" : (statuses.indexOf("marginal") >= 0 ? "marginal" : "pass");
  }
  function signed(v) { return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2); }

  /**
   * cfg: { material: {e1_gpa, e2_gpa, g12_gpa, nu12, ply_thickness_mm, xt_mpa, xc_mpa, yt_mpa, yc_mpa, s12_mpa},
   *        layup: "[45/-45/0/90]2s", ply_thickness_mm (optional override),
   *        panel: {a_mm, b_mm, edges} or null,
   *        load: {nx, ny, nxy} in N/mm (a limit load case) or null,
   *        factor_of_safety (1.5), strength_knockdown (1.0), marginal_margin (0.10) }
   * cache: optional object reused between calls to skip refactorising the panel.
   */
  function screen(cfg, cache) {
    var mat = cfg.material, fos = cfg.factor_of_safety == null ? 1.5 : cfg.factor_of_safety;
    var knock = cfg.strength_knockdown == null ? 1.0 : cfg.strength_knockdown;
    var marginal = cfg.marginal_margin == null ? 0.10 : cfg.marginal_margin;
    var angles = parseLayup(cfg.layup);
    var t = (cfg.ply_thickness_mm || mat.ply_thickness_mm) * 1e-3;
    if (!(t > 0)) throw new LayupError("material: no ply thickness; set ply_thickness_mm");
    var res = { angles: angles, sequence: describe(angles), n_plies: angles.length,
                thickness_mm: angles.length * t * 1e3, findings: [], reasons: [] };
    var statuses = [];
    var nu21 = mat.nu12 * mat.e2_gpa / mat.e1_gpa;
    if (1 - mat.nu12 * nu21 <= 0) {
      res.verdict = "OUT_OF_ENVELOPE";
      res.reasons = ["material is non-physical: 1 - nu12*nu21 <= 0"];
      return res;
    }
    var q = reducedStiffness(mat.e1_gpa * 1e9, mat.e2_gpa * 1e9, mat.g12_gpa * 1e9, mat.nu12);
    var lam = abd(angles, t, q), A = lam.A, B = lam.B, D = lam.D, h = lam.h;
    var M6 = abdMatrix(A, B, D), inv = inverse(M6);
    res.A = A; res.B = B; res.D = D;
    res.engineering = { Ex_gpa: 1 / (h * inv[0][0]) / 1e9, Ey_gpa: 1 / (h * inv[1][1]) / 1e9,
                        Gxy_gpa: 1 / (h * inv[2][2]) / 1e9, nuxy: -inv[0][1] / inv[0][0] };

    var rules = evaluateRules(angles);
    res.rules = rules.rules; res.shares = rules.shares;
    statuses.push(worst(rules.rules.map(function (r) { return r.status; })));
    rules.rules.forEach(function (r) {
      if (r.status === "fail" || r.status === "marginal") res.reasons.push("design rule '" + r.id + "': " + r.message);
    });
    var symmetric = rules.rules[0].status === "pass";

    var load = cfg.load, hasLoad = !!load && (load.nx !== 0 || load.ny !== 0 || load.nxy !== 0);
    var N = load ? [load.nx * 1e3, load.ny * 1e3, load.nxy * 1e3] : [0, 0, 0];
    var st = { xt: mat.xt_mpa * 1e6 * knock, xc: mat.xc_mpa * 1e6 * knock, yt: mat.yt_mpa * 1e6 * knock,
               yc: mat.yc_mpa * 1e6 * knock, s: mat.s12_mpa * 1e6 * knock };
    if (load) {
      var sol = solve(M6, N.concat([0, 0, 0])), eps0 = sol.slice(0, 3), kappa = sol.slice(3);
      var ratio = Infinity, fiberRatio = Infinity, crit = null, perPly = [];
      for (var k = 0; k < angles.length; k++) {
        var plyBest = Infinity;
        for (var side = 0; side < 2; side++) {
          var zz = lam.z[k + side];
          var eps = [eps0[0] + zz * kappa[0], eps0[1] + zz * kappa[1], eps0[2] + zz * kappa[2]];
          var s12 = toMaterialStress(matVec3(lam.qbars[k], eps), angles[k]);
          var r = tsaiWu(s12, st);
          if (r < ratio) { ratio = r; crit = { ply: k + 1, angle_deg: angles[k], location: side ? "top" : "bottom", stress_12: s12 }; }
          if (r < plyBest) plyBest = r;
          if (s12[0] > 0) fiberRatio = Math.min(fiberRatio, st.xt / s12[0]);
          else if (s12[0] < 0) fiberRatio = Math.min(fiberRatio, st.xc / -s12[0]);
        }
        perPly.push(plyBest);
      }
      res.strength = { per_ply_ratio: perPly, factor_of_safety: fos };
      if (!isFinite(ratio)) {
        res.strength.status = "pass"; res.strength.note = "no stress in any ply for this load";
        statuses.push("pass");
      } else {
        var ms = ratio / fos - 1, fiberMs = fiberRatio / fos - 1, mc = modeClass(crit.stress_12, st);
        var status = marginStatus(ms, marginal);
        crit.mode_class = mc;
        res.strength.status = status; res.strength.strength_ratio = ratio; res.strength.margin_of_safety = ms;
        res.strength.fiber_strength_ratio = fiberRatio; res.strength.fiber_margin_of_safety = fiberMs;
        res.strength.critical = crit;
        statuses.push(status);
        if (status !== "pass") {
          var extra = (status === "fail" && mc === "matrix" && fiberMs >= 0) ?
            ". This is a matrix-dominated mode (onset of matrix cracking, not rupture): the fibers keep a margin of " + signed(fiberMs) : "";
          res.reasons.push("strength: the load case " + (status === "fail" ? "fails" : "has a thin margin on") +
            " first-ply failure by Tsai-Wu: margin of safety " + signed(ms) + " (strength ratio " + ratio.toFixed(2) +
            " against a factor of " + fos + "); critical ply " + crit.ply + " (" + fmtAngle(crit.angle_deg) + "°, " +
            crit.location + ")" + extra);
        }
        if (mc === "fiber" && crit.stress_12[0] < 0 && ms < 0.25 && knock >= 1.0) {
          res.findings.push({ severity: "info", check: "compression_strength",
            message: "the load is governed by fiber compression and no strength knockdown is set. With mean lamina " +
                     "strengths, first-ply failure exceeded the measured compression strength of two of three public " +
                     "IM7/8552 laminates by 7 to 8%: apply the knockdown or design strain cutoff your stress group uses" });
        }
      }
    } else {
      res.strength = { status: "not_evaluated" };
      res.findings.push({ severity: "info", check: "loads",
        message: "no load was given, so strength and buckling were not evaluated; a PASS here means only that the layup follows the design rules" });
    }

    var panel = cfg.panel;
    if (panel && load) {
      var a = panel.a_mm * 1e-3, b = panel.b_mm * 1e-3, edges = panel.edges || "simply_supported";
      var ratioST = Math.min(a, b) / h;
      var bk = { span_to_thickness: ratioST, edges: edges, edges_description: EDGE_LABELS[edges] };
      res.buckling = bk;
      if (edges !== "simply_supported") {
        res.findings.push({ severity: "info", check: "buckling_edges",
          message: "buckling assumes " + EDGE_LABELS[edges] + ". Real supports are never fully clamped, so this is " +
                   "an upper estimate; simply supported edges give the conservative one" });
      }
      if (ratioST < SPAN_THICKNESS_MIN) {
        bk.status = "not_evaluated";
        res.findings.push({ severity: "marginal", check: "buckling_thin_plate",
          message: "panel span-to-thickness ratio is " + ratioST.toFixed(1) + "; thin-plate theory over-predicts the " +
                   "buckling load of panels this thick (by 14% at a ratio of 20 and 54% at 10), so the buckling check " +
                   "was not evaluated. Buckling of this panel needs shear-deformable analysis." });
      } else {
        if (ratioST < SPAN_THICKNESS_OK) {
          res.findings.push({ severity: "marginal", check: "buckling_thin_plate",
            message: "panel span-to-thickness ratio is " + ratioST.toFixed(1) + ", below 50: thin-plate theory " +
                     "over-predicts the buckling load here (by about 2% at 50, rising to 14% at 20), so buckling margins are optimistic" });
        }
        var Deff = D;
        if (!symmetric) {
          Deff = zeros3();
          for (var c = 0; c < 3; c++) {
            var col = solve(A, [B[0][c], B[1][c], B[2][c]]);
            for (var rr = 0; rr < 3; rr++) Deff[rr][c] = D[rr][c] - (B[rr][0] * col[0] + B[rr][1] * col[1] + B[rr][2] * col[2]);
          }
          res.findings.push({ severity: "marginal", check: "buckling_unsymmetric",
            message: "the laminate is not symmetric: buckling uses the reduced bending stiffness D - B A^-1 B, an " +
                     "approximation that ignores the prebuckling bending an unsymmetric laminate undergoes" });
        }
        var key = JSON.stringify([Deff, a, b, edges]);
        var prep = cache && cache.key === key ? cache.prep : prepareBuckling(Deff, a, b, edges);
        if (cache) { cache.key = key; cache.prep = prep; }
        var out = solveBuckling(prep, N[0], N[1], N[2]);
        if (!isFinite(out.factor)) {
          bk.status = "pass"; bk.note = "no compressive or shear in-plane load: cannot buckle";
          statuses.push("pass");
        } else {
          var bms = out.factor / fos - 1;
          bk.status = marginStatus(bms, marginal); bk.load_factor = out.factor; bk.margin_of_safety = bms; bk.mode = out.mode;
          statuses.push(bk.status);
          if (bk.status !== "pass") {
            res.reasons.push("buckling: the load case " + (bk.status === "fail" ? "buckles" : "has a thin buckling margin") +
              ": the panel buckles at " + out.factor.toFixed(2) + "x the applied load against a factor of " + fos +
              " (margin of safety " + signed(bms) + ")");
          }
        }
      }
    } else if (load) {
      res.buckling = { status: "not_evaluated", note: "no panel dimensions given" };
      if (N[0] < 0 || N[1] < 0 || N[2] !== 0) {
        res.findings.push({ severity: "info", check: "buckling",
          message: "compressive or shear loads are present but no panel dimensions were given, so buckling was not checked" });
      }
    }

    res.findings.forEach(function (f) {
      if (f.severity === "marginal") { statuses.push("marginal"); res.reasons.push("envelope: " + f.message); }
    });
    if (statuses.indexOf("fail") >= 0) res.verdict = "FAIL";
    else if (statuses.indexOf("marginal") >= 0) res.verdict = "MARGINAL";
    else {
      res.verdict = "PASS";
      var done = ["layup design rules"];
      if (load) {
        done.push("first-ply failure (Tsai-Wu)");
        if (res.buckling && res.buckling.status === "pass") done.push("panel buckling");
      }
      res.reasons = ["all checks passed: " + done.join(", ")];
    }
    res.has_load = hasLoad;
    return res;
  }

  /** The YAML config that gives the same screen from the command line. */
  function toYaml(cfg, materialName) {
    var L = ["name: my-panel"], m = cfg.material, load = cfg.load, p = cfg.panel;
    if (materialName) L.push("material: " + materialName);
    else {
      L.push("material:", "  name: my-material", "  e1_gpa: " + m.e1_gpa, "  e2_gpa: " + m.e2_gpa,
             "  g12_gpa: " + m.g12_gpa, "  nu12: " + m.nu12, "  ply_thickness_mm: " + m.ply_thickness_mm,
             "  xt_mpa: " + m.xt_mpa, "  xc_mpa: " + m.xc_mpa, "  yt_mpa: " + m.yt_mpa,
             "  yc_mpa: " + m.yc_mpa, "  s12_mpa: " + m.s12_mpa);
    }
    if (cfg.ply_thickness_mm) L.push("ply_thickness_mm: " + cfg.ply_thickness_mm);
    L.push('layup: "' + cfg.layup.trim() + '"');
    if (p) {
      L.push("panel:", "  a_mm: " + p.a_mm, "  b_mm: " + p.b_mm);
      if (p.edges && p.edges !== "simply_supported") L.push("  edges: " + p.edges);
    }
    if (load) {
      L.push("loads:", "  - name: LC1", "    type: limit", "    nx: " + load.nx);
      if (load.ny) L.push("    ny: " + load.ny);
      if (load.nxy) L.push("    nxy: " + load.nxy);
    }
    L.push("criteria:", "  failure: tsai_wu", "  factor_of_safety: " + (cfg.factor_of_safety == null ? 1.5 : cfg.factor_of_safety));
    if (cfg.strength_knockdown != null && cfg.strength_knockdown !== 1) L.push("  strength_knockdown: " + cfg.strength_knockdown);
    return L.join("\n") + "\n";
  }

  return { parseLayup: parseLayup, describe: describe, normalizeAngle: normalizeAngle, LayupError: LayupError,
           abd: abd, reducedStiffness: reducedStiffness, evaluateRules: evaluateRules, tsaiWu: tsaiWu,
           symEig: symEig, prepareBuckling: prepareBuckling, solveBuckling: solveBuckling, modeShape: modeShape,
           screen: screen, toYaml: toYaml, EDGE_LABELS: EDGE_LABELS };
});
