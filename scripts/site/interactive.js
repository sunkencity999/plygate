/* Interactive pieces of the PlyGate site:
 *   - the stack diagram (used by the playground and the tutorial's notation box)
 *   - the playground: live design screen with a 3D buckling mode
 * The numbers come from plymath.js, which is tested against the Python tool.
 */
(function () {
  "use strict";
  var P = window.PlyMath, V3 = window.PlyView3D;
  var uid = 0;

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; });
  }
  function angleText(a) {
    var v = Math.round(a * 100) / 100;
    if (v === 0 || v === 90) return v + "°";
    return (v > 0 ? "+" : "−") + Math.abs(v) + "°";
  }
  function family(a) {
    if (Math.abs(a) < 1e-6) return "f0";
    if (Math.abs(Math.abs(a) - 45) < 1e-6) return "f45";
    if (Math.abs(Math.abs(a) - 90) < 1e-6) return "f90";
    return "fo";
  }
  function signed(v, digits) {
    return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(digits == null ? 2 : digits);
  }
  function fmt(v, digits) { return Number(v).toFixed(digits); }

  // ---- stack diagram ------------------------------------------------------------
  /** SVG of the laminate through its thickness: top ply at the top, first ply listed at the bottom. */
  function stackSvg(angles, opts) {
    opts = opts || {};
    var n = angles.length, id = "stk" + (++uid);
    var W = 600, bandX = 46, bandW = 300, labelX = bandX + bandW + 10;
    var rowH = Math.max(5, Math.min(20, Math.floor(320 / n))), gap = rowH >= 9 ? 2 : 1;
    var top = 6, H = top + n * rowH + 26;
    var distinct = [], defs = "", rows = "", labels = "", hits = "", lastLabel = -100, lastNum = -100, k;
    angles.forEach(function (a) { if (distinct.indexOf(a) < 0) distinct.push(a); });
    distinct.forEach(function (a, i) {
      defs += '<pattern id="' + id + "h" + i + '" width="9" height="9" patternUnits="userSpaceOnUse" ' +
              'patternTransform="rotate(' + (-a) + ')"><line x1="0" y1="4.5" x2="9" y2="4.5" class="hatch"/></pattern>';
    });
    for (k = n - 1; k >= 0; k--) {             // ply k+1; drawn from the top down
      var y = top + (n - 1 - k) * rowH, a = angles[k], h = rowH - gap;
      rows += '<rect class="ply ' + family(a) + '" x="' + bandX + '" y="' + y + '" width="' + bandW + '" height="' + h + '" rx="2"/>' +
              '<rect x="' + bandX + '" y="' + y + '" width="' + bandW + '" height="' + h + '" rx="2" fill="url(#' + id + "h" + distinct.indexOf(a) + ')"/>';
      var isCrit = opts.critical === k + 1;
      if (isCrit) {
        rows += '<rect class="crit" x="' + (bandX - 1) + '" y="' + (y - 1) + '" width="' + (bandW + 2) + '" height="' + (h + 2) + '" rx="3"/>';
      }
      var mid = y + h / 2 + 4;
      if (isCrit || y - lastLabel >= 12) {
        labels += '<text class="lab" x="' + labelX + '" y="' + mid + '">' + angleText(a) + "</text>";
        if (isCrit) labels += '<text class="val" x="' + (labelX + 46) + '" y="' + mid + '">◀ lowest margin</text>';
        lastLabel = y;
      }
      if ((k === n - 1 || k === 0 || (k + 1) % 4 === 0) && y - lastNum >= 12) {
        labels += '<text x="' + (bandX - 8) + '" y="' + mid + '" text-anchor="end">' + (k + 1) + "</text>";
        lastNum = y;
      }
      var tip = "Ply " + (k + 1) + " of " + n + "|" + angleText(a);
      if (opts.t_mm) {
        var z0 = (k - n / 2) * opts.t_mm, z1 = z0 + opts.t_mm;
        tip += "|z " + signed(z0, 3) + " to " + signed(z1, 3) + " mm";
      }
      if (opts.perPly && isFinite(opts.perPly[k])) tip += "|Tsai-Wu strength ratio " + fmt(opts.perPly[k], 2);
      if (isCrit) tip += "|lowest strength ratio in the laminate";
      hits += '<rect class="hit" x="' + (bandX - 40) + '" y="' + y + '" width="' + (W - bandX + 34) + '" height="' + rowH + '" data-tip="' + esc(tip) + '"/>';
    }
    var midY = top + (n / 2) * rowH - gap / 2;
    var out = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Laminate stack, ' + n + " plies, bottom to top: " +
              esc(P.describe(angles)) + '"><defs>' + defs + "</defs>" + rows +
              '<line class="midplane" x1="' + (bandX - 6) + '" y1="' + midY + '" x2="' + (W - 60) + '" y2="' + midY + '"/>' +
              '<text x="' + (W - 4) + '" y="' + (midY + 4) + '" text-anchor="end">midplane</text>' + labels +
              '<text x="' + bandX + '" y="' + (H - 8) + '">bottom surface · the first ply you list</text>' + hits + "</svg>";
    return out;
  }

  var STACK_LEGEND = '<div class="legend plylegend"><span><i class="f0"></i>0°</span><span><i class="f45"></i>±45°</span>' +
    '<span><i class="f90"></i>90°</span><span><i class="fo"></i>other angles</span>' +
    '<span class="lg-note">Hatching shows each ply’s fiber direction seen from above.</span></div>';

  // ---- notation box (tutorial) -----------------------------------------------------
  function initNotation(box) {
    var input = box.querySelector("input"), out = box.querySelector(".notation-out");
    function update() {
      try {
        var angles = P.parseLayup(input.value);
        var rules = P.evaluateRules(angles).rules.filter(function (r) { return r.status === "marginal"; });
        out.innerHTML = '<p class="expanded"><b>' + angles.length + " plies</b>, bottom to top: <code>" + esc(P.describe(angles)) + "</code></p>" +
          STACK_LEGEND + '<div class="viz-scroll">' + stackSvg(angles) + "</div>" +
          (rules.length ? '<ul class="rulenotes">' + rules.map(function (r) { return "<li><b>" + esc(r.id) + ":</b> " + esc(r.message) + "</li>"; }).join("") + "</ul>"
                        : '<p class="ruleok">Follows the four default layup rules (symmetric, balanced, 10% in each direction, no more than four plies together).</p>');
        input.setAttribute("aria-invalid", "false");
      } catch (err) {
        out.innerHTML = '<p class="layup-error">' + esc(err.message) + "</p>";
        input.setAttribute("aria-invalid", "true");
      }
    }
    input.addEventListener("input", update);
    box.querySelectorAll("[data-layup]").forEach(function (b) {
      b.addEventListener("click", function () { input.value = b.getAttribute("data-layup"); update(); });
    });
    update();
  }

  // ---- 3D buckling mode --------------------------------------------------------------
  function arrow(lines, tail, tip) {
    var dx = tip[0] - tail[0], dy = tip[1] - tail[1], len = Math.hypot(dx, dy) || 1;
    var ux = dx / len, uy = dy / len, hx = -uy, hy = ux, s = 0.07;
    lines.push(tail[0], tail[1], 0, tip[0], tip[1], 0,
               tip[0], tip[1], 0, tip[0] - s * ux + 0.5 * s * hx, tip[1] - s * uy + 0.5 * s * hy, 0,
               tip[0], tip[1], 0, tip[0] - s * ux - 0.5 * s * hx, tip[1] - s * uy - 0.5 * s * hy, 0);
  }

  function modeScene(res, cfg, root) {
    var a = cfg.panel.a_mm, b = cfg.panel.b_mm, s = 1.9 / Math.max(a, b);
    var ax = a * s / 2, by = b * s / 2;
    var mode = res.buckling && res.buckling.mode;
    var nxp = Math.max(25, Math.min(73, Math.round(72 * a / Math.max(a, b)) + 1));
    var nyp = Math.max(25, Math.min(73, Math.round(72 * b / Math.max(a, b)) + 1));
    var w = mode ? P.modeShape(mode, nxp, nyp) : new Float32Array(nxp * nyp);
    var amp = Math.max(0.07, 0.24 * Math.min(2 * ax, 2 * by));
    var neg = V3.cssColor("--div-neg", root), pos = V3.cssColor("--div-pos", root), mid = V3.cssColor("--div-mid", root);
    var ink = V3.cssColor("--ink", root);
    var positions = new Float32Array(nxp * nyp * 3), colors = new Float32Array(nxp * nyp * 3), i, j;
    for (i = 0; i < nxp; i++) for (j = 0; j < nyp; j++) {
      var o = (i * nyp + j) * 3, v = w[i * nyp + j];
      positions[o] = -ax + 2 * ax * i / (nxp - 1);
      positions[o + 1] = -by + 2 * by * j / (nyp - 1);
      positions[o + 2] = amp * v;
      var c = v >= 0 ? V3.mix(mid, pos, Math.min(1, v)) : V3.mix(mid, neg, Math.min(1, -v));
      colors[o] = c[0]; colors[o + 1] = c[1]; colors[o + 2] = c[2];
    }
    var indices = new Uint16Array((nxp - 1) * (nyp - 1) * 6), t = 0;
    for (i = 0; i < nxp - 1; i++) for (j = 0; j < nyp - 1; j++) {
      var p0 = i * nyp + j, p1 = p0 + nyp;
      indices[t++] = p0; indices[t++] = p1; indices[t++] = p0 + 1;
      indices[t++] = p1; indices[t++] = p1 + 1; indices[t++] = p0 + 1;
    }
    var grid = [], step = 4;
    function pt(ii, jj) { var q = (ii * nyp + jj) * 3; grid.push(positions[q], positions[q + 1], positions[q + 2]); }
    for (i = 0; i < nxp; i += (i + step < nxp ? step : nxp - 1 - i || step)) {
      for (j = 0; j < nyp - 1; j++) { pt(i, j); pt(i, j + 1); }
    }
    for (j = 0; j < nyp; j += (j + step < nyp ? step : nyp - 1 - j || step)) {
      for (i = 0; i < nxp - 1; i++) { pt(i, j); pt(i + 1, j); }
    }
    var frame = [-ax, -by, 0, ax, -by, 0, ax, -by, 0, ax, by, 0, ax, by, 0, -ax, by, 0, -ax, by, 0, -ax, -by, 0];
    var arrows = [], g = 0.06, L = 0.26, load = cfg.load || { nx: 0, ny: 0, nxy: 0 };
    [-0.5, 0, 0.5].forEach(function (f) {
      if (load.nx < 0) { arrow(arrows, [ax + g + L, f * by * 1.4], [ax + g, f * by * 1.4]); arrow(arrows, [-ax - g - L, f * by * 1.4], [-ax - g, f * by * 1.4]); }
      if (load.nx > 0) { arrow(arrows, [ax + g, f * by * 1.4], [ax + g + L, f * by * 1.4]); arrow(arrows, [-ax - g, f * by * 1.4], [-ax - g - L, f * by * 1.4]); }
      if (load.ny < 0) { arrow(arrows, [f * ax * 1.4, by + g + L], [f * ax * 1.4, by + g]); arrow(arrows, [f * ax * 1.4, -by - g - L], [f * ax * 1.4, -by - g]); }
      if (load.ny > 0) { arrow(arrows, [f * ax * 1.4, by + g], [f * ax * 1.4, by + g + L]); arrow(arrows, [f * ax * 1.4, -by - g], [f * ax * 1.4, -by - g - L]); }
    });
    if (load.nxy) {
      var d = load.nxy > 0 ? 1 : -1, hl = 0.16;
      arrow(arrows, [ax + g, -d * hl], [ax + g, d * hl]); arrow(arrows, [-ax - g, d * hl], [-ax - g, -d * hl]);
      arrow(arrows, [-d * hl, by + g], [d * hl, by + g]); arrow(arrows, [d * hl, -by - g], [-d * hl, -by - g]);
    }
    return {
      meshes: [{ positions: positions, colors: colors, indices: indices }],
      lines: [{ positions: new Float32Array(grid), color: [ink[0], ink[1], ink[2], 0.20] },
              { positions: new Float32Array(frame), color: [ink[0], ink[1], ink[2], 0.45] },
              { positions: new Float32Array(arrows), color: [ink[0], ink[1], ink[2], 0.9] }],
      radius: Math.hypot(ax, by) + g + L + 0.12,
      // at the corners, where no load arrow is ever drawn
      labels: [{ at: [ax + 0.1, -by - 0.2, 0], text: "x · 0° · a = " + a + " mm" },
               { at: [-ax - 0.1, by + 0.2, 0], text: "y · b = " + b + " mm" }]
    };
  }

  // ---- playground ----------------------------------------------------------------
  var PRESETS = {
    pass: { m: "IM7/8552", l: "[45/-45/0/90]2s", a: 600, b: 200, e: "simply_supported", nx: -60, ny: 0, nxy: 20 },
    buckle: { m: "IM7/8552", l: "[45/-45/0/90]2s", a: 600, b: 200, e: "simply_supported", nx: -160, ny: 0, nxy: 20 },
    rules: { m: "IM7/8552", l: "[45/-45/0_3]s", a: 500, b: 150, e: "simply_supported", nx: 400, ny: 0, nxy: 0 },
    shear: { m: "IM7/8552", l: "[45/-45/0/90]2s", a: 400, b: 400, e: "simply_supported", nx: 0, ny: 0, nxy: 90 },
    crack: { m: "IM7/8552", l: "[0/90]2s", a: 500, b: 300, e: "simply_supported", nx: 600, ny: 0, nxy: 0 },
    thick: { m: "IM7/8552", l: "[45/0/-45/90]5s", a: 180, b: 90, e: "simply_supported", nx: -1500, ny: 0, nxy: 0 }
  };

  function initPlayground(root) {
    var materials = window.PLYGATE_MATERIALS || [];
    var $ = function (id) { return root.querySelector("#" + id); };
    var el = { material: $("pg-material"), layup: $("pg-layup"), t: $("pg-t"), a: $("pg-a"), b: $("pg-b"),
               edges: $("pg-edges"), fos: $("pg-fos"), knock: $("pg-knock") };
    var loads = ["nx", "ny", "nxy"].map(function (k) { return { key: k, range: $("pg-" + k), num: $("pg-" + k + "-n") }; });
    materials.forEach(function (m) {
      var o = document.createElement("option");
      o.value = m.name; o.textContent = m.name;
      el.material.appendChild(o);
    });
    var cache = {}, view = null, labelEls = [], sceneLabels = [], lastGood = null, scheduled = false;
    var canvas = $("pg-canvas"), overlay = $("pg-canvas-note"), stage = $("pg-stage");

    function material() {
      for (var i = 0; i < materials.length; i++) if (materials[i].name === el.material.value) return materials[i];
      return materials[0];
    }
    function num(input, fallback) { var v = parseFloat(input.value); return isFinite(v) ? v : fallback; }

    function readConfig() {
      var m = material(), t = num(el.t, m.ply_thickness_mm || 0.125);
      return {
        materialName: m.name, material: m, layup: el.layup.value,
        ply_thickness_mm: (m.ply_thickness_mm && Math.abs(t - m.ply_thickness_mm) < 1e-9) ? null : t,
        panel: { a_mm: Math.max(10, num(el.a, 600)), b_mm: Math.max(10, num(el.b, 200)), edges: el.edges.value },
        load: { nx: num(loads[0].num, 0), ny: num(loads[1].num, 0), nxy: num(loads[2].num, 0) },
        factor_of_safety: Math.max(1, num(el.fos, 1.5)), strength_knockdown: Math.min(1, Math.max(0.1, num(el.knock, 1)))
      };
    }

    function applyState(s) {
      if (s.m) el.material.value = s.m;
      var m = material();
      el.t.value = s.t || m.ply_thickness_mm || 0.125;
      if (s.l) el.layup.value = s.l;
      if (s.a) el.a.value = s.a;
      if (s.b) el.b.value = s.b;
      if (s.e) el.edges.value = s.e;
      loads.forEach(function (ld) {
        if (s[ld.key] != null) { ld.num.value = s[ld.key]; ld.range.value = s[ld.key]; }
      });
      if (s.fs) el.fos.value = s.fs;
      if (s.kd) el.knock.value = s.kd;
    }

    function writeHash(cfg) {
      var q = new URLSearchParams();
      q.set("m", cfg.materialName); q.set("l", cfg.layup.replace(/\s+/g, ""));
      if (cfg.ply_thickness_mm) q.set("t", cfg.ply_thickness_mm);
      q.set("a", cfg.panel.a_mm); q.set("b", cfg.panel.b_mm); q.set("e", cfg.panel.edges);
      q.set("nx", cfg.load.nx); q.set("ny", cfg.load.ny); q.set("nxy", cfg.load.nxy);
      q.set("fs", cfg.factor_of_safety); q.set("kd", cfg.strength_knockdown);
      try { history.replaceState(null, "", "#" + q.toString()); } catch (err) { /* file:// in some browsers */ }
    }

    function chip(status, text) {
      var cls = { PASS: "pass", pass: "pass", FAIL: "fail", fail: "fail", MARGINAL: "marginal", marginal: "marginal",
                  OUT_OF_ENVELOPE: "envelope", info: "info", not_evaluated: "info" }[status] || "info";
      return '<span class="verdict ' + cls + '">' + esc(text || status) + "</span>";
    }

    function tile(node, value, label, status) {
      node.innerHTML = '<div class="value">' + value + "</div>" + '<div class="label">' + label + "</div>" +
        (status ? '<div class="state">' + chip(status, { pass: "has margin", marginal: "thin margin", fail: "fails", not_evaluated: "not evaluated" }[status] || status) + "</div>" : "");
    }

    function positionLabels() {
      if (!view) return;
      sceneLabels.forEach(function (lab, i) {
        var p = view.project(lab.at), node = labelEls[i];
        if (!p || !p.visible) { node.style.display = "none"; return; }
        node.style.display = "block";
        var half = node.offsetWidth / 2 + 4, hh = node.offsetHeight / 2 + 2;
        node.style.left = Math.max(half, Math.min(stage.clientWidth - half, p.x)) + "px";
        node.style.top = Math.max(hh, Math.min(stage.clientHeight - hh, p.y)) + "px";
      });
    }

    function drawScene(res, cfg) {
      var bk = res.buckling || {}, note = "";
      if (bk.status === "not_evaluated") note = "Buckling was not evaluated: the panel is too thick for thin-plate theory.";
      else if (!bk.mode) note = "This load cannot buckle the panel (no compression or shear).";
      overlay.textContent = note;
      overlay.style.display = note ? "block" : "none";
      $("pg-mode-caption").innerHTML = bk.mode
        ? "Buckling mode at <b>" + fmt(bk.load_factor, 2) + "×</b> the applied load, " + esc(bk.edges_description) +
          ". Deflection is scaled for visibility; a mode shape has no absolute size."
        : "The flat panel with its applied load.";
      if (!view) return;
      var scene = modeScene(res, cfg, root);
      view.setScene(scene);
      view.fit(scene.radius);
      sceneLabels = scene.labels;
      while (labelEls.length < sceneLabels.length) {
        var d = document.createElement("span");
        d.className = "label3d"; stage.appendChild(d); labelEls.push(d);
      }
      labelEls.forEach(function (node, i) { node.textContent = sceneLabels[i] ? sceneLabels[i].text : ""; });
    }

    function update() {
      scheduled = false;
      var cfg = readConfig(), res;
      try {
        res = P.screen(cfg, cache);
        el.layup.setAttribute("aria-invalid", "false");
        $("pg-layup-error").textContent = "";
      } catch (err) {
        el.layup.setAttribute("aria-invalid", "true");
        $("pg-layup-error").textContent = err.message;
        root.classList.add("stale");
        return;
      }
      root.classList.remove("stale");
      lastGood = { cfg: cfg, res: res };
      writeHash(cfg);

      $("pg-verdict").innerHTML = chip(res.verdict, res.verdict.replace(/_/g, " "));
      $("pg-reasons").innerHTML = res.reasons.map(function (r) { return "<li>" + esc(r) + "</li>"; }).join("");
      var info = res.findings.filter(function (f) { return f.severity === "info"; });
      $("pg-findings").innerHTML = info.map(function (f) { return "<li>" + esc(f.message) + "</li>"; }).join("");
      $("pg-findings-wrap").style.display = info.length ? "block" : "none";

      var e = res.engineering;
      tile($("pg-t-lam"), res.n_plies + " plies", fmt(res.thickness_mm, 2) + " mm thick · Ex " + fmt(e.Ex_gpa, 1) +
           ", Ey " + fmt(e.Ey_gpa, 1) + ", Gxy " + fmt(e.Gxy_gpa, 1) + " GPa");
      var s = res.strength;
      if (s.margin_of_safety != null) {
        tile($("pg-t-strength"), signed(s.margin_of_safety), "first-ply failure margin (Tsai-Wu), ply " + s.critical.ply +
             " at " + angleText(s.critical.angle_deg) + ", " + s.critical.mode_class + " mode", s.status);
        tile($("pg-t-fiber"), signed(s.fiber_margin_of_safety), "fiber margin: first fiber-direction failure in the same analysis",
             s.fiber_margin_of_safety < 0 ? "fail" : null);
      } else {
        tile($("pg-t-strength"), "—", "first-ply failure margin: no stress in any ply", null);
        tile($("pg-t-fiber"), "—", "fiber margin", null);
      }
      var bk = res.buckling || {};
      if (bk.margin_of_safety != null) {
        tile($("pg-t-buckling"), signed(bk.margin_of_safety), "buckling margin: buckles at " + fmt(bk.load_factor, 2) +
             "× the applied load · span/thickness " + fmt(bk.span_to_thickness, 0), bk.status);
      } else {
        tile($("pg-t-buckling"), "—", bk.status === "not_evaluated" ? "buckling margin: not evaluated, span/thickness " +
             fmt(bk.span_to_thickness || 0, 1) + " is below 20" : "buckling margin: this load cannot buckle the panel",
             bk.status === "not_evaluated" ? "not_evaluated" : null);
      }

      var t = cfg.ply_thickness_mm || cfg.material.ply_thickness_mm;
      $("pg-stack").innerHTML = stackSvg(res.angles, { critical: s.critical ? s.critical.ply : null, perPly: s.per_ply_ratio, t_mm: t });
      $("pg-sequence").textContent = res.sequence;
      $("pg-rules").innerHTML = res.rules.map(function (r) {
        return "<tr><td class='mono'>" + esc(r.id) + "</td><td>" + chip(r.status, r.status) + "</td><td>" + esc(r.message) + "</td></tr>";
      }).join("");
      $("pg-plies").innerHTML = res.angles.map(function (a, k) {
        var z0 = (k - res.n_plies / 2) * t;
        return "<tr><td class='num'>" + (k + 1) + "</td><td class='num'>" + angleText(a) + "</td><td class='num'>" + signed(z0, 3) +
               "</td><td class='num'>" + signed(z0 + t, 3) + "</td><td class='num'>" +
               (s.per_ply_ratio && isFinite(s.per_ply_ratio[k]) ? fmt(s.per_ply_ratio[k], 2) : "—") + "</td></tr>";
      }).reverse().join("");
      $("pg-yaml").textContent = "# save as my-panel.yaml, then run:\n#   plygate screen my-panel.yaml --out results/\n" +
        P.toYaml(cfg, cfg.materialName);
      $("pg-material-note").textContent = cfg.material.description + ". " + (cfg.material.basis || "");
      drawScene(res, cfg);
    }

    function schedule() { if (!scheduled) { scheduled = true; requestAnimationFrame(update); } }

    // wiring
    loads.forEach(function (ld) {
      ld.range.addEventListener("input", function () { ld.num.value = ld.range.value; schedule(); });
      ld.num.addEventListener("input", function () { ld.range.value = ld.num.value; schedule(); });
    });
    [el.layup, el.t, el.a, el.b, el.fos, el.knock].forEach(function (n) { n.addEventListener("input", schedule); });
    el.edges.addEventListener("change", schedule);
    el.material.addEventListener("change", function () {
      var m = material();
      el.t.value = m.ply_thickness_mm || 0.125;
      schedule();
    });
    root.querySelectorAll("[data-preset]").forEach(function (b) {
      b.addEventListener("click", function () { applyState(PRESETS[b.getAttribute("data-preset")]); el.fos.value = 1.5; el.knock.value = 1; schedule(); });
    });
    $("pg-copy").addEventListener("click", function () {
      var text = $("pg-yaml").textContent, btn = $("pg-copy");
      function done() { btn.textContent = "Copied"; setTimeout(function () { btn.textContent = "Copy"; }, 1500); }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, function () {});
      else {
        var r = document.createRange(); r.selectNodeContents($("pg-yaml"));
        var sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(r);
        try { document.execCommand("copy"); done(); } catch (err) { /* leave it selected */ }
      }
    });

    view = V3.create(canvas, { az: -1.05, el: 0.56, dist: 3.05, onSpinStop: function () { $("pg-spin").setAttribute("aria-pressed", "false"); } });
    if (view) {
      view.onRender(positionLabels);
      $("pg-reset").addEventListener("click", function () { view.reset(); });
      $("pg-zoom-in").addEventListener("click", function () { view.zoom(0.87); });
      $("pg-zoom-out").addEventListener("click", function () { view.zoom(1.15); });
      $("pg-spin").addEventListener("click", function () {
        var on = view.spin(!view.isSpinning());
        $("pg-spin").setAttribute("aria-pressed", on ? "true" : "false");
      });
    } else {
      stage.classList.add("nowebgl");
      $("pg-nowebgl").style.display = "block";
    }
    if (window.matchMedia) {
      var mq = window.matchMedia("(prefers-color-scheme: dark)");
      var redraw = function () { if (lastGood) drawScene(lastGood.res, lastGood.cfg); };
      if (mq.addEventListener) mq.addEventListener("change", redraw); else if (mq.addListener) mq.addListener(redraw);
    }

    var initial = {}, hash = location.hash.replace(/^#/, "");
    if (hash) new URLSearchParams(hash).forEach(function (v, k) { initial[k] = v; });
    applyState(Object.assign({}, PRESETS.pass, initial));
    if (view && initial.az) view.setCamera({ az: parseFloat(initial.az), el: parseFloat(initial.el || "0.6") });
    update();
  }

  document.querySelectorAll("[data-notation]").forEach(initNotation);
  var pg = document.getElementById("playground");
  if (pg) initPlayground(pg);
  window.PlyInteractive = { stackSvg: stackSvg };
})();
