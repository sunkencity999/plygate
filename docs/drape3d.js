/* 3D viewer for the committed drape-preview results (overview page).
 * The geometry is the final state of each example run, packed by
 * scripts/pack_mesh.py and embedded by scripts/build_site.py as
 * window.PLYGATE_DRAPE.  Nothing here is simulated in the browser.
 */
(function () {
  "use strict";
  var V3 = window.PlyView3D, data = window.PLYGATE_DRAPE, root = document.getElementById("drape3d");
  if (!root || !data) return;
  var $ = function (id) { return root.querySelector("#" + id); };
  var canvas = $("d3-canvas"), stage = $("d3-stage"), empty = $("d3-empty");
  var slider = $("d3-sep"), sepOut = $("d3-sep-out");
  var view = V3.create(canvas, { az: -0.75, el: 0.42, dist: 3.5, onSpinStop: function () { $("d3-spin").setAttribute("aria-pressed", "false"); } });
  var decoded = {}, current = null, faces = null;

  function bytes(b64) {
    var bin = atob(b64), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }

  function decode(ex) {
    if (decoded[ex.name]) return decoded[ex.name];
    var m = ex.mesh, v = m.vertices_per_ply, q = new Uint16Array(bytes(m.bottom.u16));
    var bottom = new Float32Array(v * 3), sep = new Float32Array(v * 3), gap = new Float32Array(v), i, k;
    for (i = 0; i < v; i++) for (k = 0; k < 3; k++) {
      bottom[i * 3 + k] = m.bottom.min[k] + (m.bottom.max[k] - m.bottom.min[k]) * q[i * 3 + k] / 65535;
    }
    if (m.separation) {
      var s = new Int16Array(bytes(m.separation.i16));
      for (i = 0; i < v; i++) {
        for (k = 0; k < 3; k++) sep[i * 3 + k] = s[i * 3 + k] / 32767 * m.separation.scale_m;
        gap[i] = Math.hypot(sep[i * 3], sep[i * 3 + 1], sep[i * 3 + 2]) * 1000;
      }
    }
    return (decoded[ex.name] = { v: v, bottom: bottom, sep: sep, gap: gap, two: !!m.separation });
  }

  // simulation axes (x, y up, z) -> viewer axes (z up): a cyclic permutation keeps handedness
  function place(out, o, x, y, z, centre, scale) {
    out[o] = (z - centre[2]) * scale; out[o + 1] = (x - centre[0]) * scale; out[o + 2] = (y - centre[1]) * scale;
  }

  function draw() {
    if (!view || !current || !current.mesh) return;
    var d = decode(current), m = current.mesh, v = d.v, exag = parseFloat(slider.value), i;
    if (!faces) faces = new Uint16Array(bytes(data.faces));
    var lo = m.bottom.min, hi = m.bottom.max;
    var side = Math.max(hi[0] - lo[0], hi[2] - lo[2]) || 1, scale = 1.9 / side;
    var centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    var seqLo = V3.cssColor("--seq-lo", root), seqHi = V3.cssColor("--seq-hi", root), ink = V3.cssColor("--ink", root);
    // One surface: the top ply, moved off the bottom ply by the exaggerated
    // separation and coloured by the true gap.  Drawing both plies does not
    // work: where they touch, the two surfaces interleave and read as noise
    // (the same reason the report images show one surface).
    var top = Math.max(current.gap_max_mm || 0, 1), k = d.two ? exag : 0;
    var pos = new Float32Array(v * 3), col = new Float32Array(v * 3);
    for (i = 0; i < v; i++) {
      place(pos, i * 3, d.bottom[i * 3] + k * d.sep[i * 3], d.bottom[i * 3 + 1] + k * d.sep[i * 3 + 1],
            d.bottom[i * 3 + 2] + k * d.sep[i * 3 + 2], centre, scale);
      var c = V3.mix(seqLo, seqHi, Math.min(1, d.gap[i] / top));
      col[i * 3] = c[0]; col[i * 3 + 1] = c[1]; col[i * 3 + 2] = c[2];
    }
    var meshes = [{ positions: pos, colors: col, indices: faces }];
    // every eighth mesh line, so the shape reads without relying on shading
    var n = Math.round(Math.sqrt(v)), grid = [];
    function seg(p, q) { grid.push(pos[p * 3], pos[p * 3 + 1], pos[p * 3 + 2], pos[q * 3], pos[q * 3 + 1], pos[q * 3 + 2]); }
    if (n * n === v) {
      for (var r = 0; r < n; r += 8) for (var j = 0; j < n - 1; j++) { seg(r * n + j, r * n + j + 1); seg(j * n + r, (j + 1) * n + r); }
    }
    // the flat sheet before draping, as an outline at the pin height
    var h = (hi[1] - centre[1]) * scale, e = side * scale / 2;
    var frame = [-e, -e, h, e, -e, h, e, -e, h, e, e, h, e, e, h, -e, e, h, -e, e, h, -e, -e, h];
    view.setScene({ meshes: meshes, lines: [{ positions: new Float32Array(grid), color: [ink[0], ink[1], ink[2], 0.16] },
                                            { positions: new Float32Array(frame), color: [ink[0], ink[1], ink[2], 0.35] }] });
    sepOut.textContent = exag === 1 ? "true scale" : "×" + exag;
    $("d3-scale-max").textContent = top.toFixed(top < 10 ? 1 : 0) + " mm";
  }

  function select(name) {
    current = data.examples.filter(function (ex) { return ex.name === name; })[0];
    root.querySelectorAll("[data-example]").forEach(function (b) {
      var on = b.getAttribute("data-example") === name;
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.tabIndex = on ? 0 : -1;
    });
    var chipClass = { PASS: "pass", FAIL: "fail", MARGINAL: "marginal", OUT_OF_ENVELOPE: "envelope" }[current.verdict] || "info";
    $("d3-verdict").className = "verdict " + chipClass;
    $("d3-verdict").textContent = current.verdict.replace(/_/g, " ");
    $("d3-title").textContent = current.name;
    $("d3-blurb").textContent = current.blurb;
    $("d3-numbers").textContent = current.numbers;
    $("d3-report").setAttribute("href", "examples/" + current.name + "/report.html");
    var has = !!current.mesh && !!view;
    stage.classList.toggle("empty", !has);
    empty.textContent = !current.mesh ? "No solve attempted. PlyGate refused this configuration instead of returning a result it could not trust."
                                      : "This browser has no WebGL, so the 3D view is off. The report has the rendered images.";
    root.querySelector(".d3-controls").style.visibility = has ? "visible" : "hidden";
    root.querySelector(".d3-view .legend").style.visibility = has ? "visible" : "hidden";
    if (has) draw();
  }

  var tabs = Array.prototype.slice.call(root.querySelectorAll("[data-example]"));
  tabs.forEach(function (b, i) {
    b.addEventListener("click", function () { select(b.getAttribute("data-example")); });
    b.addEventListener("keydown", function (e) {
      var step = e.key === "ArrowRight" ? 1 : (e.key === "ArrowLeft" ? -1 : 0);
      if (!step) return;
      e.preventDefault();
      var next = tabs[(i + step + tabs.length) % tabs.length];
      next.focus(); select(next.getAttribute("data-example"));
    });
  });
  slider.addEventListener("input", draw);
  if (view) {
    $("d3-reset").addEventListener("click", function () { view.reset(); });
    $("d3-zoom-in").addEventListener("click", function () { view.zoom(0.87); });
    $("d3-zoom-out").addEventListener("click", function () { view.zoom(1.15); });
    $("d3-spin").addEventListener("click", function () {
      var on = view.spin(!view.isSpinning());
      $("d3-spin").setAttribute("aria-pressed", on ? "true" : "false");
    });
  }
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) mq.addEventListener("change", draw); else if (mq.addListener) mq.addListener(draw);
  }
  var wanted = (location.hash.match(/drape=([\w-]+)/) || [])[1];
  var first = data.examples.filter(function (ex) { return ex.name === wanted; })[0] || data.examples[0];
  select(first.name);
})();
