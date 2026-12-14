/* A small WebGL surface viewer for the PlyGate site: lit triangle meshes with
 * per-vertex colour, line overlays, and an orbit camera (drag, arrow keys,
 * pinch or Ctrl+wheel to zoom).  No dependencies.  Model space is z-up and
 * callers pass geometry that fits inside a sphere of radius about 1.
 */
(function (root) {
  "use strict";

  var VS = [
    "attribute vec3 aPos; attribute vec3 aNormal; attribute vec3 aColor;",
    "uniform mat4 uMVP; uniform mat3 uRot;",
    "varying vec3 vColor; varying vec3 vNormal;",
    "void main() {",
    "  vColor = aColor; vNormal = uRot * aNormal;",
    "  gl_Position = uMVP * vec4(aPos, 1.0);",
    "}"
  ].join("\n");
  var FS = [
    "precision mediump float;",
    "varying vec3 vColor; varying vec3 vNormal;",
    "uniform float uLit; uniform vec4 uFlat;",
    "void main() {",
    "  if (uLit < 0.5) { gl_FragColor = uFlat; return; }",
    "  vec3 n = normalize(vNormal);",
    "  float d = abs(dot(n, normalize(vec3(0.30, 0.50, 0.81))));",
    "  gl_FragColor = vec4(vColor * (0.46 + 0.54 * d), 1.0);",
    "}"
  ].join("\n");

  function compile(gl, type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), m = new Float32Array(16);
    m[0] = f / aspect; m[5] = f; m[10] = (far + near) / (near - far); m[11] = -1;
    m[14] = 2 * far * near / (near - far);
    return m;
  }

  function multiply(a, b) {
    var out = new Float32Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
      var s = 0;
      for (var k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
    return out;
  }

  function vertexNormals(positions, indices) {
    var n = new Float32Array(positions.length), i;
    for (i = 0; i < indices.length; i += 3) {
      var a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
      var ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
      var vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
      var nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      n[a] += nx; n[a + 1] += ny; n[a + 2] += nz;
      n[b] += nx; n[b + 1] += ny; n[b + 2] += nz;
      n[c] += nx; n[c + 1] += ny; n[c + 2] += nz;
    }
    for (i = 0; i < n.length; i += 3) {
      var len = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
      n[i] /= len; n[i + 1] /= len; n[i + 2] /= len;
    }
    return n;
  }

  /** Returns a viewer, or null when WebGL is not available. */
  function create(canvas, options) {
    options = options || {};
    var gl = null;
    try {
      gl = canvas.getContext("webgl", { antialias: true, alpha: true }) ||
           canvas.getContext("experimental-webgl", { antialias: true, alpha: true });
    } catch (err) { gl = null; }
    if (!gl) return null;

    var prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    var loc = {
      pos: gl.getAttribLocation(prog, "aPos"), normal: gl.getAttribLocation(prog, "aNormal"),
      color: gl.getAttribLocation(prog, "aColor"), mvp: gl.getUniformLocation(prog, "uMVP"),
      rot: gl.getUniformLocation(prog, "uRot"), lit: gl.getUniformLocation(prog, "uLit"),
      flat: gl.getUniformLocation(prog, "uFlat")
    };

    var home = { az: options.az == null ? -0.9 : options.az, el: options.el == null ? 0.62 : options.el,
                 dist: options.dist || 3.4 };
    var cam = { az: home.az, el: home.el, dist: home.dist };
    var meshes = [], lines = [], mvp = null, pending = false, spinning = false, listeners = [];
    var view = {};

    function buffer(target, data) {
      var b = gl.createBuffer();
      gl.bindBuffer(target, b);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return b;
    }
    function dispose() {
      meshes.forEach(function (m) { [m.pos, m.normal, m.color, m.index].forEach(function (b) { gl.deleteBuffer(b); }); });
      lines.forEach(function (l) { gl.deleteBuffer(l.pos); });
      meshes = []; lines = [];
    }

    /** scene: { meshes: [{positions, colors, indices}], lines: [{positions, color: [r,g,b,a]}] } */
    view.setScene = function (scene) {
      dispose();
      (scene.meshes || []).forEach(function (m) {
        meshes.push({
          pos: buffer(gl.ARRAY_BUFFER, m.positions),
          normal: buffer(gl.ARRAY_BUFFER, vertexNormals(m.positions, m.indices)),
          color: buffer(gl.ARRAY_BUFFER, m.colors),
          index: buffer(gl.ELEMENT_ARRAY_BUFFER, m.indices), count: m.indices.length
        });
      });
      (scene.lines || []).forEach(function (l) {
        lines.push({ pos: buffer(gl.ARRAY_BUFFER, l.positions), count: l.positions.length / 3, color: l.color });
      });
      view.requestRender();
    };

    function resize() {
      var dpr = Math.min(root.devicePixelRatio || 1, 2);
      var w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    }

    function render() {
      pending = false;
      resize();
      var w = canvas.width, h = canvas.height;
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      var ce = Math.cos(cam.el), eye = [cam.dist * ce * Math.cos(cam.az), cam.dist * ce * Math.sin(cam.az), cam.dist * Math.sin(cam.el)];
      var zl = Math.hypot(eye[0], eye[1], eye[2]), z = [eye[0] / zl, eye[1] / zl, eye[2] / zl];
      var x = [-z[1], z[0], 0], xl = Math.hypot(x[0], x[1]) || 1;      // cross(up = z-axis, z)
      x = [x[0] / xl, x[1] / xl, 0];
      var y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
      var V = new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
        -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]), -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]),
        -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1]);
      // depth range hugs the scene (radius about 2): two plies a fraction of a
      // millimetre apart must not z-fight, even with a 16-bit depth buffer
      mvp = multiply(perspective(32 * Math.PI / 180, w / h, Math.max(0.2, cam.dist - 2.4), cam.dist + 2.4), V);
      gl.uniformMatrix4fv(loc.mvp, false, mvp);
      gl.uniformMatrix3fv(loc.rot, false, new Float32Array([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]));

      gl.disable(gl.BLEND);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 1);
      gl.uniform1f(loc.lit, 1);
      meshes.forEach(function (m) {
        gl.bindBuffer(gl.ARRAY_BUFFER, m.pos); gl.enableVertexAttribArray(loc.pos);
        gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, m.normal); gl.enableVertexAttribArray(loc.normal);
        gl.vertexAttribPointer(loc.normal, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, m.color); gl.enableVertexAttribArray(loc.color);
        gl.vertexAttribPointer(loc.color, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.index);
        gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_SHORT, 0);
      });
      gl.disable(gl.POLYGON_OFFSET_FILL);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniform1f(loc.lit, 0);
      gl.disableVertexAttribArray(loc.normal);
      gl.disableVertexAttribArray(loc.color);
      lines.forEach(function (l) {
        var c = l.color;
        gl.uniform4f(loc.flat, c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]);
        gl.bindBuffer(gl.ARRAY_BUFFER, l.pos); gl.enableVertexAttribArray(loc.pos);
        gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.LINES, 0, l.count);
      });
      listeners.forEach(function (fn) { fn(view); });
      if (spinning) { cam.az += 0.0045; view.requestRender(); }
    }

    view.requestRender = function () {
      if (!pending) { pending = true; root.requestAnimationFrame(render); }
    };
    view.onRender = function (fn) { listeners.push(fn); };

    /** Model point -> CSS pixel position on the canvas (and whether it is in front of the camera). */
    view.project = function (p) {
      if (!mvp) return null;
      var cx = mvp[0] * p[0] + mvp[4] * p[1] + mvp[8] * p[2] + mvp[12];
      var cy = mvp[1] * p[0] + mvp[5] * p[1] + mvp[9] * p[2] + mvp[13];
      var cw = mvp[3] * p[0] + mvp[7] * p[1] + mvp[11] * p[2] + mvp[15];
      return { x: (cx / cw * 0.5 + 0.5) * canvas.clientWidth, y: (1 - (cy / cw * 0.5 + 0.5)) * canvas.clientHeight, visible: cw > 0 };
    };

    function clamp() {
      cam.el = Math.max(-1.45, Math.min(1.45, cam.el));
      cam.dist = Math.max(1.6, Math.min(9, cam.dist));
    }
    view.orbit = function (daz, del) { cam.az += daz; cam.el += del; clamp(); view.requestRender(); };
    view.zoom = function (factor) { cam.dist *= factor; clamp(); view.requestRender(); };
    /** Set the home distance from the scene's bounding radius (keeps the angle). */
    view.fit = function (radius) {
      var d = Math.max(1.6, Math.min(9, 2.35 * radius));
      if (Math.abs(d - home.dist) < 0.01 * home.dist) return;
      home.dist = d; cam.dist = d; view.requestRender();
    };
    view.reset = function () { cam.az = home.az; cam.el = home.el; cam.dist = home.dist; view.requestRender(); };
    view.setCamera = function (c) {
      if (c.az != null) cam.az = c.az;
      if (c.el != null) cam.el = c.el;
      if (c.dist != null) cam.dist = c.dist;
      clamp(); view.requestRender();
    };
    view.spin = function (on) {
      var reduced = root.matchMedia && root.matchMedia("(prefers-reduced-motion: reduce)").matches;
      spinning = !!on && !reduced;
      if (spinning) view.requestRender();
      return spinning;
    };
    view.isSpinning = function () { return spinning; };

    // ---- interaction ----------------------------------------------------------
    var drag = null;
    canvas.style.touchAction = "pan-y";
    canvas.addEventListener("pointerdown", function (e) {
      drag = { x: e.clientX, y: e.clientY };
      if (spinning) { spinning = false; if (options.onSpinStop) options.onSpinStop(); }
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* not capturable */ }
      canvas.classList.add("dragging");
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!drag) return;
      view.orbit(-(e.clientX - drag.x) * 0.008, (e.clientY - drag.y) * 0.008);
      drag = { x: e.clientX, y: e.clientY };
    });
    function end() { drag = null; canvas.classList.remove("dragging"); }
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("wheel", function (e) {
      if (!(e.ctrlKey || e.metaKey)) return;      // plain scrolling still scrolls the page
      e.preventDefault();
      view.zoom(Math.exp(e.deltaY * 0.01));
    }, { passive: false });
    canvas.addEventListener("keydown", function (e) {
      var used = true;
      if (e.key === "ArrowLeft") view.orbit(0.12, 0);
      else if (e.key === "ArrowRight") view.orbit(-0.12, 0);
      else if (e.key === "ArrowUp") view.orbit(0, 0.1);
      else if (e.key === "ArrowDown") view.orbit(0, -0.1);
      else if (e.key === "+" || e.key === "=") view.zoom(0.9);
      else if (e.key === "-" || e.key === "_") view.zoom(1.1);
      else if (e.key === "0" || e.key === "Home") view.reset();
      else used = false;
      if (used) e.preventDefault();
    });
    if (root.ResizeObserver) new root.ResizeObserver(view.requestRender).observe(canvas);
    else root.addEventListener("resize", view.requestRender);
    return view;
  }

  /** "#rrggbb" -> [r, g, b] in 0..1 */
  function hex(color) {
    var c = color.trim().replace("#", "");
    if (c.length === 3) c = c[0] + c[0] + c[1] + c[1] + c[2] + c[2];
    return [parseInt(c.slice(0, 2), 16) / 255, parseInt(c.slice(2, 4), 16) / 255, parseInt(c.slice(4, 6), 16) / 255];
  }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  /** Read a CSS custom property holding a hex colour. */
  function cssColor(name, element) {
    return hex(root.getComputedStyle(element || document.documentElement).getPropertyValue(name) || "#888888");
  }

  root.PlyView3D = { create: create, hex: hex, mix: mix, cssColor: cssColor };
})(typeof window !== "undefined" ? window : this);
