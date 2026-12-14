// Chart tooltips.  Each hit area carries its text in data-tip as "title|line|line".
// The same text shows on hover and on keyboard focus; every value is also in a
// table on the page.  Listeners are delegated, so charts drawn later by the
// interactive pages work too.
(function () {
  var current = null;
  function show(target, x, y) {
    var root = target.closest(".viz-root");
    if (!root) return;
    var tip = root.querySelector(".viz-tip");
    if (!tip) return;
    var parts = (target.getAttribute("data-tip") || "").split("|");
    tip.textContent = "";
    parts.forEach(function (text, i) {
      var el = document.createElement(i === 0 ? "b" : "span");
      el.textContent = text;
      tip.appendChild(el);
      if (i > 0 && i < parts.length - 1) tip.appendChild(document.createElement("br"));
    });
    tip.style.display = "block";
    var box = root.getBoundingClientRect();
    var left = Math.min(Math.max(x - box.left + 14, 8), box.width - tip.offsetWidth - 8);
    var top = y - box.top + 16;
    if (top + tip.offsetHeight > box.height) top = y - box.top - tip.offsetHeight - 12;
    tip.style.left = left + "px";
    tip.style.top = top + "px";
    current = target;
  }
  function hide() {
    if (!current) return;
    var root = current.closest(".viz-root");
    var tip = root && root.querySelector(".viz-tip");
    if (tip) tip.style.display = "none";
    current = null;
  }
  function hitOf(e) {
    return e.target && e.target.closest ? e.target.closest(".viz-root .hit") : null;
  }
  document.addEventListener("pointermove", function (e) {
    var hit = hitOf(e);
    if (hit) show(hit, e.clientX, e.clientY); else hide();
  });
  document.addEventListener("pointerleave", hide);
  document.addEventListener("focusin", function (e) {
    var hit = hitOf(e);
    if (!hit) return;
    var r = hit.getBoundingClientRect();
    show(hit, r.left + r.width / 2, r.top + r.height / 2);
  });
  document.addEventListener("focusout", hide);
})();
