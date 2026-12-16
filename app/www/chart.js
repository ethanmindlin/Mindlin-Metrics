// Cover-probability chart cursor: follows the pointer and snaps to half-point spreads.
(function () {
  function update(svg, evt) {
    var d = JSON.parse(svg.getAttribute("data-chart"));
    var pt = svg.createSVGPoint();
    pt.x = evt.clientX; pt.y = evt.clientY;
    var loc = pt.matrixTransform(svg.getScreenCTM().inverse());
    var plotW = d.W - d.L - d.R, plotH = d.H - d.T - d.B;
    var frac = Math.min(1, Math.max(0, (loc.x - d.L) / plotW));
    var i = Math.round(frac * (d.probs.length - 1));       // index 0 = +30, last = -30
    var line = 30 - i * 0.5, p = d.probs[i];
    var x = d.L + i / (d.probs.length - 1) * plotW, y = d.T + (1 - p) * plotH;
    var g = svg.querySelector(".cursor");
    g.style.display = "";
    var h = g.querySelector(".cur-h"); h.setAttribute("x2", x); h.setAttribute("y1", y); h.setAttribute("y2", y);
    var v = g.querySelector(".cur-v"); v.setAttribute("x1", x); v.setAttribute("x2", x);
    var dot = g.querySelector(".cur-dot"); dot.setAttribute("cx", x); dot.setAttribute("cy", y);
    var label = d.abbr + " " + (line > 0 ? "+" : line === 0 ? "-" : "") + line.toFixed(1) +
                ": covers " + (p * 100).toFixed(1) + "%";
    var t = g.querySelector(".cur-text"); t.textContent = label;
    // the label is drawn larger on phones (styles.css), so size its box from the font
    var fs = parseFloat(getComputedStyle(t).fontSize) || 12, bh = fs + 10;
    var w = t.getComputedTextLength() + 14;
    var bx = x + 10 + w > d.W - d.R ? x - 10 - w : x + 10;   // keep the label inside the plot
    bx = Math.max(bx, d.L);
    var by = Math.min(Math.max(y - bh - 8, d.T), d.H - d.B - bh);
    var box = g.querySelector(".cur-box");
    box.setAttribute("x", bx); box.setAttribute("y", by); box.setAttribute("width", w);
    box.setAttribute("height", bh);
    t.setAttribute("x", bx + 7); t.setAttribute("y", by + fs + 3);
  }
  document.addEventListener("pointermove", function (evt) {
    var svg = evt.target.closest && evt.target.closest("svg.cover-chart");
    document.querySelectorAll("svg.cover-chart .cursor").forEach(function (g) {
      if (!svg || g.ownerSVGElement !== svg) g.style.display = "none";
    });
    if (svg) update(svg, evt);
  });
})();
