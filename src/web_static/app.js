/* TrustLens front end: search, verdict, 3D gauge and bars, 3D account map, safer picks. */
(function () {
  "use strict";

  var VERDICT = {
    "Reliable": { cls: "reliable", colour: "#0072B2", text: "#0072B2", darkText: "#56B4E9", sym: "\u2713" },
    "Some suspicious activity": { cls: "some", colour: "#E69F00", text: "#B47A00", darkText: "#E69F00", sym: "!" },
    "Highly suspicious": { cls: "high", colour: "#D55E00", text: "#C25400", darkText: "#F08A4B", sym: "\u2715" }
  };
  var ARC = 367.6, CIRC = 490.1;

  var $ = function (sel) { return document.querySelector(sel); };
  var el = function (tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  };
  var isDark = function () { return document.documentElement.getAttribute("data-theme") === "dark"; };
  var accounts = null, current = null, matchIndex = -1, searchTimer = null, lastQuery = "";

  function api(path) {
    return fetch(path, { headers: { "Accept": "application/json" } }).then(function (r) {
      return r.json().then(function (body) {
        if (!r.ok) { var e = new Error(body.error || "Request failed"); e.status = r.status; throw e; }
        return body;
      });
    });
  }

  function short(text, n) { text = String(text || ""); return text.length > n ? text.slice(0, n - 1).trim() + "\u2026" : text; }
  function thousands(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ","); }
  function fmt(x, d) { return (x === null || x === undefined) ? "\u2013" : Number(x).toFixed(d); }

  function verdictDot(verdict) {
    var v = VERDICT[verdict] || VERDICT["Reliable"];
    var d = el("span", "vdot v-" + v.cls, v.sym);
    d.setAttribute("aria-hidden", "true");
    return d;
  }
  function pill(verdict) {
    var v = VERDICT[verdict] || VERDICT["Reliable"];
    var p = el("span", "pill pill-" + v.cls);
    var s = el("span", "sym", v.sym); s.setAttribute("aria-hidden", "true");
    p.appendChild(s); p.appendChild(document.createTextNode(verdict));
    return p;
  }

  /* ---------------- theme ---------------- */
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("trustlens-theme", theme); } catch (e) {}
    if (current) { colourAccent(current.product.verdict); drawMap(current); }
  }
  (function initTheme() {
    var saved = null;
    try { saved = localStorage.getItem("trustlens-theme"); } catch (e) {}
    var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));
    $("#theme-toggle").addEventListener("click", function () { applyTheme(isDark() ? "light" : "dark"); });
  })();

  /* ---------------- tilt on hover (3D cards) ---------------- */
  function addTilt(node, max) {
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (window.matchMedia && window.matchMedia("(hover: none)").matches) return;
    max = max || 6;
    node.addEventListener("mousemove", function (ev) {
      var r = node.getBoundingClientRect();
      var px = (ev.clientX - r.left) / r.width - 0.5, py = (ev.clientY - r.top) / r.height - 0.5;
      node.style.transform = "perspective(1000px) rotateX(" + (-py * max).toFixed(2) + "deg) rotateY(" + (px * max).toFixed(2) + "deg) translateY(-4px)";
    });
    node.addEventListener("mouseleave", function () { node.style.transform = ""; });
  }
  document.querySelectorAll(".card-3d").forEach(function (n) { addTilt(n, 5); });

  /* ---------------- search ---------------- */
  var input = $("#q"), list = $("#matches"), msg = $("#search-msg");

  function say(text) { msg.textContent = text || ""; }
  function hideMatches() { list.hidden = true; list.innerHTML = ""; input.setAttribute("aria-expanded", "false"); matchIndex = -1; }

  function showMatches(results) {
    list.innerHTML = "";
    results.forEach(function (r, i) {
      var li = el("li", "match");
      li.setAttribute("role", "option");
      li.setAttribute("tabindex", "-1");
      li.id = "match-" + i;
      li.appendChild(verdictDot(r.verdict));
      li.appendChild(el("span", "m-title", r.title));
      li.appendChild(el("span", "m-sub", r.verdict + " \u00b7 " + Math.round(r.reliability)));
      li.addEventListener("mousedown", function (ev) { ev.preventDefault(); openProduct(r.parent_asin); });
      list.appendChild(li);
    });
    list.hidden = results.length === 0;
    input.setAttribute("aria-expanded", results.length ? "true" : "false");
    matchIndex = -1;
  }

  function looksLikeLink(q) { return /^https?:\/\//i.test(q) || /\/dp\/|\/gp\/product\//i.test(q); }

  function runSearch(q, openIfOne) {
    q = q.trim();
    lastQuery = q;
    if (!q) { hideMatches(); say(""); return Promise.resolve([]); }
    return api("/api/search?q=" + encodeURIComponent(q)).then(function (data) {
      if (data.query !== lastQuery) return [];
      var res = data.results || [];
      if (!res.length) {
        hideMatches();
        say(looksLikeLink(q) ? "That product isn't in the Video Games dataset, so it can't be checked. The page itself is never opened."
                             : "No product matches \u201c" + q + "\u201d. Try fewer or different words.");
      } else if (openIfOne && (res.length === 1 || looksLikeLink(q))) {
        hideMatches(); say(""); openProduct(res[0].parent_asin);
      } else {
        say(openIfOne ? res.length + " matches, most rated first. Pick one." : "");
        showMatches(res);
      }
      return res;
    }).catch(function () { say("Couldn't reach the TrustLens server. Is `python -m src.web` still running?"); });
  }

  input.addEventListener("input", function () {
    clearTimeout(searchTimer);
    var q = input.value;
    if (looksLikeLink(q)) { hideMatches(); return; }
    searchTimer = setTimeout(function () { if (q.trim().length >= 2) runSearch(q, false); else { hideMatches(); say(""); } }, 220);
  });
  input.addEventListener("keydown", function (ev) {
    var items = list.querySelectorAll(".match");
    if (!items.length || list.hidden) return;
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      matchIndex = (matchIndex + (ev.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items.forEach(function (n, i) { n.setAttribute("aria-selected", i === matchIndex ? "true" : "false"); });
      input.setAttribute("aria-activedescendant", items[matchIndex].id);
    } else if (ev.key === "Enter" && matchIndex >= 0) {
      ev.preventDefault();
      items[matchIndex].dispatchEvent(new MouseEvent("mousedown"));
    } else if (ev.key === "Escape") { hideMatches(); }
  });
  input.addEventListener("blur", function () { setTimeout(hideMatches, 150); });
  $("#search-form").addEventListener("submit", function (ev) { ev.preventDefault(); runSearch(input.value, true); });

  /* ---------------- example chips ---------------- */
  api("/api/examples").then(function (examples) {
    var box = $("#chips");
    examples.forEach(function (ex) {
      var b = el("button", "chip"); b.type = "button";
      b.appendChild(verdictDot(ex.verdict));
      b.appendChild(document.createTextNode(ex.label));
      b.addEventListener("click", function () { input.value = ex.label; openProduct(ex.asin); });
      box.appendChild(b);
    });
  }).catch(function () {});

  /* ---------------- product view ---------------- */
  function openProduct(asin) {
    if (location.hash !== "#/p/" + asin) { location.hash = "#/p/" + asin; } else { loadProduct(asin); }
  }

  function colourAccent(verdict) {
    var v = VERDICT[verdict] || VERDICT["Reliable"];
    var root = $("#result");
    root.style.setProperty("--accent", v.colour);
    root.style.setProperty("--accent-text", isDark() ? v.darkText : v.text);
  }

  function loadProduct(asin) {
    hideMatches(); say("Checking\u2026");
    api("/api/product/" + encodeURIComponent(asin)).then(function (data) {
      current = data; say("");
      render(data);
    }).catch(function (e) {
      say(e.status === 404 ? "That product isn't in the dataset." : "Couldn't load that product. Is the server still running?");
    });
  }

  function animateNumber(node, to) {
    var start = null, dur = 1100;
    function step(t) {
      if (!start) start = t;
      var k = Math.min(1, (t - start) / dur), e = 1 - Math.pow(1 - k, 3);
      node.textContent = Math.round(to * e);
      if (k < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function render(data) {
    var p = data.product, v = VERDICT[p.verdict] || VERDICT["Reliable"];
    var section = $("#result");
    section.hidden = false;
    colourAccent(p.verdict);
    document.title = short(p.title, 50) + " \u00b7 TrustLens";

    $("#p-title").textContent = p.title;
    var pillBox = $("#p-pill"); pillBox.replaceWith(pill(p.verdict)); 
    var newPill = section.querySelector(".verdict-row .pill"); newPill.id = "p-pill";
    $("#p-meta").textContent = p.n_ratings + " ratings \u00b7 id " + p.parent_asin;
    $("#p-summary").textContent = p.n_suspicious > 0
      ? Math.round(p.suspicious_share * 100) + "% of its ratings come from accounts that look suspicious."
      : "None of its ratings come from accounts that look suspicious.";

    // gauge
    var g = $("#g-value");
    g.style.strokeDasharray = "0 " + CIRC;
    void g.getBoundingClientRect();
    requestAnimationFrame(function () { g.style.strokeDasharray = (ARC * p.reliability / 100).toFixed(1) + " " + CIRC; });
    animateNumber($("#g-number"), Math.round(p.reliability));

    // 3D bars
    var bars = { raw: p.raw_mean, clean: p.clean_mean };
    Object.keys(bars).forEach(function (k) {
      var bar = section.querySelector('.bar3d[data-kind="' + k + '"]');
      var cube = bar.querySelector(".cube"), val = bar.querySelector(".bar-val");
      var h = bars[k] === null ? 0 : Math.max(6, (bars[k] / 5) * 130);
      cube.style.height = "0px";
      void cube.getBoundingClientRect();
      requestAnimationFrame(function () { cube.style.height = h + "px"; });
      val.textContent = fmt(bars[k], 2) + " \u2605";
    });

    // reasons
    var ul = $("#why-list"); ul.innerHTML = "";
    (p.why || []).forEach(function (line) {
      if (line.indexOf("Most common warning signs") === 0) return;  // shown as chips below
      ul.appendChild(el("li", null, line));
    });
    var signs = $("#signs"); signs.innerHTML = "";
    (p.warning_signs || []).forEach(function (s) {
      var chip = el("span", "sign");
      chip.appendChild(document.createTextNode(s.reason + " "));
      chip.appendChild(el("b", null, "\u00b7 " + s.n_users));
      chip.title = s.n_users + " flagged accounts show this";
      signs.appendChild(chip);
    });

    renderBreakdown(data);
    renderPicks(data.picks || []);
    drawMap(data);
    // always bring the new result into view, so opening a safer pick from the bottom of the page is visible
    var top = section.getBoundingClientRect().top + window.pageYOffset - 12;
    window.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
  }

  function renderPicks(picks) {
    var box = $("#picks"); box.innerHTML = "";
    if (!picks.length) {
      box.appendChild(el("p", "sub", "No Reliable, well-rated similar products were found for this one."));
      return;
    }
    picks.forEach(function (pk) {
      var v = VERDICT[pk.verdict] || VERDICT["Reliable"];
      var b = el("button", "card card-3d pick"); b.type = "button";
      b.style.setProperty("--c", v.colour);
      b.appendChild(el("span", "p-name", short(pk.title, 90)));
      b.appendChild(pill(pk.verdict));
      var stars = el("span", "p-stars");
      var s = el("span", "stars", "\u2605".repeat(Math.round(pk.clean_mean)) + "\u2606".repeat(5 - Math.round(pk.clean_mean)));
      s.setAttribute("aria-hidden", "true");
      stars.appendChild(s);
      stars.appendChild(document.createTextNode(" " + fmt(pk.clean_mean, 1) + " from " + pk.clean_n + " genuine ratings \u00b7 reliability " + Math.round(pk.reliability)));
      b.appendChild(stars);
      b.appendChild(el("span", "p-go", "Check this product \u2192"));
      b.addEventListener("click", function () { input.value = ""; openProduct(pk.parent_asin); });
      addTilt(b, 8);
      box.appendChild(b);
    });
  }

  /* ---------------- 3D map (Canvas 2D, no WebGL needed) ---------------- */
  // Axis ranges in data units: log10(days active + 1), log10(days between ratings + 0.01), push in stars.
  var RANGES = [[0, 4], [-1, 3.5], [-3.5, 3.5]];
  var TICKS = [
    { vals: [0, 1, 2, 3, 4], text: ["1", "10", "100", "1k", "10k"], title: "days active" },
    { vals: [-1, 0, 1, 2, 3], text: ["0.1", "1", "10", "100", "1k"], title: "days between ratings" },
    { vals: [-3, -2, -1, 0, 1, 2, 3], text: ["-3", "-2", "-1", "0", "+1", "+2", "+3"], title: "push above average (stars)" }
  ];
  var map = { yaw: -0.9, pitch: 0.42, zoom: 1, auto: true, layers: null, raf: 0, visible: true };

  function norm(v, axis) { var r = RANGES[axis]; return ((v - r[0]) / (r[1] - r[0])) * 2 - 1; }
  function packLayer(d, style) {
    var n = d.x.length, pts = new Float32Array(n * 3);
    for (var i = 0; i < n; i++) {
      pts[i * 3] = norm(d.x[i], 0); pts[i * 3 + 1] = norm(d.y[i], 1); pts[i * 3 + 2] = norm(d.z[i], 2);
    }
    return { pts: pts, n: n, style: style };
  }
  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function project(x, y, z, w, h) {
    // data axes: x -> horizontal, y -> depth, z -> up; rotate around the vertical axis then tilt
    var cy = Math.cos(map.yaw), sy = Math.sin(map.yaw), cp = Math.cos(map.pitch), sp = Math.sin(map.pitch);
    var X = x * cy - y * sy, Y = x * sy + y * cy;
    var Z = z * cp + Y * sp, D = Y * cp - z * sp;      // D = distance into the screen
    var f = 3.4, s = (Math.min(w, h) * 0.27 * map.zoom) * f / (f + D);
    return [w / 2 + X * s, h * 0.45 - Z * s, D];
  }

  function drawMapFrame() {
    var canvas = $("#map-canvas");
    if (!canvas || !map.layers) return;
    var dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    var ink = cssVar("--ink") || "#16202B", muted = cssVar("--muted") || "#5A6676", line = cssVar("--line") || "#D7DEE8";

    // floor grid and box edges
    ctx.lineWidth = 1;
    ctx.strokeStyle = line;
    function seg(a, b) { var p = project(a[0], a[1], a[2], w, h), q = project(b[0], b[1], b[2], w, h); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
    for (var g = -1; g <= 1.0001; g += 0.5) { seg([g, -1, -1], [g, 1, -1]); seg([-1, g, -1], [1, g, -1]); }
    var C = [-1, 1];
    C.forEach(function (a) { C.forEach(function (b) { seg([a, b, -1], [a, b, 1]); seg([a, -1, b], [a, 1, b]); seg([-1, a, b], [1, a, b]); }); });

    // axis ticks and titles on the front edges
    ctx.fillStyle = muted; ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    var yFront = Math.sin(map.yaw) > 0 ? -1 : 1, xFront = Math.cos(map.yaw) > 0 ? 1 : -1;
    TICKS[0].vals.forEach(function (v, i) { var p = project(norm(v, 0), yFront * 1.12, -1.08, w, h); ctx.fillText(TICKS[0].text[i], p[0], p[1]); });
    TICKS[1].vals.forEach(function (v, i) { var p = project(xFront * 1.12, norm(v, 1), -1.08, w, h); ctx.fillText(TICKS[1].text[i], p[0], p[1]); });
    TICKS[2].vals.forEach(function (v, i) { var p = project(-xFront * 1.08, yFront * 1.08, norm(v, 2), w, h); ctx.fillText(TICKS[2].text[i], p[0], p[1]); });
    ctx.fillStyle = ink; ctx.font = "600 12px Inter, Segoe UI, sans-serif";
    var t0 = project(0, yFront * 1.32, -1.15, w, h); ctx.fillText(TICKS[0].title, t0[0], t0[1]);
    var t1 = project(xFront * 1.34, 0, -1.15, w, h); ctx.fillText(TICKS[1].title, t1[0], t1[1]);
    var t2 = project(-xFront * 1.1, yFront * 1.1, 1.22, w, h); ctx.fillText(TICKS[2].title, t2[0], t2[1]);

    // points: background layers sorted back to front, then this product's raters on top
    var L = map.layers, bg = [L[0], L[1]], all = [];
    bg.forEach(function (layer, li) {
      for (var i = 0; i < layer.n; i++) {
        var p = project(layer.pts[i * 3], layer.pts[i * 3 + 1], layer.pts[i * 3 + 2], w, h);
        all.push([p[2], p[0], p[1], li]);
      }
    });
    all.sort(function (a, b) { return b[0] - a[0]; });
    for (var k = 0; k < all.length; k++) {
      var it = all[k], st = bg[it[3]].style, shade = Math.max(0.35, Math.min(1, 0.75 - it[0] * 0.3));
      ctx.globalAlpha = st.alpha * shade;
      ctx.fillStyle = st.colour;
      ctx.fillRect(it[1] - st.size / 2, it[2] - st.size / 2, st.size, st.size);
    }
    ctx.globalAlpha = 1;
    [L[2], L[3]].forEach(function (layer) {
      var st = layer.style;
      for (var i = 0; i < layer.n; i++) {
        var p = project(layer.pts[i * 3], layer.pts[i * 3 + 1], layer.pts[i * 3 + 2], w, h);
        ctx.beginPath();
        if (st.shape === "diamond") {
          ctx.moveTo(p[0], p[1] - st.size); ctx.lineTo(p[0] + st.size, p[1]); ctx.lineTo(p[0], p[1] + st.size); ctx.lineTo(p[0] - st.size, p[1]); ctx.closePath();
        } else { ctx.arc(p[0], p[1], st.size * 0.8, 0, Math.PI * 2); }
        ctx.fillStyle = st.colour; ctx.fill();
        ctx.lineWidth = 1.2; ctx.strokeStyle = st.edge; ctx.stroke();
      }
    });
  }

  function tick() {
    map.raf = 0;
    if (map.auto && map.visible) {
      map.yaw += 0.004; map.frames = (map.frames || 0) + 1;
      if (map.frames > 1800) map.auto = false;  // stop turning after about 30 seconds
      drawMapFrame(); map.raf = requestAnimationFrame(tick);
    }
  }
  function startAuto() { if (!map.raf) map.raf = requestAnimationFrame(tick); }

  (function initMapInput() {
    var canvas = $("#map-canvas"), pointers = {}, last = null, pinch = 0;
    if (!canvas) return;
    function stopAuto() { map.auto = false; var hint = $("#map-hint"); if (hint) hint.style.opacity = "0"; }
    canvas.addEventListener("pointerdown", function (e) { canvas.setPointerCapture(e.pointerId); pointers[e.pointerId] = [e.clientX, e.clientY]; last = [e.clientX, e.clientY]; stopAuto(); });
    canvas.addEventListener("pointermove", function (e) {
      if (!pointers[e.pointerId]) return;
      pointers[e.pointerId] = [e.clientX, e.clientY];
      var ids = Object.keys(pointers);
      if (ids.length === 2) {
        var a = pointers[ids[0]], b = pointers[ids[1]], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) map.zoom = Math.max(0.5, Math.min(3, map.zoom * d / pinch));
        pinch = d;
      } else if (last) {
        map.yaw += (e.clientX - last[0]) * 0.008;
        map.pitch = Math.max(-0.2, Math.min(1.45, map.pitch + (e.clientY - last[1]) * 0.006));
        last = [e.clientX, e.clientY];
      }
      drawMapFrame();
    });
    function up(e) { delete pointers[e.pointerId]; pinch = 0; last = null; }
    canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("wheel", function (e) { e.preventDefault(); stopAuto(); map.zoom = Math.max(0.5, Math.min(3, map.zoom * (e.deltaY < 0 ? 1.1 : 0.9))); drawMapFrame(); }, { passive: false });
    canvas.addEventListener("dblclick", function () { map.yaw = -0.9; map.pitch = 0.42; map.zoom = 1; drawMapFrame(); });
    if (window.ResizeObserver) new ResizeObserver(function () { drawMapFrame(); }).observe(canvas);
    if (window.IntersectionObserver) new IntersectionObserver(function (en) { map.visible = en[0].isIntersecting; if (map.visible) startAuto(); }).observe(canvas);
  })();

  function loadAccounts() {
    if (accounts) return Promise.resolve(accounts);
    return api("/api/accounts").then(function (a) { accounts = a; return a; });
  }

  function drawMap(data) {
    loadAccounts().then(function (a) {
      var ink = cssVar("--ink") || "#16202B";
      map.layers = [
        packLayer(a.normal, { colour: "#56B4E9", size: 2.2, alpha: 0.5 }),
        packLayer(a.flagged, { colour: "#D55E00", size: 2.6, alpha: 0.75 }),
        packLayer(data.raters.normal, { colour: "#0072B2", size: 6, edge: ink, shape: "circle" }),
        packLayer(data.raters.flagged, { colour: "#F0E442", size: 6.5, edge: "#1B1F24", shape: "diamond" })
      ];
      drawMapFrame();
      if (map.auto) startAuto();
    }).catch(function () {
      var hint = $("#map-hint"); if (hint) hint.textContent = "Couldn\u2019t load the account map.";
    });
  }

  /* ---------------- detection breakdown ---------------- */
  var SIGNAL_FORMAT = {
    median_rater_days: { fmt: function (v) { return v === null ? "\u2013" : thousands(v) + " days"; }, bad: "low" },
    short_share: { fmt: function (v) { return v === null ? "\u2013" : Math.round(v * 100) + "%"; }, bad: "high" },
    max_burst: { fmt: function (v) { return v === null ? "\u2013" : Math.round(v) + (Math.round(v) === 1 ? " account" : " accounts"); }, bad: "high" },
    five_star_share: { fmt: function (v) { return v === null ? "\u2013" : Math.round(v * 100) + "%"; }, bad: "high" }
  };

  function renderBreakdown(data) {
    var p = data.product, sig = data.signals || {}, low = p.suspicious_low || 0, high = p.suspicious_high || 0;
    var range = $("#ci-range"), point = $("#ci-point");
    range.style.left = "0%"; range.style.width = "0%"; point.style.left = "0%";
    requestAnimationFrame(function () {
      range.style.left = (low * 100).toFixed(1) + "%";
      range.style.width = Math.max(1, (high - low) * 100).toFixed(1) + "%";
      point.style.left = ((p.suspicious_share || 0) * 100).toFixed(1) + "%";
    });
    $("#ci-text").textContent = p.n_suspicious > 0
      ? p.n_suspicious + " of " + p.n_ratings + " ratings (" + Math.round(p.suspicious_share * 100) + "%) come from flagged accounts. With 95% confidence the true share is between " + Math.round(low * 100) + "% and " + Math.round(high * 100) + "%; the score uses the lower end, so small products aren\u2019t flagged on thin evidence."
      : "No ratings come from flagged accounts. Even allowing for chance, at most " + Math.round(high * 100) + "% could be suspicious.";
    $("#f-rf").textContent = sig.flagged_by_rf || 0;
    $("#f-burst").textContent = sig.flagged_by_burst || 0;
    $("#f-score").textContent = sig.mean_score_flagged === null || sig.mean_score_flagged === undefined ? "\u2013" : Math.round(sig.mean_score_flagged * 100) + "%";

    var ul = $("#signals"); ul.innerHTML = "";
    (data.typical || []).forEach(function (t) {
      var spec = SIGNAL_FORMAT[t.signal]; if (!spec) return;
      var v = sig[t.signal];
      var unusual = v !== null && v !== undefined && (spec.bad === "high" ? v > t.high : v < t.low);
      var li = el("li", "signal");
      li.appendChild(el("span", "s-name", t.label));
      var st = el("span", "s-status " + (unusual ? "warn" : "ok"), (unusual ? "! Unusual" : "\u2713 Normal"));
      li.appendChild(st);
      var bars = el("div", "s-bars"), max = Math.max(v || 0, t.typical || 0, t.high || 0) * 1.08 || 1;
      [["This product", v, "this"], ["Typical", t.typical, "typ"]].forEach(function (row) {
        var r = el("div", "s-bar " + row[2]);
        r.appendChild(el("span", null, row[0]));
        var track = el("div", "track"), fill = el("div", "fill");
        track.appendChild(fill); r.appendChild(track);
        r.appendChild(el("b", null, spec.fmt(row[1])));
        bars.appendChild(r);
        requestAnimationFrame(function () { fill.style.width = Math.min(100, ((row[1] || 0) / max) * 100).toFixed(1) + "%"; });
      });
      li.appendChild(bars);
      ul.appendChild(li);
    });
  }

  /* ---------------- summary numbers ---------------- */
  api("/api/summary").then(function (s) {
    var seen = (s.detection || [])[0] || {}, unseen = (s.detection || [])[1] || {};
    var boosted = 0;
    (s.verdicts || []).forEach(function (v) { boosted += v.boosted || 0; });
    var flaggedBoosted = 0;
    (s.verdicts || []).forEach(function (v) { if (v.verdict !== "Reliable") flaggedBoosted += v.boosted || 0; });
    var items = [
      [thousands(s.products), "products checked"],
      [Math.round((seen.recall || 0) * 100) + "%", "fake accounts caught (known attack types)"],
      [flaggedBoosted + " of " + boosted, "boosted products flagged"],
      [Math.round((seen.precision || 0) * 100) + "%", "of flags are right"]
    ];
    var box = $("#stats");
    items.forEach(function (it) {
      var c = el("div", "card stat");
      c.appendChild(el("b", null, it[0]));
      c.appendChild(el("span", null, it[1]));
      box.appendChild(c);
    });
  }).catch(function () {});

  /* ---------------- routing ---------------- */
  function route() {
    var m = location.hash.match(/^#\/p\/([A-Za-z0-9]+)/);
    if (m) loadProduct(m[1]);
  }
  window.addEventListener("hashchange", route);
  route();
})();
