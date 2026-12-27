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

  var BAND_TEXT = {
    "Reliable": "A score of 80 to 100 means few or no ratings look suspicious.",
    "Some suspicious activity": "A score of 50 to 79 means at least 1 in 5 ratings look suspicious.",
    "Highly suspicious": "A score below 50 means at least half of its ratings look suspicious."
  };
  var LOW_DATA = 10;   // fewer ratings than this is too little to be sure

  function plural(n, one, many) { return thousands(n) + " " + (n === 1 ? one : many); }
  function stars(x) { return fmt(x, 2) + " stars"; }

  // How much evidence the verdict rests on: number of ratings and width of the 95% range.
  function certainty(p) {
    var n = p.n_ratings, lo = Math.round((p.suspicious_low || 0) * 100), hi = Math.round((p.suspicious_high || 0) * 100);
    if (n < LOW_DATA) return { level: 1, label: "Low certainty", lowData: true,
      why: "Only " + plural(n, "rating", "ratings") + ". One or two fake ratings would change the picture, so treat this result as a first look." };
    if (n < 30 || hi - lo > 25) return { level: 2, label: "Medium certainty", lowData: false,
      why: "Based on " + plural(n, "rating", "ratings") + ". That is enough for a fair picture, but more ratings could still move the score." };
    return { level: 3, label: "High certainty", lowData: false,
      why: "Based on " + plural(n, "rating", "ratings") + ", and the likely share of suspicious ratings is narrow: " + lo + "% to " + hi + "%." };
  }

  function renderSummary(p) {
    var v = VERDICT[p.verdict] || VERDICT["Reliable"], n = p.n_ratings, k = p.n_suspicious || 0;
    var head, text, gap = (p.raw_mean !== null && p.clean_mean !== null) ? p.raw_mean - p.clean_mean : null;
    if (p.verdict === "Reliable") {
      head = "Looks trustworthy";
      text = k === 0 ? (n === 1 ? "Its only rating comes from a normal-looking account." : "All " + plural(n, "rating", "ratings") + " come from normal-looking accounts.")
                     : "Only " + k + " of its " + plural(n, "rating", "ratings") + " come from accounts that look fake, too few to change the picture.";
    } else {
      head = p.verdict === "Highly suspicious" ? "Be careful" : "Check before you buy";
      text = k + " of its " + plural(n, "rating", "ratings") + " come from accounts that look fake. ";
      if (p.clean_mean === null) text += "Without them, no genuine ratings are left to judge it by.";
      else if (Math.abs(gap) < 0.05) text += "Removing them barely changes its rating (" + stars(p.clean_mean) + ").";
      else text += "Its real rating is about " + stars(p.clean_mean) + ", not " + stars(p.raw_mean) + ".";
    }
    $("#s-head").textContent = head;
    $("#s-text").textContent = text;
    var icon = $("#s-icon"); icon.textContent = v.sym; icon.className = "s-icon " + v.cls;
    var cert = certainty(p), low = $("#s-lowdata");
    low.hidden = !cert.lowData;
    if (cert.lowData) {
      low.innerHTML = "";
      low.appendChild(el("b", null, "Too few ratings to be sure. "));
      low.appendChild(document.createTextNode("This product has only " + plural(n, "rating", "ratings") + ", so even a perfect score here is weak evidence."));
    }
    $("#s-cert-dots").setAttribute("data-level", cert.level);
    $("#s-cert-text").textContent = cert.label;
  }

  function whyLine(p) {
    if (p.clean_mean === null) return "Every rating comes from a flagged account, so there is no genuine rating to show.";
    var gap = p.raw_mean - p.clean_mean;
    if (Math.abs(gap) < 0.05) return "The two bars match: nobody was pushing this product's rating.";
    if (gap > 0) return "Flagged accounts push the rating up by " + fmt(gap, 2) + " stars. The coloured bar is what genuine shoppers think.";
    return "Flagged accounts pull the rating down by " + fmt(-gap, 2) + " stars. The coloured bar is what genuine shoppers think.";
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
    $("#p-meta").textContent = thousands(p.n_ratings) + (p.n_ratings === 1 ? " rating" : " ratings") + " \u00b7 id " + p.parent_asin;
    $("#p-summary").textContent = BAND_TEXT[p.verdict] || "";
    renderSummary(p);
    var basis = $("#g-basis"), cert = certainty(p);
    basis.textContent = "based on " + thousands(p.n_ratings) + (p.n_ratings === 1 ? " rating" : " ratings") + (cert.lowData ? ", too few to be sure" : "");
    basis.className = "g-basis" + (cert.lowData ? " low" : "");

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

    // what the two bars mean, in one sentence
    $("#why-line").textContent = whyLine(p);
    var signs = $("#signs"); signs.innerHTML = "";
    $("#signs-label").hidden = !(p.warning_signs || []).length;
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
    var note = $("#picks-note"), strong = picks.filter(function (pk) { return (pk.shared_raters || 0) >= 2; }).length;
    note.hidden = !(picks.length && strong === 0);
    note.textContent = "This product has few genuine raters, so each pick rests on a single shared shopper. Treat them as loose ideas.";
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
      stars.appendChild(document.createTextNode(" " + fmt(pk.clean_mean, 1) + " from " + pk.clean_n + " genuine ratings \u00b7 score " + Math.round(pk.reliability)));
      b.appendChild(stars);
      var why = el("span", "p-why"), sh = pk.shared_raters || 0;
      why.appendChild(el("b", null, sh >= 5 ? "Strong link: " : sh >= 2 ? "Some link: " : "Loose link: "));
      why.appendChild(document.createTextNode(sh === 1 ? "1 shopper rated both" : sh + " shoppers rated both"));
      if (pk.same_maker) why.appendChild(document.createTextNode(" \u00b7 same maker"));
      b.appendChild(why);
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
    { vals: [0, 1, 2, 3, 4], text: ["1", "10", "100", "1k", "10k"], title: "account age (days)" },
    { vals: [-1, 0, 1, 2, 3], text: ["0.1", "1", "10", "100", "1k"], title: "days between its ratings" },
    { vals: [-3, -2, -1, 0, 1, 2, 3], text: ["-3", "-2", "-1", "0", "+1", "+2", "+3"], title: "stars above the product's average" }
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

  // data axes: x -> horizontal, y -> depth, z -> up; rotate around the vertical axis, tilt, then add perspective
  function rotate(x, y, z, yaw, pitch) {
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    var X = x * cy - y * sy, Y = x * sy + y * cy;
    var Z = z * cp + Y * sp, D = Y * cp - z * sp;      // D = distance into the screen
    var k = 3.4 / (3.4 + D);
    return [X * k, Z * k, D];
  }
  // Scale and centre that make the box, its ticks and its axis titles fill the panel at the current angle.
  var fitCache = { key: "" };
  function fit(w, h) {
    var key = w + "x" + h + ":" + map.yaw.toFixed(4) + ":" + map.pitch.toFixed(4);
    if (fitCache.key !== key) {
      var yFront = Math.sin(map.yaw) > 0 ? -1 : 1, xFront = Math.cos(map.yaw) > 0 ? 1 : -1;
      var pts = [];
      [-1.12, 1.12].forEach(function (x) { [-1.12, 1.12].forEach(function (y) { [-1.1, 1.05].forEach(function (z) { pts.push([x, y, z]); }); }); });
      pts.push([0, yFront * 1.55, -1.25], [xFront * 1.55, 0, -1.25], [-xFront * 1.1, yFront * 1.1, 1.3]);
      var minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
      pts.forEach(function (q) {
        var r = rotate(q[0], q[1], q[2], map.yaw, map.pitch);
        minX = Math.min(minX, r[0]); maxX = Math.max(maxX, r[0]); minZ = Math.min(minZ, r[1]); maxZ = Math.max(maxZ, r[1]);
      });
      var s = Math.min((w - Math.min(150, w * 0.2)) / (maxX - minX), (h - 40) / (maxZ - minZ));
      fitCache = { key: key, s: s, mx: (minX + maxX) / 2, mz: (minZ + maxZ) / 2 };
    }
    return fitCache;
  }
  function project(x, y, z, w, h) {
    var r = rotate(x, y, z, map.yaw, map.pitch), F = fit(w, h), s = F.s * map.zoom;
    return [w / 2 + (r[0] - F.mx) * s, h / 2 - (r[1] - F.mz) * s, r[2]];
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
    ctx.font = (w < 500 ? "700 11px" : "700 12px") + " Inter, Segoe UI, sans-serif";
    function title(text, p) {
      var tw = ctx.measureText(text).width + 12, x = Math.max(tw / 2 + 4, Math.min(w - tw / 2 - 4, p[0]));
      ctx.fillStyle = cssVar("--card") || "#fff"; ctx.globalAlpha = 0.85;
      ctx.fillRect(x - tw / 2, p[1] - 10, tw, 20);
      ctx.globalAlpha = 1; ctx.fillStyle = ink; ctx.fillText(text, x, p[1]);
    }
    title(TICKS[0].title, project(0, yFront * 1.55, -1.25, w, h));
    title(TICKS[1].title, project(xFront * 1.55, 0, -1.25, w, h));
    title(TICKS[2].title, project(-xFront * 1.1, yFront * 1.1, 1.3, w, h));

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
    // label pointing at where this product's raters sit
    var sx = 0, sz = 0, cnt = 0;
    [L[2], L[3]].forEach(function (layer) {
      for (var i = 0; i < layer.n; i++) {
        var p = project(layer.pts[i * 3], layer.pts[i * 3 + 1], layer.pts[i * 3 + 2], w, h);
        sx += p[0]; sz += p[1]; cnt++;
      }
    });
    if (cnt) {
      var label = "this product's raters";
      ctx.font = "700 13px Inter, Segoe UI, sans-serif";
      var tw = ctx.measureText(label).width + 16;
      var cx = sx / cnt, cz = sz / cnt, lx = Math.max(8, Math.min(w - tw - 56, cx + 60)), lz = Math.max(28, cz - 70);
      ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(cx, cz); ctx.lineTo(lx + tw / 2, lz + 18); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = cssVar("--card") || "#fff"; ctx.globalAlpha = 0.92;
      ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(lx - 4, lz - 6, tw, 24, 8); else ctx.rect(lx - 4, lz - 6, tw, 24); ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = ink; ctx.textAlign = "left"; ctx.fillText(label, lx + 4, lz + 6);
    }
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
        if (pinch) map.zoom = Math.max(0.6, Math.min(3, map.zoom * d / pinch));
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
    function zoomBy(k) { stopAuto(); map.zoom = Math.max(0.6, Math.min(3, map.zoom * k)); drawMapFrame(); }
    function reset() { map.yaw = -0.9; map.pitch = 0.42; map.zoom = 1; drawMapFrame(); }
    // a plain scroll over the map scrolls the page; only a pinch (which browsers send as ctrl + wheel) zooms
    canvas.addEventListener("wheel", function (e) {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.08 : 0.93);
    }, { passive: false });
    canvas.addEventListener("dblclick", reset);
    $("#zoom-in").addEventListener("click", function () { zoomBy(1.2); });
    $("#zoom-out").addEventListener("click", function () { zoomBy(1 / 1.2); });
    $("#zoom-reset").addEventListener("click", reset);
    if (window.ResizeObserver) new ResizeObserver(function () { drawMapFrame(); }).observe(canvas);
    if (window.IntersectionObserver) new IntersectionObserver(function (en) { map.visible = en[0].isIntersecting; if (map.visible) startAuto(); }).observe(canvas);
  })();

  function loadAccounts() {
    if (accounts) return Promise.resolve(accounts);
    return api("/api/accounts").then(function (a) { accounts = a; return a; });
  }

  function mapCaption(data) {
    var nF = data.raters.flagged.x.length, nN = data.raters.normal.x.length, cap = $("#map-caption");
    cap.innerHTML = "";
    cap.appendChild(el("b", null, "What to look for: "));
    var t;
    if (!nF) t = "this product's " + plural(nN, "rater (the dark blue dot) sits", "raters (dark blue dots) sit") + " among the normal light-blue accounts, away from the orange clouds of fake-looking accounts. That is a good sign.";
    else if (nF > nN) t = nF + " of its " + (nF + nN) + " raters (yellow diamonds) sit inside the orange clouds of fake-looking accounts. That is why it is flagged.";
    else t = nF + " of its " + (nF + nN) + " raters (yellow diamonds) sit in the orange clouds of fake-looking accounts; the other " + nN + " (dark blue dots) look like normal shoppers.";
    cap.appendChild(document.createTextNode(t));
  }

  function drawMap(data) {
    mapCaption(data);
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
  // Plain names, what each sign means, which direction is bad, and how to show it.
  var SIGNALS = {
    median_rater_days: { name: "How old the raters' accounts are", bad: "low",
      mean: "Genuine shoppers' accounts are usually years old. A product rated mostly by brand-new accounts is a warning sign.",
      fmt: function (v) { return thousands(v) + " days"; }, max: function (v, t) { return Math.max(t.high * 1.15, v * 1.05); } },
    short_share: { name: "Raters whose account was used for under a week", bad: "high",
      mean: "Fake accounts are often used for a few days and then dropped.",
      fmt: function (v) { return Math.round(v * 100) + "%"; }, max: function () { return 1; } },
    max_burst: { name: "Biggest group of new accounts rating it within 3 days", bad: "high",
      mean: "Several brand-new accounts rating the same product in the same few days suggests a coordinated campaign. 0 or 1 is normal.",
      fmt: function (v) { return plural(Math.round(v), "account", "accounts"); }, max: function (v) { return Math.max(6, v * 1.1); } },
    five_star_share: { name: "Share of ratings that are 5 stars", bad: "high",
      mean: "Fake ratings are almost always 5 stars. Many genuine products also get lots of 5 stars, so this sign alone proves little.",
      fmt: function (v) { return Math.round(v * 100) + "%"; }, max: function () { return 1; } }
  };

  function renderBreakdown(data) {
    var p = data.product, sig = data.signals || {}, low = p.suspicious_low || 0, high = p.suspicious_high || 0;
    var cert = certainty(p);
    $("#cert-dots").setAttribute("data-level", cert.level);
    $("#cert-level").textContent = cert.label;
    $("#cert-why").textContent = cert.why;

    var range = $("#ci-range"), point = $("#ci-point");
    range.style.left = "0%"; range.style.width = "0%"; point.style.left = "0%";
    requestAnimationFrame(function () {
      range.style.left = (low * 100).toFixed(1) + "%";
      range.style.width = Math.max(1, (high - low) * 100).toFixed(1) + "%";
      point.style.left = ((p.suspicious_share || 0) * 100).toFixed(1) + "%";
    });
    var lo = Math.round(low * 100), hi = Math.round(high * 100), k = p.n_suspicious || 0, n = p.n_ratings;
    var measured = k + " of " + plural(n, "rating", "ratings") + " (" + Math.round((p.suspicious_share || 0) * 100) + "%) come from flagged accounts. ";
    $("#ci-text").textContent = measured + (hi - lo <= 5
      ? "The true share is almost certainly " + lo + "% to " + hi + "%."
      : "Allowing for chance, the true share is likely between " + lo + "% and " + hi + "% (the grey band). The verdict goes by the low end, " + lo + "%, so a product is only marked down when we are confident.");
    $("#f-rf").textContent = sig.flagged_by_rf || 0;
    $("#f-burst").textContent = sig.flagged_by_burst || 0;
    $("#f-score").textContent = sig.mean_score_flagged === null || sig.mean_score_flagged === undefined ? "none flagged" : Math.round(sig.mean_score_flagged * 100) + "%";

    $("#bd-compare").textContent = "Compared with genuine products of a similar size (" + (data.typical_label || "all sizes") + "), because bigger products naturally attract more new accounts and bigger groups.";
    var ul = $("#signals"), nUnusual = 0; ul.innerHTML = "";
    (data.typical || []).forEach(function (t) {
      var spec = SIGNALS[t.signal]; if (!spec) return;
      var v = sig[t.signal];
      if (v === null || v === undefined) return;
      var unusual = spec.bad === "high" ? v > t.high : v < t.low;
      if (unusual) nUnusual++;
      var max = spec.max(v, t), pct = function (x) { return Math.max(0, Math.min(100, (x / max) * 100)); };
      var li = el("li", "signal");
      li.appendChild(el("span", "s-name", spec.name));
      li.appendChild(el("span", "s-status " + (unusual ? "warn" : "ok"), unusual ? "! Unusual" : "\u2713 Normal"));
      li.appendChild(el("p", "s-mean", spec.mean));
      var scale = el("div", "s-scale");
      var bad = el("span", "bad " + (spec.bad === "high" ? "right" : "left"));
      if (spec.bad === "high") bad.style.width = (100 - pct(t.high)).toFixed(1) + "%"; else bad.style.width = pct(t.low).toFixed(1) + "%";
      scale.appendChild(bad);
      var typ = el("span", "typ"); typ.style.left = pct(t.typical).toFixed(1) + "%"; typ.title = "Typical genuine product";
      scale.appendChild(typ);
      var me = el("span", "me" + (unusual ? " warn" : "")); me.style.left = "0%"; me.title = "This product";
      scale.appendChild(me);
      requestAnimationFrame(function () { me.style.left = pct(v).toFixed(1) + "%"; });
      li.appendChild(scale);
      var vals = el("div", "s-vals");
      var a = el("span"); a.appendChild(document.createTextNode("This product: ")); a.appendChild(el("b", null, spec.fmt(v)));
      var b = el("span"); b.appendChild(document.createTextNode("Typical: ")); b.appendChild(el("b", null, spec.fmt(t.typical)));
      vals.appendChild(a); vals.appendChild(b);
      li.appendChild(vals);
      ul.appendChild(li);
    });
    var note = $("#bd-note");
    note.hidden = !(nUnusual && p.verdict === "Reliable");
    note.textContent = "One or two unusual signs on their own don't make a product suspicious. The verdict depends on how many of its ratings come from accounts the models flagged, shown on the left.";
  }

  /* ---------------- summary numbers ---------------- */
  api("/api/summary").then(function (s) {
    var byName = {};
    (s.detection || []).forEach(function (d) { byName[d.test_set] = d; });
    var seen = byName["seen attacks"] || {}, unseen = byName["unseen attacks"] || {};
    var boosted = 0, flaggedBoosted = 0, highBoosted = 0, genuine = 0, genuineWarned = 0;
    (s.verdicts || []).forEach(function (v) {
      boosted += v.boosted || 0; genuine += (v.n || 0) - (v.boosted || 0);
      if (v.verdict !== "Reliable") { flaggedBoosted += v.boosted || 0; genuineWarned += (v.n || 0) - (v.boosted || 0); }
      if (v.verdict === "Highly suspicious") highBoosted += v.boosted || 0;
    });
    var falseRate = seen.false_pos ? (seen.false_pos / (seen.false_pos + seen.true_neg)) * 1000 : null;
    var items = [
      [Math.round((seen.recall || 0) * 100) + "%", "of fake accounts caught", "for the attack types the models learned from"],
      [Math.round((unseen.recall || 0) * 100) + "%", "caught for new attack types", "attack styles the models never saw while learning"],
      [flaggedBoosted + " of " + boosted, "boosted products flagged", highBoosted + " of them as Highly suspicious"],
      [thousands(genuineWarned) + " of " + thousands(genuine), "genuine products get a warning",
        falseRate === null ? "" : "about " + Math.round(falseRate) + " in 1,000 genuine accounts are flagged by mistake"]
    ];
    var box = $("#stats");
    items.forEach(function (it) {
      var c = el("div", "card stat");
      c.appendChild(el("b", null, it[0]));
      c.appendChild(el("span", "st-title", it[1]));
      if (it[2]) c.appendChild(el("span", "st-note", it[2]));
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
