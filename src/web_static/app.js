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

    renderPicks(data.picks || []);
    drawMap(data);
    if (window.innerWidth < 900 || window.scrollY < 200) {
      section.scrollIntoView({ behavior: "smooth", block: "start" });
    }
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

  /* ---------------- 3D map (Plotly) ---------------- */
  function loadAccounts() {
    if (accounts) return Promise.resolve(accounts);
    return api("/api/accounts").then(function (a) { accounts = a; return a; });
  }

  function drawMap(data) {
    var box = $("#map3d");
    if (!window.Plotly) {
      box.innerHTML = '<div class="map-msg">The 3D map couldn\u2019t start: its chart library (Plotly) didn\u2019t load. Try refreshing the page.</div>';
      return;
    }
    loadAccounts().then(function (a) {
      var dark = isDark();
      var ink = dark ? "#E8EEF5" : "#16202B", grid = dark ? "#2A394B" : "#D7DEE8", pane = dark ? "#111B27" : "#F4F7FB";
      function trace(d, name, colour, size, opacity, symbol, line) {
        return { type: "scatter3d", mode: "markers", name: name, x: d.x, y: d.y, z: d.z, hoverinfo: "name",
          marker: { size: size, color: colour, opacity: opacity, symbol: symbol || "circle", line: line || { width: 0 } } };
      }
      var traces = [
        trace(a.normal, "Normal accounts", "#56B4E9", 2, 0.28),
        trace(a.flagged, "Flagged accounts", "#D55E00", 2.4, 0.5),
        trace(data.raters.normal, "This product's raters", "#0072B2", 6, 1, "circle", { width: 1, color: ink }),
        trace(data.raters.flagged, "Its flagged raters", "#F0E442", 6, 1, "diamond", { width: 1, color: "#1B1F24" })
      ];
      function axis(title, tickvals, ticktext) {
        return { title: { text: title, font: { size: 12, color: ink } }, tickvals: tickvals, ticktext: ticktext,
          tickfont: { size: 10, color: ink }, gridcolor: grid, zerolinecolor: grid, backgroundcolor: pane, showbackground: true };
      }
      var layout = {
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", showlegend: false,
        margin: { l: 0, r: 0, t: 0, b: 0 },
        scene: {
          xaxis: axis("days active", [0, 1, 2, 3], ["1", "10", "100", "1000"]),
          yaxis: axis("days between ratings", [-1, 0, 1, 2, 3], ["0.1", "1", "10", "100", "1000"]),
          zaxis: axis("push above average (stars)"),
          camera: { eye: { x: 1.55, y: -1.45, z: 0.75 } },
          aspectmode: "cube"
        },
        font: { family: "Inter, Segoe UI, Roboto, sans-serif", color: ink }
      };
      box.innerHTML = "";
      Plotly.react(box, traces, layout, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "resetCameraLastSave3d"] });
    }).catch(function () {
      box.innerHTML = '<div class="map-msg">Couldn\u2019t load the account map.</div>';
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
      [s.products.toLocaleString(), "products checked"],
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
