"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const THEME_STORAGE_KEY = "libimg_dash_theme";

const BOMB_CLASS_META = [
  { key: "b1_png_deflate", short: "B1", label: "PNG Deflate" },
  { key: "b2_extreme_aspect_overflow", short: "B2", label: "Extreme Aspect" },
  { key: "b3_jpeg_scan_bomb", short: "B3", label: "JPEG Scan" },
  { key: "b4_cyclic_ifd_chain", short: "B4", label: "Cyclic IFD" },
  { key: "b5_metadata_chunk_bomb", short: "B5", label: "Metadata Bomb" },
  { key: "b6_animated_frame_bomb", short: "B6", label: "Animated Frames" },
  { key: "b7_isobmff_grid_box_loop", short: "B7", label: "ISOBMFF Loop" },
  { key: "b8_jxl_modular_amp", short: "B8", label: "JXL Modular" },
  { key: "b9_exr_corrupt_chunk", short: "B9", label: "EXR Corrupt" },
  { key: "b10_truncated_or_opcode_overflow", short: "B10", label: "DNG Opcode" },
  { key: "oss_fuzz", short: "OSS", label: "OSS-Fuzz" },
  { key: "damaged_corpus", short: "DMG", label: "Damaged" },
];

const UNSAFE_TIER_META = {
  forbid_unsafe: { label: "forbid_unsafe", colorVar: "var(--tier-safe)" },
  isolated_simd_asm: { label: "isolated_simd_asm", colorVar: "var(--tier-simd)" },
  ipc_sandboxed: { label: "ipc_sandboxed", colorVar: "var(--tier-ipc)" },
  native_c_cpp: { label: "native_c_cpp", colorVar: "var(--tier-native)" },
};

const state = {
  payload: null,
  theme: "light",
};

// ---------------------------------------------------------------------------
// Safe DOM & SVG Builders (strictly createElement / createElementNS / textContent)
// ---------------------------------------------------------------------------

function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === null || val === undefined || val === false) continue;
      if (key === "className") {
        node.className = String(val);
      } else if (key === "text") {
        node.textContent = String(val);
      } else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) {
          if (dv !== null && dv !== undefined) {
            node.dataset[dk] = String(dv);
          }
        }
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (key === "checked" || key === "disabled" || key === "selected" || key === "hidden") {
        node[key] = Boolean(val);
      } else if (key === "value") {
        node.value = String(val);
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  appendChildren(node, children);
  return node;
}

function svgEl(tag, attrs = null, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === null || val === undefined) continue;
      node.setAttribute(key, String(val));
    }
  }
  appendChildren(node, children);
  return node;
}

function appendChildren(parent, children) {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) {
      appendChildren(parent, child);
    } else if (child instanceof Node) {
      parent.appendChild(child);
    } else {
      parent.appendChild(document.createTextNode(String(child)));
    }
  }
}

// ---------------------------------------------------------------------------
// Formatting & Math Helpers
// ---------------------------------------------------------------------------

function num(v, fallback = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtAxisTick(v) {
  const abs = Math.abs(v);
  if (abs >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (abs >= 1e4) return `${(v / 1e3).toFixed(0)}k`;
  return v.toFixed(abs >= 100 ? 0 : 1);
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined) return "N/A";
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : "N/A";
}

function fmtInt(v) {
  if (v === null || v === undefined) return "N/A";
  const n = Number(v);
  return Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "N/A";
}

function fmtMsFromNs(ns, digits = 3) {
  if (ns === null || ns === undefined) return "N/A";
  const n = Number(ns);
  return Number.isFinite(n) ? (n / 1e6).toFixed(digits) : "N/A";
}

function fmtUsFromNs(ns, digits = 1) {
  if (ns === null || ns === undefined) return "N/A";
  const n = Number(ns);
  return Number.isFinite(n) ? (n / 1e3).toFixed(digits) : "N/A";
}

function fmtBytes(bytes) {
  if (bytes === null || bytes === undefined) return "N/A";
  const n = Number(bytes);
  if (!Number.isFinite(n)) return "N/A";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

function fmtMiB(bytes) {
  if (bytes === null || bytes === undefined) return "N/A";
  const n = Number(bytes);
  return Number.isFinite(n) ? (n / (1024 * 1024)).toFixed(2) : "N/A";
}

function shortSha(sha, len = 12) {
  if (!sha) return "N/A";
  const s = String(sha);
  return s.length > len ? s.slice(0, len) : s;
}

function geomean(values) {
  const pos = values.filter((x) => Number.isFinite(x) && x > 0);
  if (pos.length === 0) return null;
  const sumLog = pos.reduce((acc, x) => acc + Math.log(x), 0);
  return Math.exp(sumLog / pos.length);
}

function harmonicMean(values) {
  const pos = values.filter((x) => Number.isFinite(x) && x > 0);
  if (pos.length === 0) return null;
  const sumInv = pos.reduce((acc, x) => acc + 1 / x, 0);
  return sumInv > 0 ? pos.length / sumInv : null;
}

function medianOf(values) {
  const finite = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (finite.length === 0) return null;
  const mid = Math.floor(finite.length / 2);
  return finite.length % 2 === 1 ? finite[mid] : (finite[mid - 1] + finite[mid]) / 2;
}

function trialHref(trialId, runId = null) {
  const base = `#/trial/${encodeURIComponent(trialId)}`;
  if (!runId) return base;
  const matches = state.payload?.trialsAllById?.get(trialId) || [];
  if (matches.length > 1) {
    return `${base}?run=${encodeURIComponent(runId)}`;
  }
  return base;
}

function runHref(runId) {
  return `#/run/${encodeURIComponent(runId)}`;
}

function libraryHref(name) {
  return `#/library/${encodeURIComponent(name)}`;
}

function makePill(text, variant = "") {
  const cls = variant ? `pill pill-${variant}` : "pill";
  return el("span", { className: cls, text });
}

function makeUnsafeBadge(tier) {
  const key = String(tier || "unknown");
  return el(
    "span",
    { className: "legend-item" },
    el("span", { className: `tier-dot tier-${key}` }),
    el("span", { className: "mono", text: key })
  );
}

// ---------------------------------------------------------------------------
// Theme Management
// ---------------------------------------------------------------------------

function initTheme() {
  let saved = "light";
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "dark" || raw === "light") {
      saved = raw;
    }
  } catch (_err) {
    saved = "light";
  }
  applyTheme(saved);
}

function applyTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  const btn = document.getElementById("theme-toggle");
  if (btn) {
    btn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
  }
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, state.theme);
  } catch (_err) {
    // Ignore restricted storage contexts.
  }
}

// ---------------------------------------------------------------------------
// Payload Boundary Normalization
// ---------------------------------------------------------------------------

function normalizePayload(raw) {
  if (!raw || typeof raw !== "object") {
    throw new Error("data.json root must be a JSON object");
  }
  const runs = Array.isArray(raw.runs) ? raw.runs : [];
  const hostEnvs = Array.isArray(raw.host_envs) ? raw.host_envs : [];
  const binaries = Array.isArray(raw.binaries) ? raw.binaries : [];
  const inputs = Array.isArray(raw.inputs) ? raw.inputs : [];
  const tests = Array.isArray(raw.tests) ? raw.tests : [];
  const trials = Array.isArray(raw.trials) ? raw.trials : [];
  const leaderboard = Array.isArray(raw.leaderboard) ? raw.leaderboard : [];
  const corpusRates = Array.isArray(raw.corpus_rates) ? raw.corpus_rates : [];
  const stratumRates = Array.isArray(raw.stratum_rates) ? raw.stratum_rates : [];
  const paretoSlices = Array.isArray(raw.pareto_slices) ? raw.pareto_slices : [];
  const regressionSeries = Array.isArray(raw.regression_series) ? raw.regression_series : [];
  const wasmBundles = Array.isArray(raw.wasm_bundles) ? raw.wasm_bundles : [];
  const safetyRows = Array.isArray(raw.safety_rows) ? raw.safety_rows : [];
  const hypothesisGates = Array.isArray(raw.hypothesis_gates) ? raw.hypothesis_gates : [];

  const runsById = new Map();
  for (const r of runs) runsById.set(r.run_id, r);

  const hostsBySha = new Map();
  for (const h of hostEnvs) hostsBySha.set(h.host_env_sha256, h);

  const binariesBySha = new Map();
  const binariesById = new Map();
  for (const b of binaries) {
    binariesBySha.set(b.binary_spec_sha256, b);
    binariesById.set(b.binary_id, b);
  }

  const inputsBySha = new Map();
  for (const inp of inputs) inputsBySha.set(inp.input_spec_sha256, inp);

  const testsBySha = new Map();
  for (const t of tests) testsBySha.set(t.test_spec_sha256, t);

  const trialsById = new Map();
  const trialsAllById = new Map();
  const trialsByRunId = new Map();
  const trialsByLibrary = new Map();
  for (const tr of trials) {
    if (!trialsById.has(tr.trial_id)) {
      trialsById.set(tr.trial_id, tr);
    }
    const list = trialsAllById.get(tr.trial_id) || [];
    list.push(tr);
    trialsAllById.set(tr.trial_id, list);

    const rList = trialsByRunId.get(tr.run_id) || [];
    rList.push(tr);
    trialsByRunId.set(tr.run_id, rList);

    const lList = trialsByLibrary.get(tr.library_name) || [];
    lList.push(tr);
    trialsByLibrary.set(tr.library_name, lList);
  }

  const wasmByBinaryId = new Map();
  for (const w of wasmBundles) {
    if (w && w.binary_id && !wasmByBinaryId.has(w.binary_id)) {
      wasmByBinaryId.set(w.binary_id, w);
    }
  }

  const safetyByTrialId = new Map();
  for (const s of safetyRows) {
    safetyByTrialId.set(s.trial_id, s);
  }

  return {
    schema_version: raw.schema_version || "unknown",
    generated_at_utc: raw.generated_at_utc || "",
    db_path: raw.db_path || "",
    overview: raw.overview || {},
    facets: raw.facets || {},
    runs,
    hostEnvs,
    binaries,
    inputs,
    tests,
    trials,
    leaderboard,
    corpusRates,
    stratumRates,
    paretoSlices,
    regressionSeries,
    wasmBundles,
    safetyRows,
    hypothesisGates,
    runsById,
    hostsBySha,
    binariesBySha,
    binariesById,
    inputsBySha,
    testsBySha,
    trialsById,
    trialsAllById,
    trialsByRunId,
    trialsByLibrary,
    wasmByBinaryId,
    safetyByTrialId,
  };
}

// ---------------------------------------------------------------------------
// Hash Routing
// ---------------------------------------------------------------------------

function parseRoute(hashStr) {
  const clean = (hashStr || "").replace(/^#/, "");
  if (!clean || clean === "/") {
    return { name: "overview", param: null, query: new URLSearchParams(), unknown: false };
  }
  const qIdx = clean.indexOf("?");
  const pathPart = qIdx >= 0 ? clean.slice(0, qIdx) : clean;
  const queryPart = qIdx >= 0 ? clean.slice(qIdx + 1) : "";
  const query = new URLSearchParams(queryPart);
  const segs = pathPart.split("/").filter((s) => s.length > 0);
  const head = segs[0] || "overview";

  if (head === "overview" && segs.length === 1) {
    return { name: "overview", param: null, query, unknown: false };
  }
  if (head === "cut" && segs.length === 1) {
    return { name: "cut", param: null, query, unknown: false };
  }
  if (head === "compare" && segs.length === 1) {
    return { name: "compare", param: null, query, unknown: false };
  }
  if (head === "safety" && segs.length === 1) {
    return { name: "safety", param: null, query, unknown: false };
  }
  if ((head === "trial" || head === "run" || head === "library") && segs.length >= 2) {
    try {
      return {
        name: head,
        param: decodeURIComponent(segs.slice(1).join("/")),
        query,
        unknown: false,
      };
    } catch (_err) {
      return { name: "overview", param: clean, query, unknown: true };
    }
  }
  return { name: "overview", param: clean, query, unknown: true };
}

function updateActiveNav(routeName) {
  const links = document.querySelectorAll(".nav-link");
  for (const link of links) {
    const r = link.getAttribute("data-route");
    if (r === routeName) {
      link.classList.add("active");
    } else {
      link.classList.remove("active");
    }
  }
}

function setHashQuietly(hash) {
  if (window.location.hash !== hash) {
    window.history.replaceState(null, "", hash);
  }
}

// ---------------------------------------------------------------------------
// Overview View (#/overview)
// ---------------------------------------------------------------------------

function gateVariant(verdict) {
  if (verdict === "PASS") return "pass";
  if (verdict === "FAIL") return "fail";
  return "warn";
}

function isAdversarialRow(row) {
  return row.corpus_slice === "adversarial" || Boolean(row.bomb_class);
}

function isSafetyPass(row) {
  const isAdv = isAdversarialRow(row);
  return (
    Boolean(row.budget_honored) &&
    !row.crash_or_ub &&
    num(row.leaked_bytes, 0) === 0 &&
    (!isAdv || Boolean(row.fidelity_passed))
  );
}

function computeTopPerformers(payload) {
  const lb = payload.leaderboard;
  const nonAdv = lb.filter((r) => r.corpus_slice !== "adversarial");

  const jpegRows = nonAdv
    .filter((r) => r.format_family === "jpeg")
    .sort((a, b) => num(b.src_mp_s) - num(a.src_mp_s));
  const bestJpeg = jpegRows.find((r) => r.size_class === "S2") || jpegRows[0] || null;

  const alphaRows = nonAdv
    .filter((r) => String(r.input_id || "").includes("uialpha") || r.format_family === "png")
    .sort((a, b) => num(b.src_mp_s) - num(a.src_mp_s));
  const bestAlpha =
    alphaRows.find((r) => String(r.input_id || "").includes("uialpha")) || alphaRows[0] || null;

  const rangeRows = nonAdv
    .filter((r) => r.transport_profile === "T_range_http")
    .sort((a, b) => num(b.src_mp_s) - num(a.src_mp_s));
  const bestRange = rangeRows[0] || null;

  const safetyRows = payload.safetyRows;
  const totalSafety = safetyRows.length;
  const totalPass = safetyRows.filter(isSafetyPass).length;
  const byLib = new Map();
  for (const s of safetyRows) {
    const cur = byLib.get(s.library_name) || { pass: 0, total: 0 };
    cur.total += 1;
    if (isSafetyPass(s)) cur.pass += 1;
    byLib.set(s.library_name, cur);
  }
  const perfectLibs = [...byLib.entries()]
    .filter(([, c]) => c.total >= 10 && c.pass === c.total)
    .map(([name, c]) => ({ name, pass: c.pass, total: c.total }));

  return { bestJpeg, bestAlpha, bestRange, totalSafety, totalPass, perfectLibs };
}

function renderOverview(payload, root, notice = null) {
  const ov = payload.overview;
  const latestRun = ov.latest_run_id ? payload.runsById.get(ov.latest_run_id) : payload.runs[payload.runs.length - 1];
  const primaryHost = payload.hostEnvs[0];

  const blocks = [];
  if (notice) {
    blocks.push(
      el("div", { className: "panel" }, el("span", { className: "muted", text: notice }))
    );
  }

  // Provenance bar
  const provItems = [];
  if (latestRun) {
    provItems.push(
      el(
        "span",
        { className: "prov-item" },
        el("span", { className: "prov-label", text: "Active Run:" }),
        el("a", { href: runHref(latestRun.run_id), className: "mono", text: latestRun.run_id })
      )
    );
    provItems.push(
      el(
        "span",
        { className: "prov-item" },
        el("span", { className: "prov-label", text: "Git SHA:" }),
        el("code", { text: latestRun.git_sha || ov.latest_git_sha || "N/A" })
      )
    );
    provItems.push(
      el(
        "span",
        { className: "prov-item" },
        el("span", { className: "prov-label", text: "Suite:" }),
        el("code", { text: latestRun.suite_id || "N/A" })
      )
    );
  }
  if (primaryHost) {
    provItems.push(
      el(
        "span",
        { className: "prov-item" },
        el("span", { className: "prov-label", text: "Host:" }),
        el("span", {
          text: `${primaryHost.machine_id} · ${primaryHost.cpu_model} (${primaryHost.physical_cores}C/${primaryHost.logical_cores}T, ${fmtBytes(primaryHost.ram_bytes)})`,
        })
      )
    );
    if (primaryHost.stream_triad_gb_s !== null && primaryHost.stream_triad_gb_s !== undefined) {
      provItems.push(
        el(
          "span",
          { className: "prov-item" },
          el("span", { className: "prov-label", text: "STREAM Triad:" }),
          el("span", { className: "mono", text: `${fmtNum(primaryHost.stream_triad_gb_s, 2)} GB/s` })
        )
      );
    }
  }
  if (provItems.length > 0) {
    blocks.push(el("section", { className: "provenance-bar", "aria-label": "Active run provenance" }, provItems));
  }

  // KPI summary cards
  const libraryCount = (payload.facets.libraries || []).length || payload.trialsByLibrary.size;
  const kpis = [
    { label: "Runs", value: fmtInt(ov.run_count ?? payload.runs.length), sub: "Suite executions" },
    { label: "Trials Executed", value: fmtInt(ov.trial_count ?? payload.trials.length), sub: `${fmtInt(ov.valid_for_ranking_count ?? 0)} valid for ranking` },
    { label: "Leaderboard Rows", value: fmtInt(ov.leaderboard_count ?? payload.leaderboard.length), sub: "Non-adversarial ranked" },
    {
      label: "Safety Pass",
      value: `${fmtInt(ov.safety_pass_count ?? 0)} / ${fmtInt(ov.safety_row_count ?? payload.safetyRows.length)}`,
      sub: "Adversarial B1–B10",
    },
    { label: "Hosts", value: fmtInt((payload.facets.hosts || []).length || 1), sub: `${fmtInt(ov.host_count ?? payload.hostEnvs.length)} env snapshots` },
    { label: "Adapters", value: fmtInt(libraryCount), sub: `${fmtInt(ov.binary_count ?? payload.binaries.length)} pinned binaries` },
    {
      label: "Gates Pass / Fail",
      value: `${fmtInt(ov.gates_passed ?? 0)} / ${fmtInt(ov.gates_failed ?? 0)}`,
      sub: `${fmtInt(ov.gates_insufficient_data ?? 0)} insufficient data`,
    },
  ];
  blocks.push(
    el(
      "section",
      { "aria-labelledby": "overview-kpi-heading" },
      el("div", { className: "section-header" }, el("h2", { id: "overview-kpi-heading", text: "Overview" })),
      el(
        "div",
        { className: "kpi-grid" },
        kpis.map((k) =>
          el(
            "div",
            { className: "kpi-card" },
            el("div", { className: "kpi-label", text: k.label }),
            el("div", { className: "kpi-value", text: k.value }),
            el("div", { className: "kpi-sub", text: k.sub })
          )
        )
      )
    )
  );

  // Quick Top-Performers strip
  const top = computeTopPerformers(payload);
  const spotlights = [];
  if (top.bestJpeg) {
    spotlights.push(
      el(
        "div",
        { className: "spotlight-card" },
        el("div", { className: "spotlight-kicker", text: "JPEG 1080p Decode Leader" }),
        el("div", { className: "spotlight-headline", text: top.bestJpeg.binary_id }),
        el("div", { className: "spotlight-metric", text: `${fmtNum(top.bestJpeg.src_mp_s, 2)} MP/s` }),
        el("div", {
          className: "spotlight-meta",
          text: `${top.bestJpeg.input_id} · ${fmtMsFromNs(top.bestJpeg.median_ns)} ms · ${fmtMiB(top.bestJpeg.vm_hwm_bytes)} MiB`,
        }),
        el(
          "div",
          { className: "spotlight-links" },
          el("a", { href: "#/cut?format=jpeg", text: "Explore JPEG Cut" }),
          el("a", { href: trialHref(top.bestJpeg.trial_id, top.bestJpeg.run_id), text: "Trial Detail" })
        )
      )
    );
  }
  if (top.bestAlpha) {
    spotlights.push(
      el(
        "div",
        { className: "spotlight-card" },
        el("div", { className: "spotlight-kicker", text: "PNG UI Alpha Leader" }),
        el("div", { className: "spotlight-headline", text: top.bestAlpha.binary_id }),
        el("div", { className: "spotlight-metric", text: `${fmtNum(top.bestAlpha.src_mp_s, 2)} MP/s` }),
        el("div", {
          className: "spotlight-meta",
          text: `${top.bestAlpha.input_id} · ${fmtMsFromNs(top.bestAlpha.median_ns)} ms · ${fmtMiB(top.bestAlpha.vm_hwm_bytes)} MiB`,
        }),
        el(
          "div",
          { className: "spotlight-links" },
          el("a", { href: "#/cut?format=png&q=uialpha", text: "Explore UI Alpha Cut" }),
          el("a", { href: trialHref(top.bestAlpha.trial_id, top.bestAlpha.run_id), text: "Trial Detail" })
        )
      )
    );
  }
  if (top.bestRange) {
    spotlights.push(
      el(
        "div",
        { className: "spotlight-card" },
        el("div", { className: "spotlight-kicker", text: "Range HTTP Transport" }),
        el("div", { className: "spotlight-headline", text: top.bestRange.binary_id }),
        el("div", { className: "spotlight-metric", text: `${fmtNum(top.bestRange.src_mp_s, 2)} MP/s` }),
        el("div", {
          className: "spotlight-meta",
          text: `${top.bestRange.input_id} · Read Amp ${fmtNum(top.bestRange.read_amplification, 2)}x · ${fmtBytes(top.bestRange.bytes_read)} read`,
        }),
        el(
          "div",
          { className: "spotlight-links" },
          el("a", { href: "#/cut?transport=T_range_http", text: "Explore Range HTTP" }),
          el("a", { href: "#/compare", text: "Compare A vs B" })
        )
      )
    );
  }
  spotlights.push(
    el(
      "div",
      { className: "spotlight-card" },
      el("div", { className: "spotlight-kicker", text: "Adversarial Safety (H11)" }),
      el("div", {
        className: "spotlight-headline",
        text:
          top.perfectLibs.length > 0
            ? top.perfectLibs.map((l) => `${l.name} (${l.pass}/${l.total})`).join(", ")
            : "B1–B10 Gate Matrix",
      }),
      el("div", { className: "spotlight-metric", text: `${top.totalPass} / ${top.totalSafety} safe` }),
      el("div", {
        className: "spotlight-meta",
        text: "Budget honored, zero crash/UB, zero leak & bomb rejection",
      }),
      el(
        "div",
        { className: "spotlight-links" },
        el("a", { href: "#/safety", text: "Open Safety Matrix" })
      )
    )
  );

  blocks.push(
    el(
      "section",
      { "aria-labelledby": "spotlight-heading" },
      el("div", { className: "section-header" }, el("h2", { id: "spotlight-heading", text: "Quick Top Performers" })),
      el("div", { className: "spotlight-grid" }, spotlights)
    )
  );

  // Hypothesis Gates H1-H11
  const gateRows = payload.hypothesisGates.map((g) =>
    el(
      "tr",
      null,
      el("td", { className: "mono", text: g.id }),
      el("td", null, makePill(g.verdict, gateVariant(g.verdict))),
      el("td", { className: "num", text: fmtInt(g.sample_count) }),
      el("td", { text: g.claim }),
      el("td", { className: "muted", text: g.detail })
    )
  );
  blocks.push(
    el(
      "section",
      { "aria-labelledby": "gates-heading" },
      el(
        "div",
        { className: "section-header" },
        el("h2", { id: "gates-heading", text: "Hypothesis Gates (H1–H11)" }),
        el("span", { className: "muted", text: `${payload.hypothesisGates.length} release gates evaluated` })
      ),
      el(
        "div",
        { className: "table-wrap" },
        el(
          "table",
          { id: "gates-table" },
          el(
            "thead",
            null,
            el(
              "tr",
              null,
              el("th", { text: "Gate" }),
              el("th", { text: "Verdict" }),
              el("th", { className: "num", text: "Samples" }),
              el("th", { text: "Claim" }),
              el("th", { text: "Detail" })
            )
          ),
          el("tbody", null, gateRows.length ? gateRows : el("tr", null, el("td", { colSpan: "5", className: "empty-state", text: "No hypothesis gates recorded." })))
        )
      )
    )
  );

  // Recent runs & Adapter quick links
  const runRows = [...payload.runs].reverse().map((r) => {
    const rTrials = payload.trialsByRunId.get(r.run_id) || [];
    return el(
      "tr",
      null,
      el("td", null, el("a", { href: runHref(r.run_id), className: "mono", text: r.run_id })),
      el("td", { text: r.suite_id }),
      el("td", null, makePill(r.corpus_slice, r.corpus_slice === "adversarial" ? "warn" : "accent")),
      el("td", { className: "mono", text: r.git_sha }),
      el("td", { className: "num", text: fmtInt(rTrials.length) }),
      el("td", { className: "muted mono", text: r.started_at_utc })
    );
  });

  const adapterLinks = (payload.facets.libraries || [...payload.trialsByLibrary.keys()]).map((lib) =>
    el("a", { href: libraryHref(lib), className: "pill pill-accent", text: lib })
  );

  blocks.push(
    el(
      "section",
      { "aria-labelledby": "runs-heading" },
      el(
        "div",
        { className: "section-header" },
        el("h2", { id: "runs-heading", text: "Runs & Adapters" }),
        el("div", { className: "pill-list" }, adapterLinks)
      ),
      el(
        "div",
        { className: "table-wrap" },
        el(
          "table",
          null,
          el(
            "thead",
            null,
            el(
              "tr",
              null,
              el("th", { text: "Run ID" }),
              el("th", { text: "Suite" }),
              el("th", { text: "Slice" }),
              el("th", { text: "Git SHA" }),
              el("th", { className: "num", text: "Trials" }),
              el("th", { text: "Started (UTC)" })
            )
          ),
          el("tbody", null, runRows)
        )
      )
    )
  );

  root.replaceChildren(...blocks);
}

// ---------------------------------------------------------------------------
// By Cut Stratum Explorer & Pareto Frontier (#/cut)
// ---------------------------------------------------------------------------

function readCutFiltersFromQuery(query) {
  return {
    tier: query.get("tier") || "",
    mode: query.get("mode") || "",
    host: query.get("host") || "",
    library: query.get("library") || "",
    unsafe: query.get("unsafe") || "",
    fairness: query.get("fairness") || "",
    format: query.get("format") || "",
    size: query.get("size") || "",
    transport: query.get("transport") || "",
    threads: query.get("threads") || "",
    adv: query.get("adv") === "1",
    q: query.get("q") || "",
    sort: query.get("sort") || "src_mp_s",
    dir: query.get("dir") === "asc" ? "asc" : "desc",
    paretoX: query.get("px") === "wasm" ? "wasm" : "memory",
  };
}

function buildCutHash(f) {
  const params = new URLSearchParams();
  if (f.tier) params.set("tier", f.tier);
  if (f.mode) params.set("mode", f.mode);
  if (f.host) params.set("host", f.host);
  if (f.library) params.set("library", f.library);
  if (f.unsafe) params.set("unsafe", f.unsafe);
  if (f.fairness) params.set("fairness", f.fairness);
  if (f.format) params.set("format", f.format);
  if (f.size) params.set("size", f.size);
  if (f.transport) params.set("transport", f.transport);
  if (f.threads) params.set("threads", f.threads);
  if (f.adv) params.set("adv", "1");
  if (f.q) params.set("q", f.q);
  if (f.sort && f.sort !== "src_mp_s") params.set("sort", f.sort);
  if (f.dir && f.dir !== "desc") params.set("dir", f.dir);
  if (f.paretoX && f.paretoX !== "memory") params.set("px", f.paretoX);
  const qs = params.toString();
  return qs ? `#/cut?${qs}` : "#/cut";
}

function filterCutTrials(trials, f) {
  const needle = f.q.trim().toLowerCase();
  return trials.filter((t) => {
    if (!f.adv && t.corpus_slice === "adversarial") return false;
    if (f.tier && t.tier !== f.tier) return false;
    if (f.mode && t.comparison_mode !== f.mode) return false;
    if (f.host && t.machine_id !== f.host) return false;
    if (f.library && t.library_name !== f.library) return false;
    if (f.unsafe && t.unsafe_tier !== f.unsafe) return false;
    if (f.fairness && t.fairness_tier !== f.fairness) return false;
    if (f.format && t.format_family !== f.format) return false;
    if (f.size && t.size_class !== f.size) return false;
    if (f.transport && t.transport_profile !== f.transport) return false;
    if (f.threads && String(t.threads) !== String(f.threads)) return false;
    if (needle) {
      const hay = `${t.trial_id} ${t.binary_id} ${t.library_name} ${t.input_id} ${t.test_id} ${t.format_family}`.toLowerCase();
      if (!hay.includes(needle)) return false;
    }
    return true;
  });
}

function computeParetoFrontier(points) {
  // Lower X (memory / bytes) and higher Y (src_mp_s) is Pareto-optimal over valid_for_ranking trials.
  const ranked = points.filter((p) => Boolean(p.trial?.valid_for_ranking));
  const sorted = [...ranked].sort((a, b) => a.x - b.x || b.y - a.y);
  const frontier = [];
  let maxY = -Infinity;
  for (const pt of sorted) {
    if (pt.y > maxY) {
      frontier.push(pt);
      maxY = pt.y;
    }
  }
  return frontier;
}

function renderParetoSvg(payload, filteredTrials, paretoXMode, hostContainer) {
  const points = [];
  for (const tr of filteredTrials) {
    const rawMps = tr.throughput?.src_mp_s;
    const y = rawMps !== null && rawMps !== undefined ? num(rawMps, NaN) : NaN;
    if (!Number.isFinite(y)) continue;
    let x = NaN;
    if (paretoXMode === "wasm") {
      const wRow = payload.wasmByBinaryId.get(tr.binary_id);
      const bin = payload.binariesBySha.get(tr.binary_spec_sha256);
      const wBytes = wRow?.wasm_brotli_bytes ?? wRow?.wasm_raw_bytes ?? bin?.build?.wasm_artifact?.brotli_bytes ?? bin?.build?.wasm_artifact?.raw_bytes;
      if (wBytes !== null && wBytes !== undefined) {
        x = num(wBytes, NaN) / 1024;
      }
    } else {
      const vmBytes = tr.memory?.vm_hwm_bytes;
      if (vmBytes !== null && vmBytes !== undefined) {
        x = num(vmBytes, NaN) / (1024 * 1024);
      }
    }
    if (Number.isFinite(x)) {
      points.push({ x, y, trial: tr });
    }
  }

  const frame = el("div", { className: "svg-frame" });
  const tooltip = el("div", { className: "chart-tooltip", hidden: true });
  frame.appendChild(tooltip);

  if (points.length === 0) {
    frame.appendChild(
      el("div", {
        className: "empty-state",
        text:
          paretoXMode === "wasm"
            ? "No WASM bundle sizes available in the current cut."
            : "No trials with memory/throughput data match the active filters.",
      })
    );
    hostContainer.replaceChildren(frame);
    return;
  }

  const W = 880;
  const H = 330;
  const pad = { top: 22, right: 28, bottom: 48, left: 74 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  let minX = Math.min(...points.map((p) => p.x));
  let maxX = Math.max(...points.map((p) => p.x));
  let minY = Math.min(...points.map((p) => p.y));
  let maxY = Math.max(...points.map((p) => p.y));

  if (maxX <= minX) {
    minX = Math.max(0, minX - 1);
    maxX = maxX + 1;
  } else {
    const span = maxX - minX;
    minX = Math.max(0, minX - span * 0.06);
    maxX = maxX + span * 0.06;
  }
  if (maxY <= minY) {
    minY = Math.max(0, minY - 1);
    maxY = maxY + 1;
  } else {
    const span = maxY - minY;
    minY = Math.max(0, minY - span * 0.06);
    maxY = maxY + span * 0.08;
  }

  const scaleX = (x) => pad.left + ((x - minX) / (maxX - minX)) * plotW;
  const scaleY = (y) => pad.top + plotH - ((y - minY) / (maxY - minY)) * plotH;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "svg-chart",
    role: "img",
    "aria-label": "Pareto frontier scatter plot",
  });

  // Gridlines & ticks
  const ticks = 4;
  for (let i = 0; i <= ticks; i += 1) {
    const frac = i / ticks;
    const gy = pad.top + plotH - frac * plotH;
    const yVal = minY + frac * (maxY - minY);
    svg.appendChild(
      svgEl("line", {
        x1: pad.left,
        y1: gy,
        x2: pad.left + plotW,
        y2: gy,
        stroke: "var(--chart-grid)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: pad.left - 8,
          y: gy + 4,
          "text-anchor": "end",
          fill: "var(--muted)",
          "font-size": 11,
        },
        fmtAxisTick(yVal)
      )
    );

    const gx = pad.left + frac * plotW;
    const xVal = minX + frac * (maxX - minX);
    svg.appendChild(
      svgEl("line", {
        x1: gx,
        y1: pad.top,
        x2: gx,
        y2: pad.top + plotH,
        stroke: "var(--chart-grid)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: gx,
          y: pad.top + plotH + 18,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": 11,
        },
        xVal.toFixed(xVal >= 100 ? 0 : 1)
      )
    );
  }

  // Axes
  svg.appendChild(
    svgEl("line", {
      x1: pad.left,
      y1: pad.top,
      x2: pad.left,
      y2: pad.top + plotH,
      stroke: "var(--chart-axis)",
      "stroke-width": 1.2,
    })
  );
  svg.appendChild(
    svgEl("line", {
      x1: pad.left,
      y1: pad.top + plotH,
      x2: pad.left + plotW,
      y2: pad.top + plotH,
      stroke: "var(--chart-axis)",
      "stroke-width": 1.2,
    })
  );

  // Axis Labels
  svg.appendChild(
    svgEl(
      "text",
      {
        x: pad.left + plotW / 2,
        y: H - 8,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-size": 12,
        "font-weight": 600,
      },
      paretoXMode === "wasm"
        ? "WASM Artifact Size (KiB, lower is better)"
        : "Peak VmHWM (MiB, lower is better)"
    )
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: 16,
        y: pad.top + plotH / 2,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-size": 12,
        "font-weight": 600,
        transform: `rotate(-90 16 ${pad.top + plotH / 2})`,
      },
      "Src MP/s (higher is better)"
    )
  );

  // Pareto envelope polyline
  const frontier = computeParetoFrontier(points);
  const frontierIds = new Set(frontier.map((p) => `${p.trial.run_id}\0${p.trial.trial_id}`));
  if (frontier.length >= 2) {
    const polyPts = frontier.map((p) => `${scaleX(p.x).toFixed(1)},${scaleY(p.y).toFixed(1)}`).join(" ");
    svg.appendChild(
      svgEl("polyline", {
        points: polyPts,
        fill: "none",
        stroke: "var(--accent)",
        "stroke-width": 2,
        "stroke-dasharray": "5 4",
      })
    );
  }

  // Points
  for (const pt of points) {
    const tr = pt.trial;
    const cx = scaleX(pt.x);
    const cy = scaleY(pt.y);
    const tierInfo = UNSAFE_TIER_META[tr.unsafe_tier] || { colorVar: "var(--accent)" };
    const isFrontier = frontierIds.has(`${tr.run_id}\0${tr.trial_id}`);

    const circle = svgEl("circle", {
      cx: cx.toFixed(1),
      cy: cy.toFixed(1),
      r: isFrontier ? 6.5 : 4.8,
      fill: tierInfo.colorVar,
      "fill-opacity": tr.valid_for_ranking ? "0.88" : "0.4",
      stroke: isFrontier ? "var(--fg)" : "var(--card)",
      "stroke-width": isFrontier ? 1.8 : 1.1,
      style: "cursor:pointer;",
    });

    const showTip = (evt) => {
      tooltip.replaceChildren(
        el("div", { className: "chart-tooltip-title", text: `${tr.binary_id} · ${tr.input_id}` }),
        el("div", {
          className: "chart-tooltip-line",
          text: `Src MP/s: ${fmtNum(pt.y, 2)} | Median: ${fmtMsFromNs(tr.timing?.median_ns)} ms`,
        }),
        el("div", {
          className: "chart-tooltip-line",
          text: `${paretoXMode === "wasm" ? "WASM KiB" : "Peak VmHWM"}: ${fmtNum(pt.x, 2)} ${paretoXMode === "wasm" ? "KiB" : "MiB"}`,
        }),
        el("div", {
          className: "chart-tooltip-line",
          text: `Policy: ${tr.unsafe_tier} | Ranked: ${tr.valid_for_ranking ? "yes" : "no"}`,
        })
      );
      tooltip.hidden = false;
      const rect = frame.getBoundingClientRect();
      const relX = evt.clientX - rect.left;
      const relY = evt.clientY - rect.top;
      const left = Math.min(Math.max(8, relX + 12), Math.max(8, rect.width - 270));
      const top = Math.max(8, relY - 68);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    };

    circle.addEventListener("mouseenter", showTip);
    circle.addEventListener("mousemove", showTip);
    circle.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });
    circle.addEventListener("click", () => {
      window.location.hash = trialHref(tr.trial_id, tr.run_id);
    });
    svg.appendChild(circle);
  }

  frame.appendChild(svg);
  hostContainer.replaceChildren(frame);
}

function makeSelectField(labelText, value, options, onChange) {
  const select = el(
    "select",
    { onchange: (e) => onChange(e.target.value) },
    el("option", { value: "", text: "All" }),
    options.map((opt) => {
      const val = typeof opt === "object" ? opt.value : String(opt);
      const txt = typeof opt === "object" ? opt.label : String(opt);
      return el("option", { value: val, text: txt, selected: String(value) === val });
    })
  );
  return el("div", { className: "filter-field" }, el("label", { text: labelText }), select);
}

function renderCutView(payload, route, root) {
  let filters = readCutFiltersFromQuery(route.query);
  const facets = payload.facets || {};

  const summaryHost = el("div", { className: "kpi-grid" });
  const paretoHeading = el("h2", {
    id: "pareto-heading",
    className: "section-title",
    text: "Pareto Frontier (Throughput vs Memory)",
  });
  const paretoHost = el("div");
  const tableHost = el("div", { className: "table-wrap" });

  function sortRows(rows) {
    const dirMul = filters.dir === "asc" ? 1 : -1;
    const key = filters.sort;
    return [...rows].sort((a, b) => {
      let va;
      let vb;
      if (key === "median_ns") {
        va = num(a.timing?.median_ns, 0);
        vb = num(b.timing?.median_ns, 0);
      } else if (key === "src_mp_s") {
        va = num(a.throughput?.src_mp_s, 0);
        vb = num(b.throughput?.src_mp_s, 0);
      } else if (key === "vm_hwm") {
        va = num(a.memory?.vm_hwm_bytes, 0);
        vb = num(b.memory?.vm_hwm_bytes, 0);
      } else if (key === "binary") {
        return String(a.binary_id).localeCompare(String(b.binary_id)) * dirMul;
      } else if (key === "input") {
        return String(a.input_id).localeCompare(String(b.input_id)) * dirMul;
      } else {
        va = num(a.throughput?.src_mp_s, 0);
        vb = num(b.throughput?.src_mp_s, 0);
      }
      return (va - vb) * dirMul;
    });
  }

  function updateCutResults() {
    setHashQuietly(buildCutHash(filters));
    const filtered = filterCutTrials(payload.trials, filters);
    const sorted = sortRows(filtered);

    // Compute dynamic stratum summary
    const mpsVals = filtered
      .map((t) => t.throughput?.src_mp_s)
      .filter((v) => v != null && Number.isFinite(Number(v)))
      .map(Number);
    const harm = harmonicMean(mpsVals);
    const geo = geomean(mpsVals);
    const vmVals = filtered
      .map((t) => t.memory?.vm_hwm_bytes)
      .filter((v) => v != null && Number.isFinite(Number(v)))
      .map((v) => Number(v) / (1024 * 1024));
    const avgVm = vmVals.length ? vmVals.reduce((a, b) => a + b, 0) / vmVals.length : null;
    const readAmpVals = filtered
      .map((t) => t.transport?.read_amplification)
      .filter((x) => x !== null && x !== undefined && Number.isFinite(Number(x)))
      .map(Number);
    const avgAmp = readAmpVals.length
      ? readAmpVals.reduce((a, b) => a + b, 0) / readAmpVals.length
      : null;
    const fidPass = filtered.filter((t) => t.fidelity?.passed).length;

    summaryHost.replaceChildren(
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Cut Trials" }),
        el("div", { className: "kpi-value", text: fmtInt(filtered.length) }),
        el("div", { className: "kpi-sub", text: `${filtered.filter((t) => t.valid_for_ranking).length} valid for ranking` })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Geomean Src MP/s" }),
        el("div", { className: "kpi-value", text: geo !== null ? fmtNum(geo, 2) : "N/A" }),
        el("div", { className: "kpi-sub", text: "Active cut geomean" })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Harmonic Src MP/s" }),
        el("div", { className: "kpi-value", text: harm !== null ? fmtNum(harm, 2) : "N/A" }),
        el("div", { className: "kpi-sub", text: "Throughput harmonic mean" })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Avg Peak VmHWM" }),
        el("div", { className: "kpi-value", text: avgVm !== null ? `${fmtNum(avgVm, 2)} MiB` : "N/A" }),
        el("div", { className: "kpi-sub", text: `Avg Read Amp: ${avgAmp !== null ? `${fmtNum(avgAmp, 2)}x` : "N/A"}` })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Fidelity Pass" }),
        el("div", { className: "kpi-value", text: `${fidPass} / ${filtered.length}` }),
        el("div", { className: "kpi-sub", text: "Oracle checks" })
      )
    );

    paretoHeading.textContent =
      filters.paretoX === "wasm"
        ? "Pareto Frontier (Throughput vs WASM Brotli)"
        : "Pareto Frontier (Throughput vs Memory)";
    renderParetoSvg(payload, filtered, filters.paretoX, paretoHost);

    // CI95 whisker scale across visible rows
    const maxCiHigh = Math.max(1, ...sorted.map((t) => num(t.timing?.ci95_high_ns, num(t.timing?.median_ns, 0))));

    const sortHdr = (label, key, isNum = false) => {
      const arrow = filters.sort === key ? (filters.dir === "asc" ? " ▲" : " ▼") : "";
      return el("th", {
        className: isNum ? "num sortable" : "sortable",
        text: `${label}${arrow}`,
        onclick: () => {
          if (filters.sort === key) {
            filters.dir = filters.dir === "asc" ? "desc" : "asc";
          } else {
            filters.sort = key;
            filters.dir = isNum && key !== "median_ns" ? "desc" : "asc";
          }
          updateCutResults();
        },
      });
    };

    const bodyRows = sorted.map((tr) => {
      const medNs = num(tr.timing?.median_ns, 0);
      const ciLow = num(tr.timing?.ci95_low_ns, medNs);
      const ciHigh = num(tr.timing?.ci95_high_ns, medNs);
      const leftPct = Math.min(100, Math.max(0, (ciLow / maxCiHigh) * 100));
      const rightPct = Math.min(100, Math.max(leftPct, (ciHigh / maxCiHigh) * 100));
      const medPct = Math.min(100, Math.max(0, (medNs / maxCiHigh) * 100));

      const ciCell = el(
        "div",
        { className: "ci-cell" },
        el("span", { className: "mono", text: `${fmtMsFromNs(medNs)} ms` }),
        el(
          "span",
          { className: "subtle mono", style: "font-size:0.74rem", text: `[${fmtMsFromNs(ciLow, 2)}–${fmtMsFromNs(ciHigh, 2)}]` }
        ),
        el(
          "div",
          { className: "ci-bar-track", title: `CI95: ${fmtMsFromNs(ciLow)}..${fmtMsFromNs(ciHigh)} ms` },
          el("div", {
            className: "ci-bar-range",
            style: `left:${leftPct.toFixed(1)}%;width:${Math.max(2, rightPct - leftPct).toFixed(1)}%;`,
          }),
          el("div", {
            className: "ci-bar-med",
            style: `left:${medPct.toFixed(1)}%;`,
          })
        )
      );

      return el(
        "tr",
        null,
        el("td", { text: tr.tier }),
        el("td", { text: tr.comparison_mode }),
        el("td", null, el("a", { href: libraryHref(tr.library_name), text: tr.binary_id })),
        el("td", null, makeUnsafeBadge(tr.unsafe_tier)),
        el("td", { text: tr.format_family }),
        el("td", { text: tr.size_class }),
        el("td", { className: "mono", text: tr.input_id }),
        el("td", { className: "num" }, ciCell),
        el("td", { className: "num mono", text: fmtNum(tr.throughput?.src_mp_s, 2) }),
        el("td", { className: "num mono", text: fmtMiB(tr.memory?.vm_hwm_bytes) }),
        el(
          "td",
          null,
          makePill(tr.fidelity?.passed ? "PASS" : "FAIL", tr.fidelity?.passed ? "pass" : "fail")
        ),
        el("td", null, el("a", { href: trialHref(tr.trial_id, tr.run_id), className: "btn btn-ghost", text: "Inspect" }))
      );
    });

    tableHost.replaceChildren(
      el(
        "table",
        null,
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            el("th", { text: "Tier" }),
            el("th", { text: "Mode" }),
            sortHdr("Binary", "binary", false),
            el("th", { text: "Unsafe Policy" }),
            el("th", { text: "Format" }),
            el("th", { text: "Size" }),
            sortHdr("Input", "input", false),
            sortHdr("Median ± CI95", "median_ns", true),
            sortHdr("Src MP/s", "src_mp_s", true),
            sortHdr("VmHWM (MiB)", "vm_hwm", true),
            el("th", { text: "Fidelity" }),
            el("th", { text: "Detail" })
          )
        ),
        el(
          "tbody",
          null,
          bodyRows.length
            ? bodyRows
            : el(
                "tr",
                null,
                el("td", { colSpan: "12", className: "empty-state", text: "No trials match the selected filters." })
              )
        )
      )
    );
  }

  // Filter Panel Controls
  const searchInput = el("input", {
    type: "search",
    placeholder: "Filter input, binary, trial…",
    value: filters.q,
    oninput: (e) => {
      filters.q = e.target.value;
      updateCutResults();
    },
  });

  const filterPanel = el(
    "section",
    { className: "panel", "aria-label": "Stratum filters" },
    el(
      "div",
      { className: "filter-grid" },
      makeSelectField("Tier", filters.tier, facets.tiers || [], (v) => {
        filters.tier = v;
        updateCutResults();
      }),
      makeSelectField("Comparison Mode", filters.mode, facets.comparison_modes || [], (v) => {
        filters.mode = v;
        updateCutResults();
      }),
      makeSelectField("Host", filters.host, facets.hosts || [], (v) => {
        filters.host = v;
        updateCutResults();
      }),
      makeSelectField("Library", filters.library, facets.libraries || [], (v) => {
        filters.library = v;
        updateCutResults();
      }),
      makeSelectField("Unsafe Policy", filters.unsafe, facets.unsafe_policies || [], (v) => {
        filters.unsafe = v;
        updateCutResults();
      }),
      makeSelectField("Fairness", filters.fairness, facets.fairness_modes || [], (v) => {
        filters.fairness = v;
        updateCutResults();
      }),
      makeSelectField("Format", filters.format, facets.formats || [], (v) => {
        filters.format = v;
        updateCutResults();
      }),
      makeSelectField("Size Class", filters.size, facets.size_classes || [], (v) => {
        filters.size = v;
        updateCutResults();
      }),
      makeSelectField("Transport", filters.transport, facets.transports || [], (v) => {
        filters.transport = v;
        updateCutResults();
      }),
      makeSelectField("Threads", filters.threads, facets.threads || [], (v) => {
        filters.threads = v;
        updateCutResults();
      }),
      el("div", { className: "filter-field" }, el("label", { text: "Search" }), searchInput)
    ),
    el(
      "div",
      { className: "filter-actions" },
      el(
        "label",
        { className: "checkbox-label" },
        el("input", {
          type: "checkbox",
          checked: filters.adv,
          onchange: (e) => {
            filters.adv = e.target.checked;
            updateCutResults();
          },
        }),
        el("span", { text: "Include adversarial bomb trials" })
      ),
      el(
        "div",
        { className: "header-controls" },
        el("button", {
          type: "button",
          className: "btn btn-ghost",
          text: "Reset Filters",
          onclick: () => {
            window.location.hash = "#/cut";
          },
        })
      )
    )
  );

  // Pareto Chart Panel
  const pxSelect = el(
    "select",
    {
      onchange: (e) => {
        filters.paretoX = e.target.value;
        updateCutResults();
      },
    },
    el("option", { value: "memory", text: "X: Peak VmHWM (MiB)", selected: filters.paretoX !== "wasm" }),
    el("option", { value: "wasm", text: "X: WASM Brotli (KiB)", selected: filters.paretoX === "wasm" })
  );

  const legend = el(
    "div",
    { className: "legend-row" },
    Object.keys(UNSAFE_TIER_META).map((k) => makeUnsafeBadge(k)),
    el("span", { className: "legend-item muted", text: "Dashed line = Pareto envelope · Click point for trial detail" })
  );

  const chartPanel = el(
    "section",
    { className: "panel chart-panel", "aria-labelledby": "pareto-heading" },
    el(
      "div",
      { className: "chart-toolbar" },
      paretoHeading,
      el("div", { className: "header-controls" }, legend, pxSelect)
    ),
    paretoHost
  );

  root.replaceChildren(
    el(
      "div",
      { className: "page-title-row" },
      el("h1", { className: "page-title", text: "By-Cut Stratum Explorer" }),
      el("span", { className: "muted", text: "Shareable cut state encoded in URL hash" })
    ),
    filterPanel,
    summaryHost,
    chartPanel,
    el("section", { "aria-label": "Filtered leaderboard" }, tableHost)
  );

  updateCutResults();
}

// ---------------------------------------------------------------------------
// Pairwise Comparison View (#/compare)
// ---------------------------------------------------------------------------

function canonicalOpKey(op) {
  if (!op) return "";
  if (typeof op === "string") return op;
  return JSON.stringify({
    kind: op.kind || "",
    nodes: op.nodes || [],
    edges: op.edges || [],
    compiled_kernel: op.compiled_kernel || null,
  });
}

function pickDefaultPair(payload) {
  const bins = payload.binaries.map((b) => b.binary_id);
  if (bins.length < 2) return [bins[0] || "", bins[0] || ""];
  if (bins.includes("image-rs-0.25") && bins.includes("libimg-bench-ref")) {
    return ["image-rs-0.25", "libimg-bench-ref"];
  }
  return [bins[0], bins[1]];
}

function renderDivergingCompareSvg(pairs, hostContainer) {
  const frame = el("div", { className: "svg-frame" });
  const tooltip = el("div", { className: "chart-tooltip", hidden: true });
  frame.appendChild(tooltip);

  if (pairs.length === 0) {
    frame.appendChild(
      el("div", {
        className: "empty-state",
        text: "No shared (host, tier, comparison_mode, input, transport, threads) trials found between Baseline (A) and Candidate (B).",
      })
    );
    hostContainer.replaceChildren(frame);
    return;
  }

  const rowH = 26;
  const pad = { top: 24, right: 32, bottom: 38, left: 210 };
  const W = 880;
  const H = Math.max(170, pad.top + pad.bottom + pairs.length * rowH);
  const plotW = W - pad.left - pad.right;

  const maxAbsLog2 = Math.max(1, ...pairs.map((p) => Math.abs(p.log2Speedup)));
  const zeroX = pad.left + plotW / 2;
  const scaleDelta = (log2Val) => (log2Val / maxAbsLog2) * (plotW / 2);

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "svg-chart",
    role: "img",
    "aria-label": "Pairwise log2 speedup chart",
  });

  // Grid & Zero line
  const gridVals = [-maxAbsLog2, -maxAbsLog2 / 2, 0, maxAbsLog2 / 2, maxAbsLog2];
  for (const gv of gridVals) {
    const gx = zeroX + scaleDelta(gv);
    svg.appendChild(
      svgEl("line", {
        x1: gx.toFixed(1),
        y1: pad.top,
        x2: gx.toFixed(1),
        y2: H - pad.bottom,
        stroke: gv === 0 ? "var(--chart-axis)" : "var(--chart-grid)",
        "stroke-width": gv === 0 ? 1.5 : 1,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: gx.toFixed(1),
          y: H - 18,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": 11,
        },
        `${gv >= 0 ? "+" : ""}${gv.toFixed(2)}`
      )
    );
  }

  svg.appendChild(
    svgEl(
      "text",
      {
        x: zeroX,
        y: H - 4,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-size": 11,
        "font-weight": 600,
      },
      "log2(Speedup B / A) — Left: B slower | Right: B faster"
    )
  );

  pairs.forEach((p, idx) => {
    const cy = pad.top + idx * rowH + rowH / 2;
    const dx = scaleDelta(p.log2Speedup);
    const barX = dx >= 0 ? zeroX : zeroX + dx;
    const barW = Math.max(2, Math.abs(dx));
    const fill = p.speedup >= 1.02 ? "var(--pass)" : p.speedup <= 1 / 1.02 ? "var(--fail)" : "var(--muted)";
    const labelText = p.input_id.length > 26 ? `${p.input_id.slice(0, 25)}…` : p.input_id;

    svg.appendChild(
      svgEl(
        "text",
        {
          x: pad.left - 10,
          y: cy + 4,
          "text-anchor": "end",
          fill: "var(--fg)",
          "font-size": 11,
        },
        labelText
      )
    );

    const rectEl = svgEl("rect", {
      x: barX.toFixed(1),
      y: (cy - 8).toFixed(1),
      width: barW.toFixed(1),
      height: 16,
      rx: 3,
      fill,
      "fill-opacity": "0.85",
      style: "cursor:pointer;",
    });

    const showTip = (evt) => {
      tooltip.replaceChildren(
        el("div", { className: "chart-tooltip-title", text: `${p.input_id} (${p.format_family} ${p.size_class})` }),
        el("div", {
          className: "chart-tooltip-line",
          text: `Speedup B/A: ${fmtNum(p.speedup, 2)}x (${p.log2Speedup >= 0 ? "+" : ""}${fmtNum(p.log2Speedup, 2)} log2)`,
        }),
        el("div", {
          className: "chart-tooltip-line",
          text: `A: ${fmtMsFromNs(p.a.timing.median_ns)} ms | B: ${fmtMsFromNs(p.b.timing.median_ns)} ms`,
        }),
        el("div", {
          className: "chart-tooltip-line",
          text: `Memory Δ (B - A): ${p.memDeltaMiB >= 0 ? "+" : ""}${fmtNum(p.memDeltaMiB, 2)} MiB`,
        })
      );
      tooltip.hidden = false;
      const box = frame.getBoundingClientRect();
      const left = Math.min(Math.max(8, evt.clientX - box.left + 12), Math.max(8, box.width - 270));
      const top = Math.max(8, evt.clientY - box.top - 64);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    };

    rectEl.addEventListener("mouseenter", showTip);
    rectEl.addEventListener("mousemove", showTip);
    rectEl.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });
    rectEl.addEventListener("click", () => {
      window.location.hash = trialHref(p.b.trial_id, p.b.run_id);
    });
    svg.appendChild(rectEl);
  });

  frame.appendChild(svg);
  hostContainer.replaceChildren(frame);
}

function renderCompareView(payload, route, root) {
  const [defA, defB] = pickDefaultPair(payload);
  const cmp = {
    a: route.query.get("a") || defA,
    b: route.query.get("b") || defB,
    host: route.query.get("host") || "",
    tier: route.query.get("tier") || "",
    mode: route.query.get("mode") || "",
    format: route.query.get("format") || "",
    adv: route.query.get("adv") === "1",
    sort: route.query.get("sort") || "speedup",
    dir: route.query.get("dir") === "asc" ? "asc" : "desc",
  };

  const binaryIds = payload.binaries.map((b) => b.binary_id);
  const facets = payload.facets || {};
  const summaryHost = el("div", { className: "kpi-grid" });
  const chartHost = el("div");
  const tableHost = el("div", { className: "table-wrap" });

  function syncHash() {
    const p = new URLSearchParams();
    if (cmp.a) p.set("a", cmp.a);
    if (cmp.b) p.set("b", cmp.b);
    if (cmp.host) p.set("host", cmp.host);
    if (cmp.tier) p.set("tier", cmp.tier);
    if (cmp.mode) p.set("mode", cmp.mode);
    if (cmp.format) p.set("format", cmp.format);
    if (cmp.adv) p.set("adv", "1");
    if (cmp.sort !== "speedup") p.set("sort", cmp.sort);
    if (cmp.dir !== "desc") p.set("dir", cmp.dir);
    setHashQuietly(`#/compare?${p.toString()}`);
  }

  function updateComparison() {
    syncHash();
    const mapA = new Map();
    const mapB = new Map();

    for (const tr of payload.trials) {
      if (!cmp.adv && tr.corpus_slice === "adversarial") continue;
      if (cmp.host && tr.machine_id !== cmp.host) continue;
      if (cmp.tier && tr.tier !== cmp.tier) continue;
      if (cmp.mode && tr.comparison_mode !== cmp.mode) continue;
      if (cmp.format && tr.format_family !== cmp.format) continue;

      const opKey = canonicalOpKey(payload.testsBySha.get(tr.test_spec_sha256)?.operation);
      const key = `${tr.machine_id}|${tr.tier}|${tr.comparison_mode}|${opKey}|${tr.input_id}|${tr.transport_profile}|${tr.threads}`;
      if (tr.binary_id === cmp.a && !mapA.has(key)) {
        mapA.set(key, tr);
      }
      if (tr.binary_id === cmp.b && !mapB.has(key)) {
        mapB.set(key, tr);
      }
    }

    const pairs = [];
    for (const [key, ta] of mapA.entries()) {
      const tb = mapB.get(key);
      if (!tb) continue;
      const medA = num(ta.timing?.median_ns, 0);
      const medB = num(tb.timing?.median_ns, 0);
      const speedup = medA > 0 && medB > 0 ? medA / medB : 1.0;
      const log2Speedup = speedup > 0 ? Math.log2(speedup) : 0;
      const memA = num(ta.memory?.vm_hwm_bytes, 0) / (1024 * 1024);
      const memB = num(tb.memory?.vm_hwm_bytes, 0) / (1024 * 1024);
      pairs.push({
        key,
        input_id: ta.input_id,
        format_family: ta.format_family,
        size_class: ta.size_class,
        tier: ta.tier,
        comparison_mode: ta.comparison_mode,
        a: ta,
        b: tb,
        speedup,
        log2Speedup,
        memDeltaMiB: memB - memA,
      });
    }

    const geoSpeedup = geomean(pairs.map((p) => p.speedup));
    const medMemDelta = medianOf(pairs.map((p) => p.memDeltaMiB));
    const wins = pairs.filter((p) => p.speedup >= 1.02).length;
    const regs = pairs.filter((p) => p.speedup <= 1 / 1.02).length;
    const ties = pairs.length - wins - regs;
    const parityOk = pairs.filter((p) => Boolean(p.a.fidelity?.passed) === Boolean(p.b.fidelity?.passed)).length;

    summaryHost.replaceChildren(
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Paired Inputs" }),
        el("div", { className: "kpi-value", text: fmtInt(pairs.length) }),
        el("div", { className: "kpi-sub", text: `${cmp.a} vs ${cmp.b}` })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Geomean Speedup (B/A)" }),
        el("div", { className: "kpi-value", text: geoSpeedup !== null ? `${fmtNum(geoSpeedup, 2)}x` : "N/A" }),
        el("div", { className: "kpi-sub", text: "> 1.00x means Candidate B is faster" })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Median Memory Δ (B - A)" }),
        el("div", {
          className: "kpi-value",
          text: medMemDelta !== null ? `${medMemDelta >= 0 ? "+" : ""}${fmtNum(medMemDelta, 2)} MiB` : "N/A",
        }),
        el("div", { className: "kpi-sub", text: "Negative = B uses less VmHWM" })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Wins / Ties / Regressions" }),
        el("div", { className: "kpi-value", text: `${wins} / ${ties} / ${regs}` }),
        el("div", { className: "kpi-sub", text: "±2% noise band" })
      ),
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: "Fidelity Parity" }),
        el("div", { className: "kpi-value", text: `${parityOk} / ${pairs.length}` }),
        el("div", { className: "kpi-sub", text: "Matched oracle pass/fail" })
      )
    );

    const dirMul = cmp.dir === "asc" ? 1 : -1;
    const sorted = [...pairs].sort((x, y) => {
      if (cmp.sort === "mem") return (x.memDeltaMiB - y.memDeltaMiB) * dirMul;
      if (cmp.sort === "input") return x.input_id.localeCompare(y.input_id) * dirMul;
      return (x.speedup - y.speedup) * dirMul;
    });

    renderDivergingCompareSvg(sorted, chartHost);

    const sortTh = (label, key, isNum = false) => {
      const arrow = cmp.sort === key ? (cmp.dir === "asc" ? " ▲" : " ▼") : "";
      return el("th", {
        className: isNum ? "num sortable" : "sortable",
        text: `${label}${arrow}`,
        onclick: () => {
          if (cmp.sort === key) cmp.dir = cmp.dir === "asc" ? "desc" : "asc";
          else {
            cmp.sort = key;
            cmp.dir = key === "input" ? "asc" : "desc";
          }
          updateComparison();
        },
      });
    };

    const rows = sorted.map((p) => {
      const spVariant = p.speedup >= 1.02 ? "pass" : p.speedup <= 1 / 1.02 ? "fail" : "";
      const fA = p.a.fidelity?.passed ? "PASS" : "FAIL";
      const fB = p.b.fidelity?.passed ? "PASS" : "FAIL";
      return el(
        "tr",
        null,
        el("td", { className: "mono", text: p.input_id }),
        el("td", { text: `${p.format_family} · ${p.size_class}` }),
        el("td", { text: `${p.tier} / ${p.comparison_mode}` }),
        el("td", { className: "num mono", text: `${fmtMsFromNs(p.a.timing?.median_ns)} ms` }),
        el("td", { className: "num mono", text: `${fmtMsFromNs(p.b.timing?.median_ns)} ms` }),
        el("td", { className: "num" }, makePill(`${fmtNum(p.speedup, 2)}x`, spVariant)),
        el("td", {
          className: "num mono",
          text: `${p.memDeltaMiB >= 0 ? "+" : ""}${fmtNum(p.memDeltaMiB, 2)} MiB`,
        }),
        el("td", { className: "mono", text: `${fA} / ${fB}` }),
        el(
          "td",
          null,
          el(
            "div",
            { className: "pill-list" },
            el("a", { href: trialHref(p.a.trial_id, p.a.run_id), className: "btn btn-ghost", text: "A" }),
            el("a", { href: trialHref(p.b.trial_id, p.b.run_id), className: "btn btn-ghost", text: "B" })
          )
        )
      );
    });

    tableHost.replaceChildren(
      el(
        "table",
        null,
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            sortTh("Input", "input", false),
            el("th", { text: "Format / Size" }),
            el("th", { text: "Stratum" }),
            el("th", { className: "num", text: `A (${cmp.a})` }),
            el("th", { className: "num", text: `B (${cmp.b})` }),
            sortTh("Speedup (B/A)", "speedup", true),
            sortTh("Memory Δ", "mem", true),
            el("th", { text: "Fidelity A/B" }),
            el("th", { text: "Trials" })
          )
        ),
        el(
          "tbody",
          null,
          rows.length
            ? rows
            : el(
                "tr",
                null,
                el("td", { colSpan: "9", className: "empty-state", text: "No paired trials available for this selection." })
              )
        )
      )
    );
  }

  const selA = el(
    "select",
    {
      onchange: (e) => {
        cmp.a = e.target.value;
        updateComparison();
      },
    },
    binaryIds.map((id) => el("option", { value: id, text: id, selected: cmp.a === id }))
  );
  const selB = el(
    "select",
    {
      onchange: (e) => {
        cmp.b = e.target.value;
        updateComparison();
      },
    },
    binaryIds.map((id) => el("option", { value: id, text: id, selected: cmp.b === id }))
  );

  const controlsPanel = el(
    "section",
    { className: "panel", "aria-label": "Pairwise comparison controls" },
    el(
      "div",
      { className: "filter-grid" },
      el("div", { className: "filter-field" }, el("label", { text: "Baseline (A)" }), selA),
      el("div", { className: "filter-field" }, el("label", { text: "Candidate (B)" }), selB),
      makeSelectField("Host", cmp.host, facets.hosts || [], (v) => {
        cmp.host = v;
        updateComparison();
      }),
      makeSelectField("Tier", cmp.tier, facets.tiers || [], (v) => {
        cmp.tier = v;
        updateComparison();
      }),
      makeSelectField("Mode", cmp.mode, facets.comparison_modes || [], (v) => {
        cmp.mode = v;
        updateComparison();
      }),
      makeSelectField("Format", cmp.format, facets.formats || [], (v) => {
        cmp.format = v;
        updateComparison();
      })
    ),
    el(
      "div",
      { className: "filter-actions" },
      el(
        "label",
        { className: "checkbox-label" },
        el("input", {
          type: "checkbox",
          checked: cmp.adv,
          onchange: (e) => {
            cmp.adv = e.target.checked;
            updateComparison();
          },
        }),
        el("span", { text: "Include adversarial trials in pairing" })
      ),
      el("button", {
        type: "button",
        className: "btn btn-ghost",
        text: "Swap A ↔ B",
        onclick: () => {
          const prevA = cmp.a;
          cmp.a = cmp.b;
          cmp.b = prevA;
          selA.value = cmp.a;
          selB.value = cmp.b;
          updateComparison();
        },
      })
    )
  );

  root.replaceChildren(
    el(
      "div",
      { className: "page-title-row" },
      el("h1", { className: "page-title", text: "Pairwise Baseline vs Candidate Comparison" }),
      el("span", { className: "muted", text: "Paired on (host, tier, mode, operation, input, transport, threads)" })
    ),
    controlsPanel,
    summaryHost,
    el(
      "section",
      { className: "panel chart-panel", "aria-labelledby": "compare-chart-heading" },
      el("div", { className: "section-header" }, el("h2", { id: "compare-chart-heading", text: "Per-Input Speedup Delta" })),
      chartHost
    ),
    el("section", { "aria-label": "Paired diff table" }, tableHost)
  );

  updateComparison();
}

// ---------------------------------------------------------------------------
// Adversarial & Safety Scorecard (#/safety)
// ---------------------------------------------------------------------------

function safetyOutcome(row) {
  const isAdv = isAdversarialRow(row);
  if (row.crash_or_ub) return { label: "CRASH / UB", variant: "fail" };
  if (num(row.leaked_bytes, 0) > 0) return { label: "MEM LEAK", variant: "fail" };
  if (!row.budget_honored) return { label: "BUDGET FAIL", variant: "fail" };
  if (isAdv && !row.fidelity_passed) return { label: "ACCEPTED BOMB", variant: "fail" };
  return { label: isAdv ? "SAFE REJECT" : "PASS", variant: "pass" };
}

function renderSafetyView(payload, root) {
  const rows = payload.safetyRows;
  const passCount = rows.filter(isSafetyPass).length;
  const bombAccepts = rows.filter((r) => isAdversarialRow(r) && !r.fidelity_passed).length;
  const budgetFails = rows.filter((r) => !r.budget_honored).length;
  const crashes = rows.filter((r) => r.crash_or_ub).length;
  const totalLeaks = rows.reduce((acc, r) => acc + num(r.leaked_bytes, 0), 0);

  const kpis = el(
    "div",
    { className: "kpi-grid" },
    [
      { label: "Safety Rows", value: fmtInt(rows.length), sub: "Adversarial matrix runs" },
      { label: "Safe Rejects (H11)", value: `${passCount} / ${rows.length}`, sub: "Early bounded rejection" },
      { label: "Accepted Bombs", value: fmtInt(bombAccepts), sub: "Fidelity gate failures" },
      { label: "Budget Failures", value: fmtInt(budgetFails), sub: "Wall or memory budget exceeded" },
      { label: "Crashes / UB", value: fmtInt(crashes), sub: `Total leaked: ${fmtBytes(totalLeaks)}` },
    ].map((k) =>
      el(
        "div",
        { className: "kpi-card" },
        el("div", { className: "kpi-label", text: k.label }),
        el("div", { className: "kpi-value", text: k.value }),
        el("div", { className: "kpi-sub", text: k.sub })
      )
    )
  );

  // Build Library x Bomb Class matrix
  const libs = [...new Set(rows.map((r) => r.library_name))].sort();
  const presentBombs = new Set(rows.map((r) => r.bomb_class).filter(Boolean));
  const activeBombs = BOMB_CLASS_META.filter((b) => presentBombs.has(b.key));
  for (const extra of [...presentBombs].sort()) {
    if (!activeBombs.some((b) => b.key === extra)) {
      activeBombs.push({ key: extra, short: extra.slice(0, 6), label: extra });
    }
  }

  const lookup = new Map();
  for (const r of rows) {
    const key = `${r.library_name}|${r.bomb_class || "unknown"}`;
    if (!lookup.has(key)) lookup.set(key, r);
  }

  const matrixBody = libs.map((lib) => {
    const cells = activeBombs.map((b) => {
      const r = lookup.get(`${lib}|${b.key}`);
      if (!r) {
        return el("td", { className: "muted", text: "—" });
      }
      const out = safetyOutcome(r);
      const latText = r.abort_latency_ns !== null && r.abort_latency_ns !== undefined ? `${fmtUsFromNs(r.abort_latency_ns)} µs` : "N/A";
      const peakText = r.abort_peak_bytes !== null && r.abort_peak_bytes !== undefined ? fmtBytes(r.abort_peak_bytes) : "N/A";
      return el(
        "td",
        null,
        el(
          "div",
          { className: "safety-matrix-cell" },
          el(
            "a",
            { href: trialHref(r.trial_id, r.run_id), className: "safety-matrix-link" },
            makePill(out.label, out.variant),
            el("span", { className: "mono muted", style: "font-size:0.75rem", text: `${latText} · ${peakText}` })
          )
        )
      );
    });
    return el("tr", null, el("td", null, el("a", { href: libraryHref(lib), text: lib })), cells);
  });

  const matrixSection = el(
    "section",
    { "aria-labelledby": "safety-matrix-heading" },
    el(
      "div",
      { className: "section-header" },
      el("h2", { id: "safety-matrix-heading", text: "Library × Bomb Class Matrix (B1–B10)" }),
      el("span", { className: "muted", text: "Click any cell to inspect abort trace & sanitizer telemetry" })
    ),
    el(
      "div",
      { className: "table-wrap" },
      el(
        "table",
        null,
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            el("th", { text: "Library" }),
            activeBombs.map((b) => el("th", { title: b.key, text: `${b.short} · ${b.label}` }))
          )
        ),
        el(
          "tbody",
          null,
          matrixBody.length
            ? matrixBody
            : el("tr", null, el("td", { colSpan: "2", className: "empty-state", text: "No safety matrix rows recorded." }))
        )
      )
    )
  );

  // Detailed table
  const detailRows = rows.map((r) => {
    const isAdv = isAdversarialRow(r);
    const out = safetyOutcome(r);
    const peakKiB =
      r.abort_peak_bytes !== null && r.abort_peak_bytes !== undefined
        ? fmtNum(num(r.abort_peak_bytes, 0) / 1024, 1)
        : "N/A";
    return el(
      "tr",
      null,
      el("td", null, el("a", { href: libraryHref(r.library_name), text: r.library_name })),
      el("td", { className: "mono", text: r.binary_id }),
      el("td", { className: "mono", text: r.bomb_class || r.corpus_slice }),
      el("td", null, makePill(out.label, out.variant)),
      el(
        "td",
        null,
        isAdv
          ? makePill(r.fidelity_passed ? "REJECTED" : "ACCEPTED", r.fidelity_passed ? "pass" : "fail")
          : el("span", { className: "muted", text: "N/A" })
      ),
      el("td", null, makePill(r.budget_honored ? "YES" : "NO", r.budget_honored ? "pass" : "fail")),
      el("td", null, makePill(r.crash_or_ub ? "YES" : "NO", r.crash_or_ub ? "fail" : "pass")),
      el("td", { className: "num mono", text: fmtInt(r.leaked_bytes) }),
      el("td", { className: "num mono", text: fmtUsFromNs(r.abort_latency_ns) }),
      el("td", { className: "num mono", text: peakKiB }),
      el("td", { className: "mono", text: r.sanitizer_mode }),
      el("td", { className: "muted", text: r.invalid_reason || "—" }),
      el("td", null, el("a", { href: trialHref(r.trial_id, r.run_id), className: "btn btn-ghost", text: "Inspect" }))
    );
  });

  const detailSection = el(
    "section",
    { "aria-labelledby": "safety-detail-heading" },
    el("div", { className: "section-header" }, el("h2", { id: "safety-detail-heading", text: "Adversarial Safety Rows" })),
    el(
      "div",
      { className: "table-wrap" },
      el(
        "table",
        null,
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            el("th", { text: "Library" }),
            el("th", { text: "Binary" }),
            el("th", { text: "Bomb Class" }),
            el("th", { text: "Verdict" }),
            el("th", { text: "Rejected?" }),
            el("th", { text: "Budget" }),
            el("th", { text: "Crash/UB" }),
            el("th", { className: "num", text: "Leaked B" }),
            el("th", { className: "num", text: "Abort (µs)" }),
            el("th", { className: "num", text: "Peak (KiB)" }),
            el("th", { text: "Sanitizer" }),
            el("th", { text: "Reason" }),
            el("th", { text: "Detail" })
          )
        ),
        el("tbody", null, detailRows)
      )
    )
  );

  root.replaceChildren(
    el(
      "div",
      { className: "page-title-row" },
      el("h1", { className: "page-title", text: "Adversarial & Security Scorecard (H11)" }),
      el("span", { className: "muted", text: "Bounded rejection, zero-crash, and leak telemetry across B1–B10" })
    ),
    kpis,
    matrixSection,
    detailSection
  );
}

// ---------------------------------------------------------------------------
// Detail Pages (#/trial/<id>, #/run/<id>, #/library/<name>)
// ---------------------------------------------------------------------------

function makeKvCard(title, rows) {
  return el(
    "section",
    { className: "panel" },
    el("div", { className: "section-header" }, el("h2", { text: title })),
    el(
      "table",
      { className: "kv-table" },
      el(
        "tbody",
        null,
        rows.map(([k, v]) =>
          el(
            "tr",
            null,
            el("th", { text: k }),
            el("td", null, v instanceof Node ? v : el("span", { text: String(v ?? "N/A") }))
          )
        )
      )
    )
  );
}

function renderSamplesHistogramSvg(timing) {
  const samples = Array.isArray(timing?.samples_ns)
    ? timing.samples_ns.map(Number).filter((x) => Number.isFinite(x))
    : [];
  if (samples.length === 0) {
    return el("div", { className: "empty-state", text: "No per-sample timing array recorded for this trial." });
  }

  const W = 880;
  const H = 220;
  const pad = { top: 24, right: 24, bottom: 44, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  let minV = Math.min(...samples);
  let maxV = Math.max(...samples);
  if (maxV <= minV) {
    const delta = Math.max(1, minV * 0.05);
    minV = Math.max(0, minV - delta);
    maxV = maxV + delta;
  } else {
    const span = maxV - minV;
    minV = Math.max(0, minV - span * 0.04);
    maxV = maxV + span * 0.04;
  }

  const binCount = samples.length <= 2 ? 1 : Math.min(16, Math.max(5, Math.ceil(Math.sqrt(samples.length) * 1.5)));
  const bins = new Array(binCount).fill(0);
  const binSpan = (maxV - minV) / binCount;
  for (const s of samples) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor((s - minV) / binSpan)));
    bins[idx] += 1;
  }
  const maxBin = Math.max(1, ...bins);

  const scaleX = (ns) => pad.left + ((ns - minV) / (maxV - minV)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "svg-chart",
    role: "img",
    "aria-label": "Sample timing distribution histogram",
  });

  // Histogram bars
  const barAreaH = plotH - 20;
  const barW = plotW / binCount;
  bins.forEach((count, i) => {
    const bh = (count / maxBin) * barAreaH;
    const bx = pad.left + i * barW;
    const by = pad.top + barAreaH - bh;
    svg.appendChild(
      svgEl("rect", {
        x: (bx + 1.5).toFixed(1),
        y: by.toFixed(1),
        width: Math.max(2, barW - 3).toFixed(1),
        height: bh.toFixed(1),
        rx: 2,
        fill: "var(--accent)",
        "fill-opacity": "0.35",
        stroke: "var(--accent)",
        "stroke-width": 1,
      })
    );
  });

  // Strip plot rug dots
  samples.forEach((s, i) => {
    const jitter = ((i % 3) - 1) * 3;
    svg.appendChild(
      svgEl("circle", {
        cx: scaleX(s).toFixed(1),
        cy: (pad.top + barAreaH + 10 + jitter).toFixed(1),
        r: 3.2,
        fill: "var(--fg)",
        "fill-opacity": "0.75",
      })
    );
  });

  // Vertical markers (ci95_low, median, ci95_high, p95)
  const markers = [
    { label: "CI95 Lo", val: timing.ci95_low_ns, color: "var(--tier-simd)", dash: "3 3" },
    { label: "Median", val: timing.median_ns, color: "var(--pass)", dash: null },
    { label: "CI95 Hi", val: timing.ci95_high_ns, color: "var(--tier-simd)", dash: "3 3" },
    { label: "P95", val: timing.p95_ns, color: "var(--warn)", dash: "5 2" },
  ];
  markers.forEach((m, idx) => {
    if (m.val === null || m.val === undefined || !Number.isFinite(Number(m.val))) return;
    const mx = Math.min(pad.left + plotW, Math.max(pad.left, scaleX(Number(m.val))));
    svg.appendChild(
      svgEl("line", {
        x1: mx.toFixed(1),
        y1: pad.top,
        x2: mx.toFixed(1),
        y2: pad.top + barAreaH,
        stroke: m.color,
        "stroke-width": 1.8,
        "stroke-dasharray": m.dash,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: mx.toFixed(1),
          y: 14 + (idx % 2) * 10,
          "text-anchor": "middle",
          fill: m.color,
          "font-size": 10,
          "font-weight": 700,
        },
        m.label
      )
    );
  });

  // Baseline axis + labels
  svg.appendChild(
    svgEl("line", {
      x1: pad.left,
      y1: pad.top + barAreaH,
      x2: pad.left + plotW,
      y2: pad.top + barAreaH,
      stroke: "var(--chart-axis)",
      "stroke-width": 1.2,
    })
  );
  for (let i = 0; i <= 4; i += 1) {
    const frac = i / 4;
    const gx = pad.left + frac * plotW;
    const ns = minV + frac * (maxV - minV);
    svg.appendChild(
      svgEl(
        "text",
        {
          x: gx.toFixed(1),
          y: H - 10,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": 11,
        },
        `${fmtMsFromNs(ns, 3)} ms`
      )
    );
  }

  return el("div", { className: "svg-frame" }, svg);
}

function renderTrialDetail(payload, trialId, query, root) {
  const matches = payload.trialsAllById.get(trialId) || [];
  const requestedRun = query.get("run");
  const tr =
    (requestedRun ? matches.find((m) => m.run_id === requestedRun) : null) ||
    matches[0] ||
    payload.trialsById.get(trialId);

  if (!tr) {
    root.replaceChildren(
      el(
        "div",
        { className: "panel" },
        el("h1", { className: "page-title", text: `Trial not found: ${trialId}` }),
        el("p", { className: "muted", text: "Check the trial ID or return to the By-Cut Stratum Explorer." }),
        el("a", { href: "#/cut", className: "btn btn-primary", text: "Back to By Cut" })
      )
    );
    return;
  }

  const run = payload.runsById.get(tr.run_id);
  const hostEnv = payload.hostsBySha.get(tr.host_env_sha256);
  const binary = payload.binariesBySha.get(tr.binary_spec_sha256);
  const input = payload.inputsBySha.get(tr.input_spec_sha256);
  const test = payload.testsBySha.get(tr.test_spec_sha256);
  const asset = input?.assets?.[0] || null;

  const breadcrumb = el(
    "div",
    { className: "breadcrumb" },
    el("a", { href: "#/overview", text: "Overview" }),
    el("span", { text: "/" }),
    el("a", { href: "#/cut", text: "By Cut" }),
    el("span", { text: "/" }),
    el("a", { href: runHref(tr.run_id), text: tr.run_id }),
    el("span", { text: "/" }),
    el("span", { className: "mono", text: tr.trial_id })
  );

  const guardsList = (tr.pitfall_guards_passed || []).map((g) => makePill(g, "pass"));
  const headerBar = el(
    "section",
    { className: "provenance-bar" },
    el("span", { className: "prov-item" }, el("span", { className: "prov-label", text: "Run:" }), el("a", { href: runHref(tr.run_id), className: "mono", text: tr.run_id })),
    el("span", { className: "prov-item" }, el("span", { className: "prov-label", text: "Git SHA:" }), el("code", { text: run?.git_sha || "N/A" })),
    el("span", { className: "prov-item" }, el("span", { className: "prov-label", text: "Suite:" }), el("code", { text: run?.suite_id || "N/A" })),
    el("span", { className: "prov-item" }, el("span", { className: "prov-label", text: "Ranked:" }), makePill(tr.valid_for_ranking ? "VALID" : "INVALID", tr.valid_for_ranking ? "pass" : "fail")),
    tr.invalid_reason
      ? el("span", { className: "prov-item" }, el("span", { className: "prov-label", text: "Reason:" }), el("span", { className: "muted", text: tr.invalid_reason }))
      : null,
    guardsList.length ? el("div", { className: "pill-list" }, guardsList) : null
  );

  const histSection = el(
    "section",
    { className: "panel", "aria-labelledby": "samples-heading" },
    el(
      "div",
      { className: "section-header" },
      el("h2", { id: "samples-heading", text: "Timing Distribution (samples_ns)" }),
      el("span", {
        className: "muted mono",
        text: `${tr.timing?.runs ?? 0} samples · ${tr.timing?.iters_per_run ?? 0} iters/run · Median ${fmtMsFromNs(tr.timing?.median_ns)} ms`,
      })
    ),
    renderSamplesHistogramSvg(tr.timing)
  );

  const raplValue = tr.energy
    ? `${fmtInt(tr.energy.total_energy_uj)} µJ (EDP ${fmtNum(tr.energy.edp_j_s, 4)} J·s)`
    : "N/A — rootless";

  const cards = el(
    "div",
    { className: "detail-grid" },
    makeKvCard("Timing & Throughput", [
      ["Median / Min", `${fmtMsFromNs(tr.timing?.median_ns)} ms / ${fmtMsFromNs(tr.timing?.min_ns)} ms`],
      ["MAD / IQR", `${fmtMsFromNs(tr.timing?.mad_ns)} ms / ${fmtMsFromNs(tr.timing?.iqr_ns)} ms`],
      ["CI95 Range", `${fmtMsFromNs(tr.timing?.ci95_low_ns)} .. ${fmtMsFromNs(tr.timing?.ci95_high_ns)} ms`],
      ["P95 / P99", `${fmtMsFromNs(tr.timing?.p95_ns)} ms / ${fmtMsFromNs(tr.timing?.p99_ns)} ms`],
      ["CPU Time / Ratio", `${fmtMsFromNs(tr.timing?.cpu_time_ns)} ms (${fmtNum(tr.timing?.cpu_over_wall, 3)}x wall)`],
      ["Src / Dst MP/s", `${fmtNum(tr.throughput?.src_mp_s, 2)} / ${fmtNum(tr.throughput?.dst_mp_s, 2)} MP/s`],
      ["Src / Dst MB/s", `${fmtNum(tr.throughput?.src_mb_s, 2)} / ${fmtNum(tr.throughput?.dst_mb_s, 2)} MB/s`],
      ["Logical GB/s", `${fmtNum(tr.logical_gb_s, 4)} GB/s`],
    ]),
    makeKvCard("Host Environment", [
      ["Machine ID", tr.machine_id],
      ["OS / Arch", `${tr.os} / ${tr.arch}`],
      ["Kernel", hostEnv?.os_kernel || "N/A"],
      ["CPU Model", hostEnv?.cpu_model || "N/A"],
      ["Cores (Phys/Log)", hostEnv ? `${hostEnv.physical_cores} / ${hostEnv.logical_cores}` : "N/A"],
      ["CPU Features", hostEnv?.cpu_features?.length ? `${hostEnv.cpu_features.length} flags (${hostEnv.cpu_features.slice(0, 8).join(", ")}${hostEnv.cpu_features.length > 8 ? "…" : ""})` : "N/A"],
      ["RAM", hostEnv ? fmtBytes(hostEnv.ram_bytes) : "N/A"],
      ["STREAM Triad", hostEnv?.stream_triad_gb_s !== null && hostEnv?.stream_triad_gb_s !== undefined ? `${fmtNum(hostEnv.stream_triad_gb_s, 2)} GB/s` : "N/A"],
      ["Governor / Allocator", hostEnv ? `${hostEnv.governor} / ${hostEnv.allocator}` : "N/A"],
      ["RAPL Available", hostEnv?.rapl_available === true ? "Yes" : hostEnv?.rapl_available === false ? "No (rootless)" : "N/A"],
      ["HostEnv SHA-256", el("code", { text: shortSha(tr.host_env_sha256, 16) })],
    ]),
    makeKvCard("Binary & Build Provenance", [
      ["Binary ID", tr.binary_id],
      ["Library", el("a", { href: libraryHref(tr.library_name), text: `${tr.library_name} (${tr.version_or_commit})` })],
      ["Unsafe Policy", makeUnsafeBadge(tr.unsafe_tier)],
      ["Fairness Tier", tr.fairness_tier],
      ["License", binary?.license || "N/A"],
      ["Compiler / Opt", binary?.build ? `${binary.build.compiler} (-O${binary.build.opt_level}, LTO: ${binary.build.lto})` : "N/A"],
      ["Target CPU / Alloc", binary?.build ? `${binary.build.target_cpu} / ${binary.build.allocator}` : "N/A"],
      ["Flags", binary?.build?.rustflags || binary?.build?.cflags || JSON.stringify(binary?.runtime_tuning || {})],
      ["Binary SHA-256", el("code", { text: shortSha(tr.binary_spec_sha256, 16) })],
    ]),
    makeKvCard("Input Asset", [
      ["Input ID", el("span", { className: "mono", text: tr.input_id })],
      ["Slice / Size Class", `${tr.corpus_slice} / ${tr.size_class}`],
      ["Bomb Class", tr.bomb_class || "None (clean corpus)"],
      ["Format", `${tr.format_family} (${tr.format_variant})`],
      ["Dimensions", `${tr.width} × ${tr.height} × ${tr.frames}f × ${tr.channels}ch (${tr.sample_type})`],
      ["Byte Length", fmtBytes(tr.byte_len)],
      ["Asset SHA-256", el("code", { text: shortSha(asset?.sha256, 16) })],
      ["Input SHA-256", el("code", { text: shortSha(tr.input_spec_sha256, 16) })],
    ]),
    makeKvCard("Memory & Energy", [
      ["Peak VmHWM", `${fmtMiB(tr.memory?.vm_hwm_bytes)} MiB (${fmtInt(tr.memory?.vm_hwm_bytes)} B)`],
      ["RSS Baseline", `${fmtMiB(tr.memory?.rss_baseline_bytes)} MiB`],
      ["Peak Live / Total Alloc", `${fmtBytes(tr.memory?.peak_live_bytes)} / ${fmtBytes(tr.memory?.total_alloc_bytes)}`],
      ["Working Set Amp (WSA)", fmtNum(tr.memory?.wsa, 2)],
      ["Page Faults (Maj / Min)", `${fmtInt(tr.memory?.major_page_faults)} / ${fmtInt(tr.memory?.minor_page_faults)}`],
      ["RAPL Energy", raplValue],
      ["Pre / Post Freq (MHz)", `${fmtNum(tr.pre_freq_mhz, 0)} / ${fmtNum(tr.post_freq_mhz, 0)}`],
      ["Temp Drift OK", tr.temp_drift_ok ? "Yes" : "No"],
    ]),
    makeKvCard("Fidelity & Oracle", [
      ["Oracle Passed", makePill(tr.fidelity?.passed ? "PASS" : "FAIL", tr.fidelity?.passed ? "pass" : "fail")],
      ["Oracle Class", tr.fidelity?.oracle_class || tr.oracle_class],
      ["Exact Bit Mismatches", fmtInt(tr.fidelity?.exact_bit_mismatches)],
      ["Max Abs Err / RMSE", `${fmtNum(tr.fidelity?.max_abs_err, 4)} / ${fmtNum(tr.fidelity?.rmse, 4)}`],
      ["ΔE00 (P95 / Max)", `${fmtNum(tr.fidelity?.de00_p95, 3)} / ${fmtNum(tr.fidelity?.de00_max, 3)}`],
      ["SSIMULACRA2 / Butteraugli", `${fmtNum(tr.fidelity?.ssimulacra2, 2)} / ${fmtNum(tr.fidelity?.butteraugli, 4)}`],
      ["Encoded BPP", fmtNum(tr.fidelity?.bpp, 3)],
    ]),
    makeKvCard("Transport & I/O", [
      ["Transport Profile", tr.transport?.profile || tr.transport_profile],
      ["File Size / Bytes Read", `${fmtBytes(tr.transport?.file_size_bytes)} / ${fmtBytes(tr.transport?.bytes_read)}`],
      ["Theoretical Min Bytes", fmtBytes(tr.transport?.theoretical_min_bytes)],
      ["Read Amplification", tr.transport?.read_amplification !== null && tr.transport?.read_amplification !== undefined ? `${fmtNum(tr.transport.read_amplification, 3)}x` : "N/A"],
      ["Range Reqs / Coalesced", `${fmtInt(tr.transport?.range_requests)} / ${fmtInt(tr.transport?.coalesced_ranges)}`],
      ["Header Ingest Bytes", fmtBytes(tr.transport?.header_ingest_bytes)],
      ["Seeks (Total / Back)", `${fmtInt(tr.transport?.seek_count)} / ${fmtInt(tr.transport?.backward_seeks)}`],
      ["File Open / IO (ms)", `${fmtMsFromNs(tr.transport?.fileopen_ns)} / ${fmtMsFromNs(tr.transport?.fileio_ns)}`],
    ]),
    makeKvCard("Safety & Test Contract", [
      ["Test ID", el("span", { className: "mono", text: `${tr.test_id} (${tr.tier}, ${tr.comparison_mode})` })],
      ["Math Contract", test?.math_contract ? `${test.math_contract.working_precision} / ${test.math_contract.transfer_space} / alpha=${test.math_contract.alpha_mode}` : "N/A"],
      ["Budget Honored", makePill(tr.safety?.budget_honored ? "YES" : "NO", tr.safety?.budget_honored ? "pass" : "fail")],
      ["Crash / UB", makePill(tr.safety?.crash_or_ub ? "YES" : "NO", tr.safety?.crash_or_ub ? "fail" : "pass")],
      ["Leaked Bytes", fmtInt(tr.safety?.leaked_bytes)],
      ["Abort Latency / Peak", `${fmtUsFromNs(tr.safety?.abort_latency_ns)} µs / ${fmtBytes(tr.safety?.abort_peak_bytes)}`],
      ["Sanitizer Mode", tr.safety?.sanitizer_mode || "none"],
      ["Threads (Total / Pool / Inner)", `${tr.threads} (M=${tr.worker_pool_m}, N=${tr.inner_threads_n})`],
      ["Test Budget", test?.budget ? `${fmtBytes(test.budget.max_live_bytes)} live / ${test.budget.max_wall_ms} ms` : "N/A"],
    ])
  );

  root.replaceChildren(
    breadcrumb,
    el(
      "div",
      { className: "page-title-row" },
      el("h1", { className: "page-title mono", text: tr.trial_id }),
      el("span", { className: "muted mono", text: `Trial SHA ${shortSha(tr.trial_spec_sha256, 16)}` })
    ),
    headerBar,
    histSection,
    cards
  );
}

function renderRunDetail(payload, runId, root) {
  const run = payload.runsById.get(runId);
  const runTrials = payload.trialsByRunId.get(runId) || [];

  if (!run) {
    root.replaceChildren(
      el(
        "div",
        { className: "panel" },
        el("h1", { className: "page-title", text: `Run not found: ${runId}` }),
        el("a", { href: "#/overview", className: "btn btn-primary", text: "Back to Overview" })
      )
    );
    return;
  }

  const rankedCount = runTrials.filter((t) => t.valid_for_ranking).length;
  const passFidelity = runTrials.filter((t) => t.fidelity?.passed).length;

  const metaCard = makeKvCard("Run Metadata", [
    ["Run ID", el("code", { text: run.run_id })],
    ["Suite ID", run.suite_id],
    ["Corpus Slice", makePill(run.corpus_slice, run.corpus_slice === "adversarial" ? "warn" : "accent")],
    ["Git SHA", el("code", { text: run.git_sha })],
    ["Started (UTC)", run.started_at_utc],
    ["Finished (UTC)", run.finished_at_utc || "In progress / N/A"],
    ["Trials / Ranked / Fidelity Pass", `${runTrials.length} / ${rankedCount} / ${passFidelity}`],
    ["Notes", run.notes || "None"],
  ]);

  const rows = runTrials.map((tr) =>
    el(
      "tr",
      null,
      el("td", null, el("a", { href: trialHref(tr.trial_id, tr.run_id), className: "mono", text: tr.trial_id })),
      el("td", null, el("a", { href: libraryHref(tr.library_name), text: tr.binary_id })),
      el("td", { className: "mono", text: tr.input_id }),
      el("td", { className: "num mono", text: `${fmtMsFromNs(tr.timing?.median_ns)} ms` }),
      el("td", { className: "num mono", text: fmtNum(tr.throughput?.src_mp_s, 2) }),
      el("td", { className: "num mono", text: fmtMiB(tr.memory?.vm_hwm_bytes) }),
      el("td", null, makePill(tr.fidelity?.passed ? "PASS" : "FAIL", tr.fidelity?.passed ? "pass" : "fail"))
    )
  );

  root.replaceChildren(
    el(
      "div",
      { className: "breadcrumb" },
      el("a", { href: "#/overview", text: "Overview" }),
      el("span", { text: "/" }),
      el("span", { className: "mono", text: run.run_id })
    ),
    el("h1", { className: "page-title mono", text: run.run_id }),
    metaCard,
    el(
      "section",
      null,
      el("div", { className: "section-header" }, el("h2", { text: `Trials in Run (${runTrials.length})` })),
      el(
        "div",
        { className: "table-wrap" },
        el(
          "table",
          null,
          el(
            "thead",
            null,
            el(
              "tr",
              null,
              el("th", { text: "Trial ID" }),
              el("th", { text: "Binary" }),
              el("th", { text: "Input" }),
              el("th", { className: "num", text: "Median" }),
              el("th", { className: "num", text: "Src MP/s" }),
              el("th", { className: "num", text: "VmHWM (MiB)" }),
              el("th", { text: "Fidelity" })
            )
          ),
          el("tbody", null, rows)
        )
      )
    )
  );
}

function renderLibraryDetail(payload, libName, root) {
  const libTrials = payload.trialsByLibrary.get(libName) || [];
  const libBins = payload.binaries.filter((b) => b.library_name === libName);
  const libSafety = payload.safetyRows.filter((s) => s.library_name === libName);
  const libStrata = payload.corpusRates.filter((c) => c.library_name === libName);

  if (libTrials.length === 0 && libBins.length === 0) {
    root.replaceChildren(
      el(
        "div",
        { className: "panel" },
        el("h1", { className: "page-title", text: `Library not found: ${libName}` }),
        el("a", { href: "#/overview", className: "btn btn-primary", text: "Back to Overview" })
      )
    );
    return;
  }

  const binRows = libBins.map((b) =>
    el(
      "tr",
      null,
      el("td", { className: "mono", text: b.binary_id }),
      el("td", { className: "mono", text: b.version_or_commit }),
      el("td", null, makeUnsafeBadge(b.unsafe_tier)),
      el("td", { text: b.fairness_tier }),
      el("td", { text: b.license }),
      el("td", { className: "mono", text: `${b.build?.compiler || "N/A"} (-O${b.build?.opt_level || "?"})` })
    )
  );

  const stratumRows = libStrata.map((s) =>
    el(
      "tr",
      null,
      el("td", { text: s.tier }),
      el("td", { text: s.format_family }),
      el("td", { text: s.size_class }),
      el("td", { text: s.transport_profile }),
      el("td", { className: "num", text: fmtInt(s.n_trials) }),
      el("td", { className: "num mono", text: fmtNum(s.geomean_src_mp_s, 2) }),
      el("td", { className: "num mono", text: fmtMiB(s.avg_vm_hwm_bytes) })
    )
  );

  const trialRows = libTrials.map((tr) =>
    el(
      "tr",
      null,
      el("td", null, el("a", { href: trialHref(tr.trial_id, tr.run_id), className: "mono", text: tr.trial_id })),
      el("td", { text: tr.corpus_slice }),
      el("td", { text: `${tr.format_family} · ${tr.size_class}` }),
      el("td", { className: "mono", text: tr.input_id }),
      el("td", { className: "num mono", text: `${fmtMsFromNs(tr.timing?.median_ns)} ms` }),
      el("td", { className: "num mono", text: fmtNum(tr.throughput?.src_mp_s, 2) }),
      el("td", { className: "num mono", text: fmtMiB(tr.memory?.vm_hwm_bytes) }),
      el("td", null, makePill(tr.fidelity?.passed ? "PASS" : "FAIL", tr.fidelity?.passed ? "pass" : "fail"))
    )
  );

  const firstBin = libBins[0]?.binary_id || "";
  const safetyPass = libSafety.filter(isSafetyPass).length;

  root.replaceChildren(
    el(
      "div",
      { className: "breadcrumb" },
      el("a", { href: "#/overview", text: "Overview" }),
      el("span", { text: "/" }),
      el("span", { text: `Library: ${libName}` })
    ),
    el(
      "div",
      { className: "page-title-row" },
      el("h1", { className: "page-title", text: libName }),
      el(
        "div",
        { className: "pill-list" },
        el("a", { href: `#/cut?library=${encodeURIComponent(libName)}`, className: "btn btn-ghost", text: "Filter in By Cut" }),
        firstBin ? el("a", { href: `#/compare?b=${encodeURIComponent(firstBin)}`, className: "btn btn-primary", text: "Compare in A vs B" }) : null
      )
    ),
    el(
      "div",
      { className: "kpi-grid" },
      [
        { label: "Binaries", value: fmtInt(libBins.length), sub: "Pinned build specs" },
        { label: "Total Trials", value: fmtInt(libTrials.length), sub: "Across all runs" },
        { label: "Safety Pass", value: `${safetyPass} / ${libSafety.length}`, sub: "Adversarial checks" },
      ].map((k) =>
        el(
          "div",
          { className: "kpi-card" },
          el("div", { className: "kpi-label", text: k.label }),
          el("div", { className: "kpi-value", text: k.value }),
          el("div", { className: "kpi-sub", text: k.sub })
        )
      )
    ),
    el(
      "section",
      null,
      el("div", { className: "section-header" }, el("h2", { text: "Registered Binaries" })),
      el(
        "div",
        { className: "table-wrap" },
        el(
          "table",
          null,
          el(
            "thead",
            null,
            el(
              "tr",
              null,
              el("th", { text: "Binary ID" }),
              el("th", { text: "Version" }),
              el("th", { text: "Unsafe Policy" }),
              el("th", { text: "Fairness" }),
              el("th", { text: "License" }),
              el("th", { text: "Compiler" })
            )
          ),
          el("tbody", null, binRows)
        )
      )
    ),
    el(
      "section",
      null,
      el("div", { className: "section-header" }, el("h2", { text: "Corpus & Stratum Rates" })),
      el(
        "div",
        { className: "table-wrap" },
        el(
          "table",
          null,
          el(
            "thead",
            null,
            el(
              "tr",
              null,
              el("th", { text: "Tier" }),
              el("th", { text: "Format" }),
              el("th", { text: "Size" }),
              el("th", { text: "Transport" }),
              el("th", { className: "num", text: "Trials" }),
              el("th", { className: "num", text: "Geomean MP/s" }),
              el("th", { className: "num", text: "Avg VmHWM (MiB)" })
            )
          ),
          el(
            "tbody",
            null,
            stratumRows.length
              ? stratumRows
              : el("tr", null, el("td", { colSpan: "7", className: "empty-state", text: "No non-adversarial stratum rates." }))
          )
        )
      )
    ),
    el(
      "section",
      null,
      el("div", { className: "section-header" }, el("h2", { text: `All Trials (${libTrials.length})` })),
      el(
        "div",
        { className: "table-wrap" },
        el(
          "table",
          null,
          el(
            "thead",
            null,
            el(
              "tr",
              null,
              el("th", { text: "Trial ID" }),
              el("th", { text: "Slice" }),
              el("th", { text: "Format / Size" }),
              el("th", { text: "Input" }),
              el("th", { className: "num", text: "Median" }),
              el("th", { className: "num", text: "Src MP/s" }),
              el("th", { className: "num", text: "VmHWM (MiB)" }),
              el("th", { text: "Fidelity" })
            )
          ),
          el("tbody", null, trialRows)
        )
      )
    )
  );
}

// ---------------------------------------------------------------------------
// Application Bootstrap & Route Dispatch
// ---------------------------------------------------------------------------

function renderCurrentRoute() {
  const payload = state.payload;
  const root = document.getElementById("view-root");
  if (!payload || !root) return;

  const route = parseRoute(window.location.hash);
  updateActiveNav(route.name);

  if (route.name === "overview") {
    const notice = route.unknown
      ? `Unknown route "#${route.param}" — showing Overview.`
      : null;
    renderOverview(payload, root, notice);
  } else if (route.name === "cut") {
    renderCutView(payload, route, root);
  } else if (route.name === "compare") {
    renderCompareView(payload, route, root);
  } else if (route.name === "safety") {
    renderSafetyView(payload, root);
  } else if (route.name === "trial") {
    renderTrialDetail(payload, route.param, route.query, root);
  } else if (route.name === "run") {
    renderRunDetail(payload, route.param, root);
  } else if (route.name === "library") {
    renderLibraryDetail(payload, route.param, root);
  }
}

async function loadDashboard() {
  initTheme();
  const toggleBtn = document.getElementById("theme-toggle");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });
  }

  const statusPill = document.getElementById("status-pill");
  const metaLine = document.getElementById("meta-line");
  const footerProv = document.getElementById("footer-provenance");
  const errorBanner = document.getElementById("error-banner");

  try {
    const resp = await fetch("./data.json", { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading data.json`);
    }
    const raw = await resp.json();
    state.payload = normalizePayload(raw);

    if (statusPill) {
      statusPill.textContent = "Ready";
      statusPill.className = "pill pill-pass";
    }
    if (metaLine) {
      metaLine.textContent = `Schema ${state.payload.schema_version} · DB: ${state.payload.db_path} · Generated: ${state.payload.generated_at_utc}`;
    }
    if (footerProv) {
      footerProv.textContent = `Schema ${state.payload.schema_version} · ${state.payload.trials.length} trials · Read-only SQLite export`;
    }

    if (!window.location.hash) {
      setHashQuietly("#/overview");
    }
    window.addEventListener("hashchange", renderCurrentRoute);
    renderCurrentRoute();
  } catch (err) {
    if (statusPill) {
      statusPill.textContent = "Error";
      statusPill.className = "pill pill-fail";
    }
    if (errorBanner) {
      errorBanner.hidden = false;
      errorBanner.textContent = `Failed to load benchmark telemetry: ${err.message}. Run via "libimg-bench dashboard --serve".`;
    }
  }
}

window.addEventListener("DOMContentLoaded", loadDashboard);
