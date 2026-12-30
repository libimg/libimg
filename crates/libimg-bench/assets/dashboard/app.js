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
  rawMeta: null,
  trialsLoaded: false,
  trialsPromise: null,
  sotaRunPromises: new Map(),
  theme: "light",
  themeExplicit: false,
  activeSotaRun: null,
  showAllRuns: false,
};

let nextFieldId = 1;
const TRIAL_ROUTES = new Set(["cut", "compare", "trial", "run", "library"]);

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
  if (abs === 0) return "0";
  if (abs >= 1e6) {
    const m = v / 1e6;
    return `${Number.isInteger(m) || abs >= 1e7 ? m.toFixed(0) : m.toFixed(1)}M`;
  }
  if (abs >= 1e3) {
    const k = v / 1e3;
    return `${Number.isInteger(k) || abs >= 1e4 ? k.toFixed(0) : k.toFixed(1)}k`;
  }
  if (abs >= 10 || (abs >= 1 && Math.abs(v - Math.round(v)) < 1e-6)) return v.toFixed(0);
  if (abs >= 0.1) return v.toFixed(1);
  if (abs >= 0.01) return v.toFixed(2);
  return v.toExponential(0);
}

function buildLog10Ticks(lMin, lMax) {
  const span = lMax - lMin;
  const mults = span <= 1.2 ? [1, 2, 3, 5] : span <= 2.6 ? [1, 2, 5] : [1];
  const eStart = Math.floor(lMin) - 1;
  const eEnd = Math.ceil(lMax) + 1;
  const ticks = [];
  for (let e = eStart; e <= eEnd; e += 1) {
    const base = Math.pow(10, e);
    for (const m of mults) {
      const val = m * base;
      const lv = Math.log10(val);
      if (lv >= lMin - 1e-9 && lv <= lMax + 1e-9) {
        ticks.push(val);
      }
    }
  }
  if (ticks.length > 9) {
    const step = Math.ceil(ticks.length / 7);
    return ticks.filter((_, i) => i % step === 0);
  }
  if (ticks.length < 2) {
    return [Math.pow(10, lMin), Math.pow(10, (lMin + lMax) / 2), Math.pow(10, lMax)];
  }
  return ticks;
}

function isNonPixelProbeTestId(testId) {
  const lower = String(testId || "").toLowerCase();
  if (!lower) return false;
  if (lower.includes("range_coalesce")) return true;
  return lower.split(/[._-]/).some((tok) => tok === "probe" || tok === "headerprobe");
}

function isNonPixelProbeTrial(tr, payload = null) {
  if (!tr) return false;
  if (isNonPixelProbeTestId(tr.test_id)) return true;
  // Legacy pre-ablation libimg-bench-ref limbmask_v1 rows only scanned the
  // 15-30 KB sparse tile-tag table without evaluating pixels.
  if (
    tr.format_family === "mask" &&
    tr.binary_id === "libimg-bench-ref" &&
    tr.test_id === "t1.ci_fast_baseline_alpha_raw_masks"
  ) {
    return true;
  }
  const nodes = payload?.testsBySha?.get(tr.test_spec_sha256)?.operation?.nodes;
  if (Array.isArray(nodes)) {
    return nodes.some((n) => {
      const op = String(n?.op || "").toLowerCase();
      return op === "range_coalesce" || op === "probe" || op === "header_probe";
    });
  }
  return false;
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
  let saved = null;
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "dark" || raw === "light") {
      saved = raw;
    }
  } catch (_err) {
    saved = null;
  }
  const mq =
    typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-color-scheme: dark)")
      : null;
  if (saved) {
    state.themeExplicit = true;
    applyTheme(saved, false);
  } else {
    state.themeExplicit = false;
    applyTheme(mq && mq.matches ? "dark" : "light", false);
  }
  if (mq && typeof mq.addEventListener === "function") {
    mq.addEventListener("change", (ev) => {
      if (!state.themeExplicit) {
        applyTheme(ev.matches ? "dark" : "light", false);
      }
    });
  }
}

function applyTheme(theme, persist = true) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  const btn = document.getElementById("theme-toggle");
  if (btn) {
    btn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    btn.setAttribute("aria-pressed", state.theme === "dark" ? "true" : "false");
  }
  if (persist) {
    state.themeExplicit = true;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, state.theme);
    } catch (_err) {
      // Ignore restricted storage contexts.
    }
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
  const sotaResults = Array.isArray(raw.sota_results) ? raw.sota_results : [];
  const sotaFacets = raw.sota_facets && typeof raw.sota_facets === "object" ? raw.sota_facets : {};
  const runTrialCounts = new Map();
  if (raw.run_trial_counts && typeof raw.run_trial_counts === "object") {
    for (const [rid, cnt] of Object.entries(raw.run_trial_counts)) {
      runTrialCounts.set(rid, num(cnt, 0));
    }
  }
  const topPerformers = raw.top_performers && typeof raw.top_performers === "object" ? raw.top_performers : null;
  const trendSeries = Array.isArray(raw.trend_series) ? raw.trend_series : null;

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

  const sotaByRunId = new Map();
  const sotaByCategory = new Map();
  for (const sr of sotaResults) {
    const rList = sotaByRunId.get(sr.run_id) || [];
    rList.push(sr);
    sotaByRunId.set(sr.run_id, rList);
    const cList = sotaByCategory.get(sr.category) || [];
    cList.push(sr);
    sotaByCategory.set(sr.category, cList);
  }
  const sotaRunIndex = [];
  const sotaRunIndexById = new Map();
  const sotaRunOrder = [];
  if (Array.isArray(raw.sota_run_index) && raw.sota_run_index.length > 0) {
    for (const entry of raw.sota_run_index) {
      if (!entry || typeof entry.run_id !== "string" || sotaRunIndexById.has(entry.run_id)) continue;
      const norm = {
        run_id: entry.run_id,
        git_sha: typeof entry.git_sha === "string" ? entry.git_sha : "",
        row_count: Number.isFinite(Number(entry.row_count)) ? Number(entry.row_count) : 0,
        inline: Boolean(entry.inline),
        url: isSafeSotaRunUrl(entry.url) ? entry.url : null,
        categories: entry.categories && typeof entry.categories === "object" ? entry.categories : {},
        has_raw: Boolean(entry.has_raw),
        has_wgpu_vram_cap: Boolean(entry.has_wgpu_vram_cap),
      };
      sotaRunIndex.push(norm);
      sotaRunIndexById.set(norm.run_id, norm);
      sotaRunOrder.push(norm.run_id);
    }
  } else {
    for (const [rid, rList] of sotaByRunId.entries()) {
      const cats = {};
      for (const sr of rList) cats[sr.category] = (cats[sr.category] || 0) + 1;
      const norm = {
        run_id: rid,
        git_sha: String(rList[0]?.git_sha || ""),
        row_count: rList.length,
        inline: true,
        url: null,
        categories: cats,
        has_raw: Boolean(cats.raw),
        has_wgpu_vram_cap: rList.some((sr) => sr.category === "wgpu_tiled" && sr.vram_cap_bytes),
      };
      sotaRunIndex.push(norm);
      sotaRunIndexById.set(rid, norm);
      sotaRunOrder.push(rid);
    }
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
    sotaResults,
    sotaFacets,
    sotaByRunId,
    sotaByCategory,
    sotaRunIndex,
    sotaRunIndexById,
    sotaRunOrder,
    bundleKind: raw.bundle_kind || "full",
    trialsUrl: typeof raw.trials_url === "string" ? raw.trials_url : "./trials.json",
    runTrialCounts,
    topPerformers,
    trendSeries,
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

  if (
    segs.length === 1 &&
    (head === "overview" ||
      head === "leaderboard" ||
      head === "color" ||
      head === "wasm" ||
      head === "cut" ||
      head === "compare" ||
      head === "safety")
  ) {
    return { name: head, param: null, query, unknown: false };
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
  let bestJpeg = null;
  let bestAlpha = null;
  let bestRange = null;
  if (payload.leaderboard.length > 0) {
    const nonAdv = payload.leaderboard.filter(
      (r) => r.corpus_slice !== "adversarial" && !isNonPixelProbeTrial(r, payload)
    );

    const jpegRows = nonAdv
      .filter((r) => r.format_family === "jpeg")
      .sort((a, b) => num(b.src_mp_s) - num(a.src_mp_s));
    bestJpeg = jpegRows.find((r) => r.size_class === "S2") || jpegRows[0] || null;

    const alphaRows = nonAdv
      .filter((r) => String(r.input_id || "").includes("uialpha") || r.format_family === "png")
      .sort((a, b) => num(b.src_mp_s) - num(a.src_mp_s));
    bestAlpha =
      alphaRows.find((r) => String(r.input_id || "").includes("uialpha")) || alphaRows[0] || null;

    const rangeRows = nonAdv
      .filter((r) => r.transport_profile === "T_range_http")
      .sort((a, b) => num(b.src_mp_s) - num(a.src_mp_s));
    bestRange = rangeRows[0] || null;
  } else if (payload.topPerformers) {
    bestJpeg = payload.topPerformers.best_jpeg || null;
    bestAlpha = payload.topPerformers.best_alpha || null;
    bestRange = payload.topPerformers.best_range || null;
  }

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

  // Flagship M20 Executive Scoreboard, Win/Loss Matrix & Inline SVG Charts
  if (payload.sotaResults.length > 0) {
    blocks.push(...buildSotaExecutiveBlocks(payload, renderCurrentRoute));
  } else if (payload.regressionSeries.length > 0 || (payload.trendSeries && payload.trendSeries.length > 0)) {
    blocks.push(buildLongitudinalTrendCard(payload));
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
    {
      label: "SOTA Rows",
      value: fmtInt(ov.sota_row_count ?? payload.sotaResults.length),
      sub: `${fmtInt(ov.sota_category_count ?? payload.sotaByCategory.size)} unified categories`,
    },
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

  // Recent runs & Adapter quick links (cap at 15 latest by default with expand toggle)
  const allRunsDesc = [...payload.runs].reverse();
  const visibleRuns = state.showAllRuns ? allRunsDesc : allRunsDesc.slice(0, 15);
  const runRows = visibleRuns.map((r) => {
    const rTrials = payload.trialsByRunId.get(r.run_id);
    const rTrialCount = rTrials ? rTrials.length : (payload.runTrialCounts.get(r.run_id) ?? 0);
    const rSotaCount = payload.sotaByRunId.get(r.run_id)?.length
      ?? payload.sotaRunIndexById.get(r.run_id)?.row_count
      ?? 0;
    return el(
      "tr",
      null,
      el("td", null, el("a", { href: runHref(r.run_id), className: "mono", text: r.run_id })),
      el("td", { text: r.suite_id }),
      el("td", null, makePill(r.corpus_slice, r.corpus_slice === "adversarial" ? "warn" : "accent")),
      el("td", { className: "mono", text: r.git_sha }),
      el("td", { className: "num", text: fmtInt(rTrialCount) }),
      el("td", { className: "num", text: fmtInt(rSotaCount) }),
      el("td", { className: "muted mono", text: r.started_at_utc })
    );
  });

  const adapterLinks = (payload.facets.libraries || [...payload.trialsByLibrary.keys()]).map((lib) =>
    el("a", { href: libraryHref(lib), className: "pill pill-accent", text: lib })
  );
  const toggleRunsBtn =
    allRunsDesc.length > 15
      ? el("button", {
          type: "button",
          className: "btn btn-ghost",
          id: "toggle-all-runs",
          text: state.showAllRuns
            ? `Show latest 15 of ${allRunsDesc.length}`
            : `Show all ${allRunsDesc.length} runs`,
          onClick: () => {
            state.showAllRuns = !state.showAllRuns;
            renderOverview(payload, root, notice);
          },
        })
      : null;

  blocks.push(
    el(
      "section",
      { "aria-labelledby": "runs-heading" },
      el(
        "div",
        { className: "section-header" },
        el("h2", { id: "runs-heading", text: `Runs & Adapters (${allRunsDesc.length} total)` }),
        el("div", { className: "pill-list" }, adapterLinks, toggleRunsBtn)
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
              el("th", { className: "num", text: "SOTA" }),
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
  let excludedProbes = 0;
  for (const tr of filteredTrials) {
    if (isNonPixelProbeTrial(tr, payload)) {
      excludedProbes += 1;
      continue;
    }
    const rawMps = tr.throughput?.src_mp_s;
    const y = rawMps !== null && rawMps !== undefined ? num(rawMps, NaN) : NaN;
    if (!Number.isFinite(y) || y <= 0) continue;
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
    if (Number.isFinite(x) && x > 0) {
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
            : excludedProbes > 0
              ? `Only non-pixel header/range-probe trials (${excludedProbes}) match the active filters; excluded from pixel-throughput Pareto.`
              : "No trials with positive memory/throughput data match the active filters.",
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

  let lxMin = Math.min(...points.map((p) => Math.log10(p.x)));
  let lxMax = Math.max(...points.map((p) => Math.log10(p.x)));
  let lyMin = Math.min(...points.map((p) => Math.log10(p.y)));
  let lyMax = Math.max(...points.map((p) => Math.log10(p.y)));

  if (lxMax - lxMin < 0.25) {
    lxMin -= 0.2;
    lxMax += 0.2;
  } else {
    const span = lxMax - lxMin;
    lxMin -= span * 0.06;
    lxMax += span * 0.06;
  }
  if (lyMax - lyMin < 0.25) {
    lyMin -= 0.2;
    lyMax += 0.2;
  } else {
    const span = lyMax - lyMin;
    lyMin -= span * 0.06;
    lyMax += span * 0.08;
  }

  const scaleX = (x) => pad.left + ((Math.log10(x) - lxMin) / (lxMax - lxMin)) * plotW;
  const scaleY = (y) => pad.top + plotH - ((Math.log10(y) - lyMin) / (lyMax - lyMin)) * plotH;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    class: "svg-chart",
    role: "img",
    "aria-label": "Pareto frontier scatter plot (log10 axes)",
  });

  // Log10 gridlines & ticks
  for (const yVal of buildLog10Ticks(lyMin, lyMax)) {
    const gy = scaleY(yVal);
    svg.appendChild(
      svgEl("line", {
        x1: pad.left,
        y1: gy.toFixed(1),
        x2: pad.left + plotW,
        y2: gy.toFixed(1),
        stroke: "var(--chart-grid)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: pad.left - 8,
          y: (gy + 4).toFixed(1),
          "text-anchor": "end",
          fill: "var(--muted)",
          "font-size": 11,
        },
        fmtAxisTick(yVal)
      )
    );
  }
  for (const xVal of buildLog10Ticks(lxMin, lxMax)) {
    const gx = scaleX(xVal);
    svg.appendChild(
      svgEl("line", {
        x1: gx.toFixed(1),
        y1: pad.top,
        x2: gx.toFixed(1),
        y2: pad.top + plotH,
        stroke: "var(--chart-grid)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: gx.toFixed(1),
          y: pad.top + plotH + 18,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": 11,
        },
        fmtAxisTick(xVal)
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
        ? "WASM Artifact Size (KiB, log10 scale — lower is better)"
        : "Peak VmHWM (MiB, log10 scale — lower is better)"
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
      "Src MP/s (log10 — higher is better)"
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
      class: "svg-clickable",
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
  if (excludedProbes > 0) {
    hostContainer.replaceChildren(
      frame,
      el("p", {
        className: "svg-note",
        text: `Excludes ${fmtInt(excludedProbes)} non-pixel header/range-probe or tile-table-only trial${excludedProbes === 1 ? "" : "s"} (e.g. range_coalesce, legacy mask tag scans) from pixel-throughput Pareto and means.`,
      })
    );
  } else {
    hostContainer.replaceChildren(frame);
  }
}

function makeSelectField(labelText, value, options, onChange) {
  const id = `dash-field-${nextFieldId++}`;
  const select = el(
    "select",
    { id, onchange: (e) => onChange(e.target.value) },
    el("option", { value: "", text: "All" }),
    options.map((opt) => {
      const val = typeof opt === "object" ? opt.value : String(opt);
      const txt = typeof opt === "object" ? opt.label : String(opt);
      return el("option", { value: val, text: txt, selected: String(value) === val });
    })
  );
  return el("div", { className: "filter-field" }, el("label", { for: id, text: labelText }), select);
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
        const pa = isNonPixelProbeTrial(a, payload);
        const pb = isNonPixelProbeTrial(b, payload);
        if (pa !== pb) return pa ? 1 : -1;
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

    // Compute dynamic stratum summary (exclude non-pixel header/range-probe trials from MP/s means)
    const pixelTrials = filtered.filter((t) => !isNonPixelProbeTrial(t, payload));
    const excludedProbes = filtered.length - pixelTrials.length;
    const mpsVals = pixelTrials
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
        el("div", {
          className: "kpi-sub",
          text: excludedProbes > 0 ? `Excl. ${fmtInt(excludedProbes)} probe trial${excludedProbes === 1 ? "" : "s"}` : "Active cut geomean",
        })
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
      const active = filters.sort === key;
      const arrow = active ? (filters.dir === "asc" ? " ▲" : " ▼") : "";
      return el(
        "th",
        {
          className: isNum ? "num sortable" : "sortable",
          "aria-sort": active ? (filters.dir === "asc" ? "ascending" : "descending") : "none",
        },
        el("button", {
          type: "button",
          className: "th-sort-btn",
          dataset: { sort: key },
          text: `${label}${arrow}`,
          onclick: () => {
            if (filters.sort === key) {
              filters.dir = filters.dir === "asc" ? "desc" : "asc";
            } else {
              filters.sort = key;
              filters.dir = isNum && key !== "median_ns" ? "desc" : "asc";
            }
            updateCutResults();
            const btn = tableHost.querySelector(`button.th-sort-btn[data-sort="${key}"]`);
            if (btn) btn.focus();
          },
        })
      );
    };

    const bodyRows = sorted.map((tr) => {
      const medNs = num(tr.timing?.median_ns, 0);
      const ciLow = num(tr.timing?.ci95_low_ns, medNs);
      const ciHigh = num(tr.timing?.ci95_high_ns, medNs);
      const leftPct = Math.min(100, Math.max(0, (ciLow / maxCiHigh) * 100));
      const rightPct = Math.min(100, Math.max(leftPct, (ciHigh / maxCiHigh) * 100));
      const medPct = Math.min(100, Math.max(0, (medNs / maxCiHigh) * 100));

      const ciRange = el("div", { className: "ci-bar-range" });
      ciRange.style.left = `${leftPct.toFixed(1)}%`;
      ciRange.style.width = `${Math.max(2, rightPct - leftPct).toFixed(1)}%`;
      const ciMed = el("div", { className: "ci-bar-med" });
      ciMed.style.left = `${medPct.toFixed(1)}%`;

      const ciCell = el(
        "div",
        { className: "ci-cell" },
        el("span", { className: "mono", text: `${fmtMsFromNs(medNs)} ms` }),
        el(
          "span",
          { className: "subtle mono ci-range-text", text: `[${fmtMsFromNs(ciLow, 2)}–${fmtMsFromNs(ciHigh, 2)}]` }
        ),
        el(
          "div",
          { className: "ci-bar-track", title: `CI95: ${fmtMsFromNs(ciLow)}..${fmtMsFromNs(ciHigh)} ms` },
          ciRange,
          ciMed
        )
      );
      const isProbe = isNonPixelProbeTrial(tr, payload);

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
        isProbe
          ? el("td", {
              className: "num mono muted",
              title: `Non-pixel header/range probe (${tr.test_id}); excluded from pixel-throughput Pareto & means`,
              text: "— (probe)",
            })
          : el("td", { className: "num mono", text: fmtNum(tr.throughput?.src_mp_s, 2) }),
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
        { className: "cut-table-compact" },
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
    id: "cut-search",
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
      el("div", { className: "filter-field" }, el("label", { for: "cut-search", text: "Search" }), searchInput)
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
      "aria-label": "Pareto X-axis metric",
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

function shortOpLabel(op, tr) {
  let base = "op";
  if (typeof op === "string" && op) {
    base = op;
  } else if (op && Array.isArray(op.nodes)) {
    const ops = op.nodes
      .map((n) => String(n?.op || ""))
      .filter((name) => name && !name.startsWith("sink_"));
    if (ops.length === 1) {
      base = ops[0];
    } else if (ops.length > 1) {
      const rest = ops[0] === "decode" ? ops.slice(1) : ops;
      base = rest.length <= 2 ? rest.join("+") : "pipeline";
    }
  } else if (op && op.kind) {
    base = String(op.kind);
  }
  const tp = String(tr?.transport_profile || "");
  if (tp && tp !== "T_mem") {
    base = `${base}·${tp.replace(/^T_/, "")}`;
  }
  return base;
}

function pickDefaultPair(payload) {
  const bins = [...new Set(payload.binaries.map((b) => b.binary_id))];
  if (bins.length < 2) return [bins[0] || "", bins[0] || ""];
  const preferred = [
    ["image-rs-0.25", "libimg-native-simd"],
    ["image-rs-0.25", "libimg-safe"],
    ["libimg-safe", "libimg-native-simd"],
    ["image-rs-0.25", "libimg-bench-ref"],
  ];
  for (const [a, b] of preferred) {
    if (bins.includes(a) && bins.includes(b)) return [a, b];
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
  const pad = { top: 24, right: 32, bottom: 38, left: 300 };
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
    const suffix = ` (${p.opLabel}/${p.threads}T)`;
    const maxInputLen = Math.max(12, 46 - suffix.length);
    const shortInput = p.input_id.length > maxInputLen ? `${p.input_id.slice(0, maxInputLen - 1)}…` : p.input_id;
    const labelText = `${shortInput}${suffix}`;

    svg.appendChild(
      svgEl(
        "text",
        {
          x: pad.left - 10,
          y: cy + 4,
          "text-anchor": "end",
          fill: "var(--fg)",
          "font-size": 10.5,
        },
        svgEl("title", null, `${p.input_id}${suffix}`),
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
      class: "svg-clickable",
    });

    const showTip = (evt) => {
      tooltip.replaceChildren(
        el("div", { className: "chart-tooltip-title", text: `${p.input_id} (${p.opLabel}/${p.threads}T · ${p.format_family} ${p.size_class})` }),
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

  const binaryIds = [...new Set(payload.binaries.map((b) => b.binary_id))];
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
      const op = payload.testsBySha.get(ta.test_spec_sha256)?.operation;
      pairs.push({
        key,
        input_id: ta.input_id,
        opLabel: shortOpLabel(op, ta),
        threads: ta.threads,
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
      const active = cmp.sort === key;
      const arrow = active ? (cmp.dir === "asc" ? " ▲" : " ▼") : "";
      return el(
        "th",
        {
          className: isNum ? "num sortable" : "sortable",
          "aria-sort": active ? (cmp.dir === "asc" ? "ascending" : "descending") : "none",
        },
        el("button", {
          type: "button",
          className: "th-sort-btn",
          dataset: { sort: key },
          text: `${label}${arrow}`,
          onclick: () => {
            if (cmp.sort === key) cmp.dir = cmp.dir === "asc" ? "desc" : "asc";
            else {
              cmp.sort = key;
              cmp.dir = key === "input" ? "asc" : "desc";
            }
            updateComparison();
            const btn = tableHost.querySelector(`button.th-sort-btn[data-sort="${key}"]`);
            if (btn) btn.focus();
          },
        })
      );
    };

    const rows = sorted.map((p) => {
      const spVariant = p.speedup >= 1.02 ? "pass" : p.speedup <= 1 / 1.02 ? "fail" : "";
      const fA = p.a.fidelity?.passed ? "PASS" : "FAIL";
      const fB = p.b.fidelity?.passed ? "PASS" : "FAIL";
      return el(
        "tr",
        null,
        el("td", { className: "mono", text: `${p.input_id} (${p.opLabel}/${p.threads}T)` }),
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
      id: "cmp-baseline-a",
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
      id: "cmp-candidate-b",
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
      el("div", { className: "filter-field" }, el("label", { for: "cmp-baseline-a", text: "Baseline (A)" }), selA),
      el("div", { className: "filter-field" }, el("label", { for: "cmp-candidate-b", text: "Candidate (B)" }), selB),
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
  if (row.crash_or_ub) return { label: "CRASH / UB", short: "CRASH", variant: "fail" };
  if (num(row.leaked_bytes, 0) > 0) return { label: "MEM LEAK", short: "LEAK", variant: "fail" };
  if (!row.budget_honored) return { label: "BUDGET FAIL", short: "BUDGET", variant: "fail" };
  if (isAdv && !row.fidelity_passed) return { label: "ACCEPTED BOMB", short: "ACCEPTED", variant: "fail" };
  return { label: isAdv ? "SAFE REJECT" : "PASS", short: isAdv ? "SAFE" : "PASS", variant: "pass" };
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
      const pill = makePill(out.short, out.variant);
      pill.classList.add("pill-xs");
      return el(
        "td",
        null,
        el(
          "div",
          { className: "safety-matrix-cell" },
          el(
            "a",
            {
              href: trialHref(r.trial_id, r.run_id),
              className: "safety-matrix-link",
              title: `${lib} · ${b.short} (${b.label}): ${out.label} — ${latText} · ${peakText}`,
              "aria-label": `${lib} ${b.short} ${b.label}: ${out.label}, ${latText}, ${peakText}`,
            },
            pill,
            el("span", { className: "mono muted safety-cell-meta", text: latText }),
            el("span", { className: "mono muted safety-cell-meta", text: peakText })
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
        { className: "safety-matrix-table" },
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            el("th", { text: "Library" }),
            activeBombs.map((b) =>
              el(
                "th",
                { title: `${b.short} · ${b.label} (${b.key})` },
                el("span", { className: "safety-th-code", text: b.short }),
                el("span", { className: "safety-th-sub", text: b.label })
              )
            )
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
      el("td", { className: "mono safety-wrap", text: r.bomb_class || r.corpus_slice }),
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
      el("td", { className: "muted safety-wrap", text: r.invalid_reason || "—" }),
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
        { className: "safety-detail-table" },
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
  const H = 252;
  const pad = { top: 56, right: 24, bottom: 44, left: 48 };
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

  // Vertical markers (ci95_low, median, ci95_high, p95) with collision-free lane staggering
  const markers = [
    { label: "CI95 Lo", val: timing.ci95_low_ns, color: "var(--tier-simd)", dash: "3 3" },
    { label: "Median", val: timing.median_ns, color: "var(--pass)", dash: null },
    { label: "CI95 Hi", val: timing.ci95_high_ns, color: "var(--tier-simd)", dash: "3 3" },
    { label: "P95", val: timing.p95_ns, color: "var(--warn)", dash: "5 2" },
  ]
    .filter((m) => m.val !== null && m.val !== undefined && Number.isFinite(Number(m.val)))
    .map((m) => ({
      ...m,
      mx: Math.min(pad.left + plotW, Math.max(pad.left, scaleX(Number(m.val)))),
    }))
    .sort((a, b) => a.mx - b.mx);
  const laneRight = [];
  const placedMarkers = markers.map((m) => {
    const halfW = m.label.length * 3.6 + 6;
    const lx = Math.min(W - halfW - 4, Math.max(halfW + 4, m.mx));
    let lane = 0;
    while (lane < laneRight.length && lx - halfW < laneRight[lane] + 6) {
      lane += 1;
    }
    laneRight[lane] = lx + halfW;
    const ly = pad.top - 6 - lane * 12;
    return { ...m, lx, ly };
  });
  for (const m of placedMarkers) {
    svg.appendChild(
      svgEl("line", {
        x1: m.mx.toFixed(1),
        y1: (m.ly + 2).toFixed(1),
        x2: m.mx.toFixed(1),
        y2: pad.top + barAreaH,
        stroke: m.color,
        "stroke-width": 1.6,
        "stroke-dasharray": m.dash,
      })
    );
  }
  for (const m of placedMarkers) {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: m.lx.toFixed(1),
          y: m.ly.toFixed(1),
          "text-anchor": "middle",
          fill: m.color,
          "font-size": 10,
          "font-weight": 700,
          class: "hist-marker-label",
        },
        m.label
      )
    );
  }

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
      [
        "Memory Arch",
        hostEnv?.target_capabilities
          ? `${hostEnv.target_capabilities.memory_architecture || "host_only"}${hostEnv.target_capabilities.unified_memory ? " (unified)" : ""}${hostEnv.target_capabilities.is_apple_gpu ? " · Apple GPU" : ""}`
          : "N/A (legacy)",
      ],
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

  const runSota = payload.sotaByRunId.get(run.run_id) || [];
  const children = [
    el(
      "div",
      { className: "breadcrumb" },
      el("a", { href: "#/overview", text: "Overview" }),
      el("span", { text: "/" }),
      el("span", { className: "mono", text: run.run_id })
    ),
    el("h1", { className: "page-title mono", text: run.run_id }),
    metaCard,
  ];
  if (runTrials.length > 0 || runSota.length === 0) {
    children.push(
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
  children.push(buildRunSotaSection(payload, run.run_id));
  root.replaceChildren(...children);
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
// M20 Unified SOTA Scoreboard, Leaderboard, Color & GPU, WASM & V8 Views
// ---------------------------------------------------------------------------

const SOTA_CATEGORY_META = {
  codecs: { label: "Classic Codecs", short: "Codecs", href: "#/leaderboard?category=codecs" },
  jxl: { label: "Native JXL", short: "JXL", href: "#/leaderboard?category=jxl" },
  raw: { label: "14-Vendor RAW", short: "RAW", href: "#/leaderboard?category=raw" },
  color_science: { label: "Color Science", short: "Color", href: "#/color" },
  wgpu_tiled: { label: "wgpu 51 MP SmartRAW", short: "wgpu", href: "#/color" },
  burst_hdr: { label: "Burst HDR Merge", short: "Burst HDR", href: "#/color" },
  wasm_bundle: { label: "WASM Brotli-9", short: "WASM Size", href: "#/wasm" },
  wasm_simd128: { label: "V8 wasm32::simd128", short: "V8 SIMD", href: "#/wasm" },
};

const SOTA_PARITY_META = {
  bit_exact: { label: "bit-exact", variant: "pass" },
  within_tol: { label: "within-tol", variant: "pass" },
  verified: { label: "verified", variant: "accent" },
  reference: { label: "reference", variant: "" },
  unsupported: { label: "unsupported", variant: "warn" },
};

function sotaCatLabel(cat) {
  return SOTA_CATEGORY_META[cat]?.label || String(cat || "other");
}

function sotaCatShort(cat) {
  return SOTA_CATEGORY_META[cat]?.short || String(cat || "other");
}

function makeParityPill(status) {
  const m = SOTA_PARITY_META[status] || { label: String(status || "unknown"), variant: "" };
  const p = makePill(m.label, m.variant);
  p.classList.add("pill-sm");
  return p;
}

function fmtLatencyNs(ns) {
  if (ns === null || ns === undefined) return "—";
  const n = Number(ns);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} s`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 1 : 2)} ms`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} µs`;
  return `${Math.round(n)} ns`;
}

function fmtSpeedup(ratio) {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio) || ratio <= 0) return "—";
  return `${ratio.toFixed(ratio >= 10 ? 1 : 2)}×`;
}

function speedupClass(ratio) {
  if (!Number.isFinite(ratio) || ratio <= 0) return "speedup-tie";
  if (ratio > 1.02) return "speedup-win";
  if (ratio < 0.98) return "speedup-loss";
  return "speedup-tie";
}

function fmtSci(v) {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (n === 0) return "0.000e0";
  if (Math.abs(n) < 0.001) return n.toExponential(2);
  return n.toFixed(4);
}

function fmtMemArch(row) {
  if (!row) return "host_only";
  const parts = [row.memory_architecture || "host_only"];
  if (row.unified_memory === true) {
    parts.push(
      row.unified_memory_bytes ? `unified ${fmtBytes(row.unified_memory_bytes)}` : "unified"
    );
  } else if (row.unified_memory === false) {
    parts.push("non-unified");
  }
  if (row.is_apple_gpu === true) {
    parts.push("Apple GPU");
  }
  return parts.join(" · ");
}

function isSafeSotaRunUrl(url) {
  return typeof url === "string" && /^\.\/sota-run-[A-Za-z0-9_-]{1,96}\.json$/.test(url);
}

function hasKnownSotaRun(payload, rid) {
  return Boolean(rid && (payload.sotaRunIndexById.has(rid) || payload.sotaByRunId.has(rid)));
}

function getActiveSotaRunId(payload) {
  if (hasKnownSotaRun(payload, state.activeSotaRun)) {
    return state.activeSotaRun;
  }
  const latest = payload.overview?.latest_sota_run_id;
  if (hasKnownSotaRun(payload, latest)) {
    return latest;
  }
  if (payload.sotaRunOrder.length > 0) {
    return payload.sotaRunOrder[payload.sotaRunOrder.length - 1];
  }
  const last = payload.sotaResults[payload.sotaResults.length - 1];
  return last ? last.run_id : null;
}

function getActiveSotaRows(payload) {
  const rid = getActiveSotaRunId(payload);
  if (!rid) return payload.sotaResults;
  return payload.sotaByRunId.get(rid) || [];
}

function shortInputLabel(id) {
  return String(id || "")
    .replace(/^real_s\d+_/, "")
    .replace(/^syn_s\d+_/, "syn_")
    .replace(/^jxl_/, "");
}

function isHostCEngine(engineId) {
  const s = String(engineId || "");
  return s.startsWith("host-c-") || s.startsWith("libpng") || s.startsWith("libjpeg") ||
    s.startsWith("libwebp") || s.startsWith("libavif") || s.startsWith("libtiff") ||
    s.startsWith("giflib") || s.startsWith("openexr");
}

function isTimedRow(r) {
  return r && r.parity_status !== "unsupported" && Number.isFinite(Number(r.median_ns)) && Number(r.median_ns) > 0;
}

function normalizeRawVendor(vendor) {
  if (!vendor) return "";
  if (vendor === "OM System" || vendor === "Olympus") return "Olympus / OM System";
  return String(vendor);
}

function buildMatchup(id, category, label, libLabel, oppLabel, methodology, pairs, href) {
  if (!pairs.length) return null;
  let wins = 0;
  let ties = 0;
  let losses = 0;
  let bitExact = 0;
  let withinTol = 0;
  let verified = 0;
  let libBitExact = 0;
  const verifiedFormats = new Set();
  const isExternalNonRef = pairs.some((p) => !p.opp.is_libimg && p.opp.parity_status !== "reference");
  const libIsSimd = pairs.every((p) => p.lib.engine_id === "libimg-simd");
  const ratios = [];
  for (const p of pairs) {
    const r = p.ratio;
    ratios.push(r);
    if (r > 1.02) wins += 1;
    else if (r < 0.98) losses += 1;
    else ties += 1;
    const pairStatus =
      !p.opp.is_libimg && p.opp.parity_status !== "reference"
        ? p.opp.parity_status
        : p.lib.parity_status;
    if (pairStatus === "bit_exact") bitExact += 1;
    else if (pairStatus === "within_tol") withinTol += 1;
    else if (pairStatus === "verified") {
      verified += 1;
      if (p.lib.format_family) verifiedFormats.add(p.lib.format_family);
    }
    if (p.lib.parity_status === "bit_exact") libBitExact += 1;
  }
  const sorted = [...ratios].sort((a, b) => a - b);
  return {
    id,
    category,
    label,
    libLabel,
    oppLabel,
    methodology,
    pairs: [...pairs].sort((a, b) => b.ratio - a.ratio),
    n: pairs.length,
    wins,
    ties,
    losses,
    geomean: geomean(ratios),
    median: medianOf(ratios),
    min: sorted[0],
    max: sorted[sorted.length - 1],
    bitExact,
    withinTol,
    verified,
    verifiedFormats: [...verifiedFormats].sort(),
    libBitExact,
    isExternalNonRef,
    libIsSimd,
    href,
  };
}

function pairByInput(libRows, oppRows) {
  const libMap = new Map();
  for (const r of libRows) {
    if (!isTimedRow(r)) continue;
    libMap.set(`${r.workload_id}|${r.input_id}`, r);
  }
  const pairs = [];
  for (const opp of oppRows) {
    if (!isTimedRow(opp)) continue;
    const lib = libMap.get(`${opp.workload_id}|${opp.input_id}`);
    if (!lib) continue;
    pairs.push({
      key: `${opp.workload_id}|${opp.input_id}`,
      input_id: opp.input_id,
      workload_id: opp.workload_id,
      format_family: opp.format_family,
      vendor: opp.vendor || null,
      lib,
      opp,
      ratio: Number(opp.median_ns) / Number(lib.median_ns),
    });
  }
  return pairs;
}

function computeSotaMatchups(rows) {
  const out = [];
  const push = (m) => { if (m) out.push(m); };

  // 1. Classic Codecs
  const codecRows = rows.filter((r) => r.category === "codecs");
  const codecSimd1 = codecRows.filter((r) => r.engine_id === "libimg-simd" && r.threads === 1);
  const codecSafe1 = codecRows.filter((r) => r.engine_id === "libimg-safe" && r.threads === 1);
  const codecBest1 = codecSimd1.length ? codecSimd1 : codecSafe1;
  const codecBestLbl = codecSimd1.length ? "libimg SIMD 1T" : "libimg Safe 1T";
  const codecEncSimd1 = codecRows.filter((r) => r.is_libimg && r.engine_id.endsWith("-enc-simd") && r.threads === 1);
  const codecEncSafe1 = codecRows.filter((r) => r.is_libimg && r.engine_id.endsWith("-enc-safe") && r.threads === 1);
  const hostCRows = codecRows.filter((r) => !r.is_libimg && isHostCEngine(r.engine_id) && r.threads === 1);
  const bestC = new Map();
  if (hostCRows.length) {
    // Keep fastest host C row per input if multiple exist.
    for (const r of hostCRows) {
      if (!isTimedRow(r)) continue;
      const k = `${r.workload_id}|${r.input_id}`;
      const cur = bestC.get(k);
      if (!cur || Number(r.median_ns) < Number(cur.median_ns)) bestC.set(k, r);
    }
    push(buildMatchup(
      "codecs-vs-hostc",
      "codecs",
      `Codecs: ${codecBestLbl} vs Host C libs`,
      codecBestLbl,
      "Host C libs (in-proc)",
      "in-proc",
      pairByInput(codecBest1, [...bestC.values()]),
      "#/leaderboard?category=codecs"
    ));
  }
  const imgRsRows = codecRows.filter(
    (r) => r.engine_id.startsWith("image-rs") && r.workload_id === "decode" && r.threads === 1
  );
  push(buildMatchup(
    "codecs-vs-imagers",
    "codecs",
    `Codecs: ${codecBestLbl} vs image-rs`,
    codecBestLbl,
    imgRsRows[0]?.engine_label || "image-rs",
    "in-proc",
    pairByInput(codecBest1, imgRsRows),
    "#/leaderboard?category=codecs"
  ));
  push(buildMatchup(
    "codecs-simd-vs-safe",
    "codecs",
    "Codecs: libimg SIMD 1T vs Safe 1T",
    "libimg SIMD 1T",
    "libimg Safe 1T",
    "in-proc",
    pairByInput(codecSimd1, codecSafe1),
    "#/leaderboard?category=codecs"
  ));
  if (codecEncSimd1.length) {
    if (bestC.size) {
      push(buildMatchup(
        "codecs-enc-vs-hostc",
        "codecs",
        "Codecs Encode: libimg SIMD 1T vs Host C libs",
        "libimg Enc SIMD 1T",
        "Host C libs (in-proc)",
        "in-proc",
        pairByInput(codecEncSimd1, [...bestC.values()]),
        "#/leaderboard?category=codecs"
      ));
    }
    push(buildMatchup(
      "codecs-enc-simd-vs-safe",
      "codecs",
      "Codecs Encode: libimg SIMD 1T vs Safe 1T",
      "libimg Enc SIMD 1T",
      "libimg Enc Safe 1T",
      "in-proc",
      pairByInput(codecEncSimd1, codecEncSafe1),
      "#/leaderboard?category=codecs"
    ));
  }

  // 2. Native JXL
  const jxlRows = rows.filter((r) => r.category === "jxl");
  const jxlLib = jxlRows.filter((r) => r.is_libimg && r.engine_id === "libimg-jxl-safe" && r.threads === 1);
  const jxlVdSimd1 = jxlRows.filter(
    (r) => r.is_libimg && r.engine_id === "libimg-jxl-simd" && r.threads === 1 && r.workload_id === "jxl_decode_vardct"
  );
  const djxlLossless = jxlRows.filter(
    (r) => !r.is_libimg && r.engine_id.startsWith("djxl") && r.workload_id === "jxl_decode_lossless" && r.threads === 1
  );
  const djxlVardct = jxlRows.filter(
    (r) => !r.is_libimg && r.engine_id.startsWith("djxl") && r.workload_id === "jxl_decode_vardct" && r.threads === 1
  );
  const cjxlRows = jxlRows.filter((r) => !r.is_libimg && r.engine_id.startsWith("cjxl"));
  push(buildMatchup(
    "jxl-vs-djxl",
    "jxl",
    "JXL Lossless Decode: libimg vs djxl CLI",
    "libimg JXL (safe)",
    djxlLossless[0]?.engine_label || "djxl CLI",
    "in-proc vs CLI",
    pairByInput(jxlLib, djxlLossless),
    "#/leaderboard?category=jxl"
  ));
  if (djxlVardct.length) {
    const vdLib = jxlVdSimd1.length ? jxlVdSimd1 : jxlLib;
    const vdLabel = jxlVdSimd1.length ? "libimg JXL (SIMD 1T)" : "libimg JXL (safe)";
    push(buildMatchup(
      "jxl-vardct-vs-djxl",
      "jxl",
      "JXL VarDCT Decode: libimg vs djxl CLI",
      vdLabel,
      djxlVardct[0]?.engine_label || "djxl CLI",
      "in-proc vs CLI",
      pairByInput(vdLib, djxlVardct),
      "#/leaderboard?category=jxl"
    ));
  }
  for (const thr of [1, 8]) {
    const mpLib = jxlRows.filter(
      (r) => r.is_libimg && r.engine_id === "libimg-jxl-simd" && r.threads === thr && r.workload_id === "jxl_decode_vardct_multimp"
    );
    const mpOpp = jxlRows.filter(
      (r) => !r.is_libimg && r.engine_id.startsWith("djxl") && r.threads === thr && r.workload_id === "jxl_decode_vardct_multimp"
    );
    if (mpLib.length && mpOpp.length) {
      push(buildMatchup(
        `jxl-vardct-mp-${thr}t-vs-djxl`,
        "jxl",
        `JXL Multi-MP VarDCT (${thr}T): libimg vs djxl CLI`,
        `libimg JXL Multi-MP (SIMD ${thr}T)`,
        `${mpOpp[0]?.engine_label || "djxl CLI"} (${thr}T)`,
        "in-proc vs CLI",
        pairByInput(mpLib, mpOpp),
        "#/leaderboard?category=jxl"
      ));
    }
  }
  push(buildMatchup(
    "jxl-vs-cjxl",
    "jxl",
    "JXL Encode: libimg vs cjxl CLI",
    "libimg JXL (safe)",
    cjxlRows[0]?.engine_label || "cjxl CLI",
    "in-proc vs CLI",
    pairByInput(jxlLib, cjxlRows),
    "#/leaderboard?category=jxl"
  ));

  // 3. 14-Vendor RAW Matrix
  const rawRows = rows.filter((r) => r.category === "raw");
  const rawSimd1 = rawRows.filter((r) => r.engine_id === "libimg-simd" && r.threads === 1);
  const rawSafe1 = rawRows.filter((r) => r.engine_id === "libimg-safe" && r.threads === 1);
  const rawMt = rawRows.filter((r) => r.is_libimg && r.threads > 1);
  const rawMtThr = rawMt[0]?.threads || 8;
  const rawOppIds = [...new Set(rawRows.filter((r) => !r.is_libimg).map((r) => r.engine_id))].sort();
  for (const oid of rawOppIds) {
    const opp1 = rawRows.filter((r) => r.engine_id === oid && r.threads === 1);
    const oppMt = rawRows.filter((r) => r.engine_id === oid && r.threads > 1);
    const baseLbl = (opp1[0] || oppMt[0])?.engine_label || oid;
    const meth = (opp1[0] || oppMt[0])?.methodology || "in-proc";
    if (opp1.length && rawSimd1.length) {
      push(buildMatchup(
        `raw-simd1-vs-${oid}-1t`,
        "raw",
        `RAW 1T: libimg SIMD vs ${baseLbl}`,
        "libimg SIMD 1T",
        `${baseLbl} 1T`,
        meth,
        pairByInput(rawSimd1, opp1),
        "#/leaderboard?category=raw&threads=1"
      ));
    }
    if (oppMt.length && rawMt.length) {
      const ot = oppMt[0].threads;
      push(buildMatchup(
        `raw-mt-vs-${oid}-mt`,
        "raw",
        `RAW ${rawMtThr}T: libimg SIMD vs ${baseLbl}`,
        `libimg SIMD ${rawMtThr}T`,
        `${baseLbl} ${ot}T`,
        meth,
        pairByInput(rawMt, oppMt),
        `#/leaderboard?category=raw&threads=${rawMtThr}`
      ));
    }
  }
  push(buildMatchup(
    "raw-simd1-vs-safe1",
    "raw",
    "RAW 1T: libimg SIMD vs Safe",
    "libimg SIMD 1T",
    "libimg Safe 1T",
    "in-proc",
    pairByInput(rawSimd1, rawSafe1),
    "#/leaderboard?category=raw&threads=1"
  ));
  push(buildMatchup(
    "raw-mt-vs-simd1",
    "raw",
    `RAW: libimg SIMD ${rawMtThr}T vs 1T`,
    `libimg SIMD ${rawMtThr}T`,
    "libimg SIMD 1T",
    "in-proc",
    pairByInput(rawMt, rawSimd1),
    "#/leaderboard?category=raw"
  ));

  // 4. Color Science vs external black-box (RawTherapee / darktable)
  const csRows = rows.filter((r) => r.category === "color_science");
  const csOppFamilies = [
    { prefix: "rawtherapee", label: "RawTherapee" },
    { prefix: "darktable", label: "darktable" },
  ];
  for (const fam of csOppFamilies) {
    const oppRows = csRows.filter((r) => !r.is_libimg && r.engine_id.startsWith(fam.prefix));
    if (!oppRows.length) continue;
    const pairs = [];
    for (const opp of oppRows) {
      if (!isTimedRow(opp)) continue;
      // Match comparable libimg engine for the same workload & input.
      let lib = null;
      const cands = csRows.filter(
        (r) => r.is_libimg && r.workload_id === opp.workload_id && r.input_id === opp.input_id && isTimedRow(r)
      );
      if (opp.engine_id.includes("amaze")) {
        lib = cands.find((r) => r.engine_id === "libimg-amaze-simd") || cands.find((r) => r.engine_id === "libimg-dcp-amaze");
      } else if (opp.engine_id.includes("rcd")) {
        lib = cands.find((r) => r.engine_id === "libimg-rcd-simd") || cands.find((r) => r.engine_id === "libimg-dcp-rcd");
      } else if (opp.engine_id.includes("markesteijn") || opp.engine_id.includes("mk") || opp.engine_id.includes("xtrans")) {
        lib = cands.find((r) => r.engine_id === "libimg-xtrans-mk" && r.threads === opp.threads) ||
          cands.find((r) => r.engine_id === "libimg-xtrans-mk" && r.threads === 1);
      } else if (opp.workload_id === "cc24_dcp") {
        lib = cands.find((r) => r.engine_id === "libimg-dcp-amaze");
      } else if (opp.workload_id === "highlight_recovery") {
        lib = cands.find((r) => r.engine_id === "libimg-hl-guided");
      }
      if (!lib) lib = cands.find((r) => r.threads === 1) || cands[0];
      if (!lib) continue;
      pairs.push({
        key: `${opp.workload_id}|${opp.input_id}|${opp.engine_id}`,
        input_id: `${opp.workload_id} (${opp.engine_label})`,
        workload_id: opp.workload_id,
        format_family: opp.format_family,
        vendor: opp.vendor || null,
        lib,
        opp,
        ratio: Number(opp.median_ns) / Number(lib.median_ns),
      });
    }
    const ver = oppRows[0]?.engine_version ? ` ${oppRows[0].engine_version}` : "";
    push(buildMatchup(
      `color-vs-${fam.prefix}`,
      "color_science",
      `Color: libimg vs ${fam.label}${ver}`,
      "libimg (matched)",
      `${fam.label}${ver} CLI`,
      "in-proc vs CLI",
      pairs,
      "#/color"
    ));
  }

  // 5. wgpu tiled vs CPU 1T
  const wgRows = rows.filter((r) => r.category === "wgpu_tiled");
  push(buildMatchup(
    "wgpu-vs-cpu",
    "wgpu_tiled",
    "wgpu Tiled vs libimg CPU 1T",
    wgRows.find((r) => r.engine_id === "libimg-wgpu-tiled")?.engine_label || "libimg wgpu tiled",
    "libimg CPU 1T",
    wgRows.find((r) => r.engine_id === "libimg-wgpu-tiled")?.methodology || "wgpu",
    pairByInput(
      wgRows.filter((r) => r.engine_id === "libimg-wgpu-tiled"),
      wgRows.filter((r) => r.engine_id === "libimg-cpu-1t")
    ),
    "#/color"
  ));

  // 6. V8 wasm32::simd128 vs scalar
  const v8Rows = rows.filter((r) => r.category === "wasm_simd128");
  const v8Simd = v8Rows.filter((r) => r.engine_id.includes("simd128"));
  const v8Scalar = v8Rows.filter((r) => r.engine_id.includes("scalar"));
  push(buildMatchup(
    "v8-simd128-vs-scalar",
    "wasm_simd128",
    "V8 WASM: simd128 vs scalar",
    "wasm32::simd128",
    "wasm32 scalar",
    "Chrome V8",
    pairByInput(v8Simd, v8Scalar),
    "#/wasm"
  ));

  return out;
}

function makeWlBar(m) {
  const total = Math.max(1, m.n);
  const wPct = (m.wins / total) * 100;
  const tPct = (m.ties / total) * 100;
  const lPct = (m.losses / total) * 100;
  const segWin = el("span", { className: "wl-seg-win" });
  segWin.style.width = `${wPct.toFixed(1)}%`;
  const segTie = el("span", { className: "wl-seg-tie" });
  segTie.style.width = `${tPct.toFixed(1)}%`;
  const segLoss = el("span", { className: "wl-seg-loss" });
  segLoss.style.width = `${lPct.toFixed(1)}%`;
  return el(
    "div",
    { className: "wl-bar-wrap" },
    el(
      "div",
      { className: "wl-bar", title: `${m.wins} wins (>1.02×), ${m.ties} ties (±2%), ${m.losses} losses (<0.98×)` },
      segWin,
      segTie,
      segLoss
    ),
    el("span", { className: "wl-text mono", text: `${m.wins}W / ${m.ties}T / ${m.losses}L` })
  );
}

function makeInlineSpeedBar(ratio, titleText = "") {
  if (!Number.isFinite(ratio) || ratio <= 0) {
    return el("span", { className: "muted mono", text: "—" });
  }
  const maxLog = Math.log10(8);
  const norm = Math.max(-1, Math.min(1, Math.log10(ratio) / maxLog));
  const pct = Math.abs(norm) * 48;
  const isWin = ratio >= 1.0;
  const fill = el("span", { className: `inline-speed-fill ${isWin ? "is-win" : "is-loss"}` });
  fill.style.left = isWin ? "50%" : `${(50 - pct).toFixed(1)}%`;
  fill.style.width = `${pct.toFixed(1)}%`;
  return el(
    "div",
    { className: "inline-speed-cell", title: titleText || `${fmtSpeedup(ratio)} vs baseline` },
    el(
      "div",
      { className: "inline-speed-track", "aria-hidden": "true" },
      fill,
      el("span", { className: "inline-speed-mid" })
    ),
    el("span", { className: `speedup-val mono ${speedupClass(ratio)}`, text: fmtSpeedup(ratio) })
  );
}

function makeQualityBadges(r) {
  const badges = [];
  if (r.psnr_db !== null && r.psnr_db !== undefined) {
    badges.push(`PSNR ${fmtNum(r.psnr_db, 2)} dB`);
  }
  if (r.stripe_psnr_db !== null && r.stripe_psnr_db !== undefined) {
    badges.push(`Stripe ${fmtNum(r.stripe_psnr_db, 2)} dB`);
  }
  if (r.fc_rms !== null && r.fc_rms !== undefined) {
    badges.push(`FC ${fmtNum(r.fc_rms, 4)}`);
  }
  if (r.de00_mean !== null && r.de00_mean !== undefined) {
    badges.push(`ΔE00 ${fmtNum(r.de00_mean, 2)}`);
  }
  if (r.hl_rmse !== null && r.hl_rmse !== undefined) {
    badges.push(`HL ${fmtNum(r.hl_rmse, 4)}`);
  }
  if (r.seam_max_err !== null && r.seam_max_err !== undefined) {
    badges.push(`seam ${fmtSci(r.seam_max_err)}`);
  }
  if (r.peak_vram_bytes !== null && r.peak_vram_bytes !== undefined) {
    badges.push(`VRAM ${fmtBytes(r.peak_vram_bytes)}`);
  }
  if (r.format_family === "ai") {
    const tp = parseAiNotes(r.notes).throughput;
    if (tp) badges.push(tp);
  }
  if (r.wasm_brotli_bytes !== null && r.wasm_brotli_bytes !== undefined) {
    badges.push(`br9 ${fmtBytes(r.wasm_brotli_bytes)}`);
  }
  if (r.cases_passed !== null && r.cases_passed !== undefined) {
    badges.push(`${fmtInt(r.cases_passed)} cases`);
  }
  if (!badges.length && r.max_abs_err !== null && r.max_abs_err !== undefined) {
    badges.push(`maxΔ ${fmtSci(r.max_abs_err)}`);
  }
  if (!badges.length) return el("span", { className: "subtle", text: "—" });
  return el(
    "div",
    { className: "quality-badges" },
    badges.map((b) => el("span", { className: "q-badge", text: b }))
  );
}

function findPriorSotaRun(payload, activeRunId, predicate) {
  if (!payload || !payload.sotaByRunId) return null;
  const entries = payload.sotaRunOrder?.length
    ? payload.sotaRunOrder.map((rid) => [rid, payload.sotaByRunId.get(rid) || []])
    : [...payload.sotaByRunId.entries()];
  const activeIdx = entries.findIndex(([rid]) => rid === activeRunId);
  const startIdx = activeIdx >= 0 ? activeIdx - 1 : entries.length - 1;
  for (let i = startIdx; i >= 0; i--) {
    const [rid, rList] = entries[i];
    if (rid === activeRunId || !rList.length) continue;
    if (predicate(rList)) {
      return { runId: rid, sha8: String(rList[0].git_sha || rid).slice(0, 8), rows: rList };
    }
  }
  return null;
}

function buildScoreboardCards(rows, matchups, payload = null) {
  const activeRunId = rows[0]?.run_id || null;
  const byCat = (c) => rows.filter((r) => r.category === c);
  const findM = (id) => matchups.find((m) => m.id === id);

  const cards = [];

  // 1. Codecs
  const cRows = byCat("codecs");
  const cInputs = new Set(cRows.map((r) => r.input_id)).size;
  const cFmts = new Set(cRows.map((r) => r.format_family)).size;
  const mImgRs = findM("codecs-vs-imagers");
  const mHostC = findM("codecs-vs-hostc");
  cards.push({
    cat: "codecs",
    badge: mImgRs ? `${mImgRs.wins}/${mImgRs.n} vs img-rs` : `${cFmts} fmts`,
    badgeVar: mImgRs && mImgRs.geomean >= 1 ? "pass" : "accent",
    metric: mImgRs ? fmtSpeedup(mImgRs.geomean) : `${cInputs} inputs`,
    metricCls: mImgRs && mImgRs.geomean >= 1 ? "is-win" : "is-accent",
    sub: mHostC
      ? `vs image-rs · ${fmtSpeedup(mHostC.geomean)} (${mHostC.wins}W/${mHostC.losses}L) vs Host C`
      : `geomean vs image-rs across ${cFmts} formats`,
    footL: `${cInputs} inputs · ${cFmts} formats`,
    footR: `${cRows.length} rows →`,
  });

  // 2. Native JXL
  const jRows = byCat("jxl");
  const jLib = jRows.filter((r) => r.is_libimg);
  const jSup = jLib.filter((r) => r.parity_status !== "unsupported");
  const jUnsup = jLib.length - jSup.length;
  const jExact = jSup.filter((r) => r.parity_status === "bit_exact").length;
  const jTol = jSup.filter((r) => r.parity_status === "within_tol" || r.parity_status === "verified").length;
  const mDjxl = findM("jxl-vs-djxl");
  const mDjxlVd = findM("jxl-vardct-vs-djxl");
  const mCjxl = findM("jxl-vs-cjxl");
  cards.push({
    cat: "jxl",
    badge: jSup.length
      ? (jTol > 0 ? `${jExact} exact · ${jTol} tol` : `${jExact}/${jSup.length} exact`)
      : "0 rows",
    badgeVar: jExact + jTol === jSup.length && jSup.length > 0 ? "pass" : "accent",
    metric: mDjxl ? fmtSpeedup(mDjxl.geomean) : `${jExact} exact`,
    metricCls: mDjxl && mDjxl.geomean >= 1 ? "is-win" : "is-accent",
    sub: mDjxl
      ? `dec vs djxl CLI${mDjxlVd ? ` · VarDCT ${fmtSpeedup(mDjxlVd.geomean)}` : ""}${mCjxl ? ` · enc ${fmtSpeedup(mCjxl.geomean)} vs cjxl CLI` : ""}`
      : "Pure-Rust Modular + VarDCT JXL (forbid_unsafe)",
    footL: jUnsup > 0 ? `${jSup.length} supported · ${jUnsup} fail-closed` : `${new Set(jRows.map((r) => r.input_id)).size} cases`,
    footR: "0 ext deps →",
  });

  // 3. 14-Vendor RAW (Olympus & OM System grouped into one vendor lineage)
  const ownRawRows = byCat("raw");
  const rawFb = ownRawRows.length === 0
    ? findPriorSotaRun(payload, activeRunId, (rs) => rs.some((r) => r.category === "raw"))
    : null;
  const rRows = rawFb ? rawFb.rows.filter((r) => r.category === "raw") : ownRawRows;
  const rMatchups = rawFb ? computeSotaMatchups(rRows) : matchups;
  const rInputs = new Set(rRows.map((r) => r.input_id)).size;
  const rMakes = new Set(rRows.map((r) => r.vendor).filter(Boolean)).size;
  const rVendors = new Set(rRows.map((r) => normalizeRawVendor(r.vendor)).filter(Boolean)).size;
  const mLibRaw = rMatchups.find((m) => m.id.startsWith("raw-simd1-vs-libraw"));
  const mRs = rMatchups.find((m) => m.id.startsWith("raw-simd1-vs-rawspeed"));
  const mRawMt = rMatchups.find((m) => m.id === "raw-mt-vs-simd1");
  const vendorTitle = rMakes !== rVendors
    ? `${rVendors} vendor groups (${rMakes} make labels in SQLite; Olympus & OM System grouped; 14 vendor RAW formats + DNG)`
    : null;
  cards.push({
    cat: "raw",
    href: rawFb ? `#/leaderboard?category=raw&run=${encodeURIComponent(rawFb.runId)}` : null,
    badge: rawFb
      ? `from ${rawFb.sha8}`
      : (mLibRaw ? `${mLibRaw.wins}W/${mLibRaw.losses}L 1T` : `${rVendors} vendors`),
    badgeVar: rawFb ? "warn" : (mLibRaw && mLibRaw.geomean >= 1 ? "pass" : "accent"),
    metric: mLibRaw ? fmtSpeedup(mLibRaw.geomean) : `${rInputs} RAWs`,
    metricCls: mLibRaw && mLibRaw.geomean >= 1 ? "is-win" : "is-accent",
    sub: mLibRaw
      ? (rawFb
          ? `${mLibRaw.wins}W/${mLibRaw.losses}L 1T vs LibRaw${mRs ? ` · ${fmtSpeedup(mRs.geomean)} vs RawSpeed` : ""} (prior run)`
          : `1T vs LibRaw${mRs ? ` · ${fmtSpeedup(mRs.geomean)} vs RawSpeed` : ""}${mRawMt ? ` · 8T ${fmtSpeedup(mRawMt.geomean)}` : ""}`)
      : `Safe 1T / SIMD 1T / SIMD 8T${mRawMt ? ` (${fmtSpeedup(mRawMt.geomean)})` : ""}`,
    footL: `${rInputs} RAWs · ${rVendors} vendors`,
    footLTitle: rawFb
      ? `No raw rows in ${activeRunId} (see run notes); showing preserved ${rawFb.runId} (${rawFb.sha8}).${vendorTitle ? ` ${vendorTitle}` : ""}`
      : vendorTitle,
    footR: `${rRows.length} rows →`,
  });

  // 4. Color Science
  const csRows = byCat("color_science");
  const xtMk1 = csRows.find((r) => r.workload_id === "real_demosaic_xtrans" && r.engine_id === "libimg-xtrans-mk" && r.threads === 1);
  const xtMk8 = csRows.find((r) => r.workload_id === "real_demosaic_xtrans" && r.engine_id === "libimg-xtrans-mk" && r.threads > 1);
  const bestBayer = csRows
    .filter((r) => r.is_libimg && r.workload_id === "demosaic_bayer_512" && Number.isFinite(r.psnr_db))
    .sort((a, b) => b.psnr_db - a.psnr_db)[0];
  const dcpRow = csRows.find((r) => r.is_libimg && r.workload_id === "cc24_dcp" && Number.isFinite(r.de00_mean));
  cards.push({
    cat: "color_science",
    badge: dcpRow ? `ΔE00 ${fmtNum(dcpRow.de00_mean, 2)}` : "W2+W3",
    badgeVar: "pass",
    metric: bestBayer ? `${fmtNum(bestBayer.psnr_db, 2)} dB` : `${csRows.length} rows`,
    metricCls: "is-accent",
    sub: xtMk1
      ? `Bayer peak PSNR · 24 MP Markesteijn ${fmtLatencyNs(xtMk1.median_ns)} 1T${xtMk8 ? ` / ${fmtLatencyNs(xtMk8.median_ns)} ${xtMk8.threads}T` : ""}`
      : "RCD, AMaZE, Dual, Markesteijn, Guided, Sigmoid, CA, DCP",
    footL: `${new Set(csRows.map((r) => r.workload_id)).size} workloads`,
    footR: "Pareto →",
  });

  // 5. wgpu 51.1 MP
  const isWgTiled = (r) =>
    r.engine_id === "libimg-wgpu-tiled" ||
    r.engine_id === "libimg-wgpu-mega-tiled" ||
    r.engine_id === "libimg-sg-wgpu-tiled";
  const allWgRows = byCat("wgpu_tiled");
  const wgRows = allWgRows.filter(isWgTiled);
  const wgHasCap = wgRows.some((r) => r.vram_cap_bytes);
  const wgFb = !wgHasCap
    ? findPriorSotaRun(payload, activeRunId, (rs) =>
        rs.some((r) => r.category === "wgpu_tiled" && isWgTiled(r) && r.vram_cap_bytes)
      )
    : null;
  const wgCapRows = wgFb
    ? wgFb.rows.filter((r) => r.category === "wgpu_tiled" && isWgTiled(r))
    : wgRows;
  const maxVram = wgCapRows.reduce((acc, r) => Math.max(acc, Number(r.peak_vram_bytes) || 0), 0);
  const seams = wgRows.map((r) => r.seam_max_err).filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)));
  const maxSeam = seams.length ? Math.max(...seams.map(Number)) : null;
  const allUnderCap = wgCapRows.length > 0 && wgCapRows.every((r) => !r.vram_cap_bytes || (r.peak_vram_bytes || 0) <= r.vram_cap_bytes);
  const wgslCount = !allWgRows.length
    ? null
    : allWgRows.some(
          (r) =>
            r.workload_id === "wgpu_m27_ai" ||
            String(r.engine_id || "").startsWith("libimg-m27-wgpu-")
        )
      ? 57
      : allWgRows.some(
            (r) =>
              r.workload_id === "wgpu_m26_ops" ||
              String(r.engine_id || "").startsWith("libimg-m26-wgpu-")
          )
        ? 41
      : wgRows.some(
            (r) =>
              r.engine_id === "libimg-sg-wgpu-tiled" ||
              r.workload_id === "wgpu_style_geom"
          )
        ? 38
      : wgRows.some(
            (r) =>
              r.engine_id === "libimg-wgpu-mega-tiled" ||
              String(r.workload_id || "").startsWith("synth_mega_")
          )
        ? 34
        : wgRows.some(
              (r) =>
                r.workload_id === "synth_cube_lut" ||
                r.workload_id === "synth_icc_softproof" ||
                r.workload_id === "synth_sharpen"
            )
          ? 32
          : wgRows.some((r) => String(r.workload_id || "").startsWith("synth_xtrans_"))
            ? 29
            : 24;
  cards.push({
    cat: "wgpu_tiled",
    badge: wgFb
      ? `from ${wgFb.sha8}`
      : (wgRows.length ? (wgHasCap ? (allUnderCap ? "all ≤ cap" : "over cap") : "synth only") : "0 rows"),
    badgeVar: wgFb ? "warn" : (allUnderCap && wgHasCap ? "pass" : "warn"),
    metric: maxVram > 0 ? fmtBytes(maxVram) : `${wgRows.length} runs`,
    metricCls: allUnderCap ? "is-win" : "",
    sub: wgFb
      ? `Peak 51.1 MP VRAM (from ${wgFb.sha8}) · synth seam ${maxSeam !== null ? fmtSci(maxSeam) : "—"}`
      : (wgHasCap
          ? `Peak 51.1 MP tiled VRAM · max crop seam ${maxSeam !== null ? fmtSci(maxSeam) : "—"}`
          : `Peak synth tiled VRAM · max seam ${maxSeam !== null ? fmtSci(maxSeam) : "—"}`),
    footL: wgFb ? `${wgRows.length} synth · ${wgCapRows.length} @ ${wgFb.sha8}` : `${wgRows.length} GPU pipelines`,
    footLTitle: wgFb
      ? `Active run ${activeRunId} recorded ${wgRows.length} synthetic wgpu pipelines; 51.1 MP capped VRAM shown from preserved ${wgFb.runId} (${wgFb.sha8}).`
      : null,
    footR: wgslCount !== null ? `${wgslCount} WGSL →` : "WGSL →",
    footRTitle: wgslCount === 57 ? "41 image + 16 tensor = 57 built-in WGSL shaders (+ 4 direct Software variants)" : null,
  });

  // 6. Burst HDR
  const bRows = byCat("burst_hdr");
  const bRef = bRows.find((r) => r.workload_id === "burst_1f_ref" && Number.isFinite(r.psnr_db));
  const bBest = bRows
    .filter((r) => r.workload_id !== "burst_1f_ref" && Number.isFinite(r.psnr_db) && (!bRef || r.input_id === bRef.input_id))
    .sort((a, b) => b.psnr_db - a.psnr_db)[0];
  cards.push({
    cat: "burst_hdr",
    badge: bRows.length ? `${bRows.length} cases` : "0 rows",
    badgeVar: "accent",
    metric: bBest ? `${fmtNum(bBest.psnr_db, 2)} dB` : `${bRows.length} rows`,
    metricCls: "is-accent",
    sub: bBest && bRef
      ? `Peak merged PSNR (+${fmtNum(bBest.psnr_db - bRef.psnr_db, 2)} dB vs 1-frame ref)`
      : "Pure-image Bayer & X-Trans HDR align, deghost & denoise",
    footL: "forbid_unsafe",
    footR: "Details →",
  });

  // 7. WASM Brotli-9
  const wbRows = byCat("wasm_bundle");
  const wbCapped = wbRows.filter((r) => r.wasm_cap_bytes && r.wasm_brotli_bytes);
  const wbPass = wbCapped.filter((r) => r.wasm_brotli_bytes <= r.wasm_cap_bytes).length;
  const wbMin = wbRows
    .filter((r) => r.input_id.includes("minimal") && r.wasm_brotli_bytes)
    .sort((a, b) => a.wasm_brotli_bytes - b.wasm_brotli_bytes)[0];
  cards.push({
    cat: "wasm_bundle",
    badge: wbCapped.length ? `${wbPass}/${wbCapped.length} ≤ cap` : `${wbRows.length} builds`,
    badgeVar: wbCapped.length && wbPass === wbCapped.length ? "pass" : "warn",
    metric: wbMin ? fmtBytes(wbMin.wasm_brotli_bytes) : `${wbRows.length} builds`,
    metricCls: wbPass === wbCapped.length && wbCapped.length > 0 ? "is-win" : "is-accent",
    sub: "Smallest minimal br9 · minimal / web_default / full_raw_hdr",
    footL: `${wbRows.length} artifacts`,
    footR: "Caps →",
  });

  // 8. V8 simd128
  const v8Rows = byCat("wasm_simd128");
  const v8Simd = v8Rows.filter((r) => r.engine_id.includes("simd128"));
  const v8ByKernel = new Map();
  for (const r of v8Simd) {
    const list = v8ByKernel.get(r.input_id) || [];
    list.push(r);
    v8ByKernel.set(r.input_id, list);
  }
  const v8Kernels = v8ByKernel.size;
  let v8ExactKernels = 0;
  for (const list of v8ByKernel.values()) {
    const allExact = list.every(
      (r) =>
        r.parity_status === "bit_exact" &&
        Number(r.cases_passed) > 0 &&
        (r.exact_mismatches == null || Number(r.exact_mismatches) === 0)
    );
    if (allExact) v8ExactKernels += 1;
  }
  const v8Cases = v8Simd.reduce((acc, r) => acc + (Number(r.cases_passed) || 0), 0);
  const mV8 = findM("v8-simd128-vs-scalar");
  cards.push({
    cat: "wasm_simd128",
    badge: v8Kernels ? `${v8ExactKernels}/${v8Kernels} bit-exact` : "0 rows",
    badgeVar: v8Kernels && v8ExactKernels === v8Kernels ? "pass" : "warn",
    metric: mV8 ? fmtSpeedup(mV8.geomean) : `${v8Kernels} kernels`,
    metricCls: mV8 && mV8.geomean >= 1 ? "is-win" : "is-accent",
    sub: mV8
      ? `geomean vs scalar (${mV8.wins}W/${mV8.losses}L, peak ${fmtSpeedup(mV8.max)}) in Chrome V8`
      : "Real Chrome V8 wasm32::simd128 parity",
    footL: v8Cases ? `${fmtInt(v8Cases)} cases` : "Chrome V8",
    footR: "Kernels →",
  });

  return el(
    "div",
    { className: "scoreboard-grid", id: "sota-scoreboard-grid" },
    cards.map((c) => {
      const meta = SOTA_CATEGORY_META[c.cat];
      const pill = makePill(c.badge, c.badgeVar);
      pill.classList.add("pill-sm");
      return el(
        "a",
        { className: "score-card", href: c.href || meta.href, dataset: { category: c.cat } },
        el("div", { className: "score-card-head" }, el("span", { className: "score-card-title", text: meta.label }), pill),
        el("div", { className: `score-card-metric ${c.metricCls || ""}`.trim(), text: c.metric }),
        el("div", { className: "score-card-sub", text: c.sub }),
        el("div", { className: "score-card-foot" }, el("span", { text: c.footL, title: c.footLTitle || null }), el("span", { text: c.footR, title: c.footRTitle || null }))
      );
    })
  );
}

function formatMatchupParity(m) {
  let text;
  if (m.isExternalNonRef && m.bitExact > 0) {
    text = `${m.bitExact}/${m.n} exact vs opp`;
  } else if (m.bitExact > 0 && m.withinTol > 0) {
    text = `${m.bitExact}/${m.n} exact · ${m.withinTol} tol`;
  } else if (m.bitExact > 0) {
    text = `${m.bitExact}/${m.n} exact`;
  } else if (m.withinTol > 0) {
    text = `${m.withinTol}/${m.n} tol`;
  } else {
    text = "verified";
  }
  const parts = [];
  if (m.isExternalNonRef) {
    if (m.bitExact > 0) parts.push(`${m.bitExact}/${m.n} exact vs opp (${m.oppLabel})`);
    if (m.withinTol > 0) parts.push(`${m.withinTol} within_tol`);
    if (m.verified > 0) {
      const fmtNote = m.verifiedFormats.length > 0 && m.verifiedFormats.length <= 5
        ? ` (${m.verifiedFormats.join(", ")})`
        : "";
      parts.push(`${m.verified} verified${fmtNote}`);
    }
    if (m.libIsSimd) {
      parts.push(`${m.libBitExact}/${m.n} SIMD==safe`);
    }
  } else {
    if (m.bitExact > 0) parts.push(`${m.bitExact}/${m.n} bit-exact`);
    if (m.withinTol > 0) parts.push(`${m.withinTol}/${m.n} within_tol`);
    if (m.verified > 0) parts.push(`${m.verified}/${m.n} verified`);
  }
  return { text, title: parts.join(" · ") || text };
}

function buildWinLossMatrix(matchups) {
  const rows = matchups.map((m) => {
    const parity = formatMatchupParity(m);
    return el(
      "tr",
      null,
      el("td", null, makePill(sotaCatShort(m.category), "accent")),
      el(
        "td",
        null,
        el("a", { href: m.href, text: `${m.libLabel} vs ${m.oppLabel}` })
      ),
      el("td", null, el("span", { className: "q-badge", text: m.methodology })),
      el("td", { className: "num mono", text: fmtInt(m.n) }),
      el("td", null, makeWlBar(m)),
      el("td", { className: "num" }, el("span", { className: `speedup-val mono ${speedupClass(m.geomean)}`, text: fmtSpeedup(m.geomean) })),
      el("td", { className: "num mono", text: fmtSpeedup(m.median) }),
      el("td", { className: "num mono muted", text: `${fmtSpeedup(m.min)} – ${fmtSpeedup(m.max)}` }),
      el("td", { className: "mono muted parity-cell", title: parity.title, text: parity.text })
    );
  });
  return el(
    "section",
    { "aria-labelledby": "wl-matrix-heading" },
    el(
      "div",
      { className: "section-header" },
      el("h2", { id: "wl-matrix-heading", text: "Head-to-Head Win / Loss Matrix" }),
      el("span", { className: "muted", text: "Speedup = opponent median / libimg median (>1.02× win, ±2% tie, <0.98× loss)" })
    ),
    el(
      "div",
      { className: "table-wrap" },
      el(
        "table",
        { id: "sota-winloss-table", className: "sota-table-compact" },
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            el("th", { text: "Category" }),
            el("th", { text: "Matchup" }),
            el("th", { text: "Methodology" }),
            el("th", { className: "num", text: "Paired" }),
            el("th", { text: "Win / Tie / Loss" }),
            el("th", { className: "num", text: "Geomean" }),
            el("th", { className: "num", text: "Median" }),
            el("th", { className: "num", text: "Range" }),
            el("th", { text: "Parity" })
          )
        ),
        el(
          "tbody",
          null,
          rows.length
            ? rows
            : el("tr", null, el("td", { colSpan: "9", className: "empty-state", text: "No paired SOTA matchups in this run." }))
        )
      )
    )
  );
}

// --- Inline SVG 1: Log-scale Diverging Speedup Distribution ---
function renderSpeedupBarsSvg(matchup) {
  if (!matchup || !matchup.pairs.length) {
    return el("div", { className: "empty-state", text: "No paired speedup data available." });
  }
  const pairs = matchup.pairs.slice(0, 40);
  const W = 640;
  const hasV8Tag = pairs.some((p) => String(p.workload_id || "").startsWith("v8_rustc_"));
  const padL = hasV8Tag ? 206 : 178;
  const padR = 58;
  const padT = 26;
  const padB = 28;
  const rowH = pairs.length > 24 ? 13 : 18;
  const H = padT + padB + pairs.length * rowH;
  const plotW = W - padL - padR;

  let maxAbsLog = Math.log10(2);
  for (const p of pairs) {
    maxAbsLog = Math.max(maxAbsLog, Math.abs(Math.log10(Math.max(0.05, Math.min(50, p.ratio)))));
  }
  maxAbsLog = Math.min(Math.log10(50), maxAbsLog * 1.08);
  const xOf = (ratio) => {
    const lv = Math.max(-maxAbsLog, Math.min(maxAbsLog, Math.log10(Math.max(1e-3, ratio))));
    return padL + ((lv + maxAbsLog) / (2 * maxAbsLog)) * plotW;
  };
  const x1 = xOf(1.0);

  const svg = svgEl("svg", {
    class: "sota-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": `Speedup distribution for ${matchup.label}`,
  });

  const tickVals = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32].filter(
    (t) => Math.abs(Math.log10(t)) <= maxAbsLog * 0.99
  );
  for (const t of tickVals) {
    const tx = xOf(t);
    svg.appendChild(svgEl("line", {
      x1: tx.toFixed(1),
      y1: padT,
      x2: tx.toFixed(1),
      y2: H - padB,
      stroke: t === 1 ? "var(--fg)" : "var(--chart-grid)",
      "stroke-width": t === 1 ? "1.2" : "1",
    }));
    svg.appendChild(svgEl("text", {
      x: tx.toFixed(1),
      y: H - 10,
      "text-anchor": "middle",
      "font-size": "9.5",
      class: "svg-mono",
      fill: t === 1 ? "var(--fg)" : "var(--muted)",
    }, `${t}×`));
  }

  pairs.forEach((p, i) => {
    const y = padT + i * rowH;
    const xr = xOf(p.ratio);
    const bx = Math.min(x1, xr);
    const bw = Math.max(1.5, Math.abs(xr - x1));
    const fill = p.ratio > 1.02 ? "var(--pass)" : (p.ratio < 0.98 ? "var(--warn)" : "var(--chart-axis)");
    const baseLbl = shortInputLabel(p.input_id);
    const wlStr = String(p.workload_id || "");
    const tcTag = wlStr.startsWith("v8_rustc_") ? ` · ${wlStr.slice(9).replace(/\.0$/, "")}` : "";
    const maxLen = hasV8Tag ? 32 : 26;
    const rawLbl = `${baseLbl}${tcTag}`;
    const lbl = rawLbl.length > maxLen ? `${rawLbl.slice(0, maxLen - 1)}…` : rawLbl;
    const g = svgEl("g");
    g.appendChild(svgEl("title", null, `${p.input_id} [${wlStr}]: ${p.lib.engine_label} ${fmtLatencyNs(p.lib.median_ns)} vs ${p.opp.engine_label} ${fmtLatencyNs(p.opp.median_ns)} (${fmtSpeedup(p.ratio)})`));
    g.appendChild(svgEl("text", {
      x: padL - 6,
      y: (y + rowH * 0.72).toFixed(1),
      "text-anchor": "end",
      "font-size": pairs.length > 24 ? "8.5" : "9.5",
      class: "svg-mono",
      fill: "var(--fg)",
    }, lbl));
    g.appendChild(svgEl("rect", {
      x: bx.toFixed(1),
      y: (y + 2).toFixed(1),
      width: bw.toFixed(1),
      height: Math.max(4, rowH - 4),
      rx: "2",
      fill,
      opacity: "0.88",
    }));
    g.appendChild(svgEl("text", {
      x: (W - padR + 6).toFixed(1),
      y: (y + rowH * 0.72).toFixed(1),
      "text-anchor": "start",
      "font-size": pairs.length > 24 ? "8.5" : "9.5",
      class: "svg-mono",
      fill,
    }, fmtSpeedup(p.ratio)));
    svg.appendChild(g);
  });

  if (Number.isFinite(matchup.geomean)) {
    const xg = xOf(matchup.geomean);
    svg.appendChild(svgEl("line", {
      x1: xg.toFixed(1),
      y1: padT - 4,
      x2: xg.toFixed(1),
      y2: H - padB,
      stroke: "var(--accent)",
      "stroke-width": "1.5",
      "stroke-dasharray": "4 3",
    }));
    svg.appendChild(svgEl("text", {
      x: Math.max(padL + 38, Math.min(W - padR - 38, xg)).toFixed(1),
      y: 14,
      "text-anchor": "middle",
      "font-size": "10",
      "font-weight": "700",
      class: "svg-mono",
      fill: "var(--accent-fg)",
    }, `geomean ${fmtSpeedup(matchup.geomean)}`));
  }

  return svg;
}

function buildSpeedupChartCard(matchups) {
  const defaultM =
    matchups.find((m) => m.id.startsWith("raw-simd1-vs-libraw")) ||
    matchups.find((m) => m.id === "codecs-vs-hostc") ||
    matchups[0] ||
    null;
  const wrap = el("div", { className: "sota-svg-wrap" });
  const sub = el("p", { className: "sota-chart-sub" });
  const select = el(
    "select",
    { className: "sota-select", id: "sota-speedup-select", "aria-label": "Select speedup matchup" },
    matchups.map((m) =>
      el("option", { value: m.id, selected: defaultM && m.id === defaultM.id, text: `${m.label} (n=${m.n})` })
    )
  );
  const update = () => {
    const m = matchups.find((x) => x.id === select.value) || defaultM;
    sub.textContent = m
      ? `${m.wins}W / ${m.ties}T / ${m.losses}L · ${m.methodology} · log scale (right of 1× = libimg faster)`
      : "No paired matchups available";
    wrap.replaceChildren(renderSpeedupBarsSvg(m));
  };
  select.addEventListener("change", update);
  update();

  return el(
    "section",
    { className: "sota-chart-card", id: "chart-speedup-dist" },
    el(
      "div",
      { className: "sota-chart-head" },
      el("div", null, el("h3", { className: "sota-chart-title", text: "Speedup Distribution" }), sub),
      el("div", { className: "sota-chart-controls" }, select)
    ),
    wrap,
    el(
      "div",
      { className: "sota-legend" },
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch swatch-pass" }), "libimg faster (>1.02×)"),
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch swatch-warn" }), "reference faster (<0.98×)"),
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch swatch-accent" }), "geomean")
    )
  );
}

// --- Inline SVG 2: Color-Science Quality-vs-Speed Pareto Scatter ---
const PARETO_PRESETS = [
  { id: "bayer_psnr", label: "Bayer 512 · PSNR (dB ↑)", workload: "demosaic_bayer_512", metric: "psnr_db", higherBetter: true, unit: "dB" },
  { id: "bayer_stripe", label: "Bayer 512 · Stripe PSNR (dB ↑)", workload: "demosaic_bayer_512", metric: "stripe_psnr_db", higherBetter: true, unit: "dB" },
  { id: "bayer_fc", label: "Bayer 512 · False Color RMS (↓)", workload: "demosaic_bayer_512", metric: "fc_rms", higherBetter: false, unit: "" },
  { id: "xtrans_psnr", label: "X-Trans 516 · PSNR (dB ↑)", workload: "demosaic_xtrans_516", metric: "psnr_db", higherBetter: true, unit: "dB" },
  { id: "xtrans_fc", label: "X-Trans 516 · False Color RMS (↓)", workload: "demosaic_xtrans_516", metric: "fc_rms", higherBetter: false, unit: "" },
  { id: "cc24_de00", label: "CC24 DCP · ΔE00 Mean (↓)", workload: "cc24_dcp", metric: "de00_mean", higherBetter: false, unit: "ΔE" },
  { id: "hl_rmse", label: "Highlights (warm) · HL RMSE (↓)", workload: "highlight_recovery", input: "synth_hl_warm_128", metric: "hl_rmse", higherBetter: false, unit: "" },
  { id: "hl_neutral", label: "Highlights (neutral) · HL RMSE (↓)", workload: "highlight_recovery", input: "synth_hl_neutral_256", metric: "hl_rmse", higherBetter: false, unit: "" },
];

let paretoMeasureCtx = null;
function measureParetoLabelWidth(text, fontPx = 8.5) {
  if (paretoMeasureCtx === null && typeof document !== "undefined") {
    try {
      const c = document.createElement("canvas");
      paretoMeasureCtx = c.getContext ? c.getContext("2d") : false;
    } catch (_err) {
      paretoMeasureCtx = false;
    }
  }
  if (paretoMeasureCtx) {
    paretoMeasureCtx.font = `${fontPx}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
    const w = paretoMeasureCtx.measureText(text).width;
    if (Number.isFinite(w) && w > 0) return w + 6;
  }
  return text.length * (fontPx * 0.64) + 6;
}

function rectOverlapArea(a, b) {
  const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return ox > 0 && oy > 0 ? ox * oy : 0;
}

function placeParetoLabels(items, markers, bounds) {
  const clampBox = (x, y, w, h) => ({
    x: Math.min(Math.max(bounds.minX, x), Math.max(bounds.minX, bounds.maxX - w)),
    y: Math.min(Math.max(bounds.minY, y), Math.max(bounds.minY, bounds.maxY - h)),
    w,
    h,
  });
  const distSqToBox = (cx, cy, b) => {
    const nx = Math.max(b.x, Math.min(cx, b.x + b.w));
    const ny = Math.max(b.y, Math.min(cy, b.y + b.h));
    return (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy);
  };
  const radii = [9, 15, 22, 30, 40, 52, 66, 82, 100, 120, 145];
  // 4 primary quadrants (NE, NW, SE, SW) plus cardinal & intermediate offsets.
  const dirs = [
    [1, -1], [-1, -1], [1, 1], [-1, 1],
    [1, 0], [-1, 0], [0, -1], [0, 1],
    [1, -0.45], [-1, -0.45], [1, 0.45], [-1, 0.45],
    [0.45, -1], [-0.45, -1], [0.45, 1], [-0.45, 1],
  ];
  const pickBest = (it, others, skipIdx = -1) => {
    let best = null;
    let bestScore = Infinity;
    for (const d of radii) {
      for (const [dx, dy] of dirs) {
        const rawX = dx > 0.2 ? it.cx + d * dx : (dx < -0.2 ? it.cx + d * dx - it.w : it.cx - it.w / 2);
        const rawY = dy > 0.2 ? it.cy + d * dy : (dy < -0.2 ? it.cy + d * dy - it.h : it.cy - it.h / 2);
        const b = clampBox(rawX, rawY, it.w, it.h);
        let ov = 0;
        let hits = 0;
        for (const m of markers) {
          const area = rectOverlapArea(b, m);
          if (area > 0) { ov += area; hits += 1; }
        }
        for (let j = 0; j < others.length; j += 1) {
          if (j === skipIdx) continue;
          const area = rectOverlapArea(b, others[j]);
          if (area > 0) { ov += area; hits += 1; }
        }
        const score = hits * 1e6 + ov * 1e4 + distSqToBox(it.cx, it.cy, b);
        if (score < bestScore) {
          bestScore = score;
          best = b;
        }
      }
      if (bestScore < 1e6) break;
    }
    return best || clampBox(it.cx + 9, it.cy - it.h - 4, it.w, it.h);
  };

  // Pass 1: greedy 4-quadrant candidate placement avoiding all markers & prior labels.
  const boxes = [];
  for (const it of items) {
    boxes.push(pickBest(it, boxes));
  }

  // Pass 2: iterative 2D bounding-box repulsion (label-label and label-marker).
  for (let iter = 0; iter < 120; iter += 1) {
    let moved = false;
    for (let i = 0; i < boxes.length; i += 1) {
      const a = boxes[i];
      for (const m of markers) {
        const ox = Math.min(a.x + a.w, m.x + m.w) - Math.max(a.x, m.x);
        const oy = Math.min(a.y + a.h, m.y + m.h) - Math.max(a.y, m.y);
        if (ox > 0 && oy > 0) {
          moved = true;
          if (oy <= ox) {
            a.y += (a.y + a.h / 2 < m.y + m.h / 2 ? -1 : 1) * (oy + 1);
          } else {
            a.x += (a.x + a.w / 2 < m.x + m.w / 2 ? -1 : 1) * (ox + 1);
          }
          const c = clampBox(a.x, a.y, a.w, a.h);
          a.x = c.x;
          a.y = c.y;
        }
      }
      for (let j = i + 1; j < boxes.length; j += 1) {
        const b = boxes[j];
        const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
        const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        if (ox > 0 && oy > 0) {
          moved = true;
          if (oy <= ox) {
            const s = a.y + a.h / 2 <= b.y + b.h / 2 ? -1 : 1;
            const push = oy / 2 + 0.75;
            a.y += s * push;
            b.y -= s * push;
          } else {
            const s = a.x + a.w / 2 <= b.x + b.w / 2 ? -1 : 1;
            const push = ox / 2 + 0.75;
            a.x += s * push;
            b.x -= s * push;
          }
          const ca = clampBox(a.x, a.y, a.w, a.h);
          a.x = ca.x;
          a.y = ca.y;
          const cb = clampBox(b.x, b.y, b.w, b.h);
          b.x = cb.x;
          b.y = cb.y;
        }
      }
    }
    if (!moved) break;
  }

  // Pass 3: relocate any label still colliding after boundary clamping.
  for (let pass = 0; pass < 3; pass += 1) {
    let anyHit = false;
    for (let i = 0; i < boxes.length; i += 1) {
      const a = boxes[i];
      const hit = markers.some((m) => rectOverlapArea(a, m) > 0) ||
        boxes.some((b, j) => j !== i && rectOverlapArea(a, b) > 0);
      if (hit) {
        anyHit = true;
        boxes[i] = pickBest(items[i], boxes, i);
      }
    }
    if (!anyHit) break;
  }
  return boxes;
}

function renderColorParetoSvg(rows, preset) {
  const pts = rows
    .filter((r) => {
      if (r.category !== "color_science" || r.workload_id !== preset.workload) return false;
      if (preset.input && r.input_id !== preset.input) return false;
      const y = r[preset.metric];
      const x = Number(r.src_mp_s);
      return y !== null && y !== undefined && Number.isFinite(Number(y)) && Number.isFinite(x) && x > 0;
    })
    .map((r) => ({ r, x: Number(r.src_mp_s), y: Number(r[preset.metric]) }));

  if (!pts.length) {
    return el("div", { className: "empty-state", text: `No ${preset.label} points recorded.` });
  }

  const W = 640;
  const H = 340;
  const padL = 62;
  const padR = 26;
  const padT = 26;
  const padB = 44;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const lxVals = pts.map((p) => Math.log10(p.x));
  let lxMin = Math.min(...lxVals);
  let lxMax = Math.max(...lxVals);
  if (lxMax - lxMin < 0.25) { lxMin -= 0.2; lxMax += 0.2; }
  const lxPad = (lxMax - lxMin) * 0.1;
  lxMin -= lxPad;
  lxMax += lxPad;

  const yVals = pts.map((p) => p.y);
  const rawYMin = Math.min(...yVals);
  const nonNegY = !preset.higherBetter && rawYMin >= 0;
  let yMin = rawYMin;
  let yMax = Math.max(...yVals);
  if (yMax - yMin < 1e-6) { yMin -= 0.5; yMax += 0.5; }
  const yPad = (yMax - yMin) * 0.14;
  yMin -= yPad;
  yMax += yPad;
  if (nonNegY && yMin < 0) {
    yMin = 0;
  }

  const xOf = (x) => padL + ((Math.log10(x) - lxMin) / (lxMax - lxMin)) * plotW;
  const yOf = (y) => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  const svg = svgEl("svg", {
    class: "sota-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": `Color science Pareto scatter: ${preset.label}`,
  });

  // Gridlines
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + ((yMax - yMin) * i) / 4;
    const py = yOf(yv);
    svg.appendChild(svgEl("line", { x1: padL, y1: py.toFixed(1), x2: W - padR, y2: py.toFixed(1), stroke: "var(--chart-grid)" }));
    const ySpan = Math.abs(yMax - yMin);
    const yDec = ySpan < 0.2 ? 3 : (ySpan < 1 ? 2 : 1);
    const lbl = (Math.abs(yv) < 0.5 * Math.pow(10, -yDec) ? 0 : yv).toFixed(yDec);
    svg.appendChild(svgEl("text", { x: padL - 6, y: (py + 3).toFixed(1), "text-anchor": "end", "font-size": "9.5", class: "svg-mono", fill: "var(--muted)" }, lbl));
  }
  const xTicks = [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000].filter(
    (t) => Math.log10(t) >= lxMin && Math.log10(t) <= lxMax
  );
  for (const t of xTicks) {
    const px = xOf(t);
    svg.appendChild(svgEl("line", { x1: px.toFixed(1), y1: padT, x2: px.toFixed(1), y2: H - padB, stroke: "var(--chart-grid)" }));
    svg.appendChild(svgEl("text", { x: px.toFixed(1), y: H - padB + 14, "text-anchor": "middle", "font-size": "9.5", class: "svg-mono", fill: "var(--muted)" }, `${t}`));
  }
  svg.appendChild(svgEl("line", { x1: padL, y1: H - padB, x2: W - padR, y2: H - padB, stroke: "var(--chart-axis)" }));
  svg.appendChild(svgEl("line", { x1: padL, y1: padT, x2: padL, y2: H - padB, stroke: "var(--chart-axis)" }));
  svg.appendChild(svgEl("text", { x: padL + plotW / 2, y: H - 8, "text-anchor": "middle", "font-size": "10", fill: "var(--muted)" }, "Throughput (MP/s, log scale — right is faster)"));

  // Pareto frontier (maximize x, maximize or minimize y)
  const frontier = pts
    .filter((a) => !pts.some((b) => {
      const betterX = b.x >= a.x;
      const betterY = preset.higherBetter ? b.y >= a.y : b.y <= a.y;
      const strict = b.x > a.x || (preset.higherBetter ? b.y > a.y : b.y < a.y);
      return betterX && betterY && strict;
    }))
    .sort((a, b) => a.x - b.x);
  if (frontier.length >= 2) {
    svg.appendChild(svgEl("polyline", {
      fill: "none",
      stroke: "var(--accent)",
      "stroke-width": "1.6",
      "stroke-dasharray": "5 3",
      points: frontier.map((p) => `${xOf(p.x).toFixed(1)},${yOf(p.y).toFixed(1)}`).join(" "),
    }));
  }

  // 4-quadrant 2D bounding-box repulsion + leader lines + hover tooltips
  const frame = el("div", { className: "svg-frame sota-pareto-frame" });
  const tooltip = el("div", { className: "chart-tooltip", hidden: true });
  frame.appendChild(tooltip);

  const frontierSet = new Set(frontier);
  const sortedPts = [...pts].sort((a, b) => yOf(a.y) - yOf(b.y) || xOf(a.x) - xOf(b.x));
  const labelH = 12.5;
  const items = sortedPts.map((p) => {
    const cx = xOf(p.x);
    const cy = yOf(p.y);
    const isLib = p.r.is_libimg;
    const isRt = p.r.engine_id.startsWith("rawtherapee");
    const rawLbl = `${p.r.engine_label.replace(/^libimg\s+/, "")}${p.r.threads > 1 ? ` ${p.r.threads}T` : ""}`;
    const text = rawLbl.length > 22 ? `${rawLbl.slice(0, 21)}…` : rawLbl;
    const markerR = isLib ? 7.2 : (isRt ? 6.8 : 9.0);
    return {
      p,
      cx,
      cy,
      isLib,
      isRt,
      markerR,
      text,
      w: measureParetoLabelWidth(text, 8.5),
      h: labelH,
    };
  });
  const markerBoxes = items.map((it) => ({
    x: it.cx - it.markerR - 2,
    y: it.cy - it.markerR - 2,
    w: (it.markerR + 2) * 2,
    h: (it.markerR + 2) * 2,
  }));
  const labelBoxes = placeParetoLabels(items, markerBoxes, {
    minX: padL + 3,
    maxX: W - 4,
    minY: 4,
    maxY: H - padB - 3,
  });

  const leaderLayer = svgEl("g", { class: "pareto-leaders" });
  const markerLayer = svgEl("g", { class: "pareto-markers" });
  const labelLayer = svgEl("g", { class: "pareto-labels" });

  items.forEach((it, idx) => {
    const { p, cx, cy, isLib, isRt, text } = it;
    const box = labelBoxes[idx];
    const color = isLib
      ? (p.r.unsafe_tier === "isolated_simd_asm" ? "var(--tier-simd)" : "var(--tier-safe)")
      : (isRt ? "var(--warn)" : "var(--tier-ipc)");
    const yStr = Math.abs(yMax - yMin) < 0.2 ? p.y.toFixed(4) : p.y.toFixed(2);
    const unitSuffix = preset.unit ? ` ${preset.unit}` : "";
    const tipTitle = `${p.r.engine_label} (${p.r.threads}T, ${p.r.input_id}): ${yStr}${unitSuffix} @ ${p.x.toFixed(2)} MP/s (${fmtLatencyNs(p.r.median_ns)})`;

    const showTip = (evt) => {
      tooltip.replaceChildren(
        el("div", { className: "chart-tooltip-title", text: `${p.r.engine_label} (${p.r.threads}T)` }),
        el("div", { className: "chart-tooltip-line", text: `${preset.label}: ${yStr}${unitSuffix}` }),
        el("div", { className: "chart-tooltip-line", text: `Throughput: ${p.x.toFixed(2)} MP/s · ${fmtLatencyNs(p.r.median_ns)}` }),
        el("div", {
          className: "chart-tooltip-line",
          text: `${p.r.input_id}${frontierSet.has(p) ? " · Pareto frontier" : ""}`,
        })
      );
      tooltip.hidden = false;
      const rect = frame.getBoundingClientRect();
      const relX = evt.clientX - rect.left + frame.scrollLeft;
      const relY = evt.clientY - rect.top;
      const left = Math.min(Math.max(8, relX + 12), Math.max(8, frame.scrollLeft + rect.width - 260));
      const top = Math.max(8, relY - 72);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    };
    const hideTip = () => {
      tooltip.hidden = true;
    };

    const nx = Math.max(box.x + 2, Math.min(cx, box.x + box.w - 2));
    const ny = Math.max(box.y + 1, Math.min(cy, box.y + box.h - 1));
    const dist = Math.hypot(nx - cx, ny - cy);
    if (dist > 11) {
      const startR = Math.min(dist - 1, isLib ? 5.6 : (isRt ? 5.4 : 6.8));
      const sx = cx + ((nx - cx) / dist) * startR;
      const sy = cy + ((ny - cy) / dist) * startR;
      leaderLayer.appendChild(svgEl("line", {
        x1: sx.toFixed(1),
        y1: sy.toFixed(1),
        x2: nx.toFixed(1),
        y2: ny.toFixed(1),
        stroke: "var(--chart-axis)",
        "stroke-width": "0.85",
        "stroke-opacity": "0.75",
        class: "pareto-leader",
      }));
    }

    const marker = isLib
      ? svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "5.2",
          fill: color,
          stroke: "var(--card)",
          "stroke-width": "1.3",
          class: "pareto-marker svg-clickable",
        }, svgEl("title", null, tipTitle))
      : svgEl("rect", {
          x: (cx - 4.8).toFixed(1),
          y: (cy - 4.8).toFixed(1),
          width: "9.6",
          height: "9.6",
          rx: "1.5",
          fill: color,
          stroke: "var(--card)",
          "stroke-width": "1.2",
          transform: isRt ? null : `rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})`,
          class: "pareto-marker svg-clickable",
        }, svgEl("title", null, tipTitle));
    marker.addEventListener("mouseenter", showTip);
    marker.addEventListener("mousemove", showTip);
    marker.addEventListener("mouseleave", hideTip);
    markerLayer.appendChild(marker);

    const lblEl = svgEl("text", {
      x: (box.x + 3).toFixed(1),
      y: (box.y + 9.2).toFixed(1),
      "text-anchor": "start",
      "font-size": "8.5",
      fill: "var(--fg)",
      class: "pareto-label svg-clickable",
    }, text);
    lblEl.addEventListener("mouseenter", showTip);
    lblEl.addEventListener("mousemove", showTip);
    lblEl.addEventListener("mouseleave", hideTip);
    labelLayer.appendChild(lblEl);
  });

  svg.appendChild(leaderLayer);
  svg.appendChild(markerLayer);
  svg.appendChild(labelLayer);
  frame.appendChild(svg);
  return frame;
}

function buildColorParetoCard(rows, idSuffix = "ov") {
  const avail = PARETO_PRESETS.filter((pr) =>
    rows.some((r) => r.category === "color_science" && r.workload_id === pr.workload && r[pr.metric] !== null && r[pr.metric] !== undefined)
  );
  const list = avail.length ? avail : PARETO_PRESETS.slice(0, 1);
  const wrap = el("div", { className: "sota-svg-wrap" });
  const select = el(
    "select",
    { className: "sota-select", id: `sota-pareto-select-${idSuffix}`, "aria-label": "Select color science Pareto chart" },
    list.map((pr) => el("option", { value: pr.id, text: pr.label }))
  );
  const update = () => {
    const pr = list.find((x) => x.id === select.value) || list[0];
    wrap.replaceChildren(renderColorParetoSvg(rows, pr));
  };
  select.addEventListener("change", update);
  update();

  return el(
    "section",
    { className: "sota-chart-card", id: `chart-color-pareto-${idSuffix}` },
    el(
      "div",
      { className: "sota-chart-head" },
      el(
        "div",
        null,
        el("h3", { className: "sota-chart-title", text: "Color-Science Quality vs Speed (Pareto)" }),
        el("p", { className: "sota-chart-sub", text: "Dashed line = non-dominated frontier · external tools are black-box CLI" })
      ),
      el("div", { className: "sota-chart-controls" }, select)
    ),
    wrap,
    el(
      "div",
      { className: "sota-legend" },
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch is-dot swatch-safe" }), "libimg safe"),
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch is-dot swatch-simd" }), "libimg SIMD"),
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch swatch-warn" }), "RawTherapee"),
      el("span", { className: "sota-legend-item" }, el("span", { className: "sota-swatch swatch-ipc" }), "darktable")
    )
  );
}

// --- Inline SVG 3: WASM Brotli-9 Size vs Budget Caps ---
function renderWasmCapsSvg(rows) {
  if (!rows.length) {
    return el("div", { className: "empty-state", text: "No WASM bundle telemetry recorded." });
  }
  const W = 640;
  const padL = 190;
  const padR = 112;
  const padT = 18;
  const padB = 28;
  const rowH = 26;
  const H = padT + padB + rows.length * rowH;
  const plotW = W - padL - padR;
  const maxBytes = Math.max(
    1024,
    ...rows.map((r) => Math.max(Number(r.wasm_brotli_bytes) || 0, Number(r.wasm_cap_bytes) || 0))
  ) * 1.08;
  const xOf = (b) => padL + (b / maxBytes) * plotW;

  const svg = svgEl("svg", {
    class: "sota-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "WASM Brotli-9 bundle sizes versus budget caps",
  });

  for (let i = 0; i <= 4; i++) {
    const bv = (maxBytes * i) / 4;
    const tx = xOf(bv);
    svg.appendChild(svgEl("line", { x1: tx.toFixed(1), y1: padT, x2: tx.toFixed(1), y2: H - padB, stroke: "var(--chart-grid)" }));
    svg.appendChild(svgEl("text", { x: tx.toFixed(1), y: H - 10, "text-anchor": "middle", "font-size": "9.5", class: "svg-mono", fill: "var(--muted)" }, `${Math.round(bv / 1024)} KiB`));
  }

  rows.forEach((r, i) => {
    const y = padT + i * rowH;
    const br = Number(r.wasm_brotli_bytes) || 0;
    const cap = Number(r.wasm_cap_bytes) || 0;
    const ok = !cap || br <= cap;
    const pct = cap ? (br / cap) * 100 : null;
    const g = svgEl("g");
    g.appendChild(svgEl("title", null, `${r.input_id} (${r.engine_label}): br9 ${fmtBytes(br)}, raw ${fmtBytes(r.wasm_raw_bytes)}${cap ? `, cap ${fmtBytes(cap)} (${pct.toFixed(1)}%)` : ""}`));
    const lbl = `${r.input_id}`;
    g.appendChild(svgEl("text", {
      x: padL - 8,
      y: (y + 16).toFixed(1),
      "text-anchor": "end",
      "font-size": "9.5",
      class: "svg-mono",
      fill: "var(--fg)",
    }, lbl.length > 28 ? `${lbl.slice(0, 27)}…` : lbl));
    if (cap > 0) {
      g.appendChild(svgEl("rect", {
        x: padL,
        y: y + 5,
        width: Math.max(1, xOf(cap) - padL).toFixed(1),
        height: 15,
        rx: "3",
        fill: "var(--bg-soft)",
        stroke: "var(--border-soft)",
      }));
    }
    g.appendChild(svgEl("rect", {
      x: padL,
      y: y + 5,
      width: Math.max(2, xOf(br) - padL).toFixed(1),
      height: 15,
      rx: "3",
      fill: ok ? (pct !== null && pct > 90 ? "var(--accent)" : "var(--pass)") : "var(--fail)",
      opacity: "0.9",
    }));
    if (cap > 0) {
      const xc = xOf(cap);
      g.appendChild(svgEl("line", {
        x1: xc.toFixed(1),
        y1: y + 2,
        x2: xc.toFixed(1),
        y2: y + 23,
        stroke: "var(--fail)",
        "stroke-width": "1.8",
      }));
    }
    const rightTxt = pct !== null ? `${(br / 1024).toFixed(1)} KiB (${pct.toFixed(0)}%)` : fmtBytes(br);
    g.appendChild(svgEl("text", {
      x: W - padR + 6,
      y: (y + 16).toFixed(1),
      "font-size": "9.2",
      class: "svg-mono",
      fill: ok ? "var(--fg)" : "var(--fail)",
    }, rightTxt));
    svg.appendChild(g);
  });

  return svg;
}

function buildWasmCapsCard(rows, idSuffix = "ov") {
  const wb = rows.filter((r) => r.category === "wasm_bundle");
  const engines = [...new Set(wb.map((r) => r.engine_id))].sort();
  const wrap = el("div", { className: "sota-svg-wrap" });
  const select = el(
    "select",
    { className: "sota-select", id: `sota-wasm-select-${idSuffix}`, "aria-label": "Filter WASM toolchain" },
    [
      ...engines.map((e) => el("option", { value: e, text: wb.find((r) => r.engine_id === e)?.engine_label || e })),
      el("option", { value: "__all__", text: "All toolchains" }),
    ]
  );
  const update = () => {
    const filtered = select.value === "__all__" || !engines.length ? wb : wb.filter((r) => r.engine_id === select.value);
    wrap.replaceChildren(renderWasmCapsSvg(filtered));
  };
  select.addEventListener("change", update);
  update();

  return el(
    "section",
    { className: "sota-chart-card", id: `chart-wasm-caps-${idSuffix}` },
    el(
      "div",
      { className: "sota-chart-head" },
      el(
        "div",
        null,
        el("h3", { className: "sota-chart-title", text: "WASM Brotli-9 Size vs Budget Caps" }),
        el("p", { className: "sota-chart-sub", text: "Red vertical tick marks hard Brotli-9 size cap per profile" })
      ),
      engines.length > 1 ? el("div", { className: "sota-chart-controls" }, select) : null
    ),
    wrap
  );
}

// --- Inline SVG 4: Longitudinal Commit Regression Trends ---
function renderLongitudinalSvg(points) {
  if (!points.length) {
    return el("div", { className: "empty-state", text: "No longitudinal commit history for this series." });
  }
  const W = 640;
  const H = 290;
  const padL = 62;
  const padR = 22;
  const padT = 22;
  const padB = 48;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const vals = points.map((p) => p.mp_s);
  const yMax = Math.max(...vals, 1e-3) * 1.15;
  const yMin = 0;
  const xOf = (i) => (points.length === 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW);
  const yOf = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  const svg = svgEl("svg", {
    class: "sota-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Longitudinal throughput across commits",
  });

  for (let i = 0; i <= 4; i++) {
    const yv = (yMax * i) / 4;
    const py = yOf(yv);
    svg.appendChild(svgEl("line", { x1: padL, y1: py.toFixed(1), x2: W - padR, y2: py.toFixed(1), stroke: "var(--chart-grid)" }));
    svg.appendChild(svgEl("text", { x: padL - 6, y: (py + 3).toFixed(1), "text-anchor": "end", "font-size": "9.5", class: "svg-mono", fill: "var(--muted)" }, fmtAxisTick(yv)));
  }
  svg.appendChild(svgEl("line", { x1: padL, y1: H - padB, x2: W - padR, y2: H - padB, stroke: "var(--chart-axis)" }));

  if (points.length >= 2) {
    const linePts = points.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.mp_s).toFixed(1)}`).join(" ");
    const areaPts = `${xOf(0).toFixed(1)},${(H - padB).toFixed(1)} ${linePts} ${xOf(points.length - 1).toFixed(1)},${(H - padB).toFixed(1)}`;
    svg.appendChild(svgEl("polygon", { points: areaPts, fill: "var(--accent)", opacity: "0.10" }));
    svg.appendChild(svgEl("polyline", { points: linePts, fill: "none", stroke: "var(--accent)", "stroke-width": "2" }));
  }

  const labelStep = Math.max(1, Math.ceil(points.length / 8));
  points.forEach((p, i) => {
    const cx = xOf(i);
    const cy = yOf(p.mp_s);
    const g = svgEl("g");
    g.appendChild(svgEl("title", null, `${shortSha(p.git_sha, 10)} (${p.date}): ${p.mp_s.toFixed(2)} MP/s · median ${fmtLatencyNs(p.median_ns)} · ${p.run_id}`));
    g.appendChild(svgEl("circle", {
      cx: cx.toFixed(1),
      cy: cy.toFixed(1),
      r: i === points.length - 1 ? "4.6" : "3.2",
      fill: i === points.length - 1 ? "var(--pass)" : "var(--accent)",
      stroke: "var(--card)",
      "stroke-width": "1.2",
    }));
    if (i % labelStep === 0 || i === points.length - 1) {
      g.appendChild(svgEl("text", {
        x: cx.toFixed(1),
        y: H - padB + 14,
        "text-anchor": "end",
        "font-size": "8.5",
        class: "svg-mono",
        fill: "var(--muted)",
        transform: `rotate(-30 ${cx.toFixed(1)} ${H - padB + 14})`,
      }, shortSha(p.git_sha, 7)));
    }
    svg.appendChild(g);
  });

  return svg;
}

function buildLongitudinalTrendCard(payload) {
  let ranked;
  if (payload.regressionSeries.length === 0 && Array.isArray(payload.trendSeries)) {
    ranked = payload.trendSeries.map((s) => ({
      trialId: s.trial_id,
      isLib: Boolean(s.is_lib),
      binaryId: s.binary_id || "",
      points: Array.isArray(s.points) ? s.points : [],
    }));
  } else {
    const bySeries = new Map();
    for (const r of payload.regressionSeries) {
      if (!r.valid_for_ranking || !(Number(r.src_mp_s) > 0)) continue;
      const key = `${r.trial_id}`;
      const list = bySeries.get(key) || [];
      list.push(r);
      bySeries.set(key, list);
    }
    ranked = [...bySeries.entries()]
      .map(([trialId, list]) => {
        const commits = new Map();
        const sorted = [...list].sort((a, b) => String(a.trial_date_utc).localeCompare(String(b.trial_date_utc)));
        for (const r of sorted) {
          commits.set(r.git_sha, {
            git_sha: r.git_sha,
            date: String(r.trial_date_utc || "").slice(0, 10),
            mp_s: Number(r.src_mp_s),
            median_ns: Number(r.median_ns),
            run_id: r.run_id,
            binary_id: r.binary_id,
          });
        }
        const isLib = String(sorted[0]?.library_name || "").includes("libimg");
        return { trialId, isLib, binaryId: sorted[0]?.binary_id || "", points: [...commits.values()] };
      })
      .filter((s) => s.points.length >= 2)
      .sort((a, b) => (Number(b.isLib) - Number(a.isLib)) || (b.points.length - a.points.length) || a.trialId.localeCompare(b.trialId))
      .slice(0, 30);
  }

  const wrap = el("div", { className: "sota-svg-wrap" });
  const sub = el("p", { className: "sota-chart-sub" });
  const select = el(
    "select",
    { className: "sota-select", id: "sota-trend-select", "aria-label": "Select longitudinal trial series" },
    ranked.map((s) => el("option", { value: s.trialId, text: `${s.trialId} (${s.points.length} commits)` }))
  );
  const update = () => {
    const s = ranked.find((x) => x.trialId === select.value) || ranked[0];
    if (!s) {
      sub.textContent = "Requires ≥ 2 commits with ranked trials";
      wrap.replaceChildren(renderLongitudinalSvg([]));
      return;
    }
    const first = s.points[0];
    const last = s.points[s.points.length - 1];
    const ratio = first.mp_s > 0 ? last.mp_s / first.mp_s : 1;
    sub.textContent = `${s.binaryId} · ${s.points.length} commits · latest ${last.mp_s.toFixed(1)} MP/s (${fmtSpeedup(ratio)} vs first ${shortSha(first.git_sha, 7)})`;
    wrap.replaceChildren(renderLongitudinalSvg(s.points));
  };
  select.addEventListener("change", update);
  update();

  return el(
    "section",
    { className: "sota-chart-card", id: "chart-commit-trends" },
    el(
      "div",
      { className: "sota-chart-head" },
      el("div", null, el("h3", { className: "sota-chart-title", text: "Longitudinal Commit History (MP/s)" }), sub),
      ranked.length ? el("div", { className: "sota-chart-controls" }, select) : null
    ),
    wrap
  );
}

// --- Inline SVG 5: wgpu Peak VRAM vs Cap ---
function renderWgpuVramSvg(rows) {
  const wg = rows.filter((r) => r.category === "wgpu_tiled" && r.engine_id === "libimg-wgpu-tiled" && r.peak_vram_bytes);
  if (!wg.length) return el("div", { className: "empty-state", text: "No wgpu VRAM telemetry recorded." });
  const mapped = wg.map((r) => ({
    input_id: `${r.workload_id} (${r.width}×${r.height})`,
    engine_label: r.engine_label,
    wasm_brotli_bytes: r.peak_vram_bytes,
    wasm_raw_bytes: r.h2d_bytes || 0,
    wasm_cap_bytes: r.vram_cap_bytes || 0,
  }));
  // Reuse layout with MiB formatting, full workload labels, and % of cap
  const W = 680;
  const padL = 250;
  const padR = 148;
  const padT = 18;
  const padB = 28;
  const rowH = 26;
  const H = padT + padB + mapped.length * rowH;
  const plotW = W - padL - padR;
  const maxB = Math.max(1, ...mapped.map((m) => Math.max(m.wasm_brotli_bytes, m.wasm_cap_bytes))) * 1.08;
  const xOf = (b) => padL + (b / maxB) * plotW;
  const svg = svgEl("svg", { class: "sota-svg", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "wgpu peak VRAM versus tile budget cap" });
  for (let i = 0; i <= 4; i++) {
    const bv = (maxB * i) / 4;
    const tx = xOf(bv);
    svg.appendChild(svgEl("line", { x1: tx.toFixed(1), y1: padT, x2: tx.toFixed(1), y2: H - padB, stroke: "var(--chart-grid)" }));
    svg.appendChild(svgEl("text", { x: tx.toFixed(1), y: H - 10, "text-anchor": "middle", "font-size": "9.5", class: "svg-mono", fill: "var(--muted)" }, `${(bv / (1024 * 1024)).toFixed(0)} MiB`));
  }
  wg.forEach((r, i) => {
    const y = padT + i * rowH;
    const pk = Number(r.peak_vram_bytes);
    const cap = Number(r.vram_cap_bytes) || 0;
    const ok = !cap || pk <= cap;
    const lbl = `${r.workload_id} (${r.width}×${r.height})`;
    svg.appendChild(svgEl("text", { x: padL - 8, y: y + 16, "text-anchor": "end", "font-size": "9.2", class: "svg-mono", fill: "var(--fg)" }, svgEl("title", null, lbl), lbl.length > 44 ? `${lbl.slice(0, 43)}…` : lbl));
    if (cap) {
      svg.appendChild(svgEl("rect", { x: padL, y: y + 5, width: (xOf(cap) - padL).toFixed(1), height: 15, rx: "3", fill: "var(--bg-soft)", stroke: "var(--border-soft)" }));
    }
    svg.appendChild(svgEl("rect", { x: padL, y: y + 5, width: Math.max(2, xOf(pk) - padL).toFixed(1), height: 15, rx: "3", fill: ok ? "var(--tier-simd)" : "var(--fail)", opacity: "0.9" }));
    if (cap) {
      svg.appendChild(svgEl("line", { x1: xOf(cap).toFixed(1), y1: y + 2, x2: xOf(cap).toFixed(1), y2: y + 23, stroke: "var(--fail)", "stroke-width": "1.8" }));
    }
    const rightTxt = cap ? `${fmtMiB(pk)} MiB (${((pk / cap) * 100).toFixed(1)}%)` : `${fmtMiB(pk)} MiB`;
    svg.appendChild(svgEl("text", { x: W - padR + 6, y: y + 16, "font-size": "9.2", class: "svg-mono", fill: ok ? "var(--fg)" : "var(--fail)" }, rightTxt));
  });
  return svg;
}

// --- M27 Stateless Image AI & wgpu Tensor Compute Helpers ---
function isAiSotaRow(r) {
  return r.workload_id === "m27_ai_sota" || r.workload_id === "wgpu_m27_ai";
}

function parseAiNotes(notes) {
  const out = Object.create(null);
  if (!notes) return out;
  for (const raw of String(notes).split(";")) {
    const part = raw.trim();
    const eq = part.indexOf("=");
    if (eq > 0) {
      out[part.slice(0, eq).trim()] = part.slice(eq + 1).trim();
    }
  }
  return out;
}

function aiPeakLiveBytes(r, kv) {
  if (r.peak_vram_bytes !== null && r.peak_vram_bytes !== undefined) {
    return Number(r.peak_vram_bytes);
  }
  if (kv.peak_live_bytes !== undefined) {
    const n = Number(kv.peak_live_bytes);
    if (Number.isFinite(n) && n >= 0) return n;
  }
  return null;
}

function aiRefMap(aiRows) {
  const map = new Map();
  for (const r of aiRows) {
    if (r.parity_status === "reference" && isTimedRow(r)) {
      map.set(`${r.workload_id}|${r.input_id}`, Number(r.median_ns));
    }
  }
  return map;
}

function buildAiOverviewStrip(rows) {
  const aiRows = rows.filter(isAiSotaRow);
  if (!aiRows.length) return null;
  const find = (inp, eid) => aiRows.find((r) => r.input_id === inp && r.engine_id === eid);
  const wgpuSample = aiRows.find((r) => r.methodology === "wgpu_compute");
  const wgpuKv = parseAiNotes(wgpuSample?.notes);

  const cosSafe = find("cosine_topk_100000x512", "libimg-m27-ai-safe-1t");
  const cosSimd = find("cosine_topk_100000x512", "libimg-m27-ai-simd-1t");
  const cosMt = find("cosine_topk_100000x512", "libimg-m27-ai-simd-mt");
  const cosRatio = cosSafe && cosMt && isTimedRow(cosSafe) && isTimedRow(cosMt)
    ? Number(cosSafe.median_ns) / Number(cosMt.median_ns)
    : null;
  const cosSimdRatio = cosSafe && cosSimd && isTimedRow(cosSafe) && isTimedRow(cosSimd)
    ? Number(cosSafe.median_ns) / Number(cosSimd.median_ns)
    : null;

  const gCpu1 = find("graph_320x320_conv_dw_lin", "libimg-m27-ai-cpu-1t");
  const gCpuMt = find("graph_320x320_conv_dw_lin", "libimg-m27-ai-cpu-mt");
  const gCached = find("graph_320x320_conv_dw_lin", "libimg-m27-wgpu-steady-cached");
  const gCold = find("graph_320x320_conv_dw_lin", "libimg-m27-wgpu-cold-compile-upload");

  const clipMt = find("clip_text_image_e2e_l77_d128", "libimg-m27-ai-cpu-mt");
  const clipGpu = find("clip_text_image_e2e_l77_d128", "libimg-m27-wgpu-e2e");
  const bpe = find("clip_bpe_tokenize_1000", "libimg-m27-ai-cpu-1t");
  const bpeKv = parseAiNotes(bpe?.notes);

  const stF32Dec = find("safetensors_f32", "libimg-m27-ai-parse-decode-f32");
  const stF32Hdr = find("safetensors_f32", "libimg-m27-ai-parse-header");
  const umey = find("umeyama_align_112x112", "libimg-m27-ai-cpu-1t");
  const stDecKv = parseAiNotes(stF32Dec?.notes);
  const stHdrKv = parseAiNotes(stF32Hdr?.notes);
  const umeyKv = parseAiNotes(umey?.notes);

  const kpis = [
    {
      title: "Cosine Top-K (100k×512)",
      metric: cosRatio ? fmtSpeedup(cosRatio) : (cosMt ? fmtLatencyNs(cosMt.median_ns) : "—"),
      cls: cosRatio && cosRatio >= 1 ? "is-win" : "is-accent",
      sub: cosMt
        ? `SIMD ${cosMt.threads}T ${fmtLatencyNs(cosMt.median_ns)} vs Safe 1T ${fmtLatencyNs(cosSafe?.median_ns)}${cosSimdRatio ? ` (1T ${fmtSpeedup(cosSimdRatio)})` : ""}`
        : "FMA-free 16-lane dot/cosine",
      foot: cosMt ? `${cosMt.parity_status} · maxΔ ${fmtSci(cosMt.max_abs_err)}` : "forbid_unsafe",
    },
    {
      title: "Conv/DW/Linear (320×320)",
      metric: gCached ? fmtLatencyNs(gCached.median_ns) : "—",
      cls: "is-accent",
      sub: gCached
        ? `wgpu cached · cold ${fmtLatencyNs(gCold?.median_ns)} · CPU ${gCpuMt ? `${gCpuMt.threads}T ${fmtLatencyNs(gCpuMt.median_ns)}` : fmtLatencyNs(gCpu1?.median_ns)}`
        : "VisionGraph DAG execution",
      foot: gCached ? `maxΔ ${fmtSci(gCached.max_abs_err)} · VRAM ${fmtBytes(gCached.peak_vram_bytes)}` : "wgpu_compute",
    },
    {
      title: "CLIP Text-Image E2E (L77, D128)",
      metric: clipGpu ? fmtLatencyNs(clipGpu.median_ns) : (clipMt ? fmtLatencyNs(clipMt.median_ns) : "—"),
      cls: "is-accent",
      sub: `wgpu e2e · CPU ${clipMt ? `${clipMt.threads}T ${fmtLatencyNs(clipMt.median_ns)}` : "—"} · BPE ${bpeKv.throughput || "—"}`,
      foot: clipGpu ? `maxΔ ${fmtSci(clipGpu.max_abs_err)} · 17 TensorOps` : "CLIP BPE + SDPA",
    },
    {
      title: "SafeTensors & Umeyama",
      metric: stDecKv.throughput ? stDecKv.throughput.replace(" (decoded f32)", "") : (stF32Dec ? fmtLatencyNs(stF32Dec.median_ns) : "—"),
      cls: "is-accent",
      sub: `F32 decode · hdr ${stHdrKv.throughput || "—"}`,
      foot: `Umeyama 112×112: ${umeyKv.throughput || fmtLatencyNs(umey?.median_ns)}`,
    },
  ];

  const badge = makePill(`${aiRows.length} rows · 41+16 = 57 WGSL`, "accent");
  badge.classList.add("pill-sm");
  const subParts = ["Opt-in stateless libimg-ai + 16 lazy ALL_TENSOR_SHADERS (vram_cap_bytes = NULL; prior matchup denominators unchanged)"];
  if (wgpuKv.adapter) subParts.push(`wgpu: ${wgpuKv.adapter}`);
  if (wgpuKv.probed) subParts.push(`probed: ${wgpuKv.probed}`);

  return el(
    "section",
    { className: "ai-overview-strip", id: "sota-ai-overview", "aria-labelledby": "sota-ai-overview-title" },
    el(
      "div",
      { className: "ai-strip-head" },
      el(
        "div",
        null,
        el("div", { className: "ai-strip-title-row" },
          el("h2", { id: "sota-ai-overview-title", className: "ai-strip-title", text: "M27 Image AI & Tensor Compute" }),
          badge
        ),
        el("p", { className: "ai-strip-sub", text: subParts.join(" · ") })
      ),
      el("a", { className: "btn btn-ghost", href: "#/color", text: "Inspect AI Panel →" })
    ),
    el(
      "div",
      { className: "ai-kpi-grid" },
      kpis.map((k) => el(
        "div",
        { className: "ai-kpi-card" },
        el("div", { className: "ai-kpi-title", text: k.title }),
        el("div", { className: `ai-kpi-metric ${k.cls}`, text: k.metric }),
        el("div", { className: "ai-kpi-sub", text: k.sub }),
        el("div", { className: "ai-kpi-foot mono", text: k.foot })
      ))
    )
  );
}

function renderAiCompareSvg(aiRows) {
  const groups = [
    ["cosine_topk_100000x512", "cosine 100k×512"],
    ["cosine_topk_32000x512", "cosine 32k×512"],
    ["graph_320x320_conv_dw_lin", "graph 320×320"],
    ["clip_text_image_e2e_l77_d128", "CLIP L77 D128"],
  ];
  const items = [];
  for (const [inp, shortLbl] of groups) {
    for (const r of aiRows) {
      if (r.input_id !== inp || !isTimedRow(r)) continue;
      const kv = parseAiNotes(r.notes);
      items.push({
        label: `${shortLbl} · ${kv.variant || r.engine_id}`,
        ms: Math.max(0.01, Number(r.median_ns) / 1e6),
        ns: Number(r.median_ns),
        color: r.methodology === "wgpu_compute"
          ? "var(--tier-ipc)"
          : (r.threads > 1 ? "var(--tier-simd)" : "var(--tier-safe)"),
      });
    }
  }
  if (!items.length) return el("div", { className: "empty-state", text: "No multi-variant AI rows." });
  const W = 900;
  const padL = 290;
  const padR = 96;
  const padT = 10;
  const padB = 24;
  const rowH = 19;
  const H = padT + padB + items.length * rowH;
  const plotW = W - padL - padR;
  const minLog = Math.floor(Math.log10(Math.min(...items.map((x) => x.ms))));
  const maxLog = Math.max(minLog + 1, Math.ceil(Math.log10(Math.max(...items.map((x) => x.ms)))));
  const xOf = (ms) => padL + ((Math.log10(ms) - minLog) / (maxLog - minLog)) * plotW;
  const svg = svgEl("svg", {
    class: "sota-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "M27 AI and tensor median latency comparison (log10 ms)",
  });
  for (let p = minLog; p <= maxLog; p++) {
    const v = Math.pow(10, p);
    const tx = xOf(v);
    svg.appendChild(svgEl("line", { x1: tx.toFixed(1), y1: padT, x2: tx.toFixed(1), y2: H - padB, stroke: "var(--chart-grid)" }));
    const lbl = v >= 1000 ? `${(v / 1000).toFixed(0)} s` : (v >= 1 ? `${v} ms` : `${v.toFixed(-p)} ms`);
    svg.appendChild(svgEl("text", { x: tx.toFixed(1), y: H - 8, "text-anchor": "middle", "font-size": "9.5", class: "svg-mono", fill: "var(--muted)" }, lbl));
  }
  items.forEach((it, i) => {
    const y = padT + i * rowH;
    const bw = Math.max(3, xOf(it.ms) - padL);
    svg.appendChild(svgEl("text", { x: padL - 8, y: y + 13, "text-anchor": "end", "font-size": "9.5", class: "svg-mono", fill: "var(--fg)" }, it.label));
    svg.appendChild(svgEl("rect", { x: padL, y: y + 4, width: bw.toFixed(1), height: 12, rx: 3, fill: it.color }));
    svg.appendChild(svgEl("text", { x: (padL + bw + 6).toFixed(1), y: y + 13, "font-size": "9.2", class: "svg-mono", fill: "var(--fg)" }, fmtLatencyNs(it.ns)));
  });
  return svg;
}

function buildAiTensorPanel(rows) {
  const aiRows = rows.filter(isAiSotaRow);
  if (!aiRows.length) return null;
  const refs = aiRefMap(aiRows);
  const wgpuSample = aiRows.find((r) => r.methodology === "wgpu_compute");
  const wgpuKv = parseAiNotes(wgpuSample?.notes);
  const filterDefs = [
    { id: "all", label: "All", fn: () => true },
    { id: "cpu", label: "CPU / SIMD", fn: (r) => r.workload_id === "m27_ai_sota" },
    { id: "wgpu", label: "wgpu / Tensor", fn: (r) => r.workload_id === "wgpu_m27_ai" },
    { id: "safetensors", label: "SafeTensors", fn: (r) => r.input_id.startsWith("safetensors_") },
    { id: "cosine", label: "Cosine Top-K", fn: (r) => r.input_id.startsWith("cosine_topk_") },
    { id: "graph_clip", label: "Graph & CLIP", fn: (r) => r.input_id.startsWith("graph_") || r.input_id.startsWith("clip_text_image_") },
  ];
  let active = "all";
  const tbody = el("tbody", null);
  const btns = [];

  const draw = () => {
    const def = filterDefs.find((d) => d.id === active) || filterDefs[0];
    const shown = aiRows.filter(def.fn);
    for (const b of btns) {
      const on = b.dataset.aiFilter === active;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    }
    tbody.replaceChildren(
      ...(shown.length ? shown.map((r) => {
        const kv = parseAiNotes(r.notes);
        const refNs = refs.get(`${r.workload_id}|${r.input_id}`);
        const ratio = refNs && isTimedRow(r) ? refNs / Number(r.median_ns) : null;
        const pk = aiPeakLiveBytes(r, kv);
        const ratioCls = ratio === null ? "muted" : (ratio > 1.02 ? "speedup-win" : (ratio < 0.98 ? "speedup-loss" : ""));
        return el(
          "tr",
          { className: r.methodology === "wgpu_compute" || r.threads > 1 ? "sota-row-libimg" : "" },
          el("td", { className: "mono", text: r.input_id }),
          el("td", { text: r.engine_label }),
          el("td", { className: "num mono", text: `${r.threads}T` }),
          el("td", { className: "num mono", text: fmtLatencyNs(r.median_ns) }),
          el("td", { className: `num mono ${ratioCls}`.trim(), text: ratio !== null ? fmtSpeedup(ratio) : "—" }),
          el("td", { className: "num mono", text: kv.throughput || "—" }),
          el("td", { className: "num mono", text: pk !== null ? fmtBytes(pk) : "—" }),
          el("td", { className: "num mono", text: fmtSci(r.max_abs_err) }),
          el("td", null, makeParityPill(r.parity_status))
        );
      }) : [el("tr", null, el("td", { colSpan: "9", className: "empty-state", text: "No AI rows match this filter." }))])
    );
  };

  for (const d of filterDefs) {
    const count = aiRows.filter(d.fn).length;
    const btn = el("button", {
      type: "button",
      className: "ai-filter-btn",
      dataset: { aiFilter: d.id },
      "aria-pressed": "false",
      text: `${d.label} (${count})`,
      onClick: () => {
        active = d.id;
        draw();
      },
    });
    btns.push(btn);
  }
  draw();

  const shaderPill = makePill("41 image + 16 tensor = 57 WGSL", "accent");
  shaderPill.classList.add("pill-sm");
  const uniqPosSorted = (vals) =>
    [...new Set(vals.map(Number).filter((n) => Number.isFinite(n) && n > 0))].sort((a, b) => a - b);
  const fmtRange = (xs) => (xs.length === 1 ? `${xs[0]}` : `${xs[0]}–${xs[xs.length - 1]}`);
  const isColdRow = (r) => String(r.engine_id || "").includes("cold");
  const steadyRuns = uniqPosSorted(aiRows.filter((r) => !isColdRow(r)).map((r) => r.runs));
  const coldRuns = uniqPosSorted(aiRows.filter(isColdRow).map((r) => r.runs));
  const mtVals = uniqPosSorted(aiRows.map((r) => r.threads)).filter((t) => t > 1);
  const ctxParts = [];
  if (steadyRuns.length) ctxParts.push(`n=${fmtRange(steadyRuns)}`);
  if (coldRuns.length && (steadyRuns.length !== 1 || coldRuns.length !== 1 || coldRuns[0] !== steadyRuns[0])) {
    ctxParts.push(`cold n=${fmtRange(coldRuns)}`);
  }
  if (mtVals.length) ctxParts.push(`mt=${mtVals.join("/")}`);
  const vramCaps = uniqPosSorted(aiRows.map((r) => r.vram_cap_bytes));
  const vramText = vramCaps.length
    ? `vram_cap_bytes = ${vramCaps.map(fmtBytes).join(", ")}`
    : "vram_cap_bytes = NULL";
  const adapterMeta = [];
  if (wgpuKv.adapter && /llvmpipe|lavapipe|swiftshader/i.test(wgpuKv.adapter)) {
    adapterMeta.push("software adapter");
  }
  if (wgpuKv.probed) adapterMeta.push(`probed: ${wgpuKv.probed}`);
  adapterMeta.push(vramText);
  const noteText =
    `libimg-bench ai${ctxParts.length ? ` (${ctxParts.join(", ")})` : ""}. ` +
    "parse_header reports zero-copy header validation only (headers/s, no payload scan); " +
    "parse_decode_f32 reports decoded f32 output MiB/s (2× packed wire size for F16/BF16). " +
    (wgpuKv.adapter ? `wgpu adapter: ${wgpuKv.adapter} (${adapterMeta.join("; ")}).` : `${vramText}.`);
  const mtLegend = mtVals.length === 1 ? `CPU SIMD ${mtVals[0]}T` : "CPU SIMD MT";

  return el(
    "section",
    { className: "ai-panel", id: "sota-ai-panel", "aria-labelledby": "sota-ai-panel-title" },
    el(
      "div",
      { className: "section-header" },
      el("div", { className: "ai-strip-title-row" },
        el("h2", { id: "sota-ai-panel-title", text: `M27 Image AI & wgpu Tensor Compute (${aiRows.length})` }),
        shaderPill
      ),
      el("div", { className: "ai-filter-bar", role: "group", "aria-label": "Filter M27 AI workloads" }, btns)
    ),
    el("p", { className: "ai-strip-sub", text: noteText }),
    el(
      "div",
      { className: "sota-chart-card ai-chart-card" },
      el("div", { className: "sota-chart-head" },
        el("div", null,
          el("h3", { className: "sota-chart-title", text: "Multi-Variant Latency (log10 scale, lower is faster)" }),
          el("p", { className: "sota-chart-sub", text: `CPU 1T (teal) · ${mtLegend} (blue) · wgpu compute (violet)` })
        )
      ),
      el("div", { className: "sota-svg-wrap" }, renderAiCompareSvg(aiRows))
    ),
    el(
      "div",
      { className: "table-wrap" },
      el(
        "table",
        { id: "sota-ai-table", className: "sota-table-compact" },
        el("thead", null, el("tr", null,
          el("th", { text: "Workload" }),
          el("th", { text: "Engine / Variant" }),
          el("th", { className: "num", text: "Thr" }),
          el("th", { className: "num", text: "Median" }),
          el("th", { className: "num", text: "vs Ref" }),
          el("th", { className: "num", text: "Throughput" }),
          el("th", { className: "num", text: "Peak Live" }),
          el("th", { className: "num", text: "maxΔ" }),
          el("th", { text: "Parity" })
        )),
        tbody
      )
    )
  );
}

function buildSotaExecutiveBlocks(payload, onRerender) {
  const activeRunId = getActiveSotaRunId(payload);
  const rows = getActiveSotaRows(payload);
  const sample = rows[0];
  const matchups = computeSotaMatchups(rows);
  const sotaRuns = payload.sotaRunOrder.length
    ? payload.sotaRunOrder
    : [...payload.sotaByRunId.keys()];

  const runPicker =
    sotaRuns.length > 1
      ? el(
          "select",
          {
            className: "sota-select",
            id: "sota-run-picker",
            "aria-label": "Select SOTA benchmark run",
            onChange: (ev) => {
              state.activeSotaRun = ev.target.value;
              onRerender();
            },
          },
          sotaRuns.map((rid) => el("option", { value: rid, selected: rid === activeRunId, text: rid }))
        )
      : null;

  const hero = el(
    "section",
    { className: "hero-banner", "aria-labelledby": "sota-hero-title" },
    el(
      "div",
      { className: "hero-top" },
      el(
        "div",
        null,
        el("div", { className: "hero-kicker", text: "Strict Clean-Room · Zero External Runtime Codec Deps · Unified SQLite Telemetry" }),
        el("h1", { id: "sota-hero-title", className: "hero-title", text: "libimg SOTA Benchmark Scoreboard" }),
        el("p", {
          className: "hero-subtitle",
          text: "Pinned head-to-head measurements across classic codecs, EXR DWAA/DWAB & ISO 21496-1 UltraHDR, native Modular & VarDCT JXL, 14-vendor 37-RAW unpack & preview, color-science & Mudroom primitives, 2D-tiled 51.1 MP wgpu SmartRAW, stateless libimg-ai & wgpu tensor compute, Burst HDR, WASM Brotli-9 caps, and Chrome V8 wasm32::simd128.",
        })
      ),
      el(
        "div",
        { className: "hero-actions" },
        runPicker,
        el("a", { className: "btn btn-primary", href: "#/leaderboard", text: "Explore Leaderboard" }),
        el("a", { className: "btn", href: "#/color", text: "Color & GPU" }),
        el("a", { className: "btn", href: "#/wasm", text: "WASM & V8" })
      )
    ),
    sample
      ? el(
          "div",
          { className: "hero-meta-strip" },
          el("span", { className: "hero-meta-item" }, el("strong", { text: "Run" }), el("a", { href: runHref(sample.run_id), className: "mono", text: sample.run_id })),
          el("span", { className: "hero-meta-item" }, el("strong", { text: "Commit" }), el("code", { text: sample.git_sha })),
          el("span", { className: "hero-meta-item" }, el("strong", { text: "Host" }), el("span", { className: "mono", text: `${sample.machine_id} · ${sample.cpu_model} (${sample.os}/${sample.arch})` })),
          el("span", { className: "hero-meta-item" }, el("strong", { text: "Memory" }), el("span", { className: "q-badge", text: fmtMemArch(sample) })),
          el("span", { className: "hero-meta-item" }, el("strong", { text: "Rows" }), el("span", { className: "mono", text: `${fmtInt(rows.length)} SOTA · ${fmtInt(payload.overview.trial_count ?? payload.trials.length)} historical trials` }))
        )
      : null
  );

  const charts = el(
    "div",
    { className: "sota-charts-grid" },
    buildSpeedupChartCard(matchups),
    buildColorParetoCard(rows, "ov"),
    buildWasmCapsCard(rows, "ov"),
    buildLongitudinalTrendCard(payload)
  );

  const activeRunMeta = (payload.runs || []).find((r) => r.run_id === activeRunId);
  const partialNote =
    activeRunMeta?.notes && !rows.some((r) => r.category === "raw")
      ? el("div", { className: "method-note", id: "sota-run-note", text: `Run note (${activeRunId}): ${activeRunMeta.notes}` })
      : null;

  const aiStrip = buildAiOverviewStrip(rows);

  return [
    hero,
    ...(partialNote ? [partialNote] : []),
    buildScoreboardCards(rows, matchups, payload),
    ...(aiStrip ? [aiStrip] : []),
    buildWinLossMatrix(matchups),
    charts,
  ];
}

// --- Interactive Filterable/Sortable Per-Input Leaderboard (#/leaderboard) ---
function computeRowBaseline(row, groupRows, baselineMode) {
  if (!isTimedRow(row)) return null;
  const timed = groupRows.filter(isTimedRow);
  if (baselineMode && baselineMode !== "auto") {
    return timed.find((r) => r.engine_id === baselineMode && r.threads === row.threads) ||
      timed.find((r) => r.engine_id === baselineMode) ||
      null;
  }
  // Auto baseline: prefer external reference library at same thread count, else scalar/safe/cpu ref.
  if (row.category === "wasm_simd128") {
    return timed.find((r) => r.engine_id.includes("scalar")) || null;
  }
  if (row.category === "wgpu_tiled") {
    return timed.find((r) => r.engine_id === "libimg-cpu-1t") ||
      timed.find((r) => r.engine_id === "libimg-wgpu-mega-cpu-ref") ||
      timed.find((r) => r.engine_id === "libimg-sg-cpu-1t") ||
      timed.find((r) => r.engine_id === "libimg-m26-cpu-1t") ||
      timed.find((r) => r.engine_id === "libimg-m26-wgpu-batch-seq") ||
      timed.find((r) => r.engine_id === "libimg-m27-ai-cpu-1t") ||
      null;
  }
  const extSameT = timed.filter((r) => !r.is_libimg && r.threads === row.threads);
  if (extSameT.length) {
    return extSameT.find((r) => r.engine_id.startsWith("libraw")) ||
      extSameT.find((r) => isHostCEngine(r.engine_id)) ||
      extSameT[0];
  }
  const extAny = timed.filter((r) => !r.is_libimg);
  if (extAny.length) return extAny[0];
  return timed.find((r) => r.engine_id === "libimg-safe" && r.threads === 1) ||
    timed.find((r) => r.parity_status === "reference") ||
    null;
}

function renderLeaderboardView(payload, route, root) {
  const all = payload.sotaResults;
  if (!all.length) {
    root.replaceChildren(
      el("h1", { className: "page-title", text: "Per-Input SOTA Leaderboard" }),
      el("section", { className: "panel" }, el("div", { className: "empty-state", text: "No unified SOTA rows in this SQLite export. Browse legacy trials in By Cut." }))
    );
    return;
  }

  const q = route.query;
  const filters = {
    category: q.get("category") || "",
    format: q.get("format") || "",
    vendor: q.get("vendor") || "",
    threads: q.get("threads") || "",
    host: q.get("host") || "",
    run: q.get("run") || "",
    commit: q.get("commit") || "",
    baseline: q.get("baseline") || "auto",
    search: q.get("q") || "",
    sort: q.get("sort") || "input",
    dir: q.get("dir") === "desc" ? "desc" : "asc",
  };
  let expandedId = null;

  // Group by (run_id, category, workload_id, input_id) for baseline speedup lookup.
  const groups = new Map();
  for (const r of all) {
    const k = `${r.run_id}|${r.category}|${r.workload_id}|${r.input_id}`;
    const list = groups.get(k) || [];
    list.push(r);
    groups.set(k, list);
  }

  const f = payload.sotaFacets;
  const makeSelect = (id, label, key, opts, allLabel = "All") => {
    const sel = el(
      "select",
      {
        id,
        className: "sota-select",
        onChange: (ev) => {
          filters[key] = ev.target.value;
          syncAndDraw();
        },
      },
      [
        el("option", { value: "", selected: filters[key] === "", text: allLabel }),
        ...opts.map((o) => {
          const val = typeof o === "object" ? o.value : String(o);
          const txt = typeof o === "object" ? o.label : String(o);
          return el("option", { value: val, selected: filters[key] === val, text: txt });
        }),
      ]
    );
    return el("div", { className: "sota-filter-field" }, el("label", { for: id, text: label }), sel);
  };

  const searchInput = el("input", {
    id: "lb-search",
    type: "search",
    className: "sota-input",
    placeholder: "Search input, engine, workload, sha256, notes…",
    value: filters.search,
    onInput: (ev) => {
      filters.search = ev.target.value;
      syncAndDraw();
    },
  });

  const baselineSel = el(
    "select",
    {
      id: "lb-baseline",
      className: "sota-select",
      onChange: (ev) => {
        filters.baseline = ev.target.value;
        syncAndDraw();
      },
    },
    [
      el("option", { value: "auto", selected: filters.baseline === "auto", text: "Auto (vs external ref)" }),
      ...(f.engines || []).map((e) => el("option", { value: e, selected: filters.baseline === e, text: e })),
    ]
  );

  const filterBar = el(
    "div",
    { className: "sota-filter-bar", id: "sota-filter-bar" },
    el("div", { className: "sota-filter-field is-wide" }, el("label", { for: "lb-search", text: "Search" }), searchInput),
    makeSelect("lb-category", "Category", "category", (f.categories || []).map((c) => ({ value: c, label: sotaCatLabel(c) }))),
    makeSelect("lb-format", "Format", "format", f.formats || []),
    makeSelect("lb-vendor", "Vendor", "vendor", f.vendors || []),
    makeSelect("lb-threads", "Threads", "threads", (f.threads || []).map((t) => ({ value: String(t), label: `${t}T` }))),
    makeSelect("lb-host", "Host", "host", f.hosts || []),
    makeSelect("lb-run", "Run", "run", f.runs || []),
    makeSelect("lb-commit", "Commit", "commit", f.commits || []),
    el("div", { className: "sota-filter-field" }, el("label", { for: "lb-baseline", text: "Baseline" }), baselineSel)
  );

  const summaryEl = el("div", { className: "sota-filter-summary", id: "lb-summary" });
  const theadEl = el("thead");
  const tbodyEl = el("tbody");

  const columns = [
    { key: "category", label: "Cat", num: false },
    { key: "input", label: "Input / Workload", num: false },
    { key: "format", label: "Format", num: false },
    { key: "engine", label: "Engine", num: false },
    { key: "threads", label: "Thr", num: true },
    { key: "median", label: "Median", num: true },
    { key: "mps", label: "MP/s", num: true },
    { key: "speedup", label: "vs Baseline", num: true },
    { key: "parity", label: "Parity / SHA-256", num: false },
    { key: "quality", label: "Quality / Telemetry", num: false },
  ];

  const syncAndDraw = () => {
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(filters)) {
      if (!v) continue;
      if (k === "baseline" && v === "auto") continue;
      if (k === "sort" && v === "input") continue;
      if (k === "dir" && v === "asc") continue;
      params.set(k === "search" ? "q" : k, v);
    }
    const qs = params.toString();
    setHashQuietly(qs ? `#/leaderboard?${qs}` : "#/leaderboard");
    if (neededSotaRunsForRoute(payload, parseRoute(window.location.hash)).length > 0) {
      renderCurrentRoute();
      return;
    }

    const needle = filters.search.trim().toLowerCase();
    const matched = [];
    for (const r of all) {
      if (filters.category && r.category !== filters.category) continue;
      if (filters.format && r.format_family !== filters.format) continue;
      if (filters.vendor && (r.vendor || "") !== filters.vendor) continue;
      if (filters.threads && String(r.threads) !== filters.threads) continue;
      if (filters.host && r.machine_id !== filters.host) continue;
      if (filters.run && r.run_id !== filters.run) continue;
      if (filters.commit && r.git_sha !== filters.commit) continue;
      if (needle) {
        const hay = `${r.input_id} ${r.workload_id} ${r.format_family} ${r.format_variant} ${r.vendor || ""} ${r.engine_id} ${r.engine_label} ${r.parity_status} ${r.output_sha256 || ""} ${r.notes || ""}`.toLowerCase();
        if (!hay.includes(needle)) continue;
      }
      const grp = groups.get(`${r.run_id}|${r.category}|${r.workload_id}|${r.input_id}`) || [];
      const base = computeRowBaseline(r, grp, filters.baseline);
      const ratio = base && isTimedRow(r) ? Number(base.median_ns) / Number(r.median_ns) : null;
      matched.push({ r, base, ratio });
    }

    const mult = filters.dir === "desc" ? -1 : 1;
    const cmpNum = (a, b) => {
      const fa = a !== null && a !== undefined && Number.isFinite(Number(a));
      const fb = b !== null && b !== undefined && Number.isFinite(Number(b));
      if (!fa && !fb) return 0;
      if (!fa) return 1;
      if (!fb) return -1;
      return (Number(a) - Number(b)) * mult;
    };
    matched.sort((a, b) => {
      switch (filters.sort) {
        case "category": return a.r.category.localeCompare(b.r.category) * mult;
        case "format": return a.r.format_family.localeCompare(b.r.format_family) * mult;
        case "engine": return a.r.engine_label.localeCompare(b.r.engine_label) * mult;
        case "threads": return cmpNum(a.r.threads, b.r.threads);
        case "median": return cmpNum(a.r.median_ns, b.r.median_ns);
        case "mps": return cmpNum(a.r.src_mp_s, b.r.src_mp_s);
        case "speedup": return cmpNum(a.ratio, b.ratio);
        case "parity": return a.r.parity_status.localeCompare(b.r.parity_status) * mult;
        case "quality": return cmpNum(a.r.psnr_db ?? a.r.wasm_brotli_bytes ?? a.r.peak_vram_bytes, b.r.psnr_db ?? b.r.wasm_brotli_bytes ?? b.r.peak_vram_bytes);
        default:
          return (a.r.category.localeCompare(b.r.category) ||
            a.r.workload_id.localeCompare(b.r.workload_id) ||
            a.r.input_id.localeCompare(b.r.input_id) ||
            (a.r.threads - b.r.threads) ||
            a.r.engine_id.localeCompare(b.r.engine_id)) * mult;
      }
    });

    theadEl.replaceChildren(
      el(
        "tr",
        null,
        columns.map((c) => {
          const active = filters.sort === c.key;
          const arrow = active ? (filters.dir === "asc" ? " ▲" : " ▼") : "";
          return el(
            "th",
            { className: c.num ? "num" : "", "aria-sort": active ? (filters.dir === "asc" ? "ascending" : "descending") : "none" },
            el("button", {
              type: "button",
              className: "th-sort-btn",
              dataset: { sort: c.key },
              text: `${c.label}${arrow}`,
              onClick: () => {
                if (filters.sort === c.key) {
                  filters.dir = filters.dir === "asc" ? "desc" : "asc";
                } else {
                  filters.sort = c.key;
                  filters.dir = c.key === "mps" || c.key === "speedup" ? "desc" : "asc";
                }
                syncAndDraw();
              },
            })
          );
        })
      )
    );

    const trs = [];
    for (const { r, base, ratio } of matched) {
      const isExp = expandedId === r.sota_id;
      const toggleRow = (restoreFocus) => {
        expandedId = isExp ? null : r.sota_id;
        syncAndDraw();
        if (restoreFocus) {
          const next = tbodyEl.querySelector(`tr[data-sota-id="${r.sota_id}"]`);
          if (next) next.focus();
        }
      };
      trs.push(
        el(
          "tr",
          {
            className: `sota-row-clickable${r.is_libimg ? " sota-row-libimg" : ""}`,
            tabindex: "0",
            role: "button",
            "aria-expanded": isExp ? "true" : "false",
            dataset: { sotaId: String(r.sota_id) },
            onClick: () => toggleRow(false),
            onKeyDown: (ev) => {
              if (ev.key === "Enter" || ev.key === " ") {
                ev.preventDefault();
                toggleRow(true);
              }
            },
          },
          el("td", null, el("span", { className: "q-badge", text: sotaCatShort(r.category) })),
          el(
            "td",
            null,
            el("div", { className: "mono", text: r.input_id }),
            el("div", { className: "subtle sota-sub-meta", text: `${r.workload_id}${r.width && r.height ? ` · ${r.width}×${r.height}` : ""}${r.vendor ? ` · ${r.vendor}` : ""}` })
          ),
          el("td", { className: "mono", text: r.format_family }),
          el(
            "td",
            null,
            el("div", { text: r.engine_label }),
            el("div", { className: "subtle mono sota-sub-mono", text: `${r.methodology} · ${r.unsafe_tier}` })
          ),
          el("td", { className: "num mono", text: `${r.threads}T` }),
          el("td", { className: "num mono", text: fmtLatencyNs(r.median_ns) }),
          el("td", { className: "num mono", text: r.src_mp_s !== null && r.src_mp_s !== undefined ? fmtNum(r.src_mp_s, 2) : "—" }),
          el("td", { className: "num" }, makeInlineSpeedBar(ratio, base ? `${fmtSpeedup(ratio)} vs ${base.engine_label} ${base.threads}T (${fmtLatencyNs(base.median_ns)})` : "")),
          el(
            "td",
            null,
            el(
              "div",
              { className: "quality-badges" },
              makeParityPill(r.parity_status),
              r.output_sha256 ? el("span", { className: "q-badge", title: `output sha256: ${r.output_sha256}`, text: shortSha(r.output_sha256, 8) }) : null
            )
          ),
          el("td", null, makeQualityBadges(r))
        )
      );
      if (isExp) {
        const kv = (k, v) => el("div", { className: "sota-detail-item" }, el("span", { text: k }), el("span", { className: "mono", text: v }));
        trs.push(
          el(
            "tr",
            { className: "sota-detail-row" },
            el(
              "td",
              { colSpan: String(columns.length) },
              el(
                "div",
                { className: "sota-detail-grid" },
                kv("Run / Commit", `${r.run_id} @ ${r.git_sha}`),
                kv("Host / Memory", `${r.machine_id} · ${r.cpu_model} · ${fmtMemArch(r)}`),
                kv("Engine Version", `${r.engine_id} (${r.engine_version})`),
                kv("Timing (min / med / MAD)", `${fmtLatencyNs(r.min_ns)} / ${fmtLatencyNs(r.median_ns)} / ${fmtLatencyNs(r.mad_ns)} (n=${r.runs})`),
                kv("Input Bytes / SHA-256", `${fmtBytes(r.input_bytes)} · ${r.input_sha256 || "—"}`),
                kv("Output SHA-256", r.output_sha256 || "—"),
                kv("Variant / Frames", `${r.format_variant} · ${r.frames}f`),
                kv("Notes", r.notes || "—")
              )
            )
          )
        );
      }
    }
    tbodyEl.replaceChildren(
      ...(trs.length
        ? trs
        : [el("tr", null, el("td", { colSpan: String(columns.length), className: "empty-state", text: "No rows match the active filters." }))])
    );

    const resetBtn = el("button", {
      type: "button",
      className: "btn btn-ghost",
      id: "lb-reset",
      text: "Reset filters",
      onClick: () => {
        window.location.hash = "#/leaderboard";
        renderLeaderboardView(payload, { query: new URLSearchParams() }, root);
      },
    });
    summaryEl.replaceChildren(
      el("span", { text: `Showing ${fmtInt(matched.length)} of ${fmtInt(all.length)} SOTA rows · click any row to inspect full SHA-256 & provenance` }),
      resetBtn
    );
  };

  syncAndDraw();

  root.replaceChildren(
    el("div", { className: "section-header" }, el("h1", { className: "page-title", text: "Per-Input SOTA Leaderboard" }), el("a", { href: "#/overview", className: "btn btn-ghost", text: "← Scoreboard" })),
    filterBar,
    summaryEl,
    el("div", { className: "table-wrap" }, el("table", { id: "sota-leaderboard-table", className: "sota-table-compact" }, theadEl, tbodyEl))
  );
}

// --- Color Science, 2D-Tiled wgpu & Burst HDR View (#/color) ---
function renderColorAndGpuView(payload, root) {
  const rows = getActiveSotaRows(payload);
  const cs = rows.filter((r) => r.category === "color_science");
  const wg = rows.filter((r) => r.category === "wgpu_tiled");
  const bh = rows.filter((r) => r.category === "burst_hdr");

  const csTable = el(
    "div",
    { className: "table-wrap" },
    el(
      "table",
      { id: "sota-color-table", className: "sota-table-compact" },
      el("thead", null, el("tr", null,
        el("th", { text: "Workload" }),
        el("th", { text: "Input" }),
        el("th", { text: "Engine" }),
        el("th", { className: "num", text: "Thr" }),
        el("th", { className: "num", text: "Median" }),
        el("th", { className: "num", text: "MP/s" }),
        el("th", { className: "num", text: "PSNR (dB)" }),
        el("th", { className: "num", text: "Stripe (dB)" }),
        el("th", { className: "num", text: "FC RMS" }),
        el("th", { className: "num", text: "ΔE00" }),
        el("th", { className: "num", text: "HL RMSE" }),
        el("th", { text: "Parity" })
      )),
      el("tbody", null, cs.length ? cs.map((r) => el("tr", { className: r.is_libimg ? "sota-row-libimg" : "" },
        el("td", { className: "mono", text: r.workload_id }),
        el("td", { className: "mono", text: shortInputLabel(r.input_id) }),
        el("td", { text: r.engine_label }),
        el("td", { className: "num mono", text: `${r.threads}T` }),
        el("td", { className: "num mono", text: fmtLatencyNs(r.median_ns) }),
        el("td", { className: "num mono", text: r.src_mp_s != null ? fmtNum(r.src_mp_s, 2) : "—" }),
        el("td", { className: "num mono", text: r.psnr_db != null ? fmtNum(r.psnr_db, 2) : "—" }),
        el("td", { className: "num mono", text: r.stripe_psnr_db != null ? fmtNum(r.stripe_psnr_db, 2) : "—" }),
        el("td", { className: "num mono", text: r.fc_rms != null ? fmtNum(r.fc_rms, 4) : "—" }),
        el("td", { className: "num mono", text: r.de00_mean != null ? `${fmtNum(r.de00_mean, 2)}${r.de00_max != null ? ` / ${fmtNum(r.de00_max, 2)}` : ""}` : "—" }),
        el("td", { className: "num mono", text: r.hl_rmse != null ? fmtNum(r.hl_rmse, 4) : "—" }),
        el("td", null, makeParityPill(r.parity_status))
      )) : el("tr", null, el("td", { colSpan: "12", className: "empty-state", text: "No color science rows recorded." })))
    )
  );

  const wgTable = el(
    "div",
    { className: "table-wrap" },
    el(
      "table",
      { id: "sota-wgpu-table", className: "sota-table-compact" },
      el("thead", null, el("tr", null,
        el("th", { text: "Pipeline" }),
        el("th", { text: "Input" }),
        el("th", { text: "Engine" }),
        el("th", { className: "num", text: "Median" }),
        el("th", { className: "num", text: "MP/s" }),
        el("th", { className: "num", text: "Peak VRAM" }),
        el("th", { className: "num", text: "Cap" }),
        el("th", { className: "num", text: "Tiles (inner/halo)" }),
        el("th", { className: "num", text: "Seam maxΔ" }),
        el("th", { className: "num", text: "CPU maxΔ" }),
        el("th", { text: "Parity" })
      )),
      el("tbody", null, wg.length ? wg.map((r) => el("tr", {
        className: (
          r.engine_id === "libimg-wgpu-tiled" ||
          r.engine_id === "libimg-wgpu-mega-tiled" ||
          r.engine_id === "libimg-wgpu-mega-ws" ||
          String(r.engine_id || "").startsWith("libimg-sg-wgpu-") ||
          String(r.engine_id || "").startsWith("libimg-m26-wgpu-") ||
          String(r.engine_id || "").startsWith("libimg-m27-wgpu-")
        ) ? "sota-row-libimg" : ""
      },
        el("td", { className: "mono", text: r.workload_id }),
        el("td", { className: "mono", text: `${shortInputLabel(r.input_id)} (${r.width}×${r.height})` }),
        el("td", { text: r.engine_label }),
        el("td", { className: "num mono", text: fmtLatencyNs(r.median_ns) }),
        el("td", { className: "num mono", text: r.src_mp_s != null ? fmtNum(r.src_mp_s, 2) : "—" }),
        el("td", { className: "num mono", text: r.peak_vram_bytes != null ? fmtBytes(r.peak_vram_bytes) : "—" }),
        el("td", { className: "num mono", text: r.vram_cap_bytes != null ? fmtBytes(r.vram_cap_bytes) : "—" }),
        el("td", { className: "num mono", text: r.tile_count != null ? `${r.tile_count} (${r.tile_inner_px ?? "—"}px/+${r.tile_halo_px ?? 0})` : "—" }),
        el("td", { className: "num mono", text: fmtSci(r.seam_max_err) }),
        el("td", { className: "num mono", text: fmtSci(r.max_abs_err) }),
        el("td", null, makeParityPill(r.parity_status))
      )) : el("tr", null, el("td", { colSpan: "11", className: "empty-state", text: "No wgpu tiled rows recorded." })))
    )
  );

  const bhTable = el(
    "div",
    { className: "table-wrap" },
    el(
      "table",
      { id: "sota-burst-table", className: "sota-table-compact" },
      el("thead", null, el("tr", null,
        el("th", { text: "Workload" }),
        el("th", { text: "Input" }),
        el("th", { text: "CFA" }),
        el("th", { className: "num", text: "Frames" }),
        el("th", { className: "num", text: "Median" }),
        el("th", { className: "num", text: "MP/s" }),
        el("th", { className: "num", text: "PSNR (dB)" }),
        el("th", { className: "num", text: "RMSE" }),
        el("th", { className: "num", text: "HL RMSE" }),
        el("th", { text: "Notes" })
      )),
      el("tbody", null, bh.length ? bh.map((r) => el("tr", { className: "sota-row-libimg" },
        el("td", { className: "mono", text: r.workload_id }),
        el("td", { className: "mono", text: `${r.input_id} (${r.width}×${r.height})` }),
        el("td", { className: "mono", text: r.format_variant }),
        el("td", { className: "num mono", text: fmtInt(r.frames) }),
        el("td", { className: "num mono", text: fmtLatencyNs(r.median_ns) }),
        el("td", { className: "num mono", text: r.src_mp_s != null ? fmtNum(r.src_mp_s, 2) : "—" }),
        el("td", { className: "num mono", text: r.psnr_db != null ? fmtNum(r.psnr_db, 2) : "—" }),
        el("td", { className: "num mono", text: r.rmse != null ? fmtNum(r.rmse, 5) : "—" }),
        el("td", { className: "num mono", text: r.hl_rmse != null ? fmtNum(r.hl_rmse, 5) : "—" }),
        el("td", { className: "muted", text: r.notes || "—" })
      )) : el("tr", null, el("td", { colSpan: "10", className: "empty-state", text: "No Burst HDR rows recorded." })))
    )
  );

  const aiPanel = buildAiTensorPanel(rows);

  root.replaceChildren(
    el("div", { className: "section-header" }, el("h1", { className: "page-title", text: aiPanel ? "Color Science, 2D-Tiled wgpu, AI Tensor & Burst HDR" : "Color Science, 2D-Tiled wgpu & Burst HDR" }), el("a", { href: "#/overview", className: "btn btn-ghost", text: "← Scoreboard" })),
    el("div", { className: "method-note", text: "Methodology: libimg rows are measured in-process; RawTherapee and darktable rows are black-box CLI invocations (including process startup & file I/O) on the exact same exported DNG charts and CC0 RAW files. wgpu rows report exact adapter telemetry (peak VRAM, live VRAM = 0 after completion, and tiled-vs-single-pass crop seam error)." }),
    el(
      "div",
      { className: "sota-charts-grid" },
      buildColorParetoCard(rows, "detail"),
      el(
        "section",
        { className: "sota-chart-card", id: "chart-wgpu-vram" },
        el("div", { className: "sota-chart-head" }, el("div", null, el("h3", { className: "sota-chart-title", text: "2D-Tiled wgpu Peak VRAM vs Cap" }), el("p", { className: "sota-chart-sub", text: wg.some((r) => r.vram_cap_bytes) ? "Streaming 51.1 MP Fuji GFX 50S & parity crops (red tick = configured VRAM cap)" : "Synthetic parity charts in active run (select a prior SOTA run on Scoreboard for 51.1 MP Fuji GFX 50S capped rows)" }))),
        el("div", { className: "sota-svg-wrap" }, renderWgpuVramSvg(rows))
      )
    ),
    ...(aiPanel ? [aiPanel] : []),
    el("section", null, el("div", { className: "section-header" }, el("h2", { text: `Color Science Quality & Speed (${cs.length})` })), csTable),
    el("section", null, el("div", { className: "section-header" }, el("h2", { text: `2D-Tiled wgpu SmartRAW (${wg.length})` })), wgTable),
    el("section", null, el("div", { className: "section-header" }, el("h2", { text: `Burst HDR RAW Merge (${bh.length})` })), bhTable)
  );
}

// --- WASM Brotli-9 & Chrome V8 wasm32::simd128 View (#/wasm) ---
function renderWasmAndV8View(payload, root) {
  const rows = getActiveSotaRows(payload);
  const wb = rows.filter((r) => r.category === "wasm_bundle");
  const v8 = rows.filter((r) => r.category === "wasm_simd128");
  const matchups = computeSotaMatchups(rows);
  const v8Match = matchups.find((m) => m.id === "v8-simd128-vs-scalar") || null;

  const wbTable = el(
    "div",
    { className: "table-wrap" },
    el(
      "table",
      { id: "sota-wasm-table", className: "sota-table-compact" },
      el("thead", null, el("tr", null,
        el("th", { text: "Artifact" }),
        el("th", { text: "Toolchain / Profile" }),
        el("th", { className: "num", text: "Raw Bytes" }),
        el("th", { className: "num", text: "Brotli-9" }),
        el("th", { className: "num", text: "Cap" }),
        el("th", { className: "num", text: "% of Cap" }),
        el("th", { text: "Status" }),
        el("th", { text: "Notes" })
      )),
      el("tbody", null, wb.length ? wb.map((r) => {
        const pct = r.wasm_cap_bytes && r.wasm_brotli_bytes ? (r.wasm_brotli_bytes / r.wasm_cap_bytes) * 100 : null;
        const ok = pct === null || pct <= 100;
        return el("tr", { className: "sota-row-libimg" },
          el("td", { className: "mono", text: r.input_id }),
          el("td", { text: r.engine_label }),
          el("td", { className: "num mono", text: r.wasm_raw_bytes != null ? `${fmtInt(r.wasm_raw_bytes)} B` : "—" }),
          el("td", { className: "num mono", text: r.wasm_brotli_bytes != null ? `${fmtBytes(r.wasm_brotli_bytes)} (${fmtInt(r.wasm_brotli_bytes)} B)` : "—" }),
          el("td", { className: "num mono", text: r.wasm_cap_bytes != null ? fmtBytes(r.wasm_cap_bytes) : "—" }),
          el("td", { className: `num mono ${ok ? "speedup-win" : "speedup-loss"}`, text: pct !== null ? `${pct.toFixed(1)}%` : "—" }),
          el("td", null, makeParityPill(r.parity_status)),
          el("td", { className: "muted", text: r.notes || "—" })
        );
      }) : el("tr", null, el("td", { colSpan: "8", className: "empty-state", text: "No WASM bundle rows recorded." })))
    )
  );

  const scalarByKey = new Map();
  for (const r of v8) {
    if (r.engine_id.includes("scalar")) scalarByKey.set(`${r.workload_id}|${r.input_id}`, r);
  }
  const v8Table = el(
    "div",
    { className: "table-wrap" },
    el(
      "table",
      { id: "sota-v8-table", className: "sota-table-compact" },
      el("thead", null, el("tr", null,
        el("th", { text: "Kernel" }),
        el("th", { text: "Toolchain" }),
        el("th", { text: "Engine" }),
        el("th", { className: "num", text: "Median" }),
        el("th", { className: "num", text: "vs Scalar" }),
        el("th", { className: "num", text: "Cases" }),
        el("th", { className: "num", text: "maxΔ" }),
        el("th", { text: "Parity" })
      )),
      el("tbody", null, v8.length ? v8.map((r) => {
        const sc = scalarByKey.get(`${r.workload_id}|${r.input_id}`);
        const ratio = sc && isTimedRow(sc) && isTimedRow(r) ? Number(sc.median_ns) / Number(r.median_ns) : null;
        return el("tr", { className: r.engine_id.includes("simd128") ? "sota-row-libimg" : "" },
          el("td", { className: "mono", text: r.input_id }),
          el("td", { className: "mono", text: r.workload_id }),
          el("td", { text: r.engine_label }),
          el("td", { className: "num mono", text: fmtLatencyNs(r.median_ns) }),
          el("td", { className: "num" }, makeInlineSpeedBar(ratio)),
          el("td", { className: "num mono", text: r.cases_passed != null ? fmtInt(r.cases_passed) : "—" }),
          el("td", { className: "num mono", text: fmtSci(r.max_abs_err) }),
          el("td", null, makeParityPill(r.parity_status))
        );
      }) : el("tr", null, el("td", { colSpan: "8", className: "empty-state", text: "No V8 simd128 rows recorded." })))
    )
  );

  root.replaceChildren(
    el("div", { className: "section-header" }, el("h1", { className: "page-title", text: "WASM Bundles & Chrome V8 wasm32::simd128" }), el("a", { href: "#/overview", className: "btn btn-ghost", text: "← Scoreboard" })),
    el(
      "div",
      { className: "sota-charts-grid" },
      buildWasmCapsCard(rows, "detail"),
      el(
        "section",
        { className: "sota-chart-card", id: "chart-v8-simd128" },
        el("div", { className: "sota-chart-head" }, el("div", null, el("h3", { className: "sota-chart-title", text: "Chrome V8 wasm32::simd128 vs Scalar" }), el("p", { className: "sota-chart-sub", text: v8Match ? `${v8Match.n} paired kernels · geomean ${fmtSpeedup(v8Match.geomean)} · peak ${fmtSpeedup(v8Match.max)}` : "No paired V8 kernel timings" }))),
        el("div", { className: "sota-svg-wrap" }, renderSpeedupBarsSvg(v8Match))
      )
    ),
    el("section", null, el("div", { className: "section-header" }, el("h2", { text: `WASM Brotli-9 Size Matrix (${wb.length})` })), wbTable),
    el("section", null, el("div", { className: "section-header" }, el("h2", { text: `Chrome V8 wasm32::simd128 Kernels (${v8.length})` })), v8Table)
  );
}

function buildRunSotaSection(payload, runId) {
  const sRows = payload.sotaByRunId.get(runId) || [];
  if (!sRows.length) return el("span", { hidden: true });
  const counts = new Map();
  for (const r of sRows) counts.set(r.category, (counts.get(r.category) || 0) + 1);
  return el(
    "section",
    null,
    el(
      "div",
      { className: "section-header" },
      el("h2", { text: `Unified SOTA Results in Run (${sRows.length})` }),
      el("a", { className: "btn btn-primary", href: `#/leaderboard?run=${encodeURIComponent(runId)}`, text: "Open in Leaderboard →" })
    ),
    el(
      "div",
      { className: "pill-list" },
      [...counts.entries()].map(([cat, n]) =>
        el("a", { className: "pill pill-accent", href: `#/leaderboard?run=${encodeURIComponent(runId)}&category=${encodeURIComponent(cat)}`, text: `${sotaCatLabel(cat)}: ${n}` })
      )
    )
  );
}

// ---------------------------------------------------------------------------
// Application Bootstrap & Route Dispatch
// ---------------------------------------------------------------------------

async function ensureTrialsLoaded() {
  if (state.trialsLoaded) return state.payload;
  if (state.trialsPromise) return state.trialsPromise;
  const url = state.payload?.trialsUrl || "./trials.json";
  state.trialsPromise = (async () => {
    const resp = await fetch(url, { cache: "no-cache" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${url}`);
    }
    const trialsRaw = await resp.json();
    if (!trialsRaw || typeof trialsRaw !== "object") {
      throw new Error("trials.json root must be a JSON object");
    }
    const merged = {
      ...(state.rawMeta || {}),
      ...trialsRaw,
      sota_results: state.payload ? state.payload.sotaResults : (state.rawMeta?.sota_results || []),
      bundle_kind: "full",
    };
    state.payload = normalizePayload(merged);
    state.rawMeta = null;
    state.trialsLoaded = true;
    return state.payload;
  })();
  try {
    return await state.trialsPromise;
  } finally {
    state.trialsPromise = null;
  }
}

function findPriorSotaIndexId(payload, activeRunId, predicate) {
  const order = payload.sotaRunOrder || [];
  const activeIdx = order.indexOf(activeRunId);
  const startIdx = activeIdx >= 0 ? activeIdx - 1 : order.length - 1;
  for (let i = startIdx; i >= 0; i--) {
    const entry = payload.sotaRunIndexById.get(order[i]);
    if (entry && entry.run_id !== activeRunId && predicate(entry)) {
      return entry.run_id;
    }
  }
  return null;
}

function neededSotaRunsForRoute(payload, route) {
  if (!payload || !payload.sotaRunIndexById || payload.sotaRunIndexById.size === 0) return [];
  const wanted = [];
  if (route.name === "overview") {
    const activeId = getActiveSotaRunId(payload);
    if (activeId) {
      wanted.push(activeId);
      const entry = payload.sotaRunIndexById.get(activeId);
      if (entry && !entry.has_raw) {
        const rawFb = findPriorSotaIndexId(payload, activeId, (e) => e.has_raw);
        if (rawFb) wanted.push(rawFb);
      }
      if (entry && !entry.has_wgpu_vram_cap) {
        const wgFb = findPriorSotaIndexId(payload, activeId, (e) => e.has_wgpu_vram_cap);
        if (wgFb) wanted.push(wgFb);
      }
    }
  } else if (route.name === "color" || route.name === "wasm") {
    const activeId = getActiveSotaRunId(payload);
    if (activeId) wanted.push(activeId);
  } else if (route.name === "run") {
    if (route.param && payload.sotaRunIndexById.has(route.param)) {
      wanted.push(route.param);
    }
  } else if (route.name === "leaderboard") {
    const qRun = route.query.get("run") || "";
    const qCommit = route.query.get("commit") || "";
    const qCat = route.query.get("category") || "";
    if (qRun) {
      if (payload.sotaRunIndexById.has(qRun)) wanted.push(qRun);
    } else if (qCommit) {
      for (const e of payload.sotaRunIndex) {
        if (e.git_sha === qCommit) wanted.push(e.run_id);
      }
    } else if (qCat) {
      for (const e of payload.sotaRunIndex) {
        if (Object.hasOwn(e.categories, qCat) && (e.categories[qCat] || 0) > 0) wanted.push(e.run_id);
      }
    } else {
      for (const rid of payload.sotaRunOrder) wanted.push(rid);
    }
  }
  const seen = new Set();
  const missing = [];
  for (const rid of wanted) {
    if (seen.has(rid) || payload.sotaByRunId.has(rid)) continue;
    const entry = payload.sotaRunIndexById.get(rid);
    if (entry && entry.url) {
      seen.add(rid);
      missing.push(rid);
    }
  }
  return missing;
}

function mergeSotaRunRows(payload, runId, rows) {
  if (payload.sotaByRunId.has(runId)) return;
  const filtered = rows.filter((sr) => sr && typeof sr === "object" && sr.run_id === runId);
  payload.sotaByRunId.set(runId, filtered);
  const ordered = [];
  const byCat = new Map();
  for (const rid of payload.sotaRunOrder) {
    const rList = payload.sotaByRunId.get(rid);
    if (!rList) continue;
    for (const sr of rList) {
      ordered.push(sr);
      const cList = byCat.get(sr.category) || [];
      cList.push(sr);
      byCat.set(sr.category, cList);
    }
  }
  payload.sotaResults = ordered;
  payload.sotaByCategory = byCat;
}

async function ensureSotaRunLoaded(runId) {
  const payload = state.payload;
  if (!payload || payload.sotaByRunId.has(runId)) return;
  const existing = state.sotaRunPromises.get(runId);
  if (existing) return existing;
  const entry = payload.sotaRunIndexById.get(runId);
  if (!entry || !entry.url) return;
  const prom = (async () => {
    const resp = await fetch(entry.url, { cache: "no-cache" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${entry.url}`);
    }
    const doc = await resp.json();
    if (!doc || typeof doc !== "object" || !Array.isArray(doc.sota_results)) {
      throw new Error(`${entry.url} must contain a sota_results array`);
    }
    if (state.payload) {
      mergeSotaRunRows(state.payload, runId, doc.sota_results);
    }
  })();
  state.sotaRunPromises.set(runId, prom);
  try {
    await prom;
  } finally {
    state.sotaRunPromises.delete(runId);
  }
}

function ensureSotaRunsLoaded(runIds) {
  return Promise.all(runIds.map((rid) => ensureSotaRunLoaded(rid)));
}

function renderCurrentRoute() {
  const payload = state.payload;
  const root = document.getElementById("view-root");
  if (!payload || !root) return;

  const route = parseRoute(window.location.hash);
  updateActiveNav(route.name);

  if (TRIAL_ROUTES.has(route.name) && !state.trialsLoaded) {
    root.replaceChildren(
      el(
        "section",
        { className: "panel", "aria-busy": "true" },
        el("p", { className: "muted", text: "Loading historical trial telemetry (trials.json)…" })
      )
    );
    ensureTrialsLoaded()
      .then(() => {
        if (TRIAL_ROUTES.has(parseRoute(window.location.hash).name)) {
          renderCurrentRoute();
        }
      })
      .catch((err) => {
        if (!TRIAL_ROUTES.has(parseRoute(window.location.hash).name)) return;
        root.replaceChildren(
          el(
            "section",
            { className: "panel" },
            el("p", { className: "error-banner", text: `Failed to load historical trials: ${err.message}` }),
            el("button", { type: "button", className: "btn btn-primary", text: "Retry", onClick: renderCurrentRoute })
          )
        );
      });
    return;
  }

  const missingSota = neededSotaRunsForRoute(payload, route);
  if (missingSota.length > 0) {
    const reqHash = window.location.hash;
    const reqRun = state.activeSotaRun;
    const label = missingSota.length === 1 ? missingSota[0] : `${missingSota.length} historical SOTA runs`;
    root.replaceChildren(
      el(
        "section",
        { className: "panel", "aria-busy": "true" },
        el("p", { className: "muted", text: `Loading SOTA telemetry (${label})…` })
      )
    );
    ensureSotaRunsLoaded(missingSota)
      .then(() => {
        if (window.location.hash === reqHash && state.activeSotaRun === reqRun) {
          renderCurrentRoute();
        }
      })
      .catch((err) => {
        if (window.location.hash !== reqHash || state.activeSotaRun !== reqRun) return;
        root.replaceChildren(
          el(
            "section",
            { className: "panel" },
            el("p", { className: "error-banner", text: `Failed to load SOTA run telemetry: ${err.message}` }),
            el("button", { type: "button", className: "btn btn-primary", text: "Retry", onClick: renderCurrentRoute })
          )
        );
      });
    return;
  }

  if (route.name === "overview") {
    const notice = route.unknown
      ? `Unknown route "#${route.param}" — showing Overview.`
      : null;
    renderOverview(payload, root, notice);
  } else if (route.name === "leaderboard") {
    renderLeaderboardView(payload, route, root);
  } else if (route.name === "color") {
    renderColorAndGpuView(payload, root);
  } else if (route.name === "wasm") {
    renderWasmAndV8View(payload, root);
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
    let resp = await fetch("./sota-meta.json", { cache: "no-cache" });
    if (resp.status === 404) {
      resp = await fetch("./data.json", { cache: "no-cache" });
    }
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading telemetry bundle`);
    }
    const raw = await resp.json();
    state.payload = normalizePayload(raw);
    if (state.payload.bundleKind === "sota_meta") {
      state.rawMeta = raw;
      state.trialsLoaded = false;
    } else {
      state.rawMeta = null;
      state.trialsLoaded = true;
    }

    if (statusPill) {
      statusPill.textContent = "Ready";
      statusPill.className = "pill pill-pass";
    }
    if (metaLine) {
      const genShort = String(state.payload.generated_at_utc || "").replace(/\.\d+(?:\+00:00|Z)$/, "Z");
      const fullMeta = `Schema ${state.payload.schema_version} · DB: ${state.payload.db_path} · ${genShort}`;
      const dbShort = String(state.payload.db_path || "").replace(/^.*\/(data\/[^/]+)$/, "$1");
      metaLine.textContent = `${state.payload.schema_version} · ${dbShort} · ${genShort}`;
      metaLine.title = fullMeta;
    }
    if (footerProv) {
      const totalTrials = state.payload.overview.trial_count ?? state.payload.trials.length;
      const totalSota = state.payload.overview.sota_row_count ?? state.payload.sotaResults.length;
      footerProv.textContent = `Schema ${state.payload.schema_version} · ${totalSota} SOTA rows · ${totalTrials} trials · Read-only SQLite export`;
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
