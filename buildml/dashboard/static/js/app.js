/**
 * BuildML EDA App: Industry readiness sheets.
 * Cockpit spine 01-08, Concept Academy, Readiness Gates, domain boards.
 * Gate marks are UI-only / in-memory (never persisted).
 *
 * Shared learn presentation: import from ./learn_ui.js (also wired in index.html).
 * Academy / Gates view modules should import the same primitives; do not fork markup.
 */
import { hydrateIcons, iconSvg } from "./icons.js";
import { renderAcademy as renderAcademyView } from "./academy_view.js";
import {
  callout,
  equationList,
  sectionScaffold,
  whatToChange,
  wireLearnUi,
} from "./learn_ui.js";
import {
  closeGateDrawer,
  renderGatesView,
  wireGateDrawerChrome,
} from "./gates_view.js";
import {
  closeCockpitDrawer,
  renderAssumptionsBody,
  renderLedgerBody,
  wireCockpitDrawerChrome,
  wireCockpitSheet,
} from "./cockpit_view.js";

const state = {
  meta: null,
  chartRequests: new Map(),
  academyRequest: null,
  route: "cockpit",
  navigationId: 0,
  sort: { table: null, key: null, dir: "asc" },
  profileColumnQueries: Object.create(null),
  // Ephemeral only: cleared on refresh. Never written to the server or disk.
  gateSessionMarks: Object.create(null),
  gateFilter: "all",
  activeGateIdRef: { current: null },
  academyMode: "all",
  academyStages: [],
  academyQuery: "",
  sectionFilter: "",
};

const main = () => document.getElementById("main");
const offlineBundle = () => window.__BUILDML_OFFLINE__ || null;
const boardTableRows = new Map();

function currentTheme() {
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
}

async function api(path) {
  const offline = offlineBundle();
  if (offline) return offlineApi(path, offline);
  const response = await fetch(path);
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed: ${path}`);
  }
  return response.json();
}

function offlineApi(path, bundle) {
  const url = new URL(path, "http://offline.local");
  const pathname = url.pathname;
  if (pathname === "/api/meta") return structuredClone(bundle.meta);
  if (pathname === "/api/cockpit") return structuredClone(bundle.cockpit);
  if (pathname === "/api/gates") return structuredClone(bundle.gates || bundle.domains?.gates?.gates);
  if (pathname === "/api/charts") {
    const theme = url.searchParams.get("theme") || currentTheme();
    return structuredClone(theme === "dark" ? bundle.charts_dark : bundle.charts_light);
  }
  if (pathname.startsWith("/api/charts/")) {
    const chartId = decodeURIComponent(pathname.slice("/api/charts/".length));
    const theme = url.searchParams.get("theme") || currentTheme();
    const catalog = theme === "dark" ? bundle.charts_dark : bundle.charts_light;
    if (!catalog?.[chartId]) throw new Error(`Unknown chart: ${chartId}`);
    return { id: chartId, figure: structuredClone(catalog[chartId]) };
  }
  if (pathname.startsWith("/api/domains/")) {
    const key = decodeURIComponent(pathname.slice("/api/domains/".length));
    const payload = bundle.domains?.[key];
    if (!payload) throw new Error(`Unknown domain: ${key}`);
    return structuredClone(payload);
  }
  if (pathname === "/api/concepts") {
    const q = (url.searchParams.get("q") || "").trim().toLowerCase();
    let items = bundle.concepts || [];
    if (q) {
      items = items.filter(
        (item) =>
          item.key.includes(q) ||
          item.title.toLowerCase().includes(q) ||
          item.summary.toLowerCase().includes(q) ||
          (item.details || []).some((detail) => String(detail).toLowerCase().includes(q)),
      );
    }
    return { count: items.length, concepts: structuredClone(items) };
  }
  if (pathname.startsWith("/api/concepts/")) {
    const key = decodeURIComponent(pathname.slice("/api/concepts/".length));
    const detail = bundle.concept_details?.[key];
    if (!detail) throw new Error(`Unknown concept: ${key}`);
    return structuredClone(detail);
  }
  if (pathname === "/api/search") {
    const needle = (url.searchParams.get("q") || "").trim().toLowerCase();
    const findings = (bundle.report?.findings || []).filter((item) => {
      const blob = `${item.title || ""} ${item.detail || ""} ${item.key || ""}`.toLowerCase();
      return blob.includes(needle);
    });
    const concepts = (bundle.concepts || []).filter(
      (item) =>
        item.key.includes(needle) ||
        item.title.toLowerCase().includes(needle) ||
        item.summary.toLowerCase().includes(needle),
    );
    const domains = (bundle.meta?.domains || []).filter(
      (item) =>
        item.key.includes(needle) ||
        item.title.toLowerCase().includes(needle) ||
        item.short.toLowerCase().includes(needle),
    );
    return {
      query: url.searchParams.get("q") || "",
      findings: findings.slice(0, 30),
      concepts: concepts.slice(0, 30),
      domains,
    };
  }
  if (pathname.startsWith("/api/export/")) {
    throw new Error("CSV/PDF export requires the live EDA App server.");
  }
  throw new Error(`Offline snapshot has no route for ${path}`);
}

function toast(message) {
  const el = document.getElementById("toast");
  el.hidden = false;
  el.textContent = message;
  window.clearTimeout(toast._t);
  toast._t = window.setTimeout(() => {
    el.hidden = true;
  }, 2600);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function themeTokens() {
  const dark = currentTheme() === "dark";
  return {
    dark,
    ink: dark ? "#E8EEF5" : "#1d1f20",
    muted: dark ? "#9AA8B8" : "#5d5d60",
    grid: dark ? "#2A3340" : "#d4d4d7",
    hoverBg: dark ? "#171C24" : "#f5f5f8",
    accent: dark ? "#94bce3" : "#5980a6",
    critical: dark ? "#F07178" : "#B91C1C",
    series: dark
      ? ["#94bce3", "#5980a6", "#F0A35A", "#b5d9fd", "#728fab", "#FB7185", "#98989b", "#FBBF24"]
      : ["#5980a6", "#2c455d", "#B45309", "#416180", "#728fab", "#9F1239", "#424244", "#A16207"],
    heatmap: dark
      ? [
          [0.0, "#94bce3"],
          [0.5, "#1D2430"],
          [1.0, "#5980a6"],
        ]
      : [
          [0.0, "#2c455d"],
          [0.5, "#f5f5f8"],
          [1.0, "#5980a6"],
        ],
  };
}

function chartLayoutOverrides() {
  const t = themeTokens();
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: {
      family: '"Segoe UI", "Helvetica Neue", system-ui, sans-serif',
      color: t.ink,
    },
    title: { font: { color: t.ink } },
    colorway: t.series,
    hoverlabel: {
      bgcolor: t.hoverBg,
      font: { size: 12, color: t.ink },
      bordercolor: t.grid,
    },
    legend: { font: { color: t.ink } },
    uniformtext: { minsize: 10, mode: "hide" },
    coloraxis: {
      colorbar: {
        tickfont: { color: t.ink },
        title: { font: { color: t.ink } },
      },
    },
    xaxis: {
      gridcolor: t.grid,
      zeroline: false,
      automargin: true,
      tickfont: { color: t.ink },
      title: { font: { color: t.ink } },
      linecolor: t.grid,
    },
    yaxis: {
      gridcolor: t.grid,
      zeroline: false,
      automargin: true,
      tickfont: { color: t.ink },
      title: { font: { color: t.ink } },
      linecolor: t.grid,
    },
    meta: {
      buildml_theme: t.dark ? "dark" : "light",
      annotation_color: t.muted,
      heatmap: t.heatmap,
      accent: t.accent,
      critical: t.critical,
    },
  };
}

function ensureCharts() {
  const theme = currentTheme();
  if (!state.chartRequests.has(theme)) {
    const request = api(`/api/charts?theme=${encodeURIComponent(theme)}`).catch((error) => {
      state.chartRequests.delete(theme);
      throw error;
    });
    state.chartRequests.set(theme, request);
  }
  return state.chartRequests.get(theme);
}

function themedLayout(baseLayout) {
  const overrides = chartLayoutOverrides();
  const base = baseLayout || {};
  const axis = (config, theme) => {
    const title = typeof config?.title === "string" ? { text: config.title } : config?.title;
    return {
      ...config,
      ...theme,
      tickfont: { ...config?.tickfont, ...theme.tickfont },
      title: { ...title, font: { ...title?.font, ...theme.title.font } },
    };
  };
  const layout = {
    ...base,
    ...overrides,
    title:
      typeof base.title === "object"
        ? { ...base.title, font: { ...(base.title.font || {}), color: overrides.font.color } }
        : { text: base.title, font: { color: overrides.font.color } },
    xaxis: axis(base.xaxis, overrides.xaxis),
    yaxis: axis(base.yaxis, overrides.yaxis),
    legend: { ...(base.legend || {}), ...overrides.legend },
    hoverlabel: { ...(base.hoverlabel || {}), ...overrides.hoverlabel },
    uniformtext: { ...(base.uniformtext || {}), ...overrides.uniformtext },
  };
  if (Array.isArray(base.annotations)) {
    const muted = overrides.meta.annotation_color;
    layout.annotations = base.annotations
      .filter((item) => item.name !== "buildml-footnote")
      .map((item) => ({ ...item, font: { ...item.font, color: muted } }));
  }
  for (const key of Object.keys(base)) {
    if (/^xaxis\d+$/.test(key)) layout[key] = axis(base[key], overrides.xaxis);
    if (/^yaxis\d+$/.test(key)) layout[key] = axis(base[key], overrides.yaxis);
  }
  return layout;
}

function showChartNote(element, layout) {
  if (!element) return;
  const note = layout?.annotations?.find((item) => item.name === "buildml-footnote")?.text;
  element.textContent = note || "";
  element.hidden = !note;
}

function themeTraceData(data) {
  const t = themeTokens();
  if (!Array.isArray(data)) return data;
  return data.map((trace, index) => {
    const next = { ...trace };
    if (next.type === "heatmap" || next.type === "heatmapgl") {
      next.colorscale = t.heatmap;
      next.colorbar = {
        ...(next.colorbar || {}),
        tickfont: { color: t.ink },
        title: {
          ...((next.colorbar && next.colorbar.title) || {}),
          font: { color: t.ink },
        },
      };
    }
    if (next.type === "bar") {
      next.constraintext = next.constraintext === "hide" ? "none" : next.constraintext || "none";
      next.cliponaxis = false;
      if (next.textposition === "outside" || !next.textposition) {
        next.textposition = "outside";
      }
    }
    if (!next.marker && (next.type === "bar" || next.type === "scatter")) {
      next.marker = { color: t.series[index % t.series.length] };
    }
    return next;
  });
}

async function renderChart(host, chartId) {
  host.setAttribute("data-chart-id", chartId);
  const card = host.closest("figure");
  const expand = card?.querySelector("[data-expand-chart]");
  host.innerHTML = `<div class="empty" role="status">Loading chart…</div>`;
  try {
    const charts = await ensureCharts();
    if (!host.isConnected || !host.getClientRects().length) return;
    const fig = charts[chartId];
    if (!fig?.data?.length) {
      card?.classList.add("fig-card--empty");
      const message = fig?.layout?.annotations?.[0]?.text || "Chart unavailable for this report.";
      host.innerHTML = `<div class="empty">${escapeHtml(message)}</div>`;
      return;
    }
    if (!window.Plotly) {
      host.innerHTML = `<div class="error-state">Plotly failed to load. Reinstall buildml[dashboard].</div>`;
      return;
    }
    host.innerHTML = "";
    await window.Plotly.newPlot(
      host,
      themeTraceData(fig.data),
      themedLayout(fig.layout),
      { displayModeBar: false, responsive: true },
    );
    if (host.isConnected && host.getClientRects().length) {
      await window.Plotly.Plots.resize(host);
      showChartNote(card?.querySelector(".chart-note"), fig.layout);
      if (expand) expand.hidden = false;
    }
  } catch {
    if (!host.isConnected || !host.getClientRects().length) return;
    host.innerHTML = '<div class="error-state" role="status">Could not load this chart. '
      + '<button type="button" class="btn btn-secondary">Retry</button></div>';
    host.querySelector("button").addEventListener("click", () => renderChart(host, chartId));
  }
}

async function mountCharts(root) {
  let hosts = [...root.querySelectorAll("[data-mount-chart]")];
  const unavailable = root.querySelector("[data-unavailable-charts]");
  if (unavailable && hosts.length) {
    try {
      const figures = await ensureCharts();
      if (!unavailable.isConnected) return;
      const missing = [];
      hosts = hosts.filter((host) => {
        const id = host.dataset.mountChart;
        if (figures[id]?.data?.length) return true;
        const reason = figures[id]?.layout?.annotations?.[0]?.text || "The report has no measurements for this chart.";
        missing.push(`${chartName(id)}. ${reason}`);
        host.closest("figure")?.remove();
        return false;
      });
      if (missing.length) {
        unavailable.hidden = false;
        unavailable.querySelector("div").innerHTML = listHtml(missing);
        if (!hosts.length) root.querySelector("[data-no-charts]").hidden = false;
      }
    } catch {
      // Individual chart cards show a retry when the request fails.
    }
  }
  await Promise.all(hosts.map((host) => renderChart(host, host.getAttribute("data-mount-chart"))));
}

function corners() {
  return `<i class="corner tl"></i><i class="corner tr"></i><i class="corner bl"></i><i class="corner br"></i>`;
}

function sevTag(row) {
  const label = escapeHtml(row.sev_label || row.severity || "info");
  if (row.is_blocking) return `<span class="tag tag-block">${label}</span>`;
  if (row.is_med) return `<span class="tag tag-accent">${label}</span>`;
  if (row.is_low) return `<span class="tag tag-outline">${label}</span>`;
  return `<span class="tag tag-neutral">${label}</span>`;
}

function conceptLink(key, label) {
  if (!key || key === "—") {
    return `<span class="om-slug text-muted">${escapeHtml(label || "—")}</span>`;
  }
  return `<button type="button" class="om-slug" data-concept="${escapeHtml(key)}" style="background:none;border:0;padding:0;cursor:pointer;color:var(--color-accent-700)">${escapeHtml(label || key)} →</button>`;
}

function updateChrome({ kicker, title, actionsHtml }) {
  const kickerEl = document.getElementById("sheet-kicker");
  const titleEl = document.getElementById("sheet-title");
  const actionsEl = document.getElementById("sheet-actions");
  if (kickerEl) kickerEl.textContent = kicker || "";
  if (titleEl) titleEl.textContent = title || "";
  if (actionsEl && actionsHtml != null) actionsEl.innerHTML = actionsHtml;
}

function primaryNavActions(active) {
  const offline = Boolean(offlineBundle());
  // App header: Offline HTML is the sole primary export. CSV/PDF stay on API
  // routes for automation; Static EDA keeps its own print/PDF path.
  const offlineHtml = offline
    ? `<span class="sheet-note">Offline report</span>`
    : `<a class="btn btn-primary blueprint" id="html-download" href="/api/export/html" title="Save this report as an HTML file">${corners()}Download offline report</a>`;

  if (active === "cockpit") {
    return `
      <a class="btn btn-ghost" href="#/gates">Readiness gates →</a>
      <a class="btn btn-ghost" href="#/academy">Concept academy →</a>
      ${offlineHtml}`;
  }
  if (active === "gates") {
    return `
      <a class="btn btn-ghost" href="#/cockpit">← Readiness sheet</a>
      <a class="btn btn-ghost" href="#/academy">Concept academy →</a>
      ${offlineHtml}`;
  }
  if (active === "academy") {
    return `
      <a class="btn btn-ghost" href="#/cockpit">← Readiness sheet</a>
      <a class="btn btn-ghost" href="#/gates">Readiness gates →</a>
      ${offlineHtml}`;
  }
  return `
    <a class="btn btn-ghost" href="#/cockpit">← Readiness sheet</a>
    <a class="btn btn-ghost" href="#/gates">Gates</a>
    <a class="btn btn-ghost" href="#/academy">Academy</a>
    ${offlineHtml}`;
}

function renderBoardNav() {
  const nav = document.getElementById("domain-nav");
  if (!nav) return;
  const primary = new Set(["cockpit", "gates", "academy"]);
  const domains = state.meta?.domains || [];
  const primaryLinks = domains.filter((d) => primary.has(d.key));
  const secondary = domains.filter((d) => !primary.has(d.key));
  nav.innerHTML = [
    ...primaryLinks.map((domain) => {
      const current = domain.key === state.route ? ' aria-current="page"' : "";
      return `<a href="#/${escapeHtml(domain.key)}"${current}>${escapeHtml(domain.title)}</a>`;
    }),
    secondary.length
      ? `<span class="om-mono om-kick" style="margin-left:var(--space-2)">Boards</span>`
      : "",
    ...secondary.map((domain) => {
      const current = domain.key === state.route ? ' aria-current="page"' : "";
      return `<a href="#/${escapeHtml(domain.key)}"${current}>${escapeHtml(domain.title)}</a>`;
    }),
  ].join("");
}

const chartNames = {
  severity_map: "Findings by severity", missing_rates: "Missing values by column",
  role_summary: "Column roles", skew_profile: "Asymmetry in numeric columns",
  quartile_spread: "Spread of numeric values", normality_flags: "Normality checks",
  cardinality_entropy: "Distinct and common categorical values", mi_vs_target: "Mutual information with the target",
  correlation_heatmap: "Pearson correlations", spearman_heatmap: "Spearman rank correlations",
  cramers_v_bars: "Associations between categories", vif_bars: "Variance inflation by feature",
  pca_variance: "Variation captured by principal components", target_balance: "Target distribution",
  drift_flags: "Training and test differences", outlier_rates: "Values outside quartile fences",
  outlier_bounds: "Lower and upper quartile fences", zscore_outlier_rates: "Values far from the mean",
  multivariate_anomaly: "Unusual combinations of values",
};

const chartName = (id) => chartNames[id] || id.replaceAll("_", " ");

const chartTopics = {
  severity_map: ["cockpit", "findings"], missing_rates: ["quality", "missing values"],
  role_summary: ["quality", "column roles"], skew_profile: ["features", "feature profiles"],
  quartile_spread: ["features", "numeric profiles"], normality_flags: ["features", "distribution checks"],
  cardinality_entropy: ["features", "categorical profiles"], mi_vs_target: ["relationships", "target associations"],
  correlation_heatmap: ["relationships", "linear associations"], spearman_heatmap: ["relationships", "rank associations"],
  cramers_v_bars: ["relationships", "categorical associations"], vif_bars: ["multivariate", "variance inflation"],
  pca_variance: ["multivariate", "principal components"], target_balance: ["target", "target values"],
  drift_flags: ["target", "training and test comparisons"], outlier_rates: ["outliers", "outlier counts"],
  outlier_bounds: ["outliers", "outlier boundaries"], zscore_outlier_rates: ["outliers", "outlier counts"],
  multivariate_anomaly: ["outliers", "unusual combinations"],
};

function figureCards(ids, { summarizeUnavailable = false, linkBoards = false } = {}) {
  if (!ids?.length) return "";
  return `
    <div class="figure-grid">
      ${ids
        .map(
          (id) => `
        <figure class="fig-card blueprint">
          ${corners()}
          <figcaption>${escapeHtml(chartName(id))}</figcaption>
          <div class="chart-actions">
            <button type="button" class="btn btn-ghost om-mono" data-expand-chart="${escapeHtml(id)}" aria-label="Expand ${escapeHtml(chartName(id))}" style="font-size:11px" hidden>Expand</button>
          </div>
          <div class="chart-host" data-mount-chart="${escapeHtml(id)}"></div>
          <p class="chart-note" hidden></p>
          ${linkBoards && chartTopics[id] ? `<p class="sheet-note"><a href="#/${chartTopics[id][0]}">Read about ${chartTopics[id][1]}</a></p>` : ""}
        </figure>`,
        )
        .join("")}
    </div>
    ${summarizeUnavailable ? `
      <p class="sheet-note" data-no-charts hidden>This report has no charts for this board.</p>
      <details class="gate-learn__details" data-unavailable-charts hidden>
        <summary>Charts without results</summary>
        <div class="gate-learn__details-body"></div>
      </details>` : ""}`;
}

/* ── Cockpit (EDA Sheet - Cockpit) ─────────────────────────────── */

async function renderCockpit() {
  const navigationId = state.navigationId;
  const data = await api("/api/cockpit");
  if (navigationId !== state.navigationId) return;
  const sheet = data.sheet || {};
  const kpis = sheet.kpis || {};
  const register = sheet.register || [];
  const assumptions = sheet.assumptions || [];
  const ledger = sheet.ledger || [];
  const sequence = sheet.sequence || [];
  const domainBriefs = sheet.domain_briefs || [];
  const methods = sheet.methods || [];
  const degraded = sheet.degraded || [];
  const narrative = sheet.narrative || data.narrative || [];
  const meta = sheet.spine_meta || {};
  const adapt = sheet.adapt || data.adapt || {};
  const chartIds = sheet.chart_ids || data.chart_ids || [];
  const version = kpis.version || "";
  const engine = kpis.engine || data.overview?.engine || adapt.engine || "pandas";
  const warnings = data.warnings || [];

  updateChrome({
    kicker: `BuildML ${version} · Exploratory data analysis · ${engine}`,
    title: "Command cockpit readiness sheet",
    actionsHtml: primaryNavActions("cockpit"),
  });

  const adaptChips = [
    adapt.target_column
      ? `Target “${adapt.target_column}”`
      : "Target unassigned",
    adapt.task === "classification" && adapt.n_classes != null
      ? `Classification with ${adapt.n_classes} ${adapt.n_classes === 1 ? "class" : "classes"}`
      : adapt.task,
    adapt.eligible_features
      ? `${adapt.eligible_features.length} ${adapt.eligible_features.length === 1 ? "feature" : "features"} included`
      : null,
  ].filter(Boolean);

  const registerBody = `
        <div class="table-wrap">
        <table class="table table--fit table--register">
          <thead>
            <tr>
              <th class="col-sev">Sev</th>
              <th class="col-key">Finding</th>
              <th class="col-detail">What the report found</th>
              <th class="col-evidence">Affected columns</th>
              <th class="col-concept">Concept</th>
            </tr>
          </thead>
          <tbody>
            ${
              register.length
                ? register
                    .map((row) => {
                      const cols = row.affected_columns || [];
                      const chips = cols.length
                        ? `<div class="col-chips">${cols
                            .slice(0, 8)
                            .map(
                              (c) =>
                                `<span class="col-chip om-mono" title="${escapeHtml(String(c))}">${escapeHtml(String(c))}</span>`,
                            )
                            .join("")}${
                            cols.length > 8
                              ? `<span class="col-chip om-mono text-muted">+${cols.length - 8}</span>`
                              : ""
                          }</div>`
                        : "";
                      return `
              <tr id="${escapeHtml(row.anchor || "")}" class="cockpit-register-row"
                  data-finding-key="${escapeHtml(row.key || "")}">
                <td class="col-sev">${sevTag(row)}</td>
                <td class="cell-wrap cell-wrap--key">
                  <button type="button" class="cockpit-finding-link" data-cockpit-open="finding"
                    data-finding-key="${escapeHtml(row.key || "")}">${escapeHtml(row.teaching?.title || row.title)}</button>
                </td>
                <td class="cell-wrap cell-wrap--prose">
                  ${escapeHtml(row.teaching?.means || row.detail)}
                </td>
                <td class="cell-wrap cell-wrap--evidence">
                  ${chips || "—"}
                </td>
                <td class="cell-wrap cell-wrap--concept">${conceptLink(row.concept_key || row.concept, row.concept_title || row.concept)}</td>
              </tr>`;
                    })
                    .join("")
                : `<tr><td colspan="5" class="text-muted">No findings raised for this frame.</td></tr>`
            }
          </tbody>
        </table>
        </div>
        ${
          narrative.length
            ? `<details class="sheet-details" style="margin-top:var(--space-3)"><summary class="om-mono om-kick">Narrative summary · ${narrative.length}</summary><ul class="sheet-bullets">${narrative
                .map((line) => `<li>${escapeHtml(line)}</li>`)
                .join("")}</ul></details>`
            : ""
        }`;

  const assumptionsBody = renderAssumptionsBody(
    assumptions,
    sheet.assumptions_purpose || {},
  );
  const ledgerBody = renderLedgerBody(
    ledger,
    sheet.ledger_purpose || {},
    sheet.ledger_glossary || {},
  );

  const relatedFindings = new Map(register.map((row) => [row.key, row]));
  const sequenceBody = `
        <div class="table-wrap">
        <table class="table table--fit table--sequence">
          <thead>
            <tr>
              <th class="col-n">#</th>
              <th class="col-priority">Priority</th>
              <th class="col-action">What to check</th>
              <th class="col-call">Python reference</th>
              <th class="col-based">Report finding</th>
            </tr>
          </thead>
          <tbody>
            ${
              sequence.length
                ? sequence
                    .map(
                      (r) => `
              <tr>
                <td class="om-mono col-n" style="font-size:12px">${escapeHtml(r.n)}</td>
                <td class="cell-wrap" style="font-size:11px">${escapeHtml({ BEFORE_MODELING: "Before fitting", NEXT: "Follow up" }[r.when] || r.when)}</td>
                <td class="cell-wrap cell-wrap--prose">
                  ${escapeHtml(r.title)}
                  ${r.rationale ? `<div class="sheet-note sheet-note--inline">${escapeHtml(r.rationale)}</div>` : ""}
                  ${(r.caveats || []).length
                    ? `<div class="sheet-note">${escapeHtml((r.caveats || []).join(" · "))}</div>`
                    : ""}
                </td>
                <td class="cell-wrap" style="font-size:11px">${r.call?.trim() && r.call.trim() !== "-" ? `<code>${escapeHtml(r.call)}</code>` : "—"}</td>
                <td class="cell-wrap" style="font-size:11px">${(r.basis_keys || []).map((key) => {
                  const row = relatedFindings.get(key);
                  return row ? `<button type="button" class="cockpit-finding-link" data-cockpit-open="finding" data-finding-key="${escapeHtml(key)}">${escapeHtml(row.teaching?.title || row.title)}</button>` : "";
                }).filter(Boolean).join(" ") || "—"}</td>
              </tr>`,
                    )
                    .join("")
                : `<tr><td colspan="5" class="text-muted">No recommendations produced.</td></tr>`
            }
          </tbody>
        </table>
        </div>
        ${whatToChange(sheet.what_to_change || [], { title: "Changes to consider" })}`;

  const domainsBody = `
        <div class="domain-brief-grid">
          ${
            domainBriefs.length
              ? domainBriefs
                  .map(
                    (brief) => `
            <article class="domain-brief blueprint">
              ${corners()}
              <header class="domain-brief__head">
                <h5>${escapeHtml(brief.title || brief.key || "")}</h5>
                <a class="om-slug" href="#/${escapeHtml(brief.board || brief.key || "")}">Board →</a>
              </header>
              <p class="domain-brief__summary">${escapeHtml(brief.summary || "")}</p>
              <ul class="sheet-bullets">
                ${(brief.highlights || [])
                  .filter(Boolean)
                  .map((h) => `<li>${escapeHtml(h)}</li>`)
                  .join("")}
              </ul>
              ${(brief.metrics || []).length
                ? `<div class="domain-brief__metrics">${(brief.metrics || [])
                    .map(
                      (m) =>
                        `<div class="om-led" title="${escapeHtml(`${m.k} — ${m.v}`)}"><span class="om-led__key om-mono" title="${escapeHtml(m.k)}">${escapeHtml(m.k)}</span><span class="om-led__val om-mono" title="${escapeHtml(m.v)}">${escapeHtml(m.v)}</span></div>`,
                    )
                    .join("")}</div>`
                : ""}
              ${(brief.findings || []).length
                ? `<details class="sheet-details"><summary class="om-mono om-kick">Linked findings · ${(brief.findings || []).length}</summary><ul class="sheet-bullets">${(brief.findings || [])
                    .map((f) => `<li>${escapeHtml(f)}</li>`)
                    .join("")}</ul></details>`
                : ""}
            </article>`,
                  )
                  .join("")
              : `<p class="text-muted">No domain boards produced measurable briefs for this frame.</p>`
          }
        </div>`;

  const figuresBody = chartIds.length
    ? figureCards(chartIds)
    : `<p class="text-muted">No figures are available for this session. Check which analyses ran and whether their required data is available.</p>`;

  const methodStatusCounts = methods.reduce(
    (acc, card) => {
      const s = card.status || "skipped";
      acc[s] = (acc[s] || 0) + 1;
      return acc;
    },
    {},
  );
  const methodsBody = `
        <div class="methods-legend" aria-label="Analyzer status counts">
          <span class="tag tag-accent">Ran · ${methodStatusCounts.ran || 0}</span>
          <span class="tag tag-outline">Skipped · ${methodStatusCounts.skipped || 0}</span>
          <span class="tag tag-neutral">Not applicable · ${methodStatusCounts.not_applicable || 0}</span>
        </div>
        <div class="methods-grid">
          ${
            methods.length
              ? methods
                  .map((card) => {
                    const status = card.status || "skipped";
                    const label =
                      status === "ran"
                        ? "Ran"
                        : status === "not_applicable"
                          ? "Not applicable"
                          : "Skipped";
                    const tagCls =
                      status === "ran"
                        ? "tag-accent"
                        : status === "not_applicable"
                          ? "tag-neutral"
                          : "tag-outline";
                    return `
            <article class="method-card blueprint" data-status="${escapeHtml(status)}">
              ${corners()}
              <header class="method-card__head">
                <h5>${escapeHtml(card.family || "")}</h5>
                <span class="tag ${tagCls}">${escapeHtml(label)}</span>
              </header>
              <p>${escapeHtml(card.summary || "")}</p>
              ${card.why ? `<p class="text-muted"><span class="assumption-card__label">Why</span> ${escapeHtml(card.why)}</p>` : ""}
              ${card.detail ? `<details class="sheet-details"><summary class="om-mono om-kick">Technical detail</summary><p class="om-mono" style="font-size:11.5px">${escapeHtml(card.detail)}</p></details>` : ""}
            </article>`;
                  })
                  .join("")
              : `<p class="text-muted">Methods catalog unavailable.</p>`
          }
        </div>
        ${callout(
          "advanced",
          "Associations describe co-occurrence, not causality. Empty analyzer sections are omitted from figures and ledger groups rather than filled with placeholders.",
          { title: "Caveats" },
        )}`;

  const degradedBody = `
        <div class="table-wrap">
        <table class="table table--fit table--degraded">
          <thead><tr><th class="col-analysis">Analysis</th><th class="col-reason">Reason</th></tr></thead>
          <tbody>
            ${
              degraded.length
                ? degraded
                    .map(
                      (row) => `
              <tr>
                <td class="om-mono cell-wrap" style="font-size:12px">${escapeHtml(row.analysis)}</td>
                <td class="cell-wrap cell-wrap--prose">${escapeHtml(row.reason)}</td>
              </tr>`,
                    )
                    .join("")
                : `<tr><td colspan="2" class="text-muted">No degraded or skipped analyses were recorded.</td></tr>`
            }
          </tbody>
        </table>
        </div>`;

  main().innerHTML = `
    <section class="kpi-strip blueprint">
      ${corners()}
      <div class="kpi">
        <div class="kpi__label">Readiness</div>
        <div class="kpi__value">${escapeHtml(kpis.readiness || data.readiness?.status || "—")}</div>
        <div class="kpi__note">${escapeHtml(kpis.readiness_note || "")}</div>
      </div>
      <div class="kpi">
        <div class="kpi__label">${kpis.profile_scope ? "Dataset profile" : "Detailed analysis rows"}</div>
        <div class="kpi__value om-mono">${escapeHtml(kpis.profile_scope || kpis.scope || "—")}</div>
        <div class="kpi__note">${escapeHtml(kpis.profile_note || kpis.scope_note || "")}</div>
      </div>
      <div class="kpi">
        <div class="kpi__label">Completeness</div>
        <div class="kpi__value om-mono">${escapeHtml(kpis.completeness || "—")}</div>
        <div class="kpi__note">${escapeHtml(kpis.completeness_note || "")}</div>
      </div>
      <div class="kpi">
        <div class="kpi__label">Runtime</div>
        <div class="kpi__value om-mono">${escapeHtml(kpis.runtime || engine)}</div>
        <div class="kpi__note">${escapeHtml(kpis.runtime_note || "")}</div>
      </div>
    </section>

    <p class="lead">Open a finding to see what was measured and what to check next. Use Readiness gates for decisions that need more evidence or your judgment.</p>

    <div class="adapt-strip" aria-label="Report details">
      <div class="adapt-strip__label">Report details</div>
      <div class="adapt-strip__chips">
        ${adaptChips.map((chip) => `<span class="adapt-chip">${escapeHtml(chip)}</span>`).join("")}
      </div>
    </div>

    ${warnings.length ? `
      <details class="sheet-details">
        <summary>How this report was run</summary>
        <ul>${warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul>
      </details>` : ""}

    ${sectionScaffold({ n: "01", title: "Findings register", meta: meta.register, bodyHtml: registerBody })}
    ${sectionScaffold({
      n: "02",
      title: (sheet.assumptions_purpose && sheet.assumptions_purpose.title) || "What each finding assumes",
      meta: meta.assumptions,
      bodyHtml: assumptionsBody,
      id: "cockpit-section-assumptions",
    })}
    ${sectionScaffold({
      n: "03",
      title: (sheet.ledger_purpose && sheet.ledger_purpose.title) || "Ledger - every computed number",
      meta: meta.ledger,
      bodyHtml: ledgerBody,
      id: "cockpit-section-ledger",
    })}
    ${sectionScaffold({ n: "04", title: "Suggested next steps", meta: meta.sequence, bodyHtml: sequenceBody })}
    ${sectionScaffold({ n: "05", title: "Explore the analysis boards", meta: meta.domains, bodyHtml: domainsBody })}
    ${sectionScaffold({ n: "06", title: "Charts", meta: meta.figures, bodyHtml: figuresBody })}
    ${sectionScaffold({ n: "07", title: "Methods and limitations", meta: meta.methods, bodyHtml: methodsBody })}
    ${sectionScaffold({ n: "08", title: "Analyses with limits or no results", meta: meta.degraded, bodyHtml: degradedBody })}
  `;
  wireConceptChips(main());
  wireLearnUi(main());
  wireCockpitSheet(main(), sheet, {
    onOpenConcept: openConcept,
    onCloseSiblings: () => {
      closeGateDrawer();
      closeConcept();
    },
  });
  void mountCharts(main());
}

/* ── Gates (EDA Sheet - Readiness Gates) ───────────────────────── */

async function renderGates() {
  const navigationId = state.navigationId;
  const data = await api("/api/gates");
  if (navigationId !== state.navigationId) return;
  const version = state.meta?.session?.version || "";
  const engine = state.meta?.overview?.engine || "pandas";

  const toggleMark = (id) => {
    if (state.gateSessionMarks[id]) {
      delete state.gateSessionMarks[id];
      toast("Reminder removed");
    } else {
      state.gateSessionMarks[id] = true;
      toast("Reminder added for this tab");
    }
    void renderGates();
  };

  renderGatesView(main(), data, {
    sessionMarks: state.gateSessionMarks,
    filter: state.gateFilter || "all",
    activeGateIdRef: state.activeGateIdRef,
    onFilter: (key) => {
      state.gateFilter = key;
      void renderGates();
    },
    onToggleMark: toggleMark,
    onOpenConcept: (key, opener) => {
      closeGateDrawer();
      state.activeGateIdRef.current = null;
      void openConcept(key, opener);
    },
    onToast: toast,
    onChrome: ({ outstanding, total }) => {
      updateChrome({
        kicker: `${engine} ${version} · ${outstanding} of ${total} checks need attention`,
        title: "Readiness gates",
        actionsHtml: primaryNavActions("gates"),
      });
    },
  });
}

/* ── Academy (EDA Sheet - Academy) ─────────────────────────────── */

async function renderAcademy(query) {
  const navigationId = state.navigationId;
  if (typeof query === "string") state.academyQuery = query;
  if (!state.academyRequest) {
    state.academyRequest = api("/api/domains/academy").catch((error) => {
      state.academyRequest = null;
      throw error;
    });
  }
  await renderAcademyView({
    main,
    academy: state.academyRequest,
    updateChrome,
    primaryNavActions,
    wireConceptChips,
    toast,
    state,
    isCurrent: () => navigationId === state.navigationId,
  });
}

/* ── Domain boards (secondary sheets) ──────────────────────────── */

function tableFromRows(rows, tableId) {
  if (!rows?.length) return `<div class="empty" style="margin:0">No tabular evidence in this section.</div>`;
  boardTableRows.set(tableId, rows);
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  let sorted = [...rows];
  const sortedKey = state.sort.table === tableId ? state.sort.key : null;
  if (sortedKey && keys.includes(sortedKey)) {
    sorted.sort((a, b) => {
      const av = a[state.sort.key];
      const bv = b[state.sort.key];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (typeof av === "number" && typeof bv === "number") {
        return state.sort.dir === "asc" ? av - bv : bv - av;
      }
      return state.sort.dir === "asc"
        ? String(av).localeCompare(String(bv))
        : String(bv).localeCompare(String(av));
    });
  }
  return `
    <div data-board-table>
    <div class="table-wrap" role="region" aria-label="Scrollable results" tabindex="0">
      <table class="table table--fit" id="${tableId}">
        <thead><tr>${keys
          .map(
            (key) =>
              `<th scope="col"${key === sortedKey ? ` aria-sort="${state.sort.dir === "asc" ? "ascending" : "descending"}"` : ""}><button class="board-sort" type="button" data-sort-key="${escapeHtml(key)}">${escapeHtml(key)}${key === sortedKey ? ` <span aria-hidden="true">${state.sort.dir === "asc" ? "↑" : "↓"}</span>` : ""}</button></th>`,
          )
          .join("")}</tr></thead>
        <tbody>${sorted
          .slice(0, 200)
          .map(
            (row) =>
              `<tr>${keys
                .map(
                  (key) =>
                    `<td class="cell-wrap">${escapeHtml(formatCell(row[key], key))}</td>`,
                )
                .join("")}</tr>`,
          )
          .join("")}</tbody>
      </table>
    </div>
    ${sorted.length > 200 ? `<p class="sheet-note">Showing the first 200 of ${sorted.length.toLocaleString()} rows.</p>` : ""}
    </div>
  `;
}

function formatCell(value, label) {
  if (value == null) return "—";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") {
    if (label.endsWith("(%)")) {
      if (value > 0 && value < 0.1) return "<0.1%";
      if (value < 100 && value > 99.9) return ">99.9%";
      return value.toLocaleString(undefined, { maximumFractionDigits: 1 }) + "%";
    }
    return Number.isInteger(value) ? value.toLocaleString() : String(Number(value.toPrecision(4)));
  }
  return String(value);
}

const percent = (fraction) => fraction == null ? null : 100 * fraction;

function analysisTables(domain, sections) {
  const table = (id, title, rows, note = "") => ({ id, title, rows, note });
  const readRows = (items, labels) => (items || []).map((row) => Object.fromEntries(
    Object.entries(labels).map(([key, label]) => [label, row[key]]),
  ));

  if (domain === "quality") {
    const q = sections.quality || {};
    const flags = [
      ["Constant", q.constant_columns], ["Nearly constant", q.quasi_constant_columns],
      ["Possible identifier", q.id_like_columns], ["Many distinct categories", q.high_cardinality_columns],
      ["Mixed value formats", q.mixed_type_suspect_columns],
    ];
    return [
      table("missing-values", "Missing values by column", Object.entries(q.missing_rate_by_column || {})
        .map(([column, rate]) => ({ Column: column, "Missing values": q.missing_by_column?.[column], "Missing share (%)": percent(rate) }))
        .sort((a, b) => (b["Missing share (%)"] ?? -1) - (a["Missing share (%)"] ?? -1)),
      "The share uses all report rows for each column."),
      table("quality-flags", "Columns to review", flags.flatMap(([flag, columns]) => (columns || []).map(
        (column) => ({ Column: typeof column === "string" ? column : column.column || column.name, Check: flag }),
      ))),
    ];
  }
  if (domain === "features") {
    const u = sections.univariate || {};
    const entries = Object.entries(u.per_column || {});
    return [
      table("full-numeric", "Numeric summary for all rows", Object.entries(u.full_numeric_summary?.columns || {}).map(
        ([column, stats]) => ({
          Column: column, "Finite values": stats.count, Minimum: stats.min, Maximum: stats.max,
          Mean: stats.mean, "Standard deviation": stats.std, "Estimated 5th percentile": stats.q05,
          "Estimated median": stats.median, "Estimated 95th percentile": stats.q95,
        }),
      ), u.full_numeric_summary?.rows != null ? `Calculated across ${Number(u.full_numeric_summary.rows).toLocaleString()} rows in the report.` : ""),
      table("numeric-profile", "Numeric column profiles", entries.filter(([, v]) => v.kind === "numeric").map(
        ([column, v]) => ({
          Column: column, "Values measured": v.count, Minimum: v.min, "25th percentile": v.q25,
          Median: v.median, "75th percentile": v.q75, Maximum: v.max, Mean: v.mean, "Standard deviation": v.std,
        }),
      ), "These measurements use the rows selected for detailed analysis."),
      table("categorical-profile", "Other column profiles", entries.filter(([, v]) => v.kind !== "numeric").map(
        ([column, v]) => ({ Column: column, "Distinct values": v.nunique ?? v.n_unique, "Most frequent value": v.mode }),
      )),
      table("distribution-checks", "Distribution checks", entries.filter(([, v]) => v.kind === "numeric").map(
        ([column, v]) => ({
          Column: column, Skewness: v.skew, "Normality test": v.normality_method,
          "Values tested": v.normality_sample_size,
          "p-value": v.normality_pvalue, "Reason if unavailable": v.normality_reason,
        }),
      ), "A normality test compares the observed distribution with a normal distribution. Large samples can flag small departures."),
    ];
  }
  if (domain === "relationships") {
    const b = sections.bivariate || {};
    const mi = b.mutual_information_vs_target || {};
    return [
      table("full-pearson", "Requested Pearson correlations across all report rows", readRows(b.full_pearson_pairs, {
        left: "First column", right: "Second column", pearson: "Pearson correlation",
        valid_pairs: "Paired values", scope_rows: "Rows checked",
      }), "Each row used in a pair had a finite value in both columns."),
      table("pearson-pairs", "Strongest Pearson correlations in the detailed analysis", readRows(b.top_abs_pearson_pairs, {
        a: "First column", b: "Second column", corr: "Pearson correlation",
      })),
      table("categorical-pairs", "Associations between categories", readRows(b.categorical_pairs, {
        a: "First column", b: "Second column", cramers_v: "Cramér’s V",
      })),
      table("target-association", "Mutual information with the target", (Array.isArray(mi)
        ? mi.map((row) => [row.feature, row.mi])
        : Object.entries(mi)).map(([feature, value]) => ({ Feature: feature, "Mutual information (nats)": value }))
        .sort((a, b) => b["Mutual information (nats)"] - a["Mutual information (nats)"])),
    ];
  }
  if (domain === "multivariate") {
    const m = sections.multivariate || {};
    const pca = m.pca || {};
    const vif = Array.isArray(m.vif) ? m.vif : Object.entries(m.vif || {}).map(([column, value]) => (
      typeof value === "object" && value ? { column, ...value } : { column, vif: value }
    ));
    return [
      table("variance-inflation", "Variance inflation by feature", readRows(vif, {
        column: "Feature", vif: "Variance inflation factor", r2_other_features: "R² from other features",
      })),
      table("component-variance", "Variation captured by each principal component", (pca.explained_variance_ratio || []).map(
        (share, i) => ({
          Component: i + 1, "Variation captured (%)": percent(share),
          "Total captured so far (%)": percent(pca.cumulative_explained_variance?.[i]),
        }),
      )),
      table("correlation-groups", "Groups of related features", (m.correlation_clusters || []).map(
        (columns, i) => ({ Group: i + 1, Features: columns.join(", ") }),
      )),
    ];
  }
  if (domain === "target") {
    const target = sections.target || {};
    const t = target.summary || {};
    const d = sections.drift || {};
    const classCounts = t.class_counts || {};
    const tested = { column: "Column", train_n: "Training values", test_n: "Test values" };
    return [
      table("class-counts", "Observed class counts", Object.entries(classCounts).map(([label, count]) => ({
        Class: label, "Labelled rows": count, "Share of usable labels (%)": percent(t.class_rates?.[label]),
      })), target.class_scope_rows != null ? `Class counts cover ${Number(target.class_scope_rows).toLocaleString()} rows. Shares use rows with a recorded label.` : "Shares use rows with a recorded label."),
      table("target-numeric", "Numeric outcome summary", Object.entries({
        "Usable values": t.type === "regression_target" ? target.non_missing_target_rows : null,
        Mean: t.mean, Median: t.median, "Standard deviation": t.std,
      }).filter(([, value]) => value != null).map(([measure, value]) => ({ Measure: measure, Value: value }))),
      table("target-correlations", "Numeric features and the outcome", readRows(target.top_numeric_associations, {
        feature: "Feature", pearson: "Pearson correlation",
      })),
      table("target-comparisons", "Exploratory tests for the outcome",
        readRows(target.numeric_separation_tests || target.categorical_effect_tests, {
          feature: "Feature", pvalue: "p-value", qvalue_bh: "Adjusted p-value",
        }), "Use adjusted results when reviewing multiple comparisons."),
      table("numeric-drift", "Training and test distributions for numeric columns", readRows(d.numeric_drift, {
        ...tested, ks_stat: "KS distance", qvalue_bh: "Adjusted p-value", flag: "Flagged for review",
      })),
      table("categorical-drift", "Training and test distributions for categorical columns", readRows(d.categorical_drift, {
        ...tested, js_divergence: "Jensen–Shannon divergence", flag: "Flagged for review",
      })),
      table("drift-skipped", "Columns left out of the training and test comparison", Object.entries(d.skipped_columns || {})
        .map(([column, reason]) => ({ Column: column, Reason: reason }))),
    ];
  }
  if (domain === "outliers") {
    const data = sections.outliers || {};
    return [table("outlier-counts", "Flagged values and boundaries by column", Object.entries(data.per_column || {}).map(
      ([column, details]) => ({
        Column: column, "Values outside quartile fences": details.iqr_outlier_count,
        "Share of analysed rows (%)": percent(details.iqr_outlier_rate),
        "Lower quartile fence": details.iqr_bounds?.[0], "Upper quartile fence": details.iqr_bounds?.[1],
        "Values more than 3 standard deviations from the mean": details.zscore_abs_gt_3,
        "Share of measured values (%)": percent(details.zscore_abs_gt_3_rate),
      }),
    ), "The two rules can flag different values. Each flag is a reason to check the original record.")];
  }
  return [];
}

function renderBoardReading(guide) {
  if (!guide) return "";
  const lessons = (guide.concepts || []).map(({ key, title }) => conceptLink(key, title)).join("");
  return `
    <section class="gate-learn__section" data-board-reading>
      <h2>What this report found</h2>
      ${listHtml(guide.found)}
      ${guide.scope ? `<p class="sheet-note">${escapeHtml(guide.scope)}</p>` : ""}
      <h3>What to check next</h3>
      ${paragraphsHtml(guide.next_check)}
      <details class="gate-learn__details">
        <summary>How to read this</summary>
        <div class="gate-learn__details-body">
          ${paragraphsHtml(guide.method)}
          ${equationList(guide.equations)}
          ${lessons ? `<div class="chip-row">${lessons}</div>` : ""}
        </div>
      </details>
    </section>`;
}

async function renderDomain(domainKey) {
  const navigationId = state.navigationId;
  const data = await api(`/api/domains/${domainKey}`);
  if (navigationId !== state.navigationId) return;
  const domain = data.domain || {};
  updateChrome({
    kicker: "Exploratory data analysis",
    title: domain.title || domainKey,
    actionsHtml: primaryNavActions(domainKey),
  });

  boardTableRows.clear();
  const tables = analysisTables(domainKey, data.sections || {}).filter((table) => table.rows.length);
  const guide = data.teaching?.reading_guide;
  const search = tables.length > 0 && (domainKey === "quality" || domainKey === "features");
  const query = () => state.profileColumnQueries[domainKey] || "";
  const renderTables = () => {
    const needle = query().trim().toLowerCase();
    const matches = tables.map((table) => ({
      ...table,
      rows: needle ? table.rows.filter((row) => String(row.Column).toLowerCase().includes(needle)) : table.rows,
    })).filter((table) => table.rows.length);
    return matches.length ? matches.map((table) => `
      <section class="board-evidence">
        <h3>${escapeHtml(table.title)}</h3>
        ${table.note ? `<p class="sheet-note">${escapeHtml(table.note)}</p>` : ""}
        ${tableFromRows(table.rows, "table-" + table.id)}
      </section>
    `).join("") : '<p class="sheet-note" role="status">No columns match your search.</p>';
  };

  const chartIds = data.chart_ids || [];
  main().innerHTML = `
    <p class="lead">${escapeHtml(domain.short || "")}</p>
    ${renderBoardReading(guide)}
    ${tables.length ? `
      <section class="board-results">
        <h2>Results</h2>
        ${search ? `
          <label for="profile-column-query">Find a column</label>
          <input type="search" class="input" id="profile-column-query" value="${escapeHtml(query())}" aria-controls="profile-column-results">
        ` : ""}
        <div id="profile-column-results">${renderTables()}</div>
      </section>
    ` : ""}
    ${chartIds.length ? `<section class="board-results"><h2>Charts</h2>
      ${figureCards(chartIds, { summarizeUnavailable: true, linkBoards: domainKey === "visuals" })}
    </section>` : ""}
  `;
  document.getElementById("profile-column-query")?.addEventListener("input", (event) => {
    state.profileColumnQueries[domainKey] = event.target.value;
    const results = document.getElementById("profile-column-results");
    results.innerHTML = renderTables();
    wireTableSort(results);
  });
  wireConceptChips(main());
  wireTableSort(main());
  void mountCharts(main());
}

/* ── Concept drawer ────────────────────────────────────────────── */

function paragraphsHtml(text) {
  return String(text || "")
    .split(/\n\n+/)
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => `<p>${escapeHtml(part)}</p>`)
    .join("");
}

function listHtml(items) {
  if (!items?.length) return "";
  return `<ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`;
}

function noteTextKey(text) {
  return String(text || "").trim().replace(/\s+/g, " ").replace(/\.$/, "");
}

function conceptSection(title, itemsOrText, seen, notationHtml = "") {
  const isList = Array.isArray(itemsOrText);
  const parts = isList ? itemsOrText : String(itemsOrText || "").split(/\n\n+/);
  const unique = parts.filter((part) => {
    const key = noteTextKey(part);
    if (!key || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  if (!unique.length && !notationHtml) return "";
  const body = isList ? listHtml(unique) : paragraphsHtml(unique.join("\n\n"));
  return `<div class="drawer-section"><h3>${escapeHtml(title)}</h3>${body}${notationHtml}</div>`;
}

let conceptOpener = null;
let conceptRequest = 0;

async function openConcept(key, opener) {
  const request = ++conceptRequest;
  let data;
  try {
    data = await api(`/api/concepts/${encodeURIComponent(key)}`);
  } catch {
    if (request === conceptRequest) toast("This concept note is unavailable in this report.");
    return;
  }
  if (request !== conceptRequest) return;
  if (opener && !opener.closest("#concept-drawer")) conceptOpener = opener;
  const note = data.concept || {};
  const drawer = document.getElementById("concept-drawer");
  const backdrop = document.getElementById("drawer-backdrop");
  const seen = new Set([noteTextKey(note.summary)]);
  const blocks = [
    ["Definition", note.definition || note.details?.[0]],
    ["Worked example", note.worked_example_pattern],
    ["Intuition", note.intuition],
    ["Formal idea", data.notation?.text ?? note.formal_idea, equationList(data.notation?.equations)],
    ["Why it matters", note.why_it_matters],
    ["How BuildML uses it", note.how_buildml_uses],
    ["How to interpret outputs", note.interpretation_rules || note.interpretation],
    ["Assumptions", note.assumptions],
    ["Failure modes", note.failure_modes],
    ["Anti-patterns", note.anti_patterns],
    ["Details", !note.intuition && !note.formal_idea ? note.details : []],
  ].map(([title, content, notationHtml]) => conceptSection(title, content, seen, notationHtml));
  document.getElementById("drawer-title").textContent = note.title || key;
  document.getElementById("drawer-body").innerHTML = `
    ${note.summary ? `<div class="drawer-section"><p><strong>${escapeHtml(note.summary)}</strong></p></div>` : ""}
    ${blocks.join("")}
    <div class="drawer-section">
      <h3>Related concepts</h3>
      <div class="chip-row">${(data.related || [])
        .map(
          (item) =>
            `<button type="button" class="om-chip" data-concept="${escapeHtml(item.key)}">${escapeHtml(item.title)}</button>`,
        )
        .join("") || '<span class="text-muted">None listed.</span>'}</div>
    </div>
  `;
  drawer.classList.add("open");
  drawer.inert = false;
  drawer.setAttribute("aria-hidden", "false");
  drawer.setAttribute("role", "dialog");
  drawer.setAttribute("aria-modal", "true");
  drawer.setAttribute("aria-labelledby", "drawer-title");
  backdrop.hidden = false;
  document.body.style.overflow = "hidden";
  wireConceptChips(document.getElementById("drawer-body"));
  document.getElementById("drawer-close")?.focus();
  document.getElementById("app").inert = true;
}

function closeConcept() {
  const drawer = document.getElementById("concept-drawer");
  conceptRequest++;
  const wasOpen = drawer.classList.contains("open");
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  drawer.inert = true;
  document.getElementById("drawer-backdrop").hidden = true;
  document.body.style.overflow = "";
  if (wasOpen) {
    document.getElementById("app").inert = false;
    if (conceptOpener?.isConnected) conceptOpener.focus();
  }
  conceptOpener = null;
}

function wireConceptChips(root) {
  root.querySelectorAll("[data-concept]").forEach((node) => {
    node.addEventListener("click", () => void openConcept(node.getAttribute("data-concept"), node));
  });
  root.querySelectorAll("[data-expand-chart]").forEach((node) => {
    node.addEventListener("click", async () => {
      const id = node.getAttribute("data-expand-chart");
      const charts = await ensureCharts();
      const fig = charts[id];
      const modal = document.getElementById("figure-modal");
      document.getElementById("modal-title").textContent = fig?.layout?.title?.text || id;
      const host = document.getElementById("modal-figure");
      host.innerHTML = "";
      showChartNote(document.getElementById("modal-chart-note"), fig?.layout);
      modal.showModal();
      if (fig && window.Plotly) {
        await window.Plotly.newPlot(
          host,
          themeTraceData(fig.data),
          { ...themedLayout(fig.layout), height: 560 },
          { displayModeBar: true, responsive: true },
        );
      }
    });
  });
}

function wireTableSort(root) {
  root.querySelectorAll("button[data-sort-key]").forEach((button) => {
    button.addEventListener("click", () => {
      const table = button.closest("table");
      const region = table.closest("[data-board-table]");
      const key = button.dataset.sortKey;
      const ids = [...document.querySelectorAll("th[aria-sort]")];
      for (const sorted of ids) {
        sorted.removeAttribute("aria-sort");
        sorted.querySelector("[aria-hidden]")?.remove();
      }
      if (state.sort.table === table.id && state.sort.key === key) {
        state.sort.dir = state.sort.dir === "asc" ? "desc" : "asc";
      } else {
        state.sort.table = table.id;
        state.sort.key = key;
        state.sort.dir = "asc";
      }
      const restore = document.activeElement === button;
      const scroll = table.parentElement.scrollLeft;
      region.outerHTML = tableFromRows(boardTableRows.get(table.id), table.id);
      const updated = document.getElementById(table.id);
      updated.parentElement.scrollLeft = scroll;
      wireTableSort(updated);
      if (restore) updated.querySelector(`button[data-sort-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true });
    });
  });
}

/* ── Navigation / boot ─────────────────────────────────────────── */

async function navigate(route, { focus = false } = {}) {
  const navigationId = ++state.navigationId;
  state.route = route || "cockpit";
  renderBoardNav();
  try {
    if (state.route === "academy") {
      await renderAcademy();
    } else if (state.route === "gates") {
      await renderGates();
    } else if (state.route === "cockpit") {
      await renderCockpit();
    } else {
      await renderDomain(state.route);
    }
  } catch (error) {
    if (navigationId !== state.navigationId) return;
    main().innerHTML = `<div class="error-state">${escapeHtml(error.message)}</div>`;
  }
  if (navigationId !== state.navigationId) return;
  if (focus) {
    window.scrollTo(0, 0);
    main().focus({ preventScroll: true });
  }
  hydrateIcons(document);
}

function currentRoute() {
  const raw = window.location.hash.replace(/^#\/?/, "");
  // Legacy / accidental in-sheet anchors must never become domain routes.
  // (Previously bare ledger-* hashes were parsed as unknown domain boards.)
  if (!raw || raw === "cockpit" || raw === "main") return "cockpit";
  if (
    raw.startsWith("ledger-") ||
    raw.startsWith("cockpit-ledger-") ||
    raw.startsWith("cockpit-section-") ||
    raw.startsWith("f-")
  ) {
    return "cockpit";
  }
  return raw;
}

async function boot() {
  hydrateIcons(document);
  // Industry sheets are light-first; keep a theme key for offline parity
  // without a chrome toggle. Never persist gate marks.
  document.documentElement.setAttribute("data-theme", "light");
  try {
    localStorage.setItem("buildml-eda-theme", "light");
  } catch {
    /* private mode */
  }

  document.getElementById("drawer-close")?.addEventListener("click", closeConcept);
  document.getElementById("drawer-backdrop")?.addEventListener("click", closeConcept);
  wireGateDrawerChrome();
  wireCockpitDrawerChrome();
  window.addEventListener("hashchange", () => {
    // The keyboard skip link focuses the existing main element. It is an
    // in-page anchor, so keep the current board and its content in place.
    if (window.location.hash === "#main") return;
    closeGateDrawer();
    closeCockpitDrawer();
    closeConcept();
    state.activeGateIdRef.current = null;
    navigate(currentRoute(), { focus: true });
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const cockpitDrawer = document.getElementById("cockpit-drawer");
    if (cockpitDrawer?.classList.contains("open")) {
      closeCockpitDrawer();
      return;
    }
    const gateDrawer = document.getElementById("gate-drawer");
    if (gateDrawer?.classList.contains("open")) {
      closeGateDrawer();
      state.activeGateIdRef.current = null;
      return;
    }
    closeConcept();
  });

  try {
    state.meta = await api("/api/meta");
    await navigate(currentRoute());
  } catch (error) {
    main().innerHTML = `<div class="error-state">Failed to start EDA App: ${escapeHtml(error.message)}</div>`;
  }
}

boot();
