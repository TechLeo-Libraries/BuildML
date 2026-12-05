/**
 * Readiness Gates sheet + deep-dive learning sidebar.
 * Uses learn_ui.js primitives (callout, codeBlock, calcBlock, whatToChange).
 * Gate marks remain in-memory only (passed via opts.sessionMarks).
 */

import {
  callout,
  calcBlock,
  codeBlock,
  escapeHtml,
  whatToChange,
  wireLearnUi,
} from "./learn_ui.js";

let gateOpener = null;

function corners() {
  return `<i class="corner tl"></i><i class="corner tr"></i><i class="corner bl"></i><i class="corner br"></i>`;
}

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
  return `<ul class="gate-learn__list">${items
    .map((item) => `<li>${escapeHtml(item)}</li>`)
    .join("")}</ul>`;
}

function gatePillClass(status) {
  if (status === "session") return "om-p-session";
  if (status === "clear") return "om-p-clear";
  if (status === "open") return "om-p-open";
  if (status === "human") return "om-p-human";
  return "om-p-na";
}

function detailsSection(title, bodyHtml, open = false) {
  if (!bodyHtml) return "";
  return `
    <details class="gate-learn__details" ${open ? "open" : ""}>
      <summary>${escapeHtml(title)}</summary>
      <div class="gate-learn__details-body">${bodyHtml}</div>
    </details>`;
}

function calculationHtml(calc) {
  if (!calc) return "";
  const labels = {
    gappy_columns: "Columns with missing values",
    missing_cells: "Missing cells in report",
    missing_rate: "Missing rate",
    tests: "Statistics shown",
  };
  const lines = [
    calc.formula || "",
    ...Object.entries(calc.inputs || {}).map(([key, value]) => ({
      label: labels[key] ?? key.replaceAll("_", " "),
      value: value == null ? "Unavailable"
        : key === "missing_rate" ? new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 }).format(value)
        : typeof value === "number" ? new Intl.NumberFormat("en", { maximumSignificantDigits: 6 }).format(value)
        : typeof value === "object" ? JSON.stringify(value) : String(value),
    })),
    { label: "Result", value: calc.result || "" },
    calc.reading || "",
  ];
  return calcBlock(calc.label || "Calculation for this report", lines);
}

function changeItems(worked) {
  return (worked.change_these || []).map((change) => ({ change }));
}

function flexibleItems(worked) {
  return (worked.flexible || []).map((change) => ({ change }));
}

function renderGateDrawerBody(row, sessionMarks) {
  const teaching = row.teaching || {};
  const levels = teaching.levels || {};
  const worked = teaching.worked_example || {};
  const meanings = teaching.status_meanings || {};
  const marked = Boolean(sessionMarks?.[row.id]);

  return `
    <div class="gate-drawer__sticky">
      <div class="gate-drawer__sticky-top">
        <div>
          <div class="om-mono om-kick">Check ${escapeHtml(row.id)}</div>
          <h2 class="gate-drawer__title">${escapeHtml(row.question)}</h2>
        </div>
        <button type="button" class="btn btn-ghost" data-gate-drawer-close aria-label="Close gate panel">Close</button>
      </div>
      <div class="chip-row">
        <span class="om-pill ${gatePillClass(row.status)}">${escapeHtml(row.status_label || row.status)}</span>
        ${
          row.concept_key
            ? `<button type="button" class="om-chip" data-concept="${escapeHtml(row.concept_key)}">Open concept note</button>`
            : `<span class="om-mono" style="font-size:10.5px">${escapeHtml(row.concept || "")}</span>`
        }
        ${
          row.session_mark_eligible
            ? `<button type="button" class="om-chip ${marked ? "om-chip-on" : ""}" data-gate-mark="${escapeHtml(row.id)}">${
                marked ? "Remove reminder" : "Add reminder"
              }</button>`
            : ""
        }
      </div>
      ${marked ? paragraphsHtml(teaching.session_mark_note) : ""}
    </div>

    <div class="gate-drawer__scroll">
      <section class="gate-learn__section">
        <h3>What this check asks</h3>
        ${paragraphsHtml(teaching.beginner || row.question)}
      </section>

      <section class="gate-learn__section">
        <h3>Why it matters</h3>
        ${paragraphsHtml(teaching.why_before_modeling || "")}
      </section>

      <section class="gate-learn__section">
        <h3>What the report found</h3>
        ${callout("evidence", teaching.how_derived || row.evidence || "", {
          title: "From this report",
        })}
        <div class="gate-closes"><span class="om-kick" style="display:block;margin-bottom:2px">What would settle it</span>${escapeHtml(
          teaching.closes_when || row.closes || "",
        )}</div>
      </section>

      ${
        teaching.calculation
          ? `<section class="gate-learn__section"><h3>Calculation for this report</h3>${calculationHtml(
              teaching.calculation,
            )}</section>`
          : ""
      }

      ${detailsSection(
        "More ways to check",
        `
          ${callout("tip", levels.beginner || "", { title: "First check" })}
          ${callout("evidence", levels.intermediate || "", { title: "Further check" })}
          ${callout("advanced", levels.advanced || "", { title: "Technical detail" })}
        `,
        false,
      )}

      <section class="gate-learn__section">
        <h3>Try it with your data</h3>
        <p>${escapeHtml(worked.summary || "")}</p>
        ${codeBlock(worked.code || "", {
          label: "BuildML Session example",
          lang: "python",
          copyable: true,
        })}
        ${whatToChange(changeItems(worked), { title: "What to change" })}
        ${whatToChange(flexibleItems(worked), { title: "Options to consider" })}
        ${
          worked.reading
            ? callout("advanced", worked.reading, { title: "Reading the example" })
            : ""
        }
      </section>

      ${detailsSection(
        "What the status means",
        `
          <dl class="gate-status-dl">
            <dt>Clear</dt><dd>${escapeHtml(meanings.clear || "")}</dd>
            <dt>Needs a check</dt><dd>${escapeHtml(meanings.open || "")}</dd>
            <dt>Needs your judgment</dt><dd>${escapeHtml(meanings.human || "")}</dd>
            <dt>Not applicable</dt><dd>${escapeHtml(meanings.na || "")}</dd>
            <dt>Reminder</dt><dd>${escapeHtml(meanings.session_mark || teaching.session_mark_note || "")}</dd>
          </dl>
          <p class="gate-learn__reading">For this check ${escapeHtml(
            teaching.status_meaning || (row.status_label || row.status),
          )}</p>
        `,
        false,
      )}

      <section class="gate-learn__section">
        <h3>Next checks</h3>
        ${listHtml(teaching.next_checks || []) || '<p class="text-muted">No follow-ups listed.</p>'}
      </section>

      ${
        (row.findings || []).length
          ? `<section class="gate-learn__section"><h3>Related report findings</h3>${listHtml(
              (row.findings || []).map((f) => f.label || f.key),
            )}</section>`
          : ""
      }
    </div>
  `;
}

export function closeGateDrawer() {
  const drawer = document.getElementById("gate-drawer");
  const backdrop = document.getElementById("gate-drawer-backdrop");
  if (!drawer?.classList.contains("open")) return;
  document.getElementById("app").inert = false;
  if (gateOpener?.isConnected) gateOpener.focus();
  else document.getElementById("main").focus();
  gateOpener = null;
  drawer.inert = true;
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  if (backdrop) backdrop.hidden = true;
  const concept = document.getElementById("concept-drawer");
  if (!concept?.classList.contains("open")) {
    document.body.style.overflow = "";
  }
}

export function openGateDrawer(row, opts = {}, opener = null) {
  const drawer = document.getElementById("gate-drawer");
  const backdrop = document.getElementById("gate-drawer-backdrop");
  if (!drawer || !row) return;
  gateOpener = opener || gateOpener;
  const sessionMarks = opts.sessionMarks || Object.create(null);
  drawer.innerHTML = renderGateDrawerBody(row, sessionMarks);
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  drawer.inert = false;
  drawer.querySelector("[data-gate-drawer-close]").focus();
  document.getElementById("app").inert = true;
  if (backdrop) backdrop.hidden = false;
  document.body.style.overflow = "hidden";
  opts.activeGateIdRef && (opts.activeGateIdRef.current = row.id);

  wireLearnUi(drawer);

  drawer.querySelectorAll("[data-gate-drawer-close]").forEach((node) => {
    node.addEventListener("click", () => closeGateDrawer());
  });
  drawer.querySelectorAll("[data-gate-mark]").forEach((node) => {
    node.addEventListener("click", () => {
      const id = node.getAttribute("data-gate-mark");
      if (id) opts.onToggleMark?.(id);
    });
  });
  drawer.querySelectorAll("[data-concept]").forEach((node) => {
    node.addEventListener("click", () => {
      const key = node.getAttribute("data-concept");
      if (key) opts.onOpenConcept?.(key, gateOpener);
    });
  });
}

/**
 * Render the Gates board into `root` and wire interactions.
 */
export function renderGatesView(root, data, opts = {}) {
  const sessionMarks = opts.sessionMarks || Object.create(null);
  const filter = opts.filter || "all";
  const counts = data.counts || {};
  const outstanding = (counts.open || 0) + (counts.human || 0);
  const reminders = Object.keys(sessionMarks).length;
  const focused = document.activeElement;
  const rowsById = new Map();

  for (const row of data.rows || []) {
    rowsById.set(row.id, row);
  }

  const groups = (data.groups || [])
    .map((group) => {
      const rows = (group.rows || []).filter((row) => {
        rowsById.set(row.id, row);
        if (filter === "all") return true;
        if (filter === "session") return Boolean(sessionMarks[row.id]);
        return row.status === filter;
      });
      return { ...group, rows };
    })
    .filter((group) => group.rows.length);

  const chip = (key, label, on) =>
    `<button type="button" class="om-chip ${on ? "om-chip-on" : ""}" data-gate-filter="${escapeHtml(key)}" aria-pressed="${on}">${escapeHtml(label)}</button>`;

  const showing =
    filter === "all"
      ? `all ${counts.total ?? 0} checks`
      : `${groups.reduce((n, g) => n + g.rows.length, 0)} of ${counts.total ?? 0} gates`;

  root.innerHTML = `
    <p class="lead">Use these checks to decide what to investigate before fitting or evaluating a model. Open a check to see the evidence and what would settle it.</p>
    <div class="gate-notice">${escapeHtml(data.report_scope || "")}</div>
    <p class="gate-reminder-note">${escapeHtml(data.ephemeral_notice || "")}</p>

    <section class="tally-strip blueprint">
      ${corners()}
      <div class="kpi">
        <div class="kpi__value">${escapeHtml(counts.clear)}</div>
        <div class="om-kick" style="margin-top:var(--space-2)">clear on this report</div>
        <div class="kpi__note" style="margin-top:4px">${escapeHtml(data.settled_pct)} of ${escapeHtml(
          counts.answerable,
        )} applicable checks are clear.</div>
      </div>
      <div class="kpi">
        <div class="kpi__value">${escapeHtml(counts.open)}</div>
        <div class="om-kick" style="margin-top:var(--space-2)">need a check</div>
        <div class="kpi__note" style="margin-top:4px">More evidence or a change to the data is needed.</div>
      </div>
      <div class="kpi">
        <div class="kpi__value">${escapeHtml(counts.human)}</div>
        <div class="om-kick" style="margin-top:var(--space-2)">needs your judgment</div>
        <div class="kpi__note" style="margin-top:4px">Use what you know about the data and the project.</div>
      </div>
      <div class="kpi">
        <div class="kpi__value">${escapeHtml(counts.na)}</div>
        <div class="om-kick" style="margin-top:var(--space-2)">not applicable here</div>
        <div class="kpi__note" style="margin-top:4px">Review applicability again when the data or modelling task changes.</div>
      </div>
    </section>

    <div class="gate-filters">
      <div class="gate-filters__chips">
        <span class="om-kick">Show</span>
        ${chip("all", `All ${counts.total ?? 0}`, filter === "all")}
        ${chip("open", `Needs a check ${counts.open ?? 0}`, filter === "open")}
        ${chip("human", `Needs your judgment ${counts.human ?? 0}`, filter === "human")}
        ${chip("clear", `Clear ${counts.clear ?? 0}`, filter === "clear")}
        ${chip("na", `Not applicable ${counts.na ?? 0}`, filter === "na")}
        ${chip("session", `Reminders ${reminders}`, filter === "session")}
      </div>
      <span class="om-mono" style="font-size:11px;color:var(--color-neutral-700)">${escapeHtml(showing)}</span>
    </div>

    ${
      groups.length
        ? groups
            .map(
              (group) => `
      <div class="spine">
        <div class="spine__n">${escapeHtml(group.n)}</div>
        <section>
          <div class="spine__head">
            <h4>${escapeHtml(group.label)} — ${escapeHtml(group.blurb)}</h4>
            <span class="om-mono" style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:var(--color-neutral-700)">${escapeHtml(
              group.count_label,
            )}</span>
          </div>
          ${group.rows
            .map((row) => {
              const conceptKey = row.concept_key;
              const marked = Boolean(sessionMarks[row.id]);
              return `
              <article class="gate-card">
                <div class="gate-rail ${escapeHtml(row.status)}"></div>
                <div class="gate-id">${escapeHtml(row.id)}</div>
                <div>
                  <div class="gate-card__question">${escapeHtml(row.question)}</div>
                  <div class="chip-row">
                    <span class="om-pill ${gatePillClass(row.status)}">${escapeHtml(row.status_label || row.status)}</span>
                    ${
                      conceptKey
                        ? `<button type="button" class="om-chip" data-concept="${escapeHtml(conceptKey)}">${escapeHtml(
                            row.concept_title || "Concept note",
                          )} →</button>`
                        : ""
                    }
                    ${(row.findings || [])
                      .map(
                        (f) =>
                          `<span class="om-mono" style="font-size:10px;letter-spacing:.06em;text-transform:uppercase;color:var(--color-neutral-700)">${escapeHtml(
                            f.label || f.key,
                          )}</span>`,
                      )
                      .join("")}
                  </div>
                  ${
                    row.session_mark_eligible
                      ? `<div class="gate-mark">
                          <button type="button" class="om-chip ${marked ? "om-chip-on" : ""}" data-gate-mark="${escapeHtml(
                            row.id,
                          )}">
                            ${marked ? "Remove reminder" : "Add reminder"}
                          </button>
                        </div>`
                      : ""
                  }
                  <button type="button" class="gate-card__learn" data-gate-open="${escapeHtml(row.id)}" aria-label="Open check ${escapeHtml(row.id)}. ${escapeHtml(row.question)}">Open check</button>
                </div>
                <div>
                  <div class="gate-card__evidence">${escapeHtml(row.evidence)}</div>
                  <div class="gate-closes"><span class="om-kick" style="display:block;margin-bottom:2px">What would settle it</span>${escapeHtml(
                    row.closes,
                  )}</div>
                </div>
              </article>`;
            })
            .join("")}
        </section>
      </div>`,
            )
            .join("")
        : `<div class="empty">${filter === "session" ? "Add a reminder on a check to find it here." : "No checks match this filter."}</div>`
    }
  `;

  opts.onChrome?.({ outstanding, total: counts.total ?? 0 });

  root.querySelectorAll("[data-gate-filter]").forEach((node) => {
    node.addEventListener("click", () => {
      opts.onFilter?.(node.getAttribute("data-gate-filter") || "all");
    });
  });

  root.querySelectorAll("[data-gate-mark]").forEach((node) => {
    node.addEventListener("click", (event) => {
      event.stopPropagation();
      const id = node.getAttribute("data-gate-mark");
      if (id) opts.onToggleMark?.(id);
    });
  });

  const openFrom = (id, opener) => {
    const row = rowsById.get(id);
    if (row) openGateDrawer(row, opts, opener);
  };

  root.querySelectorAll("[data-gate-open]").forEach((node) => {
    node.addEventListener("click", (event) => {
      if (event.target.closest("[data-concept], [data-gate-mark]")) return;
      if (event.target.closest("[data-gate-open]") !== node) return;
      const id = node.getAttribute("data-gate-open");
      if (id) openFrom(id, node);
    });
  });

  root.querySelectorAll("[data-concept]").forEach((node) => {
    node.addEventListener("click", (event) => {
      event.stopPropagation();
      const key = node.getAttribute("data-concept");
      if (key) opts.onOpenConcept?.(key, node);
    });
  });

  const drawer = document.getElementById("gate-drawer");
  const activeId = opts.activeGateIdRef?.current;
  if (drawer?.classList.contains("open") && activeId) {
    const row = rowsById.get(activeId);
    const opener = [...root.querySelectorAll("[data-gate-open]")]
      .find((node) => node.dataset.gateOpen === activeId);
    const refocusReminder = focused?.hasAttribute("data-gate-mark");
    if (row) openGateDrawer(row, opts, opener);
    if (refocusReminder) drawer.querySelector("[data-gate-mark]")?.focus();
  } else if (focused?.hasAttribute("data-gate-filter")) {
    root.querySelector('[data-gate-filter][aria-pressed="true"]')?.focus();
  } else if (focused?.hasAttribute("data-gate-mark")) {
    const reminder = [...root.querySelectorAll("[data-gate-mark]")]
      .find((node) => node.dataset.gateMark === focused.dataset.gateMark);
    (reminder || root.querySelector('[data-gate-filter][aria-pressed="true"]'))?.focus();
  }

  return { rowsById, outstanding };
}

export function wireGateDrawerChrome() {
  document.getElementById("gate-drawer-backdrop")?.addEventListener("click", () => {
    closeGateDrawer();
  });
  const drawer = document.getElementById("gate-drawer");
  drawer.addEventListener("keydown", (event) => {
    if (event.key !== "Tab") return;
    const controls = [...drawer.querySelectorAll("button, summary, a[href], input, select, textarea")]
      .filter((control) => !control.disabled && control.getClientRects().length);
    const first = controls[0];
    const last = controls.at(-1);
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });
}
