/**
 * Concept Academy learning-hub view (Industry App + full CONCEPT_NOTES).
 *
 * Performance at ~200+ lessons:
 * - Stages collapse by default (open when filtered / jumped / toggled)
 * - Entries render as compact rows; full pedagogy expands on demand
 * - Search/filter recompute without mounting every worked example into the DOM
 *
 * Shared learn_ui primitives (do not fork markup for callout / code / calc / change).
 */

import {
  calcBlock,
  equationList,
  codeBlock,
  escapeHtml,
  wireLearnUi,
} from "./learn_ui.js";

const CHIP_PREVIEW = 18;

function corners() {
  return `<i class="corner tl"></i><i class="corner tr"></i><i class="corner bl"></i><i class="corner br"></i>`;
}

function bullets(items, tag = "ul") {
  const list = (items || []).filter(Boolean);
  if (!list.length) return "";
  return `<${tag}>${list.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</${tag}>`;
}

function proseBlocks(lines) {
  return (lines || [])
    .filter(Boolean)
    .map((line) => `<p>${escapeHtml(line)}</p>`)
    .join("");
}

function distinctLessonText() {
  const seen = new Set();
  return (lines) => (lines || []).filter((line) => {
    const text = String(line || "").trim().replace(/\s+/g, " ").replace(/\.$/, "");
    if (!text || seen.has(text)) return false;
    seen.add(text);
    return true;
  });
}

function section(title, bodyHtml, { open = false, key = "" } = {}) {
  if (!bodyHtml) return "";
  return `
    <details class="academy-disclose" data-academy-section="${escapeHtml(key)}" ${open ? "open" : ""}>
      <summary><span class="om-kick">${escapeHtml(title)}</span></summary>
      <div class="academy-disclose__body">${bodyHtml}</div>
    </details>`;
}

function teachingPoints(points, { numbered = false, calculations = [] } = {}) {
  const tag = numbered ? "ol" : "ul";
  return `<${tag} class="lesson-points">${points.map(([title, body], index) => `
    <li><h5>${escapeHtml(title)}</h5><p>${escapeHtml(body)}</p>${equationList(calculations[index])}</li>`).join("")}</${tag}>`;
}

function renderWorkedCase(guide) {
  const wide = guide.columns.length > 3;
  const [question, answer] = guide.exercise;
  return `<div class="lesson-case">
    <h5>${escapeHtml(guide.case_title)}</h5>
    <p>${escapeHtml(guide.case)}</p>
    <div class="lesson-case__scroll" tabindex="0" role="region" aria-label="${escapeHtml(guide.case_title)}">
      <table role="table" aria-label="${escapeHtml(guide.case_title)}" ${wide ? "data-wide-table" : ""}>
        <thead role="rowgroup"><tr role="row">${guide.columns.map((name) =>
          `<th role="columnheader" scope="col">${escapeHtml(name)}</th>`).join("")}</tr></thead>
        <tbody role="rowgroup">${guide.rows.map(([first, ...rest]) => `
          <tr role="row">
            <th role="rowheader" scope="row">${wide ? `<span class="lesson-case__mobile-label" aria-hidden="true">${escapeHtml(guide.columns[0])}</span>` : ""}${escapeHtml(first)}</th>
            ${rest.map((value, index) => `<td role="cell">${wide ? `<span class="lesson-case__mobile-label" aria-hidden="true">${escapeHtml(guide.columns[index + 1])}</span>` : ""}<span>${escapeHtml(value)}</span></td>`).join("")}
          </tr>`).join("")}</tbody>
      </table>
    </div>
    <div class="lesson-case__result"><strong>What this tells you</strong><p>${escapeHtml(guide.takeaway)}</p></div>
    <details class="lesson-answer">
      <summary>Check your understanding</summary>
      <p>${escapeHtml(question)}</p>
      <details><summary>Show the answer</summary><p>${escapeHtml(answer)}</p></details>
    </details>
  </div>`;
}

function calcSectionHtml(calc, item, distinct) {
  const sections = item.sections || {};
  const guide = sections.guide;
  const equations = equationList(calc.equations?.length ? calc.equations : sections.notation?.equations);
  if (guide) return equations + teachingPoints(guide.walkthrough, {
    numbered: true,
    calculations: calc.steps,
  });
  const walkthrough = distinct(String(calc.walkthrough || item.calculation || "").split(/\n+/));
  return equations + (walkthrough.length ? calcBlock("Walkthrough", walkthrough) : "");
}

function renderEntryFull(item, stage) {
  const sections = item.sections || {};
  const distinct = distinctLessonText();
  const guide = sections.guide;
  const plainWords = proseBlocks(sections.plain_words);
  const what = distinct(guide?.meaning || sections.what_it_means || item.prose || [item.summary]);
  const calc = sections.calculation || {};
  const worked = sections.worked_example || {};
  const workedCase = distinct(item.worked_example_pattern);
  const evidence = sections.evidence || {};
  const [showEvidence] = distinct([evidence.session]);
  const [decide] = distinct([sections.decide || item.decide]);
  const why = distinct(sections.why_it_matters || item.why || item.why_it_matters);
  const technical = distinct(guide?.technical || (sections.technical_depth || []).map((line) =>
    sections.notation && line === item.formal_idea ? sections.notation.text : line));
  const read = distinct(sections.how_to_read || item.read);
  const pitfalls = distinct(sections.pitfalls || item.pitfalls);
  const whatToChangeRaw = distinct(worked.what_to_change || item.what_to_change);
  const code = worked.code || item.example || "";
  const quickCode = worked.quick_code || "";
  const install = worked.extra
    ? `<p>Install the optional dependency first.</p><p><code>python -m pip install "buildml[${escapeHtml(worked.extra)}]"</code></p>`
    : "";
  const noteLink = item.concept_link;
  const findingChips = (evidence.findings || [])
    .map(
      (f) =>
        `<span class="om-chip om-chip-on" title="${escapeHtml(f.severity || "")}">${escapeHtml(f.label || f.key)}</span>`,
    )
    .join("");

  return `
    <article class="academy-entry om-entry" id="${escapeHtml(item.key)}" data-academy-entry="${escapeHtml(item.key)}" data-expanded="1" tabindex="-1">
      <div class="academy-entry__rail ${item.cited ? "" : "ref"}"></div>
      <div class="academy-entry__main">
        <div class="academy-entry__head">
          <h3>${escapeHtml(lessonTitle(item))}</h3>
          <span class="om-mono academy-stage-tag">stage ${escapeHtml(stage.n)}</span>
          ${
            item.readiness_path
              ? `<span class="om-chip om-chip-off">readiness</span>`
              : item.catalog
                ? `<span class="om-chip om-chip-off">catalog</span>`
                : `<span class="om-chip om-chip-off">lesson</span>`
          }
          ${
            item.cited
              ? `<span class="om-chip om-chip-on">Linked from ${escapeHtml(item.cite_count)} ${item.cite_count === 1 ? "finding" : "findings"}</span>`
              : `<span class="om-chip om-chip-off">Background reading</span>`
          }
          <button type="button" class="btn btn-ghost om-mono" data-academy-collapse="${escapeHtml(item.key)}" style="font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;margin-left:auto">Collapse</button>
        </div>

        ${plainWords ? `<div class="academy-kicker-block">${section("In plain words", plainWords, { key: "plain" })}</div>` : ""}

        <div class="academy-kicker-block">
          <span class="om-kick">What it means</span>
          ${proseBlocks(what)}
        </div>

        ${showEvidence ? `<div class="academy-kicker-block"><span class="om-kick">From this report</span><p class="academy-session">${escapeHtml(showEvidence)}</p></div>` : ""}
        ${findingChips ? `<div class="chip-row" style="margin-top:var(--space-2)">${findingChips}</div>` : ""}

        ${
          decide
            ? `<div class="academy-decide"><span class="om-kick" style="display:block;margin-bottom:2px">What to check in your data</span>${escapeHtml(decide)}</div>`
            : ""
        }

        <div class="academy-disclose-stack">
          ${section("Worked example", guide ? renderWorkedCase(guide) : proseBlocks(workedCase), { key: "case", open: true })}
          ${section("Why it matters", guide ? proseBlocks(guide.why) : bullets(why), { key: "why" })}
          ${section("Technical depth", proseBlocks(technical), { key: "tech" })}
          ${section(
            "Calculation",
            calcSectionHtml(calc, item, distinct),
            { key: "calc", open: Boolean(calc.walkthrough || item.calculation) },
          )}
          ${section("How to read it", guide ? teachingPoints(guide.read, { numbered: true }) : bullets(read, "ol"), { key: "read", open: true })}
          ${section("Pitfalls", guide ? teachingPoints(guide.pitfalls) : bullets(pitfalls), { key: "pitfalls" })}
          ${section(
            (guide ? "What to change for your data" : worked.adaptation_title) || "What to change for your data",
            guide ? teachingPoints(guide.adapt, { numbered: true }) : bullets(whatToChangeRaw, "ol"),
            { key: "change" },
          )}
        </div>

        ${noteLink ? `<div class="chip-row" style="margin-top:var(--space-4)">
          <button type="button" class="om-chip" data-academy-note data-concept="${escapeHtml(noteLink.key)}">
            ${noteLink.related ? `Related note · ${escapeHtml(noteLink.title)}` : "Open full concept note"}
          </button>
        </div>` : ""}
      </div>

      ${code || quickCode ? `<aside class="academy-side">
        <h4>Try it in Python</h4>
        ${quickCode ? `<p>${escapeHtml(worked.quick_intro)}</p>${codeBlock(quickCode, { label: "Python", lang: "python" })}` : ""}
        ${code ? section(
          quickCode ? "Full BuildML example" : "Show Python example",
          install + codeBlock(code, { label: "BuildML", lang: "python" }),
          { key: "python", open: !quickCode && code.split("\n").length <= 16 },
        ) : ""}
      </aside>` : ""}
    </article>`;
}

function renderEntryCompact(item, stage) {
  const summary = item.summary || (item.prose && item.prose[0]) || "";
  const session = item.sections?.evidence?.session || "";
  return `
    <article class="academy-entry academy-entry--compact om-entry" id="${escapeHtml(item.key)}" data-academy-entry="${escapeHtml(item.key)}">
      <div class="academy-entry__rail ${item.cited ? "" : "ref"}"></div>
      <div class="academy-entry__main" style="grid-column:2 / -1">
        <div class="academy-entry__head">
          <h3 style="font-size:16px">${escapeHtml(lessonTitle(item))}</h3>
          <span class="om-mono academy-stage-tag">stage ${escapeHtml(stage.n)}</span>
          ${item.cited ? `<span class="om-chip om-chip-on">cited ×${escapeHtml(item.cite_count)}</span>` : `<span class="om-chip om-chip-off">reference</span>`}
          ${item.readiness_path ? `<span class="om-chip om-chip-off">readiness</span>` : ""}
          <button type="button" class="btn btn-secondary om-mono" data-academy-expand="${escapeHtml(item.key)}" style="font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;margin-left:auto">Open lesson</button>
        </div>
        <p style="margin:0;font-size:12.5px;line-height:1.45;color:var(--color-neutral-800)">${escapeHtml(summary)}</p>
        ${session ? `<p class="academy-session" style="margin-top:var(--space-2)">${escapeHtml(session)}</p>` : ""}
      </div>
    </article>`;
}

function renderEntry(item, stage, openKeys) {
  if (openKeys.has(item.key)) return renderEntryFull(item, stage);
  return renderEntryCompact(item, stage);
}

function passesFilters(item, { mode, picked, needle }) {
  if (mode === "cited" && !item.cited) return false;
  if (mode === "ref" && item.cited) return false;
  if (mode === "readiness" && !item.readiness_path) return false;
  if (mode === "domain" && item.stage !== 6) return false;
  if (mode === "catalog" && !item.catalog) return false;
  if (picked.length && !picked.includes(item.stage)) return false;
  if (!needle) return true;
  const blob = (item.search || [
    item.key,
    item.title,
    item.summary,
    item.session,
    item.example,
    item.calculation,
    ...(item.prose || []),
    ...(item.read || []),
    ...(item.pitfalls || []),
    ...(item.what_to_change || []),
    ...(item.tags || []),
  ].join(" ")).toLowerCase();
  const terms = needle.split(/\s+/).filter(Boolean);
  return terms.every((term) => blob.includes(term));
}

function lessonTitle(item) {
  if (item.title && item.title !== item.slug) return item.title;
  const words = item.slug.replaceAll("-", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function chipRowHtml(stage, expandedStages) {
  const stageKey = stage.key;
  const list = stage.chips || [];
  const entries = new Map((stage.entries || []).map((entry) => [entry.key, entry]));
  const expanded = expandedStages.has(stageKey);
  const shown = expanded ? list : list.slice(0, CHIP_PREVIEW);
  const rest = list.length - shown.length;
  return `
    ${shown
      .map(
        (ch) =>
          `<button type="button" class="om-chip ${ch.cited ? "om-chip-on" : "om-chip-off"}" data-academy-jump="${escapeHtml(ch.key)}">${escapeHtml(lessonTitle(entries.get(ch.key) || ch))}</button>`,
      )
      .join("")}
    ${
      rest > 0
        ? `<button type="button" class="om-chip om-chip-off" data-academy-chips-more="${escapeHtml(stageKey)}">+${rest} more</button>`
        : ""
    }
    ${
      expanded && list.length > CHIP_PREVIEW
        ? `<button type="button" class="om-chip om-chip-off" data-academy-chips-less="${escapeHtml(stageKey)}">show fewer</button>`
        : ""
    }`;
}

/**
 * Render the Concept Academy board.
 * @param {object} deps
 */
export async function renderAcademy(deps) {
  const {
    main,
    academy,
    updateChrome,
    primaryNavActions,
    wireConceptChips,
    state,
  } = deps;

  if (!state.academyOpenKeys) state.academyOpenKeys = [];
  if (!state.academyOpenStages) state.academyOpenStages = [];
  if (!state.academyChipExpand) state.academyChipExpand = [];

  const q = state.academyQuery || "";
  const data = await academy;
  if (deps.isCurrent && !deps.isCurrent()) return;
  const mode = state.academyMode || "all";
  const picked = state.academyStages || [];
  const needle = q.trim().toLowerCase();
  const adapt = data.adaptivity || {};
  const openKeys = new Set(state.academyOpenKeys || []);
  const openStages = new Set(state.academyOpenStages || []);
  const chipExpand = new Set(state.academyChipExpand || []);

  updateChrome({
    kicker: `${data.concept_count ?? 0} lessons`,
    title: "Concept academy",
    actionsHtml: primaryNavActions("academy"),
  });

  const filterOpts = { mode, picked, needle };
  const concepts = data.concepts || [];
  const stages = (data.stages || [])
    .map((stage) => ({
      ...stage,
      entries: (stage.entries ?? concepts.filter((lesson) => lesson.stage === stage.key))
        .filter((item) => passesFilters(item, filterOpts)),
    }))
    .filter((stage) => stage.entries.length);

  // Auto-open stages when searching or when a stage filter is active.
  const autoOpenAllStages = Boolean(needle) || picked.length > 0 || mode === "cited";
  const shown = stages.reduce((n, s) => n + s.entries.length, 0);
  const modeBtn = (key, label, on) =>
    `<button type="button" class="btn ${on ? "btn-primary" : "btn-secondary"}" data-academy-mode="${escapeHtml(key)}" style="font-size:11px;letter-spacing:.06em;text-transform:uppercase">${escapeHtml(label)}</button>`;

  const scope = adapt.scope || [adapt.rows, " rows and ", adapt.columns ?? "?", " columns"].join("");
  const targetText = adapt.target
    ? adapt.target_observations === 0
      ? " The target “" + adapt.target + "” has no usable values in the checked rows."
      : " The target is “" + adapt.target + "”."
    : " This report has no prediction target.";
  const adaptLine = adapt.rows
    ? "Detailed analysis used " + scope + "." + targetText + " Findings link to relevant lessons."
    : data.curriculum_note || "";

  const readinessN = data.readiness_count ?? "—";
  const catalogN = data.catalog_count ?? "—";
  const domainN = (data.stages || []).find((s) => s.key === 6)?.chips?.length ?? 0;

  main().innerHTML = `
    <div class="academy-toolbar">
      <div class="academy-toolbar__row">
        <input class="input om-mono" id="academy-search" type="search" aria-label="Search lessons" placeholder="Search lessons by topic or column" value="${escapeHtml(q)}" style="font-size:12.5px;width:100%" />
        <div class="academy-toolbar__modes">
          ${modeBtn("all", `All ${data.concept_count ?? 0}`, mode === "all")}
          ${modeBtn("readiness", `Readiness checks ${readinessN}`, mode === "readiness")}
          ${modeBtn("catalog", `BuildML concepts ${catalogN}`, mode === "catalog")}
          ${modeBtn("domain", `Domain topics ${domainN}`, mode === "domain")}
          ${modeBtn("cited", `From findings ${data.cited_count ?? 0}`, mode === "cited")}
          ${modeBtn("ref", `Background ${(data.concept_count ?? 0) - (data.cited_count ?? 0)}`, mode === "ref")}
        </div>
        <div style="display:flex;gap:var(--space-3);align-items:baseline">
          <span class="om-mono" style="font-size:11px;color:var(--color-neutral-700);white-space:nowrap">${
            shown === data.concept_count
              ? `all ${data.concept_count} lessons`
              : `showing ${shown} of ${data.concept_count}`
          }</span>
          <button type="button" class="btn btn-ghost om-mono" id="academy-reset" style="font-size:11px;letter-spacing:.06em;text-transform:uppercase">Reset</button>
        </div>
      </div>
      <div class="academy-toolbar__details">
        <div class="academy-toolbar__stages">
          <span class="om-kick">Stage</span>
          ${(data.stages || [])
            .map((stage) => {
              const on = picked.includes(stage.key);
              return `<button type="button" class="om-chip ${on ? "om-chip-on" : "om-chip-off"}" data-academy-stage="${escapeHtml(stage.key)}">${escapeHtml(stage.n)} ${escapeHtml(stage.label)}</button>`;
            })
            .join("")}
        </div>
        <div class="academy-legend">
          <span class="om-chip om-chip-on">Linked from a finding</span>
          <span class="om-chip om-chip-off">Background reading</span>
        </div>
      </div>
      <p class="academy-adapt om-mono">${escapeHtml(adaptLine)}</p>
    </div>

    <section class="academy-index blueprint">
      ${corners()}
      <div class="academy-index__head">
        <span class="om-mono om-kick" style="letter-spacing:.14em">Contents</span>
      </div>
      ${(data.stages || [])
        .map(
          (stage) => `
        <div class="academy-index__row">
          <div>
            <div style="display:flex;align-items:baseline;gap:var(--space-2)">
              <span class="om-mono" style="font-size:26px;line-height:1;color:var(--color-accent);letter-spacing:-0.02em">${escapeHtml(stage.n)}</span>
              <span style="font-family:var(--font-heading);font-size:17px;letter-spacing:.04em;text-transform:uppercase">${escapeHtml(stage.label)}</span>
            </div>
            <div style="font-size:11.5px;line-height:1.45;color:var(--color-neutral-700);margin-top:6px;max-width:26ch">${escapeHtml(stage.blurb)}</div>
          </div>
          <div class="academy-index__chips">
            ${chipRowHtml(stage, chipExpand)}
          </div>
        </div>`,
        )
        .join("")}
    </section>

    ${
      stages.length
        ? stages
            .map((stage) => {
              const stageOpen =
                autoOpenAllStages ||
                openStages.has(stage.key) ||
                stage.entries.some((e) => openKeys.has(e.key));
              return `
      <details class="spine academy-stage" data-academy-stage-block="${escapeHtml(stage.key)}" ${stageOpen ? "open" : ""}>
        <summary class="spine__summary">
          <div class="spine__n">${escapeHtml(stage.n)}</div>
          <div class="spine__head" style="flex:1">
            <h4>${escapeHtml(stage.label)} — ${escapeHtml(stage.blurb)}</h4>
            <span class="om-mono" style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:var(--color-neutral-700)">${stage.entries.length} lessons · click to ${stageOpen ? "collapse" : "expand"}</span>
          </div>
        </summary>
        <section>
          ${stage.entries.map((item) => renderEntry(item, stage, openKeys)).join("")}
        </section>
      </details>`;
            })
            .join("")
        : `<div class="empty">No lessons match your search and filters.<div style="margin-top:var(--space-3)"><button type="button" class="btn btn-secondary om-mono" id="academy-reset-empty" style="font-size:11px;letter-spacing:.06em;text-transform:uppercase">Clear filters</button></div></div>`
    }
  `;

  const host = main();
  const input = document.getElementById("academy-search");
  let timer;
  input?.addEventListener("input", () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      state.academyQuery = input.value.trim();
      void renderAcademy(deps);
    }, 220);
  });

  host.querySelectorAll("[data-academy-mode]").forEach((node) => {
    node.addEventListener("click", () => {
      state.academyMode = node.getAttribute("data-academy-mode") || "all";
      void renderAcademy(deps);
    });
  });

  host.querySelectorAll("[data-academy-stage]").forEach((node) => {
    node.addEventListener("click", () => {
      const key = Number(node.getAttribute("data-academy-stage"));
      if (Number.isNaN(key)) return;
      if (state.academyStages.includes(key)) {
        state.academyStages = state.academyStages.filter((item) => item !== key);
      } else {
        state.academyStages = [...state.academyStages, key];
      }
      void renderAcademy(deps);
    });
  });

  host.querySelectorAll("[data-academy-stage-block]").forEach((node) => {
    node.addEventListener("toggle", () => {
      const key = Number(node.getAttribute("data-academy-stage-block"));
      if (Number.isNaN(key)) return;
      const set = new Set(state.academyOpenStages || []);
      if (node.open) set.add(key);
      else set.delete(key);
      state.academyOpenStages = [...set];
    });
  });

  const revealLesson = (key) => {
    const lesson = document.getElementById(key);
    lesson?.focus({ preventScroll: true });
    lesson?.scrollIntoView({ block: "start" });
  };
  host.querySelectorAll("[data-academy-expand]").forEach((node) => {
    node.addEventListener("click", () => {
      const key = node.getAttribute("data-academy-expand");
      if (!key) return;
      const set = new Set(state.academyOpenKeys || []);
      set.add(key);
      state.academyOpenKeys = [...set];
      void renderAcademy(deps).then(() => revealLesson(key));
    });
  });

  host.querySelectorAll("[data-academy-collapse]").forEach((node) => {
    node.addEventListener("click", () => {
      const key = node.getAttribute("data-academy-collapse");
      state.academyOpenKeys = (state.academyOpenKeys || []).filter((item) => item !== key);
      void renderAcademy(deps);
    });
  });

  host.querySelectorAll("[data-academy-chips-more]").forEach((node) => {
    node.addEventListener("click", () => {
      const key = Number(node.getAttribute("data-academy-chips-more"));
      const set = new Set(state.academyChipExpand || []);
      set.add(key);
      state.academyChipExpand = [...set];
      void renderAcademy(deps);
    });
  });

  host.querySelectorAll("[data-academy-chips-less]").forEach((node) => {
    node.addEventListener("click", () => {
      const key = Number(node.getAttribute("data-academy-chips-less"));
      state.academyChipExpand = (state.academyChipExpand || []).filter((item) => item !== key);
      void renderAcademy(deps);
    });
  });

  const reset = () => {
    state.academyMode = "all";
    state.academyStages = [];
    state.academyQuery = "";
    state.academyOpenKeys = [];
    state.academyOpenStages = [];
    state.academyChipExpand = [];
    void renderAcademy(deps);
  };
  document.getElementById("academy-reset")?.addEventListener("click", reset);
  document.getElementById("academy-reset-empty")?.addEventListener("click", reset);

  host.querySelectorAll("[data-academy-jump]").forEach((node) => {
    node.addEventListener("click", () => {
      const slug = node.getAttribute("data-academy-jump");
      if (!slug) return;
      const set = new Set(state.academyOpenKeys || []);
      set.add(slug);
      state.academyOpenKeys = [...set];
      state.academyMode = "all";
      state.academyStages = [];
      state.academyQuery = "";
      void renderAcademy(deps).then(() => revealLesson(slug));
    });
  });

  wireLearnUi(host);
  wireConceptChips(host);
}
