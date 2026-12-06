"""Bind every CONCEPT_NOTES entry into a first-class Academy LessonSpec.

Handcrafted stage_*.py lessons win when their slug matches a note key.
Everything else is generated here from the merged ConceptNote (beginner →
advanced) plus session-adaptive binders - never a one-line extended stub.
"""

from __future__ import annotations

from typing import Any

from buildml.dashboard.academy_curriculum._helpers import (
    code_block,
    first_missing,
    fmt_compact,
    fmt_n,
    fmt_pct,
    is_classification,
    list_names,
    target_name,
)
from buildml.dashboard.academy_curriculum._stage_map import stage_for_concept
from buildml.dashboard.academy_curriculum._types import LessonSpec, lesson
from buildml.explain.concepts import CONCEPT_NOTES

Ctx = dict[str, Any]


def _plain(note: Any) -> tuple[str, ...]:
    parts = [
        note.plain_summary or note.summary,
        note.analogy,
        note.intuition,
    ]
    return tuple(p for p in parts if p)


def _technical(note: Any) -> tuple[str, ...]:
    parts = [
        note.definition,
        note.formal_idea,
        *(note.how_buildml_uses[:3] if note.how_buildml_uses else ()),
    ]
    return tuple(p for p in parts if p)


def _why(note: Any) -> tuple[str, ...]:
    why = tuple(note.why_it_matters[:5]) if note.why_it_matters else ()
    if why:
        return why
    if note.summary:
        return (note.summary,)
    return ("This concept shapes how you read BuildML diagnostics and Session ops.",)


def _misconception_lines(note: Any) -> list[str]:
    lines: list[str] = []
    for item in note.misconceptions or ():
        right = getattr(item, "right", None) or (item.get("right") if isinstance(item, dict) else None)
        if right:
            lines.append(str(right))
    return lines


def _pitfalls(note: Any) -> list[str]:
    out: list[str] = []
    out.extend(str(x) for x in (note.failure_modes or ())[:4])
    out.extend(str(x) for x in (note.anti_patterns or ())[:3])
    out.extend(_misconception_lines(note)[:2])
    # Deduplicate preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for line in out:
        if line in seen:
            continue
        seen.add(line)
        unique.append(line)
    return unique


def _read_steps(note: Any) -> list[str]:
    steps = [str(s) for s in (note.interpretation_rules or ())[:6]]
    if not steps:
        steps = [str(s) for s in (note.beginner_steps or ())[:6]]
    return steps


def _decide(note: Any) -> str:
    if note.when_to_use:
        return str(note.when_to_use[0])
    if note.why_it_matters:
        return str(note.why_it_matters[0])
    return f"Decide whether '{note.title}' changes a role, split, transform, or metric on this session."


def _session_evidence(key: str, ctx: Ctx) -> str:
    findings = (ctx.get("findings_by_slug") or {}).get(key) or []
    if key == "missing-data":
        missing = ctx.get("missingCells")
        if missing is not None:
            return f"The report counted {fmt_n(missing)} missing cells."
    if key == "class-imbalance":
        if is_classification(ctx):
            return f"The report treats “{target_name(ctx)}” as a classification target."
        return "Class-balance checks require a classification target."
    if key == "mutual-information":
        rows = ctx.get("mi") or []
        if rows:
            return f"“{rows[0]['name']}” has the highest estimated mutual information ({fmt_compact(rows[0]['mi'])})."
        return "Mutual information is unavailable in this report."
    if key == "variance-inflation":
        vif = ctx.get("vif") or []
        if vif:
            return f"The report lists a VIF for {fmt_n(len(vif))} features."
        return "VIF is unavailable in this report."
    if key in {"data-splitting", "evaluation-partitions", "cross-validation"}:
        return f"This report covers {fmt_n(ctx.get('qualityRows'))} rows. Check the split plan for the partition sizes."
    if key == "dataset-drift":
        if ctx.get("driftAvailable"):
            return f"The train/test comparison flagged {fmt_n(len(ctx.get('drifted') or []))} columns."
        return "A train/test drift comparison is unavailable in this report."
    if key == "feature-scaling":
        return f"The report identifies {fmt_n(ctx.get('eligible'))} eligible features."
    if findings:
        return f"The finding “{findings[0].get('title') or key}” refers to this concept."
    return ""


def _calculation(key: str, ctx: Ctx) -> str:
    rows = int(ctx.get("qualityRows") or 0)
    lines: list[str] = []

    if key == "missing-data":
        full_rows, full_columns = ctx.get("qualityRows"), ctx.get("qualityColumns")
        cells = full_rows * full_columns if full_rows is not None and full_columns is not None else None
        lines.append(
            f"Full-frame missing_cells={fmt_n(ctx.get('missingCells'))}, cells={fmt_n(cells)}, "
            f"completeness={fmt_pct(ctx.get('completeness'))}."
        )
        if ctx.get("completeness") is None:
            lines.append("Completeness unavailable; measure full-frame missingness before interpreting it.")
        lines.append(f"Inspect column '{first_missing(ctx)}' before choosing an impute strategy.")
    elif key == "class-imbalance":
        if is_classification(ctx):
            lines.append(
                f"For target '{target_name(ctx)}', compare per-class support and "
                "the largest class count divided by the smallest before choosing a metric or resampling."
            )
        else:
            lines.append("Compare class counts only when the target represents classes.")
    elif key == "data-splitting" or key == "evaluation-partitions":
        n = rows or 0
        lines.append(
            f"With n={fmt_n(n)}, a 60/20/20 split ≈ "
            f"{fmt_n(int(0.6 * n))}/{fmt_n(int(0.2 * n))}/{fmt_n(int(0.2 * n))} rows "
            "(adjust when groups or time forbid random cuts)."
        )
    elif key == "mutual-information":
        if ctx.get("mi"):
            top = ", ".join(
                f"{r['name']}={fmt_compact(r['mi'])}" for r in ctx["mi"][:3]
            )
            lines.append(f"MI vs target (top): {top}.")
        else:
            lines.append("Declare a target and check that enough labelled rows are available before estimating mutual information.")
    elif key == "variance-inflation":
        vif = ctx.get("vif") or []
        if vif:
            names = list_names(vif, limit=4)
            lines.append(
                f"VIF table present for: {names}. Flag columns with VIF much greater than 5-10."
            )
        else:
            lines.append("VIF needs multiple numeric features and enough rows with values for those features.")
    elif key == "cross-validation":
        lines.append(
            f"With n={fmt_n(rows)}, k-fold uses ≈{fmt_n(max(rows // 5, 1))} rows per fold at k=5; "
            "group/time CV replaces random folds when rows are dependent."
        )
    elif key == "probability-calibration":
        holdout = fmt_n(int(0.2 * rows)) if rows else " - "
        lines.append(
            "Calibration compares predicted probabilities to observed frequencies "
            f"on held-out rows (n≈{holdout} if test_size=0.2)."
        )
    elif key == "group-disparity":
        lines.extend((
            "In the worked example, divide 20 by 50 for group A and 18 by 50 for group B. "
            "The approval rates are 40% and 36%. Their difference is 4 percentage points and the ratio is 0.90.",
            "Group B has 12 true approvals and 6 false approvals. Its false positive rate is "
            "6 divided by 38 applicants with a negative label, or about 15.8%.",
        ))
    elif key == "dataset-drift":
        lines.append("Compare train and test distributions using the same columns and units. Check the size of any flagged shift before changing the model.")
    elif key == "feature-scaling":
        lines.append(
            f"Start with the {fmt_n(ctx.get('eligible'))} eligible features in the report. "
            "For a distance-based model, compare their ranges and fit the scaler on training rows."
        )
    return "\n".join(lines)


def _example_code(_key: str, note: Any, _ctx: Ctx) -> str:
    mini = [str(line) for line in (note.mini_example or ())]
    if mini:
        return code_block("# Standalone example; use the stated optional dependencies where required.", *mini)
    return ""


def _what_to_change(note: Any) -> list[str]:
    return [*note.when_to_use[1:2], *note.when_not_to_use[:1]]


def lesson_from_note(key: str) -> LessonSpec:
    """Build an Academy lesson from a catalog note.

    Place the note in the curriculum and attach the sections that adapt its
    examples and evidence to the current report when the lesson is opened.

    Parameters
    ----------
    key : str
        Key of the registered concept note to teach.

    Returns
    -------
    LessonSpec
        Lesson definition used to build the Academy view.

    Raises
    ------
    KeyError
        The key does not identify a registered concept note.
    """
    note = CONCEPT_NOTES[key]
    stage = stage_for_concept(key)
    tags = (
        "catalog",
        note.difficulty.value if note.difficulty else "core",
        f"stage-{stage:02d}",
    )
    search = (
        key,
        note.title,
        *(note.related_concepts or ())[:8],
        *(note.buildml_tools or ())[:6],
    )

    return lesson(
        slug=key,
        stage=stage,
        title=note.title or key,
        order=1000 + stage * 100,  # after handcrafted readiness ordering
        concept_key=key,
        tags=tags,
        search_terms=search,
        plain=_plain(note),
        technical=_technical(note),
        why=_why(note),
        formula=None,
        calculation=lambda ctx: _calculation(key, ctx),
        session_evidence=lambda ctx: _session_evidence(key, ctx),
        example_code=lambda ctx: _example_code(key, note, ctx),
        what_to_change=lambda _ctx: _what_to_change(note),
        pitfalls=lambda _ctx: _pitfalls(note),
        decide=lambda _ctx: _decide(note),
        read_steps=lambda _ctx: _read_steps(note),
    )


def note_lessons(*, exclude_slugs: set[str] | frozenset[str] | None = None) -> list[LessonSpec]:
    """Build Academy lessons for the remaining catalog concepts.

    Skip slugs already taught by a lesson in the readiness stages. The
    resulting definitions can be combined with the readiness lessons.

    Parameters
    ----------
    exclude_slugs : set[str] or frozenset[str] or None
        Lesson slugs that already have a definition. By default, include
        every catalog concept.

    Returns
    -------
    list[LessonSpec]
        Lesson definitions sorted by stage, lesson order and slug.
    """
    skip = set(exclude_slugs or ())
    out = [lesson_from_note(key) for key in sorted(CONCEPT_NOTES) if key not in skip]
    out.sort(key=lambda item: (item.stage, item.order, item.slug))
    return out


def catalog_concept_count() -> int:
    """Count the registered concepts used to build Academy lessons.

    The count follows the underlying concept catalog. Use the lesson list to
    count everything visible in the Academy, including readiness lessons.

    Returns
    -------
    int
        Number of entries in the concept note catalog.
    """
    return len(CONCEPT_NOTES)


__all__ = [
    "catalog_concept_count",
    "lesson_from_note",
    "note_lessons",
]
