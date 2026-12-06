"""Concept Academy learning-hub payload for the Industry EDA App.

Builds a staged, dataset-adaptive curriculum covering every BuildML
``CONCEPT_NOTES`` entry (~204) plus readiness-path curriculum slugs that are
not themselves catalog keys. Each lesson has plain-language teaching,
calculations, real BuildML Session examples, and live-report evidence.
"""

from __future__ import annotations

from typing import Any

from buildml.dashboard.academy_curriculum import (
    CURRICULUM_STAGES,
    DOMAIN_STAGE,
    all_lessons,
    build_academy_context,
    catalog_concept_count,
    curriculum_by_slug,
    readiness_slugs,
)
from buildml.dashboard.academy_curriculum.active_learning_guides import ACTIVE_LEARNING_LESSONS
from buildml.dashboard.academy_curriculum.ai_boundary_guides import AI_BOUNDARY_LESSONS
from buildml.dashboard.academy_curriculum.anomaly_guides import ANOMALY_LESSONS
from buildml.dashboard.academy_curriculum.anomaly_method_guides import ANOMALY_METHOD_LESSONS
from buildml.dashboard.academy_curriculum.automl_guides import AUTOML_LESSONS
from buildml.dashboard.academy_curriculum.cbr_guides import CBR_LESSONS
from buildml.dashboard.academy_curriculum.ensemble_guides import ENSEMBLE_LESSONS
from buildml.dashboard.academy_curriculum.equations import LESSON_EQUATIONS, note_notation
from buildml.dashboard.academy_curriculum.evaluation_guides import EVALUATION_LESSONS
from buildml.dashboard.academy_curriculum.federated_guides import FEDERATED_LESSONS
from buildml.dashboard.academy_curriculum.forecast_guides import FORECAST_LESSONS
from buildml.dashboard.academy_curriculum.forecast_model_guides import FORECAST_MODEL_LESSONS
from buildml.dashboard.academy_curriculum.framing_guides import FRAMING_LESSONS
from buildml.dashboard.academy_curriculum.graph_guides import GRAPH_LESSONS
from buildml.dashboard.academy_curriculum.imitation_guides import IMITATION_LESSONS
from buildml.dashboard.academy_curriculum.interpretation_guides import INTERPRETATION_LESSONS
from buildml.dashboard.academy_curriculum.knowledge_graph_guides import KNOWLEDGE_GRAPH_LESSONS
from buildml.dashboard.academy_curriculum.lesson_guides import LESSON_GUIDES
from buildml.dashboard.academy_curriculum.metalearning_guides import METALEARNING_LESSONS
from buildml.dashboard.academy_curriculum.multitask_guides import MULTITASK_LESSONS
from buildml.dashboard.academy_curriculum.nlp_corpus_guides import NLP_CORPUS_LESSONS
from buildml.dashboard.academy_curriculum.nlp_representation_guides import (
    NLP_REPRESENTATION_LESSONS,
)
from buildml.dashboard.academy_curriculum.online_guides import ONLINE_LESSONS
from buildml.dashboard.academy_curriculum.plain_explanations import PLAIN_EXPLANATIONS
from buildml.dashboard.academy_curriculum.probabilistic_guides import PROBABILISTIC_LESSONS
from buildml.dashboard.academy_curriculum.quality_guides import QUALITY_LESSONS
from buildml.dashboard.academy_curriculum.rag_guides import RAG_LESSONS
from buildml.dashboard.academy_curriculum.ranker_workflow_guides import RANKER_WORKFLOW_LESSONS
from buildml.dashboard.academy_curriculum.ranking_guides import RANKING_LESSONS
from buildml.dashboard.academy_curriculum.readiness_cases import (
    EXAMPLE_ADAPTATIONS,
    EXAMPLE_EXTRAS,
    QUICK_EXAMPLES,
    READINESS_CASES,
)
from buildml.dashboard.academy_curriculum.recommender_guides import RECOMMENDER_LESSONS
from buildml.dashboard.academy_curriculum.relationship_guides import RELATIONSHIP_LESSONS
from buildml.dashboard.academy_curriculum.rl_policy_guides import RL_POLICY_LESSONS
from buildml.dashboard.academy_curriculum.rl_value_guides import RL_VALUE_LESSONS
from buildml.dashboard.academy_curriculum.selfsupervised_guides import SELF_SUPERVISED_LESSONS
from buildml.dashboard.academy_curriculum.semisupervised_guides import SEMI_SUPERVISED_LESSONS
from buildml.dashboard.academy_curriculum.symbolic_guides import SYMBOLIC_LESSONS
from buildml.dashboard.academy_curriculum.synthetic_guides import SYNTHETIC_LESSONS
from buildml.dashboard.academy_curriculum.tda_guides import TDA_LESSONS
from buildml.dashboard.academy_curriculum.timeseries_guides import TIMESERIES_LESSONS
from buildml.dashboard.academy_curriculum.validation_guides import VALIDATION_LESSONS
from buildml.dashboard.academy_curriculum.worked_equations import WORKED_EQUATIONS
from buildml.dashboard.adapt import scope_phrase
from buildml.dashboard.gates import (
    CONCEPT_ALIASES,
    FINDING_CONCEPT_SLUG,
    resolve_concept_key,
)
from buildml.dashboard.serialize import json_safe
from buildml.explain.concepts import CONCEPT_NOTES

REVIEWED_LESSONS = {
    **FRAMING_LESSONS,
    **QUALITY_LESSONS,
    **RELATIONSHIP_LESSONS,
    **VALIDATION_LESSONS,
    **EVALUATION_LESSONS,
    **ANOMALY_LESSONS,
    **ANOMALY_METHOD_LESSONS,
    **ENSEMBLE_LESSONS,
    **PROBABILISTIC_LESSONS,
    **INTERPRETATION_LESSONS,
    **FORECAST_LESSONS,
    **FORECAST_MODEL_LESSONS,
    **TIMESERIES_LESSONS,
    **SEMI_SUPERVISED_LESSONS,
    **SELF_SUPERVISED_LESSONS,
    **ACTIVE_LEARNING_LESSONS,
    **ONLINE_LESSONS,
    **MULTITASK_LESSONS,
    **FEDERATED_LESSONS,
    **METALEARNING_LESSONS,
    **IMITATION_LESSONS,
    **RL_POLICY_LESSONS,
    **RL_VALUE_LESSONS,
    **RAG_LESSONS,
    **RECOMMENDER_LESSONS,
    **RANKING_LESSONS,
    **KNOWLEDGE_GRAPH_LESSONS,
    **GRAPH_LESSONS,
    **NLP_CORPUS_LESSONS,
    **NLP_REPRESENTATION_LESSONS,
    **SYNTHETIC_LESSONS,
    **SYMBOLIC_LESSONS,
    **TDA_LESSONS,
    **AUTOML_LESSONS,
    **RANKER_WORKFLOW_LESSONS,
    **CBR_LESSONS,
    **AI_BOUNDARY_LESSONS,
}


def academy_stages() -> list[dict[str, Any]]:
    return [dict(stage) for stage in CURRICULUM_STAGES] + [dict(DOMAIN_STAGE)]


def concept_stage(key: str) -> int:
    """Stage for a curriculum slug or CONCEPT_NOTES key."""
    lesson = curriculum_by_slug().get(key)
    if lesson is not None:
        return lesson.stage
    for slug, alias in CONCEPT_ALIASES.items():
        if alias == key:
            linked = curriculum_by_slug().get(slug)
            if linked is not None:
                return linked.stage
    from buildml.dashboard.academy_curriculum._stage_map import stage_for_concept

    if key in CONCEPT_NOTES:
        return stage_for_concept(key)
    return 6


def cited_concept_keys(report: dict[str, Any]) -> dict[str, int]:
    """Count findings that cite each BuildML concept key."""
    counts: dict[str, int] = {}
    for item in report.get("findings") or []:
        slug = FINDING_CONCEPT_SLUG.get(str(item.get("key", "")))
        if not slug:
            continue
        concept_key = resolve_concept_key(slug) or CONCEPT_ALIASES.get(slug)
        if not concept_key:
            continue
        counts[concept_key] = counts.get(concept_key, 0) + 1
    return counts


def cited_curriculum_slugs(report: dict[str, Any]) -> dict[str, int]:
    """Count findings that cite each curriculum slug (readiness-path keys)."""
    counts: dict[str, int] = {}
    for item in report.get("findings") or []:
        slug = FINDING_CONCEPT_SLUG.get(str(item.get("key", "")))
        if not slug:
            continue
        counts[slug] = counts.get(slug, 0) + 1
        # Also credit the aliased catalog key so note lessons light up.
        alias = CONCEPT_ALIASES.get(slug) or resolve_concept_key(slug)
        if alias and alias != slug:
            counts[alias] = counts.get(alias, 0) + 1
    return counts


def _safe_call(fn: Any, ctx: dict[str, Any], default: str = "") -> str:
    try:
        value = fn(ctx)
    except Exception:  # noqa: BLE001 - adaptive binders must not break the board
        return default
    return str(value) if value is not None else default


def _safe_list(fn: Any, ctx: dict[str, Any]) -> list[str]:
    try:
        value = fn(ctx)
    except Exception:  # noqa: BLE001
        return []
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item]
    return [str(value)]


def _note_fields(concept_key: str | None) -> dict[str, Any]:
    if not concept_key or concept_key not in CONCEPT_NOTES:
        return {
            "definition": "",
            "intuition": "",
            "formal_idea": "",
            "why_it_matters": [],
            "how_buildml_uses": [],
            "interpretation_rules": [],
            "assumptions": [],
            "failure_modes": [],
            "anti_patterns": [],
            "worked_example_pattern": [],
            "related_concepts": [],
            "details": [],
            "summary": "",
        }
    note = CONCEPT_NOTES[concept_key]
    return {
        "definition": note.definition,
        "intuition": note.intuition,
        "formal_idea": note.formal_idea,
        "why_it_matters": list(note.why_it_matters),
        "how_buildml_uses": list(note.how_buildml_uses),
        "interpretation_rules": list(note.interpretation_rules),
        "assumptions": list(note.assumptions),
        "failure_modes": list(note.failure_modes),
        "anti_patterns": list(note.anti_patterns),
        "worked_example_pattern": list(note.worked_example_pattern),
        "related_concepts": list(note.related_concepts),
        "details": list(note.details),
        "summary": note.summary,
    }


def _finding_chips(ctx: dict[str, Any], slug: str) -> list[dict[str, Any]]:
    rows = (ctx.get("findings_by_slug") or {}).get(slug) or []
    chips = []
    for item in rows[:6]:
        chips.append(
            {
                "key": item.get("key"),
                "label": item.get("title") or item.get("key"),
                "severity": item.get("severity"),
            }
        )
    return chips


def _build_curriculum_entry(
    lesson: Any,
    ctx: dict[str, Any],
    cite_counts: dict[str, int],
    readiness: frozenset[str],
) -> dict[str, Any]:
    cite_count = int(cite_counts.get(lesson.slug, 0))
    concept_key = lesson.concept_key
    if concept_key is None:
        concept_key = resolve_concept_key(lesson.slug)
    note = _note_fields(concept_key)
    linked_note = CONCEPT_NOTES.get(concept_key) if concept_key else None
    concept_link = (
        {"key": concept_key, "title": linked_note.title, "related": concept_key != lesson.slug}
        if linked_note
        else None
    )
    if concept_key != lesson.slug:
        note["worked_example_pattern"] = list(READINESS_CASES.get(lesson.slug, ()))

    plain = list(lesson.plain)
    technical = list(lesson.technical)
    prose = [*plain, *technical]

    session_line = _safe_call(lesson.session_evidence, ctx)
    target_context = ctx.get("target")
    if (
        isinstance(target_context, dict)
        and target_context.get("labeledRows") == 0
        and (lesson.stage == 4 or lesson.slug in {"target-definition", "stratification"})
    ):
        session_line = f"“{target_context['name']}” is the target column. This report found no usable outcome values for scoring."
    calculation = _safe_call(lesson.calculation, ctx)
    example = _safe_call(lesson.example_code, ctx)
    decide = _safe_call(lesson.decide, ctx)
    read = _safe_list(lesson.read_steps, ctx)
    pitfalls = _safe_list(lesson.pitfalls, ctx)
    what_to_change = _safe_list(lesson.what_to_change, ctx)
    why = list(lesson.why) or list(note["why_it_matters"][:4])
    reviewed = REVIEWED_LESSONS.get(lesson.slug)
    quick_intro, quick_code = (
        reviewed.quick_example if reviewed else QUICK_EXAMPLES.get(lesson.slug, ("", ""))
    )
    guide = reviewed.guide if reviewed else LESSON_GUIDES.get(lesson.slug)
    plain_words = PLAIN_EXPLANATIONS.get(lesson.slug, ())
    equations = (reviewed.equations if reviewed else ()) or LESSON_EQUATIONS.get(lesson.slug, ())
    worked_equations = (
        reviewed.worked_equations if reviewed else WORKED_EQUATIONS.get(lesson.slug, ())
    )

    if not session_line and cite_count:
        session_line = (
            "One finding links to this lesson."
            if cite_count == 1
            else f"{cite_count} findings link to this lesson."
        )

    is_readiness = lesson.slug in readiness
    is_catalog = concept_key == lesson.slug and linked_note is not None
    tags = list(lesson.tags or ())
    if is_readiness and "readiness" not in tags:
        tags.append("readiness")
    if is_catalog and "catalog" not in tags:
        tags.append("catalog")
    adaptation_title = "When to use it"
    if lesson.slug in EXAMPLE_ADAPTATIONS:
        what_to_change = list(EXAMPLE_ADAPTATIONS[lesson.slug])
        adaptation_title = "What to change for your data"
    elif is_readiness:
        adaptation_title = "What to change for your data"

    search_bits = [
        lesson.slug,
        lesson.title,
        *plain,
        *plain_words,
        *technical,
        *why,
        session_line,
        calculation,
        example,
        quick_intro,
        quick_code,
        decide,
        *read,
        *pitfalls,
        *what_to_change,
        *(lesson.search_terms or ()),
        *tags,
        note["summary"],
        note["definition"],
        *note["worked_example_pattern"],
        *(guide.values() if guide else ()),
    ]

    return {
        "key": lesson.slug,
        "slug": lesson.slug,
        "title": lesson.title,
        "curriculum": True,
        "readiness_path": is_readiness,
        "catalog": is_catalog,
        "stage": lesson.stage,
        "cited": cite_count > 0,
        "uncited": cite_count == 0,
        "cite_count": cite_count,
        "concept_key": concept_key,
        "concept_link": concept_link,
        "sections": {
            "plain_words": list(plain_words),
            "what_it_means": plain,
            "technical_depth": technical,
            "why_it_matters": why,
            "calculation": {
                "formula": lesson.formula,
                "equations": json_safe(equations),
                "steps": json_safe(worked_equations),
                "walkthrough": calculation,
            },
            "guide": json_safe(guide),
            "notation": json_safe(note_notation(concept_key)) if is_catalog else None,
            "worked_example": {
                "language": "python",
                "code": example,
                "quick_intro": quick_intro,
                "quick_code": quick_code,
                "extra": EXAMPLE_EXTRAS.get(lesson.slug),
                "what_to_change": what_to_change,
                "adaptation_title": adaptation_title,
            },
            "pitfalls": pitfalls,
            "evidence": {
                "session": session_line,
                "findings": _finding_chips(ctx, lesson.slug),
            },
            "how_to_read": read,
            "decide": decide,
        },
        "summary": plain[0] if plain else note["summary"],
        "prose": prose,
        "session": session_line or "Background reading for this report.",
        "decide": decide,
        "has_decide": bool(decide),
        "read": read,
        "example": example,
        "pitfalls": pitfalls,
        "formula": lesson.formula,
        "calculation": calculation,
        "what_to_change": what_to_change,
        "why": why,
        "tags": tags,
        "search": " ".join(str(bit) for bit in search_bits if bit),
        **note,
        "details": list(note["details"]),
        "related_concepts": list(note["related_concepts"]),
    }


def build_academy_payload(report: dict[str, Any]) -> dict[str, Any]:
    """Academy index with stages, adaptive sections, and cited/reference flags."""
    ctx = build_academy_context(report)
    cite_slugs = cited_curriculum_slugs(report)
    lessons = all_lessons()
    readiness = readiness_slugs()

    concepts: list[dict[str, Any]] = [
        _build_curriculum_entry(lesson, ctx, cite_slugs, readiness) for lesson in lessons
    ]
    concepts.sort(
        key=lambda item: (
            item["stage"],
            0 if item.get("readiness_path") else 1,
            item["title"].lower(),
        )
    )

    stages = academy_stages()
    stage_rows = []
    for stage in stages:
        entries = [c for c in concepts if c["stage"] == stage["key"]]
        cited_n = sum(1 for c in entries if c["cited"])
        stage_rows.append(
            {
                **stage,
                "entries": entries,
                "count_label": f"{cited_n} cited · {len(entries) - cited_n} reference · {len(entries)} lessons",
                "chips": [
                    {
                        "key": c["key"],
                        "slug": c["slug"],
                        "cited": c["cited"],
                        "count": c["cite_count"],
                        "curriculum": True,
                        "readiness_path": bool(c.get("readiness_path")),
                        "catalog": bool(c.get("catalog")),
                    }
                    for c in entries
                ],
            }
        )

    by_slug = {c["slug"]: c for c in concepts}
    catalog_covered = sum(1 for key in CONCEPT_NOTES if key in by_slug)
    target = ctx.get("target") if isinstance(ctx.get("target"), dict) else None
    catalog_n = catalog_concept_count()
    readiness_n = sum(1 for c in concepts if c.get("readiness_path"))
    return {
        "concepts": concepts,
        "stages": stage_rows,
        "cited_count": sum(1 for c in concepts if c["cited"]),
        "concept_count": len(concepts),
        "curriculum_count": len(concepts),
        "catalog_count": catalog_n,
        "catalog_covered": catalog_covered,
        "readiness_count": readiness_n,
        "extended_count": 0,
        "curriculum_note": (
            f"Browse {len(concepts)} lessons covering BuildML concepts and "
            "data preparation and evaluation topics. "
            "Filled chips are cited by a finding on this session's report; "
            "outlined chips link to other lessons. Stages 00-05 cover data preparation "
            "and evaluation; stage 06 covers specialized modeling domains."
        ),
        "adaptivity": {
            "task": ctx.get("task"),
            "target": target.get("name") if target else None,
            "target_observations": target.get("labeledRows") if target else None,
            "target_scope_rows": (target.get("classScopeRows") or target.get("scopeRows")) if target else None,
            "rows": ctx.get("rows"),
            "columns": ctx.get("colCount"),
            "scope": scope_phrase(report),
            "eligible_features": ctx.get("eligible"),
            "has_mi": bool(ctx.get("analyzers", {}).get("mi")),
            "has_vif": bool(ctx.get("analyzers", {}).get("vif")),
            "sampled": bool(ctx.get("sampled")),
        },
        "context": {
            "rows": ctx.get("rows"),
            "colCount": ctx.get("colCount"),
            "task": ctx.get("task"),
            "target": target,
            "completeness": ctx.get("completeness"),
            "missingCells": ctx.get("missingCells"),
            "qualityRows": ctx.get("qualityRows"),
            "qualityColumns": ctx.get("qualityColumns"),
            "eligible": ctx.get("eligible"),
        },
    }


# Alias kept for older imports / docs.
EXTENDED_STAGE = DOMAIN_STAGE
