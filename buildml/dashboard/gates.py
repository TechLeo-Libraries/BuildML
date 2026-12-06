# ruff: noqa: E501
"""Readiness Gates for the Industry EDA App.

Statuses are computed from the live EDA report only. Human/"mark for this
session" toggles exist exclusively in the SPA client and are never accepted,
stored, or echoed by this module or any dashboard API.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from buildml.dashboard.adapt import scope_phrase
from buildml.dashboard.gate_teaching import enrich_gate_row
from buildml.dashboard.serialize import flagged_column_names
from buildml.explain.concepts import CONCEPT_NOTES

CLEAR = "clear"
OPEN = "open"
HUMAN = "human"
NA = "na"

GATE_STATUS_LABELS: dict[str, str] = {
    CLEAR: "Clear on this report",
    OPEN: "Needs a check",
    HUMAN: "Needs your judgment",
    NA: "not applicable",
}

GATE_STAGES: tuple[dict[str, Any], ...] = (
    {
        "key": 0,
        "n": "00",
        "label": "Framing",
        "blurb": "define the question, observations, population and target",
    },
    {
        "key": 1,
        "n": "01",
        "label": "Data quality",
        "blurb": "check missing values, data types and measurement quality before fitting",
    },
    {
        "key": 2,
        "n": "02",
        "label": "Relationships",
        "blurb": "how columns relate to the target and to each other",
    },
    {
        "key": 3,
        "n": "03",
        "label": "Validation",
        "blurb": "design splits and validation that match the intended use",
    },
    {
        "key": 4,
        "n": "04",
        "label": "Evaluation",
        "blurb": "interpret model performance using baselines, metrics and error costs",
    },
    {
        "key": 5,
        "n": "05",
        "label": "Interpretation",
        "blurb": "explain model results, document limitations and prepare for handoff",
    },
)

# Redesign curriculum slug → BuildML concept key when a teaching note exists.
CONCEPT_ALIASES: dict[str, str] = {
    "problem-framing": "diagnostic-uncertainty",
    "unit-of-analysis": "column-roles",
    "population-and-sampling-frame": "diagnostic-uncertainty",
    "target-definition": "column-roles",
    "provenance-and-lineage": "feature-schema",
    "sensitive-attributes": "feature-schema",
    "dtypes-and-storage": "feature-schema",
    "missing-data": "missing-data",
    "missingness-mechanisms": "missing-data",
    "duplicate-records": "diagnostic-uncertainty",
    "constant-and-near-constant": "column-roles",
    "high-cardinality": "categorical-encoding",
    "measurement-units-and-ranges": "diagnostic-uncertainty",
    "text-hygiene": "text-features",
    "join-integrity": "feature-schema",
    "cross-field-consistency": "diagnostic-uncertainty",
    "datetime-parsing": "feature-schema",
    "precision-and-heaping": "diagnostic-uncertainty",
    "univariate-distributions": "normality-screens",
    "skew-and-transforms": "feature-scaling",
    "derived-and-redundant-columns": "feature-selection",
    "variance-inflation": "variance-inflation",
    "non-linearity-and-binning": "feature-binning",
    "confounding-and-subgroups": "causal-assumptions",
    "sparsity-and-dimensionality": "overfitting",
    "feature-scaling": "feature-scaling",
    "data-splitting": "data-splitting",
    "stratification": "data-splitting",
    "pipeline-order": "encoding-imputation-scaling",
    "leakage": "leakage-boundary",
    "temporal-structure": "data-splitting",
    "group-structure": "data-splitting",
    "nested-validation": "cross-validation",
    "sample-size-and-power": "diagnostic-uncertainty",
    "multiple-comparisons": "diagnostic-uncertainty",
    "reproducibility": "reproducibility",
    "dataset-drift": "dataset-drift",
    "outlier-screens": "outlier-handling",
    "metric-selection": "model-selection",
    "baselines": "baselines",
    "class-imbalance": "class-imbalance",
    "thresholds-and-costs": "thresholds",
    "uncertainty-intervals": "probabilistic-uncertainty",
    "slice-evaluation": "evaluation-partitions",
    "calibration": "probability-calibration",
    "feature-importance-methods": "feature-importance",
    "effect-shapes": "feature-importance",
    "learning-curves-and-capacity": "training-curves",
    "causal-caution": "causal-assumptions",
    "handoff-and-monitoring": "operation-history",
}

# Finding keys → curriculum concept slug (for gate citations + academy cited).
FINDING_CONCEPT_SLUG: dict[str, str] = {
    "eda.scope": "data-splitting",
    "quality.completeness": "missing-data",
    "quality.constants": "constant-and-near-constant",
    "quality.identifiers": "column-roles",
    "quality.duplicates": "duplicate-records",
    "quality.high_cardinality": "high-cardinality",
    "quality.near_constant": "constant-and-near-constant",
    "quality.text_hygiene": "text-hygiene",
    "quality.ranges": "measurement-units-and-ranges",
    "relationships.vif": "variance-inflation",
    "relationships.mi_leader": "mutual-information",
    "relationships.correlated_pairs": "derived-and-redundant-columns",
    "relationships.scaling": "feature-scaling",
    "outliers.univariate": "outlier-screens",
    "outliers.multivariate": "outlier-screens",
    "target.summary": "class-imbalance",
    "target.missing": "column-roles",
    "validation.drift": "dataset-drift",
    "validation.leakage": "leakage",
    "validation.temporal": "temporal-structure",
    "validation.grouping": "group-structure",
    "validation.sampling": "diagnostic-uncertainty",
    "distribution.skew": "skew-and-transforms",
    "evaluation.metric": "metric-selection",
    "evaluation.baseline": "baselines",
}


@dataclass(frozen=True, slots=True)
class _GateDef:
    gate_id: str
    stage: int
    question: str
    concept: str
    resolve: Callable[[dict[str, Any]], dict[str, str]]


def resolve_concept_key(slug: str) -> str | None:
    """Find the catalog note linked to a readiness topic.

    Try the topic slug directly, then look for a known alias. This lets a
    readiness lesson link to a concept note under a different name.

    Parameters
    ----------
    slug : str
        Readiness topic slug from the curriculum.

    Returns
    -------
    str or None
        Registered concept key, or None when the topic has no linked note.
    """
    if slug in CONCEPT_NOTES:
        return slug
    alias = CONCEPT_ALIASES.get(slug)
    if alias and alias in CONCEPT_NOTES:
        return alias
    return None


def build_gates_payload(report: dict[str, Any]) -> dict[str, Any]:
    """Compute the readiness checks shown in the EDA App.

    Evaluate each check using the measured report scope and attach evidence
    and teaching links. The browser manages reminders for the open tab.

    Parameters
    ----------
    report : dict[str, Any]
        Serialized EDA report containing the measurements and findings.

    Returns
    -------
    dict[str, Any]
        Readiness rows, status counts, explanatory text and stage groups.
    """
    ctx = build_gate_context(report)
    partial_detail = ctx["sampled"] or ctx["analysisColumns"] < ctx["colCount"]
    findings = list(report.get("findings") or [])
    target = ctx["target"]
    rows: list[dict[str, Any]] = []
    for gate in _GATE_DEFS:
        if target and target.get("labeledRows") == 0 and gate.gate_id in {
            "00.4", "03.2", "04.1", "04.2", "04.3", "04.4", "04.7",
        }:
            resolved = {
                "status": OPEN,
                "evidence": f"“{target['name']}” is marked as the target. No usable target values were found in the measured scope.",
                "closes": "Confirm how the outcome is recorded and obtain usable labels before choosing or evaluating a supervised model.",
            }
        else:
            resolved = gate.resolve(ctx)
        status = str(resolved["status"])
        evidence = resolved["evidence"]
        if status == CLEAR and partial_detail and gate.gate_id in {"02.1", "02.2", "02.3", "02.4", "03.12"}:
            status = OPEN
            evidence = (
                f"Detailed diagnostics here covered {_fmt_n(ctx['rows'])} of {_fmt_n(ctx['rowsTotal'])} rows "
                f"and {_fmt_n(ctx['analysisColumns'])} of {_fmt_n(ctx['colCount'])} columns. "
                "Review the remaining scope before closing this check."
            )
        concept_key = resolve_concept_key(gate.concept)
        cited = [
            {"key": item.get("key"), "label": item.get("title") or item.get("summary") or item.get("key")}
            for item in findings
            if FINDING_CONCEPT_SLUG.get(str(item.get("key", ""))) == gate.concept
        ]
        row = {
            "id": gate.gate_id,
            "key": gate.gate_id,
            "stage": gate.stage,
            "question": gate.question,
            "concept": gate.concept,
            "concept_key": concept_key,
            "concept_title": CONCEPT_NOTES[concept_key].title if concept_key else None,
            "status": status,
            "status_label": GATE_STATUS_LABELS.get(status, status),
            "evidence": evidence,
            "closes": resolved["closes"],
            "findings": cited,
            "is_clear": status == CLEAR,
            "is_open": status == OPEN,
            "is_human": status == HUMAN,
            "is_na": status == NA,
            "session_mark_eligible": status in {HUMAN, OPEN},
        }
        rows.append(enrich_gate_row(row, ctx))

    def _count(status: str) -> int:
        return sum(1 for row in rows if row["status"] == status)

    answerable = sum(1 for row in rows if row["status"] != NA)
    clear_n = _count(CLEAR)
    counts = {
        "clear": clear_n,
        "open": _count(OPEN),
        "human": _count(HUMAN),
        "na": _count(NA),
        "total": len(rows),
        "answerable": answerable,
    }
    settled_pct = f"{round(100 * clear_n / max(1, answerable))}%"
    groups: list[dict[str, Any]] = []
    for stage in GATE_STAGES:
        mine = [row for row in rows if row["stage"] == stage["key"]]
        if not mine:
            continue
        outstanding = sum(1 for row in mine if row["is_open"] or row["is_human"])
        groups.append(
            {
                "key": stage["key"],
                "n": stage["n"],
                "label": stage["label"],
                "blurb": stage["blurb"],
                "rows": mine,
                "count_label": (
                    f"{len(mine)} {'gate' if len(mine) == 1 else 'gates'} · "
                    f"{outstanding} outstanding"
                ),
            }
        )
    scope = f"Detailed analysis used {scope_phrase(report)}."
    if partial_detail:
        scope += f" Missing-value and exact duplicate counts, where available, describe all {_fmt_n(ctx['rowsTotal'])} report rows."
    return {
        "rows": rows,
        "report_scope": scope,
        "counts": counts,
        "settled_pct": settled_pct,
        "stages": list(GATE_STAGES),
        "groups": groups,
        "ephemeral_notice": (
            "Reminders last in this tab until you refresh. Record decisions you want to keep in your project notes."
        ),
        "persistence": {
            "human_decisions": False,
            "session_api": False,
            "disk": False,
            "reason": "ui_only_privacy",
        },
        "teaching": {
            "sidebar": True,
            "depth": "beginner_to_advanced",
            "worked_examples": True,
            "adaptive": True,
            "persistence": False,
        },
    }


def _coalesce(*values: Any) -> Any:
    """Choose an available measurement without treating an observed zero as missing."""
    return next((value for value in values if value is not None), None)


def build_gate_context(report: dict[str, Any]) -> dict[str, Any]:
    """Prepare the measurements used to evaluate readiness checks.

    Gather role, target, quality and split evidence from the report. Preserve
    the distinction between detailed and full-report measurements so each
    rule can explain what it checked.

    Parameters
    ----------
    report : dict[str, Any]
        Serialized EDA report from the selected dataset or partition.

    Returns
    -------
    dict[str, Any]
        Measurements and scope metadata used by gate rules and Academy lessons.
    """
    overview = report.get("overview") or {}
    quality = report.get("quality") or {}
    univariate = report.get("univariate") or {}
    bivariate = report.get("bivariate") or {}
    multivariate = report.get("multivariate") or {}
    target = report.get("target") or {}
    drift = report.get("drift") or {}
    outliers = report.get("outliers") or {}
    warnings = list(report.get("warnings") or [])

    n_rows = int(_coalesce(overview.get("n_rows"), overview.get("analysis_rows"), 0))
    analysis_rows = int(_coalesce(overview.get("analysis_rows"), n_rows))
    columns = list(overview.get("columns") or overview.get("analysis_columns") or [])
    dtypes = overview.get("dtypes") or {}
    per_column = univariate.get("per_column") or {}

    missing_rate = quality.get("missing_rate_by_column") or {}
    missing_list: list[dict[str, Any]] = []
    if isinstance(missing_rate, dict):
        for name, rate in missing_rate.items():
            try:
                rate_f = float(rate)
            except (TypeError, ValueError):
                continue
            if rate_f > 0:
                missing_list.append({"name": str(name), "missingRate": rate_f})
        missing_list.sort(key=lambda item: item["missingRate"], reverse=True)

    numeric: list[dict[str, Any]] = []
    profiled_numeric: list[dict[str, Any]] = []
    unprofiled: list[str] = []
    skewed: list[dict[str, Any]] = []
    for name, stats in per_column.items():
        if not isinstance(stats, dict):
            continue
        kind = str(stats.get("kind") or "")
        if kind != "numeric":
            continue
        row = {
            "name": str(name),
            "negatives": int(stats.get("negatives") or 0),
            "outlierRate": float(
                (outliers.get("per_column") or {}).get(name, {}).get("iqr_outlier_rate") or 0
            )
            if isinstance((outliers.get("per_column") or {}).get(name), dict)
            else 0.0,
            "skew": float(stats.get("skew") or 0),
            "min": stats.get("min"),
            "max": stats.get("max"),
        }
        numeric.append(row)
        if all(stats.get(key) is not None for key in ("min", "q25", "q75", "max")):
            profiled_numeric.append(row)
        else:
            unprofiled.append(str(name))
        if abs(float(stats.get("skew") or 0)) > 1:
            skewed.append({"name": str(name), "skew": float(stats.get("skew") or 0)})

    cols = []
    mixed = set(str(x) for x in (quality.get("mixed_type_suspect_columns") or []))
    for name in columns:
        cols.append(
            {
                "name": str(name),
                "dtype": str(dtypes.get(name, "unknown")),
                "mixedType": str(name) in mixed,
            }
        )

    high_card = []
    for item in quality.get("high_cardinality_columns") or []:
        if isinstance(item, dict):
            high_card.append(
                {
                    "name": str(item.get("column") or item.get("name") or ""),
                    "distinct": int(item.get("n_unique") or item.get("distinct") or 0),
                }
            )
        else:
            stats = per_column.get(str(item)) or {}
            full_count = (quality.get("high_cardinality_counts") or {}).get(str(item))
            if full_count is None and analysis_rows == n_rows:
                full_count = _coalesce(stats.get("nunique"), stats.get("n_unique"), stats.get("unique"))
            distinct = int(full_count) if full_count is not None else None
            high_card.append({"name": str(item), "distinct": distinct})

    corr_pairs: list[dict[str, Any]] = []
    for item in bivariate.get("top_abs_pearson_pairs") or []:
        if not isinstance(item, dict):
            continue
        corr_pairs.append(
            {
                "a": str(item.get("a") or item.get("column_a") or item.get("left") or ""),
                "b": str(item.get("b") or item.get("column_b") or item.get("right") or ""),
                "r": float(item.get("r") or item.get("corr") or item.get("correlation") or 0),
            }
        )
    pearson = bivariate.get("pearson")
    has_corr = bool(corr_pairs) or bool(pearson)

    mi_rows = []
    mi_raw = bivariate.get("mutual_information_vs_target") or []
    if isinstance(mi_raw, list):
        mi_rows = mi_raw
    elif isinstance(mi_raw, dict):
        mi_rows = [{"feature": k, "mi": v} for k, v in mi_raw.items()]

    vif_rows: list[dict[str, Any]] = []
    vif_raw = multivariate.get("vif") or []
    if isinstance(vif_raw, list):
        for item in vif_raw:
            if isinstance(item, dict):
                vif_rows.append(
                    {
                        "name": str(item.get("column") or item.get("feature") or item.get("name") or ""),
                        "vif": float(item.get("vif") or 0),
                    }
                )
    elif isinstance(vif_raw, dict):
        for name, value in vif_raw.items():
            if isinstance(value, dict):
                vif_rows.append({"name": str(name), "vif": float(value.get("vif") or 0)})
            else:
                try:
                    vif_rows.append({"name": str(name), "vif": float(value)})
                except (TypeError, ValueError):
                    continue
    vif_rows.sort(key=lambda item: item["vif"], reverse=True)

    target_summary = target.get("summary") or {}
    target_payload = None
    if target.get("column"):
        task = "regression"
        classes: list[dict[str, Any]] | None = None
        if str(target_summary.get("type") or "").startswith("classification"):
            task = "classification"
            counts = target_summary.get("class_counts") or {}
            classes = [
                {"label": str(label), "count": int(count)} for label, count in counts.items()
            ]
        stats = None
        if task == "regression":
            stats = {
                "median": _coalesce(target_summary.get("median"), target_summary.get("p50")),
            }
        target_payload = {
            "name": str(target.get("column")),
            "task": task,
            "classes": classes,
            "stats": stats,
            "scopeRows": target.get("n_rows"),
            "labeledRows": (
                target.get("non_missing_target_rows")
                if target.get("non_missing_target_rows") is not None
                else sum(item["count"] for item in classes) if classes else None
            ),
        }

    mv = outliers.get("multivariate") or {}
    anomalies = None
    if isinstance(mv, dict) and _coalesce(mv.get("flagged_count"), mv.get("n_flagged")) is not None:
        anomalies = {
            "flagged": int(_coalesce(mv.get("flagged_count"), mv.get("n_flagged"), 0)),
            "scored": int(_coalesce(mv.get("n_scored"), mv.get("scored"), analysis_rows)),
            "contamination": float(_coalesce(mv.get("contamination"), 0.05)),
        }

    dup_count = quality.get("duplicate_row_count")
    duplicates = {"rows": int(dup_count)} if dup_count is not None else None

    roles = overview.get("roles") or {}
    group_names = [str(name) for name, role in roles.items() if role == "group"]
    group_col = None
    if len(group_names) == 1:
        group_name = group_names[0]
        summary = overview.get("group_summary") or {}
        if summary.get("name") != group_name:
            summary = {}
        group_col = {
            "name": group_name,
            "groups": summary.get("groups"),
            "observedRows": summary.get("observedRows"),
        }
    elif group_names:
        group_col = {"names": group_names}

    datetime_cols = list(overview.get("datetime_columns") or [])
    time_col = None
    if datetime_cols:
        name = str(next((col for col in datetime_cols if roles.get(col) == "time"), datetime_cols[0]))
        span = (overview.get("datetime_ranges") or {}).get(name) or {}
        time_col = {"name": name, "min": span.get("min"), "max": span.get("max"), "gaps": None}

    eligible_columns = overview.get("eligible_feature_columns")
    numeric_names = set(overview.get("numeric_columns") or (item["name"] for item in numeric))
    return {
        "rows": analysis_rows,
        "rowsTotal": n_rows,
        "colCount": len(columns) or int(overview.get("n_columns") or 0),
        "analysisColumns": _coalesce(overview.get("analysis_column_count"), overview.get("n_columns"), len(columns)),
        "sampled": analysis_rows < n_rows,
        "idLike": [str(x) for x in (quality.get("id_like_columns") or [])],
        "missingCells": int(quality["missing_cell_count"]) if quality.get("missing_cell_count") is not None else None,
        "missing": missing_list,
        "constants": [str(x) for x in quality["constant_columns"]] if quality.get("constant_columns") is not None else None,
        "nearConstant": [str(x) for x in quality["quasi_constant_columns"]] if quality.get("quasi_constant_columns") is not None else None,
        "highCard": high_card if quality.get("high_cardinality_columns") is not None else None,
        "numeric": numeric,
        "numericCount": len(numeric_names),
        "skewCount": sum(per_column[item["name"]].get("skew") is not None for item in numeric),
        "profiledNumeric": profiled_numeric,
        "unprofiled": unprofiled,
        "skewed": skewed,
        "cols": cols,
        "timeCol": time_col,
        "groupCol": group_col,
        "duplicates": duplicates,
        "duplicateStatus": quality.get("duplicate_status"),
        "corrPairs": corr_pairs,
        "hasCorr": has_corr,
        "mi": mi_rows,
        "vif": vif_rows,
        "vifThreshold": 5.0,
        "eligible": len(eligible_columns or []),
        "eligibleNumeric": len(numeric_names.intersection(eligible_columns or [])),
        "eligibleColumns": eligible_columns,
        "roles": roles,
        "completeRows": int(_coalesce(multivariate.get("complete_case_rows"), analysis_rows)),
        "categorical": [str(x) for x in (overview.get("categorical_columns") or [])],
        "target": target_payload,
        "leakage": [],
        "drifted": flagged_column_names(drift.get("flagged_columns")),
        "driftAvailable": drift.get("available") is True,
        "driftSkipped": len(drift.get("skipped_columns") or {}),
        "textScreenScope": quality.get("text_screen_scope"),
        "anomalies": anomalies,
        "ds": {
            "engine": str(overview.get("engine") or "pandas"),
            "version": str(overview.get("mode") or "memory"),
        },
    }


def _fmt_n(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(rate: float, digits: int = 1) -> str:
    return f"{rate * 100:.{digits}f}%"


def _fmt_compact(value: float) -> str:
    if value >= 1000:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _plural(n: int, word: str) -> str:
    return word if n == 1 else f"{word}s"


def _list_names(items: list[Any], limit: int = 3) -> str:
    names = [str(x if not isinstance(x, dict) else x.get("name") or x.get("column") or x) for x in items]
    names = [n for n in names if n]
    if not names:
        return ""
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" (+{len(names) - limit})"


def _gate(
    gate_id: str,
    stage: int,
    question: str,
    concept: str,
    resolve: Callable[[dict[str, Any]], dict[str, str]],
) -> _GateDef:
    return _GateDef(gate_id, stage, question, concept, resolve)


def _r00_1(c: dict[str, Any]) -> dict[str, str]:
    return {
        "status": HUMAN,
        "evidence": (
            f"Detailed analysis used {_fmt_n(c['rows'])} rows and "
            f"{_fmt_n(c['analysisColumns'])} columns. The report has no written decision for the model."
        ),
        "closes": "Write who will use the prediction, what they will do and when they will act.",
    }


def _r00_2(c: dict[str, Any]) -> dict[str, str]:
    id_like = c.get("idLike") or []
    if id_like:
        return {
            "status": OPEN,
            "evidence": (
                f"{_list_names(id_like, 3)} "
                f"{'is' if len(id_like) == 1 else 'are'} near-unique across "
                f"{_fmt_n(c['rowsTotal'])} rows. Confirm the key with a uniqueness check."
            ),
            "closes": "A named key with a uniqueness check that passes.",
        }
    return {
        "status": HUMAN,
        "evidence": "No near-unique column was observed, so no candidate key is visible in the frame.",
        "closes": "A named key with a uniqueness check that passes.",
    }


def _r00_3(c: dict[str, Any]) -> dict[str, str]:
    sampled = " under sampling" if c.get("sampled") else ""
    return {
        "status": HUMAN,
        "evidence": (
            f"{_fmt_n(c['rows'])} of {_fmt_n(c['rowsTotal'])} rows examined{sampled}; "
            "filters applied before ingestion are not recorded in this report."
        ),
        "closes": "The extract query, the window, and what was excluded.",
    }


def _r00_4(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    if target:
        return {
            "status": HUMAN,
            "evidence": (
                f"{target['name']} is used as a {target['task']} target; "
                "how it was constructed is not recorded."
            ),
            "closes": "Write down when prediction begins, how far ahead it looks and how you handle outcomes you cannot observe.",
        }
    return {
        "status": NA,
        "evidence": "This report has no target. If the task needs predictions of an outcome, name the column that records it.",
        "closes": "Choose an outcome column if the task requires one.",
    }


def _r00_5(c: dict[str, Any]) -> dict[str, str]:
    ds = c.get("ds") or {}
    return {
        "status": HUMAN,
        "evidence": (
            f"{c['colCount']} columns profiled on {ds.get('engine')} {ds.get('version')}; "
            "no lineage or refresh schedule travels with them."
        ),
        "closes": "Source, derivation and known-at time per column.",
    }


def _r00_6(c: dict[str, Any]) -> dict[str, str]:
    return {
        "status": HUMAN,
        "evidence": f"No sensitivity classification is attached to any of the {c['colCount']} columns.",
        "closes": "An inventory naming personal, protected and neither - plus which are kept for evaluation only.",
    }


def _r01_1(c: dict[str, Any]) -> dict[str, str]:
    counts: dict[str, int] = {}
    for col in c.get("cols") or []:
        dtype = str(col.get("dtype") or "unknown")
        counts[dtype] = counts.get(dtype, 0) + 1
    blob = ", ".join(f"{n} {t}" for t, n in sorted(counts.items())) or "no columns"
    return {
        "status": HUMAN,
        "evidence": f"{blob} - as loaded, not as asserted.",
        "closes": "An explicit dtype per column at load time.",
    }


def _r01_2(c: dict[str, Any]) -> dict[str, str]:
    if c.get("missingCells") is None:
        return {
            "status": OPEN,
            "evidence": "Missing-cell count unavailable; completeness has not been established by this report.",
            "closes": "Count missing values first. If you fill a value, learn the fill value from training rows.",
        }
    if c["missingCells"] == 0:
        return {
            "status": CLEAR,
            "evidence": f"No missing cells across {c['colCount']} columns.",
            "closes": "Choose how to handle each missing input using training data. Check why any target values are missing.",
        }
    missing = c.get("missing") or []
    if not missing:
        return {
            "status": OPEN,
            "evidence": f"{_fmt_n(c['missingCells'])} cells missing; per-column missing rates are unavailable.",
            "closes": "Count missing values in each column. Decide how to handle the affected inputs using training data.",
        }
    worst = missing[0]
    return {
        "status": OPEN,
        "evidence": (
            f"{_fmt_n(c['missingCells'])} cells missing across {len(missing)} "
            f"{_plural(len(missing), 'column')}; worst is {worst['name']} at "
            f"{_fmt_pct(float(worst['missingRate']), 1)}."
        ),
        "closes": "Choose how to handle each missing input using training data. Check why any target values are missing.",
    }


def _r01_3(c: dict[str, Any]) -> dict[str, str]:
    missing = c.get("missing") or []
    if missing:
        return {
            "status": OPEN,
            "evidence": (
                f"{len(missing)} {_plural(len(missing), 'column')} carry gaps; "
                "no mechanism was inferred for any of them."
            ),
            "closes": "Write what you know about why the values are missing and which rows may be affected.",
        }
    if c.get("missingCells") is None or c["missingCells"] > 0:
        return {
            "status": OPEN,
            "evidence": "Column-level missing counts are unavailable in this report.",
            "closes": "Count missing values first. Check whether the gaps follow a pattern you can explain.",
        }
    return {
        "status": NA,
        "evidence": "Nothing is missing in this extract.",
        "closes": "Write what you know about why the values are missing and which rows may be affected.",
    }


def _r01_4(c: dict[str, Any]) -> dict[str, str]:
    d = c.get("duplicates")
    if not d:
        reason = c.get("duplicateStatus")
        evidence = "Exact duplicate count unavailable. Review duplicates within the selected scope."
        if reason == "deferred":
            evidence = "The duplicate check was deferred. Request it with check_duplicates=True."
        elif reason == "memory_limit":
            evidence = "The duplicate check reached DuckDB's memory limit."
        elif reason == "skipped":
            evidence = "The duplicate check was skipped."
        return {
            "status": OPEN,
            "evidence": evidence,
            "closes": "Decide what one row represents. Fix confirmed copies before splitting and keep genuine repeat events.",
        }
    ok = not d["rows"]
    if ok:
        return {
            "status": CLEAR,
            "evidence": f"No exact duplicate rows across {_fmt_n(c['rowsTotal'])} rows. Key uniqueness was not assessed.",
            "closes": "Decide what one row represents. Fix confirmed copies before splitting and keep genuine repeat events.",
        }
    return {
        "status": OPEN,
        "evidence": f"{_fmt_n(d['rows'])} exact duplicate {_plural(int(d['rows']), 'row')} across {_fmt_n(c['rowsTotal'])} rows. Key uniqueness was not assessed.",
        "closes": "Decide what one row represents. Fix confirmed copies before splitting and keep genuine repeat events.",
    }


def _r01_5(c: dict[str, Any]) -> dict[str, str]:
    if c.get("constants") is None or c.get("nearConstant") is None:
        return {
            "status": OPEN,
            "evidence": "Constant or near-constant screen unavailable; an empty list of flags has not been established for both screens.",
            "closes": "Run both quality screens before deciding which columns to remove or keep.",
        }
    constants = c.get("constants") or []
    near = c.get("nearConstant") or []
    n = len(constants) + len(near)
    if n:
        const_bit = f" ({_list_names(constants, 3)})" if constants else ""
        return {
            "status": OPEN,
            "evidence": (
                f"{len(constants)} constant and {len(near)} near-constant "
                f"{_plural(n, 'column')}{const_bit}."
            ),
            "closes": "Review the rare values and record which fields you will keep, group or remove.",
        }
    return {
        "status": CLEAR,
        "evidence": "No constant or near-constant columns were observed.",
        "closes": "Constants ignored, near-constants coarsened or knowingly kept.",
    }


def _r01_6(c: dict[str, Any]) -> dict[str, str]:
    if c.get("highCard") is None:
        return {
            "status": OPEN,
            "evidence": "Categorical cardinality screen unavailable; level counts have not been established by this report.",
            "closes": "Count the distinct values before choosing how to represent them and how to handle new values.",
        }
    high = c.get("highCard") or []
    if high:
        if any(x.get("distinct") is None for x in high):
            return {
                "status": OPEN,
                "evidence": f"{len(high)} categorical {_plural(len(high), 'column')} flagged by the quality screen; full-frame level counts are unavailable, so one-hot width cannot be estimated.",
                "closes": "Measure full-frame categorical levels before choosing an in-fold encoding and unseen-level policy.",
            }
        added = sum(int(x.get("distinct") or 0) for x in high)
        return {
            "status": OPEN,
            "evidence": (
                f"{len(high)} categorical {_plural(len(high), 'column')} flagged by the quality screen; "
                f"one-hot would add about {_fmt_n(added)} columns."
            ),
            "closes": "Choose how to represent common, rare and new values. Learn mappings from training rows in each split.",
        }
    return {
        "status": CLEAR,
        "evidence": "No categorical column met this report's high-cardinality screening threshold.",
        "closes": "Group-rare, in-fold target encoding or attribute replacement - plus an unseen-level policy.",
    }


def _r01_7(c: dict[str, Any]) -> dict[str, str]:
    negs = [n for n in (c.get("numeric") or []) if int(n.get("negatives") or 0) > 0]
    if negs:
        return {
            "status": OPEN,
            "evidence": (
                f"{len(negs)} numeric {_plural(len(negs), 'column')} contain negatives "
                f"({_list_names(negs, 3)}); legitimacy is a domain question."
            ),
            "closes": "Check the expected units and range. Convert special codes to blanks only after confirming their meaning.",
        }
    return {
        "status": HUMAN,
        "evidence": "No negative values observed; no range assertion has been declared either.",
        "closes": "A min/max assertion per numeric column and sentinels converted to missing.",
    }


def _r01_8(c: dict[str, Any]) -> dict[str, str]:
    mixed = sum(1 for x in (c.get("cols") or []) if x.get("mixedType"))
    if mixed:
        return {
            "status": OPEN,
            "evidence": (
                f"The screen flagged mixed text formats in {mixed} {_plural(mixed, 'column')}. "
                "Check the values before grouping labels."
            ),
            "closes": "Check which text values mean the same thing, then apply the same cleaning rules to future inputs.",
        }
    if c.get("textScreenScope"):
        return {
            "status": HUMAN,
            "evidence": "The bounded text check found no mixed representations.",
            "closes": "Review text values for case and formatting differences.",
        }
    return {
        "status": HUMAN,
        "evidence": "The report has no mixed-format flags. Inspect examples for differences in spelling, spacing and case.",
        "closes": "Check which text values mean the same thing, then apply the same cleaning rules to future inputs.",
    }


def _r01_9(c: dict[str, Any]) -> dict[str, str]:
    return {
        "status": HUMAN,
        "evidence": f"{_fmt_n(c['rows'])} rows are present; no join history travels with the frame.",
        "closes": "Expected cardinality and a minimum match rate per join.",
    }


def _r01_10(c: dict[str, Any]) -> dict[str, str]:
    return {
        "status": HUMAN,
        "evidence": f"{c['colCount']} columns were profiled independently; no cross-field constraint was tested.",
        "closes": "One assertion per known relationship, run on every extract.",
    }


def _r01_11(c: dict[str, Any]) -> dict[str, str]:
    time_col = c.get("timeCol")
    if time_col:
        return {
            "status": OPEN,
            "evidence": (
                f"{time_col['name']} spans {time_col.get('min')} to {time_col.get('max')}; "
                "format and timezone are not recorded."
            ),
            "closes": "Verify the date format, time zone and expected first and last dates.",
        }
    return {
        "status": HUMAN,
        "evidence": "No column is typed as a date, which is not the same as the rows being order-free.",
        "closes": "Verify the date format, time zone and expected first and last dates.",
    }


def _r01_12(c: dict[str, Any]) -> dict[str, str]:
    n = len(c.get("numeric") or [])
    return {
        "status": HUMAN,
        "evidence": (
            f"{n} numeric {_plural(n, 'column')} were summarised; "
            "digit preference and edge pile-ups were not tested."
        ),
        "closes": "True precision per column and edge masses classified as caps or tails.",
    }


def _r02_1(c: dict[str, Any]) -> dict[str, str]:
    numeric = c.get("numeric") or []
    if not numeric:
        return {
            "status": OPEN if c["numericCount"] else NA,
            "evidence": (
                "The report lists numeric columns outside the detailed analysis."
                if c["numericCount"] else "The report has no numeric columns."
            ),
            "closes": "Use a histogram and quartiles to describe each relevant numeric column.",
        }
    unprofiled = c.get("unprofiled") or []
    if unprofiled:
        return {
            "status": OPEN,
            "evidence": (
                f"{len(numeric)} numeric {_plural(len(numeric), 'column')} present, but "
                f"{len(unprofiled)} have missing quartiles or range values in this profile."
            ),
            "closes": "Use a histogram and quartiles to describe each relevant numeric column.",
        }
    return {
        "status": CLEAR,
        "evidence": f"{len(numeric)} numeric {_plural(len(numeric), 'column')} summarised with quartiles and ranges.",
        "closes": "Use a histogram and quartiles to describe each relevant numeric column.",
    }


def _r02_2(c: dict[str, Any]) -> dict[str, str]:
    skewed = c.get("skewed") or []
    if not c["numericCount"]:
        return {
            "status": NA,
            "evidence": "This report has no numeric distributions to check for skew.",
            "closes": "Review this if numeric measurements are added.",
        }
    if skewed:
        sample = ", ".join(f"{x['name']} ({x['skew']:.2f})" for x in skewed[:3])
        return {
            "status": OPEN,
            "evidence": f"Absolute skew was greater than 1 in {len(skewed)} {_plural(len(skewed), 'column')}. Examples are {sample}.",
            "closes": "Compare scales with your chosen model. Learn any transformation from the training rows in each split.",
        }
    if c["skewCount"] < len(c["numeric"]) or not c["skewCount"]:
        return {
            "status": OPEN,
            "evidence": "Skew was unavailable for one or more numeric columns. A column needs enough usable values to estimate it.",
            "closes": "Inspect the affected columns before deciding whether to change their scale.",
        }
    return {
        "status": CLEAR,
        "evidence": "None of the checked numeric distributions had an absolute skew greater than 1.",
        "closes": "Compare scales with your chosen model. Learn any transformation from the training rows in each split.",
    }


def _r02_3(c: dict[str, Any]) -> dict[str, str]:
    pairs = c.get("corrPairs") or []
    if not c.get("hasCorr"):
        return {
            "status": OPEN,
            "evidence": "No pairwise correlations were supplied in this profile, so redundancy has not been screened.",
            "closes": "Confirm which fields repeat the same information before removing any of them.",
        }
    near = [p for p in pairs if abs(float(p.get("r") or 0)) >= 0.95]
    if near:
        sample = "; ".join(f"{p['a']} × {p['b']}" for p in near[:2])
        return {
            "status": OPEN,
            "evidence": f"{len(near)} {_plural(len(near), 'pair')} correlate above |0.95| ({sample}).",
            "closes": "Confirm which fields repeat the same information before removing any of them.",
        }
    if not pairs:
        return {
            "status": OPEN,
            "evidence": "This report does not list any measured pair values for the redundancy screen.",
            "closes": "Inspect measured feature pairs and verify any suspected duplicate information.",
        }
    strongest = max(pairs, key=lambda pair: abs(pair["r"]))["r"]
    return {
        "status": CLEAR,
        "evidence": f"No reported pair reached an absolute correlation of 0.95. The strongest reported value was {float(strongest):.3f}.",
        "closes": "Confirm which fields repeat the same information before removing any of them.",
    }


def _r02_4(c: dict[str, Any]) -> dict[str, str]:
    vif = c.get("vif") or []
    threshold = float(c.get("vifThreshold") or 5)
    if not vif:
        if c.get("eligibleNumeric", 0) >= 2:
            return {
                "status": OPEN,
                "evidence": "This report lists eligible numeric features but supplies no variance inflation scores.",
                "closes": "Check whether enough complete rows are available and run the score before interpreting coefficients.",
            }
        return {
            "status": NA,
            "evidence": "Variance inflation needs at least two numeric features in the checked scope.",
            "closes": "Review this when the set of features changes.",
        }
    over = [v for v in vif if float(v.get("vif") or 0) >= threshold]
    if over:
        return {
            "status": OPEN,
            "evidence": (
                f"{len(over)} {_plural(len(over), 'feature')} above the {threshold:.1f} threshold, "
                f"led by {over[0]['name']} at {float(over[0]['vif']):.2f}."
            ),
            "closes": "Check which features make coefficients unstable. If you change the inputs, recompute the scores.",
        }
    return {
        "status": CLEAR,
        "evidence": (
            f"All features below the {threshold:.1f} threshold; "
            f"highest is {float(vif[0]['vif']):.2f}."
        ),
        "closes": "Record the features scored and which coefficients you plan to interpret.",
    }


def _r02_5(c: dict[str, Any]) -> dict[str, str]:
    pairs = c.get("corrPairs") or []
    mi = c.get("mi") or []
    if c.get("hasCorr") or mi:
        return {
            "status": OPEN,
            "evidence": (
                f"The report lists {len(pairs)} correlation pairs and {len(mi)} mutual information scores. "
                "Neither summary describes where a relationship bends or reverses."
            ),
            "closes": "Inspect plots by feature. Where useful, compare outcomes and counts across bins.",
        }
    return {
        "status": OPEN,
        "evidence": "The report has no measured relationship scores for this check.",
        "closes": "Inspect plots by feature. Where useful, compare outcomes and counts across bins.",
    }


def _r02_6(c: dict[str, Any]) -> dict[str, str]:
    cats = c.get("categorical") or []
    if cats:
        return {
            "status": OPEN,
            "evidence": (
                f"All figures are pooled across {_fmt_n(c['rows'])} rows; {len(cats)} categorical "
                f"{_plural(len(cats), 'column')} were available as stratifiers and none was used."
            ),
            "closes": "Compare the relationship within relevant groups and show how many observations support each result.",
        }
    return {
        "status": NA,
        "evidence": "No categorical column is available to stratify by.",
        "closes": "Each headline relationship recomputed within at least one plausible confounder.",
    }


def _r02_7(c: dict[str, Any]) -> dict[str, str]:
    eligible = int(c.get("eligible") or 0)
    if not eligible:
        return {
            "status": OPEN,
            "evidence": "The report lists no eligible model inputs for this calculation.",
            "closes": "Choose eligible inputs, then count the fitting rows and final encoded columns.",
        }
    ratio = c["rows"] / eligible
    return {
        "status": OPEN if ratio < 10 else HUMAN,
        "evidence": (
            f"{_fmt_n(c['rows'])} analysed rows and {eligible} eligible inputs give about "
            f"{ratio:.1f} rows per input before encoding."
        ),
        "closes": "Count training rows and encoded inputs, then check validation performance and the number of independent observations.",
    }


def _r02_8(c: dict[str, Any]) -> dict[str, str]:
    numeric = c.get("numeric") or []
    if not numeric:
        return {
            "status": NA,
            "evidence": "No numeric columns, so no scaling decision arises.",
            "closes": "A named scaler fitted in-fold, or a recorded decision that the model does not need one.",
        }
    spans = []
    for n in c.get("profiledNumeric") or []:
        try:
            span = abs(float(n["max"]) - float(n["min"]))
        except (TypeError, ValueError, KeyError):
            continue
        if span > 0:
            spans.append(span)
    if spans:
        factor = max(spans) / max(min(spans), 1e-12)
        return {
            "status": HUMAN,
            "evidence": (
                f"Numeric ranges differ by a factor of about {_fmt_compact(factor)}; "
                "no scaler is declared."
            ),
            "closes": "A named scaler fitted in-fold, or a recorded decision that the model does not need one.",
        }
    return {
        "status": HUMAN,
        "evidence": (
            f"{len(numeric)} numeric {_plural(len(numeric), 'column')} present but unranged "
            "in this profile; no scaler is declared."
        ),
        "closes": "A named scaler fitted in-fold, or a recorded decision that the model does not need one.",
    }


def _r03_1(c: dict[str, Any]) -> dict[str, str]:
    if c.get("timeCol"):
        return {
            "status": OPEN,
            "evidence": (
                f"“{c['timeCol']['name']}” is a date column. If you will predict later records, "
                "train on earlier records."
                + (" This report also has a group role. Check whether groups must stay together." if c.get("groupCol") else "")
            ),
            "closes": "Verify that the split matches how new cases arrive. Keep the final test set separate.",
        }
    group = c.get("groupCol")
    if group:
        if "names" in group:
            evidence = f"Choose a grouping column from {', '.join(group['names'])} before splitting."
        else:
            evidence = (
                f"{group['name']} is the declared group column. "
                "Keep each group in one partition."
            )
        return {
            "status": OPEN,
            "evidence": evidence,
            "closes": "Verify that the split matches how new cases arrive. Keep the final test set separate.",
        }
    return {
        "status": HUMAN,
        "evidence": "No time or group structure is declared; row independence is assumed rather than verified.",
        "closes": "Verify that the split matches how new cases arrive. Keep the final test set separate.",
    }


def _r03_2(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    if not target:
        return {"status": NA, "evidence": "No target is declared.", "closes": "A declared target."}
    if target.get("classes"):
        small = min(int(k["count"]) for k in target["classes"])
        return {
            "status": OPEN,
            "evidence": (
                f"Smallest class holds {_fmt_n(small)} rows; a 20% unstratified test set "
                f"would carry about {_fmt_n(round(small * 0.2))}."
            ),
            "closes": "Check class counts in each partition. Respect group and time boundaries when choosing the split.",
        }
    return {
        "status": OPEN,
        "evidence": f"{target['name']} is continuous, so stratification would need binning.",
        "closes": "Stratified split with the resulting shares verified per membership.",
    }


def _r03_3(c: dict[str, Any]) -> dict[str, str]:
    anomaly = ", anomaly scores" if c.get("anomalies") else ""
    return {
        "status": OPEN,
        "evidence": (
            f"Every statistic here - medians, correlations, VIF, MI{anomaly} - "
            f"was computed on the full {_fmt_n(c['rows'])} rows."
        ),
        "closes": "A pipeline object below the split that the cross-validator refits per fold.",
    }


def _r03_4(c: dict[str, Any]) -> dict[str, str]:
    leakage = c.get("leakage") or []
    if leakage:
        return {
            "status": OPEN,
            "evidence": (
                f"{len(leakage)} {_plural(len(leakage), 'suspect')} flagged by heuristic: "
                f"{_list_names(leakage, 3)}."
            ),
            "closes": "Record when each field becomes available. Fit preparation steps using training rows only.",
        }
    id_bit = (
        f", though {_list_names(c.get('idLike') or [], 2)} must stay out of the matrix"
        if c.get("idLike")
        else ""
    )
    return {
        "status": HUMAN,
        "evidence": f"No suspect flagged{id_bit}; column timing was not verified.",
        "closes": "A known-at time per column and every fitted step below the split.",
    }


def _r03_5(c: dict[str, Any]) -> dict[str, str]:
    time_col = c.get("timeCol")
    if time_col:
        earliest, latest = time_col.get("min"), time_col.get("max")
        evidence = (
            f"{time_col['name']} spans {earliest} to {latest}."
            if earliest is not None and latest is not None
            else f"{time_col['name']} is a time column. The report has no observed date range."
        )
        return {
            "status": OPEN,
            "evidence": evidence,
            "closes": "A forward split with a horizon-length gap, and every window closed before the prediction moment.",
        }
    return {
        "status": NA,
        "evidence": "No time column is declared in this frame.",
        "closes": "A forward split with a horizon-length gap, and every window closed before the prediction moment.",
    }


def _r03_6(c: dict[str, Any]) -> dict[str, str]:
    group = c.get("groupCol")
    if group:
        groups = group.get("groups")
        observed = group.get("observedRows")
        if "names" in group:
            evidence = "Group counts depend on which declared grouping column is selected."
        elif groups is None or observed is None:
            evidence = f"{group['name']} is declared, but group counts are unavailable."
        elif not groups:
            evidence = f"{group['name']} has no observed group labels."
        else:
            evidence = (
                f"{group['name']} identifies {_fmt_n(groups)} observed {_plural(groups, 'group')} "
                f"across {_fmt_n(observed)} labeled {_plural(observed, 'row')}."
            )
        return {
            "status": OPEN,
            "evidence": evidence,
            "closes": "A group-aware split and cross-validation, or a recorded finding that rows are independent.",
        }
    id_bit = (
        f"; {_list_names(c.get('idLike') or [], 2)} looks near-unique in this extract"
        if c.get("idLike")
        else ""
    )
    return {
        "status": HUMAN,
        "evidence": f"No group column is declared{id_bit}.",
        "closes": "A group-aware split and cross-validation, or a recorded finding that rows are independent.",
    }


def _r03_7(c: dict[str, Any]) -> dict[str, str]:
    return {
        "status": HUMAN,
        "evidence": (
            f"{_fmt_n(c['rows'])} rows would leave about {_fmt_n(round(c['rows'] * 0.2))} "
            f"rows in an illustrative 20% holdout."
        ),
        "closes": "Nested CV or a three-way split, with the reported number from rows that influenced nothing.",
    }


def _r03_8(c: dict[str, Any]) -> dict[str, str]:
    import math

    se = 1.96 * math.sqrt(0.25 / max(1, c["rows"])) * 100
    return {
        "status": OPEN if c["rows"] < 1000 else HUMAN,
        "evidence": (
            f"At {_fmt_n(c['rows'])} rows a proportion metric carries roughly "
            f"±{se:.1f} points before splitting."
        ),
        "closes": "The smallest actionable effect stated, and the interval width compared against it.",
    }


def _r03_9(c: dict[str, Any]) -> dict[str, str]:
    tests = len(c.get("corrPairs") or []) + len(c.get("mi") or [])
    return {
        "status": HUMAN,
        "evidence": f"The report shows {tests} correlation pairs and mutual information scores in these lists. Their count does not measure how many hypothesis tests were run.",
        "closes": "For any reported significance tests, check the tested family and how p-values were adjusted. Confirm important findings on independent rows.",
    }


def _r03_10(c: dict[str, Any]) -> dict[str, str]:
    ds = c.get("ds") or {}
    sampled = " under sampling" if c.get("sampled") else ""
    return {
        "status": OPEN,
        "evidence": (
            f"Run on {ds.get('engine')} {ds.get('version')} over {_fmt_n(c['rows'])} of "
            f"{_fmt_n(c['rowsTotal'])} rows{sampled}; no seed is reported."
        ),
        "closes": "A seed per random step, a sensitivity check across seeds, and a pinned extract.",
    }


def _r03_11(c: dict[str, Any]) -> dict[str, str]:
    drifted = c.get("drifted") or []
    if drifted:
        return {
            "status": OPEN,
            "evidence": (
                f"{len(drifted)} {_plural(len(drifted), 'column')} met the configured thresholds: "
                f"{_list_names(drifted, 5)}."
            ),
            "closes": "Check the split, data preparation and population before interpreting the shift.",
        }
    if not c.get("driftAvailable"):
        return {
            "status": OPEN,
            "evidence": "This report has no train/test distribution comparison.",
            "closes": "Compare distributions across the training and test partitions.",
        }
    if c.get("driftSkipped"):
        n = int(c["driftSkipped"])
        return {
            "status": OPEN,
            "evidence": f"No drift flags in the compared columns. {n} {_plural(n, 'column')} could not be checked.",
            "closes": "Review the skipped columns before relying on the comparison.",
        }
    return {
        "status": CLEAR,
        "evidence": "None of the compared columns crossed the train/test drift thresholds.",
        "closes": "Review flagged or untested columns after checking the split and how the data was prepared.",
    }


def _r03_12(c: dict[str, Any]) -> dict[str, str]:
    uni = sum(1 for n in (c.get("numeric") or []) if float(n.get("outlierRate") or 0) > 0)
    anomalies = c.get("anomalies")
    if anomalies:
        uni_bit = (
            f", plus {uni} {_plural(uni, 'column')} with IQR-fence values" if uni else ""
        )
        return {
            "status": OPEN,
            "evidence": (
                f"{_fmt_n(anomalies['flagged'])} of {_fmt_n(anomalies['scored'])} scored rows "
                f"marked at a {_fmt_pct(float(anomalies['contamination']), 0)} configured "
                f"contamination{uni_bit}."
            ),
            "closes": "Check whether a flag is an error, a real rare event, a different group or a special code.",
        }
    if uni:
        return {
            "status": OPEN,
            "evidence": f"{uni} numeric {_plural(uni, 'column')} carry values beyond the IQR fences.",
            "closes": "Check whether a flag is an error, a real rare event, a different group or a special code.",
        }
    return {
        "status": CLEAR,
        "evidence": "No univariate or multivariate outlier flags were raised.",
        "closes": "Each flag classified as error, rare event, subpopulation or sentinel.",
    }


def _r04_1(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    if not target:
        return {"status": NA, "evidence": "No target is declared.", "closes": "One headline metric plus diagnostics, with the population and threshold stated."}
    return {
        "status": HUMAN,
        "evidence": f"{target['name']} is {target['task']}; no metric is declared in this session.",
        "closes": "One headline metric plus diagnostics, with the population and threshold stated.",
    }


def _r04_2(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    if not target:
        return {"status": NA, "evidence": "No target is declared.", "closes": "Trivial and incumbent baselines scored on the same rows and the same metric."}
    if target.get("task") == "regression" and target.get("stats"):
        median = target["stats"].get("median")
        return {
            "status": OPEN,
            "evidence": (
                f"Observed target median ({_fmt_compact(float(median))}); select and fit a train-only baseline for the chosen metric."
                if median is not None else "Target median is unavailable in this report; compute a train-only baseline for the chosen metric."
            ),
            "closes": "Compare a simple rule and the current process on the same held-out rows using the same score.",
        }
    if target.get("classes"):
        labeled = sum(int(k["count"]) for k in target["classes"])
        maj = max(int(k["count"]) for k in target["classes"]) / max(1, labeled)
        return {
            "status": OPEN,
            "evidence": f"Observed majority share {_fmt_pct(maj, 1)} among {_fmt_n(labeled)} labeled rows; score a train-fitted constant baseline on held-out rows.",
            "closes": "Compare a simple rule and the current process on the same held-out rows using the same score.",
        }
    return {
        "status": OPEN,
        "evidence": "Observed class counts are unavailable; fit and score a constant baseline on labeled rows.",
        "closes": "Trivial and incumbent baselines scored on the same rows and the same metric.",
    }


def _r04_3(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    if not target or target.get("task") == "regression" or not target.get("classes"):
        return {
            "status": NA,
            "evidence": "No classification target in this frame.",
            "closes": "Choose metrics, weighting or resampling using the task's error costs and held-out checks.",
        }
    labeled = sum(int(k["count"]) for k in target["classes"])
    parts = ", ".join(
        f"{k['label']} {_fmt_pct(int(k['count']) / max(1, labeled), 1)}"
        for k in target["classes"]
    )
    return {
        "status": OPEN,
        "evidence": f"{parts} among {_fmt_n(labeled)} labeled rows; interpret accuracy alongside per-class performance and error costs.",
        "closes": "Choose metrics, weighting or resampling using the task's error costs and held-out checks.",
    }


def _r04_4(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    classes = (target or {}).get("classes") if target else None
    if not classes or len(classes) != 2:
        return {
            "status": NA,
            "evidence": "No binary target, so no single cut arises.",
            "closes": "Choose a threshold on validation data using the costs you agreed on. Keep it fixed for the final test.",
        }
    return {
        "status": OPEN,
        "evidence": (
            "Declare the positive label and error costs. For calibrated posterior probabilities, "
            "the 0.5 cut corresponds to equal false-positive and false-negative costs."
        ),
        "closes": "A cut derived from C_FP/(C_FP+C_FN), tuned on validation and frozen.",
    }


def _r04_5(c: dict[str, Any]) -> dict[str, str]:
    complete = c.get("completeRows", c["rows"])
    complete_bit = (
        f" ({_fmt_n(complete)} complete cases for some)" if complete != c["rows"] else ""
    )
    return {
        "status": OPEN,
        "evidence": f"The detail analysis uses {_fmt_n(c['rows'])} rows{complete_bit}.",
        "closes": "Bootstrap intervals at the level of independence, and rounding that matches them.",
    }


def _r04_6(c: dict[str, Any]) -> dict[str, str]:
    cats = c.get("categorical") or []
    if cats:
        time_bit = ", plus periods" if c.get("timeCol") else ""
        return {
            "status": OPEN,
            "evidence": (
                f"{len(cats)} categorical {_plural(len(cats), 'column')} could define slices"
                f"{time_bit}; all figures here are pooled."
            ),
            "closes": "Predefined slices with support and intervals, and a named response to every material gap.",
        }
    return {
        "status": HUMAN,
        "evidence": "No categorical column is available to slice by.",
        "closes": "Predefined slices with support and intervals, and a named response to every material gap.",
    }


def _r04_7(c: dict[str, Any]) -> dict[str, str]:
    target = c.get("target")
    if not target or target.get("task") == "regression" or not target.get("classes"):
        return {
            "status": NA,
            "evidence": "No probabilistic classification target here.",
            "closes": "If you use the scores as probabilities, compare them with observed rates on held-out rows.",
        }
    return {
        "status": HUMAN,
        "evidence": (
            f"{target['name']} would produce scores; whether they are used as probabilities "
            "is a product decision, not a data one."
        ),
        "closes": "Write down whether the scores will be used as probabilities. If so, compare them with observed rates on held-out rows.",
    }


def _r05_1(c: dict[str, Any]) -> dict[str, str]:
    hot = [p for p in (c.get("corrPairs") or []) if abs(float(p.get("r") or 0)) >= 0.8]
    hot_bit = (
        f", of which {len(hot)} correlated {_plural(len(hot), 'pair')} will share credit"
        if hot
        else ""
    )
    return {
        "status": OPEN,
        "evidence": (
            f"{c['eligible']} eligible {_plural(int(c['eligible'] or 0), 'feature')} "
            f"would enter the calculation{hot_bit}."
        ),
        "closes": "Permutation importance on held-out rows, repeated, with redundant groups noted.",
    }


def _r05_2(c: dict[str, Any]) -> dict[str, str]:
    numeric = c.get("numeric") or []
    if not numeric:
        return {
            "status": NA,
            "evidence": "No numeric features to sweep.",
            "closes": "Partial-dependence and ICE curves clipped to the data's own percentiles, with density shown.",
        }
    skewed = c.get("skewed") or []
    skew_bit = (
        f", {len(skewed)} of them skewed enough to narrow the supported range sharply"
        if skewed
        else ""
    )
    return {
        "status": OPEN,
        "evidence": f"{len(numeric)} numeric {_plural(len(numeric), 'feature')} could be swept{skew_bit}.",
        "closes": "Partial-dependence and ICE curves clipped to the data's own percentiles, with density shown.",
    }


def _r05_3(c: dict[str, Any]) -> dict[str, str]:
    eligible = max(1, int(c.get("eligible") or 1))
    ratio = c["rows"] / eligible
    regime = " - the regime where variance usually dominates" if ratio < 20 else ""
    return {
        "status": OPEN,
        "evidence": f"About {round(ratio)} rows per feature{regime}; no curve has been drawn.",
        "closes": "A learning curve with fold error bars, read before any hyper-parameter search.",
    }


def _r05_4(c: dict[str, Any]) -> dict[str, str]:
    pairs = c.get("corrPairs") or []
    mi = c.get("mi") or []
    mi_bit = f" and {len(mi)} MI {_plural(len(mi), 'estimate')}" if mi else ""
    return {
        "status": OPEN,
        "evidence": (
            f"{len(pairs)} correlation {_plural(len(pairs), 'pair')}{mi_bit} from observational "
            "rows; no assignment mechanism is recorded."
        ),
        "closes": "Associations reported as associations, with the confounders that would need measuring listed.",
    }


def _r05_5(c: dict[str, Any]) -> dict[str, str]:
    parts = [f"VIF {float(c.get('vifThreshold') or 5):.1f}"]
    if c.get("anomalies"):
        parts.append(
            f"contamination {_fmt_pct(float(c['anomalies']['contamination']), 0)}"
        )
    return {
        "status": OPEN,
        "evidence": (
            f"Configured thresholds include {' and '.join(parts)}; "
            "no owner or review date is attached."
        ),
        "closes": "Assumptions ledger, decision log, pinned extract and a monitoring plan with named owners.",
    }


_GATE_DEFS: tuple[_GateDef, ...] = (
    _gate("00.1", 0, "Who will act on the prediction, and when?", "problem-framing", _r00_1),
    _gate("00.2", 0, "What does one row represent?", "unit-of-analysis", _r00_2),
    _gate("00.3", 0, "Which records were left out before loading?", "population-and-sampling-frame", _r00_3),
    _gate("00.4", 0, "What outcome should the model predict?", "target-definition", _r00_4),
    _gate("00.5", 0, "Where did each column come from?", "provenance-and-lineage", _r00_5),
    _gate("00.6", 0, "Which fields need special handling?", "sensitive-attributes", _r00_6),
    _gate("01.1", 1, "Do the loaded column types match their meaning?", "dtypes-and-storage", _r01_1),
    _gate("01.2", 1, "How will you handle blank values?", "missing-data", _r01_2),
    _gate("01.3", 1, "Why might some values be missing?", "missingness-mechanisms", _r01_3),
    _gate("01.4", 1, "Which repeated records are genuine copies?", "duplicate-records", _r01_4),
    _gate("01.5", 1, "Which inputs rarely change?", "constant-and-near-constant", _r01_5),
    _gate("01.6", 1, "How will the model handle many category names?", "high-cardinality", _r01_6),
    _gate("01.7", 1, "Are numeric values in the expected units and range?", "measurement-units-and-ranges", _r01_7),
    _gate("01.8", 1, "Do differently written labels mean the same thing?", "text-hygiene", _r01_8),
    _gate("01.9", 1, "Did joining tables add or lose records unexpectedly?", "join-integrity", _r01_9),
    _gate("01.10", 1, "Do related fields agree with each other?", "cross-field-consistency", _r01_10),
    _gate("01.11", 1, "Were dates read in the right order and time zone?", "datetime-parsing", _r01_11),
    _gate("01.12", 1, "How precise are the measurements?", "precision-and-heaping", _r01_12),
    _gate("02.1", 2, "What does each numeric distribution look like?", "univariate-distributions", _r02_1),
    _gate("02.2", 2, "Would a different scale help with uneven distributions?", "skew-and-transforms", _r02_2),
    _gate("02.3", 2, "Which fields might repeat the same information?", "derived-and-redundant-columns", _r02_3),
    _gate("02.4", 2, "Do related inputs make coefficients hard to read?", "variance-inflation", _r02_4),
    _gate("02.5", 2, "Could the relationship bend or change direction?", "non-linearity-and-binning", _r02_5),
    _gate("02.6", 2, "Does a relationship hold within important groups?", "confounding-and-subgroups", _r02_6),
    _gate("02.7", 2, "How many usable rows and model inputs will you have?", "sparsity-and-dimensionality", _r02_7),
    _gate("02.8", 2, "Does the model need its inputs on similar scales?", "feature-scaling", _r02_8),
    _gate("03.1", 3, "Does the split match the way future cases arrive?", "data-splitting", _r03_1),
    _gate("03.2", 3, "Are rare classes represented in the right partitions?", "stratification", _r03_2),
    _gate("03.3", 3, "Which rows did the preparation steps learn from?", "pipeline-order", _r03_3),
    _gate("03.4", 3, "Will every input be known when the prediction is made?", "leakage", _r03_4),
    _gate("03.5", 3, "Do time windows use information available then?", "temporal-structure", _r03_5),
    _gate("03.6", 3, "Are repeated observations kept together when needed?", "group-structure", _r03_6),
    _gate("03.7", 3, "Are model selection and final scoring separate?", "nested-validation", _r03_7),
    _gate("03.8", 3, "Can the data reveal a difference worth acting on?", "sample-size-and-power", _r03_8),
    _gate("03.9", 3, "Did you account for looking at many patterns?", "multiple-comparisons", _r03_9),
    _gate("03.10", 3, "Can someone repeat this check with the same inputs?", "reproducibility", _r03_10),
    _gate("03.11", 3, "What changed between training and test data?", "dataset-drift", _r03_11),
    _gate("03.12", 3, "What do the unusual records represent?", "outlier-screens", _r03_12),
    _gate("04.1", 4, "Which score fits the decisions this model will support?", "metric-selection", _r04_1),
    _gate("04.2", 4, "How well do a simple rule and the current process perform?", "baselines", _r04_2),
    _gate("04.3", 4, "Can the model find the less common classes?", "class-imbalance", _r04_3),
    _gate("04.4", 4, "How costly is a false alarm compared with a miss?", "thresholds-and-costs", _r04_4),
    _gate("04.5", 4, "How uncertain are the numbers people will act on?", "uncertainty-intervals", _r04_5),
    _gate("04.6", 4, "How does performance differ across relevant groups?", "slice-evaluation", _r04_6),
    _gate("04.7", 4, "Do the stated chances match what happens?", "calibration", _r04_7),
    _gate("05.1", 5, "Which inputs does the fitted model rely on?", "feature-importance-methods", _r05_1),
    _gate("05.2", 5, "Where is there enough data to read a model’s effect curve?", "effect-shapes", _r05_2),
    _gate("05.3", 5, "Would more data or a change in the model help?", "learning-curves-and-capacity", _r05_3),
    _gate("05.4", 5, "Does the evidence support a claim about cause?", "causal-caution", _r05_4),
    _gate("05.5", 5, "Who can run, check and maintain this work later?", "handoff-and-monitoring", _r05_5),
)
