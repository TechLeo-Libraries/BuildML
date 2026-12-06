"""Report-specific explanations for the analysis boards in both EDA apps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from buildml.dashboard.academy_curriculum.equations import LESSON_EQUATIONS
from buildml.dashboard.adapt import fmt_n, plural
from buildml.dashboard.serialize import flagged_column_names
from buildml.explain.concepts import CONCEPT_NOTES


def _count(count: int, noun: str, plural_noun: str | None = None) -> str:
    return f"{fmt_n(count)} {plural(count, noun, plural_noun)}"


def _share(rate: float) -> str:
    percent = rate * 100
    if 0 < percent < 0.1:
        return "less than 0.1%"
    if 99.9 < percent < 100:
        return "more than 99.9%"
    return f"{percent:.1f}".removesuffix(".0") + "%"


def _reading(found, next_check, method, notes, *, formula=None):
    return {
        "found": found,
        "next_check": next_check,
        "method": method,
        "concepts": [{"key": key, "title": CONCEPT_NOTES[key].title} for key in notes],
        "equations": LESSON_EQUATIONS.get(formula, ()),
    }


def _detail_scope(overview: Mapping[str, Any]) -> str:
    total_rows, total_columns = overview.get("n_rows"), overview.get("n_columns")
    rows = overview.get("analysis_rows", total_rows)
    columns = overview.get("analysis_column_count", total_columns)
    if any(value is None for value in (rows, total_rows, columns, total_columns)):
        return ""
    if rows == total_rows and columns == total_columns:
        return f"The detailed analysis used all {_count(rows, 'row')} and {_count(columns, 'column')} in the report."
    return (
        f"The detailed analysis used {fmt_n(rows)} of {_count(total_rows, 'row')} "
        f"and {fmt_n(columns)} of {_count(total_columns, 'column')}."
    )


def _quality(report: Mapping[str, Any]) -> dict[str, Any]:
    quality = report.get("quality") or {}
    rows = (report.get("overview") or {}).get("n_rows")
    missing = quality.get("missing_cell_count")
    duplicates = quality.get("duplicate_row_count")
    duplicate_state = quality.get("duplicate_status")
    rates = quality.get("missing_rate_by_column") or {}
    ranked = [(column, rate) for column, rate in rates.items() if rate is not None and rate > 0]
    found = []
    if missing is None:
        found.append("This report has no missing-value count.")
    elif missing == 0:
        found.append("The quality check found no missing values.")
    else:
        found.append(f"The quality check found {_count(missing, 'missing cell')}.")
    if ranked:
        column, rate = max(ranked, key=lambda entry: entry[1])
        found.append(f"“{column}” had the highest missing rate at {_share(rate)}.")
    if missing is not None and rows is not None:
        found.append(f"Missing-value counts include all {_count(rows, 'row')} in this report.")
    if duplicates == 0:
        found.append("No exact duplicate rows were found.")
    elif duplicates is not None:
        found.append(f"The check found {_count(duplicates, 'exact repeat')} beyond the first copy of each row.")
    elif duplicate_state == "deferred":
        found.append("The exact duplicate check was deferred for this report.")
    elif duplicate_state == "memory_limit":
        found.append("The exact duplicate check reached the data engine's memory limit.")
    else:
        found.append("This report has no exact duplicate count.")
    return _reading(
        found,
        "Start with the column that has the most missing values by proportion. Check the source records before choosing how to fill or exclude values."
        if missing else "Check whether repeated rows represent distinct events, and whether constant or identifier-like fields should be inputs.",
        "A column's missing rate divides its missing count by all rows in the quality check. The exact duplicate check compares whole rows. Key uniqueness needs its own check.",
        ("missing-data", "column-roles"),
        formula="missing-data",
    )


def _features(report: Mapping[str, Any]) -> dict[str, Any]:
    univariate = report.get("univariate") or {}
    columns = univariate.get("per_column") or {}
    numeric = sum(stats.get("kind") == "numeric" for stats in columns.values())
    categorical = len(columns) - numeric
    found = []
    if columns:
        found.append(f"The detailed profiles include {_count(numeric, 'numeric column')} and {_count(categorical, 'other column')}.")
    else:
        found.append("This report has no detailed column profiles.")
    full = univariate.get("full_numeric_summary") or {}
    if full.get("columns"):
        found.append("A separate numeric summary uses all report rows for the columns listed in that summary.")
    return _reading(
        found,
        "Check the units, ranges and common values in the columns you plan to use. If a value looks unusual, compare it with the original records.",
        "The median is the middle of the recorded numeric values. The 25th and 75th percentiles mark the middle half. Counts of distinct and common values describe what was observed in each other column.",
        ("feature-scaling", "normality-screens"),
        formula="outlier-screens",
    )


def _relationships(report: Mapping[str, Any]) -> dict[str, Any]:
    data = report.get("bivariate") or {}
    pairs = [pair for pair in data.get("top_abs_pearson_pairs") or [] if pair.get("corr") is not None]
    scores = data.get("mutual_information_vs_target") or {}
    values = [(name, score) for name, score in scores.items() if score is not None] if isinstance(scores, dict) else []
    found = []
    if pairs:
        pair = max(pairs, key=lambda row: abs(row["corr"]))
        found.append(
            f"In the detailed analysis, the strongest linear association was between “{pair['a']}” "
            f"and “{pair['b']}”. Its Pearson correlation was {pair['corr']:.3g}."
        )
    else:
        found.append("The detailed analysis has no measured Pearson pairs.")
    if values:
        name, score = max(values, key=lambda entry: entry[1])
        found.append(f"“{name}” had the highest reported mutual information with the target at {score:.3g} nats.")
    else:
        found.append("The report has no mutual information scores for a target.")
    return _reading(
        found,
        "Plot a pair that interests you. Check whether both features were available before prediction and whether the association holds in relevant groups.",
        "Pearson measures linear association. It uses rows with a finite number in both columns. Spearman uses the ranks of those values. Cramér’s V compares observed category combinations with the counts expected if the columns were independent. Mutual information estimates how much knowing a feature reduces uncertainty about the target.",
        ("mutual-information", "feature-importance"),
        formula="correlation",
    )


def _multivariate(report: Mapping[str, Any]) -> dict[str, Any]:
    data = report.get("multivariate") or {}
    vif = data.get("vif") or []
    complete_rows = data.get("complete_case_rows")
    numeric_inputs = data.get("numeric_column_count")
    pca = (data.get("pca") or {}).get("explained_variance_ratio") or []
    found = []
    if complete_rows is not None:
        found.append(f"{_count(complete_rows, 'row')} had values for every eligible numeric input checked here.")
    if vif:
        found.append(f"The report has variance inflation scores for {_count(len(vif), 'feature')}.")
    elif numeric_inputs is not None and numeric_inputs < 2:
        found.append("Variance inflation needs at least two numeric inputs to measure overlap.")
    elif numeric_inputs is not None and complete_rows is not None and complete_rows < min(numeric_inputs, 20) + 5:
        found.append("There were too few complete rows for the variance inflation check.")
    else:
        found.append("This report has no variance inflation scores.")
    if pca and pca[0] is not None:
        found.append(f"The first principal component captured {_share(pca[0])} of the variation in the inputs used for PCA.")
    elif numeric_inputs is not None and complete_rows is not None and (numeric_inputs < 3 or complete_rows < 15):
        found.append("This report fell short of the PCA screen's minimum of three numeric inputs and 15 complete rows.")
    else:
        found.append("This report has no principal component summary.")
    return _reading(
        found,
        "Check which features move together before interpreting a linear coefficient. If you use components to predict, fit them on training data and validate their value.",
        "Variance inflation uses a linear model to predict each feature from the others. For principal component analysis (PCA), BuildML scales the numeric inputs and calculates the share of their total variation captured by each component.",
        ("variance-inflation", "principal-components"),
        formula="variance-inflation",
    )


def _target(report: Mapping[str, Any]) -> dict[str, Any]:
    target = report.get("target") or {}
    drift = report.get("drift") or {}
    declared = target.get("column") or next(
        (name for name, role in ((report.get("overview") or {}).get("roles") or {}).items() if role == "target"),
        None,
    )
    observed = target.get("non_missing_target_rows")
    summary = target.get("summary") or {}
    counts = summary.get("class_counts") or {}
    if not declared:
        found = ["This report has no prediction target."]
        next_check = "If the task is to predict an outcome, identify the column that records it and check when its values become available."
    elif observed == 0:
        found = [f"“{declared}” is the target. No usable outcomes were found in the rows measured for it."]
        next_check = "Check how the outcome is recorded and obtain usable labels before choosing a score or comparing models."
    elif counts:
        label, count = min(counts.items(), key=lambda item: item[1])
        labelled = sum(counts.values())
        found = [
            f"“{declared}” has {_count(len(counts), 'observed class', 'observed classes')} "
            f"across {_count(labelled, 'labelled row')}."
        ]
        if len(counts) > 1 and labelled:
            found.append(f"The least frequent class, “{label}”, accounts for {fmt_n(count)} of those rows ({_share(count / labelled)}).")
        if len(counts) == 1:
            next_check = "Check whether the source or the split left an outcome class out of this report."
        elif drift.get("reason") == "No split defined":
            next_check = "Choose a split with usable labels in both partitions. Then choose scores that reflect how costly it is to miss each outcome."
        else:
            next_check = "Check that the split keeps usable examples of each class. Choose scores that show how well the model finds the outcomes you care about."
    else:
        found = [f"“{declared}” is the target."]
        if observed is not None:
            found.append(f"The target summary includes {_count(observed, 'usable outcome')}.")
        next_check = "Check how the outcome is measured and choose an error measure in units that mean something to the people using the prediction."
    if drift.get("available") is True:
        flagged = drift.get("flagged_count", len(flagged_column_names(drift.get("flagged_columns"))))
        found.append(f"The training and test comparison flagged {_count(flagged, 'column')} at its review thresholds.")
        if drift.get("skipped_columns"):
            found.append(f"The comparison skipped {_count(len(drift['skipped_columns']), 'column')}. The table below gives the reasons.")
    elif drift.get("reason") == "No split defined":
        found.append("There is no training and test comparison because this report has no split.")
    else:
        found.append("This report has no measured training and test comparison.")
    return _reading(
        found, next_check,
        "Class shares use rows with observed labels as their denominator. The training and test comparison measures changes in input distributions. To measure whether prediction quality changed, evaluate on labelled outcomes.",
        ("class-imbalance", "dataset-drift"),
        formula="class-imbalance" if counts else None,
    )


def _outliers(report: Mapping[str, Any]) -> dict[str, Any]:
    outliers = report.get("outliers") or {}
    per_column = outliers.get("per_column") or {}
    columns = [(name, stats["iqr_outlier_count"]) for name, stats in per_column.items() if stats.get("iqr_outlier_count") is not None]
    flagged = sorted(((name, n) for name, n in columns if n > 0), key=lambda item: item[1], reverse=True)
    if flagged:
        name, count = flagged[0]
        found = [f"At least one value fell outside the quartile-based boundaries in {_count(len(flagged), 'column')}. “{name}” had {fmt_n(count)} flagged values."]
    elif columns:
        found = [f"The quartile-based check flagged no values in the {_count(len(columns), 'column')} it measured."]
    else:
        found = ["This report has no quartile-based outlier results."]
    multi = outliers.get("multivariate") or {}
    count = multi.get("n_rows_scored", multi.get("n_scored"))
    anomalies = multi.get("anomaly_count", multi.get("flagged_count"))
    if count is not None and anomalies is not None:
        found.append(f"The check for unusual combinations flagged {fmt_n(anomalies)} of the {_count(count, 'row')} it scored.")
    else:
        found.append("This report has no results for unusual combinations across columns.")
    return _reading(
        found,
        "Compare a flagged record with the original measurement and with typical records from the same group. Keep valid rare cases that matter to the task.",
        "Quartile boundaries use the spread of the middle half of observed values. The second numeric screen measures each value's distance from the mean in standard deviations. The row-level screen looks for unusual combinations and uses at least two numeric inputs and 30 complete rows.",
        ("outlier-handling", "diagnostic-uncertainty"),
        formula="outlier-screens",
    )


def _visuals(report: Mapping[str, Any]) -> dict[str, Any]:
    return _reading(
        ["The charts below show the measurements available for this report."],
        "Open a chart to inspect the labels and units. Compare surprising patterns with the value counts or tables on the related board.",
        "Missing-value charts use the quality check's population. Charts of distributions, relationships and outliers use their own measured scope. The caption and chart notes explain which values each chart uses.",
        ("diagnostic-uncertainty", "reproducibility"),
    )


def build_board_readings(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Explain the results on each EDA analysis board.

    Read the measurements and their scope from a finished report. The Live App
    and exported HTML both use these explanations alongside the original tables.

    Parameters
    ----------
    report : Mapping[str, Any]
        Serialized EDA report. Missing sections produce an unavailable result.

    Returns
    -------
    dict[str, dict[str, Any]]
        Findings, scope, next checks and teaching references keyed by board.
    """
    readers = {
        "quality": _quality, "features": _features, "relationships": _relationships,
        "multivariate": _multivariate, "target": _target, "outliers": _outliers, "visuals": _visuals,
    }
    readings = {key: reader(report) for key, reader in readers.items()}
    overview = report.get("overview") or {}
    scope = _detail_scope(overview)
    groups = overview.get("detail_stratification") or {}
    if groups.get("sampled_groups") is not None and groups.get("groups") is not None:
        scope += (
            f" The sample includes {fmt_n(groups['sampled_groups'])} of "
            f"{_count(groups['groups'], 'group')} from “{groups.get('column', '')}”. "
            "Small groups can make up a larger share of the sample than of the full report."
        )
    for key in ("features", "relationships", "multivariate", "outliers", "visuals"):
        readings[key]["scope"] = scope
    if (report.get("target") or {}).get("column") and scope:
        readings["target"]["scope"] = scope
    return readings
