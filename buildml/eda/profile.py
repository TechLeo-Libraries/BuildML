"""Run every analyzer in the right order and assemble one report.

The conductor. Samples if the frame is large, bounds the columns if it is wide,
works out which columns are eligible as features, runs the analyzers, builds
findings and recommendations, plans the plots, and optionally renders and
exports.

Two budgets exist because unbounded EDA does not finish. Rows are capped at
100,000 for the expensive sections to bound computational cost; sampling can
miss rare patterns and reduces precision. Drift uses the full split partitions.
Columns are capped at 100,
since pairwise analysis is quadratic and a thousand columns is half a million
pairs. Both caps are recorded in the report's warnings, so a reader always knows
what was and was not examined.

Ordering matters in one place: bivariate runs before multivariate, which reuses
its correlation pairs for clustering rather than recomputing them.

See Also
--------
buildml.eda.report.EDAReport : What comes back.
buildml.eda.findings : The interpretation layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from buildml.core.errors import MissingExtraError
from buildml.core.types import ColumnRole
from buildml.core.validation import validate_unique_column_names
from buildml.data.dataset import Dataset
from buildml.data.splits import SplitPlan, frame_for_partition
from buildml.eda.adaptive import build_adaptive_plan
from buildml.eda.analyzers.bivariate import analyze_bivariate
from buildml.eda.analyzers.drift import analyze_drift
from buildml.eda.analyzers.multivariate import analyze_multivariate
from buildml.eda.analyzers.outliers import analyze_outliers
from buildml.eda.analyzers.quality import analyze_quality
from buildml.eda.analyzers.target import analyze_target
from buildml.eda.analyzers.univariate import analyze_univariate
from buildml.eda.findings import (
    build_findings,
    build_recommendations,
    narrative_view,
    recommendation_view,
)
from buildml.eda.html_report import export_eda_html
from buildml.eda.native import duckdb_detail_frame, duckdb_pearson_pairs, profile_duckdb
from buildml.eda.report import EDAReport

DEFAULT_ANALYSIS_CAP = 100_000
DEFAULT_COLUMN_CAP = 100
HtmlFormat = Literal["studio", "research"]


def explore_dataset(
    dataset: Dataset,
    *,
    split_plan: SplitPlan | None = None,
    partition: Literal["all", "train", "validation", "test"] = "all",
    sample_rows: int | None = None,
    max_columns: int = DEFAULT_COLUMN_CAP,
    pearson_pairs: Sequence[tuple[str, str]] | None = None,
    sample_by: str | None = None,
    check_duplicates: bool | None = None,
    max_plots: int = 36,
    include_plots: bool = False,
    show: bool = False,
    random_state: int = 42,
    export_html: str | Path | None = None,
    export_figures: str | Path | None = None,
    html_format: HtmlFormat = "studio",
) -> EDAReport:
    """Explore a dataset end to end and return everything that was found.

    One call covering data quality, per-column distributions, pairwise
    associations, collinearity and PCA, target-aware tests, outlier screens,
    train/test drift when a split exists, a plot plan, and the findings and
    recommendations derived from all of it.

    Feature eligibility is computed once and threaded through every analyzer, so
    the target does not appear as its own best predictor, identifiers do not top
    the association rankings, and constants do not get histograms. The
    exclusions and the reason for each are recorded in the overview: including
    which were excluded by an explicit role and which by a heuristic, since the
    second kind is the one you might want to overrule.

    Parameters
    ----------
    dataset:
        The data. Roles matter a great deal: without a target, the target
        analysis is skipped, and without identifier roles the heuristics have to
        guess.
    split_plan:
        Partition membership. Supplying it enables the drift analysis, which is
        worth having before you trust any evaluation score.
    partition:
        Rows to profile. ``'all'`` preserves the dataset-wide default; use
        ``'train'`` after splitting for model-development exploration. Drift
        remains a separate aggregate comparison of train and test.
    sample_rows:
        Row cap for each detailed frame. The lazy DuckDB path chooses the
        default from the selected column types and the number of pairs.
        The pandas path defaults to 100,000 rows.
    max_columns:
        Column cap for the detailed analyzers. Columns beyond it are still
        covered by the dataset-wide quality checks.
    pearson_pairs:
        Numeric column pairs to check across all selected rows. Each result
        reports the number of rows with two finite values.
    sample_by:
        Column to use for a group-aware detail sample. Give each group a
        chance to appear before allocating remaining rows by group size.
    check_duplicates:
        Request or skip exact duplicate counting. By default the pandas
        path counts duplicates, and DuckDB may defer a large scan.
    max_plots:
        Ceiling on planned charts.
    include_plots:
        Render the plan into figures. Requires Matplotlib and takes real time;
        off by default so the numeric pass stays fast.
    show:
        Print the report after building it.
    random_state:
        Seed for the row sample, so a report is reproducible.
    export_html:
        Write an HTML report here.
    export_figures:
        Write the rendered figures to this directory. Needs ``include_plots``.
    html_format:
        ``'studio'`` for the offline Industry App snapshot (same surface as
        ``session.eda_app()``), or ``'research'`` for the BUILDML STATIC EDA
        HTML shell with embedded Matplotlib figures.

    Returns
    -------
    EDAReport
        Every section, plus the findings, recommendations, narrative, plot plan,
        and any figures.

    Raises
    ------
    ValueError
        If ``sample_rows`` is not positive, ``max_columns`` is below 1, or
        ``max_plots`` is negative. The selected data must have rows and unique
        column names.
    MissingExtraError
        If plotting or HTML export was requested without the required extra
        installed.

    Notes
    -----
    **Check ``report.warnings`` first.** They say whether the rows were sampled
    and whether columns were dropped from the detailed pass, which changes how
    much weight the rest deserves.

    **Quality runs on everything; the rest may run on a sample.** So a missing
    value count is exact while a correlation is an estimate.

    **This can be slow on wide frames.** The pairwise sections are quadratic in
    columns; lower ``max_columns`` if it drags.

    Examples
    --------
    .. code-block:: python

        import pandas as pd
        from sklearn.datasets import make_classification
        from sklearn.tree import DecisionTreeClassifier
        from buildml import Session
        X, y = make_classification(n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=42)
        frame = pd.DataFrame(X, columns=["age", "income", "spend", "visits"])
        frame["target"] = y
        session = Session.ingest(frame).set_roles({"target": "target"})
        session.split(test_size=0.2, validation_size=0.2, stratify=True, random_state=42)
        dataset, split_plan = session.dataset, session.split_plan
        estimator = DecisionTreeClassifier(max_depth=3, random_state=42)
        from buildml.eda.profile import explore_dataset
        report = explore_dataset(dataset, split_plan=split_plan)
        for finding in report.findings:
            print(finding.severity, finding.title)

    See Also
    --------
    summarize_dataset : A much smaller subset of this.
    """
    if partition not in {"all", "train", "validation", "test"}:
        raise ValueError("partition must be all, train, validation, or test")
    if partition != "all" and split_plan is None:
        raise ValueError("A split is required to explore a named partition")
    analysis_cap = DEFAULT_ANALYSIS_CAP if sample_rows is None else sample_rows
    if not pd.api.types.is_integer(analysis_cap) or analysis_cap < 1:
        raise ValueError("sample_rows must be positive or None")
    if max_columns < 1:
        raise ValueError("max_columns must be positive")
    if max_plots < 0:
        raise ValueError("max_plots must be non-negative")

    native = (
        profile_duckdb(dataset, sample_by=sample_by, check_duplicates=check_duplicates)
        if split_plan is None and partition == "all"
        else None
    )
    stratification = None
    if native is not None:
        n_rows = native.overview["n_rows"]
        columns = native.overview["columns"]
        analysis_columns = _bounded_analysis_columns(dataset, columns, max_columns=max_columns)
        frame, sampled_groups = duckdb_detail_frame(
            dataset, analysis_columns, rows=n_rows, take=native.detail_rows(analysis_columns, sample_rows),
            seed=random_state, sample_by=sample_by,
        )
        if sample_by is not None and sampled_groups is not None:
            has_missing = native.quality["missing_by_column"][sample_by] > 0
            stratification = {
                "column": sample_by,
                "groups": native.distinct_counts[sample_by] + int(has_missing),
                "sampled_groups": sampled_groups,
            }
        quality = native.quality
        quality["sample_used_for_associations"] = len(frame)
        overview = {
            **_runtime_overview(dataset),
            **native.overview,
            "analysis_rows": len(frame),
            "engine_disclosures": [
                "DuckDB computed the full-data profile. Pandas received the detail frame and bounded text samples."
            ],
        }
    else:
        if partition == "all":
            full = dataset._ensure_pandas()
        else:
            assert split_plan is not None
            full = frame_for_partition(dataset, split_plan, partition)
        if full.empty:
            raise ValueError("EDA requires at least one row in the selected scope")
        validate_unique_column_names(full.columns)
        n_rows = len(full)
        columns = list(map(str, full.columns))
        _validate_sample_by(sample_by, columns)
        analysis_columns = _bounded_analysis_columns(dataset, columns, max_columns=max_columns)
        if sample_by is not None and n_rows > analysis_cap:
            frame = _group_sample(full, sample_by, analysis_cap, random_state)
            stratification = {
                "column": sample_by,
                "groups": int(full[sample_by].nunique(dropna=False)),
                "sampled_groups": int(frame[sample_by].nunique(dropna=False)),
            }
        else:
            frame = full.sample(n=analysis_cap, random_state=random_state) if n_rows > analysis_cap else full
        quality = analyze_quality(full, frame, check_duplicates=check_duplicates is not False)
        overview = _overview(dataset, full, frame)

    warnings: list[str] = []
    scope_label = "full dataset" if partition == "all" else f"{partition} partition"
    duplicate_available = quality["duplicate_row_count"] is not None
    quality_scope = (
        "Missingness and duplicate counts" if duplicate_available else "Missingness counts"
    )
    scope_disclosure = (
        f"{quality_scope} cover the {scope_label}. "
        + ("Drift scope: full train versus test partitions (including held-out rows)."
           if split_plan is not None else "Drift unavailable: no split is defined.")
    )
    warnings.append(scope_disclosure)
    if split_plan is not None and partition != "train":
        warnings.append(
            f"EDA scope is '{partition}' and includes held-out rows. "
            "Use partition='train' for model-development exploration; "
            "drift separately compares aggregate train/test distributions."
        )
    if len(frame) < n_rows:
        detail_label = "Detailed analyses" if native is not None else "Heavy EDA sections"
        warnings.append(
            f"{detail_label} used a sample of {len(frame):,} rows from {n_rows:,}."
        )
    if stratification is not None:
        overview["detail_stratification"] = stratification
        warnings.append(
            f"The detail sample used {stratification['sampled_groups']:,} of "
            f"{stratification['groups']:,} groups in {stratification['column']!r}. "
            "Sampling favours coverage of small groups and can change their proportions."
        )
    if native is not None:
        warnings.append(
            "DuckDB checked missingness, constant columns and numeric summaries across the full dataset. "
            "Numeric percentiles are estimates from the full dataset."
        )
        if quality["text_screen_scope"]["columns"]:
            warnings.append(
                "Mixed-type checks use up to the first 500 observed values per text column. "
                "String pattern checks use up to 5,000 observed values from each of the first 40 text columns."
            )
        if quality["duplicate_status"] == "memory_limit":
            warnings.append("Duplicate counting reached DuckDB's memory limit.")
        elif quality["duplicate_status"] == "deferred":
            warnings.append("The duplicate check was deferred. Request exact counts with check_duplicates=True.")
        elif quality["duplicate_status"] == "skipped":
            warnings.append("The duplicate check was skipped.")
    elif not duplicate_available:
        warnings.append("The duplicate check was skipped.")

    target_cols = dataset.role_columns(ColumnRole.TARGET)
    target = target_cols[0] if target_cols else None
    full_classes = native.class_counts if native is not None else None
    native_target_task = (
        full_classes is None if native is not None and target in native.numeric_summary else None
    )

    overview["analysis_partition"] = partition
    overview["drift_scope"] = "train_vs_test" if split_plan is not None else None
    overview["scope_disclosure"] = scope_disclosure
    if quality["nonfinite_cell_count"]:
        warnings.append(
            f"Found {quality['nonfinite_cell_count']} infinite numeric values in the "
            "analysis scope. Numeric statistics and plots exclude these values; "
            "original missingness counts remain separate. The Session data is unchanged."
        )
    if len(analysis_columns) < len(columns):
        omitted = len(columns) - len(analysis_columns)
        warnings.append(
            f"Column budget limited detailed analyzers to {len(analysis_columns):,} of "
            f"{len(columns):,} columns; {omitted:,} columns remain covered by "
            "dataset-wide quality checks."
        )
    analysis_frame = cast(pd.DataFrame, frame.loc[:, analysis_columns]).copy()
    numeric_columns = analysis_frame.select_dtypes(include="number").columns
    for column in numeric_columns:
        analysis_frame[column] = analysis_frame[column].replace([float("inf"), float("-inf")], float("nan"))
    overview["analysis_columns"] = analysis_columns
    overview["analysis_column_count"] = len(analysis_columns)
    overview["analysis_column_budget"] = max_columns
    feature_columns = _eligible_feature_columns(dataset, analysis_frame, quality)
    overview["eligible_feature_columns"] = feature_columns
    exclusion_reasons = _feature_exclusion_reasons(dataset, analysis_frame, quality)
    overview["feature_exclusion_reasons"] = exclusion_reasons
    overview["heuristic_id_exclusions"] = sorted(
        column
        for column, reasons in exclusion_reasons.items()
        if "heuristic identifier-like detection" in reasons
    )
    overview["explicit_role_exclusions"] = sorted(
        column
        for column, reasons in exclusion_reasons.items()
        if any(reason.startswith("explicit role:") for reason in reasons)
    )
    overview["excluded_from_feature_analysis"] = sorted(exclusion_reasons)
    univariate = analyze_univariate(analysis_frame)
    if native is not None:
        overview["analysis_coverage"] = {
            "profile": {"rows": n_rows, "columns": len(columns), "engine": "duckdb"},
            "duplicates": {
                "rows": n_rows if duplicate_available else None,
                "status": quality["duplicate_status"],
            },
            "detail": {
                "rows": len(frame),
                "columns": len(analysis_columns),
                "sample": "stratified" if stratification else ("reservoir" if len(frame) < n_rows else None),
                "seed": random_state if len(frame) < n_rows else None,
            },
        }
        univariate["full_numeric_summary"] = {
            "rows": n_rows,
            "columns": native.numeric_summary,
            "percentiles": "estimated",
        }
    bivariate = analyze_bivariate(
        analysis_frame, target=target, feature_columns=feature_columns,
        target_is_regression=native_target_task,
    )
    if pearson_pairs:
        pairs = _validate_pearson_pairs(pearson_pairs, overview["numeric_columns"])
        if native is not None:
            full_pairs = duckdb_pearson_pairs(dataset, pairs, n_rows)
        else:
            full_pairs = _pandas_pearson_pairs(full, pairs)
        bivariate["full_pearson_pairs"] = full_pairs
    multivariate = analyze_multivariate(analysis_frame, bivariate, feature_columns=feature_columns)
    target_info = analyze_target(
        dataset, analysis_frame, feature_columns=feature_columns, target_is_regression=native_target_task,
    )
    if full_classes is not None and target_info and target is not None:
        labeled_rows = sum(full_classes.values())
        target_info["association_rows"] = len(frame)
        target_info["n_rows"] = n_rows
        target_info["non_missing_target_rows"] = labeled_rows
        target_info["class_scope_rows"] = n_rows
        target_info["missing_target_rows"] = quality["missing_by_column"][target]
        target_info["nonfinite_target_rows"] = quality["nonfinite_by_column"].get(target, 0)
        target_info["summary"].update({
            "class_counts": full_classes,
            "class_rates": {label: count / labeled_rows for label, count in full_classes.items()},
            "n_classes": len(full_classes),
            "imbalance_ratio": max(full_classes.values()) / min(full_classes.values()) if len(full_classes) >= 2 else None,
            "class_rate_denominator": labeled_rows,
            "missing_target_rows": target_info["missing_target_rows"],
            "nonfinite_target_rows": target_info["nonfinite_target_rows"],
        })
    overview["interpretation"] = {
        "purpose": "exploratory",
        "target_type": "heuristic; confirm against the modelling objective",
        "mutual_information": "categorical/boolean features use a discrete-feature mask",
        "drift": "univariate aggregate screen; absence of flags is not population equivalence",
        "associations": "raw p-values and BH-adjusted q-values within each tested family",
    }
    warnings.append(
        "EDA is exploratory. Verify inferred target type; use BH-adjusted q-values "
        "alongside effect sizes and sampling assumptions. Associations are not "
        "causal evidence, and univariate drift cannot exclude multivariate shift."
    )
    if full_classes is None and target is not None and target_info and target in numeric_columns:
        invalid_target_rows = int(frame[target].isin([float("inf"), float("-inf")]).sum())
        target_info["nonfinite_target_rows"] = invalid_target_rows
        target_info["missing_target_rows"] = int(frame[target].isna().sum())
        if "missing_target_rows" in target_info.get("summary", {}):
            target_info["summary"]["missing_target_rows"] = int(frame[target].isna().sum())
            target_info["summary"]["nonfinite_target_rows"] = invalid_target_rows
    outliers = analyze_outliers(analysis_frame, feature_columns=feature_columns)
    drift = analyze_drift(dataset, split_plan, feature_columns=feature_columns)
    adaptive_plan = build_adaptive_plan(
        dataset,
        analysis_frame,
        feature_columns=feature_columns,
        max_plots=max_plots,
        target_is_regression=native_target_task,
    )
    sections = {
        "overview": overview,
        "quality": quality,
        "target": target_info,
        "bivariate": bivariate,
        "multivariate": multivariate,
        "outliers": outliers,
        "drift": drift,
    }
    findings = build_findings(sections)
    recommendation_details = build_recommendations(findings)
    narrative = narrative_view(findings)
    recommendations = recommendation_view(recommendation_details)

    figures: dict[str, Any] = {}
    figure_dir = None
    figure_paths: dict[str, str] = {}
    needs_matplotlib = (
        include_plots
        or export_figures is not None
        or (export_html is not None and html_format == "research")
    )
    if needs_matplotlib:
        from buildml.eda.visualize import (
            _save_figures,
            render_adaptive_plots,
            render_analysis_plots,
        )

        try:
            figures = render_adaptive_plots(analysis_frame, adaptive_plan, dataset=dataset)
            figures.update(render_analysis_plots(sections))
        except MissingExtraError as exc:
            figures = {"visualization_unavailable": {"error": str(exc)}}
        plot_errors = [
            f"Plot '{key}' skipped: {value.get('error', 'unknown error')}"
            for key, value in figures.items()
            if isinstance(value, dict) and value.get("error")
        ]
        warnings.extend(plot_errors)
        if export_figures is not None:
            root, figure_paths = _save_figures(figures, export_figures)
            figure_dir = str(root)

    report = EDAReport(
        overview=overview,
        quality=quality,
        univariate=univariate,
        bivariate=bivariate,
        multivariate=multivariate,
        target=target_info,
        outliers=outliers,
        drift=drift,
        findings=findings,
        recommendation_details=recommendation_details,
        narrative=narrative,
        adaptive_plan=adaptive_plan,
        recommendations=recommendations,
        figures=figures,
        warnings=warnings,
        figure_dir=figure_dir,
        figure_paths=figure_paths,
    )

    if export_html is not None:
        report.html_path = str(
            _export_eda_html_path(
                report,
                export_html,
                html_format=html_format,
                max_plots=max_plots,
                warnings=warnings,
            )
        )
        _close_exported_figures(report.figures)

    if show:
        report.show()
    return report


def _export_eda_html_path(
    report: EDAReport,
    path: str | Path,
    *,
    html_format: HtmlFormat,
    max_plots: int,
    warnings: list[str],
) -> Path:
    """Route HTML export to Industry App offline snapshot or Static research sheet."""
    if html_format == "studio":
        try:
            from buildml.dashboard.offline import export_studio_html

            return export_studio_html(report.to_dict(), path, title="BuildML EDA Studio")
        except MissingExtraError as exc:
            warnings.append(
                f"Industry App offline export unavailable ({exc}); "
                "falling back to research HTML. Install buildml[dashboard]."
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            warnings.append(
                f"Industry App offline export failed ({exc}); falling back to research HTML."
            )
    return export_eda_html(
        report.to_dict(),
        path,
        figures=report.figures,
        max_figures=max_plots,
    )


def summarize_dataset(dataset: Dataset) -> dict[str, Any]:
    """Return the handful of facts you would want at a glance.

    Shape, dtypes, missingness, roles, numeric summary, category counts, plus
    the narrative and recommendations. Suitable for logging, or for the top of
    a notebook where a full report would be too much.

    Note that it is a smaller *output*, not a cheaper *computation*: the whole
    pass runs underneath, with plots off. Call :func:`explore_dataset` directly
    if you also want anything else from it, rather than running both.

    Parameters
    ----------
    dataset:
        The data. Defaults apply throughout: no split, so no drift analysis.

    Returns
    -------
    dict
        ``n_rows``, ``n_columns``, ``columns``, ``dtypes``, ``roles``,
        ``missing_counts`` and ``missing_rates`` (with ``missing`` as a
        compatibility alias for the counts), ``numeric_describe``,
        ``categorical_uniques``, ``recommendations``, ``narrative``,
        ``adaptive_plan_count``, and ``completeness_score``.

    Raises
    ------
    ValueError
        Propagated from :func:`explore_dataset`.

    Notes
    -----
    **The warnings are dropped.** If the underlying pass sampled rows or capped
    columns, this summary does not say so. Use ``explore_dataset`` when that
    matters.

    **``missing`` is a legacy alias for ``missing_counts``.** New code should
    read ``missing_counts`` and ``missing_rates`` by name.

    See Also
    --------
    explore_dataset : The full report.
    """
    report = explore_dataset(dataset, include_plots=False, show=False)
    return {
        "n_rows": report.overview["n_rows"],
        "n_columns": report.overview["n_columns"],
        "columns": report.overview["columns"],
        "dtypes": report.overview["dtypes"],
        # ``missing`` remains a compatibility alias for counts.
        "missing": report.quality["missing_by_column"],
        "missing_counts": report.quality["missing_by_column"],
        "missing_rates": report.quality["missing_rate_by_column"],
        "roles": report.overview["roles"],
        "numeric_describe": report.univariate.get("numeric_describe", {}),
        "categorical_uniques": report.univariate.get("categorical_uniques", {}),
        "recommendations": report.recommendations,
        "narrative": report.narrative,
        "adaptive_plan_count": len(report.adaptive_plan),
        "completeness_score": report.quality.get("completeness_score"),
    }


def _runtime_overview(dataset: Dataset) -> dict[str, Any]:
    return {
        "roles": {k: v.value for k, v in dataset.roles.items()},
        "mode": dataset.mode.value,
        "engine": dataset.engine.value,
        "has_native": bool(dataset.has_native),
        "has_lazy_native": bool(dataset.has_lazy_native),
        "pandas_stale": bool(dataset.pandas_stale),
    }


def _overview(dataset: Dataset, full: pd.DataFrame, sample: pd.DataFrame) -> dict[str, Any]:
    has_lazy = bool(dataset.has_lazy_native)
    has_native = bool(dataset.has_native)
    disclosures: list[str] = []
    if has_lazy:
        disclosures.append(
            "EDA loads the selected data into pandas. Detailed analyses may use a sample. "
            "Missingness and duplicate counts use every row in the selected scope."
        )
    elif has_native:
        disclosures.append(
            "has_native=True: a Polars/DuckDB handle is attached for project/filter/"
            "sample before materialization. Sklearn still needs an in-memory design matrix."
        )
    group_names = dataset.role_columns(ColumnRole.GROUP)
    group_summary = None
    if len(group_names) == 1 and group_names[0] in full:
        group_name = group_names[0]
        labels = full[group_name]
        group_summary = {
            "name": group_name,
            "groups": int(labels.nunique()),
            "observedRows": int(labels.notna().sum()),
        }

    datetime_ranges = {}
    for name in full.select_dtypes(include=["datetime", "datetimetz"]).columns.astype(str):
        earliest, latest = full[name].min(), full[name].max()
        datetime_ranges[name] = {
            "min": earliest.isoformat() if pd.notna(earliest) else None,
            "max": latest.isoformat() if pd.notna(latest) else None,
        }
    return {
        **_runtime_overview(dataset),
        "n_rows": int(len(full)),
        "n_columns": int(full.shape[1]),
        "analysis_rows": int(len(sample)),
        "columns": list(full.columns.astype(str)),
        "dtypes": {str(k): str(v) for k, v in full.dtypes.items()},
        "engine_disclosures": disclosures,
        "memory_bytes_approx": int(full.memory_usage(deep=True).sum()),
        "numeric_columns": list(full.select_dtypes(include="number").columns.astype(str)),
        "categorical_columns": [
            str(c)
            for c in full.columns
            if not pd.api.types.is_numeric_dtype(full[c])
            and not pd.api.types.is_datetime64_any_dtype(full[c])
        ],
        "datetime_columns": list(datetime_ranges),
        "datetime_ranges": datetime_ranges,
        "group_summary": group_summary,
    }


def _eligible_feature_columns(
    dataset: Dataset,
    frame: pd.DataFrame,
    quality: dict[str, Any],
) -> list[str]:
    """Return columns valid for default feature-only rankings."""
    excluded = set(_feature_exclusion_reasons(dataset, frame, quality))
    return [str(column) for column in frame.columns if str(column) not in excluded]


def _validate_pearson_pairs(
    pairs: Sequence[tuple[str, str]], numeric: Sequence[str],
) -> list[tuple[str, str]]:
    names = set(numeric)
    validated = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Each Pearson pair must contain two numeric column names.")
        left, right = pair
        if not isinstance(left, str) or not isinstance(right, str) or left not in names or right not in names:
            raise ValueError(f"Pearson pair {pair!r} requires two numeric columns in the selected data.")
        validated.append((left, right))
    return validated


def _validate_sample_by(column: str | None, columns: Sequence[str]) -> None:
    if column is not None and column not in columns:
        raise ValueError(f"Sample group column {column!r} is missing from the selected data.")


def _group_sample(frame: pd.DataFrame, column: str, take: int, seed: int) -> pd.DataFrame:
    order = np.random.default_rng(seed).permutation(len(frame))
    labels = frame[column].iloc[order].reset_index(drop=True)
    groups = labels.groupby(labels, observed=True, dropna=False)
    sizes = groups.transform("size").to_numpy()
    ranks = groups.cumcount().to_numpy()
    selected = np.lexsort((np.arange(len(order)), sizes, ranks / sizes))[:take]
    return cast(pd.DataFrame, frame.iloc[order[selected]])


def _pandas_pearson_pairs(frame: pd.DataFrame, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    results = []
    for left, right in pairs:
        x = frame[left].to_numpy(dtype=float, na_value=np.nan)
        y = frame[right].to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(x) & np.isfinite(y)
        count = int(valid.sum())
        corr = None
        if count >= 2:
            x, y = x[valid], y[valid]
            if x.min() != x.max() and y.min() != y.max():
                corr = float(pd.Series(x).corr(pd.Series(y)))
        results.append({
            "left": left, "right": right, "scope_rows": len(frame), "valid_pairs": count,
            "pearson": corr if corr is not None and np.isfinite(corr) else None,
        })
    return results


def _feature_exclusion_reasons(
    dataset: Dataset,
    frame: pd.DataFrame,
    quality: dict[str, Any],
) -> dict[str, list[str]]:
    """Explain explicit-role and heuristic feature exclusions separately."""
    disallowed_roles = {
        ColumnRole.TARGET,
        ColumnRole.ID,
        ColumnRole.IGNORE,
        ColumnRole.GROUP,
        ColumnRole.TIME,
        ColumnRole.WEIGHT,
    }
    available = set(map(str, frame.columns))
    reasons: dict[str, list[str]] = {}
    for column in map(str, quality.get("constant_columns", [])):
        if column in available:
            reasons.setdefault(column, []).append("constant-column detection")
    for column in map(str, quality.get("id_like_columns", [])):
        if column in available and dataset.roles.get(column) not in {ColumnRole.ID, ColumnRole.FEATURE}:
            reasons.setdefault(column, []).append("heuristic identifier-like detection")
    for column, role in dataset.roles.items():
        if column in available and role in disallowed_roles:
            reasons.setdefault(column, []).append(f"explicit role: {role.value}")
    return reasons


def _bounded_analysis_columns(
    dataset: Dataset,
    columns: list[str],
    *,
    max_columns: int,
) -> list[str]:
    """Select a stable bounded schema while always retaining assigned targets."""
    targets = [column for column in dataset.role_columns(ColumnRole.TARGET) if column in columns]
    selected = columns[:max_columns]
    for target in targets:
        if target in selected:
            continue
        if len(selected) >= max_columns:
            selected[-1] = target
        else:
            selected.append(target)
    return list(dict.fromkeys(selected))


def _close_exported_figures(figures: dict[str, Any]) -> None:
    """Release pyplot managers after assets have been embedded in HTML."""
    if not figures:
        return
    try:
        from matplotlib import pyplot as plt
    except ImportError:
        return
    for figure in figures.values():
        if not isinstance(figure, dict) and figure is not None:
            plt.close(figure)
