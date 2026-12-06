"""Profile lazy DuckDB data and pass only the detail frame to pandas."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Any
from uuid import uuid4

import pandas as pd

from buildml.core.types import ColumnRole, DataMode, EngineName
from buildml.core.validation import validate_unique_column_names
from buildml.data.dataset import Dataset
from buildml.data.engines import get_engine
from buildml.data.engines.aggregate import _quote_identifier
from buildml.data.engines.duckdb_engine import DuckDBTable
from buildml.eda.analyzers.quality import _mixed_numeric_strings, _string_pattern_rates

_FLOATS = {"FLOAT", "DOUBLE"}
_NUMERIC = _FLOATS | {
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
}
_TEMPORAL = {"DATE", "TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS", "TIMESTAMP WITH TIME ZONE"}
_SCALARS = _NUMERIC | _TEMPORAL | {"BOOLEAN", "VARCHAR"}
_IDENTIFIER = re.compile(r"(^id$|(^|_)(id|uuid|key)$|record_number$)", re.I)
_DETAIL_BYTES = 16 * 1024 * 1024
_DETAIL_WORK = 4_000_000
_DUPLICATE_ESTIMATE_BYTES = 32 * 1024 * 1024
_PROFILE_COLUMN_BATCH = 8


@dataclass
class NativeProfile:
    """Hold the measurements made against the full native dataset."""

    overview: dict[str, Any]
    quality: dict[str, Any]
    numeric_summary: dict[str, dict[str, Any]]
    class_counts: dict[str, int] | None
    distinct_counts: dict[str, int]

    def detail_rows(self, columns: list[str], requested: int | None) -> int:
        """Choose how many rows to load for detailed diagnostics.

        Estimate the input size and pairwise work from the projected columns
        when the caller leaves the sample size open.

        Parameters
        ----------
        columns:
            Columns selected for the detail frame.
        requested:
            Explicit sample size, or None to use the estimated budget.

        Returns
        -------
        int
            Number of detail rows to load, within the dataset size.
        """
        rows = int(self.overview["n_rows"])
        if requested is not None:
            return min(rows, requested)
        numeric = sum(column in self.numeric_summary for column in columns)
        bytes_per_row = sum(64 if self.overview["dtypes"][name] == "VARCHAR" else 8 for name in columns)
        # Pairwise diagnostics grow with the square of the projected numeric width.
        work_per_row = len(columns) + numeric * (numeric - 1) // 2
        return min(
            rows,
            max(1, _DETAIL_BYTES // bytes_per_row),
            max(1, _DETAIL_WORK // work_per_row),
        )


def profile_duckdb(
    dataset: Dataset, *, sample_by: str | None = None, check_duplicates: bool | None = None,
) -> NativeProfile | None:
    """Profile the complete scope of a lazy DuckDB dataset.

    Reduce the source to column measurements and quality counts in DuckDB.
    The dataset keeps its native handle and its existing pandas cache.

    Parameters
    ----------
    dataset:
        Dataset attached to the session.
    sample_by:
        Optional group column whose full distinct count is needed.
    check_duplicates:
        Request or skip duplicate counting. None uses the estimated size
        of the full-row keys to plan the scan.

    Returns
    -------
    NativeProfile | None
        Measurements for supported lazy schemas. None selects the standard
        pandas path.

    Raises
    ------
    ValueError
        The selected data has no rows or contains duplicate column names.
    """
    handle = dataset.native
    if not (
        dataset.engine is EngineName.DUCKDB
        and dataset.mode is DataMode.LAZY
        and dataset.pandas_stale
        and isinstance(handle, DuckDBTable)
    ):
        return None
    relation = handle.relation
    columns = list(relation.columns)
    types = dict(zip(columns, map(str, relation.types), strict=True))
    validate_unique_column_names(columns)
    if sample_by is not None and sample_by not in types:
        raise ValueError(f"Sample group column {sample_by!r} is missing from the selected data.")
    if not columns or not set(types.values()) <= _SCALARS:
        return None

    numeric = [name for name in columns if types[name] in _NUMERIC]
    dates = [name for name in columns if types[name] in _TEMPORAL]
    categorical = [name for name in columns if name not in numeric and name not in dates]
    missing = {name: _missing(name, types[name]) for name in columns}
    mask = ", ".join(f"CAST(({predicate}) AS BIGINT)" for predicate in missing.values())
    n_rows, row_histogram = relation.aggregate(
        f"count(*), histogram(CAST(list_sum([{mask}]) AS BIGINT))"
    ).fetchone()
    if not n_rows:
        raise ValueError("EDA requires at least one row in the selected scope")
    # Older DuckDB versions expose MAP results as parallel lists.
    if "key" in row_histogram:
        row_histogram = dict(zip(row_histogram["key"], row_histogram["value"], strict=True))
    missing_counts, constant_columns, date_ranges, summaries, nonfinite = _column_profiles(
        relation, types, missing, n_rows,
    )

    group_names = dataset.role_columns(ColumnRole.GROUP)
    group_name = group_names[0] if len(group_names) == 1 and group_names[0] in columns else None
    targets = dataset.role_columns(ColumnRole.TARGET)
    target = targets[0] if targets and targets[0] in columns else None
    constant = set(constant_columns)
    distinct: dict[str, int] = {}
    near_constant = []
    # Keep only one column's frequency groups in memory at a time.
    for name in columns:
        if name in constant:
            distinct[name] = int(missing_counts[name] < n_rows)
            continue
        value = _observed(name, missing[name])
        if name not in numeric or name in {target, group_name, sample_by} or _IDENTIFIER.search(name):
            groups = relation.aggregate(f"{value} AS _bml_value, count(*) AS _bml_frequency", value)
            count, frequency = groups.aggregate("count(_bml_value), max(_bml_frequency)").fetchone()
            distinct[name] = count
        else:
            frequency = _numeric_peak(relation, name, value, missing_counts[name], n_rows)
        if frequency / n_rows >= 0.95:
            near_constant.append(name)

    unique_column = any(
        missing_counts[name] <= 1 and count + missing_counts[name] == n_rows
        for name, count in distinct.items()
    )
    within_duplicate_budget = n_rows * (32 + 8 * len(columns)) <= _DUPLICATE_ESTIMATE_BYTES
    run_duplicates = check_duplicates is True or (
        check_duplicates is None and (unique_column or within_duplicate_budget)
    )
    duplicate_count = (0 if unique_column else _count_duplicates(handle, columns, missing)) if run_duplicates else None
    duplicate_status = "complete" if duplicate_count is not None else (
        "memory_limit" if run_duplicates else ("skipped" if check_duplicates is False else "deferred")
    )
    missing_total = sum(missing_counts.values())
    rows_with_gaps = n_rows - (row_histogram.get(0) or 0)
    high_cardinality = {
        name: count for name, count in distinct.items()
        if name not in numeric and count > min(1000, max(50, n_rows // 2))
    }
    text_columns = [name for name in columns if types[name] == "VARCHAR"]
    mixed_types, text_patterns = _text_checks(relation, text_columns)
    return NativeProfile(
        overview={
            "n_rows": n_rows,
            "n_columns": len(columns),
            "columns": columns,
            "dtypes": types,
            "numeric_columns": numeric,
            "categorical_columns": categorical,
            "datetime_columns": dates,
            "datetime_ranges": date_ranges,
            "group_summary": {
                "name": group_name,
                "groups": distinct[group_name],
                "observedRows": n_rows - missing_counts[group_name],
            } if group_name else None,
            "memory_bytes_approx": None,
        },
        quality={
            "missing_cell_count": missing_total,
            "missing_by_column": missing_counts,
            "missing_rate_by_column": {name: count / n_rows for name, count in missing_counts.items()},
            "nonfinite_by_column": nonfinite,
            "nonfinite_cell_count": sum(nonfinite.values()),
            "rows_with_any_missing": rows_with_gaps,
            "rows_with_any_missing_rate": rows_with_gaps / n_rows,
            "missingness_by_row_quantiles": _row_missingness_quantiles(row_histogram, n_rows),
            "duplicate_row_count": duplicate_count,
            "duplicate_row_rate": duplicate_count / n_rows if duplicate_count is not None else None,
            "duplicate_status": duplicate_status,
            "constant_columns": constant_columns,
            "quasi_constant_columns": near_constant,
            "high_cardinality_columns": list(high_cardinality),
            "high_cardinality_counts": high_cardinality,
            "id_like_columns": [
                name for name, count in distinct.items()
                if (name not in numeric or _IDENTIFIER.search(name))
                and count > 20 and count >= 0.98 * (n_rows - missing_counts[name])
            ],
            "mixed_type_suspect_columns": mixed_types,
            "string_pattern_hints": text_patterns,
            "text_screen_scope": {
                "columns": len(text_columns),
                "mixed_type_values_per_column": 500,
                "pattern_columns": min(40, len(text_columns)),
                "pattern_values_per_column": 5000,
            },
            "completeness_score": 1.0 - missing_total / (n_rows * len(columns)),
        },
        numeric_summary=summaries,
        class_counts=_class_counts(relation, target, types[target], distinct[target]) if target else None,
        distinct_counts=distinct,
    )


def duckdb_detail_frame(
    dataset: Dataset, columns: list[str], *, rows: int, take: int, seed: int,
    sample_by: str | None = None,
) -> tuple[pd.DataFrame, int | None]:
    """Load selected rows and columns for detailed diagnostics.

    Draw the sample in DuckDB to keep the full dataset outside Python.

    Parameters
    ----------
    dataset:
        The active DuckDB dataset.
    columns:
        Columns to return for diagnostics.
    rows:
        Total number of rows in the selected scope.
    take:
        Maximum number of rows to load.
    seed:
        Seed used to choose rows.
    sample_by:
        Optional grouping column. Include one row per group when the
        sample budget permits.

    Returns
    -------
    tuple[pd.DataFrame, int | None]
        Detail frame and the number of represented groups if group sampling ran.

    Raises
    ------
    ValueError
        The dataset has no DuckDB relation.
    """
    handle = dataset.native
    if not isinstance(handle, DuckDBTable):
        raise ValueError("Native detail analysis requires a DuckDB relation.")
    adapter = get_engine(EngineName.DUCKDB)
    if take >= rows:
        return adapter.to_pandas(adapter.select_columns(handle, columns)), None
    view = f"_bml_eda_{uuid4().hex}"
    if sample_by is not None:
        source_columns = list(dict.fromkeys([*columns, sample_by]))
        projection = adapter.select_columns(handle, source_columns)
        marker = f"{view}_group"
        ordinal = f"{view}_row"
        order = f"{view}_rank"
        size = f"{view}_size"
        projected = ", ".join(map(_quote_identifier, columns))
        source_type = str(handle.relation.types[handle.relation.columns.index(sample_by)])
        group = _observed(sample_by, _missing(sample_by, source_type))
        query = f"""
            WITH numbered AS (
                SELECT {projected}, {group} AS {marker}, row_number() OVER () AS {ordinal}
                FROM {view}
            ), ranked AS (
                SELECT *,
                       row_number() OVER (PARTITION BY {marker} ORDER BY hash({ordinal}, {int(seed)})) AS {order},
                       count(*) OVER (PARTITION BY {marker}) AS {size}
                FROM numbered
            )
            SELECT {projected}, {marker}
            FROM ranked
            ORDER BY ({order} - 1) / CAST({size} AS DOUBLE), {size}, hash({ordinal}, {int(seed)})
            LIMIT {int(take)}
        """
    else:
        projection = adapter.select_columns(handle, columns)
        query = f"SELECT * FROM {view} USING SAMPLE reservoir({int(take)} ROWS) REPEATABLE ({int(seed)})"
    try:
        sample = projection.relation.query(view, query)
        frame = adapter.to_pandas(DuckDBTable(sample, handle.connection))
        sampled_groups = int(frame.pop(marker).nunique(dropna=False)) if sample_by is not None else None
        return frame, sampled_groups
    finally:
        handle.connection.execute(f"DROP VIEW IF EXISTS {view}")


def duckdb_pearson_pairs(
    dataset: Dataset, pairs: list[tuple[str, str]], rows: int,
) -> list[dict[str, Any]]:
    """Compute Pearson correlations across the full selected scope.

    Count valid observations for each pair in the same query. This keeps
    the result's denominator with its correlation.

    Parameters
    ----------
    dataset:
        The active DuckDB dataset.
    pairs:
        Validated numeric column pairs.
    rows:
        Total rows in the selected scope.

    Returns
    -------
    list[dict[str, Any]]
        One result per pair in the requested order, including the valid pair
        count and correlation. Undefined correlations are None.

    Raises
    ------
    ValueError
        The dataset has no DuckDB relation.
    """
    handle = dataset.native
    if not isinstance(handle, DuckDBTable):
        raise ValueError("Native Pearson analysis requires a DuckDB relation.")
    expressions: list[str] = []
    for left, right in pairs:
        x, y = map(_quote_identifier, (left, right))
        finite = f"FILTER (WHERE isfinite({x}) AND isfinite({y}))"
        expressions.extend((f"count(*) {finite}", f"corr({x}, {y}) {finite}"))
    result = iter(handle.relation.aggregate(", ".join(expressions)).fetchone())
    values = []
    for left, right in pairs:
        count, corr = next(result), next(result)
        values.append({
            "left": left, "right": right, "scope_rows": rows, "valid_pairs": count,
            "pearson": corr if corr is not None and math.isfinite(corr) else None,
        })
    return values


def _missing(name: str, kind: str) -> str:
    column = _quote_identifier(name)
    return f"({column} IS NULL OR isnan({column}))" if kind in _FLOATS else f"{column} IS NULL"


def _column_profiles(
    relation: Any, types: dict[str, str], missing: dict[str, str], n_rows: int,
) -> tuple[dict[str, int], list[str], dict[str, Any], dict[str, dict[str, Any]], dict[str, int]]:
    missing_counts: dict[str, int] = {}
    constant_columns: list[str] = []
    date_ranges: dict[str, Any] = {}
    summaries: dict[str, dict[str, Any]] = {}
    nonfinite: dict[str, int] = {}
    columns = list(types)
    # A batched projection bounds the simultaneous aggregate states on wide
    # sources. Percentile sketches run separately from exact reductions.
    for start in range(0, len(columns), _PROFILE_COLUMN_BATCH):
        batch = columns[start:start + _PROFILE_COLUMN_BATCH]
        exact: list[str] = []
        estimates: list[str] = []
        for name in batch:
            column = _quote_identifier(name)
            observed = f"FILTER (WHERE NOT ({missing[name]}))"
            exact.extend([f"count(*) FILTER (WHERE {missing[name]})", f"min({column}) {observed}", f"max({column}) {observed}"])
            if types[name] in _NUMERIC:
                finite = f"isfinite({column})" if types[name] in _FLOATS else f"{column} IS NOT NULL"
                finite_only = f"FILTER (WHERE {finite})"
                safe_std = f"FILTER (WHERE {finite} AND abs(CAST({column} AS DOUBLE)) <= 1e140)"
                infinite = f"count(*) FILTER (WHERE isinf({column}))" if types[name] in _FLOATS else "0"
                exact.extend([
                    infinite, f"count(*) {finite_only}", f"min({column}) {finite_only}",
                    f"max({column}) {finite_only}", f"avg({column}) {finite_only}",
                    f"stddev_samp({column}) {safe_std}",
                ])
                estimates.append(
                    f"approx_quantile(CAST({column} AS DOUBLE), [0.05, 0.25, 0.5, 0.75, 0.95]) {finite_only}"
                )

        values = iter(relation.aggregate(", ".join(exact)).fetchone())
        percentiles = iter(relation.aggregate(", ".join(estimates)).fetchone() if estimates else ())
        for name in batch:
            count, low, high = (next(values) for _ in range(3))
            missing_counts[name] = count
            if count == n_rows or (count == 0 and low == high):
                constant_columns.append(name)
            if types[name] in _TEMPORAL:
                date_ranges[name] = {"min": low.isoformat() if low else None, "max": high.isoformat() if high else None}
            if types[name] in _NUMERIC:
                infinite, count, low, high, mean, std = (next(values) for _ in range(6))
                nonfinite[name] = infinite
                if low is not None and max(abs(low), abs(high)) > 1e140:
                    std = None
                q05, q25, median, q75, q95 = next(percentiles) or [None] * 5
                summaries[name] = dict(
                    count=count, min=low, max=high, mean=mean, std=std,
                    q05=q05, q25=q25, median=median, q75=q75, q95=q95,
                )
    return missing_counts, constant_columns, date_ranges, summaries, nonfinite


def _observed(name: str, missing: str) -> str:
    return f"CASE WHEN {missing} THEN NULL ELSE {_quote_identifier(name)} END"


def _class_counts(relation: Any, target: str, kind: str, distinct: int) -> dict[str, int] | None:
    column = _quote_identifier(target)
    # Numeric task inference uses the same 15-level and fractional-value
    # criteria as the pandas target screen. Allow two extra infinite levels.
    if distinct > (17 if kind in _NUMERIC else 100):
        return None
    if kind in _FLOATS:
        finite = relation.filter(f"isfinite({column})")
        if finite.aggregate(f"bool_or({column} != trunc({column}))").fetchone()[0]:
            return None
    else:
        finite = relation.filter(f"{column} IS NOT NULL")
    counts = finite.aggregate(f"{column} AS _bml_label, count(*) AS _bml_count", column).fetchall()
    if kind in _NUMERIC and len(counts) > 15:
        return None
    return {str(label): count for label, count in sorted(counts, key=lambda row: (-row[1], str(row[0])))}


def _row_missingness_quantiles(histogram: dict[int, int], n_rows: int) -> dict[str, float]:
    values = sorted(histogram)
    cumulative = list(accumulate(histogram[value] for value in values))
    quantiles = {"max": float(values[-1])}
    for percentile in (50, 90, 99):
        index, fraction = divmod((n_rows - 1) * percentile, 100)
        low = values[bisect_right(cumulative, index)]
        high = values[bisect_right(cumulative, min(index + 1, n_rows - 1))]
        quantiles[f"q{percentile}"] = low + (high - low) * fraction / 100
    return quantiles


def _text_checks(relation: Any, columns: list[str]) -> tuple[list[str], dict[str, dict[str, float]]]:
    mixed = []
    patterns = {}
    for index, name in enumerate(columns):
        column = _quote_identifier(name)
        limit = 5000 if index < 40 else 500
        observed = relation.filter(f"{column} IS NOT NULL").project(column).limit(limit).fetchall()
        values = pd.Series([value for (value,) in observed], dtype="string")
        if _mixed_numeric_strings(values.head(500)):
            mixed.append(name)
        if index < 40 and not values.empty:
            patterns[name] = _string_pattern_rates(values)
    return mixed, patterns


def _numeric_peak(relation: Any, name: str, value: str, missing: int, rows: int) -> int:
    if missing / rows >= 0.95:
        return missing
    # Any observed value present in 95% of rows must be the observed median.
    # Count that value exactly without grouping all the distinct measurements.
    median = relation.aggregate(f"quantile_disc({value}, 0.5)").fetchone()[0]
    if math.isinf(median):
        literal = "CAST('-Infinity' AS DOUBLE)" if median < 0 else "CAST('Infinity' AS DOUBLE)"
    else:
        literal = repr(median)
    column = _quote_identifier(name)
    frequency = int(relation.aggregate(f"count(*) FILTER (WHERE {column} = {literal})").fetchone()[0])
    return max(missing, frequency)


def _count_duplicates(handle: DuckDBTable, columns: list[str], missing: dict[str, str]) -> int | None:
    import duckdb

    # Normalize IEEE NaNs and SQL NULLs to the same missing value for grouping.
    keys = ", ".join(_observed(name, missing[name]) for name in columns)
    view = f"_bml_duplicates_{uuid4().hex}"
    fingerprint = f"hash({keys})"
    # Fingerprints find candidates. Full row equality still determines the
    # count, including in the event of a fingerprint collision.
    query = f"""
        WITH candidates AS (
            SELECT {fingerprint} AS fingerprint FROM {view}
            GROUP BY 1 HAVING count(*) > 1
        ), groups AS (
            SELECT count(*) AS frequency FROM {view}
            WHERE {fingerprint} IN (SELECT fingerprint FROM candidates)
            GROUP BY {keys}
        )
        SELECT coalesce(sum(frequency - 1), 0) FROM groups
    """
    try:
        return int(handle.relation.query(view, query).fetchone()[0])
    except duckdb.OutOfMemoryException:
        return None
    finally:
        handle.connection.execute(f"DROP VIEW IF EXISTS {view}")
