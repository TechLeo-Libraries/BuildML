"""Find the problems that break models before any modelling starts.

The screens flag missing values, constant columns, duplicate rows, identifier-like
fields, and mixed representations. These may indicate data problems or legitimate
properties of the data; interpretation requires knowledge of how it was collected.

The checks are deliberately blunt and cheap. Each is a heuristic with a
threshold, and the thresholds are conventions rather than discoveries: 95% for
quasi-constant, 98% distinct for identifier-like, 5% to 95% numeric-looking for
mixed types. These checks can flag legitimate fields and miss real problems. Review them
against the data roles and collection process before changing the dataset.

See Also
--------
buildml.eda.findings.build_findings : Turning these flags into ranked advice.
buildml.eda.analyzers.univariate : Distributions rather than defects.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL = re.compile(r"^https?://", re.I)
_PHONE = re.compile(r"^\+?[\d\-\s\(\)]{7,}$")


def analyze_quality(
    full: pd.DataFrame, sample: pd.DataFrame, *, check_duplicates: bool = True,
) -> dict[str, Any]:
    """Screen for missingness and structural properties that deserve review.

    Six families of problem, each with a rule of thumb behind it.

    *Missingness*, per column and per row. The row view matters and is often
    skipped: ten columns each 5% missing might be 50% of rows affected if the
    gaps are in different places, or 5% if they coincide. Which one it is
    determines whether dropping incomplete rows is viable.

    *Constant and quasi-constant columns.* A constant column cannot distinguish
    the observed rows by value. A column dominated by one value may still
    contain rare but important predictive or operational signals.

    *Duplicate rows.* These can result from joins or repeated legitimate events.
    They can overstate independent sample size and cause leakage if copies of
    the same observation appear in both train and test.

    *High-cardinality and identifier-like columns.* Near-unique values can indicate
    keys, but also valid continuous measurements or high-cardinality features.
    The heuristic considers data type and identifier-like names; review roles
    and leakage risks rather than treating uniqueness as proof.

    *Mixed types.* A text column where between 5% and 95% of values look numeric
    may indicate inconsistent representations, such as ``"N/A"``
    sentinels or concatenated sources; intentional mixed values are also possible.

    *String patterns.* The share of values that look like emails, URLs, or phone
    numbers, which can indicate identifying data or structured text. Review privacy
    requirements, feature meaning, and availability at prediction time.

    Parameters
    ----------
    full:
        The complete frame. All the checks run against this, since a sample
        cannot count duplicates or find rare missing values reliably.
    sample:
        The subsample used elsewhere in the EDA pass. Only its size is recorded
        here, so the report can state what the association analyses were
        computed on.
    check_duplicates:
        Count duplicate rows in the selected scope.

    Returns
    -------
    dict
        Missingness by column and by row (with quantiles), duplicate count and
        rate, the flagged column lists (``constant_columns``,
        ``quasi_constant_columns``, ``high_cardinality_columns``,
        ``id_like_columns``, ``mixed_type_suspect_columns``),
        ``string_pattern_hints``, ``sample_used_for_associations``, and
        ``completeness_score``: the share of cells that are present, where 1.0
        is a frame with no gaps. ``nonfinite_cell_count`` and
        ``nonfinite_by_column`` separately count positive/negative infinity;
        infinite values are not included in the missing-value count.

    Notes
    -----
    **These are heuristics, and they will occasionally be wrong.** A legitimate
    high-cardinality feature: a postcode, a product SKU: trips the
    identifier-like check. Look at what was flagged and decide; do not drop
    columns on the strength of a threshold.

    **Review identifier-like columns in context.** Check whether they identify
    entities that recur across partitions or encode information unavailable
    at prediction time.

    **Pattern detection samples.** At most 40 text columns, at most 5,000 values
    each. A rare email address in column 41 will not be found.

    **This is a full pass over the frame, several times over.** Duplicate
    detection in particular is not cheap on a wide frame.

    See Also
    --------
    buildml.eda.findings.build_findings : What acts on these flags.
    """
    missing = full.isna()
    missing_by_column = {str(k): int(v) for k, v in missing.sum().items()}
    row_missingness = missing.sum(axis=1)
    del missing
    missing_cell_count = int(row_missingness.sum())
    nonfinite_by_column = {
        str(c): int(full[c].isin([float("inf"), float("-inf")]).sum())
        for c in full.select_dtypes(include="number").columns
    }
    n = len(full) or 1
    missing_rate = {c: missing_by_column[c] / n for c in missing_by_column}

    constant_columns = [str(c) for c in full.columns if full[c].nunique(dropna=False) <= 1]
    quasi_constant = [
        str(c)
        for c in full.columns
        if str(c) not in constant_columns
        and full[c].value_counts(normalize=True, dropna=False).iloc[0] >= 0.95
    ]
    duplicate_row_count = int(full.duplicated().sum()) if check_duplicates else None
    high_cardinality = [
        str(c)
        for c in full.columns
        if not pd.api.types.is_numeric_dtype(full[c])
        and full[c].nunique(dropna=True) > min(1000, max(50, int(0.5 * len(full))))
    ]

    id_like = []
    for col in full.columns:
        nunq = full[col].nunique(dropna=True)
        # Continuous measurements are normally unique; uniqueness alone is not
        # evidence that a numeric column is an identifier.
        numeric = pd.api.types.is_numeric_dtype(full[col])
        identifier_name = bool(re.search(r"(^id$|(^|_)(id|uuid|key)$|record_number$)", str(col), re.I))
        if (not numeric or identifier_name) and nunq >= 0.98 * full[col].notna().sum() and nunq > 20:
            id_like.append(str(col))

    mixed_type_suspects = []
    text_cols = full.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        if _mixed_numeric_strings(full[col].dropna().astype(str).head(500)):
            mixed_type_suspects.append(str(col))

    pattern_hits: dict[str, dict[str, float]] = {}
    for col in list(text_cols.astype(str))[:40]:
        s = full[col].dropna().astype(str)
        if s.empty:
            continue
        sample_s = s if len(s) <= 5000 else s.sample(5000, random_state=0)
        pattern_hits[col] = _string_pattern_rates(sample_s)

    return {
        "missing_cell_count": missing_cell_count,
        "nonfinite_cell_count": sum(nonfinite_by_column.values()),
        "nonfinite_by_column": nonfinite_by_column,
        "missing_by_column": missing_by_column,
        "missing_rate_by_column": missing_rate,
        "rows_with_any_missing": int((row_missingness > 0).sum()),
        "rows_with_any_missing_rate": float((row_missingness > 0).mean()),
        "missingness_by_row_quantiles": {
            "q50": float(row_missingness.quantile(0.5)),
            "q90": float(row_missingness.quantile(0.9)),
            "q99": float(row_missingness.quantile(0.99)),
            "max": int(row_missingness.max()),
        },
        "duplicate_row_count": duplicate_row_count,
        "duplicate_row_rate": (
            duplicate_row_count / max(1, len(full)) if duplicate_row_count is not None else None
        ),
        "constant_columns": constant_columns,
        "quasi_constant_columns": quasi_constant,
        "high_cardinality_columns": high_cardinality,
        "high_cardinality_counts": {
            str(column): int(full[column].nunique(dropna=True))
            for column in full.columns
            if str(column) in high_cardinality
        },
        "id_like_columns": id_like,
        "mixed_type_suspect_columns": mixed_type_suspects,
        "string_pattern_hints": pattern_hits,
        "sample_used_for_associations": int(len(sample)),
        "completeness_score": 1.0 - missing_cell_count / full.size if full.size else 1.0,
    }


def _mixed_numeric_strings(values: pd.Series) -> bool:
    numeric_like = values.str.match(r"^-?\d+(\.\d+)?$").mean() if len(values) else 0
    return bool(0.05 < numeric_like < 0.95)


def _string_pattern_rates(values: pd.Series) -> dict[str, float]:
    return {
        "email_rate": float(values.str.match(_EMAIL).mean()),
        "url_rate": float(values.str.match(_URL).mean()),
        "phone_rate": float(values.str.match(_PHONE).mean()),
        "blank_like_rate": float(values.str.strip().eq("").mean()),
    }
