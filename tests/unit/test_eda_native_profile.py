"""Exercise native EDA through Session and through its dashboard consumers."""

import json

import numpy as np
import pandas as pd
import pytest

from buildml import Session
from buildml.data.dataset import Dataset


@pytest.fixture
def make_native(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")

    def make(frame):
        path = tmp_path / "observations.parquet"
        frame.to_parquet(path, index=False)
        return Session.ingest(path, engine="duckdb", mode="lazy")

    return make


def test_full_profile_preserves_exact_quality_and_moments_without_collecting(make_native, monkeypatch):
    count = 257
    feature = 'sensor "a"'
    frame = pd.DataFrame({
        feature: np.arange(count, dtype=float),
        "station": [f"station-{i}" for i in range(count)],
        "mostly": [3] * (count - 2) + [2, 1],
        "when": pd.date_range("2025-01-01", periods=count, freq="h"),
        "late": np.arange(count, dtype=float),
        "empty": pd.Series([pd.NA] * count, dtype="Float64"),
        "mixed": ["7" if index % 2 else "unknown" for index in range(count)],
    })
    frame.loc[3, feature] = np.inf
    frame.loc[4, feature] = -np.inf
    frame.loc[200:202, "late"] = np.nan
    frame = pd.concat([frame, frame.iloc[[-1, 200]]], ignore_index=True)
    expected = Session.ingest(frame).set_roles({"station": "group"}).eda(
        sample_rows=16, max_columns=2, max_plots=0,
    )
    session = make_native(frame).set_roles({"station": "group"})

    def forbidden_collect(self):
        pytest.fail("native EDA collected the full dataset into pandas")

    monkeypatch.setattr(Dataset, "_ensure_pandas", forbidden_collect)
    report = session.eda(sample_rows=16, max_columns=2, max_plots=0)
    assert session.dataset.pandas_stale and session.dataset.frame.empty
    for key in (
        "missing_by_column", "missing_cell_count", "duplicate_row_count",
        "rows_with_any_missing", "missingness_by_row_quantiles", "constant_columns",
        "quasi_constant_columns", "id_like_columns", "high_cardinality_counts",
        "nonfinite_cell_count", "mixed_type_suspect_columns",
    ):
        assert report.quality[key] == expected.quality[key], key
    assert report.overview["group_summary"] == expected.overview["group_summary"]
    assert report.overview["datetime_ranges"] == expected.overview["datetime_ranges"]
    assert report.overview["analysis_coverage"]["detail"] == {
        "rows": 16, "columns": 2, "sample": "reservoir", "seed": 42,
    }
    assert set(report.univariate["per_column"]) == {feature, "station"}
    full_profile = report.univariate["full_numeric_summary"]
    assert full_profile["rows"] == len(frame)
    assert full_profile["percentiles"] == "estimated"
    for name in (feature, "mostly", "late"):
        values = frame.loc[np.isfinite(frame[name]), name]
        stats = full_profile["columns"][name]
        assert stats["count"] == len(values)
        assert stats["min"] == values.min()
        assert stats["max"] == values.max()
        assert stats["mean"] == pytest.approx(values.mean())
        assert stats["std"] == pytest.approx(values.std())
        assert stats["median"] == pytest.approx(values.median(), abs=2)
    assert full_profile["columns"]["empty"]["count"] == 0
    assert full_profile["columns"]["empty"]["mean"] is None
    assert full_profile["columns"]["empty"]["median"] is None


def test_native_missingness_combines_arrow_null_with_ieee_nan(tmp_path):
    pytest.importorskip("duckdb")
    pa = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    path = tmp_path / "nulls.parquet"
    table = pa.table({
        "value": pa.array([None, float("nan"), float("inf"), -float("inf"), 2.0, 0.0, -0.0]),
        "type": ["same", "same", "pos", "neg", "finite", "zero", "zero"],
    })
    parquet.write_table(table, path)
    report = Session.ingest(path, engine="duckdb", mode="lazy").eda(max_plots=0)
    assert report.quality["missing_by_column"]["value"] == 2
    assert report.quality["nonfinite_by_column"]["value"] == 2
    assert report.quality["duplicate_row_count"] == 2
    assert report.univariate["full_numeric_summary"]["columns"]["value"]["mean"] == pytest.approx(2 / 3)


def test_native_source_preserves_train_membership_on_partitioned_path(make_native):
    values = [1.0, 2.0, 3.0, 4.0, 1000.0, np.nan]
    session = make_native(pd.DataFrame({"value": values}))
    session.inject_split(train_indices=[0, 1, 2, 3], test_indices=[4, 5])
    report = session.eda(partition="train", max_plots=0, pearson_pairs=[("value", "value")])
    assert report.overview["n_rows"] == 4
    assert report.overview["analysis_partition"] == "train"
    assert report.quality["missing_cell_count"] == 0
    assert report.univariate["per_column"]["value"]["max"] == 4.0
    assert report.bivariate["full_pearson_pairs"][0]["valid_pairs"] == 4


def test_native_default_detail_budget_responds_to_width(make_native, monkeypatch):
    from buildml.eda import native

    monkeypatch.setattr(native, "_DETAIL_WORK", 60)
    values = pd.DataFrame({
        "a": range(80), "b": list(range(80))[::-1], "c": np.sin(np.arange(80)),
    })
    session = make_native(values)
    narrow = session.eda(max_columns=1, max_plots=0)
    wide = session.eda(max_columns=3, max_plots=0)
    explicit = session.eda(max_columns=3, max_plots=0, sample_rows=14)
    assert narrow.overview["analysis_rows"] == 60
    assert wide.overview["analysis_rows"] == 10
    assert explicit.overview["analysis_rows"] == 14
    assert wide.overview["analysis_coverage"]["profile"]["rows"] == 80


def test_large_duplicate_check_can_be_deferred_and_requested(make_native, monkeypatch):
    from buildml.dashboard.gates import build_gates_payload
    from buildml.eda import native

    monkeypatch.setattr(native, "_DUPLICATE_ESTIMATE_BYTES", 0)
    session = make_native(pd.DataFrame({"value": [1, 2, 1, 3]}))
    deferred = session.eda(max_plots=0)
    assert deferred.quality["duplicate_row_count"] is None
    assert deferred.overview["analysis_coverage"]["duplicates"]["status"] == "deferred"
    gates = {row["id"]: row for row in build_gates_payload(deferred.to_dict())["rows"]}
    assert gates["01.4"]["is_open"]
    assert "check_duplicates=True" in gates["01.4"]["evidence"]
    exact = session.eda(max_plots=0, check_duplicates=True)
    assert exact.quality["duplicate_row_count"] == 1
    assert exact.overview["analysis_coverage"]["duplicates"]["status"] == "complete"
    skipped = session.eda(max_plots=0, check_duplicates=False)
    assert skipped.overview["analysis_coverage"]["duplicates"]["status"] == "skipped"


def test_rare_class_is_counted_outside_the_detail_sample(make_native):
    frame = pd.DataFrame({"x": range(200), "y": ["usual"] * 199 + ["rare"]})
    report = make_native(frame).set_roles({"y": "target"}).eda(sample_rows=2, max_plots=0)
    assert report.target["summary"]["class_counts"] == {"usual": 199, "rare": 1}
    assert report.target["summary"]["imbalance_ratio"] == 199
    assert report.target["class_scope_rows"] == 200
    assert report.target["association_rows"] == 2


def test_target_task_uses_all_numeric_levels_beyond_the_sample(make_native):
    frame = pd.DataFrame({"x": range(200), "y": np.repeat(np.arange(20), 10)})
    report = make_native(frame).set_roles({"y": "target"}).eda(sample_rows=12)
    assert report.target["summary"]["type"] == "regression_target"
    assert report.target["n_rows"] == 12
    assert report.target["top_numeric_associations"][0]["feature"] == "x"
    assert report.bivariate["mutual_information_vs_target"]["x"] > 0.3
    assert any(
        spec["kind"] == "numeric_distribution" and spec.get("column") == "y"
        for spec in report.adaptive_plan
    )
    assert any(
        spec["kind"] == "target_vs_numeric" and spec.get("target_is_regression") is True
        for spec in report.adaptive_plan
    )


def test_requested_pearson_pairs_use_full_scope_outside_detail_budget(make_native):
    x = np.arange(80, dtype=float)
    values = pd.DataFrame({"first": np.arange(80), "x": x, 'y "east"': 4 * x + 7, "constant": 3.0})
    values.loc[60, "x"] = np.inf
    values.loc[61, 'y "east"'] = np.nan
    pairs = [("x", 'y "east"'), ("x", "constant")]
    native = make_native(values).eda(sample_rows=4, max_columns=1, max_plots=0, pearson_pairs=pairs)
    pandas = Session.ingest(values).eda(sample_rows=4, max_columns=1, max_plots=0, pearson_pairs=pairs)
    assert native.overview["analysis_columns"] == ["first"]
    for actual, expected in ((native, [1.0, None]), (pandas, [1.0, None])):
        measured = actual.bivariate["full_pearson_pairs"]
        assert [item["scope_rows"] for item in measured] == [80, 80]
        assert [item["valid_pairs"] for item in measured] == [78, 79]
        assert measured[0]["pearson"] == pytest.approx(expected[0])
        assert measured[1]["pearson"] is expected[1]


@pytest.mark.parametrize("native", [False, True])
def test_group_detail_sampling_keeps_rare_and_missing_groups(native, make_native):
    groups = ["usual"] * 195 + ["rare"] * 2 + [None] * 3
    values = pd.DataFrame({"value": range(200), "site": groups})
    session = make_native(values) if native else Session.ingest(values)
    report = session.eda(sample_rows=3, sample_by="site", max_plots=0)
    assert report.overview["analysis_rows"] == 3
    assert report.overview["detail_stratification"] == {
        "column": "site", "groups": 3, "sampled_groups": 3,
    }
    assert report.quality["missing_by_column"]["site"] == 3
    assert report.univariate["per_column"]["site"]["top_values"]["rare"] == 1


def test_dashboard_and_offline_keep_full_and_sampled_scopes(make_native):
    pytest.importorskip("fastapi")
    pytest.importorskip("plotly")
    from fastapi.testclient import TestClient

    from buildml.dashboard.app import create_app
    from buildml.dashboard.state import DashboardState, clear_state, set_state

    report = make_native(pd.DataFrame({"feature": range(80), "category": ["a", "b"] * 40})).eda(
        sample_rows=9, max_columns=1, max_plots=0,
    )
    set_state(DashboardState(report=report, report_dict=report.to_dict(), title="Native EDA", session_meta={}))
    try:
        with TestClient(create_app()) as client:
            live = client.get("/api/meta").json()["adapt"]["analysis_coverage"]
            assert live["profile"]["rows"] == 80
            assert live["detail"]["rows"] == 9
            assert live["detail"]["columns"] == 1
            kpis = client.get("/api/cockpit").json()["sheet"]["kpis"]
            assert kpis["profile_scope"] == "80 rows"
            assert kpis["profile_note"] == "2 columns. Detailed charts and diagnostics use 9 rows and 1 column."
            features = client.get("/api/domains/features").json()["sections"]["univariate"]
            assert features["full_numeric_summary"]["columns"]["feature"]["mean"] == 39.5
            gates = {row["id"]: row for row in client.get("/api/gates").json()["rows"]}
            assert gates["01.2"]["is_clear"]
            assert gates["02.1"]["is_open"]
            assert "9 of 80 rows" in gates["02.1"]["evidence"]
            assert gates["03.11"]["is_open"]
            offline = client.get("/api/export/html")
            assert offline.status_code == 200
            literal = offline.text.split("window.__BUILDML_OFFLINE__ = ", 1)[1]
            bundle, _ = json.JSONDecoder().raw_decode(literal)
            assert bundle["meta"]["adapt"]["analysis_coverage"] == live
            assert bundle["cockpit"]["sheet"]["kpis"] == kpis
            assert bundle["domains"]["features"]["sections"]["univariate"] == features
    finally:
        clear_state()
