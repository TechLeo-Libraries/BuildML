"""Concept Academy learning-hub: full CONCEPT_NOTES coverage, adaptivity, examples."""

from __future__ import annotations

import pandas as pd
import pytest

from buildml import Session
from buildml.dashboard.academy import build_academy_payload
from buildml.dashboard.academy_curriculum import (
    all_lessons,
    catalog_concept_count,
    curriculum_slugs,
    readiness_slugs,
)
from buildml.explain.concepts import CONCEPT_NOTES
from scripts.check_documentation_examples import static_check

pytest.importorskip("fastapi")

# Exact catalog inventory the Academy must teach at full depth.
EXPECTED_CATALOG_COUNT = 205

# Redesign pack ~67 concepts (must all be present as curriculum slugs).
REDESIGN_SLUGS = {
    # 00
    "problem-framing",
    "unit-of-analysis",
    "population-and-sampling-frame",
    "target-definition",
    "provenance-and-lineage",
    "sensitive-attributes",
    # 01
    "column-roles",
    "dtypes-and-storage",
    "missing-data",
    "missingness-mechanisms",
    "duplicate-records",
    "constant-and-near-constant",
    "high-cardinality",
    "categorical-encoding",
    "measurement-units-and-ranges",
    "text-hygiene",
    "join-integrity",
    "cross-field-consistency",
    "datetime-parsing",
    "precision-and-heaping",
    "nested-and-multivalued",
    # 02
    "univariate-distributions",
    "skew-and-transforms",
    "correlation",
    "mutual-information",
    "variance-inflation",
    "interaction-effects",
    "dimensionality-reduction",
    "feature-scaling",
    "categorical-association",
    "non-linearity-and-binning",
    "confounding-and-subgroups",
    "derived-and-redundant-columns",
    "time-feature-engineering",
    "sparsity-and-dimensionality",
    # 03
    "data-splitting",
    "stratification",
    "cross-validation",
    "dataset-drift",
    "leakage",
    "temporal-structure",
    "group-structure",
    "diagnostic-uncertainty",
    "outlier-screens",
    "pipeline-order",
    "nested-validation",
    "sample-size-and-power",
    "multiple-comparisons",
    "reproducibility",
    "shift-taxonomy",
    # 04
    "class-imbalance",
    "target-distribution",
    "metric-selection",
    "thresholds-and-costs",
    "baselines",
    "calibration",
    "confusion-matrix",
    "ranking-curves",
    "multiclass-and-averaging",
    "residual-diagnostics",
    "uncertainty-intervals",
    "slice-evaluation",
    # 05
    "feature-importance-methods",
    "effect-shapes",
    "learning-curves-and-capacity",
    "causal-caution",
    "handoff-and-monitoring",
}

GAP_SLUGS = {
    "batch-leakage",
    "evaluation-partitions",
    "early-stopping-partition",
    "overfitting",
    "feature-selection",
    "model-selection",
    "mi-vs-correlation",
    "train-serve-parity",
}

DEMO_HARDCODE_FORBIDDEN = (
    "churn rate",
    "ops-delay",
    "telecom churn",
    "this churn dataset",
    "customer_id_demo",
)

REQUIRED_SECTION_KEYS = (
    "what_it_means",
    "technical_depth",
    "why_it_matters",
    "calculation",
    "worked_example",
    "pitfalls",
    "evidence",
    "how_to_read",
    "decide",
)


def _classification_session() -> Session:
    frame = pd.DataFrame(
        {
            "age": [21, 25, 30, 35, 40, 45, None, 55, 60, 22, 28, 33, 41, 50],
            "income": [40, 55, 60, 80, 50, 70, 65, 90, 95, 42, 48, 58, 77, 88],
            "city": ["a", "b", "a", "b", "a", "b", "a", "a", "b", "a", "b", "a", "b", "a"],
            "const": [1] * 14,
            "id_like": list(range(14)),
            "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    return (
        Session.ingest(frame)
        .set_roles(
            {
                "age": "feature",
                "income": "feature",
                "city": "feature",
                "y": "target",
                "id_like": "id",
            }
        )
        .split(test_size=0.25, stratify=True, random_state=0)
    )


def _regression_session() -> Session:
    n = 40
    frame = pd.DataFrame(
        {
            "sqft": [800 + 35 * i for i in range(n)],
            "beds": [1 + (i % 5) for i in range(n)],
            "price": [100.5 + 7.3 * i + (i % 3) * 0.25 for i in range(n)],
        }
    )
    return (
        Session.ingest(frame)
        .set_roles({"sqft": "feature", "beds": "feature", "price": "target"})
        .split(test_size=0.25, random_state=0)
    )


def test_catalog_inventory_includes_group_disparity() -> None:
    assert len(CONCEPT_NOTES) == EXPECTED_CATALOG_COUNT
    assert catalog_concept_count() == EXPECTED_CATALOG_COUNT
    assert "group-disparity" in curriculum_slugs()


def test_curriculum_covers_redesign_gaps_and_full_catalog() -> None:
    slugs = curriculum_slugs()
    assert REDESIGN_SLUGS.issubset(slugs)
    assert GAP_SLUGS.issubset(slugs)
    assert set(CONCEPT_NOTES).issubset(slugs)
    assert len(readiness_slugs()) >= 67 + len(GAP_SLUGS)
    assert len(all_lessons()) == len(slugs)
    # Union of redesign spine + full catalog (no thin extended tier).
    assert len(slugs) >= EXPECTED_CATALOG_COUNT
    assert len(slugs) == EXPECTED_CATALOG_COUNT + len(slugs - set(CONCEPT_NOTES))


def test_academy_payload_covers_catalog_at_full_depth() -> None:
    report = _classification_session().eda(include_plots=False, show=False).to_dict()
    academy = build_academy_payload(report)

    assert academy["catalog_count"] == EXPECTED_CATALOG_COUNT
    assert academy["catalog_covered"] == EXPECTED_CATALOG_COUNT
    assert academy["concept_count"] >= EXPECTED_CATALOG_COUNT
    assert academy["curriculum_count"] == academy["concept_count"]
    assert academy["extended_count"] == 0
    assert academy["adaptivity"]["target"] == "y"
    assert academy["adaptivity"]["task"] == "classification"
    assert academy["stages"]

    by_slug = {c["slug"]: c for c in academy["concepts"]}
    # Every CONCEPT_NOTES key is a first-class curriculum lesson.
    for key in CONCEPT_NOTES:
        item = by_slug[key]
        assert item["curriculum"] is True
        assert item.get("catalog") is True
        sections = item["sections"]
        for section_key in REQUIRED_SECTION_KEYS:
            assert section_key in sections
        assert sections["what_it_means"]
        assert sections["technical_depth"]
        case = CONCEPT_NOTES[key].worked_example_pattern
        assert case
        assert item["worked_example_pattern"] == list(case)
        assert case[0] in item["search"]
        assert item["concept_link"] == {"key": key, "title": CONCEPT_NOTES[key].title, "related": False}
        assert "On this session: n=" not in sections["calculation"]["walkthrough"]
        code = sections["worked_example"]["code"]
        assert code.strip()
        assert "TODO" not in code
        assert "buildml" in code
        assert static_check(code)["status"] == "static-pass", (key, static_check(code))
        assert "Pass your own DataFrame or CSV path" not in " ".join(sections["worked_example"]["what_to_change"])
        assert sections["how_to_read"]
        assert sections["decide"]
        assert "extended" not in (item.get("tags") or [])


def test_related_notes_keep_their_own_titles_and_the_lesson_keeps_its_own_case() -> None:
    academy = build_academy_payload({})
    entries = {item["slug"]: item for item in academy["concepts"]}
    related = [item for item in entries.values() if item["concept_link"] and item["concept_link"]["related"]]
    assert len(related) == 56
    cases = set()
    for item in related:
        link = item["concept_link"]
        note = CONCEPT_NOTES[link["key"]]
        assert link["title"] == note.title
        assert link["key"] != item["slug"]
        case = tuple(item["worked_example_pattern"])
        assert case and case != note.worked_example_pattern
        cases.add(case)
    assert len(cases) == len(related)
    assert entries["duplicate-records"]["concept_link"]["key"] == "diagnostic-uncertainty"
    assert "order ID and item ID" in entries["duplicate-records"]["worked_example_pattern"][0]


def test_classroom_counts_follow_full_target_scope_in_a_sampled_report() -> None:
    report = {
        "overview": {"n_rows": 150_000, "analysis_rows": 4_000, "columns": ["target"]},
        "target": {
            "column": "target",
            "class_scope_rows": 150_000,
            "summary": {"type": "classification_target", "class_counts": {"a": 146_000, "b": 3_990}},
        },
    }
    entries = {item["slug"]: item for item in build_academy_payload(report)["concepts"]}
    for key in ("target-definition", "class-imbalance", "stratification", "sample-size-and-power"):
        text = entries[key]["sections"]["calculation"]["walkthrough"]
        assert "149,990 labelled rows out of 150,000 rows checked in the full report" in text, (key, text)
        assert "4,000" not in text
    assert "3,990 observations" in entries["sample-size-and-power"]["sections"]["calculation"]["walkthrough"]


def test_academy_payload_richness_and_real_session_api() -> None:
    report = _classification_session().eda(include_plots=False, show=False).to_dict()
    academy = build_academy_payload(report)

    missing = next(c for c in academy["concepts"] if c["slug"] == "missing-data")
    sections = missing["sections"]
    assert sections["what_it_means"]
    assert sections["calculation"]["walkthrough"]
    assert "completeness" in sections["calculation"]["walkthrough"].lower() or "%" in sections[
        "calculation"
    ]["walkthrough"]
    code = sections["worked_example"]["code"]
    assert "Session.ingest" in code or "session =" in code
    assert "session.split" in code or ".split(" in code
    assert "impute" in code
    example_state = {}
    exec(compile(code, "<missing-data lesson>", "exec"), example_state)
    assert example_state["frame"]["measurement"].isna().any()
    assert not example_state["session"].to_pandas()["measurement"].isna().any()
    assert sections["worked_example"]["what_to_change"]
    assert sections["evidence"]["session"]
    assert "y" in sections["evidence"]["session"] or "missing" in sections["evidence"]["session"].lower()

    blob = " ".join(
        [
            missing["session"],
            missing["example"],
            missing.get("calculation") or "",
            " ".join(missing.get("prose") or []),
        ]
    ).lower()
    for forbidden in DEMO_HARDCODE_FORBIDDEN:
        assert forbidden not in blob


def test_academy_adapts_classification_vs_regression() -> None:
    class_report = _classification_session().eda(include_plots=False, show=False).to_dict()
    reg_report = _regression_session().eda(include_plots=False, show=False).to_dict()
    class_academy = build_academy_payload(class_report)
    reg_academy = build_academy_payload(reg_report)

    assert class_academy["adaptivity"]["task"] == "classification"
    assert reg_academy["adaptivity"]["task"] == "regression"
    assert class_academy["adaptivity"]["target"] == "y"
    assert reg_academy["adaptivity"]["target"] == "price"

    class_imb = next(c for c in class_academy["concepts"] if c["slug"] == "class-imbalance")
    reg_imb = next(c for c in reg_academy["concepts"] if c["slug"] == "class-imbalance")
    assert "classification" in class_imb["session"].lower() or "%" in class_imb["session"]
    assert "not a classification" in reg_imb["session"].lower() or "regression" in reg_imb[
        "session"
    ].lower() or "n/a" in reg_imb["session"].lower()

    roles = next(c for c in class_academy["concepts"] if c["slug"] == "column-roles")
    assert '"outcome": "target"' in roles["example"]
    assert "not your uploaded rows" in roles["example"]
    reg_roles = next(c for c in reg_academy["concepts"] if c["slug"] == "column-roles")
    assert '"outcome": "target"' in reg_roles["example"]
    assert "not your uploaded rows" in reg_roles["example"]


def test_academy_lessons_have_no_todo_stubs() -> None:
    report = _classification_session().eda(include_plots=False, show=False).to_dict()
    academy = build_academy_payload(report)
    thin_markers = (
        "Extended reference — not part of the core EDA readiness path",
        "extended library",
    )
    for item in academy["concepts"]:
        code = item["sections"]["worked_example"]["code"]
        assert code.strip()
        assert "TODO" not in code
        assert "pass  #" not in code
        assert item["sections"]["what_it_means"]
        session = item["sections"]["evidence"]["session"]
        for marker in thin_markers:
            assert marker not in session


def test_academy_view_module_wired() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "buildml" / "dashboard" / "static" / "js"
    app_js = (root / "app.js").read_text(encoding="utf-8")
    view_js = (root / "academy_view.js").read_text(encoding="utf-8")
    assert 'from "./academy_view.js"' in app_js
    assert "export async function renderAcademy" in view_js
    assert 'from "./learn_ui.js"' in view_js
    assert "wireLearnUi" in view_js
    assert "equationList" in view_js
    assert "codeBlock" in view_js
    assert "What it means" in view_js
    assert "Open lesson" in view_js
    assert "extended library" not in view_js.lower()
    assert 'data-academy-mode' in view_js
    assert "catalog" in view_js

def test_primary_equations_explain_inputs_in_lessons_and_notes() -> None:
    from buildml.dashboard.academy_curriculum.equations import LESSON_EQUATIONS, note_notation
    from buildml.explain.concepts import CONCEPT_NOTES

    payload = build_academy_payload({})
    equations = [equation for lesson in LESSON_EQUATIONS.values() for equation in lesson]
    for key in CONCEPT_NOTES:
        notation = note_notation(key)
        if notation:
            equations.extend(notation["equations"])
    assert equations and all(equation["terms"] for equation in equations)
    assert all(term and definition for equation in equations for term, definition in equation["terms"])

    lesson = next(item for item in payload["concepts"] if item["slug"] == "outlier-screens")
    first = lesson["sections"]["calculation"]["equations"][0]
    assert "25th percentile" in dict(first["terms"])["Q₁"]
    note = note_notation("outlier-handling")
    assert note is not None
    _, fences, zscore = note["equations"]
    assert "1.5" in dict(fences["terms"])["k"]
    assert "training mean" in dict(zscore["terms"])["μ̂"]
    assert "number of values" in dict(zscore["terms"])["σ̂"]
    assert "defaults to 3" in dict(zscore["terms"])["τ"]


def test_worked_teaching_guides_have_runnable_examples_and_equations(capsys) -> None:
    from buildml.dashboard.academy_curriculum import all_lessons
    from buildml.dashboard.academy_curriculum.equations import LESSON_EQUATIONS

    academy = build_academy_payload({})
    items = {entry["slug"]: entry for entry in academy["concepts"]}
    assert not {
        lesson.slug for lesson in all_lessons()
        if lesson.formula and lesson.slug not in LESSON_EQUATIONS
    }

    # Expected values come from the tables in the lessons.
    expected = {
        "missing-data": ("12.0", "[30.0, 12.0]"),
        "duplicate-records": ("Exact copies: 1", "Extra rows by key: 2"),
        "correlation": ("1.0",),
        "variance-inflation": ("10.00", "3.16"),
        "cross-validation": ("68.9%", "84.0%"),
        "outlier-screens": ("30.0 True",),
        "sample-size-and-power": ("2 positives: 50", "20 positives: 5", "200 positives: 0.5"),
        "calibration": ("20 percentage points",),
        "class-imbalance": ("Recall: 80%", "Precision: 40%"),
        "confusion-matrix": ("Precision 0.60", "recall 0.80"),
        "thresholds-and-costs": ("A 30", "B 28"),
        "group-disparity": ("Rate gap 0.04", "Rate ratio 0.90"),
        "join-integrity": ("4 orders, 6 joined rows",),
        "data-splitting": ("C: 77 train, 23 test",),
        "leakage": ("Training median: 12", "Pooled median: 13"),
        "mi-vs-correlation": ("Pearson: 0.00", "MI: 1.52 bits"),
        "missingness-mechanisms": ("Morning: 10%", "Afternoon: 30%"),
        "constant-and-near-constant": ("Gear flag: 96%", "Sensor: 96%"),
        "feature-scaling": ("3.0",),
        "dataset-drift": ("Means: 0, 0", "KS distance: 0.20"),
        "target-encoding": ("Smoothed rate: 27.3%",),
        "residual-diagnostics": ("Overall: 0", "North: 2, South: -2", "RMSE: 2"),
    }
    from buildml.dashboard.academy import REVIEWED_LESSONS

    assert expected.keys().isdisjoint(REVIEWED_LESSONS)
    assert {key for key, item in items.items() if item["sections"].get("guide")} == expected.keys() | REVIEWED_LESSONS.keys()
    for key, output in expected.items():
        item = items[key]
        guide = item["sections"]["guide"]
        assert all(len(record) == len(guide["columns"]) for record in guide["rows"]), key
        assert guide["case_title"] in item["search"]
        assert item["sections"]["calculation"]["equations"], key
        step_equations = item["sections"]["calculation"]["steps"]
        assert 0 < len(step_equations) <= len(guide["walkthrough"]), key
        assert any(step_equations), key
        code = item["sections"]["worked_example"]["quick_code"]
        exec(compile(code, key, "exec"), {})
        actual = capsys.readouterr().out
        assert all(value in actual for value in output), (key, actual)


def test_framing_and_quality_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.framing_guides import FRAMING_LESSONS
    from buildml.dashboard.academy_curriculum.quality_guides import QUALITY_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    assert all(item["sections"]["guide"] for item in items.values() if item["stage"] in (0, 1))

    expected = {
        "population-and-sampling-frame": ("Coverage: 80%", "Response: 50%", "respondents: 75%"),
        "problem-framing": ("Current: 20%", "Model: 35%"),
        "provenance-and-lineage": ("Same content: False", "Rows removed: 6"),
        "sensitive-attributes": ("A: 40%", "B: 30%", "Audit coverage: 90%"),
        "target-definition": ("A positive", "B negative", "C unresolved", "D positive"),
        "unit-of-analysis": ("Visits: 30.0%", "Customers: 66.7%"),
        "dry-run-plans": ("Available: False", "Has a blocked reason: True"),
        "engine-choice": ("127 columns: 152.4 MB", "7 columns: 8.4 MB"),
        "feature-schema": ("Pressure in kPa: 110.0", "Missing: ['recent_faults']"),
        "explain-learning-levels": ("Cross-validation fits a fresh model", "cv_strategy", "Prerequisites:"),
        "column-roles": ("Inputs: ['vibration']",),
        "cross-field-consistency": ("Failed: 1/2", "Unresolved: 1"),
        "datetime-parsing": ("Elapsed: 60 minutes",),
        "dtypes-and-storage": ("Text keys: 2", "Numeric keys: 1"),
        "measurement-units-and-ranges": ("10 Celsius, alert False", "20 Celsius, alert True"),
        "categorical-encoding": ("'x0_email', 'x0_phone'", "[[1.0, 0.0], [0.0, 0.0]]"),
        "high-cardinality": ("Columns: 8016", "Dense MB: 641.3"),
        "nested-and-multivalued": ("Memberships: 1/4", "Orders: 1/3"),
        "precision-and-heaping": ("Form: 4/4", "Device: 2/4"),
        "text-hygiene": ("Raw: 3", "Cleaned: 2"),
        "anomaly-eda-boundary": ("Frozen: 35, flags 3", "Pooled: 55.5, flags 0"),
        "custom-transforms": ("Stored center: 15", "Transformed: [15, 25]"),
        "feature-binning": ("14 short", "15 medium", "29 medium", "30 long", "65 long"),
        "encoding-imputation-scaling": ("Transformed: 3.67",),
        "normality-screens": ("A: mean 0, zeros 1", "B: mean 0, zeros 3"),
        "outlier-handling": ("Keep: 40.5", "Cap: 20.5", "Drop: 14"),
        "text-features": ("'alarm', 'pump', 'seal'", "[[0, 1, 0], [0, 0, 0]]"),
    }
    assert FRAMING_LESSONS.keys().isdisjoint(QUALITY_LESSONS)
    assert expected.keys() == FRAMING_LESSONS.keys() | QUALITY_LESSONS.keys()
    _assert_worked_case_examples(items, expected, capsys)


def test_validation_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.validation_guides import VALIDATION_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    assert all(item["sections"]["guide"] for item in items.values() if item["stage"] == 3)
    expected = {
        "batch-leakage": ("Unexpected IDs: []", "Unexpected IDs: [6, 7]"),
        "diagnostic-uncertainty": ("All: 2.0%", "Without A: 0.5%"),
        "evaluation-partitions": ("Chosen: B", "Validation: 80%", "Test: 55%"),
        "group-structure": ("Shared devices: ['B', 'C']", "Shared devices: []"),
        "multiple-comparisons": ("Flagged: [0.004, 0.02]",),
        "nested-validation": ("Outer accuracy: 21/30 = 70%",),
        "pipeline-order": ("A 1 None", "A 2 4", "A 3 6", "B 1 None", "B 2 11"),
        "shift-taxonomy": ("Later mix: 32 faults, 32%",),
        "stratification": ("Test positives: 1/20",),
        "temporal-structure": ("1 8 train", "4 11 window open", "12 19 future evaluation"),
        "reproducibility": ("Holdout IDs: ['A', 'C']", "Holdout IDs: ['D', 'B']"),
        "checkpoint-integrity": ("Full split: True", "Data-only split: False"),
        "operation-history": ("Preview kept count: True", "Split is recorded: True"),
        "leakage-boundary": ("Training choice: A", "Pooled choice: B"),
    }
    assert expected.keys() == VALIDATION_LESSONS.keys()
    _assert_worked_case_examples(items, expected, capsys)

def test_relationship_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.relationship_guides import RELATIONSHIP_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    assert all(item["sections"]["guide"] for item in items.values() if item["stage"] == 2)
    expected = {
        "categorical-association": ("Chi-square: 9.52", "Cramer's V: 0.218"),
        "confounding-and-subgroups": ("A: pooled 45%, equal mix 65%", "B: pooled 75%, equal mix 55%"),
        "derived-and-redundant-columns": ("Mismatches: []", "Unit prices recoverable: 2"),
        "dimensionality-reduction": ("1 retained: 87.8%", "2 retained: 97.6%"),
        "feature-selection": ("Existing: 480 units", "Plus sensor: 640 units"),
        "interaction-effects": ("Standard [6, 8]", "Assisted [4, 10]"),
        "mutual-information": ("Mutual information: 0.278 bits",),
        "non-linearity-and-binning": ("['20%', '20%', '60%']", "Change: 40 percentage points"),
        "skew-and-transforms": ("[0, 1, 2, 4]",),
        "sparsity-and-dimensionality": ("Dense bytes: 80000000", "CSR bytes: 200004", "Density: 0.15%"),
        "time-feature-engineering": ("Readings used: [4, 6]", "Mean: 5"),
        "univariate-distributions": ("Observed 5, mean 7.2, median 5", "IQR: 4"),
        "causal-assumptions": ("A observed difference: 50 points", "B no untreated comparison"),
        "cluster-validity-not-truth": ("Point 0: 0.60",),
        "causal-eda-boundary": ("New process change: -6", "Unchanged process change: -6", "Difference between changes: 0"),
        "feature-importance": ("Vibration: 0.18", "Pressure: 0.02"),
        "cluster-kmeans-vs-density": ("K-means group sizes: [1, 6]", "DBSCAN noise: 1"),
        "pca-cluster-integration": ("Score: 1.41", "Assigned: Upper"),
        "principal-components": ("First component: 100%", "Opposite loading signs: True"),
        "unsupervised-bundle-boundary": ("['cluster_plan.joblib', 'meta.json']",),
        "unsupervised-train-fit-holdout-assign": ("3: center 1, distance 2", "7: center 9, distance 2", "20: center 9, distance 11"),
    }
    assert expected.keys() == RELATIONSHIP_LESSONS.keys()
    _assert_worked_case_examples(items, expected, capsys)


def _assert_worked_case_examples(items, expected, capsys) -> None:
    for key, output in expected.items():
        item = items[key]
        sections = item["sections"]
        guide = sections["guide"]
        assert guide["case_title"] in item["search"]
        assert all(len(record) == len(guide["columns"]) for record in guide["rows"]), key
        assert len(sections["calculation"]["steps"]) <= len(guide["walkthrough"]), key
        code = sections["worked_example"]["quick_code"]
        exec(compile(code, key, "exec"), {})
        actual = capsys.readouterr().out
        assert all(value in actual for value in output), (key, actual)


def test_interpretation_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.interpretation_guides import INTERPRETATION_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    assert all(item["sections"]["guide"] for item in items.values() if item["stage"] == 5)
    expected = {
        "causal-caution": ("Observed gap: 25 percentage points",),
        "effect-shapes": ("Average curve: 35 37.5", "Profile changes: [20, -15]"),
        "feature-importance-methods": ("Shuffle: 0.16", "Refit: 0.01"),
        "handoff-and-monitoring": ("Reference: 1%, review False", "Current: 8%, review True"),
        "learning-curves-and-capacity": ("100: 28", "500: 15", "2000: 7"),
        "train-serve-parity": ("Saved transform: -1", "Serving fallback: 0"),
        "causal-aipw": ("Score: 0.90", "Score: 0.70"),
        "causal-ate-backdoor": ("Standardized: 16%", "Pooled: 30%"),
        "causal-bundle-boundary": ("['causal_plan.joblib', 'meta.json']",),
        "causal-dowhy": ("Declared common causes: ['baseline_load']",),
        "causal-econml": ("Weighted effect: 3.2 minutes",),
        "causal-ipw": ("['4.00', '1.33', '0.00', '-4.00']", "Mean score: 0.333"),
        "causal-t-learner": ("Contrasts: ['0.25', '0.04']", "Average: 0.124"),
    }
    assert expected.keys() == INTERPRETATION_LESSONS.keys()
    _assert_worked_case_examples(items, expected, capsys)



def test_evaluation_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.evaluation_guides import EVALUATION_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    assert all(items[key]["stage"] == 4 for key in EVALUATION_LESSONS)
    expected = {
        "baselines": ("Baseline: 1.00", "Model: 2.33"),
        "early-stopping-partition": ("Best epoch: 3", "Stop epoch: 5"),
        "metric-selection": ("80.0%, queue 21, fits False", "66.7%, queue 15, fits True"),
        "model-selection": ("Best feasible: B", "Score gap: 0.006"),
        "multiclass-and-averaging": ("Macro recall: 56.7%", "Micro recall: 82%"),
        "overfitting": ("Depth 3: 3 percentage points", "Unrestricted: 27 percentage points"),
        "ranking-curves": ("Precision: 66.7%", "Recall: 66.7%", "AP: 0.756"),
        "slice-evaluation": ("A: 97.8%", "B: 70.0%", "All: 95.0%"),
        "target-distribution": ("Median: MAE 18.0, MSE 1620", "Mean: MAE 28.8, MSE 1296"),
        "uncertainty-intervals": ("Coverage: 80%", "Mean width: 4"),
        "thresholds": ("0.60: 2 faults, 2 false alerts", "0.50: 3 faults, 2 false alerts"),
        "training-curves": ("Earlier: accuracy 75%, log loss 0.46", "Later: accuracy 75%, log loss 1.29"),
        "probability-calibration": (
            "Predicted 20%, observed 40%",
            "Predicted 80%, observed 60%",
            "Overall observed: 50%",
        ),
        "decision-cost-matrix": ("Inspect: 2.70", "Choose: Inspect"),
        "decision-operating-point": ("A: net -2, alerts 10", "B: net -14, alerts 16"),
        "decision-allocation": ("Chosen: ['B', 'C']", "Benefit: 11"),
        "probabilistic-split-conformal": ("Rank: 8, cutoff: 1.1", "Interval: 8.9 to 11.1"),
        "decision-bundle-boundary": ("0.70: ['B', 'C']", "0.72: ['C']"),
    }
    assert expected.keys() == EVALUATION_LESSONS.keys()
    _assert_worked_case_examples(items, expected, capsys)



def test_anomaly_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.anomaly_guides import ANOMALY_LESSONS
    from buildml.dashboard.academy_curriculum.anomaly_method_guides import ANOMALY_METHOD_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "anomaly-train-fit-holdout-score": ("Frozen scores: [1, 8]", "Refit scores: [3.5, 3.5]"),
        "anomaly-threshold-alert-rate": ("Reference: 2 alerts (40%)", "Next: 3 alerts (60%)"),
        "anomaly-novelty-vs-unsupervised": ("Unsupervised: 100", "Novelty: 60"),
        "anomaly-imbalance-metrics": ("Accuracy: 98.2%", "Precision: 30%", "Recall: 60%"),
        "anomaly-bundle-boundary": ("Same threshold: True", "Same scores: True", "Same flags: True"),
        "anomaly-isolation-forest": ("Farther reading scores higher: True",),
        "anomaly-lof": ("Quiet: 1.10", "Edge: 3.00"),
        "anomaly-one-class-svm": ("A: alert False", "B: alert True", "C: alert True"),
        "anomaly-pyod-hbos-copod-ecod": ("Both individual values seen: True", "Pair seen: False", "New gap: 6"),
        "anomaly-autoencoder": ("A: score 0.010", "B: score 0.505"),
    }
    assert expected.keys() == ANOMALY_LESSONS.keys() | ANOMALY_METHOD_LESSONS.keys()
    assert all(items[key]["stage"] == 4 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_ensemble_and_probabilistic_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.ensemble_guides import ENSEMBLE_LESSONS
    from buildml.dashboard.academy_curriculum.probabilistic_guides import PROBABILISTIC_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    assert all(item["sections"]["guide"] for item in items.values() if item["stage"] == 4)
    expected = {
        "ensemble-voting-vs-single-tree": ("Hard vote for fault: True", "Soft fault score: 0.377", "Soft vote for fault: False"),
        "ensemble-stacking-oof": ("Rows scored once: [1, 2, 3, 4, 5, 6]",),
        "ensemble-blending-holdout": ("Initial base fit: 80", "Blender fit: 20", "Final evaluation: 20"),
        "ensemble-bundle-boundary": ("Same predictions: True", "Held-out rows: 10"),
        "probabilistic-uncertainty": ("A: 2.3%", "B: 30.9%"),
        "probabilistic-bayesian-ridge": ("Common: 8.04 to 11.96", "Rare: 2.16 to 17.84"),
        "probabilistic-gaussian-process": ("Distance 1: correlation 0.607, std 0.795", "Distance 3: correlation 0.011, std 1.000"),
        "probabilistic-mapie": ("Split: 2/3 covered, mean width 4.00", "Fold: 2/3 covered, mean width 1.67"),
        "probabilistic-ngboost": ("Scale 0.5: NLL 8.23", "Scale 3: NLL 2.24"),
        "probabilistic-bundle-boundary": ("Same point: True", "Same interval: False", "Widths: 4 2"),
    }
    assert expected.keys() == ENSEMBLE_LESSONS.keys() | PROBABILISTIC_LESSONS.keys()
    _assert_worked_case_examples(items, expected, capsys)



def test_forecast_and_timeseries_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.forecast_guides import FORECAST_LESSONS
    from buildml.dashboard.academy_curriculum.forecast_model_guides import FORECAST_MODEL_LESSONS
    from buildml.dashboard.academy_curriculum.timeseries_guides import TIMESERIES_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "forecast-temporal-leakage": ("Eligible: ['Tuesday final', 'Wednesday preliminary', 'Thursday schedule']",),
        "forecast-lag-features": ("Wed [14, 10, 12]", "Thu [12, 14, 17]"),
        "forecast-horizon-generate": ("['2024-01-05', '2024-01-06'] [13, 13]", "['2024-01-07', '2024-01-08'] [21, 21]"),
        "forecast-eval-protocols": ("Fixed: 6.33", "Rolling: 4.00"),
        "forecast-metric-limits": ("MAE: 1.33", "MAPE on 2 nonzero actuals: 55%"),
        "forecast-classical-ets-arima": ("Seasonal naive: 1.33", "ETS: 1.00", "ARIMA: 1.67"),
        "forecast-univariate-vs-exog": ("Friday approved: 115", "Saturday runs: 115", "Saturday cancelled: 100"),
        "forecast-bundle-boundary": ("Same predictions: True", "Same origin: True", "Daily calendar: ['2024-01-17', '2024-01-18']"),
        "ts-decomposition": ("Saturday: remainder 2", "Tuesday: remainder 10"),
        "ts-stationarity-diagnostics": ("Level: unit root rejected False, stationarity rejected True", "First difference: unit root rejected True, stationarity rejected True"),
        "ts-changepoint-detection": ("One segment: 154", "Penalized split: 54"),
        "ts-analysis-before-forecast": ("Trailing at Wednesday: 22.0", "Centred at Wednesday: 28.7"),
    }
    assert expected.keys() == FORECAST_LESSONS.keys() | FORECAST_MODEL_LESSONS.keys() | TIMESERIES_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_partial_label_and_representation_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.active_learning_guides import ACTIVE_LEARNING_LESSONS
    from buildml.dashboard.academy_curriculum.selfsupervised_guides import SELF_SUPERVISED_LESSONS
    from buildml.dashboard.academy_curriculum.semisupervised_guides import SEMI_SUPERVISED_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "activelearning-train-pool": ("Selected positions: [4, 6]",),
        "activelearning-human-labels": ("Accepted: {18: 'scratch', 53: 'clear'}", "Pending: [42]"),
        "activelearning-uncertainty": ("Least confidence: ['A', 'B']", "One per item: ['A', 'C']"),
        "activelearning-bundle-boundary": ("Original queried ID: M-11", "ID after sorting: M-23"),
        "semisupervised-label-missingness": ("Among verified: 25%", "After unsupported fill: 15%"),
        "semisupervised-train-only-fit": ("Training graph: 100", "Verified test support: 20"),
        "semisupervised-vs-novelty": ("Novelty reference: 80", "Semi-supervised train: 120"),
        "semisupervised-bundle-boundary": ("Restored classes: ['clear', 'inspect']",),
        "semisupervised-ssl-pipeline": ("Encoder training: 100", "Labelled-only head: 30", "Semi-supervised unknown labels: 70"),
        "ssl-pretext-then-head": ("Gain with encoder B: 12 percentage points",),
        "ssl-masked-tabular": ("Whole vector: 0.417", "Masked feature only: 1.000"),
        "ssl-vs-backbone-transfer": ("Table pretext: updates representation True", "Frozen image transfer: updates representation False"),
        "ssl-bundle-boundary": ("Reference: score 0.4, flag False", "Swapped: score 1.6, flag True"),
    }
    assert expected.keys() == ACTIVE_LEARNING_LESSONS.keys() | SELF_SUPERVISED_LESSONS.keys() | SEMI_SUPERVISED_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_online_and_multitask_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.multitask_guides import MULTITASK_LESSONS
    from buildml.dashboard.academy_curriculum.online_guides import ONLINE_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "online-partial-fit": ("Seen: 70", "Unseen: 50", "Next position: 70"),
        "online-class-discovery": ("Known classes: ['clear', 'fault']", "Second update accepted"),
        "online-drift-disclose": ("Usage: shift 60%, flag True", "Temperature: shift 20%, flag False"),
        "online-river-streaming": ("Error stream: [0, 1, 0]", "Error count: 1"),
        "online-torch-continual": ("Plain update: 18 points lost", "Replay: 6 points lost"),
        "online-bundle-boundary": ("Seen before save: 24", "Seen after resuming: 32", "Resumed positions: [24, 25, 26, 27, 28, 29, 30, 31]"),
        "multitask-multi-output": ("Delay MAE change: -0.2 days", "Cost MAE change: +10 pounds"),
        "multitask-chain": ("At inference: 0.30", "With the recorded label: 0.70"),
        "multitask-target-roles": ("feature ['age', 'temperature']", "target ['alarms_7d', 'alarms_30d']"),
        "multitask-bundle-boundary": ("Target names: ['contact', 'replace']", "Same named predictions: True"),
    }
    assert expected.keys() == MULTITASK_LESSONS.keys() | ONLINE_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_ai_and_retrieval_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.ai_boundary_guides import AI_BOUNDARY_LESSONS
    from buildml.dashboard.academy_curriculum.cbr_guides import CBR_LESSONS
    from buildml.dashboard.academy_curriculum.rag_guides import RAG_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "ai-egress-privacy": ("schema_only ('payment',) sample rows: 0", "stats_only ('payment',) sample rows: 0", "Maximum: 90.0"),
        "ai-tool-trust": ("describe_dataset read only: True policy: auto", "set_roles read only: False policy: confirm"),
        "ai-prompt-injection": ("[UNTRUSTED DATA FROM DATASET]", "The delivery arrived after the scheduled time."),
        "rag-eval-contamination": ("Indexed sources: ['manual']",),
        "rag-chunk-index-boundary": ("Top source: manual",),
        "rag-retrieval-metrics": ("Unique docs: ['A', 'B']", "Recall: 0.50", "Reciprocal rank: 0.50"),
        "cbr-case-memory": ("A: raw 150.00, scaled 1.80", "B: raw 20.40, scaled 4.00"),
        "cbr-retrieve-reuse": ("Majority: A", "Distance vote: B"),
        "cbr-vs-rag": ("Expected duration -> held-out numeric error", "Required procedure -> answer support in the current manual"),
        "cbr-bundle-boundary": ("Neighbour replay matches: True", "Neighbours: 2"),
    }
    assert expected.keys() == AI_BOUNDARY_LESSONS.keys() | CBR_LESSONS.keys() | RAG_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_ranking_and_recommender_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.ranker_workflow_guides import RANKER_WORKFLOW_LESSONS
    from buildml.dashboard.academy_curriculum.ranking_guides import RANKING_LESSONS
    from buildml.dashboard.academy_curriculum.recommender_guides import RECOMMENDER_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "ltr-tabular-ranking": ("Row split overlap: ['checklist', 'stock']", "Group split overlap: []"),
        "ltr-pointwise": ("A: MSE 0.2601, top grade 2", "B: MSE 1.0000, top grade 3"),
        "ltr-pairwise": ("A over B: [3, 1]", "A over C: [1, 2]"),
        "ltr-industry-rankers": ("First group size 3: all groups pure True", "First group size 2: all groups pure False"),
        "ltr-ranking-metrics": ("Displayed: nDCG 0.710, reciprocal rank 1.000", "Ideal: nDCG 1.000, reciprocal rank 1.000"),
        "ltr-bundle-boundary": ("Held-out queries: 2", "Same lists: True", "Same scores: True"),
        "recommender-collaborative-filtering": ("Similarity: 0.50",),
        "recommender-content-based": ("Content profile: [0.75, 0.25]",),
        "recommender-cold-start": ("Warm scoring: ['Ada']", "Excluded interactions: 2"),
        "recommender-ranking-metrics": ("First: precision 0.667, recall 0.667, AP 0.389", "Second: precision 0.667, recall 0.667, AP 0.556"),
        "recommender-industry-backends": ("Known positive events: 3", "Unobserved pairs: [('U1', 'C'), ('U2', 'A'), ('U2', 'C')]"),
        "recommender-bundle-boundary": ("Exclude seen: ['B', 'C']", "Allow seen: ['A', 'B']"),
    }
    assert expected.keys() == RANKER_WORKFLOW_LESSONS.keys() | RANKING_LESSONS.keys() | RECOMMENDER_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_graph_and_knowledge_graph_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.graph_guides import GRAPH_LESSONS
    from buildml.dashboard.academy_curriculum.knowledge_graph_guides import KNOWLEDGE_GRAPH_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "graph-data-model": ("Unknown endpoints: ['D']", "Isolated nodes: ['C']"),
        "graph-inductive-transductive": ("Fit edges: [('A', 'B')]", "Scoring edges: [('A', 'B'), ('B', 'C')]"),
        "graph-classical-features": ("Train: degree(A) 1", "Full: degree(A) 2"),
        "graph-gcn": ("Middle aggregate: 1.633",),
        "graph-pyg": ("Mean: 5.0", "Weighted: 3.5"),
        "graph-bundle-boundary": ("Same sorted labels: True", "Changed nodes: ['A', 'B']"),
        "kg-triples": ("Authors of Book A: ['Author X']", "Direct book-city edge: False"),
        "kg-transe-distmult": ("1 -> 3: TransE 0, DistMult 6", "3 -> 1: TransE -4, DistMult 6"),
        "kg-link-prediction": ("Raw: rank 3, reciprocal 0.333", "Filtered: rank 2, reciprocal 0.500"),
        "kg-symbolic-query": ("Path: Book A -> Author X -> City Y", "Hop count: 2"),
        "kg-bundle-boundary": ("Path restored: True",),
    }
    assert expected.keys() == GRAPH_LESSONS.keys() | KNOWLEDGE_GRAPH_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_synthetic_and_automl_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.automl_guides import AUTOML_LESSONS
    from buildml.dashboard.academy_curriculum.synthetic_guides import SYNTHETIC_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "synthetic-train-only-generator": ("Sampled types: ['A', 'B']", "Uses holdout-only types: False"),
        "synthetic-vs-resample": ("Fault rows: 6", "Observed fault cases: 2"),
        "synthetic-fidelity-vs-tstr": ("Column totals match: True", "Synthetic rule correct on real: 0"),
        "synthetic-merge-provenance": ("After merge: {'train': 1200, 'validation': 100, 'test': 100}", "Synthetic share of train: 16.7%"),
        "synthetic-privacy-limits": ("Exact matches: 1",),
        "synthetic-bundle-boundary": ("Same seeded sample: True", "Sample rows: 6"),
        "automl-beyond-hpo": ("Fixed recipe: 2", "Full grid: 8"),
        "automl-recipe-strategy-search": ("Fold-local median: 12", "Including validation: 13.0"),
        "automl-selection-honesty": ("Inner selection score: 0.86", "Outer procedure estimate: 0.76"),
        "automl-industry-backends": ("Shared test order: ['Native', 'Adapter']", "Observed gap: 0.01"),
        "automl-bundle-boundary": ("Same selected predictions: True", "Held-out rows: 10"),
    }
    assert expected.keys() == AUTOML_LESSONS.keys() | SYNTHETIC_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)



def test_text_lessons_use_their_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.nlp_corpus_guides import NLP_CORPUS_LESSONS
    from buildml.dashboard.academy_curriculum.nlp_representation_guides import (
        NLP_REPRESENTATION_LESSONS,
    )

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "nlp-text-normalization": ("Keep ['not', 'helpful']", "Remove ['helpful']"),
        "nlp-document-representation": ("Same unigram counts: True", "Same bigrams: False"),
        "nlp-token-attribution": ("Unused refund contribution: 0", "Decision score: 0.20"),
        "nlp-corpus-contamination": ("Repeated groups: {'payment posted twice': 2}",),
        "nlp-vs-rag": ("Routing: intent label", "Policy lookup: cited passage"),
        "nlp-bundle-boundary": ("Same decoded predictions: True", "Predictions: ['billing', 'delivery']"),
        "nlp-topic-models": ("Review order: ['A', 'B', 'C']", "Documents above .7: ['A']"),
        "nlp-keyphrases-vs-topics": ("delivery: 3 documents", "postcode validation: 1 document"),
        "nlp-lexicon-sentiment": ("good: positive, 1 matched", "not good: negative, 1 matched", "brindle sprocket offset: neutral, 0 matched"),
        "nlp-rule-vs-statistical-ner": ("Names: ['North Ridge Pump']", "Names: []"),
        "nlp-extractive-summarization": ("Summary: The pump is ready.", "Selected indices: (0,)", "Source sentences: 3"),
        "nlp-language-identification": ("Short: und", "Long: en"),
    }
    assert expected.keys() == NLP_CORPUS_LESSONS.keys() | NLP_REPRESENTATION_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)


def test_federated_and_meta_learning_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.federated_guides import FEDERATED_LESSONS
    from buildml.dashboard.academy_curriculum.metalearning_guides import METALEARNING_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "federated-simulation": ("Pooled: 82.7%", "Equal clients: 50%"),
        "federated-fedavg": ("Row-weighted: 0.14", "Equal clients: 0.05"),
        "federated-fedprox": ("Adjusted coefficient: 1.6", "Pull: 0.2"),
        "federated-flower-backend": ("Rows participating: 50", "A: 80%"),
        "federated-bundle-boundary": ("Same predictions: True", "Recorded rounds: 2"),
        "metalearning-episodic": ("Novel plants: [4, 5]", "Scored queries: 4"),
        "metalearning-prototypical": ("Nearest: Alert", "3.5", "2.5"),
        "metalearning-torch-prototypical": (
            "Stable original: 65 embedded: 1",
            "Alert original: 25 embedded: 25",
        ),
        "metalearning-warm-start": ("Retain parameters: False", "Same fitted coefficients: True"),
        "metalearning-maml": ("Task copy: 1.70", "Query loss: 0.49"),
        "metalearning-bundle-boundary": (
            "Matched per-task scores: True",
            "Matched novel tasks: True",
        ),
    }
    assert set(expected) == FEDERATED_LESSONS.keys() | METALEARNING_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)


def test_symbolic_and_topology_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.symbolic_guides import SYMBOLIC_LESSONS
    from buildml.dashboard.academy_curriculum.tda_guides import TDA_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "symbolic-rules": ("Actions: ['Wait', 'Review', 'Keep']",),
        "symbolic-induction": ("Learned cutoff: 5.0", "6.5 Inspect Routine"),
        "symbolic-traces": ("['Replacement', 'Damaged'] Action: Replace", "[] Action: Queue"),
        "neuro-symbolic-hybrid": ("Override rate: 33.3%",),
        "symbolic-bundle-boundary": ("Actions: ['Keep', 'Keep', 'Review']", "Matched trace IDs: True"),
        "tda-persistent-homology": ("Finite lifetimes: [2, 3]", "3 components: 1"),
        "tda-vectorization": ("3 [1, 0.5]",),
        "tda-supervised-head": ("Raw correct: 7 found: 2", "TDA correct: 7 found: 3"),
        "tda-giotto-backend": ("Lifetimes: [2, 0]",),
        "tda-extra-boundary": ("Native TDA available:", "Giotto available:"),
        "tda-bundle-boundary": ("[3, 1] score: 5", "[1, 3] score: -1"),
    }
    assert set(expected) == SYMBOLIC_LESSONS.keys() | TDA_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)


def test_reinforcement_and_imitation_worked_cases(capsys) -> None:
    from buildml.dashboard.academy_curriculum.imitation_guides import IMITATION_LESSONS
    from buildml.dashboard.academy_curriculum.rl_policy_guides import RL_POLICY_LESSONS
    from buildml.dashboard.academy_curriculum.rl_value_guides import RL_VALUE_LESSONS

    items = {item["slug"]: item for item in build_academy_payload({})["concepts"]}
    expected = {
        "rl-tabular-q-learning": ("target 6.4, updated 3.1", "target 1, updated 1.75"),
        "rl-sarsa-on-policy": ("Q-learning: 6.5", "SARSA: 2.9", "Expected SARSA: 5.78"),
        "rl-state-discretization": ("20 (2, 1)", "State cells: 8"),
        "rl-monte-carlo-returns": ("Returns: [2.0, 2.0, 4.0]",),
        "rl-n-step-td": ("Future value 8: target 5.5", "Future value 0: target 3.5"),
        "rl-actor-critic": ("Value target: 3.8", "Advantage: -1.2"),
        "rl-contextual-bandit": ("choice: A", "choice: B"),
        "rl-offline-metrics": ("Matched rows: 2", "IPS: 1.5"),
        "rl-gym-reinforce": ("Update weights: [-0.5, 0.5]",),
        "rl-sb3-industry": ("Baseline mean: 80 min: 20", "Candidate mean: 80 min: 75"),
        "rl-bundle-boundary": ("Matched actions: True", "Matched offline score: True"),
        "imitation-behavioral-cloning": ("10 steps: all match 59.9%",),
        "imitation-bundle-boundary": ("Actions: ['Reorder', 'Keep']", "Matched labels: True"),
    }
    assert set(expected) == IMITATION_LESSONS.keys() | RL_POLICY_LESSONS.keys() | RL_VALUE_LESSONS.keys()
    assert all(items[key]["stage"] == 6 for key in expected)
    _assert_worked_case_examples(items, expected, capsys)


def test_every_academy_card_has_a_worked_guide() -> None:
    lessons = build_academy_payload({})["concepts"]
    assert len({lesson["slug"] for lesson in lessons}) == len(lessons)
    for lesson in lessons:
        sections = lesson["sections"]
        assert sections["guide"] and sections["guide"]["rows"], lesson["slug"]
        assert sections["worked_example"]["quick_code"], lesson["slug"]
        assert lesson["concept_link"], lesson["slug"]


def test_plain_words_sections_cover_the_academy_catalogue() -> None:
    from buildml.dashboard.academy_curriculum.plain_explanations import PLAIN_EXPLANATIONS

    lessons = build_academy_payload({})["concepts"]
    assert PLAIN_EXPLANATIONS.keys() == {item["slug"] for item in lessons}
    assert len(set(PLAIN_EXPLANATIONS.values())) == len(lessons)
    for lesson in lessons:
        simple = lesson["sections"]["plain_words"]
        assert simple == list(PLAIN_EXPLANATIONS[lesson["slug"]])
        assert len(simple) == 2 and all(8 <= len(line.split()) <= 45 for line in simple)
        assert simple[0] != simple[1]
