"""Additive Session discoverability API tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from buildml import Session
from buildml.core.errors import ValidationError


def test_list_capabilities_groups_domains() -> None:
    caps = Session.list_capabilities()
    assert caps["n_domains"] >= 10
    domains = {row["domain"] for row in caps["domains"]}
    assert "fairness" in domains
    assert "online" in domains
    assert "activelearning" in domains
    fairness = Session.list_capabilities(domain="fairness", include_matrices=True)
    assert fairness["n_domains"] == 1
    assert fairness["domains"][0]["matrix"]["default_backend"] == "native"


def test_describe_method_fairness_and_classical() -> None:
    fair = Session.describe_method("evaluate_fairness")
    assert fair["name"] == "evaluate_fairness"
    assert fair["capability_matrix_operation"] == "fairness_capability_matrix"
    assert fair["preferred_path"] == "session.fairness.evaluate"
    assert fair["stability_tier"] == "domain"
    assert fair["flat_deprecated"] is True
    assert "summary" in fair
    fit = Session.describe_method("fit")
    assert fit["name"] == "fit"
    assert fit["summary"]
    assert fit["preferred_path"] == "session.classical.fit"
    assert fit["flat_deprecated"] is False


def test_describe_method_unknown_raises() -> None:
    with pytest.raises(ValidationError, match="Unknown Session method"):
        Session.describe_method("definitely_not_a_real_method_zz")


def test_method_reference_exposes_signature_and_real_teaching_routes() -> None:
    reference = Session.describe_method("session.fairness.evaluate")
    assert "sensitive_column" in reference["signature"]
    assert reference["catalog"]["outputs"]
    assert any(
        option["name"] == "sensitive_column" and option["required"]
        for option in reference["catalog"]["parameters"]
    )
    session = Session()
    assert reference["explain"] == 'session.explain("evaluate_fairness")'
    assert reference["learn"] == 'session.learn("evaluate_fairness")'
    assert session.explain(reference["name"]).operation == "evaluate_fairness"
    assert session.learn(reference["name"]).operation.operation == "evaluate_fairness"
    assert session.learn("equalized odds").concept.key == "group-disparity"
    for name in ("__class__", "history"):
        with pytest.raises(ValidationError, match="Unknown Session method"):
            Session.describe_method(name)


def test_fairness_lesson_matches_the_rates_and_recorded_holdout() -> None:
    rng = np.random.default_rng(22)
    group = np.repeat(["a", "b"], 100)
    x = rng.normal(loc=np.where(group == "a", 0.6, -0.6))
    frame = pd.DataFrame(
        {"x": x, "group": group, "target": (x + rng.normal(size=len(x)) > 0).astype(int)}
    )
    session = (
        Session.ingest(frame)
        .set_roles({"x": "feature", "group": "ignore", "target": "target"})
        .split(test_size=0.3, stratify=True, random_state=0)
        .fit(LogisticRegression(), task="classification")
    )
    report = session.fairness.evaluate(sensitive_column="group", partition="test")
    predictions = session.predict(partition="test")
    rows = frame.loc[predictions.index]
    rates = (predictions == 1).groupby(rows["group"]).mean().to_dict()
    assert report.selection_rate_by_group == rates
    assert report.demographic_parity_difference == pytest.approx(max(rates.values()) - min(rates.values()))
    assert report.disparate_impact_ratio == pytest.approx(min(rates.values()) / max(rates.values()))

    lesson = session.learn("group-disparity", level="advanced")
    observed = session.explain("fairness.evaluate", moment="after", level="advanced")
    assert lesson.concept in observed.concept_notes
    assert observed.parameters["partition"] == "test"
    assert observed.result_summary["n_rows"] == len(rows)
    assert observed.result_summary["demographic_parity_difference"] == pytest.approx(
        report.demographic_parity_difference
    )


def test_list_active_domains_after_fit() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=80),
            "y": rng.integers(0, 2, size=80),
        }
    )
    session = (
        Session.ingest(frame)
        .set_roles({"x": "feature", "y": "target"})
        .split(test_size=0.25, stratify=True, random_state=0)
        .fit(LogisticRegression(max_iter=200), task="classification")
    )
    active = session.list_active_domains()
    assert "classical" in active["active_domains"]
    assert "fairness" in active["idle_probed_domains"]
