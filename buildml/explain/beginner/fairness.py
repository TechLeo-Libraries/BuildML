"""Beginner lessons for binary group comparisons."""

from buildml.explain.beginner._builder import _index, _layer

FAIRNESS_BEGINNER = _index(
    _layer(
        "group-disparity",
        plain=(
            "Compare how often the model makes a positive decision in each group. "
            "Then use the recorded outcomes to see which mistakes it makes and how often."
        ),
        analogy=(
            "Two offices can approve the same share of applications. One could still "
            "turn down more people who meet the criteria."
        ),
        steps=(
            "Choose what outcome counts as positive and which groups to compare.",
            "Keep the model and decision rule fixed while you evaluate held-out rows.",
            "Check how many rows each rate is based on.",
        ),
        use=(
            "Compare decision rates for groups affected by a model.",
            "Check whether one group has more missed positives or false alarms.",
        ),
        avoid=(
            "Changing the decision rule based on the final test report.",
            "Drawing a conclusion from a group with too few positive or negative examples.",
        ),
        myths=(
            (
                "A similar selection rate means the groups have similar error rates.",
                "The selection rate counts positive decisions. To count mistakes, "
                "compare those decisions with the observed outcomes.",
            ),
        ),
        example=(
            "import numpy as np",
            "import pandas as pd",
            "from sklearn.linear_model import LogisticRegression",
            "from buildml import Session",
            "",
            "rng = np.random.default_rng(22)",
            "group = np.repeat(['a', 'b'], 100)",
            "measurement = rng.normal(loc=np.where(group == 'a', 0.6, -0.6))",
            "target = (measurement + rng.normal(size=len(group)) > 0).astype(int)",
            "frame = pd.DataFrame({'measurement': measurement, 'group': group, 'target': target})",
            "session = (Session.ingest(frame)",
            "    .set_roles({'measurement': 'feature', 'group': 'ignore', 'target': 'target'})",
            "    .split(test_size=0.3, stratify=True, random_state=0)",
            "    .fit(LogisticRegression(), task='classification'))",
            "report = session.fairness.evaluate(sensitive_column='group', partition='test')",
            "print(report.support_by_group, report.selection_rate_by_group)",
            "print(report.demographic_parity_difference, report.disparate_impact_ratio)",
        ),
        check=("Which denominator do you need for the false positive rate?",),
        tools=("evaluate_fairness",),
        terms=("demographic parity", "equalized odds", "disparate impact ratio"),
    ),
)
