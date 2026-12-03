"""Beginner lessons for binary group comparisons."""

from buildml.explain.beginner._builder import _index, _layer

FAIRNESS_BEGINNER = _index(
    _layer(
        "group-disparity",
        plain=(
            "Check which groups receive a positive decision and where the model "
            "makes mistakes. A similar approval rate can hide very different errors "
            "when you compare decisions with the recorded outcomes."
        ),
        analogy=(
            "Two exam rooms can have the same pass rate. To see whether the grading "
            "worked similarly, also ask how often eligible students passed in each room."
        ),
        steps=(
            "Choose what outcome counts as positive and which groups to compare.",
            "Keep the model and decision rule fixed while you evaluate held-out rows.",
            "Read the group sizes alongside the selection and error rates.",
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
                "Selection counts all positive decisions. Error rates also use the observed outcomes.",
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
