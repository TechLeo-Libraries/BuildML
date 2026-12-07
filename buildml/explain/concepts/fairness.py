"""Technical notes for group comparisons in binary classification."""

from buildml.explain.concepts._builder import _note

FAIRNESS_NOTES = {
    "group-disparity": _note(
        key="group-disparity",
        title="Group disparity in binary classification",
        summary="Compare who receives the positive decision and how errors differ across groups.",
        definition=(
            "A group audit compares decisions made with the same rule on the population "
            "you want to study. Demographic parity asks whether groups receive positive "
            "decisions at the same rate. Equalized odds asks whether the true positive "
            "rates match and whether the false positive rates match."
        ),
        intuition=(
            "For the approval rate, divide approvals by all applications. For the true "
            "positive rate, divide approvals of eligible applicants by the number of "
            "eligible applicants. For the false positive rate, divide approvals of "
            "ineligible applicants by the number of ineligible applicants."
        ),
        formal_idea=(
            "For a group of size n, the selection rate is (TP + FP) / n, the true positive "
            "rate is TP / (TP + FN), and the false positive rate is FP / (FP + TN). "
            "For each rate, BuildML subtracts the lowest defined group rate from the highest. "
            "The disparate impact ratio divides the lowest selection rate by the highest."
        ),
        why_it_matters=(
            "An aggregate score can hide a high miss rate or false alarm rate in one group.",
            "The choice of positive label determines which outcomes count as selection.",
            "If the positive label is more common in one group, the groups can have "
            "matching error rates and different selection rates.",
        ),
        how_buildml_uses=(
            "session.fairness.evaluate audits a fitted binary classifier on the requested partition.",
            "Pass the columns you want to group by. With more than one column, "
            "each combination of values defines a group.",
            "FairnessReport gives group counts, rates, gaps, and optional resampling bands.",
        ),
        interpretation_rules=(
            "Check each group's rate and the number of cases used to calculate it before "
            "interpreting the gap.",
            "Read the gap in percentage points. Approval rates of 40% and 36% differ by "
            "4 percentage points. The ratio uses the smaller rate divided by the larger rate.",
            "A group's true positive rate is undefined if it has no positive labels. "
            "Its false positive rate is undefined if it has no negative labels. "
            "Compare a rate across groups only when at least two groups have a defined value.",
        ),
        assumptions=(
            "The holdout represents the population where the decision rule will be used.",
            "The positive label, group definitions, and decision rule match the question.",
            "Outcome labels are meaningful and measured comparably across groups.",
        ),
        failure_modes=(
            "Sparse intersections can produce large swings in rates or undefined denominators.",
            "Selective or inconsistently measured labels can hide the errors the audit aims to count.",
        ),
        anti_patterns=(
            "Tuning the threshold on the same test rows used to report disparity.",
            "Using a small gap alone to decide whether a policy is fair.",
        ),
        worked_example_pattern=(
            "On a held-out audit, group A receives 20 approvals among 50 rows and B receives 18 "
            "among 50. Use the same decision rule for both.",
            "The selection gap is 4 percentage points. Among rows labeled positive, A has five "
            "misses and B has none. Among rows labeled negative, B has six false approvals and A "
            "has none.",
            "Choose which errors matter, then read their denominators and stability. Use "
            "validation data to select any change and keep an untouched holdout for assessment.",
        ),
        related_concepts=("evaluation-partitions", "thresholds", "diagnostic-uncertainty"),
        references=(
            "https://papers.nips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html",
        ),
    ),
}
