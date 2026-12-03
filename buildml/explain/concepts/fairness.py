"""Technical notes for group comparisons in binary classification."""

from buildml.explain.concepts._builder import _note

FAIRNESS_NOTES = {
    "group-disparity": _note(
        key="group-disparity",
        title="Group disparity in binary classification",
        summary="Compare who receives the positive decision and how errors differ across groups.",
        definition=(
            "A group audit compares binary decisions on a named population at a fixed "
            "decision rule. Demographic parity compares selection rates. Equalized odds "
            "compares true positive and false positive rates separately."
        ),
        intuition=(
            "Two groups can have the same approval rate and different error rates. "
            "Count approvals among all applicants for selection rate, among eligible "
            "applicants for true positives, and among ineligible applicants for false positives."
        ),
        formal_idea=(
            "For group g, selection is (TP + FP) / n, TPR is TP / (TP + FN), and "
            "FPR is FP / (FP + TN). BuildML reports max minus min for each rate across "
            "groups with defined values. Its disparate impact ratio is the smallest "
            "selection rate divided by the largest."
        ),
        why_it_matters=(
            "An aggregate score can hide a high miss rate or false alarm rate in one group.",
            "The choice of positive label determines which outcomes count as selection.",
            "Different label prevalences can make parity in selection and parity in error rates diverge.",
        ),
        how_buildml_uses=(
            "session.fairness.evaluate audits a fitted binary classifier on the requested partition.",
            "Supply sensitive columns explicitly. Multiple columns define their intersections as groups.",
            "FairnessReport records group support, rates, disparity, and optional resampling bands.",
        ),
        interpretation_rules=(
            "Read each group's rate and denominator before interpreting the max–min gap.",
            "A gap of 0.20 means 20 percentage points. If selection rates are 0.60 and 0.40, "
            "the corresponding min/max ratio is about 0.67.",
            "A group with no observed positive labels has no estimable TPR. With no negative "
            "labels it has no estimable FPR. A numerical gap from only one defined rate "
            "offers no between-group comparison.",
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
            "Treating a small observed gap as evidence of a causal mechanism or an acceptable policy.",
        ),
        worked_example_pattern=(
            "Freeze the decision rule and select the audit population and positive label.",
            "Compare the selection, true positive, and false positive rates with their row counts.",
            "Report the largest gaps alongside sparse or undefined groups and the decision context.",
        ),
        related_concepts=("evaluation-partitions", "thresholds", "diagnostic-uncertainty"),
        references=(
            "https://papers.nips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html",
        ),
    ),
}
