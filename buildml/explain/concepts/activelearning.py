# ruff: noqa: E501
"""Active learning concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

ACTIVELEARNING_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="activelearning-train-pool",
            title="Active learning train-only pool",
            summary="The unlabeled query pool is train-partition target missingness (NaN by default): never validation/test.",
            definition=(
                "Pool-based active learning selects unlabeled *train* rows for a "
                "human to label. BuildML reuses the semi-supervised missingness "
                "contract: NaN/NA/None (or unlabeled_marker) marks pool rows."
            ),
            intuition=(
                "Ask the human about the practice worksheet blanks: never peek at "
                "the exam paper to decide which practice questions to ask."
            ),
            formal_idea=(
                "Pool U subset of train; query q subset of U; holdout H is disjoint "
                "from U for selection: never query validation/test to pick labels."
            ),
            why_it_matters=(
                "Querying test is silent leakage and invalidates holdout claims.",
                "Audits need an explicit pool partition disclosure every round.",
            ),
            how_buildml_uses=(
                "session.active_learning.suggest_query scores only train unlabeled indices.",
                "session.active_learning.label_rows refuses validation/test indices.",
            ),
            interpretation_rules=(
                "Always read n_unlabeled_pool and that pool=train.",
                "Empty suggestions with budget remaining usually means the pool is empty.",
            ),
            assumptions=("A SplitPlan exists; seed labels exist on train.",),
            failure_modes=(
                "Blanking holdout targets and treating them as the pool.",
                "Using test indices returned by a custom heuristic as queries.",
            ),
            anti_patterns=("Calling the test set 'the unlabeled pool'.",),
            worked_example_pattern=(
                "Set aside 100 labeled inspection photos for test. In training, label 50 photos "
                "and leave 450 targets missing to form the query pool.",
                "A batch of 20 suggestions should identify unlabeled training rows. After "
                "labeling those rows, the labeled training set grows to 70 and the pool shrinks "
                "to 430.",
                "Measure progress on the same evaluation protocol and keep the test labels out of "
                "query selection.",
            ),
            related_concepts=("activelearning-human-labels", "semisupervised-label-missingness"),
        ),
        _note(
            key="activelearning-human-labels",
            title="Human-in-the-loop labels (no oracle in core)",
            summary="BuildML suggests indices; humans (or test harnesses) supply labels. Core never invents an oracle.",
            definition=(
                "session.active_learning.suggest_query returns informative indices and uncertainty scores. "
                "session.active_learning.label_rows writes user-provided labels onto Session targets and "
                "optionally refits. The library does not look up hidden truths."
            ),
            intuition=(
                "The tutor points at a blank cell; the student (or a test double) "
                "fills it in. The library is not a cheating answer key."
            ),
            formal_idea=(
                "Oracle O: X → Y exists outside the library; AL core only exposes q and accepts O(q)."
            ),
            why_it_matters=(
                "Include annotation time and cost when comparing query strategies.",
                "Tests may simulate an oracle; docs must disclose that simulation.",
            ),
            how_buildml_uses=(
                "session.active_learning.label_rows requires concrete labels aligned to indices.",
                "Disclosures on fit/query/label state that labels are user-supplied.",
            ),
            interpretation_rules=(
                "Read n_queries_used and label_budget every round.",
                "Budget exhaustion returns empty suggestions rather than inventing labels.",
            ),
            assumptions=("A labeling process exists outside BuildML core.",),
            failure_modes=("Expecting session.active_learning.suggest_query to return labels.",),
            anti_patterns=("Shipping a silent oracle that reads holdout truths in production code.",),
            worked_example_pattern=(
                "Ask an inspector to label three suggested images. Two labels are confirmed, "
                "clear and damaged, and the third image needs a second opinion.",
                "Apply the two confirmed labels to their original row IDs. The unresolved image "
                "stays in the pool and the model can refit on the two new labels.",
                "Record the disagreement and settle it before adding the third label. Treat the "
                "query score as a reason to review the image.",
            ),
            related_concepts=("activelearning-train-pool", "activelearning-uncertainty"),
        ),
        _note(
            key="activelearning-uncertainty",
            title="Uncertainty, committee, CoreSet, and BALD query strategies",
            summary=(
                "sklearn: least_confidence / margin / entropy / committee / EMC-lite; "
                "industry: CoreSet + QBC KL; torch: BALD + MC-dropout."
            ),
            definition=(
                "Uncertainty sampling ranks unlabeled points by model doubt. "
                "Query-by-committee ranks by disagreement among bagged clones. "
                "Industry CoreSet diversifies the pool via scikit-activeml. "
                "Torch BALD uses MC-dropout disagreement; mc_dropout uses predictive entropy."
            ),
            intuition=(
                "Ask for labels where the fitted model is uncertain or where "
                "several fitted estimators disagree."
            ),
            formal_idea=(
                "LC: 1-max p; margin: -(p_(1)-p_(2)); entropy: -∑ p log p; "
                "QBC: vote entropy; EMC-lite: ||x||(1-p_max)."
            ),
            why_it_matters=(
                "The selection strategy determines which cases reviewers spend their time on.",
            ),
            how_buildml_uses=(
                "session.active_learning.fit(strategy=...); session.active_learning.suggest_query(...).",
            ),
            interpretation_rules=(
                "Higher returned scores mean higher priority under the chosen strategy.",
                "Committee requires strategy='committee' so a bagged committee is fitted.",
            ),
            assumptions=("Base estimator supports predict_proba for uncertainty strategies.",),
            failure_modes=("Using committee strategy without a fitted committee_.",),
            anti_patterns=("Random sampling while claiming uncertainty sampling.",),
            worked_example_pattern=(
                "Compare two unlabeled images. A binary classifier gives its leading class "
                "probabilities of 0.51 for one and 0.96 for the other.",
                "The first image ranks as more uncertain. If the top ten queries are nearly "
                "identical views of that image, ten labels may teach the model little beyond the "
                "first.",
                "Inspect the batch for duplicates. Compare uncertainty sampling with a diversity "
                "strategy at the same labeling budget.",
            ),
            related_concepts=("activelearning-human-labels", "activelearning-bundle-boundary"),
        ),
        _note(
            key="activelearning-bundle-boundary",
            title="Active-learning bundle boundary",
            summary="buildml.activelearning_bundle.v1 stores the plan (model + pool indices + query history); Session checkpoints do not embed it.",
            definition=(
                "An active-learning bundle persists the estimator, label encoder, "
                "labeled/pool index contract, query history, and budget. Session "
                "checkpoints persist data/roles/splits/history/preprocess plans: "
                "not the ActiveLearningPlan weights."
            ),
            intuition=(
                "Preserve the fitted learner alongside the data snapshot "
                "and the matching annotation history."
            ),
            formal_idea=(
                "A Session checkpoint restores the dataset and split. "
                "The active-learning bundle restores the annotation plan for those rows."
            ),
            why_it_matters=("Restore the labeling ledger before making another query so you can see which examples already have labels.",),
            how_buildml_uses=(
                "session.active_learning.save_bundle / session.active_learning.load_bundle.",
            ),
            interpretation_rules=("Read meta.json format buildml.activelearning_bundle.v1.",),
            assumptions=("Feature contract and target role still match at load time.",),
            failure_modes=("Expecting checkpoint_load to restore ActiveLearningPlan.",),
            anti_patterns=("Treating semisupervised bundles as active-learning plans.",),
            worked_example_pattern=(
                "Save the active-learning bundle before ending a labeling session, and save the "
                "Session checkpoint for the corresponding data and split.",
                "After loading both, confirm which rows were labeled, which remain in the pool, "
                "and how many queries are left in the budget.",
                "Resume on the matching dataset and row order. Compare the next suggested IDs "
                "with the saved run before accepting new labels.",
            ),
            related_concepts=("activelearning-train-pool", "semisupervised-bundle-boundary"),
        ),
    )
}
