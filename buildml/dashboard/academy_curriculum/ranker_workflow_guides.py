"""Worked Academy cases for boosted ranking, metrics and replay."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RANKER_WORKFLOW_LESSONS = {
    "ltr-industry-rankers": reviewed_lesson(
        question="Does the ranker see the same query groups as the evaluation?",
        meaning=(
            "Optional boosting rankers learn comparisons among candidates for each query. Some objectives use graded relevance and give higher priority to ordering decisions near the top.",
            "Group metadata must match the sorted training rows. Incorrect group sizes change which candidates the backend considers competitors.",
        ),
        case=WorkedCase(
            "Two group counts have the same total but describe different comparisons",
            "Training records are ordered Q1-A, Q1-B, Q1-C, Q2-A and Q2-B. The correct group sizes are three and two. A careless export supplies two and three.",
            ("Supplied group sizes", "First backend group", "Second backend group"),
            (
                ("3, 2", "Q1-A, Q1-B, Q1-C", "Q2-A, Q2-B"),
                ("2, 3", "Q1-A, Q1-B", "Q1-C, Q2-A, Q2-B"),
            ),
            "The total remains five under both designs. The incorrect groups compare Q1-C with candidates answering another request. Validate boundaries, not just the total.",
        ),
        walkthrough=(
            (
                "Sort candidates by actual query membership",
                "Keep all Q1 candidates together before Q2. Record grouping alongside row order.",
            ),
            (
                "Derive sizes from the ordered rows",
                "The first group has three candidates and the second has two. Ensure each resulting segment contains one query.",
            ),
            (
                "Compare candidate methods",
                "Use the same held-out queries and k to compare a boosted ranker and a pointwise alternative. Record backend, objective and fit settings.",
            ),
        ),
        why=(
            "Group-oriented objectives can model within-query relevance. An incorrect group definition supplies comparisons that do not match any real request.",
            "A successful fit does not prove that query boundaries or grades were interpreted as intended. Check them before attributing an effect to a backend.",
        ),
        read=(
            (
                "Read backend and objective details",
                "Confirm the optional dependency and fitted method and check its relevance labels and group requirements.",
            ),
            (
                "Read query-level ranking quality",
                "Report k, judged support, and differences by query size or type before choosing by a single aggregate.",
            ),
        ),
        technical=(
            "BuildML provides optional LightGBM, XGBoost and CatBoost ranking adapters. Their loss and gain rules differ even when all receive the same grouped table.",
            "A ranking objective emphasizes certain comparisons, but operational quality also depends on the candidate set and separate holdout design.",
        ),
        adapt=(
            (
                "Validate groups before fitting",
                "Check contiguity, query IDs, relevance types and complete candidate membership against a small manual fixture.",
            ),
            (
                "Use a common validation candidate set",
                "Measure fit and scoring costs and compare simple and boosted models at the intended cutoff.",
            ),
        ),
        pitfalls=(
            (
                "Checking group sizes sum to the row count only",
                "Check the original query IDs inside every group segment.",
            ),
            (
                "Comparing algorithms using different retrieval populations",
                "Hold candidate generation and holdout groups fixed.",
            ),
        ),
        exercise=(
            "If the row order changes to make the five candidates interleaved, are the original sizes still safe?",
            "No. Regroup the rows to match the backend contract before deriving sizes.",
        ),
        python=(
            "Show how the two size vectors divide the same ordered rows.",
            """queries = ["Q1", "Q1", "Q1", "Q2", "Q2"]
for first_size in (3, 2):
    groups = [queries[:first_size], queries[first_size:]]
    print(f"First group size {first_size}: all groups pure {all(len(set(g)) == 1 for g in groups)}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Correct total training rows",
                    "Three candidates for the first query plus two for the second gives five.",
                    "3",
                    "+",
                    "2",
                    "=",
                    "5",
                ),
            ),
        ),
    ),
    "ltr-ranking-metrics": reviewed_lesson(
        question="What changes when the best item moves out of the first position?",
        meaning=(
            "Graded nDCG measures whether high grades appear early. It divides the discounted gain of the displayed ranking by the gain of the ideal ranking. Binary AP and reciprocal rank ask different questions after choosing which grades count as relevant.",
            "Read every metric with the cutoff, judgment definition and number of queries scored. A ranking can put a relevant result first while placing the most helpful result too late.",
        ),
        case=WorkedCase(
            "A binary first-hit measure misses a drop in the best grade",
            "One query has relevance grades three, one and zero. At k equal to two, compare grades in displayed order 1, 3, 0 against the ideal order 3, 1, 0.",
            ("Order", "First two grades", "Reciprocal rank", "Graded nDCG"),
            (("Displayed", "1, 3", "1.000", "About 0.710"), ("Ideal", "3, 1", "1.000", "1.000")),
            "Both put a relevant item first if positive grades qualify. The graded measure penalizes moving the top grade to rank two.",
        ),
        walkthrough=(
            (
                "Map grades to gains",
                "BuildML's graded gain gives seven to grade three and one to grade one.",
            ),
            (
                "Discount by position",
                "Rank one keeps all of its gain. Rank two divides by the base-two logarithm of three.",
            ),
            (
                "Normalize and interpret",
                "Divide the displayed gain by the ideal gain at the same cutoff. Compare binary measures alongside it to understand which quality moved.",
            ),
        ),
        why=(
            "A first-hit measure is useful when any relevant result is enough. A graded measure is informative when results differ in how well they answer the request.",
            "Selecting a metric based on the actual ranking task helps avoid optimizing a number that misses visible regressions.",
        ),
        read=(
            (
                "Check relevance and gain rules",
                "Read grade order, binary threshold and the cutoff used for each metric.",
            ),
            (
                "Check the evaluation population",
                "Report per-query support, treatment of queries without relevant items and the effect of list length.",
            ),
        ),
        technical=(
            "In BuildML's tabular evaluator, graded nDCG uses exponential grade gain. Binary AP and reciprocal rank count grades strictly above the configured threshold as relevant.",
            "A macro query mean can be appropriate when each request is equally important. A traffic-weighted report answers a different operational question.",
        ),
        adapt=(
            (
                "Choose cutoffs based on the interface",
                "Use the number of results a person actually sees or the queue size a process consumes.",
            ),
            (
                "Keep high-grade judgments credible",
                "Check agreement and inspect examples where the first relevant result differs from the strongest result.",
            ),
        ),
        pitfalls=(
            (
                "Combining metrics from different relevance scales",
                "Keep gain and threshold rules fixed when comparing methods.",
            ),
            (
                "Treating a query with no eligible labels as evidence of low ranking quality",
                "Disclose the policy for skipping or explicitly assessing unanswerable queries.",
            ),
        ),
        exercise=(
            "If grade one stops counting as relevant for reciprocal rank, what would the displayed ranking receive?",
            "The first relevant item would be at rank two, so the reciprocal rank would be one-half.",
        ),
        python=(
            "Compute the two ranking measures using the BuildML functions.",
            """from buildml.ranking.features import mrr_at_k, ndcg_at_k_graded

for name, ranked in [("Displayed", [1, 3, 0]), ("Ideal", [3, 1, 0])]:
    dcg = ndcg_at_k_graded(ranked, 2)
    rr = mrr_at_k(ranked, 2)
    print(f"{name}: nDCG {dcg:.3f}, reciprocal rank {rr:.3f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Normalized gain for the displayed order",
                    "Divide one plus seven discounted at rank two by seven plus one discounted at rank two.",
                    fraction(
                        row("1", "+", fraction("7", row("log₂", "3"))),
                        row("7", "+", fraction("1", row("log₂", "3"))),
                    ),
                    "≈",
                    "0.710",
                ),
            ),
        ),
    ),
    "ltr-bundle-boundary": reviewed_lesson(
        question="Did the restored ranker see the same candidate items for each request?",
        meaning=(
            "A ranker bundle preserves fitted scoring state and a contract for query IDs, item IDs and features. The application still needs to generate the candidate rows and compatible feature values.",
            "Compare ordered item identities and scores within the same query and candidate set. A model can reproduce scores for supplied rows while a missing candidate changes its best possible result.",
        ),
        case=WorkedCase(
            "The best item disappears before the ranker can score it",
            "The reference run ranks three candidate records for request Q. A new consumer correctly loads the ranker but sends only two candidates.",
            ("Run", "Candidate inputs", "Returned first"),
            (("Reference", "A, B, C", "B"), ("Replay with missing candidate", "A, C", "A")),
            "First place changes because B was absent. Reconcile input candidates before diagnosing the fitted scorer or changing the ranking method.",
        ),
        walkthrough=(
            (
                "Save the fitted ranker and a fixed candidate table",
                "Keep features and their order, query IDs and item IDs. Record the expected top results.",
            ),
            (
                "Restore and replay",
                "Provide the same grouped fixture and cutoff to the reloaded version.",
            ),
            (
                "Compare candidate membership and ranking",
                "Check ordered item IDs and scores for each request, and identify whether differences begin before ranking.",
            ),
        ),
        why=(
            "A bundle does not reproduce candidate generation or feature extraction on its own.",
            "Checking candidate identity makes debugging simpler when a changed upstream process affects what the ranker can return.",
        ),
        read=(
            (
                "Read the saved input contract",
                "Confirm format, backend, feature names, query grouping and item identity.",
            ),
            (
                "Check the serving list for each request",
                "Compare ranked scores and item IDs, maintaining the same tie policy and cutoff.",
            ),
        ),
        technical=(
            "The ranker bundle saves estimator and feature state independently of Session checkpoints. Load only a serialized artifact you trust.",
            "A pointwise or pairwise scoring model operates on eligible query–item rows. The bundle cannot rank absent items, regardless of the fitted objective.",
        ),
        adapt=(
            (
                "Capture a stable acceptance table",
                "Keep known candidate sets, score tolerances and group membership with the recorded output.",
            ),
            (
                "Instrument candidate generation",
                "Record missing items or schema changes before ranking so upstream failures can be diagnosed.",
            ),
        ),
        pitfalls=(
            ("Comparing only list lengths", "Match each query and ordered item identifier."),
            (
                "Assuming a restored model restored the data pipeline",
                "Recreate and verify features and candidates before evaluating the scorer.",
            ),
        ),
        exercise=(
            "If item B arrives with different feature values, does matching the item IDs prove the inputs are equivalent?",
            "No. Check the feature calculations and units alongside list membership.",
        ),
        python=(
            "Restore a small ranker and verify the ordered candidates for held-out queries.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from buildml import Session

rows = [(f"q{q}", f"item{i}", float(i), float(i)) for q in range(8) for i in range(3)]
frame = pd.DataFrame(rows, columns=["query", "item", "signal", "grade"])
def prepared():
    s = Session.ingest(frame).set_roles({"query": "group", "item": "id", "signal": "feature", "grade": "target"})
    return s.group_split(test_size=.25, random_state=0)

s = prepared()
s.ranking.fit(method="pointwise", query_column="query", item_column="item")
reference = s.ranking.rank(partition="test", k=2)
with TemporaryDirectory() as directory:
    path = s.ranking.save_bundle(Path(directory) / "ranker")
    restored = prepared().ranking.load_bundle(path, trusted=True)
    replay = restored.ranking.rank(partition="test", k=2)
    print("Held-out queries:", replay.n_queries)
    print("Same lists:", (reference.query_ids, reference.rankings) == (replay.query_ids, replay.rankings))
    print("Same scores:", np.allclose(reference.scores, replay.scores))""",
        ),
    ),
}
