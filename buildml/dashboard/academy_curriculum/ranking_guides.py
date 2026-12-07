"""Worked Academy cases for learning to rank candidates within queries."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RANKING_LESSONS = {
    "ltr-tabular-ranking": reviewed_lesson(
        question="What belongs to a ranking group, and what should the test hold out?",
        meaning=(
            "Learning to rank uses features and relevance judgments to place candidates in order within one request. A row represents a candidate for that request, not a stand-alone prediction task.",
            "Hold out complete query groups if you want evidence on new requests. Ranking across unrelated requests mixes scores whose intended comparison is within the same group.",
        ),
        case=WorkedCase(
            "Splitting candidates can put one search request on both sides",
            "The query for a safety checklist has candidates A and B. The query for a stock count has C and D. Compare a row split and a group split.",
            ("Design", "Fit candidates", "Test candidates", "Queries overlap"),
            (
                ("Split candidates", "A, C", "B, D", "Both"),
                ("Split queries", "A, B", "C, D", "None"),
            ),
            "Split by query to measure ranking for a new request. In the row split, neither test request has its full candidate set and both have appeared in fit.",
        ),
        walkthrough=(
            (
                "Define a query and its candidate rows",
                "Keep the same query ID on all candidates generated for one ranking request.",
            ),
            (
                "Assign complete groups to partitions",
                "Fit on both checklist candidates and test on both stock-count candidates in the example.",
            ),
            (
                "Rank inside each held-out group",
                "Sort predicted scores separately for each request and compare with its relevance ordering.",
            ),
        ),
        why=(
            "A candidate split can let the model see query-level signals that are unavailable for genuinely new queries.",
            "Keeping candidates together also preserves the comparison problem that the application actually needs to solve.",
        ),
        read=(
            (
                "Check the three roles",
                "Read query identity, item identity and relevance target. Review which numeric features are known at ranking time.",
            ),
            (
                "Check group sizes and support",
                "Inspect candidate counts, skipped or unjudged queries and relevance grade balance across partitions.",
            ),
        ),
        technical=(
            "Candidate generation determines what the ranker can put first. A relevant item missing from the candidate set is beyond the ranker's reach.",
            "The same item can occur for different queries and have different relevance. Use query-item identity and compare each group at the appropriate cutoff.",
        ),
        adapt=(
            (
                "Choose the group for generalization",
                "Use request ID, query family or time blocks according to which future traffic should be unseen.",
            ),
            (
                "Preserve the candidate generation policy",
                "Build train and test candidates from an appropriate pipeline and disclose major shifts in candidate availability.",
            ),
        ),
        pitfalls=(
            (
                "Sorting all prediction scores into one global ranking",
                "Compare candidates within their query.",
            ),
            (
                "Treating unjudged items automatically as verified irrelevant",
                "Define the judgment policy and check how unknown candidates affect the comparison.",
            ),
        ),
        exercise=(
            "If an item is relevant for the checklist and irrelevant for stock count, is that a contradiction?",
            "No. Relevance depends on the request. Keep each judgment attached to the appropriate query and item.",
        ),
        python=(
            "Check whether either split shares a query across fit and test.",
            """query = {"A": "checklist", "B": "checklist", "C": "stock", "D": "stock"}
for name, train, test in [("Row split", "AC", "BD"), ("Group split", "AB", "CD")]:
    overlap = {query[item] for item in train} & {query[item] for item in test}
    print(name, "overlap:", sorted(overlap))""",
        ),
    ),
    "ltr-pointwise": reviewed_lesson(
        question="Can a lower relevance error still put the best result second?",
        meaning=(
            "A pointwise ranker predicts an individual relevance score, then sorts items within each query. BuildML's core pointwise method can use a regression estimator for this step.",
            "Pointwise loss values calibration or grade prediction per candidate. Ranking metrics measure order and may favour a different model.",
        ),
        case=WorkedCase(
            "A tiny numerical error can cost the top result",
            "Two items have relevance grades 3 and 2. Candidate A predicts 2.49 for the first and 2.51 for the second. Candidate B predicts 4 and 1.",
            (
                "Ranker",
                "Prediction for grade 3",
                "Prediction for grade 2",
                "Mean squared error",
                "Top true grade",
            ),
            (("A", "2.49", "2.51", "0.2601", "2"), ("B", "4.00", "1.00", "1.0000", "3")),
            "A estimates grades more closely and puts the worse result first. B makes larger numerical errors and correctly orders this pair. Use many held-out queries to evaluate the objective you need.",
        ),
        walkthrough=(
            (
                "Measure relevance loss",
                "A misses each grade by 0.51. Its average squared error is 0.2601.",
            ),
            (
                "Read the order from scores",
                "A scores the lower-grade item slightly higher. B scores the higher-grade item first.",
            ),
            (
                "Choose a ranking objective for evaluation",
                "Compare top ranks with the expected result and use a suitable metric over a population of held-out queries.",
            ),
        ),
        why=(
            "A model trained to predict grades may improve average loss without improving which item users see first.",
            "A simple pointwise baseline can still be effective. The difference should be measured at the cutoff used in the application.",
        ),
        read=(
            (
                "Read relevance scale and score direction",
                "Confirm how labels were defined and how higher scores translate into rank.",
            ),
            (
                "Inspect pair and top-rank errors",
                "Review queries where similar predictions gave the wrong top result.",
            ),
        ),
        technical=(
            "Pointwise regression treats each judged candidate as a regression observation. Queries with more rows can exert more influence unless the fitting design changes their weights.",
            "A monotone transformation can preserve ranking while changing pointwise loss. Compare both properties if scores also feed thresholds.",
        ),
        adapt=(
            (
                "Start with a clear candidate baseline",
                "Compare the pointwise ranker against the existing ordering and a method using within-query preferences.",
            ),
            (
                "Report support by query group",
                "Compare short and long candidate lists and inspect where errors affect user-visible positions.",
            ),
        ),
        pitfalls=(
            (
                "Using a good regression error as the only evaluation result",
                "Report ranking quality at the relevant cutoff.",
            ),
            (
                "Reading tiny score differences as reliable preference",
                "Check ranking stability, judgment quality and ties.",
            ),
        ),
        exercise=(
            "If you add the same constant to all a query's scores, can that change the order?",
            "No. With the same tie rule the order is preserved, although grade-prediction errors can change.",
        ),
        python=(
            "Compare score error with the relevance grade of the top-ranked row.",
            """from statistics import mean

grades = [3, 2]
for name, scores in [("A", [2.49, 2.51]), ("B", [4, 1])]:
    top = max(range(len(scores)), key=scores.__getitem__)
    error = mean((y - p) ** 2 for y, p in zip(grades, scores))
    print(f"{name}: MSE {error:.4f}, top grade {grades[top]}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Pointwise error for A",
                    "Both errors have magnitude zero point five one, so their mean square is zero point two six zero one.",
                    fraction(row("0.2601", "+", "0.2601"), "2"),
                    "=",
                    "0.2601",
                ),
            ),
        ),
    ),
    "ltr-pairwise": reviewed_lesson(
        question="Which candidate pairs give the model a meaningful preference?",
        meaning=(
            "A pairwise ranker learns which candidate should come first when their relevance differs for the same query. A common linear formulation uses the difference between their feature vectors.",
            "Equal grades supply no preference under this rule. Candidates from different queries are not directly compared.",
        ),
        case=WorkedCase(
            "Two preferences come from three candidates with one grade tie",
            "For query Q, candidates A, B and C have grades 3, 1 and 1. Observe their two features and form comparisons only for distinct grades.",
            ("Candidate", "Features", "Grade"),
            (("A", "5, 2", "3"), ("B", "2, 1", "1"), ("C", "4, 0", "1")),
            "A should precede B and C. B versus C is a tie. Feature difference A minus B is 3, 1. It supplies one training comparison before any sampling or reverse-pair generation.",
        ),
        walkthrough=(
            (
                "Form within-query candidates",
                "Use only summaries known for the same ranking request.",
            ),
            (
                "Keep labelled preferences",
                "Calculate A minus B and A minus C. Their difference vectors are 3, 1 and 1, 2.",
            ),
            (
                "Compare held-out order",
                "Apply the learned scoring rule to complete unseen queries and measure ranking quality rather than only preference classification.",
            ),
        ),
        why=(
            "Pairwise training directly focuses on relative preference even when absolute grade prediction is difficult.",
            "Longer lists can generate many more pairs. Pair sampling and weighting change which queries influence the fitted model.",
        ),
        read=(
            (
                "Check group, pairs and grades",
                "Inspect how many train queries have distinct preferences and look at the distribution of compared pairs.",
            ),
            (
                "Read the final scoring rule",
                "The learned score orders rows within a query. Check the cutoff and relevant classes when evaluating it.",
            ),
        ),
        technical=(
            "BuildML's core pairwise method uses a linear classification problem on within-query feature differences. The score can be computed on individual candidates and sorted within each new query.",
            "A fit with many easy preferences can still miss choices near the top. Evaluate held-out top positions and consider query-level weighting.",
        ),
        adapt=(
            (
                "Use enough judged competitors per query",
                "Check for distinct grades and sample pairs without silently omitting rare but important preferences.",
            ),
            (
                "Compare to a pointwise and original-sort baseline",
                "Use the same candidate sets and held-out requests for every comparison.",
            ),
        ),
        pitfalls=(
            (
                "Treating equal grades as observed wins and losses",
                "Leave equal-grade pairs out unless your task defines a tie rule.",
            ),
            (
                "Computing pairs across queries",
                "Differences are meaningful in this training design only within a query.",
            ),
        ),
        exercise=(
            "If A and B were both grade three and C stayed grade one, which distinct comparisons would remain?",
            "A should precede C and B should precede C. A versus B becomes a tie.",
        ),
        python=(
            "List the preferred candidate and its feature difference for each valid pair.",
            """from itertools import combinations

candidates = [("A", 3, [5, 2]), ("B", 1, [2, 1]), ("C", 1, [4, 0])]
for first, second in combinations(candidates, 2):
    preferred, other = sorted((first, second), key=lambda candidate: candidate[1], reverse=True)
    if preferred[1] == other[1]:
        continue
    difference = [a - b for a, b in zip(preferred[2], other[2])]
    print(f"{preferred[0]} over {other[0]}:", difference)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "First feature difference for A over B",
                    "Five minus two equals three.",
                    "5",
                    "−",
                    "2",
                    "=",
                    "3",
                ),
            ),
        ),
    ),
}
