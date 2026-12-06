"""Worked Academy cases for allocating a limited annotation budget."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

ACTIVE_LEARNING_LESSONS = {
    "activelearning-train-pool": reviewed_lesson(
        question="Which unlabelled rows may the learner ask about?",
        meaning=(
            "The active-learning pool contains unlabelled rows that may join training after annotation. Set the outer partitions before running queries so development and final evaluation cases never become pool candidates.",
            "Pool membership and annotation budget are separate. A large pool does not give the model permission to query every case or to make guesses into labels.",
        ),
        case=WorkedCase(
            "The two least certain held-out cases stay outside the query pool",
            "A model has four labelled training observations and the five other rows below. Higher priority would prompt review if the row were eligible. The review budget is two labels.",
            ("Row position", "Partition", "Annotation", "Query priority"),
            (
                ("4", "Train", "Missing", "0.46"),
                ("5", "Train", "Missing", "0.30"),
                ("6", "Train", "Missing", "0.41"),
                ("7", "Validation", "Recorded", "0.49"),
                ("8", "Test", "Recorded", "0.50"),
            ),
            "Only positions four, five and six qualify. Select four and six. The high scores for validation and test do not change eligibility.",
        ),
        walkthrough=(
            (
                "Form the candidate set first",
                "Intersect the training positions with rows whose annotation is missing. The intersection contains four, five and six.",
            ),
            (
                "Rank only eligible rows",
                "Sort their priorities and take two. The top scores are 0.46 and 0.41.",
            ),
            (
                "Track the effect of accepted annotations",
                "After valid labels are supplied, those accepted rows leave the pool. They can be used when fitting the next training round.",
            ),
        ),
        why=(
            "Giving reviewers test candidates can quietly turn independent outcomes into training data.",
            "Comparing methods at equal label budgets is useful only if they start from the same initial labelled set, candidate pool and held-out evaluation.",
        ),
        read=(
            (
                "Check the reported scope",
                "Read the training pool size, known labels, requested batch size and budget remaining.",
            ),
            (
                "Track persistent identities",
                "Verify how the row positions correspond to the data snapshot. Keep stable IDs for human review.",
            ),
        ),
        technical=(
            "BuildML builds the pool from missing labels inside the declared training partition. Query positions refer to the current dataset's row order, so preserve it through annotation.",
            "If samples share a person, device or event, partition using the appropriate grouping before selecting requests. Diversity within a batch does not repair a leaking outer split.",
        ),
        adapt=(
            (
                "Set aside data for evaluation first",
                "Use group or ordered partitions when your deployment requires them. Keep the labelled test outcomes private to scoring.",
            ),
            (
                "Choose an annotation policy and baseline",
                "Compare to random or stratified annotation under the same spend and check who is missing from the initial pool.",
            ),
        ),
        pitfalls=(
            (
                "Ranking all missing labels across the dataset",
                "Filter to training before ranking any candidates.",
            ),
            (
                "Equating request count with accepted label count",
                "Record deferred or invalid returns separately from committed annotations.",
            ),
        ),
        exercise=(
            "If test row eight loses its recorded annotation, does it join the query pool?",
            "No. A test row still lies outside training. Decide separately how to report its missing evaluation outcome.",
        ),
        python=(
            "Rank and choose the two eligible training positions.",
            """candidates = [(4, "train", .46), (5, "train", .30), (6, "train", .41),
              (7, "validation", .49), (8, "test", .50)]
pool = [(pos, score) for pos, part, score in candidates if part == "train"]
batch = sorted(pool, key=lambda candidate: candidate[1], reverse=True)[:2]
print("Selected positions:", [pos for pos, _ in batch])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Fraction of the eligible pool requested",
                    "Two selected positions out of three eligible positions.",
                    fraction("2", "3"),
                ),
            ),
        ),
    ),
    "activelearning-human-labels": reviewed_lesson(
        question="What do you do with a query that reviewers cannot agree on?",
        meaning=(
            "An active-learning query prioritizes examples for annotation. Its scores describe a selection strategy. The accepted labels still come from the project's human or verified data-source process.",
            "Give reviewers the source context and class definitions. If they disagree or the evidence is insufficient, leave the case pending until the project can justify a label.",
        ),
        case=WorkedCase(
            "One disputed inspection stays in the pool",
            "A quality team reviews three requested locations. Its process commits only agreed labels and defers cases that need a second inspection.",
            ("Location", "First review", "Second review", "Action"),
            (
                ("18", "Scratch", "Scratch", "Commit scratch"),
                ("42", "Dent", "Scratch", "Defer"),
                ("53", "Clear", "Clear", "Commit clear"),
            ),
            "Two valid labels can be added now. Location 42 remains unlabelled while the team resolves the disagreement.",
        ),
        walkthrough=(
            (
                "Verify the requested record",
                "Present the actual measurement or image for the saved identity. Check that the data has not changed between query and response.",
            ),
            (
                "Apply the agreed label rule",
                "Commit scratch for 18 and clear for 53. Keep 42 pending because the two inspectors disagree.",
            ),
            (
                "Record the spend and model update",
                "Track valid committed labels separately from reviewer time. Refit the estimator only at the defined point in the workflow.",
            ),
        ),
        why=(
            "Using the current model's guesses as if they were verified labels can reinforce the model's errors, especially on ambiguous examples.",
            "Disagreement can reveal gaps in the annotation instructions. Clarify the scheme and measure reviewer consistency as more labels are acquired.",
        ),
        read=(
            (
                "Check label provenance",
                "Keep the annotation rule, reviewer decision and case identity in an appropriate audit record.",
            ),
            (
                "Check the returned result",
                "Read accepted labels, remaining budget and whether a refit occurred. Inspect pending cases before requesting another batch.",
            ),
        ),
        technical=(
            "BuildML annotation accepts labels for queried or eligible training positions under the fitted plan. Missing or configured unlabelled markers cannot stand in for a committed label.",
            "The model's uncertainty is used to choose what gets reviewed. The labels and policy for agreement are supplied by the workflow, which can account for ambiguous or out-of-scope cases.",
        ),
        adapt=(
            (
                "Write a concise labelling guide",
                "Include common borderline examples, class definitions and when to abstain.",
            ),
            (
                "Use a reproducible adjudication process",
                "Define who settles disagreement and when accepted evidence is entered into a new training round.",
            ),
        ),
        pitfalls=(
            (
                "Filling deferred answers with model predictions",
                "Keep the original missing state until you have an accepted outcome.",
            ),
            (
                "Using a display index as a row position",
                "Map saved identifiers back to the exact currently aligned records before submitting labels.",
            ),
        ),
        exercise=(
            "Would you assign the most probable model class to location 42 to keep the batch moving?",
            "Keep it unlabelled. Use the disagreement to request better evidence or adjudication under the project rules.",
        ),
        python=(
            "Select the cases where both reviewers supplied the same label.",
            """reviews = [(18, "scratch", "scratch"), (42, "dent", "scratch"), (53, "clear", "clear")]
accepted = {pos: first for pos, first, second in reviews if first == second}
pending = [pos for pos, first, second in reviews if first != second]
print("Accepted:", accepted)
print("Pending:", pending)""",
        ),
    ),
    "activelearning-uncertainty": reviewed_lesson(
        question="How do you avoid spending the whole label budget on similar cases?",
        meaning=(
            "Uncertainty sampling assigns priority from one model's output. Committee sampling considers disagreement between models or stochastic predictions. A diversity method looks for coverage of the pool in the chosen representation.",
            "There is no direct conversion from a query score to label value. Measure whether the acquired labels improve the outcomes you care about.",
        ),
        case=WorkedCase(
            "Two nearly duplicated cases take both slots under least confidence",
            "One model reports its highest class probability for three unlabelled samples. A and B are almost identical views of one item. C is from a different product line.",
            ("Sample", "Largest class probability", "Least-confidence score", "Source"),
            (
                ("A", "0.52", "0.48", "Item 701"),
                ("B", "0.53", "0.47", "Item 701"),
                ("C", "0.63", "0.37", "Item 883"),
            ),
            "Least confidence ranks A then B. With two slots, a one-per-item rule can choose A and C. Compare both designs at the same label budget.",
        ),
        walkthrough=(
            (
                "Calculate the least-confidence priority",
                "Subtract the maximum class probability from one. A receives 0.48, the largest score.",
            ),
            (
                "Read similarity inside the batch",
                "A and B come from the same item, so the second annotation may add less information than it appears.",
            ),
            (
                "Compare another query policy",
                "Enforce known duplicate boundaries or test a diversity-aware strategy. Score models built from their accepted labels on the same held-out population.",
            ),
        ),
        why=(
            "A good ranking of uncertain cases can still yield a repetitive batch.",
            "If the initial classifier is confidently wrong on a population it rarely sees, pure uncertainty can avoid that population. Inspect the coverage of queried groups.",
        ),
        read=(
            (
                "Read the selected strategy and score direction",
                "Least confidence, class margin, entropy and committee disagreement rank cases for different reasons.",
            ),
            (
                "Inspect selected IDs and clusters",
                "Use group counts and feature neighbours to check whether the batch adds variety.",
            ),
        ),
        technical=(
            "Least confidence uses one minus the largest class probability. Margin scores use the gap between the top two probabilities. BALD compares predictive entropy with expected conditional entropy under stochastic model outputs.",
            "CoreSet uses distances in a representation, so irrelevant large-scale features can distort the notion of variety. Record the backend and whether its scoring path or a fallback supplied the result.",
        ),
        adapt=(
            (
                "Use a representation that supports your comparisons",
                "Scale or embed inputs using a training-only method and check distances against known duplicates.",
            ),
            (
                "Compare learning curves by label count",
                "Repeat different query strategies from comparable initial labelled sets. Evaluate against random acquisition and report variation across runs.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting a query score as probability the true class is wrong",
                "Use it as a priority under the strategy and verify actual labels separately.",
            ),
            (
                "Selecting a strategy from final test performance",
                "Choose on development data first and measure the frozen comparison independently.",
            ),
        ),
        exercise=(
            "If A and B are distinct objects but share a normal pattern, must they be removed as duplicates?",
            "No. Check whether group quotas, per-item uniqueness or a distance-based strategy matches your annotation objective.",
        ),
        python=(
            "Compare plain least-confidence selection with one per item.",
            """pool = [("A", .52, 701), ("B", .53, 701), ("C", .63, 883)]
ordered = sorted(pool, key=lambda row: row[1])
print("Least confidence:", [name for name, _, _ in ordered[:2]])
representatives = {}
for name, _, item in ordered:
    representatives.setdefault(item, name)
print("One per item:", list(representatives.values())[:2])""",
        ),
        worked_equations=(
            (
                equation(
                    "Least-confidence score for A",
                    "One minus zero point five two gives zero point four eight.",
                    "1",
                    "−",
                    "0.52",
                    "=",
                    "0.48",
                ),
            ),
        ),
    ),
    "activelearning-bundle-boundary": reviewed_lesson(
        question="How do you resume annotation without sending the same records twice?",
        meaning=(
            "An active-learning bundle saves the learner and the positions and budget used by its annotation state. Restore the dataset snapshot and the split separately before making another request.",
            "Check that positions still map to the same records after restore. A perfectly readable plan can refer to different records if the dataset was re-sorted.",
        ),
        case=WorkedCase(
            "A re-sort changes the identity at a previously queued position",
            "An inspection project saves a query for row position one. The following day someone loads a copy sorted by stock code instead of by inspection time.",
            ("Position", "Saved order ID", "Re-sorted ID"),
            (("0", "M-32", "M-11"), ("1", "M-11", "M-23"), ("2", "M-23", "M-32")),
            "Applying the old position in the new order would refer to M-23. The original query was for M-11. Recover the exact data snapshot before continuing.",
        ),
        walkthrough=(
            (
                "Save both types of workflow state",
                "Preserve the fitted plan with query history and remaining budget. Save the data, row order and split as separate state.",
            ),
            (
                "Verify a known requested row",
                "Check the stable identity associated with the saved position on the restored snapshot.",
            ),
            (
                "Resume only after a replay check",
                "Repeat a small query or check pool counts and positions before accepting annotations against the restored plan.",
            ),
        ),
        why=(
            "An annotation on a wrong record can corrupt training data even if all model and label types look correct.",
            "Replaying the pool state can also reveal lost accepted labels or a reset budget before work is duplicated.",
        ),
        read=(
            (
                "Read the plan and the restored snapshot together",
                "Check the number of known labels, remaining pool rows, fit strategy and budget.",
            ),
            (
                "Check stable identity and order",
                "Compare saved row IDs or a data version fingerprint. Resolve duplicate IDs before applying return labels.",
            ),
        ),
        technical=(
            "BuildML persists an active-learning plan separately from a Session checkpoint. Its pool and labelled position arrays rely on the same dataset representation and split upon restore.",
            "Use serialized artifacts only from a trusted source. Capture the annotation source and the snapshot version even when the bundle itself reloads successfully.",
        ),
        adapt=(
            (
                "Use persistent business identifiers for review",
                "Keep their mapping to positional row references along with a copy of the candidate snapshot.",
            ),
            (
                "Define a rollback check",
                "Verify a few annotated and unlabelled examples by ID and compare request counts and remaining spend.",
            ),
        ),
        pitfalls=(
            (
                "Resuming from an arbitrarily sorted table",
                "Use the saved dataset order and split before applying positional queries.",
            ),
            (
                "Restoring the estimator without annotation state",
                "Restore and check the matching learner plan and budget before making a new request.",
            ),
        ),
        exercise=(
            "The file contains the same three IDs after sorting. Does that prove row position one is safe?",
            "No. It proves membership only. Compare the identity at each saved position or restore the original order.",
        ),
        python=(
            "Show what a saved query position would select after sorting.",
            """saved_order = ["M-32", "M-11", "M-23"]
position = 1
print("Original queried ID:", saved_order[position])
print("ID after sorting:", sorted(saved_order)[position])""",
        ),
    ),
}
