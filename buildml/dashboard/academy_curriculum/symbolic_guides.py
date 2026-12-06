"""Worked Academy cases for explicit rules and model constraints."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

SYMBOLIC_LESSONS = {
    "symbolic-rules": reviewed_lesson(
        question="Which instruction applies when a row matches two rules?",
        meaning=(
            "A declared rule checks one or more conditions on the input and supplies a result when they all match. A rule list also needs a way to choose among matches and a fallback for rows with none.",
            "BuildML gives higher priorities precedence for declared rules. A lower-priority match can still appear in the trace even when a different rule supplies the prediction.",
        ),
        case=WorkedCase(
            "Two rules match a low-stock item with a confirmed replacement",
            "Send items with fewer than five units for review, except when a replacement shipment is confirmed.",
            ("Rule", "Condition", "Priority", "Action"),
            (
                ("Receiving", "Confirmed shipment and fewer than five units", "20", "Wait"),
                ("Low stock", "Fewer than five units", "10", "Review"),
                ("Fallback", "No match", "Not ranked", "Keep"),
            ),
            "For three units with a confirmed shipment, both rules match. Receiving takes priority, so the action is Wait. Check the action at exactly five units too.",
        ),
        walkthrough=(
            (
                "Check the row",
                "Use units 3 and a confirmed shipment. Both conditions in the receiving rule are true.",
            ),
            (
                "Resolve the overlap",
                "Low stock also matches. It has priority 10, below Receiving at 20.",
            ),
            (
                "Read the fallback",
                "At five units neither rule fires. A declared fallback makes the action explicit.",
            ),
        ),
        why=(
            "An ordered list makes business exceptions reviewable. A change in priority can alter decisions without changing feature data.",
            "Checking overlaps, boundaries and defaults catches mistakes that testing only typical rows will miss.",
        ),
        read=(
            (
                "Start with the chosen rule",
                "Check the rule ID and predicate values behind the action.",
            ),
            (
                "Inspect all fires",
                "Review matches below the winner and count fallback decisions across a representative batch.",
            ),
        ),
        technical=(
            "All antecedents in one rule must match. Declared rules sort by descending priority, using rule ID to break priority ties.",
            "The list is a decision policy over the supplied columns. A trace says which predicates matched and how the list applied its ordering.",
        ),
        adapt=(
            (
                "Give exceptions distinct priorities",
                "Write boundary examples for each overlap and include the intended action.",
            ),
            (
                "Validate input units and types",
                "Specify how to handle values outside the expected range, missing fields and unrecognized categories.",
            ),
        ),
        pitfalls=(
            (
                "Relying on the order of your input list for equal priorities",
                "Give any meaningful precedence its own explicit priority.",
            ),
            (
                "Treating missing status as confirmed",
                "Choose a fallback for missing or ambiguous status and test it in representative data.",
            ),
        ),
        exercise=(
            "Which action applies to four units without a confirmed shipment?",
            "Review. Low stock matches and Receiving does not.",
        ),
        python=(
            "Check the overlap and boundary with the declared rule evaluator.",
            """import pandas as pd
from buildml import Session

frame = pd.DataFrame({"units": [3, 4, 5], "confirmed": [1, 0, 1],
                      "action": ["Wait", "Review", "Keep"]})
s = Session.ingest(frame).set_roles({"units": "feature", "confirmed": "feature", "action": "target"})
s.inject_split(train_indices=[0, 1], test_indices=[2])
rules = [
    {"rule_id": "low_stock", "if": [{"column": "units", "op": "<", "value": 5}],
     "then": "Review", "priority": 10},
    {"rule_id": "receiving", "if": [{"column": "units", "op": "<", "value": 5},
                                    {"column": "confirmed", "op": "==", "value": 1}],
     "then": "Wait", "priority": 20},
]
s.symbolic.fit(source="declared", rules=rules, default_consequent="Keep")
result = s.symbolic.predict(partition="all", return_traces=True)
print("Actions:", list(result.predictions))""",
        ),
    ),
    "symbolic-induction": reviewed_lesson(
        question="Is this rule a domain policy or a pattern learned from labeled data?",
        meaning=(
            "Declared rules encode decisions someone supplied. Induced rules estimate patterns from the labels and features in the fitting data.",
            "The same threshold can come from either source. Record its provenance to decide when the threshold can be refitted and how to validate it.",
        ),
        case=WorkedCase(
            "A learned cut between four and six differs from a policy cutoff of seven",
            "Training examples at 2 and 4 have label Routine. Examples at 6 and 8 have label Inspect. The current policy triggers inspection above 7.",
            ("Held-out reading", "Depth-one tree at 5", "Declared threshold above 7"),
            (("6.5", "Inspect", "Routine"), ("8.0", "Inspect", "Inspect")),
            "The disagreement at 6.5 gives the reviewer a concrete case. Check the held-out outcome and the reason for the policy before acting on the learned split.",
        ),
        walkthrough=(
            (
                "Fit the candidate rule",
                "For the toy training rows a split halfway between 4 and 6 separates both labels.",
            ),
            (
                "Keep evaluation separate",
                "Use 6.5 and 8 only for comparison. Its actual label should be kept outside the fit.",
            ),
            (
                "Read the provenance",
                "The tree captures the supplied training labels. The existing policy still represents a human choice.",
            ),
        ),
        why=(
            "A learned threshold can go stale as the measurement process changes. A declared rule can have a separate obligation behind it.",
            "Comparing the two on the same held-out population shows where judgement is needed.",
        ),
        read=(
            (
                "Read source and complexity",
                "Check whether the rules came from a caller, a tree, a decision list or an optional inducer.",
            ),
            (
                "Check coverage and errors",
                "Report how many holdout rows hit a learned rule or a fallback and where the rule disagrees with policy.",
            ),
        ),
        technical=(
            "BuildML's tree route derives rules from trained decision paths. Its classification decision-list route covers rows sequentially and can use an explicit fallback.",
            "The fitting split must exclude the rows you use to report generalization. Class weights, depth and support limits can affect the rule list.",
        ),
        adapt=(
            (
                "Search plausible thresholds on training",
                "Use domain units and bound complexity before trying alternatives on validation.",
            ),
            (
                "Investigate disagreement cases",
                "Read a few records near each decision boundary and document what should happen there.",
            ),
        ),
        pitfalls=(
            (
                "Treating a learned split as a safety limit",
                "Review its data source and check any external requirements before adopting it.",
            ),
            (
                "Refitting after looking at test outcomes",
                "Reserve independent data for the final evaluation of the resulting rule set.",
            ),
        ),
        exercise=(
            "If the declared cutoff becomes above 6, where would the methods still disagree?",
            "Between the tree split at 5 and the new cutoff at 6, including 6 under the strict policy comparison.",
        ),
        worked_equations=(
            (
                equation(
                    "Midpoint between the two nearest opposing labels",
                    "Four plus six divided by two is five.",
                    fraction(("row", "4", "+", "6"), "2"),
                    "=",
                    "5",
                ),
            ),
        ),
        python=(
            "Compare the fitted split with the existing decision threshold.",
            """from sklearn.tree import DecisionTreeClassifier

train = [[2], [4], [6], [8]]
tree = DecisionTreeClassifier(max_depth=1, random_state=0)
tree.fit(train, ["Routine", "Routine", "Inspect", "Inspect"])
print("Learned cutoff:", tree.tree_.threshold[0])
for value, fitted in zip([6.5, 8.0], tree.predict([[6.5], [8.0]])):
    policy = "Inspect" if value > 7 else "Routine"
    print(value, fitted, policy)""",
        ),
    ),
    "symbolic-traces": reviewed_lesson(
        question="How do you investigate a decision that used the fallback or matched several rules?",
        meaning=(
            "The trace records the final choice, the selected rule when there is one, and the other matches considered for the row.",
            "Examine the firing and fallback evidence before changing a rule. Low support, missing input and conflicting predicates produce different problems.",
        ),
        case=WorkedCase(
            "An overlap and a fallback need different repairs",
            "In a returns queue, Damaged means Inspect. A priority exception sends paid replacement requests to Replace. When no rule fires the item is queued.",
            ("Request", "Fired rules", "Selected rule", "Action"),
            (
                ("Damaged with paid replacement", "Replacement, Damaged", "Replacement", "Replace"),
                ("Damaged only", "Damaged", "Damaged", "Inspect"),
                ("Neither flag", "None", "None", "Queue"),
            ),
            "For the first row examine the order of the two matches. For the last row check whether Queue is an appropriate default before adding a new rule.",
        ),
        walkthrough=(
            (
                "Pair each trace with its request",
                "Keep a row ID and preserve the ordering of the evaluation input.",
            ),
            (
                "Separate matches from outcomes",
                "The first row matches two rules, but only the higher-priority replacement rule determines its action.",
            ),
            (
                "Review fallback cases",
                "A row with no matches follows the fallback. Check for a missing flag or a valid request outside the current rules.",
            ),
        ),
        why=(
            "Traces make inherited priorities inspectable when an outcome surprises the operator.",
            "Aggregating coverage, collision and fallback counts helps you find changes in input data before reading samples of affected records.",
        ),
        read=(
            (
                "Check the selected rule ID",
                "Compare with the corresponding rule definition and expected decision for the input.",
            ),
            (
                "Check unmatched and conflicting rows",
                "Read representative rows and count outcomes by policy version.",
            ),
        ),
        technical=(
            "Ordinary ordered evaluation can collect all matching rule IDs and select the first match by the knowledge base order.",
            "A trace is execution evidence. It does not tell you whether the rule set is fair, whether its predicates are causal, or whether another policy is better.",
        ),
        adapt=(
            (
                "Log only fields you need",
                "Use row identifiers and rule IDs to audit decisions without copying unnecessary input values.",
            ),
            (
                "Add replay fixtures",
                "Test an overlap, a boundary and a no-match record after each policy change.",
            ),
        ),
        pitfalls=(
            (
                "Counting every matched rule as the chosen action",
                "Count predictions by selected rule and collect other matches separately.",
            ),
            (
                "Treating high rule coverage as validation",
                "Compare decisions with expected outcomes and evaluate defaults as well as covered rows.",
            ),
        ),
        exercise=(
            "If a priority change chooses Damaged on the first request, should the set of matches also change?",
            "No. The conditions are unchanged. The chosen rule changes because the order changed.",
        ),
        python=(
            "Distinguish the first match from the full set of matches.",
            """rules = [("Replacement", 20, "Replace"), ("Damaged", 10, "Inspect")]
for flags in [(True, True), (False, True), (False, False)]:
    firing = [rule for rule, flag in zip(rules, flags) if flag]
    firing.sort(key=lambda rule: rule[1], reverse=True)
    chosen = firing[0] if firing else (None, 0, "Queue")
    print("Fired:", [rule[0] for rule in firing], "Action:", chosen[2])""",
        ),
    ),
    "neuro-symbolic-hybrid": reviewed_lesson(
        question="How do you tell which decisions a rule changes after a model predicts?",
        meaning=(
            "A constraint overlay can change a model's proposed label when a hard rule applies. A rules-as-features model uses rule indicators as inputs, where they can influence the fit without dictating each result.",
            "Constraint repair is a separate workflow. Read the configured mode and compare the base and final predictions for the same rows.",
        ),
        case=WorkedCase(
            "An unconfirmed delivery goes to manual review even with a high model score",
            "A fitted model proposes Auto for three documents. A hard rule sends unconfirmed documents to Review.",
            ("Document", "Confirmed", "Base choice", "Final choice"),
            (
                ("A", "Yes", "Auto", "Auto"),
                ("B", "No", "Auto", "Review"),
                ("C", "Yes", "Auto", "Auto"),
            ),
            "One of three choices changed. Check whether the override matched policy and measure how often it introduces extra manual work.",
        ),
        walkthrough=(
            (
                "Record the base decision",
                "Keep the three unconstrained choices for a direct before-and-after comparison.",
            ),
            ("Apply the hard rule", "Document B is unconfirmed and moves from Auto to Review."),
            (
                "Evaluate the consequence",
                "One changed decision out of three is an override rate of about 33.3%. Measure policy violations and prediction errors separately.",
            ),
        ),
        why=(
            "A model score and a business requirement can answer different questions. Seeing both decisions helps locate the source of incorrect outcomes.",
            "A rule change can shift the workload or subgroup results without modifying the fitted model.",
        ),
        read=(
            (
                "Compare paired predictions",
                "Read base and final labels on the same population, with the triggering rule when available.",
            ),
            (
                "Inspect performance after the overlay",
                "Report accuracy or task loss alongside override and constraint metrics.",
            ),
        ),
        technical=(
            "Hard overlays have a defined decision stage after base predictions. Rules-as-features instead change the inputs fitted by the estimator.",
            "Exact constraint backends and other repair strategies have different availability and feasibility behavior. Verify the configured solver before making guarantees about the result.",
        ),
        adapt=(
            (
                "Declare the override boundary",
                "Specify which requirements are hard, who owns them and how to resolve conflicting constraints.",
            ),
            (
                "Evaluate deployment costs",
                "Compare a matched baseline with the hybrid by subgroup and calculate the review workload.",
            ),
        ),
        pitfalls=(
            (
                "Keeping only the final prediction",
                "Retain enough information to audit interventions on validation and production.",
            ),
            (
                "Treating a rule-derived feature as enforced policy",
                "Test actual decisions on cases where a hard requirement must apply.",
            ),
        ),
        exercise=(
            "If the model already sends B to Review, how many predictions change?",
            "None. The hard rule can still match B, but it agrees with the base decision.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Override rate",
                    "One changed action divided by three actions is about thirty-three point three percent.",
                    fraction("1", "3"),
                    "≈",
                    "33.3%",
                ),
            ),
        ),
        python=(
            "Compare base and constrained choices.",
            """confirmed = [True, False, True]
base = ["Auto"] * 3
final = [choice if flag else "Review" for choice, flag in zip(base, confirmed)]
overrides = sum(old != new for old, new in zip(base, final))
print("Final:", final)
print(f"Override rate: {overrides / len(base):.1%}")""",
        ),
    ),
    "symbolic-bundle-boundary": reviewed_lesson(
        question="Can another Session reproduce the decisions and identify the rule behind each one?",
        meaning=(
            "A symbolic bundle saves the fitted rule or hybrid plan. It carries the decision logic and metadata used by that plan.",
            "The receiver needs a compatible dataset and the applicable preprocessing and split. A Session checkpoint and the symbolic artifact cover different parts of that handoff.",
        ),
        case=WorkedCase(
            "A restored threshold rule makes the same decisions for three readings",
            "Fit one declared rule, send readings above 4 to Review, with a Keep fallback. Reopen the fitted artifact to score 3, 4 and 6.",
            ("Reading", "Expected action", "Trace"),
            (("3", "Keep", "Fallback"), ("4", "Keep", "Fallback"), ("6", "Review", "high")),
            "The boundary at exactly 4 should reproduce as well as the result at 6. Check both the prediction values and the selected rule IDs.",
        ),
        walkthrough=(
            ("Save the applied plan", "Use the symbolic bundle for the rule set and its fallback."),
            (
                "Reattach prepared inputs",
                "Present the same column, units and three values in the receiving Session.",
            ),
            (
                "Compare decisions and chosen rules",
                "A match on the two fallback rows plus the rule hit checks both branches.",
            ),
        ),
        why=(
            "Moving to a different preprocessing plan can shift where a predicate fires even when the loaded rule text is correct.",
            "An exact small replay also catches label conversions or changes in the action assigned to uncovered records.",
        ),
        read=(
            (
                "Read artifact provenance",
                "Check the type of plan and where the supplied or induced rules came from.",
            ),
            (
                "Read trace parity",
                "Compare outcome order, fallback decisions and chosen IDs on an identified fixture.",
            ),
        ),
        technical=(
            "A declared rule can be used with compatible inputs without fitting a new classifier. A hybrid plan can include a fitted estimator and requires its feature contract.",
            "The symbolic bundle serializes fitted Python objects. Load a bundle only from a source you trust.",
        ),
        adapt=(
            (
                "Include difficult boundary rows",
                "Use near-threshold values plus overlap and no-match cases for your own rule list.",
            ),
            (
                "Keep the model and data workflow together",
                "Record the associated transformation choices and verified outputs with the artifact.",
            ),
        ),
        pitfalls=(
            (
                "Assuming Session restoration automatically includes a symbolic plan",
                "Check which artifact contains the decision logic you need.",
            ),
            (
                "Comparing only an aggregate accuracy score",
                "Compare row-level predictions and traces in a fixed order.",
            ),
        ),
        exercise=(
            "If the prediction labels match but one selected rule ID changes, is the replay exact?",
            "No. Different rules can yield the same action. Check the restored priorities and input contract.",
        ),
        python=(
            "Restore a declared plan and compare its outputs and traces.",
            """from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"reading": [3, 4, 6], "action": ["Keep", "Keep", "Review"]})
roles = {"reading": "feature", "action": "target"}
s = Session.ingest(frame).set_roles(roles)
s.inject_split(train_indices=[0, 2], test_indices=[1])
s.symbolic.fit(source="declared", rules=[
    {"rule_id": "high", "if": [{"column": "reading", "op": ">", "value": 4}],
     "then": "Review"},
], default_consequent="Keep")
with TemporaryDirectory() as directory:
    bundle = s.symbolic.save_bundle(Path(directory) / "rules")
    restored = Session.ingest(frame).set_roles(roles)
    restored.symbolic.load_bundle(bundle, trusted=True)
    before = s.symbolic.predict(partition="all", return_traces=True)
    after = restored.symbolic.predict(partition="all", return_traces=True)
    print("Actions:", list(after.predictions))
    print("Matched trace IDs:", [t.chosen_rule_id for t in before.traces]
          == [t.chosen_rule_id for t in after.traces])""",
        ),
    ),
}
