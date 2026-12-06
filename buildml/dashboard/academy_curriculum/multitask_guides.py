"""Worked Academy cases for modelling several named targets together."""

from buildml.dashboard.academy_curriculum.equations import equation
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

MULTITASK_LESSONS = {
    "multitask-multi-output": reviewed_lesson(
        question="Does a shared model help both tasks that use the same input table?",
        meaning=(
            "A multi-output workflow predicts more than one target from a common feature table. It can train independent estimators, connect them in a chain or learn a shared representation with separate heads.",
            "Using a multi-output interface does not imply that all parameters are shared. Compare each target's performance under the candidate architectures.",
        ),
        case=WorkedCase(
            "Shared learning improves the delivery estimate and harms the cost estimate",
            "A team predicts delay in days and servicing cost in pounds. Both are regression targets. Compare two models on the same verified holdout.",
            ("Candidate", "Delay MAE", "Cost MAE"),
            (("Separate models", "1.4 days", "£20"), ("Shared representation", "1.2 days", "£30")),
            "The shared candidate reduces the delay error by 0.2 days and increases the cost error by £10. The two MAEs have different units, so their raw average cannot determine which release is preferable.",
        ),
        walkthrough=(
            (
                "Align the rows and metrics",
                "Score each candidate on the same records using compatible labels and appropriate units for each target.",
            ),
            (
                "Calculate each difference",
                "The delivery improvement is 0.2 days. The cost error increases from £20 to £30.",
            ),
            (
                "Apply agreed decision criteria",
                "Decide what error each workflow can tolerate. A fixed pass condition on both targets or a justified business cost model makes the trade-off reviewable.",
            ),
        ),
        why=(
            "Shared structure can help a task with little evidence or introduce negative transfer when objectives conflict.",
            "A single aggregate can conceal a degraded output. Showing the per-task result gives each downstream owner something to assess.",
        ),
        read=(
            (
                "Inspect what was actually shared",
                "Read the method, backend, target names, feature scope and whether the candidates have independent or shared estimator state.",
            ),
            (
                "Read per-target evidence first",
                "Check units, support and performance at relevant subgroups before interpreting any aggregate.",
            ),
        ),
        technical=(
            "A sklearn-style multi-output wrapper fits separate models for each output. A chain can use earlier outputs in later models. Torch shared-trunk methods learn shared features with separate heads.",
            "Some backends require targets of a single task type. Check the selected capability before combining regression and classification targets.",
        ),
        adapt=(
            (
                "Name and prioritize the outputs",
                "Define targets and the downstream error that matters for each. Set acceptable thresholds or normalize with a justified common cost.",
            ),
            (
                "Compare architectures on identical evidence",
                "Start with independent models and compare fit cost and per-task performance when adding dependency or sharing.",
            ),
        ),
        pitfalls=(
            (
                "Combining unlike metric units into a raw score",
                "Assess each metric or justify a common scale explicitly.",
            ),
            (
                "Assuming a shared table requires shared model weights",
                "Use the architecture that fits your data and intended task trade-off.",
            ),
        ),
        exercise=(
            "If cost MAE must stay below £25, which candidate satisfies that limit?",
            "The separate models do. The shared candidate's lower delay error does not meet the stated cost requirement.",
        ),
        python=(
            "Measure the differences in each target's own units.",
            """separate = {"delay": 1.4, "cost": 20}
shared = {"delay": 1.2, "cost": 30}
print(f"Delay MAE change: {shared['delay'] - separate['delay']:+.1f} days")
print(f"Cost MAE change: {shared['cost'] - separate['cost']:+d} pounds")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Change in cost error",
                    "Thirty pounds minus twenty pounds is an increase of ten pounds.",
                    "30",
                    "−",
                    "20",
                    "=",
                    "10",
                ),
            ),
        ),
    ),
    "multitask-chain": reviewed_lesson(
        question="How can a mistake on the first target change the second prediction?",
        meaning=(
            "A prediction chain orders the targets. The first estimator uses the original features. A later estimator also receives one or more preceding predictions when it scores a new observation.",
            "The order changes which dependencies are available to each model. Useful dependence can improve a later task, and an early error can propagate.",
        ),
        case=WorkedCase(
            "The second-visit prediction changes when the repair category is wrong",
            "An illustrative chain predicts seal or motor repair first. For otherwise identical inputs its second node estimates a return visit probability of 0.70 if it receives seal and 0.30 if it receives motor. The recorded repair was seal.",
            ("Which category enters the second node", "Category", "Estimated visit probability"),
            (
                ("Predicted category", "motor", "0.30"),
                ("Recorded category for comparison only", "seal", "0.70"),
            ),
            "The deployable chain gives 0.30. Feeding the known category during test would make it look as if the second node had information that is unavailable at prediction time.",
        ),
        walkthrough=(
            (
                "Set the prediction order",
                "Put the repair category before the second-visit estimate in this example.",
            ),
            (
                "Follow inference using predicted values",
                "The first stage predicts motor, so the next stage uses motor and gives 0.30.",
            ),
            (
                "Compare with alternatives",
                "Evaluate the reversed chain and independent models on the same held-out rows. Read second-node errors where the first stage made a mistake.",
            ),
        ),
        why=(
            "A prediction can carry useful information about another output. It can also carry an earlier model's mistake into the next task.",
            "A large gap between results with observed versus predicted earlier outputs can reveal a fragile chain.",
        ),
        read=(
            (
                "Read the declared order",
                "Confirm all target names appear once and identify what earlier outputs each stage can consume.",
            ),
            (
                "Compare errors conditional on earlier stages",
                "Check the later estimator on correct and incorrect earlier predictions using the true deployment input pattern.",
            ),
        ),
        technical=(
            "In the core sklearn chain path, earlier true labels can supply the later stages during fitting, while inference uses preceding model predictions. This creates a change in the quality of the extra input.",
            "A different chain procedure can use out-of-fold intermediate predictions during fit. Check what the chosen implementation and configuration actually use.",
        ),
        adapt=(
            (
                "Compare a small candidate set of orders",
                "Choose orders using development evidence and include independent output models as a baseline.",
            ),
            (
                "Check dependencies at serving time",
                "Trace each target and verify that the workflow only receives the upstream output it can actually produce.",
            ),
        ),
        pitfalls=(
            (
                "Feeding a real upstream label to a chain during holdout scoring",
                "Use the earlier stage's prediction unless the true value is actually known in production.",
            ),
            (
                "Picking an order exclusively from the final holdout",
                "Use validation to select and independently score the locked order.",
            ),
        ),
        exercise=(
            "If the first model predicted seal, what would the second node return in this example?",
            "It would return 0.70. Verify from actual holdout predictions how often that branch is reached.",
        ),
        python=(
            "Read the displayed second-stage decision with each first-stage input.",
            """visit = {"seal": .70, "motor": .30}
print(f"At inference: {visit['motor']:.2f}")
print(f"With the recorded label: {visit['seal']:.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Illustrative downstream difference",
                    "Zero point seven minus zero point three equals zero point four.",
                    "0.70",
                    "−",
                    "0.30",
                    "=",
                    "0.40",
                ),
            ),
        ),
    ),
    "multitask-target-roles": reviewed_lesson(
        question="Which columns belong to the result, and which may enter the predictor?",
        meaning=(
            "Feature columns are known when a prediction is produced. Targets describe the outcomes the model should predict. Assign roles before constructing the modelling table.",
            "BuildML's classical Session fit expects one target. The multitask path accepts multiple named targets through roles or explicit target arguments.",
        ),
        case=WorkedCase(
            "A later outcome becomes leakage if it enters the input table",
            "A device workflow predicts an alarm count after seven days and after thirty days. At issue time the machine age and its current temperature are known.",
            ("Column", "Role", "Known at issue time"),
            (
                ("Age", "Feature", "Yes"),
                ("Temperature", "Feature", "Yes"),
                ("Seven-day alarms", "Target", "No"),
                ("Thirty-day alarms", "Target", "No"),
            ),
            "Both outcome columns belong in the multi-output contract and are excluded from predictors. Measure each forecast horizon separately.",
        ),
        walkthrough=(
            (
                "Sketch the information boundary",
                "List what is available at issuance and what arrives through future follow-up.",
            ),
            (
                "Assign and verify roles",
                "Set the two input columns as features and both alarm outcomes as targets.",
            ),
            (
                "Choose the suitable fitting path",
                "Use the multitask facade for both targets. If choosing separate classical fits, exclude the other future target from each model's inputs.",
            ),
        ),
        why=(
            "An outcome can be accidentally consumed as a predictor if it looks like another numeric measurement.",
            "A prediction object with named targets makes it easier to attach each result to the right evaluation and downstream action.",
        ),
        read=(
            (
                "Check the feature and target lists",
                "Verify that identifiers or future outcomes did not slip into the fitted features.",
            ),
            (
                "Check holdout timing and target units",
                "Ensure each outcome had time to mature and interpret the metrics in the proper horizon.",
            ),
        ),
        technical=(
            "Both targets may use common features while representing different horizons or tasks. The split and target maturity rules must account for the longest required horizon.",
            "Explicit target arguments do not make target-derived features safe. Inspect the full feature pipeline for dependencies on future outcomes.",
        ),
        adapt=(
            (
                "Define complete target windows",
                "Check what missing records mean for each outcome and retain unresolved cases until their follow-up is known.",
            ),
            (
                "Test role assignments with a small fit",
                "Inspect the saved feature and target names and score a row where the two expected outputs differ.",
            ),
        ),
        pitfalls=(
            (
                "Feeding the seven-day actual while issuing both predictions today",
                "Leave future outcomes outside the input frame unless the problem definition legitimately uses a later origin.",
            ),
            (
                "Expecting a classical fit to choose one of several target columns",
                "Select the correct roles and fit method explicitly.",
            ),
        ),
        exercise=(
            "If thirty-day forecasts are issued after day seven closes, could the observed seven-day count be used?",
            "Potentially. It must be available at the new issuance time. Define a new prediction task and backtest that information boundary explicitly.",
        ),
        python=(
            "Show the feature and target names for the original issue-time workflow.",
            """roles = {"age": "feature", "temperature": "feature",
         "alarms_7d": "target", "alarms_30d": "target"}
for role in ("feature", "target"):
    print(role, [name for name, assigned in roles.items() if assigned == role])""",
        ),
    ),
    "multitask-bundle-boundary": reviewed_lesson(
        question="How can you catch a swapped output after restoring a fitted model?",
        meaning=(
            "A multi-task bundle preserves a fitted model with its ordered target contract and class decoders where appropriate. Restore the compatible feature pipeline and dataset or evaluate a prepared replay batch.",
            "Compare results under their target names. Two equally sized prediction arrays can be different tasks with different meanings or units.",
        ),
        case=WorkedCase(
            "A mixed-up handoff exchanges two plausible output labels",
            "A service model predicts contact required and replacement required. On an acceptance record, the correct predictions differ between the two binary tasks.",
            ("Output name", "Reference result", "Swapped result"),
            (("Contact required", "Yes", "No"), ("Replacement required", "No", "Yes")),
            "Both workflows report one positive and one negative. A named replay catches the mismatch that an aggregate count would miss.",
        ),
        walkthrough=(
            (
                "Inspect the saved task contract",
                "Read the ordered target names and their types and check class mapping.",
            ),
            (
                "Prepare the expected input representation",
                "Use the same features and transformations. Choose acceptance cases that yield different outputs across tasks.",
            ),
            (
                "Compare task outputs by record",
                "Check named predictions and values after restoring the model. Investigate if an output has moved between names.",
            ),
        ),
        why=(
            "A correct number attached to the wrong contract can trigger the wrong operational action.",
            "Checking distinct outputs makes reordering visible even when an aggregate metric or count stays equal.",
        ),
        read=(
            (
                "Read the bundle format and model types",
                "Verify estimator, target columns and the format for each prediction.",
            ),
            (
                "Read the function response as named data",
                "Compare by task and row identity. Inspect probability column order when consumers use probabilities.",
            ),
        ),
        technical=(
            "The multi-task artifact includes fitted state separate from Session data and splits. Load a serialized artifact only when you trust its origin.",
            "Some task heads use different decoding rules or output scales. Feature and task ordering both matter when serving an estimator trained across multiple outputs.",
        ),
        adapt=(
            (
                "Create a named acceptance record",
                "Choose a case with distinct outcomes by task and retain expected labels, units and numerical tolerances.",
            ),
            (
                "Check the consumer's output mapping",
                "Exercise the API or report that uses these named predictions before accepting the handoff.",
            ),
        ),
        pitfalls=(
            (
                "Comparing only output width",
                "Assert names, row identities and values for each task.",
            ),
            (
                "Dropping target metadata from the serving wrapper",
                "Preserve the expected ordering and mapping when building the downstream response.",
            ),
        ),
        exercise=(
            "Could a bundle pass a check of total positive counts and still fail a replay?",
            "Yes. The example has one positive in both outputs, but the positive belongs to the wrong task after swapping.",
        ),
        python=(
            "Save and restore a two-target fixture, then compare named predictions.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"x": list(range(40)), "contact": [0, 1] * 20,
                      "replace": [0, 0, 1, 1] * 10})
def prepared():
    s = Session.ingest(frame).set_roles({"contact": "target", "replace": "target"})
    return s.split(test_size=.25, random_state=0)

s = prepared()
s.multitask.fit(method="multi_output", task="classification")
before = s.multitask.predict(partition="test").predictions
with TemporaryDirectory() as directory:
    path = s.multitask.save_bundle(Path(directory) / "tasks")
    restored = prepared().multitask.load_bundle(path, trusted=True)
    after = restored.multitask.predict(partition="test").predictions
    print("Target names:", sorted(after))
    print("Same named predictions:", before == after)""",
        ),
    ),
}
