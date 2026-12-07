"""Worked Academy cases for voting, stacking, blending and ensemble handoff."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

ENSEMBLE_LESSONS = {
    "ensemble-voting-vs-single-tree": reviewed_lesson(
        question="When does averaging probabilities make a different decision from voting on labels?",
        meaning=(
            "A voting ensemble combines predictions from separately defined estimators. A random forest is itself an ensemble of trees. A single random forest can be a strong baseline in a comparison with a voting ensemble.",
            "Hard voting counts the predicted labels. Soft voting combines the predicted class probabilities before selecting a class. The same component models can therefore produce different final labels.",
        ),
        case=WorkedCase(
            "Two votes for a fault become a clear decision under probability averaging",
            "Three classifiers report probabilities for a single alert. Treat 0.50 as the boundary for the individual decision and give the three models equal votes.",
            ("Model", "Fault probability", "Hard decision"),
            (
                ("Regularized linear", "0.52", "Fault"),
                ("Random forest", "0.51", "Fault"),
                ("Shallow tree", "0.10", "Clear"),
            ),
            "Hard voting chooses fault by two votes to one. The mean probability is about 0.377, so soft voting chooses clear. Evaluate both decisions on the review objective and holdout.",
        ),
        walkthrough=(
            (
                "Convert each score to its class",
                "The first two probabilities cross the boundary. The third produces a clear decision.",
            ),
            (
                "Average the matching probability columns",
                "Sum 0.52, 0.51 and 0.10, then divide by three. The combined fault probability is below 0.50.",
            ),
            (
                "Test for added value",
                "Run the forest by itself on the same cases with the same score definition. Measure whether the combined approach reduces useful errors at the review budget.",
            ),
        ),
        why=(
            "A third model with a very confident estimate can outweigh two barely positive estimates under soft voting.",
            "Combining models can help when their mistakes differ. It also adds compute and maintenance, so compare against the best individual setup.",
        ),
        read=(
            (
                "Verify class alignment and weights",
                "Check that each probability refers to the same label and that the weight order matches the named estimators.",
            ),
            (
                "Identify where voting changes the outcome",
                "Review disagreements by class, score range and operating mode to see if the ensemble offers a useful improvement.",
            ),
        ),
        technical=(
            "Probability averaging requires models with a compatible predict_proba interface. Similar scales and useful calibration help interpret each contribution. An average of calibrated scores need not itself be calibrated.",
            "A random forest fits randomized trees and averages their class probabilities. The learning algorithm and diversity mechanism differ from combining named component models.",
        ),
        adapt=(
            (
                "Set a strong single-model comparator",
                "Start with the strongest feasible component and use identical preprocessing boundaries and test records.",
            ),
            (
                "Measure accuracy alongside the operating cost",
                "Check latency, memory and whether voting improves the types of mistakes that matter.",
            ),
        ),
        pitfalls=(
            (
                "Averaging positive probabilities for different labels",
                "Match the class columns explicitly.",
            ),
            (
                "Choosing weights on the final test set",
                "Choose on development data and measure the frozen result independently.",
            ),
        ),
        exercise=(
            "What change would moving the shallow tree from 0.10 to 0.48 make?",
            "Hard voting remains fault. The new mean is about 0.503, so soft voting also chooses fault.",
        ),
        python=(
            "Compare an equal hard vote with equal probability averaging.",
            """from statistics import mean

fault = [.52, .51, .10]
average = mean(fault)
print("Hard vote for fault:", sum(p >= .5 for p in fault) > len(fault) / 2)
print(f"Soft fault score: {average:.3f}")
print("Soft vote for fault:", average >= .5)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Mean fault probability",
                    "Add zero point five two, zero point five one and zero point one, then divide by three.",
                    fraction(row("0.52", "+", "0.51", "+", "0.10"), "3"),
                    "≈",
                    "0.377",
                ),
            ),
        ),
    ),
    "ensemble-stacking-oof": reviewed_lesson(
        question="Which base predictions is the stacker allowed to learn from?",
        meaning=(
            "Stacking trains a second estimator on predictions from base estimators. To train that second estimator, make each base prediction for a row using a base model that did not fit on that row.",
            "A usual approach creates out-of-fold predictions inside training. The final prediction path uses base estimators refitted on the permitted training set and the fitted second estimator.",
        ),
        case=WorkedCase(
            "Three folds produce one prediction per training record",
            "There are six training records, split into three folds of two. Track which rows fit a temporary base model and which rows it predicts for the second estimator.",
            ("Iteration", "Fit base on", "Predict for second estimator"),
            (("A", "3, 4, 5, 6", "1, 2"), ("B", "1, 2, 5, 6", "3, 4"), ("C", "1, 2, 3, 4", "5, 6")),
            "All six training rows get one out-of-fold prediction from each base estimator. The final test set plays no role in composing that training matrix.",
        ),
        walkthrough=(
            (
                "Hold one fold out at a time",
                "In iteration A a temporary base model trains on rows three through six. It predicts only rows one and two for this matrix.",
            ),
            (
                "Put predictions back in row order",
                "Each model contributes one prediction per training row in this single-output illustration. Align them with that row's label.",
            ),
            (
                "Refit for inference and evaluate",
                "Fit the serving base models on the allowed training rows. Pass their predictions for the final holdout to the second estimator and measure the combined result.",
            ),
        ),
        why=(
            "An in-sample prediction can look highly accurate because a base model remembered its training row. A stacker can learn to trust that apparent accuracy.",
            "Out-of-fold predictions give the stacker information about performance on unseen examples, under the fold design. A folded design with entity or time overlap can still overstate performance.",
        ),
        read=(
            (
                "Inspect fold membership and features",
                "Trace which rows estimated each transformation and base model. Check grouping, ordering and the origin of each second-level feature.",
            ),
            (
                "Check the inference feature columns",
                "Match class ordering and base-model order from the training matrix when scoring the holdout.",
            ),
        ),
        technical=(
            "For a multiclass problem, a base can contribute several probability columns. The stacker's input definition must match the method's choice of prediction or probability columns.",
            "Group or temporal constraints belong inside the stacking folds as well as around the outer test. If the available estimator cannot satisfy the required boundaries, build compatible out-of-fold predictions separately.",
        ),
        adapt=(
            (
                "Choose folds that match your data",
                "Use entity-aware folds for repeated units and an appropriate ordered design for forecasting. Check that each class has enough training support.",
            ),
            (
                "Compare against simpler combination rules",
                "Measure tuning sensitivity, base fit count and performance on an independent set.",
            ),
        ),
        pitfalls=(
            (
                "Feeding predictions from bases trained on every row",
                "Construct second-level training inputs out of fold.",
            ),
            (
                "Learning imputation before every inner split",
                "Fit learned transformations inside each fold when they affect the base estimators.",
            ),
        ),
        exercise=(
            "Where should the base prediction for row five come from?",
            "From iteration C. Its base model fit on rows one to four, excluding row five.",
        ),
        python=(
            "Verify the fold boundaries and the coverage of the training rows.",
            """from collections import Counter

folds = [{1, 2}, {3, 4}, {5, 6}]
train = set.union(*folds)
predicted = Counter()
for held_out in folds:
    fitted = train - held_out
    assert not fitted & held_out
    predicted.update(held_out)
print("Rows scored once:", sorted(row for row, count in predicted.items() if count == 1))""",
        ),
    ),
    "ensemble-blending-holdout": reviewed_lesson(
        question="Where does blending get the data for the second estimator?",
        meaning=(
            "Blending reserves one internal holdout from the training partition. Base models fit on the remaining training rows. Their predictions for the internal holdout become the second estimator's inputs.",
            "The Session validation and test partitions remain available to evaluate the combined result. They should not serve as the blending holdout.",
        ),
        case=WorkedCase(
            "A one-fifth blending holdout leaves 80 rows for the first base fit",
            "A Session has 100 training records and 20 test records. Reserve one fifth of the training records to fit the blender. Assume all classes remain adequately represented.",
            ("Use", "Rows", "Origin"),
            (
                ("Initial base fitting", "80", "Session train"),
                ("Fit blender", "20", "Session train"),
                ("Final evaluation", "20", "Session test"),
            ),
            "The two sets of 20 do different jobs. One trains the blender on predictions that the initial bases made out of sample. The other measures the final combination.",
        ),
        walkthrough=(
            (
                "Split inside train",
                "Set aside 20 of the 100 training rows. Do not move the Session test into the blending holdout.",
            ),
            (
                "Fit in the required order",
                "Fit initial bases on 80 rows. Generate predictions on the internal holdout and fit the blender using those predictions and labels.",
            ),
            (
                "Read the refit choice",
                "If bases are refit on all 100 training rows for inference, score the outer test using this final combination. Record that refit choice with the result.",
            ),
        ),
        why=(
            "A single holdout fits fewer temporary base models than stacking, which can matter when each fit is expensive.",
            "It also gives the blender fewer labelled records. When important classes are rare, 20 rows may be too few to learn a stable mixture.",
        ),
        read=(
            (
                "Check sample support in both inner sets",
                "Look at class counts, time order and entity overlap before relying on the delivered test score.",
            ),
            (
                "Record the inference configuration",
                "Check whether the bases used for final prediction were refitted and how the blender will receive the component predictions.",
            ),
        ),
        technical=(
            "The installed Session blending workflow discloses the holdout fraction and whether bases are refitted on full train. Meta inputs during fit can differ in quality from inputs generated by refitted bases.",
            "When user histories, machines or repeated measurements create dependence, a random inner holdout may test recognition of recurring groups. Choose a split design suited to your intended generalization.",
        ),
        adapt=(
            (
                "Budget the two inner samples",
                "Choose enough rows to fit the base estimators and enough separate labelled rows to fit the blender.",
            ),
            (
                "Evaluate on fresh records",
                "Compare the final blend, each base and a simple average using a common independent partition.",
            ),
        ),
        pitfalls=(
            (
                "Calling the outer test a holdout for blender fitting",
                "Use an internal training split for the blend and preserve the outer test for evaluation.",
            ),
            (
                "Tuning the holdout fraction at test time",
                "Choose and compare fractions with development evidence first.",
            ),
        ),
        exercise=(
            "If the blender fraction changes to 30%, how many of the 100 training rows fit the first set of bases?",
            "Seventy rows fit the bases and 30 supply the blend targets. The 20 outer test rows keep their evaluation role.",
        ),
        python=(
            "Check the three row counts for this blending design.",
            """train, test = 100, 20
blend = train // 5
print(f"Initial base fit: {train - blend}")
print(f"Blender fit: {blend}")
print(f"Final evaluation: {test}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Initial base training size",
                    "One hundred Session training rows minus twenty blending rows equals eighty.",
                    "100",
                    "−",
                    "20",
                    "=",
                    "80",
                ),
            ),
        ),
    ),
    "ensemble-bundle-boundary": reviewed_lesson(
        question="What needs to travel with the fitted ensemble for a reliable replay?",
        meaning=(
            "An ensemble bundle stores a fitted ensemble plan and can carry the feature contract used by the classical prediction path. The plan records the strategy and estimator.",
            "Fit-time preprocessing matters too. If separate preprocessing plans must travel with the estimator, use the appropriate pipeline export or reproduce the exact prepared features before replaying an ensemble bundle.",
        ),
        case=WorkedCase(
            "A restored blend depends on the original feature preparation",
            "A team fits a blend on scaled features. Another team wants to reproduce the holdout predictions and understand which strategy produced them.",
            ("Need", "Artifact or evidence", "What to check"),
            (
                (
                    "Strategy and fitted learner",
                    "Ensemble bundle",
                    "Strategy, fitted estimator, input columns",
                ),
                (
                    "Transform raw measurements",
                    "Pipeline export or equivalent saved workflow",
                    "Exact train-fitted transformations",
                ),
                (
                    "Validate the handoff",
                    "Fixed prepared test batch",
                    "Match row order, outputs and class mapping",
                ),
            ),
            "Pair the fitted artifact with the input contract and a replay. Inspecting a strategy name alone cannot establish that it will score incoming data the same way.",
        ),
        walkthrough=(
            (
                "Choose the artifact",
                "Use the ensemble bundle for the trained estimator and strategy disclosures.",
            ),
            (
                "Inspect the input contract",
                "Check column names and order, and whether incoming values must already be transformed.",
            ),
            (
                "Replay a test batch",
                "Load your own artifact with a compatible environment. Compare predictions on the same prepared records and include rows near a decision boundary.",
            ),
        ),
        why=(
            "A handoff can preserve the training history yet lose the fitted ensemble required to score new rows.",
            "An apparently compatible set of feature names can conceal changes in scaling or class order. Row-level replay catches differences that aggregate counts can hide.",
        ),
        read=(
            (
                "Read the format and strategy",
                "Identify the bundle type, producer versions, input contract and how estimator probabilities are labelled.",
            ),
            (
                "Compare outputs appropriate to the use",
                "Use class decisions for a hard vote and check probabilities too when a later workflow depends on them.",
            ),
        ),
        technical=(
            "The bundle includes a JSON sidecar and a serialized Python payload. The sidecar allows inspection independent of Python. Load a serialized model only when the provenance is trusted.",
            "The ensemble artifact can restore the classical predictor and ensemble state together. Preserve the underlying data and split in the Session or another data workflow.",
        ),
        adapt=(
            (
                "Package or version required preprocessing",
                "Make it possible to reconstruct the exact representation at scoring time.",
            ),
            (
                "Provide a repeatable smoke test",
                "Document a small non-sensitive input and the predictions or tolerances the receiving team should check.",
            ),
        ),
        pitfalls=(
            (
                "Sending the metadata without the fitted payload",
                "Use the metadata for review and retain the paired estimator file for scoring.",
            ),
            (
                "Re-estimating scale on the replay batch",
                "Apply the training transformations or use the saved prepared values.",
            ),
        ),
        exercise=(
            "The bundle loads and predicts, but the new prediction order differs from the reference batch. Is aggregate accuracy enough to accept it?",
            "Check row identifiers and compare predictions for each case. An equal aggregate can conceal mismatched or changed row outputs.",
        ),
        python=(
            "Fit a small vote, save it, and replay it using the same test partition.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from buildml import Session

frame = pd.DataFrame({"x": list(range(40)), "target": [0] * 20 + [1] * 20})
session = Session.ingest(frame).set_roles({"target": "target"})
session.split(test_size=.25, random_state=0, stratify=True)
session.ensemble.fit_voting({"linear": LogisticRegression(), "tree": DecisionTreeClassifier(max_depth=2)})
before = session.predict(partition="test")
with TemporaryDirectory() as directory:
    path = session.ensemble.save_bundle(Path(directory) / "vote")
    restored = Session.ingest(frame).set_roles({"target": "target"})
    restored.split(test_size=.25, random_state=0, stratify=True)
    restored.ensemble.load_bundle(path, trusted=True)
    after = restored.predict(partition="test")
    print("Same predictions:", before.equals(after))
    print("Held-out rows:", len(after))""",
        ),
    ),
}
