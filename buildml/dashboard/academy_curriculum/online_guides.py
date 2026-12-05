"""Worked Academy cases for updating and restoring incremental models."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row, word
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

ONLINE_LESSONS = {
    "online-partial-fit": reviewed_lesson(
        question="What changes when the next chunk is applied to the model?",
        meaning=(
            "An incremental update starts from an existing fitted estimator and learns from new observations. A cumulative refit rebuilds the estimator on the observations seen so far.",
            "The two operations differ in memory, history and reproducibility. BuildML discloses whether an update used partial fitting or an explicitly enabled refit fallback.",
        ),
        case=WorkedCase(
            "The first update consumes new rows without opening the holdout",
            "A dataset has 120 ordered training rows and a later evaluation set. The estimator initializes on 40 training observations and receives a first chunk of 30 more.",
            ("Event", "Rows used this time", "Total training rows seen"),
            (
                ("Initial fit", "Positions 0–39", "40"),
                ("Incremental update", "Positions 40–69", "70"),
                ("Evaluate", "Separate scored rows", "70"),
            ),
            "The first update raises the training count to 70. Evaluating the frozen state on later records does not advance it.",
        ),
        walkthrough=(
            (
                "Record the initial state and cursor",
                "Training positions zero through 39 define the initial fit. The next unconsumed position is 40.",
            ),
            (
                "Apply the next eligible chunk",
                "The 30 rows move the count to 70. Retain their order and report which update mode ran.",
            ),
            (
                "Assess accuracy at the correct time",
                "Score an independent later window or collect predictions before training on each observation where a prequential design is appropriate.",
            ),
        ),
        why=(
            "Inference on a holdout can be independent even after several updates, provided it never supplied training features or targets.",
            "An update that rebuilds on all prior observations can consume more time and memory. Check the disclosed mode before using throughput measurements.",
        ),
        read=(
            (
                "Read update mode and affected counts",
                "Distinguish last chunk size, total rows seen and evaluation support.",
            ),
            (
                "Review cumulative state over time",
                "Log the positions, model version and scope of each update so you can trace changes in predictions.",
            ),
        ),
        technical=(
            "Update order can affect an incremental learner's weights. BuildML restricts declared updates to eligible training positions and can refuse a silent full refit.",
            "The frozen holdout protocol and predict-then-update measurement answer different questions. Disclose the sequence and when labels become available.",
        ),
        adapt=(
            (
                "Choose chunks that reflect label availability",
                "Decide whether the operational stream receives labels one by one, in batches or with a delay.",
            ),
            (
                "Set a repeatable evaluation design",
                "Keep enough later outcomes for independent checks and record performance changes before and after updates.",
            ),
        ),
        pitfalls=(
            (
                "Updating on a validation row while measuring it",
                "Separate future evaluation rows or record a prediction before learning from the outcome in a defined prequential test.",
            ),
            (
                "Assuming every estimator implements partial fitting",
                "Read whether the estimator updates incrementally and whether fallback was explicitly allowed.",
            ),
        ),
        exercise=(
            "How many training rows remain unseen after the first update?",
            "Fifty. The training partition contains 120 and 70 have been applied.",
        ),
        python=(
            "Calculate rows seen and the next position after the initial update.",
            """initial, chunk, total = 40, 30, 120
seen = initial + chunk
print("Seen:", seen)
print("Unseen:", total - seen)
print("Next position:", seen)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Cumulative rows observed",
                    "Forty initial rows plus thirty update rows equals seventy.",
                    "40",
                    "+",
                    "30",
                    "=",
                    "70",
                ),
            ),
        ),
    ),
    "online-class-discovery": reviewed_lesson(
        question="Can the first chunk initialize a classifier if it contains only one known class?",
        meaning=(
            "Many incremental classifiers need the allowed class vocabulary when they first allocate their fitted state. The first batch can contain a subset of those classes.",
            "BuildML accepts an explicit class list or discovers labels from the complete training target. Explicit declarations match a workflow where the class set is known and future labels have yet to arrive.",
        ),
        case=WorkedCase(
            "A delayed positive appears in the second batch",
            "The first maintenance batch contains only clear outcomes. The policy already defines clear and fault. The second batch has examples of both.",
            ("Update", "Observed outcomes", "Declared classes"),
            (
                ("Initial", "clear, clear", "clear, fault"),
                ("Second", "clear, fault", "clear, fault"),
            ),
            "A class-aware partial fit can allocate both class positions at initialization. The second batch then adds actual evidence for fault. Early fault performance is still unmeasured.",
        ),
        walkthrough=(
            (
                "Declare the allowed classes before fitting",
                "Use the current annotation scheme, which defines clear and fault.",
            ),
            (
                "Fit the initial examples",
                "The estimator sees only clear observations at the first update. Passing both classes specifies its output vocabulary, not an observed positive outcome.",
            ),
            (
                "Apply the later positive example",
                "The label fault is already in the vocabulary. Monitor performance after it appears and define what will happen if a genuinely new class arrives.",
            ),
        ),
        why=(
            "Discovering classes only from the first batch can make later known classes impossible to encode in an estimator with fixed class state.",
            "A vocabulary chosen retrospectively across training is useful when the labels were available upfront. Disclose that assumption when simulating a real stream.",
        ),
        read=(
            (
                "Check vocabulary source and order",
                "Read the explicit class list or training-label discovery disclosure, and confirm label identity after scoring.",
            ),
            (
                "Report support for delayed classes",
                "Use labelled counts and per-class metrics rather than interpreting absence in the first chunk as strong performance.",
            ),
        ),
        technical=(
            "The sklearn first partial_fit call of a supported classifier takes its full class list. BuildML can discover that list from full training labels while fitting on the initial chunk's features.",
            "An update containing a label outside the fitted plan's vocabulary requires deliberate handling. Expanding class semantics can call for a new model and evaluation.",
        ),
        adapt=(
            (
                "Define the stream label contract",
                "Choose stable typed labels and decide how unresolved or previously unknown outcomes are handled.",
            ),
            (
                "Test an early one-class batch",
                "Check that initialization accepts the intended vocabulary and that later updates preserve class label mapping.",
            ),
        ),
        pitfalls=(
            (
                "Confusing declared classes with learned evidence",
                "Report how many rows have been observed for each class.",
            ),
            (
                "Using held-out labels to discover the production vocabulary",
                "Use a domain schema or the allowed training labels.",
            ),
        ),
        exercise=(
            "If a new class called overheated arrives outside the declared vocabulary, can it be silently treated as fault?",
            "Only if an explicit domain-approved rule makes it part of that class. Otherwise resolve the vocabulary and model change before training.",
        ),
        python=(
            "Initialize an incremental classifier before the first fault arrives.",
            """from sklearn.linear_model import SGDClassifier

model = SGDClassifier(random_state=0)
model.partial_fit([[0], [1]], ["clear", "clear"], classes=["clear", "fault"])
print("Known classes:", model.classes_.tolist())
model.partial_fit([[2], [3]], ["clear", "fault"])
print("Second update accepted")""",
        ),
    ),
    "online-drift-disclose": reviewed_lesson(
        question="What does a training-stream mean shift ask you to investigate?",
        meaning=(
            "A chunk drift disclosure compares an incoming feature mean with its mean in the initial chunk. It describes a change observed in the inputs that reach training.",
            "Read the direction and absolute size before responding. A percentage change can seem large when the initial mean is close to zero.",
        ),
        case=WorkedCase(
            "The moving feature triggers a note while a steadier feature does not",
            "Two features have init means 10 and 50. A later chunk has means 16 and 60. Use a one-half relative change threshold.",
            ("Feature", "Initial mean", "Chunk mean", "Relative change", "Flag"),
            (("Usage", "10", "16", "60%", "Yes"), ("Temperature", "50", "60", "20%", "No")),
            "Usage triggers the disclosure while temperature does not. The check gives no evidence about class labels, predictive performance or whether either change should be corrected.",
        ),
        walkthrough=(
            (
                "Find the reference means",
                "Use the values from initialization. Do not substitute the previous chunk means for this disclosure.",
            ),
            (
                "Calculate the relative change",
                "The usage mean grows by six relative to ten. Temperature grows by ten relative to 50.",
            ),
            (
                "Investigate the source",
                "Check units, seasonality, case mix and collection changes. Compare actual prediction metrics on verified later outcomes before deciding what to change.",
            ),
        ),
        why=(
            "A light input check can surface a shift early, including when labels arrive later.",
            "A changed mean can result from a benign shift, a pipeline problem or a new population. It still takes investigation to understand the cause.",
        ),
        read=(
            (
                "Read the reference and threshold",
                "Check which frame supplied initial means and how the implementation avoids a zero denominator.",
            ),
            (
                "Compare with other summaries",
                "Inspect feature distributions and groups where the change may concentrate. Look for changes that a mean cannot detect.",
            ),
        ),
        technical=(
            "The relative screen divides an absolute mean difference by the larger of the absolute reference mean and a small floor. Equal changes in opposite directions have equal magnitude.",
            "Distribution changes can leave the mean constant. Use additional diagnostics when tails, variance or relationships among features matter.",
        ),
        adapt=(
            (
                "Choose a suitable initial reference",
                "Check that the first chunk represents the operating modes you want to monitor.",
            ),
            (
                "Pair with outcome-based assessment",
                "Set a process for investigation and reporting delayed-label performance. Avoid using this flag alone to trigger automatic refitting.",
            ),
        ),
        pitfalls=(
            (
                "Reading a flag as certain performance drift",
                "Compare predictor outcomes separately.",
            ),
            (
                "Interpreting a large ratio near zero without the numerator",
                "Show absolute shifts and original units before evaluating severity.",
            ),
        ),
        exercise=(
            "What if the usage mean drops from ten to four?",
            "It still triggers at a relative magnitude of 60%. Inspect direction separately to understand what changed.",
        ),
        python=(
            "Calculate the relative change for the two features.",
            """for name, reference, current in [("Usage", 10, 16), ("Temperature", 50, 60)]:
    shift = abs(current - reference) / max(abs(reference), 1e-6)
    print(f"{name}: shift {shift:.0%}, flag {shift >= .5}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Usage relative mean change",
                    "Six units of absolute change divided by ten equals sixty percent.",
                    fraction("6", "10"),
                    "=",
                    "60%",
                ),
            ),
        ),
    ),
    "online-river-streaming": reviewed_lesson(
        question="When should the error enter a prediction-error detector?",
        meaning=(
            "River estimators can update from one example at a time. BuildML's River adapter predicts each incoming training observation before incorporating its known target into the learner.",
            "An optional detector can monitor those pre-update errors. The signal describes the labelled stream used for updates. Frozen holdout evaluation remains a separate measurement.",
        ),
        case=WorkedCase(
            "Prediction before learning gives a different error sequence",
            "Three training rows arrive in order with labels clear, fault and fault. The model predicts clear, clear and fault before learning each outcome.",
            ("Row", "Before-update prediction", "Observed label", "Error signal"),
            (
                ("1", "clear", "clear", "0"),
                ("2", "clear", "fault", "1"),
                ("3", "fault", "fault", "0"),
            ),
            "The detector receives zero, one and zero. This illustrates the input stream. Actual drift alarms require evidence across more observations under the chosen detector.",
        ),
        walkthrough=(
            (
                "Obtain a prediction without updating first",
                "Read the classifier's current label estimate for the next known training row.",
            ),
            (
                "Record the outcome comparison",
                "When its label is available, compare it with the earlier prediction. A classification error contributes one and a correct prediction contributes zero.",
            ),
            (
                "Update the model after the comparison",
                "Learn from that labelled row, then move to the next. Do not incorporate held-out outcomes into this update stream.",
            ),
        ),
        why=(
            "Measuring errors after training on each row can hide the errors the system faced when it actually had to make the decision.",
            "An error signal can change with class mix, unusual cases and label delays. A flagged shift is evidence to investigate, not a confirmed cause.",
        ),
        read=(
            (
                "Read the backend, detector and signal",
                "Inspect which learner ran, what loss fed the detector, how many rows were seen and which update produced the note.",
            ),
            (
                "Assess relevance on later evidence",
                "Compare types of errors and independent outcomes before announcing a change in model quality.",
            ),
        ),
        technical=(
            "ADWIN monitors changes in an adaptively chosen window. Page–Hinkley accumulates evidence of change in a running statistic. BuildML feeds per-row comparison errors before calling learn_one.",
            "Classification errors use zero or one in the adapter, while regression uses an absolute error when a prediction is available. Detector sensitivity and startup behaviour can affect alert timing.",
        ),
        adapt=(
            (
                "Define where labels enter the stream",
                "Keep prediction and label-arrival timestamps and choose an honest alignment rule for late outcomes.",
            ),
            (
                "Use independent performance checks",
                "Inspect detected shifts against a later evaluation slice and report whether the workflow actually changed.",
            ),
        ),
        pitfalls=(
            (
                "Calling the detector input holdout error",
                "Train-chunk pre-update errors and frozen holdout errors have different populations.",
            ),
            (
                "Treating one miss as a detected drift event",
                "Read the detector configuration and the evidence over time.",
            ),
        ),
        exercise=(
            "If the recorded prediction for row two was written after learning its label, may you count it as the pre-update error?",
            "No. Retain the actual earlier prediction or mark that row unavailable for this measurement.",
        ),
        python=(
            "Generate the error stream that would enter a classification detector.",
            """before = ["clear", "clear", "fault"]
actual = ["clear", "fault", "fault"]
errors = [int(p != y) for p, y in zip(before, actual)]
print("Error stream:", errors)
print("Error count:", sum(errors))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Average illustrative pre-update error",
                    "One classification error over three observations.",
                    fraction(row("0", "+", "1", "+", "0"), "3"),
                    "=",
                    fraction("1", "3"),
                ),
            ),
        ),
    ),
    "online-torch-continual": reviewed_lesson(
        question="How much earlier performance is lost when the model learns a new regime?",
        meaning=(
            "Continual learning updates a model as new labelled data arrive. Replay revisits some stored older training examples. Elastic weight consolidation penalizes changes to parameters estimated to matter for earlier fitting.",
            "The two approaches can trade memory, adaptation and retention differently. Measure performance on separate older and newer evaluation cases after each update.",
        ),
        case=WorkedCase(
            "A replay candidate retains more older-regime accuracy",
            "Two models have 90% older-regime accuracy before an update. After the same new-regime training, evaluate on independent validation cases from both regimes.",
            ("Recipe", "Older before", "Older after", "Newer after"),
            (
                ("Update without replay", "90%", "72%", "88%"),
                ("Replay candidate", "90%", "84%", "86%"),
            ),
            "The older-regime drop is 18 points without replay and six with replay. The replay candidate is two points lower on newer cases. Decide how both regimes matter to the workflow.",
        ),
        walkthrough=(
            (
                "Keep older and newer evaluations separate",
                "Preserve untouched snapshots that represent each operating regime.",
            ),
            (
                "Calculate retention loss",
                "Subtract older-regime accuracy after the update from its earlier value. This measures 18 and six percentage points.",
            ),
            (
                "Balance retention and adaptation",
                "Read the newer-regime results beside the drops. Check replay size, representation of earlier cases and resource needs before selecting a recipe.",
            ),
        ),
        why=(
            "One blended metric can hide substantial degradation on older patterns that still occur.",
            "Replay retains some historical data and may require appropriate storage permissions. Consolidation uses parameter information and can struggle if the desired task changes substantially.",
        ),
        read=(
            (
                "Read backend and retained state",
                "Compare replay capacity and class support, or parameter stabilization settings for consolidation.",
            ),
            (
                "Read regime-specific evidence",
                "Check which historical and new populations were tested and whether their labels were reliable.",
            ),
        ),
        technical=(
            "The BuildML Torch path supports classification with tabular neural learners. Both methods train on a bounded buffer of observations. BuildML's EWC path also penalizes movement of important parameters, using an anchor and squared gradients captured from an earlier buffer.",
            "Neither method guarantees retention. Compare against a no-retention update and measure stability across schedules, buffer settings or penalty strengths.",
        ),
        adapt=(
            (
                "Choose retention cases that represent important prior behaviour",
                "Set aside independent evaluation rows and document why old regimes still matter.",
            ),
            (
                "Compare the learning and storage costs",
                "Measure accuracy trade-offs and the memory and time needed by each candidate under realistic updates.",
            ),
        ),
        pitfalls=(
            (
                "Evaluating retention using replay-buffer training rows",
                "Use independent older cases that did not enter any update.",
            ),
            (
                "Selecting the largest penalty without measuring new-task quality",
                "Check actual adaptation and retention side by side.",
            ),
        ),
        exercise=(
            "If the older operating regime will no longer occur, should its accuracy automatically outweigh the new score?",
            "Decide using the remaining real requirements. The reported retention trade-off helps you decide which past behaviours are still relevant.",
        ),
        python=(
            "Compare the older-regime losses for the two update recipes.",
            """before = 90
for name, after in [("Plain update", 72), ("Replay", 84)]:
    print(f"{name}: {before - after} points lost")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Older-regime loss with replay",
                    "Ninety percent minus eighty-four percent is six percentage points.",
                    "90%",
                    "−",
                    "84%",
                    "=",
                    "6",
                    word("\u00a0percentage points"),
                ),
            ),
        ),
    ),
    "online-bundle-boundary": reviewed_lesson(
        question="How do you confirm an online learner resumes at the right position?",
        meaning=(
            "An online bundle preserves fitted learner state and the cursor or positions already applied. The underlying dataset, row order and split still matter when choosing the next update.",
            "Replay the next training step on a controlled snapshot. Matching predictions before resuming cannot tell you whether the learner will update on the correct unseen records.",
        ),
        case=WorkedCase(
            "Restarting from zero would update on earlier records twice",
            "A learner initializes on 16 rows and applies eight more. Stop with 24 training rows seen. Restore the same training order and apply another chunk of eight.",
            ("State", "Total seen", "Next expected train position"),
            (
                ("Before saving", "24", "24"),
                ("Fresh Session after load", "24", "24"),
                ("After next update", "32", "32"),
            ),
            "The restored workflow should consume positions 24 through 31. Compare restored counts and actual update positions before treating the workflow as resumed.",
        ),
        walkthrough=(
            (
                "Preserve the source snapshot and bundle",
                "Record the data version, split order and configuration together with the estimator state.",
            ),
            (
                "Check the restored cursor",
                "Confirm the model reports 24 rows seen and identify the next unconsumed positions.",
            ),
            (
                "Run one explicit acceptance update",
                "Apply eight eligible rows using the restored plan. Confirm the total reaches 32 under the same order.",
            ),
        ),
        why=(
            "An unnoticed duplicate update can overrepresent previously seen cases. A skip can leave a chunk completely unapplied.",
            "Checking a resumed step verifies both the learner state and the data identity needed for incremental use.",
        ),
        read=(
            (
                "Review the update ledger",
                "Inspect previous counts, the next cursor, label contract and expected split positions.",
            ),
            (
                "Check actual data identity",
                "Map positions back to stable IDs and compare a small next-step update with a reference run.",
            ),
        ),
        technical=(
            "The fitted online bundle and the Session checkpoint serve different restore needs. Use the bundle for estimator and update state, and restore the compatible tabular workflow separately.",
            "Load only artifacts whose provenance you trust. Keep library versions and ordered preprocessing inputs consistent when comparing resumed state.",
        ),
        adapt=(
            (
                "Keep a versioned stream cursor",
                "Record snapshot order and the last applied range and make retries check which rows have already been committed.",
            ),
            (
                "Exercise restore before continuing the full stream",
                "Use a controlled chunk and compare both update progress and later predictions.",
            ),
        ),
        pitfalls=(
            (
                "Sorting the training snapshot differently after load",
                "Preserve or verify order against stable identities.",
            ),
            (
                "Validating only the model's first prediction after restart",
                "Verify the next update position and row count too.",
            ),
        ),
        exercise=(
            "If the restored plan claims 16 rows seen instead of 24, should you apply the next eight immediately?",
            "Check that you loaded the intended bundle. An older cursor could repeat an already committed update.",
        ),
        python=(
            "Resume a small online classifier from a locally saved bundle.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"x": list(range(48)), "label": ["clear", "fault"] * 24})
def prepared():
    s = Session.ingest(frame).set_roles({"label": "target"})
    return s.inject_split(train_indices=list(range(40)), test_indices=list(range(40, 48)))

s = prepared()
s.online.fit(estimator="sgd_classifier", n_init=16, chunk_size=8)
first = s.online.partial_fit(n_rows=8)
with TemporaryDirectory() as directory:
    path = s.online.save_bundle(Path(directory) / "stream")
    restored = prepared().online.load_bundle(path, trusted=True)
    seen = set(restored.online_plan.seen_train_indices)
    next_update = restored.online.partial_fit(n_rows=8)
    positions = sorted(set(restored.online_plan.seen_train_indices) - seen)
    print("Seen before save:", first.n_seen_rows)
    print("Seen after resuming:", next_update.n_seen_rows)
    print("Resumed positions:", positions)""",
        ),
    ),
}
