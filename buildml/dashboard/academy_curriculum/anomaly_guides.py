"""Worked Academy cases for anomaly detection and alert review."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

ANOMALY_LESSONS = {
    "anomaly-train-fit-holdout-score": reviewed_lesson(
        question="Which observations are allowed to change the detector?",
        meaning=(
            "A detector learns what is unusual relative to the cases it sees during fitting. Decide which cases define that reference. Score later observations with the saved detector and feature transformations.",
            "If you refit on the observations you want to evaluate, those observations can change which patterns look ordinary. A score from that fit answers a different question.",
        ),
        case=WorkedCase(
            "A new high vibration reading remains unusual against the old reference",
            "Vibration readings from four commissioning runs define the reference. Use absolute distance from the training median as a simple anomaly score. Score two later readings.",
            ("Partition", "Readings", "Median used", "Later scores"),
            (("Commissioning", "9, 10, 10, 11", "10", "Reference only"), ("Later", "11, 18", "10", "1, 8")),
            "The later reading of 18 is eight units from the reference. If you recompute the median using only the new pair, both scores become 3.5 and you lose the distinction.",
        ),
        walkthrough=(
            (
                "Choose a reference",
                "The middle two commissioning readings are each 10, so the training median is 10.",
            ),
            (
                "Keep the reference fixed",
                "Subtract 10 from each new reading and take absolute values. The new distances are one and eight.",
            ),
            (
                "Compare with the refit",
                "The later pair has median 14.5. Its equal distances describe variation inside that pair and cannot tell you which reading departs from commissioning.",
            ),
        ),
        why=(
            "An unusual shift can affect much of a new batch. An estimator updated on that same batch may absorb the shift.",
            "An online system can update deliberately. Define when it updates, and evaluate whether that policy captures real faults without sending unnecessary alerts.",
        ),
        read=(
            (
                "Trace all fit steps",
                "Check where imputation, scaling, feature selection and the detector learned their settings.",
            ),
            (
                "Read the scoring partition",
                "Confirm dates, assets, feature units and whether any reference or threshold was updated.",
            ),
        ),
        technical=(
            "The median distance is a one-feature illustration. A fitted detector may instead use feature-space geometry, density or the depth of random trees. Those learned quantities also belong inside the fit boundary.",
            "Thresholds may be chosen from train scores or tuned on a validation set when labels exist. Freeze the rule before measuring its performance on the test set.",
        ),
        adapt=(
            (
                "Match the deployment history",
                "Use older runs and hold out later runs. Keep repeated readings from the same event together if the events should be independent.",
            ),
            (
                "Keep the reference reproducible",
                "Record the fitted feature order, transforms, detector version and cutoff with the fit period.",
            ),
        ),
        pitfalls=(
            (
                "Fitting the scaler on all rows",
                "A full-data transformation can leak information even when the estimator itself sees training rows only.",
            ),
            (
                "Interpreting a score as probability",
                "Measure whether high scores identify confirmed faults and keep score units in the report.",
            ),
        ),
        exercise=(
            "A later shipment contains 30 changed readings. Should it define the reference for measuring how far those readings moved from commissioning?",
            "Use the commissioning reference for that comparison. Study whether a separate, documented update is appropriate after investigating the shift.",
        ),
        python=(
            "Use the training median to score the later measurements.",
            """from statistics import median

train = [9, 10, 10, 11]
later = [11, 18]
reference = median(train)
print("Frozen scores:", [int(abs(value - reference)) for value in later])
print("Refit scores:", [abs(value - median(later)) for value in later])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Score for the high reading",
                    "Absolute distance from eighteen to ten is eight.",
                    "|",
                    "18",
                    "−",
                    "10",
                    "|",
                    "=",
                    "8",
                ),
            ),
        ),
    ),
    "anomaly-threshold-alert-rate": reviewed_lesson(
        question="How much work does the cutoff create on the next shift?",
        meaning=(
            "A score orders cases by how unusual they look to a detector. A threshold translates that score into a review decision. The alert rate is the number selected divided by the number scored.",
            "A cutoff fitted on one shift can yield a different rate on another shift. BuildML flags scores at or above the cutoff, which makes ties important.",
        ),
        case=WorkedCase(
            "A fixed cutoff produces a backlog",
            "A team can investigate two cases per shift. It uses a frozen anomaly score cutoff of 0.70. Each shift has five scores.",
            ("Shift", "Scores", "Alert count", "Alert rate"),
            (
                ("Reference", "0.18, 0.36, 0.63, 0.70, 0.91", "2", "40%"),
                ("Next", "0.52, 0.69, 0.70, 0.70, 0.92", "3", "60%"),
            ),
            "The next shift exceeds capacity by one. There is a tie at 0.70, so a global cutoff either includes both tied cases or drops both.",
        ),
        walkthrough=(
            (
                "Apply the inclusive rule",
                "The first shift flags 0.70 and 0.91. The second flags two cases at 0.70 plus 0.92.",
            ),
            (
                "Divide by scored cases",
                "The denominator is five in each shift. The rates are 40% and 60%.",
            ),
            (
                "Decide how to handle excess",
                "Investigate whether the population changed. If two cases is a hard limit, define how you would prioritize ties and measure the effect on missed faults.",
            ),
        ),
        why=(
            "An alert rate helps staff plan review time. It can change before enough cases are labelled to calculate precision.",
            "A low alert rate can look manageable while missing every important fault. Read it with confirmed outcomes whenever you have them.",
        ),
        read=(
            (
                "Read score direction and policy",
                "Confirm larger values mean more unusual and record the cutoff, tie behavior and partition.",
            ),
            (
                "Track both throughput and detection",
                "Report rows scored, alerts, confirmed faults, and how many alerts the team could actually review.",
            ),
        ),
        technical=(
            "A train-score quantile controls an in-sample cut point. Ties, quantile interpolation and shifts in score distributions can separate the target rate from the measured rate.",
            "A fixed threshold and a daily top-two policy answer different operational needs. A daily quota can suppress credible alerts on a busy day or fill the queue with weak alerts on a quiet one.",
        ),
        adapt=(
            (
                "Use a realistic capacity window",
                "Measure alert counts per shift or asset group, and include reporting delays when estimating workload.",
            ),
            (
                "Validate a changed rule",
                "Choose any new threshold or queue policy on development data and compare it on subsequent independently labelled cases.",
            ),
        ),
        pitfalls=(
            (
                "Calling contamination the production alert rate",
                "Measure the alert rate under the frozen rule in the actual scoring population.",
            ),
            (
                "Treating tied scores as differently ranked",
                "Document a secondary priority or accept that both cases receive the same cutoff decision.",
            ),
        ),
        exercise=(
            "What is the next-shift count if the cutoff changes to 0.71?",
            "One case is selected. Both 0.70 scores fall below it. Check what that would miss before changing the policy.",
        ),
        python=(
            "Count the alerts and calculate workload for each shift.",
            """shifts = {"Reference": [.18, .36, .63, .70, .91],
          "Next": [.52, .69, .70, .70, .92]}
for name, scores in shifts.items():
    alerts = sum(score >= .70 for score in scores)
    print(f"{name}: {alerts} alerts ({alerts / len(scores):.0%})")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Next shift alert rate",
                    "Three alerts out of five scored cases is sixty percent.",
                    fraction("3", "5"),
                    "=",
                    "60%",
                ),
            ),
        ),
    ),
    "anomaly-novelty-vs-unsupervised": reviewed_lesson(
        question="Does the training reference include known faults?",
        meaning=(
            "In unsupervised mode, BuildML fits the detector on the training population without using class labels. In novelty mode, it uses a label to choose verified normal training rows.",
            "The deploy-time score still comes from the detector. It compares new cases with the fitted reference, which now describes normal examples only.",
        ),
        case=WorkedCase(
            "A common fault can stop looking unusual in a mixed reference",
            "Commissioning data contains 60 verified normal runs, 30 runs with a known fault, and 10 runs with a different fault. The fault labels are available.",
            ("Fit mode", "Normal", "Known fault", "Other fault", "Fit rows"),
            (("Unsupervised", "60", "30", "10", "100"), ("Novelty", "60", "0", "0", "60")),
            "A detector fitted to the mixed rows may learn the frequent fault pattern. Novelty makes the reference narrower. Evaluate both on the same held-out mix to see if the change helps.",
        ),
        walkthrough=(
            (
                "Define the normal label",
                "Use the engineering result that verifies a normal run. Keep faults and unresolved cases distinguishable.",
            ),
            (
                "Build each training reference",
                "The unsupervised case uses 100 records. Selecting normal rows for novelty retains 60 and excludes 40.",
            ),
            (
                "Test the consequence",
                "Score the same holdout rows with each frozen fit. Compare confirmed faults caught, false alerts and which good operating modes are overflagged.",
            ),
        ),
        why=(
            "Known-normal observations can help detect departures that would be common in mixed training data.",
            "A narrow normal reference can also overflag valid operating modes missing from commissioning. Include the range of stable modes expected after deployment.",
        ),
        read=(
            (
                "Check the normal-world definition",
                "Find the label column and the exact value used to select normal rows. Review how unresolved runs were handled.",
            ),
            (
                "Compare both fit and score supports",
                "Report training rows before and after filtering and report the independent scoring population.",
            ),
        ),
        technical=(
            "In BuildML novelty mode the reference is filtered to the declared normal label before the detector fits. Missing training labels need resolution first. Other labels do not become a supervised prediction target for this fit.",
            "A method such as LOF must expose a new-observation scoring interface for holdout data. This setting in the backend is separate from whether BuildML selected normal examples.",
        ),
        adapt=(
            (
                "Audit labels before choosing novelty",
                "Check that normal is a verified outcome and appears across seasons, machines or customers expected at scoring time.",
            ),
            (
                "Evaluate by fault and normal modes",
                "Check performance on known fault types as well as benign changes that should not consume the queue.",
            ),
        ),
        pitfalls=(
            (
                "Marking unresolved cases as normal",
                "Preserve unresolved status until there is evidence for the reference label.",
            ),
            (
                "Using the holdout to choose normal rows",
                "Make the filtering policy before test evaluation and use training labels only for that fit.",
            ),
        ),
        exercise=(
            "If a normal operating regime appears only in the held-out month, what might novelty scores do?",
            "They can flag that regime because it falls outside the fitted reference. Investigate the regime before deciding whether to update the reference.",
        ),
        python=(
            "Compare which records are available to the two fit modes.",
            """from collections import Counter

labels = ["normal"] * 60 + ["known fault"] * 30 + ["other fault"] * 10
used_for_novelty = [label for label in labels if label == "normal"]
print("Unsupervised:", len(labels), dict(Counter(labels)))
print("Novelty:", len(used_for_novelty), dict(Counter(used_for_novelty)))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Training rows outside the normal reference",
                    "One hundred training cases minus sixty normal cases leaves forty.",
                    "100",
                    "−",
                    "60",
                    "=",
                    "40",
                ),
            ),
        ),
    ),
    "anomaly-imbalance-metrics": reviewed_lesson(
        question="What happens when almost every case is normal?",
        meaning=(
            "Accuracy is dominated by common outcomes when faults are rare. Look at how many actual faults the detector caught and how often an alert was a fault.",
            "If reviewers can investigate only a fixed number of cases, add precision or recall at that capacity. Keep the number of confirmed faults visible.",
        ),
        case=WorkedCase(
            "An all-clear rule has higher accuracy and finds zero faults",
            "There are 1,000 confirmed cases, including ten faults. A detector alerts on 20 cases and catches six faults.",
            ("Rule", "True alerts", "False alerts", "Missed faults", "Accuracy"),
            (("All clear", "0", "0", "10", "99.0%"), ("Detector", "6", "14", "4", "98.2%")),
            "The detector has lower accuracy. It catches 60% of known faults and 30% of its alerts are faults. Whether that is useful depends on the cost of misses and the capacity to handle alerts.",
        ),
        walkthrough=(
            (
                "Count known outcomes",
                "For the detector, 990 normal cases minus 14 false alerts gives 976 correct clear decisions.",
            ),
            (
                "Use the right denominators",
                "Six of ten actual faults were caught. Six of the 20 alerts are confirmed faults.",
            ),
            (
                "Compare under the review budget",
                "A team able to review all 20 can measure these rates. With capacity ten, evaluate the ten cases the team would actually review.",
            ),
        ),
        why=(
            "A nearly perfect accuracy claim can hide a detector with no practical ability to find faults.",
            "Accuracy, workload and detection may disagree because they give different consequences to false alerts and misses. Choose metrics that reflect the evaluation question.",
        ),
        read=(
            (
                "Read the confusion counts",
                "Identify the positive label, known fault count, unlabelled count, cutoff and review window.",
            ),
            (
                "Inspect queue performance",
                "For a ranking, check precision and recall at the queue sizes your reviewers can handle.",
            ),
        ),
        technical=(
            "Precision reflects prevalence as well as sensitivity and false positive rate. The same detector and cutoff can produce different precision when faults are more or less frequent.",
            "If only alerts are investigated, confirmed outcomes can be selectively observed. Estimate recall on a defensible evaluation sample that can find missed faults.",
        ),
        adapt=(
            (
                "Measure on the actual case mix",
                "Use a held-out test set reflecting the intended workflow or account for sampling if you intentionally oversample faults.",
            ),
            (
                "Keep the reference and costs explicit",
                "Compare all-clear, current policy and detector using review capacity and the consequence of each error.",
            ),
        ),
        pitfalls=(
            (
                "Ranking detectors by accuracy alone",
                "Read recall, precision, alert count and the consequences of misses together.",
            ),
            (
                "Counting unreviewed cases as confirmed negatives",
                "Report which outcomes are unknown and how the evaluation obtained labels.",
            ),
        ),
        exercise=(
            "Would the same 20 alerts imply 60% recall if two unresolved cases were later found to be additional missed faults?",
            "No. The numerator stays six, but there would be 12 known faults and recall would be 50%.",
        ),
        python=(
            "Compare accuracy with precision and recall for the detector.",
            """true_alerts, false_alerts, missed, clear = 6, 14, 4, 976
print(f"Accuracy: {(true_alerts + clear) / 1000:.1%}")
print(f"Precision: {true_alerts / (true_alerts + false_alerts):.0%}")
print(f"Recall: {true_alerts / (true_alerts + missed):.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Detector precision",
                    "Six confirmed faults out of twenty alerts equals thirty percent.",
                    fraction("6", "20"),
                    "=",
                    "30%",
                ),
                equation(
                    "Detector recall",
                    "Six detected faults out of ten known faults equals sixty percent.",
                    fraction("6", "10"),
                    "=",
                    "60%",
                ),
            ),
        ),
    ),
    "anomaly-bundle-boundary": reviewed_lesson(
        question="Which artifact can score tomorrow's records with the fitted detector?",
        meaning=(
            "An anomaly bundle carries the fitted model, the feature columns it expects and the decision threshold. A Session checkpoint restores the tabular workflow state. Choose the artifact by the state you need to recover.",
            "If a workflow runs separate feature operations before the detector, reproduce those operations on the incoming data. The detector's feature contract identifies the columns it uses.",
        ),
        case=WorkedCase(
            "A maintenance team reruns the same alert rule after a handoff",
            "A fitted detector uses the motor temperature column. The receiving team needs the same scores and alerts for a small batch used for acceptance.",
            ("Artifact or check", "What to inspect", "Result required"),
            (
                (
                    "Anomaly bundle",
                    "Format metadata and fitted plan",
                    "Feature name and threshold present",
                ),
                (
                    "Current scoring frame",
                    "Feature units and preparation",
                    "Same input representation",
                ),
                (
                    "Replay after load",
                    "Scores and flags at the stored cutoff",
                    "Agree on the reference batch",
                ),
            ),
            "A replay gives evidence that the detector and required input pipeline survived the handoff. Keep a separate workflow checkpoint if you need to resume development with the original splits.",
        ),
        walkthrough=(
            (
                "Save the fitted artifact",
                "Use the anomaly bundle operation after fit. Inspect the JSON metadata for the expected format and feature columns.",
            ),
            (
                "Prepare the same input",
                "Use a small fixed reference batch with the same feature schema and transformations as the original scorer.",
            ),
            (
                "Replay and compare",
                "Restore your own bundle and score the reference batch again. Compare row-wise scores and flags, including cases close to the cutoff.",
            ),
        ),
        why=(
            "Saving a project checkpoint can give a team the original split and history while leaving them without the detector needed for scoring.",
            "Comparing only the number of alerts can miss swapped rows. Comparing the individual records makes the replay suitable for a handoff.",
        ),
        read=(
            (
                "Read the stored plan and producer versions",
                "Check the detector method, expected features, cutoff and training alert rate.",
            ),
            (
                "Verify row alignment in replay",
                "Retain reference case identifiers so differences can be traced to a transformation or scoring result.",
            ),
        ),
        technical=(
            "BuildML bundles store a sidecar format and a serialized estimator. A locally loaded joblib artifact must originate from a source you trust.",
            "Scores can only reproduce under compatible code, dependencies and preprocessing. Save the environment and test the restored detector before putting it in service.",
        ),
        adapt=(
            (
                "Record the dependencies of your feature contract",
                "Include units, missing-value treatment, external transformations and any keys needed to align records.",
            ),
            (
                "Include an acceptance batch",
                "Use a batch cleared for handoff and include ordinary scores, unusual scores and a boundary case where possible.",
            ),
        ),
        pitfalls=(
            (
                "Using a report as a deployable detector",
                "Export the fitted anomaly bundle for scoring.",
            ),
            (
                "Testing only that the loader returns",
                "Exercise the restored estimator and compare row-level outputs.",
            ),
        ),
        exercise=(
            "The new model returns the same count of flags but flags different cases. Did the replay pass?",
            "No. Investigate which row outputs changed. The count by itself cannot establish reproduced decisions.",
        ),
        python=(
            "Save and reload a small anomaly detector you create here.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from buildml import Session

frame = pd.DataFrame({"temperature": [20, 21, 20, 19, 21, 22] * 4})
session = Session.ingest(frame).split(test_size=.25, random_state=0)
session.anomaly.fit(columns=["temperature"], n_estimators=16)
original = session.anomaly.score(partition="all")
with TemporaryDirectory() as directory:
    path = session.anomaly.save_bundle(Path(directory) / "detector")
    restored = Session.ingest(frame).anomaly.load_bundle(path, trusted=True)
    replay = restored.anomaly.score(partition="all")
    print("Same threshold:", replay.threshold == original.threshold)
    print("Same scores:", np.allclose(replay.scores, original.scores))
    print("Same flags:", np.array_equal(replay.flags, original.flags))""",
        ),
    ),
}
