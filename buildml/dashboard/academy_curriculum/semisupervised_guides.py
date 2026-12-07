"""Worked Academy cases for learning with partially labelled observations."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

SEMI_SUPERVISED_LESSONS = {
    "semisupervised-label-missingness": reviewed_lesson(
        question="Does a missing target mean the case belongs to the negative class?",
        meaning=(
            "A missing label means the workflow lacks a verified outcome. A negative label means the outcome was observed and assigned to a particular class.",
            "A semi-supervised method can use missing-label training rows through their features. Their labels still remain unknown unless the method assigns a separate predicted or pseudo-label.",
        ),
        case=WorkedCase(
            "Converting unknowns to clear cases distorts the class balance",
            "A maintenance dataset contains 15 confirmed repairs, 45 confirmed clear cases and 40 results awaiting review. Compare two ways of treating pending results.",
            (
                "Handling",
                "Known positives",
                "Known negatives",
                "Unlabelled",
                "Positive rate among labelled",
            ),
            (
                ("Keep missing", "15", "45", "40", "25%"),
                ("Fill with negative", "15", "85", "0", "15%"),
            ),
            "The lower reported rate under negative fill comes from an unsupported classification of 40 records. It is not evidence of a lower repair rate.",
        ),
        walkthrough=(
            (
                "Identify verified outcomes",
                "Read each original label status and flag unresolved results without modifying confirmed labels.",
            ),
            (
                "Calculate the labelled rate",
                "The observed positive count is 15 out of 60 labelled rows. The other 40 have unknown outcomes.",
            ),
            (
                "Use unknown rows where allowed",
                "They can contribute features to a training-only semi-supervised fit. Add independently verified labels when they become available.",
            ),
        ),
        why=(
            "Missingness often reflects how outcomes are collected. Records awaiting follow-up may differ systematically from those that have outcomes.",
            "Treating missing labels as negatives can bias the model and its metrics. Transparent counts let a reviewer see what the label evidence represents.",
        ),
        read=(
            (
                "Inspect the label vocabulary",
                "Confirm that the missing marker is distinct from every meaningful class, including numeric zero.",
            ),
            (
                "Inspect missingness by group and time",
                "Compare labelled and unlabelled observations and check whether follow-up is complete at evaluation.",
            ),
        ),
        technical=(
            "For a configured unlabelled marker, ensure the marker only represents unknowns. BuildML tracks labelled and unlabelled train counts and does not count unknown holdout outcomes as verified classes.",
            "A semi-supervised fit can learn from feature structure, but this cannot make a selective labelling process representative on its own.",
        ),
        adapt=(
            (
                "Preserve label provenance",
                "Keep observed, delayed and uncertain statuses separate before constructing the modelling target.",
            ),
            (
                "Measure performance on a defensible sample",
                "Where only some test records are labelled, report the denominator and consider targeted follow-up for missing groups.",
            ),
        ),
        pitfalls=(
            (
                "Using a valid label value as the missing marker",
                "Choose an unambiguous missing representation and verify class values after ingestion.",
            ),
            (
                "Combining pseudo-labels with verified outcomes for evaluation",
                "Score performance against independently observed labels.",
            ),
        ),
        exercise=(
            "If ten of the 40 pending cases are later confirmed clear, what happens to the labelled rate?",
            "There are now 70 verified results and 15 repairs, so the rate is about 21.4%. Thirty values remain unknown.",
        ),
        python=(
            "Compare the two positive rates with their denominators.",
            """repairs, clear, pending = 15, 45, 40
print(f"Among verified: {repairs / (repairs + clear):.0%}")
print(f"After unsupported fill: {repairs / (repairs + clear + pending):.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Positive rate among labelled rows",
                    "Fifteen positives divided by sixty verified labels equals twenty-five percent.",
                    fraction("15", "60"),
                    "=",
                    "25%",
                ),
            ),
        ),
    ),
    "semisupervised-train-only-fit": reviewed_lesson(
        question="Does a held-out row become safe to fit on after its label is hidden?",
        meaning=(
            "Semi-supervised algorithms can learn from unlabelled features. Including unseen validation or test inputs in a fit can therefore change the trained model, even if every held-out label is hidden.",
            "Build the graph or pseudo-label loop using only training rows. Score later records with that frozen plan when the evaluation is meant to measure generalization.",
        ),
        case=WorkedCase(
            "A neighbour graph built on every record violates the training boundary",
            "There are 40 labelled and 60 unlabelled train items. Validation and test are separately reserved. Count which rows enter a legitimate training graph.",
            ("Partition", "Labelled", "Unlabelled", "Included in training graph"),
            (
                ("Train", "40", "60", "100"),
                ("Validation", "20", "5", "0"),
                ("Test", "20", "5", "0"),
            ),
            "The training graph has 100 nodes. Adding the ten unlabelled holdout rows would let the future feature distribution influence the fitted representation.",
        ),
        walkthrough=(
            (
                "Lock independent partitions",
                "Define the boundary according to entities or dates before building distance relationships.",
            ),
            (
                "Fit using the full training pool",
                "Use the 40 observed targets and all 60 permitted unlabelled training feature rows.",
            ),
            (
                "Evaluate without rebuilding clusters",
                "Apply the fitted method to holdout items, then compare predictions with the verified holdout outcomes and disclose the labelled support.",
            ),
        ),
        why=(
            "Unlabelled holdout features can change distances or connect clusters. This can change which class a model would predict without ever seeing a holdout label.",
            "A separate transductive evaluation can ask how well the algorithm labels a known pool. Use an independent scoring protocol for claims about future cases.",
        ),
        read=(
            (
                "Read the source of every fitted operation",
                "Confirm that scaling, graph construction and pseudo-label thresholds were chosen without the final test.",
            ),
            (
                "Read the metric's observed support",
                "Keep full scored and verified-label counts distinct for each partition.",
            ),
        ),
        technical=(
            "Graph propagation relies on a neighbourhood structure, which means adding an unlabelled point can change connectivity. Self-training can also adapt to the feature distribution of the candidates it pseudo-labels.",
            "The right baseline is a labelled-only fit using the same verified train labels and scored on the same held-out outcomes.",
        ),
        adapt=(
            (
                "Split before the graph or pseudo-label loop",
                "Include groups and time windows in the split design where dependence matters.",
            ),
            (
                "Use a comparable baseline",
                "Hold feature transformations and scoring populations fixed to isolate any benefit from unlabelled training data.",
            ),
        ),
        pitfalls=(
            (
                "Building a graph before splitting because its inputs lack labels",
                "Create the graph inside the chosen training boundary.",
            ),
            (
                "Comparing a pool-labelling result with a future-case score",
                "Describe the evaluation protocol and compare like with like.",
            ),
        ),
        exercise=(
            "Can the trained model predict for the five unlabelled test rows?",
            "Yes. Predicting with the frozen plan is allowed. Exclude unknown outcomes from label-based metrics and report how many were scored.",
        ),
        python=(
            "Count training and holdout support without reading holdout targets into fit.",
            """counts = {"train": (40, 60), "validation": (20, 5), "test": (20, 5)}
labelled, unlabelled = counts["train"]
print("Training graph:", labelled + unlabelled)
print("Verified test support:", counts["test"][0])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Size of the training graph",
                    "Forty labelled plus sixty unlabelled training rows equals one hundred.",
                    "40",
                    "+",
                    "60",
                    "=",
                    "100",
                ),
            ),
        ),
    ),
    "semisupervised-vs-novelty": reviewed_lesson(
        question="Do you need a known class name or a warning that the case differs from normal?",
        meaning=(
            "A semi-supervised classifier learns named classes using a mixture of labelled and unlabelled training features. Novelty detection fits a verified normal reference and prioritizes departures from that reference.",
            "Choose based on what the team wants to know. A departure score can support inspection without naming the cause of a novel case.",
        ),
        case=WorkedCase(
            "A new failure mode needs a review even when it lacks a named class",
            "A team has 80 verified normal examples, eight known seal failures and 32 unlabelled runs. Incoming records may include a previously unrecorded failure mode.",
            ("Workflow", "Fitting evidence", "Useful output"),
            (
                (
                    "Semi-supervised classification",
                    "Normal and seal labels plus unlabelled train runs",
                    "Estimate one of the learned classes",
                ),
                (
                    "Novelty detection",
                    "80 verified normal runs",
                    "Score departure from the normal reference",
                ),
            ),
            "The classifier can help separate the known seal class from normal. The detector can route unusual unknown cases for inspection without identifying their failure type.",
        ),
        walkthrough=(
            (
                "Start with the operational question",
                "Ask whether the result needs a known type or an alert that a human should inspect.",
            ),
            (
                "Define the fit population",
                "Use both known classes and permitted unknown rows for semi-supervised classification. Keep only verified normal rows for the novelty reference.",
            ),
            (
                "Evaluate distinct outcomes",
                "Check label accuracy for known types and use held-out normal and faulty cases to measure novelty alert utility.",
            ),
        ),
        why=(
            "A two-class classifier can confidently misassign a new class to one of its known categories.",
            "A novelty detector may also flag a benign regime absent from the normal reference. Treat an alert as evidence for review.",
        ),
        read=(
            (
                "Check which labels informed fit",
                "Verify how normal was selected and whether enough examples of each known class were represented.",
            ),
            (
                "Compare outputs to suitable evidence",
                "Use labelled outcomes for class metrics and use alert ranking, workload and discovered fault types to assess novelty.",
            ),
        ),
        technical=(
            "The classifier assumes that unlabelled training points relate to the learned label structure under the chosen method. A new class can violate that assumption.",
            "Novelty detection learns the distribution of normal features under the chosen algorithm. Its score does not identify the type of departure.",
        ),
        adapt=(
            (
                "Write separate validation questions",
                "Measure recall for known seal faults and alerts among verified ordinary runs. Include realistic unseen failure modes when available.",
            ),
            (
                "Decide when to request inspection",
                "Allow a review outcome for ambiguous cases and record new classes as evidence accumulates.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting a high novelty score as one particular fault",
                "Use confirmation before assigning a class.",
            ),
            (
                "Adding unknown failure types to the negative reference",
                "Require evidence of normal operation for normal-only fit.",
            ),
        ),
        exercise=(
            "If the normal training set did not include winter operation, what could happen to a healthy winter observation?",
            "The detector may give it a high departure score. Verify whether it is a valid regime before treating the alert as a fault.",
        ),
        python=(
            "Compare how much data is eligible for each example workflow.",
            """normal, seal, unlabelled = 80, 8, 32
print("Novelty reference:", normal)
print("Semi-supervised train:", normal + seal + unlabelled)
print("Verified seal examples:", seal)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Known labels inside the semi-supervised training pool",
                    "Eighty normal labels and eight seal labels give eighty-eight observed labels.",
                    "80",
                    "+",
                    "8",
                    "=",
                    "88",
                ),
            ),
        ),
    ),
    "semisupervised-bundle-boundary": reviewed_lesson(
        question="How can you verify restored class predictions from a partially labelled fit?",
        meaning=(
            "A semi-supervised bundle stores a fitted estimator and the feature and label contract used for prediction. Retain the original table and split separately if you need to resume the tabular workflow.",
            "Verify the class identities too. A restored model can have the same codes or aggregate accuracy while reversing how those codes are presented to people.",
        ),
        case=WorkedCase(
            "A replay must preserve the class names as well as the number scored",
            "An asset inspection model learned the classes clear and inspect using some unlabelled training rows. The receiving team scores two prepared acceptance observations.",
            ("Case", "Expected restored class", "What to check"),
            (
                ("Low value", "clear", "Same raw class name"),
                ("High value", "inspect", "Same class and row identity"),
            ),
            "A row-by-row replay with the original feature order checks that class outputs retain their meaning after the estimator is loaded.",
        ),
        walkthrough=(
            (
                "Save the fitted bundle",
                "Inspect its method, training label counts and feature schema. Keep the Session data state separately.",
            ),
            (
                "Prepare matching input cases",
                "Use the same transformed feature order and a controlled scoring batch.",
            ),
            (
                "Replay the intended consumer",
                "Evaluate the restored predictions and confirm the decoded class names and row order.",
            ),
        ),
        why=(
            "Integer codes and display labels can be confused during a handoff. Inspecting decoded outputs helps catch a mismatch.",
            "If you need to continue training rather than score, preserve the original observed and unknown label states and their split.",
        ),
        read=(
            (
                "Check the artifact and class vocabulary",
                "Read the recorded method, format, feature order and class identities.",
            ),
            (
                "Inspect replay by row",
                "Use acceptance inputs that exercise each class and compare their decoded predictions. Use probability checks where the application consumes them.",
            ),
        ),
        technical=(
            "The artifact contains private fitted state and a JSON sidecar. Only load a serialized artifact from a source you trust.",
            "Some plans consume features generated by an upstream transformation. Match that representation before checking the saved estimator.",
        ),
        adapt=(
            (
                "Save a small acceptance batch",
                "Pick non-sensitive prepared inputs that cover the common predicted classes and edge rows.",
            ),
            (
                "Document how labels were encoded",
                "Store the expected raw classes and the missing marker separately so a new environment interprets them correctly.",
            ),
        ),
        pitfalls=(
            (
                "Checking only the number of predictions",
                "Compare the actual classes for known reference cases.",
            ),
            (
                "Substituting the checkpoint for the fitted bundle",
                "Use the artifact that contains the semi-supervised model and restore the needed data state as well.",
            ),
        ),
        exercise=(
            "If both examples now predict inspect but the artifact loads successfully, did the replay pass?",
            "No. Examine the changed low-value prediction, class mapping and upstream feature preparation.",
        ),
        python=(
            "Fit and replay a small classifier that learns from partially labelled observations.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"x": [0., .1, .2, .3, 5., 5.1, 5.2, 5.3, .15, 5.15],
                      "label": ["clear", None, "clear", None, "inspect", None, "inspect", None, "clear", "inspect"]})
def prepared():
    s = Session.ingest(frame).set_roles({"label": "target"})
    return s.inject_split(train_indices=list(range(8)), test_indices=[8, 9])

s = prepared()
s.semisupervised.fit(method="label_propagation", kernel="knn", n_neighbors=3)
with TemporaryDirectory() as directory:
    path = s.semisupervised.save_bundle(Path(directory) / "semi")
    restored = prepared().semisupervised.load_bundle(path, trusted=True)
    print("Restored classes:", list(restored.semisupervised.predict(partition="test").predictions))""",
        ),
    ),
    "semisupervised-ssl-pipeline": reviewed_lesson(
        question="Which observations shape the representation, and which shape the classifier?",
        meaning=(
            "A self-supervised encoder learns from a pretext objective on training inputs. Its frozen output can become features for a semi-supervised classifier, which uses the observed labels and unlabelled train points.",
            "A supervised head uses the same representations but fits on eligible labelled rows. Compare the two stages deliberately if you want to measure the value of unlabelled examples.",
        ),
        case=WorkedCase(
            "Two second-stage models use the same embeddings and different amounts of label evidence",
            "There are 100 training records, including 30 with observed classes, and 24 independently labelled holdout records. Fit the representation using only the training features.",
            ("Step", "Rows used for fit", "Observed labels used"),
            (
                ("Self-supervised encoder", "100", "0"),
                ("Supervised head", "30", "30"),
                ("Semi-supervised classifier", "100", "30"),
                ("Independent holdout scoring", "0", "0 during fit"),
            ),
            "The encoder and semi-supervised classifier can both derive signal from the 70 unknown training labels through features. Compare a head against the classifier after applying the same frozen encoder.",
        ),
        walkthrough=(
            (
                "Train the pretext encoder",
                "Use the 100 training inputs. Select the pretext design without training on holdout records.",
            ),
            (
                "Transform inputs with a frozen representation",
                "Generate embeddings for train and holdout without updating the encoder on the holdout.",
            ),
            (
                "Train and evaluate compatible second stages",
                "Fit the semi-supervised method on the 100 training embeddings and evaluate both approaches on the same 24 verified holdout outcomes.",
            ),
        ),
        why=(
            "Training the encoder on future points can create misleading evaluation even when labels are absent.",
            "A two-stage workflow can also be separated into useful comparisons. Compare against raw features at the same label budget to see whether the representation adds value.",
        ),
        read=(
            (
                "Trace both fit boundaries",
                "Inspect which inputs fit the encoder and which observed labels trained the downstream classifier.",
            ),
            (
                "Check the representation and resulting population",
                "Verify the embedding columns, their order and holdout label counts before reporting a score.",
            ),
        ),
        technical=(
            "The unsupervised pretext objective need not align with the downstream labels. The representation can lose a small feature that matters for a rare class.",
            "If the semi-supervised method relies on neighbourhoods, check whether similar embeddings correspond to similar classes. Compare held-out evidence with a simpler representation.",
        ),
        adapt=(
            (
                "Keep both fitted artifacts and the input contract",
                "Version the encoder and the semi-supervised model together. Document the columns used by the downstream fit.",
            ),
            (
                "Measure incremental value",
                "Compare raw semi-supervised features, encoded labelled-only predictions and encoded semi-supervised predictions under one holdout design.",
            ),
        ),
        pitfalls=(
            (
                "Feeding the original columns after designing for embeddings",
                "Attach or select the frozen encoder's columns explicitly.",
            ),
            (
                "Evaluating a learned embedding on inputs used to shape it outside training",
                "Freeze the encoder before scoring holdout examples.",
            ),
        ),
        exercise=(
            "Could the final test embeddings be computed without leaking the test if the encoder is frozen?",
            "Yes. Transforming a new row is a scoring step. The test must not update the encoder, graph or downstream model.",
        ),
        python=(
            "Compare the training supports for the encoder and second-stage alternatives.",
            """training, labelled, holdout = 100, 30, 24
print("Encoder training:", training)
print("Labelled-only head:", labelled)
print("Semi-supervised unknown labels:", training - labelled)
print("Independent score rows:", holdout)""",
        ),
        worked_equations=(
            (
                equation(
                    "Unlabelled training rows",
                    "Subtract thirty labelled rows from one hundred training rows to get seventy unlabelled rows.",
                    "100",
                    "−",
                    "30",
                    "=",
                    "70",
                ),
            ),
        ),
    ),
}
