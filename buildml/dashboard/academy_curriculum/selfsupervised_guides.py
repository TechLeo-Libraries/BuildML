"""Worked Academy lessons for self-supervised representations and heads."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row, word
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

SELF_SUPERVISED_LESSONS = {
    "ssl-pretext-then-head": reviewed_lesson(
        question="What evidence shows that a representation helps the target task?",
        meaning=(
            "Self-supervised pretraining creates an objective from input data. A model might reconstruct a partly hidden row, then expose a learned representation for a separate supervised task.",
            "The supervised head fits labels after pretraining. A small reconstruction error is evidence about the pretext task. Measure classification or regression performance separately.",
        ),
        case=WorkedCase(
            "Better reconstruction does not identify the better classifier",
            "Two train-only encoders are evaluated on the same validation inputs. Train each label head on the same observed training labels and measure balanced accuracy on the same validation cases.",
            ("Encoder", "Validation reconstruction error", "Head balanced accuracy"),
            (("A", "0.04", "64%"), ("B", "0.08", "76%")),
            "A reconstructs better while B produces features that give this head better balanced accuracy. Compare B's improvement with a raw-feature model and use a separate final holdout.",
        ),
        walkthrough=(
            (
                "Keep the fitting evidence comparable",
                "Fit both encoders on the same training inputs. Give each head the same labelled observations.",
            ),
            (
                "Read the two evaluation columns",
                "A's 0.04 is smaller than 0.08. B's 76% is 12 points higher than A's 64% on the supervised task.",
            ),
            (
                "Check what generalizes",
                "Confirm the head's performance by class and under other splits. Retain an independent test for the selected representation.",
            ),
        ),
        why=(
            "The objective can favour high-variance inputs unrelated to the target. A representation useful for reconstruction can lose a small but predictive feature.",
            "A raw-feature baseline shows whether a separate encoder adds value at the actual label budget and inference cost.",
        ),
        read=(
            (
                "Read training and holdout supports",
                "Record how many inputs fitted the encoder and how many labelled examples fitted and scored the head.",
            ),
            (
                "Check the target evidence",
                "Inspect the chosen downstream metric, differences by class and variation across seeds or folds.",
            ),
        ),
        technical=(
            "The fitted encoder maps input features to a representation. A frozen head workflow transforms new rows without updating the encoder on them.",
            "Different pretext and head choices can move performance in opposite directions. Select the complete candidate pipeline on development data.",
        ),
        adapt=(
            (
                "Design a pretext task related to expected structure",
                "For repeated machine measurements, decide what relationships should survive the representation.",
            ),
            (
                "Compare with the simplest useful supervised baseline",
                "Use the same training labels and holdout and compare results as the label budget changes.",
            ),
        ),
        pitfalls=(
            (
                "Tuning the encoder on the final test",
                "Use development evidence for representation and head choices.",
            ),
            (
                "Claiming target improvement from reconstruction loss alone",
                "Measure the actual supervised objective.",
            ),
        ),
        exercise=(
            "Which encoder reconstructed the validation inputs better, and which should be evaluated next for classification?",
            "A is better at the measured reconstruction task. B is the stronger classification candidate on these validation results.",
        ),
        python=(
            "Measure the downstream improvement between these two heads.",
            """balanced_accuracy = {"A": 64, "B": 76}
print("Gain with encoder B:", balanced_accuracy["B"] - balanced_accuracy["A"], "percentage points")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Head score gain",
                    "Seventy-six percent minus sixty-four percent equals twelve percentage points.",
                    "76%",
                    "−",
                    "64%",
                    "=",
                    "12",
                    word("\u00a0percentage points"),
                ),
            ),
        ),
    ),
    "ssl-masked-tabular": reviewed_lesson(
        question="How can a model learn from a table with no target labels?",
        meaning=(
            "Masked tabular pretraining hides some observed input values and asks a model to reconstruct the original row. The original measurements provide the learning target without an external class label.",
            "The core BuildML masked-tabular implementation trains a small reconstruction network and exposes latent features. Its pretext target is the whole clean feature vector.",
        ),
        case=WorkedCase(
            "Reconstructing a hidden value does not excuse mistakes on visible columns",
            "A training example has three clean scaled features, 2, 4 and 8. The second is masked and filled with zero in the model input. Consider a decoder that returns 1.5, 3 and 8.",
            ("Feature", "Clean target", "Corrupted input", "Decoder output", "Squared error"),
            (
                ("One", "2", "2", "1.5", "0.25"),
                ("Two", "4", "0", "3", "1.00"),
                ("Three", "8", "8", "8", "0.00"),
            ),
            "The illustrative whole-vector mean squared error is about 0.417. A masked-only score would be 1.00. Those are different reconstruction objectives.",
        ),
        walkthrough=(
            (
                "Preserve the clean training row",
                "Keep the original observed features as the reconstruction target. Apply the mask only to the network input.",
            ),
            (
                "Calculate each squared difference",
                "The prediction misses by 0.5 and one in the first two features and matches the third.",
            ),
            (
                "Read the aggregation rule",
                "Average 0.25, 1 and zero across all three features. Later use the learned representation to test a downstream task.",
            ),
        ),
        why=(
            "A mask forces the network to use relationships among values instead of simply copying everything it sees.",
            "A suitable masking policy depends on the available signal. Too much masking can leave too little context to reconstruct useful patterns.",
        ),
        read=(
            (
                "Read the masked fraction and weighting",
                "Check how masked positions were selected, which target values were scored and whether input scales are comparable.",
            ),
            (
                "Separate naturally missing values from synthetic masking",
                "Use a defined preprocessing policy for actual missing values. Never assume the original value of a cell that was already missing.",
            ),
        ),
        technical=(
            "The sklearn core encoder trains an MLP against clean feature vectors from corrupted views. The intermediate activation becomes the representation when applied to prepared input.",
            "Corruption probability, useful dependencies and network capacity affect what is learned. Validate the learned representation on independent downstream examples.",
        ),
        adapt=(
            (
                "Choose suitable input units",
                "Scale training features so high-variance columns do not dominate reconstruction without a reason.",
            ),
            (
                "Compare masking designs on development data",
                "Choose an appropriate fraction and check whether the representations improve the intended task.",
            ),
        ),
        pitfalls=(
            (
                "Using the synthetic fill value as the target for the hidden feature",
                "Keep the original observed value as its reconstruction target.",
            ),
            (
                "Treating reconstruction as automatic imputation for operations",
                "Validate an imputation policy separately on realistically missing measurements.",
            ),
        ),
        exercise=(
            "If only the hidden feature were scored, what would the loss be?",
            "The squared error would be one. The other two features would be outside that masked-only measure.",
        ),
        python=(
            "Calculate and compare whole-vector and masked-only errors.",
            """original = [2, 4, 8]
reconstructed = [1.5, 3, 8]
squared = [(a - b) ** 2 for a, b in zip(original, reconstructed)]
print(f"Whole vector: {sum(squared) / len(squared):.3f}")
print(f"Masked feature only: {squared[1]:.3f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Whole-vector mean squared error",
                    "Zero point two five plus one plus zero divided by three is about zero point four one seven.",
                    fraction(row("0.25", "+", "1", "+", "0"), "3"),
                    "≈",
                    "0.417",
                ),
            ),
        ),
    ),
    "ssl-vs-backbone-transfer": reviewed_lesson(
        question="Where did the representation's weights come from?",
        meaning=(
            "Training a tabular pretext encoder makes weights from the permitted training table. Transferring a backbone starts with weights trained elsewhere, then freezes or adapts parts of the network for the current task.",
            "The workflows have different input contracts and validation questions. A transfer model's original training domain and the fine-tuning split both affect what evidence you need.",
        ),
        case=WorkedCase(
            "The same inspection label has different input contracts for sensor rows and images",
            "A factory records 12 numeric machine readings and also photographs each panel. Two teams want to predict the same inspection outcome.",
            ("Workflow", "Input supplied", "Starting weights", "Current training"),
            (
                (
                    "Tabular SSL",
                    "12 prepared readings per row",
                    "New encoder",
                    "Masked pretext on train rows, then a head",
                ),
                (
                    "Image transfer",
                    "Images prepared for the backbone",
                    "Previously trained image weights",
                    "A supervised head with a frozen backbone",
                ),
            ),
            "The two approaches can share held-out cases and labels, but the representation and preprocessing differ. Fit and evaluate each with its own compatible inputs.",
        ),
        walkthrough=(
            (
                "Document representation provenance",
                "Record whether weights were learned on current features or loaded from a stated model source.",
            ),
            (
                "Check what can change during fit",
                "For the table, fit the pretext model on training rows. For the frozen image route, train the head while keeping the backbone parameters fixed.",
            ),
            (
                "Compare the downstream task",
                "Use the same held-out inspection identities and metric. Check processing cost and errors where either modality is missing.",
            ),
        ),
        why=(
            "A model pretrained on natural images may be a poor match for a sensor table or a different image domain.",
            "Knowing the source of weights helps assess their limitations and distinguish the cost of fitting a head from adapting a large backbone.",
        ),
        read=(
            (
                "Inspect the data format expected by each path",
                "For images check size, channel order and normalization. For tables check the order and scale of the numeric features.",
            ),
            (
                "Inspect trainable parameter choices",
                "Identify which layers are frozen, updated or newly initialized and where each was trained.",
            ),
        ),
        technical=(
            "The core masked-tabular encoder is sized for a numeric feature vector. Torch backbone transfer can use published weights with modality-specific preprocessing.",
            "Partial fine-tuning adapts selected parameters but can demand more data and compute. Compare against a frozen backbone on the same task before attributing gains to adaptation.",
        ),
        adapt=(
            (
                "Use a representation suited to your data",
                "Choose a known compatible backbone or a tabular feature recipe. Record the exact preprocessing and weight version.",
            ),
            (
                "Check input provenance and evaluation boundaries",
                "Where multiple modalities refer to the same asset, use an entity-aware split so related records cannot cross the boundary.",
            ),
        ),
        pitfalls=(
            (
                "Assuming pretrained means suitable for the new domain",
                "Test performance on representative held-out inputs.",
            ),
            (
                "Treating an attached head as whole-model fine-tuning",
                "Verify which underlying layers actually receive updates.",
            ),
        ),
        exercise=(
            "Do the two paths described here train the same number of weights on the inspection labels?",
            "Not by definition. The table pretext trains before using labels. The frozen image path fits the attached head on labels and keeps the existing backbone weights fixed.",
        ),
        python=(
            "Identify which current training step updates representation weights.",
            """workflows = {"Table pretext": True, "Frozen image transfer": False}
for name, updates in workflows.items():
    print(f"{name}: updates representation {updates}")""",
        ),
    ),
    "ssl-bundle-boundary": reviewed_lesson(
        question="Will the restored encoder produce the representation the head expects?",
        meaning=(
            "An SSL bundle can save a fitted encoder with an optional fitted head. If the head consumes embeddings, those components need a compatible input pipeline and stable embedding order.",
            "Replay the representation itself before comparing the predictions. A matching output shape alone cannot establish that feature meanings survived the move.",
        ),
        case=WorkedCase(
            "Two embeddings have the same shape and lead to different decisions",
            "A reference encoder produces a two-coordinate embedding of 0.2 and 0.8 for an inspection example. A replay produced the same values in the opposite order. The simple head uses weight two on the first coordinate only.",
            ("Trial", "Embedding", "Head score", "Flag at 1"),
            (("Reference", "0.2, 0.8", "0.4", "No"), ("Swapped columns", "0.8, 0.2", "1.6", "Yes")),
            "The output shape is unchanged, but the swapped representation changes the decision. Compare named output columns and per-example values.",
        ),
        walkthrough=(
            (
                "Load the matched versions",
                "Restore the encoder and head fitted for the same representation. Use the captured raw feature contract as input.",
            ),
            (
                "Compare output order and values",
                "The head receives the first coordinate. Swapping which feature appears first changes the intermediate value multiplied by two.",
            ),
            (
                "Compare downstream results",
                "Verify class mapping or regression units and test predictions on a fixed batch. If outputs change, check both stages before replacing the published workflow.",
            ),
        ),
        why=(
            "An encoder and a head may each load successfully even when their versions are incompatible.",
            "Two-stage tests isolate whether changes originate in the input preparation, encoding or supervised model.",
        ),
        read=(
            (
                "Check what the bundle contains",
                "Inspect encoder backend, feature contract, representation dimensions and whether a trained head was saved.",
            ),
            (
                "Check intermediate and final results",
                "Match input rows by identity and compare named embeddings and task predictions under compatible dependencies.",
            ),
        ),
        technical=(
            "BuildML stores SSL fitted state separately from the Session checkpoint. Load serialized estimator artifacts only from a trusted source.",
            "An encoder-only bundle can be sufficient for embedding generation. A serving workflow that predicts labels also needs a compatible downstream head and label vocabulary.",
        ),
        adapt=(
            (
                "Choose stable examples for a replay",
                "Capture realistic prepared feature rows and store expected representations or numerical tolerances.",
            ),
            (
                "Version fitted stages as a unit",
                "Save the preprocessor, encoder, output schema, head and class mapping with the deployment workflow.",
            ),
        ),
        pitfalls=(
            (
                "Checking only the representation width",
                "Compare coordinates, names and their ordering.",
            ),
            (
                "Loading a Torch trainer artifact for a standalone tabular encoder",
                "Check the artifact format and use the appropriate SSL restore operation.",
            ),
        ),
        exercise=(
            "Would confidence in an identical embedding mean you can skip the prediction replay?",
            "No. The head and class mapping can change even when the representation is identical.",
        ),
        python=(
            "Show how a coordinate swap changes the simple head output.",
            """for name, embedding in [("Reference", (.2, .8)), ("Swapped", (.8, .2))]:
    score = 2 * embedding[0]
    print(f"{name}: score {score:.1f}, flag {score >= 1}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Head score with swapped coordinates",
                    "Two times zero point eight equals one point six.",
                    "2",
                    "×",
                    "0.8",
                    "=",
                    "1.6",
                ),
            ),
        ),
    ),
}
