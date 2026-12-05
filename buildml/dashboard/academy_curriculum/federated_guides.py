"""Worked Academy cases for local client simulation and averaging updates."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

FEDERATED_LESSONS = {
    "federated-simulation": reviewed_lesson(
        question="Can good pooled performance hide poor results for a small client?",
        meaning=(
            "A local federated simulation groups training rows into clients, fits client models or updates, and combines them into one model. It represents a proposed coordination pattern on a local dataset.",
            "Evaluate the global model on independent rows and inspect each client's support. The pooled result and average client result weight the observations differently.",
        ),
        case=WorkedCase(
            "One large site dominates pooled accuracy",
            "A frozen model gets 90 of 100 held-out cases correct at site A and one of ten correct at site B.",
            ("Evaluation view", "Support", "Accuracy"),
            (
                ("Site A", "100", "90%"),
                ("Site B", "10", "10%"),
                ("All held-out rows", "110", "About 82.7%"),
                ("Equal site average", "2 sites", "50%"),
            ),
            "The pooled value is driven by A. Review B's support, deployment context and errors before deciding whether a shared model is useful at both sites.",
        ),
        walkthrough=(
            (
                "Preserve the fit and score populations",
                "Fit client updates from allowed train rows and reserve test labels for evaluation.",
            ),
            (
                "Calculate both summaries",
                "Pool 91 correct of 110 cases for row accuracy. Average the two site rates for an equal-client view.",
            ),
            (
                "Investigate differing results",
                "Check data quality, outcome definitions and site support. Test new-client generalization separately if the workflow will serve unfamiliar sites.",
            ),
        ),
        why=(
            "Client groups can differ in amount of data and operating conditions. One large client can hide problems that affect a small one.",
            "A local simulation can compare algorithms and participation assumptions. Network behavior, access controls and privacy need separate evidence.",
        ),
        read=(
            (
                "Read client membership and eligible counts",
                "Check which clients participated in each round and what each contributed.",
            ),
            (
                "Read pooled and per-client results",
                "Look for small or missing evaluation clients before interpreting an aggregate.",
            ),
        ),
        technical=(
            "The default assessment population may include already known clients. Measuring new-client generalization requires holding out clients rather than just their rows.",
            "Client count, row weight and participation fraction affect optimization. They are separate from any secure aggregation mechanism.",
        ),
        adapt=(
            (
                "Choose splits that fit the goal",
                "Use known-client later rows for ongoing service and grouped client holdout for new-client assessments.",
            ),
            (
                "Compare against meaningful baselines",
                "Include pooled training, local-only fits or other compatible approaches and read both client distributions and total errors.",
            ),
        ),
        pitfalls=(
            (
                "Assuming a local simulator demonstrates distributed privacy",
                "Review separation, transport and security from evidence in the actual deployment.",
            ),
            (
                "Reporting pooled accuracy without client counts",
                "Include per-client support and show the averaging policy.",
            ),
        ),
        exercise=(
            "If site B doubled its case count and maintained 10% accuracy, would the equal-client average change?",
            "No. It still averages 90% and 10%. Pooled accuracy would decline because B now supplies more evaluated rows.",
        ),
        python=(
            "Compare row-weighted and equal-client accuracy.",
            """from statistics import mean

sites = [(90, 100), (1, 10)]
correct = sum(hits for hits, _ in sites)
total = sum(rows for _, rows in sites)
print(f"Pooled: {correct / total:.1%}")
print(f"Equal clients: {mean(hits / rows for hits, rows in sites):.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Pooled accuracy",
                    "Ninety-one correct predictions divided by one hundred ten is about eighty-two point seven percent.",
                    fraction("91", "110"),
                    "≈",
                    "82.7%",
                ),
            ),
        ),
    ),
    "federated-fedavg": reviewed_lesson(
        question="What does the server weight when it averages local coefficients?",
        meaning=(
            "FedAvg combines client model states after local training. In a row-weighted average a client with more training observations contributes a larger share of the update.",
            "Compare compatible coefficient vectors at the same round and with the same feature and label order. Averaging different feature contracts has no consistent meaning.",
        ),
        case=WorkedCase(
            "A larger client moves the average toward its local coefficient",
            "At the end of a round, client A has 80 fitting rows and coefficient 0.20. Client B has 20 rows and coefficient −0.10.",
            ("Client", "Fitting rows", "Local coefficient", "Share of total weight"),
            (("A", "80", "0.20", "0.80"), ("B", "20", "−0.10", "0.20")),
            "The weighted coefficient is 0.14. The equal-client average would be 0.05. Choose the aggregation interpretation before using it to discuss client representation.",
        ),
        walkthrough=(
            (
                "Check that the parameter is comparable",
                "The coefficient has the same feature and class orientation in both local models.",
            ),
            (
                "Form weights from the participating rows",
                "A contributes eighty of one hundred rows. B contributes the remaining twenty.",
            ),
            (
                "Combine and evaluate",
                "Compute the weighted coefficient for this round. Check the resulting model's performance for both clients instead of interpreting the coefficient alone.",
            ),
        ),
        why=(
            "A larger client can drive the global model even if users care equally about every site.",
            "A common global state does not establish that the model fits every client's operating environment.",
        ),
        read=(
            (
                "Read the participating client and row counts",
                "Recorded round counts determine the weights. Clients that did not join do not contribute.",
            ),
            (
                "Read model compatibility",
                "Check feature names, normalization and class ordering align across the local updates.",
            ),
        ),
        technical=(
            "BuildML's native implementation averages compatible coefficient or intercept arrays weighted by eligible row count. This is a local aggregation computation.",
            "The result generally differs from training a pooled model from scratch, especially after several local training steps or when data varies by client.",
        ),
        adapt=(
            (
                "Audit one round with a small oracle",
                "Compare the exact participating counts and one parameter with an independent weighted average.",
            ),
            (
                "Measure outcomes by client",
                "Report how aggregation choices affect large and small sites and validate on independent cases.",
            ),
        ),
        pitfalls=(
            (
                "Using a simple average when client counts differ",
                "Apply and disclose the chosen weighting rule.",
            ),
            (
                "Averaging states with unmatched features",
                "Align the fitted contracts before combining parameters.",
            ),
        ),
        exercise=(
            "If both clients have 50 eligible rows, what is the aggregate coefficient?",
            "The weights are equal, so the coefficient is 0.05.",
        ),
        python=(
            "Calculate both displayed coefficient averages.",
            """from statistics import mean

clients = [(80, .20), (20, -.10)]
weighted = sum(rows * value for rows, value in clients) / sum(rows for rows, _ in clients)
print(f"Row-weighted: {weighted:.2f}")
print(f"Equal clients: {mean(value for _, value in clients):.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Row-weighted coefficient",
                    "Eighty percent times zero point two minus twenty percent times zero point one gives zero point one four.",
                    "0.80",
                    "×",
                    "0.20",
                    "−",
                    "0.20",
                    "×",
                    "0.10",
                    "=",
                    "0.14",
                ),
            ),
        ),
    ),
    "federated-fedprox": reviewed_lesson(
        question="How does the configured pull affect a local update?",
        meaning=(
            "A proximal adjustment discourages local parameters from moving far from the shared round state. BuildML's supported FedProx path applies a pull after a local epoch.",
            "The strength controls one part of the training recipe. A smaller local deviation can help or hurt different sites, so compare the actual holdout performance.",
        ),
        case=WorkedCase(
            "The proximal pull reduces a local deviation from 0.8 to 0.6",
            "A global coefficient is 1.0. After local training an eligible client has coefficient 1.8. Apply the documented pull with strength 0.25.",
            ("Quantity", "Value"),
            (
                ("Local minus global", "0.8"),
                ("Pull amount", "0.2"),
                ("Adjusted local coefficient", "1.6"),
            ),
            "The adjustment moves the local coefficient toward the global value. It does not discard the local update. The new coefficient still differs by 0.6.",
        ),
        walkthrough=(
            ("Find the round's reference", "Use the global value the client began from."),
            ("Compute the pull", "Multiply the local deviation 0.8 by the chosen strength 0.25."),
            (
                "Subtract it before aggregation",
                "Subtract 0.2 from 1.8. Examine the trade-off between local learning and common behaviour on held-out cases.",
            ),
        ),
        why=(
            "Clients can move in different directions under heterogeneous data. Moderating those moves can change the shared trajectory.",
            "Excessive pull can suppress important site-specific signal. Check both aggregated and client-specific outcomes.",
        ),
        read=(
            (
                "Read the configured strength and update schedule",
                "Compare rounds, local epochs and how often the pull was applied.",
            ),
            (
                "Review the effect on independent metrics",
                "Compare against FedAvg under the same eligible clients and budget.",
            ),
        ),
        technical=(
            "BuildML's implementation uses a disclosed coefficient pull around the round's global state. This example shows that update rather than solving an entire local proximal optimization problem.",
            "The best setting depends on the local learning rate, training epochs and distribution differences among clients.",
        ),
        adapt=(
            (
                "Choose a small set of justified strengths",
                "Compare stability and performance on development clients or time windows.",
            ),
            (
                "Report who benefits",
                "Use per-client outcomes and support to distinguish overall improvements from a redistributed error.",
            ),
        ),
        pitfalls=(
            (
                "Assuming more pull always improves stability or accuracy",
                "Measure the effect under the chosen local update schedule.",
            ),
            (
                "Comparing with FedAvg using unrelated participation settings",
                "Hold client populations and compute budget fixed.",
            ),
        ),
        exercise=(
            "If the local coefficient already equals the global reference, how large is the pull?",
            "Zero. There is no deviation to reduce.",
        ),
        python=(
            "Calculate the displayed adjustment.",
            """global_value, local_value, strength = 1.0, 1.8, .25
pull = strength * (local_value - global_value)
print(f"Adjusted coefficient: {local_value - pull:.1f}")
print(f"Pull: {pull:.1f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Adjusted local coefficient",
                    "One point eight minus one quarter times the difference between one point eight and one equals one point six.",
                    "1.8",
                    "−",
                    "0.25",
                    "×",
                    "(",
                    "1.8",
                    "−",
                    "1.0",
                    ")",
                    "=",
                    "1.6",
                ),
            ),
        ),
    ),
    "federated-flower-backend": reviewed_lesson(
        question="What does a local Flower run tell you about client participation?",
        meaning=(
            "The optional Flower adapter can coordinate local client updates and combine them using the configured strategy. Workflows in this path are simulations on partitioned Session data.",
            "Read the actual participants, eligible rows and strategy output. Connecting clients across organizations and protecting their updates require additional deployment design and verification.",
        ),
        case=WorkedCase(
            "A missing client changes the population represented in a round",
            "There are three eligible client groups with 40, 30 and 10 rows. Only the first and third clients participate in the illustrated round.",
            ("Client", "Eligible rows", "Present this round", "Share of participating rows"),
            (("A", "40", "Yes", "80%"), ("B", "30", "No", "0%"), ("C", "10", "Yes", "20%")),
            "The round combines 50 observed rows of eligible client support. Compare that participation with the intended sampling design before interpreting the fitted trajectory.",
        ),
        walkthrough=(
            (
                "Verify the backend and eligible client set",
                "Read the client column, installed dependencies and simulated strategy.",
            ),
            (
                "Reconcile the round ledger",
                "A and C supplied updates. The displayed weights use their combined 50 rows.",
            ),
            (
                "Assess interaction beyond the ledger",
                "Check the frozen model's outcomes on real evaluation rows. A local round does not test network failures or protections of a distributed setup.",
            ),
        ),
        why=(
            "Client selection can change whose data influences a round. Missing clients may differ systematically from those able to participate.",
            "Recording backend and participating weights helps compare results without assuming every eligible client updated every time.",
        ),
        read=(
            (
                "Read selected versus eligible clients",
                "Check the actual number of updates and any excluded groups for each round.",
            ),
            (
                "Read limitations of the operating environment",
                "Distinguish local simulation work from properties that would require a distributed verification.",
            ),
        ),
        technical=(
            "BuildML integrates Flower client and strategy interfaces for a local simulation. The same labels can describe strategies deployed differently elsewhere.",
            "Sampled participation, local epochs and client weights all affect the result. An aggregation success does not by itself verify privacy.",
        ),
        adapt=(
            (
                "Select a scenario appropriate to your use",
                "Simulate participation and client imbalance realistically, and evaluate held-out client groups.",
            ),
            (
                "Check what data and updates are visible",
                "Document access assumptions and review deployment controls separately when planning a distributed system.",
            ),
        ),
        pitfalls=(
            (
                "Reporting weights using all eligible rows when only some clients joined",
                "Use the actual participating support for the displayed update.",
            ),
            (
                "Assuming a local Flower run verifies secure aggregation",
                "Check the controls used by the environment that actually handles updates.",
            ),
        ),
        exercise=(
            "If B also joins the round, what share comes from A?",
            "A supplies 40 of 80 participating rows, or 50%.",
        ),
        python=(
            "Calculate the weights represented by the round.",
            """participants = {"A": 40, "C": 10}
total = sum(participants.values())
print("Rows participating:", total)
for client, rows in participants.items():
    print(f"{client}: {rows / total:.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Participating weight of client A",
                    "Forty out of fifty participating rows equals eighty percent.",
                    fraction("40", "50"),
                    "=",
                    "80%",
                ),
            ),
        ),
    ),
    "federated-bundle-boundary": reviewed_lesson(
        question="Can the receiver score the same records and audit the training rounds?",
        meaning=(
            "A federated bundle saves the fitted global model and related configuration, including the feature and class contract. Round history records participation and update information.",
            "A Session checkpoint preserves data and split state separately. For a handoff, check both the desired prediction output and the evidence needed to trace how the model was fitted.",
        ),
        case=WorkedCase(
            "One global model is replayed while its training history stays auditable",
            "An analyst hands off a fitted model from a two-client simulation and a fixed held-out scoring batch. The receiver needs the same predicted labels and the round records.",
            ("Need", "Acceptance check"),
            (
                ("Predict", "Same labels for each prepared held-out row"),
                ("Audit the training setup", "Preserved method, eligible clients and history"),
                (
                    "Recreate the simulation",
                    "Compatible saved dataset, splits and matching configuration",
                ),
            ),
            "A functioning prediction does not reproduce the training process by itself. Check the specific artifact and state needed for each use.",
        ),
        walkthrough=(
            (
                "Record model and metadata",
                "Save the fitted bundle and report its method, feature and class ordering.",
            ),
            (
                "Restore compatible prepared inputs",
                "Load your own bundle and score the same held-out records in a fresh Session.",
            ),
            (
                "Compare predictions and history",
                "Verify the row labels and recorded rounds. Keep private data under the proper scope when sharing artifacts.",
            ),
        ),
        why=(
            "Round details can explain why two fitted models differ even with the same headline method.",
            "A local replay helps catch feature-order or label-encoding problems without rerunning the training procedure.",
        ),
        read=(
            (
                "Read the stored plan and logs",
                "Check backend, client column, class labels, features and round entries.",
            ),
            (
                "Read results by row identity",
                "Verify compatible scoring inputs and align replay predictions to the original records.",
            ),
        ),
        technical=(
            "The bundle stores fitted global state and disclosures. A separate Session artifact can restore tabular context. Load serialized model state only when you trust its source.",
            "Continuing or rerunning training may require client snapshots and configuration beyond what prediction replay needs.",
        ),
        adapt=(
            (
                "Save both acceptance evidence and configuration",
                "Record independent inputs, outputs, round settings and data versions.",
            ),
            (
                "Check client and feature identities",
                "Choose a test batch with multiple clients and compare labels, not just an aggregate score.",
            ),
        ),
        pitfalls=(
            (
                "Keeping round logs but discarding the fitted model",
                "Save the estimator artifact needed for inference.",
            ),
            (
                "Assuming a loaded model recreates all client data",
                "Restore compatible data and partitions for workflow reproduction.",
            ),
        ),
        exercise=(
            "If the restored labels match, does that prove a newly rerun simulation will produce the same weights?",
            "No. Rerunning training depends on client selection, data, random state and compatible dependencies.",
        ),
        python=(
            "Replay a fitted two-client simulation from a trusted local artifact.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

rows = [(site, float(i % 2), i % 2) for site in ("A", "B") for i in range(12)]
frame = pd.DataFrame(rows, columns=["site", "x", "label"])
def prepared():
    s = Session.ingest(frame).set_roles({"site": "group", "x": "feature", "label": "target"})
    return s.inject_split(train_indices=list(range(10)) + list(range(12, 22)),
                          test_indices=[10, 11, 22, 23])

s = prepared()
s.federated.fit(backend="native", method="fedavg", estimator="sgd_classifier",
                n_rounds=2, local_epochs=1, random_state=0)
before = s.federated.predict(partition="test").predictions
with TemporaryDirectory() as directory:
    path = s.federated.save_bundle(Path(directory) / "model")
    restored = prepared().federated.load_bundle(path, trusted=True)
    after = restored.federated.predict(partition="test").predictions
    print("Same predictions:", tuple(before) == tuple(after))
    print("Recorded rounds:", len(restored.federated_plan.round_history))""",
        ),
    ),
}
