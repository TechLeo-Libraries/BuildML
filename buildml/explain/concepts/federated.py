# ruff: noqa: E501
"""Federated learning (local FedAvg simulation) concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

FEDERATED_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="federated-simulation",
            title="Local federated learning simulation on Session clients",
            summary="Partition train rows by a client/group column; run local updates; average coefficients in-process: not a networked FL platform.",
            definition=(
                "Federated learning in BuildML simulates FedAvg-style rounds on "
                "Session data: each distinct client/group id is a 'client' whose "
                "local updates see only that client's train rows. The server "
                "aggregates coef_/intercept_ with sample-size weights in-process."
            ),
            intuition=(
                "Many small sites train privately on their own sheets, then send "
                "weight updates to a coordinator that averages them: here the "
                "sites are columns in one table and the coordinator is local."
            ),
            formal_idea=(
                "w_{t+1} = Σ_k (n_k / n) w_{t+1}^{(k)} where each client k starts "
                "from w_t and trains on D_k^{train} only."
            ),
            why_it_matters=(
                "Centralized pooling hides client heterogeneity and privacy boundaries.",
                "Training on holdout partitions is leakage.",
            ),
            how_buildml_uses=(
                "session.federated.fit(backend='native'|'flower') → "
                "session.federated.evaluate / session.federated.predict.",
                "Client column from role='group' or client_column=.",
            ),
            interpretation_rules=(
                "Read backend, n_clients, round_history, global + per-client holdout metrics, disclosures.",
                "Disclosures state simulation limits: not secure aggregation; flower still local by default.",
            ),
            assumptions=(
                "Exactly one target; a client/group column; numeric non-null features; "
                "estimators expose coef_/intercept_.",
            ),
            failure_modes=("Fewer than two eligible clients; clients with too few train rows.",),
            anti_patterns=(
                "Claiming production FL networking or cryptographic privacy from this simulation.",
            ),
            worked_example_pattern=(
                "Use three simulated clients, one per store, with each store's training rows "
                "grouped together. Record both client sizes and local validation performance.",
                "One store can drive the global score if it has most of the rows. Per-client "
                "results show whether small stores also benefit.",
                "Report both overall and client-level results. In this simulation the rows are in "
                "one process, so assess a distributed deployment separately.",
            ),
            related_concepts=(
                "federated-fedavg",
                "federated-fedprox",
                "federated-flower-backend",
                "federated-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="federated-flower-backend",
            title="Flower (flwr) backend: NumPyClient + aggregation (still local sim)",
            summary=(
                "backend='flower' with buildml[federated-industry] wraps Session "
                "client partitions as Flower NumPyClients and aggregates with flwr."
            ),
            definition=(
                "When flwr is installed, session.federated.fit can route through Flower: "
                "each client partition becomes a NumPyClient, local fit delegates "
                "to the same sklearn linear/SGD path, and flwr.server.strategy.aggregate "
                "performs weighted averaging. This still executes in-process on "
                "Session data unless you deploy a real Flower runtime yourself."
            ),
            intuition=(
                "Same classroom FedAvg exercise, but the averaging math goes "
                "through Flower's library instead of BuildML's native helper."
            ),
            formal_idea="Flower FedAvg weighted ndarray aggregation over client updates.",
            why_it_matters=(
                "Industry library integration without claiming a production FL network stack.",
            ),
            how_buildml_uses=(
                "pip install 'buildml[federated-industry]' then "
                "session.federated.fit(backend='flower', method='fedavg').",
            ),
            interpretation_rules=(
                "Check plan.backend=='flower', round_history aggregation field, disclosures.",
            ),
            assumptions=("Same linear/SGD coef path as native; flwr extra installed.",),
            failure_modes=("Requesting flower without flwr raises MissingExtraError.",),
            anti_patterns=(
                "Claiming Flower backend implies gRPC deployment or secure aggregation.",
            ),
            worked_example_pattern=(
                "Run a small set of simulated stores through the native and Flower FedAvg paths. "
                "Use the same starting parameters, client partitions, and local settings.",
                "The round reports tell you which stores contributed and how many rows they "
                "supplied. Flower provides an integration route for the same local-update "
                "experiment.",
                "Compare coefficients and scoring results for the intended configuration. Verify "
                "real client connectivity and data boundaries separately if you deploy the "
                "runtime.",
            ),
            related_concepts=(
                "federated-simulation",
                "federated-fedavg",
                "federated-bundle-boundary",
            ),
        ),
        _note(
            key="federated-fedavg",
            title="FedAvg coefficient averaging (weighted-by-n)",
            summary="Clients train from the global linear/SGD weights; the server averages coef_/intercept_ weighted by local n.",
            definition=(
                "method='fedavg' clones global coef_/intercept_ to each selected "
                "client, runs local_epochs of partial_fit or .fit on that client's "
                "train rows, then aggregates with weights proportional to n_k."
            ),
            intuition=(
                "Everyone starts from the same chalkboard, practices on their own "
                "problems, then the class average becomes the new chalkboard."
            ),
            formal_idea=(
                "McMahan et al. FedAvg for models with additive parameters; here "
                "sklearn linear/SGD families."
            ),
            why_it_matters=(
                "Demonstrates federated aggregation in a local simulation; it does not provide network transport.",
            ),
            how_buildml_uses=(
                "session.federated.fit(method='fedavg', estimator='sgd_classifier'|...).",
            ),
            interpretation_rules=(
                "Inspect round_history mean_client_train_metric and holdout accuracy/R².",
            ),
            assumptions=("Compatible coef_ shapes across clients (shared feature space).",),
            failure_modes=("Non-linear models without coef_; severe client drift.",),
            anti_patterns=("Calling this secure multi-party computation.",),
            worked_example_pattern=(
                "Two clients send a coefficient of 1 and 3 after local training. The first used "
                "100 rows and the second used 300.",
                "The row-weighted average is 2.5. With three quarters of the fitting rows, the larger "
                "client has more influence.",
                "Compare the aggregate with each local result and check performance on both "
                "clients' holdouts before increasing the local training budget.",
            ),
            related_concepts=("federated-simulation", "federated-fedprox"),
        ),
        _note(
            key="federated-fedprox",
            title="FedProx proximal pull toward the global model",
            summary="After each local epoch, pull client coefficients toward the round's global weights by mu.",
            definition=(
                "method='fedprox' requires mu > 0. After each local epoch, "
                "the local coefficient is adjusted by subtracting its difference from the global "
                "coefficient multiplied by mu."
            ),
            intuition=(
                "Practice on your own data, but don't wander too far from the "
                "shared starting point."
            ),
            formal_idea=(
                "BuildML adjusts each supported local coefficient after a local epoch, using the coefficient's distance from the round reference."
            ),
            why_it_matters=(
                "Changes how far eligible local coefficients move from the shared state. Compare the actual holdout scores and client outcomes.",
            ),
            how_buildml_uses=("session.federated.fit(method='fedprox', mu=0.1, ...).",),
            interpretation_rules=(
                "Compare fedprox vs fedavg holdout metrics; read mu in disclosures.",
            ),
            assumptions=("mu > 0; same linear/SGD coefficient path as FedAvg.",),
            failure_modes=(
                "A pull of one replaces the adjusted coefficient with the round reference. A larger pull can overshoot.",
            ),
            anti_patterns=("Claiming full FedProx paper suite beyond proximal pull.",),
            worked_example_pattern=(
                "At the end of a local epoch, one coefficient is 3 and the corresponding global "
                "coefficient is 1. Use a proximal strength of 0.1.",
                "The initial difference is 2. The pull subtracts one tenth of that difference from the local coefficient, giving 2.8 before aggregation. "
                "The pull limits which local shifts reach the server.",
                "Compare this setting with FedAvg under the same client mix and budget. Check "
                "whether smaller clients improve without losing overall performance.",
            ),
            related_concepts=("federated-simulation", "federated-fedavg"),
        ),
        _note(
            key="federated-bundle-boundary",
            title="Federated bundle boundary",
            summary="buildml.federated_bundle.v1 stores FederatedPlan; Session checkpoints do not embed it.",
            definition=(
                "A federated bundle persists the global estimator, client column "
                "contract, round history, and class vocabulary. Session checkpoints "
                "persist data/roles/splits/history: not FederatedPlan."
            ),
            intuition=(
                "Saving the lab notebook is not the same as saving the averaged "
                "global model from the federation rounds."
            ),
            formal_idea=(
                "Artifacts are complementary: checkpoint_load ↛ federated model; "
                "session.federated.load_bundle ↛ dataset rows."
            ),
            why_it_matters=(
                "The fitted global model is needed to reproduce predictions from the federation rounds.",
            ),
            how_buildml_uses=("session.federated.save_bundle / session.federated.load_bundle.",),
            interpretation_rules=("Read meta.json format buildml.federated_bundle.v1.",),
            assumptions=("Feature/client/target columns still match at load time.",),
            failure_modes=("Expecting checkpoint_load to restore FederatedPlan.",),
            anti_patterns=("Treating online or meta-learning bundles as federated plans.",),
            worked_example_pattern=(
                "Save a global classifier after eight simulated rounds, then load it in a Session "
                "with the matching feature roles.",
                "Compare fixed predictions, class order, and round history before and after "
                "reload. The bundle defines the model and which client field the workflow used.",
                "Keep the matching Session data and split when you need to audit or rerun client "
                "updates.",
            ),
            related_concepts=("federated-simulation", "metalearning-bundle-boundary"),
        ),
    )
}
