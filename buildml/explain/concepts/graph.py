# ruff: noqa: E501
"""Graph ML concept notes (node classification + leakage modes)."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

GRAPH_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="graph-data-model",
            title="Session rows are nodes; edges are attached separately",
            summary="Graph ML uses a node feature table plus an edge list keyed by node_id: not a Neo4j product.",
            definition=(
                "Each Session dataset row is a node. session.graph.set_spec attaches an edge "
                "list whose endpoints match a unique node_id column. "
                "Session.split creates node partitions."
            ),
            intuition=(
                "Think of a spreadsheet of people (nodes) and a separate friend "
                "list (edges). You split people into train/val/test, then learn "
                "labels using both their attributes and who they connect to."
            ),
            formal_idea=(
                "G=(V,E) with node features X_v and labels Y_v for a subset of V."
            ),
            why_it_matters=(
                "Without a clear node/edge convention, leakage and id mismatches are silent.",
                "Triple-based KG learning is a separate Session path (buildml.kg), not Neo4j.",
            ),
            how_buildml_uses=(
                "session.graph.set_spec → session.graph.fit / session.graph.predict / session.graph.evaluate.",
            ),
            interpretation_rules=(
                "Read n_edges and disclosures after session.graph.set_spec.",
                "node_id must be unique and match edge endpoints.",
            ),
            assumptions=("Caller supplies a coherent edge list for the node table.",),
            failure_modes=("Orphan edges; duplicate node ids; missing node_id column.",),
            anti_patterns=(
                "Treating this as a knowledge-graph database or session.kg.fit triples path.",
                "Using row index as edge endpoints without a stable id column.",
            ),
            worked_example_pattern=(
                "Create one row per device, then attach edges between device IDs that actually "
                "exist. Split the node rows for node classification.",
                "The rows define node features and labels. The edge list defines relationships, "
                "so duplicate IDs or an unresolved endpoint make the mapping ambiguous.",
                "Check unique IDs, edge endpoints, and the intended prediction unit before "
                "fitting.",
            ),
            related_concepts=(
                "graph-inductive-transductive",
                "graph-classical-features",
                "graph-gcn",
                "graph-pyg",
                "graph-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="graph-inductive-transductive",
            title="Inductive vs transductive graph splits",
            summary="Default inductive fits on the train-induced subgraph; transductive uses full topology with train-label-only supervision.",
            definition=(
                "Inductive: message-passing / NetworkX metrics for fit use only "
                "edges with both endpoints in train. Scoring may use train↔holdout "
                "edges; holdout↔holdout edges are dropped. Transductive: full "
                "graph topology participates; labels still train-only."
            ),
            intuition=(
                "Inductive asks: can we generalize to new nodes without seeing "
                "their mutual edges at train time? Transductive is the classic "
                "semi-supervised GNN setting on one fixed graph."
            ),
            formal_idea=(
                "Inductive: A_fit = A[train,train]. Transductive: A_full with "
                "loss on train mask only."
            ),
            why_it_matters=(
                "Using test edges during train message passing is a common silent leak.",
            ),
            how_buildml_uses=(
                "session.graph.fit(mode='inductive'|'transductive') records disclosures.",
            ),
            interpretation_rules=(
                "Read mode and disclosures before comparing numbers across papers.",
            ),
            assumptions=("Node split is created before session.graph.fit.",),
            failure_modes=("Inductive with no train–train edges.",),
            anti_patterns=(
                "Calling a full-graph train 'inductive'.",
                "Using holdout labels in the loss.",
            ),
            worked_example_pattern=(
                "Predict labels for new stores linked to existing stores. There are "
                "train-to-train, train-to-holdout, and holdout-to-holdout edges.",
                "Inductive fitting uses the train subgraph. At scoring, inspect which edges into "
                "new stores the model can use. Transductive fitting also has access to held-out "
                "topology.",
                "Choose the mode based on which edges are available when labels are inferred. "
                "Report that availability with the score.",
            ),
            related_concepts=(
                "graph-data-model",
                "graph-gcn",
                "leakage-boundary",
            ),
        ),
        _note(
            key="graph-classical-features",
            title="Classical graph metrics + sklearn on nodes",
            summary="NetworkX degree/clustering/PageRank/etc. concatenated with tabular node features, then a sklearn classifier.",
            definition=(
                "Classical path requires buildml[graph] (NetworkX). Metrics are "
                "computed on the mode-filtered edge set and concatenated with "
                "numeric node features for logistic regression or random forest."
            ),
            intuition=(
                "Hand-engineered topology stats plus node attributes, then a "
                "normal classifier: no neural message passing."
            ),
            formal_idea="x_v = [x_tab_v || φ(G)_v]; predict with sklearn.",
            why_it_matters=(
                "Gives a dependency-light baseline that still respects graph structure.",
            ),
            how_buildml_uses=(
                "session.graph.fit(method='classical', include_graph_metrics=True).",
            ),
            interpretation_rules=(
                "Betweenness is skipped for large graphs (n>200).",
            ),
            assumptions=("NetworkX optional extra installed.",),
            failure_modes=("Missing buildml[graph]; no features and metrics disabled.",),
            anti_patterns=("Computing global centrality on the full graph while claiming inductive.",),
            worked_example_pattern=(
                "For node classification on a store network, fit a logistic model using numeric "
                "store details. Compare it with a model that adds graph degree.",
                "A node's degree depends on which edges the chosen graph mode allows. Using "
                "degrees calculated from a larger graph can change the comparison.",
                "Fit the graph features under the same topology rules as scoring, then check the "
                "added signal on held-out nodes.",
            ),
            related_concepts=(
                "graph-data-model",
                "graph-inductive-transductive",
                "graph-bundle-boundary",
            ),
        ),
        _note(
            key="graph-pyg",
            title="PyTorch Geometric GCN / GraphSAGE / GAT",
            summary=(
                "Industry GNN path via torch_geometric.nn with train-mask "
                "cross-entropy: requires buildml[graph-pyg]."
            ),
            definition=(
                "PyG path requires buildml[graph-pyg] (torch-geometric + torch). "
                "Supports GCNConv, SAGEConv, GATConv via pyg_model= "
                "gcn|graphsage|gat. Same inductive/transductive edge filters "
                "as classical and pure-Torch GCN."
            ),
            intuition=(
                "Use PyG when you want standard conv layers and sparse "
                "edge_index message passing without reimplementing GNN blocks."
            ),
            formal_idea="H' = Conv(H, edge_index); loss on train mask only.",
            why_it_matters=(
                "Bridges Session graph ML to industry PyG stacks while "
                "preserving leakage disclosures.",
            ),
            how_buildml_uses=(
                "session.graph.fit(method='pyg', pyg_model='graphsage', mode='inductive').",
            ),
            interpretation_rules=(
                "Read pyg_model and method=pyg in disclosures; only the listed PyG architectures are supported.",
            ),
            assumptions=("Numeric node features; graph-pyg extra installed.",),
            failure_modes=("Missing graph-pyg; broken torch wheel.",),
            anti_patterns=(
                "Expecting every PyG algorithm (GIN, PNA, etc.) on this surface.",
                "Ignoring inductive vs transductive mode.",
            ),
            worked_example_pattern=(
                "Fit a GraphSAGE model for devices that may appear after training. Record the "
                "edge visibility and compare with a model using node features alone.",
                "The GNN can gain information through neighbors. Coverage can vary when new "
                "devices have few or no visible edges.",
                "Check scores for connected and isolated holdout nodes. Save the tested model "
                "choice and graph mode with the result.",
            ),
            related_concepts=(
                "graph-inductive-transductive",
                "graph-gcn",
                "graph-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="graph-gcn",
            title="Pure-Torch GCN (no PyTorch Geometric)",
            summary="A 1–2 layer GCN with symmetric normalized adjacency implemented in Torch: PyG is optional via method='pyg'.",
            definition=(
                "GCN path requires buildml[torch]. Uses D^{-1/2}(A+I)D^{-1/2} "
                "and train-mask cross-entropy. Dense adjacency is limited to "
                "≤5000 nodes in this Session surface."
            ),
            intuition=(
                "Each layer mixes a node's features with its neighbors, then a "
                "linear map: Kipf & Welling style, small and honest."
            ),
            formal_idea="H' = Â H W with Â = D^{-1/2}(A+I)D^{-1/2}.",
            why_it_matters=(
                "Avoids PyG's heavy CUDA/Torch coupling while still shipping a real GNN path.",
            ),
            how_buildml_uses=("session.graph.fit(method='gcn', epochs=..., hidden_dim=...).",),
            interpretation_rules=(
                "Read train_loss_last and train_accuracy, then evaluate generalization on held-out graph data.",
            ),
            assumptions=("Numeric tabular node features present; torch installed.",),
            failure_modes=("Missing torch; zero feature columns; huge graphs.",),
            anti_patterns=(
                "Calling this the only neural graph path (see graph-pyg for PyG).",
                "Ignoring inductive vs transductive disclosures.",
            ),
            worked_example_pattern=(
                "Take a node linked to two neighbors and add its self-loop before message "
                "passing. With symmetric normalization, the aggregation uses the degrees at both "
                "ends.",
                "Features at each node now combine its own values and weighted neighbor values. A "
                "new edge can change those weights even when node features stay fixed.",
                "Check whether the topology available at scoring matches the chosen graph mode. "
                "Compare with a node-feature baseline before relying on edges.",
            ),
            related_concepts=(
                "graph-inductive-transductive",
                "graph-pyg",
                "graph-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="graph-bundle-boundary",
            title="Graph bundles are not Session checkpoints",
            summary="buildml.graph_bundle.v1 stores GraphPlan separately from Session checkpoints.",
            definition=(
                "session.graph.save_bundle / session.graph.load_bundle persist GraphSpec + fitted "
                "estimator/GCN. Session checkpoints do not embed the graph learner."
            ),
            intuition=(
                "Reload your table workflow from a checkpoint; reload the graph "
                "model from its own bundle."
            ),
            formal_idea="Distinct artifact formats; complementary, not interchangeable.",
            why_it_matters=("Prevents silent format confusion across domains.",),
            how_buildml_uses=(
                "session.graph.save_bundle / session.graph.load_bundle.",
            ),
            interpretation_rules=("Confirm meta.json format buildml.graph_bundle.v1.",),
            assumptions=("Bundle directory writable/readable.",),
            failure_modes=("Missing meta.json or graph_plan.joblib.",),
            anti_patterns=("Expecting checkpoint_load to restore GraphPlan.",),
            worked_example_pattern=(
                "Save a fitted graph classifier and score a fixed node set before and after "
                "loading. Supply the same node IDs and topology in both runs.",
                "Match the graph mode, predictions, and class labels. A changed edge list can "
                "produce different scores even with the same weights.",
                "Save the graph input contract and the dataset snapshot needed to reproduce the "
                "original result.",
            ),
            related_concepts=("graph-data-model", "leakage-boundary"),
        ),
    )
}
