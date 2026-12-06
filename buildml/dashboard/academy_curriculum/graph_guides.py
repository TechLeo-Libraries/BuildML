"""Worked Academy cases for graph inputs, boundaries and node prediction."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, root, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

GRAPH_LESSONS = {
    "graph-data-model": reviewed_lesson(
        question="Which records become nodes, and what do the edges say about them?",
        meaning=(
            "A node table stores one row per entity with a stable identifier. An edge table describes relationships between pairs of those identifiers.",
            "Node features are measurements available for the modelling task. Edge direction, weight and relationship meaning determine how the graph connects those nodes.",
        ),
        case=WorkedCase(
            "A device with no edges is still a node",
            "A factory describes three devices A, B and C. The directed event table says A sends a component to B. It also contains a record from A to D, where D is absent from the node table.",
            ("Record", "Interpretation", "What to do"),
            (
                ("Node C", "Known device with no listed edges", "Retain it as an isolated node"),
                ("Edge A to B", "A supplies B", "Keep the direction if needed"),
                (
                    "Edge A to D",
                    "Endpoint missing from the node table",
                    "Resolve the identity or exclude with disclosure",
                ),
            ),
            "Build the spec from the explicit node roster and verified edges. Counting only edge endpoints would lose isolated C and could introduce a phantom node.",
        ),
        walkthrough=(
            (
                "Check the node identity map",
                "Use one stable ID per node. Verify uniqueness and whether IDs are strings or numbers.",
            ),
            (
                "Trace each endpoint through the node table",
                "A and B resolve. D does not. Decide how to handle that row before fitting.",
            ),
            (
                "Check the intended graph semantics",
                "A directed supply edge has a source and destination. Inspect isolated nodes, repeated edges and weights according to the task.",
            ),
        ),
        why=(
            "A graph with incorrect identities may run while connecting the wrong entities. Stable IDs keep features, labels and predictions aligned.",
            "Isolated nodes can belong to the deployment population. Losing them changes which cases enter evaluation.",
        ),
        read=(
            (
                "Inspect node and edge counts separately",
                "Check isolated nodes, unknown endpoints and duplicate identities before assigning features.",
            ),
            (
                "Read edge provenance",
                "Confirm direction, time window and whether edges are permitted at the prediction time.",
            ),
        ),
        technical=(
            "Graph operations translate node IDs into row positions. Reordering data is safe only when the identity contract is preserved and the graph representation is rebuilt or checked.",
            "A directed degree or message can differ between incoming and outgoing links. Keep edge conventions consistent across fit and replay.",
        ),
        adapt=(
            (
                "Choose explicit identities and relationship definitions",
                "Separate stable entity IDs from row numbers and decide what event or connection each edge records.",
            ),
            (
                "Check edge data before modelling",
                "Resolve unmatched endpoints and verify whether repeats are multiple events, weights or duplicates.",
            ),
        ),
        pitfalls=(
            (
                "Constructing node IDs from edge membership alone",
                "Use the intended roster to preserve isolated entities.",
            ),
            (
                "Ignoring orientation in a directed relationship",
                "Check which end sends and receives a connection before using graph features.",
            ),
        ),
        exercise=(
            "If we replace C's ID with B by mistake, can both node rows be kept without resolving it?",
            "No. Two rows would have the same identity. Reconcile the roster first so edges and labels have a single meaning.",
        ),
        python=(
            "Detect the unknown endpoint and isolated valid node.",
            """nodes = {"A", "B", "C"}
edges = [("A", "B"), ("A", "D")]
unknown = {node for edge in edges for node in edge} - nodes
valid = [(a, b) for a, b in edges if {a, b} <= nodes]
print("Unknown endpoints:", sorted(unknown))
print("Isolated nodes:", sorted(nodes - {node for edge in valid for node in edge}))""",
        ),
    ),
    "graph-inductive-transductive": reviewed_lesson(
        question="Which edges will exist when you need a prediction for a new node?",
        meaning=(
            "An inductive fit learns from the training graph, then applies the learned rule to new nodes under a specified connection policy. A transductive fit can use the full observed graph topology while restricting labels used in training.",
            "A fixed graph with some unknown labels and a graph that gains new nodes require different tests. Document which topology is visible at fit and scoring time.",
        ),
        case=WorkedCase(
            "Three edges have different eligibility in an inductive fit",
            "A and B are training nodes. C and D are held out. The observed edges are A–B, B–C and C–D.",
            ("Edge", "Endpoints", "Inductive fit", "Inductive scoring policy"),
            (
                ("A–B", "Train and train", "Use", "Use"),
                ("B–C", "Train and holdout", "Exclude", "Can use"),
                ("C–D", "Holdout and holdout", "Exclude", "Exclude"),
            ),
            "Only one edge enters the inductive fit. A defined transductive workflow can use all three edges as part of known topology, with supervision still limited to training labels.",
        ),
        walkthrough=(
            (
                "Declare the timing of graph visibility",
                "Specify where new nodes and connections come from and when they can be used.",
            ),
            (
                "Build the fit adjacency",
                "Use A–B in the inductive training graph. The two edges involving holdout nodes are unavailable for training.",
            ),
            (
                "Recreate the scoring rule",
                "If the method supports connections from new nodes to training nodes, make them available at scoring only. Check the actual topology that the adapter constructs.",
            ),
        ),
        why=(
            "Holdout structure can change aggregated features before training sees any labels. This affects what a generalization score means.",
            "A transductive setup can be appropriate if the full graph really is known when training starts.",
        ),
        read=(
            (
                "Read mode and edge disclosure",
                "Check both supervision masks and the graph used to compute features or messages.",
            ),
            (
                "Read the deployment geometry",
                "Decide whether the task predicts unlabelled nodes in a known graph or generalizes to new nodes whose edges arrive later.",
            ),
        ),
        technical=(
            "BuildML separates fit edge restrictions from a scoring edge policy. Its inductive mode excludes holdout-to-holdout edges under that policy.",
            "Label masking alone cannot reproduce an inductive experiment. Fitted graph statistics or message propagation can still use held-out features or edges.",
        ),
        adapt=(
            (
                "Write a permitted-edge rule",
                "Use event time, source and node eligibility. Keep the topology and features restricted during preprocessing.",
            ),
            (
                "Compare only comparable experiments",
                "Report edge scope and labels for each method when comparing performance.",
            ),
        ),
        pitfalls=(
            (
                "Using the full graph for centrality before an inductive fit",
                "Compute graph-derived features using the allowed fit topology.",
            ),
            (
                "Assuming every edge becomes available at deployment",
                "Check which endpoints and events are known at the time of scoring.",
            ),
        ),
        exercise=(
            "If C and D form a connection only next month, should it affect today's fit?",
            "No. It is outside today's available graph. Evaluate a future topology update separately when the connection is known.",
        ),
        python=(
            "Count the edges allowed in the illustrated inductive fit and scoring policy.",
            """train = {"A", "B"}
edges = [("A", "B"), ("B", "C"), ("C", "D")]
print("Fit edges:", [edge for edge in edges if set(edge) <= train])
print("Scoring edges:", [edge for edge in edges if set(edge) & train])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Proportion of shown edges eligible at fit",
                    "One training edge out of the three illustrated edges.",
                    fraction("1", "3"),
                ),
            ),
        ),
    ),
    "graph-classical-features": reviewed_lesson(
        question="Does adding topology improve the node model under the right graph boundary?",
        meaning=(
            "Classical graph features summarize a node's position, such as its degree or clustering. A standard estimator can use these along with numeric node measurements.",
            "Features depend on which graph was supplied. Calculate each statistic under the intended fit or scoring scope and compare against a feature-only baseline.",
        ),
        case=WorkedCase(
            "The same node has degree one in fit and degree two in the full graph",
            "Nodes A and B are training nodes that share an edge. A has another connection to held-out C in the full graph.",
            ("Graph used", "Neighbours of A", "Degree for A"),
            (("Train-only graph", "B", "1"), ("Full graph", "B, C", "2")),
            "The full degree includes an edge unseen in the inductive training setting. Use degree one for that fit, then follow the stated scoring topology.",
        ),
        walkthrough=(
            (
                "Select the permitted edges",
                "Keep only the training edge when computing degree for the inductive fit.",
            ),
            (
                "Build features for each node",
                "Add the degree column to allowed node data, such as measurements recorded before prediction.",
            ),
            (
                "Check whether graph features help",
                "Compare the tabular-only and topology-augmented models on the same held-out nodes and score protocol.",
            ),
        ),
        why=(
            "Degree and other graph measurements can explain patterns missing from the node table.",
            "A change in connections or graph scope can make a fitted feature distribution shift. Fit a model whose inputs can be reproduced in service.",
        ),
        read=(
            (
                "Read the feature recipe",
                "Check direction, weights, any centrality limits and what graph each statistic used.",
            ),
            (
                "Read held-out evidence",
                "Inspect model improvement, groups of isolated nodes and performance when permitted graph scope is sparse.",
            ),
        ),
        technical=(
            "The classical NetworkX-backed path builds topology summaries and can concatenate them with tabular features. Different metrics have different cost and meaning.",
            "Network centrality depends on connectivity beyond a single node. A new graph or removed edges can alter many feature values, including those of training nodes.",
        ),
        adapt=(
            (
                "Choose summaries that have domain meaning",
                "Decide whether incoming degree, outgoing degree or a weighted count fits the relationship.",
            ),
            (
                "Test an inexpensive feature baseline",
                "Check gains before adding costly features, and compare using the same valid topology and partitions.",
            ),
        ),
        pitfalls=(
            (
                "Computing graph features once on the full graph for every split",
                "Respect the appropriate fit and scoring edge policies for each experiment.",
            ),
            (
                "Assuming no edges means no usable data",
                "Retain valid node attributes and report performance for isolated nodes.",
            ),
        ),
        exercise=(
            "If B and C are the only A neighbours in the full graph, what degree should an inductive fit use when only A and B are train nodes?",
            "One. Keep the A–B connection and omit the A–C edge from fit.",
        ),
        python=(
            "Compare node A's degree under both graph scopes.",
            """from collections import Counter

for name, edges in [("Train", [("A", "B")]), ("Full", [("A", "B"), ("A", "C")])]:
    degree = Counter(node for edge in edges for node in edge)
    print(f"{name}: degree(A) {degree['A']}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Degree change when adding one permitted edge",
                    "One original neighbour plus one additional neighbour gives degree two.",
                    "1",
                    "+",
                    "1",
                    "=",
                    "2",
                ),
            ),
        ),
    ),
    "graph-gcn": reviewed_lesson(
        question="How much of a node's signal comes from its neighbours?",
        meaning=(
            "A graph convolutional layer mixes each node's features with neighbouring features, then applies learned transformations. A common normalization adds self-loops and scales messages using both endpoint degrees.",
            "A node's message weights depend on its permitted graph. Adding a connection can change the result even if the node's own features are unchanged.",
        ),
        case=WorkedCase(
            "The centre of a three-node chain receives two neighbour messages",
            "A–B–C is undirected, with scalar features 1, 0 and 3. Add self-loops. The resulting degrees are two, three and two. Consider one linear aggregation without a learned weight or bias.",
            ("Source into B", "Feature", "Normalized weight", "Contribution"),
            (
                ("A", "1", "1 divided by square root of 6", "About 0.408"),
                ("B", "0", "1 divided by 3", "0"),
                ("C", "3", "1 divided by square root of 6", "About 1.225"),
            ),
            "B's aggregate is about 1.633. It differs from the simple average because neighbour and self weights depend on graph degrees.",
        ),
        walkthrough=(
            (
                "Add a self-loop to each node",
                "The edge nodes have degrees two and the centre degree three, counting self loops.",
            ),
            (
                "Normalize incoming messages to B",
                "The weights for A and C use the square root of two times three. B's self weight uses the square root of three times three.",
            ),
            (
                "Sum the weighted input values",
                "Because B has value zero, the two neighbour contributions determine the result. Real layers then learn feature transforms and nonlinear activations.",
            ),
        ),
        why=(
            "Neighbour signals can help predict a node's outcome when edges connect related entities.",
            "If edges connect unlike nodes or the wrong time periods, smoothing can remove useful distinctions or introduce leakage.",
        ),
        read=(
            (
                "Read the adjacency and normalization rule",
                "Check self-loops, direction and which edges are permitted by the graph mode.",
            ),
            (
                "Read layers and evaluation scope",
                "More layers propagate to more hops. Check retention of local signal and performance for sparse or isolated nodes.",
            ),
        ),
        technical=(
            "BuildML's native GCN variant supports symmetric normalized adjacency. The figure here shows a single aggregation with no learned transform.",
            "Labels used in optimization and features used in message passing have separate boundaries. Verify both to interpret graph performance.",
        ),
        adapt=(
            (
                "Compare against a tabular or graph-feature baseline",
                "Evaluate whether learned mixing improves the intended node task.",
            ),
            (
                "Inspect edge relevance and depth",
                "Use appropriate edges, choose layers on validation and check whether over-smoothing hurts different types of nodes.",
            ),
        ),
        pitfalls=(
            (
                "Dropping self-loops when reproducing the calculation",
                "Use the adjacency convention actually chosen by the backend.",
            ),
            (
                "Assuming normalized degree weights are all equal",
                "Check contributions from neighbours with different graph degrees.",
            ),
        ),
        exercise=(
            "If A and C both had feature zero, what would this linear aggregate be at B?",
            "Zero. There are no nonzero incoming features, and this example has no learned bias.",
        ),
        python=(
            "Compute the illustrated one-step aggregate at the middle node.",
            """from math import sqrt

values, degrees = [1, 0, 3], [2, 3, 2]
middle = sum(value / sqrt(3 * degree) for value, degree in zip(values, degrees))
print(f"Middle aggregate: {middle:.3f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "One-step aggregate at B",
                    "The neighbour values sum to four, scaled by the square root of six.",
                    fraction(row("1", "+", "3"), root("6")),
                    "≈",
                    "1.633",
                ),
            ),
        ),
    ),
    "graph-pyg": reviewed_lesson(
        question="What differs between mean aggregation and learned attention?",
        meaning=(
            "Graph neural layers can combine neighbour information in several ways. A mean aggregator gives equal weight within its selected set. An attention mechanism learns weights based on graph inputs.",
            "PyTorch Geometric provides several graph operators. Compare the fitted configuration, graph mode and supervision. Changing the operator is a change to the model, not the evidence boundary.",
        ),
        case=WorkedCase(
            "A weighted neighbouring average follows one stronger connection",
            "Two neighbours send scalar messages two and eight. Consider an illustrative equal-weight aggregate and an attention-like aggregate with weights 0.75 and 0.25. This comparison omits the node's own feature.",
            ("Aggregation", "Weights on two and eight", "Output"),
            (("Equal mean", "0.50, 0.50", "5.0"), ("Weighted mean", "0.75, 0.25", "3.5")),
            "Greater weight on the value two moves the aggregate from five to 3.5. Learned attention can change which messages influence a node, but it does not establish a causal explanation.",
        ),
        walkthrough=(
            (
                "Fix the incoming neighbour set",
                "Use the same two legitimate edges in both calculations.",
            ),
            (
                "Calculate comparable aggregates",
                "Average the two messages equally, then weight two by 0.75 and eight by 0.25.",
            ),
            (
                "Evaluate a full neural candidate",
                "Use held-out nodes under the same graph scope and check whether a learned weighting scheme improves outcomes or fit cost.",
            ),
        ),
        why=(
            "When neighbours contribute different amounts of relevant signal, the aggregation rule can change what the next layer sees.",
            "Additional complexity can hurt when labels are scarce or edges are unstable. Compare with a simple reference under the same graph evidence.",
        ),
        read=(
            (
                "Read which library and operator actually ran",
                "Check the optional backend, layer choice, configuration and training disclosures.",
            ),
            (
                "Read the graph boundary for the run",
                "Compare node labels and edge scope at fit and scoring before attributing performance to the operator.",
            ),
        ),
        technical=(
            "The displayed averages are an illustration of aggregation. GCN, GraphSAGE and GAT differ in normalization, transforms and use of weights or heads.",
            "Attention values can help inspect model behaviour but depend on features, graph and fit. They do not identify an intervention or stable importance by themselves.",
        ),
        adapt=(
            (
                "Compare operators on the same edge data",
                "Match the node features, partitions, training budget and graph mode.",
            ),
            (
                "Check both accuracy and resource needs",
                "Track memory, neighbour counts and evaluation across node support. Choose a simpler fit if the extra complexity does not help.",
            ),
        ),
        pitfalls=(
            (
                "Comparing operators with different graph splits",
                "Use a common topology policy and independent evaluation.",
            ),
            (
                "Reading attention weights as a causal result",
                "Investigate with an appropriate causal design when the question requires it.",
            ),
        ),
        exercise=(
            "How would the weighted aggregate change if the weights on two and eight were swapped?",
            "It would become 6.5. The second message would then receive three-quarters of the weight.",
        ),
        python=(
            "Compare the two illustrative aggregated messages.",
            """messages = [2, 8]
for name, weights in [("Mean", [.5, .5]), ("Weighted", [.75, .25])]:
    print(f"{name}: {sum(x * w for x, w in zip(messages, weights)):.1f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Weighted neighbour aggregate",
                    "Three quarters times two plus one quarter times eight equals three point five.",
                    "0.75",
                    "×",
                    "2",
                    "+",
                    "0.25",
                    "×",
                    "8",
                    "=",
                    "3.5",
                ),
            ),
        ),
    ),
    "graph-bundle-boundary": reviewed_lesson(
        question="What must a restored graph model know about node order and edges?",
        meaning=(
            "A graph bundle saves fitted graph model state and its associated configuration. The scoring workflow must still align features and node identities with the graph state expected by the method.",
            "Test the restored workflow using a fixed graph or valid graph attachment, and compare per-node outputs by stable identifier.",
        ),
        case=WorkedCase(
            "The labels appear equal after sorting, but attach to different nodes",
            "A fitted workflow predicts normal for node A and inspect for node B. A consumer reorders the node table and attaches predictions by raw row order without checking IDs.",
            ("Node", "Reference label", "Misaligned result"),
            (("A", "normal", "inspect"), ("B", "inspect", "normal")),
            "The two sets of labels look identical if you ignore identity. A verified graph replay checks that each prediction belongs to the intended node.",
        ),
        walkthrough=(
            (
                "Preserve node and edge contracts",
                "Record the node ID column, directedness, edge version and fitted feature order.",
            ),
            (
                "Load the matching fitted state",
                "Use the graph bundle and verify its metadata. Restore compatible data side inputs separately as the path requires.",
            ),
            (
                "Compare scores by stable node ID",
                "Check node order, output label mapping and the topology used for the replay before comparing metrics.",
            ),
        ),
        why=(
            "Raw positional arrays can attach errors to the wrong entity when the nodes are sorted differently.",
            "Graph features and message passing can change when topology changes. A useful replay checks observed edges in addition to the loaded weights.",
        ),
        read=(
            (
                "Read the artifact and adjacency settings",
                "Check format, graph mode, method and edge or node contract.",
            ),
            (
                "Read node-aligned output",
                "Verify each specific node's score and label. Compare graph version and policy if the output changes.",
            ),
        ),
        technical=(
            "The graph artifact saves fitted state separately from a tabular Session checkpoint. Load serialized state only from a trusted source.",
            "Backends need different scoring inputs. Verify that feature and topology metadata are compatible with the plan you are restoring.",
        ),
        adapt=(
            (
                "Create a replay with identities and contrasting predictions",
                "Include nodes with different outputs and enough topology to exercise the intended method.",
            ),
            (
                "Document which graph changes require a new run",
                "Record topology timestamps, node identities and preprocessing versions alongside expected results.",
            ),
        ),
        pitfalls=(
            ("Comparing only counts of predicted labels", "Match the entries by node identifier."),
            (
                "Reusing an adjacency from a different node ordering",
                "Rebuild or validate identity alignment before scoping a scoring run.",
            ),
        ),
        exercise=(
            "If node A's features change while its ID stays the same, is a different outcome necessarily a model degradation?",
            "No. Verify that the input change is expected and replay the same prepared source data before comparing the fitted model.",
        ),
        python=(
            "Detect a mismatch that an aggregate label comparison would miss.",
            """reference = {"A": "normal", "B": "inspect"}
misaligned = {"A": "inspect", "B": "normal"}
print("Same sorted labels:", sorted(reference.values()) == sorted(misaligned.values()))
print("Changed nodes:", [node for node in reference if reference[node] != misaligned[node]])""",
        ),
    ),
}
