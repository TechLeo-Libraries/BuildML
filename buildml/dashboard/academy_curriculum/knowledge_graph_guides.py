"""Worked Academy cases for assertions, link rankings and graph queries."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

KNOWLEDGE_GRAPH_LESSONS = {
    "kg-triples": reviewed_lesson(
        question="What exactly does a typed relationship record?",
        meaning=(
            "A knowledge graph represents facts as triples. The head and tail identify entities. The relation describes the direction and meaning of their connection.",
            "A triple's absence can mean the fact was not recorded. It does not establish the opposite fact, and reversing an edge can change its meaning completely.",
        ),
        case=WorkedCase(
            "Two edges describe an author and a location without making them interchangeable",
            "A book catalogue contains a book, an author and a city. It records authorship and a location for the author.",
            ("Head", "Relation", "Tail"),
            (("Book A", "written by", "Author X"), ("Author X", "based in", "City Y")),
            "The first record identifies a writer and the second locates that writer. There is no stored Book A to City Y triple unless a separate relationship is explicitly asserted.",
        ),
        walkthrough=(
            (
                "Name the relationship and its roles",
                "The book is the subject of written by, and the author is its object.",
            ),
            (
                "Read directions as recorded",
                "A reverse edge needs a defined inverse if you wish to store or query it. It does not become the original assertion automatically.",
            ),
            (
                "Check the evidence scope",
                "Record source and validity where data can change. Use the graph's observed facts and disclose what is missing.",
            ),
        ),
        why=(
            "Typed triples keep meanings distinct even when the same pair of entities has several relationships.",
            "An incomplete graph can create apparently negative examples that are merely unknown. Know which assertions have been verified.",
        ),
        read=(
            (
                "Inspect the head, relation and tail roles",
                "Confirm identifiers, directions and valid entity types for that relationship.",
            ),
            (
                "Check provenance and time",
                "Use versioned claims and requirements for whether a statement was known before the evaluation period.",
            ),
        ),
        technical=(
            "Knowledge graph training uses entity and relation vocabularies. If holdout entities or relation types were absent from train, some ranking methods cannot score them.",
            "Mirrored facts, aliases or duplicates can leak equivalent assertions across partitions even when the exact triple text differs.",
        ),
        adapt=(
            (
                "Define relation conventions",
                "Use stable entity IDs, clear inverse rules and a source for each fact.",
            ),
            (
                "Choose evaluation partitions for the actual task",
                "Avoid splitting duplicate claims or equivalent inverse facts across train and test.",
            ),
        ),
        pitfalls=(
            (
                "Reading a missing triple as proof it is false",
                "Treat it as unknown unless the domain explicitly follows a closed-world rule.",
            ),
            (
                "Conflating an entity name with its stable identifier",
                "Use an ID mapping that separates homonyms and preserves aliases.",
            ),
        ),
        exercise=(
            "Can Author X be written by Book A because the two are connected?",
            "No. The recorded relation runs from the book to the author. To express the inverse, define and use a different directed relation.",
        ),
        python=(
            "Inspect directly recorded entities for one typed relationship.",
            """triples = [("Book A", "written by", "Author X"), ("Author X", "based in", "City Y")]
authors = [tail for head, relation, tail in triples if (head, relation) == ("Book A", "written by")]
print("Authors of Book A:", authors)
print("Direct book-city edge:", any(head == "Book A" and tail == "City Y" for head, _, tail in triples))""",
        ),
    ),
    "kg-transe-distmult": reviewed_lesson(
        question="Can a scoring formula distinguish the directions of a relationship?",
        meaning=(
            "TransE represents a relationship as a vector shift from the head toward the tail. Its score rises as translation residual falls. DistMult combines the head, relation and tail coordinatewise.",
            "A model's formula determines what can be expressed. For the same relation, DistMult's product is unchanged if you swap head and tail. A direction-sensitive problem can need a different model.",
        ),
        case=WorkedCase(
            "Translation separates a true direction and its reverse",
            "Use one-dimensional illustrative embeddings. Head H is one, relation R is two, and tail T is three. Compare the direct and reversed triple under translation and multiplication.",
            ("Triple order", "TransE residual magnitude", "DistMult product"),
            (("H, R, T", "0", "6"), ("T, R, H", "4", "6")),
            "TransE assigns the direct triple the better score in this fixture. DistMult gives equality under the swap. Real trained embeddings depend on the training data and objective.",
        ),
        walkthrough=(
            (
                "Evaluate the translation",
                "Add one and two and compare with three. The direct residual is zero. In reverse, three plus two exceeds one by four.",
            ),
            (
                "Evaluate the coordinate product",
                "The product one times two times three is six in either order.",
            ),
            (
                "Choose evidence that tests direction",
                "Compare both models using a held-out relation pattern where reversing the entities changes the meaning.",
            ),
        ),
        why=(
            "A fitted score can look reasonable for common relation types and fail on relationships that require different algebraic properties.",
            "Inspecting known properties helps choose stronger test cases than only random corruptions.",
        ),
        read=(
            (
                "Read the scoring sign and model configuration",
                "For TransE, a smaller residual gives a higher score. For DistMult, inspect relation-specific directional failures.",
            ),
            (
                "Read the sampled training and test design",
                "Check how negative examples were constructed and whether holdout relations remain in the training vocabulary.",
            ),
        ),
        technical=(
            "TransE scores use negative translation distances. DistMult uses a sum of coordinate products. The optional PyKEEN path provides other models with additional representational choices.",
            "Scoring values are model-dependent and are usually meaningful for ordering candidates. Calibration as a probability requires separate evidence.",
        ),
        adapt=(
            (
                "Choose a model that suits the relation types",
                "Identify symmetric, asymmetric and inverse relationships and inspect results by type.",
            ),
            (
                "Keep comparisons protocol-equivalent",
                "Match embedding budget or compute where useful and report ranking support on the same held-out triples.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting a score as an established fact",
                "Validate suggested links against a trusted source.",
            ),
            (
                "Comparing scores from different models as if units match",
                "Compare measured ranking quality on shared evaluation queries.",
            ),
        ),
        exercise=(
            "If the translation relation vector were zero, could this one-dimensional TransE example distinguish swapped endpoints?",
            "No. The magnitude of the difference would be the same in both directions for a zero translation.",
        ),
        python=(
            "Evaluate the two simple scoring rules in both directions.",
            """for head, relation, tail in [(1, 2, 3), (3, 2, 1)]:
    print(f"{head} -> {tail}: TransE {-abs(head + relation - tail)}, DistMult {head * relation * tail}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Residual for the reversed triple",
                    "The absolute value of three plus two minus one is four.",
                    "|",
                    "3",
                    "+",
                    "2",
                    "−",
                    "1",
                    "|",
                    "=",
                    "4",
                ),
            ),
        ),
    ),
    "kg-link-prediction": reviewed_lesson(
        question="How should a ranking handle another already known correct completion?",
        meaning=(
            "Link prediction ranks candidates that fill a missing head, relation or tail. Filtered evaluation removes other independently known true completions before measuring the rank of the specific held-out answer.",
            "Removing those alternatives is a scoring convention. The model must be fitted without the held-out target. Report when unfamiliar entities or relations cannot be scored.",
        ),
        case=WorkedCase(
            "Filtering a different true completion moves the evaluated answer up one rank",
            "For a particular relation, the model ranks candidates Blue, Green and Red. Red is the target held-out completion. Blue is another known true completion.",
            ("List", "Candidate order", "Rank of Red", "Reciprocal rank"),
            (
                ("Unfiltered", "Blue, Green, Red", "3", "One-third"),
                ("Filtered", "Green, Red", "2", "One-half"),
            ),
            "The filtered true answer is second and counts for Hits at two. The example examines one tail prediction. BuildML reports aggregate results over head, tail and relation fill-ins.",
        ),
        walkthrough=(
            (
                "Choose the evaluated fact and missing part",
                "Keep the target Red in the candidate list and use the score order from the frozen embedding.",
            ),
            (
                "Filter other known true completions",
                "Remove Blue because it is valid for the same query. Green stays in the comparison.",
            ),
            (
                "Compute and report the rank",
                "Red is second under this convention. Record the vocabulary, known true set, cutoff and any skipped facts.",
            ),
        ),
        why=(
            "Penalizing an alternate true completion makes ranking quality depend on which correct fact happened to be designated as the evaluated one.",
            "Filtered results can change with the completeness of known facts. Compare runs using aligned filtering rules and candidate vocabularies.",
        ),
        read=(
            (
                "Read the populations and metric",
                "Identify the missing part, candidate set, skipped out-of-vocabulary cases and filtering scope.",
            ),
            (
                "Inspect candidate order and support",
                "Report whether performance varies across relations that have many possible completions or rarely appear.",
            ),
        ),
        technical=(
            "BuildML removes other true completions from train and the in-vocabulary evaluated holdout. Its aggregate MRR and Hits cover tail, head and relation ranks.",
            "A filtered rank measures ordering for a known truth. It does not establish a link probability or validate any unrecorded prediction.",
        ),
        adapt=(
            (
                "Choose fixtures that exercise alternative truths",
                "Check the filter policy and verify which links belong to the allowed known true set.",
            ),
            (
                "Account for unfamiliar entities",
                "Report scoring coverage and compare a separate approach if discovery outside the training vocabulary matters.",
            ),
        ),
        pitfalls=(
            (
                "Using holdout assertions to update fitted embeddings",
                "Use them only as evaluation truth or for the documented ranking filter.",
            ),
            (
                "Ignoring OOV exclusions when comparing models",
                "Read both the metric and the fraction of eligible facts.",
            ),
        ),
        exercise=(
            "If Green is independently confirmed as another true completion, what does the rank of Red become under the same rule?",
            "First. Both other valid completions are removed for that target-specific comparison.",
        ),
        python=(
            "Compute the raw and filtered reciprocal ranks for Red.",
            """ordered = ["Blue", "Green", "Red"]
target = "Red"
alternative_truths = {"Blue"}
filtered = [name for name in ordered if name == target or name not in alternative_truths]
for name, candidates in [("Raw", ordered), ("Filtered", filtered)]:
    rank = candidates.index(target) + 1
    print(f"{name}: rank {rank}, reciprocal {1 / rank:.3f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Reciprocal rank after filtering",
                    "One divided by the filtered rank two equals one half.",
                    fraction("1", "2"),
                    "=",
                    "0.50",
                ),
            ),
        ),
    ),
    "kg-symbolic-query": reviewed_lesson(
        question="What does a path in the stored graph establish?",
        meaning=(
            "A symbolic graph query traverses recorded relationships. A typed query selects a given relation. A path query can find a chain from one entity to another under a hop and direction rule.",
            "A two-edge path supports the statement that those recorded links connect two entities. It does not automatically establish a new direct relationship.",
        ),
        case=WorkedCase(
            "A book reaches a city in two directed steps",
            "The training graph records Book A written by Author X, and Author X based in City Y. Test a path starting at Book A.",
            ("Request", "Maximum hops", "Result"),
            (
                ("Book A to City Y", "One", "No path within the limit"),
                ("Book A to City Y", "Two", "Book A, Author X, City Y"),
                ("City Y to Book A using outgoing edges", "Two", "No directed path"),
            ),
            "A shortest valid path needs two outgoing edges. A failed one-hop query does not mean the city is unrelated or absent.",
        ),
        walkthrough=(
            (
                "Check the direction and starting point",
                "Begin at Book A and follow its outgoing written-by edge.",
            ),
            ("Expand one next step", "Author X has an outgoing based-in edge to City Y."),
            (
                "Read the result with its constraints",
                "Record the path and hop limit. Do not turn the chain into a direct claim that the book is based in City Y.",
            ),
        ),
        why=(
            "Stored graph traversal can give transparent evidence for an answer about existing relationships.",
            "A failed query can reflect the direction, limited hops or incomplete graph. Reviewing these distinctions prevents overclaiming absence.",
        ),
        read=(
            (
                "Read query type, direction and filters",
                "Confirm whether you asked for typed neighbours or a path and what limits applied.",
            ),
            (
                "Check the actual returned edges",
                "Read their relation labels and provenance before drawing meaning from a chain.",
            ),
        ),
        technical=(
            "BuildML's symbolic queries use materialized training adjacency. Paths follow directed outgoing edges and a bounded breadth-first search.",
            "Link prediction is a different operation that scores possible completions. A score is not a recorded edge for symbolic traversal.",
        ),
        adapt=(
            (
                "Set a query scope consistent with the task",
                "Use appropriate relations and hop limits, and inspect repeated or cycle-heavy results.",
            ),
            (
                "Use known graph versions",
                "Check whether evidence was available in the graph at the time of the question.",
            ),
        ),
        pitfalls=(
            (
                "Treating an empty result as proof the fact is false",
                "Check direction, scope and completeness.",
            ),
            (
                "Treating a path as a new asserted relation",
                "Use a domain rule and supporting evidence if inferring a new fact.",
            ),
        ),
        exercise=(
            "Would adding an unrelated outgoing edge from Author X invalidate the shown two-hop path?",
            "No. It adds a candidate branch. The stated path remains as long as its two stored edges are present.",
        ),
        python=(
            "Trace the two stated outgoing edges and read the number of hops.",
            """outgoing = {"Book A": "Author X", "Author X": "City Y"}
path = ["Book A"]
while path[-1] in outgoing and len(path) <= 2:
    path.append(outgoing[path[-1]])
print("Path:", " -> ".join(path))
print("Hop count:", len(path) - 1)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Number of edges in the returned path",
                    "Three nodes in the path give two connecting edges.",
                    "3",
                    "−",
                    "1",
                    "=",
                    "2",
                ),
            ),
        ),
    ),
    "kg-bundle-boundary": reviewed_lesson(
        question="What should you check after restoring a knowledge graph bundle?",
        meaning=(
            "A KG bundle preserves fitted embeddings, vocabularies and the stored training adjacency used for symbolic queries. A Session data checkpoint preserves a separate tabular workflow.",
            "Restore the intended artifact and check both retrieval modes that the user depends on. Similar embedding scores alone do not verify that stored paths still exist.",
        ),
        case=WorkedCase(
            "A graph handoff needs to reproduce the observed path and preserve entity identities",
            "A book-to-author-to-city path is stored alongside learned embeddings. The receiver needs to repeat a symbolic query and later use the same vocabulary for link scoring.",
            ("Check", "Reference evidence"),
            (
                ("Known entity and relation IDs", "Book A, Author X, City Y and their typed links"),
                ("Path query", "A two-hop route under the same graph scope"),
                ("Link score replay", "Same candidate vocabulary and compatible model settings"),
            ),
            "Check stored and learned results separately. The vocabulary and graph version determine which questions the restored workflow can answer.",
        ),
        walkthrough=(
            (
                "Record the fitted bundle and graph version",
                "Capture relation IDs, fit scope, method and the dependency versions.",
            ),
            (
                "Repeat a symbolic query with the same limits",
                "Use the same endpoints and check the path and relation labels.",
            ),
            (
                "Verify any scoring use",
                "Replay a fixed triple or candidate list. Compare entity identities and ranks or scores appropriate to that workflow.",
            ),
        ),
        why=(
            "A bundle can load without confirming that the recipient has the intended graph vocabulary or query scope.",
            "Testing a stored path and a numerical output gives independent evidence about both parts of the workflow.",
        ),
        read=(
            (
                "Inspect artifact metadata and graph scope",
                "Verify the format, train vocabulary, backend, scoring method and graph version.",
            ),
            (
                "Read identity-aware replay results",
                "Compare named entities, relation semantics and path edges rather than just route length.",
            ),
        ),
        technical=(
            "The KG artifact holds model state and training structure. The EDA, node classifier and text index paths use different artifacts and tasks.",
            "A stored graph can contain sensitive relationships. Apply data access rules and deserialize only from a trusted source.",
        ),
        adapt=(
            (
                "Create a fixed query and triple probe",
                "Select ordinary and rare relationship cases and record expected results for each mode the workflow needs.",
            ),
            (
                "Keep relation schemas versioned",
                "Check changes in aliases, predicate meanings and data licenses before deploying an updated graph.",
            ),
        ),
        pitfalls=(
            (
                "Using a generic checkpoint to restore KG embeddings",
                "Use the bundle appropriate to the knowledge graph.",
            ),
            (
                "Checking only path length after reload",
                "Compare the actual endpoints and relation-labelled path.",
            ),
        ),
        exercise=(
            "If a restored graph previously returns a path but now reports no path, is changing the embedding model the first fix?",
            "Check the stored training edges, graph version, directions and hop limit first. Symbolic traversal does not require embedding scores.",
        ),
        python=(
            "Restore a small training graph and compare its two-hop query.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

facts = [("Book A", "written by", "Author X"), ("Author X", "based in", "City Y"),
         ("Book B", "written by", "Author Z"), ("Author Z", "based in", "City W"),
         ("Book A", "shelf", "D"), ("Book B", "shelf", "D")]
frame = pd.DataFrame(facts, columns=["head", "relation", "tail"])
def prepared():
    s = Session.ingest(frame).set_roles({name: "id" for name in frame.columns})
    return s.inject_split(train_indices=list(range(5)), test_indices=[5])

s = prepared()
s.kg.fit(method="transe", head_column="head", relation_column="relation",
         tail_column="tail", embedding_dim=4, epochs=3)
request = {"mode": "path", "source": "Book A", "target": "City Y", "max_hops": 2}
before = s.kg.query(**request).results
with TemporaryDirectory() as directory:
    path = s.kg.save_bundle(Path(directory) / "kg")
    restored = prepared().kg.load_bundle(path, trusted=True)
    print("Path restored:", bool(before) and restored.kg.query(**request).results == before)""",
        ),
    ),
}
