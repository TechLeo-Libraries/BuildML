# ruff: noqa: E501
"""Knowledge-graph concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

KG_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="kg-triples",
            title="Knowledge graphs as (head, relation, tail) triples",
            summary=(
                "session.kg.fit learns from train rows of (head, relation, tail); "
                "vocabularies and adjacency are train-only."
            ),
            definition=(
                "A knowledge graph here is a set of typed edges stored as "
                "triples (h, r, t). Session rows are triples; splits partition "
                "triples. Embeddings and symbolic queries use the train store."
            ),
            intuition=(
                "Alice :works_at→ Acme is one triple. Link prediction asks "
                "which tails complete (Alice, works_at, ?); symbolic query "
                "walks the train edges without an LLM."
            ),
            formal_idea=("KG = {(h, r, t)}; embeddings e_h, e_r, e_t; score s(h,r,t)."),
            why_it_matters=(
                "Train-only vocab prevents holdout entities from shaping embeddings.",
                "Distinct from adjacency+features node classification.",
            ),
            how_buildml_uses=(
                "session.kg.fit(method='transe'|'distmult', "
                "head_column=..., relation_column=..., tail_column=...).",
            ),
            interpretation_rules=(
                "Prefer session.kg.evaluate filtered MRR / Hits@K.",
                "session.kg.query never sees holdout triples.",
            ),
            assumptions=(
                "Explicit head/relation/tail columns; split present; ≥2 entities.",
            ),
            failure_modes=(
                "Fitting on full-frame triples; tiny graphs; OOV-heavy holdout.",
            ),
            anti_patterns=(
                "Calling this Neo4j / a graph-DB product.",
                "Confusing with session.graph.set_spec / session.graph.fit node classification.",
                "Confusing with RAG retrieve/generate.",
            ),
            worked_example_pattern=(
                "Create a knowledge graph with triples such as a library, located_in, and a city. "
                "Hold out some triples for link prediction before fitting.",
                "A training triple establishes a known typed relationship. An entity or relation "
                "absent from the training vocabulary needs separate handling at evaluation.",
                "Check vocabulary coverage of the holdout and decide whether the task is "
                "completion among known entities or prediction for new entities.",
            ),
            related_concepts=(
                "kg-transe-distmult",
                "kg-link-prediction",
                "kg-symbolic-query",
                "kg-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="kg-transe-distmult",
            title="KG embedding backends (native + PyKEEN)",
            summary=(
                "backend='native': numpy TransE/DistMult. backend='pykeen': "
                "RotatE/ComplEx/TransE/DistMult via buildml[kg-industry]. "
                "Both use margin ranking with disclosed negative sampling."
            ),
            definition=(
                "Native TransE scores how closely the translated head matches the tail. DistMult uses a sum of componentwise products. "
                "PyKEEN adds RotatE (complex rotation) and ComplEx "
                "(complex trilinear). Negatives corrupt head/tail on train triples."
            ),
            intuition=(
                "TransE treats a relation as a vector you add to the head to "
                "reach the tail. RotatE rotates head embeddings in complex space. "
                "ComplEx uses complex-valued bilinear products."
            ),
            formal_idea=(
                "min Σ max(0, γ − s(pos) + s(neg)) with disclosed neg_ratio; "
                "PyKEEN uses sLCWA/LCWA on train factory."
            ),
            why_it_matters=(
                "Industry-standard KGE models when PyKEEN installed; "
                "numpy fallback stays core-only.",
                "Negative sampling must be disclosed; holdout never corrupted in.",
            ),
            how_buildml_uses=(
                "session.kg.fit(backend='native'|'pykeen', method='transe'|"
                "'distmult'|'rotate'|'complex', embedding_dim=..., "
                "epochs=..., neg_ratio=...).",
            ),
            interpretation_rules=(
                "Read disclosures for backend, neg_ratio, and scoring formula.",
                "Loss alone is not ranking quality: use session.kg.evaluate.",
            ),
            assumptions=("Dense embeddings fit in memory for the train catalog.",),
            failure_modes=("Too few epochs; collapsed embeddings; tiny entity sets.",),
            anti_patterns=(
                "Requiring Neo4j or PyG for this Session path.",
                "Training negatives from test triples.",
            ),
            worked_example_pattern=(
                "Compare model scores for pairs linked by an asymmetric relation such as "
                "parent_of. In a one-dimensional TransE example, use head 2, relation 3 and "
                "tail 5.",
                "The TransE distance is zero in that direction. DistMult's product is unchanged "
                "when head and tail are swapped for the same relation.",
                "Inspect performance by relation type and compare a model that can express "
                "direction when reversed triples matter.",
            ),
            related_concepts=("kg-triples", "kg-link-prediction"),
        ),
        _note(
            key="kg-link-prediction",
            title="Link prediction (score / predict / evaluate)",
            summary=(
                "session.kg.score_triples scores full triples; session.kg.predict_links fills "
                "tail|head|relation; session.kg.evaluate reports filtered MRR and Hits@K."
            ),
            definition=(
                "Filtered ranking removes other known true triples from the "
                "candidate list before computing the rank of the true fill-in."
            ),
            intuition=(
                "Ask which entities complete a partial fact, then check whether "
                "the true answer ranks near the top among train catalog entities."
            ),
            formal_idea=(
                "For each scorable holdout triple, rank the true head, tail and relation under their respective candidate sets. Aggregate all three sets of filtered ranks."
            ),
            why_it_matters=(
                "Standard KG protocol; comparable across TransE/DistMult.",
                "Relation prediction is available via mode='relation'.",
            ),
            how_buildml_uses=(
                "session.kg.predict_links(mode='tail'|'head'|'relation'); "
                "session.kg.evaluate(partition='test', k=...).",
            ),
            interpretation_rules=(
                "OOV holdout entities/relations are skipped and disclosed.",
                "Do not equate with Graph ML node accuracy or RAG nDCG.",
            ),
            assumptions=("Holdout triples mostly in train vocab (known-entity protocol).",),
            failure_modes=("All-OOV holdout; k larger than catalog.",),
            anti_patterns=("Reporting raw loss as link-prediction quality.",),
            worked_example_pattern=(
                "A tail-ranking query places a known alternative true answer first, an incorrect "
                "candidate second, and the held-out truth third.",
                "Removing the other known true answer moves the truth to rank 2. Its reciprocal "
                "rank is 1/2 and it counts as a hit at 2.",
                "Report the filtering set and metric cutoff. Compare performance on rare "
                "relations and queries with several valid answers.",
            ),
            related_concepts=("kg-triples", "kg-transe-distmult", "leakage-boundary"),
        ),
        _note(
            key="kg-symbolic-query",
            title="Symbolic neighborhood / path / typed query",
            summary=(
                "Find neighbours, select typed relationships or trace bounded outgoing paths through recorded training edges."
            ),
            definition=(
                "Symbolic queries operate on the materialised train triple "
                "store (out/in adjacency). Paths use BFS capped by max_hops."
            ),
            intuition=(
                "Choose a stored relationship to look up known facts, or follow several links when you need a path between two entities."
            ),
            formal_idea=(
                "neighbors(v); typed(v,r); path(s,t) via BFS on directed out-edges."
            ),
            why_it_matters=(
                "Complements embedding link prediction with exact structure queries.",
                "Holdout edges are intentionally invisible.",
            ),
            how_buildml_uses=(
                "session.kg.query(mode='neighbors'|'typed'|'path', entity=..., "
                "relation=..., source=..., target=...).",
            ),
            interpretation_rules=(
                "Empty path means no train path within max_hops: not model failure.",
            ),
            assumptions=("KgPlan with train adjacency from session.kg.fit.",),
            failure_modes=("OOV entities; disconnected train graphs.",),
            anti_patterns=(
                "Treating session.kg.query as Cypher/Neo4j or as RAG retrieve.",
            ),
            worked_example_pattern=(
                "Store triples from a book to an author and from that author to a city. Query for "
                "a path from the book to the city with a two-hop limit.",
                "The path links two stored relationships. A one-hop limit cannot return that "
                "two-edge path.",
                "Check the directions, relation types, and hop limit. Use link prediction "
                "separately when you want to rank missing relationships.",
            ),
            related_concepts=("kg-triples", "kg-link-prediction"),
        ),
        _note(
            key="kg-bundle-boundary",
            title="KG bundle vs Session checkpoint / Graph ML / RAG",
            summary=(
                "session.kg.save_bundle stores KgPlan as buildml.kg_bundle.v1; "
                "checkpoints, Graph ML bundles, and RAG bundles are separate."
            ),
            definition=(
                "A KG bundle persists train vocabularies, embeddings, and "
                "adjacency. It does not embed the dataset or replace a Session "
                "checkpoint, GraphPlan, or RAG index."
            ),
            intuition=(
                "Reload workflow state with checkpoint_load; reload the KG "
                "with session.kg.load_bundle."
            ),
            formal_idea=("buildml.kg_bundle.v1 = meta.json + kg_plan.joblib."),
            why_it_matters=("Use the saved graph for repeated lookups so the same entity IDs refer to the same nodes and relationships.",),
            how_buildml_uses=("session.kg.save_bundle / session.kg.load_bundle.",),
            interpretation_rules=(
                "Bundles are complementary to checkpoints, not interchangeable.",
            ),
            assumptions=("A KgPlan exists.",),
            failure_modes=("Expecting Neo4j dump semantics inside the bundle.",),
            anti_patterns=(
                "Loading a Graph ML or RAG bundle via session.kg.load_bundle.",
            ),
            worked_example_pattern=(
                "Save a trained KG bundle and rerun a fixed link query and a fixed path query "
                "after reloading.",
                "Link ranking checks embeddings and vocabulary order. The path query checks the "
                "saved train adjacency.",
                "Keep the source triples and split with your experiment if you need to retrain or "
                "audit which edges were available.",
            ),
            related_concepts=("kg-triples", "checkpoint-integrity"),
        ),
    )
}
