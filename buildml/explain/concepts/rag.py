# ruff: noqa: E501
"""Rag concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

RAG_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="rag-eval-contamination",
            title="Contamination in retrieval evaluation",
            summary="Keep benchmark questions, answer keys, and relevance judgments separate from the indexed corpus.",
            definition=(
                "A retrieval test uses a fixed search corpus and a separate set of questions and "
                "relevance judgments. The corpus should contain the source passages a real user "
                "would need. Adding a benchmark answer key can turn the test into a lookup "
                "for material available only during evaluation."
            ),
            intuition=(
                "If the answer sheet is in the library, finding it is not evidence that search works on "
                "new questions. Mark eval-only documents and keep them out of the index build."
            ),
            formal_idea=(
                "Let C be the fixed corpus and R(q) the relevant source IDs for evaluation "
                "query q. To test ranking over C, label relevant sources in C and keep q and "
                "the judgments outside the index. Use a separate tuning set before scoring "
                "the final questions."
            ),
            why_it_matters=(
                "Contaminated indexes inflate recall@k and MRR without improving real retrieval.",
                "Teaching and model cards need an explicit corpus vs eval-query disclosure.",
            ),
            how_buildml_uses=(
                "Documents may carry role=index or role=eval_only.",
                "session.rag.embed_and_index raises LeakageError when any eval_only document is present.",
                "session.rag.evaluate accepts relevance judgments separately from the index.",
            ),
            interpretation_rules=(
                "Read which corpus was indexed beside every recall@k / MRR number.",
                "Check whether the retrieved passages were legitimate sources or eval-only material.",
                "Report questions with no answerable source separately when judging ranking quality.",
            ),
            assumptions=(
                "Callers label eval-only material before indexing.",
                "Qrels refer to document ids that exist in the index corpus when measuring hits.",
            ),
            failure_modes=(
                "Silently concatenating a FAQ answer key into the index folder.",
                "Reusing final evaluation questions to choose chunk size, embedder, or reranker.",
            ),
            anti_patterns=(
                "Indexing eval_only documents to 'make the demo look good'.",
            ),
            worked_example_pattern=(
                "session.rag.ingest_corpus(index docs) → session.rag.embed_and_index → session.rag.evaluate(qrels on held-out queries).",
            ),
            related_concepts=("leakage-boundary", "rag-chunk-index-boundary", "evaluation-partitions"),
        ),
        _note(
            key="rag-chunk-index-boundary",
            title="RAG chunk and index boundary",
            summary="Chunking and indexing are retrieval prep steps; they are not classical fit and not a Session checkpoint.",
            definition=(
                "The chunk/index boundary is the contract that documents are split into chunks, embedded, "
                "and stored in a vector index artifact separate from Session workflow checkpoints and "
                "Torch trainer bundles."
            ),
            intuition=(
                "Think of the index as a searchable card catalog built from the books you chose to shelve. "
                "Saving your lab notebook (Session checkpoint) does not shelve the books for you."
            ),
            formal_idea=(
                "A RAG bundle records chunk config, embedder id/dim, chunk metadata, and embeddings under "
                "schema buildml.rag_bundle.v1. Session checkpoints omit that payload; Torch bundles are "
                "orthogonal supervised-training artifacts."
            ),
            why_it_matters=(
                "Mixing artifact kinds causes failed loads and false resume expectations.",
                "Chunk size/overlap change the retrieval unit; ids must stay deterministic for audits.",
            ),
            how_buildml_uses=(
                "session.rag.chunk / session.rag.embed_and_index build an in-memory RagIndex.",
                "session.rag.save_bundle / session.rag.load_bundle round-trip buildml.rag_bundle.v1.",
                "Wrong schema ids raise ValidationError with an explicit expected format.",
            ),
            interpretation_rules=(
                "Never imply checkpoint_load restored a vector index.",
                "State embedder id and dimension beside retrieve/eval results.",
            ),
            assumptions=(
                "Index corpus membership is fixed for a given bundle.",
                "Query embedding uses a compatible embedder after load.",
            ),
            failure_modes=(
                "Passing a Session checkpoint path to session.rag.load_bundle.",
                "Changing chunk config between index build and eval without rebuilding.",
            ),
            anti_patterns=(
                "Embedding the vector index inside a Session checkpoint.",
            ),
            worked_example_pattern=(
                "session.rag.ingest_corpus → session.rag.chunk → session.rag.embed_and_index → session.rag.save_bundle.",
            ),
            related_concepts=("rag-eval-contamination", "reproducibility", "leakage-boundary"),
        ),
        _note(
            key="rag-retrieval-metrics",
            title="RAG retrieval metrics",
            summary=(
                "recall@k, MRR, nDCG@k, and hit-rate@k measure ranking quality against gold labels; "
                "they are not classification accuracy."
            ),
            definition=(
                "Retrieval metrics score whether relevant documents or chunks appear in the top-k ranked "
                "hits for each evaluation query, using gold relevance labels (qrels)."
            ),
            intuition=(
                "Ask whether the right book showed up near the top of the search results:not whether a "
                "classifier predicted a class label."
            ),
            formal_idea=(
                "For each query, recall@k divides distinct relevant IDs found by the "
                "number of labeled relevant IDs. Reciprocal rank is 1/rank for the first "
                "hit and zero for a miss. Binary nDCG divides discounted hit gains by the "
                "gain of an ideal ranking. Hit rate is the share of queries with any hit."
            ),
            why_it_matters=(
                "A single unlabeled 'accuracy' hides k, relevance mode, and corpus identity.",
                "Document-level vs chunk-level relevance change what a hit means.",
            ),
            how_buildml_uses=(
                "session.rag.evaluate supports relevance_mode=document (default) or chunk, plus retrieve mode overrides.",
                "evaluate_generation scores faithfulness + answer relevance with EchoGroundedProvider for CI.",
                "RagEvalResult exposes recall_at_k, mrr, ndcg_at_k, hit_rate_at_k, and disclosures.",
                "compare_retrieval_configs rebuilds indexes per config row for side-by-side metrics.",
            ),
            interpretation_rules=(
                "Always read metrics with k, relevance_mode, and retrieve_mode.",
                "If k=3 finds one of two relevant IDs at rank two, recall is 0.5 and "
                "reciprocal rank is 0.5 for that query.",
                "Document mode counts a parent document once among the retrieved chunks. "
                "Use chunk mode when the precise passage matters.",
            ),
            assumptions=(
                "Qrels ids match the claimed relevance_mode (doc_id or chunk_id).",
                "The same embedder/index pair is used for every eval query in the run.",
            ),
            failure_modes=(
                "Comparing recall@5 from one embedder to recall@20 from another without disclosure.",
                "Treating hashing-embedder demos as semantic retrieval quality claims.",
            ),
            anti_patterns=(
                "Reporting only top-1 hit rate as proof the RAG system is production-ready.",
            ),
            worked_example_pattern=(
                "session.rag.embed_and_index → session.rag.evaluate(qrels, k=5) → read recall_at_k, mrr, and ndcg_at_k.",
            ),
            related_concepts=("rag-eval-contamination", "rag-chunk-index-boundary", "evaluation-partitions"),
        ),
    )
}

