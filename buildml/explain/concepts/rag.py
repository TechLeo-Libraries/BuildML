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
                "For each test question, record which documents in the corpus count as a hit. "
                "Keep the questions and those judgments outside the index. Tune things like "
                "chunk size on a separate set of questions before scoring the final set."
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
                "Check that the retrieved passages came from the same sources users will search.",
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
                "Evaluate retrieval against a manual and keep benchmark questions and relevance "
                "labels outside the search corpus. Compare with a corpus accidentally containing "
                "the answer key.",
                "Retrieval can score highly by returning the answer key itself. The clean "
                "evaluation measures whether the retriever can find the source material users "
                "have.",
                "Inspect the top results for a fixed set of held-out questions and check their "
                "document roles before reporting a gain.",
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
                "Reloading the same chunks and embeddings makes it possible to reproduce the documents retrieved for a query.",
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
                "Split a troubleshooting manual into chunks, build an index, and run a fixed "
                "question before and after reloading it.",
                "A useful retrieval needs the right text, document IDs, chunk offsets, and "
                "compatible embeddings. Changing chunk size changes what the retriever can "
                "return.",
                "Rebuild and version the index when you change the chunking or embedding model. "
                "Check the returned passages on the same questions.",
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
                "When you search a manual, check how early the first useful passage appears and "
                "how many of the relevant passages you retrieved."
            ),
            formal_idea=(
                "Recall@k is the fraction of a query's relevant IDs found among the first k "
                "results. Reciprocal rank is one divided by the rank of the first hit, or zero "
                "for a miss. Binary nDCG gives more credit to hits near the top and divides "
                "the score by what a perfect ranking would get. Hit rate is the share of "
                "queries with at least one hit."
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
                "If the top three results contain one of two relevant IDs, recall@3 is 0.5. "
                "If that hit is the second result, reciprocal rank is also 0.5.",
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
                "Two documents are relevant to a question. The top three include just one "
                "relevant document at rank 2.",
                "Recall@3 is 1/2 and reciprocal rank is 1/2. For other questions, those metrics "
                "can diverge because recall counts all hits and reciprocal rank uses the first.",
                "Choose document or chunk relevance to match the task and report the cutoff. "
                "Inspect missed evidence as well as the average scores.",
            ),
            related_concepts=("rag-eval-contamination", "rag-chunk-index-boundary", "evaluation-partitions"),
        ),
    )
}

