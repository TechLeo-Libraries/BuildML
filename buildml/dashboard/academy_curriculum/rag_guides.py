"""Worked Academy cases for evaluating a local retrieval index."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RAG_LESSONS = {
    "rag-eval-contamination": reviewed_lesson(
        question="Is the search system finding the same material users can actually search?",
        meaning=(
            "Retrieval evaluation needs a corpus of source material and a separate set of questions with relevance judgments. A legitimate answer passage can belong in the corpus. An evaluator-only answer key does not belong there.",
            "Keep a separate development question set for index and ranking choices. The final evaluation questions measure the frozen search design.",
        ),
        case=WorkedCase(
            "Indexing a benchmark answer key changes what the evaluation measures",
            "A team measures whether search finds the official instructions for a reset. It prepares an official manual, a generated answer key for the benchmark and a separate relevance table.",
            ("Artifact", "Who uses it", "Include in the search index"),
            (
                ("Official manual", "Search users", "Yes"),
                ("Benchmark answer key", "Evaluation authors", "No"),
                ("Question-to-document judgments", "Evaluation scoring", "No"),
            ),
            "The retriever should find the answer in the manual. A direct lookup in the benchmark answers would be a different task and would offer little evidence about search on future questions.",
        ),
        walkthrough=(
            (
                "Identify the production search corpus",
                "Retain documents and versions that users will be allowed to search.",
            ),
            (
                "Keep evaluation information separate",
                "Store the questions, answer key and document relevance judgments outside the indexed source folders.",
            ),
            (
                "Inspect retrieved evidence",
                "Check which documents actually appear for important held-out questions. A score has little diagnostic value when provenance is unclear.",
            ),
        ),
        why=(
            "A benchmark artifact can reproduce the exact wording of a question and become easy to retrieve.",
            "Preventing overlap also helps you compare chunking choices. An answer key may mask the difficulty of finding the relevant paragraph in a long manual.",
        ),
        read=(
            (
                "Review what was indexed",
                "Check document IDs, versions, permissions and evaluators' source roles.",
            ),
            (
                "Review scoring and tuning boundaries",
                "Record which questions chose the configuration and which were held out for final measurement.",
            ),
        ),
        technical=(
            "BuildML's index builder can reject explicitly marked evaluation-only documents. It cannot infer all provenance mistakes, including a copied benchmark key without a role marker.",
            "Answer coverage and ranking quality are separate. Track questions whose answer is absent from the allowed corpus and define how they enter reporting.",
        ),
        adapt=(
            (
                "Create reproducible corpus and judgment snapshots",
                "Record identifiers and versions. Keep benchmark and index file locations distinct.",
            ),
            (
                "Check near-duplicates and legitimate overlap",
                "Recognize that official source evidence is expected. Investigate duplicate benchmark artifacts or passages introduced solely to answer test items.",
            ),
        ),
        pitfalls=(
            (
                "Tuning the index on the final retrieval judgments",
                "Use separate development judgments and test the frozen configuration.",
            ),
            (
                "Removing the authentic manual because it contains answers",
                "Keep authorized source evidence and remove evaluator-only material.",
            ),
        ),
        exercise=(
            "A test question asks about a real policy printed in the official manual. Should that page be removed?",
            "No. Finding the authoritative page is the task. Keep the test question and evaluation mappings separate.",
        ),
        python=(
            "Build an inclusion list from the three source roles.",
            """files = {"manual": "source", "answer_key": "evaluation", "judgments": "evaluation"}
indexable = [name for name, role in files.items() if role == "source"]
print("Indexed sources:", indexable)""",
        ),
    ),
    "rag-chunk-index-boundary": reviewed_lesson(
        question="What needs to match for a retrieved passage to survive index restoration?",
        meaning=(
            "A retrieval index stores representations of chunks and the information needed to trace them to their sources. Chunk size, overlap and embedding settings define its searchable units.",
            "Restore the fitted index separately from the tabular Session workflow. Compare ranking and source spans using a fixed query before relying on the restored artifact.",
        ),
        case=WorkedCase(
            "Two results name the same document but offer different useful evidence",
            "A maintenance manual contains a short reset warning and an adjacent routine service section. Two indexes retrieve a top result from that same manual.",
            ("Result", "Source document", "Retrieved evidence"),
            (
                ("Index A", "Maintenance manual", "Reset warning and its condition"),
                ("Index B", "Maintenance manual", "Routine service schedule"),
            ),
            "The document-level hit is the same, while only A supplies the passage needed for the question. Chunk provenance and boundaries matter when claims depend on the retrieved text.",
        ),
        walkthrough=(
            (
                "Record the index creation settings",
                "Capture document versions, chunk boundaries and embedder identity and dimension.",
            ),
            (
                "Replay the same question after load",
                "Compare document ID, chunk ID and text span alongside rank or similarity.",
            ),
            (
                "Rebuild deliberately after a source change",
                "Treat changed documents, embeddings or chunk boundaries as a new index version and rerun retrieval evaluation.",
            ),
        ),
        why=(
            "A document match can hide a passage that omits the exception or a needed supporting sentence.",
            "Index metadata can explain a ranking change after a file or embedding upgrade. A byte-level artifact match alone does not confirm useful search behaviour.",
        ),
        read=(
            (
                "Inspect retrieval provenance",
                "Check source title, offsets or section identifiers and the content text used to support the answer.",
            ),
            (
                "Inspect bundle and runtime settings",
                "Confirm compatible embedder and retriever mode before comparing restored results.",
            ),
        ),
        technical=(
            "A BuildML RAG bundle saves the chunk and index data independently of Session checkpoints. Keep query embedding compatible with the indexed vectors.",
            "An index can contain sensitive text or metadata. Apply access controls to the artifact and its restored retrieval environment.",
        ),
        adapt=(
            (
                "Choose chunks that preserve complete evidence",
                "For instructions with conditions, ensure the key exception survives the split and evaluate retrieval of that exact passage.",
            ),
            (
                "Specify how to compare restores",
                "Keep a few stable queries and expected passage identifiers so a later index change is visible.",
            ),
        ),
        pitfalls=(
            (
                "Checking only that the index loads",
                "Replay a representative query and inspect its actual result.",
            ),
            (
                "Comparing chunk labels across newly re-chunked versions without updating judgments",
                "Use source provenance and revise chunk-level relevance labels for the new version.",
            ),
        ),
        exercise=(
            "An index still returns the same source but drops the warning condition. Is it equivalent for answering the question?",
            "No. Retain passage-level evidence in the replay and check that the relevant condition is present.",
        ),
        python=(
            "Build a small local hashing index and inspect the first source.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

from buildml.rag.corpus import load_text_corpus
from buildml.rag.index import build_index
from buildml.rag.retrieve import retrieve

with TemporaryDirectory() as directory:
    root = Path(directory)
    root.joinpath("manual.txt").write_text("pump ventilation reset warning filter", encoding="utf-8")
    root.joinpath("schedule.txt").write_text("calendar rosters staffing appointments", encoding="utf-8")
    corpus = load_text_corpus(root)
    index = build_index(corpus, embedder="hashing", chunk_size=128, chunk_overlap=0)
    result = retrieve(index, "pump reset warning", k=1)
    print("Top source:", result.hits[0].doc_id)""",
        ),
    ),
    "rag-retrieval-metrics": reviewed_lesson(
        question="Did search return all relevant results, and how early did the first one appear?",
        meaning=(
            "Recall at a cutoff counts how many of the known relevant items were retrieved. Reciprocal rank rewards an early first relevant result. Discounted gain also reflects the positions of multiple relevant hits.",
            "Choose the unit first. At document level repeated chunks from one source represent one document hit. At chunk level the judgment identifies particular passages.",
        ),
        case=WorkedCase(
            "Only one relevant document arrives before the third retrieved chunk",
            "Documents B and D are labelled relevant. The three returned chunks belong to A, B and B. For document-level evaluation, collapse repeats while keeping first occurrence order.",
            ("Measure", "Evaluation evidence", "Result"),
            (
                ("Unique ranked documents", "A, B, B", "A, B"),
                ("Recall at three retrieved chunks", "B retrieved from B and D", "0.50"),
                ("Reciprocal rank", "B first appears at document rank two", "0.50"),
            ),
            "One relevant document is found at rank two. Its second chunk brings no additional document recall. It could matter in a separate passage-level measure.",
        ),
        walkthrough=(
            (
                "Use the documented retrieval cutoff",
                "Take the three returned chunks. Group by source document for a document-level judgment.",
            ),
            (
                "Count distinct relevant hits",
                "B is found and D is missing. Divide one hit by two known relevant documents.",
            ),
            (
                "Check the first hit and the whole list",
                "The first relevant source is second, so reciprocal rank is one-half. For many questions, average the per-query reciprocals to report MRR.",
            ),
        ),
        why=(
            "A high first-hit score can coexist with low recall when a user needs more than one relevant source.",
            "Metrics describe ranking against available judgments. Assess answer quality, grounding and permitted sources separately when search feeds a generated response.",
        ),
        read=(
            (
                "Check cutoff, ranking mode and label unit",
                "Compare output from the same k, corpus and relevance judgments. Confirm whether repeated documents were collapsed.",
            ),
            (
                "Inspect low-performing questions",
                "Look at missed sources, incomplete judgments and cases without answerable evidence.",
            ),
        ),
        technical=(
            "Document-level evaluation deduplicates returned document IDs while keeping rank order. It does not refill the chunk budget with additional documents.",
            "For binary relevance, nDCG discounts relevant hits at lower positions and divides by the gain of the ideal ranking. Report judgement coverage around the cutoff when comparing systems.",
        ),
        adapt=(
            (
                "Choose k based on the real consumer",
                "Set a retrieval budget appropriate to the search interface or number of passages a reader can use.",
            ),
            (
                "Write judgments at the right level",
                "Use chunk labels if the exact answer passage matters. Use source labels where document retrieval is the intended task.",
            ),
        ),
        pitfalls=(
            (
                "Counting a repeated document as another relevant source",
                "Deduplicate when the relevance label is a document.",
            ),
            (
                "Calling retrieval recall answer accuracy",
                "Evaluate the answer or decision as its own outcome.",
            ),
        ),
        exercise=(
            "If the first chunk instead came from D, and the next two were B and B, what would the document recall and reciprocal rank be?",
            "Both would be one. Both relevant documents were found and the first retrieved source was relevant.",
        ),
        python=(
            "Deduplicate source results and calculate the two ranking measures.",
            """ranked = list(dict.fromkeys(["A", "B", "B"]))
relevant = {"B", "D"}
first = next((rank for rank, doc in enumerate(ranked, 1) if doc in relevant), None)
print("Unique docs:", ranked)
print(f"Recall: {len(relevant.intersection(ranked)) / len(relevant):.2f}")
print(f"Reciprocal rank: {1 / first if first else 0:.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Recall for two relevant documents",
                    "One relevant source returned out of two relevant sources equals one half.",
                    fraction("1", "2"),
                    "=",
                    "0.50",
                ),
            ),
            (
                equation(
                    "Reciprocal rank for a first hit at rank two",
                    "One divided by the first relevant rank, two, equals one half.",
                    fraction("1", "2"),
                    "=",
                    "0.50",
                ),
            ),
        ),
    ),
}
