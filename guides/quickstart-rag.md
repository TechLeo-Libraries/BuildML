# RAG quickstart

Use `session.rag` to find passages in a collection of documents. The
first example uses hashing for retrieval and an offline example provider
to show a cited answer. It runs with the core installation.

```bash
pip install buildml
```

Install `buildml[rag]` when you want sentence-transformer embeddings and
hybrid search, which combines keyword and embedding matches. The optional
LangChain adapter uses `buildml[rag-advanced]`. Keep evaluation-only answers
in a separate collection. BuildML rejects documents marked `eval_only`
when it builds the index.

**Go deeper:** [RAG deep](rag-deep.md) ·
Runnable example: [`examples/rag_hashing_loop.py`](../examples/rag_hashing_loop.py) ·
Evidence: [support-kb-rag](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/support-kb-rag).
[Artifacts](artifacts-checkpoints-bundles.md) ·
[AI tools](ai-tools-operator-patterns.md) (RAG on the allowlist).

Classical methods use `session.fit` and Torch methods use `session.dl`.
RAG methods use `session.rag` and store results in `session.rag.index_result` /
`session.rag.retrieve_result` / `session.rag.generate_result` /
`session.rag.eval_result`.

Distinct from tabular LTR (`session.ranking.fit` on labeled query–item feature rows) and
from recommenders (`session.recommender.fit` user–item CF): see
[LTR quickstart](quickstart-ranking.md).

The path is **ingest → chunk → embed/index → retrieve → generate → evaluate →
bundle**. Grounded generate needs a chat provider (`session.ai.configure`, or pass
`provider=` such as `EchoGroundedProvider` for offline demos). The AI operator
(`buildml.ai`) can also call `session.rag.retrieve` / `session.rag.generate` as allowlisted tools.

```python
from buildml import Session

docs = [
    {
        "doc_id": "ml",
        "text": (
            "Supervised learning fits a model on labeled examples. "
            "Hold out a test partition for final estimates."
        ),
    },
    {
        "doc_id": "rag",
        "text": (
            "Retrieval indexes a corpus, retrieves relevant chunks, "
            "and optionally generates grounded answers later."
        ),
    },
    {
        "doc_id": "leak",
        "text": (
            "Evaluation contamination happens when labeled answers are "
            "indexed into the retrieval corpus."
        ),
        "metadata": {"topic": "hygiene"},
    },
]

session = Session()
session.rag.ingest_corpus(docs)
session.rag.chunk(size=160, overlap=32, strategy="recursive")
session.rag.embed_and_index(embedder="hashing")

matches = session.rag.retrieve("corpus contamination indexed answers", k=3, mode="dense")
print(matches.mode, matches.hits[0].doc_id)

from buildml.rag.generate import EchoGroundedProvider

answer = session.rag.generate(
    "What causes evaluation contamination?",
    provider=EchoGroundedProvider(),
    k=3,
)
print(answer.answer, [c.doc_id for c in answer.citations])

metrics = session.rag.evaluate(
    {
        "corpus contamination indexed answers": ["leak"],
        "supervised learning hold out test": ["ml"],
    },
    k=3,
)
print(metrics.recall_at_k, metrics.mrr, metrics.ndcg_at_k)

session.rag.save_bundle("artifacts/rag_bundle")
```

## Extras

| Extra | Purpose |
| --- | --- |
| `buildml[rag]` | HF sentence-transformers embeddings + cross-encoder rerank (recommended) |
| `buildml[rag-advanced]` | Optional LangChain QA adapter over BuildML retrieval hits |

## Explicit fallbacks

- `embedder="hashing"`: sklearn HashingVectorizer (lexical, deterministic CI)
- `mode="dense"`: cosine-only retrieve (no BM25 fusion)
- `rerank=False`: skip cross-encoder (default)

## Related

- [RAG deep guide](rag-deep.md)
- [Artifacts](artifacts-checkpoints-bundles.md)
- [AI operator safety](ai-operator-safety.md)
