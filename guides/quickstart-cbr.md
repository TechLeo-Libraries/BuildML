# Case-based reasoning quickstart

```bash
pip install buildml
```

Use `session.cbr` when a new case can be answered from similar cases in
your training table. Use `retrieve()` to inspect the neighbors and
`reuse()` to make a prediction from their outcomes. The default looks
for five neighbors using Euclidean distance.

The core install uses exact scikit-learn search. With `backend=None`,
BuildML can use approximate search when `hnswlib` or FAISS is installed
through `buildml[cbr-industry]` or `buildml[cbr-faiss]`. Windows uses the
scikit-learn default for compatibility. See the detailed guide for
optional backend setup. To search passages from documents, use `session.rag`.

[CBR deep](cbr-deep.md) ·
Runnable example: [`examples/cbr_knn_loop.py`](../examples/cbr_knn_loop.py) ·
Evidence: [case-memory-claims](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/case-memory-claims)

```python
import numpy as np
import pandas as pd
from buildml import Session

rng = np.random.default_rng(0)
x = rng.normal(size=(220, 2))
y = (x[:, 0] + 0.3 * x[:, 1] > 0).astype(int)
frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "y": y})

session = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, random_state=0, stratify=True)
    .scale(method="standard")
)

# backend=None → industry ANN when hnswlib or faiss imports, else sklearn
# Windows inference stays sklearn; explicitly request industry for isolated ANN.
print(session.cbr.capability_matrix()["default_backend_when_installed"])

fit = session.cbr.fit(
    task="classification",
    metric="euclidean",
    reuse="distance_weighted",
    k=5,
)
print(fit.backend, fit.n_cases, fit.metric, fit.reuse)

neighbors = session.cbr.retrieve(partition="test", k=3)
print(neighbors.traces[0].neighbor_case_ids, neighbors.traces[0].distances)

pred = session.cbr.predict(partition="test", return_traces=True)
print(pred.traces[0].neighbor_solutions, pred.traces[0].prediction)

ev = session.cbr.evaluate(partition="validation")
print(ev.metrics, ev.mean_neighbor_distance)

session.cbr.save_bundle("artifacts/cbr_bundle")
```

| In scope | Out of scope |
| --- | --- |
| Train-only case memory | Building memory from Session test |
| sklearn exact kNN + industry ANN | Vector DB / Pinecone products |
| Text embedding cases (`backend='embedding'`) | RAG `session.rag.generate` / citations |
| Majority / distance-weighted / local Ridge | Automatic case revision |
| CaseTrace explanations (all backends) | Session checkpoint embedding the plan |
| `buildml.cbr_bundle.v1` | Text generation from retrieved documents |

Optional extras: `buildml[cbr-industry]` (hnswlib ANN),
`buildml[cbr-faiss]` (faiss-cpu peer), `buildml[rag]` or `buildml[ssl]`
(text embeddings), `buildml[torch]` (learned metric encoder). On
Windows, `backend="torch"` also raises unless
`BUILDML_ALLOW_CBR_TORCH_WINDOWS=1`. Included in
`buildml[production]`.
