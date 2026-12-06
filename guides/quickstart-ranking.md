# Learning-to-rank quickstart

```bash
pip install buildml
# GBDT rankers: pip install "buildml[ranking-industry]"
```

Use `session.ranking` when you have candidate items and relevance labels
for each query. Supply the query and item columns. `relevance_column` defaults
to the Session target. Use `group_split()` on the query so each
query stays in one partition.

The core install fits a scikit-learn Ridge model. When the optional
`buildml[ranking-industry]` backends are available, the default tries
LightGBM LambdaRank, then XGBoost, then CatBoost. With Torch as the only
optional ranking backend, the default uses `listwise_lite`. Use
`session.recommender` to suggest items from user interactions or
`session.rag` to retrieve passages from documents.

[LTR deep](ranking-deep.md) ·
Runnable example: [`examples/ranking_pointwise_loop.py`](../examples/ranking_pointwise_loop.py) ·
Evidence: [search-relevance-ltr](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/search-relevance-ltr)

---

## Fit → rank → evaluate → bundle

```python
import numpy as np
import pandas as pd
from buildml import Session

rng = np.random.default_rng(0)
rows = []
for q in range(40):
    for item in range(8):
        f1 = float(rng.normal(q % 5, 1.0))
        f2 = float(rng.normal(item, 1.0))
        rel = float(max(0, int(3 - abs(f1 - (q % 5)) + (item % 3 == 0))))
        rows.append(
            {
                "query_id": f"q{q}",
                "item_id": f"i{item}",
                "f1": f1,
                "f2": f2,
                "bm25": float(rng.random()),
                "relevance": rel,
            }
        )
frame = pd.DataFrame(rows)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "query_id": "group",
            "item_id": "id",
            "relevance": "target",
            "f1": "feature",
            "f2": "feature",
            "bm25": "feature",
        }
    )
    .group_split(test_size=0.25, validation_size=0.15, random_state=0)
)

# Sklearn fallback (always works):
fit = session.ranking.fit(
    backend="sklearn",
    method="pointwise",
    query_column="query_id",
    item_column="item_id",
    pointwise_estimator="ridge",
)
print(fit.to_dict())

# Or omit backend/method to use industry default when installed:
# fit = session.ranking.fit(query_column="query_id", item_column="item_id")

ranked = session.ranking.rank(partition="test", k=5)
print(ranked.to_dict())

ev = session.ranking.evaluate(partition="test", k=5)
print(ev.metrics)

session.ranking.save_bundle("artifacts/ranker_demo_bundle")
```

---

## Backends

| `backend` | Extra | Methods |
|-----------|-------|---------|
| `sklearn` | core | `pointwise`, `pairwise` |
| `industry` | `ranking-industry` | `lambdarank_lgbm`, `rank_ndcg_xgb`, `yetirank_catboost` |
| `torch` | `torch` | `listwise_lite` |

When extras are installed, `session.ranking.fit()` defaults to the industry backend.
Use `session.ranking.capability_matrix()` to inspect what is available.

Prefer `group_split` with `query_id` as `role='group'` so holdout queries
(and their labels) never appear in train.

---

## Distinct from

| Path | What it ranks |
|------|----------------|
| **LTR (this)** | Labeled query–item feature rows |
| [Recommenders](quickstart-recommenders.md) | User–item interactions (CF / content) |
| [RAG](quickstart-rag.md) | Document chunks via embeddings / hybrid retrieve |

Same metric names (nDCG, MRR) can appear in all three: **do not compare**
`session.ranking.evaluate`, `session.recommender.evaluate`, and `session.rag.evaluate` numbers directly.

---

## Next

- Deep dive: [ranking-deep.md](ranking-deep.md)
- Benchmark: `benchmarks/ranking/ndcg_lift.py`
- Related: optimisation helpers
