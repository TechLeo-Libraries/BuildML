# Recommenders quickstart

```bash
pip install buildml
# ALS / BPR: pip install "buildml[recommenders-industry]"
```

Use `session.recommender` to suggest items from a user's past interactions.
Supply the user and item columns, then fit on training rows. For explicit
feedback such as ratings, the default uses scikit-learn item kNN to find
similar items. For implicit feedback such as clicks, BuildML picks ALS
when its optional backend is installed and uses scikit-learn NMF otherwise.
If you already have candidate items and relevance judgments for a query,
use `session.ranking`.

[Recommenders deep](recommenders-deep.md) ·
Runnable example: [`examples/recommender_item_knn_loop.py`](../examples/recommender_item_knn_loop.py) ·
Evidence: [movie-recs-collaborative](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/movie-recs-collaborative)

---

## Fit → recommend → evaluate → bundle

```python
import numpy as np
import pandas as pd
from buildml import Session

rng = np.random.default_rng(0)
rows = []
for user in range(40):
    liked = rng.choice(30, size=8, replace=False)
    for item in liked:
        rows.append(
            {
                "user_id": f"u{user}",
                "item_id": f"i{item}",
                "rating": float(rng.integers(3, 6)),
                "f1": float(item % 5),
                "f2": float(item // 5),
            }
        )
frame = pd.DataFrame(rows)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "user_id": "id",
            "item_id": "id",
            "rating": "target",
            "f1": "feature",
            "f2": "feature",
        }
    )
    .split(test_size=0.2, validation_size=0.15, random_state=0)
)

fit = session.recommender.fit(
    method=None,
    feedback="explicit",
    user_column="user_id",
    item_column="item_id",
    n_neighbors=20,
)
print(fit.to_dict())

recs = session.recommender.recommend(partition="test", k=5)
print(recs.to_dict())

ev = session.recommender.evaluate(partition="test", k=5)
print(ev.metrics)

session.recommender.save_bundle("artifacts/recommender_demo_bundle")
```

---

## Methods

| `method` | Idea |
|----------|------|
| `item_knn` | Item–item cosine CF (default) |
| `user_knn` | User–user cosine CF |
| `svd` | TruncatedSVD latent factors |
| `nmf` | Non-negative matrix factorization |
| `content` | Rating-weighted item-feature profiles (`item_feature_columns=`) |

---

## Column conventions

| Column | How to pass | Suggested role |
|--------|-------------|----------------|
| User id | `user_column=` (required) | `id` or `ignore` |
| Item id | `item_column=` (required) | `id` or `ignore` |
| Rating | `rating_column=` or Session `target` | `target` |
| Implicit feedback | `feedback='implicit'` (presence = positive) | User and item roles as above |

---

## Data leakage precautions

| Rule | Behavior |
|------|----------|
| Fit | Train interactions only |
| Candidates | Train item catalog (known-item protocol) |
| Cold users | `cold_start='popularity'` or `'skip'` (disclosed) |
| Eval | Holdout ranking metrics; no refit |
| Scope | Collaborative filtering and content-based ranking on a Session dataset |

---

## Next

- Deep guide: [recommenders-deep.md](recommenders-deep.md)
- Distinct tabular ranking path: [Search / LTR](quickstart-ranking.md)
  (`session.ranking.fit`: query–item feature rows; not CF)
