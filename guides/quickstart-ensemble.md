# Ensemble quickstart

```bash
pip install buildml
```

Use `session.ensemble` to combine at least two named estimators. Each method
fits a combined model on the training rows. `session.evaluate()` then scores
that ensemble on the partition you choose.

| Method | How it combines predictions |
| --- | --- |
| `fit_voting()` | Combines each estimator's predictions. The example averages class probabilities |
| `fit_stacking()` | Fits a final estimator using predictions made on held-out training folds |
| `fit_blending()` | Fits a final estimator using predictions made on one holdout inside the training partition |

Use `session.fit()` for one estimator or `session.automl.run()` to search
across model families and preprocessing recipes.

[Ensemble deep](ensemble-deep.md) ·
Runnable example: [`examples/ensemble_vote_stack_loop.py`](../examples/ensemble_vote_stack_loop.py) ·
Evidence: [voting-ensemble-attrition](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/voting-ensemble-attrition)

---

## First loop: soft voting

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, 35, 40, 29, 33, 52, 47, 25, 38, 44, 31, 50],
        "income": [40, 60, 80, 50, 70, 90, 65, 45, 55, 75, 62, 88],
        "approved": [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    }
)

bases = {
    "lr": LogisticRegression(max_iter=500),
    "rf": RandomForestClassifier(n_estimators=50, random_state=0),
}

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
    .impute(strategy="median")
    .scale(method="standard")
)

session.ensemble.fit_voting(bases, voting="soft", task="classification")
validation = session.ensemble.evaluate(partition="validation")
test = session.ensemble.evaluate(partition="test")
# Base contributions + diversity (predict-only; no refit on the eval partition)
print(test.diagnostics["base_contributions"])
print(test.diagnostics["diversity"]["mean_pairwise_disagreement"])
print(validation.metrics, test.metrics)
```

`session.ensemble.fit_voting` sets classical `fit_result`, so `evaluate` / `predict` /
`save_pipeline` also work.

---

## Stacking (CV meta-learner inside train)

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, 35, 40, 29, 33, 52, 47, 25, 38, 44, 31, 50],
        "income": [40, 60, 80, 50, 70, 90, 65, 45, 55, 75, 62, 88],
        "approved": [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    }
)

bases = {
    "lr": LogisticRegression(max_iter=500),
    "rf": RandomForestClassifier(n_estimators=50, random_state=0),
}

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
    .impute(strategy="median")
    .scale(method="standard")
)

session.ensemble.fit_voting(bases, voting="soft", task="classification")
validation = session.ensemble.evaluate(partition="validation")
test = session.ensemble.evaluate(partition="test")
# Base contributions + diversity (predict-only; no refit on the eval partition)
print(test.diagnostics["base_contributions"])
print(test.diagnostics["diversity"]["mean_pairwise_disagreement"])
print(validation.metrics, test.metrics)

session.ensemble.fit_stacking(bases, cv=3, task="classification")
print(session.ensemble.evaluate(partition="test").metrics)
```

Stacking folds stay inside **train**. Session test never enters meta-feature
construction. Prefer this over blending when you want out-of-fold meta features.

---

## Blending (holdout carved from train)

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, 35, 40, 29, 33, 52, 47, 25, 38, 44, 31, 50],
        "income": [40, 60, 80, 50, 70, 90, 65, 45, 55, 75, 62, 88],
        "approved": [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    }
)

bases = {
    "lr": LogisticRegression(max_iter=500),
    "rf": RandomForestClassifier(n_estimators=50, random_state=0),
}

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
    .impute(strategy="median")
    .scale(method="standard")
)

session.ensemble.fit_voting(bases, voting="soft", task="classification")
validation = session.ensemble.evaluate(partition="validation")
test = session.ensemble.evaluate(partition="test")
# Base contributions + diversity (predict-only; no refit on the eval partition)
print(test.diagnostics["base_contributions"])
print(test.diagnostics["diversity"]["mean_pairwise_disagreement"])
print(validation.metrics, test.metrics)

session.ensemble.fit_blending(bases, holdout_fraction=0.2, random_state=0)
print(session.ensemble.plan.disclosures[:3])
print(session.ensemble.evaluate(partition="test").metrics)
```

The blend holdout is an **inner train carve**, not Session validation/test.
Bases are refit on full train after meta fit by default (disclosed).

---

## Persist

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, 35, 40, 29, 33, 52, 47, 25, 38, 44, 31, 50],
        "income": [40, 60, 80, 50, 70, 90, 65, 45, 55, 75, 62, 88],
        "approved": [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    }
)

bases = {
    "lr": LogisticRegression(max_iter=500),
    "rf": RandomForestClassifier(n_estimators=50, random_state=0),
}

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
    .impute(strategy="median")
    .scale(method="standard")
)

session.ensemble.fit_voting(bases, voting="soft", task="classification")
validation = session.ensemble.evaluate(partition="validation")
test = session.ensemble.evaluate(partition="test")
# Base contributions + diversity (predict-only; no refit on the eval partition)
print(test.diagnostics["base_contributions"])
print(test.diagnostics["diversity"]["mean_pairwise_disagreement"])
print(validation.metrics, test.metrics)

session.ensemble.save_bundle("artifacts/ensemble_bundle")
session.save_pipeline("artifacts/ensemble_pipeline", evaluate_partition="test")

fresh = (
    Session.ingest(session.to_pandas())
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)
fresh.ensemble.load_bundle("artifacts/ensemble_bundle", trusted=True)
print(fresh.ensemble.evaluate(partition="test").metrics)
```

`buildml.ensemble_bundle.v1` stores `EnsemblePlan` + fit contract.
Prefer `save_pipeline` when impute/encode/scale plans must travel with the
estimator. Session checkpoints do **not** embed the ensemble.

---

## Supported scope

| Use | Do not confuse with |
| --- | --- |
| `session.ensemble.fit_voting` / `session.ensemble.fit_stacking` / `session.ensemble.fit_blending` | `Session.fit(RandomForest…)` (single estimator) |
| Train-only stacking CV / blend holdout | Fitting meta-learners on Session test |
| `session.ensemble.evaluate` supervised metrics | Unsupervised cluster validity |
| Ensemble bundle | Session checkpoint |

Teaching: `session.explain("fit_stacking")`.
