# Active learning quickstart

```bash
pip install buildml
```

Use `session.active_learning` when a person or labeling system can supply
more labels. Mark unknown targets as missing. Query the training pool to
get the rows to label, then submit the labels and refit. The default query
uses the margin between the model's top predictions and has a budget of 50.

New learners preserve raw class identities through human labeling rounds, refits
and trusted bundles. Numeric-looking strings remain strings; numeric and boolean
labels retain their types. With refitting enabled (the default), new classes trigger a full refit with
the expanded vocabulary. Fitting refuses incompatible mixed label types. Evaluation scores raw
labels and includes unseen holdout classes without confusing strings with numbers.
Legacy learners retain their original string class ordering and numeric decoding,
including during labeling refits; evaluation emits a notice. Start a fresh fit to
recover raw identities from an older bundle.

[Active learning deep](active-learning-deep.md) ·
Runnable example: [`examples/activelearning_margin_loop.py`](../examples/activelearning_margin_loop.py) ·
Evidence: [active-labeling-budget](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/active-labeling-budget)

```bash
pip install buildml
```

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(0)
x0 = rng.normal([-1.0, -1.0], 0.55, size=(140, 2))
x1 = rng.normal([1.2, 1.0], 0.55, size=(140, 2))
frame = pd.DataFrame(np.vstack([x0, x1]), columns=["x", "y"])
frame["label"] = [0] * 140 + [1] * 140
# Keep a hidden copy for the *example* oracle only (not used by library core).
truth = frame["label"].copy()

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "y": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .scale(method="standard")
)

# Seed: blank most TRAIN labels (holdout labels are retained for evaluation).
full = session.to_pandas().copy()
train_idx = list(session.split_plan.train_indices)
blank = rng.choice(train_idx, size=int(0.85 * len(train_idx)), replace=False)
full.iloc[blank, full.columns.get_loc("label")] = np.nan
# Re-ingest the masked table while preserving the original row assignments.
session = (Session.ingest(full)
    .set_roles(dict(session.dataset.roles))
    .inject_split(train_indices=session.split_plan.train_indices,
                  validation_indices=session.split_plan.validation_indices,
                  test_indices=session.split_plan.test_indices))

fit = session.active_learning.fit(
    strategy="margin",
    base_estimator="logistic_regression",
    batch_size=8,
    label_budget=24,
)
print(fit.n_labeled_train, fit.n_unlabeled_pool, fit.strategy)

for round_i in range(3):
    q = session.active_learning.suggest_query(batch_size=8)
    if not q.indices:
        break
    # Example-only simulated oracle: production code must use a human labeler.
    human_labels = [int(truth.iloc[i]) for i in q.indices]
    labeled = session.active_learning.label_rows(indices=q.indices, labels=human_labels)
    print(round_i, labeled.n_newly_labeled, labeled.n_labeled_now, labeled.budget_remaining)

ev = session.active_learning.evaluate(partition="test")
print(ev.n_labeled_eval, ev.metrics)

bundle = session.active_learning.save_bundle("artifacts/activelearning_bundle")
```

**Strategies:** `least_confidence`, `margin`, `entropy`, `committee` (bagged
vote entropy), `expected_model_change_lite`.

**Not this API:** semi-supervised propagation (`session.semisupervised.fit`),
self-supervised pretext (`session.ssl.fit_pretext`), or online/`partial_fit` streams
(`session.online.fit` / `session.online.partial_fit`)
(see active-learning / online guides).
