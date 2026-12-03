# Semi-supervised quickstart

```bash
pip install buildml
```

Use `session.semisupervised` when you already have some labels and want
to fit a classifier using labeled and unlabeled training rows together.
Mark an unknown label with a missing target value. The default method
is label propagation. Evaluation uses holdout rows with known labels.
If you want help choosing which rows a person should label next, use
`session.active_learning`.

[Semi-supervised deep](semisupervised-deep.md) ·
Runnable example: [`examples/semisupervised_label_propagation_loop.py`](../examples/semisupervised_label_propagation_loop.py) ·
Evidence: [semi-label-efficiency](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/semi-label-efficiency)

```bash
pip install buildml
# Optional industry depth:
pip install "buildml[semisupervised-industry,torch,ssl]"
```

Recommended recipe: split on fully labeled data (so stratification works), then
blank a fraction of **train** targets only. Holdout labels are retained for evaluation.

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(0)
x0 = rng.normal([-1.0, -1.0], 0.6, size=(120, 2))
x1 = rng.normal([1.2, 1.0], 0.6, size=(120, 2))
frame = pd.DataFrame(np.vstack([x0, x1]), columns=["x", "y"])
frame["label"] = [0] * 120 + [1] * 120

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "y": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .scale(method="standard")
)

# Scarce labels on TRAIN only (holdout remains fully labeled).
full = session.to_pandas().copy()
train_idx = list(session.split_plan.train_indices)
blank = rng.choice(train_idx, size=int(0.7 * len(train_idx)), replace=False)
full.loc[blank, "label"] = np.nan
# Re-ingest the masked table while preserving the original row assignments.
session = (Session.ingest(full)
    .set_roles(dict(session.dataset.roles))
    .inject_split(train_indices=session.split_plan.train_indices,
                  validation_indices=session.split_plan.validation_indices,
                  test_indices=session.split_plan.test_indices))

fit = session.semisupervised.fit(method="label_propagation", n_neighbors=7)
print(fit.n_labeled_train, fit.n_unlabeled_train, fit.backend, fit.method)

preds = session.semisupervised.predict(partition="test")
print(preds.n_rows, preds.predictions[:5])

ev = session.semisupervised.evaluate(partition="test")
print(ev.n_labeled_eval, ev.metrics)

bundle = session.semisupervised.save_bundle("artifacts/semisupervised_bundle")
```

To export predictions for every row, call
`session.semisupervised.predict(partition="all", attach=True, prediction_column="label_prediction")`,
then `session.to_parquet("artifacts/labeled_predictions.parquet")`. Attachment
adds a feature column and preserves the target, including missing labels.
The fitted plan keeps its original feature list. An attached prediction column
can be selected by a later fit; give it an ignore role if it is only for export.
Parquet omits the pandas index, so keep meaningful row identifiers in a column.
Use validation or test prediction without attachment for holdout assessment.

Industry pseudo-label (when XGBoost installed):

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(0)
x0 = rng.normal([-1.0, -1.0], 0.6, size=(120, 2))
x1 = rng.normal([1.2, 1.0], 0.6, size=(120, 2))
frame = pd.DataFrame(np.vstack([x0, x1]), columns=["x", "y"])
frame["label"] = [0] * 120 + [1] * 120

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "y": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .scale(method="standard")
)

# Scarce labels on TRAIN only (holdout remains fully labeled).
full = session.to_pandas().copy()
train_idx = list(session.split_plan.train_indices)
blank = rng.choice(train_idx, size=int(0.7 * len(train_idx)), replace=False)
full.loc[blank, "label"] = np.nan
# Re-ingest the masked table while preserving the original row assignments.
session = (Session.ingest(full)
    .set_roles(dict(session.dataset.roles))
    .inject_split(train_indices=session.split_plan.train_indices,
                  validation_indices=session.split_plan.validation_indices,
                  test_indices=session.split_plan.test_indices))

fit = session.semisupervised.fit(method="label_propagation", n_neighbors=7)
print(fit.n_labeled_train, fit.n_unlabeled_train, fit.backend, fit.method)

preds = session.semisupervised.predict(partition="test")
print(preds.n_rows, preds.predictions[:5])

ev = session.semisupervised.evaluate(partition="test")
print(ev.n_labeled_eval, ev.metrics)

bundle = session.semisupervised.save_bundle("artifacts/semisupervised_bundle")

session.semisupervised.fit(
    backend="industry",
    method="pseudo_label_xgb",
    threshold=0.8,
    max_self_train_iter=10,
)
print(session.semisupervised.evaluate(partition="test").metrics)
```

SSL → semi-supervised pipeline:

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(0)
x0 = rng.normal([-1.0, -1.0], 0.6, size=(120, 2))
x1 = rng.normal([1.2, 1.0], 0.6, size=(120, 2))
frame = pd.DataFrame(np.vstack([x0, x1]), columns=["x", "y"])
frame["label"] = [0] * 120 + [1] * 120

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "y": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .scale(method="standard")
)

# Scarce labels on TRAIN only (holdout remains fully labeled).
full = session.to_pandas().copy()
train_idx = list(session.split_plan.train_indices)
blank = rng.choice(train_idx, size=int(0.7 * len(train_idx)), replace=False)
full.loc[blank, "label"] = np.nan
# Re-ingest the masked table while preserving the original row assignments.
session = (Session.ingest(full)
    .set_roles(dict(session.dataset.roles))
    .inject_split(train_indices=session.split_plan.train_indices,
                  validation_indices=session.split_plan.validation_indices,
                  test_indices=session.split_plan.test_indices))

fit = session.semisupervised.fit(method="label_propagation", n_neighbors=7)
print(fit.n_labeled_train, fit.n_unlabeled_train, fit.backend, fit.method)

preds = session.semisupervised.predict(partition="test")
print(preds.n_rows, preds.predictions[:5])

ev = session.semisupervised.evaluate(partition="test")
print(ev.n_labeled_eval, ev.metrics)

bundle = session.semisupervised.save_bundle("artifacts/semisupervised_bundle")

session.ssl.fit_pretext(method="simclr_tabular", latent_dim=8, epochs=20)
session.ssl.transform(attach=True, partition="all")
session.semisupervised.fit(
    method="self_training",
    columns=list(session.ssl.plan.representation_columns),
    prefer_reduce_components=False,
)
```

**Not this API:** anomaly novelty (normal-only detector fit), active learning
([quickstart-active-learning](quickstart-active-learning.md)), or pure SSL pretext
without partial labels.
