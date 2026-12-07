# Online / continual learning quickstart

```bash
pip install buildml
```

Use `session.online` to update a model as new training batches arrive.
Call `fit()` on the first batch and `partial_fit()` on later batches. Keep
validation and test rows for scoring. The default classifier is
`SGDClassifier`. An estimator that needs a full refit requires an explicit
`allow_refit_fallback=True`.

[Online deep](online-learning-deep.md) ·
Runnable example: [`examples/online_partial_fit_loop.py`](../examples/online_partial_fit_loop.py) ·
Evidence: [stream-fraud-online](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/stream-fraud-online)

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(0)
x0 = rng.normal([-1.0, -1.0], 0.55, size=(160, 2))
x1 = rng.normal([1.2, 1.0], 0.55, size=(160, 2))
frame = pd.DataFrame(np.vstack([x0, x1]), columns=["x", "y"])
frame["label"] = [0] * 160 + [1] * 160

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "y": "feature", "label": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0)
    .scale(method="standard")
)

# Warm-start on the first train chunk; classes discovered from train targets.
fit = session.online.fit(
    estimator="sgd_classifier",
    chunk_size=40,
    n_init=40,
)
print(fit.n_init_rows, fit.n_remaining_train)

# Stream remaining train in chunks (cursor advances automatically).
while True:
    plan = session.online.plan
    assert plan is not None
    remaining = plan.n_train_rows - plan.cursor
    if remaining <= 0:
        break
    update = session.online.partial_fit(n_rows=min(40, remaining))
    print(update.n_updates, update.n_seen_rows, update.update_mode)

ev = session.online.evaluate(partition="validation")
print(ev.metrics)

session.online.save_bundle("artifacts/online_bundle")
```

## Supported workflows and limitations

| In scope | Out of scope |
| --- | --- |
| sklearn `partial_fit` family on Session train chunks | Distributed streaming / Kafka / Flink |
| Explicit `classes=` (or train-target discovery) | Implicit full refitting |
| Holdout evaluation never used for updates | Updating a learner from holdout labels |
| Optional lite drift disclosure vs init chunk | Continuous production monitoring service |
