# Decisions / optimisation quickstart

```bash
pip install buildml
```

Use `session.decision` to turn model scores into actions. Threshold and
cost-matrix decisions need a prior `session.fit` call with a classifier.
Choose the policy on validation rows, then evaluate it on test rows.

| What limits your decisions? | Method |
| --- | --- |
| The cost of different kinds of mistakes | `threshold` or `cost_matrix` |
| A fixed number of selections | `top_k` |
| Different costs per item and a total budget | `knapsack` with an optional solver |
| Linear constraints on amounts to allocate | `lp` with an optional solver |

[Decisions deep](optimize-deep.md) ·
Runnable example: [`examples/decision_threshold_loop.py`](../examples/decision_threshold_loop.py) ·
Evidence: [cost-sensitive-collections](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/cost-sensitive-collections)

The optimization interface supports the policy and allocation forms listed below.

---

## Capability matrix

```python
import pandas as pd

from buildml import Session

# Preferred: session.decision.capability_matrix on a Session instance.
# Flat Session.*_capability_matrix classmethods still work without data.
session = Session.ingest(pd.DataFrame({"score": [0.5], "y": [0]}))
print(session.decision.capability_matrix()["default_backend_when_installed"])
```

---

## Choose, evaluate, and save a threshold

```python
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from buildml import Session

x, y = make_classification(
    n_samples=400,
    n_features=8,
    n_informative=5,
    weights=[0.7, 0.3],
    random_state=0,
)
frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
frame["y"] = y

session = (
    Session.ingest(frame)
    .set_roles({**{c: "feature" for c in frame.columns if c.startswith("f")}, "y": "target"})
    .split(test_size=0.25, validation_size=0.25, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)

# Prefer validation for policy selection (test requires allow_test_tuning=True)
fit = session.decision.fit(
    method="threshold",
    partition="validation",
    fp_cost=1.0,
    fn_cost=5.0,
    backend="native",  # or "xgb" / "calibrated" when installed
)
print(fit.to_dict())

applied = session.decision.apply(partition="test")
eval_result = session.decision.evaluate(partition="test")
print(eval_result.to_dict())

session.decision.save_bundle("artifacts/decision_demo_bundle")
```

For a budgeted allocation with PuLP or OR-Tools, install
`buildml[optimize-industry]` and follow the
[knapsack example](optimize-deep.md).

---

## Leakage rules

- Default tuning partition is **`validation`**.
- Tuning on Session **test** requires `allow_test_tuning=True` and emits a
  dangerous-opt-in disclosure.
- Confirm a frozen policy once with `session.decision.evaluate(partition="test")`.

---

## Supported decision methods

Decision helpers for ML scores/costs/allocations: scoped PuLP/OR-Tools MIP
knapsack and CVXPY linear allocation problems.
`tune_threshold` remains the classical diagnostic sweep;
`session.decision.fit(method="threshold")` persists the chosen operating point.

Related: [quickstart-synthetic.md](quickstart-synthetic.md).
