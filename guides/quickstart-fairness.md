# Fairness (observational) quickstart

```bash
pip install buildml
```

Holdout disparity on a fitted classifier. You name the sensitive
column; BuildML will not infer protected class. `suggest_thresholds` and
`suggest_reweighing` return suggestions only. They are not applied.
Default evaluate partition is test. This is observational reporting, not
a legal audit and not causal fairness.

String labels need an explicit `positive_label`. Default `1` raises
when the requested positive label is absent.

Evaluation and threshold suggestions require a classification fit and a positive
label from its fitted classes. Numeric equivalents such as `2.0` for class `2`
use that class's probabilities; a string `"2"` is a different label. Unknown
classes and regression fits are refused before prediction or report replacement.

[Fairness deep](fairness-deep.md) ·
Runnable example: [`examples/fairness_observational_loop.py`](../examples/fairness_observational_loop.py) ·
Evidence: [loan-fairness-observational](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/loan-fairness-observational)

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session

rng = np.random.default_rng(0)
n = 400
group = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
x = rng.normal(size=n)
logits = x + np.where(group == "B", -0.7, 0.0)
y = np.where(logits > 0, "approved", "denied")
frame = pd.DataFrame({"x": x, "group": group, "decision": y})

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "group": "ignore", "decision": "target"})
    .split(test_size=0.25, validation_size=0.2, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)

print(session.fairness.capability_matrix()["non_goals"][:2])

# String labels require an explicit positive_label - default 1 would raise.
report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
    bootstrap_samples=50,  # optional stability bands
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])
```

When several rows share a household, site, or other entity, split by
that entity. Do not use the sensitive column as the group key: that
would put every member of one group on one side of the split.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session

rng = np.random.default_rng(0)
n = 400
group = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
x = rng.normal(size=n)
logits = x + np.where(group == "B", -0.7, 0.0)
y = np.where(logits > 0, "approved", "denied")
frame = pd.DataFrame({"x": x, "group": group, "decision": y})

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "group": "ignore", "decision": "target"})
    .split(test_size=0.25, validation_size=0.2, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)

print(session.fairness.capability_matrix()["non_goals"][:2])

# String labels require an explicit positive_label - default 1 would raise.
report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
    bootstrap_samples=50,  # optional stability bands
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

household = np.repeat(np.arange(n // 8), 8)[:n]
frame["household"] = household
grouped = (
    Session.ingest(frame)
    .set_roles(
        {
            "x": "feature",
            "group": "ignore",
            "household": "group",
            "decision": "target",
        }
    )
    .group_split(test_size=0.25, validation_size=0.2, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)
```

Bridge after classical evaluate:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session

rng = np.random.default_rng(0)
n = 400
group = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
x = rng.normal(size=n)
logits = x + np.where(group == "B", -0.7, 0.0)
y = np.where(logits > 0, "approved", "denied")
frame = pd.DataFrame({"x": x, "group": group, "decision": y})

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "group": "ignore", "decision": "target"})
    .split(test_size=0.25, validation_size=0.2, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)

print(session.fairness.capability_matrix()["non_goals"][:2])

# String labels require an explicit positive_label - default 1 would raise.
report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
    bootstrap_samples=50,  # optional stability bands
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

session.evaluate(partition="test")
report = session.fairness.attach_to_last_eval(
    sensitive_column="group",
    positive_label="approved",
)
```

Intersectional keys (composite `group|…`):

Pass a list of existing columns to `sensitive_column`, for example
`["group", "region"]`, to report intersectional groups. Mark these columns
`"ignore"` when they should not be model features. The
[fairness guide](fairness-deep.md) includes a complete example with both columns.

Opt-in mitigation **suggestions** (not auto-applied, not certification):

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session

rng = np.random.default_rng(0)
n = 400
group = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
x = rng.normal(size=n)
logits = x + np.where(group == "B", -0.7, 0.0)
y = np.where(logits > 0, "approved", "denied")
frame = pd.DataFrame({"x": x, "group": group, "decision": y})

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "group": "ignore", "decision": "target"})
    .split(test_size=0.25, validation_size=0.2, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)

print(session.fairness.capability_matrix()["non_goals"][:2])

# String labels require an explicit positive_label - default 1 would raise.
report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
    bootstrap_samples=50,  # optional stability bands
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

thr = session.fairness.suggest_thresholds(
    sensitive_column="group",
    partition="validation",
    positive_label="approved",
)
weights = session.fairness.suggest_reweighing(
    sensitive_column="group",
    partition="train",
    positive_label="approved",
)
```

Discoverability helpers on Session:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session

rng = np.random.default_rng(0)
n = 400
group = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
x = rng.normal(size=n)
logits = x + np.where(group == "B", -0.7, 0.0)
y = np.where(logits > 0, "approved", "denied")
frame = pd.DataFrame({"x": x, "group": group, "decision": y})

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "group": "ignore", "decision": "target"})
    .split(test_size=0.25, validation_size=0.2, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification")
)

print(session.fairness.capability_matrix()["non_goals"][:2])

# String labels require an explicit positive_label - default 1 would raise.
report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
    bootstrap_samples=50,  # optional stability bands
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

reference = Session.describe_method("fairness.evaluate")
print(reference["preferred_path"])
explanation = session.explain("fairness.evaluate", moment="after")
print(explanation.parameters["partition"])
```

The reference gives the preferred method name. The explanation reads the
Session's history and shows which partition that evaluation used.

## Non-goals

- Legal disparate-impact certification
- Inferring protected class membership
- Multi-class / regression fairness suites
- Automatic application of reweighing or threshold suggestions
