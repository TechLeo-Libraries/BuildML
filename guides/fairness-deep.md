# Fairness (observational)

```bash
pip install buildml
```

You fitted a binary classifier and you want group rates on a specified holdout
partition. `session.fairness.evaluate` reports selection rate,
demographic parity, disparate impact, equalized odds, and per-group
classical metrics. That is an observational audit on one split. It
does not certify legal compliance, prove causal discrimination, or
change the model.

You name `sensitive_column`. BuildML will not infer protected class
from the rest of the table. Default evaluate partition is `test`.
Default `positive_label` is `1`; string labels need an explicit
value or the call raises when the requested positive label is absent. Stability
bands are off at `bootstrap_samples=0`; an integer of at least two enables them.
Boolean, fractional, string and one-draw configurations are refused.
`session.fairness.suggest_thresholds` and
`session.fairness.suggest_reweighing` return suggestions only. They
are not applied.

Session evaluation, attachment and threshold suggestions require a fit whose
task is classification and whose estimator exposes fitted `classes_`. A
regression fit on numeric 0/1 outcomes still needs a classifier fit before these
operations. Reweighing suggestions remain available without a fitted model.

The requested positive label must match a fitted class. Numeric equivalents such
as `2` and `2.0`, or `False` and `0`, select the same class for both rates and
probability scores. A string `"2"` does not select numeric class `2`. Unknown
classes are refused before prediction, preserving earlier reports, threshold
suggestions and history. Existing classifier fits can be reevaluated to correct
previous score-based reports; the fitted model does not need refitting.

The API refuses a missing fit, a missing split, a missing sensitive
column, an empty partition, and a `positive_label` that never appears
in `y_true`. You still decide which column is sensitive, which
partition to quote, and whether to act on a suggestion.

Quickstart: [fairness quickstart](quickstart-fairness.md). Proof:
[loan-fairness-observational](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/loan-fairness-observational).

Labels and optional AUC scores must be aligned one-dimensional vectors. Missing
outcome or prediction labels are refused; supplied scores must be finite. Missing
sensitive values remain an explicit `<NA>` population across reporting,
resampling and policy helpers.

Group keys must distinguish the populations being audited. For example,
`("A|B", "C")` and `("A", "B|C")` both render as `A|B|C` with the default
separator. BuildML refuses such observed collisions, including missing values
versus a literal `<NA>` category and numeric versus string categories that render
identically. Recode ambiguous category labels, or compose keys with a different
separator before passing them to the low-level APIs. Review the category mapping
over the deployment population when reusing a threshold policy.

Successful Session fairness evaluations and suggestions create versioned audit
records with parameters, warnings and compact result summaries. Checkpoints
preserve those records; they do not reconstruct the fitted model or live report.

## Report after fit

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

report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

after = session.explain("fairness.evaluate", moment="after")
print(after.parameters["positive_label"])
print(after.result_summary)
for tip in after.interpretation:
    print(tip)
```

Give the sensitive column role `ignore` (or leave it out of the
design matrix) so the classifier is not trained on the group id you
later audit. Read `report.warnings` and `report.scope` before you
quote a gap. Gaps describe one split. They do not establish causal discrimination or determine whether the
model is suitable for deployment.

## Read the audit

The seeded example above predicts approval for 20 of 50 rows in group A
and 18 of 50 in group B, a selection-rate difference of 4 percentage
points. Among rows labeled `approved`, it correctly predicts approval for
20 of 25 in A and all 12 in B. Among rows labeled `denied`, it predicts
approval for none in A and 6 of 38 in B. Read the selection and error
rates together to see which mistakes differ between groups.

The explanation records which label counted as positive and summarizes
the test audit. Use `report.tpr_by_group` and `report.fpr_by_group` for
each group's true and false positive rates.

Start with the mistake that matters for your use case. If missed
approvals are the concern, inspect the five missed positives in A.
If false approvals are the concern, inspect the six false positives
in B. Look at the labeled rows behind the errors and check whether the
labels were collected in the same way for both groups.

Report the counts beside the rates. Group B's 100% true positive rate
comes from 12 positive examples. When you need to see how much a gap
varies with the sampled rows, use the [stability bands](#stability-bands).
Those bands resample the observed labels and predictions from the same
partition with the classifier held fixed. If the audit leads you to
choose a different model or threshold, make the choice on validation
data and use a fresh holdout for the final assessment.

In 2.7.0, `session.learn("evaluate_fairness").operation` gives you an
operation lesson. In development builds, you can also read the
group-disparity lesson for the formulas and how to interpret them.

```python
from buildml import Session

concept = Session().learn("group-disparity").concept
print(concept.definition)
print(concept.formal_idea)
for rule in concept.interpretation_rules:
    print(rule)
```

## Attach an audit to an evaluation

Attach a fairness report to the latest classical evaluation:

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

report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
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

`attach_to_last_eval` uses the partition of the latest
`session.evaluate`, or `test` if none exists. It does not rewrite
classical metrics. The fairness report lives on
`session.fairness.last_report`.

## What the report contains

Native metrics (always, given a fitted binary classifier):

- selection rate by group
- demographic parity difference
- disparate impact ratio
- equalized odds ΔTPR / ΔFPR
- per-group accuracy / precision / recall / F1
- per-group ROC-AUC when scores exist and both classes appear in
  that group's labels (`include_classical_metrics=False` turns the
  classical block off)

Also: `groups`, `support_by_group`, `stability` (or `None`),
`scope` (`legal_audit=False`, `mitigation_applied=False`, …),
`warnings`, `disclosures`, plus `to_markdown()` / `to_dict()`.

This path is binary classification only. Multi-class and regression
fairness suites are out of scope. SHAP (`session.explain_shap`) is
attribution, not a group disparity metric.

## Intersectional keys

Pass a list of columns. Keys are joined as `group|region`:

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

report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

frame["region"] = np.where(np.arange(n) % 2, "north", "south")
session = (Session.ingest(frame)
    .set_roles({"x": "feature", "group": "ignore", "region": "ignore", "decision": "target"})
    .split(test_size=0.25, validation_size=0.2, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification"))
report = session.fairness.evaluate(
    sensitive_column=["group", "region"],
    partition="test",
    positive_label="approved",
)
print(report.intersectional)
print(report.support_by_group)
```

Sparse cells are expected. Support under 30 emits warnings. Prefer
stability bands before a strong claim on a thin slice.

## Stability bands

Set `bootstrap_samples > 1`. Methods: `bootstrap` (default) or
`stratified_subsample`. These describe sampling variability of
observational gaps on one partition. They are not causal uncertainty.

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

report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

report = session.fairness.evaluate(
    sensitive_column="group",
    positive_label="approved",
    bootstrap_samples=200,
    stability_method="bootstrap",
    confidence_level=0.95,
    random_state=0,
)
band = report.stability.metrics["demographic_parity_difference"]
print(band["point"], band["ci_low"], band["ci_high"])
```

In this example, the 4-point selection gap has a 95% bootstrap band
of about 0.5 to 22.6 percentage points. Some resamples give much larger
gaps than the original test set. The band describes variation across
these resamples of the test rows. To see how the gap varies when the
model is retrained, repeat the training and evaluation.

## Suggestions that stay suggestions

Threshold equalization defaults to `partition="validation"` to keep threshold selection separate from the test assessment. Reweighing defaults to `train`. Neither
call rewrites predictions or refits.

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

report = session.fairness.evaluate(
    sensitive_column="group",
    partition="test",
    positive_label="approved",
)
print(report.demographic_parity_difference)
print(report.selection_rate_by_group)
print(report.classical_metrics_by_group["A"]["f1"])
print(report.to_markdown().splitlines()[0])

thr = session.fairness.suggest_thresholds(
    sensitive_column="group",
    partition="validation",
    positive_label="approved",
    target="demographic_parity",  # or "equal_opportunity"
)
weights = session.fairness.suggest_reweighing(
    sensitive_column="group",
    partition="train",
    positive_label="approved",
)
```

Assessing thresholds on the same rows used to select them produces an
optimistic estimate. Reweighing is a statistical adjustment, not a
certificate. If you use the weights, pass them into a future
`session.fit` yourself.

## Leakage

Prefer validation for threshold selection and test for one-shot
reporting. Do not retune thresholds, reweigh, and re-fit against
the same test rows, then claim an unbiased fairness number.
Report sample counts for each intersectional group.

`error_slices` is a segment error table, not this report. Causal
ML estimates under declared assumptions are a different product.
`session.decision.fit` is cost-sensitive operating points, not a
fairness certificate.
