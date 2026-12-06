# EDA and Teaching Studio

Find missing values, inspect relationships between columns, and read about
the checks you encounter before fitting a model. Use the report in Python or
open the same report in the local EDA app.

| What you want to do | BuildML call | Install |
| --- | --- | --- |
| Inspect a dataset in Python | `session.eda()` | `python -m pip install buildml` |
| Explore the report and open lessons in a browser | `session.eda_app()` | `python -m pip install "buildml[dashboard]"` |
| Save the interactive report as one HTML file | `session.eda(html_format="studio", export_html=...)` | `python -m pip install "buildml[dashboard]"` |
| Save a report with plots | `session.eda(include_plots=True, export_html=...)` | `python -m pip install "buildml[viz]"` |
| Read about a concept, such as data leakage | `session.learn("leakage")` | `python -m pip install buildml` |

Related: [classical end-to-end](classical-end-to-end.md),
[usage](../docs/usage.rst), [glossary](glossary.md).

---

## Inspect data and plan your workflow

Use `explain("impute")` to review the assumptions behind filling missing
values, and `learn("imputation")` to read the underlying concept. The workflow
view shows operations marked `done`, `available`, `blocked`, or `skipped`.
Use `dry_run` to preview a sequence without changing the Session or its
history, and export HTML to share the report.

`session.eda()` returns findings and suggested operations and leaves the
dataset as it was. Read the evidence alongside each recommendation before
choosing a step.

---

## Use case: findings before preparation

```python
import pandas as pd

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, None, 35, None, 29, 33, 52, 47],
        "income": [40, 55, 60, 80, 50, 70, 90, 65],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)

report = session.eda(partition="train", include_plots=False)
for finding in report.findings[:10]:
    print(finding.severity, finding.title)
for rec in getattr(report, "recommendations", [])[:5] or []:
    print("rec:", rec)
```

Recommendations name Session operations. They do not execute them.
Use training rows for exploratory decisions about features or models. The
separate drift section still compares full train and test distributions;
the report discloses both scopes. The default ``partition="all"`` includes
held-out rows when a split exists.

---

## Profile a large Parquet file

Install `buildml[duckdb,dashboard]` to use a lazy DuckDB source and open the
report in the EDA app. The example assumes a file with numeric
`temperature` and `pressure` columns and a `site` column.

```python
from buildml import Session

session = Session.ingest("measurements.parquet", engine="duckdb", mode="lazy")
report = session.eda(
    pearson_pairs=[("temperature", "pressure")],
    sample_by="site",
    export_html="artifacts/measurement_eda.html",
)

print(report.bivariate["full_pearson_pairs"])
print(report.overview["analysis_coverage"])
```

For supported column types in a session without a split, DuckDB scans every
row for missing values and numeric summaries. The Feature profiles board
marks percentiles as estimates from that scan. The Relationships board shows
the requested Pearson correlation and how many rows had two finite values.
That check includes columns outside the detailed chart selection.

BuildML sizes the detail sample using the selected columns and their estimated
cost. Use `sample_rows` to set the size yourself. Omit `sample_by` for a
random draw. Use it when you need small groups to appear in the sample, and
read the resulting sample proportions alongside the full-data counts.
For a numeric target, the full profile determines whether EDA treats it as
continuous or as class labels. Feature comparisons still use the detail sample.

BuildML may defer the duplicate check on large tables. Pass
`check_duplicates=True` when you need an exact count. Both the cockpit and
readiness gates show when the check was deferred.

Open the saved HTML file to see the same results offline. For a live view,
open the report with `session.eda_app(report=report)`. When a split already
exists, keep using `partition="train"` for model-development decisions.
Those partitioned reports continue to use the pandas analysis path.

---

## Use case: offline HTML (studio vs research)

```python
import pandas as pd

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, None, 35, None, 29, 33, 52, 47],
        "income": [40, 55, 60, 80, 50, 70, 90, 65],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)

# Install first: python -m pip install "buildml[dashboard,viz]"
session.eda(
    partition="train", export_html="artifacts/eda_studio.html", html_format="studio"
)

session.eda(
    partition="train",
    include_plots=True,
    export_html="artifacts/eda_research.html",
    html_format="research",
    export_figures="artifacts/eda-figures",
)
```

Open either file in your browser. The studio file includes the readiness
cards and lessons. The research file puts the findings, figures, and methods
on a page you can print. If the studio export falls back to the research
layout, check `report.warnings` for the reason.

---

## Use case: live local dashboard

Install `buildml[dashboard]`, then run this example in a terminal. It creates
120 synthetic applications and builds a report from the training rows.
Open the printed URL in your browser and press Enter in the terminal when
you finish.

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(42)
age = rng.integers(21, 65, size=120).astype(float)
age[::12] = np.nan
income = rng.integers(30, 100, size=120)
frame = pd.DataFrame(
    {
        "age": age,
        "income": income,
        "approved": (income + rng.normal(0, 15, size=120) > 60).astype(int),
    }
)

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)

report = session.eda(partition="train")
handle = session.eda_app(report=report, port=8765, open_browser=False)
print(handle.url)
try:
    input("Press Enter to stop the dashboard. ")
finally:
    handle.stop()
```

Passing `report=report` keeps the app on the training report you just made.
With no report argument, `eda_app()` reuses the last report if it has one.
On a fresh Session with data, it analyzes all rows by default. Leave the
host at `127.0.0.1` to keep the dashboard local.

In a notebook, run through `print(handle.url)` in one cell. Keep the
kernel running while you explore and call `handle.stop()` in a new cell
when you finish. If port 8765 is in use, pass a different port.

| Board | Role |
| --- | --- |
| Command cockpit | Start with the findings, then open **Quality** to see which columns have missing values |
| Readiness gates | Read the evidence for a check before deciding what to do. Refreshing clears your selections |
| Concept academy | Search for a term such as **leakage** and open a lesson |
| Domain boards | Explore individual columns, relationships, target values, outliers, and charts |

The app header exports an offline HTML report with the same layout,
including the readiness checklist and concept lessons. CSV and PDF exports
are available through the app API. A PDF with charts can take longer to
prepare. The HTML file can include column names, summary statistics, and
example values from your data. Check it before sharing.

Readiness selections stay in the browser tab. Apply any preprocessing you
choose in Python.

---

## Teaching methods: explain, learn, workflow, and walkthrough

```python
import pandas as pd

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, None, 35, None, 29, 33, 52, 47],
        "income": [40, 55, 60, 80, 50, 70, 90, 65],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)

before = session.explain("feature_importance", moment="before")
print(before.prerequisite_chain, before.risks)

for step in session.workflow():
    if step.status == "blocked":
        print(step.operation, step.reasons or step.blockers)

preview = session.dry_run(["impute", "scale", "fit"])
summary = session.summarize_history()
print(summary.unresolved_risks)

walkthrough = session.walkthrough(export_html="artifacts/workflow.html")
```

`available` means the Session meets the operation's listed prerequisites.
Use the explanation to decide whether the operation suits your data.
`dry_run()` previews the steps without adding them to your history.

### Reading levels

Start with `beginner` for the purpose, an analogy, and the steps to run
the operation. Use `intermediate` if you know the terms and want more
parameter details and pitfalls.

```python
import pandas as pd

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, None, 35, None, 29, 33, 52, 47],
        "income": [40, 55, 60, 80, 50, 70, 90, 65],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)

explanation = session.explain("feature_importance")
primer = explanation.beginner
print(primer.plain_summary)
print(explanation.prerequisite_status)
for pitfall in primer.common_pitfalls:
    print(pitfall)
```

Here the primer tells you to fit a model first and describes when its
importance scores need care. Read `primer.glossary` for unfamiliar terms
or `primer.mini_example` for an example call.

On development builds, use `level="advanced"` and read
`explanation.specification` when you need the full parameter list,
assumptions, failure modes, and guidance on interpreting the result.
The cross-validation example below shows how to use those fields.

### `learn`: the concept behind the call

| Question | Call | Start with |
| --- | --- | --- |
| What does the split method take and return? | `Session.describe_method("split")` | `reference["docstring"]` for the method reference |
| What happens when I split this Session? | `session.explain("split", moment="before")` | `explanation.beginner.steps` and `explanation.prerequisite_chain` |
| Why does splitting help prevent leakage? | `session.learn("leakage")` | `lesson.concept.definition` and `lesson.concept.worked_example_pattern` |

`learn()` works with an empty Session. Give it a concept key, an operation
name, or a term from the glossary. Use `kind` to tell which result you got.

```python
from buildml import Session

session = Session()
lesson = session.learn("leakage")
print(lesson.concept.definition)
for step in lesson.concept.worked_example_pattern:
    print(step)

operation_lesson = session.learn("split", level="intermediate")
for step in operation_lesson.operation.steps:
    print(step)
```

The leakage lesson shows where information can cross a split. The split
primer walks through how BuildML divides the rows. Call `session.learn()`
for topics to start with, or read `lesson.read_next` for related lessons.
Concept notes include both the introduction and the technical material
at every level. The app's Concept Academy uses the same notes and can
show examples from your open report.

### Choose cross-validation folds

Choose folds that reflect how your model will see new data. If one account
has several rows, keep those rows together in grouped folds. For a time
series, put each evaluation window after its training window. Use the
same rule for the final holdout. For example, if you want to predict for
new accounts, set whole accounts aside with `group_split()` before using
grouped cross-validation on the training accounts.

```python
from buildml import Session

session = Session()
concept = session.learn("cross-validation").concept
print(concept.formal_idea)
print(concept.assumptions)
print(concept.interpretation_rules)
```

In 2.7.0, use `session.learn("cv_score", level="advanced").operation`
for the operation primer. The following example uses the full
`specification` available in development builds.

```python
from buildml import Session

session = Session()
lesson = session.learn("classical.cv_score", level="advanced")
for parameter in lesson.specification.parameters:
    print(parameter.name, parameter.description)

before = session.explain("classical.cv_score", level="advanced")
print(before.prerequisite_status)
print(before.specification.leakage_risks)
```

#### Compare two models on the same folds

Here each account has five rows. Set aside whole accounts for the final
test, then use the same three training folds to compare two tree depths.
Balanced accuracy averages recall across the classes, so each class
contributes equally to the score.

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from buildml import Session

rng = np.random.default_rng(21)
account = np.repeat(np.arange(24), 5)
signal = rng.normal(size=len(account))
target = (signal + rng.normal(scale=0.9, size=len(account)) > 0).astype(int)
frame = pd.DataFrame({"account": account, "signal": signal, "target": target})

session = (
    Session.ingest(frame)
    .set_roles({"account": "group", "signal": "feature", "target": "target"})
    .group_split(test_size=0.25, random_state=0)
)
metric = "balanced_accuracy"
options = {"cv": 3, "cv_strategy": "group", "scoring_metric": metric}
shallow = session.cv_score(DecisionTreeClassifier(max_depth=1, random_state=0), **options)
deep = session.cv_score(DecisionTreeClassifier(max_depth=4, random_state=0), **options)

for left, right in zip(shallow.folds, deep.folds, strict=True):
    shallow_score = left.metrics[metric]
    deep_score = right.metrics[metric]
    print(left.fold, round(shallow_score, 3), round(deep_score, 3))

after = session.explain("cv_score", moment="after")
print(after.parameters["cv_strategy"], after.result_summary["mean"])
```

In this run, the shallower tree scored about 0.692 on average and the
deeper tree scored about 0.659. The shallower tree led on two folds
and tied on the third. If you had to choose between the two, the simpler
tree is a reasonable choice. Fit it on the full training partition
and score it once on the accounts set aside for test.

Compare the scores fold by fold to see where the difference comes from.
Fold standard deviation measures variation across the folds. The fits
share training rows, so an uncertainty interval for the mean needs to
account for that dependence. If you tune many model settings and want
an estimate of the entire selection procedure, read about
[`nested_cv_score()`](leakage-cv-recipes.md#nested-cv-with-preprocessing-parameters).

`session.explain("cv_score", moment="after")` describes the most recent
run. Here that is the deeper tree. Read both result objects to compare
the candidates. Before any run, the explanation has `sequence=None`.

---

## Evaluation and diagnostic HTML

```python
import pandas as pd

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, None, 35, None, 29, 33, 52, 47],
        "income": [40, 55, 60, 80, 50, 70, 90, 65],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles({"age": "feature", "income": "feature", "approved": "target"})
    .split(test_size=0.25, validation_size=0.25, stratify=True, random_state=0)
)

# Requires: pip install "buildml[viz]"
session.impute(strategy="median").scale(method="standard")
from sklearn.linear_model import LogisticRegression

session.fit(LogisticRegression(max_iter=500), task="classification")
session.evaluate(
    partition="validation",
    include_plots=True,
    export_html="artifacts/evaluation.html",
)
# Adaptive plot boards (buildml[viz]):
# session.eval_plots(partition="validation", export_html="artifacts/plots.html")
```

See [diagnostics & search](classical-diagnostics-search.md).

Readiness checks calculate class shares from rows with observed target
labels. Treat those shares and target medians as EDA summaries. To compare
with a model, fit a baseline using training labels, then score it on held-out
rows with the same metric. Use the training majority for an accuracy
baseline, the median for MAE, or the mean for MSE.

Before picking a binary threshold, name the positive label and decide the
cost of each error. A threshold of 0.5 is appropriate for calibrated
probabilities when false positives and false negatives cost the same.

---

## Failure modes

| Issue | Guidance |
| --- | --- |
| `MissingExtraError: dashboard` | Install `buildml[dashboard]` |
| `MissingExtraError: viz` | Install `buildml[viz]` for plots |
| Acting on recommendations blindly | Review the evidence and choose appropriate operations before applying them |
| Confusing AI advisor with EDA | AI is optional (`buildml[ai]`); EDA/App work offline |

---

## Related

- [AI operator safety](ai-operator-safety.md)
- [Classical end-to-end](classical-end-to-end.md)
- [Artifacts](artifacts-checkpoints-bundles.md)
