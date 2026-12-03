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

`available` means the operation's API prerequisites are satisfied. Choose
operations according to your data and analysis goal. `explain(..., moment="after")` joins catalog text to the latest
recorded call. `dry_run` does not append history.

### Reading levels

Every explanation is written at three levels. `beginner` is the default
and assumes no prior machine-learning vocabulary.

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

primer = session.explain("feature_importance").beginner
print(primer.plain_summary)          # what this is, in ordinary words
print(primer.analogy)                # the intuition
primer.steps                         # what happens, in order
primer.prerequisites_in_plain_words  # what must be true first, and how to get there
primer.key_parameters                # parameter meanings, effects, and typical values
primer.common_pitfalls               # how this goes wrong
primer.glossary                      # the jargon this answer used, defined
primer.mini_example                  # an example of the operation

session.explain("feature_importance", level="advanced")  # a more detailed technical explanation
```

The reading level changes the explanation's detail: assumptions,
leakage risks, and failure modes are present at every level. `advanced`
drops the analogy and the in-line glossary and widens the parameter and
pitfall lists.

### `learn`: the concept behind the call

Use the question you have to choose the call.

| Question | Call | Start with |
| --- | --- | --- |
| What is the preferred API for splitting? | `Session.describe_method("split")` | `reference["preferred_path"]` and `reference["stability_tier"]` |
| What happens when I split this Session? | `session.explain("split", moment="before")` | `explanation.beginner.plain_summary` and `explanation.prerequisite_chain` |
| Why does splitting help prevent leakage? | `session.learn("leakage")` | `lesson.concept.plain_summary` and `lesson.read_next` |

`learn()` works with an empty Session. Give it a concept key, an operation
name, or a term from the glossary. Use `kind` to tell which result you got.

```python
from buildml import Session

session = Session()
index = session.learn()
print([note.title for note in index.read_first])

lesson = session.learn("leakage")
print(lesson.kind)  # concept
print(lesson.concept.plain_summary)
print(lesson.concept.check_yourself)
print([note.title for note in lesson.read_next])

operation_lesson = session.learn("split", level="intermediate")
print(operation_lesson.kind)  # operation
print(operation_lesson.operation.plain_summary)
```

A concept lesson can point to topics to read first, follow-up topics, and
BuildML operations that put the concept into practice. The reading level
changes the detail of an operation primer. Concept notes contain the
beginner and technical material at every level. The app's Concept Academy
uses the same concept notes and can show related values from the open report.

### Read the assumptions before choosing a method

For a concept, start with `formal_idea`, `assumptions`, and
`interpretation_rules`. For an operation, use `level="advanced"` to
include its full catalog specification.

The `specification` field is available on development builds. With the
2.7.0 wheel, use the same concept fields and read the operation primer
with `session.learn("cv_score", level="advanced").operation`.

```python
from buildml import Session

session = Session()
concept = session.learn("cross-validation").concept
print(concept.formal_idea)
print(concept.assumptions)

lesson = session.learn("classical.cv_score", level="advanced")
print(lesson.specification.parameters)
print(lesson.specification.leakage_risks)

before = session.explain("classical.cv_score", level="advanced")
print(before.status, before.prerequisite_chain)
print(before.specification.result_reading)
```

For example, choose folds that reflect how data will arrive. Keep the
same account out of both sides of a grouped fold and put evaluation
after training in a time fold. Compare candidates on the same folds.
The standard deviation describes variation across folds.

After an operation runs, `session.explain(..., moment="after")` reports
the latest recorded arguments and summary. `sequence` is `None` if
the Session has no matching run. The returned result object carries
the full metrics or per-row output.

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
