# BuildML

BuildML is a Python machine-learning library. One object holds your
data, the train / validation / test split, preprocessing, the model, and
the history of what you ran. That object is called a Session. The core
workflows are classification and regression. The same object also supports
forecasting, AutoML, fairness, recommenders, RAG, graphs, NLP, Torch,
and the other documented domains. Model fitting and preprocessing steps
that learn parameters require a split.

You choose the estimator. BuildML coordinates its data preparation,
training, evaluation, and saved artifacts through the Session.

Training-partition checks and fold-local preprocessing help prevent leakage.
Teaching methods explain available operations, while checkpoints and reports
let you resume or inspect the workflow.

```bash
pip install buildml
```

Python 3.10 through 3.13. This repository contains BuildML **2.6.4**.
`pip install buildml` installs the latest published stable release from PyPI.
Wheels `2.4.0a3`–`2.6.0` cannot `import buildml`; use `>=2.6.1`.
The public entry point is `buildml.Session`.

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session

frame = pd.DataFrame(
    {
        "age": [21, None, 35, 40, 29, 33, 52, 47],
        "income": [40, 55, 60, 80, 50, 70, 90, 65],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0],
    }
)

session = Session.ingest(frame)
session.set_roles(
    {"age": "feature", "income": "feature", "approved": "target"}
)
session.split(test_size=0.25, stratify=True, random_state=42)
session.impute(strategy="median")
session.scale(method="standard")
session.fit(LogisticRegression(max_iter=500), task="classification")

print(session.evaluate(partition="test").metrics)
```

Roles say how each column may be used. `split` creates the holdout.
`impute` and `scale` learn from training rows and apply the fitted parameters
everywhere else. `evaluate` scores the partition you name.

When rows are not interchangeable (the same customer twice, a time order),
use `group_split`, `time_split`, or pass memberships you designed yourself
with `inject_split`.

For the published release, see the [BuildML 2.6.4 docs](https://buildml.readthedocs.io/en/stable/).

---

## Cross-validation and model search

Fit-capable preparation and `fit` learn from training rows. Validation and test
receive the frozen plans. Cross-validation and search draw folds from the
training partition only. Search does not use the test holdout to rank candidates.

For cross-validation, start a separate Session with unprocessed data. This
example uses a larger bundled dataset so each fold has enough examples:

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from buildml import Session
from buildml.preprocess import PreprocessRecipe

cv_frame = load_breast_cancer(as_frame=True).frame
cv_session = Session.ingest(cv_frame)
cv_session.set_roles({**{c: "feature" for c in cv_frame if c != "target"}, "target": "target"})
cv_session.split(test_size=0.2, stratify=True, random_state=42)
recipe = PreprocessRecipe(impute="median", scale="standard")
cv = cv_session.cv_score(
    LogisticRegression(max_iter=500),
    cv=5,
    preprocess=recipe,
)
search = cv_session.grid_search(
    DecisionTreeClassifier(random_state=0),
    param_grid={"max_depth": [2, 4, 6], "min_samples_leaf": [1, 5]},
    cv=5,
    preprocess=recipe,
)
```

Pass a `PreprocessRecipe` when encoding, binning, or scaling should be
refit inside each fold, on data that has not already been prepared on the
whole training partition. If you already ran Session-global `impute` /
`encode` / `scale`, CV and search refuse by default. That is deliberate.
Opt in with `allow_session_global_preprocess=True` only when you mean to
accept leakage-biased scores.

The Session also remembers the run. You can ask what a step means, what is
blocked, or write a walkthrough for someone else.

```python
import pandas as pd
from buildml import Session

frame = pd.DataFrame({"age": range(20, 60), "approved": [0, 1] * 20})
session = Session.ingest(frame).set_roles({"age": "feature", "approved": "target"})
session.split(test_size=0.25, stratify=True, random_state=42)

print(session.explain("split"))
print(session.learn("leakage"))
print(session.workflow())
```

`beginner` is the default reading level and explains machine-learning terms
as they appear. These tools describe how BuildML operations work and which
steps are available. Choosing a suitable split and model still requires
knowledge of your data and the problem you are solving.

---

## Where to go next

| I want to… | Open |
| --- | --- |
| Try classification with imbalanced, grouped, or time-ordered data | [First Session](https://buildml.readthedocs.io/en/stable/usage.html) |
| Understand roles, leakage, and partitions | [Concepts](https://buildml.readthedocs.io/en/stable/concepts.html) |
| Plan a modeling project | [Workflow guide](https://buildml.readthedocs.io/en/stable/workflow-guide.html) |
| Work with missing values and save a pipeline | [Classical end-to-end](https://buildml.readthedocs.io/en/stable/classical-end-to-end.html) |
| Find a guide for my task | [Guide index](https://buildml.readthedocs.io/en/stable/guide-index.html) |
| Run a complete workflow | [Proof suite](https://github.com/TechLeo-Libraries/BuildML/blob/v2.6.4/proofs/README.md) |

Use `session.fit()` and `session.evaluate()` for tabular models. For
forecasting and anomaly detection, use `session.forecast` and
`session.anomaly`. See the [stability policy](https://buildml.readthedocs.io/en/stable/stability.html)
for the older method names and their deprecation schedule.

---

## Optional extras

The core install includes NumPy, pandas, PyArrow, and scikit-learn.
Plotting, Torch, the local EDA app, and industry backends are extras.
Core RAG supports hashing embeddings, BM25, and a NumPy index; install
`buildml[rag]` for sentence-transformer embeddings and reranking.
Install what the job needs. The
[installation guide](https://buildml.readthedocs.io/en/stable/installation.html)
lists them by job.

```bash
pip install "buildml[torch]"
pip install "buildml[dashboard]"
```

`buildml[production]` installs optional backends. Availability depends on
your Python version, operating system, and upstream wheels. Use a domain's
capability matrix, such as `session.automl.capability_matrix()`, to see
what your installation supports.

---

## Save, reload, and trust

A checkpoint stores the table, column roles, split, history, and any saved
preprocessing plans. A pipeline bundle stores fitted plans and the model
so you can score new rows.

Pass `trusted=True` only for files you created or whose source and contents
you trust. This example loads the checkpoint it just saved.

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from buildml import Session

frame = pd.DataFrame({"age": range(20, 60), "approved": [0, 1] * 20})
session = Session.ingest(frame).set_roles({"age": "feature", "approved": "target"})
session.split(test_size=0.25, stratify=True, random_state=42)
session.fit(DecisionTreeClassifier(max_depth=2, random_state=42), task="classification")

session.checkpoint_save("artifacts/checkpoint")
restored = Session.checkpoint_load("artifacts/checkpoint", trusted=True)

session.save_pipeline("artifacts/pipeline", evaluate_partition="test")
```

The manifest records hashes that can detect changes to saved files. To
load just the saved table, use `checkpoint_load(..., data_only=True)`.

With the optional AI operator, review the proposed tools and data to be
sent before confirming execution. See the
[AI operator guide](https://buildml.readthedocs.io/en/stable/ai-operator-safety.html)
for confirmation, data sharing, and prompt-handling limits.

---

## Proof suite

[`proofs/`](https://github.com/TechLeo-Libraries/BuildML/blob/main/proofs/README.md) is end-to-end evidence that Session domains
run with explicit splits and holdout metrics.

From a source checkout, after the extras that project needs:

```bash
python -m proofs._lib.run_all --tier all
python proofs/loan-approval-classical/script.py
```

Domain examples demonstrate individual workflows. Composition examples combine
several Session domains. Where a comparison implementation exists, it writes
`comparison.json` on the same split. These are runnable examples, not hosted
applications supplied by BuildML.

---

## BuildML 1.x legacy boundary

BuildML 1.x (`SupervisedLearning` and the old module layout) lives under
`buildml/_legacy/` for reference only. It is not imported from the 2.x
package root. There is no compatibility shim that re-exports 1.x APIs from
`import buildml`.

If you still need that line: `pip install "buildml==1.0.9"`.

---

## Author and license

**Leonard Onyiriuba**: [LinkedIn](https://www.linkedin.com/in/chukwubuikem-leonard-onyiriuba/) · leonard.c.onyiriuba@gmail.com

Issues: [GitHub](https://github.com/TechLeo-Libraries/BuildML/issues)

Apache License 2.0.
