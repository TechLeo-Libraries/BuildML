# Session domain methods

BuildML groups specialized methods by domain, such as `session.anomaly`
and `session.fairness`. These namespaces make related operations easier to
find. The following complete example fits and scores an anomaly model:

```python
from sklearn.datasets import make_blobs
import pandas as pd
from buildml import Session

values, _ = make_blobs(n_samples=100, centers=1, random_state=42)
session = Session.ingest(pd.DataFrame(values, columns=["x", "y"]))
session.split(test_size=0.2, random_state=42)
session.anomaly.fit(method="isolation_forest")
result = session.anomaly.score(partition="test")
print(result)
```

## Compatibility with existing code

Domain namespaces were introduced in BuildML 2.4.0. Older flat domain
methods, such as `session.fit_anomaly`, remain available in the 2.x series
and emit a `DeprecationWarning` identifying the replacement. They are
scheduled for removal in BuildML 3.0.

Classical methods such as `session.ingest`, `session.split`, `session.fit`,
and `session.evaluate` remain supported without deprecation warnings.
Their namespace equivalents are also supported.

| Operation group | Namespace |
| --- | --- |
| Data ingestion, roles, and partitions | `session.data` |
| Preprocessing | `session.preprocess` |
| Classical models | `session.classical` |
| Exploratory data analysis | `session.explore` |
| Workflow and teaching | `session.audit` |
| Specialized domains | For example, `session.anomaly`, `session.rag`, or `session.fairness` |

The EDA namespace is called `explore` because `session.eda()` is already
an operation. Similarly, `audit` groups workflow methods without replacing
`session.workflow()`.

## Discover available methods

Start with the question you want to answer. The discovery methods work
before you load any data.

| Question | Call | What you get |
| --- | --- | --- |
| Which groups of methods exist? | `Session.list_facades()` | Namespaces such as `session.fairness` and the methods they group |
| Which workflows does BuildML list, and what can I run here? | `Session.list_capabilities()` | The workflow catalog. Add `include_matrices=True` to check backend availability and optional installs |
| What does the fairness audit take and return? | `Session.describe_method("fairness.evaluate")` | The preferred path, method description, and reference documentation |
| What can I do within fairness? | `session.fairness.describe()` | A description of the methods in that namespace |
| Which domains have results in this Session? | `session.list_active_domains()` | The `active_domains` list covers the domains this call checks. It is empty on a new Session |

```python
from buildml import Session

reference = Session.describe_method("fairness.evaluate")
print(reference["preferred_path"])  # session.fairness.evaluate
print(reference["catalog"]["definition"])
print(reference["docstring"])
```

The description tells you what the audit measures. Use the reference
documentation when choosing the grouping columns or reading the report.
Development builds also include `reference["signature"]` for the arguments
and their defaults, and `reference["catalog"]["parameters"]` for what
each argument does.

The stability tier tells you which call form to use and how stable the API is.

| Tier | Meaning |
| --- | --- |
| `core` | Data, preprocessing, classical modeling, EDA, and workflow methods; both flat and namespace forms are supported |
| `domain` | Specialized methods; use the namespace form |
| `experimental` | APIs that may change as their backends and behavior develop; review release notes before upgrading |

## Understand an operation before you run it

Once you have picked a method, use `session.explain()` to see what it
needs and which requirements your Session already meets. After running the
method, use `moment="after"` to see the latest matching call in your history.

```python
from buildml import Session

session = Session()
explanation = session.explain("fairness.evaluate", moment="before")
print(explanation.purpose)
print(explanation.prerequisite_status)
print(explanation.risks[0])
```

For an empty Session, the prerequisites tell you to load the data, create
a split, and fit a classifier. The risk note reminds you to choose the
decision threshold before looking at the test results.

When you write code, call `session.fairness.evaluate()`. When you look
up the method, `describe_method()` and `explain()` also accept
`fairness.evaluate` and `evaluate_fairness`. In 2.7.0, use
`session.learn("evaluate_fairness")` to read about the method.
Development builds also accept `session.learn("fairness.evaluate")`.

The [fairness walkthrough](fairness-deep.rst) uses these methods to read
a report with similar selection rates and different error rates.
