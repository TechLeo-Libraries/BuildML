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
| Which spelling and arguments should I use? | `Session.describe_method("fairness.evaluate")` | The preferred path, Python signature, and stability tier when available |
| What can I do within fairness? | `session.fairness.describe()` | A description of the methods in that namespace |
| Which domains have results in this Session? | `session.list_active_domains()` | The `active_domains` list covers the domains this call checks. It is empty on a new Session |

```python
from buildml import Session

reference = Session.describe_method("fairness.evaluate")
print(reference["preferred_path"])  # session.fairness.evaluate
print(reference["signature"])
print(reference["stability_tier"])
```

Discovery results identify each method's stability tier:

| Tier | Meaning |
| --- | --- |
| `core` | Data, preprocessing, classical modeling, EDA, and workflow methods; both flat and namespace forms are supported |
| `domain` | Specialized methods; use the namespace form |
| `experimental` | APIs that may change as their backends and behavior develop; review release notes before upgrading |

## Understand an operation before you run it

Use `session.explain()` when you have chosen an operation and want to know
what it does, what it requires, or where it can go wrong. Its result is an
explanation object. Use `moment="after"` to include the latest matching
call from this Session's history.

```python
from buildml import Session

session = Session()
explanation = session.explain("fairness.evaluate", moment="before")
print(explanation.beginner.plain_summary)
for requirement in explanation.beginner.prerequisites_in_plain_words:
    print(requirement)
```

For catalogued operations, `describe_method()`, `explain()`, and
`learn()` accept `fairness.evaluate`, `session.fairness.evaluate`, and
`evaluate_fairness`. The last name is the key used in the catalog and
history. The preferred path for new code is `session.fairness.evaluate`.
With the 2.7.0 wheel, use the flat key `evaluate_fairness` when calling
`learn()`. The namespaced spelling works with `describe_method()` and
`explain()` on 2.7.0.

The reference describes the method. A before explanation also checks
which prerequisites the current Session satisfies. Pass
`level="advanced"` to include the catalog specification, with the
method's assumptions, alternatives, and guidance on reading its result.

If a term in the explanation is new to you, use `session.learn()` to read
the underlying concept and see what to study next. See the
[learning examples](eda-teaching-studio.rst).
