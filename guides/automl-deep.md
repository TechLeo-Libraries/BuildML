# AutoML (deep)

```bash
pip install buildml
# Optuna: pip install "buildml[automl]"
# FLAML / AutoGluon: pip install "buildml[automl-industry]"
```

AutoML searches over model families and preprocessing strategies. The
default native search ranks candidates with cross-validation on the training
partition. Once you have chosen a model, evaluate it with
`session.automl.evaluate(partition="test")`.

Start from raw rows. If you already fitted imputation, encoding, or
scaling on the whole training partition, passing a recipe still raises
`LeakageError`. Use native search for nested cross-validation and
fold-local recipes. FLAML and AutoGluon handle their own preprocessing
within the training partition.

Quickstart: [AutoML quickstart](quickstart-automl.md) ·
[Leakage](leakage-cv-recipes.md).

For Optuna, `AutoMLBudget(multi_objective=True, secondary_metric=...)` records
both objective values and their metric directions. Multi-objective studies
disable pruning because Optuna's intermediate trial reports require a single
objective. The result discloses this when pruning was requested; the supplied
budget retains its requested settings. Single-objective pruning is unchanged.
AutoML ranks and refits its winner by the primary metric, while the Optuna
study retains both objectives. With `study_storage`, repeated compatible calls
append trials to the named study; the per-call trial budget still applies.

## When this is the right call

Use `grid_search` / `optuna_search` / `evolutionary_search` when the
model family is already decided. Use `session.automl.run` when family
and preprocess strategy are still open.

| Concern | Single-estimator search | `session.automl.run` |
| --- | --- | --- |
| Estimator | One model you chose | Catalog of families (+ industry GBDT when installed) |
| Preprocess | Optional parameters for one recipe | Discrete strategy search |
| Backends | Optuna for `optuna_search`; GA for evolutionary | `native`, `optuna`, `flaml`, `autogluon` |
| Ensembles | Supply an estimator | Optional voting/stacking of top families |

## Selection

### Native and Optuna

| `selection` | What it does |
| --- | --- |
| `cv` (default) | Ranks candidates by their mean score across folds from the training partition. |
| `nested` | Ranks candidates the same way as `cv` and uses outer folds to estimate the performance of the full selection procedure. |
| `validation` | Ranks candidates on the Session validation partition. Create that partition when you split the data. |

BuildML ranks candidates with a finite score. If none have one, check the
metric and the rows used for scoring. For example, use MAE or RMSE to score
a single regression observation because R² is undefined there.

With `refit=False`, the search runs the fits it needs for ranking and outer
estimates, then skips the final fit on all training rows. `plan.estimator_`
is unavailable.
An existing classical `fit_result` is preserved. AutoML evaluation and bundle
export require a fitted winner belonging to the active plan. After a later
classical `fit`, use classical evaluation or run AutoML again with `refit=True`.

Nested outer estimates repeat the configured grid, randomized, evolutionary or
Optuna search, including recipe and ensemble options, within each outer-training
subset. Trial and ensemble budgets apply inside each repeated search, so nesting
multiplies the work. Outer Optuna studies are fresh and do not reuse persistent
study objectives from the main search or earlier folds. Integer CV settings use
the same fold-building machinery as ordinary CV; pass a custom splitter when a
particular fold assignment is required.

Voting-family candidates follow the ranking metric's direction: lower losses
are better. With a declared weight column, sklearn voting ensembles pass weights
to every active member; a member that cannot accept them causes a validation
refusal. Dropped members are ignored. Backend versions and metadata-routing
configuration still need compatible sklearn support.

Native `selection='nested'` carries built-in grouped and temporal constraints
into inner selection. Explicit custom inner splitters are honored. Fold indices
must be valid, nonempty and disjoint before nested indexing. Custom splitters
remain responsible for expressing the intended group or temporal population.
Declared sample weights apply to fitting and evaluation in both loops. The
reported outer mean and spread summarize the weighted metric within each fold;
they are not a single pooled metric over every outer-evaluation row.

```python
import pandas as pd
from sklearn.datasets import make_classification
from buildml import Session

X, y = make_classification(n_samples=160, n_features=2, n_informative=2,
                           n_redundant=0, random_state=0)
frame = pd.DataFrame(X, columns=["x1", "x2"])
frame["y"] = y
session = (Session.ingest(frame)
    .set_roles({"x1": "feature", "x2": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0))

result = session.automl.run(n_trials=12, cv=3, selection="cv", random_state=0)
board = result.leaderboard()
print(board.head())
```

### FLAML and AutoGluon

FLAML and AutoGluon select a model using their own validation within the
Session training partition. `selection` controls the score BuildML reports
for that model. With `selection="cv"`, BuildML reports the provider score.
With `selection="validation"`, BuildML scores the chosen model on the Session
validation partition, which must already exist. If the model gets a finite
score there, BuildML returns it as `result.best_score`. Otherwise, it returns
the provider score and adds a warning to `result.warnings`.

Before comparing runs, check `result.config["extras"]["best_score_source"]`
for `session_validation` or `provider_internal`.

AutoGluon uses the Session's declared training weights to fit and select
models. If you trained a model in a version that ignored those weights,
refit it using the same weight column.

## Leakage

```python
import pandas as pd
from sklearn.datasets import make_classification
from buildml import Session

X, y = make_classification(n_samples=160, n_features=2, n_informative=2,
                           n_redundant=0, random_state=0)
frame = pd.DataFrame(X, columns=["x1", "x2"])
frame["y"] = y
session = (Session.ingest(frame)
    .set_roles({"x1": "feature", "x2": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0))

from buildml.core.errors import LeakageError

session = (
    Session.ingest(frame)
    .set_roles({"x1": "feature", "x2": "feature", "y": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .scale(method="standard")
)

try:
    session.automl.run(n_trials=6, cv=3)
except LeakageError as exc:
    print(exc)
```

Prefer ingest → roles → split → `session.automl.run(include_recipe_search=True)`
on data without Session-global fitted preprocessing. `allow_session_global_preprocess=True` is a known-biased
override.

Fold-local recipe strategies refit on fold-train during CV ranking. The
final refit fits the winning recipe on full train and stores a sklearn
`Pipeline` when preprocess is non-empty.

## Catalogs and budgets

Default classification families: `logistic`, `random_forest`,
`gradient_boosting`, `knn`, `decision_tree`.

Default regression families: `ridge`, `lasso`, `random_forest`,
`gradient_boosting`, `knn`, `decision_tree`.

Recipe strategies include passthrough, impute-only, impute+scale,
one-hot/ordinal encode, select, and combinations. Cap with `n_trials`,
`time_budget`, `families=...`, and `AutoMLBudget(...)`.

When `buildml[automl-industry]` is installed, native search can include
LightGBM, XGBoost, and CatBoost (`include_industry_families=True`).

`include_ensembles=True` scores voting and/or stacking of diverse top
families under a shared recipe. That is not a substitute for
`session.ensemble.fit_stacking` when you want CV OOF meta features.

## Bundle

```python
import pandas as pd
from sklearn.datasets import make_classification
from buildml import Session

X, y = make_classification(n_samples=160, n_features=2, n_informative=2,
                           n_redundant=0, random_state=0)
frame = pd.DataFrame(X, columns=["x1", "x2"])
frame["y"] = y
session = (Session.ingest(frame)
    .set_roles({"x1": "feature", "x2": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0))

result = session.automl.run(n_trials=12, cv=3, selection="cv", random_state=0)
board = result.leaderboard()
print(board.head())

session.automl.run(n_trials=10, cv=3, random_state=0)
session.automl.save_bundle("artifacts/automl_bundle")
session.save_pipeline("artifacts/automl_pipeline", evaluate_partition="test")
```

`buildml.automl_bundle.v1` stores the AutoMLPlan and FitResult contract,
not the dataset. `checkpoint_load` does not restore the AutoMLPlan.

## What usually goes wrong

Native search accepts reusable splitter objects and iterables of positional
train/evaluation index pairs. A one-shot iterable is materialized once so every
candidate, including ensembles, sees the same supplied folds. This stores its
indices in memory. Custom splitters retain control of their `split` method;
use a fixed random seed when repeated calls must produce identical folds.

In result and bundle configuration, `cv` and `outer_cv` preserve integer requests.
For custom inputs they are `null`; `extras.cv_splitter` and
`extras.outer_cv_splitter` record the supplied type, and `extras.cv_strategy`
records the requested strategy. These fields describe configuration, not an
observed fold count or a complete replay specification. Keep the custom fold
definition separately to reproduce a search. Nested inner indices must be valid
within every outer-training population; full-population indices do not become
valid inner indices automatically.

- Session-global prep without the allow flag: `LeakageError`.
- `selection='validation'` without a validation partition: `ValidationError`.
- Treating train-CV ranks as final generalization.
- Claiming NAS or causality from this API.
- Industry adapters do not support nested CV or fold-local recipes.
