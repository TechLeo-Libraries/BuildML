# Leakage, recipes, and cross-validation

```bash
pip install buildml
```

Split the data before fitting preprocessing. Learn medians, vocabularies,
and scaling parameters from the training rows, then apply them to the
holdouts. That keeps validation and test rows out of fitting.

Cross-validation needs the same separation inside each fold. If you call
`session.impute()` on the whole training partition before `cv_score`,
each fold's evaluation rows help set the imputation values. That can
bias the cross-validation score.

`PreprocessRecipe` describes the steps to fit inside each fold. With
`cv_score`, `grid_search`, `randomized_search`,
`optuna_search`, `evolutionary_search`, and `nested_cv_score`, BuildML
refits those steps on each fold's training rows and applies the frozen
fold plans to that fold's eval rows.

If Session-global `impute` / `encode` / `scale` / `handle_outliers` /
`select_features` (or Session-global dates, text, or reduce) already ran
on the full train partition, CV and search refuse **even when you pass a
recipe**. The recipe sees the already-transformed frame. It cannot
rebuild from raw cells.

Related: [concepts](../docs/concepts.rst),
[classical quickstart](quickstart-classical.md),
[diagnostics and search](classical-diagnostics-search.md).
Runnable example: [`examples/leakage_cv_recipe.py`](../examples/leakage_cv_recipe.py).

Integer fold counts, including NumPy integer scalars, use the requested
`cv_strategy` and role-based `auto` resolution. The same rule applies to both
loops of nested CV. Check the result's strategy fields when interpreting scores:
group folds keep subjects apart, while time folds score later observations.
Booleans, float counts and malformed splitter controls raise `ValidationError`.
Explicit sklearn splitters retain their own folding behavior; `cv=None` retains
sklearn's default splitter behavior.

Randomized search requires a positive integer `n_iter`; Optuna requires a positive
integer `n_trials`. NumPy integers are accepted, and booleans, floats and text are
refused before optimization. Nested search validates the budget used by its
selected method. Budget validation happens before creating or advancing an
Optuna study. User-supplied callable search spaces can still fail during an
otherwise valid trial. Audit records retain integer counts and the used budget.

For `encode='infrequent'`, `min_frequency` accepts a positive integer count or
a finite real proportion strictly between zero and one. NumPy scalars follow
the same rule; booleans and text are refused. Counts exactly at the threshold
keep their own indicator. Session encoding and fold-local recipes both learn
rarity and vocabulary from their training rows. Replay pools those fitted rare
labels; ordinary unseen labels produce all-zero indicators.

The internal bucket name is `__infrequent__`. If a real category with that name
would keep its own indicator while other labels are pooled, fitting refuses the
ambiguous merge. Replay also refuses an unseen literal of that name when the
column has a bucket. Rename that raw value before fitting or replay, including
with an older saved pipeline. A literal already fitted as rare still pools
normally, and a column without pooling keeps the literal as an ordinary category.

Encoding output names must be unique and cannot replace retained columns in any
role. For example, one-hot encoding `city='London'` creates `city_London`; an
existing `city_London` column makes that request ambiguous. Target encoding
similarly creates `city_target`. Underscores in different column/category pairs
can also produce the same output name. Rename the conflicting input columns or
category labels, then refit the encoder and model together. Session encoding,
fold-local recipes and frozen replay raise `ValidationError` for these cases,
including extra score-time columns and duplicate names in an older plan.
Removed source names can be reused when the final outputs remain distinct;
ordinal encoding continues to replace its own source columns.

Session target encoding computes each training fold's category means, smoothing
prior and unseen-category fallback from that fold's fitting labels only. With
fold membership fixed, the labels of rows held out by that fold cannot influence
those rows' encoded features. Holdout and frozen score-time maps use the full training population.
The earlier Session implementation used a full-training smoothing prior inside
OOF folds, allowing held-out labels to affect their own features. Refit the
encoder and estimator together to adopt the corrected training values.

Target encoding requires an integer `n_folds >= 2` and at least two training
rows; NumPy integer counts are accepted. Both Session `smoothing` and recipe
`target_smoothing` require finite non-negative real values, including NumPy
reals. Booleans, text and non-finite weights raise `ValidationError`. These
controls are ignored by other encoding methods. Continue to use fold-local
recipes for model selection and independent data for calibration.

## What a recipe can and cannot do

Fold-local order, when those steps are set, is:

dates → text → outliers → impute → encode → binning → scale → reduce → select

For `reduce='pca'`, `reduce_n_components` accepts a positive integer count
(capped by training rows and feature count), a variance fraction in `(0, 1]`,
or `None` for all available components. A fraction of `1.0` also retains all
components. NumPy integer and real scalar controls are supported; booleans and
string controls are refused. PCA requires finite real values at fit and replay;
impute missing values first. Component names from `reduce_prefix` must not collide
with retained columns. Names of source columns removed by `reduce_drop_input=True`
may be reused for the components that replace them.

The `buildml.preprocess.fold.transform_fold_features` helper also accepts fitted
sklearn transformers. Sparse outputs remain sparse in the returned Pandas frame;
feature names come from `get_feature_names_out` when available and otherwise use
positional labels. Output rows must preserve the input index and order, and
feature names must be unique. Incompatible shapes, row changes and ambiguous
names raise `ValidationError` before downstream model fitting.

Outliers inside a recipe may `detect` or `cap`. **Drop** is refused:
dropping rows would rewrite fold membership.

Calendar, text and binning output names must be unique and cannot replace
retained input columns, including extra replay columns. For example,
`when_year`, `review__red` and `x_bin` may already belong to the incoming data.
Ambiguous requests raise `ValidationError` during fitting or frozen replay.
Rename conflicting columns and refit the preprocessor and estimator together;
older saved pipelines follow the same replay checks. Date expansion also
protects source columns needed to compute other calendar parts.

Fold-local binning requires an integer `n_bins >= 2`; NumPy integers are
accepted, while booleans, fractions, strings and non-finite counts are refused.
All source values are read before bin outputs are assembled, so binning both
`x` and `x_bin` can safely produce `x_bin` and `x_bin_bin`. Ordinal scaling
follows each original source. Missing observations remain missing in ordinal
codes and every one-hot indicator. Use recipe imputation, which runs before
binning, when the downstream estimator requires complete numeric inputs.

These stay Session-global and are never fold-local:

- `resample` (it rewrites train rows)
- `apply_custom_transform`
- Session `text_features` / `reduce_dimensions` / `extract_dates` /
  `bin` unless the same work is expressed on the recipe

`allow_session_global_preprocess=True` is an override for a known-biased
baseline. The score stays leakage-biased. Re-ingest (or
`checkpoint_load` a frame saved before fitted preprocessing) before fold-local evaluation.

## Good: recipe on clean data

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session
from buildml.preprocess import PreprocessRecipe

frame = pd.DataFrame(
    {
        "age": [21, None, 35, 40, 29, 33, 52, 47, 31, 44, 38, 27],
        "income": [40, 55, 60, 80, 50, 70, 90, 65, 48, 88, 61, 72],
        "city": ["A", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B", "A"],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "age": "feature",
            "income": "feature",
            "city": "feature",
            "approved": "target",
        }
    )
    .split(test_size=0.25, stratify=True, random_state=42)
)

# Do not call session.impute() / encode() / scale() before this.
recipe = PreprocessRecipe(impute="median", encode="onehot", scale="standard")
cv = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=recipe,
)
print(cv.mean_metrics[cv.scoring_metric], "±", cv.std_metrics[cv.scoring_metric])
```

Folds are cut from **train only**. Session test is not scored here. After
you pick a setup, prepare and fit once on full train, then evaluate test
once.

`cv_strategy="auto"` reads roles and picks a splitter. Use `"group"` or
`"stratified_group"` after a `group` role, `"time"` after a `time` role,
`"stratified"` when class mix must hold in every fold. The wrong
strategy recreates the leak the split was meant to stop. Group CV
without a `group` role fails clearly.

## Bad: Session-global prep, then CV

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session
from buildml.preprocess import PreprocessRecipe

frame = pd.DataFrame(
    {
        "age": [21, None, 35, 40, 29, 33, 52, 47, 31, 44, 38, 27],
        "income": [40, 55, 60, 80, 50, 70, 90, 65, 48, 88, 61, 72],
        "city": ["A", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B", "A"],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "age": "feature",
            "income": "feature",
            "city": "feature",
            "approved": "target",
        }
    )
    .split(test_size=0.25, stratify=True, random_state=42)
)

# Do not call session.impute() / encode() / scale() before this.
recipe = PreprocessRecipe(impute="median", encode="onehot", scale="standard")
cv = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=recipe,
)
print(cv.mean_metrics[cv.scoring_metric], "±", cv.std_metrics[cv.scoring_metric])

session.impute(strategy="median")
session.scale(method="standard")

# LeakageError: Session-global fitted preprocessing has already transformed this frame.
try:
    session.cv_score(
        LogisticRegression(max_iter=500),
        cv=4,
        preprocess=PreprocessRecipe(impute="median", scale="standard"),
    )
except Exception as exc:
    print(type(exc).__name__, exc)

# This override permits preprocessing leakage; its scores are biased.
biased = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=PreprocessRecipe(impute="median", scale="standard"),
    allow_session_global_preprocess=True,
)
print("biased override:", biased.mean_metrics)
```

## Nested CV with preprocessing parameters

`grid_search` reports the selected configuration's inner score. Using that
score as the final estimate introduces selection bias. Nested CV evaluates
each inner search's selected configuration on outer holdout rows that were
not used in that search.

Only parameters in `SAFE_RECIPE_KNOBS` may be swept (`select_k`, `n_bins`,
`min_frequency`, `iqr_multiplier`, and the rest of that set). Strategy
enums (`impute`, `scale`, `encode`) stay on the base recipe.

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session
from buildml.preprocess import PreprocessRecipe

frame = pd.DataFrame(
    {
        "age": [21, None, 35, 40, 29, 33, 52, 47, 31, 44, 38, 27],
        "income": [40, 55, 60, 80, 50, 70, 90, 65, 48, 88, 61, 72],
        "city": ["A", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B", "A"],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "age": "feature",
            "income": "feature",
            "city": "feature",
            "approved": "target",
        }
    )
    .split(test_size=0.25, stratify=True, random_state=42)
)

# Do not call session.impute() / encode() / scale() before this.
recipe = PreprocessRecipe(impute="median", encode="onehot", scale="standard")
cv = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=recipe,
)
print(cv.mean_metrics[cv.scoring_metric], "±", cv.std_metrics[cv.scoring_metric])

from sklearn.tree import DecisionTreeClassifier

from buildml.preprocess import PreprocessRecipe, SAFE_RECIPE_KNOBS

nested = session.nested_cv_score(
    DecisionTreeClassifier(random_state=0),
    param_grid={"max_depth": [2, 4], "min_samples_leaf": [1, 5]},
    recipe_grid={"select_k": [2, 3]},
    preprocess=PreprocessRecipe(
        impute="median",
        encode="onehot",
        scale="standard",
        select="univariate",
        select_k=3,
    ),
    outer_cv=3,
    inner_cv=3,
)
print(nested.mean_metrics[nested.scoring_metric])
```

## Target encoding

`encode="target"` inside a recipe fits smoothed means on **fold-train
labels only**. Eval rows never contribute. Session-global
`session.encode(method="target")` fits on full train: fine for a final
model after the split, but can bias a later `cv_score`.

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session
from buildml.preprocess import PreprocessRecipe

frame = pd.DataFrame(
    {
        "age": [21, None, 35, 40, 29, 33, 52, 47, 31, 44, 38, 27],
        "income": [40, 55, 60, 80, 50, 70, 90, 65, 48, 88, 61, 72],
        "city": ["A", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B", "A"],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "age": "feature",
            "income": "feature",
            "city": "feature",
            "approved": "target",
        }
    )
    .split(test_size=0.25, stratify=True, random_state=42)
)

# Do not call session.impute() / encode() / scale() before this.
recipe = PreprocessRecipe(impute="median", encode="onehot", scale="standard")
cv = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=recipe,
)
print(cv.mean_metrics[cv.scoring_metric], "±", cv.std_metrics[cv.scoring_metric])

cv = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=PreprocessRecipe(impute="median", encode="target", scale="standard"),
)
```

## Weights

Assign the `weight` role to at most one column. BuildML leaves that column
out of the features and passes it to the estimator as `sample_weight`.
Choose an estimator that accepts sample weights. Use finite, nonnegative
weights with a finite, positive total for the partition you fit or score.
A row can have weight zero. In cross-validation, both the training and
evaluation sides of each fold must have a positive weight total. Check
the weights alongside the split if a fold fails this check.

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from buildml import Session

frame = pd.DataFrame({"x": range(80), "w": [1.0, 2.0] * 40, "y": [0, 1] * 40})
session = (Session.ingest(frame)
    .set_roles({"x": "feature", "w": "weight", "y": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .fit(LogisticRegression(max_iter=500), task="classification"))
print(session.evaluate(partition="test").diagnostics.get("sample_weight_column"))
```

## Outliers inside recipes

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from buildml import Session
from buildml.preprocess import PreprocessRecipe

frame = pd.DataFrame(
    {
        "age": [21, None, 35, 40, 29, 33, 52, 47, 31, 44, 38, 27],
        "income": [40, 55, 60, 80, 50, 70, 90, 65, 48, 88, 61, 72],
        "city": ["A", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B", "A"],
        "approved": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
    }
)

session = (
    Session.ingest(frame)
    .set_roles(
        {
            "age": "feature",
            "income": "feature",
            "city": "feature",
            "approved": "target",
        }
    )
    .split(test_size=0.25, stratify=True, random_state=42)
)

# Do not call session.impute() / encode() / scale() before this.
recipe = PreprocessRecipe(impute="median", encode="onehot", scale="standard")
cv = session.cv_score(
    LogisticRegression(max_iter=500),
    cv=4,
    preprocess=recipe,
)
print(cv.mean_metrics[cv.scoring_metric], "±", cv.std_metrics[cv.scoring_metric])

recipe = PreprocessRecipe(
    outliers="iqr",
    outlier_action="cap",
    impute="median",
    scale="standard",
)
```

Session-global `handle_outliers(..., action="drop")` rebuilds splits
after dropping training rows. Cross-validation on that transformed frame can still contain preprocessing leakage
without re-ingest.

## A selection workflow that separates training and evaluation

1. Ingest → roles → split (or group / time / inject).
2. `cv_score` / search / nested **before** Session-global prep, with a
   `PreprocessRecipe`.
3. `compare_models(..., partition="validation")` if you are shortlisting.
4. Prepare and fit the final estimator on full train.
5. Thresholds and calibration on validation.
6. Test once.

[Preprocess depth](preprocess-depth.md) ·
[Diagnostics and search](classical-diagnostics-search.md) ·
[Classical end-to-end](classical-end-to-end.md)
