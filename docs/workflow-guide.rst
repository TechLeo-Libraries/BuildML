Workflow guide
==============

Use this guide to plan a tabular modeling project, from the first look
at the data to scoring new rows. Each example can run on its own.

Start by deciding what you want to predict and which rows should be
held out. If you have several rows per customer, for example, keep a
customer's rows together when evaluating how well the model works on
new customers.

1. Load and inspect the data
----------------------------

Use ``Session.ingest`` with a DataFrame or a supported path. Read
``session.ingest_report`` for detected format, estimated size,
recommended mode and engine, and warnings. Use ``dry_run=True`` or
``read_nrows`` before a large load.

If the report recommends a different engine or load mode, choose it
before ingestion. Changing the mode on an existing Session leaves
already loaded data in memory.

2. Assign and review column roles
---------------------------------

Call ``set_roles`` from what you know about the columns. Confirm one
intended target. Keep identifiers, post-outcome fields, and fields that
will not exist at scoring time out of features.

.. code-block:: python

   import pandas as pd
   from buildml import Session

   frame = pd.DataFrame({
       "customer_id": [1, 2, 3, 4],
       "event_time": pd.date_range("2026-01-01", periods=4),
       "amount": [20., 30., 40., 50.],
       "outcome": [0, 1, 0, 1],
   })
   session = Session.ingest(frame)
   session.set_roles({"customer_id": "id", "event_time": "time", "amount": "feature", "outcome": "target"})

Before splitting, write down what one row represents, when a
prediction would be made, and what counts as the outcome.

3. Define partitions
--------------------

Use random or stratified ``split`` only for exchangeable rows. Add
validation when choices will be repeated. For groups, time, or
membership decided outside BuildML, call ``group_split``,
``time_split``, or ``inject_split``.

Review the split for row counts, class counts, and duplicate records.
For a group split, check that related rows stay together. For a time
split, check that evaluation rows come after training rows.

4. Explore the training data
----------------------------

The plotting examples require ``pip install "buildml[viz]"``.

Run EDA after assigning roles. Inspect the training partition when
choosing features or transformations. Save test results for evaluating
the finished model.

.. code-block:: python

   from pathlib import Path
   from sklearn.datasets import load_breast_cancer
   from buildml import Session

   frame = load_breast_cancer(as_frame=True).frame[["mean radius", "mean texture", "target"]]
   session = Session.ingest(frame)
   session.set_roles({**{c: "feature" for c in frame if c != "target"}, "target": "target"})
   session.split(test_size=0.2, validation_size=0.2, stratify=True, random_state=42)
   Path("artifacts").mkdir(exist_ok=True)
   report = session.eda(
       partition="train",
       include_plots=True,
       max_plots=12,
       export_html="artifacts/eda_research.html",
       html_format="research",
   )
   # Live app: session.eda_app(port=8765)  # needs buildml[dashboard]

The descriptive findings use the training partition. The drift section
still compares training and test distributions and reports that scope.

Check which rows each finding covers and how many observations it uses.
An unexpected association is a reason to look at how the data was
collected before adding a feature.

5. Fit preprocessing on training data
-------------------------------------

Choose only the operations the estimator and the data need:

.. code-block:: python

   from pathlib import Path
   from sklearn.datasets import load_breast_cancer
   from buildml import Session

   frame = load_breast_cancer(as_frame=True).frame
   # A synthetic categorical column demonstrates one-hot encoding.
   frame["batch"] = ["A" if i % 2 else "B" for i in range(len(frame))]
   session = Session.ingest(frame)
   session.set_roles({**{c: "feature" for c in frame if c != "target"}, "target": "target"})
   session.split(test_size=0.2, validation_size=0.2, stratify=True, random_state=42)
   Path("artifacts").mkdir(exist_ok=True)
   session.impute(strategy="median")
   session.encode(method="onehot")
   session.scale(method="standard")

BuildML learns these plans on train and applies frozen parameters to
the other partitions. Review generated columns and stored plans. If you
export with ``to_pandas()`` and prepare outside the Session, select
``session.partition("train")`` yourself; the full exported frame
contains every partition.

For ``cv_score``, ``grid_search``, ``optuna_search``,
``evolutionary_search``, or ``nested_cv_score``, use a fold-local
``PreprocessRecipe`` on data that has **not** already been prepared on
the whole training partition. If Session-global fit-capable plans
already exist, CV and search refuse with ``LeakageError`` even if you
pass a recipe. Recipes do not rebuild from raw rows. Opt in only with
``allow_session_global_preprocess=True``, or re-ingest / checkpoint-load
data without Session-global fitted preprocessing. Resample and ``apply_custom_transform`` stay
Session-global only.

Examples of recipes, sample weights, and preprocessing restrictions are in
:doc:`leakage-cv-recipes`. Engine ingest and materialization live in
:doc:`engines-polars-duckdb`.

When you tune hyperparameters or recipe parameters such as ``select_k`` /
``n_bins``, pass ``recipe_grid`` / ``recipe_distributions`` /
``recipe_space`` into search or ``nested_cv_score``. Outer folds record
``best_params`` / ``best_recipe_knobs`` without using Session test rows.
Optuna needs ``pip install 'buildml[optuna]'``.

6. Establish a baseline and fit
-------------------------------

Fit a simple candidate before adding complexity. ``compare_models`` can
apply one prepared representation to multiple estimators. Candidates
that need different preprocessing should be compared in separately
controlled workflows.

.. code-block:: python

   from pathlib import Path
   from sklearn.datasets import load_breast_cancer
   from buildml import Session

   frame = load_breast_cancer(as_frame=True).frame
   session = Session.ingest(frame)
   session.set_roles({**{c: "feature" for c in frame if c != "target"}, "target": "target"})
   session.split(test_size=0.2, validation_size=0.2, stratify=True, random_state=42)
   Path("artifacts").mkdir(exist_ok=True)
   session.scale(method="standard")
   from sklearn.dummy import DummyClassifier
   from sklearn.linear_model import LogisticRegression

   comparison = session.compare_models(
       {
           "prevalence": DummyClassifier(strategy="prior"),
           "logistic": LogisticRegression(max_iter=500),
       },
       task="classification",
       partition="validation",
       ranking_metric="f1_macro",
   )

The ranking metric must reflect error costs. Stop when the partition is
too small, a candidate has incompatible inputs, or the score difference
is within observed variation.

When you tune with cross-validation, use ``nested_cv_score`` to assess
the full selection procedure. The inner scores in ``grid_search``
help you choose settings. The outer folds estimate performance after
that choice.

7. Evaluate the fixed choice
----------------------------

Use validation during iteration and test after model and feature
choices are fixed. Install ``buildml[viz]`` to include the plots below.

.. code-block:: python

   from pathlib import Path
   from sklearn.datasets import load_breast_cancer
   from buildml import Session

   frame = load_breast_cancer(as_frame=True).frame
   session = Session.ingest(frame)
   session.set_roles({**{c: "feature" for c in frame if c != "target"}, "target": "target"})
   session.split(test_size=0.2, validation_size=0.2, stratify=True, random_state=42)
   Path("artifacts").mkdir(exist_ok=True)
   from sklearn.linear_model import LogisticRegression
   session.impute(strategy="median")
   session.scale(method="standard")
   session.fit(LogisticRegression(max_iter=500), task="classification")
   result = session.evaluate(
       partition="test",
       include_plots=True,
       export_html="artifacts/evaluation.html",
   )

Compare the score with your baseline. For classification, inspect class
prevalence and the confusion matrix. For regression, look at the
residuals. Record the sample count and any diagnostics that were skipped
when sharing the report.

8. Diagnose decisions
---------------------

For probability decisions, inspect calibration before selecting a
threshold. Select thresholds on validation and assess the fixed policy
on test. Use permutation importance to see which inputs the fitted model
relies on. For learning curves, use folds that keep the same group or
time boundaries as your evaluation.

9. Review and export the workflow
---------------------------------

.. code-block:: python

   from pathlib import Path
   from sklearn.datasets import load_breast_cancer
   from buildml import Session

   frame = load_breast_cancer(as_frame=True).frame
   session = Session.ingest(frame)
   session.set_roles({**{c: "feature" for c in frame if c != "target"}, "target": "target"})
   session.split(test_size=0.2, validation_size=0.2, stratify=True, random_state=42)
   Path("artifacts").mkdir(exist_ok=True)
   status = session.workflow()
   before = session.explain("checkpoint_save", moment="before")
   preview = session.dry_run(["checkpoint_save"])
   summary = session.summarize_history()
   walkthrough = session.walkthrough(export_html="artifacts/workflow.html")

``workflow`` shows every cataloged operation as done, available,
blocked, or skipped. ``explain`` describes an operation in the current Session. ``learn``
provides background on operations and machine-learning terms.
``dry_run`` previews a step before you apply it. ``walkthrough`` writes the
Session's history, current status, and items to review to an HTML file.

10. Persist the right artifact
------------------------------

Use ``checkpoint_save`` for data, roles, partitions, Session history,
and optional preprocess plan objects. Use ``save_pipeline`` for fitted
plans plus the estimator and model card, or ``save_model`` for the
estimator alone. Keep evaluation context and dependency versions with
the artifacts you ship.

Score new frames with ``predict_from_pipeline`` so preprocess plans and
the estimator run in one call. Resample plans remain lineage-only at
score time. ``save_pipeline`` writes ``schema_contract.json``.
``predict_from_pipeline`` coerces compatible dtypes when safe, then
validates role-aware required columns. Older bundles without a contract
remain loadable.

After loading a checkpoint, inspect ``reattach_result`` before fitting.
If you loaded with ``data_only=True``, assign roles and split the data
again. Load model bundles only when you trust their source.
