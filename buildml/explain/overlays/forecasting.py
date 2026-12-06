# ruff: noqa: E501, F401
"""Forecasting Session operation overlays (human teaching prose)."""

from __future__ import annotations

from buildml.explain.overlays._common import (
    DATASET,
    ROLES,
    SPLIT,
    OperationKind,
    _operation,
    _p,
)
from buildml.explain.schemas import OperationSpec, Prerequisite

FORECAST_PLAN = Prerequisite(
    "forecast-plan",
    "A train-fitted ForecastPlan is attached to the Session.",
    check_hint="session.forecast.plan is not None.",
)

_OPERATIONS: tuple[OperationSpec, ...] = (
    _operation(
        "fit_forecast",
        OperationKind.MODEL,
        "Fit a forecaster on the train partition and store a ForecastPlan.",
        "Learn lag/baseline structure without using future holdout targets as features.",
        "Classical forecasting fit step.",
        (
            "Require a temporal SplitPlan (time_split or chronological inject_split).",
            "Refuse random/stratified/group splits as leakage.",
            "Order train by the time-role column; build lag features from past targets only.",
            "Fit a baseline, lag model, or an optional statistical or neural forecaster.",
        ),
        parameters=(
            _p(
                "method",
                "auto | naive | seasonal_naive | drift | mean | lag_ridge | lag_hgb | "
                "arima | auto_arima | ets | sarimax | prophet | nbeats",
                "Forecast algorithm. Check session.forecast.capability_matrix() for "
                "available backends and supported exogenous inputs.",
                "lag_ridge",
            ),
            _p("horizon", "int", "Default generate horizon stored on the plan.", 1),
            _p("lags", "list[int] | tuple[int, ...] | None", "Positive lag orders. Omit to use 1, 2, 3, and 7 for lag models."),
            _p("seasonal_period", "int | None", "Season length for seasonal_naive."),
            _p("exog_columns", "list[str] | None", "Optional numeric exogenous columns."),
            _p("target_column", "str | None", "Override; defaults to the target role."),
            _p("time_column", "str | None", "Override; defaults to the time role."),
            _p("random_state", "int | None", "RNG seed for lag models.", 0),
            _p("alpha", "float", "Ridge alpha for lag_ridge.", 1.0),
            _p("max_iter", "int", "HGB max_iter for lag_hgb.", 100),
            _p("max_depth", "int | None", "HGB max_depth for lag_hgb.", 3),
            _p("learning_rate", "float", "HGB learning_rate for lag_hgb.", 0.1),
            _p("order", "tuple[int, int, int] | None", "ARIMA or SARIMAX autoregressive, differencing, and moving-average orders (p, d, q)."),
            _p("seasonal_order", "tuple[int, int, int, int] | None", "SARIMAX seasonal orders (P, D, Q) and seasonal period s."),
            _p("nbeats_input_size", "int", "Number of past observations in the N-BEATS input window.", 24),
            _p("nbeats_horizon", "int | None", "Override the horizon used to train N-BEATS."),
        ),
        inputs=(
            "Session with target + time roles and a chronological SplitPlan.",
        ),
        outputs=("ForecastFitResult; ForecastPlan stored on the Session.",),
        prerequisites=(DATASET, ROLES, SPLIT),
        ordering=(
            "After set_roles (target + time) and time_split; optional impute for null targets/exog.",
        ),
        alternatives=(
            "Use supervised Session.fit only when rows are exchangeable: not for temporal forecasts.",
            "Compare naive / seasonal_naive baselines before claiming lag-model value.",
        ),
        rationale=(
            "Use when the goal is leakage-safe univariate (or light exogenous) forecasting with honest metrics.",
        ),
        assumptions=(
            "Clock order is meaningful; partitions are chronological.",
            "Target is numeric and non-null after prep.",
            "Exogenous columns, when used, are numeric and known at prediction time.",
        ),
        failures=(
            "Missing time role, random split, unparseable timestamps, insufficient rows for lags, null targets.",
        ),
        leakage=(
            "Shuffled splits mix future rows into train features and optimistic metrics.",
            "Building lag features with future targets is silent temporal leakage.",
        ),
        anti_patterns=(
            "Calling this a digital twin or full econometrics suite.",
            "Using Session.split(random) then session.forecast.fit.",
            "Treating MAPE near zero targets as a stable primary metric.",
        ),
        state_changes=(
            "Stores session.forecast.plan and session.forecast.fit_result; clears prior generate/eval slots.",
        ),
        result_reading=(
            "Read method, n_train_rows, n_fit_rows, lags, univariate, disclosures.",
        ),
        next_steps=(
            "session.forecast.generate and/or session.forecast.evaluate; optionally session.forecast.save_bundle.",
        ),
        concepts=(
            "forecast-temporal-leakage",
            "forecast-lag-features",
            "forecast-univariate-vs-exog",
            "leakage-boundary",
        ),
    ),
    _operation(
        "generate_forecast",
        OperationKind.TRANSFORM,
        "Generate an H-step forecast from a train-fitted ForecastPlan (no refit).",
        "Produce future values from a frozen origin using recursive one-step predictions.",
        "Forecast horizon generate step.",
        (
            "Require an attached ForecastPlan.",
            "Start from train_end (default) or later partition ends.",
            "Recursive multi-step: predictions may feed later lags.",
            "Require future_exog when the plan uses exogenous columns.",
        ),
        parameters=(
            _p("horizon", "int | None", "Steps ahead; defaults to plan.horizon."),
            _p(
                "origin",
                "train_end | validation_end | test_end",
                "History origin for generation.",
                "train_end",
            ),
            _p(
                "future_exog",
                "array | DataFrame | None",
                "Future exogenous rows when the plan is not univariate.",
            ),
        ),
        inputs=("Active ForecastPlan; optional future_exog.",),
        outputs=("ForecastGenerateResult with prediction tuple.",),
        prerequisites=(FORECAST_PLAN,),
        ordering=("After session.forecast.fit or session.forecast.load_bundle.",),
        alternatives=("session.forecast.evaluate when holdout actuals exist for scoring.",),
        rationale=("Use to materialize a horizon path for planning or inspection.",),
        assumptions=(
            "Origin history is long enough for max(lags).",
            "Future exog, when required, is honestly supplied by the caller.",
        ),
        failures=(
            "Missing plan, short history, missing future_exog for exog plans.",
        ),
        leakage=(
            "Supplying future target values as if they were history invents leakage: do not.",
        ),
        anti_patterns=(
            "Interpreting recursive multi-step accuracy as one-step skill.",
        ),
        state_changes=("Stores session.forecast.generate_result.",),
        result_reading=("Read predictions, horizon, origin, disclosures.",),
        next_steps=("session.forecast.evaluate on holdout; session.forecast.save_bundle if deploying the plan.",),
        concepts=(
            "forecast-horizon-generate",
            "forecast-lag-features",
            "forecast-univariate-vs-exog",
        ),
    ),
    _operation(
        "evaluate_forecast",
        OperationKind.DIAGNOSTIC,
        "Evaluate a train-fitted ForecastPlan on a holdout partition.",
        "Score MAE/RMSE/MAPE with rolling one-step or fixed-origin strategies.",
        "Forecast evaluation step.",
        (
            "Require an attached ForecastPlan and a holdout partition.",
            "rolling_one_step walks chronologically using prior actuals only.",
            "origin issues a fixed multi-step recursive forecast from prior end.",
            "Report MAE/RMSE/MAPE with MAPE limitations disclosed.",
        ),
        parameters=(
            _p("partition", "validation | test", "Holdout partition to score.", "test"),
            _p(
                "strategy",
                "rolling_one_step | origin",
                "Evaluation protocol.",
                "rolling_one_step",
            ),
        ),
        inputs=("Active ForecastPlan and chronological SplitPlan.",),
        outputs=("ForecastEvalResult with metrics and disclosures.",),
        prerequisites=(FORECAST_PLAN, SPLIT),
        ordering=("After session.forecast.fit; typically on validation then test.",),
        alternatives=("session.forecast.generate when you need future values without actuals.",),
        rationale=("Use to quantify holdout forecast error under an explicit protocol.",),
        assumptions=(
            "Holdout actuals exist and are numeric.",
            "Partition order remains chronological vs train.",
        ),
        failures=("Empty partition, missing plan, null holdout targets/exog.",),
        leakage=(
            "Evaluating after a shuffled split is refused at fit time; do not bypass with inject_split that mixes clocks.",
        ),
        anti_patterns=(
            "Reporting only MAPE near zero.",
            "Calling origin multi-step error 'accuracy' without naming the strategy.",
        ),
        state_changes=("Stores session.forecast.eval_result.",),
        result_reading=("Read mae/rmse/mape beside partition and strategy.",),
        next_steps=("Compare baselines; session.forecast.save_bundle for the chosen plan.",),
        concepts=(
            "forecast-eval-protocols",
            "forecast-temporal-leakage",
            "forecast-metric-limits",
        ),
    ),
    _operation(
        "save_forecast_bundle",
        OperationKind.PERSIST,
        "Persist the active ForecastPlan as buildml.forecast_bundle.v1.",
        "Write a domain bundle distinct from Session checkpoints and Torch/RAG bundles.",
        "Forecast bundle save.",
        (
            "Require an attached ForecastPlan.",
            "Write meta.json + forecast_plan.joblib.",
        ),
        parameters=(_p("path", "str | Path", "Destination directory.", required=True),),
        inputs=("Active ForecastPlan.",),
        outputs=("Bundle directory path.",),
        prerequisites=(FORECAST_PLAN,),
        ordering=("After session.forecast.fit (optionally after session.forecast.evaluate).",),
        alternatives=("checkpoint_save for workflow resume without the forecaster.",),
        rationale=("Use when the fitted forecast plan must travel independently of Session data.",),
        assumptions=("Destination is writable.",),
        failures=("Missing plan; incomplete write permissions.",),
        leakage=(
            "Persistence only: the plan is written as fitted, so a plan fitted with temporal leakage stays leaky after reload.",
        ),
        anti_patterns=(
            "Treating a forecast bundle as a Session checkpoint or digital-twin state dump.",
        ),
        state_changes=("No Session mutation beyond history.",),
        result_reading=("Confirm meta.json format == buildml.forecast_bundle.v1.",),
        next_steps=("session.forecast.load_bundle in a fresh Session with matching roles/splits.",),
        concepts=("forecast-bundle-boundary",),
    ),
    _operation(
        "load_forecast_bundle",
        OperationKind.PERSIST,
        "Load a buildml.forecast_bundle.v1 ForecastPlan into the Session.",
        "Restore a train-fitted forecast plan without refitting.",
        "Forecast bundle load.",
        (
            "Validate bundle format.",
            "Attach ForecastPlan; clear prior fit/generate/eval result slots.",
        ),
        parameters=(
            _p("path", "str | Path", "Bundle directory.", required=True),
            _p(
                "trusted",
                "bool",
                "Must be True to deserialize pickle/joblib/torch payloads (default False).",
                False,
            ),
        ),
        inputs=("forecast_bundle directory.",),
        outputs=("Session with session.forecast.plan attached.",),
        prerequisites=(DATASET,),
        ordering=("After ingest/roles/time_split for subsequent generate/evaluate.",),
        alternatives=("session.forecast.fit to train a new plan.",),
        rationale=("Use to reuse a previously fitted forecast plan.",),
        assumptions=("Bundle format matches buildml.forecast_bundle.v1.",),
        failures=("Missing files; wrong format tag.",),
        leakage=(
            "Loading fits nothing, but it does not re-validate the plan against this Session's split; a shuffled split still makes session.forecast.evaluate dishonest.",
        ),
        anti_patterns=("Loading into a shuffled-split Session and trusting session.forecast.evaluate.",),
        state_changes=("Sets session.forecast.plan; clears fit/generate/eval result caches.",),
        result_reading=("Inspect session.forecast.plan.to_dict().",),
        next_steps=("session.forecast.generate / session.forecast.evaluate.",),
        concepts=("forecast-bundle-boundary",),
    ),
)
