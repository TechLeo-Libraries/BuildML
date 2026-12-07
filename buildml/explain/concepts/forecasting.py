# ruff: noqa: E501
"""Forecasting concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

FORECASTING_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="forecast-temporal-leakage",
            title="Temporal leakage in forecasting",
            summary="Shuffled splits and future-into-past features invent optimistic forecast scores; forecasting APIs require chronological order.",
            definition=(
                "Temporal leakage occurs when information from a later clock time "
                "influences training features, model selection, or evaluation labels "
                "for an earlier decision time."
            ),
            intuition=(
                "If tomorrow's sales help you 'predict' today's sales in the training "
                "table, the exam was graded with the answer key."
            ),
            formal_idea=(
                "For ordered times t1 < t2 < … < tn, features for predicting y(ti) may "
                "use only information available at times ≤ ti (or < ti for strict "
                "causal lags). Random row splits violate that filtration."
            ),
            why_it_matters=(
                "Shuffled holdouts systematically overstate forecast skill.",
                "Production clocks never shuffle the future into the past.",
            ),
            how_buildml_uses=(
                "session.forecast.fit refuses random/stratified/group SplitPlan kinds.",
                "time_split (or chronological inject_split) is required; partition order is checked.",
                "Lag features at time t use only y[t-lag].",
            ),
            interpretation_rules=(
                "Always report the split kind beside forecast metrics.",
                "Prefer time_split for any operational claim.",
            ),
            assumptions=(
                "A parseable time-role column exists.",
                "Partitions are disjoint in clock time (train ends before holdout).",
            ),
            failure_modes=(
                "Using Session.split then session.forecast.fit.",
                "Building lags with centered windows that peek ahead.",
            ),
            anti_patterns=(
                "Random K-fold CV on a single series for the primary forecast claim.",
            ),
            worked_example_pattern=(
                "Predict next day's demand at midnight. Join a promotion schedule published in "
                "advance and review whether actual next-day sales appeared in any rolling "
                "feature.",
                "Future realized sales would let an earlier forecast use information it could not "
                "have had. A chronological holdout makes this easier to spot.",
                "Check every feature's availability at the forecast origin and recompute windows "
                "from past rows before scoring later data.",
            ),
            related_concepts=("leakage-boundary", "evaluation-partitions", "forecast-lag-features"),
        ),
        _note(
            key="forecast-lag-features",
            title="Lag / window features for classical forecasting",
            summary="Tabularize recent target history into supervised rows so sklearn models can forecast without a sequence neural net.",
            definition=(
                "Lag features are columns y(t-1), y(t-2), … used as inputs to predict "
                "y(t). Window aggregates are summaries of recent history. Together they "
                "turn a series into a supervised table under a strict past-only rule."
            ),
            intuition=(
                "You are teaching a regressor to answer: given the last week of values, "
                "what happens next?"
            ),
            formal_idea=(
                "Given lags L={l1,…,lk}, the supervised row for time t is "
                "x_t = (y_{t-l1},…,y_{t-lk}[, exog_t]) with label y_t, for t large enough "
                "that all lags exist."
            ),
            why_it_matters=(
                "Enables strong classical baselines with core sklearn.",
                "Makes leakage rules explicit at feature construction time.",
            ),
            how_buildml_uses=(
                "lag_ridge and lag_hgb build train-only lag matrices.",
                "session.forecast.generate recurses: predictions may feed later lags.",
                "rolling_one_step eval appends holdout actuals after each prediction.",
            ),
            interpretation_rules=(
                "n_fit_rows < n_train_rows when early rows lack full lag history.",
                "Recursive multi-step error compounds; compare to rolling one-step.",
            ),
            assumptions=(
                "Series is regularly enough sampled for fixed integer lags to be meaningful.",
                "Target is numeric.",
            ),
            failure_modes=(
                "Too few train rows relative to max(lags).",
                "Irregular sampling treated as fixed-lag without resampling.",
            ),
            anti_patterns=(
                "Calling lag_hgb a 'sequence model' or Transformer forecaster.",
            ),
            worked_example_pattern=(
                "A shop sold 12, 15 and 18 units over the last three days. Build the next day's "
                "features before observing its target.",
                "Lag 1 is 18, lag 2 is 15, and the three-day mean is 15. Including the next day's "
                "sale in those values would change the experiment.",
                "Confirm the lag order on a hand-checked row. Then choose the window lengths on "
                "chronological validation data.",
            ),
            related_concepts=("forecast-horizon-generate", "forecast-temporal-leakage"),
        ),
        _note(
            key="forecast-classical-ets-arima",
            title="ETS / ARIMA / SARIMAX industry paths (buildml[timeseries])",
            summary="Statsmodels Holt-Winters and ARIMA-family models fit univariate history; exog only on arima/sarimax/lag paths.",
            definition=(
                "ETS (Exponential Smoothing) captures level/trend/seasonality in the target "
                "series alone. ARIMA/SARIMAX model autoregressive integrated moving-average "
                "structure; SARIMAX adds seasonal orders and optional contemporaneous exog. "
                "auto_arima here is a lightweight in-tree AIC grid: not pmdarima."
            ),
            intuition=(
                "ETS smooths the past forward; ARIMA learns how today relates to recent "
                "errors and levels. Neither uses promo calendars unless you pick "
                "sarimax/lag models with exog_columns."
            ),
            formal_idea=(
                "ETS: level + optional trend + seasonal components with additive errors. "
                "SARIMAX: φ(B)Φ(B^s)(1-B)^d(1-B^s)^D y_t = θ(B)Θ(B^s)ε_t + βX_t."
            ),
            why_it_matters=(
                "Default method='auto' selects ETS when statsmodels is installed.",
                "exog_columns with ETS/Prophet/N-BEATS/auto_arima is refused at fit time.",
            ),
            how_buildml_uses=(
                "session.forecast.fit(method='ets'|'arima'|'auto_arima'|'sarimax').",
                "Prophet/N-BEATS require separate extras; synthetic calendar ds disclosed.",
            ),
            interpretation_rules=(
                "Read plan.backend, method, disclosures, and univariate flag.",
            ),
            assumptions=("time_split in place; seasonal_period meaningful when seasonal.",),
            failure_modes=("Short train for seasonal ETS; expecting exog on univariate methods.",),
            anti_patterns=("Labeling auto_arima as full pmdarima without reading warnings.",),
            worked_example_pattern=(
                "Forecast weekly orders with a visible seasonal cycle. Compare a seasonal "
                "smoothing model with a seasonal ARIMA-style model and a same-week baseline.",
                "One model may describe seasonal movement well in train and still miss peaks in "
                "future windows. In-sample fit and future error answer different questions.",
                "Score all candidates from the same origins and horizons. Check stability across "
                "seasons before choosing by validation error.",
            ),
            related_concepts=("forecast-temporal-leakage", "forecast-univariate-vs-exog"),
        ),
        _note(
            key="forecast-univariate-vs-exog",
            title="Univariate vs exogenous forecasting",
            summary="Default path is univariate (target history only); optional numeric exog columns require known future values for horizon generate.",
            definition=(
                "Univariate forecasting uses only the target's own history. Exogenous "
                "(exog) forecasting adds external drivers known at prediction time."
            ),
            intuition=(
                "Temperature next week may help predict ice-cream sales: but only if "
                "you actually have a next-week temperature forecast to feed the model."
            ),
            formal_idea=(
                "Univariate: ŷ(t+h) = f(y≤t). With exog: ŷ(t+h) = f(y≤t, x_{t+h}) when "
                "x is available; otherwise generation is under-specified."
            ),
            why_it_matters=(
                "Silent exog assumptions create undeployable generate paths.",
                "This path fits a univariate target; it does not jointly model multiple target series.",
            ),
            how_buildml_uses=(
                "exog_columns empty ⇒ univariate disclosures on the plan.",
                "session.forecast.generate requires future_exog when exog_columns are set.",
                "session.forecast.evaluate may use holdout exog at each scored timestamp.",
            ),
            interpretation_rules=(
                "Read plan.univariate before interpreting generate failures.",
                "Document who supplies future exog in production.",
            ),
            assumptions=(
                "Exog columns are numeric and non-null after prep.",
                "Holdout exog used in eval is honestly available at that clock time.",
            ),
            failure_modes=(
                "Fitting with exog then generating without future_exog.",
                "Using target-derived columns as 'exog' that leak the label.",
            ),
            anti_patterns=(
                "Claiming multivariate econometric identification from lag_ridge + exog.",
            ),
            worked_example_pattern=(
                "Build a demand forecast with past demand as a baseline, then add next week's "
                "published promotion schedule.",
                "The schedule is known at the forecast origin. An observed future temperature, by "
                "contrast, would give the model information unavailable then.",
                "Test future rows with the covariates that will actually be supplied. Compare the "
                "added inputs with the univariate baseline at the same horizons.",
            ),
            related_concepts=("forecast-lag-features", "forecast-horizon-generate"),
        ),
        _note(
            key="forecast-horizon-generate",
            title="Horizon generation (recursive multi-step)",
            summary="H-step generate frezes the plan and recursively predicts ahead; it is not the same protocol as rolling one-step evaluation.",
            definition=(
                "Horizon generation produces ŷ(t+1),…,ŷ(t+H) from a fixed origin without "
                "observing intermediate actuals. Recursive strategies feed predictions "
                "into subsequent lag features."
            ),
            intuition=(
                "You leave the dock with only today's instruments and narrate the next "
                "H days: each day your story depends on yesterday's story."
            ),
            formal_idea=(
                "Let ĥ0 be history at origin. For h=1..H: ŷ_h = f(ĥ_{h-1}[, x_h]); "
                "ĥ_h = ĥ_{h-1} ∪ {ŷ_h}."
            ),
            why_it_matters=(
                "Operational planning needs H-step paths.",
                "Error compounds; do not equate with one-step skill.",
            ),
            how_buildml_uses=(
                "session.forecast.generate implements recursive generate.",
                "session.forecast.evaluate(strategy='origin') scores that protocol on holdout length.",
                "Baselines (naive/seasonal/drift/mean) remain available for reference.",
            ),
            interpretation_rules=(
                "Name origin and horizon beside every generated path.",
                "Compare origin vs rolling_one_step metrics.",
            ),
            assumptions=("History length ≥ max(lags) at the chosen origin.",),
            failure_modes=(
                "Short history at validation_end/test_end origins.",
                "Missing future_exog for exog plans.",
            ),
            anti_patterns=(
                "Publishing only generate plots without holdout metrics.",
            ),
            worked_example_pattern=(
                "Generate three steps from the last observed value of 10. For a simple recursive "
                "model that adds 2 to its latest input, feed each prediction into the next step.",
                "The fixed-origin path is 12, 14 and 16. If step one actually turns out to be 8, "
                "it had no role in generating that path.",
                "Use the fixed-origin path when the whole horizon is needed upfront. Select and "
                "measure a separate rolling update policy if actuals will arrive between "
                "predictions.",
            ),
            related_concepts=("forecast-eval-protocols", "forecast-lag-features"),
        ),
        _note(
            key="forecast-eval-protocols",
            title="Rolling one-step vs origin evaluation",
            summary="Rolling one-step uses prior actuals as history; origin scores a fixed recursive multi-step path: report which protocol you used.",
            definition=(
                "Rolling one-step evaluation predicts each holdout point using all prior "
                "actuals, then appends the actual. Origin evaluation freezes history at "
                "the prior partition end and scores a recursive H-step path."
            ),
            intuition=(
                "Rolling is 'tomorrow's forecast with today's truth already known for "
                "yesterday'. Origin is 'forecast the whole exam week on Monday morning'."
            ),
            formal_idea=(
                "Rolling: ŷ_i = f(history ∪ actuals_<i). Origin: "
                "(ŷ_1..ŷ_n) = generate(history, n) vs actuals."
            ),
            why_it_matters=(
                "Protocols answer different operational questions.",
                "Mixing them silently makes model comparisons meaningless.",
            ),
            how_buildml_uses=(
                "session.forecast.evaluate(strategy='rolling_one_step'|'origin').",
                "Metrics always carry strategy and partition in the result.",
            ),
            interpretation_rules=(
                "Default claims should name the strategy.",
                "Large origin−rolling gaps often mean weak multi-step recursion.",
            ),
            assumptions=("Holdout partition is non-empty and chronological.",),
            failure_modes=("Scoring train as if it were holdout.",),
            anti_patterns=(
                "Cherry-picking the friendlier protocol without disclosure.",
            ),
            worked_example_pattern=(
                "Forecast Monday through Wednesday on Sunday, then run a second evaluation that "
                "updates the history each evening.",
                "On Tuesday, the rolling run can use Monday's actual. The Sunday-origin run must "
                "use the path it generated from Sunday's available data.",
                "Choose the protocol that matches how often users receive an updated forecast. "
                "Report which origin, horizon, and history each metric used.",
            ),
            related_concepts=("forecast-horizon-generate", "forecast-metric-limits"),
        ),
        _note(
            key="forecast-metric-limits",
            title="Forecast metric limitations (MAE/RMSE/MAPE)",
            summary="MAE and RMSE are primary; MAPE is scale-sensitive and unstable near zero: disclosed, not a universal accuracy.",
            definition=(
                "MAE is mean absolute error, RMSE is root mean squared error, and MAPE "
                "is mean absolute percentage error. None certify causal correctness or "
                "business value alone."
            ),
            intuition=(
                "Dividing by a small observed value can make even a small miss look large in percentage terms."
            ),
            formal_idea=(
                "MAE = mean(|ŷ−y|), RMSE = sqrt(mean((ŷ−y)^2)), "
                "MAPE = 100·mean(|ŷ−y|/|y|) on |y|>ε."
            ),
            why_it_matters=(
                "Metric choice changes model ranking.",
                "MAPE-only dashboards mislead on intermittent or near-zero series.",
            ),
            how_buildml_uses=(
                "session.forecast.evaluate reports mae, rmse, mape with disclosures.",
                "MAPE may be NaN when all |actual|≈0.",
            ),
            interpretation_rules=(
                "Lead with MAE/RMSE; treat MAPE as secondary.",
                "Compare against naive/seasonal_naive on the same protocol.",
            ),
            assumptions=("Errors are computed on the named partition and strategy.",),
            failure_modes=("Publishing MAPE without units or zero-actual warnings.",),
            anti_patterns=("Calling MAPE 'accuracy percent' without caveats.",),
            worked_example_pattern=(
                "Three prediction errors have magnitudes of 1, 1, and 7 units. Calculate both "
                "common absolute-scale summaries.",
                "MAE is 3 units. RMSE is √17, about 4.12 units, because squaring emphasizes the "
                "largest error.",
                "Choose a metric that reflects the cost of a large miss. Check near-zero actuals "
                "before using a percentage metric.",
            ),
            related_concepts=("forecast-eval-protocols", "evaluation-partitions"),
        ),
        _note(
            key="forecast-bundle-boundary",
            title="Forecast bundle vs Session checkpoint",
            summary="buildml.forecast_bundle.v1 stores ForecastPlan weights/contract; Session checkpoints store data/roles/splits/history: they are not interchangeable.",
            definition=(
                "A forecast bundle persists a train-fitted ForecastPlan (baseline or lag "
                "estimator + lag/exog contract + disclosures). A Session checkpoint "
                "persists workflow state without embedding the forecaster."
            ),
            intuition=(
                "Load the fitted forecasting plan and restore the appropriate data history for the requested origin."
            ),
            formal_idea=(
                "A forecast bundle with format buildml.forecast_bundle.v1 includes meta.json "
                "and forecast_plan.joblib. Restore the ForecastPlan from that bundle."
            ),
            why_it_matters=(
                "Operators otherwise expect checkpoint_load to restore forecasts.",
                "Domain bundles stay complementary to Torch/RAG/classical pipelines.",
            ),
            how_buildml_uses=(
                "session.forecast.save_bundle / session.forecast.load_bundle.",
                "CHECKPOINT_BOUNDARY disclosure on meta.json.",
            ),
            interpretation_rules=(
                "Reload data/splits separately before session.forecast.evaluate claims.",
            ),
            assumptions=("joblib can serialize the sklearn estimator when present.",),
            failure_modes=("Wrong format tag; incomplete directory.",),
            anti_patterns=(
                "Calling a forecast bundle a digital-twin state snapshot.",
            ),
            worked_example_pattern=(
                "Save a forecaster that expects seven demand lags and a promotion flag. Compare a "
                "short horizon generated before and after reload using identical history and "
                "future flags.",
                "Matching values check both the fitted model and the input recipe. Changing the "
                "history cutoff would also change the meaning of the comparison.",
                "Save the origin, column order, and time frequency alongside the bundle so the "
                "next run starts from the intended history.",
            ),
            related_concepts=("forecast-temporal-leakage", "leakage-boundary"),
        ),
    )
}
