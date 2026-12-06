"""Worked Academy cases for forecast models, scenarios and fitted artifacts."""

from buildml.dashboard.academy_curriculum.equations import equation
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

FORECAST_MODEL_LESSONS = {
    "forecast-classical-ets-arima": reviewed_lesson(
        question="Which model structure is worth testing for this demand history?",
        meaning=(
            "Exponential smoothing models update estimates of level, trend and seasonality. ARIMA uses differencing and lagged observations or errors to represent dependence. SARIMAX can add seasonal ARIMA terms and external regressors.",
            "Start by looking at the target history and known inputs. Use chronological validation and a seasonal or last-value benchmark before preferring a more complex structure.",
        ),
        case=WorkedCase(
            "The smallest validation error beats a seasonal baseline by a narrow margin",
            "Three daily models produce forecasts for the same held-out sequence with actual demand 12, 20 and 13. Use fixed-origin predictions and compare mean absolute error.",
            ("Candidate", "Forecast", "Absolute errors", "MAE"),
            (
                ("Seasonal naive", "11, 19, 15", "1, 1, 2", "1.33"),
                ("ETS candidate", "12, 18, 14", "0, 2, 1", "1.00"),
                ("ARIMA candidate", "13, 17, 14", "1, 3, 1", "1.67"),
            ),
            "The ETS candidate has the lowest error in this window by about a third of a unit. Recheck across more origins and peak periods before selecting the workflow.",
        ),
        walkthrough=(
            (
                "Use the same horizon and available history",
                "All three candidates were issued once, using the observations available before the validation sequence.",
            ),
            (
                "Calculate the losses",
                "ETS misses by zero, two and one. Its mean loss is one. The seasonal baseline's mean is about 1.33.",
            ),
            (
                "Look for a decision-relevant improvement",
                "Compare performance on busier dates, at different forecast horizons and in additional held-out windows.",
            ),
        ),
        why=(
            "An attractive fitted chart is easy to obtain for a smooth historic series. It gives little evidence about calendar peaks beyond the training window.",
            "A strong seasonal baseline protects against taking on a complicated model without a useful improvement.",
        ),
        read=(
            (
                "Inspect parameters and supported inputs",
                "Check the actual selected method, backend, seasonal period and whether external regressors were used.",
            ),
            (
                "Read errors by horizon and phase",
                "Show the forecast origins and compare residual errors for peaks and troughs, not just an aggregate.",
            ),
        ),
        technical=(
            "BuildML's classical time-series extra provides ETS, ARIMA and SARIMAX backends. Its automatic ARIMA search evaluates a limited in-package grid. Compare selected orders and disclosed constraints when reviewing results.",
            "Seasonal models need adequate complete cycles. A fitted seasonal structure can fail after a schedule change or under an unsuitable sampling interval.",
        ),
        adapt=(
            (
                "Choose the seasonal period in observations",
                "Check the data cadence and actual recurring operating cycle. Look for more than a single repeated pattern before fitting seasonal terms.",
            ),
            (
                "Include external variables only through a supported method",
                "Specify the known future inputs for the same origins and compare with a univariate candidate.",
            ),
        ),
        pitfalls=(
            (
                "Choosing a model by in-sample loss alone",
                "Use ordered validation and retain a separate final test.",
            ),
            (
                "Assuming every classical method consumes a future calendar",
                "Check the selected backend and provide allowed future regressors only when required.",
            ),
        ),
        exercise=(
            "If the baseline forecasts 12, 19 and 14, what happens to the comparison?",
            "Its mean absolute error becomes two-thirds of a unit and beats the displayed ETS candidate in that window.",
        ),
        python=(
            "Score the three illustrative forecasts on the same holdout.",
            """from statistics import mean

actual = [12, 20, 13]
forecasts = {"Seasonal naive": [11, 19, 15], "ETS": [12, 18, 14], "ARIMA": [13, 17, 14]}
for name, forecast in forecasts.items():
    print(f"{name}: {mean(abs(y - p) for y, p in zip(actual, forecast)):.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "ETS total absolute error",
                    "Zero plus two plus one yields three error units across the three days.",
                    "0",
                    "+",
                    "2",
                    "+",
                    "1",
                    "=",
                    "3",
                ),
            ),
        ),
    ),
    "forecast-univariate-vs-exog": reviewed_lesson(
        question="Can you supply the external inputs for every day you need to forecast?",
        meaning=(
            "A univariate forecast uses the target's own history. A model with exogenous inputs also takes outside information, such as a published schedule, an approved price or a separate weather forecast.",
            "A good historical fit is useful only if these inputs will be available at issuance. If the input is uncertain, label its values as a scenario and reflect that uncertainty in how you use the forecast.",
        ),
        case=WorkedCase(
            "An approved promotion and a cancelled promotion give two distinct scenarios",
            "An illustrative fitted linear rule predicts baseline daily demand of 100 plus 15 for a planned promotion. The first future day has an approved promotion. The second could have one or be cancelled.",
            ("Future day", "Promotion scenario", "Predicted demand"),
            (
                ("Friday", "Approved and known", "115"),
                ("Saturday", "Runs", "115"),
                ("Saturday", "Cancelled", "100"),
            ),
            "The model gives conditional forecasts under each input. If Saturday's plan is unknown, report both possibilities or use a separate model that can forecast without that feature.",
        ),
        walkthrough=(
            (
                "Confirm which variable is known",
                "The Friday plan was approved before forecast issuance. The actual Saturday promotion is not fixed.",
            ),
            (
                "Supply the scenario values",
                "Set the promotional indicator to one for a promotion and zero when absent. Apply the same fitted feature definition across all dates.",
            ),
            (
                "Read forecasts conditionally",
                "The Saturday forecasts differ by 15 because the inputs differ. The fitted coefficient and the scenario do not establish the causal impact of promotions.",
            ),
        ),
        why=(
            "Forecasts can rely heavily on outside information that was easy to collect after the fact but unavailable when decisions had to be made.",
            "A scenario comparison makes input assumptions visible. It also shows what forecast changes if a schedule or supplier plan moves.",
        ),
        read=(
            (
                "Check horizon alignment and feature names",
                "Match future rows and columns to the method's expected format and every forecast step.",
            ),
            (
                "Read how uncertainty enters",
                "Distinguish a fixed approved input, produced forecast, and hypothetical scenario. Report errors under realistic input availability.",
            ),
        ),
        technical=(
            "In BuildML, supported exogenous forecast plans require future exogenous data for generation. Model forecasts are conditional on the values supplied.",
            "Historical evaluation can use observed holdout covariates under some methods. Make sure those values reflect the issue-time information your backtest is meant to test.",
        ),
        adapt=(
            (
                "Assign an owner to each external input",
                "Record its delivery time, version, allowed missingness and whether it can be known at the horizon.",
            ),
            (
                "Compare against a univariate fallback",
                "Test which design helps under actual delivery timing and forecast quality for external drivers.",
            ),
        ),
        pitfalls=(
            (
                "Using realised future weather or demand as future features",
                "Use the forecast or plan available when decisions were made.",
            ),
            (
                "Filling missing scenarios with zero without a definition",
                "State what zero means and make the input choice explicit.",
            ),
        ),
        exercise=(
            "If Saturday's input arrives after the forecast must be issued, what can you publish?",
            "Publish conditional scenario forecasts or a compatible fallback. Describe the inputs that were available at issuance.",
        ),
        python=(
            "Compute conditional forecasts for the three scenario rows.",
            """for label, promo in [("Friday approved", 1), ("Saturday runs", 1), ("Saturday cancelled", 0)]:
    print(f"{label}: {100 + 15 * promo}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Predicted demand in the promotion scenario",
                    "Baseline one hundred plus fifteen times one equals one hundred fifteen.",
                    "100",
                    "+",
                    "15",
                    "×",
                    "1",
                    "=",
                    "115",
                ),
            ),
        ),
    ),
    "forecast-bundle-boundary": reviewed_lesson(
        question="What has to match when another environment replays a fitted forecast?",
        meaning=(
            "A forecast bundle carries a fitted forecasting plan, including settings and state for its method. A Session checkpoint holds tabular workflow context such as roles and partitions. The artifacts support different restore steps.",
            "A reliable replay uses the same allowed history, cadence, origin and horizon. If the method consumes external features, also match their names, future dates and values.",
        ),
        case=WorkedCase(
            "Equal prediction values can correspond to the wrong calendar days",
            "A last-value model predicts 13 for each of two steps. The reference origin is January 4. The replay accidentally uses January 5 instead.",
            ("Replay", "Origin", "Forecast dates", "Predictions"),
            (
                ("Correct reference", "January 4", "January 5 and 6", "13, 13"),
                ("Observed mismatch", "January 5", "January 6 and 7", "13, 13"),
            ),
            "The values agree and the dates differ. A downstream system joining by date would shift demand to the wrong day. Replay validation must compare both.",
        ),
        walkthrough=(
            (
                "Save the fitted plan",
                "Use the forecast bundle operation to retain the method and fitted state. Inspect the stored frequency and feature contract.",
            ),
            (
                "Restore the required history",
                "Provide the same ordered input up to the declared origin, plus the same future exogenous data where used.",
            ),
            (
                "Compare by date and horizon step",
                "Check the requested origin first, then align the predicted steps to dates using your verified calendar. When values differ, inspect the fitted state and compatible dependencies.",
            ),
        ),
        why=(
            "A forecast sent with the wrong origin can look numerically identical and still create a scheduling failure.",
            "Saving a forecast plan helps reproduce its model, while preparing a replay checks the assumptions used by the caller.",
        ),
        read=(
            (
                "Inspect the artifact boundary",
                "Confirm that the model bundle is paired with the legitimate data workflow and its input contract.",
            ),
            (
                "Check output and date alignment",
                "Read origin, horizon, model name and warnings. If the forecast result only returns steps, attach corresponding dates from the calendar before passing it downstream.",
            ),
        ),
        technical=(
            "The bundle stores metadata and serialized fitted state. Reload only artifacts whose source you trust and keep the backend versions compatible.",
            "Restoring a fitted plan does not recreate availability of source measurements or future exogenous values. Include the scoring snapshot separately for the replay.",
        ),
        adapt=(
            (
                "Choose an acceptance forecast with known outputs",
                "Capture input and release timestamps and use a horizon with a clear expected first date.",
            ),
            (
                "Record update and transformation rules",
                "Reproduce feature preparation and leave declared input versions in the operational documentation.",
            ),
        ),
        pitfalls=(
            (
                "Comparing prediction arrays only",
                "Verify time alignment and row identities before comparing values.",
            ),
            (
                "Assuming loading restores the fitting Session",
                "Restore the dataset and chronological split as needed for the planned origin.",
            ),
        ),
        exercise=(
            "The restored plan gives identical values but starts a day later. Which part of the handoff do you inspect first?",
            "Check the selected origin, time role and cadence in the prepared history before focusing on estimator internals.",
        ),
        python=(
            "Replay a fitted naive forecast in a fresh Session using the same origin.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=20),
                      "demand": list(range(20))})
def prepared():
    return (Session.ingest(frame).set_roles({"date": "time", "demand": "target"})
            .time_split(test_size=.2))

session = prepared()
session.forecast.fit(method="naive", horizon=2)
reference = session.forecast.generate(origin="train_end", horizon=2)
with TemporaryDirectory() as directory:
    path = session.forecast.save_bundle(Path(directory) / "forecast")
    restored = prepared().forecast.load_bundle(path, trusted=True)
    replay = restored.forecast.generate(origin="train_end", horizon=2)
    print("Same predictions:", tuple(reference.predictions) == tuple(replay.predictions))
    print("Same origin:", reference.origin == replay.origin)
    origin_date = restored.partition("train")["date"].max()
    future = pd.date_range(origin_date, periods=replay.horizon + 1, freq="D")[1:]
    print("Daily calendar:", future.strftime("%Y-%m-%d").tolist())""",
        ),
    ),
}
