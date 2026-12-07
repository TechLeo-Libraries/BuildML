"""Worked Academy cases for chronological forecasting and evaluation."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

FORECAST_LESSONS = {
    "forecast-temporal-leakage": reviewed_lesson(
        question="Would this value exist when the forecast is issued?",
        meaning=(
            "Temporal leakage occurs when forecasting uses information that arrives after the forecast origin. A timestamp on a record describes when it happened. The data availability time describes when the model could actually see it.",
            "Apply the same boundary to target history, feature releases, fitted transformations and tuning decisions. A time split alone does not fix a feature that contains future information.",
        ),
        case=WorkedCase(
            "A correct time split still includes a late revision",
            "A forecast for Thursday is issued Wednesday at 18:00. The Wednesday demand figure is revised overnight, and a Thursday schedule was already approved.",
            ("Input", "Available", "Usable at issue time"),
            (
                ("Tuesday final demand", "Wednesday 08:00", "Yes"),
                ("Wednesday preliminary demand", "Wednesday 16:00", "Yes"),
                ("Wednesday revised demand", "Thursday 08:00", "No"),
                ("Thursday approved schedule", "Tuesday 15:00", "Yes"),
            ),
            "The Wednesday revised value leaks information. The Thursday schedule is valid because it was already known at the origin.",
        ),
        walkthrough=(
            (
                "Define the issuance deadline",
                "Use the Wednesday 18:00 cutoff. Keep all times in a defined timezone.",
            ),
            (
                "Choose the visible versions",
                "For each measurement take the latest version released by that deadline. Use the Wednesday preliminary value.",
            ),
            (
                "Check the forecast features",
                "The Thursday schedule is a future-date attribute with a Tuesday release. Include it if the deployed workflow really knows the approved schedule.",
            ),
        ),
        why=(
            "Backtests with revised measurements can flatter a model using numbers that production will never have on time.",
            "Removing every future-dated input can also remove valuable known schedules. Availability at issuance tells you which future-date inputs are legitimate.",
        ),
        read=(
            (
                "Check the historical record snapshot",
                "Inspect release times, revisions and any data imputed across the cutoff.",
            ),
            (
                "Check model selection timing",
                "Fit preprocessing and tuning on the permitted history for each stage. Choose candidate recipes before scoring the final test.",
            ),
        ),
        technical=(
            "An as-of join uses keys and the latest eligible availability time, rather than blindly merging by event date.",
            "Temporal evaluation must account for labels that mature after their event date. A gap can help where the training labels or model inputs would otherwise overlap with the evaluation horizon.",
        ),
        adapt=(
            (
                "Log the availability times that matter",
                "For revisions preserve past versions, and for planned inputs preserve the plan as approved at issue time.",
            ),
            (
                "Test a realistic backtest origin",
                "Compare generated features with an actual historical snapshot and verify that late revisions are excluded.",
            ),
        ),
        pitfalls=(
            (
                "Checking event dates only",
                "Use release or maturity timestamps for features and labels.",
            ),
            (
                "Using future observed covariates in a historical forecast",
                "Use features actually known at origin or document a scenario and evaluate it as such.",
            ),
        ),
        exercise=(
            "If Thursday's completed work hours appear in the warehouse on Friday, may a Wednesday forecast use them?",
            "No. It could use a Thursday work schedule already released by Wednesday, but Friday's realised hours arrive after issuance.",
        ),
        python=(
            "Apply the illustrated availability rule with a relative hour clock.",
            """released = {"Tuesday final": 8, "Wednesday preliminary": 16,
            "Wednesday revised": 32, "Thursday schedule": -9}
origin = 18
print("Eligible:", [name for name, hour in released.items() if hour <= origin])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Check the revised release against the origin",
                    "Thursday at eight is hour thirty-two on the chosen clock. It arrives after Wednesday at eighteen.",
                    "32",
                    ">",
                    "18",
                ),
            ),
        ),
    ),
    "forecast-lag-features": reviewed_lesson(
        question="Which historical values belong in a lag row for a new target date?",
        meaning=(
            "A lag feature uses the value from earlier in an ordered series. At a daily cadence, lag one refers to the previous day and lag two to two days before. The first rows have no earlier value to use.",
            "Decide how to handle missing days before shifting observations. A two-row shift in an irregular table may refer to a different elapsed time.",
        ),
        case=WorkedCase(
            "Two lags make one supervised row only after enough history exists",
            "Daily demand is 10, 14, 12 and 17 from Monday through Thursday. Build lag-one and lag-two features for a one-day-ahead training row.",
            ("Target day", "Lag one", "Lag two", "Demand"),
            (
                ("Monday", "Unavailable", "Unavailable", "10"),
                ("Tuesday", "10", "Unavailable", "14"),
                ("Wednesday", "14", "10", "12"),
                ("Thursday", "12", "14", "17"),
            ),
            "Wednesday is the first complete training row. Its inputs are Tuesday and Monday demand. Wednesday's demand belongs to the target.",
        ),
        walkthrough=(
            (
                "Sort and check the daily grid",
                "Take one series with one available observation per date.",
            ),
            (
                "Shift from earlier dates",
                "For Wednesday, use Tuesday's 14 as lag one and Monday's 10 as lag two.",
            ),
            (
                "Decide how to score several days ahead",
                "After Thursday, both lags are available for Friday. A recursive Saturday forecast would use the Friday prediction in place of its actual value, unless the actual is known under a rolling protocol.",
            ),
        ),
        why=(
            "Correct alignment turns forecasting into a supervised problem without feeding each row its own outcome.",
            "The model can depend on seasonal lags or on rapid recent changes. Lag choices should reflect when values arrive and what horizon will be scored.",
        ),
        read=(
            (
                "Inspect the first valid row",
                "Check its target date, lag dates and supporting group ID.",
            ),
            (
                "Inspect the origin for later steps",
                "Identify which lag values were observed and which are forecasts carried forward under a recursive strategy.",
            ),
        ),
        technical=(
            "Build lagged rows within each series. Fit the regression on training targets whose features obey the information boundary.",
            "Early rows are lost when their history is incomplete. Larger lag sets reduce usable sample size and may leave some short series with insufficient history.",
        ),
        adapt=(
            (
                "Use the right frequency and group boundaries",
                "Sort within each entity and decide whether to align to calendar days, business days or a different clock.",
            ),
            (
                "Choose lags on development data",
                "Compare recent and seasonal lags at the horizons that matter. Limit lags when the history is short.",
            ),
        ),
        pitfalls=(
            (
                "Shifting a stacked table across entity boundaries",
                "Create lags inside each series.",
            ),
            (
                "Feeding actual future demand to a fixed-origin recursion",
                "Use earlier predictions or choose an evaluation with documented updates.",
            ),
        ),
        exercise=(
            "Which observed values are available for a Friday one-step forecast issued after Thursday closes?",
            "Use Thursday's 17 for lag one and Wednesday's 12 for lag two, provided both figures are released by issuance.",
        ),
        python=(
            "Build daily lags and display the two complete training rows.",
            """import pandas as pd

demand = pd.Series([10, 14, 12, 17], index=["Mon", "Tue", "Wed", "Thu"])
rows = pd.DataFrame({"lag1": demand.shift(1), "lag2": demand.shift(2), "target": demand})
for day, values in rows.dropna().astype(int).iterrows():
    print(day, values.to_list())""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Date of Wednesday's second lag",
                    "Wednesday uses the observation from two days earlier for its second lag.",
                    "3",
                    "−",
                    "2",
                    "=",
                    "1",
                ),
            ),
        ),
    ),
    "forecast-horizon-generate": reviewed_lesson(
        question="Which date and history define the first generated forecast?",
        meaning=(
            "The origin is the point in the observed series where you issue the forecast. The horizon is the number of steps generated after that origin. A fitted plan can sometimes score at different named origins using the history permitted by the selected method.",
            "A later origin can legitimately change a forecast because more observations are available. It does not imply the estimator was refitted.",
        ),
        case=WorkedCase(
            "Moving the origin changes a last-value prediction",
            "Four training dates end on January 4 with demand 13. Validation ends January 6 with demand 21. Generate two days from each origin using a last-value model.",
            ("Origin", "Latest observed value", "Forecast dates", "Predictions"),
            (
                ("Training end", "13", "January 5 and 6", "13, 13"),
                ("Validation end", "21", "January 7 and 8", "21, 21"),
            ),
            "Both forecasts use the same method. Dates and predictions change because the later origin includes more observed history.",
        ),
        walkthrough=(
            (
                "Pick the origin for the decision",
                "Use training end to issue the earlier forecast. Use validation end for a later decision after the validation observations have arrived.",
            ),
            (
                "Generate the horizon",
                "Two daily steps after January 4 are January 5 and 6. The last known demand at training end is repeated for both steps.",
            ),
            (
                "Keep origin and evaluation distinct",
                "A forecast generated after validation cannot serve as an original forecast for validation dates. To evaluate January 5 and 6, use the earlier forecast.",
            ),
        ),
        why=(
            "A plausible list of predictions is unusable if it is shifted to the wrong calendar dates or issued with data from after the decision.",
            "The distinction is especially important when an updated baseline looks strong because it has already seen observations unavailable to the original forecast.",
        ),
        read=(
            (
                "Check dates, frequency and origin",
                "Confirm the last input timestamp and the first forecasted timestamp.",
            ),
            (
                "Check what the method updates",
                "A baseline can read recent history. Other estimators can have method-specific rules for state, refits or future inputs.",
            ),
        ),
        technical=(
            "A forecast can use a frozen fitted recipe together with updated history. BuildML names the supported partition ends and discloses which origin and horizon were used.",
            "BuildML returns predictions by horizon step and may leave timestamps empty. Attach future dates using the verified origin and calendar. For exogenous methods, align the future input rows to those steps.",
        ),
        adapt=(
            (
                "Choose a genuine issuance rule",
                "Align origin, data delays and requested intervals with when the decisions are made.",
            ),
            (
                "Check one expected date by hand",
                "Verify the first horizon date and the inputs used for the first prediction before trusting the full forecast.",
            ),
        ),
        pitfalls=(
            (
                "Calling test-end output a test forecast",
                "Test-end generation forecasts after the test observations. It cannot evaluate the earlier test forecast.",
            ),
            (
                "Using a prediction beyond the allowed exogenous scenario",
                "Provide a complete known future input frame for the horizon when required.",
            ),
        ),
        exercise=(
            "If the origin is January 6 and the frequency is daily, what date is step three?",
            "January 9. It is three days after the origin.",
        ),
        python=(
            "Generate the two horizons from their documented last values.",
            """import pandas as pd

for origin, last in [("2024-01-04", 13), ("2024-01-06", 21)]:
    future = pd.date_range(origin, periods=3, freq="D")[1:]
    print(origin, future.strftime("%Y-%m-%d").tolist(), [last] * len(future))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Last step of the first two-day horizon",
                    "January four plus two days reaches January six.",
                    "4",
                    "+",
                    "2",
                    "=",
                    "6",
                ),
            ),
        ),
    ),
    "forecast-eval-protocols": reviewed_lesson(
        question="Does the forecast get to see actual values during the evaluation window?",
        meaning=(
            "Fixed-origin evaluation generates the scoring window before seeing any actuals inside it. Rolling evaluation issues new forecasts at later origins and can use observed values that have become available by then.",
            "The protocols answer questions about different operational schedules. Match the update interval to the deployment workflow and use the same rules for every model.",
        ),
        case=WorkedCase(
            "A daily update improves one result and worsens another",
            "Demand at the origin is 20. The next three actuals are 21, 30 and 28. Compare the last-value baseline at one fixed origin with the same rule updated after each actual.",
            ("Protocol", "Predictions", "Absolute errors", "Mean absolute error"),
            (
                ("Fixed origin", "20, 20, 20", "1, 10, 8", "6.33"),
                ("Rolling one step", "20, 21, 30", "1, 9, 2", "4.00"),
            ),
            "The rolling rule benefits from seeing the jump before predicting day three. Use the fixed-origin numbers when decisions for all three days were made together.",
        ),
        walkthrough=(
            (
                "Generate the fixed-origin comparison",
                "Copy the last known value 20 into all three forecast slots. Do not update the history after seeing the first test actual.",
            ),
            (
                "Update only when observations arrive",
                "For the rolling calculation, 21 becomes available before predicting day two, and 30 becomes available before day three.",
            ),
            (
                "Compare performance by issue schedule",
                "Average each set of absolute errors. A rolling multistep protocol would issue less frequent updates than rolling one step and answer yet another operational question.",
            ),
        ),
        why=(
            "Rolling one-step results can look better because the workflow gets more current information. A fixed-origin user needs a result measured with that schedule.",
            "An aggregate error across horizons can hide early accuracy and late drift. Record and compare distinct horizon steps where possible.",
        ),
        read=(
            (
                "Check each record's origin",
                "Trace which actual values were available before that forecast was issued.",
            ),
            (
                "Compare the same horizon across methods",
                "Use identical windows, update frequency, and metrics to compare candidates and the baseline.",
            ),
        ),
        technical=(
            "Rolling-origin evaluation can update between fixed-length blocks. Rolling one-step updates between individual predictions. Updating input history does not necessarily refit model parameters.",
            "Multi-window estimates share historical data and may have correlated errors. Report support and avoid assuming every forecast error is independent.",
        ),
        adapt=(
            (
                "Choose the update pattern first",
                "Use fixed-origin if decisions are made in advance, and model delays if observations arrive after their event dates.",
            ),
            (
                "Check for performance decay by horizon",
                "Keep separate summaries for forecast steps where the operating decision changes.",
            ),
        ),
        pitfalls=(
            (
                "Mixing fixed-origin and rolling scores in one ranking",
                "Evaluate all models under the same information schedule.",
            ),
            (
                "Refitting a model silently between forecasts",
                "Document precisely which parameters or states update.",
            ),
        ),
        exercise=(
            "If actuals arrive two days late, may day two use the first day's observation?",
            "No. The rolling protocol must respect release delay as well as event date.",
        ),
        python=(
            "Compute the two performance estimates.",
            """from statistics import mean

actual = [21, 30, 28]
for name, forecast in [("Fixed", [20, 20, 20]), ("Rolling", [20, 21, 30])]:
    print(f"{name}: {mean(abs(y - p) for y, p in zip(actual, forecast)):.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Rolling mean absolute error",
                    "One plus nine plus two, divided by three, yields four.",
                    fraction(row("1", "+", "9", "+", "2"), "3"),
                    "=",
                    "4",
                ),
            ),
        ),
    ),
    "forecast-metric-limits": reviewed_lesson(
        question="What should an error summary do when actual demand is zero?",
        meaning=(
            "A percentage error divides an absolute error by the magnitude of the observed value. It is undefined at zero and can be very large when the actual value is small.",
            "Read the package's handling of zero and near-zero values before comparing a percentage score. Report coverage of the denominator and retain an error in the original units when it is relevant.",
        ),
        case=WorkedCase(
            "Excluding zeros makes the percentage score ignore missed demand planning",
            "Demand over three periods is 0, 1 and 10. Forecasts are 2, 2 and 11. Use the BuildML denominator rule, which excludes actual magnitudes at or below one trillionth, and report the remaining support.",
            ("Actual", "Forecast", "Absolute error", "Absolute percentage error"),
            (("0", "2", "2", "Undefined"), ("1", "2", "1", "100%"), ("10", "11", "1", "10%")),
            "Mean absolute error is 1.33 units over all three. The reported percentage is 55% over two observations. It omits the largest absolute error.",
        ),
        walkthrough=(
            (
                "Calculate the unit errors",
                "The misses are two, one and one unit. Average across all three for MAE.",
            ),
            (
                "Identify defined percentages",
                "Divide by one and ten on the nonzero rows. The zero actual has no defined percentage under this rule.",
            ),
            (
                "Read the two summaries together",
                "The percentage average is driven by the small positive actual. Keep the zero-demand forecasts in a unit-based or otherwise justified metric.",
            ),
        ),
        why=(
            "A percentage metric can hide periods with no activity or exaggerate small absolute errors on low-volume periods.",
            "A metric should reflect the impact of under- and over-forecasting in the workflow. One public score often cannot answer all capacity or planning questions.",
        ),
        read=(
            (
                "Read the formula and support",
                "Check the denominator, zero handling, omitted records and aggregation weights.",
            ),
            (
                "Read volume and horizon evidence",
                "Compare unit errors and the proportion of low-volume periods, separately for series or horizons when decisions differ.",
            ),
        ),
        technical=(
            "MAE retains the outcome units. Scaled errors can help compare series only when their scaling denominators are valid and comparably computed. A constant training series can make a naive scaling denominator zero.",
            "Packages vary between masking zero actuals, flooring denominators or reporting an undefined value. Reproduce the actual policy and report the number of observations represented.",
        ),
        adapt=(
            (
                "Choose the error for the real cost",
                "Report MAE when units matter and assess bias or asymmetric error if inventory shortfalls and overages have different costs.",
            ),
            (
                "Check zero-frequency and scale before averaging",
                "Consider a segmented view for intermittent series and keep comparable denominators.",
            ),
        ),
        pitfalls=(
            (
                "Reading the undefined percentage as zero error",
                "Show the zero-demand miss in another measure.",
            ),
            (
                "Comparing percentages with different omission rules",
                "Use the same policy and disclose how many cases enter each score.",
            ),
        ),
        exercise=(
            "If the first forecast changes from 2 to 0, what changes under the example rule?",
            "MAE drops to two-thirds of a unit. The percentage score stays 55% because the zero-actual row remains outside its denominator.",
        ),
        python=(
            "Compute the unit error and the nonzero-only percentage average.",
            """from statistics import mean

pairs = [(0, 2), (1, 2), (10, 11)]
absolute = [abs(y - p) for y, p in pairs]
relative = [abs(y - p) / abs(y) for y, p in pairs if abs(y) > 1e-12]
print(f"MAE: {mean(absolute):.2f}")
print(f"MAPE on {len(relative)} nonzero actuals: {mean(relative):.0%}")""",
        ),
        worked_equations=(
            (
                equation(
                    "All-period mean absolute error",
                    "Two plus one plus one, divided by three, gives about one point three three units.",
                    fraction(row("2", "+", "1", "+", "1"), "3"),
                    "≈",
                    "1.33",
                ),
            ),
            (
                equation(
                    "Nonzero-only mean absolute percentage error",
                    "One hundred percent plus ten percent, divided by two, equals fifty-five percent.",
                    fraction(row("100%", "+", "10%"), "2"),
                    "=",
                    "55%",
                ),
            ),
        ),
    ),
}
