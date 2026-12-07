"""Worked Academy lessons for diagnosing time series before forecasting."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

TIMESERIES_LESSONS = {
    "ts-decomposition": reviewed_lesson(
        question="Which part of an unusual observation remains after accounting for seasonality?",
        meaning=(
            "Decomposition allocates a series to a smooth trend, a repeating seasonal component and a remainder. In an additive decomposition the three components add to the observation in its original units.",
            "Read the remainder after checking the plausibility of the estimated trend and seasonal effects. A remainder can reveal an unexpected reading, but it does not identify its cause.",
        ),
        case=WorkedCase(
            "The largest observation has the smallest unexplained deviation",
            "A decomposition of daily demand includes a positive weekend effect and a negative weekday effect. Compare two observations with the fitted components.",
            ("Date", "Observed", "Trend", "Seasonal", "Remainder"),
            (("Saturday", "134", "110", "22", "2"), ("Tuesday", "108", "113", "−15", "10")),
            "Saturday has the larger observed demand. Tuesday is farther above the value implied by the fitted trend and seasonal pattern.",
        ),
        walkthrough=(
            (
                "Read the expected components",
                "Saturday's expected demand from trend and seasonality is 132. Tuesday's is 98.",
            ),
            (
                "Subtract to get the remainder",
                "Subtract the two expected values from their observations. The remainders are two and ten.",
            ),
            (
                "Check whether the pattern makes sense",
                "Look for a shifted holiday, an input recording issue or a seasonal period that omits a meaningful cycle. Treat the remainder as a starting point for inspection.",
            ),
        ),
        why=(
            "Raw upper-tail checks can overflag routinely busy days and miss surprises during quiet periods.",
            "Reading components together helps distinguish a sustained change in level from a recurring pattern or a single residual spike.",
        ),
        read=(
            (
                "Check cadence, period and transformation",
                "Verify how missing timestamps were handled and whether an additive representation is suitable.",
            ),
            (
                "Check residual and edge behaviour",
                "Inspect for remaining patterns and be cautious at the ends where smoothers have less surrounding data.",
            ),
        ),
        technical=(
            "STL estimates trend and seasonal components using local smoothing. Robust fitting can downweight outlying observations. Seasonal period is given in observations and depends on the sampling cadence.",
            "Centred smoothers can use later observations to describe the past. A component computed over the full series is suited to retrospective analysis and needs a causal alternative before becoming a forecast feature.",
        ),
        adapt=(
            (
                "Match the period to the actual calendar",
                "Check whether a week implies seven calendar observations or a five-day business sequence.",
            ),
            (
                "Prevent look-ahead in forecasting",
                "Design causal features or refit within the training boundary for each origin. Check irregular samples and holidays separately.",
            ),
        ),
        pitfalls=(
            (
                "Treating each positive residual as a data error",
                "Look for corroborating process evidence before removing observations.",
            ),
            (
                "Using a full-series remainder as a holdout predictor",
                "Recreate only features that would be available at the forecast origin.",
            ),
        ),
        exercise=(
            "If Tuesday's fitted seasonal effect were −5 instead of −15, what would its remainder be?",
            "Zero. The revised expected value is 113 minus five, which equals 108.",
        ),
        python=(
            "Calculate the unexplained demand in the two component rows.",
            """components = [("Saturday", 134, 110, 22), ("Tuesday", 108, 113, -15)]
for day, observed, trend, seasonal in components:
    print(f"{day}: remainder {observed - trend - seasonal}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Tuesday's remainder",
                    "One hundred eight, minus one hundred thirteen, minus minus fifteen, equals ten.",
                    "108",
                    "−",
                    "113",
                    "−",
                    "(",
                    "−15",
                    ")",
                    "=",
                    "10",
                ),
            ),
        ),
    ),
    "ts-stationarity-diagnostics": reviewed_lesson(
        question="What do unit-root and stationarity tests tell you when they disagree?",
        meaning=(
            "A stationary series has stable statistical behaviour over time under the definition being tested. The augmented Dickey–Fuller test starts from a unit-root null. The KPSS test starts from level or trend stationarity, depending on its configuration.",
            "Compare each result with its own null and the time plot. Failing to reject a null leaves it plausible under the test setup. It does not demonstrate that the null is true.",
        ),
        case=WorkedCase(
            "The tests agree on the levels but provide mixed evidence after differencing",
            "An analyst preselects a 5% screening level and level-stationary KPSS. The following p-values are illustrative. Use these results together with plots before choosing a forecast representation.",
            ("Series", "ADF p-value", "KPSS p-value", "Reading"),
            (
                (
                    "Level",
                    "0.28",
                    "0.02",
                    "ADF does not reject unit root. KPSS rejects stationarity.",
                ),
                (
                    "First difference",
                    "0.03",
                    "0.04",
                    "Both nulls rejected. Check assumptions and structure.",
                ),
            ),
            "The levels warrant investigation. Differencing changes the tests, but it does not settle the representation. Look for breaks, seasonal dependence or poorly chosen lag settings.",
        ),
        walkthrough=(
            (
                "Name both nulls",
                "ADF asks whether the series has a unit root under its model. Level KPSS asks whether it is stationary around a constant.",
            ),
            (
                "Check the level results",
                "ADF's 0.28 is above the 0.05 rule. KPSS's 0.02 rejects its null. This is a common pattern in a series with persistent changes.",
            ),
            (
                "Read the transformed results",
                "Both values fall below 0.05. Inspect the difference plot and its ACF before deciding whether further transformation is appropriate.",
            ),
        ),
        why=(
            "Differencing can help remove persistent level effects. Extra differencing can add noise and discard useful structure.",
            "Clear diagnostic wording helps readers connect a proposed transformation to the evidence instead of treating one p-value as a model choice.",
        ),
        read=(
            (
                "Check test settings",
                "Read the trend or intercept options, sample length and lag choices before comparing results.",
            ),
            (
                "Read plots at relevant lags",
                "Use ACF for correlations across lags and PACF for the additional linear association after accounting for intervening lags.",
            ),
        ),
        technical=(
            "ADF and KPSS use different null hypotheses and different sources of uncertainty. They can both reject, both fail to reject or give mutually consistent results.",
            "Power can be limited for short series. Breaks, deterministic trends, strong seasonality and lag choice can change the patterns. Compare candidate representations on ordered holdouts.",
        ),
        adapt=(
            (
                "Plot the actual sampling sequence",
                "Check missing or repeated timestamps, seasonality and known changes in how observations were collected.",
            ),
            (
                "Evaluate transformations through time",
                "Choose transformations from the training history and report held-out forecast errors by horizon.",
            ),
        ),
        pitfalls=(
            (
                "Saying a large p-value proves stationarity",
                "State which null was tested and whether evidence was sufficient to reject.",
            ),
            (
                "Repeatedly testing variants until one passes",
                "Prefer a small set of justified models and compare them at unseen origins.",
            ),
        ),
        exercise=(
            "If ADF is below 0.05 and KPSS above 0.05, what does that suggest?",
            "It is compatible with the stationarity specification being tested. Still check the plots, assumptions and forecast performance.",
        ),
        python=(
            "Use the illustrative p-values to decide which nulls are rejected.",
            """for name, adf, kpss in [("Level", .28, .02), ("First difference", .03, .04)]:
    print(f"{name}: unit root rejected {adf < .05}, stationarity rejected {kpss < .05}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Read the first-difference p-values",
                    "Both observed p-values are below the chosen five-percent screening level.",
                    "0.03",
                    "<",
                    "0.05",
                    ",",
                    "0.04",
                    "<",
                    "0.05",
                ),
            ),
        ),
    ),
    "ts-changepoint-detection": reviewed_lesson(
        question="When is a persistent level change large enough to split a history into regimes?",
        meaning=(
            "A changepoint is a position where the statistical behaviour of a series changes. A segmentation method proposes boundaries that improve the fit to distinct regimes.",
            "Every extra segment can improve in-sample fit, even when variation is noise. A penalty or minimum segment length limits how readily the algorithm adds breaks.",
        ),
        case=WorkedCase(
            "A persistent increase reduces the error enough to justify a split",
            "The observations are 9, 10, 11, 19, 20 and 21. Compare one mean for all six with a split after the third point. Use squared error and a penalty of 50 for the proposed split.",
            ("Description", "Fitted means", "Squared error", "Penalty", "Total"),
            (
                ("One segment", "15", "154", "0", "154"),
                ("Two segments", "10 and 20", "4", "50", "54"),
            ),
            "The split improves the objective from 154 to 54. It is a plausible boundary in this case. Check operational evidence before attributing the jump to a particular event.",
        ),
        walkthrough=(
            (
                "Fit the common level",
                "One mean uses all six readings and puts both regimes five units away on average. The summed squared error is 154.",
            ),
            (
                "Fit two local levels",
                "The earlier mean is ten and the later mean is twenty. Each segment contributes squared error two.",
            ),
            (
                "Apply the penalty",
                "The split's score is 54 after adding the penalty, below 154. A penalty above 150 would make the no-split candidate preferable.",
            ),
        ),
        why=(
            "A forecast estimated across two distinct operating regimes can average over a change that matters for current use.",
            "Break candidates can also guide data debugging. An instrumentation change, product rollout or schedule shift can produce a level change without a failure of the forecast model.",
        ),
        read=(
            (
                "Check segmentation settings",
                "Read the cost function, penalty, segment length and if the search was retrospective.",
            ),
            (
                "Read the data around each boundary",
                "Look for missing blocks, isolated outliers, seasonal patterns or known changes in collection.",
            ),
        ),
        technical=(
            "The squared-error cost in this case targets a mean shift. Variance, slope or distribution changes require a cost sensitive to those properties.",
            "Retrospective segmentation can use observations after the change. To use a change signal in live forecasting, account for confirmation delay and only use available history.",
        ),
        adapt=(
            (
                "Choose a segment scale that makes sense",
                "Set minimum duration using cadence and how long a relevant change should persist.",
            ),
            (
                "Check stability and consequences",
                "Compare proposed breaks across reasonable penalties and assess forecast or monitoring impact on later observations.",
            ),
        ),
        pitfalls=(
            (
                "Adding a split around every extreme point",
                "Require duration and compare against penalties suited to the noise level.",
            ),
            (
                "Claiming the split timestamp proves a cause",
                "Check external records and consider plausible alternative explanations.",
            ),
        ),
        exercise=(
            "At a penalty of 170, which of these candidates wins?",
            "The single segment wins. The split costs 174 after the penalty, compared with 154 for no split.",
        ),
        python=(
            "Compare squared-error objectives with and without the candidate split.",
            """from statistics import mean

values = [9, 10, 11, 19, 20, 21]
def loss(segment):
    centre = mean(segment)
    return sum((observed - centre) ** 2 for observed in segment)

print("One segment:", loss(values))
print("Penalized split:", loss(values[:3]) + loss(values[3:]) + 50)""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Penalized loss for the split",
                    "Two units of error in each segment plus fifty penalty units gives fifty-four.",
                    "2",
                    "+",
                    "2",
                    "+",
                    "50",
                    "=",
                    "54",
                ),
            ),
        ),
    ),
    "ts-analysis-before-forecast": reviewed_lesson(
        question="Which time-series findings are available when you make a forecast?",
        meaning=(
            "Time-series analysis describes observed history. Forecasting predicts values at future horizons from a specified origin. A retrospective result can still be useful for investigation when it uses data unavailable at that origin.",
            "When a diagnostic informs a forecast, fit or compute it with only the information that the real workflow would have at the time. Record the same boundary in evaluation.",
        ),
        case=WorkedCase(
            "A centred smoother borrows a day that has not happened yet",
            "On Wednesday the team has demand values for Monday through Wednesday. Friday's postmortem later includes Thursday's spike. Compare the information used for a Wednesday-level summary.",
            ("Context", "Readings used", "Average", "Available Wednesday?"),
            (
                ("Trailing average", "Monday 20, Tuesday 22, Wednesday 24", "22.0", "Yes"),
                ("Centred average", "Tuesday 22, Wednesday 24, Thursday 40", "28.7", "No"),
            ),
            "The centred average can help describe the week's change retrospectively. At a Wednesday forecast origin, the trailing average can be computed and the centred one cannot.",
        ),
        walkthrough=(
            (
                "Mark the decision time",
                "The forecast is issued after Wednesday's observation. Only readings through Wednesday are known.",
            ),
            (
                "Calculate the two summaries",
                "The trailing average is 66 divided by three. The centred average is 86 divided by three and includes Thursday.",
            ),
            (
                "Choose the appropriate use",
                "Use centred smoothing for retrospective diagnosis. Recalculate trailing or fitted features with the correct origin when using them for a forecast.",
            ),
        ),
        why=(
            "Retrospective time series plots can look stable because the method has seen what happened on both sides of a date.",
            "If that same information enters backtesting, the resulting error can underestimate the errors the team will face in use.",
        ),
        read=(
            (
                "Read the diagnostic's data span",
                "Check the source timestamps, origin and any forward-looking smoothing step.",
            ),
            (
                "Read the forecast separately",
                "Specify future horizons, actuals available at issuance and what evaluation confirmed.",
            ),
        ),
        technical=(
            "Centred and trailing windows cover different information sets. A forecast feature must be measurable using information already available at its origin.",
            "Fitting period or transformation choices on later data can also leak evidence. Choose them inside the development process before independent evaluation.",
        ),
        adapt=(
            (
                "Write an availability rule for every feature",
                "Use measurement and reporting times. A reading taken yesterday can still be unavailable if it reaches the system tomorrow.",
            ),
            (
                "Check diagnostics by purpose",
                "Use descriptive methods on the full observed past when investigating, and re-run any feature-building operations inside each forecasting fold.",
            ),
        ),
        pitfalls=(
            (
                "Claiming a historical diagnosis was real-time evidence",
                "Disclose whether the analysis used observations after the timestamp.",
            ),
            (
                "Using an aligned plot as proof of predictive value",
                "Test the forecast with a chronological holdout and fixed origins.",
            ),
        ),
        exercise=(
            "Could you use Thursday's 40 when issuing a forecast after Thursday closes?",
            "Yes, if that observation has already become available by issuance. The information boundary has moved to Thursday.",
        ),
        python=(
            "Compare what trailing and centred averages use.",
            """from statistics import mean

readings = [20, 22, 24, 40]
print(f"Trailing at Wednesday: {mean(readings[:3]):.1f}")
print(f"Centred at Wednesday: {mean(readings[1:]):.1f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Wednesday trailing mean",
                    "Twenty plus twenty-two plus twenty-four, divided by three, equals twenty-two.",
                    fraction(row("20", "+", "22", "+", "24"), "3"),
                    "=",
                    "22",
                ),
            ),
        ),
    ),
}
