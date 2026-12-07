# ruff: noqa: E501
"""Time-series analysis concept notes (decomposition, diagnostics, changepoints)."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

TIMESERIES_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="ts-decomposition",
            title="Seasonal decomposition before forecasting",
            summary=(
                "STL or classical decomposition splits a series into trend, seasonal, "
                "and residual components on train-only scope so you can see structure "
                "before choosing a forecaster."
            ),
            definition=(
                "Decomposition models an observation y(t) as trend(t) + seasonal(t) + "
                "residual(t) (additive) or trend(t) × seasonal(t) × residual(t) "
                "(multiplicative). BuildML runs STL when statsmodels is installed, "
                "classical moving-average seasonal when not, or a lightweight "
                "moving-average fallback."
            ),
            intuition=(
                "Separate the slow drift, the repeating pattern, and the leftover "
                "noise before you commit to a forecast model."
            ),
            formal_idea=(
                "Additive STL: y_t = T_t + S_t + R_t with seasonal period m; "
                "residuals should look closer to stationary after removing T and S."
            ),
            why_it_matters=(
                "Seasonality and trend shape which forecast method is honest to try.",
                "Residual diagnostics after decomposition reveal whether simple "
                "classical models are plausible.",
            ),
            how_buildml_uses=(
                "session.timeseries.analyze(include_decompose=True) or session.timeseries.decompose.",
                "Default scope='train' under a temporal SplitPlan.",
            ),
            interpretation_rules=(
                "Inspect seasonal amplitude vs trend slope before picking horizon.",
                "A dominant seasonal period suggests exogenous season length for session.forecast.fit.",
            ),
            assumptions=(
                "Numeric target with parseable time index.",
                "Enough history to estimate at least one full seasonal cycle when seasonal_period is set.",
            ),
            failure_modes=(
                "Series too short for STL seasonal window.",
                "Irregular sampling treated as fixed seasonal period without resampling.",
            ),
            anti_patterns=(
                "Using scope='all' decomposition to tune forecast hyperparameters silently.",
                "Assuming decomposition quality equals forecast skill.",
            ),
            worked_example_pattern=(
                "Decompose weekly demand with a recurring weekend peak. Look at the trend, "
                "seasonal component, and residual series.",
                "If a known holiday appears as a large residual, the regular seasonal pattern did "
                "not account for it. One residual can still reflect an event or a recording "
                "issue.",
                "Inspect the observation and check season length against the calendar before "
                "choosing explanatory features.",
            ),
            related_concepts=(
                "forecast-temporal-leakage",
                "forecast-univariate-vs-exog",
                "ts-stationarity-diagnostics",
            ),
        ),
        _note(
            key="ts-stationarity-diagnostics",
            title="Stationarity tests and ACF/PACF diagnostics",
            summary=(
                "ADF/KPSS and autocorrelation plots describe whether differencing or "
                "seasonal adjustment is needed before classical forecasting."
            ),
            definition=(
                "A weakly stationary series has constant mean and autocovariance that "
                "depends only on lag. Augmented Dickey–Fuller tests the unit-root "
                "null; KPSS tests stationarity around a trend. ACF/PACF summarize "
                "linear dependence at each lag."
            ),
            intuition=(
                "If today's value strongly predicts tomorrow, the series is not "
                "stationary: and many classical models assume you handled that first."
            ),
            formal_idea=(
                "ADF starts from a unit-root null. KPSS starts from level or trend stationarity, depending on its configuration. Interpret each test against its own null."
            ),
            why_it_matters=(
                "Misreading stationarity leads to wrong differencing and optimistic scores.",
                "PACF spikes suggest autoregressive order; ACF decay suggests MA structure.",
            ),
            how_buildml_uses=(
                "session.timeseries.analyze(include_diagnostics=True) or session.timeseries.diagnostics.",
                "statsmodels paths when buildml[timeseries] installed; honest refusal otherwise.",
            ),
            interpretation_rules=(
                "Report both ADF and KPSS: they test opposite nulls.",
                "Diagnostics describe the series given; they do not certify a model.",
            ),
            assumptions=("Chronological order; numeric target.",),
            failure_modes=(
                "Structural breaks make single-series stationarity tests misleading.",
                "Very short series produce unstable ACF/PACF.",
            ),
            anti_patterns=(
                "Tuning forecast lags using holdout ACF peaks without disclosure.",
                "Treating p-values as proof the series is forecast-ready.",
            ),
            worked_example_pattern=(
                "Plot a series whose level rises each year. Read ADF and KPSS results alongside "
                "its trend and autocorrelation plot.",
                "Different test results can reflect their different null hypotheses, test "
                "settings, or a short series. A plot often helps identify which assumption needs "
                "attention.",
                "Check trend treatment and sample length. Compare an appropriate transform or "
                "differencing strategy on later observations.",
            ),
            related_concepts=("ts-decomposition", "forecast-lag-features"),
        ),
        _note(
            key="ts-changepoint-detection",
            title="Changepoint detection on temporal series",
            summary=(
                "PELT/binseg (ruptures) or CUSUM fallback locate mean/variance shifts "
                "so you do not train one stationary model across a regime break."
            ),
            definition=(
                "Changepoint detection finds times τ where the generating distribution "
                "changes. BuildML prefers ruptures PELT/binseg when installed and falls "
                "back to a lightweight CUSUM core otherwise."
            ),
            intuition=(
                "If your product launch changed customer behaviour mid-series, a single "
                "forecast model across the whole timeline is averaging two different worlds."
            ),
            formal_idea=(
                "Segment the series at changepoints τ_1,…,τ_k that minimize a penalized "
                "segment cost Σ_i C(y_{τ_{i-1}:τ_i}) + β·k."
            ),
            why_it_matters=(
                "Undetected breaks inflate forecast error and hide non-stationarity.",
                "Regime labels can motivate separate models or exogenous flags.",
            ),
            how_buildml_uses=(
                "session.timeseries.analyze(include_changepoints=True) on train scope.",
            ),
            interpretation_rules=(
                "Treat changepoints as hypotheses: validate with domain knowledge.",
                "More changepoints with weak penalty often mean over-segmentation.",
            ),
            assumptions=("Regular enough sampling for segment costs to be meaningful.",),
            failure_modes=(
                "Gradual drift mistaken for a single changepoint.",
                "Seasonal spikes flagged as breaks when seasonal_period is wrong.",
            ),
            anti_patterns=(
                "Refitting changepoint penalty on holdout to minimize forecast error.",
            ),
            worked_example_pattern=(
                "A sensor's mean shifts after a replacement date. Run a changepoint screen on the "
                "training history and compare the candidate date with maintenance records.",
                "A detected break marks an interval where behavior changed under the detector's "
                "sensitivity. A point near maintenance provides a hypothesis to investigate.",
                "Check data quality and rerun with a sensible range of penalty settings. Evaluate "
                "any model change on later rows.",
            ),
            related_concepts=("ts-decomposition", "forecast-temporal-leakage"),
        ),
        _note(
            key="ts-analysis-before-forecast",
            title="Time-series analysis vs forecasting",
            summary=(
                "session.timeseries.analyze is diagnostic EDA on train scope; session.forecast.fit is "
                "predictive modelling: run analysis first so method choice is informed."
            ),
            definition=(
                "Analysis surfaces structure (seasonality, stationarity, breaks, spectral "
                "features) without producing holdout forecasts. Forecasting fits a model "
                "and generates future values under temporal split rules."
            ),
            intuition=(
                "Look at the shape of the river before you pick a boat: analysis is "
                "the map, forecasting is the voyage."
            ),
            formal_idea=(
                "Analysis operators are functionals of past observations only under "
                "scope='train'; forecast fit additionally optimizes parameters for "
                "predictive loss on chronological holdout."
            ),
            why_it_matters=(
                "Skipping analysis hides season length and break points until forecast fails.",
                "Keeps diagnostic leakage separate from predictive evaluation.",
            ),
            how_buildml_uses=(
                "time_split → session.timeseries.analyze → session.forecast.fit → session.forecast.evaluate.",
                "session.timeseries.capability_matrix() lists installed diagnostic backends.",
            ),
            interpretation_rules=(
                "Analysis results do not include forecast metrics.",
                "Use train scope unless explicitly documenting exploratory scope='all'.",
            ),
            assumptions=("Temporal SplitPlan present for documented defaults.",),
            failure_modes=(
                "Random split then session.timeseries.analyze: refused or misleading.",
            ),
            anti_patterns=(
                "Using session.timeseries.analyze on holdout to pick a forecaster silently.",
                "Expecting changepoint detection to replace a forecast model.",
            ),
            worked_example_pattern=(
                "Inspect weekly seasonality and possible level shifts on the training window "
                "before fitting a demand forecast.",
                "The analysis suggests features and baselines such as last week's demand. "
                "Forecast error still has to be measured on later windows.",
                "Record the structures you found and compare candidate forecasts and the seasonal "
                "baseline under the same temporal protocol.",
            ),
            related_concepts=(
                "forecast-temporal-leakage",
                "ts-decomposition",
                "ts-stationarity-diagnostics",
            ),
        ),
    )
}
