# Time-series analysis (deep)

```bash
pip install buildml
# STL / ADF / changepoints: pip install "buildml[timeseries]"
```

Use `session.timeseries` to inspect seasonality, autocorrelation, or
changes in a series before you choose a forecast model. Assign a `time`
role and a target, then call `time_split`. Reports use the training
partition by default.

Quickstart: [time-series analysis quickstart](quickstart-timeseries-analysis.md)
· [Forecasting](quickstart-forecasting.md).

## What you get

`session.timeseries.analyze` is the full report. Toggles:
`include_decompose`, `include_diagnostics`, `include_changepoints`,
`include_features`. `scope='train'` is the default. `scope='all'`
includes holdout rows and discloses that.

Focused calls: `session.timeseries.decompose` and
`session.timeseries.diagnostics`.

Diagnostics require a finite, real, nonconstant one-dimensional series and
positive integer `acf_lags`/`pacf_lags`, capped by the available sample size.
Invalid requests raise `ValidationError` before backend work. ADF accepts
`adf_regression='n'`, `'c'`, `'ct'`, or `'ctt'`; KPSS accepts
`kpss_regression='c'` or `'ct'`. ADF's null is a unit root conditional on its
selected deterministic terms. KPSS tests level stationarity with `'c'` and
trend stationarity with `'ct'`. Reports record these choices. Interpret both
tests together; numerical test failures remain disclosed as unavailable, and
sample results do not establish stationarity for future observations.

Core (no extra): moving-average decompose, numpy ACF/PACF, CUSUM
changepoints, rolling stats. With `buildml[timeseries]`: STL, classical
decompose, ADF/KPSS, Welch spectrum, PELT/binseg.

STL is the decompose default when statsmodels is installed; otherwise a
moving-average fallback.

After upgrading, rerun earlier BinSeg changepoint analyses before comparing
break locations. If you used the NumPy fallback for PACF, recalculate those
estimates as well. Values can change from lag three onward.

## Results

`TSAnalysisResult` can hold:

- `TSDecomposeResult`: trend / seasonal / residual plus timestamps
- `TSDiagnosticsResult`: ACF/PACF (and confidence intervals with statsmodels)
- `TSChangepointResult`: index boundaries
- `TSFeatureResult`: rolling mean/std, dominant spectral period

Use train-only analysis to choose `ets` vs `arima` vs lag models, then
`session.forecast.fit`. Do not treat a decompose on `scope='all'` as a
fit protocol.
