"""Worked Academy cases for predictive uncertainty and distribution models."""

from buildml.dashboard.academy_curriculum.equations import (
    equation,
    fraction,
    parens,
    row,
    sup,
    word,
)
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

PROBABILISTIC_LESSONS = {
    "probabilistic-uncertainty": reviewed_lesson(
        question="Which uncertainty output answers the decision you have to make?",
        meaning=(
            "A point forecast estimates a single value. A predictive distribution describes a range of possible outcomes and how the model weights them. A prediction interval shows bounds built to cover future outcomes at a chosen nominal rate.",
            "Some intervals come from the model's assumed distribution. Others use held-out calibration scores. Read the method before interpreting the bounds, and assess performance on new outcomes.",
        ),
        case=WorkedCase(
            "Two forecasts have the same mean and different capacity risks",
            "Two sites each have a predicted demand of 100 units. A model reports predictive standard deviations of 5 and 20. For illustration, assume both conditional predictive distributions are Gaussian and capacity is 110.",
            (
                "Site",
                "Predicted mean",
                "Predictive standard deviation",
                "Modelled chance of exceeding capacity",
            ),
            (("A", "100", "5", "About 2.3%"), ("B", "100", "20", "About 30.9%")),
            "The means do not distinguish the sites. Under the model, B has the larger chance of exceeding capacity. Verify how often such exceedances occur before relying on the probabilities.",
        ),
        walkthrough=(
            (
                "Read the output in outcome units",
                "Capacity is ten units above both means. Relative to their standard deviations that is two for A and one-half for B.",
            ),
            (
                "Use the model's upper tail",
                "Under the illustrative Gaussian distributions, those distances leave approximately 2.3% and 30.9% above capacity.",
            ),
            (
                "Check the decision evidence",
                "Use later comparable days to assess exceedance probabilities. Check systematic misses at high demand or in certain sites.",
            ),
        ),
        why=(
            "Ordering by point estimates alone loses information when the cost comes from rare capacity overruns.",
            "Predicted uncertainty is useful only to the extent that its assumptions and validation fit the decision. An alternative with better mean error may still underestimate peak-demand risk.",
        ),
        read=(
            (
                "Read the method and level",
                "Check whether you are looking at posterior spread, calibrated interval bounds or a separate decision probability.",
            ),
            (
                "Compare coverage, width and error patterns",
                "Report which outcomes and time horizon were tested. For exceedance decisions, assess reliability near the capacity level.",
            ),
        ),
        technical=(
            "Model-based standard deviations depend on the specified model and its fitted noise assumptions. Calibrated conformal intervals have a marginal coverage interpretation under exchangeability. Neither automatically gives a probability for a particular threshold.",
            "When the API reports both methods, read the returned method and disclosures. For the combined regression path, BuildML uses conformal bounds as primary lower and upper values and also discloses the model standard deviation.",
        ),
        adapt=(
            (
                "Start with the decision variable",
                "Choose the outcome scale, horizon, capacity and loss associated with overruns.",
            ),
            (
                "Preserve a practical holdout",
                "Validate probabilities and intervals by time or group as needed. Check that large shifts or sparse support receive separate attention.",
            ),
        ),
        pitfalls=(
            (
                "Treating a narrow interval as proof of confidence",
                "Check empirical coverage, interval method and whether the inputs are within the training regime.",
            ),
            (
                "Reading standard deviation as a prediction bound",
                "Use the stated model distribution and coverage level or extract the calibrated bounds.",
            ),
        ),
        exercise=(
            "If capacity is exactly 100, what do these two symmetric distributions imply about exceeding it?",
            "Each assigns probability 50% to outcomes above its mean. The difference appears as you move to a capacity away from the shared mean.",
        ),
        python=(
            "Compute exceedance probabilities for the displayed Gaussian models.",
            """from statistics import NormalDist

for name, spread in [("A", 5), ("B", 20)]:
    predictive = NormalDist(mu=100, sigma=spread)
    print(f"{name}: {1 - predictive.cdf(110):.1%}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Capacity distance for site B",
                    "One hundred ten minus one hundred, divided by twenty, is one half.",
                    fraction(row("110", "−", "100"), "20"),
                    "=",
                    "0.5",
                ),
            ),
        ),
    ),
    "probabilistic-bayesian-ridge": reviewed_lesson(
        question="What does a Bayesian ridge standard deviation add to the predicted mean?",
        meaning=(
            "Bayesian ridge is a linear regression with a distribution over coefficients. The predictive mean is the fitted expected outcome. The predictive standard deviation combines uncertainty in that prediction with the model's estimate of observation noise.",
            "The standard deviation is in outcome units. A familiar feature profile can have a narrower predictive distribution than a profile that depends on less constrained coefficients.",
        ),
        case=WorkedCase(
            "The same predicted temperature leads to differently sized intervals",
            "A Bayesian ridge model reports a predictive mean of 10 degrees for two profiles, with standard deviations of 1 and 4. Calculate approximate central 95% model-based intervals under the Gaussian prediction assumption.",
            ("Profile", "Mean", "Predictive standard deviation", "95% interval"),
            (
                ("Common load", "10", "1", "8.04 to 11.96"),
                ("Rare load", "10", "4", "2.16 to 17.84"),
            ),
            "Both centres equal ten. The second interval is four times as wide. Check actual coverage for rare loads, because the width depends on the fitted assumptions.",
        ),
        walkthrough=(
            (
                "Choose the multiplier",
                "The standard Gaussian multiplier for an approximate central 95% interval is 1.96.",
            ),
            (
                "Calculate the two half-widths",
                "Multiply 1.96 by the predictive standard deviation. This gives 1.96 degrees and 7.84 degrees.",
            ),
            (
                "Use holdout outcomes",
                "Compare endpoints with observed temperatures. Check support and average width by load profile.",
            ),
        ),
        why=(
            "A single point forecast does not say how cautiously to use it. The spread can help decide which predictions need extra measurement.",
            "When the relationship is nonlinear or noise increases in ways the model fails to represent, these intervals can be narrow in the wrong places.",
        ),
        read=(
            (
                "Check which deviation is returned",
                "Use the predictive standard deviation for observations. A standard error for the fitted mean concerns a different quantity.",
            ),
            (
                "Evaluate width and coverage",
                "Compare actual coverage and error sizes under the intended deployment conditions.",
            ),
        ),
        technical=(
            "In the standard Gaussian Bayesian ridge calculation, prediction variance includes a quadratic form of the feature vector and the coefficient covariance plus the model's observation noise variance.",
            "This is model-based uncertainty with an estimated homoscedastic noise term. A plausible fit to average error does not establish a useful model for time-varying noise.",
        ),
        adapt=(
            (
                "Use a reasonable linear specification",
                "Inspect residuals against predictors and loads. Consider transformations or a different estimator when the relationship bends.",
            ),
            (
                "Compare to an independent calibration method",
                "Use the same coverage target and holdout data when comparing model-based and conformal ranges.",
            ),
        ),
        pitfalls=(
            (
                "Multiplying the mean by 1.96",
                "Multiply the predictive standard deviation and add and subtract the result around the mean.",
            ),
            (
                "Interpreting nominal coverage as a measured rate",
                "Measure coverage and its uncertainty on unseen data.",
            ),
        ),
        exercise=(
            "If both standard deviations doubled, what would change?",
            "The means would stay at ten and both interval widths would double.",
        ),
        python=(
            "Compute the central Gaussian ranges for the two reported predictions.",
            """from statistics import NormalDist

for name, spread in [("Common", 1), ("Rare", 4)]:
    predictive = NormalDist(mu=10, sigma=spread)
    print(f"{name}: {predictive.inv_cdf(.025):.2f} to {predictive.inv_cdf(.975):.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Rare-load interval half-width",
                    "One point nine six times four yields seven point eight four degrees.",
                    "1.96",
                    "×",
                    "4",
                    "=",
                    "7.84",
                ),
            ),
        ),
    ),
    "probabilistic-gaussian-process": reviewed_lesson(
        question="How does the kernel determine what counts as a familiar input?",
        meaning=(
            "A Gaussian process places a probability model over functions. The kernel relates the function values at different inputs, which controls how much a nearby observation influences a new prediction.",
            "For regression, the model can return a predictive mean and standard deviation. Gaussian process classification returns class probabilities. The two outputs have different evaluation checks.",
        ),
        case=WorkedCase(
            "A prediction near a fitted observation has a smaller uncertainty",
            "Observe a noiseless response of 3 at input zero. Use a unit-amplitude RBF kernel with length scale one and prior mean zero. Compare the posterior at distances zero, one and three.",
            ("Distance from the observation", "Kernel correlation", "Posterior standard deviation"),
            (("0", "1.000", "0.000"), ("1", "0.607", "0.795"), ("3", "0.011", "About 1.000")),
            "The posterior at three is close to the prior in this simple case. This pattern comes from the specified kernel, training locations and noise assumption.",
        ),
        walkthrough=(
            (
                "Calculate input similarity",
                "With this kernel the correlation falls with squared distance. The value at distance one is about 0.607.",
            ),
            (
                "Read the one-observation variance",
                "Here prior variance is one. Conditioning on the noiseless observation subtracts the squared correlation from one.",
            ),
            (
                "Review extrapolation separately",
                "An observation at distance three adds little information under this kernel. Use region-holdout tests before relying on predictions where support is weak.",
            ),
        ),
        why=(
            "Kernel choice controls both interpolation and where the model expresses uncertainty.",
            "A small predicted spread can be misleading if the kernel smooths over a boundary or misses a periodic effect that drives the outcome.",
        ),
        read=(
            (
                "Read the kernel and its fitted settings",
                "Check the length scale, noise term and units of every input.",
            ),
            (
                "Check accuracy and uncertainty by support",
                "Compare performance near observations with performance in unsampled regions.",
            ),
        ),
        technical=(
            "The exact one-point result assumes noiseless observations and unit prior variance. With observation noise, the subtracted term is smaller at the same correlation and the predictive variance need not vanish at the observed input.",
            "Exact dense Gaussian process fitting typically requires a factorization of an observation-by-observation matrix. Time and memory grow quickly with the training count.",
        ),
        adapt=(
            (
                "Scale inputs before choosing a distance interpretation",
                "Match length scales to intended feature units and review domain effects that a smooth kernel may miss.",
            ),
            (
                "Use appropriate evaluation geometry",
                "Hold out meaningful regions, sites or periods, and check computational fit before applying the same model at larger scale.",
            ),
        ),
        pitfalls=(
            (
                "Assuming a variance pattern independent of kernel",
                "Check what the fitted kernel regards as similar.",
            ),
            (
                "Using interpolated validation as proof of extrapolation",
                "Measure predictions in unsupported regions when those are part of real use.",
            ),
        ),
        exercise=(
            "What does a larger length scale usually do in this one-observation example at distance one?",
            "It increases correlation with the observation and reduces posterior variance under the stated noiseless unit-kernel setup.",
        ),
        python=(
            "Calculate the one-observation posterior standard deviation.",
            """from math import exp, sqrt

for distance in (0, 1, 3):
    correlation = exp(-(distance * distance) / 2)
    spread = sqrt(1 - correlation * correlation)
    print(f"Distance {distance}: correlation {correlation:.3f}, std {spread:.3f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Unit prior variance after one noiseless observation",
                    "Variance at x is one minus the squared correlation with the observation.",
                    word("Variance"),
                    "=",
                    "1",
                    "−",
                    sup(parens("ρ"), "2"),
                ),
            ),
        ),
    ),
    "probabilistic-mapie": reviewed_lesson(
        question="How can you compare conformal intervals produced by two MAPIE methods?",
        meaning=(
            "MAPIE is an optional conformal prediction backend. A split method reserves data for calibration. A cross-conformal method can use predictions from multiple train folds.",
            "Different methods can trade calibration data, computation and width differently. Compare them using the same coverage target and a holdout that was excluded from both procedures.",
        ),
        case=WorkedCase(
            "Equivalent coverage can come with different interval widths",
            "The independently observed outcomes are 10, 16 and 21. The two candidate methods returned the example intervals below. Count values at either endpoint as inside.",
            ("Outcome", "Split-method interval", "Fold-method interval"),
            (
                ("10", "8 to 12", "9 to 11"),
                ("16", "12 to 17", "14 to 16"),
                ("21", "17 to 20", "19 to 20"),
            ),
            "Both cover two of three. Their mean widths are four and about 1.67. This small example illustrates the measurements. It gives too little evidence to rank the two procedures reliably.",
        ),
        walkthrough=(
            (
                "Check independent provenance",
                "Both methods use the same test outcomes for evaluation. No test outcome was used to fit, tune or calibrate either candidate.",
            ),
            (
                "Count covered cases",
                "Both intervals cover the first two values and miss the third. The fold method covers the second only because endpoints are included.",
            ),
            (
                "Read width alongside rate",
                "The split widths are four, five and three. The fold widths are two, two and one. Collect enough observations to see whether the narrower intervals stay useful.",
            ),
        ),
        why=(
            "Two methods with the same nominal target can deliver different useful widths.",
            "Evaluation across groups can expose intervals that miss in one regime while reaching the overall target elsewhere.",
        ),
        read=(
            (
                "Read backend and method disclosures",
                "Confirm the installed MAPIE version, method, task support and effective coverage level.",
            ),
            (
                "Read coverage with support",
                "Use held-out intervals, widths, miss direction and subgroup counts instead of relying on a tiny pooled result.",
            ),
        ),
        technical=(
            "A cross-fold method reuses training rows across different fits and can require several times the fitting work. Its guarantee depends on the method, calibration design and assumptions.",
            "BuildML supports an optional MAPIE backend and reports implementation limitations of the installed API. Check which method actually ran before interpreting its output.",
        ),
        adapt=(
            (
                "Choose a calibration design that fits the data",
                "Keep test rows out of calibration and use evaluation partitions that reflect future scoring conditions.",
            ),
            (
                "Verify gains beyond the average",
                "Compare width at the same coverage target and check whether narrow ranges disproportionately miss expensive cases.",
            ),
        ),
        pitfalls=(
            (
                "Selecting the narrower method using test results",
                "Compare candidates on development data, then evaluate the selected method independently.",
            ),
            (
                "Assuming identical bounds across MAPIE versions",
                "Record the version, method and parameters used to produce the interval.",
            ),
        ),
        exercise=(
            "If the endpoint rule changed to strict inclusion, which method would lose an additional covered outcome?",
            "The fold method would lose 16, which equals its upper endpoint. The split method still covers that outcome.",
        ),
        python=(
            "Compare coverage and width for the example outputs.",
            """from statistics import mean

observed = [10, 16, 21]
methods = {"Split": [(8, 12), (12, 17), (17, 20)],
           "Fold": [(9, 11), (14, 16), (19, 20)]}
for name, intervals in methods.items():
    covered = sum(lo <= y <= hi for y, (lo, hi) in zip(observed, intervals))
    print(f"{name}: {covered}/3 covered, mean width {mean(hi - lo for lo, hi in intervals):.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Mean fold-method width",
                    "Average two, two and one to get about one point six seven.",
                    fraction(row("2", "+", "2", "+", "1"), "3"),
                    "≈",
                    "1.67",
                ),
            ),
        ),
    ),
    "probabilistic-ngboost": reviewed_lesson(
        question="What can a predicted distribution tell you that a point forecast cannot?",
        meaning=(
            "NGBoost fits the parameters of an outcome distribution that can change with the inputs. BuildML's optional NGBoost regression adapter uses a Normal predictive distribution. The classifier uses a Bernoulli distribution.",
            "For regression, the location and scale describe the predicted centre and spread for each row. Check that the chosen family can represent the outcomes you need to anticipate.",
        ),
        case=WorkedCase(
            "An error of two is plausible under one forecast and surprising under another",
            "The observed demand is 22. Both predictions assign mean 20. Their predicted Normal standard deviations are 0.5 and 3. Use negative log likelihood to compare the assigned densities at 22.",
            ("Predictive distribution", "Absolute error", "Negative log likelihood"),
            (("Mean 20, scale 0.5", "2", "About 8.23"), ("Mean 20, scale 3", "2", "About 2.24")),
            "The point errors tie. The broader forecast scores better for this outcome under log loss because 22 is four standard deviations above the narrow forecast's mean.",
        ),
        walkthrough=(
            ("Compare the point errors", "Both errors are two because both means are 20."),
            (
                "Read relative surprise",
                "Divide the error by each predicted scale. The outcome is four standard deviations from the first mean and about two-thirds from the second.",
            ),
            (
                "Use a distribution score over more cases",
                "Negative log likelihood rewards assigning density to observed values but penalizes unnecessarily wide scales. Average it on comparable independent data before ranking models.",
            ),
        ),
        why=(
            "A model can have useful point predictions and consistently underestimate tail risk.",
            "A distribution score can reveal a model that assigns too little density to outcomes that matter. Also check calibration and width because one aggregate score can hide where the fit fails.",
        ),
        read=(
            (
                "Identify the distribution family",
                "Check which parameters the adapter returns and what assumptions are being made about tails.",
            ),
            (
                "Compare outcomes and scales in matching units",
                "Use consistent transformations and measure coverage, width and negative log likelihood on the same holdout.",
            ),
        ),
        technical=(
            "For the Normal model, the negative log density combines a log-scale term and a penalty for distance from the mean relative to scale.",
            "NGBoost uses a natural-gradient update to learn distribution parameters. The existence of predictions for scale does not validate the chosen distribution family.",
        ),
        adapt=(
            (
                "Choose a family suitable for the target",
                "Inspect lower bounds, asymmetry, extreme outcomes and whether a Normal approximation is adequate.",
            ),
            (
                "Compare to a simpler uncertainty model",
                "Choose the same partition and metrics for constant-variance and input-dependent baselines. Test for shifts in scale across groups.",
            ),
        ),
        pitfalls=(
            (
                "Taking tiny scales as evidence of precision",
                "Check how often actual outcomes land unusually far from the mean.",
            ),
            (
                "Selecting based on error at the mean alone",
                "Use a proper distribution score and independent calibration results when uncertainty matters.",
            ),
        ),
        exercise=(
            "If the observed value were exactly 20, which forecast would have lower negative log likelihood for that case?",
            "The narrower forecast. Its density is higher at the shared mean. Sound comparison still needs the complete holdout.",
        ),
        python=(
            "Compute Normal negative log likelihood at the observed value.",
            """from math import log
from statistics import NormalDist

for scale in (.5, 3):
    model = NormalDist(mu=20, sigma=scale)
    print(f"Scale {scale:g}: NLL {-log(model.pdf(22)):.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Narrow forecast's standardized error",
                    "Twenty-two minus twenty, divided by zero point five, equals four.",
                    fraction(row("22", "−", "20"), "0.5"),
                    "=",
                    "4",
                ),
            ),
        ),
    ),
    "probabilistic-bundle-boundary": reviewed_lesson(
        question="How do you verify uncertainty outputs after reloading a model?",
        meaning=(
            "The probabilistic bundle persists the fitted model and the calibration state it needs for uncertainty outputs. A tabular Session checkpoint preserves workflow data and splits, which serve a different purpose.",
            "For a replay, prepare the same feature representation and check the interval method and nominal level. Matching the point predictions alone leaves uncertainty changes undetected.",
        ),
        case=WorkedCase(
            "Matching the means misses an interval regression",
            "A receiving team compares a fixed test record after restoring an uncertainty workflow. The point estimate is ten in both trials, but it suspects the calibration state has changed.",
            ("Trial", "Point estimate", "Lower bound", "Upper bound"),
            (("Reference", "10", "8", "12"), ("Changed replay", "10", "9", "11")),
            "The point estimate matches, but the width fell from four to two. Investigate whether the calibrated cutoff, method or requested level changed before using the replay.",
        ),
        walkthrough=(
            (
                "Record the reference",
                "Keep a fixed prepared scoring batch and one set of point and interval outputs, with the method and nominal level.",
            ),
            (
                "Load the fitted probabilistic plan",
                "Restore the artifact you created, with compatible dependencies and the same prepared input rows.",
            ),
            (
                "Compare the uncertainty outputs",
                "Check bounds or prediction sets case by case. Verify the calibration settings and row order when the outputs differ.",
            ),
        ),
        why=(
            "Downstream review may use interval width to decide when to request more measurement.",
            "A changed width or class set can affect those decisions even when point values and labels match. Include both outputs in the rollout check.",
        ),
        read=(
            (
                "Read the bundle format and status",
                "Verify the estimator, uncertainty method, feature order and calibrated quantile or set configuration.",
            ),
            (
                "Compare a prepared replay batch",
                "Hold method, level and row identities fixed and use a numerical tolerance suited to the output units.",
            ),
        ),
        technical=(
            "The serialized probabilistic plan stores estimator state and relevant uncertainty settings. A metadata sidecar can be inspected separately. Load serialized artifacts only from a source you trust.",
            "External feature transformations and evaluation records still need compatible restoration. Include those dependencies in the replay environment.",
        ),
        adapt=(
            (
                "Version the components together",
                "Record the feature recipe and plan versions, and keep an acceptable test batch representative of common and uncertain cases.",
            ),
            (
                "Align checks with the workflow",
                "For intervals compare point, lower and upper. For classification compare the returned sets and their class label ordering.",
            ),
        ),
        pitfalls=(
            (
                "Accepting equal means as a complete replay",
                "Compare the returned bounds or sets and the specified uncertainty level.",
            ),
            (
                "Changing the calibration population during restore",
                "Keep the calibration reference. Refit intentionally and re-evaluate if the production population changes.",
            ),
        ),
        exercise=(
            "What if a narrower interval arose because a caller explicitly requested a different confidence level?",
            "That request asks for a different output. Repeat with the same settings before judging whether the saved plan reproduced the original.",
        ),
        python=(
            "Compare the example point estimates and bounds from two runs.",
            """reference = (10, 8, 12)
replay = (10, 9, 11)
print("Same point:", reference[0] == replay[0])
print("Same interval:", reference[1:] == replay[1:])
print("Widths:", reference[2] - reference[1], replay[2] - replay[1])""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Change in interval width",
                    "Four units of reference width minus two units of replay width is two.",
                    "(",
                    "12",
                    "−",
                    "8",
                    ")",
                    "−",
                    "(",
                    "11",
                    "−",
                    "9",
                    ")",
                    "=",
                    "2",
                ),
            ),
        ),
    ),
}
