"""Cases for interpreting, auditing and handing off model results."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, parens, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

INTERPRETATION_LESSONS = {
    "causal-caution": reviewed_lesson(
        question="What would you need to claim that the program caused an improvement?",
        meaning=(
            "Model outputs and observed rates can predict or describe outcomes. A causal claim goes further and says what would have happened under a different action.",
            "Before writing that claim, ask why the groups received different treatments. Pre-existing differences can affect both treatment assignment and the eventual outcome.",
        ),
        case=WorkedCase(
            "Managers invite staff to extra training",
            "Managers invite 12 employees based on prior skill and availability. Nine invited employees pass a practical exam. Six of 12 employees who did not attend also pass.",
            ("Group", "Passed", "Total", "Observed pass rate"),
            (("Attended", "9", "12", "75%"), ("Did not attend", "6", "12", "50%")),
            "Attendance is associated with a 25-point higher pass rate in this sample. The table does not establish that the program produced the difference.",
        ),
        walkthrough=(
            (
                "Describe the observation",
                "Nine of twelve is 75%. Six of twelve is 50%. The two observed rates differ by 25 percentage points.",
            ),
            (
                "Check how people entered the groups",
                "Prior skill may influence both invitation and performance. Availability can also change how much practice people had outside the program.",
            ),
            (
                "Specify a stronger comparison",
                "Identify an assignment or adjustment design that accounts for the relevant pre-program differences. Assess how much evidence that design supplies.",
            ),
        ),
        why=(
            "If the association is mostly due to prior skill, making attendance mandatory may not create the observed improvement.",
            "Clear causal language helps decision-makers understand whether a finding supports action or motivates further study.",
        ),
        read=(
            ("Read the outcome and timing", "Check when skill, treatment and exams were measured."),
            (
                "Read the comparison design",
                "Look for comparability, adequate support and a credible explanation of which factors were addressed.",
            ),
        ),
        technical=(
            "A prediction score can be accurate even if it uses strong proxies for unmeasured causes. Predictive importance does not identify how a change to an input would affect outcomes.",
            "Causal comparisons depend on assumptions about assignment, measurement and treatment versions. A narrow interval describes uncertainty under a model and design, while unaddressed confounding can still bias its center.",
        ),
        adapt=(
            (
                "Write the decision in causal terms",
                "Name the action, the population, the comparison and the outcome horizon.",
            ),
            (
                "Separate description from attribution",
                "Use observational language for the rate difference and state the evidence needed to estimate a causal effect.",
            ),
        ),
        pitfalls=(
            (
                "Calling an association an effect",
                "Trace treatment assignment before drawing that conclusion.",
            ),
            (
                "Adjusting for a post-program score",
                "Check when adjustment variables were measured and whether they are consequences of the action.",
            ),
        ),
        exercise=(
            "Could an accurate exam-prediction model prove the program works?",
            "No. Accuracy measures prediction. To estimate the program's effect you need a comparison that supports what would happen with and without attendance.",
        ),
        python=(
            "Calculate the observed gap in pass rates.",
            """attended = 9 / 12
other = 6 / 12
print(f"Observed gap: {100 * (attended - other):.0f} percentage points")""",
        ),
        worked_equations=(
            (
                equation(
                    "Observed pass-rate gap",
                    "Nine twelfths minus six twelfths is zero point twenty-five.",
                    fraction("9", "12"),
                    "−",
                    fraction("6", "12"),
                    "=",
                    "0.25",
                ),
            ),
        ),
    ),
    "effect-shapes": reviewed_lesson(
        question="Does the average prediction curve hide different individual responses?",
        meaning=(
            "An effect-shape plot compares model predictions at chosen values of a feature. A partial dependence curve averages those predictions over reference rows. An individual curve holds the other input values of one row fixed.",
            "An average line can be flat when different rows move in opposite directions. Inspect individual or grouped curves and check whether the feature combinations used by the plot occur in real data.",
        ),
        case=WorkedCase(
            "Two operating profiles respond in opposite directions",
            "Evaluate the same fitted model at two pressure settings for two fixed operating profiles.",
            ("Profile", "Prediction at low setting", "Prediction at high setting", "Change"),
            (
                ("A", "30", "50", "20"),
                ("B", "40", "25", "−15"),
                ("Equal-profile average", "35", "37.5", "2.5"),
            ),
            "The average rises by only 2.5 units. One profile rises by 20 and the other falls by 15. Read the curves behind the mean before applying a single rule.",
        ),
        walkthrough=(
            (
                "Hold the reference rows fixed",
                "Compute both predictions for profile A with its other features unchanged. Do the same for B.",
            ),
            (
                "Average across the reference rows",
                "The low predictions average to 35 and the high predictions average to 37.5.",
            ),
            (
                "Check effect heterogeneity",
                "The individual changes have opposite signs. Confirm where both pressure settings are plausible for each profile.",
            ),
        ),
        why=(
            "A small average change can conceal distinct operating regimes. A decision based on the average may be inappropriate for both groups.",
            "If a plot replaces one correlated input independently of the others, it can report predictions for combinations the model was never trained to handle.",
        ),
        read=(
            (
                "Check the plot type",
                "Find out whether it shows an average, individual curves, grouped summaries or an accumulated local effect.",
            ),
            (
                "Check support",
                "Look for sparse ranges and inspect individual or subgroup curves where the mean is hard to explain.",
            ),
        ),
        technical=(
            "Partial dependence averages predictions under replacement of selected features across reference rows. Individual conditional curves perform those replacements one row at a time.",
            "These describe model behavior and can depend on the chosen reference distribution. Under strong input dependence, consider a method that uses more locally supported comparisons.",
        ),
        adapt=(
            (
                "Choose a real reference population",
                "Use representative rows and meaningful feature settings. Keep model and preprocessing frozen.",
            ),
            (
                "Inspect practical differences",
                "Compare curves for decision-relevant groups and avoid interpreting unsupported extrapolation.",
            ),
        ),
        pitfalls=(
            (
                "Writing a model effect as a causal effect",
                "Call it a prediction change unless a causal design supports the claim.",
            ),
            ("Reporting only the average line", "Show variation when individual curves diverge."),
        ),
        exercise=(
            "Does the 2.5-unit average guarantee every profile gains from the higher setting?",
            "No. B's prediction falls by 15. Read both traces before deciding.",
        ),
        python=(
            "Average settings and compare the two profile changes.",
            """from statistics import mean

profiles = [(30, 50), (40, 25)]
low, high = zip(*profiles)
print("Average curve:", mean(low), mean(high))
print("Profile changes:", [upper - lower for lower, upper in profiles])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Average prediction at high setting",
                    "Fifty plus twenty-five, divided by two, is thirty-seven point five.",
                    fraction(row("50", "+", "25"), "2"),
                    "=",
                    "37.5",
                ),
            ),
        ),
    ),
    "feature-importance-methods": reviewed_lesson(
        question="Are you measuring how a fitted model uses a feature or whether you can replace it?",
        meaning=(
            "Feature importance methods answer different questions. A tree split statistic describes use during fitting. Permutation tests whether disrupting an input degrades a fixed model. Removing a feature and refitting tests whether a replacement model can perform without it.",
            "Choose the comparison that addresses the decision. A feature can be important to a fitted model and still be replaceable by another feature.",
        ),
        case=WorkedCase(
            "A second measurement can replace a heavily used sensor",
            "The existing model uses vibration and a correlated sensor. Evaluate the same holdout under a permutation of vibration and after fitting a new recipe without vibration.",
            ("Comparison", "Evaluation score", "Difference from original"),
            (
                ("Original recipe", "0.82", "Reference"),
                ("Fixed model with shuffled vibration", "0.66", "−0.16"),
                ("Refitted recipe without vibration", "0.81", "−0.01"),
            ),
            "The fitted model relies on vibration under the shuffle. A separately trained recipe can recover most of the score using the remaining inputs.",
        ),
        walkthrough=(
            (
                "Record the original evidence",
                "Use the same holdout and metric for all compared predictions.",
            ),
            (
                "Measure reliance with a fixed fit",
                "Shuffling vibration drops the score from 0.82 to 0.66. The model has no opportunity to learn a different rule.",
            ),
            (
                "Test replacement independently",
                "Refit the recipe without vibration using training rows, then evaluate. Its observed score is only 0.01 below the original.",
            ),
        ),
        why=(
            "A procurement decision can require evidence about replacing a sensor. An explanation of an existing model can require understanding its current reliance. Choose the correct experiment.",
            "Correlated inputs can split or hide individual importance. Review groups and plausible changes as well.",
        ),
        read=(
            (
                "Name the experiment",
                "Check whether inputs were shuffled, features removed, the model refit or a score read from training.",
            ),
            (
                "Compare repeated held-out results",
                "Read metric direction, sample counts and variation rather than a single rank.",
            ),
        ),
        technical=(
            "Impurity-based importance can favour features with more split opportunities. Permutation can create unrealistic combinations among correlated inputs. Refitting changes the estimator and can let it substitute other features.",
            "None of these model diagnostics estimates a causal effect without additional identification evidence.",
        ),
        adapt=(
            (
                "Choose the action you need to support",
                "Use fixed-model reliance for an audit or a refitted comparison for feature removal.",
            ),
            (
                "Use a representative evaluation",
                "Keep test data independent of selection and compare matched outcomes and costs.",
            ),
        ),
        pitfalls=(
            (
                "Treating ranks from different methods as interchangeable",
                "Compare what was measured before explaining why ranks differ.",
            ),
            (
                "Deciding from one trial",
                "Check whether the difference persists across reasonable evaluation partitions.",
            ),
        ),
        exercise=(
            "Does the shuffling result establish that removing vibration will cost 0.16 points?",
            "No. Shuffling measured the behavior of the old fitted model. The refitted model in the table lost only 0.01 on this holdout.",
        ),
        python=(
            "Compare the score drops under the two interventions.",
            """baseline = 0.82
for name, score in [("Shuffle", 0.66), ("Refit", 0.81)]:
    print(f"{name}: {baseline - score:.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Refitted recipe drop",
                    "Zero point eighty-two minus zero point eighty-one equals zero point zero one.",
                    "0.82",
                    "−",
                    "0.81",
                    "=",
                    "0.01",
                ),
            ),
        ),
    ),
    "handoff-and-monitoring": reviewed_lesson(
        question="What should the next team inspect when data quality changes?",
        meaning=(
            "A handoff explains how a trained workflow is expected to run, which inputs and outputs to monitor and who follows up when something changes.",
            "Separate diagnostics available immediately from outcomes that arrive later. Input coverage can trigger a data investigation before enough labels exist to estimate model error.",
        ),
        case=WorkedCase(
            "Missing vibration readings cross a monitoring limit",
            "The training reference has 10 missing vibration values among 1,000 inputs. In the current week there are 80 missing out of 1,000. The documented review limit is 5%.",
            ("Window", "Inputs", "Missing values", "Observed rate"),
            (("Training reference", "1,000", "10", "1%"), ("Current week", "1,000", "80", "8%")),
            "The current missing rate is above the review limit. Inspect the upstream vibration feed and fallback coverage. Wait for the current week's labels before claiming model error increased.",
        ),
        walkthrough=(
            (
                "Calculate the same measure",
                "Divide missing inputs by all expected inputs in each window. The rates are 1% and 8%.",
            ),
            (
                "Compare with the documented action",
                "The current rate exceeds the 5% review limit by three percentage points. Find which machines or batches contributed.",
            ),
            (
                "Follow up once labels mature",
                "Compare prediction performance and fallback outcomes in the changed cohort. Record the sequence from alert through data fix or model action.",
            ),
        ),
        why=(
            "Unclear alerts send responders searching for the original evaluation rules. A handoff records the denominator, threshold, owner and intended action next to the measurement.",
            "An input issue can be a collection fault with an operational repair. A quality alert alone does not show that retraining is needed.",
        ),
        read=(
            (
                "Check window and denominator",
                "Use expected readings and comparable populations. Show missing counts without counting periods when the sensor was not scheduled.",
            ),
            (
                "Check downstream impact",
                "Read fallback frequency and later label results by source, site or other group.",
            ),
        ),
        technical=(
            "Reference and monitoring windows can differ in prevalence, seasonality and available labels. Compare like with like when measuring performance or estimating drift.",
            "Monitor hard contract violations separately from statistical alerts. Define an owner and evidence needed before choosing a change to the model.",
        ),
        adapt=(
            (
                "Record the expected input contract",
                "Write units, allowable gaps and fallback rules beside the monitored feature.",
            ),
            (
                "Document the response",
                "Specify who investigates a threshold crossing and which data and outcome comparisons they should run.",
            ),
        ),
        pitfalls=(
            (
                "Treating every data alert as model degradation",
                "Check the input source, then measure labelled errors when possible.",
            ),
            (
                "Changing thresholds after each inconvenient alert",
                "Document why a threshold changes and validate the new rule.",
            ),
        ),
        exercise=(
            "Only half the expected sensors reported this week. What denominator should the missingness monitor use?",
            "Use the expected inputs if the measure is feed coverage. Also report how many entries were received and explain any scheduling exceptions.",
        ),
        python=(
            "Check current coverage against the documented review limit.",
            """limit = 0.05
for window, missing in [("Reference", 10), ("Current", 80)]:
    rate = missing / 1000
    print(f"{window}: {rate:.0%}, review {rate > limit}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Current missingness",
                    "Eighty missing out of one thousand equals eight percent.",
                    fraction("80", "1000"),
                    "=",
                    "8%",
                ),
            ),
        ),
    ),
    "learning-curves-and-capacity": reviewed_lesson(
        question="Would more data, a richer model or a different recipe make the larger difference?",
        meaning=(
            "A learning curve plots training and validation scores as the fitted sample grows. The gap shows how much performance on seen rows exceeds performance on the evaluation rows.",
            "Watch how both curves move. Improvements with additional training data can make more data worth testing. Flat curves can point to limits in the features, model capacity or label quality.",
        ),
        case=WorkedCase(
            "Validation improves as the training set grows",
            "Fit the same recipe on three increasing training sample sizes. Use the same validation design throughout.",
            ("Training rows", "Training accuracy", "Validation accuracy", "Gap"),
            (
                ("100", "98%", "70%", "28 points"),
                ("500", "94%", "79%", "15 points"),
                ("2,000", "91%", "84%", "7 points"),
            ),
            "Validation rises from 70% to 84% and the gap shrinks. More representative training data helped within the observed range. Another increase still needs evaluation.",
        ),
        walkthrough=(
            (
                "Compute the two curves",
                "At each size, fit only to the selected training rows and measure both scores. Keep evaluation support comparable.",
            ),
            (
                "Read changes in the gap",
                "The gap falls from 28 to seven percentage points. The decrease comes from both lower training accuracy and higher validation accuracy.",
            ),
            (
                "Choose what to try next",
                "Compare another training size or a simpler recipe with the same validation design. Check whether persistent errors are associated with labels or missing features.",
            ),
        ),
        why=(
            "The curve can prevent expensive tuning that addresses the wrong limitation. A model that overfits a tiny sample can improve when more valid observations are added.",
            "If validation reaches a plateau, collecting more of the same records may provide limited gains. Inspect which inputs and groups still contribute errors.",
        ),
        read=(
            (
                "Read ensemble variation over splits",
                "Compare groups and labels at each size and show uncertainty across appropriate resamples.",
            ),
            (
                "Use comparable populations",
                "Avoid changing the holdout as training size changes unless that change is part of the study.",
            ),
        ),
        technical=(
            "Learning curves depend on how smaller subsets are selected. Time-dependent data and grouped rows require sampling schemes that preserve the evaluation boundary.",
            "A large train/validation gap can reflect overfitting, population shifts or a metric composition change. Inspect the recipe and partitions before settling on one explanation.",
        ),
        adapt=(
            (
                "Select meaningful sizes",
                "Use enough observations and outcome support for each fit. Record how subsets were chosen.",
            ),
            (
                "Compare capacity choices with identical splits",
                "Test a different model or regularization on the same curve design.",
            ),
        ),
        pitfalls=(
            (
                "Extrapolating the curve as a guarantee",
                "Observe performance at an additional size before claiming a gain.",
            ),
            (
                "Treating a flat validation average as one universal limit",
                "Inspect group errors, label quality and what the input can actually predict.",
            ),
        ),
        exercise=(
            "If both curves plateau at low accuracy, what should you investigate?",
            "Check feature and label limitations, task definition and whether the model has enough capacity. Keep the validation design fixed while comparing explanations.",
        ),
        python=(
            "Show the accuracy gaps from the three fits.",
            """results = [(100, 98, 70), (500, 94, 79), (2000, 91, 84)]
for size, training, validation in results:
    print(f"{size}: {training - validation} percentage points")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Gap at two thousand training rows",
                    "Ninety-one percent minus eighty-four percent is seven percentage points.",
                    "0.91",
                    "−",
                    "0.84",
                    "=",
                    "0.07",
                ),
            ),
        ),
    ),
    "train-serve-parity": reviewed_lesson(
        question="Does the deployed system apply the same transformation as the trained workflow?",
        meaning=(
            "Train–serve parity means the inputs seen by the deployed model have the same meaning and representation as those used for training. It includes units, missing values, ordering and fitted values.",
            "Test a known record end to end. Comparing raw schema alone often misses divergence during preprocessing.",
        ),
        case=WorkedCase(
            "Two imputation defaults lead to different model inputs",
            "The saved workflow fills missing speed with 12, then standardizes with center 15 and scale three. A serving implementation substitutes 15 for a missing speed.",
            ("Path", "Filled speed", "Scaled input"),
            (("Saved training transform", "12", "−1"), ("Serving fallback", "15", "0")),
            "The same missing raw measurement becomes two different values. Restore the original fitted fill step and test known records before comparing predictions.",
        ),
        walkthrough=(
            (
                "Find the first divergence",
                "Both paths start with missing speed. The filled values are already different before scaling.",
            ),
            (
                "Measure the transformed difference",
                "Twelve minus 15 divided by three gives negative one. Fifteen is at the center and becomes zero.",
            ),
            (
                "Test the saved recipe end to end",
                "Compare output features and predicted values for a known batch with missing, extreme and unknown fields.",
            ),
        ),
        why=(
            "A serving discrepancy can degrade performance even if the estimator and code version match. Monitoring the input contract helps find it early.",
            "Tracing intermediate features tells you which owner and component need to change, instead of treating every prediction difference as an estimator defect.",
        ),
        read=(
            (
                "Compare stages for a fixed record",
                "Check raw input, imputed values, feature order and final prediction.",
            ),
            (
                "Record expected fallback behavior",
                "Track how often it is used and inspect patterns that appear only after deployment.",
            ),
        ),
        technical=(
            "A saved pipeline packages fitted state and transformation order. If training and serving use different languages or representations, parity fixtures can verify equivalent behavior within a chosen numeric tolerance.",
            "Matching model features does not imply matching operating populations. Check monitoring for distribution changes separately.",
        ),
        adapt=(
            (
                "Use production-shaped fixtures",
                "Cover field order, missing values, unknown categories, time windows and units.",
            ),
            (
                "Compare exact and approximate fields appropriately",
                "Check feature names and categorical outputs exactly, and justify tolerance for floating-point values.",
            ),
        ),
        pitfalls=(
            (
                "Copying parameters only for the estimator",
                "Persist and verify the fitted preprocessing too.",
            ),
            (
                "Testing only clean rows",
                "Include fallback and boundary cases where independent implementations are most likely to diverge.",
            ),
        ),
        exercise=(
            "Both paths return the same predicted class on one record. Is the mismatch resolved?",
            "No. The inputs are different and another record may change decisions. Verify intermediate features and scores across cases.",
        ),
        python=(
            "Compare the two transformed values when the incoming speed is missing.",
            """center, scale = 15, 3
for name, fill in [("Saved transform", 12), ("Serving fallback", 15)]:
    print(f"{name}: {(fill - center) / scale:g}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Expected scaled input",
                    "Twelve minus fifteen, divided by three, equals negative one.",
                    fraction(row("12", "−", "15"), "3"),
                    "=",
                    "−1",
                ),
            ),
        ),
    ),
    "causal-aipw": reviewed_lesson(
        question="How does an observed outcome correct the outcome model's prediction?",
        meaning=(
            "Augmented inverse probability weighting combines a model for the outcome under each treatment with a model for treatment assignment. A row starts with the difference in its two predicted outcomes. Its observed outcome then supplies a weighted residual correction.",
            "The outcome correction comes from the arm the observation actually received. Compare propensity support and residuals before relying on the average correction.",
        ),
        case=WorkedCase(
            "Two observations contribute different residual corrections",
            "Use two illustrative rows with fitted outcome probabilities and treatment propensities. This example applies the score calculation without fitting the nuisance models.",
            (
                "Row",
                "Treatment",
                "Outcome",
                "Fitted outcomes treated, control",
                "Treatment propensity",
                "Score",
            ),
            (
                ("A", "Yes", "1", "0.70, 0.40", "0.50", "0.90"),
                ("B", "No", "0", "0.60, 0.30", "0.25", "0.70"),
            ),
            "The two scores average 0.80. This illustrates the arithmetic. Two observations do not support a credible treatment-effect estimate.",
        ),
        walkthrough=(
            (
                "Start with the outcome prediction contrast",
                "Both rows start with a difference of 0.30 between their predicted outcomes under the two treatments.",
            ),
            (
                "Use the observed arm",
                "A is treated. Add its residual of 0.30 divided by 0.50. B is untreated. Subtract its residual of negative 0.30 divided by the control probability of 0.75.",
            ),
            (
                "Average the scores",
                "The resulting contributions are 0.90 and 0.70. Keep counts and inspect the distribution of contributions in a real evaluation.",
            ),
        ),
        why=(
            "An outcome model alone may systematically miss certain observed cases. The weighted correction incorporates that evidence.",
            "When treatment assignment is almost deterministic, weights can amplify small residual errors. Review overlap and any propensity clipping.",
        ),
        read=(
            (
                "Read nuisance predictions and support",
                "Check whether both outcome models and the propensity estimates have evidence for relevant groups.",
            ),
            (
                "Inspect numerical influence",
                "Review the largest residual corrections, clipping, and sensitivity to design choices.",
            ),
        ),
        technical=(
            "Double robustness refers to a consistency property under suitable identification and estimation conditions when either the outcome model family or propensity model is correctly specified. It does not protect against unmeasured confounding or absent treatment overlap.",
            "Cross-fitting can help limit reuse of the same data for nuisance fitting and score evaluation. Use a procedure and uncertainty estimate appropriate to your design.",
        ),
        adapt=(
            (
                "Define treatment, outcome and eligible covariates",
                "Use pre-treatment variables and document the feasible actions in each part of the population.",
            ),
            (
                "Check fit and evaluation boundaries",
                "Choose a valid nuisance-fitting strategy, review support and report uncertainty and sensitivity.",
            ),
        ),
        pitfalls=(
            (
                "Treating double robustness as universal protection",
                "Check the design assumptions before diagnosing either model.",
            ),
            (
                "Ignoring extreme corrections",
                "Review propensity tails and what observations dominate the result.",
            ),
        ),
        exercise=(
            "If a treated row's propensity falls from 0.50 to 0.25 with the same residual, what changes?",
            "The correction doubles. Large weights are a reason to investigate overlap and stability.",
        ),
        python=(
            "Calculate the row scores using the observed treatment arm.",
            """rows = [(1, 1, 0.70, 0.40, 0.50), (0, 0, 0.60, 0.30, 0.25)]
for treatment, outcome, treated_mean, control_mean, propensity in rows:
    correction = ((outcome - treated_mean) / propensity if treatment else
                  -(outcome - control_mean) / (1 - propensity))
    print(f"Score: {treated_mean - control_mean + correction:.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Treated row's score",
                    "The predicted contrast is zero point three. Add the observed treated residual divided by its treatment probability.",
                    "0.30",
                    "+",
                    fraction(parens("1", "−", "0.70"), "0.50"),
                    "=",
                    "0.90",
                ),
            ),
        ),
    ),
    "causal-ate-backdoor": reviewed_lesson(
        question="How do you combine comparable treatment contrasts for a target population?",
        meaning=(
            "Backdoor adjustment uses pre-treatment variables to compare the actions among comparable observations. Standardization then weights the group-specific contrasts according to the population whose average effect you want.",
            "The treated and untreated groups may have different mixes of those variables. Applying a single target mix avoids treating those composition differences as an effect.",
        ),
        case=WorkedCase(
            "Standardize results across two operating sites",
            "Assume site is a justified adjustment variable for this example and both actions are observed. The target population is 60% Site A and 40% Site B.",
            ("Site", "Treated successes", "Control successes", "Site contrast"),
            (("A", "12 of 20", "16 of 40", "20 points"), ("B", "27 of 30", "8 of 10", "10 points")),
            "The standardized contrast is 16 percentage points under the stated mix and assumptions. The unadjusted treated-versus-control difference is 30 points because their site compositions differ.",
        ),
        walkthrough=(
            (
                "Compare the actions inside each site",
                "A's observed rates are 60% and 40%. B's are 90% and 80%. Both action groups are represented at each site.",
            ),
            (
                "Use one target mix",
                "Multiply A's 20-point contrast by 60% and B's 10-point contrast by 40%. Add the contributions to obtain 16 points.",
            ),
            (
                "Compare with the unadjusted result",
                "There are 39 successes in 50 treated and 24 in 50 controls, giving 78% and 48%. That raw comparison uses a different mix of sites for each arm.",
            ),
        ),
        why=(
            "Treatments can be concentrated in higher-baseline sites. Standardizing to one population helps separate site composition from comparisons within site.",
            "Changing the target population changes the estimated average when effects differ across groups. State whose average you are reporting.",
        ),
        read=(
            (
                "Verify the proposed adjustment set",
                "Check which variables affect assignment and outcome, and ensure they were measured before treatment.",
            ),
            (
                "Check source and target overlap",
                "Inspect both actions inside every group and show the chosen target weights.",
            ),
        ),
        technical=(
            "The standardized contrast has a causal interpretation when consistency, appropriate exchangeability and positivity hold for the target population and adjustment set.",
            "Sparse or continuous covariate spaces can require a fitted outcome model rather than raw cell means. Assess extrapolation and report uncertainty.",
        ),
        adapt=(
            (
                "Write the estimand first",
                "Name the two actions, outcome and target population, then choose the adjustment design.",
            ),
            (
                "Keep the audit table",
                "Report conditional contrasts, treatment support, group weights and an uncertainty measure suited to the design.",
            ),
        ),
        pitfalls=(
            (
                "Weighting each treatment group by its own site mix",
                "Use the same target mix when making the contrast.",
            ),
            (
                "Adjusting for consequences of treatment",
                "Review variable timing and causal diagram before adding adjustment fields.",
            ),
        ),
        exercise=(
            "What would the standardized contrast be if both target sites had equal weight?",
            "Fifteen percentage points, the average of the two site contrasts. That answers a different population question.",
        ),
        python=(
            "Compare a site-standardized difference with the pooled difference.",
            """sites = [((12, 20), (16, 40), 0.6), ((27, 30), (8, 10), 0.4)]
standardized = sum(weight * (treated[0] / treated[1] - control[0] / control[1])
                   for treated, control, weight in sites)
print(f"Standardized: {standardized:.0%}")
print(f"Pooled: {39 / 50 - 24 / 50:.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Standardized contrast",
                    "Sixty percent times twenty percentage points plus forty percent times ten percentage points gives sixteen percentage points.",
                    "0.60",
                    "×",
                    "0.20",
                    "+",
                    "0.40",
                    "×",
                    "0.10",
                    "=",
                    "0.16",
                ),
            ),
        ),
    ),
    "causal-bundle-boundary": reviewed_lesson(
        question="What needs to be restored before estimating an effect again?",
        meaning=(
            "A causal bundle stores a fitted causal plan and metadata about the method and assumptions. The tabular data, roles and split belong to the Session workflow and need separate restoration.",
            "Replay the original outcome and treatment encoding on compatible rows. The presence of a fitted plan does not establish the validity of its assumptions on a new population.",
        ),
        case=WorkedCase(
            "Two saved artifacts reconstruct a causal workflow",
            "An analyst fits a native T-learner with a numeric outcome. A reviewer gets the dataset checkpoint and the causal bundle.",
            ("Artifact", "Check", "Role"),
            (
                ("Session state", "Rows, roles and split", "Reconstruct the evaluation population"),
                ("meta.json", "Method and recorded assumptions", "Understand what was fitted"),
                (
                    "causal_plan.joblib",
                    "Saved compatible model state",
                    "Apply the fitted causal plan",
                ),
            ),
            "Restore the intended rows and split separately from the fitted plan. Then verify a known estimate under the same treatment coding and preprocessing.",
        ),
        walkthrough=(
            (
                "Rebuild the tabular context",
                "Inspect the dataset identity, covariates, treatment levels and outcome definition before estimating.",
            ),
            (
                "Check the artifact type",
                "Read the metadata format and backend. Use a trusted bundle and the relevant dependencies.",
            ),
            (
                "Verify a known result",
                "Compare a reproducible estimate and the supported evaluation partition after restoring the plan.",
            ),
        ),
        why=(
            "A causal estimate can move when treatment coding, population or model state changes. Restoring only one artifact can make the difference hard to diagnose.",
            "An explicit restore procedure helps reviewers check which assumptions and models apply to which run.",
        ),
        read=(
            (
                "Read the bundle manifest",
                "Check recorded method, assumptions, treatment encoding and input contract.",
            ),
            (
                "Review state separately",
                "Verify that the Session contains the intended rows and split and that the fitted plan is present.",
            ),
        ),
        technical=(
            "A causal plan can contain fitted nuisance models and backend-specific state. Serialized models need compatible dependencies and trusted provenance.",
            "Assumptions recorded in an artifact are part of the analysis record. Loading it does not revalidate overlap, confounding or the intended estimand for a new cohort.",
        ),
        adapt=(
            (
                "Record versions and input roles",
                "Save the data snapshot, treatment coding, outcome, assumptions and dependency versions.",
            ),
            (
                "Add a replay check",
                "Compare the estimate, selected partition and fitted contract against a known result.",
            ),
        ),
        pitfalls=(
            (
                "Using a generic Session checkpoint as the causal bundle",
                "Restore the appropriate artifact for each type of state.",
            ),
            (
                "Interpreting a successful load as causal validation",
                "Re-check identification assumptions when the data or question changes.",
            ),
        ),
        exercise=(
            "The fitted plan loads after the meanings of the treatment codes changed. Can you reuse the old interpretation?",
            "No. Reconcile old and new codes, and verify that the two compared actions and covariates still match.",
        ),
        python=(
            "Fit a small native plan and inspect the two bundle files.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame([(x, t, x + 2 * t) for x in range(20) for t in (0, 1)],
                     columns=["x", "treatment", "outcome"])
session = Session.ingest(frame).set_roles({"x": "feature", "treatment": "ignore", "outcome": "target"})
session.split(test_size=0.25, random_state=7)
session.causal.declare_assumptions(treatment="treatment", outcome="outcome", confounders=["x"],
                                  acknowledge_unconfoundedness=True, acknowledge_positivity=True)
session.causal.fit(method="t_learner", bootstrap_samples=0)
with TemporaryDirectory() as folder:
    path = session.causal.save_bundle(Path(folder) / "causal")
    print(sorted(item.name for item in path.iterdir()))""",
        ),
    ),
    "causal-dowhy": reviewed_lesson(
        question="What part of the causal analysis does the declared graph supply?",
        meaning=(
            "A DoWhy workflow separates a causal model, an identification question, an estimate and refutation checks. BuildML's adapter works from declared confounders. It does not discover the correct causal graph from the table.",
            "Treat the graph as a statement of domain assumptions. Review which paths it includes and what it leaves out before interpreting the estimate.",
        ),
        case=WorkedCase(
            "Baseline load belongs in the graph if it affects both assignment and outcome",
            "A team compares additional maintenance with normal scheduling. Higher baseline load influences both which machines get the extra work and whether they fail later.",
            ("Relationship", "Timing", "Graph implication"),
            (
                (
                    "Baseline load → Extra maintenance",
                    "Before treatment",
                    "Assignment may depend on baseline",
                ),
                ("Baseline load → Failure", "Baseline to outcome", "Potential confounding"),
                ("Extra maintenance → Failure", "Treatment to outcome", "Effect of interest"),
            ),
            "The graph needs the baseline path for the proposed adjustment. A successful fit or refutation check cannot reveal a missing factor the analyst did not declare.",
        ),
        walkthrough=(
            (
                "Specify the assumed paths",
                "Place measured baseline load before treatment and outcome. Identify the treatment and outcome as separate nodes.",
            ),
            (
                "Review the identification step",
                "Check the proposed adjustment set against the assignment process and whether both treatments were feasible within relevant baseline conditions.",
            ),
            (
                "Interpret estimation and refutation separately",
                "Use model estimates under those assumptions and sensitivity checks to look for fragility. They do not prove the graph is complete.",
            ),
        ),
        why=(
            "A backend can automate calculations while preserving, rather than resolving, assumptions supplied by the analyst.",
            "Writing the graph down lets others question the adjustment before the numerical result is used to support a decision.",
        ),
        read=(
            (
                "Inspect the declared roles",
                "Check the treatment, outcome and pre-treatment variables used to construct the graph.",
            ),
            (
                "Read estimates with refutation details",
                "Note the fitted partition, chosen backend, identified contrast and sensitivity test used.",
            ),
        ),
        technical=(
            "Backdoor adjustment needs a sufficient set of pre-treatment variables for the proposed graph and overlap in the target population.",
            "Refutations probe specific violations or instability. For example, a placebo treatment check tests behavior under a changed treatment variable. It does not establish that every unmeasured factor has been addressed.",
        ),
        adapt=(
            (
                "Draw the actual assignment mechanism",
                "Name factors that influence both assignment and outcome, with their measurement times.",
            ),
            (
                "Record assumptions with the result",
                "Keep the graph, adjusted variables, target population and checks together.",
            ),
        ),
        pitfalls=(
            (
                "Treating the backend as graph discovery",
                "Review and justify paths with data and domain owners.",
            ),
            (
                "Using a post-treatment measurement as a baseline",
                "Match adjustment variables to the proposed timing and design.",
            ),
        ),
        exercise=(
            "Can a well-behaved placebo check rule out an unrecorded confounder?",
            "No. It checks a particular alternative or perturbation. The omitted variable remains an assumption to address.",
        ),
        python=(
            "Inspect which declared baseline variables point to both treatment and outcome in the example graph.",
            """edges = [
    ("baseline_load", "maintenance"),
    ("baseline_load", "failure"),
    ("maintenance", "failure"),
]
assigners = {source for source, target in edges if target == "maintenance"}
predictors = {source for source, target in edges if target == "failure"}
print("Declared common causes:", sorted(assigners & predictors))""",
        ),
    ),
    "causal-econml": reviewed_lesson(
        question="What does an average effect hide about different parts of a population?",
        meaning=(
            "The EconML adapter offers methods for estimating treatment effects, including conditional effects. A conditional effect asks how a treatment contrast varies with stated covariates under the identification assumptions.",
            "Inspect support before using those differences. A subgroup with little evidence for one treatment arm can receive a precise-looking estimate that is mostly model extrapolation.",
        ),
        case=WorkedCase(
            "A population average combines different expected savings",
            "A fitted effect model returns illustrative savings for comparable low-load and high-load machines. The deployment population is 20% high-load machines.",
            ("Operating group", "Population share", "Estimated saved minutes"),
            (("High load", "20%", "8"), ("Low load", "80%", "2")),
            "The average is 3.2 minutes under this mix. A site with more high-load machines can have a different average even when the conditional estimates stay the same.",
        ),
        walkthrough=(
            (
                "Read each conditional estimate",
                "Check which covariates define the high-load and low-load groups and whether both treatments appear in each group.",
            ),
            (
                "Use the stated population weights",
                "Multiply eight minutes by 0.20 and two by 0.80. Their sum is 3.2 minutes.",
            ),
            (
                "Compare uncertainty before using a policy",
                "Examine the reliability and support for each estimate, then include intervention costs and operational constraints before deciding.",
            ),
        ),
        why=(
            "An overall estimate can conceal where intervention is most valuable or where evidence is weakest.",
            "Reporting the reference population keeps estimates comparable when sites have different operating mixes.",
        ),
        read=(
            (
                "Check estimated versus observed quantities",
                "Read treatment support, prediction targets and the design behind each conditional estimate.",
            ),
            (
                "Inspect uncertainty and weighting",
                "Keep subgroup support and the reference population visible when reporting differences.",
            ),
        ),
        technical=(
            "Double machine learning uses nuisance estimates and orthogonalized scores to reduce sensitivity to some nuisance estimation errors. That does not remove identification requirements or make unmeasured confounding harmless.",
            "The adapter's methods have different inputs and output purposes. Read the specific estimator's assumptions before using a conditional-effect or policy prediction.",
        ),
        adapt=(
            (
                "Choose covariates and target group deliberately",
                "Explain which pre-treatment differences may change the effect and where the action is feasible.",
            ),
            (
                "Validate the intended comparison",
                "Check overlap, nuisance fit and sensitivity, then state the population and assumptions with any estimate.",
            ),
        ),
        pitfalls=(
            (
                "Extrapolating an apparent subgroup gain",
                "Check actual treatment support at the proposed decision conditions.",
            ),
            (
                "Using an average from another site unweighted",
                "Standardize to the relevant population only when the transport assumptions can be justified.",
            ),
        ),
        exercise=(
            "What is the weighted average if half the target machines are high load?",
            "Five minutes, using the average of eight and two under the same conditional estimates.",
        ),
        python=(
            "Weight the illustrative conditional estimates using the deployment mix.",
            """effects = [(0.20, 8), (0.80, 2)]
print(f"Weighted effect: {sum(weight * effect for weight, effect in effects):.1f} minutes")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Population average",
                    "Twenty percent times eight minutes plus eighty percent times two minutes equals three point two minutes.",
                    "0.20",
                    "×",
                    "8",
                    "+",
                    "0.80",
                    "×",
                    "2",
                    "=",
                    "3.2",
                ),
            ),
        ),
    ),
    "causal-ipw": reviewed_lesson(
        question="How does the probability of treatment change each observation's contribution?",
        meaning=(
            "Inverse probability weighting gives greater weight to observations that received an action less often taken under their measured conditions. It uses the probability of the observed action as the denominator.",
            "Small probabilities can create large weights. Check overlap and what the largest weights represent before relying on the estimate.",
        ),
        case=WorkedCase(
            "The same outcome carries different weight at two sites",
            "The supplied treatment propensity is 0.25 at A and 0.75 at B. Apply the row-score form of the native estimator, averaging over all four illustrative rows.",
            ("Site", "Treatment", "Outcome", "Signed contribution"),
            (
                ("A", "Yes", "1", "4"),
                ("B", "Yes", "1", "About 1.33"),
                ("A", "No", "0", "0"),
                ("B", "No", "1", "−4"),
            ),
            "The mean contribution is about 0.333 in this illustration. It is sensitive to the stated propensities, and four rows cannot establish a dependable effect.",
        ),
        walkthrough=(
            (
                "Read probabilities for each observed action",
                "A treated case uses its treatment propensity of 0.25. An untreated B case uses its control probability of 0.25.",
            ),
            (
                "Apply the sign convention",
                "Add weighted outcomes from treated rows and subtract weighted outcomes from untreated rows. The observed zero contributes zero.",
            ),
            (
                "Average the row scores",
                "The contributions of plus four and minus four cancel. The remaining score of about 1.33 divided by four gives about 0.333.",
            ),
        ),
        why=(
            "When groups receive different actions at different rates, a pooled average can compare different populations. Weighting tries to rebalance the observed evidence under its assumptions.",
            "Low overlap can make an estimate depend on very few cases. Inspect weights and uncertainty rather than trusting a plausible-looking point estimate.",
        ),
        read=(
            (
                "Check overlap and treatment coding",
                "Inspect propensity distributions in both arms and verify which value means treatment.",
            ),
            (
                "Review influential rows",
                "Report extreme or clipped weights and compare results under justified design or sensitivity choices.",
            ),
        ),
        technical=(
            "The worked example averages signed inverse-weighted row scores, matching the native row-score form. Separately normalizing weights per arm is another estimator and can differ in finite samples.",
            "Clipping propensities reduces extreme contributions but changes the calculation. Identification still requires an adequate adjustment design and overlap.",
        ),
        adapt=(
            (
                "Fit propensity from appropriate covariates",
                "Use pre-treatment variables and record the population in scope.",
            ),
            (
                "Audit weight stability",
                "Keep an overlap summary, explain clipping and assess uncertainty at the appropriate observation unit.",
            ),
        ),
        pitfalls=(
            (
                "Dividing a control outcome by the treatment probability",
                "Use the probability of its observed control action.",
            ),
            (
                "Treating clipping as a fix for no overlap",
                "Consider a supported population or stronger data rather than hiding unsupported comparisons.",
            ),
        ),
        exercise=(
            "Which row receives greater weight, a treatment at propensity 0.25 or a treatment at propensity 0.75?",
            "The treatment at 0.25 receives weight four. The one at 0.75 receives weight four thirds.",
        ),
        python=(
            "Apply the signed weights and average the four row contributions.",
            """rows = [(1, 1, .25), (1, 1, .75), (0, 0, .25), (0, 1, .75)]
scores = [y / e if treated else -y / (1 - e) for treated, y, e in rows]
print("Scores:", [f"{score:.2f}" for score in scores])
print(f"Mean score: {sum(scores) / len(scores):.3f}")""",
        ),
        equations=(
            equation(
                "Signed contribution for one row",
                "Add the outcome divided by treatment probability for a treated row. Subtract it divided by control probability for an untreated row.",
                "w",
                "=",
                fraction(row("T", "×", "Y"), "e"),
                "−",
                fraction(row(parens("1", "−", "T"), "×", "Y"), row("1", "−", "e")),
            ),
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Untreated contribution at Site B",
                    "Negative one divided by the control probability one quarter equals negative four.",
                    "−",
                    fraction("1", row("1", "−", "0.75")),
                    "=",
                    "−4",
                ),
            ),
        ),
    ),
    "causal-t-learner": reviewed_lesson(
        question="How do two outcome predictions become a conditional contrast?",
        meaning=(
            "A T-learner fits a separate outcome model for each treatment arm. Evaluate both fitted models for the same input row. Their difference estimates the conditional contrast under the study's assumptions.",
            "Check whether both arms contain enough training observations in the relevant covariate range. One model may extrapolate much more than the other.",
        ),
        case=WorkedCase(
            "Two machines have different predicted treatment contrasts",
            "For each example group, compare model-predicted success probabilities under treatment and under control. Use groups A and B with target shares 40% and 60%.",
            ("Group", "Predicted control", "Predicted treatment", "Contrast"),
            (("A", "0.30", "0.55", "0.25"), ("B", "0.60", "0.64", "0.04")),
            "The target-weighted average is 0.124. Group A's larger predicted contrast is meaningful only to the extent that both fits have support and the causal assumptions hold.",
        ),
        walkthrough=(
            (
                "Fit an outcome model in each arm",
                "Use the treated rows for the treatment outcome model and untreated rows for the control model within the permitted training partition.",
            ),
            (
                "Predict both potential outcomes",
                "Apply both models to A and B. Subtract the control prediction from the treatment prediction for each group.",
            ),
            (
                "Average over the target mix",
                "Use weights 0.40 and 0.60 to get 0.124. Report both group contrasts if the decision needs to distinguish them.",
            ),
        ),
        why=(
            "An overall effect measure can hide groups with different estimated responses. Comparing both potential outcome predictions exposes what the model implies.",
            "Separate fits can behave differently when one treatment is underrepresented. Inspect their support and predictive errors.",
        ),
        read=(
            ("Inspect treatment-arm counts", "Check coverage for the covariates of each group."),
            (
                "Read both predictions",
                "A large contrast can arise from one model extrapolating. Examine the outcome models and related uncertainty.",
            ),
        ),
        technical=(
            "A T-learner averages the conditional contrast over the chosen prediction population to form an average. It relies on appropriate identification and outcome modelling assumptions.",
            "Observed prediction error measures only the arm each row received. It cannot directly validate the counterfactual prediction for that same row.",
        ),
        adapt=(
            (
                "Declare the evaluation population",
                "Use the same features and treatment coding in both arms and identify the groups where the effect will guide decisions.",
            ),
            (
                "Check both outcome fits",
                "Use appropriate holdouts within each arm and show where overlap or sample support is weak.",
            ),
        ),
        pitfalls=(
            (
                "Subtracting predictions for different covariate rows",
                "Evaluate the two fitted models on the same row.",
            ),
            (
                "Reading average error as direct evidence on a counterfactual",
                "Check the causal design and arm-specific support.",
            ),
        ),
        exercise=(
            "What if group A contains almost no treated training records?",
            "Its predicted treated outcome may be extrapolation. Inspect overlap and restrict, qualify or gather evidence before relying on that contrast.",
        ),
        python=(
            "Calculate both model contrasts and their population-weighted mean.",
            """groups = [(0.4, .30, .55), (0.6, .60, .64)]
contrasts = [treated - control for _, control, treated in groups]
print("Contrasts:", [f"{contrast:.2f}" for contrast in contrasts])
print(f"Average: {sum(group[0] * c for group, c in zip(groups, contrasts)):.3f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Weighted predicted contrast",
                    "Four tenths times zero point twenty-five plus six tenths times zero point zero four is zero point one two four.",
                    "0.40",
                    "×",
                    "0.25",
                    "+",
                    "0.60",
                    "×",
                    "0.04",
                    "=",
                    "0.124",
                ),
            ),
        ),
    ),
}
