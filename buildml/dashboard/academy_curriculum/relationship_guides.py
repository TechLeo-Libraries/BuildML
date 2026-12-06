"""Worked examples for interpreting feature relationships."""

from buildml.dashboard.academy_curriculum.equations import (
    equation,
    fraction,
    parens,
    root,
    row,
    sub,
    sup,
    word,
)
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RELATIONSHIP_LESSONS = {
    "categorical-association": reviewed_lesson(
        question="Do categories occur together more often than their individual frequencies suggest?",
        meaning=(
            "A contingency table counts observations for each pair of categories. The totals show how common each category is. The cells show how often the two labels appear together.",
            "To test independence, compare observed cells with counts expected from those totals. Inspect which cells account for the difference so one statistic does not hide the direction.",
        ),
        case=WorkedCase(
            "Online and phone requests resolve at different rates",
            "Two channels each handle 100 requests. Count requests closed within the intended window.",
            ("Channel", "Closed", "Still open", "Total"),
            (
                ("Online", "40", "60", "100"),
                ("Phone", "20", "80", "100"),
                ("Total", "60", "140", "200"),
            ),
            "The closed rates are 40% and 20%. Under independence, 30 per channel would close. The table shows an association, which could also reflect a different request mix.",
        ),
        walkthrough=(
            (
                "Find expected counts",
                "Multiply the row total by the column total and divide by the grand total. For online and closed, that gives 30.",
            ),
            (
                "Measure departures",
                "All four cells differ from their independence expectations by ten. Squaring and dividing by the corresponding expected counts gives a chi-square statistic of about 9.52 without continuity correction.",
            ),
            (
                "Describe the size and direction",
                "Cramér's V is about 0.218. Read the closure rates to see the direction. The unsigned statistic does not identify which channel closes more requests.",
            ),
        ),
        why=(
            "An overall closure rate of 30% hides the channel difference. Inspect the queue and request type before deciding what to change.",
            "A large sample can make a small departure statistically detectable. Report the underlying proportions and practical difference.",
        ),
        read=(
            (
                "Check support by cell",
                "Keep observed and expected counts visible. Combine categories only when the combined level represents a useful question.",
            ),
            (
                "Compare within groups",
                "Inspect request type, period or other plausible factors before interpreting an association.",
            ),
        ),
        technical=(
            "Pearson's chi-square statistic assumes independent observations for its usual test. Sparse expected cells can make the large-sample approximation unreliable. Repeated requests from the same customer can also violate independence.",
            "Cramér's V scales the statistic by sample size and table dimensions. It measures strength without a sign and is not an estimate of the effect of switching channels.",
        ),
        adapt=(
            (
                "Choose the same eligible population",
                "Use consistent request completion definitions across groups and count unresolved labels.",
            ),
            (
                "Use an analysis suitable for sparse or repeated data",
                "Check expected cell sizes and preserve the grouping structure when needed.",
            ),
        ),
        pitfalls=(
            (
                "Reading row percentages with the wrong denominator",
                "Check whether the table is normalized by channel, outcome or total.",
            ),
            (
                "Recommending a channel from this table alone",
                "Look at case mix and whether a causal comparison is possible.",
            ),
        ),
        exercise=(
            "Which two cells contribute most to the statistic?",
            "The two closed cells have expected count 30. Their equal absolute deviations receive more weight than deviations from expected count 70.",
        ),
        python=(
            "Compute the uncorrected Pearson statistic and Cramér's V.",
            """from math import sqrt
from scipy.stats import chi2_contingency

table = [[40, 60], [20, 80]]
statistic = chi2_contingency(table, correction=False).statistic
print(f"Chi-square: {statistic:.2f}")
print(f"Cramer's V: {sqrt(statistic / 200):.3f}")""",
        ),
        equations=(
            equation(
                "Expected cell under independence",
                "Multiply the row and column totals, then divide by the overall count.",
                sub("E", row("i", ",", "j")),
                "=",
                fraction(row(sub("n", "i"), "×", sub("n", "j")), "n"),
            ),
        ),
        worked_equations=(
            (
                equation(
                    "Expected online closures",
                    "One hundred times sixty divided by two hundred is thirty.",
                    fraction(row("100", "×", "60"), "200"),
                    "=",
                    "30",
                ),
            ),
        ),
    ),
    "confounding-and-subgroups": reviewed_lesson(
        question="Does the overall comparison tell the same story within comparable groups?",
        meaning=(
            "A pooled rate mixes differences within groups and differences in how often those groups appear. If one route handles more difficult cases, its overall rate can look worse even when it performs better within each group.",
            "Check plausible group variables that existed before the process you compare. A subgroup comparison can expose a reversal, but it can still miss unmeasured causes and requires enough observations.",
        ),
        case=WorkedCase(
            "One route handles most of the difficult requests",
            "Two support routes handle easy and hard requests. Count the share resolved on the first attempt.",
            ("Route", "Easy resolved", "Hard resolved", "Overall resolved"),
            (("A", "9 of 10", "36 of 90", "45 of 100"), ("B", "72 of 90", "3 of 10", "75 of 100")),
            "A resolves a higher share within both difficulty levels. B has the higher overall rate because it handles many more easy requests.",
        ),
        walkthrough=(
            (
                "Compare within difficulty",
                "For easy work, A resolves 90% and B 80%. For hard work, the rates are 40% and 30%.",
            ),
            (
                "Reconstruct the pooled rates",
                "A resolves 45 of 100. B resolves 75 of 100. The outcome depends on the relative size of the easy and hard groups.",
            ),
            (
                "Use comparable weights",
                "With a reference mix that is half easy and half hard, A would have a weighted rate of 65% and B 55%. State the reference population explicitly.",
            ),
        ),
        why=(
            "Using the pooled rate to allocate more hard cases to B would rely on evidence mostly from easy cases.",
            "The reversal prompts a check of dispatch rules. It does not establish what would happen if the same request changed routes.",
        ),
        read=(
            (
                "Check group definitions and support",
                "Look at counts for each route within difficulty. Large and small cells contribute differently.",
            ),
            (
                "Read the comparison target",
                "Separate observed pooled results from rates standardized to an explicit reference mix.",
            ),
        ),
        technical=(
            "A Simpson reversal can occur when group weights differ and rates vary across groups. The weighted standardization here aligns the measured difficulty mix.",
            "For causal adjustment, the conditioning set must suit the causal structure. A post-treatment variable or collider can introduce bias even when subgroup counts look balanced.",
        ),
        adapt=(
            (
                "Pick groups from the data-generating process",
                "Include factors that affect both assignment and outcome and were available before assignment.",
            ),
            (
                "Compare using meaningful weights",
                "Use an agreed target mix, show the raw cells and check overlap before interpreting results.",
            ),
        ),
        pitfalls=(
            (
                "Using only the headline rate",
                "Check meaningful subgroups and the mix that determines the headline.",
            ),
            (
                "Adjusting for every available field",
                "Review when each field is measured and whether it belongs in a causal adjustment set.",
            ),
        ),
        exercise=(
            "If both routes had the same mix of easy and hard work, would this particular reversal persist?",
            "No. A has a higher observed rate in both groups, so applying the same positive weights preserves that ordering.",
        ),
        python=(
            "Calculate observed and equal-mix rates for both routes.",
            """routes = {"A": [(9, 10), (36, 90)], "B": [(72, 90), (3, 10)]}
for name, pairs in routes.items():
    pooled = sum(hits for hits, _ in pairs) / sum(count for _, count in pairs)
    equal_mix = sum(hits / count for hits, count in pairs) / len(pairs)
    print(f"{name}: pooled {pooled:.0%}, equal mix {equal_mix:.0%}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Route A at equal difficulty mix",
                    "Average ninety and forty percent to obtain sixty-five percent.",
                    fraction(row("0.90", "+", "0.40"), "2"),
                    "=",
                    "65%",
                ),
            ),
        ),
    ),
    "derived-and-redundant-columns": reviewed_lesson(
        question="Which fields add information, and which restate another measurement?",
        meaning=(
            "A derived column is calculated from other fields. A redundant one repeats information already present in the design. Some redundancies are exact, such as a unit conversion. Others only hold in a particular source or period.",
            "Trace the rule before removing a field. A derived feature may express a useful relationship for a simple model, and an apparent duplicate could diverge when the business changes.",
        ),
        case=WorkedCase(
            "Gross line value repeats quantity times list price",
            "An order-line table contains units, list price and gross value before discounts. Compare an ordinary line, a bulk line and a cancelled line.",
            ("Line", "Units", "List price", "Gross value"),
            (("A", "2", "15", "30"), ("B", "5", "8", "40"), ("C", "0", "10", "0")),
            "The gross value agrees with the stated rule on all three lines. Retain its lineage. Check discounts and price adjustments before treating another monetary column as the same value.",
        ),
        walkthrough=(
            (
                "Verify the deterministic rule",
                "Multiply units by list price and compare with gross. Define a tolerance if the storage introduces rounding.",
            ),
            (
                "Check boundary cases",
                "With zero units the value is zero. Dividing gross by units would be undefined for that row, which shows that the relationship need not support reconstruction in both directions.",
            ),
            (
                "Choose useful inputs",
                "Test a sensible design on held-out data. A linear estimator may benefit from the product feature, while a field calculated after the decision could leak information.",
            ),
        ),
        why=(
            "Redundant fields can add unnecessary dimensionality or make feature attribution harder. Exact arithmetic also provides a practical check for data corruption.",
            "A derived value can contain post-outcome information. Inspect its availability time as well as its correlation with the target.",
        ),
        read=(
            (
                "Read provenance",
                "Find the inputs, aggregation period, units and business rule that generated the column.",
            ),
            (
                "Measure exceptions",
                "Inspect rows that violate the identity and find out whether they are expected under discounts, returns or missing data.",
            ),
        ),
        technical=(
            "An exact linear dependency can affect coefficient estimation in an unregularized linear model. A product is a deterministic dependency but generally not a linear duplicate of its components.",
            "A high correlation alone does not prove an identity. Check equality or known transformation under domains and missing-value policies.",
        ),
        adapt=(
            (
                "Recompute using source fields",
                "Compare expected and recorded values by time and source, and keep versions of the calculation rule.",
            ),
            (
                "Validate the design change",
                "Fit the intended recipes using the same partitions and inspect the effect of adding or dropping the field.",
            ),
        ),
        pitfalls=(
            (
                "Declaring redundancy from correlation alone",
                "Check the field definition and exceptions.",
            ),
            (
                "Dividing through zeros",
                "Keep undefined reconstructions explicit and use the original source inputs.",
            ),
        ),
        exercise=(
            "Another column stores net value after coupons. Can you drop it using this gross-value check?",
            "No. The case only confirms the gross rule. Net value can contain distinct information, and its availability time also needs checking.",
        ),
        python=(
            "Check gross value row by row without dividing through cancelled lines.",
            """lines = [(2, 15, 30), (5, 8, 40), (0, 10, 0)]
mismatches = [i for i, (units, price, gross) in enumerate(lines) if units * price != gross]
print("Mismatches:", mismatches)
print("Unit prices recoverable:", sum(units > 0 for units, _, _ in lines))""",
        ),
        equations=(
            equation(
                "Gross line value",
                "Multiply the number of units by list price.",
                word("gross"),
                "=",
                word("\u00a0units"),
                "×",
                word("price"),
            ),
        ),
    ),
    "dimensionality-reduction": reviewed_lesson(
        question="What do you trade away when you replace many inputs with a few coordinates?",
        meaning=(
            "Dimensionality reduction represents observations with fewer coordinates. A linear decomposition such as truncated SVD retains selected directions in a matrix. It can reduce storage or noise while losing details in the discarded directions.",
            "Decide how many components you need for the downstream task. A small reconstruction error is one piece of evidence. Predictive usefulness can depend on a low-variance direction that appears minor in the matrix.",
        ),
        case=WorkedCase(
            "A nearly rank-one interaction matrix",
            "Consider three feature directions whose singular values are 6, 2 and 1. Compare keeping the largest direction with keeping the two largest.",
            (
                "Retained directions",
                "Squared singular value total",
                "Share of squared matrix energy",
            ),
            (
                ("First only", "36", "36 of 41"),
                ("First two", "40", "40 of 41"),
                ("All three", "41", "41 of 41"),
            ),
            "Keeping the first two directions retains about 97.6% of the matrix's squared energy. The removed direction still needs checking if it carries information for the target.",
        ),
        walkthrough=(
            (
                "Square each singular value",
                "The three contributions are 36, four and one. Their total is 41.",
            ),
            (
                "Compare candidate sizes",
                "One component retains 36 of 41, about 87.8%. Two retain 40 of 41, about 97.6%.",
            ),
            (
                "Evaluate where it will be used",
                "Fit the reducer inside training, transform validation with the frozen mapping and compare performance, memory and reconstruction.",
            ),
        ),
        why=(
            "A smaller representation can make later models cheaper to train and serve. The representation can also hide a small but important direction.",
            "The fitted component coordinates alter the input contract. The downstream estimator needs the saved projection and the same input ordering.",
        ),
        read=(
            (
                "Check centering and scaling",
                "Understand whether energy refers to an uncentered matrix or variance of centered inputs.",
            ),
            (
                "Check downstream quality",
                "Compare retained energy, reconstruction and held-out error at the component counts you can afford.",
            ),
        ),
        technical=(
            "For a truncated SVD, the best rank-k approximation in squared Frobenius error drops the squared singular values beyond the retained rank. This energy calculation is not the same as centered PCA explained variance unless the underlying representation supports that interpretation.",
            "Different feature scales affect linear directions. Keep preprocessing and reducer fit inside the same training pipeline.",
        ),
        adapt=(
            (
                "Choose candidate component counts",
                "Consider matrix size and estimator constraints, then compare both representation and task outcomes.",
            ),
            (
                "Persist the fitted mapping",
                "Record feature order, preprocessing steps and the estimator that expects the projected columns.",
            ),
        ),
        pitfalls=(
            (
                "Fitting the reducer on all rows",
                "Fit train only even if the reducer does not use labels.",
            ),
            (
                "Using a retained-energy cutoff as proof of usefulness",
                "Compare with the downstream task on untouched data.",
            ),
        ),
        exercise=(
            "What squared reconstruction error remains if you keep only the first direction?",
            "The dropped squared contributions are four and one, so the remaining squared error is five.",
        ),
        python=(
            "Show the retained energy for the two choices.",
            """singular_values = [6, 2, 1]
energy = [value ** 2 for value in singular_values]
for k in (1, 2):
    print(f"{k} retained: {sum(energy[:k]) / sum(energy):.1%}")""",
        ),
        equations=(
            equation(
                "Retained squared energy",
                "Sum the squares of the first k singular values and divide by the sum of all squared singular values.",
                "R",
                parens("k"),
                "=",
                fraction(
                    row(("under", "∑", row("i", "≤", "k")), sup(sub("σ", "i"), "2")),
                    row(("under", "∑", "i"), sup(sub("σ", "i"), "2")),
                ),
            ),
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Energy using two components",
                    "Forty divided by forty-one is about ninety-seven point six percent.",
                    fraction("40", "41"),
                    "≈",
                    "97.6%",
                ),
            ),
        ),
    ),
    "feature-selection": reviewed_lesson(
        question="Which fitted inputs improve a decision enough to keep?",
        meaning=(
            "Feature selection chooses a subset of original inputs. A filter uses statistics such as scores or correlations, while a wrapper evaluates a model fitted with candidate subsets. Both select using training-side information.",
            "The best subset depends on your objective. A small change in predictive score may be outweighed by a feature's cost, availability or maintenance burden.",
        ),
        case=WorkedCase(
            "Adding a costly sensor improves accuracy by one case",
            "Two routes are compared on the same 100 validation inspections. The new sensor costs two units per inspection. A missed or wrong decision costs 40 units in this illustration.",
            ("Recipe", "Correct inspections", "Errors", "New sensor cost"),
            (("Existing fields", "88", "12", "0"), ("Plus new sensor", "89", "11", "200")),
            "The new sensor saves 40 error-cost units in this comparison but costs 200 to collect. With these costs it does not improve the stated objective.",
        ),
        walkthrough=(
            (
                "Keep the comparison fixed",
                "Fit each recipe using training rows and run both on the same 100 validation records.",
            ),
            (
                "Calculate the total cost",
                "The existing recipe costs 480 for 12 errors. The new recipe costs 440 for errors and 200 for sensor readings, or 640 in total.",
            ),
            (
                "Confirm the chosen recipe",
                "Keep the existing recipe under the stated costs. Check score uncertainty and use untouched test data for final assessment.",
            ),
        ),
        why=(
            "Every feature adds an input contract. Collecting, monitoring or explaining an input can cost more than a small validation gain.",
            "A model may still need a feature for decisive subgroups. Inspect paired error changes and avoid discarding a useful input solely from an aggregate screen.",
        ),
        read=(
            (
                "Check the candidate metrics",
                "Use comparable partitions and include acquisition costs or feature availability when relevant.",
            ),
            (
                "Inspect which cases changed",
                "Count gains and losses on paired observations. A single net improvement can hide changed errors in both directions.",
            ),
        ),
        technical=(
            "Supervised feature selection must be fitted within a training fold if it uses performance or labels. Repeated comparisons over many feature subsets can overfit selection.",
            "A filter may miss features that help in combination. A wrapper can discover them at greater evaluation cost. Use the method that matches the measured objective.",
        ),
        adapt=(
            (
                "Set eligibility before ranking",
                "Remove unavailable or post-outcome fields and record the cost of each remaining input.",
            ),
            (
                "Compare a small set of defensible recipes",
                "Use fold-local selection where applicable and reserve independent assessment.",
            ),
        ),
        pitfalls=(
            (
                "Selecting by the test scores",
                "Use training and validation for the choice, and an untouched test for the selected result.",
            ),
            (
                "Treating gain as causal importance",
                "A selected feature helped the fitted recipe under this evaluation. That does not establish what changing the feature would do.",
            ),
        ),
        exercise=(
            "The sensor cost drops to 0.20 per inspection. Which recipe costs less under these outcomes?",
            "The new recipe costs 440 for errors plus 20 for readings, or 460. The existing recipe costs 480. Verify this choice independently.",
        ),
        python=(
            "Compare the total error and acquisition cost at validation.",
            """for name, errors, sensor_cost in [("Existing", 12, 0), ("Plus sensor", 11, 200)]:
    print(f"{name}: {errors * 40 + sensor_cost} units")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Cost with the sensor",
                    "Eleven errors times forty units plus two hundred for readings equals six hundred and forty.",
                    "11",
                    "×",
                    "40",
                    "+",
                    "200",
                    "=",
                    "640",
                ),
            ),
        ),
    ),
    "interaction-effects": reviewed_lesson(
        question="Does one input change the effect of another?",
        meaning=(
            "An interaction lets the relationship with one feature depend on another feature. In a linear model, a product term can let two groups have different slopes instead of forcing parallel lines.",
            "Interpret a main effect at the reference value of the other input. Use predictions at concrete feature combinations to explain the result.",
        ),
        case=WorkedCase(
            "Training hours affect two machine modes differently",
            "A small linear model predicts jobs per hour after training. Standard mode gains one job per hour for each hour of training. Assisted mode gains three, starting from a lower baseline.",
            ("Mode", "At zero training hours", "At two training hours", "Change"),
            (("Standard", "6", "8", "2"), ("Assisted", "4", "10", "6")),
            "Assisted mode starts two jobs per hour behind and ends two ahead after two hours. A single mode offset would miss the crossover.",
        ),
        walkthrough=(
            (
                "Read the two intercepts",
                "At zero training hours the product term vanishes. Standard starts at six and assisted starts at four.",
            ),
            (
                "Compare the slopes",
                "Standard gains one job per hour per training hour. The assisted slope is that same one plus two from the interaction.",
            ),
            (
                "Read both conditions together",
                "After two training hours the predicted values are eight and ten. Report which mode and training time those figures describe.",
            ),
        ),
        why=(
            "An average effect can hide a different response across groups. If you plan to assign training differently, show the model's predicted changes where that decision will be made.",
            "Interactions increase model flexibility and data requirements. Confirm the pattern on held-out data before relying on an apparent crossover.",
        ),
        read=(
            (
                "Compare predictions rather than one coefficient",
                "Plot representative points or slopes within each mode. Show the observed range of training hours.",
            ),
            (
                "Check support across combinations",
                "If one group has very few observations at high hours, its fitted slope can be unstable there.",
            ),
        ),
        technical=(
            "With a binary mode indicator, a product term modifies the slope for the indicated mode. Centering the numeric variable changes the main effect's reference value, while the fitted predictions can stay the same.",
            "The interaction describes the fitted relationship. Confounding and selection can still limit causal interpretation.",
        ),
        adapt=(
            (
                "Choose a plausible interaction",
                "Use a substantive reason to expect different slopes, and include the corresponding main effects where appropriate.",
            ),
            (
                "Check coverage and stability",
                "Validate across groups, plot realistic feature combinations and compare with a simpler recipe.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting the mode coefficient as a fixed effect at all hours",
                "Evaluate the mode comparison at the training hours you care about.",
            ),
            (
                "Adding every possible product",
                "Limit complexity using training evidence and inspect risk in sparse combinations.",
            ),
        ),
        exercise=(
            "How many jobs per hour does assisted mode predict after one hour?",
            "Seven. Standard mode also predicts seven at that point, halfway through the crossover.",
        ),
        python=(
            "Calculate the four predictions from the model in the case.",
            """for mode, flag in [("Standard", 0), ("Assisted", 1)]:
    scores = [6 + hours - 2 * flag + 2 * hours * flag for hours in (0, 2)]
    print(mode, scores)""",
        ),
        equations=(
            equation(
                "Mode and hours interaction",
                "Start at six, add hours, subtract two for assisted mode and add two times hours for assisted mode.",
                "ŷ",
                "=",
                "6",
                "+",
                "t",
                "−",
                "2",
                "×",
                "g",
                "+",
                "2",
                "×",
                "t",
                "×",
                "g",
            ),
        ),
    ),
    "mutual-information": reviewed_lesson(
        question="How much uncertainty about an outcome does a feature remove?",
        meaning=(
            "Mutual information measures how much knowing one variable reduces uncertainty about another. It can capture relationships that do not have one linear direction.",
            "Use the estimate to find candidates for review. Dependence does not tell you whether a feature is available before prediction or whether it will help a held-out model.",
        ),
        case=WorkedCase(
            "An equipment family partly predicts a fault",
            "Twenty observations are evenly split across two families. Each family has a different number of faults.",
            ("Equipment family", "Faults", "No fault", "Total"),
            (("A", "8", "2", "10"), ("B", "2", "8", "10"), ("All", "10", "10", "20")),
            "The whole outcome is evenly split, with one bit of uncertainty. Within either family, the remaining uncertainty is about 0.722 bits. Family therefore removes about 0.278 bits in this empirical table.",
        ),
        walkthrough=(
            (
                "Calculate the overall outcome distribution",
                "Ten of 20 observations are faults. An evenly balanced binary outcome has one bit of entropy.",
            ),
            (
                "Read the distribution inside each family",
                "Both groups have an 80% majority outcome, giving the same binary entropy even though the majority label is different.",
            ),
            (
                "Remove the remaining uncertainty",
                "Take the difference between the overall entropy and the weighted within-family entropy. Here both family weights are one half.",
            ),
        ),
        why=(
            "A frequency table makes clear what information an estimate summarizes. This can help you spot a feature worth investigating even if a linear association is weak or meaningless.",
            "Rare or nearly unique feature levels can inflate an empirical estimate. Review sample support before ranking a high-cardinality field highly.",
        ),
        read=(
            (
                "Check observed counts",
                "Inspect full and conditional outcomes and note sparse levels.",
            ),
            (
                "Read the scale and estimator",
                "Compare estimates in the same units and under the same treatment of discrete or continuous inputs.",
            ),
        ),
        technical=(
            "For discrete variables, estimating from a frequency table uses empirical probabilities. A natural logarithm yields nats and a base-two logarithm yields bits. Estimates from small tables can be biased upward.",
            "Continuous estimates can depend on neighbours, ties and preprocessing. An observed estimate near zero does not prove independence under those constraints.",
        ),
        adapt=(
            (
                "Select the feature and estimator",
                "Decide whether the values are categories or measurements, and use a method appropriate to that representation.",
            ),
            (
                "Check what the feature contributes",
                "Fit any screening inside training and compare the shortlisted input in a held-out model.",
            ),
        ),
        pitfalls=(
            (
                "Reading mutual information as signed",
                "Use plots or group rates to see which conditions raise or lower the outcome.",
            ),
            (
                "Treating an identifier's high score as proof of value",
                "Check cardinality, leakage and performance on unfamiliar entities.",
            ),
        ),
        exercise=(
            "What happens if A and B each have five faults and five non-faults?",
            "Knowing the family does not reduce uncertainty in that table. Its empirical mutual information is zero.",
        ),
        python=(
            "Calculate mutual information from the discrete labels and convert nats to bits.",
            """from math import log
from sklearn.metrics import mutual_info_score

families = ["A"] * 10 + ["B"] * 10
outcomes = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8
print(f"Mutual information: {mutual_info_score(families, outcomes) / log(2):.3f} bits")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Empirical information from family",
                    "One bit minus about zero point seven two two bits gives about zero point two seven eight bits.",
                    "1",
                    "−",
                    "0.722",
                    "≈",
                    "0.278",
                    word(" bits"),
                ),
            ),
        ),
    ),
    "non-linearity-and-binning": reviewed_lesson(
        question="Where does the outcome change fastest along the feature range?",
        meaning=(
            "A nonlinear relationship changes with the feature value. Binned outcome summaries help show where a rate is flat, rises or turns, without assuming a straight line.",
            "A bin is a summary of the observations it contains. It can smooth useful detail or create an apparent jump at an arbitrary edge. Read the counts and try nearby cuts before interpreting a change.",
        ),
        case=WorkedCase(
            "Risk stays flat until the upper pressure band",
            "Divide the observed pressure range into three decision bands and count the fault outcomes in each.",
            ("Pressure band", "Inspections", "Faults", "Observed rate"),
            (
                ("Below 30", "50", "10", "20%"),
                ("30 to below 50", "50", "10", "20%"),
                ("50 and above", "50", "30", "60%"),
            ),
            "The two lower bands have the same observed rate. The upper rate is three times as large. Check finer pressure ranges before treating exactly 50 as a true switch point.",
        ),
        walkthrough=(
            (
                "Compute within-bin rates",
                "Use each band's count as its denominator. This gives 20%, 20% and 60%.",
            ),
            (
                "Locate the apparent change",
                "The jump from middle to high is 40 percentage points. The table does not distinguish a gradual rise across the upper portion from an abrupt change at the edge.",
            ),
            (
                "Confirm on unseen data",
                "If you propose a cut or a nonlinear model, choose it with training evidence and evaluate it on held-out observations.",
            ),
        ),
        why=(
            "One linear coefficient can average a flat range with a much steeper one. A bin view can show where to look for an interpretable threshold or a smooth nonlinear predictor.",
            "If the difference is driven by a few groups, treating it as one universal threshold can misdirect the decision.",
        ),
        read=(
            (
                "Read counts and ranges",
                "Look for sparse bins, the actual edges and uncertainty around each rate.",
            ),
            (
                "Check another view",
                "Inspect a scatter plot or smooth estimate and compare within plausible operating modes.",
            ),
        ),
        technical=(
            "Quantile bins have similar observed counts but different widths. Equal-width bins make scale easier to read and can have sparse tails.",
            "Bins chosen because they maximise a visible outcome gap use label information. That selection must be inside training or validated independently.",
        ),
        adapt=(
            (
                "Choose useful initial edges",
                "Use operational knowledge or training-only rules and test nearby reasonable choices.",
            ),
            (
                "Check support at the decision point",
                "Compare enough observations near the proposed threshold and inspect out-of-range cases.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting each bin average as a step function",
                "Review finer data to see whether the relationship actually jumps.",
            ),
            (
                "Comparing rates without their denominators",
                "Check counts, missingness and common support first.",
            ),
        ),
        exercise=(
            "Does this table prove that risk jumps at pressure 50?",
            "No. The average changes across a bin edge. Review more detailed pressure and outcome evidence to establish where the change occurs.",
        ),
        python=(
            "Compute the three observed fault rates and the increase from the middle to upper band.",
            """bands = [(10, 50), (10, 50), (30, 50)]
rates = [faults / total for faults, total in bands]
print([f"{rate:.0%}" for rate in rates])
print(f"Change: {100 * (rates[2] - rates[1]):.0f} percentage points")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Middle-to-upper change",
                    "Sixty percent minus twenty percent is forty percentage points.",
                    "0.60",
                    "−",
                    "0.20",
                    "=",
                    "0.40",
                ),
            ),
        ),
    ),
    "skew-and-transforms": reviewed_lesson(
        question="Does compressing a long tail help the analysis you intend?",
        meaning=(
            "A right-skewed distribution has a long upper tail. A few large values can influence the mean, variance and a model that is sensitive to distance or squared error.",
            "A monotonic transformation can compress large values while preserving their rank. It changes distances and the interpretation of fitted quantities, so compare on the scale your decision uses.",
        ),
        case=WorkedCase(
            "A logarithm compresses transaction counts",
            "One feature records nonnegative transaction counts. Inspect an illustrative base-two log transform of one plus the count.",
            ("Observed count", "One plus count", "Log value"),
            (("0", "1", "0"), ("1", "2", "1"), ("3", "4", "2"), ("15", "16", "4")),
            "The difference between 3 and 15 shrinks from 12 raw units to two log units. The ordering and the zero observation are preserved.",
        ),
        walkthrough=(
            (
                "Review the original scale",
                "The largest count is far from the others. Decide whether the large counts should dominate distances or model loss.",
            ),
            (
                "Transform the values",
                "Add one, then take the base-two logarithm. A zero count becomes zero, and sixteen inside the logarithm gives four.",
            ),
            (
                "Check the effect on the task",
                "Compare the fitted model on untouched data. If you need predictions or errors on the original scale, convert and evaluate them there.",
            ),
        ),
        why=(
            "Compressing an input changes how estimates respond to larger values. This may stabilize some models and reduce the influence of valid extremes, which can also be undesirable.",
            "If the target is transformed, reversing a mean prediction does not generally recover the original-scale conditional mean. Validate whatever decision quantity users consume.",
        ),
        read=(
            (
                "Inspect the shape and support",
                "Check zeros, negative values, tail counts and whether the tail is legitimate.",
            ),
            (
                "Compare before and after",
                "Use scale labels and assess held-out metrics on the scale required by the task.",
            ),
        ),
        technical=(
            "This logarithm requires one plus the input to be positive. A shift chosen from data is itself fitted state. A log transform can alter the distance between observations without making the distribution normal.",
            "Treat fixed domain transforms differently from fitted transforms such as estimated power transformations. Fit learned settings inside training.",
        ),
        adapt=(
            (
                "Choose a transform that fits the units",
                "Do not add one blindly to a variable whose zero or measurement unit has another interpretation.",
            ),
            (
                "Validate the inference scale",
                "Preserve raw values and check the transformed pipeline with samples near the domain boundary.",
            ),
        ),
        pitfalls=(
            (
                "Transforming to pass a normality test",
                "Use the objective of the downstream method to decide whether the change helps.",
            ),
            (
                "Discarding all zero or negative cases",
                "Check measurement semantics, and choose an applicable alternative if those cases are legitimate.",
            ),
        ),
        exercise=(
            "Would the base-two transform give a valid output for a value of −1?",
            "No. Adding one gives zero, outside the logarithm's domain. Review whether that input is expected and use an appropriate rule.",
        ),
        python=(
            "Transform the four example counts on the same log scale.",
            """from math import log2

counts = [0, 1, 3, 15]
print([int(log2(1 + count)) for count in counts])""",
        ),
        equations=(
            equation(
                "Illustrative log transform",
                "Take the base-two logarithm of one plus the nonnegative count.",
                "z",
                "=",
                sub("log", "2"),
                parens("1", "+", "x"),
            ),
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Transform the largest count",
                    "The base-two logarithm of one plus fifteen is four.",
                    sub("log", "2"),
                    parens("1", "+", "15"),
                    "=",
                    "4",
                ),
            ),
        ),
    ),
    "sparsity-and-dimensionality": reviewed_lesson(
        question="Does the workflow preserve a small sparse design or turn it into a large dense one?",
        meaning=(
            "A sparse feature matrix stores its nonzero entries and indices. It can make one-hot or text inputs practical when each row activates very few columns.",
            "Feature width and density describe different costs. A wide sparse input can remain small in memory, but a downstream step that turns it into a dense array may allocate far more.",
        ),
        case=WorkedCase(
            "A sparse design can be roughly 400 times smaller than its dense copy",
            "Consider 5,000 rows and 2,000 numeric features, with 15,000 nonzero values. Use eight bytes per value and four bytes per index for an illustrative storage comparison.",
            ("Representation", "Values stored", "Estimated bytes"),
            (("Dense", "10,000,000", "80,000,000"), ("Compressed sparse row", "15,000", "200,004")),
            "Density is 0.15%. The estimate gives about 80 MB for dense storage and 0.2 MB for the sparse representation before other objects or temporary copies.",
        ),
        walkthrough=(
            (
                "Compute density",
                "The shape has ten million possible cells. Fifteen thousand are nonzero.",
            ),
            (
                "Count sparse storage",
                "Each nonzero stores a value and an index. The row-pointer array has one entry per row plus one more.",
            ),
            (
                "Inspect the next step",
                "Check whether scaling, concatenation or the estimator keeps the sparse representation. Estimate peak memory for the actual pipeline.",
            ),
        ),
        why=(
            "A low density can make a wide design possible. But a later dense copy can dominate the process's memory or make a previously reliable training job fail.",
            "Sparse input is also a modelling clue. Many features may be supported by only a few observations, which affects stability and interpretation.",
        ),
        read=(
            (
                "Check the output representation",
                "Inspect shape, nonzero count, dtype and whether the next consumer accepts the sparse format.",
            ),
            (
                "Measure where memory grows",
                "Record peak usage at transform and fit boundaries instead of relying only on the file size.",
            ),
        ),
        technical=(
            "Compressed sparse row storage typically contains a value array, column-index array and row-pointer array. Index width, data type, allocator overhead and explicitly stored zero values affect real memory.",
            "Centering can replace structural zeros with nonzero values. Some sparse pipelines use scaling without centering or explicitly change the representation.",
        ),
        adapt=(
            (
                "Estimate with your actual dimensions",
                "Read the matrix type and value and index widths, then calculate a plausible dense upper estimate.",
            ),
            (
                "Test the whole recipe",
                "Check each transform and estimator on representative sparsity and record peak memory before increasing width.",
            ),
        ),
        pitfalls=(
            ("Assuming one-hot output stays sparse", "Inspect every subsequent consumer."),
            (
                "Dropping all rarely active features",
                "Review return value in holdout and whether rare inputs include important groups.",
            ),
        ),
        exercise=(
            "Would a compressed input file guarantee the 0.2 MB estimate after fitting?",
            "No. The estimate concerns one sparse representation. A model and intermediate copies use their own memory.",
        ),
        python=(
            "Compare value-array and index costs for the case.",
            """rows, columns, nonzero = 5000, 2000, 15000
print("Dense bytes:", rows * columns * 8)
print("CSR bytes:", nonzero * (8 + 4) + (rows + 1) * 4)
print(f"Density: {nonzero / (rows * columns):.2%}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Matrix density",
                    "Fifteen thousand nonzero values divided by ten million possible cells is zero point one five percent.",
                    fraction("15000", "10000000"),
                    "=",
                    "0.15%",
                ),
            ),
        ),
    ),
    "time-feature-engineering": reviewed_lesson(
        question="Which readings belong in a feature computed at the decision time?",
        meaning=(
            "A lag uses an earlier observation. A rolling feature summarizes a preceding window, such as the previous 30 minutes. Both depend on the entity, event time and data available when a prediction is made.",
            "Record arrivals as well as event times where possible. A valid historical reading can still be unavailable when a live decision runs.",
        ),
        case=WorkedCase(
            "A delayed reading stays out of the 10 a.m. average",
            "At 10:00, use readings from the same device in the preceding 30 minutes, with arrival by 10:00. A later arrival is recorded separately from its event time.",
            ("Event time", "Arrival", "Reading", "Included at 10:00"),
            (
                ("09:25", "09:26", "2", "Outside window"),
                ("09:35", "09:36", "4", "Yes"),
                ("09:40", "09:42", "6", "Yes"),
                ("09:50", "10:03", "9", "Too late"),
            ),
            "The feature is five, the mean of four and six. Including the 09:50 reading would use information that arrives after the decision.",
        ),
        walkthrough=(
            (
                "Declare the window edges",
                "Use the interval starting at 09:30 and ending before 10:00. Join only the intended device's observations.",
            ),
            (
                "Use available readings",
                "The 09:50 observation meets the event-time rule but misses the arrival-time rule. Retain the 09:35 and 09:40 values.",
            ),
            (
                "Compute and record support",
                "Average the two readings to obtain five. Record the number and age of included events so a sparse window can be recognized.",
            ),
        ),
        why=(
            "A feature recomputed from the finished archive can look better than the same feature in a live stream if it quietly includes late events.",
            "Irregular event arrival means a last-three-rows rule and a 30-minute window summarize different periods.",
        ),
        read=(
            (
                "Check feature lineage",
                "Trace one prediction's contributing records and their event and arrival times.",
            ),
            (
                "Read window support",
                "Check missing windows, duplicate times and events at the exact boundary.",
            ),
        ),
        technical=(
            "Lag by row position and lag by elapsed time coincide only under specific sampling. Define how an irregular history is ordered and how ties are broken.",
            "For chronological evaluation, fit any learned preprocessing inside training and reconstruct historical features using only information available at each prediction origin.",
        ),
        adapt=(
            (
                "Choose the timestamp contract",
                "Define timezone, event time, availability time and the decision cutoff.",
            ),
            (
                "Test event ordering",
                "Include late arrivals, missing intervals, duplicated timestamps and a record exactly at the prediction time.",
            ),
        ),
        pitfalls=(
            (
                "Computing a centered rolling window",
                "A centered window can include future readings. Use an explicitly trailing window.",
            ),
            (
                "Summarizing across machines",
                "Group by stable entity ID before computing per-device history.",
            ),
        ),
        exercise=(
            "At 10:05, can the same 09:50 reading be used if it still falls inside the trailing window?",
            "Yes, it has now arrived. Recompute the eligible window as of 10:05 and check whether each earlier event remains in it.",
        ),
        python=(
            "Average only events that satisfy the event and arrival boundaries.",
            """from statistics import mean

events = [(25, 26, 2), (35, 36, 4), (40, 42, 6), (50, 63, 9)]
available = [reading for event, arrival, reading in events if 30 <= event < 60 and arrival <= 60]
print("Readings used:", available)
print("Mean:", mean(available))""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Mean of the available readings",
                    "Four and six divided by two gives an average of five.",
                    fraction(row("4", "+", "6"), "2"),
                    "=",
                    "5",
                ),
            ),
        ),
    ),
    "univariate-distributions": reviewed_lesson(
        question="What can a single column's shape tell you before you fit a model?",
        meaning=(
            "A univariate distribution describes where one feature's values sit, how spread out they are and which parts of the range are common. Read a count, a location and a spread together.",
            "The mean is sensitive to unusually large or small values. The median and interquartile range can help describe the middle of an uneven distribution. Neither replaces checking the tails and missing values.",
        ),
        case=WorkedCase(
            "One high reading pulls the mean above the median",
            "The file has six expected readings. Five are observed and one is missing. For the five values, use the usual linear quartiles.",
            ("Measure", "Value", "How to read it"),
            (
                ("Observed values", "1, 3, 5, 7, 20", "Five readings"),
                ("Median", "5", "Middle rank"),
                ("Mean", "7.2", "Uses all five magnitudes"),
                ("First and third quartiles", "3 and 7", "Middle spread in this example"),
            ),
            "The value of 20 lifts the mean above the median. The middle half spans four units by the chosen quartile convention. Check the high reading and the missing record separately.",
        ),
        walkthrough=(
            (
                "Count the measured population",
                "Five measured values determine this distribution, with one expected reading missing.",
            ),
            (
                "Compare average and middle rank",
                "The readings sum to 36, giving mean 7.2. The middle value is five.",
            ),
            (
                "Describe center and tails separately",
                "The first and third quartiles differ by four. The value 20 lies far above the middle of this small sample. Inspect its provenance and avoid inferring a full distribution from five rows.",
            ),
        ),
        why=(
            "An average can hide skew, mixtures or an extreme. Comparing several views helps you decide what to investigate without discarding valid outcome-relevant rows.",
            "A plot may come from a sample. Check how its population relates to any exact full-file counts before interpreting tails.",
        ),
        read=(
            (
                "Start with counts",
                "Read nonmissing, missing and filtered records before comparing statistics.",
            ),
            (
                "Use the plotted units",
                "Check histogram bins, a consistent scale and group differences. Look at ordered values in tiny samples.",
            ),
        ),
        technical=(
            "Quantile methods can differ on small datasets. State the convention if exact quartiles drive a decision. An interval of four units for the middle half says nothing exact about extremes.",
            "The marginal distribution can combine groups with different shapes. Check measurement units and source composition before interpreting peaks.",
        ),
        adapt=(
            (
                "Choose meaningful summaries",
                "Report counts, median, spread and relevant tails in the feature's units.",
            ),
            (
                "Check data scope",
                "Use comparable windows and sample rules when comparing sources or versions.",
            ),
        ),
        pitfalls=(
            (
                "Reporting the mean by itself",
                "Show how tails, groups or missingness affect the result.",
            ),
            (
                "Automatically dropping an extreme",
                "Review the original record and determine whether it is a valid part of the population.",
            ),
        ),
        exercise=(
            "If 20 is corrected to 10 after a source check, which measure stays the same?",
            "The median remains five. The mean drops to 5.2 because it uses each magnitude.",
        ),
        python=(
            "Compare the observed count, mean, median and interquartile range.",
            """import numpy as np

readings = [1, 3, 5, 7, 20]
q1, q3 = np.quantile(readings, [0.25, 0.75])
print(f"Observed {len(readings)}, mean {np.mean(readings):g}, median {np.median(readings):g}")
print(f"IQR: {q3 - q1:g}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Mean of the measured values",
                    "Thirty-six divided by five observations equals seven point two.",
                    fraction("36", "5"),
                    "=",
                    "7.2",
                ),
            ),
        ),
    ),
    "causal-assumptions": reviewed_lesson(
        question="Do the observed data support the comparison needed for a causal estimate?",
        meaning=(
            "A causal effect compares what would happen under different actions for the same target population. Observational data usually show only the action actually taken. An estimate needs assumptions to connect those observed outcomes to the missing alternatives.",
            "Start with how the treatment was assigned, when covariates were measured and whether treated and untreated observations coexist in comparable conditions.",
        ),
        case=WorkedCase(
            "A site without an untreated group leaves a gap",
            "An analyst compares a maintenance intervention across two sites. Site A used both options. Site B always used the intervention.",
            ("Site", "Treated successes", "Untreated successes"),
            (("A", "8 of 10", "3 of 10"), ("B", "7 of 10", "No untreated observations")),
            "The observed Site A difference is 50 percentage points. The data provide no untreated comparison for Site B. Estimating the effect for both sites would require evidence or assumptions beyond these cells.",
        ),
        walkthrough=(
            (
                "Check the treatment alternatives",
                "Site A gives observed outcomes under both actions. Site B does not. Mark the missing support instead of entering zero successes.",
            ),
            (
                "Compute an observed contrast where possible",
                "The rates at A are 80% and 30%. Their 50-point difference still needs a justification that groups are comparable.",
            ),
            (
                "State the target population",
                "If you cannot justify a comparison for B, restrict the estimand or collect evidence rather than applying A's difference to B without support.",
            ),
        ),
        why=(
            "A model can fill an empty cell with a number while hiding the fact that it is extrapolating. The decision may then depend on an unsupported assumption.",
            "Even where both actions were observed, assignment may be related to conditions that also affect repair success.",
        ),
        read=(
            (
                "Read the assignment process",
                "Check who gets treated and whether the relevant conditions were measured before treatment.",
            ),
            (
                "Inspect overlap",
                "Count treated and untreated records within decision-relevant groups and show unsupported regions.",
            ),
        ),
        technical=(
            "Identification often requires consistency, conditional exchangeability and positivity. Positivity requires a nonzero chance of the alternatives in the intended covariate population. Site B lacks that support here.",
            "A causal diagram or justified design can help choose adjustment variables. Conditioning on some post-treatment variables or colliders can create bias.",
        ),
        adapt=(
            (
                "Specify the intervention and population",
                "State the versions of treatment, follow-up horizon, and population you want the effect to describe.",
            ),
            (
                "Check support before estimating",
                "Compare action assignments, consider design alternatives, and describe any restriction or extrapolation.",
            ),
        ),
        pitfalls=(
            (
                "Setting an unobserved outcome rate to zero",
                "A missing comparison has no observed denominator.",
            ),
            (
                "Claiming the observed difference is already an effect",
                "Review confounding and treatment assignment before using causal language.",
            ),
        ),
        exercise=(
            "If a model predicts Site B would have 30% success untreated, is that an observed comparison?",
            "No. It is an extrapolation from a model. Show the missing support and justify any assumptions behind the prediction.",
        ),
        python=(
            "Calculate the observed contrast only where both actions were seen.",
            """sites = {"A": ((8, 10), (3, 10)), "B": ((7, 10), None)}
for site, (treated, untreated) in sites.items():
    if untreated is None:
        print(site, "no untreated comparison")
    else:
        delta = treated[0] / treated[1] - untreated[0] / untreated[1]
        print(f"{site} observed difference: {100 * delta:.0f} points")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Observed difference at Site A",
                    "Eight tenths minus three tenths is a fifty-percentage-point observed difference.",
                    fraction("8", "10"),
                    "−",
                    fraction("3", "10"),
                    "=",
                    "0.50",
                ),
            ),
        ),
    ),
    "cluster-validity-not-truth": reviewed_lesson(
        question="Does good cluster separation establish that the groups are meaningful?",
        meaning=(
            "An internal clustering metric describes the geometry of a proposed grouping. Silhouette compares average distance within a point's cluster with its average distance to the nearest other cluster.",
            "A high value can support the separation of the groups in the chosen feature space. Domain usefulness needs separate evidence, such as repeated behavior, labels or actual decisions.",
        ),
        case=WorkedCase(
            "A well-separated point in a one-dimensional example",
            "Cluster A contains points at zero and two. Cluster B contains points at four and six. Evaluate the point at zero using absolute distance.",
            ("Comparison from point 0", "Distances", "Mean distance"),
            (("Within its cluster", "2", "2"), ("To the other cluster", "4 and 6", "5")),
            "The point at zero has a silhouette of 0.6. It sits closer to its own cluster than to the other one under this distance. The result is about geometry, with no external labels to evaluate.",
        ),
        walkthrough=(
            (
                "Calculate within-cluster distance",
                "Exclude the point itself. Its only cluster peer is at two, so the mean within-cluster distance is two.",
            ),
            (
                "Find the nearest competing cluster",
                "There is only one alternative here. The mean of its distances four and six is five.",
            ),
            (
                "Scale the gap",
                "The gap is three and the larger mean distance is five. Their ratio gives 0.6.",
            ),
        ),
        why=(
            "A separation score can help compare cluster choices. It can also reward splitting by a measurement scale, site or device that is irrelevant to the decision.",
            "Examine stable groups and representative examples. A useful cluster should answer a substantive question, not only produce a favourable score.",
        ),
        read=(
            (
                "Read point and group scores",
                "Look at per-cluster spread and sizes instead of only the overall mean.",
            ),
            (
                "Check scaling and distance",
                "Changing units, distance or feature representation can change the clusters and their scores.",
            ),
        ),
        technical=(
            "Silhouette uses the nearest competing cluster by mean distance. The formula takes values from negative one to one under valid nondegenerate distances. Singleton and degenerate cases follow implementation conventions.",
            "External metrics compare fitted labels with supplied reference labels. They answer a different question and depend on what those labels mean.",
        ),
        adapt=(
            (
                "Choose a distance that fits the inputs",
                "Scale numeric features sensibly and inspect the effect of dominant or sparse fields.",
            ),
            (
                "Check usefulness on new observations",
                "Verify stable assignments and inspect representatives with the domain owner.",
            ),
        ),
        pitfalls=(
            (
                "Treating a score as a gold standard",
                "Verify whether clusters express a relevant action or known structure.",
            ),
            (
                "Comparing scores computed in different spaces without context",
                "Use a comparable setup or be explicit about changed geometry.",
            ),
        ),
        exercise=(
            "What does a negative silhouette suggest for a point?",
            "It is on average closer to a competing group than to its own in the selected space. Inspect that assignment and the distance definition.",
        ),
        python=(
            "Compute the silhouette scores and inspect the first point.",
            """from sklearn.metrics import silhouette_samples

points = [[0], [2], [4], [6]]
labels = [0, 0, 1, 1]
print(f"Point 0: {silhouette_samples(points, labels)[0]:.2f}")""",
        ),
        equations=(
            equation(
                "Silhouette for one observation",
                "Subtract its mean within-cluster distance from its mean nearest-cluster distance, then divide by the larger distance.",
                "s",
                "=",
                fraction(row("b", "−", "a"), row(word("max"), parens("a", ",", "b"))),
            ),
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Example at zero",
                    "Five minus two, divided by five, equals zero point six.",
                    fraction(row("5", "−", "2"), "5"),
                    "=",
                    "0.6",
                ),
            ),
        ),
    ),
    "causal-eda-boundary": reviewed_lesson(
        question="When does an exploratory pattern need a stronger study design?",
        meaning=(
            "EDA can show that outcomes differ between groups or change over time. A causal question asks what would have happened under a different action. An exploratory chart rarely identifies that alternative on its own.",
            "Look for shared trends, selection, measurement changes and other plausible explanations before attributing an observed change to an intervention.",
        ),
        case=WorkedCase(
            "Two sites improve at the same time",
            "One site starts a new inspection process. Another keeps its old process. In both periods, each site has 100 observed inspections.",
            ("Site", "Before failure rate", "After failure rate", "Change"),
            (
                ("New process", "18%", "12%", "−6 points"),
                ("Unchanged process", "14%", "8%", "−6 points"),
            ),
            "Failures fell by six percentage points at both sites. The new-process site's decline alone is not evidence that the process caused the improvement.",
        ),
        walkthrough=(
            (
                "Read the reported change",
                "The new-process site's rate falls from 18% to 12%. A before-and-after chart can show that drop clearly.",
            ),
            (
                "Check the comparison site",
                "The unchanged-process site's rate falls by the same amount. Calculate the difference between the changes, which is zero here.",
            ),
            (
                "Inspect the design before attributing",
                "Look for changes in case mix and data collection, and examine earlier periods to check whether a comparison based on trends is plausible.",
            ),
        ),
        why=(
            "A monitoring team needs exploratory signals to investigate. Acting on a causal claim requires more than a chart that happens to move after the intervention.",
            "A comparison site can make common time effects visible. Its suitability still depends on what differs between sites and periods.",
        ),
        read=(
            (
                "Separate time from treatment",
                "Record when each change occurred, which units were affected and whether outcome collection also changed.",
            ),
            (
                "Check alternatives",
                "Look for unaffected comparisons, earlier trends and relevant concurrent events.",
            ),
        ),
        technical=(
            "A difference-in-differences interpretation requires assumptions about how outcomes would have changed without intervention, including suitable parallel trends. Equal declines in this two-period table do not establish those assumptions.",
            "An experimental or independently justified quasi-experimental design can support a causal estimate. Keep the EDA output labelled as exploratory evidence.",
        ),
        adapt=(
            (
                "Define the effect question",
                "Specify what would change, for whom and over what follow-up window.",
            ),
            (
                "Record design evidence",
                "Choose comparison units deliberately and document timing, mix and measurement assumptions.",
            ),
        ),
        pitfalls=(
            (
                "Attributing every post-intervention change to the intervention",
                "Check shared trends and other events.",
            ),
            (
                "Assuming any unchanged site is a valid control",
                "Compare earlier behavior, population and measurement rules.",
            ),
        ),
        exercise=(
            "Does the zero difference between changes prove the process has no effect?",
            "No. It describes these observations. A causal conclusion depends on design assumptions and uncertainty.",
        ),
        python=(
            "Separate the observed site changes from their difference.",
            """new_change = 12 - 18
old_change = 8 - 14
print("New process change:", new_change)
print("Unchanged process change:", old_change)
print("Difference between changes:", new_change - old_change)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Difference between the site changes",
                    "Subtract the unchanged site's decline of six points from the same decline at the new-process site.",
                    parens("12", "−", "18"),
                    "−",
                    parens("8", "−", "14"),
                    "=",
                    "0",
                ),
            ),
        ),
    ),
    "feature-importance": reviewed_lesson(
        question="How much does this fitted model rely on a feature in this evaluation set?",
        meaning=(
            "Permutation importance measures how the score changes when one feature's values are shuffled on the same evaluation rows. The fitted model stays fixed. Breaking a useful relationship usually worsens the score.",
            "The result describes reliance for a particular model, metric and dataset. Correlated features can substitute for each other, and the shuffling can create combinations that would rarely occur.",
        ),
        case=WorkedCase(
            "Shuffling one sensor matters more than shuffling another",
            "A fitted failure model scores 0.80 on a held-out set. Shuffle a feature and evaluate the same trained model using the same outcome and metric.",
            ("Comparison", "Score", "Drop from original"),
            (
                ("Original", "0.80", "Reference"),
                ("Shuffle vibration", "0.62", "0.18"),
                ("Shuffle pressure", "0.78", "0.02"),
            ),
            "This run shows more reliance on vibration. Repeat the permutations and inspect correlated inputs before drawing conclusions from a single shuffle.",
        ),
        walkthrough=(
            (
                "Record the reference score",
                "Use the held-out performance of the fixed model. State whether higher or lower values are better.",
            ),
            (
                "Shuffle the chosen feature",
                "Keep the other values and labels in place. Recompute the score without fitting a new model.",
            ),
            (
                "Calculate and qualify the drop",
                "Subtract the shuffled score from the original score for this higher-is-better metric. A drop of 0.18 is larger than 0.02 for the observed shuffles.",
            ),
        ),
        why=(
            "This comparison can help find inputs worth auditing when a model behaves unexpectedly. The answer can change across populations or metrics.",
            "Removing a feature and refitting is a different experiment. Use that if you need to know whether a model without the feature can perform as well.",
        ),
        read=(
            (
                "Check metric direction",
                "For a loss, use a consistent sign or convert it to a score.",
            ),
            (
                "Inspect repeated shuffles and feature groups",
                "Show variation. Test meaningful groups of related features when substitution would obscure individual reliance.",
            ),
        ),
        technical=(
            "A permutation breaks the observed relationship of a feature with the label and with the other inputs. With strong dependence, some shuffled rows may be implausible.",
            "Conditional or grouped permutation methods answer different questions. The difference is not a claim about intervening on the feature.",
        ),
        adapt=(
            (
                "Choose an evaluation population",
                "Use a holdout that reflects the decisions where reliance matters.",
            ),
            (
                "Repeat with a meaningful metric",
                "Inspect variation, groups and plausible input combinations before making a change.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting a drop as a causal effect",
                "Treat it as a diagnostic for the fitted model and evaluation data.",
            ),
            (
                "Treating a negative importance as impossible",
                "A particular shuffle can improve the score through noise, or expose an unreliable feature.",
            ),
        ),
        exercise=(
            "What can happen if two sensor columns carry almost the same signal?",
            "Shuffling either alone may have a modest effect because the model still sees the other. Compare group reliance or evaluate a model without one of them.",
        ),
        python=(
            "Calculate the score drops from the worked table.",
            """baseline = 0.80
for feature, shuffled_score in [("Vibration", 0.62), ("Pressure", 0.78)]:
    print(f"{feature}: {baseline - shuffled_score:.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Score drop for vibration",
                    "Zero point eighty minus zero point sixty-two equals zero point eighteen.",
                    "0.80",
                    "−",
                    "0.62",
                    "=",
                    "0.18",
                ),
            ),
        ),
    ),
    "cluster-kmeans-vs-density": reviewed_lesson(
        question="Should isolated points form a cluster or remain unassigned?",
        meaning=(
            "K-means assigns every point to a centroid and chooses centroids to reduce squared within-cluster distances. Density methods can recognize areas with enough neighbours and leave isolated points outside a cluster.",
            "Choose based on what makes a group useful. A fixed partition and a display with an explicit noise group support different decisions.",
        ),
        case=WorkedCase(
            "An isolated point changes how the algorithms allocate groups",
            "One-dimensional observations are grouped near 0 and 4, with a single value at 12. Compare two-centroid K-means and DBSCAN with a radius of 0.25 and a minimum of three points including the point itself.",
            ("Location", "Observations", "DBSCAN outcome"),
            (
                ("Near 0", "0, 0.1, 0.2", "Dense cluster"),
                ("Near 4", "4, 4.1, 4.2", "Dense cluster"),
                ("Isolated", "12", "Noise label"),
            ),
            "At these settings, DBSCAN finds two dense groups and leaves 12 unassigned. K-means assigns it to one of its two clusters, so check how the outlying value affects the centroids.",
        ),
        walkthrough=(
            (
                "Review the distances",
                "Each three-point neighborhood spans 0.2 units, which fits within the 0.25 radius. The point at 12 has no other point near it.",
            ),
            (
                "Read noise separately",
                "The isolated point is marked as noise by DBSCAN here. Count such rows and inspect why they lack support.",
            ),
            (
                "Compare the all-assigned design",
                "K-means with two clusters must assign every row. The large gap to 12 can make using one centroid for the isolated row attractive under squared distance.",
            ),
        ),
        why=(
            "The preferred model can depend on whether you need to assign every customer or screen unusual records for review.",
            "Neither cluster labels nor a noise label prove a physical category. Confirm stability and inspect representative points in domain terms.",
        ),
        read=(
            (
                "Compare group sizes and noise",
                "Report how many records each cluster and the unassigned category contain.",
            ),
            (
                "Check scales and neighbourhoods",
                "A numerical radius only has meaning under the fitted distance and feature scaling.",
            ),
        ),
        technical=(
            "K-means is sensitive to squared distances, initial centers and cluster geometry. DBSCAN depends on a radius and minimum neighborhood size and can struggle with variable densities.",
            "Assigning new rows may require a different policy for density models than during fitting. Verify the intended frozen assignment behavior.",
        ),
        adapt=(
            (
                "Define the role of unassigned data",
                "Decide which cases should be reviewed separately and what to do with rare points.",
            ),
            (
                "Validate comparable representations",
                "Fit transformations in training, test nearby parameters and inspect clustering stability on a holdout.",
            ),
        ),
        pitfalls=(
            (
                "Treating −1 as a verified anomaly",
                "The label means unassigned at these settings. Investigate the actual record.",
            ),
            (
                "Reading a poorly scaled radius as a domain rule",
                "Normalize or select a meaningful feature distance first.",
            ),
        ),
        exercise=(
            "What happens to the isolated point if DBSCAN is allowed to form a cluster from one point?",
            "It can become its own cluster. That changes what density evidence the algorithm requires and may not match your goal.",
        ),
        python=(
            "Compare group sizes and the density model's noise count.",
            """from collections import Counter
from sklearn.cluster import DBSCAN, KMeans

points = [[0], [0.1], [0.2], [4], [4.1], [4.2], [12]]
kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(points)
density = DBSCAN(eps=0.25, min_samples=3).fit_predict(points)
print("K-means group sizes:", sorted(Counter(kmeans).values()))
print("DBSCAN noise:", sum(density == -1))""",
        ),
        worked_equations=(
            (
                equation(
                    "Span of the first group",
                    "Zero point two minus zero is less than the zero point two five radius.",
                    "0.20",
                    "−",
                    "0",
                    "=",
                    "0.20",
                    "<",
                    "0.25",
                ),
            ),
        ),
    ),
    "pca-cluster-integration": reviewed_lesson(
        question="Can you assign a new row using the same component space as training?",
        meaning=(
            "When you reduce dimensionality before clustering, the reducer defines the coordinates that clustering sees. The fitted reducer and the fitted cluster model have to travel together.",
            "Use the same feature order, scaling, centering and projection when assigning new rows. Refitting PCA can rotate or flip coordinates, making saved cluster centers incomparable.",
        ),
        case=WorkedCase(
            "Two sensor features enter a shared component space",
            "Training rows are (2, 2), (4, 4), (8, 8) and (10, 10). The mean of each feature is six. Use one direction with equal positive weights and cluster the projected pairs.",
            ("Quantity", "Approximate coordinate"),
            (
                ("Center of lower training cluster", "−4.24"),
                ("Center of upper training cluster", "4.24"),
                ("New row at 7, 7", "1.41"),
            ),
            "Project the new row with the stored center and direction. The score of about 1.41 is nearer the upper cluster's saved center. A fresh PCA fit would change the coordinate system.",
        ),
        walkthrough=(
            (
                "Use the saved center",
                "Subtract six from each feature. The new row has two deviations of one.",
            ),
            (
                "Project into the trained direction",
                "Each deviation has weight one over the square root of two. Their sum is about 1.41.",
            ),
            (
                "Assign in that same space",
                "The projected value is about 2.83 away from the upper center and about 5.66 from the lower one. Use the intended cluster assignment and record any out-of-range cases.",
            ),
        ),
        why=(
            "The raw features and the projected coordinates have different units and meanings. Feeding raw rows to a saved clusterer can produce nonsense or a dimension mismatch.",
            "Dimensionality reduction can remove a direction that separates groups. Compare clustering stability before and after projection.",
        ),
        read=(
            (
                "Trace both fitted objects",
                "Verify the reducer and cluster plan came from the same recipe and fit population.",
            ),
            (
                "Inspect out-of-sample behavior",
                "Check a known row's projected scores and assignment when you load the saved workflow.",
            ),
        ),
        technical=(
            "A principal direction has an arbitrary sign if considered in isolation. Consistently flipping both scores and cluster centers preserves distances. Changing only one side does not.",
            "Check scaling before PCA. A high-variance feature can dominate the projection, while a lower-variance variable may still matter for clustering.",
        ),
        adapt=(
            (
                "Keep the saved feature contract",
                "Preserve names, order, preprocessing and projection with the fitted cluster plan.",
            ),
            (
                "Evaluate several component counts",
                "Compare separation, stability and domain usefulness with a fixed held-out assignment protocol.",
            ),
        ),
        pitfalls=(
            (
                "Refitting PCA on each incoming batch",
                "Use the training projection so the new scores can be compared with the saved centers.",
            ),
            (
                "Reading component clusters in raw units",
                "Inspect original features for representative points and explain what changed during projection.",
            ),
        ),
        exercise=(
            "What happens if you reverse the sign of new component scores but keep the old centers?",
            "New rows can switch groups even though their underlying features are unchanged. Use the original projection, or change both coordinate representations consistently.",
        ),
        python=(
            "Project the new row using the saved reference and compare distances.",
            """from math import sqrt

score = ((7 - 6) + (7 - 6)) / sqrt(2)
centers = {"Lower": -3 * sqrt(2), "Upper": 3 * sqrt(2)}
print(f"Score: {score:.2f}")
print("Assigned:", min(centers, key=lambda name: abs(score - centers[name])))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "New projected score",
                    "Two deviations of one divided by the square root of two give about one point four one.",
                    fraction(row("1", "+", "1"), root("2")),
                    "≈",
                    "1.41",
                ),
            ),
        ),
    ),
    "principal-components": reviewed_lesson(
        question="Which direction accounts for variation shared by these two measurements?",
        meaning=(
            "Principal component analysis finds perpendicular directions through centered data. The first direction explains the greatest possible sample variance among one-dimensional linear projections.",
            "The components are combinations of features, not automatically measurable causes. Read loadings with the source units and the extent of variation explained.",
        ),
        case=WorkedCase(
            "One component describes opposite movement",
            "Two sensors record pairs (1, 9), (3, 7) and (5, 5). Their means are three and seven. Inspect the deviations after centering each column.",
            ("Pair", "Centered first sensor", "Centered second sensor"),
            (("1", "−2", "2"), ("2", "0", "0"), ("3", "2", "−2")),
            "All three pairs lie along the same diagonal. A direction with one positive and one negative loading accounts for all of the centered variation in these observations.",
        ),
        walkthrough=(
            (
                "Center each feature",
                "Subtract three from the first sensor and seven from the second. The differences are equal in magnitude and opposite in sign.",
            ),
            (
                "Identify the direction",
                "Along the difference between the two sensors the scores vary. In the perpendicular sum direction every centered value is zero.",
            ),
            (
                "Read the loading pattern",
                "One possible direction has equal magnitudes with opposite signs. An equivalent solution flips both signs. The signs do not name a causal process.",
            ),
        ),
        why=(
            "A component can simplify a design with redundant measurements. Looking at the loading pattern explains what was combined and what the representation loses.",
            "Retained variance can describe geometry while missing a direction that matters to a task. Check model performance separately.",
        ),
        read=(
            (
                "Read explained variance and loadings",
                "Inspect both the quantity retained and the features contributing to it.",
            ),
            (
                "Check fitted units",
                "Compare the centered and scaled inputs. Changing measurement units can change components.",
            ),
        ),
        technical=(
            "PCA directions are eigenvectors of the centered covariance matrix, or equivalent singular vectors of the centered data matrix. They are orthogonal under that representation.",
            "A component sign is arbitrary. When comparing across folds, close eigenvalues can also make individual directions unstable even when their shared subspace is stable.",
        ),
        adapt=(
            (
                "Choose scaling appropriate to the measurements",
                "Decide whether variance in original units should drive the decomposition.",
            ),
            (
                "Fit within the split",
                "Use the fitted mean and loadings on held-out rows and inspect errors with the chosen component count.",
            ),
        ),
        pitfalls=(
            (
                "Calling the first component a cause",
                "It describes a direction of variation. Verify any interpretation with external information.",
            ),
            (
                "Expecting matching signs across fits",
                "Compare subspaces or align signs before interpreting a sign flip.",
            ),
        ),
        exercise=(
            "Would a component that adds the centered sensor values capture variation here?",
            "No. Those sums are all zero, so that perpendicular direction has no variation in the observed data.",
        ),
        python=(
            "Verify that the first component explains all centered variance in these three pairs.",
            """from sklearn.decomposition import PCA

model = PCA().fit([[1, 9], [3, 7], [5, 5]])
print(f"First component: {model.explained_variance_ratio_[0]:.0%}")
print("Opposite loading signs:", bool(model.components_[0, 0] * model.components_[0, 1] < 0))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Perpendicular sum at the first point",
                    "Negative two plus two equals zero.",
                    "−2",
                    "+",
                    "2",
                    "=",
                    "0",
                ),
            ),
        ),
    ),
    "unsupervised-bundle-boundary": reviewed_lesson(
        question="Which saved artifact restores the cluster model?",
        meaning=(
            "A Session checkpoint restores tabular workflow state, which can include data, roles and split information. An unsupervised bundle stores the fitted clustering plan and assignment strategy.",
            "Choose the artifact by what you need to restore. To reproduce assignments, a compatible input representation and the fitted clustering plan are both necessary.",
        ),
        case=WorkedCase(
            "Reload a saved clusterer for a matching prepared table",
            "A team fitted K-means after creating a split and preparing the training inputs. A second analyst wants to reproduce assignments for those same test rows.",
            ("Artifact", "What to inspect", "Purpose"),
            (
                (
                    "Session checkpoint",
                    "Data, roles, split and saved preparation state",
                    "Restore the tabular workflow",
                ),
                (
                    "Unsupervised bundle metadata",
                    "Format, input columns and assignment strategy",
                    "Check compatibility",
                ),
                (
                    "Cluster plan payload",
                    "Fitted estimator and assignment state",
                    "Apply the saved clustering plan",
                ),
            ),
            "The two artifact types are complementary. Restore or recreate compatible prepared rows before applying the fitted clusterer.",
        ),
        walkthrough=(
            (
                "Verify the data workflow",
                "Check the inputs, split and any fitted preprocessing used to build the cluster matrix.",
            ),
            (
                "Inspect the bundle",
                "Check the metadata format, method, column contract and assignment strategy. Review which reducer or other transform must be supplied outside the cluster plan.",
            ),
            (
                "Check assignment replay",
                "Load a trusted compatible bundle against the prepared representation and compare a known set of assignments with the saved evidence.",
            ),
        ),
        why=(
            "A compatible-looking dataframe can still have a different feature order or scale. Saved cluster labels and centers only make sense with the representation that produced them.",
            "Separating artifacts lets someone restore the data workflow deliberately and verify that they attached the intended fitted model.",
        ),
        read=(
            (
                "Read the metadata before replay",
                "Identify the artifact type and fitted input contract.",
            ),
            (
                "Check the prepared input",
                "Compare columns, units, transformations and holdout membership with the training record.",
            ),
        ),
        technical=(
            "The unsupervised bundle includes metadata and the serialized ClusterPlan. Restoring it does not ingest or replace Session data by itself.",
            "Serialized estimator objects need compatible dependencies. Treat their provenance as part of the restore procedure and only load trusted artifacts.",
        ),
        adapt=(
            (
                "Keep both sides of the contract",
                "Save the workflow state or its reproducible preparation recipe, and store the cluster bundle separately.",
            ),
            (
                "Add a small replay check",
                "Compare transformed inputs and known assignments after reloading.",
            ),
        ),
        pitfalls=(
            (
                "Expecting a checkpoint to contain the clusterer",
                "Load the compatible unsupervised bundle for the fitted plan.",
            ),
            (
                "Refitting preprocessing before replay",
                "Use the fitted representation attached to the original modelling workflow.",
            ),
        ),
        exercise=(
            "Can the unsupervised bundle reproduce assignments for a different feature schema?",
            "Only if you can provide the compatible prepared features. Check the saved contract and recreate the representation before assigning.",
        ),
        python=(
            "Save a small fitted plan and inspect its two bundle files.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

session = Session.ingest(pd.DataFrame({"x": [0.0, 0.2, 0.4, 1.0, 10.0, 10.2, 10.4, 11.0]}))
session.set_roles({"x": "feature"})
session.split(test_size=0.25, random_state=7)
session.unsupervised.fit(method="kmeans", n_clusters=2, random_state=0)
with TemporaryDirectory() as folder:
    path = session.unsupervised.save_bundle(Path(folder) / "clusters")
    print(sorted(item.name for item in path.iterdir()))""",
        ),
    ),
    "unsupervised-train-fit-holdout-assign": reviewed_lesson(
        question="Are you testing the same clustering plan you fitted?",
        meaning=(
            "An unsupervised workflow learns a representation or clusters on training rows and applies that fitted plan to validation or test. Fitting again on the holdout changes what its labels mean.",
            "Read the assignment policy. Some clusterers assign every new row to a center. Other workflows can leave rows unassigned if no fitted region supports them.",
        ),
        case=WorkedCase(
            "A faraway holdout row still gets a nearest center",
            "Train two centers on readings 0 and 2, and 8 and 10. Then assign the new readings 3, 7 and 20 by nearest center.",
            ("Incoming reading", "To center 1", "To center 9", "Assignment"),
            (
                ("3", "2", "6", "Center 1"),
                ("7", "6", "2", "Center 9"),
                ("20", "19", "11", "Center 9"),
            ),
            "All three rows receive an assignment. The value 20 is still much farther from its center than the ordinary examples. A label alone does not indicate good support.",
        ),
        walkthrough=(
            (
                "Use the fixed centers",
                "The two training means are one and nine. Keep them unchanged when scoring new rows.",
            ),
            (
                "Compare distances",
                "For the reading 20, the nearest center is nine. The distance is 11 even though the other distance is larger.",
            ),
            (
                "Assess the assignment population",
                "Report distances or other diagnostics and check out-of-range rows. Refitting on the new rows would create a different evaluation.",
            ),
        ),
        why=(
            "A model can assign every point while representing some of them poorly. Measuring distance or rejection behavior exposes that distinction.",
            "Frozen assignments support reproducible holdout evaluation and preserve the meaning of cluster labels across data splits.",
        ),
        read=(
            (
                "Check the fitted plan provenance",
                "Verify the population, transformed features and assignment strategy before comparing scores.",
            ),
            (
                "Review weak assignments",
                "Inspect distances, unassigned rows and the coverage of each reported cluster.",
            ),
        ),
        technical=(
            "K-means predictions use the closest centroid in the fitted representation. Density-based schemes may need an assignment convention based on core samples. Report the convention rather than assuming it repeats the training algorithm.",
            "Cluster indices are arbitrary labels. Compare membership or matched centers when comparing separate fits.",
        ),
        adapt=(
            (
                "Preserve the representation",
                "Apply saved preprocessing and projection before assigning new rows.",
            ),
            (
                "Pick a way to flag unfamiliar inputs",
                "Review distance distributions and validate any rejection rule on a suitable holdout.",
            ),
        ),
        pitfalls=(
            (
                "Refitting on every test batch",
                "Apply the saved plan when measuring held-out behavior.",
            ),
            (
                "Reporting labels without support",
                "Include how far test rows sit from the trained regions.",
            ),
        ),
        exercise=(
            "Does the assignment of 20 to center 9 show the training data covered values near 20?",
            "No. It only says nine is the nearer center. The distance of 11 shows why coverage needs review.",
        ),
        python=(
            "Apply the fixed nearest-center rule without refitting.",
            """centers = [1, 9]
for reading in (3, 7, 20):
    nearest = min(centers, key=lambda center: abs(reading - center))
    print(f"{reading}: center {nearest}, distance {abs(reading - nearest)}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Distance from 20 to the nearer center",
                    "Take the absolute difference between twenty and nine, which is eleven.",
                    "|",
                    "20",
                    "−",
                    "9",
                    "|",
                    "=",
                    "11",
                ),
            ),
        ),
    ),
}
