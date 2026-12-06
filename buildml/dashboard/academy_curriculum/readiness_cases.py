"""Worked cases and short Python demonstrations for Academy lessons."""

READINESS_CASES: dict[str, tuple[str, ...]] = {
    "population-and-sampling-frame": (
        "A study aims to describe all 10,000 customers, but its survey invitation list includes only the 6,000 with an email address.",
        "A random sample from the invitation list still gives the other 4,000 customers no chance of selection. Use a second contact method or describe the result as applying to customers with email.",
    ),
    "problem-framing": (
        "A maintenance team can inspect 20 machines each morning and needs to know which could fail by the next shift.",
        "Define one prediction per machine at the morning cutoff. Evaluate how many next-shift failures appear among the 20 highest-ranked machines.",
    ),
    "cross-field-consistency": (
        "A delivery record shows an order placed on Thursday and delivered on Wednesday. Each timestamp is valid on its own.",
        "Compare the times in the same time zone and flag records where delivery precedes the order. Check the source before correcting either field.",
    ),
    "duplicate-records": (
        "An imported order contains two identical lines with the same order ID and item ID. Another order contains the same order ID with two different item IDs.",
        "If the table is meant to have one row per line item, investigate the first pair as a possible retry. Keep both items in the second order and check uniqueness on the pair of IDs.",
    ),
    "measurement-units-and-ranges": (
        "Two hospitals report height. One row says 172 and another says 1.72 because their exports use centimetres and metres.",
        "Convert records using the source unit before comparing them. Review any remaining out-of-range values after the conversion.",
    ),
    "precision-and-heaping": (
        "A scale logs most weights in multiples of 5 kg. A model later treats the difference between 70 kg and 71 kg as meaningful.",
        "Check the instrument's resolution and how values were entered. Use intervals that the measurement process can actually distinguish.",
    ),
    "multiple-comparisons": (
        "An analyst screens 100 features at a 5% significance level. If every null is true and each test is valid, about five false positives are expected on average.",
        "Define the family of tests, report adjusted results alongside effect sizes, and check the strongest findings on independent data.",
    ),
    "sample-size-and-power": (
        "A pilot with 20 units per group finds an improvement of 3 points with a confidence interval from −4 to 10 points.",
        "The result is compatible with both harm and a useful improvement. Use the smallest improvement worth acting on and the pilot's variance to plan the next study.",
    ),
    "provenance-and-lineage": (
        "A feature called account status comes from an export refreshed on Friday, but its prediction was made on Monday.",
        "Trace when the status was recorded and when it became available. Rebuild the Monday training row from a snapshot the model could have seen then.",
    ),
    "sensitive-attributes": (
        "A model excludes a protected attribute, but one postal-code group closely tracks it. The team still needs the protected attribute to audit error rates.",
        "Keep the audit field under the appropriate access controls. Compare model errors across groups and check whether postal code adds value or acts as a proxy.",
    ),
    "datetime-parsing": (
        "The string 03/04/2025 means 3 April in one export and 4 March in another.",
        "Parse each source with its documented format. Check a few known dates and sort the converted timestamps before building time-based features.",
    ),
    "dtypes-and-storage": (
        "A loader infers integers for customer codes and turns 0012 into 12.",
        "Read the code column as text, check that the leading zeros survive, and use a numeric type only for fields where arithmetic makes sense.",
    ),
    "join-integrity": (
        "A customer-level table has 100 rows. A join to addresses produces 120 rows because some customers have several addresses.",
        "Check the relationship between the keys before fitting. Select one address by an explicit rule or aggregate addresses to one row per customer.",
    ),
    "nested-and-multivalued": (
        "An order has three tags, so expanding the tags creates three rows and repeats the order total on each.",
        "At order level, use features such as tag count or a flag for a common tag. If you expand to tag level, avoid treating the three copies as separate orders.",
    ),
    "time-feature-engineering": (
        "To predict demand for Wednesday, an analyst uses a seven-day average ending Wednesday night.",
        "That average includes demand that arrives after the prediction. Shift the series first so the Wednesday feature uses only the seven preceding days.",
    ),
    "target-definition": (
        "A company labels accounts as churned when no purchase appears in the next 30 days. The newest records have only 12 days of follow-up.",
        "Those records have unknown labels. Wait for the full 30 days or exclude records whose observation window is incomplete.",
    ),
    "unit-of-analysis": (
        "A hospital table has six visits from one patient and one visit from another. The model will make one prediction per patient.",
        "Define the patient as the unit, aggregate visits up to the prediction date, and keep each patient's records together when splitting.",
    ),
    "constant-and-near-constant": (
        "A training column contains 99 zeros and one 1. The 1 indicates an emergency override.",
        "Check whether the rare value is valid and available at prediction time before dropping the column. Test its value on a holdout that contains enough overrides.",
    ),
    "high-cardinality": (
        "A postcode field has 8,000 distinct values in 10,000 rows, so many postcodes occur just once.",
        "Measure how often new postcodes appear in validation. Compare an encoding with rare categories grouped against a simpler regional feature on the same split.",
    ),
    "missingness-mechanisms": (
        "An income field is missing more often for younger applicants. Within each age group, people with very high incomes may still be less likely to answer.",
        "Age explains part of the observed pattern. Ask how the form was collected and test whether your conclusions change under different assumptions about the unobserved incomes.",
    ),
    "text-hygiene": (
        "A category column contains Retail, retail and retail followed by a space. Another column contains product codes where letter case has meaning.",
        "Normalize the category column and inspect which levels merge. Keep the original code values unless the source confirms that case can be ignored.",
    ),
    "categorical-association": (
        "In a survey, 30 of 50 online shoppers and 10 of 50 in-store shoppers choose home delivery.",
        "Compare 60% with 20% within each shopping group. Inspect the table counts before using an association statistic, especially if some categories are rare.",
    ),
    "mi-vs-correlation": (
        "A centered sensor reading can be positive or negative. Equipment wear rises with the square of that reading.",
        "The sign changes can cancel in Pearson correlation even though wear depends on the reading. Plot the relationship and compare mutual information on like-for-like splits.",
    ),
    "confounding-and-subgroups": (
        "A treatment looks worse overall because it is given more often to severe cases. Within each severity group, treated patients have better outcomes.",
        "Compare results within severity groups and ask how treatment was assigned. A subgroup comparison helps explain the reversal, but unmeasured differences can remain.",
    ),
    "causal-caution": (
        "Stores that run promotions sell more, and they tend to run promotions during holidays.",
        "The sales gap includes the effect of holiday demand. Use an experiment or a credible comparison design before attributing the increase to the promotion.",
    ),
    "correlation": (
        "Temperature in Celsius and Fahrenheit has a Pearson correlation of 1 because one is a positive linear conversion of the other.",
        "A near-perfect relationship can identify redundant fields. Check how they are measured before retaining both as separate predictors.",
    ),
    "derived-and-redundant-columns": (
        "An orders table includes both price before tax and price after a fixed 20% tax.",
        "The second field adds no independent information when the tax is fixed. Compare models with one of the fields removed and check whether the relationship holds across regions.",
    ),
    "interaction-effects": (
        "A discount changes purchase rates from 10% to 20% for new customers and from 60% to 62% for returning customers.",
        "The changes are 10 and 2 percentage points. Fit and validate an interaction between discount and customer type if the difference matters for decisions.",
    ),
    "dimensionality-reduction": (
        "The first two principal components explain 85% of the variance in eight standardized sensor columns.",
        "Try those components if storage or model size matters. Compare downstream validation performance because the remaining 15% can still contain predictive information.",
    ),
    "non-linearity-and-binning": (
        "Churn rises quickly after 30 days of inactivity. A single linear term spreads the change over the full range.",
        "Compare a smooth nonlinear term with a bin split learned on training rows. Check validation performance and inspect the count on both sides of the split.",
    ),
    "skew-and-transforms": (
        "Most orders are below £50, but a few exceed £5,000 and dominate the mean.",
        "Compare the median and upper quantiles with the mean. Try a log transform on the nonnegative values and check whether it helps the model on validation data.",
    ),
    "sparsity-and-dimensionality": (
        "One-hot encoding makes 5,000 columns from a product field, but each row has only one active product.",
        "Use a sparse representation and compare with grouping infrequent products. Keep the representation that generalizes well and fits your memory budget.",
    ),
    "residual-diagnostics": (
        "A model predicts £80 for an order that actually costs £100, giving a residual of +£20 when residual equals actual minus predicted.",
        "If residuals are mostly positive for large orders, the model underpredicts that range. Plot held-out residuals against predictions before changing the model.",
    ),
    "univariate-distributions": (
        "Two columns have a mean of 50. One clusters around 50 and the other has peaks around 20 and 80.",
        "Inspect a histogram and quantiles before using a single summary. Check whether the peaks correspond to different sources or groups.",
    ),
    "group-structure": (
        "The same patient has ten visits. A random row split places eight in training and two in test.",
        "The test now includes a person the model has effectively seen. Hold out whole patients when the model needs to generalize to new ones.",
    ),
    "stratification": (
        "A binary target has 10 positives in 100 rows. A stratified 20-row test set will aim to include about two positives.",
        "Class balance helps comparisons, but two positives give an unstable estimate of recall. Report the denominator and consider a larger test set.",
    ),
    "temporal-structure": (
        "A demand model is meant to predict March from earlier months. A shuffled split trains partly on April to score March.",
        "Train on months before March and validate on March. Repeat the process with later cutoffs if you need to check seasonal variation.",
    ),
    "leakage": (
        "A fraud model uses final dispute status, which is recorded thirty days after the transaction.",
        "That field cannot be used at transaction time. Remove it, rebuild the input from information available at the cutoff, and rerun validation.",
    ),
    "nested-validation": (
        "A team selects the best of 30 settings and reports the score from the folds used to choose it.",
        "Use inner folds for the search and a separate outer fold to score the selected setting. Average outer scores to estimate the whole selection procedure.",
    ),
    "outlier-screens": (
        "The first and third quartiles are 10 and 18, so the interquartile range is 8 and the upper 1.5-IQR fence is 30.",
        "A reading of 34 is worth checking. Compare it with instrument limits and the original record before removing or capping it.",
    ),
    "pipeline-order": (
        "An analyst fills missing values with the overall median and then splits the data.",
        "The fill already uses held-out observations. Split first, fit the imputer and encoder on training rows or within each CV fold, and apply those fitted transforms to validation.",
    ),
    "shift-taxonomy": (
        "A store starts serving a new region. The distribution of order sizes changes, even though the share of returned orders stays stable.",
        "That is evidence of a change in the inputs. Use later labels to check whether the relationship between order size and returns has also changed.",
    ),
    "calibration": (
        "A model assigns about 0.8 probability to 100 cases, and only 60 of them are positive.",
        "It is overconfident in that bin by about 20 percentage points. Check other bins and evaluate a recalibrated model on separate data.",
    ),
    "confusion-matrix": (
        "On a holdout, the model flags 20 cases. Twelve are positive and eight are negative, and it misses three other positives.",
        "This gives precision of 12/20 and recall of 12/15. If missed positives are costly, compare thresholds using the false negatives as well as the false positives.",
    ),
    "thresholds-and-costs": (
        "Missing a positive costs five units and raising a false alarm costs one. Threshold A misses four cases and raises ten false alarms, while B misses two and raises eighteen.",
        "The estimated costs are 30 and 28 units. Choose B on that validation set if your alert capacity allows it, then confirm on a holdout.",
    ),
    "metric-selection": (
        "A factory can inspect only 50 of 5,000 items. Two ranking models have similar overall accuracy.",
        "Compare how many defects each model catches in its top 50. This metric reflects the inspection limit and can distinguish the models.",
    ),
    "multiclass-and-averaging": (
        "A classifier gets 80 of 80 examples of class A right, 5 of 10 examples of class B, and none of class C's 10 examples.",
        "Accuracy is 85%. Macro recall averages 100%, 50%, and 0% to get 50%. Report per-class recall to show the failure on class C.",
    ),
    "ranking-curves": (
        "A model's first ten alerts contain six positives. Across the whole holdout there are twenty positives.",
        "At that cutoff precision is 60% and recall is 30%. Move down the ranked list to see what extra recall costs in alerts.",
    ),
    "slice-evaluation": (
        "A model has 90% accuracy overall but only 65% on 40 overnight cases.",
        "Check the overnight class balance, error types and denominator. The gap merits investigation even if the overall score has barely moved.",
    ),
    "target-distribution": (
        "Most jobs finish in less than an hour, but a small number take more than six hours. These long jobs account for much of the total delay.",
        "Inspect quantiles and error by duration. If long jobs matter operationally, use a validation metric or a slice report that exposes their errors.",
    ),
    "uncertainty-intervals": (
        "A model predicts delivery in two days and gives a 90% interval of one to four days.",
        "Check whether about 90% of observed delivery times fall inside their intervals on a representative holdout. Also compare their widths for cases where the dates guide staffing.",
    ),
    "effect-shapes": (
        "A model's average prediction rises sharply with price up to £100 and then flattens.",
        "Check how many records are near and above £100. Compare the average curve with individual predictions before presenting the plateau as typical.",
    ),
    "feature-importance-methods": (
        "Two predictors contain nearly the same signal. Shuffling either one alone barely lowers the validation score.",
        "The other predictor can substitute for it. Shuffle the pair together or compare a model trained without both before deciding the underlying signal is unimportant.",
    ),
    "handoff-and-monitoring": (
        "A model's validation report records a 2% missing rate for a key feature. One week after launch the input rate is 18%.",
        "Use the recorded baseline to trigger an investigation. Check for an upstream change and measure predictive impact as labels arrive.",
    ),
    "train-serve-parity": (
        "Training reads temperatures in Celsius, but the serving pipeline sends Fahrenheit using the same column name.",
        "Send one known record through both paths and compare the transformed features. Test feature order, dtypes and units before rollout.",
    ),
    "learning-curves-and-capacity": (
        "With 1,000 examples training accuracy is 99% and validation accuracy is 70%. With 4,000 examples validation accuracy rises to 81%.",
        "The gap narrows as data grows. Try more representative training examples and compare regularization on the same validation setup.",
    ),
}

QUICK_EXAMPLES: dict[str, tuple[str, str]] = {
    "missing-data": (
        "Use the lab measurements from the table. The training median is 12, so the held-out data become [30.0, 12.0].",
        """import pandas as pd

training = pd.Series([8, 12, None, 14])
held_out = pd.Series([30, None])

training_median = training.median()
print(training_median)
print(held_out.fillna(training_median).tolist())""",
    ),
    "duplicate-records": (
        "Use the order-line table to count extra whole rows and extra keys. This prints 1 exact copy and 2 extra rows by key.",
        """import pandas as pd

lines = pd.DataFrame({
    "order_id": [1, 1, 2, 2, 3, 3],
    "item_id": ["a", "b", "c", "c", "d", "d"],
    "quantity": [1, 1, 3, 3, 1, 2],
})
key = ["order_id", "item_id"]
print("Exact copies:", lines.duplicated().sum())
print("Extra rows by key:", lines.duplicated(subset=key).sum())""",
    ),
    "correlation": (
        "A change of units leaves Pearson correlation unchanged. The two temperature columns have a correlation of 1.",
        """import pandas as pd

celsius = pd.Series([0, 10, 20, 30])
fahrenheit = celsius * 9 / 5 + 32
print(round(celsius.corr(fahrenheit), 2))""",
    ),
    "mi-vs-correlation": (
        "Treat the five settings as discrete levels. Pearson correlation is 0, and the mutual information is about 1.52 bits.",
        """from math import log
from statistics import correlation
from sklearn.metrics import mutual_info_score

settings = [-2, -1, 0, 1, 2]
wear = [setting ** 2 for setting in settings]
print(f"Pearson: {correlation(settings, wear):.2f}")
print(f"MI: {mutual_info_score(settings, wear) / log(2):.2f} bits")""",
    ),
    "group-structure": (
        "Split groups first, then check whether any patient appears on both sides. This example prints an empty set.",
        """from sklearn.model_selection import GroupShuffleSplit

patient = ["A", "A", "B", "B", "C", "C"]
split = GroupShuffleSplit(n_splits=1, test_size=1 / 3, random_state=0)
train, test = next(split.split(patient, groups=patient))
print({patient[i] for i in train} & {patient[i] for i in test})""",
    ),
    "outlier-screens": (
        "Use the quartiles from the worked example to find the upper fence. The result is 30, so the reading of 34 is flagged for review.",
        """q1, q3 = 10, 18
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
reading = 34

print(upper_fence, reading > upper_fence)""",
    ),
    "confusion-matrix": (
        "Start with the counts from the worked example. This prints precision of 0.60 and recall of 0.80.",
        """true_positives = 12
false_positives = 8
false_negatives = 3

precision = true_positives / (true_positives + false_positives)
recall = true_positives / (true_positives + false_negatives)
print(f"Precision {precision:.2f}, recall {recall:.2f}")""",
    ),
    "thresholds-and-costs": (
        "Use the same cost for each kind of error when comparing thresholds. The example prints costs of 30 for A and 28 for B.",
        """miss_cost, false_alarm_cost = 5, 1
errors = {"A": (4, 10), "B": (2, 18)}

for threshold, (misses, false_alarms) in errors.items():
    cost = misses * miss_cost + false_alarms * false_alarm_cost
    print(threshold, cost)""",
    ),
    "calibration": (
        "Compare the probability assigned to a group of cases with the fraction that actually turned out positive. The difference here is 20 percentage points.",
        """mean_probability = 0.8
observed_rate = 60 / 100
gap = mean_probability - observed_rate

print(f"Overconfidence {100 * gap:.0f} percentage points")""",
    ),
    "group-disparity": (
        "Use the approvals from the worked example. This prints a gap of 0.04 and a ratio of 0.90.",
        """selected_a, total_a = 20, 50
selected_b, total_b = 18, 50
rate_a = selected_a / total_a
rate_b = selected_b / total_b

print(f"Rate gap {abs(rate_a - rate_b):.2f}")
print(f"Rate ratio {min(rate_a, rate_b) / max(rate_a, rate_b):.2f}")""",
    ),
    "variance-inflation": (
        "Start with the auxiliary regression's R² of 0.90. This prints a variance multiplier of 10.00 and a standard error multiplier of 3.16.",
        """from math import sqrt

auxiliary_r_squared = 0.90
variance_multiplier = 1 / (1 - auxiliary_r_squared)
print(f"Variance multiplier: {variance_multiplier:.2f}")
print(f"Standard error multiplier: {sqrt(variance_multiplier):.2f}")""",
    ),
    "cross-validation": (
        "Use the three fold counts from the example. The two ways of averaging give 68.9% and 84.0%.",
        """from statistics import mean

caught = [1, 2, 18]
positives = [2, 3, 20]

fold_recall = [hits / total for hits, total in zip(caught, positives)]
print(f"Mean fold recall: {mean(fold_recall):.1%}")
print(f"Pooled recall: {sum(caught) / sum(positives):.1%}")""",
    ),
    "class-imbalance": (
        "Check how the alert rule changes what the team can detect. It catches 80% of the faults, and 40% of the alerts are genuine.",
        """faults = 10
caught = 8
false_alarms = 12
alerts = caught + false_alarms

print(f"Recall: {caught / faults:.0%}")
print(f"Precision: {caught / alerts:.0%}")""",
    ),
    "sample-size-and-power": (
        "Print how far recall moves when one prediction changes. Compare 50, 5 and 0.5 percentage points.",
        """for positives in (2, 20, 200):
    change = 100 / positives
    print(f"{positives} positives: {change:g} percentage points")""",
    ),
    "join-integrity": (
        "Count the joined rows before using any order totals. This left join returns six rows from four orders.",
        """import pandas as pd

orders = pd.DataFrame({"customer": ["C1", "C1", "C2", "C9"]})
lookup = pd.DataFrame({"customer": ["C1", "C1", "C2", "C3"]})
joined = orders.merge(lookup, on="customer", how="left", indicator=True)
print(f"{len(orders)} orders, {len(joined)} joined rows")""",
    ),
    "data-splitting": (
        "Reserve every visit from machine C. The result is 77 training and 23 test visits, with no machine shared between them.",
        """from sklearn.model_selection import LeaveOneGroupOut

machine = ["A"] * 40 + ["B"] * 37 + ["C"] * 23
splitter = LeaveOneGroupOut()
for train, test in splitter.split(machine, groups=machine):
    held_out_machine = machine[test[0]]
    print(f"{held_out_machine}: {len(train)} train, {len(test)} test")""",
    ),
    "leakage": (
        "Compare the value learned from the training readings with the misleading value from the pooled data. This prints 12 and 13.",
        """from statistics import median

train_readings = [8, 12, 14]
held_out_readings = [30]
print(f"Training median: {median(train_readings):g}")
print(f"Pooled median: {median(train_readings + held_out_readings):g}")""",
    ),
    "missingness-mechanisms": (
        "Compute a missing rate from readings that were expected. This prints 10% for morning and 30% for afternoon.",
        """expected = {"Morning": 100, "Afternoon": 100}
missing = {"Morning": 10, "Afternoon": 30}

for shift in expected:
    print(f"{shift}: {missing[shift] / expected[shift]:.0%}")""",
    ),
    "constant-and-near-constant": (
        "Count missing values as their own level. Gear flag and Sensor both have a 96% dominant rate.",
        """import pandas as pd

runs = pd.DataFrame({
    "Gear flag": ["Off"] * 96 + ["On"] * 4,
    "Sensor": [None] * 96 + [2.0, 3.0, 4.0, 5.0],
})
for name in runs:
    rates = runs[name].value_counts(normalize=True, dropna=False)
    print(f"{name}: {rates.iloc[0]:.0%}")""",
    ),
    "feature-scaling": (
        "Fit on the two training readings, then transform 130 without refitting. The result is 3.0.",
        """from sklearn.preprocessing import StandardScaler

training_pressure = [[90], [110]]
scaler = StandardScaler().fit(training_pressure)
new_pressure = scaler.transform([[130]])
print(new_pressure[0, 0])""",
    ),
    "dataset-drift": (
        "Use the two sets of readings from the table. The means are both zero and the KS statistic is 0.20.",
        """from statistics import mean
from scipy.stats import ks_2samp

training = [-1] * 25 + [0] * 50 + [1] * 25
later = [-1] * 45 + [0] * 10 + [1] * 45
print(f"Means: {mean(training):g}, {mean(later):g}")
print(f"KS distance: {ks_2samp(training, later).statistic:.2f}")""",
    ),
    "target-encoding": (
        "Estimate the rate for a future row from the small supplier. The full training mapping gives 27.3%.",
        """prior = 20 / 100
strength = 10
category_rows = 1
category_positives = 1

encoded = (category_positives + strength * prior) / (category_rows + strength)
print(f"Smoothed rate: {encoded:.1%}")""",
    ),
    "residual-diagnostics": (
        "Compare the mean error overall and by region, then check its size. The means are 0, 2 and −2. RMSE is 2.",
        """from math import sqrt
from statistics import mean

observed = [8, 10, 12, 14]
predicted = [6, 8, 14, 16]
residuals = [actual - estimate for actual, estimate in zip(observed, predicted)]
print(f"Overall: {mean(residuals):g}")
print(f"North: {mean(residuals[:2]):g}, South: {mean(residuals[2:]):g}")
print(f"RMSE: {sqrt(mean(error ** 2 for error in residuals)):g}")""",
    ),
}

EXAMPLE_ADAPTATIONS: dict[str, tuple[str, ...]] = {
    "missing-data": (
        "Replace measurement with a numeric column whose gaps you want to fill. Count those gaps before and after imputation.",
        "Split your data first so the median is learned from training rows. Use a fill rule that matches the column and how it was collected.",
    ),
    "group-disparity": (
        "In the short example, use the selection count and total for each group. Use label counts as well if you want to compare error rates.",
        "In the BuildML example, replace sensitive_column with your audit column. Confirm which label counts as positive and use a held-out partition.",
    ),
    "cluster-kmeans-vs-density": (
        "Use numeric features on a comparable scale. Choose a meaningful cluster count for K-means and review eps and min_samples for DBSCAN.",
        "Inspect the points and the cluster sizes together. In DBSCAN, label −1 indicates points left unassigned.",
    ),
}

EXAMPLE_EXTRAS = {
    "anomaly-pyod-hbos-copod-ecod": "anomaly-industry",
    "automl-industry-backends": "automl-industry",
    "causal-dowhy": "causal-industry",
    "federated-flower-backend": "federated-industry",
    "graph-pyg": "graph-pyg",
    "online-river-streaming": "online-industry",
    "probabilistic-ngboost": "probabilistic-industry",
    "recommender-industry-backends": "recommenders-industry",
    "rl-gym-reinforce": "rl",
    "tda-giotto-backend": "tda-industry",
    "tda-bundle-boundary": "tda",
    "tda-persistent-homology": "tda",
    "tda-supervised-head": "tda",
    "tda-vectorization": "tda",
}
