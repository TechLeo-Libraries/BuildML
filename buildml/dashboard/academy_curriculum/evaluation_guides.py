"""Worked cases on choosing and reporting evaluation metrics."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row, word
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

EVALUATION_LESSONS = {
    "baselines": reviewed_lesson(
        question="Does the model improve on the simplest usable prediction?",
        meaning=(
            "A baseline is a realistic reference rule. It might predict a typical training value, carry forward the last observation or use the current operational rule. Fit any parameters on the permitted training data.",
            "Score the baseline and model on the same held-out observations. Use the metric and horizon that matter for the decision.",
        ),
        case=WorkedCase(
            "A more complex forecast loses to the last observation",
            "Daily demand ends the training history at 18. Compare forecasts for the next three days from a model and a fixed-origin last-value rule.",
            ("Day", "Actual", "Last-value baseline", "Model"),
            (("1", "20", "18", "19"), ("2", "17", "18", "19"), ("3", "18", "18", "22")),
            "The baseline has a mean absolute error of one. The model's mean error is about 2.33 under the same protocol. The model does not justify replacing the baseline on these results.",
        ),
        walkthrough=(
            (
                "Lock the forecast origin",
                "The baseline predicts 18 for each future day because no future observations have arrived at the forecast origin.",
            ),
            (
                "Calculate absolute errors",
                "The baseline misses by two, one and zero. The model misses by one, two and four.",
            ),
            (
                "Compare the same denominator",
                "Average each set of three errors. Then evaluate more forecast origins before drawing a stable conclusion from one short horizon.",
            ),
        ),
        why=(
            "A model can have a small-looking loss while providing less value than a rule with no extra operational cost.",
            "A strong simple baseline also helps identify whether the choice of evaluation protocol makes the task easy or hard.",
        ),
        read=(
            (
                "Check the comparator's available information",
                "Make sure both methods used only what was known at the same origin.",
            ),
            (
                "Read the comparison by case",
                "Inspect whether the model improves common periods, rare outcomes or the business-critical part of the forecast.",
            ),
        ),
        technical=(
            "One-step rolling and fixed-origin multistep evaluation provide different information to the models. The baseline must follow the same protocol as the candidate.",
            "Compare losses on paired cases when available. A difference from one small window is unstable and is not a guarantee for future periods.",
        ),
        adapt=(
            (
                "Choose the current realistic rule",
                "Use an existing operational comparator, a seasonal reference or a training-only constant as appropriate.",
            ),
            (
                "Repeat under the real use pattern",
                "Test the same horizons and data boundaries for all candidates with the intended metric.",
            ),
        ),
        pitfalls=(
            (
                "Using a deliberately weak baseline",
                "Compare against a useful existing rule so an improvement means something.",
            ),
            (
                "Updating only the baseline during evaluation",
                "Align the information observed by all predictors.",
            ),
        ),
        exercise=(
            "Would a rolling last-value forecast use 20 on day two if day-one demand had arrived?",
            "Yes. That is a rolling protocol. Compare all candidates under the same update schedule.",
        ),
        python=(
            "Compare mean absolute errors from the same fixed origin.",
            """from statistics import mean

actual = [20, 17, 18]
for name, predictions in [("Baseline", [18, 18, 18]), ("Model", [19, 19, 22])]:
    print(f"{name}: {mean(abs(y - p) for y, p in zip(actual, predictions)):.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Baseline mean absolute error",
                    "Average two, one and zero to get one unit.",
                    fraction(row("2", "+", "1", "+", "0"), "3"),
                    "=",
                    "1",
                ),
            ),
        ),
    ),
    "early-stopping-partition": reviewed_lesson(
        question="Which partition should decide when training stops?",
        meaning=(
            "Early stopping watches a validation metric during training and chooses a suitable training point. Choose the monitored metric, comparison direction and patience before studying the final test.",
            "The best saved iteration and the iteration where training stops can differ. Check that the workflow restores the intended trained state before evaluating.",
        ),
        case=WorkedCase(
            "The best saved epoch is earlier than the stop",
            "Monitor validation loss and stop after two consecutive epochs without an improvement. The workflow saves the best weights.",
            ("Epoch", "Training loss", "Validation loss"),
            (
                ("1", "0.70", "0.75"),
                ("2", "0.45", "0.50"),
                ("3", "0.32", "0.44"),
                ("4", "0.29", "0.46"),
                ("5", "0.26", "0.47"),
            ),
            "Epoch three has the best validation loss, 0.44. The second consecutive non-improvement occurs at epoch five. Evaluate the saved epoch-three state on untouched test data.",
        ),
        walkthrough=(
            (
                "Track the direction",
                "Smaller loss is better here. Save a new state when validation loss beats the best value under the chosen rule.",
            ),
            (
                "Apply the patience rule",
                "Epochs four and five do not beat epoch three. Stop after the second consecutive miss.",
            ),
            (
                "Verify the restored state",
                "Training loss continues to fall, but epoch five is not the selected validation checkpoint. Use the saved epoch-three parameters.",
            ),
        ),
        why=(
            "Early stopping can avoid continuing to fit noise after validation quality deteriorates.",
            "Checking test results during training would make the test part of the stopping procedure. Save it for an independent assessment.",
        ),
        read=(
            (
                "Read the selection metric",
                "Check its direction, validation split and minimum improvement rule.",
            ),
            (
                "Check both epoch numbers",
                "Record the best saved epoch, stop epoch and model actually evaluated.",
            ),
        ),
        technical=(
            "Validation monitoring is a model selection operation. Repeated looks can adapt to noise in a small validation set, so final test evaluation remains useful.",
            "Patience counts and checkpoint restoration are implementation details. Verify the chosen callback behavior rather than inferring it from the final epoch.",
        ),
        adapt=(
            (
                "Choose the validation design",
                "Use compatible time or group boundaries and enough evidence for the monitored metric.",
            ),
            (
                "Record the callback policy",
                "Save patience, threshold for improvement, best epoch and the evaluated artifact.",
            ),
        ),
        pitfalls=(
            (
                "Monitoring only training loss",
                "Use validation evidence to choose the stopping point.",
            ),
            (
                "Testing the stopped state by accident",
                "Verify that the best saved state was restored.",
            ),
        ),
        exercise=(
            "Why is epoch five not necessarily better even though training loss is lower?",
            "It fits training better, but validation loss worsens after epoch three. Use the designated validation metric for selection.",
        ),
        python=(
            "Find the best validation epoch and the epoch where patience expires.",
            """losses = [.75, .50, .44, .46, .47]
best_epoch, best_loss, stale = 0, float("inf"), 0
for epoch, loss in enumerate(losses, 1):
    if loss < best_loss:
        best_epoch, best_loss, stale = epoch, loss, 0
    else:
        stale += 1
    if stale == 2:
        print("Best epoch:", best_epoch)
        print("Stop epoch:", epoch)
        break""",
        ),
    ),
    "metric-selection": reviewed_lesson(
        question="Which result describes the outcome that the team can act on?",
        meaning=(
            "A metric compresses predictions into a measurement. Select it from the consequence of a decision rather than from whichever number looks highest.",
            "For a review queue, compare captured positives and the number of alerts at an operationally feasible threshold. A ranking metric can describe the ordering, but a queue manager still needs actionable counts.",
        ),
        case=WorkedCase(
            "Only one cutoff fits today's review capacity",
            "There are 15 confirmed faults in the evaluation period. The team can review at most 15 alerts. Compare two proposed operating points.",
            ("Operating point", "Faults caught", "False alerts", "Total alerts"),
            (("A", "12", "9", "21"), ("B", "10", "5", "15")),
            "A catches 80% of faults but exceeds review capacity. B catches about 66.7% and fits the queue. Compare alternatives at equal capacity before choosing a model.",
        ),
        walkthrough=(
            (
                "Identify the decision constraint",
                "There are only 15 review slots. Count true and false alerts together because both consume time.",
            ),
            (
                "Calculate the operating rates",
                "A catches 12 of 15 faults and B ten of 15. Their alert counts differ, so the recall figures are not a comparison at equal capacity.",
            ),
            (
                "Choose a comparable measurement",
                "Compare recall at 15 allowed reviews, or compare the maximum recall each candidate reaches while staying within its workload limit.",
            ),
        ),
        why=(
            "Picking a model by accuracy or ranking alone can recommend an operating point the team cannot handle.",
            "Writing the metric and decision constraint ahead of time makes trade-offs clear and reduces cherry-picking.",
        ),
        read=(
            (
                "Check what the metric conditions on",
                "Read class labels, threshold, evaluation population and the denominator of each rate.",
            ),
            (
                "Check consequences",
                "Report actual queue size and missed outcomes. Check support in smaller groups or busy periods.",
            ),
        ),
        technical=(
            "Threshold metrics and ranking metrics measure different properties. Curve area averages behavior over a range of operating points and may hide differences near a capacity limit.",
            "Changes in outcome prevalence can alter precision and workload even if other conditional error rates remain similar. Use representative evaluation data.",
        ),
        adapt=(
            (
                "State a primary decision metric",
                "Use the action, workload and error costs to choose a measure. Record supporting counts.",
            ),
            (
                "Test the relevant range",
                "Compare candidates at equivalent capacity on validation, then evaluate the chosen rule on untouched data.",
            ),
        ),
        pitfalls=(
            (
                "Comparing two recall values at different alert loads",
                "Include workload or use a fixed-review policy.",
            ),
            (
                "Selecting thresholds from the final test",
                "Make threshold decisions before measuring the locked policy.",
            ),
        ),
        exercise=(
            "Which cutoff would you choose if you only knew its ranking curve area?",
            "You cannot settle the workload trade-off from curve area alone. Check outcomes at the 15-review point.",
        ),
        python=(
            "Report recall and the capacity result for the two cutoffs.",
            """for label, caught, false_alerts in [("A", 12, 9), ("B", 10, 5)]:
    queue = caught + false_alerts
    print(f"{label}: recall {caught / 15:.1%}, queue {queue}, fits {queue <= 15}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Recall for operating point B",
                    "Ten of fifteen confirmed faults were caught, or about sixty-six point seven percent.",
                    fraction("10", "15"),
                    "≈",
                    "66.7%",
                ),
            ),
        ),
    ),
    "model-selection": reviewed_lesson(
        question="Which candidate satisfies the constraints before you compare scores?",
        meaning=(
            "Model selection chooses a training recipe and fitted model using development evidence. Compare candidates with the same partitions, metric and measurement protocol.",
            "Set requirements such as latency or input coverage before selecting. A model with the highest measured score can be unusable for the actual workflow.",
        ),
        case=WorkedCase(
            "A slightly higher score misses the serving limit",
            "Three models are measured on the same validation data. The serving limit is 35 milliseconds under the agreed benchmark.",
            ("Candidate", "Validation score", "Latency"),
            (("A", "0.860", "50 ms"), ("B", "0.857", "22 ms"), ("C", "0.851", "14 ms")),
            "B has the highest observed score among candidates that fit. The score difference between B and C is 0.006, so assess stability and serving variation before locking the recipe.",
        ),
        walkthrough=(
            (
                "Screen eligibility first",
                "Exclude A from this deployment comparison because its measured latency exceeds the agreed limit.",
            ),
            (
                "Compare feasible candidates",
                "B's score is 0.857 and C's is 0.851. Compare performance on the same rows and make latency measurements under the expected workload.",
            ),
            (
                "Evaluate the chosen recipe",
                "Freeze the model, preprocessing and threshold. Use the final test only to measure the completed selection.",
            ),
        ),
        why=(
            "The largest score ignores constraints that affect whether a model can be used. Filtering by feasibility helps teams spend evaluation time on workable candidates.",
            "A tiny validation advantage can be unstable. Group errors, operational cost or simpler maintenance can be more important when the evidence is close.",
        ),
        read=(
            (
                "Check the benchmark",
                "Verify metric direction, preprocessing, split membership and latency conditions.",
            ),
            (
                "Inspect paired differences",
                "Check score variation across groups and measure latency under load, not only on one convenient run.",
            ),
        ),
        technical=(
            "Choosing a candidate from many scores can create optimism. Use independent test data or nested validation to estimate the selected procedure.",
            "Apply the same selection and uncertainty rules to all candidate types. Report the serving measurement definition, such as a percentile or median.",
        ),
        adapt=(
            (
                "Record the metric and constraints",
                "List performance objectives, acceptable latency, feature availability and operational limits.",
            ),
            (
                "Freeze the winning recipe",
                "Persist fitted preprocessing, model configuration and evidence for the decision before test.",
            ),
        ),
        pitfalls=(
            (
                "Using the best score regardless of constraints",
                "Screen for feasibility and show why options were excluded.",
            ),
            (
                "Re-choosing after seeing the independent test",
                "Treat the revised choice as a new development round and obtain independent assessment.",
            ),
        ),
        exercise=(
            "If C's performance is indistinguishable from B's on repeated evaluation, what can decide the choice?",
            "Latency headroom, stability, operating costs and ease of maintenance can guide the decision. Document the trade-off.",
        ),
        python=(
            "Keep the feasible candidates and find their best observed validation score.",
            """candidates = {"A": (0.860, 50), "B": (0.857, 22), "C": (0.851, 14)}
feasible = {name: score for name, (score, latency) in candidates.items() if latency <= 35}
print("Best feasible:", max(feasible, key=feasible.get))
print(f"Score gap: {feasible['B'] - feasible['C']:.3f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Score difference among feasible options",
                    "Zero point eight five seven minus zero point eight five one is zero point zero zero six.",
                    "0.857",
                    "−",
                    "0.851",
                    "=",
                    "0.006",
                ),
            ),
        ),
    ),
    "multiclass-and-averaging": reviewed_lesson(
        question="Does the summary give each class equal weight?",
        meaning=(
            "Multiclass evaluation can report each class separately or combine class measures. Macro averages give every class equal weight. Weighted averages use class support, while micro averages pool counts before computing a rate.",
            "Always show the class supports and per-class errors so a dominant label cannot hide weak behavior on a rare class.",
        ),
        case=WorkedCase(
            "Eighty-two percent accuracy hides weak rare-class recall",
            "A three-category classifier predicts one label per item. Count correct predictions by actual class.",
            ("Class", "Actual support", "Correct", "Recall"),
            (
                ("Common", "80", "72", "90%"),
                ("Occasional", "15", "9", "60%"),
                ("Rare", "5", "1", "20%"),
            ),
            "Micro recall is 82% when all classes are included. Macro recall is about 56.7%. The rare class is caught once in five cases.",
        ),
        walkthrough=(
            (
                "Compute local recalls",
                "Use correct predictions in each actual class divided by its support. This gives 90%, 60% and 20%.",
            ),
            ("Give each class one vote", "Average the three recalls equally to get about 56.7%."),
            (
                "Pool all observed cases",
                "Correct counts sum to 82 among 100 actual observations. Pooling yields 82% for this setting.",
            ),
        ),
        why=(
            "A common class can dominate an aggregate. If users depend on identifying the rare class, report that recall and its limited support explicitly.",
            "Different averaging rules can rank models differently. Choose one that reflects the relative consequences across classes.",
        ),
        read=(
            (
                "Confirm label and averaging rules",
                "Check the counted label set, support, undefined values and whether every case has exactly one actual and predicted label.",
            ),
            (
                "Read the confusion matrix",
                "Find which category receives the rare item's missed predictions.",
            ),
        ),
        technical=(
            "For single-label multiclass classification with all classes included, micro recall equals accuracy. A support-weighted mean of per-class recall also has this property. It does not generally extend to arbitrary metrics or excluded labels.",
            "Macro summaries with absent classes depend on the handling of undefined rates. Report the convention instead of silently converting missing support to a meaningful zero.",
        ),
        adapt=(
            (
                "Record outcomes and costs",
                "Choose the positive interpretation per class and show both support and errors.",
            ),
            (
                "Select a summary that fits the decision",
                "Use macro, micro or a stated cost-weighted rule and check rare classes separately.",
            ),
        ),
        pitfalls=(
            (
                "Comparing macro on one report with micro on another",
                "Use the same averaging rule or explain the difference.",
            ),
            (
                "Presenting rare-class results without counts",
                "One of five is weak evidence. Show support and confirm on more observations.",
            ),
        ),
        exercise=(
            "Which summary reflects the experience of a class chosen uniformly at random?",
            "Macro recall gives each class an equal vote. Micro recall instead gives each actual instance an equal vote.",
        ),
        python=(
            "Calculate macro and micro recall from class counts.",
            """from statistics import mean

classes = [(72, 80), (9, 15), (1, 5)]
print(f"Macro recall: {mean(correct / support for correct, support in classes):.1%}")
print(f"Micro recall: {sum(c for c, _ in classes) / sum(n for _, n in classes):.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Macro recall",
                    "Ninety percent plus sixty percent plus twenty percent, divided by three, is about fifty-six point seven percent.",
                    fraction(row("0.90", "+", "0.60", "+", "0.20"), "3"),
                    "≈",
                    "56.7%",
                ),
            ),
            (
                equation(
                    "Micro recall",
                    "Seventy-two plus nine plus one correct out of one hundred is eighty-two percent.",
                    fraction(row("72", "+", "9", "+", "1"), "100"),
                    "=",
                    "82%",
                ),
            ),
        ),
    ),
    "overfitting": reviewed_lesson(
        question="Does the model improve on training rows while losing ground on unseen rows?",
        meaning=(
            "Overfitting occurs when a model follows patterns that happen to be present in training and do not generalize. A more flexible model can reduce training error without improving validation.",
            "Read the training and validation scores together under a comparable design. A gap is a reason to investigate model capacity, data shifts and leakage.",
        ),
        case=WorkedCase(
            "An unrestricted tree memorizes the training examples",
            "Compare two decision trees on one validation split. The same features and evaluation metric are used for both.",
            ("Model", "Training accuracy", "Validation accuracy", "Gap"),
            (
                ("Depth limited to 3", "90%", "87%", "3 points"),
                ("Unrestricted depth", "100%", "73%", "27 points"),
            ),
            "Perfect training accuracy comes with a 14-point loss in validation accuracy relative to the limited tree. The observed choice favours the limited tree for this split.",
        ),
        walkthrough=(
            (
                "Read the training gain",
                "The unrestricted tree improves training accuracy by ten percentage points.",
            ),
            (
                "Read the validation cost",
                "Validation accuracy falls by 14 points. The unrestricted model has the larger gap.",
            ),
            (
                "Test a controlled alternative",
                "Compare pruning, leaf limits or better training data with a split that matches deployment. Check whether the result repeats.",
            ),
        ),
        why=(
            "A score on examples used to fit a model cannot show whether the learned rules generalize. An independent evaluation can reveal memorization.",
            "Training can appear too easy if the labels leak into inputs. Check that issue before assuming regularization alone solves it.",
        ),
        read=(
            (
                "Verify the split and fitting order",
                "Confirm validation observations did not influence fitting or fitted preprocessing.",
            ),
            (
                "Look at changes across complexity",
                "Inspect score differences and uncertainty under the same validation design.",
            ),
        ),
        technical=(
            "Hypothesis capacity, noise and sample composition all contribute to the observed gap. A near-zero training loss is not necessarily overfitting if validation quality also remains strong.",
            "Regularization, early stopping and restricted capacity address different fitting choices. Select them using development evidence and evaluate independently.",
        ),
        adapt=(
            (
                "Build a comparable complexity sweep",
                "Vary one meaningful control and use the same valid cross-validation or holdout.",
            ),
            (
                "Retain a simple reference",
                "Compare a regularized or inexpensive recipe and monitor where each model fails.",
            ),
        ),
        pitfalls=(
            (
                "Choosing the highest training accuracy",
                "Use validation outcomes for model selection.",
            ),
            (
                "Diagnosing from a single score gap",
                "Check variance, cohort differences, label quality and the training boundary.",
            ),
        ),
        exercise=(
            "Suppose both training and validation accuracy increase when you allow a deeper tree. Is that evidence of the same issue as this table?",
            "No. The observed validation improvement supports trying the deeper tree. Check stability and final test results before concluding.",
        ),
        python=(
            "Compare both accuracy gaps under the same validation design.",
            """for name, train, test in [("Depth 3", 90, 87), ("Unrestricted", 100, 73)]:
    print(f"{name}: {train - test} percentage points")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Validation drop",
                    "Eighty-seven percent minus seventy-three percent is fourteen percentage points.",
                    "0.87",
                    "−",
                    "0.73",
                    "=",
                    "0.14",
                ),
            ),
        ),
    ),
    "ranking-curves": reviewed_lesson(
        question="How does the review yield change as you move down a score ranking?",
        meaning=(
            "A precision–recall curve summarizes a ranking across thresholds. Precision asks how many selected rows are genuine positives. Recall asks what fraction of all positives were selected.",
            "Read a curve with the score threshold and workload it implies. A useful average precision can hide a poor operating point for a narrow queue.",
        ),
        case=WorkedCase(
            "Three early alerts include two of the three true cases",
            "Six records are sorted by score. Use a threshold that includes a score of 0.80.",
            ("Rank", "Score", "Actual positive"),
            (
                ("1", "0.95", "Yes"),
                ("2", "0.90", "No"),
                ("3", "0.80", "Yes"),
                ("4", "0.70", "No"),
                ("5", "0.60", "Yes"),
                ("6", "0.50", "No"),
            ),
            "At the chosen threshold, precision and recall are both 66.7%. Lowering the threshold changes the number of records to review.",
        ),
        walkthrough=(
            ("Read the included rows", "The first three scores meet the cutoff. Two are positive."),
            (
                "Use both denominators",
                "Precision is two true alerts among three alerts. Recall is two true alerts among three actual positives.",
            ),
            (
                "Read the full ranking",
                "Positive ranks occur at positions one, three and five. Average their precision values for an average precision of about 0.756 in this no-ties example.",
            ),
        ),
        why=(
            "A model can rank positives well overall and still produce too many false alerts at the point where a team has capacity.",
            "Showing thresholds and alert counts helps translate a curve into a possible workflow.",
        ),
        read=(
            (
                "Check score orientation and ties",
                "Confirm higher is more positive. Check how all rows with the same score enter at a threshold.",
            ),
            (
                "Find relevant operating points",
                "Compare precision, recall and alert volume near the practical range.",
            ),
        ),
        technical=(
            "Average precision weights increments in recall by precision. It is not generally the same as trapezoidal area under a plotted precision–recall curve.",
            "Precision depends on prevalence. Compare curves on the same labelled population, and report support for rare outcomes.",
        ),
        adapt=(
            (
                "Choose the deployment workload",
                "Inspect the part of the curve that is reachable within the review capacity.",
            ),
            (
                "Preserve metric conventions",
                "Use the same positive class, threshold direction and tie policy across models.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting curve area as a threshold",
                "Find a specific cutoff and the count of resulting alerts.",
            ),
            (
                "Comparing precision on differently balanced holdouts",
                "Use a representative population or explain the change in prevalence.",
            ),
        ),
        exercise=(
            "What happens if you lower the cutoff to 0.70 inclusive?",
            "There are four alerts, still with two positives. Precision falls to 50% and recall is unchanged.",
        ),
        python=(
            "Compute the selected operating point and average precision.",
            """from sklearn.metrics import average_precision_score

scores = [.95, .90, .80, .70, .60, .50]
labels = [1, 0, 1, 0, 1, 0]
alerts = [label for score, label in zip(scores, labels) if score >= .80]
print(f"Precision: {sum(alerts) / len(alerts):.1%}")
print(f"Recall: {sum(alerts) / sum(labels):.1%}")
print(f"AP: {average_precision_score(labels, scores):.3f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Precision and recall at the selected cutoff",
                    "Both rates are two divided by three, or about sixty-six point seven percent.",
                    fraction("2", "3"),
                    "≈",
                    "66.7%",
                ),
            ),
        ),
    ),
    "slice-evaluation": reviewed_lesson(
        question="Which population experiences errors that the overall score hides?",
        meaning=(
            "Slice evaluation reports results for a meaningful subset, such as a site, time period or operating condition. It checks whether an overall result represents the people and settings where the model will actually be used.",
            "A slice needs both a clear definition and enough cases. Small or overlapping groups can make estimates noisy or prompt repeated searches for extreme rates.",
        ),
        case=WorkedCase(
            "The overall score leaves out a site-level failure pattern",
            "A classifier is evaluated on 200 labelled records from two sites under the same policy.",
            ("Site", "Records", "Correct", "Accuracy"),
            (
                ("A", "180", "176", "97.8%"),
                ("B", "20", "14", "70.0%"),
                ("All", "200", "190", "95.0%"),
            ),
            "The overall accuracy is 95%, while Site B has six errors in twenty records. Examine its labels, inputs and workflows to understand the difference.",
        ),
        walkthrough=(
            (
                "Check coverage",
                "Site A contributes most rows. The overall rate gives that site more weight simply because it is larger in the evaluation.",
            ),
            (
                "Calculate each slice",
                "Site B has 14 correct predictions of 20. The pooled score is 190 of 200.",
            ),
            (
                "Inspect the six errors",
                "Compare the error types and input conditions with Site A. Investigate data quality, differences in case mix or a different scoring process.",
            ),
        ),
        why=(
            "A high aggregate can coexist with weak performance in a population that matters. A slice gives operators a specific place to investigate.",
            "A small group's result may be uncertain, but it is still useful as a lead. Report support and confirm on additional cases.",
        ),
        read=(
            (
                "Check the definition and denominator",
                "Read how the slice was selected, the number of records and the outcome support.",
            ),
            (
                "Check overlapping groups",
                "Avoid adding counts from overlapping slices as if every row appeared once.",
            ),
        ),
        technical=(
            "Planned group comparisons and post-hoc searches have different interpretation. If many slices were scanned, an extreme result can occur due to chance.",
            "Use group-aware uncertainty for dependent observations, and account for shifts in label availability when comparing rates.",
        ),
        adapt=(
            (
                "Choose relevant slices",
                "Use plausible operational conditions or priority populations. Document sparse or unknown categories.",
            ),
            (
                "Confirm changes independently",
                "Reassess on a later or held-out cohort and report counts, uncertainty and error types.",
            ),
        ),
        pitfalls=(
            (
                "Selecting only the worst subgroup from a large scan",
                "Report which groups were checked and seek confirmation.",
            ),
            (
                "Using accuracy without understanding the errors",
                "Compare outcomes and threshold behavior in each relevant slice.",
            ),
        ),
        exercise=(
            "If Site B doubles its representation in the next evaluation, can the overall score change while both site accuracies stay fixed?",
            "Yes. The aggregate is weighted by the site counts, so a larger share of the lower-accuracy site can lower the overall score.",
        ),
        python=(
            "Compare site and pooled accuracies using the shown counts.",
            """sites = [(176, 180), (14, 20)]
for name, (correct, total) in zip(["A", "B"], sites):
    print(f"{name}: {correct / total:.1%}")
print(f"All: {sum(c for c, _ in sites) / sum(n for _, n in sites):.1%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Overall accuracy",
                    "One hundred ninety correct out of two hundred equals ninety-five percent.",
                    fraction("190", "200"),
                    "=",
                    "95%",
                ),
            ),
        ),
    ),
    "target-distribution": reviewed_lesson(
        question="Which constant prediction fits the loss you plan to use?",
        meaning=(
            "The target distribution shows which outcomes a model must predict. Regression targets can be skewed or have rare extremes. Classification labels need a count per class and a clear positive definition.",
            "The choice of model outcome and loss matters before fitting. Under absolute error a median is a useful constant baseline. Under squared error the mean minimizes the training loss among constants.",
        ),
        case=WorkedCase(
            "A large order changes the mean more than the median",
            "Five training orders have values 10, 10, 10, 10 and 100. Compare two constant predictions on those observations to understand the losses.",
            ("Constant", "Prediction", "Mean absolute error", "Mean squared error"),
            (("Training median", "10", "18.0", "1,620"), ("Training mean", "28", "28.8", "1,296")),
            "On these training rows, the median gives lower absolute error and the mean gives lower squared error. The appropriate baseline depends on the operational loss and should be tested on held-out observations.",
        ),
        walkthrough=(
            (
                "Read the tail and center",
                "Four orders are ten and one is one hundred. The median remains ten, while the total of 140 divided by five gives mean 28.",
            ),
            (
                "Compare absolute errors",
                "Predicting ten misses only the large order, by 90. Predicting 28 spreads error across all five rows.",
            ),
            (
                "Compare squared errors",
                "Squaring increases the contribution of the largest miss. The constant mean has lower average squared error in this sample.",
            ),
        ),
        why=(
            "Different losses give weights to ordinary and extreme errors. A team concerned about severe misses may choose differently from one concerned with typical magnitude.",
            "Understanding the target gives a reference for how much improvement a model must earn and which rare outcomes need support.",
        ),
        read=(
            (
                "Check target eligibility and units",
                "Look at label maturity, missing values, scale and extreme observations.",
            ),
            (
                "Compare support across splits",
                "Large target values or rare classes may be concentrated in one period. Check before comparing scores.",
            ),
        ),
        technical=(
            "For absolute loss, a median minimizes empirical loss among constants. For squared loss, the mean does. Changing the target scale can change what a fitted model optimizes.",
            "A target transformed for training may need a carefully defined prediction conversion. Validate on the units and loss used by the decision.",
        ),
        adapt=(
            (
                "Summarize the target by split",
                "Record shape, counts or prevalence before choosing loss and baseline.",
            ),
            (
                "Evaluate on the intended scale",
                "Compare model and baseline on the same held-out examples, including tails that matter.",
            ),
        ),
        pitfalls=(
            (
                "Removing extreme targets without review",
                "Verify whether those cases are valid and whether the business needs to predict them.",
            ),
            (
                "Choosing a loss by convention alone",
                "Compare how it rewards and penalizes the outcome errors people care about.",
            ),
        ),
        exercise=(
            "Which constant fits the sample's mean absolute error better?",
            "Ten. The median has mean absolute error of 18 in this sample, compared with 28.8 at the mean.",
        ),
        python=(
            "Compute both losses for constants fitted on the example target.",
            """from statistics import mean, median

targets = [10, 10, 10, 10, 100]
for name, prediction in [("Median", median(targets)), ("Mean", mean(targets))]:
    errors = [actual - prediction for actual in targets]
    print(f"{name}: MAE {mean(map(abs, errors)):.1f}, MSE {mean(e ** 2 for e in errors):.0f}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Mean target",
                    "One hundred forty over five equals twenty-eight.",
                    fraction("140", "5"),
                    "=",
                    "28",
                ),
            ),
        ),
    ),
    "uncertainty-intervals": reviewed_lesson(
        question="What should be inside the interval, and how will you check that?",
        meaning=(
            "A prediction interval describes a range for a future observation. A confidence interval for a mean or metric describes uncertainty about an estimated population quantity. The two have different checks and usually different widths.",
            "For prediction intervals, measure how often known holdout outcomes fall inside. Also report interval width and uncertainty in the estimated coverage.",
        ),
        case=WorkedCase(
            "Four held-out measurements fall inside their intervals",
            "A workflow targets nominal 90% prediction coverage. Compare five untouched measurements with their prediction ranges, counting values at either endpoint as included.",
            ("Case", "Lower", "Upper", "Observed", "Covered"),
            (
                ("A", "10", "14", "12", "Yes"),
                ("B", "14", "18", "18", "Yes"),
                ("C", "18", "22", "23", "No"),
                ("D", "22", "26", "25", "Yes"),
                ("E", "26", "30", "28", "Yes"),
            ),
            "Empirical coverage is 80% and every interval has width four. With only five cases, this does not establish the true coverage or a reliable difference from the 90% target.",
        ),
        walkthrough=(
            (
                "Apply the inclusion rule",
                "Compare each outcome with its lower and upper bounds. B falls exactly at the upper edge and is covered by the stated rule.",
            ),
            (
                "Calculate coverage and width",
                "Four of five outcomes fall inside. Each upper bound is four units above its lower bound.",
            ),
            (
                "Read evidence for the claim",
                "Evaluate more independent cases and important groups. Inspect whether errors occur more often in one tail or for one kind of observation.",
            ),
        ),
        why=(
            "Very wide intervals can achieve high coverage and still be unhelpful. Width and coverage describe different properties of uncertainty.",
            "Compare interval widths at comparable coverage. If two models attain similar coverage, a narrower range can make a maintenance decision easier, provided the misses do not concentrate in costly cases.",
        ),
        read=(
            (
                "Identify interval type and target",
                "Check whether the range describes a future observation, a parameter or a metric.",
            ),
            (
                "Read subgroup support",
                "Look for low coverage in relevant groups, and report the number of evaluation cases.",
            ),
        ),
        technical=(
            "Nominal coverage follows from the interval method's assumptions. Marginal coverage can differ from coverage within groups or for individual observations.",
            "Estimate coverage on independent data and use appropriate uncertainty for repeated or dependent cases. Separately compare width and decision utility.",
        ),
        adapt=(
            (
                "Define interval and evaluation rules",
                "Record the outcome scale, nominal level, prediction horizon and endpoint convention.",
            ),
            (
                "Check real usefulness",
                "Compare width and coverage at the decision points that need uncertainty.",
            ),
        ),
        pitfalls=(
            (
                "Calling an interval for the mean a forecast range",
                "Name which quantity the interval describes.",
            ),
            (
                "Using calibration data to report final coverage",
                "Separate fitting, calibration and independent evaluation.",
            ),
        ),
        exercise=(
            "Would widening every interval until all five cases are covered prove the new nominal coverage?",
            "No. You would be choosing ranges from those outcomes. Use an independent evaluation and check whether the intervals are still useful.",
        ),
        python=(
            "Measure coverage and average width for the five intervals.",
            """from statistics import mean

rows = [(10, 14, 12), (14, 18, 18), (18, 22, 23), (22, 26, 25), (26, 30, 28)]
print(f"Coverage: {sum(lo <= actual <= hi for lo, hi, actual in rows) / len(rows):.0%}")
print(f"Mean width: {mean(hi - lo for lo, hi, _ in rows):g}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Observed coverage",
                    "Four covered outcomes out of five yields eighty percent.",
                    fraction("4", "5"),
                    "=",
                    "80%",
                ),
            ),
        ),
    ),
    "thresholds": reviewed_lesson(
        question="Which threshold changes outcomes, and which only adds false alerts?",
        meaning=(
            "A classification threshold turns the score into a label. Moving the threshold changes which rows are selected, while their order is unchanged.",
            "Compare the results of nearby thresholds on validation data. When two thresholds catch the same positives, prefer the one with fewer unnecessary reviews if the rest of the decision is unchanged.",
        ),
        case=WorkedCase(
            "A lower cutoff adds two alerts without catching another fault",
            "Six validation scores are 0.90, 0.80, 0.70, 0.65, 0.55 and 0.30. Faults have scores 0.90, 0.80 and 0.55. Include rows equal to the cutoff.",
            ("Cutoff", "Faults caught", "False alerts", "Alerts"),
            (("0.80", "2", "0", "2"), ("0.60", "2", "2", "4"), ("0.50", "3", "2", "5")),
            "The 0.60 cutoff adds work without detecting another fault. The 0.50 cutoff catches the third fault. Choose between practical operating points using costs and validation evidence.",
        ),
        walkthrough=(
            (
                "Apply one tie rule",
                "At 0.80, the score equal to the cutoff is included. Both selected rows are faults.",
            ),
            (
                "Inspect each newly included row",
                "Lowering to 0.60 adds scores 0.70 and 0.65. Neither is a fault.",
            ),
            (
                "Look for useful trade-offs",
                "At 0.50, the score 0.55 adds the missing fault. Compare this benefit against two unnecessary reviews.",
            ),
        ),
        why=(
            "An arbitrary default can waste capacity if it adds cases that have no benefit for the observed objective. Inspect how operators actually use a score.",
            "The comparison is conditional on these validation cases. Repeat on a representative split and measure the locked cutoff independently.",
        ),
        read=(
            (
                "Read the score ordering and threshold",
                "Check which class is positive, score direction and tie handling.",
            ),
            (
                "Report counts at each point",
                "Show captured positives, false alerts and total workload together.",
            ),
        ),
        technical=(
            "The achievable operating points depend on distinct score values and their ties. An interpolated curve does not always correspond to a deterministic threshold.",
            "Use calibrated probabilities for rules based directly on estimated probabilities and costs. Empirical threshold evaluation can use uncalibrated ranking scores.",
        ),
        adapt=(
            (
                "Use the actual review capacity",
                "Compare thresholds where the team can take action and define what each error costs.",
            ),
            (
                "Evaluate the locked rule",
                "Pick on development data and report errors and capacity on untouched observations.",
            ),
        ),
        pitfalls=(
            (
                "Assuming lower scores always improve useful recall",
                "Check which cases the new cutoff actually adds.",
            ),
            ("Ignoring rows tied at the threshold", "Document and test the inclusion rule."),
        ),
        exercise=(
            "At cutoff 0.60, could you remove two reviews without missing more faults in this example?",
            "Yes. Raising to 0.80 retains both detected faults and removes the two false alerts.",
        ),
        python=(
            "Count true and false alerts at the three cutoffs.",
            """rows = [(.90, 1), (.80, 1), (.70, 0), (.65, 0), (.55, 1), (.30, 0)]
for cutoff in (.80, .60, .50):
    selected = [label for score, label in rows if score >= cutoff]
    print(f"{cutoff:.2f}: {sum(selected)} faults, {len(selected)-sum(selected)} false alerts")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Additional false alerts",
                    "Lowering the cutoff adds two alerts, and the number of faults caught stays at two.",
                    "4",
                    "−",
                    "2",
                    "=",
                    "2",
                ),
            ),
        ),
    ),
    "training-curves": reviewed_lesson(
        question="What did a loss curve detect that the accuracy curve missed?",
        meaning=(
            "A training curve shows how a metric changes across fitting steps. Different metrics can move in different directions. Accuracy only changes when a predicted class changes. Probability loss also responds to how confident a prediction is.",
            "Inspect validation curves alongside training curves and look at the observations responsible for sudden changes.",
        ),
        case=WorkedCase(
            "One incorrect prediction becomes much more confident",
            "Two checkpoints give probabilities for the same four validation outcomes, which are 1, 1, 0 and 0. Use 0.50 as the class threshold.",
            ("Checkpoint", "Positive probabilities", "Correct classes", "Mean log loss"),
            (
                ("Earlier", "0.80, 0.70, 0.30, 0.60", "3 of 4", "About 0.46"),
                ("Later", "0.90, 0.80, 0.20, 0.99", "3 of 4", "About 1.29"),
            ),
            "Accuracy stays at 75%. Log loss worsens because the later checkpoint puts 99% probability on the positive class for a true negative.",
        ),
        walkthrough=(
            (
                "Read the hard decisions",
                "Both checkpoints get the first three decisions right and the fourth wrong.",
            ),
            (
                "Inspect predicted probabilities",
                "The last prediction becomes much more confident in the wrong outcome. Log loss penalizes the low probability left for the true class.",
            ),
            (
                "Choose the metric for the workflow",
                "Probability-sensitive decisions need a probability loss or calibration check alongside accuracy. Track both during validation.",
            ),
        ),
        why=(
            "A smooth or flat accuracy curve can hide a problem in risk estimates. A single high-confidence miss can matter to decisions that use predicted probabilities.",
            "Curves can also reveal unstable fitting or data shifts between batches. Inspect component observations before deciding whether to stop or change the recipe.",
        ),
        read=(
            (
                "Check what each line measures",
                "Review train versus validation, metric definition and aggregation window.",
            ),
            (
                "Look at the cases behind jumps",
                "Find whether changes come from threshold crossings, probability movement or a changed evaluation mix.",
            ),
        ),
        technical=(
            "Binary log loss penalizes the negative logarithm of the probability assigned to the observed outcome. Assigning near-zero probability to the true outcome can dominate a small evaluation sample.",
            "When comparing epochs, use the same evaluation records, class mapping and prediction transformation. Averages across changing batches may not be directly comparable.",
        ),
        adapt=(
            (
                "Choose related metrics",
                "Track one measure for the decision and another that tests a relevant failure mode, such as calibration.",
            ),
            (
                "Retain per-epoch validation details",
                "Store the predicted probabilities and support necessary to investigate changes.",
            ),
        ),
        pitfalls=(
            ("Monitoring the training metric alone", "Compare with a held-out evaluation curve."),
            (
                "Assuming unchanged accuracy means unchanged behavior",
                "Read probabilities and error confidence as well.",
            ),
        ),
        exercise=(
            "The fourth row's true outcome is zero. What probability did the later checkpoint assign to that true outcome?",
            "One percent. The predicted probability of the positive outcome was 99%.",
        ),
        python=(
            "Compare accuracy and log loss for both checkpoints.",
            """from sklearn.metrics import log_loss

labels = [1, 1, 0, 0]
for name, predictions in [("Earlier", [.8,.7,.3,.6]), ("Later", [.9,.8,.2,.99])]:
    correct = sum((p >= .5) == bool(y) for p, y in zip(predictions, labels))
    print(f"{name}: accuracy {correct / len(labels):.0%}, log loss {log_loss(labels,predictions):.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Probability assigned to the true negative",
                    "One minus zero point ninety-nine equals zero point zero one.",
                    "1",
                    "−",
                    "0.99",
                    "=",
                    "0.01",
                ),
            ),
        ),
    ),
    "probability-calibration": reviewed_lesson(
        question="Can an accurate overall average conceal errors within score groups?",
        meaning=(
            "Calibration compares predicted probabilities with observed frequencies at similar predicted values. Matching the overall event rate is a weaker property than matching within ranges of predicted probability.",
            "Use a reliability table or plot with bin counts. Differences matter when the scores guide actions around a threshold.",
        ),
        case=WorkedCase(
            "The overall average matches while both score groups miss",
            "A model assigns one of two probabilities on a labelled holdout. Both score groups contain 50 cases.",
            ("Score group", "Rows", "Events", "Observed frequency"),
            (("20% predicted", "50", "20", "40%"), ("80% predicted", "50", "30", "60%")),
            "Mean predicted probability and overall observed frequency both equal 50%. The lower group underpredicts by 20 points and the higher group overpredicts by 20.",
        ),
        walkthrough=(
            (
                "Calculate the pooled comparison",
                "Fifty out of 100 outcomes are positive. The predicted mean is halfway between 20% and 80% because the groups are equal in size.",
            ),
            (
                "Compare within each score group",
                "The lower group has 20 events in 50 cases and the higher group has 30. Their observed frequencies are 40% and 60%.",
            ),
            (
                "Inspect effects on decision thresholds",
                "A rule that acts at 70% includes the high-score group, even though its measured frequency was 60%. Check how calibration and threshold choice affect outcomes.",
            ),
        ),
        why=(
            "An intercept adjustment based only on average risk would miss this pattern. Reliability by score group explains where the probabilities disagree.",
            "Calibration and ranking answer different questions. A monotone recalibration can preserve which cases come first while changing how many cross a fixed probability threshold.",
        ),
        read=(
            (
                "Read bin counts and endpoints",
                "Check estimates for small bins and groups near the action threshold.",
            ),
            (
                "Use the intended horizon",
                "Make sure the outcome has matured under the definition the probability represents.",
            ),
        ),
        technical=(
            "Overall agreement can occur when overestimation in one score range balances underestimation elsewhere. A proper scoring rule measures probability quality across the observations but does not by itself locate the discrepancy.",
            "If you fit a calibration model, keep its fitting data separate from the final holdout. Reassess under changes in prevalence or population.",
        ),
        adapt=(
            (
                "Choose comparable score groups",
                "Use a consistent binning rule and retain counts to explain variability.",
            ),
            (
                "Compare against the use case",
                "Check reliability where decisions occur and evaluate recalibration on independent labels.",
            ),
        ),
        pitfalls=(
            (
                "Reporting only predicted and observed means",
                "Include bin-level comparisons because errors can cancel.",
            ),
            (
                "Fitting and scoring a calibrator on the same outcomes",
                "Use held-out predictions for independent assessment.",
            ),
        ),
        exercise=(
            "Does agreement at 50% show that a score of 80% means eight outcomes in ten?",
            "No. The observed high-score rate is six in ten in this example. Inspect that group directly.",
        ),
        python=(
            "Compare the overall averages and the two probability errors.",
            """groups = [(0.20, 20, 50), (0.80, 30, 50)]
for probability, events, total in groups:
    print(f"Predicted {probability:.0%}, observed {events / total:.0%}")
print(f"Overall observed: {sum(e for _, e, _ in groups) / sum(n for _, _, n in groups):.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Observed rate for the lower score band",
                    "Twenty outcomes out of fifty cases equals forty percent.",
                    fraction("20", "50"),
                    "=",
                    "40%",
                ),
            ),
        ),
    ),
    "decision-cost-matrix": reviewed_lesson(
        question="Which action has the lowest expected cost at this predicted risk?",
        meaning=(
            "A cost matrix records the cost of each possible action under each outcome. Multiply each cost by the predicted probability of its outcome, then sum. The lowest expected cost selects an action under the stated objective.",
            "The choice depends on probability quality and on the costs. Use the action options and consequences that apply in your workflow.",
        ),
        case=WorkedCase(
            "Inspection wins at a fault probability of 35%",
            "A machine has an estimated 35% chance of a fault. Compare doing nothing, inspecting and replacing the part, using the costs below.",
            ("Action", "Cost if normal", "Cost if faulty", "Expected cost"),
            (
                ("Do nothing", "0", "10", "3.50"),
                ("Inspect", "2", "4", "2.70"),
                ("Replace", "5", "1", "3.60"),
            ),
            "Inspection has the lowest expected cost. At a different probability or under different costs, the selected action may change.",
        ),
        walkthrough=(
            (
                "Assign outcome probabilities",
                "The fault weight is 0.35, so normal has weight 0.65.",
            ),
            (
                "Multiply and add for each action",
                "Inspection costs two in the normal outcome and four in the fault outcome. Their weighted total is 2.70.",
            ),
            (
                "Compare with feasible alternatives",
                "Doing nothing costs 3.50 in expectation and replacement 3.60. Apply any action limits before choosing the smallest cost.",
            ),
        ),
        why=(
            "A risk score tells you what may happen. The cost calculation tells you what action is preferable under stated consequences.",
            "Small model and cost changes can alter a decision near a tie. Record the inputs to the choice and review realistic alternatives.",
        ),
        read=(
            (
                "Check matrix orientation",
                "Identify actions, outcome labels, cost units and any benefits encoded as negative costs.",
            ),
            (
                "Check probability quality",
                "Use scores with a justified probability interpretation for the observed population.",
            ),
        ),
        technical=(
            "Expected cost uses outcome probabilities to weight costs for each action. The table here has distinct actions and outcomes. The Session cost-matrix interface uses class labels to index rows for outcomes and columns for actions.",
            "A minimum predicted cost need not reflect realised average cost when probabilities are miscalibrated or downstream actions do not have the assumed effects.",
        ),
        adapt=(
            (
                "Build the costs with the decision owner",
                "Use the same horizon and units for each possible outcome and action.",
            ),
            (
                "Test cost sensitivity",
                "Compare plausible cost and probability ranges, and evaluate the locked policy on new labelled observations.",
            ),
        ),
        pitfalls=(
            ("Treating a score as a probability", "Verify the model output and calibration first."),
            (
                "Comparing actions using unrelated cost scales",
                "Bring costs into a consistent unit and horizon.",
            ),
        ),
        exercise=(
            "If the fault probability rises to 80%, which listed action has the lowest expected cost?",
            "Replacement costs 1.80 in expectation, below inspection's 3.60 and doing nothing's 8.00.",
        ),
        python=(
            "Calculate costs using the fault and normal probabilities.",
            """p_fault = .35
costs = {"Do nothing": (0, 10), "Inspect": (2, 4), "Replace": (5, 1)}
scores = {name: (1 - p_fault) * normal + p_fault * faulty
          for name, (normal, faulty) in costs.items()}
for name, score in scores.items():
    print(f"{name}: {score:.2f}")
print("Choose:", min(scores, key=scores.get))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Expected inspection cost",
                    "Sixty-five percent times two plus thirty-five percent times four equals two point seven zero.",
                    "0.65",
                    "×",
                    "2",
                    "+",
                    "0.35",
                    "×",
                    "4",
                    "=",
                    "2.70",
                ),
            ),
        ),
    ),
    "decision-operating-point": reviewed_lesson(
        question="Where does a threshold give the best measured trade-off under the stated costs?",
        meaning=(
            "An operating point is the set of actions resulting from a selected threshold. Compare thresholds using the actual counts of true and false decisions, a cost model and any operational constraints.",
            "Use the same validation population for each candidate. Prices and benefits should use a consistent time horizon and reference action.",
        ),
        case=WorkedCase(
            "Giving credit for caught faults changes the comparison",
            "There are 60 validation cases, including 12 faults. A false alert costs one unit, a miss costs five, and a correctly caught fault earns three units of benefit.",
            ("Threshold", "Caught faults", "False alerts", "Missed faults", "Net cost"),
            (("A", "8", "2", "4", "−2"), ("B", "10", "6", "2", "−14")),
            "B has lower net cost under these assumptions. It also adds six alerts relative to A because it catches two more faults and produces four more false alerts.",
        ),
        walkthrough=(
            (
                "Read the counting frame",
                "Both thresholds act on the same 12 positive and 48 negative cases. The team reviews all predicted positives.",
            ),
            (
                "Price the outcomes",
                "For A, one unit each for two false alerts and five each for four misses give 22 units. Subtract 24 units of benefit for eight catches.",
            ),
            (
                "Compare feasibility",
                "B yields 16 alerts compared with ten for A. If only 12 reviews are possible, only A fits out of these two options, despite B's lower observed net cost.",
            ),
        ),
        why=(
            "Reporting one error rate leaves no explicit way to compare different harms and benefits. A cost table makes those assumptions visible for review.",
            "Work through how the result changes when a missed fault is more expensive or when review takes longer. Both changes can affect the preferred threshold even when the model scores stay fixed.",
        ),
        read=(
            (
                "Inspect all counts",
                "Check outcomes, decisions, outcome definitions and the threshold used for every candidate.",
            ),
            (
                "Compare feasible choices",
                "Read net cost beside total actions and review sensitivity to reasonable cost assumptions.",
            ),
        ),
        technical=(
            "Net cost depends on the reference from which benefits are measured. Avoid counting the same consequence twice as both a cost avoided and a separate benefit.",
            "Selecting a threshold can overfit validation evidence when many choices are considered. Check the final decision and its workload on untouched data.",
        ),
        adapt=(
            (
                "Estimate distinct consequences",
                "Set costs, benefits and capacity with the decision owner and show plausible ranges.",
            ),
            (
                "Measure the chosen threshold",
                "Use the same positive label and reporting window in validation and independent evaluation.",
            ),
        ),
        pitfalls=(
            (
                "Calling negative net cost an error in arithmetic",
                "It means benefits exceed costs under the chosen reference and assumptions.",
            ),
            (
                "Optimizing cost before checking capacity",
                "Restrict the comparison to actions the team can carry out.",
            ),
        ),
        exercise=(
            "If the review capacity increases to 16, can B be considered?",
            "Yes. It now fits. Compare it with any other feasible cutoff and recheck the assumptions before selecting.",
        ),
        python=(
            "Compute net cost and number of alerts for both candidate thresholds.",
            """for cutoff, tp, fp, fn in [("A", 8, 2, 4), ("B", 10, 6, 2)]:
    cost = fp + 5 * fn - 3 * tp
    print(f"{cutoff}: net {cost}, alerts {tp + fp}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Net cost at A",
                    "Two false alerts plus twenty for missed faults, minus twenty-four of benefit, yields minus two.",
                    "2",
                    "+",
                    "5",
                    "×",
                    "4",
                    "−",
                    "3",
                    "×",
                    "8",
                    "=",
                    "−2",
                ),
            ),
        ),
    ),
    "decision-allocation": reviewed_lesson(
        question="Which combination of actions fits the budget and delivers the most value?",
        meaning=(
            "An allocation problem chooses actions for several cases under a shared limit, such as a budget or review capacity. Maximizing each case separately can exceed that limit.",
            "The objective may maximize total benefit or minimize total cost. Constraints describe what selections are feasible. Check whether benefits are additive and whether actions are indivisible.",
        ),
        case=WorkedCase(
            "Two smaller repairs beat the highest-value individual repair",
            "A team has six units of maintenance budget. It can either fund a repair in full or leave it for another period.",
            ("Repair", "Budget needed", "Estimated benefit"),
            (("A", "4", "7"), ("B", "3", "6"), ("C", "3", "5")),
            "Repair A has the highest individual benefit but leaves only two units. Repairs B and C fit together and provide total estimated benefit 11.",
        ),
        walkthrough=(
            (
                "List feasible combinations",
                "A by itself fits. Adding either B or C to A would cost seven. B and C together cost six.",
            ),
            (
                "Compare the stated objective",
                "A yields seven and B plus C yields eleven. Under additive benefits and the given limits, B plus C is the best feasible set.",
            ),
            (
                "Check conditions before execution",
                "If repairs share dependencies, benefits may not add. Validate that the budget and timing constraints represent the real decision.",
            ),
        ),
        why=(
            "Sorting by individual value can give an infeasible or weaker portfolio when actions have different costs.",
            "Report the best feasible alternative as well. Here a delay in either smaller repair can make A the preferred choice, even though its estimated benefit is unchanged.",
        ),
        read=(
            (
                "Review the chosen actions and constraints",
                "Show total cost, total value, unused capacity and any excluded or infeasible cases.",
            ),
            (
                "Test uncertainty and alternatives",
                "Check whether modest changes in benefits or costs change the selected combination.",
            ),
        ),
        technical=(
            "This is a small binary knapsack example. A continuously divisible resource allocation has different feasible solutions.",
            "Additive predictions are an assumption. Shared capacity, dependencies or fairness constraints can require a different formulation.",
        ),
        adapt=(
            (
                "Write all material constraints",
                "Use actual budget, timing and eligibility rules. Decide whether each action can be partial.",
            ),
            (
                "Validate the allocation policy",
                "Compare it with the current practice on new data and review which predicted benefits are uncertain.",
            ),
        ),
        pitfalls=(
            (
                "Picking the highest-scoring item first",
                "Compare feasible combinations when item costs differ.",
            ),
            (
                "Ignoring interactions between actions",
                "Model dependency or exclusion rules explicitly when they affect feasibility or value.",
            ),
        ),
        exercise=(
            "If the budget rises to seven, which combination becomes feasible and best here?",
            "A and B fit at cost seven and provide benefit 13, above the benefit of A and C or B and C.",
        ),
        python=(
            "Enumerate feasible combinations in this three-repair example.",
            """from itertools import combinations

repairs = [("A", 4, 7), ("B", 3, 6), ("C", 3, 5)]
options = [group for n in range(4) for group in combinations(repairs, n)
           if sum(cost for _, cost, _ in group) <= 6]
chosen = max(options, key=lambda group: sum(value for _, _, value in group))
print("Chosen:", [name for name, _, _ in chosen])
print("Benefit:", sum(value for _, _, value in chosen))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Benefit of the feasible pair",
                    "Six units of benefit for B plus five for C equals eleven.",
                    "6",
                    "+",
                    "5",
                    "=",
                    "11",
                ),
            ),
        ),
    ),
    "probabilistic-split-conformal": reviewed_lesson(
        question="How do held-out calibration errors determine the prediction interval?",
        meaning=(
            "Split conformal prediction uses a model fitted on training data and a separate set of calibration scores. For a symmetric regression interval with absolute errors, the cutoff sets how far each prediction extends in both directions.",
            "The calibrated rank uses a finite-sample correction. Very small calibration sets may not support the requested finite cutoff for a high coverage target.",
        ),
        case=WorkedCase(
            "Nine residuals make an interval around a point forecast",
            "There are nine sorted absolute calibration errors: 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.1 and 1.6. Target 80% marginal coverage for a new point prediction of ten.",
            ("Quantity", "Result"),
            (
                ("Calibration size", "9"),
                ("Corrected one-based rank", "8"),
                ("Cutoff", "1.1"),
                ("Prediction interval", "8.9 to 11.1"),
            ),
            "The eighth calibration error is 1.1. Add and subtract it from the point forecast. Assess coverage and interval width on separate evaluation cases.",
        ),
        walkthrough=(
            (
                "Compute the corrected rank",
                "Multiply ten, which is the calibration count plus one, by 0.80 and round upward. The one-based rank is eight.",
            ),
            (
                "Select the score",
                "The eighth value in the ordered calibration errors is 1.1. If the requested rank exceeds the number of finite scores, this calibration set cannot provide that finite cutoff.",
            ),
            (
                "Construct and evaluate the interval",
                "Add and subtract 1.1 from ten. Check the bounds on independent observations rather than on the rows used to choose the cutoff.",
            ),
        ),
        why=(
            "Calibration converts measured errors into an interval width with a coverage interpretation under stated assumptions. It avoids treating a single model score as proof of uncertainty quality.",
            "A single cutoff gives the same added width for every prediction in this example. If errors grow with predicted demand, compare width and misses at low and high demand and consider a score that accounts for the changing spread.",
        ),
        read=(
            (
                "Check partition roles",
                "Verify training, calibration and test outcomes remained appropriately separate.",
            ),
            (
                "Report both coverage and width",
                "Inspect groups and distribution shifts rather than assuming a marginal guarantee applies to each case.",
            ),
        ),
        technical=(
            "The usual finite-sample coverage guarantee is marginal under exchangeability of calibration and new examples. It does not promise fixed conditional coverage per subgroup.",
            "For high coverage and small calibration sets, the rounded rank can exceed the observed scores. BuildML requires enough scores or a larger miscoverage tolerance for a finite cutoff.",
        ),
        adapt=(
            (
                "Choose the score and reference population",
                "Use outcome units and an evaluation design suited to where predictions will be made.",
            ),
            (
                "Use enough calibration cases",
                "Check the supported coverage rank, then evaluate width and actual coverage by meaningful groups.",
            ),
        ),
        pitfalls=(
            (
                "Using an interpolated percent point without the correction",
                "Select the corrected ordered score according to the method.",
            ),
            (
                "Testing coverage on calibration rows",
                "Use independent test observations for that assessment.",
            ),
        ),
        exercise=(
            "With those same nine calibration rows, does 95% nominal coverage have a finite cutoff in this procedure?",
            "The corrected rank is ten, which is beyond the nine observed errors. Add calibration rows or lower the requested coverage.",
        ),
        python=(
            "Compute the corrected rank and the two interval bounds.",
            """from math import ceil

scores = [.1, .2, .3, .4, .5, .6, .8, 1.1, 1.6]
rank = ceil((len(scores) + 1) * .80)
cutoff = sorted(scores)[rank - 1]
print(f"Rank: {rank}, cutoff: {cutoff:.1f}")
print(f"Interval: {10-cutoff:.1f} to {10+cutoff:.1f}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Corrected calibration rank",
                    "Round up ten times zero point eight to get rank eight.",
                    "⌈",
                    "10",
                    "×",
                    "0.80",
                    "⌉",
                    "=",
                    "8",
                ),
            ),
            (),
            (
                equation(
                    "Symmetric prediction bounds",
                    "Ten plus or minus one point one gives endpoints eight point nine and eleven point one.",
                    "10",
                    "±",
                    "1.1",
                    "=",
                    "[",
                    "8.9",
                    ",",
                    "11.1",
                    "]",
                ),
            ),
        ),
    ),
    "decision-bundle-boundary": reviewed_lesson(
        question="How can you tell whether the restored decision rule is the same rule?",
        meaning=(
            "A decision bundle stores a fitted choice rule, such as a threshold, cost table or allocation configuration. It does not replace the fitted model that supplies probabilities for a model-based rule.",
            "Replay the saved policy against a matching score source. Test cases near the boundary, because the same ranking and similar aggregate counts can still give different actions.",
        ),
        case=WorkedCase(
            "A score equal to the original cutoff changes after a threshold update",
            "A team has a frozen review rule that alerts at or above 0.70. After a handoff it sees a proposed threshold of 0.72. Compare the actions on three unchanged scores.",
            ("Record", "Score", "Action with 0.70 cutoff", "Action with 0.72 cutoff"),
            (
                ("A", "0.69", "Clear", "Clear"),
                ("B", "0.70", "Review", "Clear"),
                ("C", "0.75", "Review", "Review"),
            ),
            "B changes action despite having the same score and ranking. If the aim was to restore the same policy, resolve the discrepancy before using it.",
        ),
        walkthrough=(
            (
                "Fix the score source",
                "Compare the same cases under the same predictor and label orientation.",
            ),
            (
                "Apply each policy with the same equality convention",
                "A falls below both cutoffs. B meets the first cutoff exactly and falls below the second. C clears both thresholds.",
            ),
            (
                "Check the saved rule and replay",
                "Version the policy independently from the predictor. Compare the selected cases and the disclosed settings on a fixed scoring batch.",
            ),
        ),
        why=(
            "A policy change can affect customers or workload without any model changes. Reproducing the model therefore does not reproduce the workflow by itself.",
            "Boundary cases make a good acceptance test because a small numerical or convention change can flip the action.",
        ),
        read=(
            (
                "Read how scores are supplied",
                "Check which positive label, probability column or input score column the plan uses.",
            ),
            (
                "Read the policy alongside the actions",
                "Inspect the method, costs, threshold, constraints and the case identities selected under the saved version.",
            ),
        ),
        technical=(
            "A model-probability threshold uses a compatible fitted classifier. A column-based allocation uses the identified input columns and constraints. Restore the inputs implied by the saved method.",
            "Threshold, cost matrix and allocation bundles record different parameters. A fit checkpoint and a decision-policy file are complementary artifacts.",
        ),
        adapt=(
            (
                "Version the score source and policy together",
                "Record the fitted estimator or score-column schema, the policy type and any class labels and costs.",
            ),
            (
                "Quantify the impact of any intended change",
                "Compare transitions in actions, missed outcomes and workload on current evidence before retiring the original rule.",
            ),
        ),
        pitfalls=(
            (
                "Inspecting only the number selected",
                "Compare row-wise decisions to see which cases changed.",
            ),
            (
                "Treating a policy restored with incompatible scores as equivalent",
                "Align input units, class orientation and feature representation before applying the saved rule.",
            ),
        ),
        exercise=(
            "If the same predictor generates scores for both runs and only B's action changes, should you refit the predictor first?",
            "Start with the policy settings and equality convention. The observed difference is fully explained here by the changed threshold.",
        ),
        python=(
            "Compare the decisions produced by the reference and proposed cutoffs.",
            """scores = {"A": .69, "B": .70, "C": .75}
for cutoff in (.70, .72):
    selected = [key for key, score in scores.items() if score >= cutoff]
    print(f"{cutoff:.2f}: {selected}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Record B under the two cutoffs",
                    "Zero point seven zero meets the original cutoff and is below the proposed cutoff.",
                    "0.70",
                    "≥",
                    "0.70",
                    word("\u00a0and\u00a0"),
                    "0.70",
                    "<",
                    "0.72",
                ),
            ),
        ),
    ),
}
