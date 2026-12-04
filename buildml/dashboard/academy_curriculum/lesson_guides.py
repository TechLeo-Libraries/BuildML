"""Worked lessons for reading and acting on EDA and evaluation results."""

from __future__ import annotations

from typing import TypedDict


class LessonGuide(TypedDict):
    question: str
    meaning: tuple[str, ...]
    case_title: str
    case: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    takeaway: str
    walkthrough: tuple[tuple[str, str], ...]
    why: tuple[str, ...]
    read: tuple[tuple[str, str], ...]
    technical: tuple[str, ...]
    adapt: tuple[tuple[str, str], ...]
    pitfalls: tuple[tuple[str, str], ...]
    exercise: tuple[str, str]


LESSON_GUIDES: dict[str, LessonGuide] = {
    "missing-data": {
        "question": "Which values are missing, and what can you safely fill?",
        "meaning": (
            "A blank is evidence about how a record was collected. It could mean the measurement failed, the question did not apply, or nobody asked. Those cases can have the same representation in a file and require different decisions.",
            "Start by counting gaps in the column you will use. Then check who is missing, when the gaps appear, and whether that information will be available at prediction time. A table-wide percentage can hide a nearly empty feature.",
        ),
        "case_title": "A late batch changes the median",
        "case": (
            "A lab records a numeric measurement and two complete columns on six orders. The last two "
            "orders were held out before choosing a fill rule. The dashes below mark measurements the lab did not record."
        ),
        "columns": ("Partition", "Measurement values", "Missing", "Rows"),
        "rows": (("Training", "8, 12, —, 14", "1", "4"), ("Held out", "30, —", "1", "2")),
        "takeaway": "The fill value is 12 for both partitions. The held-out measurement of 30 stays out of the fit.",
        "walkthrough": (
            (
                "Count the gaps",
                "Two measurements are missing across six orders, so this column is 33.3% missing. Across all 18 cells in the table, only 11.1% are missing.",
            ),
            (
                "Fit the rule",
                "The three observed training values are 8, 12 and 14. The middle value is 12. Save it alongside the model.",
            ),
            (
                "Apply it to held-out data",
                "Fill the blank on the held-out order with 12. Pooling both partitions would give a median of 13, because the middle values would be 12 and 14. That would let the holdout influence the preprocessing.",
            ),
        ),
        "why": (
            "A model can learn from the fact that a measurement is missing. If a test was ordered only for complex cases, a missing flag may reflect that workflow. Its predictive value can vanish when a different lab adopts a different ordering policy.",
            "Filling a value creates an input the model can use. Keep the original missingness for audit and monitor whether the fill rate or the distribution of observed values changes after training.",
        ),
        "read": (
            (
                "Locate the gaps",
                "Compare the rate by column, source, time window and groups relevant to the task. Check the row count behind each percentage.",
            ),
            (
                "Read the scope",
                "Find out which counts describe the full upload and which use a smaller analysis set. If the missingness is concentrated in a short time window, inspect that window separately.",
            ),
            (
                "Compare a held-out result",
                "Test the simple median baseline against a missingness-aware model or a justified indicator. Check whether scores and error rates change for records with missing values.",
            ),
        ),
        "technical": (
            "Missing completely at random means that the chance of a gap depends on neither observed nor missing values. Under missing at random it can depend on the observed fields you condition on. If the chance still depends on the missing value itself, the mechanism is missing not at random. The observed table alone usually cannot distinguish the last two.",
            "Median filling preserves a robust center for one numeric feature, but it makes all filled values identical. That changes variance and associations, so uncertainty estimates from a filled table need special care. For inference, consider a model of the missingness and sensitivity analysis, or multiple imputation when its assumptions fit.",
        ),
        "adapt": (
            (
                "Decide what a blank means",
                "Identify empty strings, placeholder codes and fields that are structurally inapplicable. Preserve legitimate zeros and categories.",
            ),
            (
                "Match the data flow",
                "Fit the imputer inside each training fold. If production data arrives by month or site, validate on a later month or a held-out site.",
            ),
            (
                "Monitor the fill",
                "Log the number filled and check for a source that suddenly goes from occasional gaps to an entirely missing column.",
            ),
        ),
        "pitfalls": (
            (
                "Using the target to fill an input",
                "A fill that requires the outcome cannot be reproduced when you make a prediction. Build it only from fields available at that point.",
            ),
            (
                "Calling every blank random",
                "An outage often affects a specific source or period. Compare the observed rates by source before assuming a global fill is sufficient.",
            ),
        ),
        "exercise": (
            "Suppose all remaining measurements from one site disappear next week. What would you check before applying the saved median?",
            "Check the collection system and the site's expected fields. The model may now depend on an imputed value for every case at that site. Compare the missing rate and the held-out errors for similar cases before choosing a fallback.",
        ),
    },
    "duplicate-records": {
        "question": "Is this a repeated row, a conflict, or another legitimate event?",
        "meaning": (
            "Two exports can contain the same record twice. A database can also contain several rows about the same real-world thing because they describe different events. You need to know what one row represents before deciding which rows are duplicates.",
            "An exact duplicate repeats all fields you compare. A duplicate key repeats the fields that identify the record. Matching keys with different values deserve a closer look because either value could represent a correction, a real update or a broken join.",
        ),
        "case_title": "Six rows in an order-line export",
        "case": "An order can contain several items. Here an order ID and an item ID together should identify one line in a snapshot. The last two imports show different quantities for the same line.",
        "columns": ("Row", "Order ID", "Item ID", "Quantity"),
        "rows": (
            ("1", "1", "a", "1"),
            ("2", "1", "b", "1"),
            ("3", "2", "c", "3"),
            ("4", "2", "c", "3"),
            ("5", "3", "d", "1"),
            ("6", "3", "d", "2"),
        ),
        "takeaway": "Remove one verified duplicate copy. Resolve the quantity conflict using the source or a reliable version field.",
        "walkthrough": (
            (
                "Compare whole rows",
                "Ignore the displayed row number. Rows 3 and 4 match across order, item and quantity. There are five distinct rows, so one row is an extra exact copy.",
            ),
            (
                "Compare keys",
                "There are four distinct order–item keys across six rows, so two rows are extra by key. Four rows participate in repeated keys, because there are two pairs.",
            ),
            (
                "Check the source of the conflict",
                "Rows 5 and 6 disagree on quantity. A timestamp or the original order record could establish which value belongs in the snapshot.",
            ),
        ),
        "why": (
            "Extra copies give some observations extra weight. A duplicated sale can inflate volume, change class balance or make the model optimize for cases that were overrepresented by an export error.",
            "If copies or related events straddle a train/test split, a model can appear to generalize when it sees nearly the same case in both partitions. Keep related records together when the goal is prediction on new orders or customers.",
        ),
        "read": (
            (
                "Confirm the key",
                "Ask whether rows represent orders, items, shipments or events. The order ID alone would incorrectly flag rows 1 and 2.",
            ),
            (
                "Check the counting convention",
                "A count of extra rows tells you how many would go under a keep-one rule. A count of all participating rows tells you how large the review set is.",
            ),
            (
                "Inspect disagreements",
                "Compare the non-key fields on each repeat. If a join caused the repeated keys, compare row counts and key uniqueness before and after the join.",
            ),
        ),
        "technical": (
            "The key must fit the grain of the output. An order snapshot may need an order–item key, while an order history may also need a version or event timestamp. Repeated missing keys should be investigated separately because they do not establish that records refer to the same thing.",
            "Normalize case, whitespace or units only when the source semantics support it. Use an explicit similarity rule and review a sample before collapsing near matches. Keep a reversible mapping from removed rows to the retained records.",
        ),
        "adapt": (
            (
                "List the fields that identify one record",
                "Add a site or date field if IDs are reused across sites or periods.",
            ),
            (
                "Choose a conflict policy",
                "For snapshots, retain a verified latest version. For event histories, preserve both events and validate their order.",
            ),
            (
                "Validate the split",
                "Check whether any entity or confirmed repeat occurs in both training and evaluation before scoring the model.",
            ),
        ),
        "pitfalls": (
            (
                "Dropping every duplicate order ID",
                "That removes valid order lines and changes quantities. Test the composite key first.",
            ),
            (
                "Keeping the first row in file order",
                "File order can reflect the export process. Base a keep rule on a source field with meaning.",
            ),
        ),
        "exercise": (
            "The source confirms that row 6 is a later modification. How many rows belong in the latest snapshot?",
            "Four. Keep distinct items a and b, one copy of c, and the verified latest quantity for d. A history table could retain both versions of d.",
        ),
    },
    "correlation": {
        "question": "What does a strong or weak linear association tell you?",
        "meaning": (
            "Pearson correlation measures how two numeric variables move together along a straight line. Its sign gives the direction and its magnitude describes the strength of that linear pattern. The units of the original columns cancel.",
            "Compute it on paired observations. If one temperature sensor fails on a date, that date contributes only when both readings are present. Keep track of the number of complete pairs when you compare results across columns.",
        ),
        "case_title": "The same temperature in two units",
        "case": "A log contains Celsius and Fahrenheit for every reading. A heatmap shows a correlation of 1.00 between the two columns.",
        "columns": ("Reading", "Celsius", "Fahrenheit"),
        "rows": (("1", "0", "32"), ("2", "10", "50"), ("3", "20", "68"), ("4", "30", "86")),
        "takeaway": "Each rise of 10 degrees Celsius corresponds to a rise of 18 degrees Fahrenheit. If the columns represent the same reading, one is enough for modelling.",
        "walkthrough": (
            (
                "Find the paired means",
                "The Celsius mean is 15 and the Fahrenheit mean is 59. The first readings are 15 and 27 degrees below their respective means.",
            ),
            (
                "Check the directions",
                "Below-mean Celsius readings always pair with below-mean Fahrenheit readings. The above-mean readings also line up. Every product of the paired deviations contributes positively to the covariance.",
            ),
            (
                "Remove the units",
                "The Fahrenheit deviations are all 1.8 times the Celsius deviations. The same multiplier appears in the covariance and the product of the standard deviations. It cancels, leaving a correlation of 1.",
            ),
        ),
        "why": (
            "A strong pair can identify redundant features, repeated measurements or an unexpected proxy for the outcome. Use the column definitions to tell these cases apart before dropping anything.",
            "A weak pair can still contain structure. A machine might wear faster at either extreme of a setting and slowest in the middle. Symmetry can cancel the linear association even when the curve is clear.",
        ),
        "read": (
            (
                "Check the paired count",
                "A result from four pairs is much less stable than a similar result from several hundred independent pairs. Follow up on pairs where many rows were discarded.",
            ),
            (
                "Look at the scatter plot",
                "Check for curves, isolated extremes and distinct clusters. One extreme reading can pull the coefficient toward either direction.",
            ),
            (
                "Compare within groups",
                "A pooled association can arise because departments or seasons have different averages. Repeat the plot within meaningful groups and explain the comparison you plan to use.",
            ),
        ),
        "technical": (
            "A Pearson coefficient is undefined if either complete-pair column has zero variance. A nearly constant column may produce a coefficient dominated by measurement noise or one unusual row.",
            "Use Spearman correlation when a monotonic relationship is the question. Mutual information can detect broader dependence, with an estimate that depends on sample size and method. For uncertainty, account for clustering or serial dependence when resampling paired observations.",
        ),
        "adapt": (
            (
                "Pick measurements at the same grain",
                "Align readings by time and entity before computing complete pairs. A many-to-many join would change the weighting.",
            ),
            (
                "Check the analysis population",
                "Record whether the coefficient comes from sampled or full data. If ordered data are sampled, verify that the important periods and groups are represented.",
            ),
            (
                "Use domain evidence",
                "If two features look redundant, test the model with one removed on held-out data. Keep the feature with more reliable coverage at prediction time.",
            ),
        ),
        "pitfalls": (
            (
                "Treating a large coefficient as a causal effect",
                "Time, site or a shared input can move both variables. A causal question requires a design that addresses those explanations.",
            ),
            (
                "Calling zero correlation independence",
                "Plot the data and try a statistic suited to the relationship you expect. Pearson can miss a perfect U-shaped pattern.",
            ),
        ),
        "exercise": (
            "If one sensor only reports Fahrenheit when temperatures exceed freezing, can the complete-pair correlation tell you how often that sensor failed on colder days?",
            "No. The coefficient describes the rows both sensors reported. Compare coverage by temperature or inspect the sensor log to learn about the missing cold-weather readings.",
        ),
    },
    "group-disparity": {
        "question": "Who gets selected, and which errors does each group face?",
        "meaning": (
            "A selection rate counts how often a model makes a positive decision within a group. It answers who gets approved, flagged or offered a service. You can compare selection rates even before outcomes are available.",
            "Error rates ask different questions. Recall splits actual positives into those the model found and those it missed. The false positive rate asks how often actual negatives were selected. One comparison can look reassuring while the others reveal a problem.",
        ),
        "case_title": "Similar approval rates, different errors",
        "case": "A review team compares decisions for 100 applications on a holdout. For this example, approval is the positive decision and an independently checked eligibility label is the outcome.",
        "columns": (
            "Group",
            "Eligible and approved",
            "Eligible and missed",
            "Ineligible and approved",
            "Ineligible and denied",
        ),
        "rows": (("A", "20", "5", "0", "25"), ("B", "12", "0", "6", "32")),
        "takeaway": "Approval rates differ by 4 percentage points. Group A has five missed eligible applicants, while group B has six approvals among ineligible applicants. Those findings call for different investigations.",
        "walkthrough": (
            (
                "Use every applicant for selection",
                "Group A approved 20 of 50 applicants, or 40%. Group B approved 18 of 50, or 36%. The absolute gap is 4 percentage points and the smaller rate is 90% of the larger rate.",
            ),
            (
                "Use eligible applicants for recall",
                "Group A approved 20 of 25 eligible applicants, or 80%. Group B approved 12 of 12, or 100%. The two denominators come from the checked eligibility labels.",
            ),
            (
                "Use ineligible applicants for false positives",
                "Group A approved none of 25 ineligible applicants. Group B approved 6 of 38, or 15.8%. Zero observed errors in a small group still leaves uncertainty.",
            ),
        ),
        "why": (
            "Looking only at the approval gap would miss the five eligible applicants denied in group A. Looking only at recall would miss the additional review work caused by group B's false positives. Start with the consequence you want to understand, then choose the relevant rate.",
            "An apparent disparity can come from different label coverage, collection practices, score distributions or thresholds. The comparison helps you decide what to inspect. It cannot identify the cause on its own.",
        ),
        "read": (
            (
                "Confirm the positive decision and label",
                "Approval and eligibility answer separate questions. Verify that eligibility was assessed for denied applications as well as approved ones.",
            ),
            (
                "Read each rate with its count",
                "Keep each group's denominators beside the comparison. Group B's perfect observed recall covers only 12 eligible applicants.",
            ),
            (
                "Examine where the errors occur",
                "Inspect errors near the threshold as well as cases with highly confident scores. Compare sites or periods with comparable collection and label rules.",
            ),
        ),
        "technical": (
            "Selection parity compares positive-decision rates. Equal opportunity compares true positive rates. Equalized odds asks for both true and false positive rates to agree. If groups have different positive prevalence, equal error rates can still produce different selection rates.",
            "An error rate is undefined when its relevant group has no outcome of that class. Report label coverage, denominators and uncertainty. Repeated applications from one person need a group-aware uncertainty calculation. A ratio also needs a positive reference rate.",
        ),
        "adapt": (
            (
                "Choose a real audit question",
                "Decide whether the main concern is access, missed cases, unnecessary follow-up, or more than one of these.",
            ),
            (
                "Keep the holdout aligned",
                "Use the deployment threshold, a relevant future or held-out period, and audit columns available under your data policy. Separate unknown group membership from known categories.",
            ),
            (
                "Trace the label",
                "If only approved cases are verified, report selection rates and label coverage. Investigate the missing outcomes before interpreting group error rates.",
            ),
        ),
        "pitfalls": (
            (
                "Declaring fairness from one ratio",
                "The ratio summarizes two selection rates. Look at the error counts and the setting before drawing any conclusion about the decisions.",
            ),
            (
                "Smoothing away small groups",
                "Show the denominator and uncertainty. Combine cohorts only when the grouping still answers the audit question.",
            ),
        ),
        "exercise": (
            "If group B misses one additional eligible applicant, how far does its recall move?",
            "It falls from 100% to about 91.7%. One changed decision amounts to 8.3 percentage points with only 12 eligible applicants.",
        ),
    },
    "confusion-matrix": {
        "question": "When the model is wrong, what kind of work does it create?",
        "meaning": (
            "A confusion matrix puts every labelled prediction in one of four cells. Mark which class is positive. In the table below, rows are actual outcomes and columns are model predictions.",
            "Each rate answers a question about a different group. Precision starts with alerts and asks how many are real. Recall starts with real cases and asks how many were alerted. The false positive rate starts with real negatives and asks how many raised a false alarm.",
        ),
        "case_title": "Twenty alerts from a hundred cases",
        "case": "A team wants to catch faults in a stream of equipment inspections. It checks 100 labelled inspections at one fixed threshold. A fault is the positive outcome.",
        "columns": ("Actual outcome", "Predicted fault", "Predicted normal", "Total"),
        "rows": (
            ("Fault", "12 true positives", "3 false negatives", "15"),
            ("Normal", "8 false positives", "77 true negatives", "85"),
            ("Total", "20", "80", "100"),
        ),
        "takeaway": "The team gets 20 alerts to investigate. Eight are false alarms, and three faults were missed.",
        "walkthrough": (
            (
                "Read down the alert column",
                "Of the 20 alerts, 12 are faults. Precision is 60%. The other eight alerts still consume review time.",
            ),
            (
                "Read across the fault row",
                "Of the 15 actual faults, 12 were caught. Recall is 80%.",
            ),
            (
                "Read across the normal row",
                "Eight of 85 normal cases raised an alert. The false positive rate is 9.4%. Accuracy counts correct outcomes across both rows, so it is 89%.",
            ),
        ),
        "why": (
            "A missed fault can leave equipment uninspected. A false alarm costs staff time. The overall accuracy of 89% puts those outcomes into one number and gives them equal weight. Start with the two error counts when their consequences differ.",
            "The table also exposes an operational limit. A team that can inspect only 15 items cannot handle all 20 alerts under the current rule. You can compare thresholds using expected volume and the cost of missed faults.",
        ),
        "read": (
            (
                "Check the axes",
                "Some tools transpose their matrix or change class order. Find the cells by their labels before treating any cell as a false alarm.",
            ),
            (
                "Choose a denominator",
                "Use actual positives for missed faults, actual negatives for false alarms, and predicted positives for the share of alerts that are genuine.",
            ),
            (
                "Compare like for like",
                "Use the same holdout and the same positive class for model comparisons. Show counts alongside any row-normalized or column-normalized matrix.",
            ),
        ),
        "technical": (
            "One matrix describes one threshold. A precision–recall curve shows what changes as the threshold moves, while a reliability diagram asks whether the scores have a probability interpretation.",
            "Precision depends on prevalence even if recall and the false positive rate stay fixed. When faults become rarer, the same false positive rate is applied to more negative cases. If there are no alerts, precision is undefined. If there are no labelled faults, recall is undefined.",
        ),
        "adapt": (
            (
                "Define the two mistakes",
                "Write what a false alarm and a miss mean in your setting. Use the label the team will actually verify.",
            ),
            (
                "Report at the intended threshold",
                "Choose the threshold on validation data, then make the matrix on an untouched test set or a later period.",
            ),
            (
                "Break down the review burden",
                "Check alert counts and misses by time, site and any population whose errors need separate attention.",
            ),
        ),
        "pitfalls": (
            (
                "Reading normalized cells as counts",
                "A row-normalized value describes the share of that actual class. Bring back the original counts before estimating workload.",
            ),
            (
                "Replacing undefined with evidence of failure",
                "A displayed zero might come from a library convention. Check the denominator and say when the rate was undefined.",
            ),
        ),
        "exercise": (
            "Precision is 60% and the false positive rate is about 9.4%. Which figure tells you what fraction of the review queue was wasted on normal cases?",
            "Use the alert column. Eight of the 20 alerts were normal, or 40%. The false positive rate uses all 85 normal cases, including those with no alert.",
        ),
    },
    "thresholds-and-costs": {
        "question": "Where should the alert threshold sit when review capacity is limited?",
        "meaning": (
            "A threshold turns a score into an action. Lowering it usually flags more cases. That can catch more positives and create more false alarms. The score and the cost of acting belong to different parts of the decision.",
            "Choose an operating point by comparing the harms and capacity on validation data. Record the threshold and the conditions you assumed so a later team can tell when the choice needs revisiting.",
        ),
        "case_title": "The cheaper threshold would overfill the queue",
        "case": "A validation period has 20 actual faults. Staff can review 30 alerts per period. The team assigns a missed fault 5 cost units and a false alarm 1 unit. Both thresholds were tested on the same cases.",
        "columns": ("Threshold", "Missed faults", "False alarms", "Alerts", "Error cost"),
        "rows": (("A · higher", "4", "10", "26", "30"), ("B · lower", "2", "18", "36", "28")),
        "takeaway": "B has the lower error cost. A fits the current capacity. With a 30-alert limit, compare A with other thresholds that also fit before choosing a final rule.",
        "walkthrough": (
            (
                "Count the alerts",
                "A catches 16 of 20 faults. Add 10 false alarms for 26 alerts. B catches 18 faults and adds 18 false alarms for 36 alerts.",
            ),
            (
                "Price the errors",
                "A pays 20 units for misses and 10 for false alarms. B pays 10 for misses and 18 for false alarms. The totals are 30 and 28.",
            ),
            (
                "Apply the capacity limit",
                "A stays four below the limit. B goes six over. A is the only feasible option of the two for this validation period.",
            ),
        ),
        "why": (
            "A default such as 0.5 may be convenient and still produce too many alerts or miss the highest-cost cases. A validation comparison lets you tie the score to what the team can actually do.",
            "If the review queue backs up, some alerts will be acted on late or skipped. Measure load by the period or shift that matters. A monthly average can hide overloaded days.",
        ),
        "read": (
            (
                "Read counts beside rates",
                "Compare expected review volume and missed cases for the same score threshold. Percentages alone do not tell you whether staffing can handle the queue.",
            ),
            (
                "Check a feasible range",
                "Look for thresholds with manageable workload under several cost assumptions or across several periods.",
            ),
            (
                "Lock it before the test",
                "After choosing on validation data, measure alert volume and error on untouched data. Record the positive class and how ties at the threshold are handled.",
            ),
        ),
        "technical": (
            "An error-cost calculation can use uncalibrated scores when you measure the realized outcomes at each threshold. Choosing a threshold directly from a probability and a cost model requires probabilities calibrated for the population where you will act.",
            "This example assumes constant costs, one action per alert and an absolute capacity. When cases have different costs, consider expected benefit per case. If capacity varies or score ties are common, decide how a ranked queue will handle the cutoff.",
        ),
        "adapt": (
            (
                "Estimate costs at the point of action",
                "Include staff time and the consequence of a miss. If the estimates are uncertain, vary them and see whether the choice changes.",
            ),
            (
                "Count alerts per staffing window",
                "Evaluate on busy days or shifts and use the capacity the team can sustain. Include follow-up work in the volume.",
            ),
            (
                "Set a review date",
                "Track prevalence, score distribution, staffing and actual outcomes. Recheck the chosen threshold when any of them shifts materially.",
            ),
        ),
        "pitfalls": (
            (
                "Optimizing on the final test set",
                "That makes test performance part of threshold selection. Keep a separate validation period or use appropriately nested resampling.",
            ),
            (
                "Assuming a lower threshold is always better",
                "Check extra false alarms and delays. A rule that cannot be processed can miss cases despite higher measured recall.",
            ),
        ),
        "exercise": (
            "If the team could review 40 alerts and the missed-fault cost dropped to 3 units, which of these two thresholds would have the lower cost?",
            "A. It costs 22 units, while B costs 24. Both fit a 40-alert queue, so the revised costs decide the comparison.",
        ),
    },
    "calibration": {
        "question": "When the model says 80%, how often does the event happen?",
        "meaning": (
            "A calibrated probability can be read as a frequency over comparable cases. When a model assigns 80% to many events, about 80% of those events should occur. Calibration checks that interpretation on labelled data.",
            "Ranking is a separate property. A model can put higher-risk cases ahead of lower-risk ones and systematically overstate the probability for both. That matters when a decision uses the number on the screen.",
        ),
        "case_title": "Two groups of 100 forecasts",
        "case": "A model assigns one of two probabilities to 200 cases. Observe the outcomes later and compare the expected rates with the observed rates.",
        "columns": ("Forecast probability", "Cases", "Events", "Observed frequency"),
        "rows": (("20%", "100", "20", "20%"), ("80%", "100", "60", "60%")),
        "takeaway": "The 20% forecasts match their observed frequency. The 80% forecasts overstate risk by 20 percentage points in this sample.",
        "walkthrough": (
            (
                "Compare a bin with its diagonal",
                "On a reliability plot, put the predicted probability on the horizontal axis and the observed frequency on the vertical axis. The 80% bin is at 80% across and 60% up, below the ideal diagonal.",
            ),
            (
                "Score predictions individually",
                "For the 80% group, each event has squared error 0.04 and each non-event has squared error 0.64. Weight those errors by the 60 events and 40 non-events. The group's mean is 0.28.",
            ),
            (
                "Combine the groups",
                "The same calculation gives 0.16 for the 20% group. They have equal sizes, so the overall Brier score is 0.22. With unequal sizes, weight each group's score by its row count.",
            ),
        ),
        "why": (
            "A case given 80% risk might cross a review or intervention threshold that a 60% estimate would not. Probability errors can change decisions even when the order of cases remains useful.",
            "Calibration can move when prevalence, label rules or the mix of cases changes. Check it on a later period and inspect bins used by your policy, especially near an action threshold.",
        ),
        "read": (
            (
                "Read the bins and counts",
                "Inspect the mean predicted probability, observed fraction and number of rows. An apparently large gap in a sparse bin can be uncertain.",
            ),
            (
                "Check the parts used for decisions",
                "A chart that looks acceptable overall can hide poor calibration at high risk or within important subgroups. Report enough counts to judge those slices.",
            ),
            (
                "Read a proper score with context",
                "Compare Brier score or log loss on the same dataset to a baseline. A better overall score alone cannot tell you exactly which probabilities improved.",
            ),
        ),
        "technical": (
            "Most models emit a range of scores, so a reliability chart groups nearby values. Equal-width bins preserve a consistent probability scale. Equal-count bins can stabilize counts while hiding narrow areas of poor calibration. Show the bin rule and weights when relevant.",
            "Fit sigmoid or isotonic calibration on data the underlying model did not train on, or use out-of-fold scores. Evaluate the combined model and calibrator on untouched outcomes. Isotonic fits can be unstable when calibration data are sparse, especially near the limits.",
        ),
        "adapt": (
            (
                "Define the score",
                "Confirm which outcome the score refers to and the horizon it predicts. Include only cases with enough follow-up for the event to have been observed.",
            ),
            (
                "Choose an evaluation split",
                "Use a later period or held-out groups when that reflects deployment. Keep calibration fitting separate from final evaluation.",
            ),
            (
                "Show uncertainty and frequency",
                "Report counts for small bins and use an interval or group-aware resampling when appropriate. Compare with the base event rate.",
            ),
        ),
        "pitfalls": (
            (
                "Using a raw decision score as a probability",
                "Verify the model output before putting it on a reliability plot. A score may only describe order.",
            ),
            (
                "Reading a high AUC as calibration",
                "A monotonic transformation can preserve ranking and change every probability. Inspect the reliability chart and a proper probability score.",
            ),
        ),
        "exercise": (
            "Suppose the 80% group contained five cases and three events. Would the plotted point move?",
            "The point stays at 80% predicted and 60% observed. It has much less evidence behind it, so show the count before judging the gap.",
        ),
    },
    "class-imbalance": {
        "question": "Is the model finding rare cases or mostly getting easy negatives right?",
        "meaning": (
            "Class imbalance means some outcomes occur much less often than others. A model can appear highly accurate by predicting the common class for everyone. Start with the actual label count to see what that baseline would achieve.",
            "Rare positives can also make results fragile. With only a few positives in the test set, one miss moves recall by a large amount. Plan how to measure performance before choosing a class weight, sampling scheme or threshold.",
        ),
        "case_title": "One thousand cases, ten faults",
        "case": "A team compares predicting normal for everyone with a threshold that sends some inspections to a review queue. The same ten faults are present in both evaluations.",
        "columns": ("Rule", "Faults caught", "False alarms", "Missed faults", "Accuracy"),
        "rows": (
            ("Predict normal", "0", "0", "10", "99.0%"),
            ("Review at chosen threshold", "8", "12", "2", "98.6%"),
        ),
        "takeaway": "The review rule catches eight faults at a cost of 12 false alarms. Whether that is worth doing depends on how the team handles twenty alerts.",
        "walkthrough": (
            (
                "Find the prevalence",
                "Ten actual faults out of 1,000 labelled cases give 1% prevalence. Predicting normal for everyone is right on 990 cases.",
            ),
            (
                "Read the review queue",
                "The second rule flags 20 cases. Eight are faults, so precision is 40%. It finds eight of the ten faults, so recall is 80%.",
            ),
            (
                "Check the accuracy trade-off",
                "There are 978 correctly predicted normal cases and eight correctly found faults. Together that is 986 of 1,000. Accuracy counts the 12 false alarms and two missed faults together.",
            ),
        ),
        "why": (
            "The accuracy drop of 0.4 percentage points hides a large increase in useful detection. Pick measures that tell the team how many real cases it can find and what it will have to review.",
            "A rare class often has multiple subtypes. A model that finds common faults may still miss the variant that is most expensive. Inspect the positive labels and examples, especially when the dataset is small.",
        ),
        "read": (
            (
                "Establish a baseline",
                "Record prevalence and the always-common-class accuracy. For a precision–recall plot, prevalence is a reference for an uninformative ranking in that evaluation set.",
            ),
            (
                "Read the alert volume with precision and recall",
                "Use the same threshold on all comparisons. Compare how many cases a reviewer would see each day and how many positives remain missed.",
            ),
            (
                "Look for stability",
                "Include the positive counts within splits and important groups. Eight of ten positives gives a much less precise estimate than 80 of 100.",
            ),
        ),
        "technical": (
            "Resampling or class weighting changes the loss the model trains on. Apply resampling inside each training fold and keep the evaluation prevalence representative. If you use the model's output as a probability, check calibration on the actual deployment mix.",
            "Stratification can preserve a class proportion when rows are independent. It cannot solve too few distinct positive groups, observations clustered by patient, or a time boundary. Report what the evaluation actually tests.",
        ),
        "adapt": (
            (
                "Audit the label source",
                "Verify rare cases and identify uncertain or delayed labels. Use the decision point and follow-up horizon you expect in production.",
            ),
            (
                "Define a useful baseline",
                "Choose a metric tied to the operation, such as recall at a feasible alert count. Compare against the team's current rule as well as the majority baseline.",
            ),
            (
                "Experiment in training only",
                "Try class weights or a different learner before adding synthetic cases. Evaluate all choices at the original holdout prevalence and compare threshold-level counts.",
            ),
        ),
        "pitfalls": (
            (
                "Balancing the holdout",
                "That changes the apparent review yield. Keep the original mix when estimating what will happen in practice.",
            ),
            (
                "Treating no alerts as zero measured precision",
                "There were no predicted positives in the majority baseline, so precision is undefined. Recall was zero because there were ten actual faults.",
            ),
        ),
        "exercise": (
            "At the same 80% recall and false positive rate, what happens to precision if faults become less common?",
            "It falls. The team gets fewer true alerts for about the same false alarm burden. Recompute expected counts at the new prevalence.",
        ),
    },
    "sample-size-and-power": {
        "question": "How much evidence sits behind the reported metric?",
        "meaning": (
            "A row count tells you how much data arrived. The number of independent observations relevant to the question tells you how much evidence you have. For recall, start by counting confirmed positives in the test partition.",
            "Power concerns a study you plan to run. It is the probability of detecting a specified effect under a given design and analysis. An observed dataset size does not tell you power until you state the effect, variability and decision rule.",
        ),
        "case_title": "Two test positives make recall jump",
        "case": "A dataset has 100 rows and ten positives. A stratified test partition of 20 rows contains two positives. Compare that with evaluations where many more positives are observed.",
        "columns": (
            "Evaluation",
            "Positives",
            "One changed decision moves recall by",
            "Recall example",
        ),
        "rows": (
            ("Small test partition", "2", "50 points", "1 of 2 is 50%"),
            ("Larger test", "20", "5 points", "16 of 20 is 80%"),
            ("Larger still", "200", "0.5 points", "160 of 200 is 80%"),
        ),
        "takeaway": "One corrected prediction can double observed recall in the first test. Count actual test positives before treating a difference as a model improvement.",
        "walkthrough": (
            (
                "Find the relevant cases",
                "Recall uses cases labelled positive. The 18 negatives in the small test are important for false alarms, but they do not enter the recall calculation.",
            ),
            (
                "Work out the smallest change",
                "With two positives, a single decision changes measured recall by half the denominator, or 50 percentage points. With 200, it changes recall by half a point.",
            ),
            (
                "Compare approximate precision",
                "For independent cases with observed recall of 80%, the approximate standard error is 8.9 percentage points with 20 positives and 2.8 with 200. For tiny counts, use a Wilson or exact binomial interval instead of a normal approximation.",
            ),
        ),
        "why": (
            "When the test is small, choosing the best of many models can mostly reward luck. More folds reuse the available records and cannot make repeated measurements independent.",
            "A report can count all rows for an exact frequency and sample rows for a slow plot. Before interpreting the plot or test result, ask which rows and how many independent entities support it.",
        ),
        "read": (
            (
                "Match the denominator",
                "For recall count actual positives, for precision count predicted positives, and for a subgroup metric count eligible observations in that subgroup.",
            ),
            (
                "Identify dependence",
                "Multiple visits by the same patient or slices from one device share information. Count entities as well as rows and consider cluster-level evaluation.",
            ),
            (
                "Report uncertainty near the decision",
                "If two estimates are close compared with their uncertainty, measure more outcomes or compare them on paired observations before making a claim.",
            ),
        ),
        "technical": (
            "The standard error shown assumes independent Bernoulli observations and uses the observed rate as an estimate of the underlying success probability. It becomes misleading near zero or one and at very small counts. If observations are clustered, use methods that account for the clustering.",
            "To plan a comparison, specify the smallest change worth acting on and how outcomes will be paired or grouped. Prospective power depends on that design, the effect and the testing rule. For model selection, also account for the uncertainty introduced by choosing among candidates.",
        ),
        "adapt": (
            (
                "Choose the decision metric first",
                "Decide how many positives, alerts or independent entities you need to evaluate it. Use the observed prevalence to estimate how much data collection that requires.",
            ),
            (
                "Protect the scarce groups",
                "Use a split that respects time and group structure. If the resulting test has too few positives, extend the collection window or report wider uncertainty.",
            ),
            (
                "Save the counts with the score",
                "Record folds, test counts and independence assumptions. Use them when reviewing metric changes later.",
            ),
        ),
        "pitfalls": (
            (
                "Repeating random splits until the metric looks stable",
                "The same entities appear repeatedly across runs. Set the evaluation design before comparing models.",
            ),
            (
                "Confusing sample precision with an exact file count",
                "A count over the whole file is exact for that file. Inference to future cases still depends on how the data were collected.",
            ),
        ),
        "exercise": (
            "A test includes 30 positive visits from six patients. What would you look at before using the formula with 30?",
            "Check whether visits from the same patient tend to share outcomes or prediction errors. Use a patient-level or cluster-aware analysis if visits are dependent, and report both counts.",
        ),
    },
    "outlier-screens": {
        "question": "When does an unusual value deserve investigation?",
        "meaning": (
            "An outlier screen sends a value for review because it looks unusual relative to a reference distribution. It cannot tell whether the value is an error, a real rare event, or a sign that the process changed.",
            "One useful first screen uses the interquartile range, the distance between the 25th and 75th percentiles. It is less sensitive to extreme readings than a rule based on the mean and standard deviation.",
        ),
        "case_title": "A reading of 34 triggers a review",
        "case": "Past training data for one sensor have a first quartile of 10 and a third quartile of 18. The team uses the usual 1.5 IQR fences as a review rule.",
        "columns": ("Reading", "Screen result", "Next check"),
        "rows": (
            ("30", "At the upper fence", "Check the scoring boundary"),
            ("34", "Above the upper fence", "Compare with the raw sensor log"),
            ("−3", "Below the lower fence", "Check units and the instrument range"),
        ),
        "takeaway": "The interval runs from −2 to 30. A reading of 34 is flagged for review. Keep it if it is a valid rare event that the model needs to learn about.",
        "walkthrough": (
            (
                "Find the spread of the middle half",
                "The difference between the third and first quartiles is eight units.",
            ),
            (
                "Extend both ends",
                "One and a half times eight is twelve. Subtract twelve from 10 for the lower fence and add twelve to 18 for the upper fence.",
            ),
            (
                "Evaluate the reading",
                "34 exceeds 30 by four units. A reading equal to 30 is on the boundary, so it is retained under this strict outside-the-fence rule.",
            ),
        ),
        "why": (
            "An erroneous unit conversion can distort scaling or pull a regression line. A valid surge in the same column may be precisely what a safety or maintenance model should detect. The same screen can surface both.",
            "A global comparison mixes normal values across different sensors or seasons. Look at coverage by site, instrument and time to see whether the flag reflects data quality or a real population difference.",
        ),
        "read": (
            (
                "Confirm the population",
                "Use the units, time range and grouping for which the reference was calculated. A sampled plot can miss tail values that a full-file count sees.",
            ),
            (
                "Review both tails",
                "Compare flagged rows with source logs and neighbouring readings. Check whether the feature has a hard physical limit or can legitimately vary by operating mode.",
            ),
            (
                "Keep a record of the decision",
                "Retain the raw value and record how you verified, corrected or flagged it. Compare model performance with and without a proposed transform.",
            ),
        ),
        "technical": (
            "Quartile interpolation rules can differ on small samples. With a discrete or nearly constant feature, the two quartiles can coincide and make the IQR zero. A domain limit, a robust scale estimate or a cohort-specific rule may be more appropriate.",
            "If the model uses a cap, transform or outlier flag learned from data, fit the rule on the training partition and carry it into validation. Keep the original values available for reporting. Review how often future values fall outside the saved range.",
        ),
        "adapt": (
            (
                "Pick a valid reference period",
                "Choose data from before the point of prediction, with a stable instrument and a known unit.",
            ),
            (
                "Check the expected shape",
                "Use domain limits for impossible values, and examine the skew before using the same fence in both tails.",
            ),
            (
                "Define the action",
                "Decide which flags need human review. If you propose removing values, verify the rule on raw records and held-out data.",
            ),
        ),
        "pitfalls": (
            (
                "Deleting everything outside the fence",
                "The convention was designed for screening. Label verified errors separately from important extremes.",
            ),
            (
                "Computing a different threshold on test rows",
                "That changes the deployed rule. Use the reference fitted on training data when evaluating model behaviour.",
            ),
        ),
        "exercise": (
            "The two quartiles both equal 10 at one site. Should you automatically reject all future readings other than 10?",
            "No. First establish whether 10 is a default, a rounding effect, or the expected reading. Use the instrument's valid range and inspect enough site data to decide how to flag changes.",
        ),
    },
    "variance-inflation": {
        "question": "Can you estimate one predictor's effect separately from the others?",
        "meaning": (
            "Variance inflation measures how much the sampling variance of a linear regression coefficient grows when its predictor can be reconstructed from the other predictors. Closely related inputs leave less independent variation for estimating each coefficient.",
            "This is a question about the fitted design and coefficient interpretation. A model with unstable coefficients can still predict well on similar data because the predictors continue to move together.",
        ),
        "case_title": "Two measurements of the same load",
        "case": "An analyst fits a linear model for machine wear. A secondary regression predicts torque from speed and other inputs and explains 90% of the measured torque variation.",
        "columns": (
            "Input pattern",
            "Auxiliary R²",
            "Variance inflation",
            "Standard error multiplier",
        ),
        "rows": (
            ("Independent reference", "0", "1", "1.00"),
            ("Measured torque", "0.90", "10", "3.16"),
            ("Exact linear dependence", "1", "Unbounded", "Coefficient not separately identified"),
        ),
        "takeaway": "Torque has little variation independent of the other predictors. Treat its individual coefficient with caution and validate predictions where the relationship among inputs changes.",
        "walkthrough": (
            (
                "Fit the auxiliary regression",
                "Use torque as the outcome and all the other predictor columns as inputs. Use the design and training rows of the model whose coefficient you want to interpret.",
            ),
            (
                "Measure what remains",
                "With an R² of 0.90, one tenth of the original centered torque variation remains unexplained. Taking its reciprocal gives a VIF of 10.",
            ),
            (
                "Translate variance to standard error",
                "The standard error is multiplied by the square root of 10, about 3.16, relative to a design with the same torque spread and residual noise but no correlation with the other predictors.",
            ),
        ),
        "why": (
            "Under a correlated design, a coefficient can change when you add a similar feature, switch time periods or change a few rows. That instability makes individual coefficient claims fragile.",
            "When prediction is the goal, compare held-out performance rather than dropping a feature because of one VIF threshold. A regularized model can still use the joint signal. Check how it behaves where the predictors move independently.",
        ),
        "read": (
            (
                "Review the actual design",
                "Use the encoded columns that enter the model. Including an intercept beside a full set of mutually exclusive category indicators can create exact dependence.",
            ),
            (
                "Inspect the competing columns",
                "A high VIF can reflect a combination of predictors even if no single pair has a very large correlation. Check the auxiliary fit and relevant feature groups.",
            ),
            (
                "Separate two goals",
                "For inference, examine coefficient intervals and model specification. For prediction, check stability and performance on held-out data.",
            ),
        ),
        "technical": (
            "The usual VIF expression follows from ordinary least squares with an intercept. With homoskedastic errors, coefficient variance is proportional to the inverse residual variation of that predictor after regressing it on the other columns. This comparison holds residual noise and the predictor's centered total sum of squares fixed.",
            "A VIF screen depends on feature coding. Interactions can be correlated with their component terms, and individual dummy-column VIFs may say little about the joint role of a categorical factor. Coefficient uncertainty from a penalized or nonlinear model needs model-specific treatment.",
        ),
        "adapt": (
            (
                "Rebuild the model design",
                "Use the same row filtering, features and encodings fitted on training data. Identify exact dependencies before applying an informal VIF threshold.",
            ),
            (
                "Choose a response that fits the goal",
                "Use a better-measured input, combine related features with domain justification, or compare regularization if predictions matter more than separate coefficients.",
            ),
            (
                "Check where the model will run",
                "Evaluate on sites or periods where the related predictors can move apart. That helps expose dependence on a historical relationship.",
            ),
        ),
        "pitfalls": (
            (
                "Computing VIF one pair at a time",
                "The auxiliary model uses all other predictors. A feature can be explained by a combination of columns with moderate pairwise correlation.",
            ),
            (
                "Applying a universal cutoff",
                "Use the size of the coefficient interval, role of the predictor and intended application. Dropping a variable can damage interpretation or prediction.",
            ),
        ),
        "exercise": (
            "A colleague says a VIF of 10 means the standard error is ten times larger. What does the 10 actually multiply?",
            "It multiplies the coefficient variance under the comparison assumptions. The standard error is about 3.16 times as large.",
        ),
    },
    "cross-validation": {
        "question": "Does your validation design measure the generalization you need?",
        "meaning": (
            "Cross-validation repeatedly fits a model on one part of the data and scores it on a held-out part. Every fit should repeat the full training recipe, including imputation, feature selection and any transformation learned from data.",
            "A fold is an evaluation unit defined by your split. Use random folds for exchangeable observations, grouped folds when entities recur, and forward-looking partitions when the model must predict future data.",
        ),
        "case_title": "Three folds with very different positive counts",
        "case": "An analyst holds out groups of machines in three folds. Positives are rare in the first two folds. They want to report recall without hiding where the errors occurred.",
        "columns": ("Fold", "Actual positives", "Caught", "Recall"),
        "rows": (("A", "2", "1", "50%"), ("B", "3", "2", "66.7%"), ("C", "20", "18", "90%")),
        "takeaway": "Mean fold recall is 68.9%. Pooled recall is 84%. Both are valid summaries with different weights, so report the denominators and name the one you use.",
        "walkthrough": (
            (
                "Score each held-out group",
                "Each fold uses fitted preprocessing and a model learned from the other groups. Count the positives and correctly caught cases on the held-out groups.",
            ),
            (
                "Give every fold one vote",
                "Average the three fold recalls. The small folds contribute as much as the large one, giving about 68.9%.",
            ),
            (
                "Give every positive one vote",
                "Pool the 21 caught cases and the 25 actual positives. This gives 84%. The largest fold contributes most of the positives.",
            ),
        ),
        "why": (
            "A random split can put measurements from the same machine in training and validation. That makes a model look capable of generalizing to new machines when it actually recognizes behaviour it has seen before.",
            "A single average hides failure modes. Inspect fold scores, cohort mix and denominators to see which deployment groups your model struggles with.",
        ),
        "read": (
            (
                "Trace the partitions",
                "Verify each validation row was scored by a fit that did not see its record or any group that was meant to be held out.",
            ),
            (
                "Read the denominator before comparing",
                "Always report the positive count. If a fold has zero positives, its recall is undefined. Do not silently include it as a zero.",
            ),
            (
                "Match the summary to the question",
                "Mean fold recall weights fold construction. Pooled recall weights individuals with a positive outcome. If your decision weights sites equally, compute a site-level summary.",
            ),
        ),
        "technical": (
            "Fold scores from ordinary cross-validation are dependent because their training sets overlap. Their spread describes the observed variation across folds. A standard error based on treating folds as independent can understate uncertainty.",
            "Use nested cross-validation when the same limited dataset needs to estimate a model selection procedure. The inner loop tunes the training recipe. The outer loop evaluates that recipe. For time-dependent data, both loops must respect time and relevant gaps.",
        ),
        "adapt": (
            (
                "Name the held-out unit",
                "Choose customers, patients, machines, sites or a time interval based on what will be new at prediction time.",
            ),
            (
                "Put fitted steps in the pipeline",
                "Fit preprocessing and the estimator inside each fold. If thresholds are tuned, tune them using only training-side data.",
            ),
            (
                "Track coverage by fold",
                "Store fold assignments, class counts and any gaps in time. Check that the final test is still untouched if you use one.",
            ),
        ),
        "pitfalls": (
            (
                "Preprocessing before the split",
                "A scaler or imputer learned on all rows affects each held-out fold. Fit it separately inside the training pipeline.",
            ),
            (
                "Selecting and reporting the best mean score",
                "The same validation evidence selected the candidate. Use an outer loop or independent holdout to measure the selection process.",
            ),
        ),
        "exercise": (
            "If the third fold is a large site and the other two are smaller sites, which summary gives every site equal influence?",
            "With one fold per site, mean fold recall gives the sites equal weight. Pooled recall answers how often any positive individual was caught and gives the large site more influence.",
        ),
    },
    "join-integrity": {
        "question": "Did the join link records, multiply them, or lose them?",
        "meaning": (
            "A join combines tables using one or more keys. The number of resulting rows depends on how many records share each key on either side. A lookup is usually supposed to add a few fields to each original observation while preserving its identity.",
            "Measure whether keys matched and whether the output still has the intended grain. A match rate can look acceptable while repeated keys duplicate high-volume customers or while many rows go unmatched.",
        ),
        "case_title": "Four orders become six joined rows",
        "case": "Join orders to a customer lookup. The lookup has two rows for C1, one for C2 and one for C3. C9 is missing. All four orders should remain after this left join.",
        "columns": ("Order", "Customer key", "Lookup matches", "Result rows"),
        "rows": (
            ("O1", "C1", "2", "2"),
            ("O2", "C1", "2", "2"),
            ("O3", "C2", "1", "1"),
            ("O4", "C9", "0", "1 with missing customer fields"),
        ),
        "takeaway": "Six output rows represent four orders. Before using order counts or totals, resolve the repeated lookup key and investigate why C9 did not match.",
        "walkthrough": (
            (
                "Check distinct-key coverage",
                "Three distinct customer keys occur in the orders. C1 and C2 match. Two matches out of three keys give 66.7% coverage.",
            ),
            (
                "Check order coverage",
                "Three of the four original orders have at least one match. The original-row match rate is 75%, because C1 appears on two orders.",
            ),
            (
                "Count output rows",
                "Each of C1's orders returns two rows, O3 returns one and the left join keeps O4 with missing lookup values. That is six rows, two more than expected.",
            ),
        ),
        "why": (
            "A join that repeats order rows also repeats their prices, weights and outcomes. A model can assign extra importance to those orders, even if their copied values look normal in a summary.",
            "An inner join would drop O4 and still return five rows in this example. A net row count on its own can hide records lost on one key and records multiplied on another. Audit the input keys and the grain of the result.",
        ),
        "read": (
            (
                "Name the expected cardinality",
                "Many orders to one customer record is a many-to-one join. Confirm whether customer history really requires multiple versions per customer.",
            ),
            (
                "Compare counts at three levels",
                "Record distinct-key coverage, original-row coverage, and output rows per original identifier. Review the largest multipliers and a sample of missing keys.",
            ),
            (
                "Inspect unmatched keys",
                "Check key type, whitespace, source coverage and effective dates. Verify that missing keys have the intended treatment for your engine.",
            ),
        ),
        "technical": (
            "A matching key contributes the product of its left and right row counts. A left join retains every unmatched left row once. A constraint on the right-side key prevents row multiplication in a many-to-one lookup.",
            "If customer attributes change over time, a point-in-time join needs the version effective at the order time. A single latest row could introduce data leakage. Null keys also behave differently across SQL and pandas, so validate the input and the join semantics.",
        ),
        "adapt": (
            (
                "Use real identifiers",
                "Choose a composite key if the identifier is reused by region, source or tenant. Check compatibility before normalizing identifiers.",
            ),
            (
                "Enforce the expected join",
                "In pandas use the merge validation option for many-to-one. In SQL test that the intended lookup key is unique before joining.",
            ),
            (
                "Document exceptions",
                "Export a reviewable set of unmatched IDs and repeated keys. Confirm how they should affect modelling or reporting.",
            ),
        ),
        "pitfalls": (
            (
                "Calling drop_duplicates on the result",
                "Duplicated source rows may disagree on important attributes. Resolve why the lookup repeated before choosing a record.",
            ),
            (
                "Reporting only the match rate",
                "Coverage describes whether you found a match. Check for row multiplication and temporal correctness too.",
            ),
        ),
        "exercise": (
            "After resolving C1 to one lookup row, what changes in the two coverage rates?",
            "Neither coverage rate changes. The same two distinct keys and three orders match. The output returns to four rows, which is the expected order grain.",
        ),
    },
    "data-splitting": {
        "question": "Which records can stand in for data the model has never seen?",
        "meaning": (
            "A split separates model development from evidence about future performance. Decide what will be unfamiliar when the model is used. It might be the next month, a new customer, or an independent batch from the same process.",
            "Use training to fit, validation to choose settings, and an untouched test to estimate performance after those choices. Keep the same boundaries for learned preprocessing and for any rules selected using the outcome.",
        ),
        "case_title": "Predicting faults on machines at a new site",
        "case": "The same machines appear in repeated visits. You need an estimate for new machines. The full dataset has 100 rows across the three machines shown below.",
        "columns": ("Machine", "Visits", "Seen in training?", "Use in this split"),
        "rows": (
            ("A", "40", "Yes", "Training"),
            ("B", "37", "Yes", "Training"),
            ("C", "23", "No", "Test"),
        ),
        "takeaway": "Hold out all 23 visits from C. The independent test unit is the machine, so this pilot tests just one new machine.",
        "walkthrough": (
            (
                "Set the evaluation unit",
                "If the model needs to work on a new machine, keep machines disjoint instead of splitting their visits independently.",
            ),
            (
                "Compare a nominal fraction",
                "A random 20% fractional holdout would reserve 20 rows here. A group-aware split reserves whole machines and may end up with a different number of rows. C has 23 visits.",
            ),
            (
                "Check what the result can support",
                "The test has 23 visits and one independent machine. It shows behaviour on C, with limited evidence about a broader population of new machines.",
            ),
        ),
        "why": (
            "Nearby rows from one machine can have similar measurements, settings or maintenance history. A random row split lets the model see that history and can overstate performance on unseen machines.",
            "The right split changes with the deployment question. For future visits from already known machines, a forward split may be closer to how the model is used. For a new site opening next year, both site and time can matter.",
        ),
        "read": (
            (
                "Check the split boundary",
                "Record machine overlap, date ranges, counts and the label horizon for each partition. Check that the evaluation population reflects the decision.",
            ),
            (
                "Read class counts after splitting",
                "With only a few groups, a group split can leave no positives in one partition. Choose a design with enough independent positive groups where you can.",
            ),
            (
                "Check consequences of tuning",
                "If you chose features or thresholds after seeing the test score, reserve another test partition or repeat the evaluation with a nested design.",
            ),
        ),
        "technical": (
            "The ceiling rule applies to a fractional test size in a row-based split with the relevant splitter. Group-aware sizes may refer to groups, and time windows may use a calendar rather than a fraction. State which implementation and unit the split uses.",
            "With temporal outcomes, an observation can be recorded before the cutoff while its label becomes available after it. Allow the label to mature and use a gap where needed. Build time-dependent features using data that were available at the prediction timestamp.",
        ),
        "adapt": (
            (
                "Describe one future prediction",
                "Name the prediction time, entity and data the model sees. Choose the split unit from that description.",
            ),
            (
                "Choose validation and test separately",
                "Use groups or time blocks for both when applicable. Make sure the final test stays independent of tuning.",
            ),
            (
                "Persist the split",
                "Save split assignments or boundaries, the key columns and the label horizon. Reuse them for fair comparisons across candidate models.",
            ),
        ),
        "pitfalls": (
            (
                "Chasing exact row percentages",
                "A small difference in row count is less important than respecting the unit of evaluation.",
            ),
            (
                "Using test rows when choosing preprocessing",
                "Fitting an imputer, encoder or selector globally makes the test less representative. Fit the full pipeline on training data.",
            ),
        ),
        "exercise": (
            "If you instead need to predict next month's visits for A, B and C, what validation design would you try?",
            "Use a chronological cutoff across the machines and evaluate on later visits. Check label availability and keep any features computed from future visits out of training or prediction.",
        ),
    },
    "leakage": {
        "question": "Could the model know that information when it has to make a prediction?",
        "meaning": (
            "Leakage occurs when training or evaluation uses information that would be unavailable under the intended prediction process. Common routes are post-outcome fields, groups crossing a split and preprocessing learned from the evaluation data.",
            "Define the prediction time first. Then trace when each input becomes available, when labels are assigned and which rows every fitted step can see. A name that looks harmless tells you little about how the column was produced.",
        ),
        "case_title": "Detect faults before maintenance starts",
        "case": "At 9 a.m. the model decides which machines need inspection. An engineer reviews the proposed fields and the preprocessing recipe.",
        "columns": ("Input or step", "Available when decisions are made?", "Decision"),
        "rows": (
            (
                "8 a.m. pressure reading",
                "Yes, after the sensor uploads it",
                "Keep after checking upload delay",
            ),
            ("Final repair code", "No, after inspection", "Remove from the inputs"),
            (
                "Median fitted across all months",
                "No, future months influenced it",
                "Fit using training months",
            ),
            (
                "Machine ID",
                "Yes, but can expose repeated machines",
                "Use to verify group separation",
            ),
        ),
        "takeaway": "Remove the repair code and fit preprocessing inside the training partition. Then test on a split that reflects when and where predictions will be made.",
        "walkthrough": (
            (
                "Draw the prediction boundary",
                "Start at 9 a.m. Record which sensor readings have actually arrived by then. The time the reading occurred can differ from the time the model can access it.",
            ),
            (
                "Fit on the training side",
                "If observed pressure values in training are 8, 12 and 14, the median is 12. A held-out reading of 30 would shift a pooled median to 13 and must stay outside the fit.",
            ),
            (
                "Score after locking the recipe",
                "Apply the median of 12 to missing held-out values. Evaluate without the repair code. If the performance falls sharply, substantiate which change caused the drop before attributing it.",
            ),
        ),
        "why": (
            "A leaked field can make a weak model look excellent. The performance can collapse at deployment because the information that made predictions easy has disappeared.",
            "Leakage can survive several neighbouring score checks. A random split and cross-validation may all reproduce the same leak. Provenance and realistic evaluation matter more than how often you resample.",
        ),
        "read": (
            (
                "Review surprising fields",
                "Look for codes entered after adjudication, data generated by a manual review, outcomes reused as features, and aggregates built from the future.",
            ),
            (
                "Check the fitting boundary",
                "For each learned operation, record the input partition. A transformer fitted only once on the full table affects multiple validation folds.",
            ),
            (
                "Run a controlled comparison",
                "Keep the evaluation split fixed and compare with the suspect field removed. Check that the field was actually available before the prediction and that the remaining performance generalizes.",
            ),
        ),
        "technical": (
            "Target encoding involves learning category-level outcome averages. Encode training rows with out-of-fold or otherwise leakage-aware estimates, then apply the training-derived mapping to evaluation rows. Compute any rolling aggregation as of each prediction timestamp.",
            "A time split protects ordering but does not prevent group overlap or post-outcome fields. Conversely, holding out machines can still leak a future global statistic. Validate both the row partitions and the feature availability contract.",
        ),
        "adapt": (
            (
                "Set the timestamp",
                "Document the trigger for prediction and which tables have been populated by then.",
            ),
            (
                "Audit high-signal proxies",
                "Trace the fields that produce most of the apparent improvement. Ask source owners when the values are written and updated.",
            ),
            (
                "Make fitting local to the fold",
                "Use a pipeline to fit preprocessing on the right rows. Add a test with a future-only value or a repeated entity to catch boundary violations.",
            ),
        ),
        "pitfalls": (
            (
                "Removing the label and assuming the job is done",
                "A repair code or a post-review status can encode the same outcome. Trace how and when fields are written.",
            ),
            (
                "Ignoring train/test overlap after joins",
                "A split by row ID can miss duplicated entities created upstream. Validate grain and grouping on the assembled model input.",
            ),
        ),
        "exercise": (
            "A feature uses the day's average pressure and the model runs at 9 a.m. What would you change?",
            "Compute the average from readings received up to 9 a.m. and retain that time boundary when recreating historical inputs. Data from later in the day belong outside the feature.",
        ),
    },
    "mi-vs-correlation": {
        "question": "What can reveal a relationship a straight line misses?",
        "meaning": (
            "Pearson correlation responds to a straight-line relationship between two numeric inputs. Mutual information measures how much knowing one variable reduces uncertainty about another. It can detect dependence that has no single direction.",
            "Use both with a plot and a clear analysis question. A high mutual information estimate cannot tell you the shape of the relationship or whether it is causal. Pearson correlation can still describe the direction and strength of a linear pattern well.",
        ),
        "case_title": "Wear is lowest in the middle",
        "case": "At five equally common discrete machine settings, the wear index is the square of the setting. Large negative and positive settings have the same wear.",
        "columns": ("Setting", "Wear index", "Relative to the mean"),
        "rows": (
            ("−2", "4", "Low setting, high wear"),
            ("−1", "1", "Low setting, low wear"),
            ("0", "0", "Centered setting, low wear"),
            ("1", "1", "High setting, low wear"),
            ("2", "4", "High setting, high wear"),
        ),
        "takeaway": "Pearson correlation is zero because the two sides cancel. At these discrete settings, the input determines the wear index, so its uncertainty disappears when you know the setting.",
        "walkthrough": (
            (
                "Check the covariance",
                "The setting mean is zero and mean wear is two. The deviations contribute products of −4, 1, 0, −1 and 4. Their sum is zero. Both variables have variation, so Pearson correlation is zero.",
            ),
            (
                "Count wear outcomes",
                "Wear values of 1 and 4 each occur twice, while wear of 0 occurs once. Their empirical probabilities are 40%, 40% and 20%. That distribution has about 1.52 bits of entropy.",
            ),
            (
                "Condition on the setting",
                "Every setting in this illustration has one possible wear value. Its conditional entropy is zero. In this discrete example mutual information equals the full 1.52 bits of uncertainty in wear.",
            ),
        ),
        "why": (
            "If you remove every feature with weak absolute correlation, you can discard features with a strong U-shaped or threshold-like relationship. Explore the plot before setting a screening rule.",
            "A predictive association can also come from a proxy, a shared time trend or leakage. Use a realistic held-out evaluation after deciding whether a candidate input is legitimate.",
        ),
        "read": (
            (
                "Compare plots and metrics",
                "Start with a scatter plot or conditional summaries. Check whether the dependence is curved, monotonic, split by group or driven by a single outlier.",
            ),
            (
                "Check what the MI number represents",
                "Read the estimator, units and variable types. An empirical discrete estimate based on a frequency table answers a different question from a neighbour-based estimate for a continuous variable.",
            ),
            (
                "Verify a modelling decision",
                "Compare the feature with and without an appropriate nonlinear transformation on a held-out set. Keep the evaluation boundary after any feature screening.",
            ),
        ),
        "technical": (
            "For discrete variables, empirical mutual information uses observed frequencies. Very fine bins or near-unique categories can inflate it because a category can appear to predict the target perfectly in a small sample. Estimate performance on independent data and assess stability across reasonable choices of bins or neighbours.",
            "Use this example as a known discrete distribution. A continuous deterministic mapping behaves differently, and a finite neighbour-based estimate also depends on noise, ties and settings. MI is symmetric and unsigned. Its magnitude should be read on the estimator's scale.",
        ),
        "adapt": (
            (
                "Set the variable types",
                "Separate continuous measurements from nominal codes. Do not treat an arbitrary category ID as a continuous distance.",
            ),
            (
                "Keep feature screening inside training",
                "If screening is part of your modelling pipeline, use the training partition to compute the ranking and assess the chosen features on the holdout.",
            ),
            (
                "Test the shape",
                "Plot each suspicious input, compare within plausible groups and check whether the relationship persists at later dates or new sites.",
            ),
        ),
        "pitfalls": (
            (
                "Interpreting MI as a signed coefficient",
                "Use plots or other estimates to see where an outcome increases or decreases. MI measures dependence without a direction.",
            ),
            (
                "Trusting a large estimate for a near-unique key",
                "A sparse frequency table can look highly informative on the same data. Review label leakage and validation performance.",
            ),
        ),
        "exercise": (
            "Would replacing the setting with its absolute value preserve all the information about wear in this example?",
            "Yes. The absolute value still determines wear at these five settings. It loses the sign of the setting, which the wear rule did not use. Check whether that is true for your real equipment before collapsing both sides.",
        ),
    },
    "missingness-mechanisms": {
        "question": "What makes a reading go missing?",
        "meaning": (
            "Counting blanks tells you where to investigate. A missingness mechanism describes what determines whether a value is observed. The same 20% missing rate could come from a random equipment outage, a collection policy, or an instrument that fails on extreme values.",
            "Start with the records you have about the collection process. A visible association can narrow the possibilities. Distinguishing a process driven by observed information from one driven by the missing readings usually takes additional evidence.",
        ),
        "case_title": "A sensor problem that follows the shift",
        "case": "One pressure reading was expected for each of 200 production runs. The shift is recorded for every run. The afternoon shift has two instruments, and failures appear more often on the older one.",
        "columns": ("Shift", "Expected readings", "Missing", "Missing rate"),
        "rows": (
            ("Morning", "100", "10", "10%"),
            ("Afternoon", "100", "30", "30%"),
            ("All runs", "200", "40", "20%"),
        ),
        "takeaway": "The shift difference is real in this extract. Check instrument logs and pressure ranges before treating the recorded shift as a complete explanation.",
        "walkthrough": (
            (
                "Use records that should have a value",
                "There were 100 opportunities to record pressure in each shift. The two missing rates are 10% and 30%. Runs on which no reading was scheduled need a separate count.",
            ),
            (
                "Compare the shifts",
                "The afternoon rate is three times the morning rate and twenty percentage points higher. The overall 20% would hide that concentration.",
            ),
            (
                "Look for evidence outside the column",
                "If the older instrument misses readings only because of documented offline periods, the time and instrument fields could explain the gaps. If it cuts out on extreme unrecorded pressure, the missing pressure itself is relevant. These cases can produce the same rates.",
            ),
        ),
        "why": (
            "Dropping runs with missing pressure changes which shifts and instruments contribute to a summary. A filled table can still understate extreme pressure if the instrument often fails at those extremes.",
            "A downstream model and a statistical report need different checks. A model can be compared on later runs with similar gaps. A report estimating the average pressure needs a sensitivity analysis for plausible values among the missing runs.",
        ),
        "read": (
            (
                "Locate the eligible population",
                "Exclude structurally inapplicable records from the expected count. Compare rates by instrument, period and other fields recorded even when pressure is missing.",
            ),
            (
                "Ask what the evidence rules out",
                "A reproducible shift association casts doubt on complete randomness. It cannot establish whether pressure still affects missingness within shifts.",
            ),
            (
                "Track what may change later",
                "Inspect a later shift or a replacement instrument. A missingness indicator that helped on old equipment may carry a different meaning after replacement.",
            ),
        ),
        "technical": (
            "Under missing completely at random, the probability of observation does not depend on observed or unobserved data. Under missing at random, it can depend on observed data, and within that observed context it does not depend on the missing values. If missing values still affect observation within those groups, the mechanism is missing not at random.",
            "These conditions describe a probability model. Failure to find an association in a small sample is weak evidence for complete randomness. Missing-not-at-random sensitivity analyses can compare plausible shifted values or scenario-specific distributions for missing records. State the assumptions behind each scenario.",
        ),
        "adapt": (
            (
                "Find a usable denominator",
                "Confirm when the question or measurement applies and count every expected attempt.",
            ),
            (
                "Gather outside evidence",
                "Use logs, equipment metadata, follow-up records or a double-measured subset to check the likely causes.",
            ),
            (
                "Test defensible alternatives",
                "Compare a simple fill, a context-specific rule and a plausible sensitivity scenario. Fit any learned fill rule on training data before running the comparison.",
            ),
        ),
        "pitfalls": (
            (
                "Treating observed association as proof of a mechanism",
                "It shows a pattern worth investigating. A missing value cannot show you why it is missing.",
            ),
            (
                "Using a label-dependent fill in production",
                "If the outcome is unavailable at prediction time, build the rule from fields that are available then.",
            ),
        ),
        "exercise": (
            "A shadow instrument shows consecutive failures only above a specific pressure. Does conditioning on shift alone solve the problem?",
            "No. Within a shift, high pressure still predicts the chance of a missing reading. Use the shadow measurements and engineering limits to design a sensitivity analysis or repair the source.",
        ),
    },
    "constant-and-near-constant": {
        "question": "Is the rare value useless or the event you need?",
        "meaning": (
            "A constant column has one value in the population checked. A near-constant column has a very common value with a small remainder. The first gives a model no variation in that population. The second can contain a small but important set of cases.",
            "BuildML's 95% screen is a prompt to examine a column. Check how much of the rate comes from missing values and whether the feature or its remainder is available when a decision is made.",
        ),
        "case_title": "Two columns with a dominant-value rate of 96%",
        "case": "There are 100 training runs. A manual gear flag is off for 96 runs and on for four. A sensor field is missing for 96 runs, and the four observed readings are distinct.",
        "columns": ("Column", "Most frequent level", "Count at that level", "Other values"),
        "rows": (
            ("Gear flag", "Off", "96", "4 on"),
            ("Sensor", "Missing", "96", "4 distinct readings"),
            ("Plant", "North", "100", "None"),
        ),
        "takeaway": "The flag and sensor both meet the screen. Review what the four gear changes represent and whether the sensor is usable with so little coverage. The plant column has no variation in this training set.",
        "walkthrough": (
            (
                "Count the dominant level",
                "Both the off value in gear flag and the missing level in sensor occur in 96 of 100 rows. Compute the dominant rate using every row checked.",
            ),
            (
                "Compare the meaning of the remaining rows",
                "Four manual gear changes can represent a real regime. Four observed sensor readings cannot establish how the measurement behaves during normal production.",
            ),
            (
                "Check the training boundary",
                "A plant field that is constant today may change at deployment. Verify the policy for unseen plants or categories before fitting a model that expects a single known level.",
            ),
        ),
        "why": (
            "Automatically dropping a dominant feature can erase a rare operational flag. Automatically keeping a highly incomplete field can make validation depend on the few rows and sites where it was collected.",
            "In a linear model, an exactly constant numeric column duplicates the intercept up to scale. A rare binary flag can also yield unstable coefficients when there are very few flag-positive observations.",
        ),
        "read": (
            (
                "Separate variation from coverage",
                "Report missing values and distinct observed levels next to the dominant rate. Inspect whether the most frequent level is a measured value or an absent reading.",
            ),
            (
                "Inspect the remainder",
                "Check counts and outcomes by split, site and time. Confirm that the rare level reflects a known process rather than a parser error or a sentinel code.",
            ),
            (
                "Evaluate the proposed action",
                "Compare a model with and without the variable on a split that includes representative rare events. Keep an explicit fallback for unseen levels.",
            ),
        ),
        "technical": (
            "A near-constant flag describes an empirical frequency. Treating missing as a level in this check distinguishes a mostly absent feature from a well-observed feature, even when the two dominant rates match.",
            "A rare predictor can cause complete or quasi-complete separation in logistic regression if its rare values line up with the outcome. Examine cell counts and estimation stability. Prefer evidence across multiple independent events before interpreting the coefficient.",
        ),
        "adapt": (
            (
                "Standardize the inputs",
                "Identify placeholders and missing values consistently with the source before calculating frequencies.",
            ),
            (
                "Inspect meaningful cohorts",
                "Compare training periods, sites and positive outcomes. Ask whether new cohorts can contain additional levels.",
            ),
            (
                "Keep the rule inside training",
                "Fit any automatic feature-removal rule on the training partition and validate the resulting pipeline on future or held-out data.",
            ),
        ),
        "pitfalls": (
            (
                "Using 95% as a universal drop rule",
                "A rare flag may be the signal the model needs. Verify what the small remainder represents.",
            ),
            (
                "Calling four observations adequate coverage",
                "Quantities from a tiny observed subset can be badly biased. Trace the acquisition process and report the coverage.",
            ),
        ),
        "exercise": (
            "The four gear changes are the only positive fault cases in the training set. What should you inspect before fitting the flag?",
            "Check whether the flag is set before the fault decision and whether independent future runs reproduce the relationship. Four observations can create separation or reflect a post-outcome code.",
        ),
    },
    "feature-scaling": {
        "question": "Which reference determines how large a new measurement looks?",
        "meaning": (
            "Standard scaling expresses a value in units of the training standard deviation around the training mean. It is useful when an optimization penalty or a distance calculation would otherwise give a large-unit feature disproportionate influence.",
            "A standardized value of two is two training standard deviations above the training center. It says nothing by itself about how rare that value is. Rare values depend on the shape of the distribution.",
        ),
        "case_title": "Apply yesterday's scale to a new shift",
        "case": "Train on pressures of 90 and 110 kilopascals. The new shift records 130. Use the population standard deviation, matching scikit-learn's StandardScaler convention.",
        "columns": ("Partition", "Pressure", "Reference mean", "Standardized value"),
        "rows": (
            ("Train", "90", "100", "−1"),
            ("Train", "110", "100", "1"),
            ("New shift", "130", "100", "3"),
        ),
        "takeaway": "The new reading is three training standard deviations above the training mean. Keep that signal when you transform it. Refitting the scaler on the new shift would change the reference.",
        "walkthrough": (
            (
                "Fit the center",
                "The mean of 90 and 110 is 100. The training deviations are minus ten and plus ten.",
            ),
            (
                "Fit the scale",
                "The average of the squared training deviations is 100. Taking the square root gives a population standard deviation of 10 kilopascals.",
            ),
            (
                "Transform using the saved numbers",
                "130 is 30 above the center. Divide by the training scale of 10 to get 3. A pooled scaler would move both the center and spread.",
            ),
        ),
        "why": (
            "In a nearest-neighbour model, the largest-unit feature can dominate distance. In a penalized linear model, feature units affect how much coefficient shrinkage changes the fitted relationship.",
            "A fixed reference keeps comparisons meaningful between shifts. If a population moves after training, unusually large standardized values can help reveal that change.",
        ),
        "read": (
            (
                "Check the reference population",
                "Verify that scaling was fitted in the training partition used by the model or inside the relevant fold.",
            ),
            (
                "Check variance and units",
                "A constant feature has no spread to divide by. Confirm the transformer's handling of zero variance and whether the raw unit was ever consistent.",
            ),
            (
                "Interpret large magnitudes with the distribution",
                "Compare with a plot of training values. Heavy tails, skew and outliers can make the distance from the mean a poor indicator of rarity.",
            ),
        ),
        "technical": (
            "StandardScaler uses the population variance convention, dividing by the number of training observations. A sample standard deviation with the degrees-of-freedom adjustment would give a different scale here because the training set has only two values.",
            "Median and interquartile range can provide a more robust reference when a few extreme values dominate the mean and variance. Centering sparse matrices can make them dense. If you use sparse input, check whether the scaler can preserve sparsity with centering disabled.",
        ),
        "adapt": (
            (
                "Choose columns deliberately",
                "Scale real numeric inputs to a model that benefits from it. Keep arbitrary identifiers out of distance calculations.",
            ),
            (
                "Keep the reference with the model",
                "Persist the fitted preprocessing pipeline and apply it unchanged on validation and new data.",
            ),
            (
                "Check preprocessing stability",
                "Compare centers and scales across training folds. If the spread is unstable, consider a robust scale or inspect outlier contamination upstream.",
            ),
        ),
        "pitfalls": (
            (
                "Scaling the test set separately",
                "This changes the meaning of its values relative to the input the model saw during fitting.",
            ),
            (
                "Using a standardized value as a percentile",
                "Convert to a percentile only with a justified distribution model or an empirical reference.",
            ),
        ),
        "exercise": (
            "A new shift starts returning 130 on every run. What standardized value will those rows receive?",
            "They each receive 3 under the original fitted scaler. The fixed reference exposes the shift. Fitting a fresh scaler on those rows would hide the center change from the original comparison.",
        ),
    },
    "dataset-drift": {
        "question": "Can two partitions have the same average and very different distributions?",
        "meaning": (
            "Drift is a change in the distribution of what you observe across a reference period and a comparison period. Compare both distribution shape and data coverage. A mean can remain the same as extreme readings become much more frequent.",
            "An input distribution can change even when the model continues to work. To assess performance, collect outcomes from the comparison population and examine actual errors as well.",
        ),
        "case_title": "The average stays at zero while the extremes grow",
        "case": "A centered sensor reading takes three values. Each partition has 100 finite observations. The middle value becomes much less common in the later period.",
        "columns": (
            "Reading",
            "Training count",
            "Later count",
            "Cumulative training share",
            "Cumulative later share",
        ),
        "rows": (
            ("−1", "25", "45", "25%", "45%"),
            ("0", "50", "10", "75%", "55%"),
            ("1", "25", "45", "100%", "100%"),
        ),
        "takeaway": "Both means are zero. The maximum gap between the cumulative distributions is 20 percentage points, and the share of extreme readings rose from 50% to 90%.",
        "walkthrough": (
            (
                "Compute the cumulative shares",
                "At each reading, count every value at or below it. At zero, 75 training rows and 55 later rows are at or below the cutoff.",
            ),
            (
                "Find the largest absolute gap",
                "The first two cutoffs each differ by 20 percentage points in opposite directions. The two-sample KS statistic is 0.20. A sign or average of those gaps would hide the difference.",
            ),
            (
                "Compare the source and the model",
                "Check whether sensor rounding, acquisition conditions or a real process change moved mass toward the extremes. If the model uses this sensor, measure its errors at those extremes on labelled later rows.",
            ),
        ),
        "why": (
            "Average-only monitoring would miss this shift. If training rarely visited the extremes, an unchanged mean can hide many more predictions in parts of the feature space where evidence was weaker.",
            "Even a highly visible shift can be benign if the model does not rely on that input. A large change in a less visible interaction may matter more. Check the effect on the intended decision.",
        ),
        "read": (
            (
                "Check comparison coverage",
                "Read the finite counts, missing counts and any skipped features. A distribution built from observed readings can hide a changed missing rate.",
            ),
            (
                "Inspect shape and effect size",
                "Plot distribution or cumulative curves for the flagged feature. Locate the values where the share differs and check whether they occur at an important decision boundary.",
            ),
            (
                "Trace the data and the errors",
                "Verify units and source changes first. Compare labelled performance by time and regime when outcomes are available.",
            ),
        ),
        "technical": (
            "For numeric inputs the BuildML screen uses the two-sample Kolmogorov–Smirnov statistic and a Benjamini–Hochberg adjusted significance threshold. The statistic is a distance between empirical cumulative distributions. Standard test significance needs extra care when observations are discrete, tied or dependent.",
            "Independent one-column comparisons can miss changes in relationships between inputs. Categorical columns use Jensen–Shannon divergence. Its scale differs from KS, so compare each value with its own method and inspect the underlying frequency table.",
        ),
        "adapt": (
            (
                "Choose a fair reference",
                "Use the training or prior operating window and record its dates, sites and measurement rules. Compare matched seasonal windows when seasonality is expected.",
            ),
            (
                "Measure the missing tail",
                "Track the share of nonfinite or absent readings separately from the change among finite readings.",
            ),
            (
                "Connect drift to a decision",
                "Check a representative labelled slice when available. Decide whether to fix input collection, adjust monitoring or retrain after you have error evidence.",
            ),
        ),
        "pitfalls": (
            (
                "Reshuffling a time split to remove a drift flag",
                "That hides the future conditions the model must face. Keep the time boundary and investigate what actually changed.",
            ),
            (
                "Treating a flag as proof of concept drift",
                "The feature distribution can shift while the relationship to outcomes holds. Outcome evidence is needed to tell the difference.",
            ),
        ),
        "exercise": (
            "The distribution changes but the sensor is unused by the trained model. What does the flag still tell you?",
            "It still describes a source or population change. Check whether related inputs or acquisition quality also changed before assuming that model performance moved.",
        ),
    },
    "target-encoding": {
        "question": "How can a category use past outcomes without seeing its own answer?",
        "meaning": (
            "Target encoding replaces a category with a statistic learned from past labels, often its estimated positive rate. A category with few examples can have a noisy rate, so the encoder can pull it toward the overall training rate.",
            "Training rows need estimates made without their own outcomes. In an out-of-fold encoding, fit the mapping on the other folds and use it on the held-out training fold. Future rows can then use a mapping fitted on all training data.",
        ),
        "case_title": "A supplier with one positive outcome",
        "case": "A binary training set has 20 positives in 100 rows. The full training mapping uses smoothing strength 10. A small supplier contributed one row and its outcome was positive.",
        "columns": (
            "Category",
            "Training rows",
            "Positive labels",
            "Smoothed rate for future rows",
        ),
        "rows": (
            ("Small supplier", "1", "1", "27.3%"),
            ("Larger supplier", "30", "9", "27.5%"),
            ("Other category", "69", "10", "15.2%"),
            ("Unknown supplier", "0", "0", "20.0%"),
        ),
        "takeaway": "The small supplier is far from a reliable 100% positive rate. A new row can use its smoothed 27.3% estimate. Its original training row uses the prior from the fold's training rows because the supplier is absent from that fit.",
        "walkthrough": (
            (
                "Find the prior",
                "Twenty positives out of one hundred give a 20% training prior. A smoothing weight of ten contributes the equivalent of two positive outcomes and ten observations.",
            ),
            (
                "Blend counts with the prior",
                "For the small supplier, add two prior positives to the one observed positive and add ten prior rows to one observed row. Three of eleven gives about 27.3%. For the larger supplier, eleven of forty gives 27.5%.",
            ),
            (
                "Keep the row's own outcome out",
                "When the original singleton row is in an encoding fold's holdout, no rows for that supplier remain in the fit. Use that fold's fallback prior. Its value can differ from the 20% prior of the full training mapping.",
            ),
        ),
        "why": (
            "An unsmoothed encoder can give a unique category the target itself. The model can look excellent in training without learning a pattern it can apply to new suppliers.",
            "High-cardinality features can also generate many one-hot columns. A target encoding keeps one numeric field per binary target encoding, but it adds fitting rules and unknown-category behaviour you need to validate.",
        ),
        "read": (
            (
                "Read counts behind the rate",
                "Compare raw category counts, the overall prior and the smoothing strength. One event cannot establish a stable supplier rate.",
            ),
            (
                "Review unknown values separately",
                "An unknown category falls back to the training prior. It has no category-specific evidence. Monitor how often the fallback is used.",
            ),
            (
                "Confirm fold placement",
                "The encoder must be fitted within every outer validation fold if you use cross-validation to choose models. Precomputing target encodings outside that process can reveal validation outcomes.",
            ),
        ),
        "technical": (
            "In the binary case additive smoothing is a weighted average of the category mean and the global training mean. Its weight on the category increases with the count. A count of zero should use the prior. Missing categories follow whichever policy you define for the feature.",
            "When suppliers recur or labels arrive over time, use encoding folds that preserve the relevant boundaries. A random out-of-fold encoding can still leak future or related outcomes. If the encoder cannot use those folds, compare a fold-local implementation with one-hot or frequency features.",
        ),
        "adapt": (
            (
                "Choose a category with enough evidence",
                "Inspect the count distribution and determine which labels are available at the point the mapping is updated.",
            ),
            (
                "Tune the smoothing on validation data",
                "Compare candidates with the encoder fitted inside the model-selection folds. Refit the chosen mapping on the training data before evaluating test results.",
            ),
            (
                "Record the unknown-category policy",
                "Specify whether new levels use the prior and how you monitor unfamiliar categories after deployment.",
            ),
        ),
        "pitfalls": (
            (
                "Encoding all rows before splitting",
                "That can carry holdout outcomes into training. Split first and keep the encoder in the training pipeline.",
            ),
            (
                "Feeding the full training mapping to its own singleton",
                "Use the fold-trained mapping for that row. Smoothing reduces the effect of leakage but does not prevent it.",
            ),
        ),
        "exercise": (
            "If a new supplier has no training labels, should its encoded value equal zero?",
            "Use the fitted training prior in this example, which is 20%. Zero would imply evidence of a zero positive rate when the model has no supplier-specific evidence.",
        ),
    },
    "residual-diagnostics": {
        "question": "Is an apparently unbiased model systematically wrong for important groups?",
        "meaning": (
            "A residual is the observed outcome minus the prediction. Positive residuals mean the model predicted too low. Negative residuals mean it predicted too high. Residual plots help you see where errors accumulate.",
            "Read location, spread and structure. An average near zero can hide opposing errors across groups, a curved pattern across fitted values, or serial dependence over time.",
        ),
        "case_title": "Zero average error, two opposite biases",
        "case": "A demand model is evaluated on four held-out observations. The two Northern sites are underpredicted and the two Southern sites are overpredicted by the same amount.",
        "columns": ("Group", "Observed", "Predicted", "Residual"),
        "rows": (
            ("North", "8", "6", "2"),
            ("North", "10", "8", "2"),
            ("South", "12", "14", "−2"),
            ("South", "14", "16", "−2"),
        ),
        "takeaway": "The overall mean residual is zero and RMSE is two units. The mean residual is positive two in North and negative two in South. Those persistent errors would matter separately to each team.",
        "walkthrough": (
            (
                "Use a consistent sign",
                "Subtract the prediction from each observed value. North's first observation shows an underestimate of two. South's first observation shows an overestimate of two.",
            ),
            (
                "Average the signed errors",
                "Two positive and two negative residuals cancel. Within each region, errors all have the same sign. Group means expose what the pooled mean hides.",
            ),
            (
                "Check the size separately",
                "Square each residual, average the four squared values and take the square root. RMSE is two units regardless of the cancellation in the signed mean.",
            ),
        ),
        "why": (
            "Stock or staffing decisions depend on the local forecast. Correcting only a global offset would leave both group errors untouched.",
            "The plot can suggest different responses. A group difference calls for checking group coverage or omitted drivers. A rising spread calls for reviewing uncertainty across the fitted range. A trend in residuals over time can indicate an unmodelled seasonal or process change.",
        ),
        "read": (
            (
                "Check the split and sign",
                "Use held-out predictions from the design you trust. Confirm which direction a positive residual represents before interpreting the chart.",
            ),
            (
                "Plot more than one view",
                "Inspect residuals by fitted value, by time and by important groups. Keep a zero reference and show group sizes.",
            ),
            (
                "Use the pattern as a lead",
                "Review a sample of large errors and test a meaningful change on fresh data. The plot alone cannot identify the cause.",
            ),
        ),
        "technical": (
            "Ordinary least squares with an intercept has in-sample residuals that sum to zero, up to numerical precision. That property says little about calibration on new data or within subgroups. A test mean near zero can still mask large absolute or squared errors.",
            "Residual patterns can signal a misspecified mean, nonconstant variance or dependence. If you need intervals, validate their coverage by range and relevant groups. Use inference or resampling methods that respect clustering or serial correlation when present.",
        ),
        "adapt": (
            (
                "Retain one residual for each prediction",
                "Record group, prediction timestamp, observed outcome and data split membership.",
            ),
            (
                "Choose the diagnostic tied to the consequence",
                "Use signed bias for systematic underestimation, absolute errors for typical sizes, and squared errors when large misses are especially important.",
            ),
            (
                "Check a targeted update",
                "Compare group-balanced training, a justified feature or a time-aware model with the existing one on an untouched evaluation window.",
            ),
        ),
        "pitfalls": (
            (
                "Calling zero mean residual an accurate model",
                "Positive and negative misses cancel. Read error magnitude and group bias alongside the signed mean.",
            ),
            (
                "Diagnosing serial structure from shuffled rows",
                "Restore the prediction order. Random row order can hide dependence that matters for forecasting and intervals.",
            ),
        ),
        "exercise": (
            "Would adding two units to every prediction solve this example?",
            "It would remove North's underprediction and double South's overprediction. Use the group pattern to investigate a group-specific explanation and verify it on fresh data.",
        ),
    },
}
