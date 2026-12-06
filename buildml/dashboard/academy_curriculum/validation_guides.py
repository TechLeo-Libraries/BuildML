"""Worked examples for fit boundaries and evaluation design."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row, sub, sup
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

VALIDATION_LESSONS = {
    "batch-leakage": reviewed_lesson(
        question="Can a training batch reach rows outside the training partition?",
        meaning=(
            "A batch is a subset drawn for one optimization step. The training sampler must draw from training rows. Validation and test loaders feed evaluation only, even when all loaders originate from one dataset object.",
            "Make the allowed row identifiers explicit before adding shuffling, resampling or augmentation. A correct split can still leak if a sampler receives indices for the full dataset.",
        ),
        case=WorkedCase(
            "A sampler reaches two held-out records",
            "A dataset contains eight records. IDs 0 through 5 belong to training, and IDs 6 and 7 are reserved for evaluation. Inspect a candidate training batch before running a fit.",
            ("Batch", "IDs drawn", "Held-out IDs present"),
            (
                ("Sampler restricted to training", "0, 4, 5", "None"),
                ("Sampler using the full table", "1, 6, 7", "6 and 7"),
            ),
            "The second batch exposes both reserved records to optimization. Restrict the sampler's index space and check batch IDs during evaluation as well.",
        ),
        walkthrough=(
            (
                "Write the allowed IDs",
                "Keep a set of the six training IDs and a separate set of the two evaluation IDs.",
            ),
            (
                "Check membership of sampled IDs",
                "The first batch is a subset of the allowed training IDs. The second is not. It also shares two IDs with the evaluation set.",
            ),
            (
                "Check fitted transforms",
                "If normalization or augmentation uses learned statistics, fit those on training rows. Evaluate on the frozen inputs unless your evaluation protocol calls for something different.",
            ),
        ),
        why=(
            "A training loop may accept either batch without an error. Once it optimizes on reserved rows, later evaluation on those rows no longer measures generalization.",
            "Oversampling and repeated draws can be valid within training. Partition membership still has to hold for each draw.",
        ),
        read=(
            (
                "Audit source IDs",
                "Look past the batch position. Track the underlying original row ID through subset indexing and augmentation.",
            ),
            (
                "Audit loader purpose",
                "Verify that evaluation batches do not update model weights, normalization state or learned preprocessing.",
            ),
        ),
        technical=(
            "Sampler indices often refer to positions in the dataset given to the loader. A sampler for the full table and a sampler for a subset can assign a different meaning to the same numeric position.",
            "A loader can use multiple workers or stochastic transforms. The partition check should hold for every emitted source ID regardless of worker, shuffle seed or replacement.",
        ),
        adapt=(
            (
                "Store partition IDs",
                "Keep the split assignments with the training recipe and bind the sampler to the intended subset.",
            ),
            (
                "Probe actual batches",
                "Test a few batches with real input IDs and repeat after changing sampler or augmentation logic.",
            ),
        ),
        pitfalls=(
            (
                "Using a random sampler over all rows",
                "Apply the sampler to the training subset, or constrain its choices to allowed IDs.",
            ),
            ("Checking only loader lengths", "Correct row counts do not prove correct membership."),
        ),
        exercise=(
            "The sampler emits training ID 4 twice with replacement. Is that leakage?",
            "No. Repetition can be part of training. Leakage here means it introduced observations or state outside the training boundary.",
        ),
        python=(
            "Check both candidate batches against the allowed training IDs.",
            """allowed = set(range(6))
for batch in ([0, 4, 5], [1, 6, 7]):
    print("Unexpected IDs:", sorted(set(batch) - allowed))""",
        ),
    ),
    "diagnostic-uncertainty": reviewed_lesson(
        question="How much does one diagnostic depend on a single source?",
        meaning=(
            "A diagnostic is measured using a finite set of observations. Its conclusion can depend on which sites, users or periods were included. Look at the design and the counts before treating a cutoff as decisive.",
            "Exact counts describe the observed file. Uncertainty concerns what might happen in another population or time window. Repeat the analysis on meaningful slices to see which findings persist.",
        ),
        case=WorkedCase(
            "Most of the bad readings came from one machine",
            "The full file contains 1,000 records across three machines. A diagnostic flags impossible readings. Review the counts before concluding that all machines share the problem.",
            ("Machine", "Records", "Bad readings"),
            (("A", "200", "16"), ("B", "400", "2"), ("C", "400", "2"), ("All", "1,000", "20")),
            "The overall flag rate is 2%. Machine A accounts for 16 of the 20 flags. Excluding A for a sensitivity check leaves a rate of 0.5%, which points to investigating A rather than treating the file as homogeneous.",
        ),
        walkthrough=(
            (
                "Calculate the file rate",
                "Twenty flags in 1,000 rows give 2%. The count is exact for these records.",
            ),
            (
                "Remove one source for comparison",
                "Without machine A, there are four flags across 800 readings, or 0.5%. That comparison shows how much the summary depends on A.",
            ),
            (
                "Choose the inference unit",
                "If you want to generalize to new machines, three machines provide much less independent evidence than 1,000 readings. Collect from more machines before treating the pooled rate as a population result.",
            ),
        ),
        why=(
            "A large pooled count can hide concentrated failure. Investigating the dominant source can find a concrete repair that an overall average would miss.",
            "A statistic may trigger a review cutoff because one unusual group is present. Check sensitivity to the data design before making a broad decision.",
        ),
        read=(
            (
                "Inspect sample composition",
                "Check row and independent-unit counts, source mix and whether the diagnostic used a sample or all eligible records.",
            ),
            (
                "Show the variation",
                "Compare by machine, time or site. Keep counts with each estimate so small groups remain visible.",
            ),
        ),
        technical=(
            "Repeated measurements often share instrument state. Confidence intervals that treat every reading as independent can be too narrow. Group-aware resampling requires enough independent groups to support it.",
            "A leave-one-group comparison describes influence. It is not an instruction to drop the group from an operational report.",
        ),
        adapt=(
            (
                "Pick relevant groups",
                "Use the same unit that will be new or different at deployment and state the population to which the diagnostic applies.",
            ),
            (
                "Measure the decision boundary",
                "Repeat on a held-out period and report the size of the change, not only whether a flag remains.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting 1,000 rows as 1,000 independent devices",
                "Report the machine count and account for clustered readings.",
            ),
            (
                "Excluding inconvenient groups from the headline",
                "Present the full rate and the sensitivity comparison together.",
            ),
        ),
        exercise=(
            "Would three machine-level observations support a precise fleet-wide estimate?",
            "They give a useful clue, but they provide little information about between-machine variation. Expand the machine sample and preserve group counts.",
        ),
        python=(
            "Compare the overall rate with the rate after holding one machine out.",
            """observations = [(200, 16), (400, 2), (400, 2)]
for label, data in (("All", observations), ("Without A", observations[1:])):
    print(f"{label}: {sum(bad for _, bad in data) / sum(total for total, _ in data):.1%}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Whole-file flag rate",
                    "Twenty out of one thousand is two percent.",
                    fraction("20", "1000"),
                    "=",
                    "2%",
                ),
            ),
            (
                equation(
                    "Sensitivity to machine A",
                    "Four out of eight hundred is one half of one percent.",
                    fraction("4", "800"),
                    "=",
                    "0.5%",
                ),
            ),
        ),
    ),
    "evaluation-partitions": reviewed_lesson(
        question="Which data can make a choice, and which data measure the choice?",
        meaning=(
            "Training rows fit parameters. Validation rows compare alternatives such as model settings or thresholds. Test rows measure the chosen workflow after those choices are fixed.",
            "The important boundary is information use. A test set loses its role as an independent check once its outcomes guide repeated changes to the model.",
        ),
        case=WorkedCase(
            "Two options are compared before checking the final test",
            "Fit recipes A and B on the training partition. Use a 20-item validation set to choose between them. Test only the selected recipe on a separate 20-item set.",
            ("Recipe", "Validation correct", "Test correct", "Decision"),
            (
                ("A", "12 of 20", "Not evaluated", "Leave unselected"),
                ("B", "16 of 20", "11 of 20", "Report the locked test result"),
            ),
            "Validation favoured B with 80%. Its test result is 55%. The figures answer different questions, and 20 test cases give limited precision.",
        ),
        walkthrough=(
            (
                "Fit with training only",
                "Fit both recipes using the same training boundaries, including any learned preprocessing.",
            ),
            (
                "Choose using validation",
                "Compare 12 of 20 for A with 16 of 20 for B. Freeze B and the decision rule before opening the test outcomes.",
            ),
            (
                "Measure once on the test",
                "Eleven correct out of 20 gives 55%. If you now retune based on these test errors, retain the result as development evidence and find a fresh evaluation.",
            ),
        ),
        why=(
            "Choosing the largest validation result can benefit from luck across candidates. The separate test estimates the performance of the completed selection.",
            "A gap between validation and test can reflect sampling variation, a changed population or an unstable choice. Inspect the split and test support before deciding why.",
        ),
        read=(
            (
                "Identify every use of labels",
                "Review which rows informed preprocessing, fitting, tuning and evaluation.",
            ),
            (
                "Read scores with counts",
                "Show support and uncertainty. If the test has few positives, overall accuracy may leave important errors unmeasured.",
            ),
        ),
        technical=(
            "If data are scarce, an inner/outer resampling design can estimate the full selection procedure. The outer evaluation fold has the role of independent assessment for each repeated fit.",
            "Reporting consistency also requires applying the same metric and positive-label convention to comparable held-out populations.",
        ),
        adapt=(
            (
                "Write a partition plan",
                "Choose boundaries that respect groups, time and label maturity.",
            ),
            (
                "Save the chosen recipe",
                "Record model settings, threshold and training reference before evaluating. Keep test results with the locked configuration.",
            ),
        ),
        pitfalls=(
            (
                "Tuning from the final test chart",
                "Treat that chart as a development input after you use it to make changes. Evaluate the revised workflow independently.",
            ),
            (
                "Fitting preprocessing before any partition exists",
                "Prepare training-fitted state only from permitted rows.",
            ),
        ),
        exercise=(
            "Can you claim B achieved 80% on the final test?",
            "No. Eighty percent was the validation score used in selection. The held-out estimate here is 55%.",
        ),
        python=(
            "Show which score selected the recipe and which score evaluated it.",
            """validation = {"A": 12, "B": 16}
chosen = max(validation, key=validation.get)
print("Chosen:", chosen)
print(f"Validation: {validation[chosen] / 20:.0%}")
print(f"Test: {11 / 20:.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Recipe B validation accuracy",
                    "Sixteen correct out of twenty is eighty percent.",
                    fraction("16", "20"),
                    "=",
                    "80%",
                ),
            ),
            (
                equation(
                    "Locked test accuracy",
                    "Eleven correct out of twenty is fifty-five percent.",
                    fraction("11", "20"),
                    "=",
                    "55%",
                ),
            ),
        ),
    ),
    "group-structure": reviewed_lesson(
        question="Which observations should stay together during evaluation?",
        meaning=(
            "Rows can be dependent because they share a person, device, claim or location. A row-level random split can place closely related observations on both sides of an evaluation.",
            "Choose the group that represents what will be unfamiliar at deployment. Holding out clinics tests a different form of generalization from holding out patients inside the same clinics.",
        ),
        case=WorkedCase(
            "Two test devices are already represented in training",
            "Three devices each have two recordings. A proposed evaluation claims to measure results on unfamiliar devices.",
            ("Split", "Training devices", "Test devices", "Device overlap"),
            (
                ("Random by recording", "A, A, B, C", "B, C", "B and C"),
                ("Held out by device", "A, A, B, B", "C, C", "None"),
            ),
            "Only the device split tests an unseen device. Its test has two rows but just one independent device.",
        ),
        walkthrough=(
            (
                "Find shared units",
                "Compare distinct devices in each partition. The first split shares B and C, so every test record comes from a device already seen in training.",
            ),
            (
                "Hold out the correct group",
                "Place both rows of C in the test partition. The shared-device count is zero.",
            ),
            (
                "Read the evaluation scope",
                "This split measures behavior on C. It does not tell you how performance varies across a fleet. Add more independent devices for that question.",
            ),
        ),
        why=(
            "A model can use device identity or stable sensor characteristics to recognize related rows. A row-level split can overestimate what it will do for an unfamiliar device.",
            "Holding out groups changes the number of rows and positive examples in each partition. Check label support instead of requiring an exact row fraction.",
        ),
        read=(
            (
                "Check intersections",
                "Compare group IDs after every join and split. Fix inconsistent IDs before measuring overlap.",
            ),
            (
                "Compare group sizes",
                "Report both row counts and group counts, plus any group with unusually large influence.",
            ),
        ),
        technical=(
            "Some deployments need both a time cutoff and group separation. A grouped random split may let future records train a model. A temporal cut may share entities across partitions.",
            "When reporting uncertainty, repeated recordings from one device cannot automatically be treated as independent replicates.",
        ),
        adapt=(
            (
                "Name what will be unseen",
                "Choose group, site or entity identifiers and check whether they overlap through another key.",
            ),
            (
                "Review support after assignment",
                "Confirm class counts and any relevant time ordering. Use independent groups for evaluation of unfamiliar entities.",
            ),
        ),
        pitfalls=(
            (
                "Grouping by a surrogate that changes",
                "Use a stable key that joins all rows of the same real entity.",
            ),
            (
                "Counting recordings as independent devices",
                "Track both counts and state which one supports the claim.",
            ),
        ),
        exercise=(
            "The model will score future records from the same three devices. Is holding out a whole device the only relevant split?",
            "No. A chronological split may better represent that task. Document whether new devices are also in scope.",
        ),
        python=(
            "Inspect device overlap before claiming out-of-device performance.",
            """candidates = [
    (["A", "A", "B", "C"], ["B", "C"]),
    (["A", "A", "B", "B"], ["C", "C"]),
]
for train, test in candidates:
    print("Shared devices:", sorted(set(train) & set(test)))""",
        ),
    ),
    "multiple-comparisons": reviewed_lesson(
        question="How often will a large screening run flag something by chance?",
        meaning=(
            "Running many tests gives random variation more chances to appear unusual. A threshold of 5% for one correctly calibrated test does not give a 5% chance of making any false discovery across a long screening list.",
            "Decide whether the aim is to avoid even one false flag across a family or to control the expected share of false discoveries among the reported findings.",
        ),
        case=WorkedCase(
            "Four p-values after a feature screen",
            "The team plans a Benjamini–Hochberg false discovery rate target of 5% for four tests. Sort the p-values before comparing them with the rank-specific cutoffs.",
            ("Rank", "p-value", "Rank cutoff", "Flagged"),
            (
                ("1", "0.004", "0.0125", "Yes"),
                ("2", "0.020", "0.0250", "Yes"),
                ("3", "0.060", "0.0375", "No"),
                ("4", "0.200", "0.0500", "No"),
            ),
            "Rank two is the last p-value that meets its cutoff. Flag the first two tests for follow-up. Their adjusted status does not say which effect is large or useful.",
        ),
        walkthrough=(
            (
                "Determine the test family",
                "Use the four comparisons decided before inspecting results. Sort their p-values from smallest to largest.",
            ),
            (
                "Calculate the rank cutoffs",
                "Multiply 0.05 by the rank and divide by four. At rank two the cutoff is 0.025.",
            ),
            (
                "Find the largest eligible rank",
                "Ranks three and four do not meet their cutoffs here. Rank two does, so report the first two. This rule can include an earlier rank that did not meet its own cutoff if a later eligible rank exists.",
            ),
        ),
        why=(
            "Without a planned correction, a screen of many weak signals can produce a convincing-looking list by chance. Holdout confirmation and effect sizes help turn flags into evidence.",
            "An adjusted result still depends on which tests were included and on measurement quality. Changing the family after seeing the results changes its meaning.",
        ),
        read=(
            (
                "Read sample counts and effects",
                "Check how large a difference was observed and which observations support it.",
            ),
            (
                "Read the correction",
                "Record the family of comparisons, chosen procedure and decision threshold.",
            ),
        ),
        technical=(
            "For independent true nulls with per-test error probability 5%, twenty comparisons have about a 64% chance of at least one false flag. This is a family-level probability under stated assumptions.",
            "Benjamini–Hochberg controls false discovery rate under independence and certain positive dependence conditions. For another dependence structure, use a procedure suited to it and check the test assumptions.",
        ),
        adapt=(
            (
                "Set the family before looking",
                "Group comparisons that are part of the same screening decision and document your intended error control.",
            ),
            (
                "Use confirmation evidence",
                "Review practical effect sizes and repeat promising results on independent data.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting an adjusted result as an effect size",
                "Read the estimated difference and uncertainty alongside the screening decision.",
            ),
            ("Reporting only the tests that passed", "Keep the full tested family in the report."),
        ),
        exercise=(
            "Would the same four p-values necessarily produce the same flags if they were selected from 400 tests?",
            "No. The family size and rank across all tested hypotheses matter. Recompute for the actual planned family.",
        ),
        python=(
            "Find the largest rank that meets the planned cutoff.",
            """pvalues = sorted([0.020, 0.200, 0.004, 0.060])
target = 0.05
eligible = [i for i, p in enumerate(pvalues, start=1) if p <= target * i / len(pvalues)]
print("Flagged:", pvalues[:max(eligible, default=0)])""",
        ),
        equations=(
            equation(
                "Benjamini–Hochberg rank cutoff",
                "Multiply the rank by the false discovery rate target and divide by the number of tests.",
                sub("c", "i"),
                "=",
                fraction(row("i", "×", "q"), "m"),
            ),
            equation(
                "At least one false flag in 20 independent null tests",
                "One minus zero point nine five to the twentieth power is about sixty-four percent.",
                "1",
                "−",
                sup("0.95", "20"),
                "≈",
                "64%",
            ),
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Rank two cutoff",
                    "Two times zero point zero five divided by four is zero point zero two five.",
                    fraction(row("2", "×", "0.05"), "4"),
                    "=",
                    "0.025",
                ),
            ),
        ),
    ),
    "nested-validation": reviewed_lesson(
        question="How can you estimate a model selection process without reusing its evaluation outcomes?",
        meaning=(
            "Nested validation uses an inner loop to choose settings and an outer loop to measure the choices. Each outer training partition selects and refits a recipe without seeing that outer evaluation partition.",
            "The selected settings can differ across outer folds. Those different choices describe how the procedure behaves, including how sensitive it is to the training data.",
        ),
        case=WorkedCase(
            "Inner selections differ across outer folds",
            "A team compares two recipes. Each outer fold has ten held-out records. The recipe listed in the table was selected using only the inner folds of that outer training partition.",
            ("Outer fold", "Recipe selected inside it", "Held-out correct"),
            (("1", "A", "7 of 10"), ("2", "B", "8 of 10"), ("3", "A", "6 of 10")),
            "Twenty-one of the 30 outer predictions are correct, giving 70%. This estimates the selection procedure. The best individual outer score does not select the final recipe.",
        ),
        walkthrough=(
            (
                "Create an outer holdout",
                "Reserve fold 1 for evaluation. Choose between A and B only using inner splits of the rest.",
            ),
            (
                "Refit the chosen recipe",
                "Refit A on all permitted outer training rows and score the ten outer held-out rows. Repeat the process for the other folds.",
            ),
            (
                "Read the combined estimate",
                "The correct counts add to 21. Because the outer folds have equal sizes, either pooling counts or averaging fold accuracies gives 70%.",
            ),
        ),
        why=(
            "Reporting the inner winner's score mixes fitting choices and assessment. An outer evaluation better measures what happens when that tuning process meets unseen rows.",
            "Changing the winning recipe across folds may reveal instability. Look at fold composition and evidence rather than adopting the recipe that did best on an outer fold.",
        ),
        read=(
            (
                "Trace the fit in one fold",
                "Verify that preprocessing, feature selection and threshold tuning used only the appropriate inner or outer training partition.",
            ),
            (
                "Read all outer results",
                "Report scores, counts and the selected recipe per fold. Inspect variation as well as the aggregate.",
            ),
        ),
        technical=(
            "Inner results inform selection. Outer scores estimate the chosen procedure. Overlapping outer training sets can make fold estimates dependent, so do not treat their variance as if it came from independent model studies.",
            "Group and temporal constraints apply in both loops. Whole-group evaluation can fail when the inner splitter mixes related units or future periods.",
        ),
        adapt=(
            (
                "Define candidate procedures ahead of time",
                "Include the preprocessing and tuning steps inside the recipe and choose compatible splitters.",
            ),
            (
                "Record both loops",
                "Store per-fold recipe choices, fitted boundaries and scores so a reviewer can trace the estimate.",
            ),
        ),
        pitfalls=(
            (
                "Picking a final recipe from the best outer score",
                "Fit the procedure on the allowed development data and retain the outer scores as its evaluation.",
            ),
            (
                "Preparing one globally fitted input table",
                "Refit learned preprocessing within each loop where it belongs.",
            ),
        ),
        exercise=(
            "Is outer fold 2's 80% a valid aggregate for the complete procedure?",
            "No. It describes fold 2. Use the full set of outer outcomes and show the fold spread.",
        ),
        python=(
            "Pool the outer predictions after all model choices were made inside their respective folds.",
            """folds = [(7, 10), (8, 10), (6, 10)]
correct = sum(hit for hit, _ in folds)
total = sum(size for _, size in folds)
print(f"Outer accuracy: {correct}/{total} = {correct / total:.0%}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Pooled outer accuracy",
                    "Seven plus eight plus six correct out of thirty produces seventy percent.",
                    fraction(row("7", "+", "8", "+", "6"), "30"),
                    "=",
                    "70%",
                ),
            ),
        ),
    ),
    "pipeline-order": reviewed_lesson(
        question="Which step needs to happen before a measurement can be reused?",
        meaning=(
            "A pipeline fixes the order in which input checks, feature construction and fitting happen. A step that needs chronological history has to run on records properly aligned by entity and time.",
            "Some operations can be applied to each record independently. Others learn state or depend on preceding rows. Classify each step before moving it earlier, later or outside the split.",
        ),
        case=WorkedCase(
            "An unsorted log gives a machine its own future",
            "Build a previous-reading feature for each machine. The events arrived in file order A day 3, B day 1, A day 1, A day 2, B day 2. The row's own reading cannot be used.",
            ("Machine", "Day", "Reading", "Previous reading in time"),
            (
                ("A", "1", "4", "None"),
                ("A", "2", "6", "4"),
                ("A", "3", "7", "6"),
                ("B", "1", "11", "None"),
                ("B", "2", "13", "11"),
            ),
            "Sort by machine and timestamp before shifting values. The first record of each machine has no predecessor. Shifting across the file could copy a reading from another machine or from the future.",
        ),
        walkthrough=(
            (
                "Group and sort the event history",
                "Use the stable machine key and the timestamp at which a reading was available. Verify the policy for multiple records at the same time.",
            ),
            (
                "Build the previous-reading feature",
                "For A on day 2, use A's reading from day 1. For B on day 1, there is no previous value even when another machine precedes it in the file.",
            ),
            (
                "Fit any downstream filler inside training",
                "If you fill the first-record gap, learn the rule on training data. Reuse the saved rule for future rows with no history.",
            ),
        ),
        why=(
            "An ordering mistake can create an easy-looking predictor that would not exist in a live stream.",
            "Repeatable order makes pipeline output auditable. A reviewer can trace an input back through the exact history used to produce it.",
        ),
        read=(
            (
                "Trace one prediction",
                "List each fitted statistic and each historical observation available at its timestamp.",
            ),
            (
                "Check boundary rows",
                "Inspect first events, equal timestamps and the transition from training to evaluation.",
            ),
        ),
        technical=(
            "The chronological feature can use permitted training history for a later evaluation prediction. It cannot use future evaluation rows or a different entity's reading.",
            "If timestamps tie, specify an event ordering or aggregate at an appropriate grain. A stable file sort alone is not evidence of which reading was available first.",
        ),
        adapt=(
            (
                "Document dependencies",
                "List operations that need sorting, grouping, fitting or a later label, and order them accordingly.",
            ),
            (
                "Test deliberate disorder",
                "Use a fixture where different machines interleave and rows arrive out of time order.",
            ),
        ),
        pitfalls=(
            (
                "Shifting before sorting and grouping",
                "Use the proper event ordering and verify the output key and timestamp.",
            ),
            (
                "Filling missing histories from all data",
                "Keep learned fill rules inside training partitions and preserve the reason a history is missing.",
            ),
        ),
        exercise=(
            "Should A's day 1 row receive B's earlier reading if B came first in the file?",
            "No. Restrict the search to earlier observations of the same machine.",
        ),
        python=(
            "Sort by entity and day before retrieving the previous reading.",
            """events = [("A", 3, 7), ("B", 1, 11), ("A", 1, 4), ("A", 2, 6), ("B", 2, 13)]
previous = {}
for machine, day, reading in sorted(events):
    print(machine, day, previous.get(machine))
    previous[machine] = reading""",
        ),
    ),
    "shift-taxonomy": reviewed_lesson(
        question="Did the input mix change, or did the outcome change within the same conditions?",
        meaning=(
            "A new population can have a different mix of inputs. The outcome can also change under comparable conditions. Those differences imply different checks and possible remedies.",
            "Inspect both counts by input group and observed outcomes within group. A change in the overall outcome rate can arise from changing the mix even if each group's rate stays steady.",
        ),
        case=WorkedCase(
            "Fewer busy shifts lower the overall fault rate",
            "Quiet shifts have a 20% fault rate and busy shifts have an 80% rate in both periods. The second period has many more quiet observations.",
            ("Period", "Quiet cases and faults", "Busy cases and faults", "Overall faults"),
            (
                ("Reference", "50 cases, 10 faults", "50 cases, 40 faults", "50 of 100"),
                ("Later", "80 cases, 16 faults", "20 cases, 16 faults", "32 of 100"),
            ),
            "The aggregate fault rate drops from 50% to 32%. The within-shift rates stay at 20% and 80%. The change shown here comes from the input mix.",
        ),
        walkthrough=(
            (
                "Compare input shares",
                "Quiet cases are half of the reference period and four fifths of the later period. Busy cases are much less common later.",
            ),
            (
                "Compare outcomes within shifts",
                "Quiet rates are 10 of 50 and 16 of 80. Busy rates are 40 of 50 and 16 of 20. Those paired rates match.",
            ),
            (
                "Reweight the old rates to the new mix",
                "Give the quiet rate a weight of 0.80 and the busy rate a weight of 0.20. The sum is 0.32, matching the observed later overall rate.",
            ),
        ),
        why=(
            "If you only see the overall rate fall, you might assume a process improved within each shift. The table gives no evidence of that improvement.",
            "A model calibrated on one population can encounter different operating conditions later. Decide whether you need better coverage or a response to a changed outcome relationship.",
        ),
        read=(
            (
                "Check matched labels and cohorts",
                "Compare the same outcome definition and enough follow-up across periods before using within-group rates.",
            ),
            (
                "Compare residual changes",
                "If groups still differ after comparable conditioning, inspect changed measurement, missing variables or a real outcome relationship shift.",
            ),
        ),
        technical=(
            "Covariate shift refers to a change in the input distribution with the conditional outcome relationship assumed stable. Label shift has a different assumption, that input distributions conditional on outcome stay stable while outcome prevalence changes.",
            "Concept shift concerns a change in the conditional outcome relationship. The broad groups in this example cannot prove stability for every unmeasured feature or fine-grained condition.",
        ),
        adapt=(
            (
                "Choose decision-relevant groups",
                "Keep enough rows per group and compare comparable periods or seasonality.",
            ),
            (
                "Record label availability",
                "Before labels arrive, report input changes. Revisit the outcome comparison with matured labels.",
            ),
        ),
        pitfalls=(
            (
                "Equating changed prevalence with label shift",
                "Check the assumed class-conditional inputs as well as the marginal label count.",
            ),
            (
                "Using one overall metric",
                "Inspect composition and errors within comparable slices.",
            ),
        ),
        exercise=(
            "If quiet-shift faults rise from 20% to 35% after the source mix changes, does the original explanation still suffice?",
            "No. The quiet outcome rate also changed. Investigate whether the label rule, population within quiet shifts or actual process changed.",
        ),
        python=(
            "Reconstruct the later fault rate from the original group rates and later group sizes.",
            """quiet_cases, busy_cases = 80, 20
quiet_fault_rate, busy_fault_rate = 0.2, 0.8
expected = quiet_cases * quiet_fault_rate + busy_cases * busy_fault_rate
print(f"Later mix: {expected:g} faults, {expected / (quiet_cases + busy_cases):.0%}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Later expected overall rate",
                    "Eighty percent of cases at a twenty percent fault rate and twenty percent at an eighty percent fault rate give thirty-two percent.",
                    "0.80",
                    "×",
                    "0.20",
                    "+",
                    "0.20",
                    "×",
                    "0.80",
                    "=",
                    "0.32",
                ),
            ),
        ),
    ),
    "stratification": reviewed_lesson(
        question="Can the split preserve enough rare outcomes for evaluation?",
        meaning=(
            "A stratified split tries to keep the outcome proportions similar across partitions. It helps avoid an unlucky evaluation set with too few examples of a rare class.",
            "Similar proportions can still leave very small absolute counts. Check class support after splitting and protect chronology or group membership when they define the prediction task.",
        ),
        case=WorkedCase(
            "Rare failures in a one-fifth holdout",
            "There are 100 independent rows and five positive failures. The test holds 20 rows. Compare an unstratified outcome with a partition that preserves the observed 5% class share.",
            ("Test split", "Positive failures", "Other rows", "Recall support"),
            (
                ("Possible unstratified draw", "0", "20", "Undefined"),
                ("Proportion-preserving split", "1", "19", "One positive"),
            ),
            "Stratification avoids the empty positive class in this example. One positive still gives recall only two possible values, so it is weak evidence for comparing models.",
        ),
        walkthrough=(
            ("Find the target proportion", "Five positives among 100 rows give a 5% class share."),
            (
                "Translate the proportion into a count",
                "Five percent of 20 is one. Verify the actual assignments because some class counts and requested split fractions cannot be matched exactly.",
            ),
            (
                "Check uncertainty separately from coverage",
                "A test can have both classes and still be too small to estimate recall precisely. Use more evaluation positives when the decision requires finer differences.",
            ),
        ),
        why=(
            "Without a positive label in test, recall is undefined. A splitter that preserves support makes the evaluation easier to interpret.",
            "A random stratified partition is not suitable if it separates repeated patients or brings future observations into training. Preserve the more important boundary first.",
        ),
        read=(
            (
                "Review counts per partition",
                "Check every target class rather than overall prevalence alone.",
            ),
            (
                "Review grouping and time",
                "If labels cluster by site or period, count distinct groups containing positives and verify partition eligibility.",
            ),
        ),
        technical=(
            "Stratification is an allocation constraint on labelled samples. It does not add new observations or make dependence between rows disappear.",
            "The smallest class and available groups can limit the number of partitions or folds. If a class appears in only one group, maintaining support in disjoint group folds may be impossible.",
        ),
        adapt=(
            (
                "Inspect scarce classes first",
                "Choose evaluation sizes and fold counts from absolute outcome counts.",
            ),
            (
                "Use the correct splitter",
                "Choose a group-aware or time-aware scheme when required, then show actual support and any undefined metrics.",
            ),
        ),
        pitfalls=(
            (
                "Confusing equal proportions with precise metrics",
                "Read the positive denominator before comparing recall.",
            ),
            (
                "Breaking group boundaries to match a percentage",
                "Respect the unit of generalization, then document any resulting class imbalance.",
            ),
        ),
        exercise=(
            "If all five failures belong to one machine, can an ordinary stratified row split evaluate unseen machines?",
            "It can place the same machine on both sides. Hold machines out together and reassess whether the available groups support that evaluation.",
        ),
        python=(
            "Check the test labels after a real stratified row split.",
            """from sklearn.model_selection import train_test_split

labels = [1] * 5 + [0] * 95
_, test = train_test_split(labels, test_size=0.2, stratify=labels, random_state=7)
print(f"Test positives: {sum(test)}/{len(test)}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Original positive share",
                    "Five positive labels in a hundred gives five percent.",
                    fraction("5", "100"),
                    "=",
                    "5%",
                ),
            ),
            (
                equation(
                    "Expected positives in the small test",
                    "Twenty rows times five percent gives one positive.",
                    "20",
                    "×",
                    "0.05",
                    "=",
                    "1",
                ),
            ),
        ),
    ),
    "temporal-structure": reviewed_lesson(
        question="Were the features and labels actually known at the cutoff?",
        meaning=(
            "A temporal evaluation orders observations by when decisions occur and when data become available. Outcome labels may arrive after the prediction timestamp. Respect that lag when deciding which rows can train a model at a given cutoff.",
            "A random split can mix future information into training. A gap between the training decisions and evaluation may also matter when labels use a forward observation window.",
        ),
        case=WorkedCase(
            "A seven-day outcome window crosses the cutoff",
            "A model is fitted at the end of 10 January. Each example needs a full seven-day outcome window for the agreed training population. Evaluation begins after 10 January.",
            ("Prediction date", "Outcome window closes", "Use at cutoff"),
            (
                ("1 Jan", "8 Jan", "Eligible for training"),
                ("4 Jan", "11 Jan", "Window still open"),
                ("6 Jan", "13 Jan", "Window still open"),
                ("12 Jan", "19 Jan", "Future evaluation"),
                ("14 Jan", "21 Jan", "Future evaluation"),
            ),
            "Only the 1 January prediction has its complete outcome window before fitting. The 4 and 6 January rows are earlier than the cutoff but cannot supply labels under the stated rule.",
        ),
        walkthrough=(
            (
                "Write the prediction timestamp",
                "Use the timestamp when the decision would have been made and reconstruct inputs available then.",
            ),
            (
                "Compute label eligibility",
                "Add seven days to each prediction date. Require the full outcome window to close by the fitting cutoff. Exclude earlier predictions whose windows remain open.",
            ),
            (
                "Evaluate after the next windows mature",
                "Score the future rows and wait for comparable outcomes before measuring error. Keep the fitting reference frozen for this comparison.",
            ),
        ),
        why=(
            "A split based only on event dates can admit labels that would not exist when the model was fitted.",
            "Late events and delayed uploads can also leak into historical features. A realistic evaluation recreates the information the system would actually have seen.",
        ),
        read=(
            (
                "Compare availability times",
                "Read the event time, arrival time and the timestamp at which the label can be used.",
            ),
            (
                "Inspect the split boundary",
                "Check date ranges, excluded windows, repeated groups and the reasons records were held back.",
            ),
        ),
        technical=(
            "The appropriate gap depends on the prediction horizon, label construction and any overlapping feature windows. If outcome labels are available early for some outcomes, a deliberate eligibility rule is needed to avoid using outcome-dependent follow-up accidentally.",
            "For model selection, make inner validation respect the same time boundaries. Rolling evaluation may refit at new origins, so record which knowledge was available to each fit.",
        ),
        adapt=(
            (
                "Record the scheduling rule",
                "Set the prediction timestamp, label horizon and cutoff explicitly, including the timezone.",
            ),
            (
                "Test records around the cutoff",
                "Include cases with delayed arrival and labels that mature just before or after fitting.",
            ),
        ),
        pitfalls=(
            (
                "Treating all older records as labelled",
                "Check maturity and the actual label availability timestamp.",
            ),
            (
                "Computing rolling summaries over future rows",
                "Truncate historical inputs at each prediction timestamp.",
            ),
        ),
        exercise=(
            "A measurement happened on 9 January but arrived on 11 January. Could the fit on 10 January use it?",
            "No. The measurement time is earlier, but the model workflow would not have received the value before fitting.",
        ),
        python=(
            "Compare the closing day of each outcome window with the cutoff.",
            """cutoff_day = 10
for prediction_day in (1, 4, 6, 12, 14):
    label_day = prediction_day + 7
    use = "future evaluation" if prediction_day > cutoff_day else (
        "train" if label_day <= cutoff_day else "window open"
    )
    print(prediction_day, label_day, use)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "A window still open at the cutoff",
                    "A prediction on day four has its seven-day window close on day eleven.",
                    "4",
                    "+",
                    "7",
                    "=",
                    "11",
                    ">",
                    "10",
                ),
            ),
        ),
    ),
    "reproducibility": reviewed_lesson(
        question="Can the next run reproduce the evaluation population as well as the score?",
        meaning=(
            "Reproducibility means someone can reconstruct an analysis using the recorded inputs, code and workflow. A random seed is useful, but it does not preserve which records were available or their order.",
            "Decide what you need to reproduce. Exact split membership, transformed features and performance within tolerance are different checks.",
        ),
        case=WorkedCase(
            "Same sampled positions, different customer IDs",
            "One split selection chose positions zero and two. A later extract contains the same four customers in the reverse order. Replay the same positions and compare the actual holdout IDs.",
            ("Extract", "Row order", "Holdout at positions 0 and 2"),
            (("Original", "A, B, C, D", "A and C"), ("Reordered", "D, C, B, A", "D and B")),
            "The held-out membership changes even though the sampled positions are identical. Save stable record IDs along with the workflow and input version.",
        ),
        walkthrough=(
            (
                "Record the split membership",
                "In the original table, positions zero and two mean A and C. Save those identifiers when the split is created.",
            ),
            (
                "Compare the new population",
                "Under the reversed order the same positions select D and B. Verify uniqueness and check membership by ID rather than position.",
            ),
            (
                "Verify the rest of the run",
                "Confirm the source and training configuration, then compare the intended numerical outputs within an agreed tolerance.",
            ),
        ),
        why=(
            "If the evaluation cases change, a score can move even when the estimator and seed are identical. Stable membership supports fair comparison across recipes.",
            "When a discrepancy occurs, separate changes in inputs, configurations and execution. This makes it easier to isolate the source of a different result.",
        ),
        read=(
            (
                "Look for recorded inputs",
                "Check data version, split key, operation order, estimator parameters and intended seed.",
            ),
            (
                "Compare at checkpoints",
                "Check the split, transformed design and predictions in order. Stop at the first meaningful difference.",
            ),
        ),
        technical=(
            "Global randomness, model-specific seeds and external library implementation can affect results. Some parallel or accelerator operations are not bitwise deterministic.",
            "A practical tolerance can be appropriate for numerical results. It does not excuse differences in partition membership or feature identity.",
        ),
        adapt=(
            (
                "Save verifiable state",
                "Record stable IDs, code version, environment and parameters beside the output.",
            ),
            (
                "Specify verification criteria",
                "Decide which artifacts must match exactly and which can be compared within a justified tolerance.",
            ),
        ),
        pitfalls=(
            (
                "Recording only the seed",
                "Preserve the input order or the stable membership that the split represents.",
            ),
            (
                "Comparing only a headline score",
                "Confirm the inputs and predictions before assuming the underlying run matched.",
            ),
        ),
        exercise=(
            "If the score is identical after the reordered split, does that prove the runs used the same data?",
            "No. Distinct test cases can give the same aggregate score. Compare their identities and predictions.",
        ),
        python=(
            "Replay identical positions on differently ordered inputs.",
            """positions = [0, 2]
for customers in (["A", "B", "C", "D"], ["D", "C", "B", "A"]):
    print("Holdout IDs:", [customers[position] for position in positions])""",
        ),
    ),
    "checkpoint-integrity": reviewed_lesson(
        question="What evidence should you check before resuming a saved workflow?",
        meaning=(
            "A checkpoint connects stored data and workflow state to the source and configuration used to create it. Split membership and fitted plans belong to specific records and feature layouts.",
            "Choose whether to resume the workflow or only load data. A data-only load does not recreate the previous modelling state.",
        ),
        case=WorkedCase(
            "Two restore modes answer different questions",
            "A team saves an eight-row session after assigning roles and creating a train/test split. One reader wants to continue the workflow. Another only needs the table for inspection.",
            ("Restore intent", "Data rows", "Split plan reproduced"),
            (
                ("Resume the workflow", "8", "Yes, from a compatible checkpoint"),
                ("Load for inspection", "8", "No, use data-only mode"),
            ),
            "Both restores can expose the same number of rows. The split plan tells you whether the session is ready to continue an earlier evaluation.",
        ),
        walkthrough=(
            (
                "Save after the boundary is declared",
                "Check roles and split membership before saving. Keep the checkpoint connected to the data it represents.",
            ),
            (
                "Select the appropriate restore mode",
                "Use a compatible full restore to pick up the workflow. Use a data-only load when you deliberately want the rows without the fitted history and split.",
            ),
            (
                "Validate restored state",
                "Compare row counts, expected features and partition membership before running an operation. Create a new plan if the workflow state was intentionally reset.",
            ),
        ),
        why=(
            "Using stale split memberships against a changed file can place the wrong records into evaluation. Similar table shapes are not enough evidence.",
            "A checkpoint can be missing information for an object or optional package. Verify the state needed for the next operation before interpreting a successful load as a completed recovery.",
        ),
        read=(
            (
                "Inspect the restore contract",
                "Check the chosen mode, source identity and compatibility messages.",
            ),
            (
                "Check prerequisites after loading",
                "Confirm the split, feature schema and any fitted objects the next operation needs.",
            ),
        ),
        technical=(
            "Fingerprints and schema checks can identify source changes and some incompatibilities. They do not establish that a workflow's modelling assumptions were appropriate.",
            "Some saved objects require trusted deserialization. Use full fitted artifacts from sources you trust and verify the installed dependencies that will consume them.",
        ),
        adapt=(
            (
                "Freeze the input identity",
                "Keep the applicable data and checkpoint versions, with a clear record of the environment used to produce them.",
            ),
            (
                "Check recovery on a small example",
                "Restore the checkpoint and verify the operation you expect to run next.",
            ),
        ),
        pitfalls=(
            (
                "Assuming data-only restores the split",
                "Inspect the restored state and create a new valid partition if required.",
            ),
            (
                "Copying old split indices onto edited rows",
                "Recover the original version or begin a new workflow with validated record identities.",
            ),
        ),
        exercise=(
            "Both restores report eight rows. Does this prove their workflow state agrees?",
            "No. The data-only restore has the rows but not the split plan. Compare the state needed for the next operation.",
        ),
        python=(
            "Save a small split Session and check the restore modes.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

session = Session.ingest(pd.DataFrame({"x": list(range(8)), "y": [0, 1] * 4}))
session.set_roles({"x": "feature", "y": "target"})
session.split(test_size=0.25, random_state=7)
with TemporaryDirectory() as directory:
    path = session.checkpoint_save(Path(directory) / "example")
    full = Session.checkpoint_load(path)
    data = Session.checkpoint_load(path, data_only=True)
    print("Full split:", full.split_plan is not None)
    print("Data-only split:", data.split_plan is not None)""",
        ),
    ),
    "operation-history": reviewed_lesson(
        question="Can you tell which choices were executed and which were only inspected?",
        meaning=(
            "Operation history records calls the Session ran and associated workflow state and warnings. Use it to trace a sequence of decisions. A dry run gives a separate preview of a possible call.",
            "The history can help reproduce the workflow when paired with its input identity and configuration. A sequence of method names alone cannot tell you which source values were present.",
        ),
        case=WorkedCase(
            "A preview leaves the operation history alone",
            "A learner ingests a table and declares a target. They preview a split, check the history, then actually create the split.",
            ("Step", "Split exists?", "Read the result in"),
            (
                ("Before the preview", "No", "History summary"),
                ("After the dry run", "No", "Dry-run prerequisites"),
                ("After split execution", "Yes", "Updated history summary"),
            ),
            "Use the preview to see what could happen. Use history and actual state to see what did happen.",
        ),
        walkthrough=(
            (
                "Capture the starting state",
                "Read the operation count and whether a partition exists.",
            ),
            (
                "Preview without executing",
                "Call dry run for split and compare the operation count. Inspect the returned prerequisites.",
            ),
            (
                "Execute and check the new state",
                "Create the split, then inspect the new history summary and partition information.",
            ),
        ),
        why=(
            "A handoff is easier when another person can see which steps actually ran. When a prediction changes, review the operations and their parameters in the order recorded.",
            "A warning is a lead to investigate. Resolve it by checking the real input or output rather than treating the call log as proof of correctness.",
        ),
        read=(
            (
                "Read the sequence",
                "Match operation names, ordering and parameters to the recipe you intended.",
            ),
            (
                "Check missing inputs to reproduction",
                "Save source versions and relevant external settings alongside the history.",
            ),
        ),
        technical=(
            "A preview can be stored separately on the Session without adding an operation entry. The history summary reports available state and flags based on recorded calls.",
            "For reproducibility, inspect the schema, split and persisted fitted plan as well. Two sessions can have similar call histories on different data.",
        ),
        adapt=(
            (
                "Record decision evidence",
                "Keep the input identity and intended options with the operation summary.",
            ),
            (
                "Review at boundaries",
                "Check the history and actual workflow state before evaluating or resuming a saved session.",
            ),
        ),
        pitfalls=(
            (
                "Inferring that a preview ran",
                "Check both the history entry and the resulting fitted state.",
            ),
            (
                "Treating call history as an input fingerprint",
                "Capture immutable input identifiers separately.",
            ),
        ),
        exercise=(
            "A dry run predicts a split is available but the Session still has no split plan. What happened?",
            "The preview checked prerequisites. You still need to run the chosen splitter to create the actual plan.",
        ),
        python=(
            "Check the operation history before and after the preview and the actual split.",
            """import pandas as pd
from buildml import Session

session = Session.ingest(pd.DataFrame({"x": list(range(8)), "y": [0, 1] * 4}))
session.set_roles({"x": "feature", "y": "target"})
before = session.summarize_history().n_operations
session.dry_run("split")
print("Preview kept count:", before == session.summarize_history().n_operations)
session.split(test_size=0.25, random_state=7)
print("Split is recorded:", session.summarize_history().has_split)""",
        ),
    ),
    "leakage-boundary": reviewed_lesson(
        question="Which rows are allowed to choose the feature?",
        meaning=(
            "A train-only boundary applies to every learned decision, including which columns a model keeps. If evaluation labels influence feature selection, the estimated quality of the resulting design can be biased.",
            "Compare the feature selection process with the way the model will be built later. The held-out labels should be used to score the chosen workflow after fitting is complete.",
        ),
        case=WorkedCase(
            "A feature wins only after seeing the held-out answers",
            "Two binary candidate features are screened by agreement with the target. The four training labels favour A. The six held-out labels happen to favour B.",
            ("Feature", "Training matches", "Held-out matches", "Pooled matches"),
            (("A", "4 of 4", "0 of 6", "4 of 10"), ("B", "3 of 4", "6 of 6", "9 of 10")),
            "Training selects A. Its held-out result is zero matches, which exposes failure to generalize. Using pooled outcomes would choose B and then reuse the same six labels to give it a misleading perfect holdout result.",
        ),
        walkthrough=(
            (
                "Choose without the reserved labels",
                "Compare four training matches for A with three for B. Freeze A under the stated selection rule.",
            ),
            (
                "Inspect the independent result",
                "A has no matching held-out answers in this tiny case. Report that result and investigate why the relationship did not persist.",
            ),
            (
                "Diagnose the contaminated comparison",
                "Pooled selection ranks B first using the six reserved labels. On another independent set, B may or may not perform well. This set cannot tell you after its labels selected B.",
            ),
        ),
        why=(
            "Feature screening can be easy to overlook because it often runs before the estimator. It can nevertheless learn from evaluation labels as directly as a model fit.",
            "A held-out score of zero is useful evidence about the actual training rule here. Discarding it and choosing another feature from the same holdout would obscure the failure.",
        ),
        read=(
            (
                "Trace the selection inputs",
                "Identify every source of labels used by feature screening or pruning.",
            ),
            (
                "Check the order",
                "Confirm that holdout outcomes stayed hidden until the selected recipe produced predictions.",
            ),
        ),
        technical=(
            "Repeatedly choosing good-looking features from evaluation outcomes increases selection bias. A new holdout or an outer validation loop is needed to estimate the revised procedure.",
            "The match counts illustrate a supervised selection criterion. The same boundary applies to coefficients, feature importance, hyperparameter searches and any learned preprocessing state.",
        ),
        adapt=(
            (
                "Build selection into training",
                "Record the candidate features and criteria, and fit the selection separately inside each training fold.",
            ),
            (
                "Evaluate the whole recipe",
                "Freeze the feature rule, score the held-out data and record any later changes as new development.",
            ),
        ),
        pitfalls=(
            (
                "Calling feature screening unsupervised by default",
                "Check whether the screening used labels or fitted statistics on reserved rows.",
            ),
            (
                "Replacing a failed test result silently",
                "Retain the original result and evaluate the revised workflow on independent data.",
            ),
        ),
        exercise=(
            "Can you report B's six out of six as independent validation after it was selected using those labels?",
            "No. Collect a new untouched comparison or build an outer validation split before selecting features.",
        ),
        python=(
            "Compare the selected feature under the training-only and pooled rules.",
            """matches = {"A": (4, 0), "B": (3, 6)}
print("Training choice:", max(matches, key=lambda name: matches[name][0]))
print("Pooled choice:", max(matches, key=lambda name: sum(matches[name])))""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Contaminated pooled rate for B",
                    "Three training matches plus six held-out matches, divided by ten records, is ninety percent.",
                    fraction(row("3", "+", "6"), "10"),
                    "=",
                    "90%",
                ),
            ),
        ),
    ),
}
