"""Worked Academy cases for AutoML recipe choice and independent evaluation."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

AUTOML_LESSONS = {
    "automl-beyond-hpo": reviewed_lesson(
        question="What part of the model recipe is the search allowed to change?",
        meaning=(
            "Hyperparameter optimization compares settings of a chosen estimator family. An AutoML search can also change the family and the preprocessing strategy applied before it.",
            "A larger search space can find a more suitable combination, but requires a defined budget and comparable evaluation. Record which parts were eligible for search.",
        ),
        case=WorkedCase(
            "The search can choose a different family and a different feature preparation",
            "A classification team considers two estimator families, two settings per family and two preprocessing choices. Assume every combination is valid for this illustration.",
            ("Search", "What varies", "Candidate count"),
            (
                ("Hyperparameter search", "Two settings for one fixed family and recipe", "2"),
                ("Recipe search", "Two families, two settings each and two recipes", "8"),
            ),
            "The second search considers four times as many combinations. More candidates may improve the best development score. Compare the frozen winner with a common independent test.",
        ),
        walkthrough=(
            (
                "Define what you want to learn",
                "To isolate hyperparameter effects, fix the estimator family and transformation. To compare workflows, state which recipes and families may vary.",
            ),
            (
                "Count feasible combinations",
                "With no incompatible combinations there are two times two times two candidates.",
            ),
            (
                "Choose by declared evidence",
                "Rank candidates on development data and budget enough trials for the planned comparison. Save the final test for confirmation.",
            ),
        ),
        why=(
            "A preprocessing choice can affect one estimator more than another. Searching the combination can capture that dependence.",
            "A larger search is more likely to find a lucky development score. Report final performance with the scope and cost of selection.",
        ),
        read=(
            (
                "Read what actually changed across trials",
                "Inspect family, preprocessing, parameters, evaluated candidate count and any failure diagnostics.",
            ),
            (
                "Read the best candidate in context",
                "Compare its score with a realistic fixed recipe and check whether the gain justifies time or complexity.",
            ),
        ),
        technical=(
            "A candidate combines transformations and a fitted estimator evaluated under one procedure. Some combinations are incompatible, so the literal product of option counts can overstate usable candidates.",
            "Grid and randomized searches allocate evaluations differently. Keep the budget and hardware conditions visible when comparing them.",
        ),
        adapt=(
            (
                "Start from simple candidate families",
                "Choose recipes and parameters that suit the data and metric. Exclude unsupported combinations.",
            ),
            (
                "Keep enough independent evaluation data",
                "Define the selection protocol and compare the final recipe with a strong baseline.",
            ),
        ),
        pitfalls=(
            (
                "Calling a fixed-estimator tuning result a search over families",
                "Report the actual scope of the evaluated candidates.",
            ),
            (
                "Allowing a wider search to touch the final test more often",
                "Keep the final split independent for each chosen procedure.",
            ),
        ),
        exercise=(
            "If one estimator cannot accept any recipe except one of the two, how many combinations are feasible?",
            "Six. The unrestricted family contributes four and the restricted family contributes two.",
        ),
        python=(
            "Compare the displayed candidate counts.",
            """families, settings, recipes = 2, 2, 2
print("Fixed recipe:", settings)
print("Full grid:", families * settings * recipes)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Combinations across families, settings and recipes",
                    "Two times two times two gives eight combinations.",
                    "2",
                    "×",
                    "2",
                    "×",
                    "2",
                    "=",
                    "8",
                ),
            ),
        ),
    ),
    "automl-recipe-strategy-search": reviewed_lesson(
        question="Which rows may influence the preprocessing of one candidate fold?",
        meaning=(
            "A learned preprocessing recipe estimates settings such as medians and category mappings before fitting its estimator. In cross-validation, estimate those settings using the fit rows of each fold.",
            "If the recipe saw every train-fold candidate before scoring its validation rows, the validation row values could already influence the transformation.",
        ),
        case=WorkedCase(
            "A validation outlier changes the imputation value when fit across the boundary",
            "In one cross-validation fold, observed fit values are 10, 12 and 14. The validation fold contains an observed value of 100 and one missing value.",
            ("Recipe fit scope", "Observed values used", "Imputed value in validation"),
            (
                ("Fit fold only", "10, 12, 14", "12"),
                ("Fit plus validation", "10, 12, 14, 100", "13"),
            ),
            "The imputation value changes because the validation value of 100 was included. Estimate the median on fit rows and use that frozen value for the candidate's validation inputs.",
        ),
        walkthrough=(
            (
                "Identify the fold fit rows",
                "Their observed values are 10, 12 and 14. Do not read the held-out 100 while estimating the median.",
            ),
            (
                "Learn the recipe inside the fold",
                "The middle training value is 12. Apply it to the missing validation record.",
            ),
            (
                "Repeat for every candidate and fold",
                "A different fold can have different valid preprocessing settings. Refit the selected recipe on the permitted training population after selection.",
            ),
        ),
        why=(
            "Estimating preprocessing on a broader table can improve or harm a score for reasons unrelated to genuine generalization.",
            "Fold-local transforms keep the model comparison tied to information the fitted workflow would have on new data.",
        ),
        read=(
            (
                "Trace recipe fit and application",
                "Check which operation estimates statistics and which uses saved statistics to transform new rows.",
            ),
            (
                "Check the resulting input schema",
                "Unknown categories and missing columns need deliberate handling under every fold's learned contract.",
            ),
        ),
        technical=(
            "In the native recipe search, each candidate combines fitted transformations and model fitting within the selection procedure. Preprocessing applied globally before the folds can defeat the intended boundary.",
            "The final estimator can include a fitted recipe. Scoring should feed the correct raw or already-prepared representation for that specific artifact.",
        ),
        adapt=(
            (
                "Include only eligible raw features",
                "Remove target-derived information before search and define any mandatory non-learned transformations.",
            ),
            (
                "Audit one fold by hand",
                "Compare an expected median or known vocabulary with the real pipeline and inspect how a validation-only category is transformed.",
            ),
        ),
        pitfalls=(
            (
                "Fitting a scaler once before cross-validation",
                "Let the recipe estimate its scale inside each fold.",
            ),
            (
                "Using holdout data to select imputation settings without disclosure",
                "Choose candidate settings under the stated development protocol.",
            ),
        ),
        exercise=(
            "If the outer training population later includes the row with 100, may the final fitted median differ?",
            "Yes, if that row legitimately belongs to final training. The validation fold score must still use the fold-local median.",
        ),
        python=(
            "Compare the two medians in the worked fold.",
            """from statistics import median

fit = [10, 12, 14]
validation_observed = [100]
print("Fold-local median:", median(fit))
print("Including validation:", median(fit + validation_observed))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Median after including validation",
                    "The middle two of four values are twelve and fourteen. Their mean is thirteen.",
                    fraction(row("12", "+", "14"), "2"),
                    "=",
                    "13",
                ),
            ),
        ),
    ),
    "automl-selection-honesty": reviewed_lesson(
        question="Which score chose the winner, and which score evaluated the search?",
        meaning=(
            "Candidate selection ranks model recipes on development evidence. A final score estimates performance after selection has stopped. They measure different parts of the workflow.",
            "For nested cross-validation, repeat the inner search inside each outer fit and evaluate its winner on that fold's outer validation rows. The outer mean describes the procedure, not necessarily one fixed recipe.",
        ),
        case=WorkedCase(
            "The winner's inner score is higher than the outer estimate",
            "An inner search reaches 0.86 for the winner. Three independent outer fold assessments of the repeated search procedure are 0.78, 0.74 and 0.76.",
            ("Evidence", "Scores", "Use"),
            (
                ("Best inner score", "0.86", "Choose a candidate inside its fold"),
                (
                    "Outer folds",
                    "0.78, 0.74, 0.76",
                    "Estimate performance of the selection procedure",
                ),
                ("Final Session test", "Awaiting locked winner", "Independent final assessment"),
            ),
            "The outer mean is 0.76. The inner value served selection and should not be described as an independent estimate for the chosen procedure.",
        ),
        walkthrough=(
            (
                "Choose a development selection protocol",
                "Use training CV or a permitted validation partition. For nested evaluation, rerun that selection within each outer fit.",
            ),
            (
                "Compute the independent outer mean",
                "Average the three outer scores. Each used an outer assessment set that did not choose that fold's winner.",
            ),
            (
                "Lock the final procedure",
                "Refit on permitted training data and evaluate the final chosen result once on the separate Session test.",
            ),
        ),
        why=(
            "Comparing many recipes selects partly on noise. Reporting the largest development score as final performance can overstate what future data will show.",
            "Nested evaluation gives evidence about how reliably the selection procedure will work on comparable unseen records.",
        ),
        read=(
            (
                "Read the reported score name and origin",
                "Distinguish validation, inner-fold, outer-fold and final test evidence.",
            ),
            (
                "Read the selection budget and variation",
                "Inspect trial count, failures and fold-to-fold differences before announcing a gain.",
            ),
        ),
        technical=(
            "BuildML exposes CV, nested and validation selection modes for supported paths. Outer folds in a nested evaluation each perform their own candidate selection.",
            "An outer evaluation is not a licence to tune repeatedly against the same outer results. Reserve an independent test for decisions that use the outer evidence.",
        ),
        adapt=(
            (
                "Use splits that match future inference",
                "Preserve group or time boundaries inside inner and outer choices where dependence matters.",
            ),
            (
                "Keep selection outputs separately labelled",
                "Record the selected metric, search configuration and evidence for the final confirmation.",
            ),
        ),
        pitfalls=(
            (
                "Calling the largest inner score the final test result",
                "Name its role and present independent evaluation separately.",
            ),
            (
                "Retuning after viewing the final test",
                "Treat that test as development evidence once it influences the next decision.",
            ),
        ),
        exercise=(
            "Is the outer mean the score of exactly one fixed family and recipe?",
            "Not necessarily. The search may select different recipes in the outer fits. The mean describes the repeated selection procedure.",
        ),
        python=(
            "Compute the outer estimate and keep the inner value separate.",
            """from statistics import mean

inner = .86
outer = [.78, .74, .76]
print(f"Inner selection score: {inner:.2f}")
print(f"Outer procedure estimate: {mean(outer):.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Average outer assessment",
                    "Zero point seven eight plus zero point seven four plus zero point seven six, divided by three, equals zero point seven six.",
                    fraction(row("0.78", "+", "0.74", "+", "0.76"), "3"),
                    "=",
                    "0.76",
                ),
            ),
        ),
    ),
    "automl-industry-backends": reviewed_lesson(
        question="Can two AutoML backends be evaluated fairly when they search differently?",
        meaning=(
            "Native AutoML can search specified preprocessing recipes and estimator families. Optional backends may choose models and preprocessing internally under their own interfaces.",
            "Compare complete workflows under a shared evaluation, rather than equating their internal trial counts or leaderboards. Record time, hardware and supported selection modes.",
        ),
        case=WorkedCase(
            "The higher development score uses a different evaluation regime",
            "A team gives two candidates 60 seconds each. A native search reports development score 0.81 from its configured folds. An adapter reports 0.84 under its internal selection. The frozen models score 0.79 and 0.78 on the same independent test.",
            ("Workflow", "Own development score", "Shared test score"),
            (("Native search", "0.81", "0.79"), ("Optional adapter", "0.84", "0.78")),
            "The internal values are not directly comparable. The matched test comparison reverses the order, and a difference of one point needs uncertainty and resource context.",
        ),
        walkthrough=(
            (
                "Specify the shared evaluation",
                "Use the same held-out rows, metric and label definitions for both frozen results.",
            ),
            (
                "Record differences in search",
                "Keep time and environment details and check what each backend actually fitted. Do not assume it followed the same inner split.",
            ),
            (
                "Read the matched result",
                "Compare 0.79 and 0.78 across the independent cases, and report support and variation.",
            ),
        ),
        why=(
            "Internal search scores can differ because of different featurization, validation arrangements or limits.",
            "A shared final comparison lets the team choose an operational workflow with both performance and resource evidence.",
        ),
        read=(
            (
                "Read the actual backend, search and limits",
                "Check adapter availability, preprocessing, time budget and supported selection modes.",
            ),
            (
                "Read concurrency and artifact requirements",
                "Record fit cost and whether the selected dependencies, feature contract and runtime are practical for replay.",
            ),
        ),
        technical=(
            "BuildML can delegate to FLAML or AutoGluon when the relevant extras are available. Those backends can use their own recipe handling. Optuna-related paths control trials differently.",
            "An optional backend's reported internal score has its own evaluation context. Confirm numerical and leakage claims using the same outer information boundary.",
        ),
        adapt=(
            (
                "Choose a fair compute comparison",
                "Set comparable time and hardware and document limits on evaluation and recipe choice.",
            ),
            (
                "Check model portability",
                "Verify the saved artifact and inference path under the expected environment before relying on an optional backend.",
            ),
        ),
        pitfalls=(
            (
                "Selecting by two unlike leaderboard metrics",
                "Compare both fitted candidates on the same independent metric and population.",
            ),
            (
                "Assuming requested capabilities ran",
                "Check the backend disclosures, optional dependency and selection mode.",
            ),
        ),
        exercise=(
            "If one backend cannot run the intended nested procedure, what can you still compare?",
            "Compare frozen models on a shared external holdout. Disclose the different search procedures and keep the test outside both.",
        ),
        python=(
            "Order the two candidates by the shared test result.",
            """test = {"Native": .79, "Adapter": .78}
print("Shared test order:", sorted(test, key=test.get, reverse=True))
print(f"Observed gap: {test['Native'] - test['Adapter']:.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Matched test score difference",
                    "Zero point seven nine minus zero point seven eight equals zero point zero one.",
                    "0.79",
                    "−",
                    "0.78",
                    "=",
                    "0.01",
                ),
            ),
        ),
    ),
    "automl-bundle-boundary": reviewed_lesson(
        question="What inputs does the selected estimator need after restore?",
        meaning=(
            "An AutoML bundle retains the selected plan and fitted estimator along with its feature contract and search disclosures. The selected estimator can already include the recipe fitted during search.",
            "A Session checkpoint preserves workflow data and split history. Keep the artifacts needed to restore estimation and to reproduce training as separate parts of the handoff.",
        ),
        case=WorkedCase(
            "The replay tests the selected model using its raw feature contract",
            "A native recipe learns to scale a numeric feature before logistic regression. The fitting Session saves the selected bundle, then a fresh Session scores the same raw held-out cases.",
            ("Input to the replay", "What happens"),
            (
                ("Original raw feature", "The fitted recipe transforms it as at original scoring"),
                ("Manually scaled feature", "The fitted recipe can transform it again"),
            ),
            "Use raw features with the fitted recipe expected by the restored estimator. Verify that the predicted labels and order match before sharing the bundle.",
        ),
        walkthrough=(
            (
                "Inspect what the exported estimator includes",
                "Read the chosen family, recipe and feature column list.",
            ),
            (
                "Prepare the fixed input at the right boundary",
                "Pass original raw data when the fitted candidate owns the learned transforms.",
            ),
            (
                "Compare restore output by row",
                "Use the same prepared Session or accepted inference path. Check classes and feature order when differences appear.",
            ),
        ),
        why=(
            "An exported estimator can produce plausible but incorrect outputs if callers feed it already processed data.",
            "An acceptance replay helps establish that the fitted winner and its preparation survived handoff.",
        ),
        read=(
            (
                "Read artifact type and contract",
                "Check whether the bundle includes the selected estimator, fitted recipe and classification metadata.",
            ),
            (
                "Read input provenance and intended consumer",
                "Match raw versus processed inputs and avoid comparing predictions produced by different integration paths.",
            ),
        ),
        technical=(
            "The AutoML artifact captures its selected plan and supporting metadata. Restore compatible Session-scoped transforms separately if the workflow uses them outside the fitted estimator.",
            "Only load serialized estimators from a trusted source. Record dependency versions and choose tolerances for the expected outputs.",
        ),
        adapt=(
            (
                "Provide a small acceptance frame",
                "Pick raw records and expected outputs representing common features, missing values or other relevant edge cases.",
            ),
            (
                "Record the fit and serving entry points",
                "Document which artifact restores the selected recipe and which retains the Session workflow.",
            ),
        ),
        pitfalls=(
            (
                "Applying transformations twice",
                "Feed the fitted estimator the representation it was designed to receive.",
            ),
            (
                "Testing only that the artifact loads",
                "Exercise the actual prediction path on the fixed frame.",
            ),
        ),
        exercise=(
            "If predictions do not match after you manually scaled every value, what should you check first?",
            "Check whether the loaded estimator already performs that scaling. Replay the original raw inputs before investigating other changes.",
        ),
        python=(
            "Save and restore a small selected AutoML model and replay test predictions.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session
from buildml.preprocess.fold import PreprocessRecipe

frame = pd.DataFrame({"x": list(range(40)), "target": [0] * 20 + [1] * 20})
def prepared():
    s = Session.ingest(frame).set_roles({"x": "feature", "target": "target"})
    return s.split(test_size=.25, random_state=0, stratify=True)

s = prepared()
s.automl.run(method="grid", selection="cv", families=("logistic",), n_trials=2,
             cv=2, include_recipe_search=False,
             preprocess=PreprocessRecipe(impute="median", scale="standard"), random_state=0)
before = s.predict(partition="test")
with TemporaryDirectory() as directory:
    path = s.automl.save_bundle(Path(directory) / "winner")
    restored = prepared().automl.load_bundle(path, trusted=True)
    print("Same selected predictions:", before.equals(restored.predict(partition="test")))
    print("Held-out rows:", len(before))""",
        ),
    ),
}
