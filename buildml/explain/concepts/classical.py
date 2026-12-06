# ruff: noqa: E501
"""Classical concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

CLASSICAL_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="column-roles",
            title="Column roles",
            summary="Roles label how each column participates in modeling, not what its dtype happens to be.",
            definition=(
                "A column role tells BuildML how to use that column. Features go into the model, "
                "targets carry the outcomes, and group and time roles help define splits. "
                "Identifiers, weights, and ignored columns can carry useful workflow information "
                "without becoming features."
            ),
            intuition=(
                "Think of roles as sticky notes on spreadsheet headers. An integer customer id looks "
                "numeric, but treating it as a feature teaches the model account numbers instead of "
                "behavior. Roles separate meaning from storage type."
            ),
            formal_idea=(
                "Let the table columns be C. A role map r: C → {feature, target, id, group, time, "
                "weight, ignore} defines the modeling contract: predictors X come from feature columns, "
                "labels y from target columns, and id/group/time/weight/ignore columns follow their own "
                "rules for splitting, sampling, and scoring."
            ),
            why_it_matters=(
                "Wrong roles silently leak identifiers or drop the true predictors from the fit matrix.",
                "Downstream defaults (impute, encode, scale, EDA plots) usually key off feature and target roles.",
                "Group and time roles change which split designs are valid when rows are not exchangeable.",
                "Ignoring a column is safer than deleting it when you still need it for audit or joins.",
            ),
            how_buildml_uses=(
                "Session.set_roles(...) stores roles on the dataset; Session.ingest may infer provisional roles.",
                "Transform and model helpers select feature columns by role rather than by dtype alone.",
                "EDA Teaching Studio and explain() surfaces warn when target or feature roles look incomplete.",
                "Checkpoint bundles persist roles so reattach restores the same modeling contract.",
            ),
            interpretation_rules=(
                "Treat inferred roles as a draft: confirm every target, id, and ignore assignment before split.",
                "A high-cardinality integer labeled feature is a review flag for accidental id use.",
                "Multiple target roles imply a multitarget or mislabeled setup:resolve before fitting.",
                "Weight roles affect training emphasis; verify they are not post-outcome quantities.",
            ),
            assumptions=(
                "Role labels match the intended prediction task and data-collection timing.",
                "Feature roles exclude values unavailable at score time in the deployment setting.",
                "Group/time roles, when set, reflect true dependence structure among rows.",
            ),
            failure_modes=(
                "Identifier or future-looking columns left as features create optimistic metrics.",
                "Missing target role blocks supervised fit and confuses diagnostic labeling.",
                "Dtype-based guesses promote postal codes or enums into continuous features.",
            ),
            anti_patterns=(
                "Choosing features solely because columns are numeric.",
                "Dropping ids instead of assigning an id/ignore role when you still need them later.",
                "Changing roles after comparing models without re-running the full train-fit path.",
            ),
            worked_example_pattern=(
                "Build a model to predict late deliveries. Mark the late flag as the target, "
                "courier as a group if you split by courier, and delivery ID as an identifier.",
                "An actual arrival time would almost reveal the target and is known too late for "
                "this prediction. Set it to ignore and inspect the feature list before fitting.",
                "Check that each remaining feature is available when you make the prediction. "
                "Keep fields needed for evaluation even when they stay outside the model.",
            ),
            related_concepts=("leakage-boundary", "feature-schema", "data-splitting"),
        ),
        _note(
            key="leakage-boundary",
            title="Train-only learning",
            summary="Any statistic, vocabulary, or model parameter must be learned from training rows only.",
            definition=(
                "Fit imputers, encoders, scalers, and models on training rows. Then use the "
                "fitted settings to transform and score held-out rows. In cross-validation, "
                "fit those steps again using the training rows for each fold."
            ),
            intuition=(
                "Imagine studying for a quiz using the answer key of the quiz itself. Filling missing ages "
                "with the median of train+test, or encoding categories seen only in test, gives the model "
                "peeking rights that disappear in production."
            ),
            formal_idea=(
                "Partition rows into train / validation / test. For any learner L that maps data to "
                "parameters θ, compute θ = L(train) and apply the fixed map f_θ to validation and test. "
                "Using L(train ∪ eval) or selecting models on test moves information across the boundary."
            ),
            why_it_matters=(
                "Leakage inflates holdout scores and produces models that fail on truly unseen traffic.",
                "Preprocessing leakage is as damaging as label leakage and harder to notice in notebooks.",
                "Fair model comparison requires the same freeze point for every candidate pipeline.",
            ),
            how_buildml_uses=(
                "Session.assert_can_fit and split-aware transforms expect a split before train-fitted steps.",
                "Impute, encode, scale, and resample learn from the train partition and apply outward.",
                "Explain catalog notes and Concept Academy call out leakage risks per operation.",
                "Checkpoints store split membership so resumed work does not silently rejoin partitions.",
            ),
            interpretation_rules=(
                "If a transform was fit on all rows, treat subsequent validation/test scores as contaminated.",
                "Unknown categories or new missingness at score time are expected; they are not a license to refit on test.",
                "Nested or repeated validation choices that touch test make test a tuning set.",
            ),
            assumptions=(
                "Partition membership is defined before fitting reusable transformers.",
                "Score-time inputs follow the same availability constraints as training features.",
                "No post-outcome fields remain in the feature matrix.",
            ),
            failure_modes=(
                "Global median/mode/scale computed before splitting.",
                "Feature selection or PCA fit on the full table, then evaluated on a subset.",
                "Threshold or hyperparameter search finalized on the test partition.",
            ),
            anti_patterns=(
                "Cleaning the whole CSV, then calling train_test_split as a last step.",
                "Refitting encoders after seeing test errors to 'fix' unknown labels.",
                "Using test metrics to pick which leakage-prone columns to keep.",
            ),
            worked_example_pattern=(
                "Suppose the training ages are 20 and 40. Fit a mean imputer on those rows and "
                "use 30 to fill missing ages in both partitions.",
                "Including a test age of 80 would change the fill value to about 46.7. A row held "
                "out for scoring has now influenced a transformation used by the model.",
                "Split before fitting preprocessing. Inside cross-validation, fit the imputer "
                "again using each fold's training rows.",
            ),
            related_concepts=("data-splitting", "evaluation-partitions", "encoding-imputation-scaling"),
        ),
        _note(
            key="data-splitting",
            title="Partition design",
            summary="A split assigns each row a membership that controls what may train, guide, and assess the model.",
            definition=(
                "A split puts each row in one partition. Fit on the training partition, make "
                "choices on validation, and use test for the final evaluation. Choose random, "
                "stratified, grouped, or time-ordered splitting to match how new data arrives."
            ),
            intuition=(
                "Splitting is not shuffling for luck; it is deciding which rows are allowed to teach the "
                "recipe and which rows only taste it. Related rows (same customer, same day) that land in "
                "both sides make the taste test too easy."
            ),
            formal_idea=(
                "A row can belong to at most one of train, validation, and test. Use a random "
                "split for exchangeable rows or stratify to keep class proportions close "
                "after rounding. A group split keeps rows from the same entity together. "
                "A time split puts evaluation after training."
            ),
            why_it_matters=(
                "A holdout is useful when it reflects how the model will encounter new data.",
                "Unstable splits make model rankings jitter across seeds without any real improvement.",
                "Grouped or time-ordered data needs non-random splits or metrics become misleadingly high.",
            ),
            how_buildml_uses=(
                "Session.split(...) records membership on the dataset for later train-fitted operations.",
                "Session.group_split(...) and Session.time_split(...) provide first-class entity and clock partitions.",
                "Stratify options stabilize class balance when a target role is set and classes allow it.",
                "Checkpoint bundles persist split plans so mid-loop resume keeps the same partitions.",
                "EDA Teaching Studio and diagnostics should be read with the active partition in mind.",
            ),
            interpretation_rules=(
                "Random-split metrics assume rows are exchangeable; reject that reading for panels or time series.",
                "Stratification fixes marginal class rates, not duplicate-row or entity leakage.",
                "Keep the same membership when comparing preprocessors and estimators.",
                "With few positive labels, large changes in precision or recall can come from a "
                "handful of rows. Compare error counts alongside the rates.",
            ),
            assumptions=(
                "The sampling design matches how new data will arrive (i.i.d., by group, or over time).",
                "Labels and features in holdouts follow the same measurement process as training.",
                "No row copies of the same entity straddle train and evaluation unintentionally.",
            ),
            failure_modes=(
                "Customer or event ids split across train and test inflate scores.",
                "Future rows placed in train and past rows in test reverse time.",
                "Re-splitting between experiments invalidates prior comparisons.",
            ),
            anti_patterns=(
                "Picking the seed that yields the nicest test score.",
                "Using a random split on strongly time-ordered logs without a time holdout.",
                "Stratifying on a column that is not the modeling target and calling it 'balanced'.",
            ),
            worked_example_pattern=(
                "You have five visits per patient and want to predict for new patients. Assign "
                "patient ID as the group and split whole patients across partitions.",
                "With a random row split the same patient can appear in train and test. A grouped "
                "split measures performance on patients the model has never seen.",
                "Check the overlap of patient IDs across partitions. For a forecast of future "
                "visits from known patients, also consider a time-based split.",
            ),
            related_concepts=("leakage-boundary", "evaluation-partitions", "dataset-drift", "cross-validation"),
        ),
        _note(
            key="evaluation-partitions",
            title="Validation and test use",
            summary="Validation supports iterative choices; test estimates performance after those choices are locked.",
            definition=(
                "Evaluation partitions are holdout sets with different jobs: validation (or cross-validation "
                "folds) guide thresholds, features, and model choices; a final test set estimates risk after "
                "those choices stop changing."
            ),
            intuition=(
                "Validation is the practice exam you may retake after changing study methods. Test is the "
                "one sitting you report. If you keep rewriting the exam based on the official score, you no "
                "longer have an independent grade."
            ),
            formal_idea=(
                "Let C be a choice set (models, thresholds, features). Selection uses scores on validation "
                "partitions; the reported generalization estimate uses a test partition that did not enter "
                "argmax_C. Reusing test for selection biases the reported score upward in expectation."
            ),
            why_it_matters=(
                "Partition misuse is a common source of overconfident launch decisions.",
                "Train-versus-holdout gaps diagnose variance, shift, and overfitting better than a single number.",
                "Stakeholders need the partition name beside every metric to interpret it.",
            ),
            how_buildml_uses=(
                "Session metrics and diagnostic helpers accept or imply a partition name in results.",
                "Model comparison workflows expect the same holdout definition across candidates.",
                "Explain after-operation notes remind you which partition a score came from.",
                "Checkpoints preserve membership so validation and test do not quietly remix.",
            ),
            interpretation_rules=(
                "Always read a score with its partition tag (train / validation / test).",
                "A large train–validation gap is a review flag for overfitting, leakage, or split mismatch.",
                "If test was used to pick the winner, treat the test score as optimistic.",
                "Small-n holdouts: wide uncertainty:prefer ranges or repeats over single-point bravado.",
            ),
            assumptions=(
                "Validation and test are disjoint from each other and from training rows used to fit.",
                "The metric matches the decision costs you care about.",
                "Holdout collection process matches the intended deployment population.",
            ),
            failure_modes=(
                "Tuning threshold, features, and model family on the test set.",
                "Reporting train accuracy as if it were generalization.",
                "Comparing models evaluated on different membership definitions.",
            ),
            anti_patterns=(
                "Calling the only holdout 'test' while repeatedly selecting on it.",
                "Peeking at test early 'just to check', then continuing to iterate.",
                "Averaging train and test scores into one vanity number.",
            ),
            worked_example_pattern=(
                "Fit two models on train and compare their cutoffs on validation. Write down the "
                "model, threshold, and metric before scoring test.",
                "An accuracy increase found while repeatedly changing settings on validation "
                "measures the selection process. The test score uses rows kept out of those "
                "choices.",
                "If a test result leads to another model change, reserve fresh data for the final "
                "estimate.",
            ),
            related_concepts=("data-splitting", "model-selection", "overfitting"),
        ),
        _note(
            key="feature-schema",
            title="Feature schema stability",
            summary="Training and scoring must share the same feature names, meanings, and encodings.",
            definition=(
                "A feature schema is the contract of column names, dtypes/roles, and post-transform layout "
                "that an estimator expects. Stability means score-time inputs can be mapped into that same "
                "layout without silent renames, drops, or encoding drift."
            ),
            intuition=(
                "The model learned to read a form with fixed blanks. If production sends renamed fields, "
                "reordered one-hots, or a new category policy, you are grading answers written on a different form."
            ),
            formal_idea=(
                "An estimator implements a map f: X → ŷ where X lives in a coordinate system defined by "
                "feature names (and encoding columns). Any transform that changes that coordinate system "
                "between fit and score breaks f unless the same fitted pipeline rebuilds X identically."
            ),
            why_it_matters=(
                "Schema drift causes hard failures or, worse, quiet misaligned columns.",
                "Fair experiments require identical feature contracts across candidates.",
                "Production monitoring needs a baseline schema to detect broken joins and renames.",
            ),
            how_buildml_uses=(
                "Roles plus train-fitted encode/impute/scale define the practical feature contract.",
                "Checkpoint reattach validates data-state compatibility; renamed semantics still need human review.",
                "Model bundles should travel with the fitted preprocessing that created their columns.",
                "EDA Teaching Studio profiles columns by name so schema surprises surface early.",
            ),
            interpretation_rules=(
                "After encoding, count and name of model-input columns should match the fit-time layout.",
                "A successful load does not prove two columns with the same name mean the same thing.",
                "New categories or missing columns at score time need an explicit policy, not ad-hoc fixes.",
            ),
            assumptions=(
                "Column names used at fit still identify the same measurements at score time.",
                "Fitted preprocessing is applied before the estimator in the same order.",
                "Dropped or ignored columns remain excluded consistently.",
            ),
            failure_modes=(
                "One-hot column sets differ between train and score because categories changed.",
                "Manual column drops after fit without updating the persisted pipeline.",
                "Joining an extra field that shifts positions in a nameless array pipeline.",
            ),
            anti_patterns=(
                "Fitting on a notebook DataFrame slice and scoring a differently cleaned export.",
                "Relying on column position instead of name through preprocessing.",
                "Treating checkpoint success as proof of semantic equivalence after renames.",
            ),
            worked_example_pattern=(
                "A pipeline learns one-hot columns for red and blue during training. At score "
                "time a record contains green and an input column arrives in a different order.",
                "The stored vocabulary and unknown-level policy determine what green maps to. The "
                "transformed matrix still needs the same columns the estimator saw in training.",
                "Run a small score-time check with an unseen category and compare the transformed "
                "names, types, and order with the fitted feature list.",
            ),
            related_concepts=("categorical-encoding", "checkpoint-integrity", "column-roles"),
        ),
        _note(
            key="missing-data",
            title="Missing-data treatment",
            summary="Imputation fills gaps with a train-learned rule; it does not prove missingness is harmless.",
            definition=(
                "Missing-data handling decides which rows or values to keep and how to represent "
                "missing measurements. Choose between dropping rows, filling values, and using an "
                "estimator that handles missing values based on why the values are missing and "
                "what will be available at scoring time."
            ),
            intuition=(
                "A blank cell is information about the measurement process, not just an inconvenience. "
                "Filling age with the training median makes the matrix complete, but if 'age missing' "
                "marks rushed applications, you may want an indicator as well."
            ),
            formal_idea=(
                "For feature j, imputation learns a fill rule g_j from training observations where j is "
                "observed (e.g. median, mode) and applies g_j at transform time. This targets MCAR/MAR-style "
                "convenience under strong assumptions; MNAR structure can remain in residuals and indicators."
            ),
            why_it_matters=(
                "Many estimators reject nulls; the fill rule becomes part of the model.",
                "Train-only imputation prevents holdout means from leaking into features.",
                "Missingness patterns can shift between train and production and degrade quality.",
            ),
            how_buildml_uses=(
                "Session.impute(...) fits strategies on train feature columns and applies them outward.",
                "EDA Teaching Studio reports missing rates to prioritize which columns need a policy.",
                "Roles decide which columns are imputed as features versus left as id/ignore.",
                "Explain notes stress that imputation is a representation choice, not a causal fix.",
            ),
            interpretation_rules=(
                "Missing rate > ~20–30% in a key feature is a review flag for drop, indicator, or domain fix.",
                "Median fills suit skewed numerics; mean fills are more pullable by tails.",
                "Most-frequent category fill can erase rare-but-important levels:inspect value counts.",
                "If missingness correlates with the target, treat that as association to investigate, not proof of mechanism.",
            ),
            assumptions=(
                "The chosen mechanism assumption is plausible for each column.",
                "Score-time missingness resembles the patterns seen in training.",
                "Sentinel values (e.g. -999) are converted to true nulls before imputation.",
            ),
            failure_modes=(
                "Fitting impute statistics on all rows before splitting.",
                "Imputing identifiers or leakage-prone fields that should be ignored.",
                "Silent sentinel values treated as real magnitudes.",
            ),
            anti_patterns=(
                "Dropping every row with any null without checking which columns drive the loss.",
                "Imputing first, then discovering the column is mostly empty noise.",
                "Using target-aware fills that peek at labels for feature columns.",
            ),
            worked_example_pattern=(
                "A temperature sensor sometimes stops recording when equipment overheats. "
                "Summarize missing counts by time and machine before choosing an imputer.",
                "A train median fills gaps with a typical value. That can hide the outage signal "
                "when missingness is tied to high temperatures.",
                "Compare a median fill with a missing indicator or native missing-value handling "
                "on validation rows that include outages.",
            ),
            related_concepts=("leakage-boundary", "encoding-imputation-scaling", "diagnostic-uncertainty"),
        ),
        _note(
            key="categorical-encoding",
            title="Categorical encoding",
            summary="Encoding maps category labels into numeric columns an estimator can consume.",
            definition=(
                "Categorical encoding maps labels to numbers or indicator columns. Learn the "
                "mapping from the training vocabulary and choose how to represent unseen labels "
                "at scoring time."
            ),
            intuition=(
                "Models that expect numbers cannot read the word 'red'. One-hot gives separate switches "
                "per color; ordinal numbering invents an order (red < blue) that only makes sense if that "
                "order is real in the domain."
            ),
            formal_idea=(
                "Given training level set V_j for column j, one-hot builds indicators 1[x=v] for v in V_j "
                "(often dropping one level for linear models). Ordinal encoding assigns a rank map "
                "π: V_j → ℤ. Unseen levels at score time require a declared handling (error, ignore, other)."
            ),
            why_it_matters=(
                "Encoding choice changes dimensionality, collinearity, and what distance-based models see.",
                "High-cardinality one-hots can dominate memory and dilute signal.",
                "Unknown levels in production are inevitable; policy must be fixed before deploy.",
            ),
            how_buildml_uses=(
                "Session.encode(...) learns vocabularies on train feature columns and transforms other partitions.",
                "Feature schema after encoding becomes the estimator input contract.",
                "EDA cardinality/entropy views help decide one-hot versus alternatives before encode.",
                "Leakage-boundary teaching stresses never refitting vocabularies on test to hide unknowns.",
            ),
            interpretation_rules=(
                "Cardinality in the hundreds+ is a review flag for one-hot width and rare-level noise.",
                "Ordinal encoding without a domain order is a review flag for false metric structure.",
                "A spike of 'unknown' at score time signals vocabulary shift or data-quality change.",
            ),
            assumptions=(
                "Level labels are consistently spelled and cased across partitions.",
                "Chosen encoding matches estimator family (trees tolerate ordinal codes better than linear models).",
                "Rare levels are stable enough to estimate or are deliberately pooled.",
            ),
            failure_modes=(
                "Fitting the encoder on all rows so rare test-only levels appear during training.",
                "One-hot exploding after free-text fields were mistaken for low-cardinality categories.",
                "Different unknown policies between offline eval and online serving.",
            ),
            anti_patterns=(
                "Label-encoding unordered cities and feeding them to a linear model as magnitudes.",
                "Target encoding without nested leakage control.",
                "Dropping unknowns at score time only when they hurt the reported metric.",
            ),
            worked_example_pattern=(
                "Train on color labels red and blue, then encode a held-out green row with the "
                "fitted one-hot mapping.",
                "Red and blue retain their training columns. The unknown-level policy determines "
                "whether green gives zeros, uses a reserved column, or raises.",
                "Choose and test the policy before deployment. Check that its representation "
                "matches what the model sees for infrequent known colors.",
            ),
            related_concepts=("feature-schema", "leakage-boundary", "encoding-imputation-scaling"),
        ),
        _note(
            key="feature-scaling",
            title="Feature scaling",
            summary="Scaling rewrites numeric units; it adds no new information and must be train-fitted.",
            definition=(
                "Scaling changes the units of numeric features so a model can compare their "
                "magnitudes. Standardization, min–max scaling, and robust scaling learn their "
                "parameters from training rows."
            ),
            intuition=(
                "Measuring height in millimeters and income in dollars makes 'distance' meaningless. "
                "Scaling puts columns on comparable footings. Trees that split on thresholds mostly shrug; "
                "penalized linear models and k-NN do not."
            ),
            formal_idea=(
                "Standard scaling uses train estimates μ̂_j, σ̂_j and maps x ↦ (x − μ̂_j)/σ̂_j. Min–max uses "
                "train min/max. Because parameters are estimated, fitting them on evaluation rows leaks "
                "distributional information across the leakage boundary."
            ),
            why_it_matters=(
                "Unscaled inputs can let one column dominate regularization or distance geometry.",
                "Scaling interacts with imputation order and outlier handling.",
                "Unnecessary scaling adds moving parts without helping tree-only pipelines.",
            ),
            how_buildml_uses=(
                "Session.scale(...) fits scalers on train numeric features and applies the frozen map outward.",
                "Session.apply_preprocess_plans(...) replays a restored ScalePlan at score time without refitting.",
                "PCA and many linear baselines assume scaled inputs; Teaching Studio calls this out.",
                "Engine choice does not change the statistical need to freeze scale parameters on train.",
                "Pipeline order is typically impute → encode → scale before model fit.",
                "Soft materialization gates warn near 250 MiB; hard gates refuse when configured via "
                "hard_limit_bytes or BUILDML_MATERIALIZATION_HARD_LIMIT_BYTES.",
            ),
            interpretation_rules=(
                "After standard scaling, train means near 0 and variances near 1 are sanity checks:not proof of Gaussianity.",
                "Min–max to [0, 1] on heavy-tailed data can crush typical values:review outlier influence.",
                "If only tree models are compared, treat scaling as optional unless downstream steps need it.",
                "Treat soft materialization warnings as scale signals; configure a hard limit when copies must refuse.",
            ),
            assumptions=(
                "Numeric columns are true quantities, not ids mislabeled as features.",
                "Train range/variance estimates are stable enough for the chosen scaler.",
                "Score-time units match training units (no silent currency or scale changes).",
            ),
            failure_modes=(
                "Scaling before split using global mean and variance.",
                "Scaling one-hot columns unnecessarily and obscuring interpretability.",
                "Applying a scaler fit on a different feature set than the model expects.",
            ),
            anti_patterns=(
                "Scaling as a ritual before every model regardless of family.",
                "Winsorizing or clipping using test quantiles.",
                "Comparing scaled and unscaled models without keeping the rest of the pipeline fixed.",
            ),
            worked_example_pattern=(
                "A distance model sees values measured in dollars and metres. A difference of 100 "
                "dollars can dominate a difference of 2 metres in unscaled Euclidean distance.",
                "Fitting a scaler on training rows makes differences comparable in units of "
                "training spread. A held-out value 2 training standard deviations above the mean "
                "maps to 2 under standardization.",
                "Keep the same scaler for scoring and compare validation results with and without "
                "scaling, especially when outliers affect the spread.",
            ),
            related_concepts=("leakage-boundary", "principal-components", "encoding-imputation-scaling"),
        ),
        _note(
            key="class-imbalance",
            title="Class imbalance",
            summary="Unequal class frequencies change what accuracy and default thresholds can tell you.",
            definition=(
                "Class imbalance is a large disparity in label frequencies. It affects prior odds, metric "
                "interpretation, sampling strategies, and the mapping from predicted probabilities to decisions."
            ),
            intuition=(
                "If 95% of rows are negative, a model that always says negative scores 95% accuracy while "
                "finding zero positives. Imbalance does not forbid learning; it forbids lazy metrics and "
                "unexamined 0.5 thresholds."
            ),
            formal_idea=(
                "Let π = P(Y=1). When π is small, accuracy and ROC can look strong while precision at useful "
                "recall stays poor. Resampling changes the training distribution to π'; probability "
                "outputs and thresholds may need recalibration against the original π."
            ),
            why_it_matters=(
                "Metric choice must reflect false-positive versus false-negative costs under prevalence π.",
                "Resampling alters training balance but must not rewrite validation/test prevalence.",
                "Threshold and calibration work often matter more than exotic samplers.",
            ),
            how_buildml_uses=(
                "Session.resample(...) adjusts training rows after split; holdouts keep natural prevalence.",
                "Stratified splits help keep class rates stable across partitions when feasible.",
                "Diagnostics and Teaching Studio emphasize precision–recall thinking for rare positives.",
                "Class-weight and threshold tools are alternatives surfaced alongside sampling.",
            ),
            interpretation_rules=(
                "Prevalence under ~5–10% is a review flag to prefer PR curves over accuracy headlines.",
                "After oversampling train, judge models on unsamples validation/test.",
                "A probability of 0.5 is not 'balanced risk' when π is tiny:set thresholds from costs.",
            ),
            assumptions=(
                "Label definitions are stable; imbalance is not an artifact of labeling backlog.",
                "Deployment prevalence is close to the evaluation partition's prevalence.",
                "Positive class is correctly identified in the target role.",
            ),
            failure_modes=(
                "Resampling before splitting so duplicates leak across partitions.",
                "Reporting accuracy alone on a 99:1 problem.",
                "Synthetic minority oversampling with leakage-prone neighbors across entities.",
            ),
            anti_patterns=(
                "Oversampling the whole dataset, then splitting.",
                "Tuning for ROC AUC while the product needs precision at fixed recall.",
                "Forcing 50/50 training balance without recalibrating decisions to real prevalence.",
            ),
            worked_example_pattern=(
                "Twenty of 1,000 alerts are real faults. A classifier that says normal for every "
                "row is correct on 980 rows.",
                "Its accuracy is 98% and its recall for faults is zero. A useful comparison also "
                "needs the false alarms and positives found at the chosen threshold.",
                "Keep the holdout prevalence intact. If you resample, do it on train and compare "
                "precision, recall, and review volume on validation.",
            ),
            related_concepts=("thresholds", "evaluation-partitions", "probability-calibration", "baselines"),
        ),
        _note(
            key="model-selection",
            title="Model comparison",
            summary="Compare candidate models using a shared metric and evaluation design.",
            definition=(
                "Model selection compares candidate estimators (and often pipelines) under a fixed data "
                "partitioning protocol and metric, then chooses a candidate for deployment or further testing "
                "while recording uncertainty and non-score constraints."
            ),
            intuition=(
                "Leaderboards answer 'who won this race on this track with these rules?' They do not answer "
                "'who wins every future race.' A slightly lower score with stable errors and simpler ops can "
                "be the better ship."
            ),
            formal_idea=(
                "Given candidates {f_m} and a scoring rule S on a validation design D, selection returns "
                "m* ≈ argmax S(f_m, D). The reported test score of f_{m*} is optimistically biased if D "
                "included the test partition or if many m were mined without accounting for multiplicity."
            ),
            why_it_matters=(
                "Inconsistent splits or transforms make rankings non-comparable.",
                "Metric mismatch to business costs selects the wrong winner.",
                "Complexity, latency, and monitoring load can outweigh small S gains.",
            ),
            how_buildml_uses=(
                "Session.cv_score, grid_search, randomized_search, optuna_search, and "
                "evolutionary_search rank candidates on train-fold CV only.",
                "Session.compare_models ranks on a single holdout partition under shared transforms.",
                "Explain and diagnostics attach partition-tagged metrics for comparison.",
                "Baselines are first-class so 'better than nothing' is visible.",
            ),
            interpretation_rules=(
                "Require identical partitions and preprocessing before trusting a rank order.",
                "Prefer mean±std across folds for selection; treat gaps within fold std as fragile.",
                "Inspect failure slices and calibration, not only the headline score.",
                "If many models were tried, expect selection bias on the validation winner.",
            ),
            assumptions=(
                "The metric approximates decision value under deployment costs.",
                "Candidates were evaluated under the same leakage-safe protocol.",
                "Validation sample size supports distinguishing meaningful gaps.",
            ),
            failure_modes=(
                "Picking the model with best test score after unrestricted peeking.",
                "Changing feature recipes per model without documenting the apples-to-oranges gap.",
                "Ignoring variance: crowning a winner from one noisy fold.",
            ),
            anti_patterns=(
                "Automating selection solely on accuracy for imbalanced tasks.",
                "Equating 'more complex model' with 'better engineering'.",
                "Discarding the baseline because it is not fashionable.",
            ),
            worked_example_pattern=(
                "Compare a linear predictor and a tree using the same grouped folds, "
                "preprocessing protocol, and balanced accuracy. Record latency as well as score.",
                "A small average advantage may occur on just one fold. A slightly slower model "
                "may be acceptable if it consistently improves the errors that matter.",
                "Read paired fold scores and the cost of using each candidate. Lock the choice "
                "before evaluating on test.",
            ),
            related_concepts=(
                "evaluation-partitions",
                "diagnostic-uncertainty",
                "baselines",
                "overfitting",
                "cross-validation",
            ),
        ),
        _note(
            key="cross-validation",
            title="Cross-validation",
            summary="Compare model scores across training folds before using the final test set.",
            definition=(
                "Cross-validation fits a fresh model on each fold's training rows and scores it "
                "on that fold's evaluation rows. Use the average and individual scores to compare "
                "candidates before evaluating the chosen model on the Session's test partition."
            ),
            intuition=(
                "A single split shows how a model performed on one set of rows. Cross-validation "
                "shows how the score changes across several splits."
            ),
            formal_idea=(
                "For each fold k, fit on its training set T_k and score its disjoint evaluation "
                "set E_k. Summarize the fold scores with a mean and standard deviation. "
                "Group splitters separate entities. Time splitters place each evaluation window "
                "after its training window, and early rows may never be scored."
            ),
            why_it_matters=(
                "On a small dataset, a model can rank higher on one split simply because of the rows it scored.",
                "Comparing candidates on the same folds shows whether one consistently scores higher.",
                "Fitting preprocessing within each fold keeps its evaluation rows out of the fitted settings.",
            ),
            how_buildml_uses=(
                "Session.cv_score draws folds only from train and never scores Session test rows.",
                "Optional PreprocessRecipe refits dates/text/impute/encode/binning/scale/"
                "reduce(pca)/select(variance|univariate|model)/outliers(cap|detect) "
                "on each fold-train. Custom transforms and resample stay Session-global.",
                "grid_search, randomized_search, optuna_search, and evolutionary_search "
                "nest train-fold CV for hyperparameter trials.",
                "Session.nested_cv_score adds an outer loop so post-selection estimates do not "
                "reuse the same folds that chose estimator params or fold-local recipe knobs "
                "(select_k, n_bins, and other SAFE_RECIPE_KNOBS). Inner search may be grid, "
                "randomized, Optuna (inner_search='optuna' with buildml[optuna]), or "
                "evolutionary (inner_search='evolutionary', in-tree NumPy GA).",
                "cv_strategy selects stratified, group, stratified_group, or time fold builders.",
            ),
            interpretation_rules=(
                "Always report population=train, fold count, strategy, and mean±std for the primary metric.",
                "If Session-global impute/scale already ran, CV/search refuse unless "
                "allow_session_global_preprocess=True; a fold-local recipe does not undo globally fitted transformations.",
                "Use nested_cv_score to estimate a tuning procedure. Read the outer fold "
                "scores for evaluation and the inner scores for the choices made during tuning.",
                "After choosing a model and recipe, fit them on the full training partition "
                "and evaluate once on the untouched test partition.",
                "Compare candidates by subtracting their scores on each shared fold. The fold "
                "standard deviation describes how much scores vary from fold to fold. Any "
                "interval estimating uncertainty in the mean must account for the dependence "
                "introduced by overlapping training rows.",
            ),
            assumptions=(
                "Fold construction matches the dependence structure (i.i.d., group, or time).",
                "The scoring metric matches the selection goal.",
                "Enough rows/groups exist to form the requested number of folds.",
            ),
            failure_modes=(
                "Using test rows inside CV folds.",
                "Fitting Session-global scalers before CV (refused unless allow_session_global_preprocess=True).",
                "Group CV with fewer groups than folds.",
                "Reporting inner search scores as if they were untouched outer estimates.",
            ),
            anti_patterns=(
                "Tuning until CV looks perfect, then reporting that CV mean as the final test claim.",
                "Ignoring fold std when two configs differ by less than the noise.",
                "Applying shuffled K-fold to strong time series without a time strategy.",
            ),
            worked_example_pattern=(
                "For repeated account rows, set aside entire accounts for the final test. Compare "
                "two tree depths on the same grouped folds of the remaining accounts.",
                "In the teaching guide, the shallow tree scores about 0.692 on average and the "
                "deeper tree about 0.659. The shallow tree leads on two folds and ties on the "
                "third.",
                "Choose from the training-fold results, refit on all training rows, and test once "
                "on the unseen accounts. Use outer folds to estimate a tuning procedure when "
                "needed.",
            ),
            related_concepts=("leakage-boundary", "model-selection", "evaluation-partitions", "data-splitting"),
            references=("https://www.jmlr.org/papers/v5/grandvalet04a.html",),
        ),
        _note(
            key="diagnostic-uncertainty",
            title="Diagnostic uncertainty",
            summary="Read a diagnostic result with the data and evaluation design that produced it.",
            definition=(
                "A score, feature-importance rank, or drift statistic can change with the number "
                "and mix of rows used to compute it. Read the estimate alongside the sample size, "
                "partition, and any intervals or repeated results."
            ),
            intuition=(
                "A reliability curve built on forty positives will wiggle. That wiggle is the diagnostic "
                "talking about your sample, not necessarily about a broken model. Uncertainty asks you to "
                "slow down before acting on a single dramatic number."
            ),
            formal_idea=(
                "A statistic T computed on a finite sample is a random variable. Without repeats, intervals, "
                "or stable partitions, observing T = t does not identify the deployment value of T. Cutoffs "
                "on T are review prompts unless a domain-validated threshold exists."
            ),
            why_it_matters=(
                "Overconfident diagnostics drive unnecessary feature drops and false alarms.",
                "Small holdouts make model ranks and calibration plots unstable.",
                "Stakeholders deserve uncertainty language beside single-point KPIs.",
            ),
            how_buildml_uses=(
                "EDA Teaching Studio and model diagnostics pair figures with caveats and sample context.",
                "Explain findings can carry confidence and limitations fields for evidence.",
                "Concept notes mark conventional cutoffs (VIF, p-values) as review flags.",
                "Permutation importance and drift tools expect partition-aware reading.",
            ),
            interpretation_rules=(
                "Prefer comparing diagnostics across seeds/folds when ranks jump.",
                "Large-n tiny p-values: inspect effect size and plots, not stars alone.",
                "Importance near zero on a small validation set is weak evidence for deletion.",
                "Associations in diagnostics are not causal effects.",
            ),
            assumptions=(
                "The scored partition is relevant to the decision being made.",
                "Measurement noise and labeling error are not dominating T.",
                "Users will not treat exploratory cutoffs as hard launch gates without domain backing.",
            ),
            failure_modes=(
                "Acting on a single noisy subgroup rate as if it were a stable truth.",
                "Cherry-picking the split where a diagnostic looks clean.",
                "Conflating statistical significance with practical importance.",
            ),
            anti_patterns=(
                "Deleting features because one importance run ranked them last.",
                "Declaring 'no drift' from an underpowered comparison.",
                "Reporting four-decimal metrics on n = 30.",
            ),
            worked_example_pattern=(
                "A holdout shows that 8 of 10 cases in a rare subgroup were classified correctly. "
                "A second group has 800 of 1,000 correct.",
                "Both rates are 80%. One changed decision shifts the first rate by 10 percentage "
                "points and the second by only 0.1 points.",
                "Report the denominators, examine variation across appropriate samples, and "
                "collect more subgroup evidence before acting on a narrow comparison.",
            ),
            related_concepts=("model-selection", "feature-importance", "dataset-drift", "overfitting"),
        ),
        _note(
            key="probability-calibration",
            title="Probability calibration",
            summary="Calibration asks whether predicted probabilities match observed event frequencies.",
            definition=(
                "A model is calibrated if, among cases given score p, the long-run frequency of the event "
                "is about p. Calibration is separate from discrimination (ranking ability)."
            ),
            intuition=(
                "If you forecast 70% rain for ten days, it should rain about seven of them. A model can "
                "rank rainy days above dry days yet still say 90% when the true rate is 60%."
            ),
            formal_idea=(
                "For binary outcomes, calibration means P(Y=1 | p(X)=p) = p. The Brier score "
                "is the mean of (p - y)². Its standard decomposition adds reliability error "
                "and outcome uncertainty, then subtracts resolution. Reliability diagrams "
                "estimate event frequency within bins of predicted probability."
            ),
            why_it_matters=(
                "Thresholding and expected-value decisions need trustworthy probabilities.",
                "Resampling and class weights can distort probability scales.",
                "Ranking metrics can look fine while probability-based policies fail.",
            ),
            how_buildml_uses=(
                "Model diagnostics expose reliability-style views and Brier-related summaries where available.",
                "Teaching Studio separates 'orders well' from 'probabilities mean what they say'.",
                "Threshold tooling should be read together with calibration quality.",
                "Leakage rules apply: fit calibrators without reusing their evaluation rows.",
            ),
            interpretation_rules=(
                "Points near the diagonal on a reliability plot support calibration; systematic bows do not.",
                "Use Brier score for overall probability accuracy and the reliability curve to "
                "see where predicted probabilities tend to run high or low.",
                "Compare models on the same holdout and report bin counts, especially when "
                "there are few positives.",
                "After heavy resampling, expect to re-check calibration on natural-prevalence data.",
            ),
            assumptions=(
                "Scores are intended as probabilities, not merely ranking margins.",
                "Evaluation labels are reliable enough to estimate frequencies.",
                "Binning or isotonic/platt fitting uses an appropriate held-out design.",
            ),
            failure_modes=(
                "Fitting a calibrator on the same rows used to judge calibration.",
                "Trusting raw tree vote fractions as probabilities under imbalance.",
                "Calibrating on outdated prevalence after a policy shift.",
            ),
            anti_patterns=(
                "Equating high AUC with calibrated probabilities.",
                "Applying temperature scaling without a dedicated calibration split.",
                "Ignoring that multiclass calibration needs per-class or joint checks.",
            ),
            worked_example_pattern=(
                "Put 100 held-out predictions near 0.70 into a probability bin, then count 50 "
                "observed positives.",
                "The bin's observed positive rate is 0.50. The model may still rank cases well "
                "even when this interval is too confident.",
                "Inspect bin sizes and other probability ranges. Fit any recalibration on "
                "validation data and evaluate it on a separate holdout.",
            ),
            related_concepts=("thresholds", "evaluation-partitions", "class-imbalance"),
            references=("https://doi.org/10.1175/1520-0450(1973)012%3C0595%3AANVPOT%3E2.0.CO%3B2",),
        ),
        _note(
            key="thresholds",
            title="Decision thresholds",
            summary="A threshold turns scores or probabilities into discrete actions under stated costs.",
            definition=(
                "A decision threshold t maps a continuous score s(x) to an action, typically predict "
                "positive if s(x) ≥ t. Choosing t trades precision, recall, and asymmetric error costs; "
                "it does not retrain the underlying scorer."
            ),
            intuition=(
                "A higher score means the model sees more evidence for the positive class. The "
                "cutoff determines when to act, such as sending an alert. Choose it using the "
                "costs of acting and missing cases, and check whether the model's scores are well "
                "calibrated."
            ),
            formal_idea=(
                "For binary decisions, pick t to optimize an expected-cost or utility criterion on "
                "validation scores, optionally under constraints (max false-positive rate, min recall). "
                "The ROC/PR operating point moves with t; the ranking model stays fixed."
            ),
            why_it_matters=(
                "Default 0.5 rarely matches product false-positive/false-negative costs.",
                "Threshold search on test contaminates the final estimate.",
                "Imbalance makes useful t often far from 0.5 even when calibrated.",
            ),
            how_buildml_uses=(
                "Session.tune_threshold sweeps cutoffs and can minimize expected cost via fp_cost/fn_cost.",
                "Diagnostics expose confusion matrices, operating points, and optional HTML boards.",
                "Session workflows expect threshold choices after a scorer is fixed on validation.",
                "Explain notes warn against mining test for the prettiest confusion matrix.",
            ),
            interpretation_rules=(
                "Select t on validation; confirm once on untouched test if needed for reporting.",
                "Plot metric-versus-threshold; do not trust a single default.",
                "If probabilities are miscalibrated, threshold meaning shifts:fix calibration language first.",
                "Cost ratio changes preferred t more than tiny AUC differences do.",
            ),
            assumptions=(
                "Scores are monotonically related to positive risk (better ranking helps).",
                "Validation reflects deployment prevalence and labeling.",
                "Action costs are roughly known or constrained.",
            ),
            failure_modes=(
                "Hard-coding 0.5 after training on resampled data.",
                "Choosing t on test and advertising that confusion matrix.",
                "Changing t in production without monitoring precision/recall drift.",
            ),
            anti_patterns=(
                "Reporting only the threshold that maximizes accuracy under imbalance.",
                "Retuning t daily on a tiny live sample without variance controls.",
                "Treating threshold tuning as a substitute for better features or labels.",
            ),
            worked_example_pattern=(
                "On validation, threshold A produces 6 false alarms and 8 misses. Threshold B "
                "produces 14 false alarms and 3 misses.",
                "At costs of 1 per false alarm and 5 per miss, the totals are 46 for A and 29 for "
                "B. This comparison holds for those stated costs and rows.",
                "Choose the cutoff with the objective and review budget in view. Freeze it before "
                "measuring the final result on test.",
            ),
            related_concepts=("probability-calibration", "class-imbalance", "evaluation-partitions"),
        ),
        _note(
            key="checkpoint-integrity",
            title="Checkpoint integrity",
            summary="A checkpoint preserves data state, split membership, and workflow history for safe resume.",
            definition=(
                "A checkpoint refers to a particular dataset layout, split, and fitted plans. "
                "BuildML checks the data fingerprint and expected schema before restoring those "
                "parts of the Session."
            ),
            intuition=(
                "A checkpoint is a save file for the lab notebook: data version, who is train versus test, "
                "and what you already did. Loading someone else's edited CSV into that save file should "
                "raise alarms, not silently continue."
            ),
            formal_idea=(
                "A bundle B stores payload plus a manifest M of hashes/schema/split/history. Reattach "
                "succeeds when validate(M, current_source) passes. data_only loads intentionally drop "
                "workflow semantics; full loads restore them when compatible."
            ),
            why_it_matters=(
                "Mid-loop exit and resume are unsafe without membership and history fidelity.",
                "Silent schema drift after resume recreates leakage and schema bugs.",
                "Model artifacts and checkpoint bundles solve different persistence problems.",
            ),
            how_buildml_uses=(
                "Session.checkpoint_save / checkpoint_load write and validate resumable bundles.",
                "Manifest checks catch changed rows/columns and incompatible bundle content.",
                "data_only=True loads data without claiming prior workflow semantics still hold.",
                "Roles, splits, and history ride with full checkpoints for Teaching Studio continuity.",
            ),
            interpretation_rules=(
                "A validation failure is a stop sign:reconcile data or start a new session path.",
                "Success means structural compatibility, not that renamed fields kept meaning.",
                "Prefer full checkpoint resume when you need the same split and operation history.",
            ),
            assumptions=(
                "Underlying bytes were not hand-edited in conflicting ways.",
                "Package versions remain compatible with the bundle format.",
                "Users distinguish workflow checkpoints from exported model files.",
            ),
            failure_modes=(
                "Replacing the data file but keeping an old manifest expectation.",
                "Resuming with data_only and assuming old transforms still apply.",
                "Sharing bundles across incompatible BuildML versions without migration.",
            ),
            anti_patterns=(
                "Disabling validation to 'just load it'.",
                "Using checkpoints as a substitute for dataset provenance and source control.",
                "Mixing model-bundle paths with checkpoint_load APIs.",
            ),
            worked_example_pattern=(
                "Save a checkpoint after splitting a customer table. Later, attach a table with a "
                "different row order or a renamed measurement.",
                "The saved split indices and fitted plans refer to the original layout. A "
                "mismatch should stop the restore before rows can be assigned to the wrong "
                "partitions.",
                "Use the original matching data to resume. Start a new Session if the data itself "
                "has changed.",
            ),
            related_concepts=("feature-schema", "reproducibility", "data-splitting"),
        ),
        _note(
            key="reproducibility",
            title="Reproducibility",
            summary="Seeds, versions, inputs, and recorded choices are all required to recreate a result.",
            definition=(
                "To reproduce a workflow, keep its input data, package versions, random seeds, "
                "and operation settings. Some platform differences can affect the exact numbers, "
                "so state how closely a rerun should match the original."
            ),
            intuition=(
                "A result without its recipe is a story. Seeds fix supported randomness; they do not freeze "
                "library upgrades, data refreshes, or unordered parallel reductions on every platform."
            ),
            formal_idea=(
                "A run is specified by (data identifier, code/version vector, parameter vector, seed). "
                "Bitwise identical outputs are a strong form; weaker forms match metrics within tolerance. "
                "History logs record calls but do not replace immutable source snapshots."
            ),
            why_it_matters=(
                "Unreproducible winners cannot be audited or safely deployed.",
                "Debugging regressions needs the same split and preprocessing knobs.",
                "Teaching and review require replayable Session paths.",
            ),
            how_buildml_uses=(
                "Session history records operation names and parameters for audit trails.",
                "Checkpoint bundles capture data state, splits, roles, and history together.",
                "Seeds control supported stochastic steps (splits, some samplers/models) when passed.",
                "Engine/materialization choices should be recorded because they can affect numerics.",
            ),
            interpretation_rules=(
                "Same seed + same inputs should match for supported RNGs; investigate if not.",
                "Metric drift after a dependency bump is a review flag, not a mystery.",
                "A history log without data hashes is incomplete provenance.",
            ),
            assumptions=(
                "Source data can be retrieved at the recorded version.",
                "Users pin or record environment versions for serious runs.",
                "Nondeterministic kernels are known when exact bitwise match is required.",
            ),
            failure_modes=(
                "Refreshing a CSV in place while citing old metrics.",
                "Omitting seeds on split/resample and calling the run reproducible.",
                "Relying on notebook cell order instead of Session history.",
            ),
            anti_patterns=(
                "Publishing scores without code, data id, or split definition.",
                "Changing multiple knobs at once when diagnosing a metric move.",
                "Assuming checkpoints alone replace dataset versioning in object storage.",
            ),
            worked_example_pattern=(
                "Run a seeded grouped split and model comparison twice on the same input "
                "snapshot. Compare group membership, estimator parameters, and predictions.",
                "Matching scores alone can hide changed membership. The history and saved input "
                "contract let you check where two runs diverge.",
                "Save versions and seeds alongside the data identity and split. Investigate "
                "platform-dependent differences with tolerances suited to the metric.",
            ),
            related_concepts=("checkpoint-integrity", "engine-choice", "data-splitting"),
        ),
        _note(
            key="engine-choice",
            title="Execution engine choice",
            summary="The engine controls data access and materialization, not the meaning of the estimator.",
            definition=(
                "An execution engine determines how BuildML reads, filters, and aggregates a "
                "dataset. It also affects when the data must be collected into a frame for an "
                "estimator."
            ),
            intuition=(
                "Engines are kitchens, not recipes. A larger kitchen helps when ingredients do not fit on "
                "one counter. Switching kitchens mid-cooking can copy food around; it does not improve the "
                "seasoning by magic."
            ),
            formal_idea=(
                "Dataset operations are evaluated under engine e ∈ {pandas, polars, duckdb, ...} and mode "
                "m ∈ {memory, lazy}. Estimator fit consumes a materialized design matrix; "
                "engine choice affects how that matrix is produced and at what memory cost."
            ),
            why_it_matters=(
                "Wrong engine/mode choices cause OOM or unnecessary conversions.",
                "Conversions can copy data and perturb performance measurements.",
                "Team interoperability may favor Arrow/Polars/DuckDB even when models still need pandas.",
            ),
            how_buildml_uses=(
                "Session.ingest can recommend engine/mode from scale estimates; users may override.",
                "Pandas remains the canonical sklearn materialization path in the current release.",
                "prepare_design_matrix projects requested columns first and can sample on Polars/DuckDB "
                "before the Pandas design matrix is produced; it does not enable out-of-core sklearn.",
                "Soft gates warn near ~250 MiB at fit, scale, and to_pandas boundaries; hard gates refuse "
                "when hard_limit_bytes or BUILDML_MATERIALIZATION_HARD_LIMIT_BYTES is set.",
                "check_materialization returns nbytes telemetry plus guidance to keep prep lazy and "
                "materialize only the train design matrix.",
                "Polars and DuckDB are optional dependencies for larger or SQL-friendly workflows.",
                "with_engine / with_mode adjust the handle without changing role or split semantics.",
            ),
            interpretation_rules=(
                "Prefer lazy mode when row/byte estimates exceed comfortable RAM:not as a fashion choice.",
                "Treat soft materialization warnings as scale signals; hard limits abort intentional oversized copies.",
                "Measure end-to-end wall time including materialization, not only SQL fragments.",
                "If metrics change after engine switches, suspect conversion/dtype issues before celebrating gains.",
            ),
            assumptions=(
                "Optional engine packages are installed when selected.",
                "Semantics of filters and null handling are understood per engine.",
                "Final ML fit still materializes a compatible in-memory matrix when required.",
            ),
            failure_modes=(
                "Forcing pandas memory mode on multi-GB inputs.",
                "Ping-ponging engines and attributing noise to model improvements.",
                "Assuming DuckDB/Polars removes the need for train-fitted sklearn transforms.",
            ),
            anti_patterns=(
                "Converting engines as a ritual on tiny frames.",
                "Treating engine logos as model-quality signals.",
                "Skipping scale estimates at ingest and guessing.",
            ),
            worked_example_pattern=(
                "Read a large events table and compute counts by day before fitting a small "
                "sklearn model. Compare in-memory scanning with the supported lazy engine for "
                "that input.",
                "Both scans should agree on row counts and aggregates. The faster scan may still "
                "need to materialize a frame before estimator fitting.",
                "Measure memory at collection and fitting. Choose the backend using that "
                "end-to-end cost and check matching output types.",
            ),
            related_concepts=("reproducibility", "checkpoint-integrity", "feature-schema"),
        ),
        _note(
            key="baselines",
            title="Baselines",
            summary="A baseline anchors whether added model complexity improves the decision-relevant metric.",
            definition=(
                "A baseline is a simple predictor you can explain, such as predicting the most "
                "common class or the training median. Use the same partitions and metric to "
                "compare it with more complex candidates."
            ),
            intuition=(
                "Before praising a complex model, ask whether predicting the everyday average already "
                "gets you most of the way. Baselines keep you honest when the leaderboard looks exciting "
                "but barely beats 'always say no'."
            ),
            formal_idea=(
                "Let f_0 be a restricted hypothesis (constant classifier/regressor or simple rule). "
                "Candidates f must beat S(f_0) on the evaluation design by a margin that justifies cost. "
                "f_0 parameters, when any, are learned from train only."
            ),
            why_it_matters=(
                "Prevents shipping complexity that does not buy decision value.",
                "Frames metric movement in absolute terms stakeholders understand.",
                "Surfaces label leakage when fancy models only match a trivial rule on shuffled labels.",
            ),
            how_buildml_uses=(
                "Model workflows encourage comparing candidates against simple reference scores.",
                "Teaching Studio and Concept Academy treat baselines as part of selection discipline.",
                "Same Session split and metric wiring should score baseline and candidates together.",
                "Imbalance teaching pairs majority-class baselines with PR-focused metrics.",
            ),
            interpretation_rules=(
                "Always report baseline metric beside candidate metric on the same partition.",
                "Gains smaller than repeat noise are ties with the baseline.",
                "A regression median baseline is often stronger than mean under heavy tails.",
            ),
            assumptions=(
                "Baseline uses only information allowed at score time.",
                "Metric matches the product decision.",
                "Train-only statistics define any constant predictors.",
            ),
            failure_modes=(
                "Computing a 'baseline' using test labels or full-data prevalence after peeking.",
                "Comparing a tuned pipeline to an untuned baseline unfairly:or the reverse.",
                "Ignoring that a strong baseline may already be the production policy.",
            ),
            anti_patterns=(
                "Skipping baselines because the model family is sophisticated.",
                "Reporting lift without stating the reference.",
                "Training a complex model to rediscover the majority class.",
            ),
            worked_example_pattern=(
                "Predict tomorrow's demand using yesterday's value as a baseline and compare it "
                "with a trained model on the same future windows.",
                "If mean absolute error is 12 for the baseline and 11 for the model, the "
                "improvement is one unit on those windows.",
                "Check whether the gain persists during peaks and pays for extra inputs or "
                "maintenance. Report the baseline alongside the model.",
            ),
            related_concepts=("model-selection", "evaluation-partitions", "class-imbalance"),
        ),
        _note(
            key="overfitting",
            title="Overfitting",
            summary="Overfitting is a harmful gap between training fit and behavior on relevant unseen rows.",
            definition=(
                "A model overfits when it learns patterns peculiar to the training sample. It can "
                "score well on those rows and perform poorly on new rows drawn for the same task."
            ),
            intuition=(
                "Memorizing yesterday's trivia questions is not the same as understanding the subject. "
                "Huge train scores with soft validation scores mean the model memorized the homework."
            ),
            formal_idea=(
                "With hypothesis class capacity H and finite train sample, empirical risk R̂_train(f) can "
                "fall far below risk on a fresh draw. Learning curves and train–validation gaps help "
                "separate high-variance fits from data-limited regimes and from leakage artifacts."
            ),
            why_it_matters=(
                "Overfit models fail in production despite impressive notebook screenshots.",
                "Gap diagnosis guides whether you need more data, less capacity, or leakage fixes.",
                "Early stopping, regularization, and simpler features are tools:not moral virtues.",
            ),
            how_buildml_uses=(
                "Partition-tagged metrics make train-versus-validation gaps visible.",
                "assert_can_fit and train-fitted transforms reduce classic preprocessing leakage paths.",
                "Diagnostics and Teaching Studio encourage learning-curve style reasoning.",
                "Model selection notes warn that mining validation aggressively overfits the selection process.",
            ),
            interpretation_rules=(
                "Compare the same metric on train and validation; a large gap is a review flag.",
                "If both are poor, you may be underfit or missing features:not classic overfit.",
                "A gap that appears only after adding a suspicious feature suggests leakage first.",
                "Tiny validation sets make gaps noisy:confirm with another split/seed.",
            ),
            assumptions=(
                "Holdout rows are relevantly unseen (not near-duplicates of train).",
                "Metric definitions match across partitions.",
                "Training actually optimized the reported training metric (or a related surrogate).",
            ),
            failure_modes=(
                "Tuning until validation peaks, then calling that peak an unbiased estimate.",
                "Mistaking label leakage for 'great generalization'.",
                "Heavy memorizing models on tiny n without regularization.",
            ),
            anti_patterns=(
                "Reporting only training accuracy.",
                "Adding features until train loss is zero without holdout checks.",
                "Equating any train > validation gap with immediate feature deletion panics.",
            ),
            worked_example_pattern=(
                "A deep tree reaches 99% training accuracy and 72% validation accuracy. A "
                "shallower tree scores 86% and 80% on the same partitions.",
                "The deeper tree fits the training rows better but does worse on held-out rows. A "
                "large gap suggests checking complexity and the split before adding features.",
                "Compare depths on fixed validation folds and verify that related rows are "
                "separated when the deployment task requires it.",
            ),
            related_concepts=("evaluation-partitions", "diagnostic-uncertainty", "leakage-boundary", "model-selection"),
        ),
        _note(
            key="feature-importance",
            title="Feature importance",
            summary=(
                "Feature importance measures how much a fitted model relies on a feature for a "
                "given score and dataset."
            ),
            definition=(
                "Feature importance methods quantify how much a fitted model's score degrades (or how much "
                "impurity/gain concentrates) when a feature's information is removed or perturbed, relative "
                "to a chosen evaluation set and metric."
            ),
            intuition=(
                "If shuffling 'loan amount' wrecks accuracy, the model was using that column. That does "
                "not prove loan amount causes defaults; a correlated substitute might share the credit, "
                "and a confounder might be the real story."
            ),
            formal_idea=(
                "Permutation importance estimates Δ = S(f, D) − S(f, D with column j shuffled). Large Δ "
                "means reliance under (f, D, S). Correlated features can split Δ; causal effects require "
                "identification assumptions this diagnostic does not provide."
            ),
            why_it_matters=(
                "Guides audit questions and error analysis; these associations do not establish causation.",
                "Unstable ranks on small holdouts mislead feature deletion sprees.",
                "Stakeholders often misread importance as 'drivers':teaching must correct that.",
            ),
            how_buildml_uses=(
                "Model diagnostics can compute permutation-style reliance on a chosen partition.",
                "Concept Academy and Teaching Studio stress association-versus-causality language.",
                "Importances inherit the fitted pipeline, including encode/impute/scale choices.",
                "Explain outputs should carry partition and metric context with ranks.",
            ),
            interpretation_rules=(
                "Report partition, metric, and repeat variability with every importance table.",
                "Near-ties among correlated features are expected:do not over-order them.",
                "Low importance ≠ safe to drop without a refit experiment.",
                "Importance is not a leakage test by itself; timing/semantics still need review.",
            ),
            assumptions=(
                "The evaluation set is large enough for shuffle noise to average out somewhat.",
                "The metric matches the question you are asking about reliance.",
                "Feature j is meaningfully defined after preprocessing.",
            ),
            failure_modes=(
                "Interpreting ranks as causal drivers for policy changes.",
                "Running importance on train and concluding the model 'understands' structure.",
                "One-hot fragments scattering a single concept's importance across many columns.",
            ),
            anti_patterns=(
                "Auto-deleting the bottom half of an importance list.",
                "Comparing importances across differently preprocessed models as if commensurate.",
                "Using importance to justify keeping a clearly post-outcome column.",
            ),
            worked_example_pattern=(
                "A fitted model scores 0.82 on a holdout. Shuffling one column lowers its score "
                "to 0.75 on average across repeats.",
                "The average drop of 0.07 measures how much that model used the column on those "
                "rows. A correlated column can substitute for it and shrink the measured drop.",
                "Check repeat spread and feature relationships. If you plan to choose features, "
                "use validation data for that choice.",
            ),
            related_concepts=("diagnostic-uncertainty", "model-selection", "mutual-information", "leakage-boundary"),
        ),
        _note(
            key="dataset-drift",
            title="Dataset drift",
            summary="Drift is a measured distribution change across defined populations or time windows.",
            definition=(
                "Dataset drift is a change in the distribution of features or outcomes across "
                "datasets, such as training data and recent traffic. Score recent labeled rows to "
                "measure any effect on model quality."
            ),
            intuition=(
                "If recent customers are older on average than the training sample, check whether "
                "the difference comes from the people using the service, the data collection "
                "process, or a seasonal pattern."
            ),
            formal_idea=(
                "Compare samples P and Q via distances or tests on marginals/joints (PSI-like scores, "
                "KS statistics, classifier two-sample tests). Rejecting P = Q is not the same as proving "
                "a drop in utility of f; label-free drift diagnoses inputs, not errors."
            ),
            why_it_matters=(
                "Train–serve skew and temporal change are common silent failures.",
                "Invalid splits can look like 'drift' between partitions.",
                "Monitoring needs drift cues when labels arrive late.",
            ),
            how_buildml_uses=(
                "EDA and diagnostics can contrast distributions across partitions or snapshots.",
                "Teaching Studio frames drift findings with effect-size and data-collection questions.",
                "Split membership lets you compare train versus holdout as a first drift screen.",
                "Checkpoints help freeze a reference snapshot for later comparison.",
            ),
            interpretation_rules=(
                "Treat significant tests as review flags; inspect magnitude, support, and collection changes.",
                "Train–test drift under a random split suggests leakage of structure or bad randomization.",
                "Feature drift without labels cannot quantify accuracy drop:pair with delayed labels when possible.",
                "Large-n tiny differences can be 'significant' yet operationally minor.",
            ),
            assumptions=(
                "Compared cohorts are defined cleanly (time windows, filters).",
                "Schemas align so similarly named columns are comparable.",
                "Missingness and category policies are applied consistently before comparison.",
            ),
            failure_modes=(
                "Alerting on every significant p-value without effect-size triage.",
                "Comparing raw train to heavily filtered production logs.",
                "Ignoring label drift while only watching features.",
            ),
            anti_patterns=(
                "Retraining automatically on any drift alert without diagnosis.",
                "Using drift scores as a substitute for holdout metrics when labels exist.",
                "Declaring 'no drift' from a single weak univariate check.",
            ),
            worked_example_pattern=(
                "Training traffic was 20% mobile and a recent batch is 60% mobile. Compare the "
                "feature distributions using the same category definitions.",
                "The mobile share rose by 40 percentage points. Performance could change if the "
                "model behaves differently on that traffic.",
                "Check for logging changes and score recent labeled cases by device. Decide "
                "whether to monitor, recalibrate, or retrain after measuring the effect.",
            ),
            related_concepts=("data-splitting", "diagnostic-uncertainty", "feature-schema"),
        ),
        _note(
            key="mutual-information",
            title="Mutual information",
            summary="Mutual information scores shared information between a feature and the target without assuming linearity.",
            definition=(
                "Mutual information (MI) between feature X_j and target Y measures how much knowing X_j "
                "reduces uncertainty about Y. It captures nonlinear association under the estimator used, "
                "but it is not a causal effect and not by itself proof of leakage."
            ),
            intuition=(
                "If knowing zip code sharply narrows which churn label you expect, MI is high. That can "
                "mean a useful pattern, a proxy for something else, or a peek at information you should "
                "not use:MI alone does not say which."
            ),
            formal_idea=(
                "I(X; Y) = H(Y) − H(Y|X) ≥ 0, zero under independence for the population quantities. "
                "Practical estimates depend on discretization, encoding, sample size, and bias-correction "
                "choices; ranks are usually more trustworthy than raw magnitudes across heterogeneous types."
            ),
            why_it_matters=(
                "Prioritizes which columns deserve semantic and timing review before modeling.",
                "Flags surprisingly strong associations that may indicate leakage carriers.",
                "Complements linear correlation screens for nonlinear dependence.",
            ),
            how_buildml_uses=(
                "EDA Teaching Studio can surface MI-style association ranks for feature triage.",
                "Concept Academy insists association ≠ causality and ≠ automatic column keep/drop.",
                "Roles should exclude ids before interpreting MI as predictive signal.",
                "Use MI alongside leakage-boundary checks on timing and availability.",
            ),
            interpretation_rules=(
                "High MI is a review flag: confirm semantics, timing, and proxies before fitting.",
                "Near-zero MI does not prove uselessness under interactions or later transforms.",
                "Compare MI ranks within similar cardinality/type bands when possible.",
                "Treat estimate instability on small n as uncertainty, not precise ordering.",
            ),
            assumptions=(
                "Encoding/binning choices are stated and reasonable for the column type.",
                "Sample used for MI is not the same tiny set you will overinterpret for launch gates.",
                "Target definition matches the modeling label.",
            ),
            failure_modes=(
                "Keeping a post-outcome field because MI is large.",
                "Comparing raw MI across one-hot fragments and continuous columns naively.",
                "Computing MI on full data then leaking selection into the same evaluation.",
            ),
            anti_patterns=(
                "Auto-dropping all low-MI features in one shot.",
                "Calling MI a causal driver in stakeholder slides.",
                "Using MI alone as a leakage detector without a timing audit.",
            ),
            worked_example_pattern=(
                "Plot a target that rises for very low and very high temperatures but stays flat "
                "in the middle. A linear correlation can be small even when the curve is clear.",
                "Mutual information can rank that nonlinear association highly. Its estimate "
                "depends on sample size and on how the variables and estimator were specified.",
                "Inspect the plot and test whether the feature helps on held-out rows. Check when "
                "temperature becomes available before using it.",
            ),
            related_concepts=("feature-importance", "leakage-boundary", "diagnostic-uncertainty", "column-roles"),
        ),
        _note(
            key="variance-inflation",
            title="Variance inflation factors",
            summary="VIF estimates how much linear dependence among numeric features inflates coefficient variance.",
            definition=(
                "The variance inflation factor for feature j is a collinearity diagnostic from linear "
                "modeling: it estimates how much the variance of a regression coefficient is inflated "
                "because X_j is linearly predictable from the other numeric features."
            ),
            intuition=(
                "If two columns are nearly the same ruler marked in different units, a linear model "
                "cannot stably split credit between them. VIF measures that tangle. Trees may still "
                "predict well; coefficients may not."
            ),
            formal_idea=(
                "VIF_j = 1 / (1 − R_j²) where R_j² comes from regressing X_j on the other features. "
                "VIF_j = 1 means no linear inflation; large VIF signals linear dependence. Conventional "
                "cutoffs (e.g. 5 or 10) are review flags, not universal harm proofs for every estimator."
            ),
            why_it_matters=(
                "Unstable linear coefficients undermine explanation and regularization paths.",
                "Collinearity complicates importance and coefficient stories even when predictions hold.",
                "Guides whether PCA, dropping, or combining features is worth considering for linear models.",
            ),
            how_buildml_uses=(
                "EDA diagnostics can report VIF-style screens on numeric feature columns.",
                "Teaching Studio pairs VIF with estimator-family context (linear vs trees).",
                "Roles should exclude ids/constants before computing VIF.",
                "Concept notes mark thresholds such as VIF > 5 as review prompts.",
            ),
            interpretation_rules=(
                "VIF above a conventional flag (often 5, sometimes 10) triggers collinearity review:not automatic deletion.",
                "Trees can remain predictive under high VIF; linear coefficient stories should not.",
                "VIF is undefined or unhelpful for constant columns and tiny complete-case n.",
                "Association among features ≠ causal structure.",
            ),
            assumptions=(
                "Features are numeric (or encoded numerically in a way that makes linear dependence meaningful).",
                "Enough complete cases exist to estimate the auxiliary regressions.",
                "Interest includes linear-model stability, not only predictive accuracy.",
            ),
            failure_modes=(
                "Dropping features solely to beautify VIF while hurting validated metrics.",
                "Computing VIF on one-hot dummines without understanding the induced dependence.",
                "Ignoring that scaling changes coefficients but not the underlying collinearity geometry.",
            ),
            anti_patterns=(
                "Treating VIF < 5 as proof that features are independent in every sense.",
                "Using VIF as a causality screen.",
                "Applying VIF cutoffs blindly to tree-only workflows.",
            ),
            worked_example_pattern=(
                "Predict one numeric feature from the other model features and obtain an "
                "auxiliary R² of 0.90.",
                "With one tenth of this feature's variance unexplained, its variance inflation factor is 10. Under the linear model, this feature's "
                "coefficient variance is inflated relative to the orthogonal case.",
                "Review correlated inputs before interpreting coefficients. Compare "
                "regularization or removing redundant measurements on validation data.",
            ),
            related_concepts=("principal-components", "feature-schema", "model-selection", "feature-scaling"),
        ),
        _note(
            key="principal-components",
            title="Principal component analysis",
            summary=(
                "PCA finds uncorrelated combinations of numeric features that capture training "
                "variation."
            ),
            definition=(
                "Principal component analysis rotates numeric features into uncorrelated components ordered "
                "by captured variance. It is a compression and collinearity tool; explained variance is not "
                "a synonym for supervised utility."
            ),
            intuition=(
                "When measurements move together, a principal component can summarize their "
                "shared movement. Check whether the directions you keep also contain the "
                "information your model needs."
            ),
            formal_idea=(
                "For centered (usually scaled) matrix X, PCA uses eigenvectors of the covariance (or SVD of X). "
                "Component k maximizes remaining variance subject to orthogonality. Fitting PCA on all rows "
                "before splitting leaks covariance structure into later evaluation."
            ),
            why_it_matters=(
                "Can reduce dimension and ease collinearity for linear methods.",
                "Unscaled inputs let large-magnitude columns dominate components.",
                "Supervised tasks may prefer components chosen by predictive criteria, not variance alone.",
            ),
            how_buildml_uses=(
                "EDA can present explained-variance profiles as unsupervised structure screens.",
                "Session.reduce_dimensions(method='pca') fits PCA on train and stores explained-variance ratios.",
                "PreprocessRecipe(reduce='pca') refits the rotation on each CV fold-train.",
                "Teaching Studio warns that variance explained ≠ target association.",
                "Scaling notes are linked because PCA is scale-sensitive.",
            ),
            interpretation_rules=(
                "A knee in cumulative explained variance is a review cue for compression:not a magic k.",
                "High variance components can still have low mutual information with Y.",
                "Loadings tell linear feature contributions to a component; they are not causal effects.",
                "If one raw feature dominates PC1, check whether scaling was skipped.",
            ),
            assumptions=(
                "Linear combinations are a sensible summary for the numeric block.",
                "Missing values were handled before PCA.",
                "Train-only fit when PCA is inside a predictive pipeline.",
            ),
            failure_modes=(
                "Full-data PCA before split, then modeling on components.",
                "Interpreting PC plots as proof of clusters that matter for Y.",
                "Applying PCA to ids or poorly encoded categoricals.",
            ),
            anti_patterns=(
                "Keeping enough components to hit 95% variance by habit without validation metric checks.",
                "Using PCA to 'fix' leakage-prone features instead of removing them.",
                "Comparing models with different PCA fits as if features matched.",
            ),
            worked_example_pattern=(
                "Two scaled sensor channels move together. The first principal component explains "
                "90% of their training variation.",
                "It can compress the pair to one coordinate. A fault signal could still lie in "
                "the remaining low-variance direction.",
                "Fit PCA on training rows and compare validation performance with one and two "
                "components before choosing how much to retain.",
            ),
            related_concepts=("variance-inflation", "leakage-boundary", "feature-scaling", "mutual-information"),
        ),
        _note(
            key="normality-screens",
            title="Normality screens",
            summary=(
                "Compare the shape of a numeric sample with a normal distribution and inspect "
                "where they differ."
            ),
            definition=(
                "A normality screen applies a statistical test or visual check (histogram, Q–Q) to assess "
                "compatibility of a numeric sample with a normal distribution under the chosen procedure."
            ),
            intuition=(
                "Bell-curve checks answer a narrow question: does this sample look Gaussian enough for "
                "methods that care? Most modern ML estimators do not require Gaussian features. With huge n, "
                "even trivial wiggles look 'significant'."
            ),
            formal_idea=(
                "Tests such as Shapiro–Wilk or D'Agostino compute a statistic sensitive to departures from "
                "normality and a p-value under a null of normality (with known limitations). As n grows, "
                "power rises; practical decisions should pair p-values with skew, tails, and plots."
            ),
            why_it_matters=(
                "Informs optional transforms or robust statistics:not mandatory model families.",
                "Prevents overinterpreted p-values from dictating pipelines.",
                "Helps interpret mean/std summaries that assume symmetric noise.",
            ),
            how_buildml_uses=(
                "EDA Teaching Studio may show normality flags beside skew and outlier context.",
                "Screens are diagnostic context for numeric features, not pass/fail gates for Session.fit.",
                "Concept Academy ties screens to scaling and uncertainty literacy.",
                "Roles should focus screens on true numeric measures, not ids.",
            ),
            interpretation_rules=(
                "Small p-value at large n is a review flag: inspect shape and effect, not automatic transform.",
                "Failed normality does not require a parametric model or a log transform.",
                "Many tree and neural estimators do not assume Gaussian features.",
                "Use Q–Q/skew alongside the test name you ran.",
            ),
            assumptions=(
                "Observations used in the test are appropriately i.i.d. for the test's derivation.",
                "The column is continuous enough for the chosen test.",
                "Users will not confuse feature normality with residual normality after a linear fit.",
            ),
            failure_modes=(
                "Forcing Gaussianizing transforms that hurt validation metrics.",
                "Testing after leaking full-data outlier caps into the sample.",
                "Screening ids and categorical codes as if they were continuous measures.",
            ),
            anti_patterns=(
                "Rejecting a model family solely because a feature failed Shapiro–Wilk.",
                "Reporting p-values without n or plots.",
                "Chasing normality until every feature is warped beyond interpretation.",
            ),
            worked_example_pattern=(
                "A normality test flags a large sample of delivery times. The Q–Q plot shows the "
                "largest departures at long delays.",
                "The flag locates a distributional issue worth looking at. The effect on your "
                "analysis depends on which assumptions it uses and whether the tail matters.",
                "Check residuals if your model assumes normal errors, and compare robust "
                "summaries when long delays drive decisions.",
            ),
            related_concepts=("feature-scaling", "diagnostic-uncertainty", "missing-data"),
        ),
        _note(
            key="outlier-handling",
            title="Outlier handling",
            summary="Learn boundaries from training data. Review the values outside them before deciding what to keep, cap or remove.",
            definition=(
                "A fence is a boundary for a numeric column. Values below the lower fence or above "
                "the upper one are flagged for review."
            ),
            intuition=(
                "A temperature spike could be a sensor fault or a real event. The fence tells you where to look. "
                "Compare the reading with the instrument log to find out what happened."
            ),
            formal_idea=(
                "The interquartile range measures the spread of the middle half of the values. IQR fences extend "
                "that spread at the quartiles. Standard deviation fences start at the mean. Both rules use boundaries "
                "learned from the training rows."
            ),
            why_it_matters=(
                "A large measurement error can pull an average or dominate a distance calculation.",
                "Removing difficult test cases can make evaluation look better than performance on future cases.",
                "A rare event may be exactly what the model needs to learn about.",
            ),
            how_buildml_uses=(
                "Use session.preprocess.handle_outliers(...) to fit the fences on training rows. Detect reports flags and keeps the values. Cap replaces flagged values with the nearest boundary.",
                "Drop removes rows with a flag in any checked column. BuildML updates the split so the remaining rows stay in their original partitions.",
                "Read the fitted boundaries and flag counts in the preprocessing result. The EDA outlier board reports unusual values for inspection.",
            ),
            interpretation_rules=(
                "Compare flagged readings with original records and with other readings from the same source.",
                "Use detection if you need to review the cases before changing their values. Cap preserves rows if you have a reason to limit their magnitude.",
                "If many rows from one class or partition are flagged, investigate that pattern before removing any.",
            ),
            assumptions=(
                "The training measurements reflect the usual conditions at prediction time.",
                "A single interval is meaningful for the group being checked. Different machines or sites may have different normal ranges.",
            ),
            failure_modes=(
                "Using holdout measurements to set the training boundaries.",
                "Removing valid events from the test set and then treating the result as performance on all future cases.",
                "Using the same boundary for groups with different measurement ranges.",
            ),
            anti_patterns=(
                "Deleting every flagged reading.",
                "Reporting a removal without saying which rule, partition or number of rows it involved.",
            ),
            worked_example_pattern=(
                "The training sensor readings have a first quartile of 10 and a third quartile of 18. The spread between them is 8. Using a multiplier of 1.5 gives a lower fence of −2 and an upper fence of 30.",
                "A held-out reading of 34 crosses the upper fence. Detection reports the flag and keeps 34. Capping would change it to 30.",
                "Check the sensor log before choosing how to handle the reading. Choose the policy using training and validation evidence, then use the same boundaries for new cases.",
            ),
            related_concepts=("leakage-boundary", "diagnostic-uncertainty", "feature-scaling"),
        ),
        _note(
            key="feature-binning",
            title="Feature binning",
            summary="Binning replaces numeric magnitudes with train-fitted intervals for compactness or stepwise effects.",
            definition=(
                "Binning divides a numeric range into intervals. Learn the edges from train using "
                "a rule such as equal width or quantiles, then use the fitted intervals to encode "
                "new rows."
            ),
            intuition=(
                "Sometimes 'about 30–40' is more stable than the exact age 37. Binning trades within-bin detail "
                "for simpler, explainable intervals. The cut-points must come from train pages only."
            ),
            formal_idea=(
                "Learn edges e0 < … < eB on train (quantile or uniform). Map x to bin index i with e_i ≤ x < e_{i+1}, "
                "using open end bins (−∞, ∞) so score-time extremes remain defined. Encode as i or as 1[bin=i]."
            ),
            why_it_matters=(
                "Can stabilize noisy continuous inputs and make partial-dependence style explanations easier.",
                "Discards within-bin magnitude that trees might have used as split thresholds.",
                "Edge choice changes occupancy and can collapse under discrete or sparse train support.",
            ),
            how_buildml_uses=(
                "Session.bin(...) fits edges on train and replaces source columns with ordinal or one-hot bins.",
                "PreprocessResult exposes edges_ and limitations about information loss.",
                "Explain catalog links binning to schema and leakage-boundary concepts.",
                "Open ±inf ends keep transform defined when scoring values exceed train range.",
            ),
            interpretation_rules=(
                "If many rows land in end bins at score time, review drift before trusting the discretization.",
                "Ordinal bin codes are ranks, not guaranteed equal interval distances.",
                "Tree-only workflows often skip binning unless interpretability or monotonic constraints demand it.",
            ),
            assumptions=(
                "Within-bin variation is expendable for the decision task.",
                "Requested n_bins is compatible with train unique-value support.",
                "Roles correctly identify which numeric columns should be discretized.",
            ),
            failure_modes=(
                "Learning quantiles on all rows so holdout cut-points leak into the recipe.",
                "One-hot exploding after choosing too many bins on high-cardinality discrete numerics.",
                "Refitting edges after peeking at test residuals.",
            ),
            anti_patterns=(
                "Binning every numeric column by habit before trying the raw scale.",
                "Treating collapsed two-bin outputs as rich ordinal structure.",
                "Hiding target-based cut-points inside unsupervised binning claims.",
            ),
            worked_example_pattern=(
                "Learn bin edges for travel distance on train, then map held-out trips using "
                "those same edges.",
                "The model can learn separate effects for categories such as short and long "
                "trips. Changing boundaries for each scoring batch would give the same trip a "
                "different representation.",
                "Inspect boundary and out-of-range cases in validation. Compare with a model "
                "using the original distance before keeping the bins.",
            ),
            related_concepts=("feature-schema", "leakage-boundary", "encoding-imputation-scaling"),
        ),
        _note(
            key="target-encoding",
            title="Target encoding",
            summary="Target encoding replaces categories with smoothed label means and needs out-of-fold discipline on train.",
            definition=(
                "Target encoding maps each category to a shrinkage estimate of the training label mean for that "
                "level. Leakage-safe application writes out-of-fold means on train rows and full-train means on "
                "holdout rows."
            ),
            intuition=(
                "If 'premium' customers approve more often, the word premium can become a number near that rate. "
                "Computing that rate with the same row's label still in the average is cheating on train."
            ),
            formal_idea=(
                "For level v, let n_v and ȳ_v be train count and mean. Smoothed mean is "
                "(n_v·ȳ_v + α·ȳ)/(n_v + α). For train row i in fold f, estimate ȳ_v from rows with fold ≠ f. "
                "Holdout rows use the full-train smoothed map."
            ),
            why_it_matters=(
                "High-cardinality categoricals often need a compact supervised encoding.",
                "Without OOF discipline, models memorize label noise and validation metrics become misleading.",
                "Nested CV is still required when the encoding itself is tuned during model selection.",
            ),
            how_buildml_uses=(
                "Session.encode(method='target') applies OOF train values and full-train holdout maps.",
                "Safer alternatives (one-hot, ordinal, infrequent pooling) remain first-line defaults.",
                "PreprocessResult warnings remind callers to keep selection-time encoding fold-local.",
                "Leakage-boundary teaching treats target means as supervised statistics.",
            ),
            interpretation_rules=(
                "Large gaps between OOF train encodings and holdout maps signal unstable levels.",
                "Rare levels shrink toward the global prior; do not over-interpret their codes.",
                "If model selection reshuffles folds, prefer recipe-based fold-local encoding over a frozen Session plan.",
            ),
            assumptions=(
                "Target labels are available for the train partition and match the modeling task.",
                "Category labels are consistently spelled across partitions.",
                "Smoothing α is large enough to stabilize rare levels for the available n.",
            ),
            failure_modes=(
                "Fitting target means on all rows before splitting.",
                "Using in-fold means on train features that later enter the same model.",
                "Tuning encoding hyperparameters on the test partition.",
            ),
            anti_patterns=(
                "Target-encoding ids or timestamps.",
                "Claiming 'target-safe' while fitting on full data.",
                "Skipping holdout confirmation after a large cardinality collapse.",
            ),
            worked_example_pattern=(
                "A rare category appears twice in train with labels 0 and 1. Encode each held-out "
                "row with category statistics and a prior fitted on that fold's training rows.",
                "The fit for the fold's training rows provide the category estimate, possibly "
                "shrunk towards its training prior. Holdout rows use the map fitted on all "
                "training rows.",
                "Check the fallback for unseen levels. Use fold-local encoding for "
                "cross-validation and keep the final map with the model.",
            ),
            related_concepts=("categorical-encoding", "leakage-boundary", "cross-validation"),
        ),
        _note(
            key="feature-selection",
            title="Feature selection",
            summary="Feature selection chooses a subset using train-only scores and must be frozen before honest evaluation.",
            definition=(
                "Feature selection chooses a subset of inputs using a rule such as variance, "
                "association with the target, or model-based importance. Fit the rule on training "
                "rows and apply the resulting feature list to other partitions."
            ),
            intuition=(
                "Not every column earns its place. Selection asks which features look useful on train under a stated "
                "rule, then sticks to that shortlist when scoring holdouts."
            ),
            formal_idea=(
                "Estimate a score s_j = S(x_j^{train}, y^{train}) or a model-derived weight, choose keep-set K = "
                "policy(s), and transform by projecting onto columns in K. Evaluating policy(s) with holdout labels "
                "inside the selection loop is selection leakage."
            ),
            why_it_matters=(
                "Reduces noise, collinearity, and width before fragile estimators.",
                "Univariate ranks miss interactions; model-based ranks inherit estimator bias.",
                "Tuning the subset on test invents optimistic metrics.",
            ),
            how_buildml_uses=(
                "Session.select_features(...) supports variance, univariate, and model-based strategies on train.",
                "Target/id/group/time/weight columns are preserved outside the feature keep-list.",
                "PreprocessResult exposes scores_, selected_features_, and dropped_features_.",
                "Permutation importance remains a diagnostic and does not mutate the schema.",
            ),
            interpretation_rules=(
                "Re-check validation metrics after selection before claiming improvement.",
                "Zero-variance drops are mechanical; univariate/model drops need a modeling rationale.",
                "If k or thresholds are searched, nest selection inside CV.",
            ),
            assumptions=(
                "Features are numeric and non-null on train after preparation.",
                "The score function matches the task family (classification versus regression).",
                "Protected roles are assigned so ids and targets are not dropped accidentally.",
            ),
            failure_modes=(
                "Selecting with full-data scores or test labels.",
                "Running model-based selection with an estimator family different from the final model without review.",
                "Empty keep-sets after aggressive thresholds.",
            ),
            anti_patterns=(
                "Using selection as a substitute for domain role assignment.",
                "Reporting selected features as causal drivers.",
                "Re-selecting after every peek at test error.",
            ),
            worked_example_pattern=(
                "Rank 100 features on training data and keep 10 for a model candidate. Compare "
                "that pipeline with one using all features.",
                "A good score can disappear if the feature ranking used evaluation labels. "
                "Running selection inside each fold lets those rows remain held out.",
                "Compare scores and feature stability across folds. After choosing the rule, "
                "refit the selector on all training rows.",
            ),
            related_concepts=("leakage-boundary", "feature-importance", "feature-schema"),
        ),
        _note(
            key="encoding-imputation-scaling",
            title="Imputation, encoding, and scaling",
            summary="These transforms change representation and must be train-fitted inside a modeling pipeline.",
            definition=(
                "Imputation fills missing values, encoding turns category labels into numeric "
                "inputs, and scaling changes numeric units. Fit their parameters on train and "
                "apply the same settings to other partitions."
            ),
            intuition=(
                "Before a model studies the data, you often translate the data into a language the model "
                "speaks: no blanks, numbers instead of labels, comparable units. The dictionary for that "
                "translation must be written from the training pages only."
            ),
            formal_idea=(
                "A preprocessing pipeline P_θ with θ = (impute params, vocabularies, scale params) is learned "
                "as θ̂ = fit(P, train) and reused as transform(P_θ̂, ·). Any step that estimates θ from "
                "evaluation rows crosses the leakage boundary. Order usually matters: impute → encode → scale."
            ),
            why_it_matters=(
                "Representation choices dominate many classical ML outcomes as much as the final estimator.",
                "Mixed policies between offline and serving cause silent score-time failures.",
                "Fair model comparison requires a frozen transform recipe across candidates.",
            ),
            how_buildml_uses=(
                "Session.impute / encode / scale implement train-fitted transforms after split.",
                "assert_can_fit and explain() reinforce ordering and leakage constraints.",
                "EDA Teaching Studio guides which columns need which transform family.",
                "Checkpoints and history record parameters so resume keeps the same recipe.",
            ),
            interpretation_rules=(
                "After the trio, verify nulls are gone (or intentionally allowed), dtypes are model-ready, and column sets match.",
                "Unknown categories and new missingness need declared policies at transform time.",
                "Choose transforms to match the estimator family you will compare, then freeze before test.",
                "If validation distributions look wildly different after transform, audit fit partition and outliers.",
            ),
            assumptions=(
                "Roles correctly mark which columns enter the transform set.",
                "Split membership exists before fitting reusable transform parameters.",
                "Score-time data can execute the same frozen recipe.",
            ),
            failure_modes=(
                "Fitting any of the three on full data before splitting.",
                "Scaling before imputing so nulls break or leak through inconsistently.",
                "Encoding paths that emit different column sets at score time.",
            ),
            anti_patterns=(
                "Copy-pasting ad-hoc pandas fills outside Session train-fit helpers.",
                "Retuning encodings after peeking at test errors.",
                "Applying heavy transforms for tree-only experiments without a reason.",
            ),
            worked_example_pattern=(
                "Prepare a classifier with missing prices and a city column. Fit the price "
                "imputer, city vocabulary, and scaler using only train.",
                "Validation receives the same fill value, encoded columns, and scale. A city "
                "missing from training follows the frozen unknown-level policy.",
                "Check the transformed validation schema before fitting downstream models. Save "
                "the learned transforms together with the estimator.",
            ),
            related_concepts=("missing-data", "categorical-encoding", "feature-scaling", "leakage-boundary"),
        ),
        _note(
            key="text-features",
            title="Text feature extraction",
            summary="Count, hashing, and TF-IDF turn string fields into numeric bag-of-n-gram features with train-only fits.",
            definition=(
                "Text feature extraction maps free-text columns to numeric vectors using token counts, "
                "hashed token buckets, or TF-IDF weights learned from a training corpus."
            ),
            intuition=(
                "Token counts can make recurring words useful to a classifier. The representation "
                "can lose word order and grammar, so check that it captures the kind of wording "
                "your task depends on."
            ),
            formal_idea=(
                "Given documents D_train, a vectorizer learns a mapping f: text → R^k. Score-time texts "
                "use the same f. Fitting f on all rows before splitting leaks vocabulary and IDF mass "
                "from holdout documents."
            ),
            why_it_matters=(
                "Classical tabular models need numeric inputs for text columns.",
                "Vocabulary and IDF statistics are fit-scope sensitive.",
                "Wide expansions change model capacity and interpretation.",
            ),
            how_buildml_uses=(
                "Session.text_features(...) fits count/TF-IDF/hashing vectorizers on train only.",
                "PreprocessRecipe(text=...) refits the same vectorizer families on each CV "
                "fold-train for independent model selection.",
                "Plans serialize into pipeline/checkpoint payloads for score-time replay.",
                "Missing text is treated as empty strings before vectorization.",
            ),
            interpretation_rules=(
                "Review max_features before claiming a metric gain from text expansion.",
                "Hashing collisions are irreversible; prefer TF-IDF when token names matter.",
                "High sparsity/width can dominate linear models without regularization.",
            ),
            assumptions=(
                "Token n-grams are a useful approximation for the prediction task.",
                "Train documents cover enough of the scoring vocabulary for the chosen width.",
            ),
            failure_modes=(
                "Fitting the vectorizer on all rows before splitting.",
                "Passing numeric columns as if they were text.",
                "Materializing unbounded vocabularies on large corpora without max_features.",
            ),
            anti_patterns=(
                "Tuning max_features on the test partition.",
                "Treating hashed feature indices as stable semantic tokens across runs with different widths.",
            ),
            worked_example_pattern=(
                "Use TF-IDF to classify support tickets. A product name occurs only in test, "
                "while the training vocabulary contains common error terms.",
                "The unseen word follows the fitted vectorizer's vocabulary policy. Recomputing "
                "the vocabulary or document frequencies on test would change the feature space.",
                "Inspect sparse feature dimensions and test an unseen-word input. Fit the "
                "vectorizer inside each training fold when selecting a model.",
            ),
            related_concepts=("feature-schema", "leakage-boundary", "feature-scaling"),
        ),
        _note(
            key="custom-transforms",
            title="Custom transforms",
            summary="Registered callables may extend preparation when they honor the train-fit contract and a stable output schema.",
            definition=(
                "A custom transform is a named pair of fit/transform callables registered with BuildML. "
                "Fit may inspect training rows only; transform applies the frozen artifact to any partition."
            ),
            intuition=(
                "If your task needs a calculation that BuildML does not provide, register the fit "
                "and transform steps. Learn any settings from train and reuse them for "
                "validation, test, and scoring."
            ),
            formal_idea=(
                "Registration stores fit: X_train → A and transform: (X, A) → X'. Leakage occurs if fit "
                "reads holdout rows or labels that should not define A. Persistence requires a picklable A "
                "and a still-registered transform name for replay."
            ),
            why_it_matters=(
                "Professionals need escape hatches without abandoning Session leakage rules.",
                "Unregistered or non-serializable artifacts break checkpoint/pipeline reload.",
                "Schema drift in transform outputs breaks estimator feature contracts.",
            ),
            how_buildml_uses=(
                "Session.register_transform / apply_custom_transform enforce train-only fit scope.",
                "Fitted CustomTransformPlan objects travel in plans.joblib when serializable.",
                "Score-time apply_preprocess_plans requires the name to remain registered.",
            ),
            interpretation_rules=(
                "Read the registered description and output column contract before trusting reload.",
                "Treat caller-owned fit logic as unaudited beyond partition scope checks.",
            ),
            assumptions=(
                "The registered fit function does not reach outside the provided train frame.",
                "Transform preserves row alignment and a stable column contract.",
            ),
            failure_modes=(
                "Fitting with holdout statistics inside the callable.",
                "Returning a differently indexed frame from transform.",
                "Forgetting to re-register before loading a pipeline in a new process.",
            ),
            anti_patterns=(
                "Closing over global mutable state that changes between fit and score.",
                "Marking serializable=True for unpicklable artifacts.",
            ),
            worked_example_pattern=(
                "Register a transform that subtracts the median of a sensor column. Its fit "
                "function records a train median of 12.",
                "A held-out value of 15 transforms to 3 even if the holdout median is 18. The "
                "transform uses the frozen fitted value.",
                "Check row alignment, output names, and reproducibility before adding the "
                "transform to a workflow.",
            ),
            related_concepts=("leakage-boundary", "feature-schema", "reproducibility"),
        ),
        _note(
            key="dry-run-plans",
            title="Dry-run plans",
            summary="Dry-run previews intended operations, prerequisites, and leakage notes without mutating Session state.",
            definition=(
                "A dry-run is a read-only preview that resolves catalog operations against current Session "
                "state and reports availability, blockers, estimated effects, and known leakage risks."
            ),
            intuition=(
                "Before running a transform, preview its prerequisites, effects, and leakage "
                "risks. The preview leaves the Session and its history as they were."
            ),
            formal_idea=(
                "Dry-run maps an operation (or sequence) through the explanation catalog and workflow "
                "resolver. It does not execute side effects; availability ≠ appropriateness."
            ),
            why_it_matters=(
                "Large or irreversible steps benefit from an explicit preview.",
                "Blocked prerequisites are cheaper to fix before a failed fit.",
                "Teaching and review flows need a non-mutating inspection surface.",
            ),
            how_buildml_uses=(
                "Session.dry_run(...) returns a DryRunReport without appending history.",
                "Default previews focus on likely next transform/model/split/inspect steps.",
                "Unresolved risks from history heuristics are attached to the report.",
            ),
            interpretation_rules=(
                "Treat blocked reasons as API prerequisites, not domain advice.",
                "Re-run dry-run after state changes; stale previews are not cached as truth.",
            ),
            assumptions=(
                "The operation catalog and resolver accurately describe current public Session methods.",
            ),
            failure_modes=(
                "Interpreting available as recommended.",
                "Expecting dry-run to simulate numeric outputs of transforms.",
            ),
            anti_patterns=(
                "Using dry-run as a substitute for holdout evaluation.",
            ),
            worked_example_pattern=(
                "Preview imputation followed by fitting on a Session whose rows are loaded but "
                "unsplit.",
                "The preview can show that the split requirement is missing and warn about "
                "fitting preprocessing on the wrong rows. The Session data and operation history "
                "remain unchanged.",
                "Create a split suited to your task, preview the same operations again, and run "
                "them after the stated requirements hold.",
            ),
            related_concepts=("leakage-boundary", "reproducibility", "diagnostic-uncertainty"),
        ),
        _note(
            key="operation-history",
            title="Operation history",
            summary="Versioned Session history records calls and state transitions; it is not proof of source lineage.",
            definition=(
                "Operation history is an ordered, JSON-safe log of Session method calls with parameters, "
                "decision origin, warnings, and before/after workflow state."
            ),
            intuition=(
                "The history records the order of calls, the arguments supplied, and the warnings "
                "raised. Save the input data identity if someone will need to trace the run back "
                "to its source."
            ),
            formal_idea=(
                "Each record is a schema-versioned event. summarize_history aggregates counts and surfaces "
                "heuristic unresolved risks; walkthrough joins the same log to resolver statuses."
            ),
            why_it_matters=(
                "Debugging and teaching need a reconstructable call sequence.",
                "Checkpoints persist history so mid-loop reentry keeps context.",
                "Warnings mentioning leakage or lineage deserve explicit review.",
            ),
            how_buildml_uses=(
                "Most state-changing Session methods append history records.",
                "Session.summarize_history() returns counts, recent ops, and unresolved risks.",
                "Explain/walkthrough surfaces read history without recursively logging themselves.",
            ),
            interpretation_rules=(
                "Absence of a warning is not absence of risk.",
                "Decision origin labels automatic vs explicit choices; review automatic ones.",
            ),
            assumptions=(
                "Callers use Session methods rather than silently mutating underlying frames.",
            ),
            failure_modes=(
                "External edits to data without recording a Session operation.",
                "Treating history as a compliance audit of data provenance.",
            ),
            anti_patterns=(
                "Clearing history to hide experimental dead-ends before handoff.",
            ),
            worked_example_pattern=(
                "A teammate asks which rows and cutoff produced a report. Read the history entry "
                "and compare it with the report's recorded partition and parameters.",
                "The latest call may be different from the one quoted. Its sequence and arguments "
                "let you distinguish the runs.",
                "Record the relevant sequence with the result. Keep the fitted artifact or report "
                "when someone needs the full output later.",
            ),
            related_concepts=("reproducibility", "leakage-boundary", "dry-run-plans"),
        ),
    )
}

