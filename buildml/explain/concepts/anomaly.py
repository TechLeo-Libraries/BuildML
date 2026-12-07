# ruff: noqa: E501
"""Anomaly / fraud detection concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

ANOMALY_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="anomaly-train-fit-holdout-score",
            title="Anomaly train-fit / holdout-score",
            summary="Fit the detector on train only; score and flag holdout rows with a frozen plan: never refit on evaluation partitions.",
            definition=(
                "Train-fit / holdout-score is the leakage-safe anomaly contract: "
                "estimate a detector (and usually a threshold) on the training "
                "partition, freeze the AnomalyPlan, and score validation/test rows "
                "without updating that detector."
            ),
            intuition=(
                "If you redraw the anomaly boundary using the exam answers, the exam "
                "no longer measures generalization. Fit the ruler on train; measure "
                "holdout points with that frozen ruler."
            ),
            formal_idea=(
                "Let f_train be a detector fit on X_train (or a normal-only subset). "
                "For partition P, scores s_P = score(f_train, X_P) with higher s more "
                "anomalous; flags ŷ_P = 1[s_P ≥ τ] for a disclosed threshold τ."
            ),
            why_it_matters=(
                "Refitting on all rows contaminates holdout alert rates and ranking metrics.",
                "Teaching and model cards need explicit fit-partition and threshold disclosures.",
            ),
            how_buildml_uses=(
                "session.anomaly.fit requires a SplitPlan and fits on train only.",
                "session.anomaly.score / session.anomaly.evaluate reuse the frozen AnomalyPlan.",
                "Novelty mode further restricts fit rows to a normal-only train subset.",
            ),
            interpretation_rules=(
                "Read partition name, threshold policy, and alert_rate beside every metric.",
                "Train-partition metrics are optimistic for threshold selection.",
            ),
            assumptions=(
                "A disjoint SplitPlan exists before session.anomaly.fit.",
                "Feature columns are numeric and imputed before distance-based methods.",
            ),
            failure_modes=(
                "Fitting detectors on the full frame before splitting.",
                "Treating EDA IsolationForest screens as a fitted AnomalyPlan.",
            ),
            anti_patterns=(
                "Calling sklearn fit_predict on concatenated train+test for 'evaluation'.",
            ),
            worked_example_pattern=(
                "Fit a detector and set its threshold using last month's sensor readings. Score "
                "this month's readings with the same plan.",
                "If last month triggered 2 alerts per 100 rows and this month triggers 9, the "
                "change was measured with one fixed rule.",
                "Check whether the input population or instrumentation changed. Fit a new rule on "
                "a separate training window if you decide to recalibrate.",
            ),
            related_concepts=("leakage-boundary", "evaluation-partitions", "anomaly-threshold-alert-rate"),
        ),
        _note(
            key="anomaly-threshold-alert-rate",
            title="Thresholds and alert rates",
            summary="Anomaly flags require an explicit threshold; alert rate is the fraction flagged and must be reported with every operational claim.",
            definition=(
                "The threshold turns scores into binary alerts. The alert rate is the "
                "fraction of scored rows at or above that cutoff. Contamination and "
                "quantile policies record how the threshold was chosen from train scores."
            ),
            intuition=(
                "Without a disclosed cut, 'anomaly' is just a ranking. Operations need "
                "to know how many alarms fire: and that holdout rates can drift."
            ),
            formal_idea=(
                "Policies include contamination (τ ≈ Q_{1-c}(s_train)), quantile, "
                "absolute score_threshold, and decision_zero for One-Class SVM. "
                "Scores are oriented so higher means more anomalous."
            ),
            why_it_matters=(
                "Silent thresholding hides trade-offs between precision and recall.",
                "Comparing detectors without alert_rate confuses ranking quality with operating point.",
            ),
            how_buildml_uses=(
                "AnomalyPlan stores threshold_, threshold_policy, and train_alert_rate_.",
                "session.anomaly.score / session.anomaly.evaluate always report alert_rate and threshold.",
                "override_threshold can change a single call without mutating the plan.",
            ),
            interpretation_rules=(
                "Prefer validation/test alert rates for operational claims.",
                "When labels are available, read alert rate with average precision and precision or recall at the review cutoff.",
            ),
            assumptions=(
                "Train score distribution is a reasonable calibration reference.",
                "Score orientation (higher = more anomalous) is understood by consumers.",
            ),
            failure_modes=(
                "Publishing flags without threshold or alert_rate.",
                "Assuming holdout alert_rate equals the contamination prior.",
            ),
            anti_patterns=(
                "Retuning τ on the test partition after peeking at labels.",
            ),
            worked_example_pattern=(
                "A single detector scores 200 held-out records. The frozen cutoff flags 12 of "
                "them.",
                "The alert rate is 6%. If a review team can handle only 5 alerts per 100 records, "
                "this operating point exceeds its capacity on this sample.",
                "Compare thresholds on validation data using both the review budget and known "
                "missed anomalies. Freeze the chosen cutoff for test.",
            ),
            related_concepts=("anomaly-train-fit-holdout-score", "anomaly-imbalance-metrics"),
        ),
        _note(
            key="anomaly-novelty-vs-unsupervised",
            title="Novelty vs unsupervised anomaly modes",
            summary="Unsupervised fits on all train rows; novelty fits on a disclosed normal-only train subset: different assumptions, same holdout score contract.",
            definition=(
                "Unsupervised anomaly detection estimates unusualness from a train "
                "mixture that may already contain anomalies (contamination prior). "
                "Novelty / normal-only mode fits exclusively on rows labeled normal, "
                "then scores new rows for departure from that normal class."
            ),
            intuition=(
                "Unsupervised asks 'what looks rare in this bag?'; novelty asks "
                "'does this look unlike the clean examples I trained on?'"
            ),
            formal_idea=(
                "Unsupervised: f ← fit(X_train). Novelty: f ← fit(X_train[y=normal]). "
                "Both freeze f for holdout scoring. Novelty is semi-supervised in the "
                "label-for-normal sense; representation learning is a separate task."
            ),
            why_it_matters=(
                "Using novelty without a honest normal-only subset leaks anomalies into the fit.",
                "Contamination priors are meaningless if the fit subset was already filtered clean.",
            ),
            how_buildml_uses=(
                "mode='unsupervised' vs mode='novelty' on session.anomaly.fit.",
                "novelty requires normal_label_column (or a single target role) and normal_label_value.",
                "Catalog and guides disclose the normal-only contract explicitly.",
            ),
            interpretation_rules=(
                "State which mode was used beside every alert_rate.",
                "Do not call novelty 'unlabeled' when normal labels selected the fit rows.",
            ),
            assumptions=(
                "For novelty, normal labels on train are trusted enough to define the fit subset.",
                "Feature space remains comparable between fit and score partitions.",
            ),
            failure_modes=(
                "Novelty with polluted 'normal' labels.",
                "Confusing novelty with supervised fraud classification.",
            ),
            anti_patterns=(
                "Filtering to normal on train and then claiming a fully unsupervised detector.",
            ),
            worked_example_pattern=(
                "Suppose machine logs contain 800 confirmed normal windows and 200 unreviewed "
                "ones. Fit a novelty detector using the confirmed normal training rows.",
                "A high score means a row is unlike the normal reference. An unsupervised "
                "detector trained on the mixed pool learns a different reference.",
                "Compare both on the same later windows with verified labels. Use novelty mode "
                "when the normal set represents the conditions you expect to monitor.",
            ),
            related_concepts=("anomaly-train-fit-holdout-score", "anomaly-eda-boundary"),
        ),
        _note(
            key="anomaly-imbalance-metrics",
            title="Evaluating rare anomalies",
            summary="For rare anomalies, pair average precision with the number of faults found and the alert volume.",
            definition=(
                "Average precision summarizes precision as recall increases down the ranked "
                "list. Precision and recall at a threshold or cutoff describe the alerts "
                "you would act on. Report alert rate and the fraction of true anomalies "
                "alongside these numbers."
            ),
            intuition=(
                "If faults make up 1% of the data, a model that calls every reading "
                "normal has 99% accuracy and finds zero faults. Check how many faults "
                "the alerts find and how much review they require."
            ),
            formal_idea=(
                "Average precision sums precision at each score threshold weighted by "
                "the increase in recall at that threshold. A trapezoidal area under the "
                "precision-recall curve uses a different interpolation. At threshold τ, "
                "precision and recall use the rows with scores at least τ."
            ),
            why_it_matters=(
                "The fraction of faults in the population affects precision and review volume.",
                "Use the same holdout rows to compare supervised and unsupervised detectors.",
            ),
            how_buildml_uses=(
                "session.anomaly.evaluate fills labeled_metrics when a label/target is available.",
                "Disclosures warn when positive_rate is low.",
                "Supervised mode fits HistGradientBoostingClassifier; unsupervised modes "
                "use labels for evaluation only.",
            ),
            interpretation_rules=(
                "Report the fraction of true anomalies and the fraction of rows flagged.",
                "Read ranking scores alongside the recall achieved within the review budget.",
            ),
            assumptions=(
                "The positive label identifies the event you want to detect.",
                "The holdout prevalence and label quality reflect the evaluation task.",
            ),
            failure_modes=(
                "Reporting accuracy alone on imbalanced fraud data.",
                "Tuning k or τ on the test partition after seeing labels.",
            ),
            anti_patterns=(
                "Generalizing a score from one labeled batch to a different deployment population.",
            ),
            worked_example_pattern=(
                "A detector flags 20 of 1,000 readings, including 6 of the 10 known faults.",
                "Precision is 6/20 or 30%, recall is 6/10 or 60%, and the alert rate is 2%. A "
                "detector that flags nothing would still have 99% accuracy.",
                "Use the ranked precision-recall results to compare detectors, then choose an "
                "alert threshold on validation data that matches review capacity.",
            ),
            related_concepts=("anomaly-threshold-alert-rate", "evaluation-partitions"),
        ),
        _note(
            key="anomaly-eda-boundary",
            title="Anomaly product vs EDA IsolationForest",
            summary="EDA IsolationForest is a descriptive screen; session.anomaly.fit produces a leakage-safe AnomalyPlan with score/flag/evaluate and bundles.",
            definition=(
                "The anomaly product boundary separates descriptive EDA multivariate "
                "IsolationForest screens (and preprocess outlier fences) from the "
                "Session anomaly path that fits a train-only AnomalyPlan, scores "
                "holdout partitions, and persists buildml.anomaly_bundle.v1."
            ),
            intuition=(
                "A dashboard spike chart is a flashlight; a fitted AnomalyPlan is a "
                "calibrated ruler you can reload and apply without refitting."
            ),
            formal_idea=(
                "EDA screens may call IsolationForest on the visible table without a "
                "SplitPlan contract. AnomalyPlan requires assert_fit_partition(train) "
                "and freeze-for-score semantics."
            ),
            why_it_matters=(
                "Promoting EDA screens to production detectors hides leakage and threshold policy.",
                "ClusterPlan labels are structure signals, not anomaly flags: keep APIs separate.",
            ),
            how_buildml_uses=(
                "session.anomaly.fit / session.anomaly.score / session.anomaly.evaluate / anomaly bundles.",
                "Docs and overlays explicitly refuse to equate EDA IF with AnomalyPlan.",
                "handle_outliers remains a preprocess fence path.",
            ),
            interpretation_rules=(
                "Use EDA to screen and explore unusual rows; use session.anomaly.fit to fit a detector and evaluate held-out scores.",
                "Cite bundle format when shipping a detector artifact.",
            ),
            assumptions=(
                "Users understand screens vs plans.",
            ),
            failure_modes=(
                "Exporting EDA anomaly_rate as a production alert policy.",
                "Loading an unsupervised cluster bundle as an anomaly detector.",
            ),
            anti_patterns=(
                "Renaming EDA IsolationForest output columns to is_anomaly without a plan.",
            ),
            worked_example_pattern=(
                "An exploratory outlier screen flags a batch of unusual sensor readings. You want "
                "a rule you can use on next week's data.",
                "The screen identifies rows to inspect. A train-fitted anomaly plan supplies a "
                "saved detector and threshold that you can apply unchanged to future "
                "observations.",
                "Set aside next week's equivalent as a holdout and measure alert volume and "
                "labeled errors before using the detector routinely.",
            ),
            related_concepts=("anomaly-train-fit-holdout-score", "unsupervised-train-fit-holdout-assign"),
        ),
        _note(
            key="anomaly-bundle-boundary",
            title="Anomaly bundle boundary",
            summary="Anomaly plans persist as buildml.anomaly_bundle.v1: complementary to Session checkpoints and Torch/RAG/unsupervised bundles.",
            definition=(
                "The anomaly bundle boundary is the contract that a train-fitted "
                "AnomalyPlan (estimator, features, threshold, alert-rate disclosures) "
                "is stored under buildml.anomaly_bundle.v1, separate from Session "
                "workflow checkpoints and from Torch/RAG/unsupervised/classical artifacts."
            ),
            intuition=(
                "Saving your notebook (checkpoint) does not shelf the detector; "
                "saving the detector does not restore the dataset."
            ),
            formal_idea=(
                "Bundle layout: meta.json + anomaly_plan.joblib. Session checkpoints "
                "may carry classical preprocess plans but do not embed AnomalyPlan."
            ),
            why_it_matters=(
                "The same score can have a different meaning under another detector or threshold. Keep the scoring mode and cutoff with the fitted detector.",
            ),
            how_buildml_uses=(
                "session.anomaly.save_bundle / session.anomaly.load_bundle on Session.",
            ),
            interpretation_rules=(
                "After session.anomaly.load_bundle, rebuild or reload the tabular Session separately if needed.",
                "Confirm feature columns still exist before session.anomaly.score.",
            ),
            assumptions=(
                "joblib can serialize the sklearn estimator in the plan.",
                "Feature schema at score time matches the plan columns.",
            ),
            failure_modes=(
                "Expecting checkpoint_load to restore session.anomaly.fit state.",
                "Loading a Torch/RAG/unsupervised bundle as anomaly.",
            ),
            anti_patterns=(
                "Hand-copying only scores without threshold/mode disclosures.",
            ),
            worked_example_pattern=(
                "Save a fitted anomaly detector, then score five fixed validation rows before and "
                "after loading the anomaly bundle.",
                "Compare both the scores and alert decisions. Matching the scores alone would "
                "miss a changed threshold or comparison rule.",
                "Keep the matching feature list and threshold with the detector. Use a Session "
                "checkpoint as well if you need to resume splitting or preprocessing.",
            ),
            related_concepts=("anomaly-train-fit-holdout-score", "anomaly-eda-boundary"),
        ),
        _note(
            key="anomaly-isolation-forest",
            title="Isolation Forest (sklearn backend)",
            summary="Tree ensembles that isolate anomalies via random splits: fast, scale-friendly default in the sklearn backend.",
            definition=(
                "Isolation Forest scores points by how quickly random partition trees "
                "can isolate them; shorter paths imply higher anomaly scores. BuildML "
                "routes method='isolation_forest' through the sklearn backend with "
                "train-only fit and disclosed threshold policies."
            ),
            intuition="Weird points get separated from the crowd in fewer random cuts.",
            formal_idea="Anomaly score decreases as the normalized average isolation path length increases.",
            why_it_matters=("Strong default for tabular multivariate anomaly without labels.",),
            how_buildml_uses=(
                "session.anomaly.fit(method='isolation_forest', backend='sklearn').",
                "See session.anomaly.capability_matrix() for modes and score calibration.",
            ),
            interpretation_rules=("Higher score = more anomalous after orientation disclosure.",),
            assumptions=("Numeric features; contamination or quantile threshold chosen on train.",),
            failure_modes=("High-dimensional sparse data without scaling.",),
            anti_patterns=("Fitting on train+test before split.",),
            worked_example_pattern=(
                "Train on a cloud of ordinary vibration and temperature readings. Score a "
                "held-out reading far from that cloud and one near its center.",
                "A point quickly separated by random splits tends to receive a higher anomaly "
                "score. Use labeled fault outcomes to see whether the model's ranking is useful.",
                "Compare alert precision at your review budget and check a range of operating "
                "conditions before freezing the threshold.",
            ),
            related_concepts=("anomaly-train-fit-holdout-score", "anomaly-threshold-alert-rate"),
        ),
        _note(
            key="anomaly-lof",
            title="Local Outlier Factor (sklearn backend)",
            summary="Density-relative anomaly scores: flags points much sparser than their neighbours.",
            definition=(
                "LOF compares local reachability density of a point to that of its "
                "k-nearest neighbours. method='lof' on backend='sklearn' fits on train "
                "only. BuildML negates sklearn's score_samples output so larger values mean more unusual."
            ),
            intuition="A point in a sparse neighbourhood among dense neighbours looks suspicious.",
            formal_idea="LOF divides the mean local reachability density of the neighbours by the point’s local reachability density.",
            why_it_matters=("Captures local density deviations that global methods miss.",),
            how_buildml_uses=("session.anomaly.fit(method='lof', n_neighbors=20).",),
            interpretation_rules=("Tune n_neighbors with feature scale and expected cluster size.",),
            assumptions=("Meaningful distance metric after scaling.",),
            failure_modes=("Curse of dimensionality with too many weak features.",),
            anti_patterns=("Using LOF on unscaled mixed-scale columns.",),
            worked_example_pattern=(
                "Train on readings from a busy line and a quieter line. A new reading is far from "
                "the first line but close to its neighbors on the quieter line.",
                "Local outlier factor compares density with nearby points. A reading in a sparse "
                "but consistent neighborhood can be ordinary for that neighborhood.",
                "Vary the number of neighbors on validation data. Check whether rare operating "
                "modes form their own supported neighborhoods.",
            ),
            related_concepts=("anomaly-isolation-forest", "anomaly-threshold-alert-rate"),
        ),
        _note(
            key="anomaly-one-class-svm",
            title="One-Class SVM (sklearn backend)",
            summary="Learn a tight boundary around normal train data; points outside score as anomalies.",
            definition=(
                "One-Class SVM learns a decision boundary from the training distribution. "
                "With the RBF kernel this boundary can be nonlinear in the input space. "
                "The decision_zero policy in BuildML flags rows when the estimator's "
                "decision function is zero or below."
            ),
            intuition="Draw the smallest fence around normal examples; outsiders are anomalies.",
            formal_idea="Fit a boundary in the kernel feature space. Under standard conditions, nu bounds the fraction of training errors from above and the fraction of support vectors from below.",
            why_it_matters=("Useful when normal class is compact and anomalies are far in feature space.",),
            how_buildml_uses=(
                "session.anomaly.fit(method='one_class_svm', kernel='rbf').",
            ),
            interpretation_rules=("Kernel and ν strongly affect boundary tightness.",),
            assumptions=("Scaled numeric features; reasonable ν or contamination prior.",),
            failure_modes=("Slow on large n; poor with high-dimensional sparse text.",),
            anti_patterns=("Using default RBF without scaling.",),
            worked_example_pattern=(
                "Fit an RBF one-class SVM to confirmed normal sensor windows. Look at a new "
                "window on each side of the learned boundary.",
                "Under the decision-zero rule, the sign of the estimator's decision function "
                "distinguishes inside from outside. The native anomaly score orientation and "
                "threshold tell you which values produce alerts.",
                "Check the stored threshold policy and scale numeric inputs from train. Compare "
                "the alert rate on labeled normal holdout rows before choosing the model.",
            ),
            related_concepts=("anomaly-novelty-vs-unsupervised", "anomaly-threshold-alert-rate"),
        ),
        _note(
            key="anomaly-pyod-hbos-copod-ecod",
            title="PyOD HBOS / COPOD / ECOD (anomaly-industry backend)",
            summary="Histogram- and copula-based PyOD detectors for fast multivariate scoring when buildml[anomaly-industry] is installed.",
            definition=(
                "HBOS assumes feature independence in histogram bins; COPOD uses "
                "empirical copula outlier scores; ECOD uses empirical cumulative "
                "distribution tails. All route through backend='pyod' with train-only fit."
            ),
            intuition="Each method asks how extreme this point is along one or many marginal or copula views.",
            formal_idea="Combine feature histogram or empirical tail evidence into an outlier score. The score does not measure the probability of a fault.",
            why_it_matters=("Cheap strong baselines beyond sklearn trio when PyOD extra is present.",),
            how_buildml_uses=(
                "session.anomaly.fit(backend='pyod', method='hbos'|'copod'|'ecod').",
            ),
            interpretation_rules=("Check pyod available flag in session.anomaly.capability_matrix().",),
            assumptions=("Numeric matrix; PyOD installed.",),
            failure_modes=("Missing buildml[anomaly-industry] raises MissingExtraError.",),
            anti_patterns=("Claiming PyOD path without the extra installed.",),
            worked_example_pattern=(
                "Compare histogram and tail-based detectors for a pair of sensor measurements. "
                "Each measurement can look ordinary on its own even when the pair is unusual.",
                "HBOS uses per-feature histograms and can miss a rare combination of common "
                "values. A large tail score describes unusualness under the learned score.",
                "Use held-out unusual combinations as well as single-feature extremes when "
                "selecting the detector.",
            ),
            related_concepts=("anomaly-isolation-forest", "anomaly-train-fit-holdout-score"),
        ),
        _note(
            key="anomaly-autoencoder",
            title="Tabular autoencoder reconstruction error (torch backend)",
            summary="An autoencoder fits on training rows and scores new rows by their mean squared reconstruction error.",
            definition=(
                "The Torch autoencoder learns to reconstruct training inputs. Use novelty "
                "mode to fit on verified normal rows. A larger mean squared error "
                "across the features of a row gives a higher anomaly score."
            ),
            intuition="If the model cannot reconstruct a row well, that row did not look like training normals.",
            formal_idea="Square each feature residual and average the squared residuals within the row.",
            why_it_matters=("Nonlinear alternative to distance-based sklearn/PyOD paths.",),
            how_buildml_uses=("session.anomaly.fit(backend='torch', method='autoencoder', ae_epochs=...).",),
            interpretation_rules=("Read torch_present and epochs/disclosures in AnomalyPlan.",),
            assumptions=("Scaled numeric features; torch installed.",),
            failure_modes=("Under-trained AE; tiny train sets.",),
            anti_patterns=("Scoring before scaling or with mismatched feature columns.",),
            worked_example_pattern=(
                "Train an autoencoder on typical equipment windows, then score ordinary and "
                "faulty held-out examples using reconstruction error.",
                "Errors of 0.02 and 0.48 suggest the second window was harder to reconstruct. Use "
                "verified fault labels if you need to distinguish fault types.",
                "Check which features contribute to the error and compare alerts with verified "
                "faults on validation data before setting a cutoff.",
            ),
            related_concepts=("anomaly-novelty-vs-unsupervised", "anomaly-threshold-alert-rate"),
        ),
    )
}
