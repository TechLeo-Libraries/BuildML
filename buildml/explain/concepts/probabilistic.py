# ruff: noqa: E501
"""Bayesian / probabilistic ML concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

PROBABILISTIC_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="probabilistic-uncertainty",
            title="Session Bayesian / probabilistic uncertainty path",
            summary="Fit sklearn BayesianRidge / GP / GaussianNB with predictive std/proba and optional train-only split conformal intervals.",
            definition=(
                "Probabilistic ML in BuildML fits uncertainty-aware sklearn "
                "estimators on the Session train partition, exposes predictive "
                "standard deviations or class probabilities, and optionally "
                "calibrates distribution-free intervals via split conformal "
                "carved from train only."
            ),
            intuition=(
                "Instead of a single point guess, the model also says how wide "
                "its uncertainty band is: and conformal wraps that band so "
                "coverage claims do not rely only on Gaussian assumptions."
            ),
            formal_idea=(
                "BayesianRidge / GP posterior predictive N(μ(x), σ²(x)); "
                "split conformal: q̂ = Rank⌈(n+1)(1−α)⌉ of |y−ŷ| on a train "
                "calibration carve; interval [ŷ−q̂, ŷ+q̂]."
            ),
            why_it_matters=(
                "Point metrics alone hide overconfidence.",
                "Using validation/test to calibrate intervals is leakage.",
            ),
            how_buildml_uses=(
                "session.probabilistic.fit → session.probabilistic.predict_interval / session.probabilistic.evaluate.",
                "Classical Session.calibration() remains for classical fit(...) classifiers.",
            ),
            interpretation_rules=(
                "Read NLL, interval_coverage / set_coverage, mean width, disclosures.",
                "Disclosures state this is not PyMC/Stan MCMC.",
            ),
            assumptions=(
                "Numeric non-null features; one target; split present; "
                "enough train rows for an optional conformal carve.",
            ),
            failure_modes=(
                "Too few train rows for conformal; GP cost on large n; "
                "claiming MCMC posterior samples from sklearn estimators.",
            ),
            anti_patterns=(
                "Calibrating conformal on Session test.",
                "Advertising a probabilistic-programming platform.",
            ),
            worked_example_pattern=(
                "Two machines have the same predicted demand of 15 units. Their prediction "
                "intervals are [13, 17] and [6, 24].",
                "The point estimates match but the second interval is wider. An interval is "
                "useful only in the context of its coverage target and evaluation population.",
                "Check coverage and width on held-out outcomes, including machines with less "
                "training data.",
            ),
            related_concepts=(
                "probabilistic-bayesian-ridge",
                "probabilistic-split-conformal",
                "probabilistic-bundle-boundary",
                "leakage-boundary",
                "diagnostic-uncertainty",
            ),
        ),
        _note(
            key="probabilistic-bayesian-ridge",
            title="BayesianRidge predictive mean and std",
            summary="sklearn BayesianRidge returns posterior predictive mean and std under a Gaussian linear model.",
            definition=(
                "estimator='bayesian_ridge' fits sklearn.linear_model.BayesianRidge "
                "and uses predict(..., return_std=True) for posterior predictive "
                "uncertainty under the model's Gaussian assumptions."
            ),
            intuition=(
                "A linear model that also estimates how noisy its own coefficients "
                "are, then turns that into a per-row uncertainty band."
            ),
            formal_idea=(
                "Approximate Bayesian linear regression with Gamma priors on "
                "precision; predictive variance from the posterior."
            ),
            why_it_matters=(
                "The predictive spread can distinguish cases with the same predicted mean. Its usefulness depends on how well the model describes the prediction errors.",
            ),
            how_buildml_uses=(
                "session.probabilistic.fit(estimator='bayesian_ridge'); "
                "interval_method may combine posterior_std with split_conformal.",
            ),
            interpretation_rules=(
                "Gaussian log likelihood and model-based intervals depend on the fitted Normal model. "
                "Check coverage and width on holdout. Conformal coverage uses different assumptions, including exchangeability.",
            ),
            assumptions=("Linear-ish relationships; numeric target.",),
            failure_modes=("Strong nonlinearity; heteroscedasticity extremes.",),
            anti_patterns=("Calling BayesianRidge a full hierarchical Bayes model.",),
            worked_example_pattern=(
                "Fit a Bayesian ridge model and request predictive standard deviations for "
                "familiar and unusual input rows.",
                "Two rows with predicted means of 10 can have standard deviations of 1 and 4. "
                "Under the fitted model the second prediction is less precise.",
                "Evaluate interval coverage on holdout. If comparing with a conformal interval, "
                "use the same coverage target and report widths.",
            ),
            related_concepts=(
                "probabilistic-uncertainty",
                "probabilistic-gaussian-process",
                "probabilistic-split-conformal",
            ),
        ),
        _note(
            key="probabilistic-gaussian-process",
            title="Gaussian process regressor / classifier",
            summary="GP regressor exposes return_std; GPC exposes predict_proba; both are sklearn GPs, not deep GPs.",
            definition=(
                "gaussian_process_regressor / gaussian_process_classifier wrap "
                "sklearn.gaussian_process with an RBF(+White) kernel and "
                "n_restarts_optimizer defaulting to 0 for deterministic runs."
            ),
            intuition=(
                "Nearby points share similar predictions; uncertainty grows away "
                "from observed train rows."
            ),
            formal_idea=(
                "GP prior over functions; posterior predictive at test x*."
            ),
            why_it_matters=("Non-linear uncertainty when BayesianRidge is too rigid.",),
            how_buildml_uses=(
                "session.probabilistic.fit(estimator='gaussian_process_regressor'|..._classifier).",
            ),
            interpretation_rules=(
                "GPs scale poorly with large n; disclosures note the cost.",
            ),
            assumptions=("Moderate train size; scaled numeric features help.",),
            failure_modes=("Large n; poorly scaled features; overclaiming deep GPs.",),
            anti_patterns=("Using GPs as a silent default on huge tables.",),
            worked_example_pattern=(
                "Fit a smooth response curve to sensor readings, then evaluate a row near dense "
                "training observations and one in a gap.",
                "The kernel controls similarity and lets nearby observations inform predictions. "
                "Predictive uncertainty often grows in the gap under the chosen model.",
                "Hold out contiguous input regions to check extrapolation and review whether the "
                "kernel and noise assumptions fit your data.",
            ),
            related_concepts=(
                "probabilistic-uncertainty",
                "probabilistic-bayesian-ridge",
            ),
        ),
        _note(
            key="probabilistic-split-conformal",
            title="Train-only split conformal intervals / sets",
            summary="MAPIE-style absolute-residual (regression) or 1−p(y) (classification) conformal carve from train only.",
            definition=(
                "For native split conformal, BuildML sets aside a random sample of the "
                "training rows for calibration. It chooses those rows without looking at "
                "the labels and fits the model on the rest. Validation and test stay separate."
            ),
            intuition=(
                "Keep a sealed envelope of train examples to measure how wrong "
                "the model is, then widen intervals enough to cover that error "
                "rate: without peeking at the test set."
            ),
            formal_idea=(
                "Sort the n calibration scores and take the kth smallest, where "
                "k = ceil((n + 1)(1 - alpha)). If k exceeds n, BuildML requires more "
                "calibration rows or a larger alpha for a finite cutoff. Regression adds "
                "and subtracts the cutoff from each point prediction. Classification "
                "includes class y when 1 - p(y) is at most the cutoff."
            ),
            why_it_matters=(
                "Distribution-free finite-sample coverage (exchangeability) "
                "without MAPIE as a hard dependency.",
            ),
            how_buildml_uses=(
                "session.probabilistic.fit(conformal=True) → session.probabilistic.predict_interval / evaluate coverage.",
            ),
            interpretation_rules=(
                "With 19 calibration rows and alpha=0.10, the cutoff is the 18th smallest "
                "score. Report observed coverage alongside interval width or the number "
                "of labels in the prediction set.",
                "Under exchangeability, the coverage guarantee applies across future "
                "cases as a whole. Measure coverage separately for any group you care about.",
            ),
            assumptions=(
                "Calibration and future examples are exchangeable under the chosen sampling design.",
                "For classification, the fit subset must contain every class in training.",
            ),
            failure_modes=(
                "A small calibration subset can make the requested coverage unattainable "
                "with a finite cutoff.",
                "Distribution shift or time dependence can break the exchangeability assumption.",
            ),
            anti_patterns=(
                "Using Session test to choose a cutoff or adjust the model.",
                "Fitting preprocessing on all of Session train before carving out calibration rows.",
            ),
            worked_example_pattern=(
                "Set aside 19 training rows for calibration. For 90% nominal coverage, use the "
                "18th smallest absolute residual as the split-conformal cutoff.",
                "If that residual is 3 and a new prediction is 12, the resulting symmetric "
                "interval is [9, 15]. The coverage argument depends on exchangeability.",
                "Report coverage and typical interval width on the separate holdout. Inspect "
                "groups or time periods where exchangeability may fail.",
            ),
            related_concepts=(
                "probabilistic-uncertainty",
                "leakage-boundary",
            ),
            references=("https://arxiv.org/abs/2107.07511",),
        ),
        _note(
            key="probabilistic-bundle-boundary",
            title="Probabilistic bundle boundary",
            summary="buildml.probabilistic_bundle.v1 stores ProbabilisticPlan; Session checkpoints do not embed it.",
            definition=(
                "A probabilistic bundle persists the estimator, conformal quantile, "
                "train carve indices, and class vocabulary. Session checkpoints "
                "persist data/roles/splits/history: not ProbabilisticPlan."
            ),
            intuition=(
                "Saving the lab notebook is not the same as saving the uncertainty "
                "model and its conformal ruler."
            ),
            formal_idea=(
                "Artifacts are complementary: checkpoint_load ↛ probabilistic model; "
                "session.probabilistic.load_bundle ↛ dataset rows."
            ),
            why_it_matters=("Keep the fitted model and its calibration together so a restored forecast uses the same interval calculation.",),
            how_buildml_uses=("session.probabilistic.save_bundle / session.probabilistic.load_bundle.",),
            interpretation_rules=("Read meta.json format buildml.probabilistic_bundle.v1.",),
            assumptions=("Feature/target columns still match at load time.",),
            failure_modes=("Expecting checkpoint_load to restore ProbabilisticPlan.",),
            anti_patterns=(
                "Treating federated or online bundles as probabilistic plans.",
            ),
            worked_example_pattern=(
                "Save a fitted probabilistic model and compare intervals or prediction sets on "
                "fixed held-out rows before and after loading.",
                "Matching point predictions alone would miss a changed conformal cutoff, alpha, "
                "or class mapping. Verify both bounds or all set labels.",
                "Record the calibration protocol and who the coverage statement applies to. Use "
                "the matching artifact when scoring new records.",
            ),
            related_concepts=("probabilistic-uncertainty", "federated-bundle-boundary"),
        ),
        _note(
            key="probabilistic-mapie",
            title="MAPIE conformal backend",
            summary="Optional MAPIE split/CV+/jackknife+ conformal via buildml[probabilistic-industry].",
            definition=(
                "backend='mapie' wraps MAPIE MapieRegressor / MapieClassifier "
                "for distribution-free intervals (regression) or prediction sets "
                "(classification). Split uses a train-only carve; CV+ and "
                "jackknife+ use Session train with internal resampling."
            ),
            intuition=(
                "Industry conformal tooling when you want CV+ or jackknife+ "
                "beyond the in-tree absolute-residual split recipe."
            ),
            formal_idea=(
                "Conformal prediction with MAPIE method='base' or 'plus'."
            ),
            why_it_matters=(
                "Honest industry defaults when MAPIE is installed.",
            ),
            how_buildml_uses=(
                "session.probabilistic.fit(backend='mapie', estimator='cv_plus', task='regression').",
            ),
            interpretation_rules=(
                "Read interval_coverage / set_coverage on holdout; disclosures note train-only fit.",
            ),
            assumptions=("Exchangeable scores; Session split present.",),
            failure_modes=("Missing extra; too-small train for MAPIE cv.",),
            anti_patterns=("Calibrating MAPIE on Session test.",),
            worked_example_pattern=(
                "Compare split conformal and CV+ on the same regression task with a held-out test "
                "partition.",
                "Both use training data for calibration or internal resampling. They can give "
                "different interval widths and computational costs at the same nominal coverage.",
                "Compare realized holdout coverage and width at the same alpha. Record which "
                "calibration procedure produced each interval.",
            ),
            related_concepts=("probabilistic-split-conformal", "probabilistic-uncertainty"),
        ),
        _note(
            key="probabilistic-ngboost",
            title="NGBoost predictive distributions",
            summary="Natural gradient boosting with Normal/Bernoulli predictive distributions.",
            definition=(
                "backend='ngboost' fits NGBRegressor / NGBClassifier and exposes "
                "pred_dist for NLL and CRPS (regression) plus optional in-tree "
                "conformal overlay carved from train."
            ),
            intuition=(
                "Gradient boosting that outputs a full predictive distribution, "
                "not just a point estimate."
            ),
            formal_idea=(
                "Natural gradient boosting toward a parametric predictive family."
            ),
            why_it_matters=(
                "Strong tabular uncertainty without MCMC.",
            ),
            how_buildml_uses=(
                "session.probabilistic.fit(backend='ngboost', estimator='ngboost_regressor').",
            ),
            interpretation_rules=("Read nll and crps in session.probabilistic.evaluate.",),
            assumptions=("Numeric features; enough train rows for boosting.",),
            failure_modes=("Missing ngboost extra; binary-only Bernoulli classifier path.",),
            anti_patterns=("Calling NGBoost a Bayesian MCMC posterior.",),
            worked_example_pattern=(
                "Compare two predictive distributions that have the same mean demand but "
                "different spreads. Evaluate them on held-out observations with a distribution "
                "score.",
                "A distribution assigning very low density to a common observed outcome can score "
                "poorly even when its mean is accurate. Width and placement both affect the "
                "assessment.",
                "Read negative log likelihood or CRPS alongside point error and empirical "
                "interval coverage.",
            ),
            related_concepts=("probabilistic-uncertainty", "diagnostic-uncertainty"),
        ),
    )
}
