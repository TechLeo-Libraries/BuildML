# ruff: noqa: E501
"""AutoML concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

AUTOML_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="automl-beyond-hpo",
            title="AutoML vs single-estimator hyperparameter search",
            summary="AutoML jointly searches model families and preprocess strategies; grid/optuna_search tune one fixed estimator.",
            definition=(
                "Single-estimator HPO (grid_search / randomized_search / optuna_search / "
                "evolutionary_search) "
                "sweeps parameters (and optional recipe knobs) for one chosen model. "
                "BuildML AutoML additionally ranks across a finite catalog of estimator "
                "families and discrete fold-local preprocess strategies under a trial budget."
            ),
            intuition=(
                "Tuning the dials on one radio is HPO. Trying several radios and several "
                "antenna setups under a time budget is AutoML: still not inventing new radios (NAS)."
            ),
            formal_idea=(
                "Select (f, r, θ) ∈ F × R × Θ_f maximizing selection score S on train-only "
                "evidence (CV / nested / validation), then refit on full train."
            ),
            why_it_matters=(
                "Operators confuse 'I ran Optuna' with 'I ran AutoML'.",
                "Teaching cards must disclose catalogs, budget, and non-NAS scope.",
            ),
            how_buildml_uses=(
                "session.automl.run searches families + recipe strategies.",
                "Session.grid_search / optuna_search remain the single-estimator path.",
                "Disclosures state finite catalogs and no causal claims.",
            ),
            interpretation_rules=(
                "Read best_family and best_recipe_strategy beside the score.",
                "Treat trial budgets as hard exploration caps.",
            ),
            assumptions=(
                "Catalogs cover common tabular sklearn families only.",
                "Predictive ranking: not causal identification.",
            ),
            failure_modes=(
                "Claiming NAS or fully automated science from this API.",
                "Ignoring limitations on catalog coverage.",
            ),
            anti_patterns=(
                "Running Session-global impute/scale then AutoML without the allow flag.",
            ),
            worked_example_pattern=(
                "A logistic model with tuned regularization scores 0.76 in validation. You also "
                "want to compare tree models and different preprocessing strategies.",
                "Single-model search explores logistic settings. AutoML can compare model "
                "families and recipes under a specified budget.",
                "Give candidates the same fold setup and metric. Report the tried candidates and "
                "evaluate the winner on the final holdout.",
            ),
            related_concepts=(
                "automl-recipe-strategy-search",
                "automl-selection-honesty",
                "leakage-boundary",
            ),
        ),
        _note(
            key="automl-recipe-strategy-search",
            title="Fold-local recipe strategy search",
            summary="AutoML can search discrete impute/scale/encode/select combinations as PreprocessRecipe strategies, refit per fold.",
            definition=(
                "A recipe strategy is a named PreprocessRecipe configuration (which steps "
                "and strategy enums). Unlike SAFE_RECIPE_KNOBS on a fixed recipe, strategy "
                "search chooses among discrete preprocess pipelines, each refit on fold-train "
                "only during selection."
            ),
            intuition=(
                "Instead of only asking 'how many features to keep?', also ask "
                "'should we scale? one-hot or ordinal?': but always fit those choices "
                "inside the training fold."
            ),
            formal_idea=(
                "For fold k, fit recipe r on train\\k, transform train\\k and fold k, "
                "fit f_θ, score fold k. Never use Session test rows."
            ),
            why_it_matters=(
                "Session-global prep before CV/search leaks fold-eval information.",
                "Recipe knobs alone cannot change impute/scale/encode strategy enums.",
            ),
            how_buildml_uses=(
                "session.automl.run(include_recipe_search=True) enumerates DEFAULT_RECIPE_STRATEGIES.",
                "Same LeakageError refusal as cv_score when Session-global plans exist.",
            ),
            interpretation_rules=(
                "Inspect best_recipe_strategy and the recipe dict on AutoMLPlan.",
                "Passthrough strategies assume a clean design matrix.",
            ),
            assumptions=("Strategies stay inside PreprocessRecipe capabilities.",),
            failure_modes=(
                "Expecting resample or arbitrary custom transforms inside recipe search.",
            ),
            anti_patterns=(
                "Fitting Session.impute/encode/scale on full train, then AutoML.",
            ),
            worked_example_pattern=(
                "Compare median imputation plus scaling with median imputation alone for a "
                "dataset with missing pressure readings.",
                "A fold-local strategy learns its median and scale on that fold's training rows. "
                "The strategy comparison includes the effect of preprocessing on the evaluation "
                "rows.",
                "Inspect the selected recipe and fold scores. Start from raw rows if an earlier "
                "Session step already fit preprocessing across the whole train partition.",
            ),
            related_concepts=(
                "automl-beyond-hpo",
                "leakage-boundary",
                "automl-selection-honesty",
            ),
        ),
        _note(
            key="automl-selection-honesty",
            title="AutoML selection modes and held-out evaluation",
            summary="cv / nested / validation rank candidates without touching Session test; confirm on test after freezing.",
            definition=(
                "selection='cv' ranks by train-fold CV; 'nested' adds an outer train "
                "estimate after inner selection; 'validation' ranks on the Session "
                "validation partition. Session test stays untouched during search."
            ),
            intuition=(
                "The development score chooses a candidate. Independent assessment estimates performance after that choice."
            ),
            formal_idea=(
                "θ* = argmax_θ S_select(θ); report S_outer or S_test(θ*) only after selection."
            ),
            why_it_matters=(
                "Using test for AutoML ranking is selection leakage.",
                "The best train-CV score can be optimistic because it was used to select the winner. A nested or independent assessment gives different evidence.",
            ),
            how_buildml_uses=(
                "session.automl.run(selection=...).",
                "session.automl.evaluate(partition='test') for post-selection confirmation.",
                "Nested outer_score_mean/std recorded on AutoMLPlan when selection='nested'.",
            ),
            interpretation_rules=(
                "Prefer nested or validation+test confirm for strong claims.",
                "Read limitations and disclosures on AutoMLResult.",
            ),
            assumptions=("SplitPlan train/validation/test partitions do not overlap.",),
            failure_modes=(
                "selection='validation' without a validation partition.",
                "Re-running AutoML after peeking at test metrics.",
            ),
            anti_patterns=(
                "Reporting the best trial's train-CV mean as final test performance.",
            ),
            worked_example_pattern=(
                "Run 30 trials and observe 0.83 on the inner folds for the winning configuration. "
                "The same search procedure averages 0.77 on outer folds.",
                "The 0.83 helped choose the winner. The 0.77 comes from outer evaluation rows "
                "that did not choose it.",
                "Report which estimate you are presenting. Fit the selected procedure and keep "
                "the final Session test aside until selection is complete.",
            ),
            related_concepts=(
                "automl-beyond-hpo",
                "cross-validation",
                "evaluation-partitions",
            ),
        ),
        _note(
            key="automl-bundle-boundary",
            title="AutoML bundles vs checkpoints and pipelines",
            summary="buildml.automl_bundle.v1 stores AutoMLPlan disclosures; checkpoints do not embed them.",
            definition=(
                "An AutoML bundle persists the selected AutoMLPlan (family/recipe "
                "disclosures + fitted estimator) and FitResult contract. Session "
                "checkpoints store data/roles/splits/history; classical pipelines store "
                "Session-global plans + estimator."
            ),
            intuition=(
                "Keep the fitted winner with its feature contract when handing off predictions. Preserve the data and partitions separately to reproduce the search."
            ),
            formal_idea=(
                "automl_bundle = (AutoMLPlan, FitResult?); checkpoint ⊄ automl_bundle."
            ),
            why_it_matters=(
                "Operators expect checkpoint_load to restore AutoMLPlan: it does not.",
            ),
            how_buildml_uses=(
                "session.automl.save_bundle / session.automl.load_bundle.",
                "Prefer save_pipeline when Session-global preprocess plans must travel.",
            ),
            interpretation_rules=(
                "Check meta.json format=buildml.automl_bundle.v1.",
            ),
            assumptions=("Feature columns match on load.",),
            failure_modes=("Incomplete bundle missing automl_plan.joblib.",),
            anti_patterns=("Treating AutoML bundles as Session checkpoints.",),
            worked_example_pattern=(
                "Save the model selected by AutoML with its fitted recipe. Reload the bundle and "
                "submit the same five raw records.",
                "Matching predictions show that the selected estimator and transformations were "
                "recovered together. Passing already processed records would exercise a different "
                "input contract.",
                "Record the expected raw columns, backend, and package versions. Keep a matching "
                "Session checkpoint to revisit the search workflow.",
            ),
            related_concepts=("automl-beyond-hpo", "ensemble-bundle-boundary"),
        ),
        _note(
            key="automl-industry-backends",
            title="Industry AutoML backends (FLAML / AutoGluon / Optuna depth)",
            summary=(
                "backend='native' searches fold-local recipes; backend='flaml'/'autogluon' "
                "delegates to industry adapters on train-only data with disclosed limits."
            ),
            definition=(
                "BuildML AutoML exposes backend='native' (grid/randomized/optuna/evolutionary), "
                "backend='optuna' (pruning, study persistence, optional multi-objective), and "
                "optional industry adapters FLAML / AutoGluon behind buildml[automl-industry]. "
                "Industry backends bypass fold-local PreprocessRecipe search because the "
                "third-party stack handles internal featurization."
            ),
            intuition=(
                "Native AutoML is a leakage-safe recipe × family search you control. "
                "Industry adapters trade that control for a broader selection of models under a time budget."
            ),
            formal_idea=(
                "Train-only fit: D_train → backend.search → θ*; Session test ∉ selection."
            ),
            why_it_matters=(
                "Operators expect AutoGluon/FLAML parity but still need Session leakage rules.",
                "Capability matrix must disclose nested-CV gaps on industry paths.",
            ),
            how_buildml_uses=(
                "session.automl.run(backend=...); session.automl.capability_matrix() for honest docs.",
                "export_comparison_metrics() for trial export.",
            ),
            interpretation_rules=(
                "Read config.backend and limitations on AutoMLResult.",
                "Do not compare industry inner scores directly to native fold-local trials.",
            ),
            assumptions=("Industry libs installed only when extra is present.",),
            failure_modes=(
                "Expecting nested selection on FLAML/AutoGluon backends.",
                "Claiming fold-local recipe search when backend is industry.",
            ),
            anti_patterns=(
                "Passing Session test rows into industry adapter fit.",
            ),
            worked_example_pattern=(
                "Compare a native recipe search with an optional AutoML adapter on the same "
                "labeled dataset.",
                "The adapter uses its own featurization and search controls. A nominally equal "
                "trial count need not represent equal time or identical preprocessing.",
                "Record the backend, time budget, and metric. Compare both on the same untouched "
                "holdout before reusing a winner.",
            ),
            related_concepts=(
                "automl-beyond-hpo",
                "automl-selection-honesty",
                "automl-recipe-strategy-search",
            ),
        ),
    )
}
