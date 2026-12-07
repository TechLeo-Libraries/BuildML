# ruff: noqa: E501
"""Recommendation systems concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

RECOMMENDER_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="recommender-collaborative-filtering",
            title="Collaborative filtering (user/item interactions)",
            summary=(
                "session.recommender.fit learns from train user–item interactions "
                "(neighborhood CF or matrix factorization) for top-K ranking."
            ),
            definition=(
                "Collaborative filtering predicts preferences from the "
                "interaction matrix alone: similar users or items, or latent "
                "factors (SVD/NMF), without requiring side features."
            ),
            intuition=(
                "People who liked the same things before will like similar "
                "things next; similar items co-occur for the same users."
            ),
            formal_idea=(
                "R ∈ R^{|U|×|I|} train-only; item_knn / user_knn via cosine; "
                "SVD/NMF: R ≈ UVᵀ."
            ),
            why_it_matters=(
                "Train-only matrix preserves holdout independence.",
                "Ranking metrics need a clear candidate catalog.",
            ),
            how_buildml_uses=(
                "session.recommender.fit(method='item_knn'|'user_knn'|'svd'|'nmf').",
            ),
            interpretation_rules=(
                "Prefer holdout Precision@K / Recall@K / nDCG@K / MAP@K.",
                "Known-item protocol: candidates ⊆ train items.",
            ),
            assumptions=(
                "user_column + item_column present; split present; enough overlap.",
            ),
            failure_modes=(
                "Cold users/items; tiny catalogs; popularity collapse.",
            ),
            anti_patterns=(
                "Fitting on full-frame interactions including test.",
                "Calling this a Netflix-scale recsys platform.",
                "Confusing with RAG retrieve or EDA Recommendation Findings.",
            ),
            worked_example_pattern=(
                "A user tried two books that frequent readers often pair with a third. Fit "
                "collaborative filtering from earlier interactions and recommend among known "
                "catalog items.",
                "The new recommendation comes from co-occurrence patterns. Popular items can "
                "dominate, especially when users have little history.",
                "Compare against popularity using later interactions and report performance for "
                "users with short and long histories.",
            ),
            related_concepts=(
                "recommender-ranking-metrics",
                "recommender-cold-start",
                "recommender-industry-backends",
                "recommender-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="recommender-content-based",
            title="Content-based item scoring",
            summary=(
                "method='content' builds rating-weighted user profiles from "
                "numeric item features observed in train."
            ),
            definition=(
                "Content-based recommenders score catalog items by similarity "
                "between a user profile (aggregate of consumed item features) "
                "and candidate item feature vectors."
            ),
            intuition=(
                "If you liked fast red cars, recommend other items with similar "
                "numeric descriptors: even without collaborative neighbors."
            ),
            formal_idea="u = Σ r_i x_i / Σ |r_i|; score(i) = cos(u, x_i).",
            why_it_matters=(
                "Helps when collaborative signal is thin but item features exist.",
            ),
            how_buildml_uses=(
                "session.recommender.fit(method='content', item_feature_columns=[...]).",
            ),
            interpretation_rules=(
                "Still restricted to the train item catalog (known-item).",
            ),
            assumptions=("Numeric item_feature_columns on train rows.",),
            failure_modes=("Missing/non-numeric features; empty user history.",),
            anti_patterns=("Fitting content scalers on holdout item rows.",),
            worked_example_pattern=(
                "A user mostly reads books tagged gardening and design. Build a profile from "
                "training interactions and item features.",
                "A book with similar features can rank highly even when it has few interactions, "
                "provided it is in the scoring catalog.",
                "Check the feature representation and assess whether the ranking supplies useful "
                "variety on held-out interactions.",
            ),
            related_concepts=(
                "recommender-collaborative-filtering",
                "recommender-cold-start",
            ),
        ),
        _note(
            key="recommender-ranking-metrics",
            title="Precision@K, Recall@K, nDCG@K, MAP@K",
            summary=(
                "session.recommender.evaluate scores top-K lists against holdout "
                "known-item positives for warm users."
            ),
            definition=(
                "Precision measures how many positions are relevant. Recall measures how many relevant items "
                "were retrieved. nDCG discounts lower ranks and scales by the ideal ranking. Mean average precision "
                "averages per-user average precision, which uses precision at the ranks of the hits."
            ),
            intuition=(
                "Did the right items appear near the top of the list for each user?"
            ),
            formal_idea="Macro-average over warm holdout users with ≥1 known relevant item.",
            why_it_matters=(
                "Accuracy/RMSE on ratings is not the same as ranking quality.",
            ),
            how_buildml_uses=("session.recommender.evaluate(partition=..., k=...).",),
            interpretation_rules=(
                "Cold-start users are excluded from averages and counted separately.",
                "Holdout-only items are dropped from relevant sets (disclosed).",
            ),
            assumptions=("Frozen train plan; exclude train history from candidates.",),
            failure_modes=("No warm users → zeros with disclosure.",),
            anti_patterns=("Reporting train reconstruction error as ranking quality.",),
            worked_example_pattern=(
                "A user has three relevant holdout items. The top five recommendations include "
                "two of them.",
                "Precision@5 is 2/5 and recall@5 is 2/3. A ranking metric with position discounts "
                "also distinguishes whether those hits appeared first or last.",
                "Match the cutoff to the list users see. Report metrics with user coverage and "
                "the rule for the candidate catalog.",
            ),
            related_concepts=(
                "recommender-collaborative-filtering",
                "recommender-cold-start",
            ),
        ),
        _note(
            key="recommender-cold-start",
            title="Cold-start users/items and known-item protocol",
            summary=(
                "Users/items absent from train are disclosed; candidates are "
                "always the train item catalog."
            ),
            definition=(
                "Cold-start users have no train history; cold items never appear "
                "in the train catalog. BuildML uses a known-item protocol: "
                "recommend only train items; cold users use popularity or skip."
            ),
            intuition=(
                "You cannot honestly score an item the model has never seen as "
                "a collaborative candidate without an external side model."
            ),
            formal_idea="Recommendations draw from the training catalog. A configured popularity fallback can serve new users. The standard warm-user evaluation reports its own separate population.",
            why_it_matters=("Prevents silent leakage of holdout-only catalog ids.",),
            how_buildml_uses=("cold_start='popularity'|'skip' on session.recommender.fit.",),
            interpretation_rules=(
                "n_cold_start_users on eval/recommend is a first-class disclosure.",
            ),
            assumptions=("Train catalog is the deployment candidate set for CF.",),
            failure_modes=("Most users cold → ranking averages over few warm users.",),
            anti_patterns=("Adding test-only items into the similarity graph.",),
            worked_example_pattern=(
                "Include a user who appears only in test and an item that was absent from the "
                "training catalog. Compare popularity fallback with skipping the user.",
                "Popularity can give the new user a list of known items. The unseen item remains "
                "outside a known-item evaluation, and skipping affects which users enter the "
                "metric.",
                "Report coverage and metrics for warm and cold users separately. Choose the "
                "fallback using the user experience you want to measure.",
            ),
            related_concepts=(
                "recommender-ranking-metrics",
                "recommender-bundle-boundary",
            ),
        ),
        _note(
            key="recommender-industry-backends",
            title="Industry recommender backends (implicit, LightFM)",
            summary=(
                "With buildml[recommenders-industry], implicit ALS/BPR is the "
                "default for feedback='implicit'; LightFM supports hybrid side features."
            ),
            definition=(
                "Industry backends wrap mature libraries instead of reimplementing "
                "ALS/BPR: implicit for sparse implicit-feedback CF; LightFM for "
                "hybrid user/item features plus interactions."
            ),
            intuition=(
                "Sparse feedback can be modelled from observed events. Hybrid models can add information about items in the supported catalog using side features."
            ),
            formal_idea=(
                "backend='implicit' → ALS/BPR on CSR user×item; "
                "backend='lightfm' → WARP on interactions + optional feature CSR."
            ),
            why_it_matters=(
                "Honest defaults when extras are installed; sklearn core remains "
                "available without industry dependencies.",
            ),
            how_buildml_uses=(
                "session.recommender.fit(feedback='implicit') defaults to als; "
                "session.recommender.fit(method='lightfm', item_feature_columns=[...]).",
            ),
            interpretation_rules=(
                "Inspect session.recommender.capability_matrix() for install state.",
                "Known-item protocol applies to all backends.",
            ),
            assumptions=(
                "Use recommenders-industry for implicit; LightFM needs the separate recommenders-lightfm extra on a supported platform.",
            ),
            failure_modes=(
                "MissingExtraError when industry backend requested without install.",
            ),
            anti_patterns=(
                "Using explicit-rating metrics to judge an implicit-feedback ranking model.",
                "Using implicit backend with explicit-only rating semantics.",
            ),
            worked_example_pattern=(
                "Compare an implicit-feedback model using clicks and a hybrid ranker that also "
                "receives item tags.",
                "A non-click represents unobserved preference unless your feedback design says "
                "otherwise. Tags can add signal when known items have few interactions.",
                "Use the same chronological split, item universe, and scoring cutoff. Report "
                "which feedback and features each backend received.",
            ),
            related_concepts=(
                "recommender-collaborative-filtering",
                "recommender-content-based",
                "recommender-ranking-metrics",
            ),
        ),
        _note(
            key="recommender-bundle-boundary",
            title="Recommender bundle vs Session checkpoint vs RAG / EDA",
            summary=(
                "buildml.recommender_bundle.v1 stores RecommenderPlan; checkpoints "
                "do not. Distinct from RAG bundles and EDA Recommendation Findings."
            ),
            definition=(
                "A recommender bundle directory holds meta.json + "
                "recommender_plan.joblib under schema buildml.recommender_bundle.v1."
            ),
            intuition="Save the CF model separately from workflow resume state.",
            formal_idea="RecommenderPlan is not embedded in a Session checkpoint payload.",
            why_it_matters=("Load the fitted recommender before ranking items so scores use the user and item information learned during training.",),
            how_buildml_uses=("session.recommender.save_bundle / session.recommender.load_bundle.",),
            interpretation_rules=(
                "Reload via session.recommender.load_bundle after checkpoint_load.",
                "Do not confuse with rag_* or explain.schemas.Recommendation.",
            ),
            assumptions=("Bundle format matches buildml.recommender_bundle.v1.",),
            failure_modes=("Mixing recommender bundles with RAG / TDA bundles.",),
            anti_patterns=("Expecting checkpoint_load to restore RecommenderPlan.",),
            worked_example_pattern=(
                "Save a recommender and reload it. Request five recommendations for a known user "
                "and for a new user governed by the fallback.",
                "Check item ID mapping, score order, known-item filtering, and cold-user output. "
                "Those behaviors need to survive reload along with learned factors.",
                "Save the catalog identity and interaction snapshot needed to reproduce the "
                "results.",
            ),
            related_concepts=("recommender-collaborative-filtering",),
        ),
    )
}
