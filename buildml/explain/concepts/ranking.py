# ruff: noqa: E501
"""Learning-to-rank (tabular search ranking) concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

RANKING_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="ltr-tabular-ranking",
            title="Tabular learning-to-rank (query–item judgments)",
            summary=(
                "session.ranking.fit learns from train rows of (query, item, features, "
                "relevance) to score and order items per query."
            ),
            definition=(
                "Learning-to-rank (LTR) treats each labeled judgment as a "
                "feature row tied to a query group. Models predict relevance "
                "scores used to order candidates within a query."
            ),
            intuition=(
                "Given query features and item/document features, learn which "
                "candidates should rank higher for that query: not which "
                "users like which catalog items (recommenders), and not "
                "embedding nearest-neighbor retrieve (RAG)."
            ),
            formal_idea=(
                "Rows (q, d, x, y); pointwise: ŷ = f(x); pairwise: prefer "
                "sign(y_i − y_j) via f(x_i) − f(x_j)."
            ),
            why_it_matters=(
                "Query-grouped splits keep holdout labels honest.",
                "Ranking metrics need per-query candidate lists.",
            ),
            how_buildml_uses=(
                "session.ranking.fit(method='pointwise'|'pairwise', "
                "query_column=..., item_column=...).",
            ),
            interpretation_rules=(
                "Prefer holdout nDCG@K / MAP@K / MRR@K macro-averaged over queries.",
                "Prefer group_split on query_column.",
            ),
            assumptions=(
                "query_column + item_column + numeric features + relevance; split present.",
            ),
            failure_modes=(
                "Row-random splits leaking query labels; tiny candidate sets; all-zero labels.",
            ),
            anti_patterns=(
                "Fitting on full-frame judgments including test queries.",
                "Calling this a search-engine product or RAG retrieve.",
                "Confusing with session.recommender.fit user–item CF.",
            ),
            worked_example_pattern=(
                "For each search query, create one row per candidate document with its features "
                "and relevance judgment. Hold out whole queries before fitting.",
                "Item scores order candidates within each query. Reusing the same query across "
                "partitions can make the score less useful for unseen searches.",
                "Check query membership, candidate generation, and relevance levels. Report "
                "holdout ranking metrics per query.",
            ),
            related_concepts=(
                "ltr-pointwise",
                "ltr-pairwise",
                "ltr-ranking-metrics",
                "ltr-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="ltr-pointwise",
            title="Pointwise relevance regression",
            summary=(
                "method='pointwise' fits Ridge or HistGradientBoostingRegressor "
                "to predict graded relevance from features."
            ),
            definition=(
                "Pointwise LTR ignores explicit pair/list structure at training "
                "time and treats ranking as supervised regression (or "
                "classification) on relevance labels."
            ),
            intuition=(
                "If the model predicts higher relevance for better matches, "
                "sorting by score yields a ranking."
            ),
            formal_idea=("min_f Σ_i ℓ(f(x_i), y_i) on train judgments."),
            why_it_matters=(
                "Simple, strong baseline; works with graded labels.",
                "Does not directly optimize pairwise preferences.",
            ),
            how_buildml_uses=(
                "session.ranking.fit(method='pointwise', pointwise_estimator='ridge'|'hgb').",
            ),
            interpretation_rules=(
                "Still evaluate with ranking metrics, not only RMSE.",
            ),
            assumptions=("Numeric features; finite relevance labels.",),
            failure_modes=("Calibration mismatch; dominance by frequent queries.",),
            anti_patterns=("Reporting only regression loss as ranking quality.",),
            worked_example_pattern=(
                "Fit a regressor to relevance grades for individual search results. Sort its "
                "predicted scores within each validation query.",
                "Low squared error can still put the best result second when candidate scores are "
                "close. Ordering quality is measured separately.",
                "Compare with a simple retrieval baseline using query-level nDCG and inspect "
                "small sets of misordered top results.",
            ),
            related_concepts=("ltr-tabular-ranking", "ltr-pairwise", "ltr-ranking-metrics"),
        ),
        _note(
            key="ltr-pairwise",
            title="Pairwise RankSVM-lite",
            summary=(
                "method='pairwise' trains LinearSVC on within-query feature "
                "differences (RankSVM-style)."
            ),
            definition=(
                "Pairwise LTR samples item pairs inside each query and learns "
                "a scoring function whose differences prefer the higher-labeled "
                "item."
            ),
            intuition=(
                "Instead of predicting absolute grades, learn 'A should beat B "
                "for this query' from feature differences."
            ),
            formal_idea=(
                "For pairs (i, j) in query q with y_i > y_j: classify x_i − x_j "
                "as +1 via LinearSVC; score(x) = w·x."
            ),
            why_it_matters=(
                "Closer to ranking preferences than pointwise RMSE.",
                "Sklearn-core fallback: industry GBDT rankers when installed.",
            ),
            how_buildml_uses=(
                "session.ranking.fit(method='pairwise', max_pairs_per_query=...).",
            ),
            interpretation_rules=(
                "Needs queries with ≥2 items and distinct grades.",
            ),
            assumptions=("Multiple candidates per train query.",),
            failure_modes=("No distinct-grade pairs; extreme class imbalance in pairs.",),
            anti_patterns=(
                "Calling this LambdaMART or a production search stack.",
            ),
            worked_example_pattern=(
                "In one query, document A has relevance 3 and document B has relevance 0. Sample "
                "that pair to train a preference for A over B.",
                "The learning signal concerns their order for one query. A document from a "
                "different query is outside that comparison.",
                "Record pair sampling and group sizes. Compare the ranked top results on held-out "
                "queries, including queries with few judged pairs.",
            ),
            related_concepts=("ltr-tabular-ranking", "ltr-pointwise", "ltr-ranking-metrics"),
        ),
        _note(
            key="ltr-industry-rankers",
            title="Industry GBDT rankers (LambdaRank / rank:ndcg / YetiRank)",
            summary=(
                "backend='industry' uses LightGBM LambdaRank, XGBoost rank:ndcg, "
                "or CatBoost YetiRank when buildml[ranking-industry] is installed."
            ),
            definition=(
                "Gradient-boosted rankers use objectives that compare items within "
                "a query group. Some weight comparisons by how they affect the "
                "order near the top. Evaluate the trained ranker with the metric "
                "and cutoff that match your application."
            ),
            intuition=(
                "A grouped ranking objective learns which candidates should appear "
                "earlier within the same query. Compare fitted methods using held-out query groups."
            ),
            formal_idea=(
                "Group training examples by query before fitting. "
                "The selected backend defines the relevance and ordering objective."
            ),
            why_it_matters=(
                "Stronger tabular LTR baseline than Ridge for many judgment tables.",
                "Evaluate with complete held-out query groups and the same candidate generation policy.",
            ),
            how_buildml_uses=(
                "session.ranking.fit(backend='industry', method='lambdarank_lgbm'|...); "
                "session.ranking.capability_matrix() lists installed methods.",
            ),
            interpretation_rules=(
                "Compare against sklearn pointwise on the same group_split.",
                "Do not equate with RAG chunk ranking or recommender CF metrics.",
            ),
            assumptions=("Numeric features; ≥2 train queries; ranking-industry extra.",),
            failure_modes=("Missing extra; tiny query groups; overlapping query ids.",),
            anti_patterns=(
                "Calling LambdaRank a search-engine stack.",
                "Mixing session.ranking.evaluate numbers with session.rag.evaluate.",
            ),
            worked_example_pattern=(
                "Fit an optional tree ranker and a pointwise baseline using the same query groups "
                "and features.",
                "A group-aware objective can prioritize differences in ordering. Group counts or "
                "sort order errors can change the comparisons the model sees.",
                "Verify the backend, grouping, and metric settings, then compare both models at "
                "the same evaluation cutoff.",
            ),
            related_concepts=(
                "ltr-tabular-ranking",
                "ltr-pointwise",
                "ltr-ranking-metrics",
            ),
        ),
        _note(
            key="ltr-ranking-metrics",
            title="LTR ranking metrics (nDCG / MAP / MRR)",
            summary=(
                "session.ranking.evaluate reports graded nDCG@K, MAP@K, and MRR@K "
                "macro-averaged over holdout queries."
            ),
            definition=(
                "nDCG@K uses graded gains (2^rel − 1); MAP@K and MRR@K "
                "binarize relevance above a threshold and average over queries."
            ),
            intuition=(
                "Good rankings put high-relevance items near the top for each "
                "query; metrics summarize that across the holdout query set."
            ),
            formal_idea=(
                "Macro mean over queries of nDCG@K / AP@K / RR@K on score-sorted lists."
            ),
            why_it_matters=(
                "Regression loss alone does not prove ranking quality.",
                "Same metric names appear in RAG/recommenders with different protocols.",
            ),
            how_buildml_uses=("session.ranking.evaluate(partition='test', k=...).",),
            interpretation_rules=(
                "Compare only under the same k, threshold, and split policy.",
                "Do not equate with RAG chunk nDCG or recommender known-item nDCG.",
            ),
            assumptions=("Holdout queries with ≥1 relevant item.",),
            failure_modes=("All-zero labels; tiny k; leaked query overlap.",),
            anti_patterns=("Mixing RAG evaluate metrics with LTR session.ranking.evaluate.",),
            worked_example_pattern=(
                "For one query, the first relevant item is at rank 3. At cutoff 2 there are no "
                "relevant results. At cutoff 3 the reciprocal rank is 1/3.",
                "Reciprocal rank captures the first useful result. Graded nDCG gives more credit "
                "to higher-relevance items near the top.",
                "Choose a cutoff that matches the interface. Average over queries and inspect the "
                "queries where the metrics tell different stories.",
            ),
            related_concepts=("ltr-tabular-ranking", "leakage-boundary"),
        ),
        _note(
            key="ltr-bundle-boundary",
            title="Ranker bundle vs Session checkpoint / RAG / recommenders",
            summary=(
                "session.ranking.save_bundle stores RankerPlan as buildml.ranker_bundle.v1; "
                "checkpoints and RAG/recommender bundles are separate."
            ),
            definition=(
                "A ranker bundle persists the train-fitted feature contract and "
                "estimator. It does not embed the dataset or replace a Session "
                "checkpoint, RAG index, or recommender plan."
            ),
            intuition=(
                "Reload workflow state with checkpoint_load; reload the ranker "
                "with session.ranking.load_bundle."
            ),
            formal_idea=("buildml.ranker_bundle.v1 = meta.json + ranker_plan.joblib."),
            why_it_matters=("Load the fitted ranker to reproduce the learned ordering of candidates within each query group.",),
            how_buildml_uses=(
                "session.ranking.save_bundle / session.ranking.load_bundle.",
            ),
            interpretation_rules=(
                "Bundles are complementary to checkpoints, not interchangeable.",
            ),
            assumptions=("A RankerPlan exists.",),
            failure_modes=("Expecting dataset rows inside the bundle.",),
            anti_patterns=(
                "Treating ranker bundles as RAG corpora or recommender catalogs.",
            ),
            worked_example_pattern=(
                "Save a ranker and replay a few fixed queries with the same candidate feature "
                "rows before and after loading.",
                "Verify feature order and resulting top-k item IDs. Matching a few individual "
                "scores is less useful if candidates were grouped or ordered differently.",
                "Keep the candidate generation and query-group contract with the ranker for "
                "evaluation and serving.",
            ),
            related_concepts=("ltr-tabular-ranking", "checkpoint-integrity"),
        ),
    )
}
