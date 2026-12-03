# BuildML guides

Choose a quickstart for the task you want to run. Use the detailed guide
when you need more examples, supported backends, or help with an error.

```bash
pip install buildml
```

Apache-2.0 · [TechLeo-Libraries/BuildML](https://github.com/TechLeo-Libraries/BuildML)

## Start here

| | Read | What you should be able to do |
| --- | --- | --- |
| 1 | [Installation](../docs/installation.rst), then [a first Session](../docs/usage.rst) | Install BuildML and fit your first model |
| 2 | [Concepts](../docs/concepts.rst) and the [workflow guide](../docs/workflow-guide.rst) | Choose a split and decide what to evaluate |
| 3 | [EDA and Teaching Studio](eda-teaching-studio.md) | Inspect training rows in the local app, look up concepts, and see what a step requires |
| 4 | [Classical end-to-end](classical-end-to-end.md), then [leakage and recipes](leakage-cv-recipes.md) | Handle missing values and categories, save a pipeline, and fit preprocessing inside each cross-validation fold |

Use `session.learn()` for a reading list if the vocabulary is new to you.
Use `session.explain("split")` just before splitting to see what the step does.

For code you can run from a checkout, open the
[examples](https://github.com/TechLeo-Libraries/BuildML/tree/main/examples).
The [proof suite](https://github.com/TechLeo-Libraries/BuildML/blob/main/proofs/README.md)
contains longer workflows that save their results.

---

## Quickstarts

| Guide | Extra | Summary |
| --- | --- | --- |
| [Classical](quickstart-classical.md) | Core | Split a table, fit a model, evaluate it, and save the fitted pipeline |
| [Unsupervised](quickstart-unsupervised.md) | Core | Fit clusters, assign rows to them, and evaluate the assignments |
| [Ensembles](quickstart-ensemble.md) | Core | Compare models combined by voting, stacking, or holdout blending |
| [AutoML](quickstart-automl.md) | Core. Optuna search uses `buildml[optuna]` | Compare model families and preprocessing choices in one search |
| [Forecasting](quickstart-forecasting.md) | Core | Forecast future values from earlier observations and compare with a baseline |
| [Time-series analysis](quickstart-timeseries-analysis.md) | Core. Additional analysis uses `buildml[timeseries]` | Inspect an existing series for trends, seasonality, and changes |
| [Anomaly detection](quickstart-anomaly.md) | Core. Optional backends use `anomaly-industry` or `torch` | Score unusual rows and use validation data to choose a threshold |
| [Semi-supervised learning](quickstart-semisupervised.md) | Core | Fit a classifier using a small labeled set and a pool of unlabeled training rows |
| [Self-supervised learning](quickstart-selfsupervised.md) | `buildml[torch]` for the current tabular methods | Learn a representation from training features before fitting a prediction head on labeled rows |
| [Active learning](quickstart-active-learning.md) | Core | Choose training rows to label next, add labels, and refit |
| [Online learning](quickstart-online-learning.md) | Core | Update an estimator as training batches arrive and score it on held-out rows |
| [Multi-task and multi-output models](quickstart-multi-task.md) | Core. Optional backends use `multitask-industry` or `torch` | Train on several targets and inspect the result for each |
| [Meta-learning](quickstart-meta-learning.md) | Core | Train on a set of tasks, then adapt the model to a task with few labeled examples |
| [Federated learning](quickstart-federated.md) | Core | Simulate several clients learning together and evaluate the shared model |
| [Probabilistic prediction](quickstart-probabilistic.md) | Core | Predict values or classes, then measure how often the intervals or sets cover the truth |
| [Causal ML](quickstart-causal.md) | Core | Declare the assumptions for an observational study, then estimate an average treatment effect |
| [Graph ML](quickstart-graph.md) | `buildml[graph]`. Torch and PyG paths use their own extras | Use a table of nodes and a separate edge list to predict node labels |
| [Symbolic and neuro-symbolic methods](quickstart-symbolic.md) | Core | Write or learn rules for a table and inspect which rule produced an answer |
| [Case-based reasoning](quickstart-cbr.md) | Core. Optional search backends use `cbr-industry` or `cbr-faiss` | Answer a new case by finding similar training cases and reusing their outcomes |
| [Imitation and reinforcement learning](quickstart-imitation-rl.md) | Core for the native examples. Optional environments and backends use `rl` or `rl-industry` | Learn actions from demonstrations or compare a policy in a small environment |
| [Topological data analysis](quickstart-tda.md) | `buildml[tda]` | Describe the shape of points near each training row and use those summaries as inputs |
| [Recommenders](quickstart-recommenders.md) | Core | Suggest items from past user interactions and evaluate the ranked list |
| [Learning to rank](quickstart-ranking.md) | Core. Optional rankers use `ranking-industry` | Learn to order items for a query using their features and relevance labels |
| [Knowledge graphs](quickstart-kg.md) | Core | Learn from triples and score candidate links or query explicit relationships |
| [Decisions and optimisation](quickstart-optimize.md) | Core | Turn model scores and costs into actions under a threshold, budget, or capacity limit |
| [Fairness analysis](quickstart-fairness.md) | Core | Compare a fitted binary classifier's outcomes across groups on held-out rows |
| [Synthetic data](quickstart-synthetic.md) | Core for native generators. SMOTE uses `imbalanced`. SDV uses `synthetic-industry` with `sdv<2` on BuildML 2.7.0 | Generate rows from training data and check how closely they match the source |
| [Natural language processing](quickstart-nlp.md) | Core for the text classifier. Optional methods use `nlp` or `nlp-industry` | Inspect a text collection, classify documents, and see which words contribute to a prediction |
| [Torch](quickstart-torch.md) | `buildml[torch]` | Fit a neural network using the Session's existing train and evaluation splits |
| [RAG](quickstart-rag.md) | Core for hashing retrieval. Semantic embeddings use `buildml[rag]` | Index passages and retrieve them for a question. The guide also shows generation and evaluation |
| [AI operator](quickstart-ai.md) | `buildml[ai]` | Advisor, plan, confirmed execute, autonomy caps |

---

## Detailed guides

| Guide | Focus |
| --- | --- |
| [Classical end-to-end](classical-end-to-end.md) | Missing and categorical data, evaluation, and pipeline bundles |
| [Leakage, preprocessing recipes, weights, and CV checks](leakage-cv-recipes.md) | Good/bad examples; preprocessing fitted separately in each fold; weight role |
| [Preprocess depth](preprocess-depth.md) | Encode variants, dates, text features, custom transforms, resample |
| [Engines (Polars / DuckDB)](engines-polars-duckdb.md) | Prep then sklearn; lifecycle; memory limits for large datasets |
| [EDA / Teaching Studio](eda-teaching-studio.md) | Findings, Static Offline HTML, Industry App (Cockpit/Gates/Academy), explain/workflow |
| [Diagnostics & model search](classical-diagnostics-search.md) | Calibration, thresholds, compare_models, grid/random/Optuna/nested |
| [Artifacts: checkpoints vs bundles](artifacts-checkpoints-bundles.md) | What each artifact contains and does not |
| [Unsupervised deep](unsupervised-deep.md) | Clustering methods, PCA integration, interpretation of cluster validity metrics, unsupervised bundles |
| [Ensemble deep](ensemble-deep.md) | Voting / stacking / blending, train-only meta fit, ensemble bundles |
| [AutoML deep](automl-deep.md) | Family + recipe strategy search, nested/validation selection, automl bundles |
| [Forecasting deep](forecasting-deep.md) | time_split lag/baselines, generate vs eval protocols, availability of external predictors, forecast bundles |
| [Time-series analysis deep](timeseries-analysis-deep.md) | Time-series diagnostics: stationarity, seasonality, change points, decompose; distinct from forecasting |
| [Anomaly deep](anomaly-deep.md) | unsupervised/novelty/supervised modes, thresholds/alert rates, imbalance metrics, anomaly bundles |
| [Semi-supervised deep](semisupervised-deep.md) | Scarce labels, propagation / self-training, labeled-only eval, semisupervised bundles |
| [Self-supervised deep](selfsupervised-deep.md) | Masked tabular pretext, embeddings, head finetune, ssl bundles |
| [Active learning deep](active-learning-deep.md) | Train-pool query strategies, human labels, budget caps, AL bundles |
| [Online / continual deep](online-learning-deep.md) | sklearn `partial_fit` family, class discovery, disclosed refit fallback, online bundles |
| [Multi-task deep](multi-task-deep.md) | Backend routing, capability matrix, industry GBDT, torch mixed heads, benchmarks |
| [Meta-learning deep](meta-learning-deep.md) | Episodic few-shot, prototypical / warm_start, novel-task eval, metalearning bundles |
| [Federated deep](federated-deep.md) | Local FedAvg / FedProx, client/group partitioning, privacy limits, federated bundles |
| [Probabilistic deep](probabilistic-deep.md) | BayesianRidge / GP / NB, train-only split conformal, NLL/coverage, probabilistic bundles |
| [Causal deep](causal-deep.md) | Assumption-declared backdoor ATE, T-learner / IPW / AIPW, placebo disclose, causal bundles |
| [Graph deep](graph-deep.md) | Node classify: NetworkX classical + pure-Torch GCN + PyG GCN/SAGE/GAT, inductive/transductive, graph bundles |
| [Symbolic deep](symbolic-deep.md) | Declared/tree/list rules, traces, neuro-symbolic overlay/features/repair, symbolic bundles |
| [CBR deep](cbr-deep.md) | Train-only case memory, metrics/reuse/retain, CBR≠RAG, CBR bundles |
| [How BuildML is tested](validation-evidence.md) | Tested environments and checks you can run on your setup |
| [Imitation + RL deep](imitation-rl-deep.md) | BC, bandits, offline DM/IPS, tabular TD control, REINFORCE-lite, SB3 industry, capability matrix |
| [TDA deep](tda-deep.md) | Local VR (ripser), images/landscapes/silhouettes, train-only head, TDA bundles |
| [Recommenders deep](recommenders-deep.md) | Train-only CF/content, known-item protocol, Precision@K/Recall@K/nDCG@K/MAP@K, bundles |
| [LTR deep](ranking-deep.md) | Train-only tabular LTR, group_split queries, nDCG@K/MAP@K/MRR@K, sklearn/industry/torch backends, bundles |
| [KG deep](kg-deep.md) | Train-only triples, TransE/DistMult, filtered MRR/Hits@K, symbolic query, KG bundles |
| [Decisions deep](optimize-deep.md) | Cost-sensitive thresholds, cost matrices, top-K/knapsack/LP, decision bundles; ≠ OR platform |
| [Fairness deep](fairness-deep.md) | Observational DP/DI/EO, intersectional groups, stability bands, classical bridge, opt-in threshold/reweighing suggestions; ≠ legal certification |
| [Synthetic deep](synthetic-deep.md) | Train-only native + SDV backends, capability matrix, fidelity/TSTR/SDMetrics, validate_synthetic, merge provenance, privacy limits |
| [NLP deep](nlp-deep.md) | Deterministic normalization vs train-only vocabulary, contamination screening, exact token attribution and when it is refused, NPMI topics, unsupervised description limits, NLP≠RAG, NLP bundles |
| [Torch deep](torch-deep.md) | Tabular, text, multimodal (gated fusion + preprocess restore), CV/search/nested, AMP/DDP, export |
| [Speech ASR + classify](speech-asr-finetune.md) | Stub/transformers ASR, WER/CER, SpeechContract, finetune-lite, unsupported pretraining requests |
| [Pretrained backbones](pretrained-backbones.md) | Expanded catalog, `session.dl.attach_head`, mock vs pretrained |
| [RAG deep](rag-deep.md) | Hybrid retrieve, grounded generate + faithfulness, eval_only hygiene, upsert |
| [AI operator safety](ai-operator-safety.md) | Egress, confirm gates, autonomy residual risk |
| [AI tools & operator patterns](ai-tools-operator-patterns.md) | Allowlist, plan execution, classical/RAG/Torch tool chains |
| [Serve & deploy recipes](serve-deploy.md) | FastAPI metadata/batch/HTTPS, TorchServe compose, K8s Job + serve Deploy |

---

## Reference

- [Glossary](glossary.md)
- [Features / boundaries](../docs/features.rst)
- [Sphinx package API](../docs/package.rst)
- Runnable example scripts: [`examples/`](https://github.com/TechLeo-Libraries/BuildML/tree/main/examples)

## Example scripts and end-to-end checks

[`examples/`](https://github.com/TechLeo-Libraries/BuildML/tree/main/examples) contains runnable starting points. [`proofs/`](https://github.com/TechLeo-Libraries/BuildML/blob/main/proofs/README.md)
is one end-to-end run per job. Some harness entries combine several domains in one workflow.

| Domain | Example script | Evidence |
| --- | --- | --- |
| Classical | [classical_loan_loop.py](../examples/classical_loan_loop.py) | [loan-approval-classical](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/loan-approval-classical), [breast-cancer-classical](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/breast-cancer-classical) |
| Leakage / CV | [leakage_cv_recipe.py](../examples/leakage_cv_recipe.py) | [loan-approval-classical](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/loan-approval-classical) |
| Unsupervised | [unsupervised_cluster_loop.py](../examples/unsupervised_cluster_loop.py) | [cluster-customer-segments](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/cluster-customer-segments), [wine-cluster-segments](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/wine-cluster-segments) |
| Ensembles | [ensemble_vote_stack_loop.py](../examples/ensemble_vote_stack_loop.py) | [voting-ensemble-attrition](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/voting-ensemble-attrition) |
| AutoML | [automl_search_loop.py](../examples/automl_search_loop.py) | [churn-automl-search](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/churn-automl-search) (sklearn breast cancer) |
| Anomaly | [anomaly_iforest_loop.py](../examples/anomaly_iforest_loop.py) | [network-intrusion-anomaly](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/network-intrusion-anomaly) |
| Forecast | [forecast_lag_loop.py](../examples/forecast_lag_loop.py) | [store-sales-forecast](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/store-sales-forecast) |
| Time-series analysis | [timeseries_analyze_loop.py](../examples/timeseries_analyze_loop.py) | [store-sales-forecast](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/store-sales-forecast) |
| RAG | [rag_hashing_loop.py](../examples/rag_hashing_loop.py) | [support-kb-rag](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/support-kb-rag) |
| Recommenders | [recommender_item_knn_loop.py](../examples/recommender_item_knn_loop.py) | [movie-recs-collaborative](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/movie-recs-collaborative) |
| LTR | [ranking_pointwise_loop.py](../examples/ranking_pointwise_loop.py) | [search-relevance-ltr](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/search-relevance-ltr) |
| Knowledge graphs | [kg_transe_loop.py](../examples/kg_transe_loop.py) | [kg-biomed-linkpred](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/kg-biomed-linkpred) |
| TDA | [tda_loop.py](../examples/tda_loop.py) | [credit-tda-shape](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/credit-tda-shape) |
| Semi-supervised | [semisupervised_label_propagation_loop.py](../examples/semisupervised_label_propagation_loop.py) | [semi-label-efficiency](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/semi-label-efficiency) |
| Active learning | [activelearning_margin_loop.py](../examples/activelearning_margin_loop.py) | [active-labeling-budget](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/active-labeling-budget) |
| Self-supervised | [selfsupervised_masked_tabular_loop.py](../examples/selfsupervised_masked_tabular_loop.py) | [ssl-representation-probe](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/ssl-representation-probe) |
| Online | [online_partial_fit_loop.py](../examples/online_partial_fit_loop.py) | [stream-fraud-online](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/stream-fraud-online) |
| Multi-task | [multitask_multioutput_loop.py](../examples/multitask_multioutput_loop.py) | [multi-target-underwriting](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/multi-target-underwriting) |
| Meta-learning | [metalearning_prototypical_loop.py](../examples/metalearning_prototypical_loop.py) | [few-shot-domain-adapt](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/few-shot-domain-adapt) |
| Federated | [federated_fedavg_loop.py](../examples/federated_fedavg_loop.py) | [federated-hospital-sim](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/federated-hospital-sim) |
| Probabilistic | [probabilistic_bayesian_ridge.py](../examples/probabilistic_bayesian_ridge.py) | [prob-interval-risk](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/prob-interval-risk) |
| Causal | [causal_aipw_ate.py](../examples/causal_aipw_ate.py) | [causal-treatment-effect](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/causal-treatment-effect) |
| Graph | [graph_node_classification.py](../examples/graph_node_classification.py) | [graph-fraud-rings](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/graph-fraud-rings) |
| Symbolic | [symbolic_rules_loop.py](../examples/symbolic_rules_loop.py) | [policy-rules-neuro-symbolic](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/policy-rules-neuro-symbolic) |
| CBR | [cbr_knn_loop.py](../examples/cbr_knn_loop.py) | [case-memory-claims](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/case-memory-claims) |
| Decisions | [decision_threshold_loop.py](../examples/decision_threshold_loop.py) | [cost-sensitive-collections](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/cost-sensitive-collections) |
| Synthetic | [synthetic_copula_loop.py](../examples/synthetic_copula_loop.py) | [synthetic-privacy-utility](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/synthetic-privacy-utility) |
| NLP | [nlp_text_classifier_loop.py](../examples/nlp_text_classifier_loop.py) | [ticket-routing-nlp](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/ticket-routing-nlp) |
| Imitation + RL | [imitation_rl_loop.py](../examples/imitation_rl_loop.py) | [imitation-cartpole-control](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/imitation-cartpole-control) |
| Fairness | [fairness_observational_loop.py](../examples/fairness_observational_loop.py) | [loan-fairness-observational](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/loan-fairness-observational), [adult-fairness-observational](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/adult-fairness-observational) |
| Torch | [torch_tabular_mlp_loop.py](../examples/torch_tabular_mlp_loop.py) | [torch-tabular-underwrite](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/torch-tabular-underwrite) |
| Industry EDA | | [eda-industry-adaptability](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/eda-industry-adaptability) |

Harness lists and composition scripts: [proofs/README.md](https://github.com/TechLeo-Libraries/BuildML/blob/main/proofs/README.md).
