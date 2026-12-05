# ruff: noqa: E501
"""Online / continual learning concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

ONLINE_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="online-partial-fit",
            title="Online / continual partial_fit updates",
            summary="Incremental sklearn partial_fit on train chunks: not a distributed streaming platform.",
            definition=(
                "Online / continual learning in BuildML warm-starts an estimator "
                "that supports partial_fit, then updates it on subsequent train "
                "chunks (or role-aligned user frames). Holdout partitions are "
                "evaluation-only."
            ),
            intuition=(
                "Teach the model a page at a time from the practice binder: "
                "never rewrite the whole notebook silently, and never peek at "
                "the exam for 'updates'."
            ),
            formal_idea=(
                "θ_{t+1} = partial_fit(θ_t, X_chunk, y_chunk); chunks ⊂ train; "
                "holdout H disjoint from update stream."
            ),
            why_it_matters=(
                "A full refit has different data and computational requirements from an incremental update.",
                "Using validation/test for updates is leakage.",
            ),
            how_buildml_uses=(
                "session.online.fit → session.online.partial_fit → session.online.evaluate.",
                "allow_refit_fallback defaults False; when True, refits are disclosed.",
            ),
            interpretation_rules=(
                "Read n_seen_rows, n_updates, update_mode, and used_refit_fallback.",
                "update_mode='refit_fallback' means this was not incremental.",
            ),
            assumptions=("Estimator supports partial_fit, or fallback is explicitly allowed.",),
            failure_modes=(
                "Choosing HistGradientBoosting and expecting silent online updates.",
                "Feeding holdout rows as 'the next chunk'.",
            ),
            anti_patterns=("Calling .fit on all data each round while claiming online learning.",),
            worked_example_pattern=(
                "Fit an initial classifier on January rows. Feed February's labeled training "
                "chunk and evaluate on a later frozen holdout.",
                "The update should advance the training cursor and add evidence from February. "
                "The held-out rows stay outside the estimator updates.",
                "Compare the pre-update and post-update versions on the same holdout and record "
                "which chunks each model consumed.",
            ),
            related_concepts=("online-class-discovery", "online-bundle-boundary"),
        ),
        _note(
            key="online-class-discovery",
            title="Classifier classes= on first partial_fit",
            summary="Classifiers need the full label vocabulary on init: explicit classes= or train-target discovery (labels only).",
            definition=(
                "Sklearn classifiers require classes= on the first partial_fit. "
                "BuildML accepts an explicit vocabulary or discovers it from the "
                "full train target column before streaming chunks (features from "
                "unseen rows are not used until their chunk is applied)."
            ),
            intuition=(
                "Tell the grader which answer choices exist before grading the "
                "first page: you do not need to read future essays to know the "
                "letter options."
            ),
            formal_idea=(
                "C = classes(y_train) or user-provided; first partial_fit(X0, y0, classes=C)."
            ),
            why_it_matters=(
                "Missing classes cause hard failures when a later chunk introduces a label.",
            ),
            how_buildml_uses=(
                "session.online.fit(classes=...) or automatic train-target discovery with disclosure.",
            ),
            interpretation_rules=(
                "Read plan.classes_ and the class-discovery disclosure on session.online.fit.",
            ),
            assumptions=("Train targets span (or classes= lists) every label the stream may emit.",),
            failure_modes=("Omitting a rare class that appears only in a late chunk.",),
            anti_patterns=("Expanding classes silently mid-stream without a declared contract.",),
            worked_example_pattern=(
                "Train a streaming classifier whose first chunk contains class A only, but whose "
                "declared vocabulary includes A and B.",
                "Providing both classes lets the estimator allocate its class structure at "
                "initialization. Automatically discovering classes from all training labels "
                "assumes those labels are available upfront.",
                "Declare the vocabulary for a truly incremental setting. Decide how to handle an "
                "unexpected class before accepting a new update.",
            ),
            related_concepts=("online-partial-fit", "leakage-boundary"),
        ),
        _note(
            key="online-drift-disclose",
            title="Optional chunk drift disclosure",
            summary="Compare each incoming training chunk's feature means with those from initialization.",
            definition=(
                "When drift_disclose=True, each update compares chunk feature "
                "means to the init-chunk means and flags large relative shifts. "
                "Richer train/test drift screens remain on Session.eda()."
            ),
            intuition=(
                "A change in a feature mean can point to a new population or measurement process. "
                "Compare the affected feature, units and observed cases to understand it."
            ),
            formal_idea=(
                "flag if |μ_chunk − μ_init| / max(|μ_init|, ε) ≥ 0.5 for a feature."
            ),
            why_it_matters=(
                "Catching gross feature shifts mid-stream prevents silent quality cliffs.",
            ),
            how_buildml_uses=(
                "session.online.partial_fit returns drift_notes; walkthrough surfaces them.",
            ),
            interpretation_rules=(
                "Treat drift_notes as disclosure, not automatic remediation.",
            ),
            assumptions=("Init means were recorded at session.online.fit.",),
            failure_modes=("Treating the lite screen as a production drift monitor.",),
            anti_patterns=("Building a streaming platform claim from mean-shift notes.",),
            worked_example_pattern=(
                "After initialization, average monthly usage rises from 10 to 16 in an incoming "
                "chunk. Read the drift notes alongside the update ledger.",
                "A mean shift signals changed inputs. It could come from customer mix, "
                "seasonality, or a changed measurement process.",
                "Check the population and process before changing the model. Evaluate on recent "
                "labeled rows to see whether performance also moved.",
            ),
            related_concepts=("online-partial-fit", "online-bundle-boundary"),
        ),
        _note(
            key="online-river-streaming",
            title="River streaming backend (buildml[online-industry])",
            summary="River estimators update one row at a time and can monitor prediction errors from the update sequence.",
            definition=(
                "The industry online backend wraps River classifiers/regressors with "
                "partial_fit-style updates on train chunks and optional ADWIN or "
                "Page-Hinkley drift detectors on errors from predictions made before each training update."
            ),
            intuition=(
                "For each incoming training row, predict with the learner's current state. "
                "Compare the prediction with its label, then learn from the row."
            ),
            formal_idea=(
                "The detector reads the ordered errors from predictions made before updating the learner on each labelled training row."
            ),
            why_it_matters=(
                "An error-based detector can flag a change during updates. Frozen holdout assessment still gives separate evidence about future predictions.",
                "Catalog defaults to River when installed: read backend on the plan.",
            ),
            how_buildml_uses=(
                "session.online.fit(backend='industry', estimator='river_logistic'|...).",
                "Drift disclosures attached to session.online.partial_fit / session.online.evaluate.",
            ),
            interpretation_rules=(
                "Read backend, estimator, drift_notes, and update_mode on results.",
            ),
            assumptions=("River extra installed; classification vs regression estimator matches task.",),
            failure_modes=("Expecting River to run without buildml[online-industry].",),
            anti_patterns=("Claiming a full streaming platform from River adapters.",),
            worked_example_pattern=(
                "Compare streaming updates for a queue classifier under a fixed chronological "
                "evaluation protocol. Record when the error-based detector flags a change.",
                "A sustained rise in errors can produce a flag after predictions are compared "
                "with their labels. The flag reflects the detector and its observed error stream.",
                "Check label delays and evaluate the effect of responding to a flag using a later "
                "period.",
            ),
            related_concepts=("online-drift-disclose", "online-partial-fit"),
        ),
        _note(
            key="online-torch-continual",
            title="Torch replay / EWC continual learning (buildml[torch])",
            summary="Tabular MLP with replay buffer or EWC penalty: classification-only incremental path.",
            definition=(
                "Torch online backends train a small tabular MLP with either experience "
                "replay (replay_mlp) or elastic weight consolidation (ewc_mlp) across "
                "train chunks. Regression is not supported on this path."
            ),
            intuition=(
                "Both methods learn from a bounded buffer. The EWC variant also limits moves away "
                "from previously estimated important parameter values."
            ),
            formal_idea=(
                "Replay uses cross-entropy on mini-batches from the current buffer. "
                "EWC adds a squared displacement penalty weighted by parameter importance and a global strength."
            ),
            why_it_matters=(
                "Neural continual learning differs from sklearn partial_fit semantics.",
            ),
            how_buildml_uses=(
                "session.online.fit(backend='torch', estimator='replay_mlp'|'ewc_mlp').",
            ),
            interpretation_rules=("Read n_updates, n_seen_rows, and backend on OnlinePlan.",),
            assumptions=("Torch installed; classification task.",),
            failure_modes=("Calling replay_mlp for regression: refused at resolve time.",),
            anti_patterns=("Treating replay MLP as full lifelong learning at scale.",),
            worked_example_pattern=(
                "Train on two label distributions in sequence. After the second chunk, compare "
                "replay and consolidation on old and new held-out rows.",
                "Replay revisits stored examples. Consolidation limits changes to parameters "
                "deemed important to earlier learning.",
                "Check performance on both periods before selecting a method. Report the "
                "performance tradeoff alongside memory and time.",
            ),
            related_concepts=("online-partial-fit", "online-bundle-boundary"),
        ),
        _note(
            key="online-bundle-boundary",
            title="Online-learning bundle boundary",
            summary="buildml.online_bundle.v1 stores OnlinePlan (estimator + cursor + update history); Session checkpoints do not embed it.",
            definition=(
                "An online bundle persists the incremental estimator, class "
                "vocabulary, train cursor, seen indices, and update ledger. "
                "Session checkpoints persist data/roles/splits/history: not "
                "OnlinePlan weights."
            ),
            intuition=(
                "Save the incremental estimator and update positions "
                "alongside the matching data snapshot."
            ),
            formal_idea=(
                "The Session checkpoint can restore the original data. "
                "The online bundle restores the estimator and the progress through that data."
            ),
            why_it_matters=("The update history shows which batches the restored learner has already seen. Check it before applying the next batch.",),
            how_buildml_uses=("session.online.save_bundle / session.online.load_bundle.",),
            interpretation_rules=("Read meta.json format buildml.online_bundle.v1.",),
            assumptions=("Feature contract and target role still match at load time.",),
            failure_modes=("Expecting checkpoint_load to restore OnlinePlan.",),
            anti_patterns=("Treating active-learning bundles as online plans.",),
            worked_example_pattern=(
                "Pause a stream after chunk 10 and save its bundle. Reload it and run the "
                "recorded next chunk in a comparison with an uninterrupted run.",
                "Check the next chunk ID, class order, and predictions. Replaying chunk 10 would "
                "give some rows extra influence.",
                "Confirm the saved cursor and source ordering before resuming and preserve the "
                "update history with the model.",
            ),
            related_concepts=("online-partial-fit", "activelearning-bundle-boundary"),
        ),
    )
}
