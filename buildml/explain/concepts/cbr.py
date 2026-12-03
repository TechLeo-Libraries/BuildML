# ruff: noqa: E501
"""Case-based reasoning concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

CBR_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="cbr-case-memory",
            title="Tabular case memory (train-only)",
            summary="CBR stores train rows as cases (features + solution/label) and never builds memory from Session test.",
            definition=(
                "A CaseBase is a collection of cases. Each case has numeric "
                "(and optional categorical) features plus a solution "
                "(class label or regression outcome). session.cbr.fit builds the "
                "memory from Session train only."
            ),
            intuition=(
                "Remember past solved examples; for a new query, find similar "
                "past cases and reuse their answers."
            ),
            formal_idea=(
                "Case memory M = {(x_i, y_i)} from train. Query q → "
                "neighbors N_k(q) ⊂ M under distance d."
            ),
            why_it_matters=(
                "Train-only memory preserves holdout independence.",
                "Traces show which cases influenced each prediction.",
            ),
            how_buildml_uses=(
                "session.cbr.fit → session.cbr.retrieve / session.cbr.predict / session.cbr.evaluate.",
            ),
            interpretation_rules=(
                "Inspect CaseTrace.neighbor_case_ids, distances, weights.",
                "train_score is in-sample (often includes self as nearest).",
            ),
            assumptions=("Non-null features/targets on train; split present.",),
            failure_modes=(
                "Empty train; null features; k larger than memory (capped).",
            ),
            anti_patterns=(
                "Building the case base from the full dataset before split.",
                "Calling CBR 'tabular RAG'.",
            ),
            worked_example_pattern=(
                "Build a case base from historical repair tickets whose fixes are known. Hold out "
                "next month's tickets before building the memory.",
                "A retrieved ticket can provide a known resolution and an example of a similar "
                "failure. Holdout tickets stay outside the case base during evaluation.",
                "Check relevance and solution accuracy on the holdout. Retain new tickets after "
                "their fixes are verified and the evaluation has ended.",
            ),
            related_concepts=(
                "cbr-retrieve-reuse",
                "cbr-vs-rag",
                "cbr-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="cbr-retrieve-reuse",
            title="Retrieve, reuse, adapt, retain",
            summary="Classic CBR cycle lite: kNN retrieve → vote/average/local model → optional offset adapt → optional leakage-safe retain.",
            definition=(
                "Retrieve: k nearest under euclidean / manhattan / cosine / "
                "mixed (Gower-style). Reuse: majority or distance-weighted "
                "vote (classification); distance-weighted mean, local mean, "
                "or local Ridge (regression). Adapt='offset' is a lite blend. "
                "session.cbr.retain appends labeled cases with disclosure and refuses "
                "validation/test indices."
            ),
            intuition=(
                "Find neighbors, combine their solutions, optionally keep new "
                "labeled examples: without contaminating holdout."
            ),
            formal_idea=(
                "ŷ(q) = reuse({y_i : i ∈ N_k(q)}, weights=1/(d+ε)). "
                "Retain adds (x', y') only if index ∉ holdout."
            ),
            why_it_matters=(
                "Reuse mode and metric are disclosed on the plan.",
                "Retain without disclosure or holdout checks is leakage.",
            ),
            how_buildml_uses=(
                "session.cbr.predict applies reuse; session.cbr.retain updates memory.",
            ),
            interpretation_rules=(
                "Read plan.metric / plan.reuse / CaseTrace notes.",
                "Retain requires source_disclosure.",
            ),
            assumptions=("Distance is meaningful after scale/encode.",),
            failure_modes=(
                "Unscaled features dominating L2; unknown categoricals → -1.",
            ),
            anti_patterns=(
                "Retaining Session test rows into the case base.",
                "Treating in-sample train_score as holdout accuracy.",
            ),
            worked_example_pattern=(
                "Three nearby repair cases have labels A, A, and B. Two A cases are far away "
                "compared with the B case.",
                "Unweighted voting picks A. Distance-weighted voting can pick B, depending on the "
                "weights, because it gives the closest case more influence.",
                "Inspect distance and neighbor labels when the rules disagree. Choose the rule on "
                "validation cases, then keep it fixed for test.",
            ),
            related_concepts=(
                "cbr-case-memory",
                "cbr-vs-rag",
                "cbr-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="cbr-vs-rag",
            title="CBR ≠ RAG",
            summary="RAG retrieves text chunks for generation; CBR retrieves tabular cases to reuse solutions for supervised-style tasks.",
            definition=(
                "RAG (buildml.rag) indexes a document corpus, retrieves "
                "chunks (dense/BM25/hybrid), and optionally generates an "
                "answer with citations. CBR indexes train rows as cases and "
                "reuses labels/outcomes: no LLM generation path."
            ),
            intuition=(
                "Both say 'find similar things', but RAG is for documents/"
                "answers and CBR is for labeled tabular episodes."
            ),
            formal_idea=(
                "RAG: query → documents → (optional) LLM. "
                "CBR: query features → cases → ŷ via reuse."
            ),
            why_it_matters=(
                "Different Session APIs, metrics, bundles, and leakage models.",
                "Do not call CBR 'tabular RAG'.",
            ),
            how_buildml_uses=(
                "Separate packages: buildml.cbr vs buildml.rag; separate "
                "Session state (_cbr_plan vs _rag_*).",
            ),
            interpretation_rules=(
                "Use RAG for text grounding; use CBR for case→solution.",
            ),
            assumptions=("Product surfaces stay distinct.",),
            failure_modes=(
                "Sharing RAG index state with CBR case memory.",
            ),
            anti_patterns=(
                "Routing CBR through session.rag.retrieve / session.rag.generate.",
                "Requiring buildml[rag] extras for CBR.",
            ),
            worked_example_pattern=(
                "A user asks which repair code fits a known combination of sensor readings and "
                "then asks what the code means.",
                "Case-based reasoning can reuse the repair labels of similar training records. "
                "Retrieval from manuals can supply passages explaining the code.",
                "Evaluate the predicted repair code against labeled tickets and assess the "
                "retrieved explanation separately against the manuals.",
            ),
            related_concepts=(
                "cbr-case-memory",
                "cbr-retrieve-reuse",
                "rag-retrieval-metrics",
                "leakage-boundary",
            ),
        ),
        _note(
            key="cbr-bundle-boundary",
            title="CBR bundle vs Session checkpoint",
            summary="buildml.cbr_bundle.v1 stores CbrPlan; Session checkpoints do not embed the case memory.",
            definition=(
                "session.cbr.save_bundle writes meta.json + cbr_plan.joblib. "
                "checkpoint_save stores workflow state without the case base."
            ),
            intuition=(
                "Reload the learner with session.cbr.load_bundle; reload the workflow "
                "with checkpoint_load."
            ),
            formal_idea=(
                "Artifact separation: learner bundle ⊥ Session checkpoint."
            ),
            why_it_matters=(
                "Prevents silent loss of case memory across restarts.",
            ),
            how_buildml_uses=(
                "session.cbr.save_bundle / session.cbr.load_bundle.",
            ),
            interpretation_rules=(
                "Confirm meta.json format == buildml.cbr_bundle.v1.",
            ),
            assumptions=("Writable path; matching feature columns on reload.",),
            failure_modes=("Expecting checkpoint_load to restore CbrPlan.",),
            anti_patterns=(
                "Treating RAG bundles and CBR bundles as interchangeable.",
            ),
            worked_example_pattern=(
                "Save a case base and query it with a fixed fault record before and after reload.",
                "Check the returned case order, distances, and reused repair label. Changes to "
                "distance settings or feature order can change all three.",
                "Keep the loaded cases, feature contract, and distance rule together when moving "
                "the model.",
            ),
            related_concepts=(
                "cbr-case-memory",
                "checkpoint-integrity",
                "leakage-boundary",
            ),
        ),
    )
}
