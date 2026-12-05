# ruff: noqa: E501
"""Self-supervised learning concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

SELFSUPERVISED_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="ssl-pretext-then-head",
            title="SSL pretext then supervised head",
            summary="Pretrain a representation on train features (labels ignored), freeze it, then attach a head on labeled train rows only.",
            definition=(
                "Self-supervised hooks learn f_pretext on X_train, export "
                "representations z = enc(X), then fit a supervised head g on labeled "
                "(z_train, y_train) without updating the encoder during head fit."
            ),
            intuition=(
                "First practice describing the worksheets without looking at answers; "
                "then learn a small decoder from the scarce graded pages."
            ),
            formal_idea=(
                "min_θ L_pretext(X_train; θ); freeze enc_θ; "
                "min_φ L_sup(g_φ(enc_θ(X_labeled)), y_labeled)."
            ),
            why_it_matters=(
                "Separating pretext from head keeps unlabeled abundance useful without "
                "leaking holdout labels into representation learning.",
            ),
            how_buildml_uses=(
                "session.ssl.fit_pretext → session.ssl.finetune_head → session.ssl.evaluate.",
                "session.ssl.transform can attach embedding columns for classical Session.fit.",
            ),
            interpretation_rules=(
                "Reconstruction MAE is a pretext diagnostic, not predictive utility.",
                "Read n_labeled_train / n_unlabeled_skipped on the head fit.",
            ),
            assumptions=("Train features are numeric and imputed/scaled as needed.",),
            failure_modes=(
                "Updating the encoder on test during 'fine-tune'.",
                "Treating train reconstruction error as accuracy.",
            ),
            anti_patterns=(
                "Calling reconstruction MAE a classification score.",
            ),
            worked_example_pattern=(
                "Train a representation from unlabeled training sensor rows, freeze it, and fit a "
                "classifier head on the labeled training embeddings.",
                "The head can benefit from structure learned without labels. Compare it with a "
                "classifier trained directly on the same labeled rows.",
                "Compare both on untouched data and inspect which downstream classes improve. Use "
                "reconstruction loss to assess the pretext task.",
            ),
            related_concepts=("ssl-masked-tabular", "semisupervised-label-missingness"),
        ),
        _note(
            key="ssl-masked-tabular",
            title="Masked tabular pretext",
            summary="Mask input features, train a reconstruction network and use its intermediate activations as a representation.",
            definition=(
                "Masked tabular SSL randomly masks a fraction of train features, "
                "trains a multi-output MLP to reconstruct the original vector, and "
                "exports latent-layer activations as the representation."
            ),
            intuition=(
                "Cover some cells, learn to fill them from the rest, then keep the "
                "internal summary vector as features for a small classifier."
            ),
            formal_idea=(
                "Sample mask M; minimize ||g_ψ(h_θ(x ⊙ (1-M) ⊕ fill)) - x||; "
                "representation z = h_θ(x)."
            ),
            why_it_matters=(
                "Learns tabular representations by reconstructing masked training features.",
            ),
            how_buildml_uses=(
                "method='masked_tabular' on session.ssl.fit_pretext (core sklearn path).",
            ),
            interpretation_rules=(
                "Contrastive SimCLR/MoCo and BERT-from-scratch are out of scope here.",
            ),
            assumptions=("Enough train rows for a small MLP; mask_ratio ∈ (0,1).",),
            failure_modes=("Mask ratio 0 or 1; colliding representation column names.",),
            anti_patterns=(
                "Choosing a pretext task without checking whether its representations improve held-out performance.",
            ),
            worked_example_pattern=(
                "Hide one measurement in each training row and train a network to reconstruct "
                "measurements from its remaining inputs.",
                "Good reconstruction can show that the network captures relationships among "
                "columns. It may simply reconstruct dominant variation that is unrelated to the "
                "eventual label.",
                "Fit a downstream head on frozen embeddings and compare with raw features on "
                "validation rows.",
            ),
            related_concepts=("ssl-pretext-then-head", "ssl-vs-backbone-transfer"),
        ),
        _note(
            key="ssl-vs-backbone-transfer",
            title="Tabular SSL vs Torch backbone transfer",
            summary="Tabular masked pretext is core Session SSL; vision/audio/speech freeze/finetune stays on session.dl.load_backbone / session.dl.attach_head.",
            definition=(
                "BuildML separates tabular self-supervised hooks from optional Torch "
                "pretrained backbone transfer. The backbone path loads published weights "
                "(or mock/none) and attaches a head; it is not tabular masked AE training."
            ),
            intuition=(
                "A tabular pretext encoder learns from your training table. A transfer workflow "
                "starts from existing weights and can keep the backbone frozen while training a head."
            ),
            formal_idea=(
                "Tabular: fit enc on X_train. Backbone: load f_pretrained; train head "
                "on frozen or lightly finetuned features."
            ),
            why_it_matters=(
                "The choice determines what input preprocessing, dependencies and training evidence you need.",
            ),
            how_buildml_uses=(
                "session.ssl.fit_pretext vs session.dl.load_backbone + session.dl.attach_head.",
            ),
            interpretation_rules=(
                "Do not claim the tabular path trains Whisper/BERT foundations.",
            ),
            assumptions=("Torch/speech extras installed for backbone paths.",),
            failure_modes=("Calling backbone transfer 'tabular SSL' without disclosure.",),
            anti_patterns=(
                "Using a tabular masked-reconstruction encoder for images or audio without a suitable representation.",
            ),
            worked_example_pattern=(
                "For photographs, evaluate a frozen image encoder and a small supervised head. "
                "For tabular machine readings, evaluate a masked-feature representation.",
                "The image encoder uses weights learned on an earlier image task. The masked "
                "tabular encoder learns from the training table's observed columns.",
                "Use the approach compatible with your data and evaluation task. Compare with a "
                "simple supervised baseline under the same labeling budget.",
            ),
            related_concepts=("ssl-pretext-then-head", "ssl-masked-tabular"),
        ),
        _note(
            key="ssl-bundle-boundary",
            title="Self-supervised bundle boundary",
            summary="buildml.selfsupervised_bundle.v1 stores the encoder (+ optional head); checkpoints and Torch trainer bundles are different artifacts.",
            definition=(
                "An SSL bundle persists the train-fitted SelfSupervisedPlan and optional "
                "SSLHeadPlan. Session checkpoints and Torch trainer bundles do not "
                "substitute for it."
            ),
            intuition=(
                "Restore the learned encoder and head together when the prediction workflow depends on both."
            ),
            formal_idea=(
                "Use the SSL bundle to restore the fitted encoder and optional head. "
                "Restore the Session data and split separately when you need to continue development."
            ),
            why_it_matters=("Loading the wrong artifact can omit model weights or required loader configuration.",),
            how_buildml_uses=("session.ssl.save_bundle / session.ssl.load_bundle.",),
            interpretation_rules=("Read meta.json format buildml.selfsupervised_bundle.v1.",),
            assumptions=("Feature contract still matches at load time.",),
            failure_modes=("Expecting checkpoint_load to restore SelfSupervisedPlan.",),
            anti_patterns=("Assuming torch_bundle load restores masked tabular encoders.",),
            worked_example_pattern=(
                "Save a pretext encoder and its trained supervised head, then reload them and "
                "transform a small fixed batch.",
                "Compare embedding shape and values, followed by classifier scores. The head "
                "requires the same embedding order and scaling it saw during training.",
                "Version the source feature layout, encoder, and head together before serving new "
                "rows.",
            ),
            related_concepts=("ssl-pretext-then-head",),
        ),
    )
}
