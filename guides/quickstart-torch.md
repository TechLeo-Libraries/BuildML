# Torch quickstart

```bash
pip install "buildml[torch]"
```

Use `session.dl.fit` to train a Torch model. BuildML stores the Torch result
separately from the model fitted with `session.fit`. Split the data before
building the loaders. For tabular loaders, BuildML uses a multilayer
perceptron (MLP) when you leave out the Torch module.

Backbone weights default to `mock`. Install `buildml[speech]` to use a
speech recognition backend.

Text loaders require positive integer `batch_size`, `max_len` and `min_freq`
values. `max_vocab` must be an integer of at least two, including `<pad>` and
`<unk>`. Booleans, numeric strings, fractional and non-finite counts are refused
before loader state is attached. NumPy integer counts are supported.

Backbone heads require an integer `n_classes >= 2` and a boolean or `None` for
`freeze_backbone`. Invalid options are refused before changing parameter flags.
After a freeze override, replacing the head with `freeze_backbone=None` keeps
the Session's latest freeze setting. Offline random-weight checks verify wiring
and gradients; they do not establish pretrained model quality.

[Torch deep](torch-deep.md) ·
Runnable example: [`examples/torch_tabular_mlp_loop.py`](../examples/torch_tabular_mlp_loop.py) ·
Evidence: [torch-tabular-underwrite](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/torch-tabular-underwrite) ·
[Speech](speech-asr-finetune.md) ·
[Serve](serve-deploy.md)


Classical `Session.fit` stays the default sklearn path. Torch methods use the
`session.dl` namespace and store results in `session.dl.train_result`.

```python
import pandas as pd
import torch
from torch import nn

from buildml import Session

from sklearn.datasets import make_classification

X, y = make_classification(n_samples=80, n_features=2, n_informative=2,
                           n_redundant=0, random_state=42)
frame = pd.DataFrame(X, columns=["a", "b"])
frame["label"] = y



class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


session = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "label": "target"})
    .split(
        test_size=0.25,
        validation_size=0.25,
        stratify=True,
        random_state=42,
    )
)

# Optional classical prep first (not auto-applied before loaders).
# session.impute(strategy="median").scale(method="standard")

session.dl.make_loaders(batch_size=4, normalize=True, seed=42)
session.dl.fit(
    TinyMLP(),
    epochs=6,
    learning_rate=5e-3,
    device="cpu",
    early_stopping_patience=3,
    scheduler="none",
)

# Prefer validation while iterating; reserve test for a fixed recipe.
validation = session.dl.evaluate(partition="validation")
test = session.dl.evaluate(partition="test")
print(test.metrics)

curve = session.dl.training_curve()
print(curve.disclosures)

bundle = session.dl.save_bundle("artifacts/torch_bundle")
```

Reload and optionally resume:

```python
import pandas as pd
import torch
from torch import nn

from buildml import Session

from sklearn.datasets import make_classification

X, y = make_classification(n_samples=80, n_features=2, n_informative=2,
                           n_redundant=0, random_state=42)
frame = pd.DataFrame(X, columns=["a", "b"])
frame["label"] = y



class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


session = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "label": "target"})
    .split(
        test_size=0.25,
        validation_size=0.25,
        stratify=True,
        random_state=42,
    )
)

# Optional classical prep first (not auto-applied before loaders).
# session.impute(strategy="median").scale(method="standard")

session.dl.make_loaders(batch_size=4, normalize=True, seed=42)
session.dl.fit(
    TinyMLP(),
    epochs=6,
    learning_rate=5e-3,
    device="cpu",
    early_stopping_patience=3,
    scheduler="none",
)

# Prefer validation while iterating; reserve test for a fixed recipe.
validation = session.dl.evaluate(partition="validation")
test = session.dl.evaluate(partition="test")
print(test.metrics)

curve = session.dl.training_curve()
print(curve.disclosures)

bundle = session.dl.save_bundle("artifacts/torch_bundle")

restored = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "label": "target"})
    .split(
        test_size=0.25,
        validation_size=0.25,
        stratify=True,
        random_state=42,
    )
)
restored.dl.load_bundle(bundle, TinyMLP(), map_location="cpu", trusted=True)
restored.dl.make_loaders(batch_size=4, normalize=True, seed=42)
restored.dl.evaluate(partition="test")
# Additional epochs; optimizer/scheduler state restored when compatible.
restored.dl.fit(TinyMLP(), epochs=2, resume=True, device="cpu")
```

Explain catalog coverage:

```python
import pandas as pd
import torch
from torch import nn

from buildml import Session

from sklearn.datasets import make_classification

X, y = make_classification(n_samples=80, n_features=2, n_informative=2,
                           n_redundant=0, random_state=42)
frame = pd.DataFrame(X, columns=["a", "b"])
frame["label"] = y



class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


session = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "label": "target"})
    .split(
        test_size=0.25,
        validation_size=0.25,
        stratify=True,
        random_state=42,
    )
)

# Optional classical prep first (not auto-applied before loaders).
# session.impute(strategy="median").scale(method="standard")

before = session.explain("session.dl.fit", moment="before")
print(before.operation, before.prerequisite_chain)
```

## Artifacts

| Artifact | Schema | Contains | Does not contain |
| --- | --- | --- | --- |
| Session checkpoint | existing checkpoint formats | data, roles, splits, history | Torch weights / optimizer |
| Torch trainer bundle | `buildml.torch_bundle.v1` | weights, optimizer (+ scheduler), config, history, feature contract, optional multimodal_preprocess (image/audio stats, rates, layout) | dataset rows, split indices; load does not rebuild DataLoaders |

Layout: `<path>/meta.json` + `<path>/trainer.pt`.

## Built-in models and text path

```python
import pandas as pd
import torch
from torch import nn

from buildml import Session

from sklearn.datasets import make_classification

X, y = make_classification(n_samples=80, n_features=2, n_informative=2,
                           n_redundant=0, random_state=42)
frame = pd.DataFrame(X, columns=["a", "b"])
frame["label"] = y



class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


session = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "label": "target"})
    .split(
        test_size=0.25,
        validation_size=0.25,
        stratify=True,
        random_state=42,
    )
)

# Optional classical prep first (not auto-applied before loaders).
# session.impute(strategy="median").scale(method="standard")

text_frame = pd.DataFrame({
    "text": [f"help with invoice payment {i}" if i % 2 else f"track parcel delivery {i}" for i in range(40)],
    "label": [i % 2 for i in range(40)],
})
text_session = (Session.ingest(text_frame)
    .set_roles({"text": "feature", "label": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0))

# Tabular happy path: omit module to use the built-in MLP
session.dl.make_loaders()
session.dl.fit(epochs=5, device="auto")  # builds TabularMLP from the contract

# Fold-local CV (not nested hyperparameter search)
cv = session.dl.cross_validate(n_folds=3, epochs=2)

# Text / sequence modality
text_session.dl.make_text_loaders(text_column="text")
text_session.dl.fit(epochs=3)  # builds embedding text classifier
```

## Nested search and multimodal

```python
import pandas as pd
import torch
from torch import nn

from buildml import Session

from sklearn.datasets import make_classification

X, y = make_classification(n_samples=80, n_features=2, n_informative=2,
                           n_redundant=0, random_state=42)
frame = pd.DataFrame(X, columns=["a", "b"])
frame["label"] = y



class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


session = (
    Session.ingest(frame)
    .set_roles({"a": "feature", "b": "feature", "label": "target"})
    .split(
        test_size=0.25,
        validation_size=0.25,
        stratify=True,
        random_state=42,
    )
)

# Optional classical prep first (not auto-applied before loaders).
# session.impute(strategy="median").scale(method="standard")

import numpy as np
rng = np.random.default_rng(0)
df = pd.DataFrame({"x1": rng.normal(size=40),
                   "text": ["payment issue" if i % 2 else "delivery issue" for i in range(40)],
                   "y": [i % 2 for i in range(40)]})
df_with_images = pd.DataFrame({"x1": rng.normal(size=40),
    "image": [rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8) for _ in range(40)],
    "y": [i % 2 for i in range(40)]})
df_with_audio = pd.DataFrame({"x1": rng.normal(size=40),
    "audio": [rng.normal(size=16000).astype("float32") for _ in range(40)],
    "y": [i % 2 for i in range(40)]})

# Nested Torch HPO (outer estimate after inner search; fold-local normalize)
nested = session.dl.nested_cv(
    param_grid={"learning_rate": [1e-3, 1e-2], "hidden": [(32,), (64, 32)]},
    outer_cv=3,
    inner_cv=2,
    epochs=2,
)
print(nested.mean_metrics, nested.consensus_params)

# Tabular + text fusion (default built-in = concat; gated via build_multimodal_fusion)
from buildml.dl.multimodal import build_multimodal_fusion

mm = (
    Session.ingest(df)
    .set_roles({"x1": "feature", "text": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0)
)
mm_bundle = mm.dl.make_multimodal_loaders(text_column="text")
# mm.dl.fit(epochs=5, mixed_precision=False)  # concat built-in; AMP is CUDA-only
mm.dl.fit(
    build_multimodal_fusion(mm_bundle.multimodal_contract, fusion="gated"),
    epochs=5,
    mixed_precision=False,
)
mm.dl.export("model.ts.pt", format="torchscript")
# Restore frozen multimodal_preprocess after session.dl.load_bundle:
# mm.dl.make_multimodal_loaders(text_column="text", use_saved_preprocess=True)

# Image multimodal (path or array column ⊕ tabular and/or text)
img = (
    Session.ingest(df_with_images)
    .set_roles({"x1": "feature", "image": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0)
)
img.dl.make_image_loaders(
    image_column="image", image_size=(32, 32), normalize_images=True
)
img.dl.fit(epochs=5, device="cpu")

# Audio multimodal (path or waveform column ⊕ tabular and/or text and/or image)
aud = (
    Session.ingest(df_with_audio)
    .set_roles({"x1": "feature", "audio": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0)
)
aud.dl.make_audio_loaders(
    audio_column="audio",
    audio_sample_rate=16000,
    audio_max_samples=16000,
    normalize_audio=True,
)
aud.dl.fit(epochs=5, device="cpu")

# Speech ASR (stub is CI-safe) + classify finetune-lite / domain adapt
# pip install "buildml[speech]" for transformers Whisper-class backend
speech = (
    Session.ingest(df_with_audio)
    .set_roles({"audio": "feature", "y": "target"})
    .split(test_size=0.2, validation_size=0.2, stratify=True, random_state=0)
)
asr = speech.dl.transcribe(audio_column="audio", backend="stub")
# speech.dl.evaluate_asr(references=[...])  # WER/CER; reuses last ASR texts if hypotheses omitted
speech.dl.domain_adapt_speech(epochs=5, device="cpu", audio_column="audio")
# speech.dl.refuse_speech_pretrain()  # raises an error: training speech foundation models is unsupported

# Pretrained backbone hooks (mock weights = CI-safe; only the documented architectures are supported)
# pip install "buildml[pretrained]"  # vision+speech extras
# from buildml.dl.zoo import list_pretrained_backbones
# print(list_pretrained_backbones())  # resnet34/50, vit_b_32, hubert_base, whisper_base_encoder, ...
# backbone = session.dl.load_backbone("vision", "resnet34", weights="mock")
# session.dl.attach_head(n_classes=2, freeze_backbone=True)

# Multi-node DDP (launch under torchrun; each process runs this)
# torchrun --nnodes=2 --nproc_per_node=2 --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT train.py
# session.dl.fit_ddp(module_factory, multi_node=True, epochs=5)
# session.dl.emit_k8s_ddp("job.yaml", nnodes=2, include_configmap=True)  # ConfigMap+GPU template
# session.dl.emit_k8s_serve("serve.yaml")  # Deployment+Service template

# Managed local serving (pip install "buildml[serve]")
# classical.save_pipeline("bundle/")
# classical.dl.serve("bundle/", kind="pipeline", api_keys=["dev-key"])
# or: buildml-serve --bundle bundle/ --kind pipeline --api-key dev-key
# Routes: /health, /metadata, /predict, /predict/batch (+ optional --ssl-certfile/--ssl-keyfile)
# Pack helpers (operator runs TorchServe / trtexec):
# session.dl.export("model.ts.pt"); session.dl.pack_torchserve("torchserve_dir/")
# session.dl.export("model.onnx", format="onnx"); session.dl.prepare_tensorrt("trt_plan/")
# compose example: deploy/torchserve/docker-compose.example.yml
```

## Limitations

- **CPU validation.** CI runs Torch on CPU (Python 3.11–3.12). CUDA/MPS
  are supported when available with explicit fallback warnings; GPU CI is not a
  PR blocker.
- **Tabular + text + image + audio multimodal in scope.** Built-in MLP, text
  classifier, and fusion (small CNN image branch + small 1D-CNN audio branch)
  support the documented loader types; custom `nn.Module` still works. Audio multimodal fusion
  uses small feature-extraction branches; it is not a speech foundation model. For ASR / speech classify finetune-lite see
  `session.dl.transcribe` / `session.dl.fit_speech` (`buildml[speech]`). Short clips are
  repeat-padded to `audio_max_samples` so global pooling stays informative
  without a lengths tensor in forward/export. Trainer bundles may store frozen
  multimodal preprocess meta; `session.dl.load_bundle` restores it for inspection but
  does not rebuild loaders: use `use_saved_preprocess=True` or `preprocess=` on
  `session.dl.make_multimodal_loaders`. Gated late fusion is available via
  `build_multimodal_fusion(..., fusion="gated")`.
- **Materialization.** Partition rows become tensors via the current Session
  frame (Pandas/NumPy bridge). No Polars/DuckDB zero-copy into DataLoaders.
- **Classical plans.** Session impute/encode/scale mutate the frame and are
  disclosed on loaders; `apply_plans=True` re-applies fitted plans (no refit).
  Fold-local classical plan refit is not automatic inside `session.dl.cross_validate`.
- **CV + nested search.** Use `session.dl.cross_validate` for fold-local estimates and
  `session.dl.nested_cv` / `session.dl.search` for hyperparameter selection. Do not tune
  early stop on test.
- **DDP / export / serve / packs.** `session.dl.fit_ddp` supports single-node spawn and
  torchrun multi-node (`multi_node=True`). `session.dl.emit_k8s_ddp` /
  `session.dl.emit_k8s_serve` write Job/Deployment YAML templates only (not live
  multi-cluster orchestration). `session.dl.export` is an alpha TorchScript/ONNX
  export interface; `session.dl.pack_torchserve` / `session.dl.prepare_tensorrt` write
  deployment recipes. Managed local serving is
  `buildml[serve]` / `session.dl.serve` / `buildml-serve` (localhost;
  `/metadata` + `/predict/batch`; optional API-key + local SSL: still not
  managed IAM).
- **Pretrained hooks vs FM pretrain.** `list_pretrained_backbones` /
  `session.dl.load_backbone` / `session.dl.attach_head` cover curated
  ResNet/ViT/Wav2Vec/HuBERT/Whisper-encoder hooks (`weights=mock` in CI).
  BuildML does **not** train Whisper-scale foundation models from scratch.
- **RAG / AI** are separate domains (`rag_*`, `ai_*`) that can call Torch tools.

See [glossary](glossary.md).
