# Self-supervised quickstart

```bash
pip install "buildml[torch]"
```

Use `session.ssl.fit_pretext()` to learn from training features before you
use labels. The default in this example, `simclr_tabular`, learns by
comparing perturbed copies of training rows. Use
`session.ssl.finetune_head()` to fit a predictor on the labeled training
rows, then `session.ssl.evaluate()` to score it.

[Self-supervised deep](selfsupervised-deep.md) ·
Runnable example: [`examples/selfsupervised_masked_tabular_loop.py`](../examples/selfsupervised_masked_tabular_loop.py) ·
Evidence: [ssl-representation-probe](https://github.com/TechLeo-Libraries/BuildML/tree/main/proofs/ssl-representation-probe)

```python
import numpy as np
import pandas as pd

from buildml import Session

rng = np.random.default_rng(0)
x0 = rng.normal([-1.0, -1.0], 0.7, size=(100, 2))
x1 = rng.normal([1.5, 1.2], 0.7, size=(100, 2))
frame = pd.DataFrame(np.vstack([x0, x1]), columns=["x", "y"])
frame["label"] = [0] * 100 + [1] * 100

session = (
    Session.ingest(frame)
    .set_roles({"x": "feature", "y": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0)
    .scale(method="standard")
)

# Default: simclr_tabular when torch installed
pre = session.ssl.fit_pretext(latent_dim=8, epochs=30, batch_size=32)
print(pre.method, pre.pretext_loss)

head = session.ssl.finetune_head(estimator="logistic_regression")
ev = session.ssl.evaluate(partition="test")
print(ev.metrics)

bundle = session.ssl.save_bundle("artifacts/ssl_bundle")  # buildml.ssl_bundle.v2
```

Other tabular methods: `byol_tabular`, `vicreg_tabular`, `mae_tabular`, `vae_tabular`.

Text SSL (`buildml[ssl]`):

```python
# Requires: pip install "buildml[ssl]"; downloads a sentence-transformer on first use.
import pandas as pd
from buildml import Session

frame = pd.DataFrame({"text": [f"invoice payment issue {i}" if i % 2 else f"parcel delivery issue {i}" for i in range(40)],
                      "label": [i % 2 for i in range(40)]})
session = (Session.ingest(frame)
    .set_roles({"text": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0))
session.ssl.fit_pretext(method="hf_text_ssl", text_column="text", latent_dim=384)
```

Vision SSL (`buildml[vision]`):

```python
# Requires: pip install "buildml[vision]"
import numpy as np
import pandas as pd
from buildml import Session

rng = np.random.default_rng(0)
frame = pd.DataFrame({"image": [rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8) for _ in range(24)],
                      "label": [i % 2 for i in range(24)]})
session = (Session.ingest(frame)
    .set_roles({"image": "feature", "label": "target"})
    .split(test_size=0.25, stratify=True, random_state=0))
session.ssl.fit_pretext(method="vision_ssl", image_column="image", backbone="resnet18",
                        weight_mode="mock", epochs=2)
```

**Deprecated:** `method="masked_tabular"` (sklearn MLP): migrate to Torch methods.
