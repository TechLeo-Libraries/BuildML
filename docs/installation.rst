Installation
============

BuildML supports Python 3.10 through 3.13.

.. important::

   **Default install:** ``pip install buildml`` installs Session **2.6.x**
   (Apache-2.0). The command selects the latest published stable release.
   This checkout contains version ``2.6.4``. Wheels ``2.4.0a3``–``2.6.0``
   omit ``operation_index.json`` and cannot ``import buildml``; install
   ``buildml>=2.6.1``. Verify the installation with::

      python -c "from buildml import Session; print(Session)"

   Legacy **1.x** remains available only if you pin
   ``buildml==1.0.9``.

Install from PyPI
-----------------

.. code-block:: console

   pip install buildml

That is the current stable Session line. Optional extras append the same
way, for example ``pip install "buildml[torch]"``.

To install the current development version from GitHub:

.. code-block:: console

   pip install "git+https://github.com/TechLeo-Libraries/BuildML.git"

For an editable installation, follow the source checkout instructions below.

Extras by job
-------------

The core install includes NumPy, pandas, PyArrow, and scikit-learn.
Choose the extra for the workflow you want to run.

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - If you need
     - Install
     - Adds
   * - Plots and static EDA
     - ``buildml[viz]``, ``[reports]``, ``[eda]``
     - matplotlib / seaborn; Sweetviz / profiling
   * - Local EDA app
     - ``buildml[dashboard]``
     - Interactive EDA app on localhost
   * - Polars / DuckDB
     - ``buildml[engines]``
     - engine adapters for ingest and prep
   * - Search / AutoML
     - ``buildml[optuna]``, ``[automl]``
     - Optuna; native AutoML
   * - Imbalance resample
     - ``buildml[imbalanced]``
     - imbalanced-learn
   * - Excel input
     - ``buildml[excel]``
     - spreadsheet ingest
   * - Time-series analysis
     - ``buildml[timeseries]``, ``[timeseries-prophet]``, ``[timeseries-ml]``
     - statsmodels / Prophet / neuralforecast when wheels resolve
   * - Torch / speech / vision
     - ``buildml[torch]``, ``[speech]``, ``[vision]``, ``[pretrained]``
     - tabular + multimodal DL; ASR; backbones
   * - RAG
     - ``buildml[rag]``, ``[rag-advanced]``
     - dense / rerank backends; LangChain hooks
   * - AI operator
     - ``buildml[ai]``
     - LLM operator (requires provider credentials)
   * - Serve / ONNX
     - ``buildml[serve]``, ``[onnx]``
     - local FastAPI serve; ONNX checker
   * - Graph / RL / TDA
     - ``buildml[graph]``, ``[graph-pyg]``, ``[rl]``, ``[tda]``
     - NetworkX / PyG; Gymnasium; ripser / persim
   * - NLP encoders
     - ``buildml[nlp]``, ``[nlp-industry]``
     - sentence-transformers / langdetect / NLTK; spaCy NER
   * - SHAP
     - ``buildml[shap]``
     - ``explain_shap``
   * - Classical bundle
     - ``buildml[all-classical]``
     - engines + imbalanced + eda + excel + dashboard + optuna + automl
   * - Optional backend collection
     - ``buildml[production]``
     - best-effort industry extras (markers skip known-broken wheels)

Methods name the missing extra when an optional dependency is absent
(for example ``pip install 'buildml[optuna]'``).

If an extra fails to install
----------------------------

``buildml[production]`` collects optional backends. Python version,
operating system, and the availability of upstream wheels determine
which backends it installs.

On **Python 3.13**, especially Windows, some nested pins are skipped
with environment markers when upstream wheels are missing or broken
(LightFM, giotto-tda, neuralforecast, skope-rules, and similar).
``learn2learn`` is skipped on **Python 3.12+** (Windows Cython
``longintrepr.h``; qpth/numpy pins on 3.13). Native first-order MAML
remains. Core sklearn paths still install. Check the domain
capability matrix (``session.automl.capability_matrix()``, and the same
pattern on other facades).

Python **3.11** supports a wider selection of optional backends. Check
the backend's requirements before choosing a Python version, and use a
project virtual environment. See the
`staged installation guide <https://github.com/TechLeo-Libraries/BuildML/blob/main/guides/safe-install-and-runtime.md>`_
for the order to install and test each extra.

From a source checkout:

.. code-block:: console

   python scripts/probe_industry_extras.py
   python scripts/verify_runtime_stability.py

``probe_industry_extras.py`` reports what imports. It never hard-fails.
It does not include dashboard, serve, or AI operator extras.
``verify_runtime_stability.py`` runs subprocess probes (``ok`` /
``fail`` / ``crash`` / ``skip``) because some native stacks can
hard-crash a process even after ``pip install`` succeeded.

Engines
-------

Path ingest with ``engine="polars"`` or ``engine="duckdb"`` loads
through the engine without a Pandas-first pass. With Polars and
``mode="lazy"``, ``Dataset.native`` may be a LazyFrame that collects on
``to_pandas()`` / sklearn materialization. That is not out-of-core
sklearn training. DuckDB Arrow / IPC paths use PyArrow when they can.
Checkpoint load rebuilds an eager native handle from the Parquet payload
when engine metadata allows.

Loading saved artifacts
-----------------------

Checkpoint, pipeline, and domain bundle loaders that deserialize pickle,
joblib, or torch default to ``trusted=False`` and raise until you pass
``trusted=True`` for a file you created or fully trust. A SHA-256 in the
manifest can detect tampering after save. It does not make a malicious
author safe. Prefer JSON sidecars, parquet, or
``Session.checkpoint_load(..., data_only=True)`` when provenance is
unclear.

See :doc:`artifacts-checkpoints-bundles` and
:doc:`ai-operator-safety`.

Source checkout
---------------

.. code-block:: console

   git clone https://github.com/TechLeo-Libraries/BuildML.git
   cd BuildML
   pip install -e ".[dev]"

The development extra includes pytest, Ruff, mypy, build, and coverage
tools.

Legacy 1.x
----------

.. code-block:: console

   pip install "buildml==1.0.9"

That pins the old MIT line. Prefer unpinned ``pip install buildml`` for
Session 2.x. See :doc:`legacy`.
