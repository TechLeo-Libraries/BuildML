Installation
============

BuildML supports Python 3.10 through 3.13. For the original API, see
:doc:`legacy`.

Install from PyPI
-----------------

.. code-block:: console

   pip install buildml
   python -c "from buildml import Session; print(Session)"

PyPI provides the latest stable release. To see which version you installed,
run ``python -m pip show buildml``. If you installed a wheel from ``2.4.0a3``
through ``2.6.0``, upgrade to ``2.6.1`` or later to import BuildML.

Development install
-------------------

To try changes in development on GitHub:

.. code-block:: console

   pip install "git+https://github.com/TechLeo-Libraries/BuildML.git"

For an editable installation, follow the source checkout instructions below.

Extras by job
-------------

The core install includes NumPy, pandas, PyArrow, and scikit-learn.
Choose the extra for the workflow you want to run.

BuildML 2.7 requires PyArrow 23.0.1 or later. The Torch extras need
PyTorch 2.13 or later, and the vision extra needs torchvision 0.28 or
later. If you pin these packages, update your constraints before
installing BuildML 2.7.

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
   * - Native AutoML
     - ``buildml``
     - Built-in search over model families and preprocessing
   * - Optuna search
     - ``buildml[optuna]`` or ``buildml[automl]``
     - Optuna
   * - AutoML with FLAML or AutoGluon
     - ``buildml[automl-industry]``
     - Provider dependencies where supported
   * - Imbalance resample
     - ``buildml[imbalanced]``
     - imbalanced-learn
   * - Synthetic data with SDV
     - ``buildml[synthetic-industry]`` with ``sdv<2`` on BuildML 2.7.0
     - CTGAN, TVAE, and CopulaGAN. See :doc:`quickstart-synthetic` for the install command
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
     - Mock provider for offline examples and configured providers for live requests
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
     - Optional backends selected for your Python version and operating system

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
