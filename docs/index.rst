BuildML
=======

Train and evaluate machine-learning models in a :class:`buildml.Session`,
which keeps your data, splits, preprocessing, fitted model, and run history
together. Start with tabular classification or regression, then use a
domain guide when you need forecasting, AutoML, text, retrieval, or Torch.

Install BuildML with ``pip install buildml`` on Python 3.10 through 3.13.

.. only:: release_docs

   This documentation covers BuildML |release|.

.. only:: not release_docs

   This site follows BuildML development on GitHub. Some changes described here
   may still be unreleased. For the current PyPI release, use the
   `stable documentation <https://buildml.readthedocs.io/en/stable/>`_.
   See the :doc:`changelog <history>` for changes by version.

Start here
==========

#. **Install and check the import**: :doc:`installation`
#. **Run a first Session**: :doc:`usage`
#. **Explore your data and learn the concepts behind each step**: :doc:`eda-teaching-studio`
#. **Understand the main concepts**: :doc:`concepts`
#. **Plan a modeling workflow**: :doc:`workflow-guide`

Find tutorials by task in the :doc:`guide-index`. See :doc:`features` to
check which workflows and backends are available. If you are maintaining
a BuildML 1.x application, see :doc:`legacy`.

.. toctree::
   :maxdepth: 1
   :caption: Get started

   readme
   installation
   usage

.. toctree::
   :maxdepth: 1
   :caption: Ideas

   concepts
   workflow-guide

.. toctree::
   :maxdepth: 1
   :caption: Guides and reference

   guides
   features
   modules

.. toctree::
   :maxdepth: 1
   :caption: Project

   stability
   legacy
   authors
   history
   sponsor

.. toctree::
   :hidden:

   session-facade-migration

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
