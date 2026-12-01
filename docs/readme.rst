Overview
========

BuildML organizes machine-learning work in a :class:`buildml.Session`.
Assign feature and target roles, then choose a split that matches how you
expect to make predictions. BuildML fits preprocessing and models on the
training rows and applies the fitted preprocessing to validation and test.

To see what the Session has recorded, call ``session.workflow()``.
Use ``session.explain()`` for the details of an operation,
``session.learn()`` for concepts, or ``session.walkthrough()`` to write
an HTML account of the run.

Use ``session.fit`` and ``session.evaluate`` for tabular classification
and regression. Domain methods live in their own namespaces, such as
``session.forecast`` and ``session.rag``. See :doc:`installation` for
optional dependencies.

Working with your data
----------------------

Before fitting, check which fields will be available at prediction time.
Use a group or time split when a random split would place related rows
or future observations on the wrong side of the evaluation boundary.
See :doc:`concepts` for examples.

Use Polars or DuckDB for ingest and supported preparation steps. Budget
memory for any rows and columns you pass to a scikit-learn estimator,
which works on materialized data.

.. only:: release_docs

   This documentation covers BuildML |release|.

.. only:: not release_docs

   These pages follow BuildML development. For the current PyPI release,
   use the `stable documentation <https://buildml.readthedocs.io/en/stable/>`_.

See :doc:`stability` and :doc:`session-facade-migration` for the public API
and deprecation policy.

Start with :doc:`usage` or find a tutorial in :doc:`guide-index`.

Author
------

**Leonard Onyiriuba**

* Email: leonard.c.onyiriuba@gmail.com
* LinkedIn: `Leonard Onyiriuba
  <https://www.linkedin.com/in/chukwubuikem-leonard-onyiriuba/>`_

BuildML is distributed under the Apache License, Version 2.0.
