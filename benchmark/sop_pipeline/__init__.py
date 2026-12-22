"""SOP authoring and task-bundle compiler.

Use ``python -m benchmark.sop_pipeline`` for the current four-stage pipeline.
``task_bundle`` compiles existing collection/evaluation contracts; ``validation``
checks authoring inputs without changing scoring; ``runtime`` and ``launch`` wire
bundles to the existing scene assembler, collector and evaluator. See README.md.
Legacy modules remain available for old imports.
"""
