"""The old six-stage pipeline's regional sampler (frozen 2026-12-17; not maintained).

Stages 4-6 of the pipeline before the 2026-12-17 redesign: ``warmup`` / ``explore`` / ``sample`` on the
exploration / probability engine (:mod:`.engine`), with the adaptive replica-exchange driver (:mod:`.jax_pt`), its
production configuration (:mod:`.production`), Markov-state models (:mod:`.msm`) and the region hierarchy and
weights (:mod:`.hierarchy`). :mod:`.stages`, :mod:`.results` and :mod:`.config` are frozen copies of the old
``spased.fitting`` modules (with ``sampling.default.yaml``), so stored six-stage workdirs and the old tests keep
working. The workflow is :mod:`spased.fitting`.
"""
