"""Errors of the inference machinery."""

__all__ = ["SamplerStop"]


class SamplerStop(RuntimeError):
    """A hard stop of a sampler (numerical or bookkeeping: a metric that is not positive definite, a checkpoint
    that belongs to another target, ...). The message names the reason; nothing is repaired automatically."""
