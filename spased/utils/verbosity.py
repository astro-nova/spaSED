"""Output levels shared by the fitting and initialization functions.

``verbose`` accepts:

- ``0`` / ``False``: silent;
- ``1`` / ``True`` (the default): progress bars and a short summary;
- ``2`` / ``"debug"``: the full diagnostics (per-step details, internal
  estimates, interpretation hints).

Functions that take the scene model default to ``verbose=None``, which means
"use ``model.verbose``" (set by ``JaxSceneModel(..., verbose=...)`` or by
assigning ``model.verbose`` later); an explicit argument overrides it.
"""

__all__ = ["verbosity"]


def verbosity(verbose, model=None):
    """Map a ``verbose`` argument to an int level 0, 1 or 2.

    ``None`` falls back to ``model.verbose`` when a model is given (and to 1
    otherwise).
    """
    if verbose is None:
        verbose = getattr(model, "verbose", 1) if model is not None else 1
        if verbose is None:
            verbose = 1
    if verbose is False:
        return 0
    if verbose is True:
        return 1
    if isinstance(verbose, str):
        if verbose.lower() in ("debug", "full", "all"):
            return 2
        raise ValueError(f"verbose: unknown level {verbose!r} (use 0, 1, 2 or 'debug')")
    return max(0, min(int(verbose), 2))
