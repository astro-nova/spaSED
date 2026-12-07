"""The one place where public functions turn their ``observations`` argument
into the model-grid observations the forward model reads."""

__all__ = ["image_observations"]


def image_observations(observations, pixel_grid):
    """The model-grid observations (one ``ImageObservation`` per band).

    An :class:`~spased.observation.ObservationSet` is prepared on
    ``pixel_grid`` (``observations.prepare(pixel_grid)``, cached per grid);
    an already prepared sequence of ``ImageObservation`` is returned as is,
    and so is None.
    """
    if observations is not None and hasattr(observations, "prepare"):
        return observations.prepare(pixel_grid)
    return observations
