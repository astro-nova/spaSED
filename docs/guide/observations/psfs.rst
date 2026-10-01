PSFs
====

Give each band's PSF on that band's pixel scale, or on a finer grid with
``psf_supersampling`` set to the supersampling factor (for example 2 when each
PSF pixel is half an image pixel; in general, the image pixel scale divided by
the PSF pixel scale). When the observation is built, the PSF is resampled onto
the model grid: it is interpolated at the centres of model pixels on an
odd-sized grid centred on the PSF, and normalised to sum to one. The odd size
keeps the PSF centre on a pixel centre, so the convolution introduces no
half-pixel shift. A PSF supplied with an even size that is narrower than about
one of its own pixels triggers a warning, because moving it to an odd grid then
needs a half-pixel interpolation that is poorly determined; a more finely
supersampled PSF avoids this.

The resampled PSF is available as ``obs.psf``; it is worth a quick look (for
example its sum and its FWHM in model pixels) for each band.

Use a centred, background-subtracted kernel with enough extent to retain
the wings. Normalising a truncated kernel does not restore those wings.
Increase the PSF cutout and model margin until predictions in the fitted
region are stable. A fine model grid cannot recover information lost to a
broad PSF; compare maps through the forward model, as in
:doc:`/guide/results/images`.
