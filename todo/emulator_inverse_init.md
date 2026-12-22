# Starting maps from the inverted emulator: proposal for review

**Status (2026-12-22): reviewed, built in a changed form ([emulator_init.py](../spased/dev/emulator_init.py)), tested and
parked.** After the review it looks up whole table rows with the amplitudes solved together, not the linear inversion below.
On both mocks it is no better than the dynesty start with every parameter optimised, and it leaves a hole beside the quasar
because the source starts off-centre. Reopen if the one-population fit gives bad colours on a real source, and centre the
source first. Results: [history](history.md), 2026-12-22. The text below is the original proposal.
 Labels: **[observed]** measured, with its source in
the [history](history.md) · **[estimate]** arithmetic, not timed · **[proposed]** open to change.

We want better starting points for the sampler, taken from the images themselves by reading the photometry emulator's
tables backwards. This is an initial guess only. The posterior still comes from NRPT, and starts affect only its warmup.

**Main questions for the reviewer:** is the linear inversion in step 2 worth having over a plain best-row look-up, and is
its non-uniqueness acceptable for a start? The full list is [below](#questions-for-the-reviewer).

## Why change the starts

Today stage 2 fits the integrated light with dynesty. Stage 3 takes one sample, gives **every pixel the same
non-amplitude values** (age, dust, ...), and fits only the amplitude maps to the images. NRPT then copies that single start
into every rung too cold to start from prior draws. The dispersed option gives several such starts, but each is still flat
and each run uses one.

- **[observed]** Mock galaxy v2: the start has χ² = 16,742 for 918 data; posterior draws have about 940–950 (2026-12-18).
- **[observed]** AGN host: after stage 3's amplitude fit the model's total flux was still 45% low in every band. Dust was
  high and uniform, from the one-zone fit, so the host could not absorb the nuclear light (2026-11-24).
- **[observed]** TNG: the run from a young, dusty start was still changing solution in warmup rounds 8–10, and ended with
  19–65 effective samples per summary against 70–205 from the other start (2026-11-23, 2026-11-24). The cause is a
  hypothesis: kernels tuned on states that were still relaxing.
- **[reported by the user]** Mock quasar: dynesty overestimated the quasar and underestimated the stars, and the resolved
  fit moved even the shared parameters far away. This is not in the history.

**What better starts will not do by themselves:** shorten a run. Warmup is a fixed ten rounds, and much of it tunes hot
rungs that barely depend on the start.

## The structure we want to use

The emulator writes a pixel's band fluxes as a sum over **emitters**. An emitter is one amplitude parameter plus all the
light proportional to it. Each has its own small table over its own colour parameters, foreground dust included.

    flux(i, b) = sum over emitters e of  amplitude(e, i) x colour(e, b; parameters of e in pixel i)

- Fluxes are linear in every amplitude.
- Emitters add, so their tables never need to be multiplied into one joint table.
- Dust multiplies, and may be common to several emitters. That is the main coupling between their tables.
- Energy-balance dust emission follows the emitter whose light is absorbed, so it stays proportional to that amplitude.

An emitter's amplitude is either a **free map** or belongs to a **parametric source** of known shape, such as a point
source. The method should read this from the model's declarations and name no parameter.

## Proposed algorithm

**Inputs:** the images with uncertainties, masks and PSFs; the model; its emulator.

**0. Tables.** For each emitter `e`, list rows `m` of its colour parameters with band fluxes `C[e, m, b]` per unit
amplitude, on the emulator's own nodes. Two cases need an extra step:

- *Stars.* The emulator tabulates light per SSP age and computes the age weights exactly from the star formation history.
  Rows for a coarse grid of histories are the weights times the per-age table.
- *Conditional terms.* The emulator recomputes some tables from the exact model whenever shared values change. These have
  to be evaluated once on a coarse grid of the shared values.

**1. Pixel colours on the model grid.** Estimate each band's flux `d[i, b]`, with inverse variance `q[i, b]`, per model
pixel. Take the sharpest deep image as a template `T`. With `A_b` the forward model's PSF and pixel integration for band
`b`, fit the data around pixel `i` as `ratio x (A_b T)`, weighting each datum by its inverse variance and by how much of
pixel `i`'s light it receives. This uses `A_b` and its adjoint, handles masks and coarse pixels, and needs no PSF-matching
kernels. Each band's colours remain averaged over its own PSF.

**2. Split the light: one non-negative linear problem.** Find weights `x, y >= 0` that minimise

    sum over i, b of  q[i,b] ( d[i,b] - sum_e sum_m x[i,e,m] C[e,m,b] - sum_p G[p,i,b] sum_m y[p,m] C[p,m,b] )^2

where `e` runs over emitters with a free map, `p` over parametric sources, and `G[p]` is the source's shape passed through
step 1. A map emitter has its own weights in every pixel. A parametric source has one set for the whole image.

**3. Read each emitter back.** Its share of a pixel's light, `sum_m x[i,e,m] C[e,m,b]`, is a spectrum. The best-matching
single row of its own table gives its colour parameters, and the brightness gives its amplitude. A parametric source is
read the same way from its one spectrum. Its position comes from the template's peak.

**4. Shared parameters.** Take the brightness-weighted average over the pixels (and over emitters, for a common dust
screen).

**5. Clean-up.** Run the existing optimiser (`run_multistart_optimize`) briefly on the real images, with true PSFs and all
priors: amplitudes first, then everything.

**6. Hand-over.** Pass the result to `initialize_model(method="custom", init_values=...)`.

**Several starts (optional).** Add noise to the images at the level of their uncertainties and repeat steps 1–5. Poorly
constrained parameters should move most. The aim is later to start different cold rungs from different states. NRPT accepts
one start today, so that needs a separate change. The starts are never weights.

### Example: two amplitude maps and one parametric source

All three tables enter step 2 together: two sets of weights in every pixel and one set for the source. Step 3 then does
three separate look-ups. A fourth emitter adds one more table and one more look-up. With a single map emitter and no
source, step 2 can be skipped, because each pixel's data can be looked up directly.

## Known weaknesses

1. **Step 2 is not unique.** There are far more rows than bands, so many weightings fit equally well, and which one is
   returned depends on the solver. Two map emitters with similar colours are split arbitrarily. We accept this for a start,
   because exploring the degeneracy is the sampler's job, but the result should at least be reproducible.
2. **A mixture is not a row.** Step 2 may explain one emitter with a blend, such as young and dusty plus old and clear.
   Step 3 then picks a single row that may fit less well.
3. **Averages can miss.** The same problem affects step 4 when the pixels fall into two groups.
4. **Shared dust can come back inconsistent.** Emitters are read separately, so they may return different values for one
   common screen. Averaging hides this until the clean-up.
5. **No prior before step 5.** Faint pixels will pick noisy rows. We would first see whether the clean-up smooths them.
6. **The nucleus.** If stellar colours vary by pixel, starlight under a point source can be taken for the source.
7. **Size.** Step 2 has (pixels × rows) unknowns: about 5 × 10⁷ for TNG's 4,761 pixels and 10,000 rows **[estimate]**. A
   parametric source couples all the pixels.
8. **The clean-up may remove the variety.** On the 3 × 3 mock, metallicity is one continuous valley with no barrier
   **[observed, 2026-12-22]**, so different starts may slide to the same end.

## Cost

Not measured. The only related timing is one emulator evaluation of a 4,096-pixel scene, about 1.6 ms per chain when
batched, PSFs and gradient included **[observed, AGN host]**. Building the tables should therefore be cheap. The solve in
step 2, the clean-up and JAX compilation are unknown. The user doubts that it will be fast, because CIGALE takes hours for
about 1,000 pixels. A timing is needed before any claim.

## How we got here

| Version | Why it changed |
|---|---|
| Neural network from colours to parameters | The user pointed out that the emulator is already the forward table, so this is just its inverse. No training is needed for one galaxy |
| Table look-up after dynesty, dynesty supplying the shared values | The user: dynesty was poor on the quasar. Ignore it and start from the table |
| Search over candidate shared values, each scored by all the pixels | The user's idea. It chooses shared values well, but became complicated once several solutions and finer searches were added |
| One joint table of about a million rows, repeated finer searches | Written as code. The user: this ignores that the emulator is several small tables that add up |
| Separate a point source first, one flux per band, then look it up | The user: too specific to AGN |
| Take emitters in turn, subtracting the others | The user: this approaches sampler work, and only a reasonable guess is needed |
| A few thousand random draws, amplitudes solved | The user: this drops the inverse |
| **This proposal** | One linear solve on the emulator's own tables, then one look-up per emitter |

**The user's requirements:** general, with no hand-named parameters; every declared amplitude solved, including several
amplitude maps; built on the inverse of the emulator; simple, because it is only a start; and able to supply different
starts for the cold rungs later. In real use there is one fit per galaxy.

## State of the code

[`spased/dev/emulator_init.py`](../spased/dev/emulator_init.py) implements the **earlier million-row version**, not this
proposal. It has only been syntax-checked, and it supports one free amplitude map and one parametric source. If the
proposal is accepted, its search would be replaced. Step 1 (`pixel_colours`), the clean-up and the hand-over would be kept.

## Proposed tests, none run

1. **Toy scene, known answer** (3 × 3 pixels, Mac, under 5 minutes): are the input colours and amplitudes recovered with
   one map, two maps, and a map plus a source? A failure means a bug or a flaw in steps 1–4.
2. **Mock galaxy and mock quasar, no MCMC:** χ² on the images and time per step, against today's start. If χ² is not
   clearly lower, stop.
3. **One sampler comparison,** only if test 2 passes: old against new start, same seeds, judged by the health of the cold
   rungs and the agreement between runs. This decides whether to adopt it.

The truth is used only to score the mocks.

## Questions for the reviewer

1. **Is step 2 needed?** The simpler alternative tries single rows, one per emitter, and solves only their amplitudes. That
   avoids blends, but with several emitters the rows must be combined. Is there a better compromise?
2. **How should step 2 be made reproducible?** For example, a small penalty that prefers few rows, or the prior as a weak
   weight on rows. Either adds a number that needs a justification (CLAUDE.md: no arbitrary numbers).
3. **Shared parameters:** a brightness-weighted average, or the value that fits all pixels best? The second handles two
   groups of pixels and correlated parameters better, but needs a search.
4. **Parametric sources:** weights on table rows as in step 2, or one free flux per band followed by a look-up? The second
   has fewer unknowns but allows spectra the model cannot produce.
5. **Is step 1 sound** when the PSFs differ strongly, or when a point source dominates the template?
6. **Is it worth doing now?** The plan's active question is sampling the SFH times in log. This sits under "Later".
7. **Is there a simpler route** to a start that varies between pixels, such as running the existing full-model optimiser
   longer from today's flat start?
