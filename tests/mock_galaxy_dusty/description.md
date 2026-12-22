# Dusty mock galaxy

The [mock galaxy](../mock_galaxy/description.md) with its whole dust map (gradient and clump) multiplied by 4 and 3.2 times the
stellar mass (log M formed 10.8 instead of 10.3). Ages, metallicity, tau, geometry, bands, depths and noise seed are the same.

**Purpose.** To test a dust prior that favours low dust: can good data pull a truly dusty galaxy up against it? The original mock
cannot tell, because its dust lies near the values such a prior expects.

| True `dust2` | Mock galaxy | This mock |
|---|---|---|
| Plain mean | 0.15 | 0.59 |
| Mass-weighted | 0.36 | 1.46 |
| Range | 0.10–0.95 | 0.40–3.80 |

**Why the extra mass.** At the original mass the dust dims the galaxy so much that a map with the same dust in every pixel fitted as
well as the truth (chi² 897–901 against 918 for 918 data), so a fit would only have shown the prior. With it the total S/N is
close to the original's (i band 176 against 153) and uniform dust no longer fits (1055–1066 against 922; age also uniform,
only the mass map fitted).

**Data.** Not in git. From `tests/mock_galaxy`, whose scripts both mocks share:

    python generate_mock.py --dust-scale 4 --log-mass 10.8 --outdir ../mock_galaxy_dusty/data --plot

**Fits.** The scripts save them here (`fitting/`: stages 1–2, `fitting_repeat/`: starts and runs). From `tests/mock_galaxy`:

    python repeat_runs.py prepare --mock ../mock_galaxy_dusty
    python repeat_runs.py run --mock ../mock_galaxy_dusty --arm log-half-t --sweeps 8192 --which 0 1
    python reproducibility.py --mock ../mock_galaxy_dusty --arm log-half-t --sweeps 8192
