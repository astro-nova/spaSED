# Archive of finished development work

Scripts, notebook cells and tests from finished, parked or abandoned development work (moved here 2026-12-20).
They are not part of the current workflow and are not maintained: many import frozen modules (`spased.dev.jax_pt_dev`,
`spased.dev.regional`, umbrella, NRST, SMC screens), read workdirs that no longer exist, or assume an older API.
Open a file here only when looking up how an old result was produced; their results are in `todo/history.md`
(search with `python scripts/history.py`), and the older cell descriptions in `todo/archive/cells_catalog_2026-10-15.md`
and in the git history of `scripts/cells/README.md`.

| Folder | Contents | Former location |
|---|---|---|
| `cells/` | notebook cells of workstreams G, K1, the AGN screens, umbrella scans, NRST, the six-stage pipeline (P1–P3, P2b, K0–K3, SYNC0), SMC (SMC0/1, SMC-T, SMC-S, SMCW), and finished November checks (cold chains, shear audit, scalable-metric geometry and TNG probe, TNG origin memory, quasar fixed-β, QSOGen resolution, AGN host region, step-rule and transition-weighting screens) | `scripts/cells/`, `scripts/cells/archive/` |
| `tests/dev/` | tests of modules no current code imports: `jax_pt_dev`, NRST (`jax_st`), umbrella windows, the frozen six-stage pipeline (`regional` engine / hierarchy / stages), the October SMC screens (`jax_smc2`) | `tests/dev/` |
| `tests/mock_galaxy/` | mock galaxy v2 diagnostics of 2026-12-18 (ladder profile, kernel attribution, stiffness, tau, dust floor) | `tests/mock_galaxy/` |
| `tests/mock_quasar/` | scratch plotting script and notebooks | `tests/mock_quasar/` |
| `tmp/` | one-off analytic checks for the parked multicanonical / well-tempered ideas | `scripts/tmp/` |
| `stiffness/resume_divergence.py` | the GPU resume diagnosis (answered 2026-12-20: device nondeterminism, fixed by deterministic ops) | `scripts/stiffness/` |
| `coordinate_proxy/` | CPU proxy: linear against log SFH times (2026-12-22; its README has the results) | new |
| `pt_roundtrip_null.py` | DEO round-trip baseline for the old `jax_pt` driver | `scripts/` |

Run from here they will mostly fail: they expect their former directory (sibling imports, `sys.path`, relative data
paths). To rerun one, copy it back to its former location, or check out the commit it last ran at. pytest never collects
this folder (`conftest.py`).
