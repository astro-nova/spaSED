# The scene target for the development samplers (NRPT `nrpt_physical`, the probes, the after-run cells), split out of
# scripts/archive/cells/smc_standalone_toy_cell.py [S0] on 2026-11-23 (SMC parked for scenes; that cell keeps its own copy for its records).
# Builds exactly what [S0] built for any VARIANT except "slices": the tempered target q exp(beta V) with q the exact
# joint prior, the preconditioner bands at stage 3's reference, the regional summaries and the galaxy-wide directions.
# Needs: the notebook setup + stages 1-3 (`prepared`, `initial`, `model`, `config`). GPU, a few minutes.
# Defines: `target`, `theta_ref` (stage 3's reference; also the NRPT cold rungs' start, `init_theta`).
import time
import numpy as np
from spased.dev import smc_mutation as sm
from spased.dev.regional.jax_pt import build_tempered_preconditioners

# %% [S0] scene target
# BUILD_BANDS (2026-11-25): the tempered preconditioner bands (mass_chol + coarse correction at 4 betas, the slow part)
# serve only samplers in the bands' coordinates (SMC with its default coordinates="sampler"). NRPT (nrpt_physical) and
# everything in physical coordinates (SMC coordinates="physical_reflective", the metric probes, cold_chains_cell,
# smc_throughput_cell) work in physical theta with their own metrics (target V_theta, box, metric_parts): False gives
# them one identity band and the same density; NRPT's resume check ignores the preconditioner part.
BUILD_BANDS = False
# TEMPERED_CONTINUITY (2026-11-26): maps whose ContinuityPrior moves from the reference q into V, tempered with the
# likelihood (posterior unchanged; q holds them uniform on their boxes). Needed when a map's pixel_sigma is not small
# against its box, so its box-truncated prior draws by rejection never finish (e.g. ["log_lagn_5500"] for a per-pixel
# quasar map with pixel_sigma 3 dex on [3, 14]). [] = the exact joint prior, as before.
TEMPERED_CONTINUITY = []
theta_ref = np.asarray(initial.starts[-1], float)         # stage 3's reference (highest posterior start)
model.set_parameters(theta_ref)
t0 = time.time()
pcs = (build_tempered_preconditioners(prepared.observations, model, model.components, model.spatial_priors,
                                      **config.sampling.preconditioner_settings()) if BUILD_BANDS else "identity")
target = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                         preconditioners=pcs, slices=False, tempered_continuity=TEMPERED_CONTINUITY)
print(f"galaxy-wide directions: {target['collective']['names']}; regional summaries: {target['summary_names']}")
print(f"reference: {target['reference']}; bands at beta {target['band_betas']}; ndim {target['ndim']}; "
      f"setup {(time.time() - t0) / 60:.1f} min")
