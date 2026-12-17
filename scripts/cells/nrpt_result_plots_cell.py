# The pipeline's result plots (maps, thumbnails, SED, corner) for a finished NRPT dev run (user 2026-11-24): the
# states of one rung wrapped as a Result, labelled EXPLORATORY (a dev run, not stage-6 posterior samples; on the AGN
# host's run 1 the beta = 1 rung descends from the start alone).
# States: RUNG = None -> the cold rung's production record (one state every keep_every = 10 sweeps, ~100 states);
#   RUNG = k -> rung k's all-rung snapshots in production (every snapshot_every sweeps) + its final state (a handful
#   of states: maps / SED only, too few for a corner plot). E.g. the two sides of a front ([F0]).
# Needs: N_PATH (nrpt_physical_cell.py), `prepared` (stage 1; the model the run's `target` was built from), `config`,
#   WORKDIR. Predictions use the GPU briefly (seconds to minutes): run before the next [N1], not during it.
import numpy as np
from spased.dev import nrpt_physical as nr
from spased.fitting.results import Result
from spased.fitting.config import FitConfig

# %% [R0] the run's states as a result
RUNG = None                      # None: the cold rung's record; or a rung index (snapshots + final state)
st_r = nr.load_checkpoint(N_PATH)
b_r = np.asarray(st_r["betas"])
if RUNG is None or RUNG == len(b_r) - 1:
    th_r = np.asarray(np.stack(st_r["prod"]["cold"]), np.float64)
    lab_r = f"NRPT {N_PATH.rsplit('/', 1)[-1]}: beta = 1, {len(th_r)} production states (exploratory)"
else:
    sn_ = [s for s in st_r.get("snaps", []) if s["label"].startswith("production")
           and len(s["betas"]) == len(b_r) and np.allclose(s["betas"], b_r)]
    th_r = np.asarray([s["theta"][RUNG] for s in sn_] + [st_r["theta"][RUNG]], np.float64)
    lab_r = (f"NRPT {N_PATH.rsplit('/', 1)[-1]}: rung {RUNG} (beta {b_r[RUNG]:.3g}), {len(sn_)} snapshots + final "
             "state (exploratory)")
assert th_r.shape[1] == len(prepared.model.theta), "the run's states do not match this model's theta"


class NRPTStates(Result):
    """A dev run's states for the shared plots (exploratory; equal weights)."""
    stage = 6
    state_kind = "exploratory"

    def __init__(self, workdir, config, model_result, thetas, label):
        super().__init__(workdir, config, model_result)
        self._th, self._label = np.asarray(thetas, float), label

    def _states(self, state=None):
        return self._th, None, "exploratory", self._label


# the workflow's results read FitConfig; a six-stage PipelineConfig (p3 cell) is converted
cfg_r = config if isinstance(config, FitConfig) else FitConfig.from_legacy(config)
res_r = NRPTStates(WORKDIR, cfg_r, prepared, th_r, lab_r)
print(f"[R0] {lab_r}")

# %% [R1] plots (each returns its figure; report_fields / report_quantities from the basic config by default)
res_r.plot_maps()                                   # e.g. fields=["logmass", "dust2", "log_lagn_5500"]
res_r.plot_sed()
res_r.plot_thumbnails()
if len(th_r) > 20:
    res_r.plot_corner()                             # the report quantities (e.g. summed AGN luminosity, mass)
