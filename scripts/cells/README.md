# Notebook cells

Diagnostic and run cells for the global-sampler work (`todo/new_plan.md`), meant to be
pasted into a notebook. Each cell uses the notebook's own `TAG` (`"agn"` or `"tng"`) and objects
(`obs_list`, `model`, `sm`, `spatial_priors`); none sets them. File names follow
`pt_pilot_{TAG}.pkl`, `emu_{TAG}.pkl`.

| cell | runs on | what |
|---|---|---|
| `setup_native_obs.py` | CPU | AGN host: builds the observations at native pixel scales (R0b phases and σ factors) |
| `pilot_report_cell.py` | CPU | report of a saved replica-exchange pilot: `pt_report`, Λ by β decade, tours against ideal swaps, origin memory, β = 1 ESS (ratio estimator) |
| `n2_bar_profile_cell.py` | CPU | N2: BAR weight profile with joint block-bootstrap errors and bias checks |
| `n1_nrst_budget_cell.py` | CPU | N1: NRST against NRPT, barriers and simulated budget (after N2) |
| `n3a_nrst_smoke_cell.py` | GPU, ~25 min | N3a: NRST smoke run on the TNG galaxy |
