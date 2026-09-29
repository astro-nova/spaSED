# spaSED: ideas for new physics modules and for moving away from Prospector

Status: **ideas only, nothing implemented.** Compiled 2026-09-29 from a survey of CIGALE, Bagpipes,
Dense Basis, MAGPHYS, BEAGLE, GalaPy, Lightning, piXedfit, ProSpect, DSPS, and the new JAX codes
Ceridwen, Tengri and jaxsedfit, plus the literature on the individual physical models. Every item
below would fit the existing `Emitter` / `Stage` / `Derived` component system in
`prospect/spectral/` (see `MODULAR_SPECTRAL_MODEL.md`), unless noted otherwise.

## TL;DR: ranked shortlist

| # | Idea | Why | Effort |
|---|---|---|---|
| 1 | **Differentiable SSP-grid stellar emitter** (replaces the SFH-locked speculator networks) | Removes the biggest Prospector dependency. Allows any SFH, SSP library or IMF. Removes the ~1–5% emulator error. Probably *faster* than the NN on GPU | Large |
| 2 | **Flexible attenuation curves**: Salim+18 (slope and UV-bump amplitude as separate parameters), modified CF00 with free slopes, non-uniform screen (Lower+22), free `t_bc` | KC13 ties bump strength to slope. The resolved literature shows curves vary across a galaxy | Small |
| 3 | **More dust-emission models**: Casey (2012) MBB + MIR power law, THEMIS, DL14, and a MAGPHYS/GalaPy-style two-component (birth-cloud warm + ISM cold) model | DL07 is the only option right now. Analytic MBB models are cheap and smooth for HMC | Small–medium |
| 4 | **Energy balance for resolved fits** (non-local dust heating) | Per-pixel energy balance degrades on small scales (≲1 kpc for the simulated disc of Smith & Hayward 2018; not a universal threshold). Specific to spaSED. Needs a scene-level (spatial) interface, not just a spectral component | Medium, research-grade |
| 5 | Nebular upgrades: `f_esc` / `f_dust`, electron density, Lyα escape, the **Cue** emulator | JWST high-z; nebular-dominated galaxies | Small (params) to medium (Cue) |
| 6 | AGN: **SKIRTOR** torus + polar dust, and GRAHSP-style type-1 features (FeII, Balmer continuum, BLR lines) | Manda AGN fit; type-1 cores | Medium |
| 7 | IGM: Inoue+14, Lyα damping wing / DLA | High-z only | Small |
| 8 | Radio (synchrotron + free-free) and X-ray (XRBs, AGN corona) emitters | Resolved radio maps fit naturally into the multi-resolution design | Small–medium |

Items 1 and 4 are where spaSED could genuinely differ from other codes. The rest are ports of
modules that already exist elsewhere.

---

## 0. The landscape: what already exists

| Code | Language | Relevant strengths | Spatially resolved? |
|---|---|---|---|
| **CIGALE** (Boquien+19; v2025.1) | Python/numpy | Largest module zoo: 5 SFH families + stochastic PSD SFH (`sfhstochastic_carvajal2025`, v2025.1), BC03/M05/CB19/BPASS 2.2 SSPs, Cloudy nebular with separate gas/stellar Z and n_e (v2022), `dustatt_modified_CF00`, `dustatt_modified_starburst` (Calzetti × power law + Drude bump), DL07/DL14/Dale14/Casey12/THEMIS, Fritz06/SKIRTOR (+ polar dust), X-ray (X-CIGALE), synchrotron, `Nebular_AGN` (BLR/NLR Cloudy grids, 2026) | Pixel-by-pixel only (no PSF forward model) |
| **Bagpipes** (Carnall+18) | Python | SSP-grid approach: precomputed age-binned grids × SFH weights. SFHs: burst, constant, exponential, delayed, lognormal, double power law, Iyer (GP), custom. Dust: Calzetti, Cardelli, CF00 (free slope `n`), Salim (`delta`, `B`). Free `t_bc`. DL07 emission | No |
| **Prospector** (Johnson+21) | Python | Continuity/Dirichlet SFH, stochastic SFH prior (Wan+24), Prospector-β priors, AGN torus/disk | No |
| **Dense Basis** (Iyer+19) | Python | GP SFH parameterised by the times at which quantiles of the mass formed (`tx`) | No |
| **MAGPHYS** (da Cunha+08) | Fortran | Two-component dust *emission* tied to CF00 attenuation: birth clouds (PAH + hot MIR + warm 30–60 K) and ambient ISM (cold 15–25 K) | Tested resolved by Smith & Hayward 18 |
| **BEAGLE** (Chevallard & Charlot 16) | Fortran | Gutkin+16 nebular grids (Z_ISM, U_S, ξ_d dust-to-metal, C/O) | No |
| **GalaPy** (Ronconi+24) | C++/Python | Two-component dust (molecular cloud + diffuse) with attenuation *derived from structural parameters*; age-dependent energy balance; synchrotron, free-free, XRBs | No |
| **Lightning** (Eufrasio/Doore+23) | IDL (+ Python port) | **Inclination-dependent attenuation** (Tuffs+04 model); X-ray binaries + AGN X-ray | No |
| **ProSpect** (Robotham+20) | R | Metallicity history mapped to mass growth; Dale templates; Fritz AGN | No |
| **piXedfit** (Abdurro'uf+21) | Python | Resolved: pixel binning by SED similarity, then per-bin fits (FSPS, DL07, CLUMPY) | Binned, not forward-modelled |
| **DSPS** (Hearin+23) / **Diffstar** (Alarcon+23) | **JAX** | Differentiable SSP-grid SPS; age–metallicity relation with lgZ scatter; physical SFH tied to halo growth; 300–400× speed-up on GPU | No |
| **Ceridwen** (arXiv 2609.30145, Sept 2026) | **JAX** | SSP grids from FSPS (MIST/PARSEC/BaSTI/BPASS…); **Z(t) history** on the SFH grid; 12 attenuation curves with per-age-bin laws; DL07/THEMIS; Madau95 + damping wing + DLA; nested slice sampling + NUTS in BlackJAX. No AGN | No |
| **Tengri** (github rhw/tengri, BSD-3) | **JAX** | Panchromatic: DSPS-format SSPs (BC03, BPASS, FSPS, ProGeny), 15+ SFH families + continuity + Dirichlet + stochastic IFT fields; nebular via Cue/Cloudy/CB19; AGN disc/torus/BLR/NLR; IGM, radio, X-ray | No |
| **jaxsedfit** (github dutra/jaxsedfit, CeCILL) | **JAX** | JAX ports of GRAHSP/CIGALE AGN (disk, torus, FeII, Balmer continuum, lines, BAL), attenuation, dust emission; Diffstar+DSPS host | No |
| **Starduster** (Qiu & Kang 22) | PyTorch | NN emulator of SKIRT radiative transfer: SED from geometry (disk/bulge scale, inclination, dust mass) + SFH | No |
| **Cue** (Li+24) | Python NN | Cloudy emulator with a free 4-segment power-law ionizing spectrum, [O/H], [N/O], [C/O], n_H, Q(H); ~1% continuum, ~5% lines | — |

**Takeaway.** Several JAX, GPU-native SED codes appeared in the last year (Ceridwen, Tengri,
jaxsedfit), and they all use SSP grids, not SFH-specific emulators. None of them forward-models
multi-resolution images through PSFs. That remains spaSED's niche, so its physics layer should
aim for parity with these codes and put the novelty in the spatial modelling. Tengri and
jaxsedfit have permissive or copyleft licenses and are worth checking before porting anything by
hand (licenses: BSD-3 vs CeCILL; CeCILL is GPL-compatible copyleft).

---

## 1. Stellar populations: an SSP-grid emitter (highest priority)

**Problem.** `SpeculatorContinuum` uses the stock Prospector-α networks. They hard-wire a 7-bin
continuity SFH with `zred_to_agebins`, a single metallicity, Chabrier IMF, MIST+C3K, and KC13 dust
(which we now bypass with `intrinsic=True`). Every other SFH, IMF or isochrone choice would need
a new network trained by someone. The emulator error (~1% at best, up to ~5% per band) is also
what forces an `error_floor` at high SNR (see the CLAUDE.md precision notes).

**Idea.** A stellar emitter that is a weighted sum over a precomputed SSP grid:

```
L_nu(pix, λ) = Σ_{a,z} W(pix, a, z) · SSP(a, z, λ)          # one matmul
W = SFH weights (mass formed per age bin) ⊗ metallicity weights
```

- **Cost.** For a continuity SFH at fixed `zred`, pre-integrate the SSPs within each age bin once:
  basis `(n_bins × n_Z, n_wave)` ≈ 7 × 12 × 1500. The per-pixel cost is then a
  `(n_pix, 84) @ (84, n_wave)` matmul. That is fewer FLOPs than the speculator MLP + PCA, and it
  has no neural-approximation error (other discretisation errors remain; see §10). With 50–100
  fine age bins (for parametric or stochastic SFHs) it is still one GEMM. Use
  `Precision.HIGHEST` (TF32 caveat). **Speed is a hypothesis until benchmarked**: compare full
  likelihood + gradient time and ESS/s on identical scenes, not the stellar step alone.
- **Memory.** The shared basis is small (0.5 MB for 7 bins × 12 Z; ~7 MB for 100 ages × 12 Z).
  Peak memory comes from per-pixel arrays. Never materialise a per-pixel × per-age spectrum
  array (10⁴ × 100 × 1400 = 5.6 GB): always contract weights with the basis first. This limits
  per-age-bin attenuation (Ceridwen style) to a few age groups, each contracted separately.
- **Young/old split becomes trivial.** Birth-cloud dust is applied to the age slice < `t_bc`.
  `t_bc` can be free, as in Bagpipes/CIGALE, by linearly interpolating the fractional bin at the
  boundary. This replaces the current "network minus young table" trick.
- **Metallicity.** Two separate options:
  - *Reference-compatible* (default for presets): single-Z interpolation replicating the
    reference code's scheme. This keeps piecewise-constant gradients with kinks at the nodes.
  - *Metallicity distribution* (DSPS-style Gaussian of width σ_lgZ): smooth gradients, but it is
    a **different physical model**, not a numerical fix. Opt-in only.
  - A Z(t) history (Ceridwen) or a mass-growth-mapped Z (ProSpect) are further model options.
- **Libraries** (build offline; no FSPS at runtime):
  - FSPS (MIST/PARSEC/BaSTI; C3K/MILES) through python-fsps, once
  - BC03, **CB19** (Charlot & Bruzual 2019; in CIGALE 2025)
  - **BPASS v2.3** (binaries; harder ionizing spectra; there is also an α-enhanced BPASS, 2024)
  - Maraston 05 (TP-AGB-heavy)
  - The **DSPS SSP file format** could serve as the interchange format; Tengri and jaxsedfit
    already read it.
- **IMF.** One grid per IMF, or interpolate in a top-heavy slope parameter (JWST high-z).
- **Nebular consistency.** Q(H) alone is not enough: line ratios depend on the ionizing
  spectrum's hardness (i.e. on SSP age and Z) and on the gas conditions. FSPS adds age-dependent
  Cloudy nebular emission to each young SSP *before* building the composite. For parity, tabulate
  nebular lines and continuum per young SSP age (or per age bin) × Z* × gas_logz × U. This is
  linear in the SSP weights and interpolated in the gas parameters. It replaces the two-window
  `sfr_young` approximation.
- Keep `SpeculatorContinuum` as an optional emitter for users who want it.

### SFH families enabled by the grid (all as `Derived` → `W`)

| SFH | Source | Notes for spaSED |
|---|---|---|
| Continuity (`logsfr_ratios`) | Leja+19 | Already have it (bounded); the grid just needs the bin masses |
| Dirichlet | Leja+17 | Simplex via stick-breaking; fine with HMC |
| Dense Basis GP (`tx` quantiles) | Iyer+19 | GP interpolation is differentiable in JAX |
| Stochastic PSD prior (Extended Regulator) | Wan+24 (Prospector), Carvajal+25 (CIGALE `sfhstochastic`) | A *prior* on continuity bins: Gaussian with a PSD-derived covariance. Drops straight into `build_log_posterior_fn` |
| Delayed-τ, exponential, double power law, lognormal, sfh2exp, periodic, burst | Bagpipes / CIGALE | Cheap parametric options for low-SNR pixels |
| Post-starburst (psb2) | Carnall/Suess | Quiescent regions |
| Diffstar | Alarcon+23 | Physically motivated; already JAX |

**Resolved-specific.** GMRF smoothing on SFH parameters already exists for `logsfr_ratios`. With
parametric SFHs, radial priors on the timescale (inside-out growth) would be a natural analogue of
`RadialAGNPrior`.

---

## 2. Dust attenuation

Current: KC13, Calzetti, power law, Reddy (the FSPS dust types), with a birth-cloud power law
(`dust1_index`) and `dust4` for AGN. KC13 **ties the 2175 Å bump amplitude to the slope**
(`E_b = 0.85 − 1.9 δ`).

| Addition | Parameters | Source | Notes |
|---|---|---|---|
| **Salim+18 / CIGALE `dustatt_modified_starburst`** | `dust2`, `δ` (slope), `B` (bump amplitude; optionally λ0 = 2175 Å, FWHM = 350 Å) | Salim, Boquien & Lee 18; Noll+09 | Separates bump from slope. One-line addition to `CURVES` plus a new parameter. The bump matters for NIRCam/UV medium bands |
| **CIGALE `dustatt_modified_CF00`** | `A_V^ISM`, `μ` (ISM/total), `δ_BC`, `δ_ISM` | Charlot & Fall 00; Lo Faro+17 | We have most of this; the new part is the `μ` parameterisation and a free `δ_BC` prior |
| **Free `t_bc`** | `t_bc` | Bagpipes, CIGALE | Needs the SSP-grid emitter (§1); fixed at 10 Myr now |
| **Non-uniform screen** | `f_unobscured` (fraction of starlight unattenuated) | Lower+22 | Separates the UV curve from the optical curve; improved SFR by 0.12 dex in Simba mocks. Very cheap: `T_eff = f + (1−f) e^{−τ}` |
| **Differential line/continuum attenuation** | `f = E(B−V)_cont / E(B−V)_lines` | CIGALE starburst module | Lines now get birth + diffuse; this gives a direct knob |
| **Inclination-dependent attenuation** | inclination, `τ_B^f`, B/D, `r_disk` | Tuffs+04 as in Lightning (Doore+21) | **Resolved:** inclination is a *shared* parameter (possibly known from morphology), while face-on optical depth is spatial. Physically motivated for disks |
| **Geometry-based attenuation via an RT emulator** | disk/bulge scales, dust mass, inclination | Starduster (Qiu & Kang 22, PyTorch → port weights to JAX); GalaPy structural model | Research-grade. Would give attenuation *and* dust emission from geometry |
| **Foreground MW extinction stage** | `E(B−V)_MW` (fixed, from SFD/Planck) | Fitzpatrick 99, Cardelli 89 | Trivial `Stage` applied in the observed frame; usually corrected in the data, but cleaner in the model |
| **SMC/LMC/MW extinction curves** | — | Gordon+03, Pei 92 | Low-Z regions, high-z |
| **Population priors on attenuation** | joint prior on (`δ`, `dust2`) | Nagaraj+22 (slope flattens with τ); Prospector-β priors (Wang+23) | Priors, not modules; add to `priors.py` |

---

## 3. Dust emission

About the "two-component dust model with a bump in the IR": CIGALE has several models that fit
that description. They are listed separately here, since which one is meant matters for
implementation.

| Model | Components | Parameters | Source | Notes |
|---|---|---|---|---|
| **Casey (2012)** (`casey2012` in CIGALE) | Single-temperature **modified blackbody** (the FIR bump) **+ MIR power law** with an exponential turnover joined smoothly to it | `T_dust`, `β`, `α_MIR` (+ opacity λ0) | Casey 12 | Analytic, smooth, cheap. **No PAH features**, so it fits MIRI/IRAC 8 µm poorly; could combine with a separate PAH template component. Note the float32 issue below |
| **DL14** (`dl2014`) | Diffuse ISM at `U_min` + PDR power-law `U` distribution (fraction γ) | `q_PAH`, `U_min` (to 50), `α` (free), `γ` | Draine & Li 07/14 as in CIGALE | Natural extension of our DL07 table: extra axis `α`, wider `U_min` |
| **THEMIS** (`themis`) | Jones+17 dust (a-C(:H) + silicates); diffuse + PDR mixture | `q_hac`, `U_min`, `α`, `γ` | Jones+17; Nersesian+19 | Different grain physics from DL; Ceridwen also offers it |
| **Draine+21 / Astrodust+PAH** | PAH size (3) × ionisation (3) variants + astrodust | `q_PAH`, `U`, PAH size/ion state | Draine+21; Hensley & Draine 23 | Relevant for JWST MIRI PAH band ratios in resolved maps |
| **Dale+14** | Empirical templates, one parameter | `α` (U distribution slope), AGN fraction | Dale+14 | Very cheap, one parameter; good for low-S/N IR |
| **MAGPHYS-style two-component** | Birth clouds: PAH + hot MIR + warm MBB (30–60 K); ISM: cold MBB (15–25 K) + small PAH/MIR share | `T_W`, `T_C^ISM`, `ξ` fractions, `f_μ` (ISM share of L_dust, tied to the CF00 `μ`) | da Cunha+08 | **Energy balance split by component**: birth-cloud absorption → warm dust, ISM absorption → cold dust. The attenuation stage already knows the per-screen absorbed luminosity, so it could provide `L_absorbed_birth` and `L_absorbed_diffuse` as separate quantities |
| **GalaPy-style** | MC and diffuse dust, each an MBB with temperature set by energy balance | structural params | Ronconi+24 | Temperature is *derived*, not free |
| **Multi-temperature MBB** | N MBBs or a power-law T distribution | — | Kovács+10 etc. | Flexible for FIR-only data |

**Implementation notes**
- In float32, the Planck factor `exp(hc/λkT)` overflows for λ ≲ 5 µm at 20 K (argument ≈ 720 >
  88). Write the MBB as `x³ / expm1(x)` evaluated as `exp(3 ln x − x − log1p(−e^{−x}))`, or clip
  where it underflows to 0. This must be done given the float32 constraint.
- Energy balance with self-absorption is already solved in closed form for DL07; the same
  normalisation `S·T / ∫ S·T dν` applies to any emission shape.
- A split `L_absorbed` by screen (birth vs diffuse) is a small change in `DustAttenuation`,
  needed for the MAGPHYS-style model.

---

## 4. Energy balance in resolved fits (spaSED-specific, research-grade)

Per-pixel energy balance assumes that the dust in a pixel is heated only by the stars in that
pixel. This degrades on small scales, where neighbouring stars heat the dust. For their
simulated isolated disc, Smith & Hayward (2018) found recovery was reliable on ≳1 kpc regions
and degraded below. That is one galaxy's result, not a universal threshold.
Resolved studies also find that the diffuse radiation field scales with **both** Σ_SFR and Σ_*,
i.e. old stars heat cirrus (e.g. M31 bulge; the resolved DustPedia/z0MGS analysis of ~800 galaxies,
arXiv 2410.03835).

spaSED's forward model has the full stellar maps, so it can do better than per-pixel codes.
**Prerequisite:** `SpectralModel` components are per-pixel and cannot see neighbours. These
options need a new *scene-level stage* in `JaxSceneModel`: a hook that acts on the
`(ny, nx, …)` maps of a quantity between the spectral model and the filter projection.

1. **Non-local energy balance.** Re-emit `L_dust_map = K_ℓ * L_absorbed_map`, where `K_ℓ` is a
   normalised 2D kernel (Gaussian/exponential) with heating length `ℓ` as a shared parameter.
   This is one more FFT convolution, and it reuses the PSF convolution code. It reduces to
   per-pixel balance when ℓ → 0. Energy is conserved only with an explicit boundary treatment:
   zero-padding leaks luminosity off the grid edge. Options are renormalising per pixel by the
   in-grid kernel mass, or requiring the model grid to extend well past the dust.
   Phenomenological, not radiative transfer.
2. **Radiation-field-tied `U_min`.** Make `U_min` a `Derived` quantity of the local (or
   kernel-smoothed) stellar surface brightness, `U ∝ (K_ℓ * L_star)/Σ_dust`, instead of a free
   spatial parameter. This gives physically motivated temperature gradients and fewer free
   parameters.
3. **Soft energy balance.** Leave the dust luminosity per pixel free (GMRF-smoothed) and add a
   *global* energy-balance likelihood term, `Σ L_dust ≈ Σ L_abs`, with a tolerance. This is the
   fallback when (1) is too rigid.
4. **Dust mass maps.** DL-type models give `M_dust`; a GMRF on `log M_dust` with a
   dust-to-stellar-mass or dust-to-gas prior is natural in 2D.

The same "smoothing kernel" idea applies to radio (§7): cosmic-ray electron diffusion makes the
radio map look like a smoothed IR/SFR map (the image-smearing model of Murphy et al. 2006, 2008).

---

## 5. Nebular emission

Current: FSPS/Byler+17 Cloudy grids per unit SFR in two age windows; parameters `gas_logz`,
`gas_logu`; Lyα Case B with no escape.

| Addition | Parameters | Source | Notes |
|---|---|---|---|
| **LyC escape and dust absorption before ionisation** | `f_esc`, `f_dust` | CIGALE `nebular` (Inoue 11); Ceridwen `frac_obrun` (runaway / picket-fence) | Scale lines and continuum by `k = (1 − f_esc − f_dust) / (…)`. Cheap. Also modifies the stellar EUV that is absorbed |
| **Lyα escape** | `f_esc,Lyα` | common | Replaces the current "exclude Lyα" option with a parameter |
| **Electron density** | `n_e` (grid axis) | CIGALE v2022 (Villa-Vélez+21) | Matters for high-z; affects 2-photon continuum (collisional suppression) and density-sensitive lines |
| **Two-photon continuum emphasis** | (via `n_e`) | Cameron+24 nebular-dominated galaxies at z > 4.5 | Check that our SVD nebular continuum keeps the 1400–1500 Å 2γ turnover |
| **Gutkin+16 grids** | `Z_ISM`, `log U_S`, `ξ_d` (dust-to-metal), C/O | BEAGLE | Alternative `NebularTable`; separate C/O |
| **BPASS-driven nebular grids** | same as now | BPASS Cloudy grids | Harder spectra; pair with a BPASS SSP grid |
| **Cue emulator** | 4-segment ionizing power law, `Q(H)`, [O/H], [N/O], [C/O], `n_H` | Li+24 | Ionizing spectrum *free* instead of set by the SSPs, which captures binaries, AGN and exotic populations. It is a small NN, so it ports to JAX like speculator did. ~5% line accuracy |
| **U tied to Σ_SFR (resolved)** | `Derived` | e.g. U ∝ (Q n_e ε²)^{1/3} scaling | Fewer free spatial parameters; physically motivated U gradients |
| **Diffuse ionised gas (DIG)** | second nebular component at low U with a harder field | resolved nearby-galaxy literature | Relevant for resolved Hα/[N II]/[S II] maps; optional |
| **Q(H) from the SSP grid** | — | FSPS approach | Needs §1; exact instead of the two-window approximation |

---

## 6. AGN

Keep the spatial AGN amplitude + `RadialAGNPrior` design; these are spectral-shape upgrades only.

| Addition | Parameters | Source | Notes |
|---|---|---|---|
| **SKIRTOR** two-phase clumpy torus | `τ_9.7`, `p`, `q`, opening angle, `R_out/R_in`, `M_cl`, inclination | Stalevski+12/16; in CIGALE (Yang+20) | Needs a multi-dimensional grid. Fix most parameters and interpolate in 1–2 (e.g. `τ_9.7`, inclination), or fit a small PCA/NN emulator (the torus SED is smooth) |
| **Polar dust** | `E(B−V)_polar`, `T_polar`, emissivity | CIGALE (Yang+20) | Extra extinction on the disk + an MBB emission component; explains reddened type-1s |
| **Fritz06 / CAT3D-WIND** | geometry | Fritz+06; Hönig & Kishimoto 17 | Alternatives to Nenkova/SKIRTOR |
| **GRAHSP type-1 features** | FeII, Balmer continuum, BLR/NLR line templates, BAL | GRAHSP (Buchner+24), JAX port in jaxsedfit | Needed if the Manda-type nucleus has broad lines in any band |
| **CIGALE `Nebular_AGN`** | Cloudy BLR/NLR grids driven by the X-ray + disk SED | arXiv 2606.14643 (2026) | Self-consistent alternative to the fixed Richardson+14 ratios |
| **X-ray corona** | `α_ox` relation, Γ | X-CIGALE (Yang+20) | Only if X-ray images are fitted |

---

## 7. Other emission and absorption

| Addition | Parameters | Source | Notes |
|---|---|---|---|
| **IGM: Inoue+14** | — | Inoue+14 | Less Lyα attenuation at z ≈ 3–5, more at z > 6, than Madau95. Madau95 overestimates LyC attenuation by > 0.5 mag at z > 3. Add as an `IGMAbsorption` option |
| **IGM: Meiksin 06** | — | CIGALE default | Option |
| **Lyα damping wing + DLA** | `x_HI` (or `R_ion`), `log N_HI` | Ceridwen; JWST DLA literature (60–90% of z > 6–8 galaxies) | High-z only |
| **Synchrotron** | `q_IR`, `α_radio` | CIGALE `radio` | Scaled from L_IR; spatially smoothed version as in §4 |
| **Free-free (radio)** | from Q(H), T_e | GalaPy | Thermal radio follows the ionizing photons exactly |
| **X-ray binaries** | scalings to SFR (HMXB) and M* (LMXB), redshift evolution | Lehmer+16; Lightning; X-CIGALE | For Chandra maps; cheap `Derived` + power-law emitter |

Radio and X-ray maps have their own PSFs and pixel scales. spaSED's multi-resolution forward model
handles them natively, which per-pixel codes can't do.

---

## 8. Reducing the Prospector dependency (architecture)

Current runtime dependencies on upstream Prospector in the 2D path:

| Dependency | Where | Replacement |
|---|---|---|
| `ProspectorParams` (theta ↔ params) | `JaxSceneModel` base | Own lightweight parameter container. The `SpectralModel.scene_configs` machinery already holds most of the information |
| `prospect.models.priors` | configs, `jax_priors.py` | Own JAX-native prior classes (TopHat, Normal, ClippedNormal, StudentT, LogUniform) with `log_prob`, `ppf` (for `gmrf_prior_scale`) and bijectors |
| `sources/constants.py` | spectral modules, scene model | Copy the handful of constants into a spaSED `constants.py` |
| `sources/agn_data` (Temple template) | `agn.py` | Ship in `spectral/data` like the other tables |
| Speculator Prospector-α networks | `SpeculatorContinuum` | SSP-grid emitter (§1); keep speculator optional |
| `build_tables.py` needs python-fsps | offline | Also allow reading BC03/CB19/BPASS/DSPS files directly |
| sedpy filters | observations | Keep sedpy, or load filters from the SVO Filter Profile Service (CIGALE 2025 did this) |
| Cosmology fixed to WMAP9 | `cosmology.py` | Make (H0, Ωm) configurable; default to Planck18 like CIGALE 2025 |
| Upstream 1D code (`sedmodel.py`, `fitting.py`, emcee/dynesty, FSPS sources) | package | Move to an optional `legacy`/compat submodule or drop; 1D fitting = a 1-pixel scene |

**Validation protocol** (the approach used for FSPS in `test_spectral_fsps.py`, extended to every
module): each new component gets a reference comparison against the code it came from (CIGALE for
Casey12/DL14/SKIRTOR/Salim, Bagpipes for SFH weights, python-fsps for SSP grids), recorded as a
numeric tolerance in `tests/`. Tengri documents a similar "verified against established codes"
protocol.

---

## 9. Design considerations common to all additions

- **Grid dimensionality vs differentiability.** Multilinear interpolation costs 2^d corners and
  gives piecewise-constant gradients. Clamping at grid edges gives zero gradients outside the
  grid, so priors must stay inside. For d ≥ 3 tables (SKIRTOR, THEMIS with α, Gutkin), prefer
  a PCA basis + small MLP emulator (as done for the nebular continuum SVD), or fix
  low-information axes.
- **Prefer analytic forms when the data can't tell the difference** (Casey12 vs DL14 for
  FIR-only pixels; parametric vs non-parametric SFH at low S/N). Fewer parameters per pixel means
  better NUTS geometry.
- **float32.** Watch exp overflow (Planck functions), log of tiny numbers (AGN floors) and
  large-dynamic-range sums. Keep `matmul(..., Precision.HIGHEST)` for any new GEMM.
- **Spatial vs shared defaults.** For each new parameter, decide a sensible default: shared
  (e.g. `β`, `t_bc`, `α_radio`, inclination) or spatial with GMRF (e.g. `T_dust`, `δ`, `f_esc`).
- **Every added full-resolution continuum channel costs** memory and bandwidth
  (`n_pix × n_wave`). Analytic IR components evaluated only at λ > 1 µm (as DL07 is now) keep
  this small.

---

## 10. "Use it like Prospector / Bagpipes": compatibility presets

Goal: a user can bring a Prospector `TemplateLibrary`-style `model_params` or a Bagpipes
`fit_instructions` dict and get the same physics, within a stated tolerance, on spaSED's
JAX/GPU forward model.

**Scope.**
- Target **named configurations pinned to versions** (e.g. "Prospector-α, FSPS 3.2 MIST/C3K";
  "Bagpipes 1.x default BC03"), not generic equivalence. Reject unsupported settings loudly.
- Start with one validated preset per framework.
- *SED parity* needs the same SSPs, IMF, SFH integration, Z interpolation, dust, nebular,
  normalisation, cosmology and filter conventions.
- *Posterior parity* additionally needs the same priors, parameter transforms and likelihood. It
  only applies to the integrated/1-pixel case: spatial priors deliberately change the posterior.

**Front-end: translators, not reimplemented APIs**
- `spased.presets.from_bagpipes(fit_instructions)` maps components to spaSED modules.
  `delayed`/`exponential`/`dblplaw`/`lognormal`/`iyer`/`burst`/`constant`/`custom` become SFH
  weights; `dust` (`type`, `Av`, `eta`, `n`, `delta`, `B`, `qpah`, `umin`, `gamma`) becomes
  `DustAttenuation` + `DustEmission`; `nebular.logU` becomes `NebularLines`/`NebularContinuum`;
  `t_bc`; `redshift`. Several SFH components, each with its own metallicity, become several
  weight blocks over the same grid. Priors are translated too.
- `spased.presets.from_prospector(model_params)` / `presets.prospector("continuity_sfh",
  "nebular", "dust_emission", "agn", ...)`. Our parameter names already mostly follow
  FSPS/Prospector (`logzsol`, `dust2`, `dust_index`, `duste_*`, `fagn`, `gas_logu`, ...). It needs
  `sfh` 0/1/3/4, continuity, continuity_flex, continuity_psb, dirichlet, and the stochastic PSD
  prior; `dust_type` 0–6; `dust_tesc`; `add_igm_absorption`; and the Prospector-β priors.

**Stellar templates: SSP grids first, emulators only where needed**
- Almost everything these codes do is **linear in precomputed SSP spectra**:
  `L = Σ_{age,Z} W · SSP`. Bagpipes itself works this way. For Prospector, FSPS's per-call work
  at fixed IMF and isochrones is also this sum (plus per-age dust and nebular, which we already
  do as modules). Cost: ~100 ages × 12 Z × ~1400 λ (R=500) ≈ 7 MB of grid. The matmul for 10⁴
  pixels is ~3×10¹⁰ FLOP (~ms on an A100 in true fp32), no more than today's per-pixel channels
  cost. With a continuity SFH at fixed z, pre-collapse to 7 bins × 12 Z = 84 columns. No
  neural-approximation error (scope of "exact" below).
- **Physics vs numerical backend.** The stellar *physics* (library, IMF, SFH) is a separate
  choice from the *backend* that computes it: direct SSP sum, pre-integrated bin basis, or
  neural emulator. Both backends implement the same `Emitter` contract (channels
  `stellar_young`/`stellar_old`, quantities `sfr_young`, `logzsol`, `L_bol_star`, …), so a user
  can swap backends without touching the rest of the model, when both support the requested
  physics. Keep `SpeculatorContinuum` as a backend.
- **Emulators are required** for parameters that change the SSPs themselves: IMF slopes, FSPS
  isochrone knobs (`fbhb`, `sbss`, `delt`/`dell`, `pagb`, `agb_dust`), α-enhancement.
  - An SSP-level emulator `(age, Z, IMF…) → SSP spectrum` is SFH-agnostic. If those parameters
    are *shared*, it runs once per likelihood call for the whole grid.
  - A single extra parameter (e.g. high-mass IMF slope) can simply be an extra grid axis.
- **Emulators may also be faster** even at fixed IMF and isochrones, e.g. for parametric or
  individual-age SFHs, where the grid needs ~100 ages. A galaxy-level emulator locks in one SFH
  family (train one per preset). A photometry emulator (bands out directly) is faster still, but
  incompatible with per-pixel dust/nebular/energy-balance stages acting on the spectrum. Decide
  by benchmark.

**Not spectral models: needed on the observation/likelihood side**
- Integrated 1D fitting: `JaxSceneModel` only takes `ImageObservation`. We need either a
  1-pixel "scene" wrapper for `Photometry`, or a dedicated integrated path.
- Spectroscopy: `Spectrum` observations with LSF/velocity smoothing (`sigma_smooth`, Bagpipes
  `veldisp`), calibration polynomials (Prospector `PolySpecModel`, Bagpipes `calib`), Bagpipes'
  GP noise, Prospector's analytic emission-line marginalisation, outlier model, jitter.
  Prospector's `NoiseModel` classes already live in `likelihood/` and can be adapted.
- Evidence / nested sampling (dynesty, MultiNest in the originals): BlackJAX nested slice
  sampling (as used by Ceridwen).

**Exact stellar templates via linear decomposition (the "reference basis").** The grid does not
have to be a *different* library. It can be a cache of the reference code's **own** output,
decomposed along the axes where that code is linear in the SFH:
- **Prospector (`FastStepBasis`).** It passes a tabular SFH (`sfh=3`) to FSPS, and FSPS's CSP
  integration is linear in the SFR table. So FSPS(any continuity/Dirichlet SFH) =
  Σ_bins m_b · FSPS(unit mass in bin b) exactly.
  - Build the per-bin basis with the user's own python-fsps, at every FSPS metallicity node, with
    the same `imf_type`, isochrone/library build, `zred`-dependent `agebins`, etc. Record
    `sps.libraries` in the grid metadata, since the library choice is fixed when FSPS is compiled.
  - Split each bin at `dust_tesc` so the birth-cloud screen can be applied.
  - Replicate FSPS's `zcontinuous=1` metallicity interpolation, porting it and checking it
    against python-fsps.
  - Scope of "exact": the basis *is* FSPS's discretised output, so there is no
    neural-approximation error. The remaining sources of difference are matching the Z
    interpolation, float32 storage, any wavelength resampling (e.g. `max_resolution`), and the
    linearity assumption itself. The agreement level (plausibly ~1e-5 on the native grid) is a
    **measured test result, not a guarantee**.
- **Parametric FSPS SFHs (`sfh=1/4/5`), `continuity_flex`, free `zred`.** Here the weights are
  nonlinear in the parameters. Use a per-native-SSP basis (~100 ages) and port FSPS's SFH→SSP
  weight integration to JAX. It is deterministic and verifiable against python-fsps.
- **Dense Basis.** Also FSPS (MILES + Cloudy nebular) with a tabular SFH. The GP-sampled SFR
  table enters linearly, so the same per-node basis applies. Its *fitting* is atlas-based rather
  than MCMC, but the templates can be exact.
- **Bagpipes.** Its stellar model already *is* a grid (default: BC03 2016 update with MILES,
  Kroupa IMF, resampled to its age bins). Read the grid files from the user's Bagpipes install,
  reimplement the age-bin weighting and metallicity interpolation from its documentation and
  papers (GPL: no copied code), and verify numerically. Its nebular grids (Cloudy, per age ×
  logU × Z) work the same way.
- **What breaks exactness.** Parameters that change the SSPs themselves being *free* (IMF slopes,
  isochrone knobs). These must be fixed per basis, or emulated at the SSP level (approximate).
  Prospector-α and most Prospector/Bagpipes fits keep them fixed.

**Remaining differences outside the templates.** Each code's cosmology, filter-integration
convention and IGM (Bagpipes: Inoue+14; FSPS: Madau95). The nebular and dust modules already
match FSPS to ≤3% and ≤0.6%. These could be tightened the same way, by building the nebular
basis from FSPS per bin at its (gas_logz, gas_logu) nodes. Each preset fixes all of these to the
original code's choices. A parity test (in the style of `test_spectral_fsps.py`) states the
tolerance against the original code on a set of parameter draws.

**Licensing** (spaSED is MIT):
- Prospector is MIT, so porting with attribution is fine.
- Bagpipes is GPL-3 and CIGALE is CeCILL (GPL-compatible copyleft). Reimplement from the
  papers, don't copy code. Don't vendor their grids in the MIT package: provide a
  fetch/build script that reads a user's Bagpipes install or rebuilds from the original
  BC03/BPASS/Cloudy sources.
- Check the data licences of BC03, CB19 and BPASS separately.

---

## Sources

Codes
- CIGALE: [Boquien+19 (arXiv 1811.03094)](https://arxiv.org/abs/1811.03094), [v2022.0 release](https://cigale.lam.fr/2022/01/11/version-2022-0/), [releases](https://cigale.lam.fr/category/releases/), [X-CIGALE (arXiv 2001.08263)](https://arxiv.org/pdf/2001.08263), [X-ray to radio update (arXiv 2201.03718)](https://ar5iv.labs.arxiv.org/html/2201.03718), [Nebular_AGN (arXiv 2606.14643)](https://arxiv.org/html/2606.14643)
- [Bagpipes model components](https://bagpipes.readthedocs.io/en/latest/model_components.html), [Bagpipes repo (GPL-3.0)](https://github.com/ACCarnall/bagpipes)
- [Prospector SFH treatments / TemplateLibrary](https://prospect.readthedocs.io/en/latest/sfhs.html)
- [Dense Basis (Iyer+19)](https://iopscience.iop.org/article/10.3847/1538-4357/ab2052/meta)
- [DSPS docs](https://dsps.readthedocs.io/), [DSPS paper (arXiv 2112.06830)](https://arxiv.org/abs/2112.06830v3)
- [Ceridwen (arXiv 2609.30145)](https://arxiv.org/html/2609.30145), [github](https://github.com/Espe13/ceridwen)
- [Tengri](https://github.com/rhw/tengri), [jaxsedfit](https://github.com/dutra/jaxsedfit)
- [GalaPy docs](https://galapy.readthedocs.io/), [GalaPy paper (arXiv 2402.12427)](https://arxiv.org/html/2402.12427v1)
- [Lightning (arXiv 2304.06753)](https://arxiv.org/pdf/2304.06753), [inclination-dependent attenuation (arXiv 2204.09580)](https://arxiv.org/pdf/2204.09580)
- [MAGPHYS overview](https://ar5iv.arxiv.org/html/1111.3961)
- [BEAGLE (arXiv 1603.03037)](https://arxiv.org/pdf/1603.03037), [Gutkin+16 (arXiv 1607.06086)](https://ar5iv.labs.arxiv.org/html/1607.06086)
- [piXedfit (arXiv 2110.03158)](https://arxiv.org/pdf/2110.03158)
- [Starduster (arXiv 2112.14434)](https://www.arxiv.org/pdf/2112.14434), [github](https://github.com/yqiuu/starduster)
- [Cue (arXiv 2405.04598)](https://arxiv.org/html/2405.04598v1), [github](https://github.com/efburnham/cue)

Physics
- Attenuation: [Salim, Boquien & Lee 18 (arXiv 1804.05850)](https://arxiv.org/pdf/1804.05850), [Lower+22 non-uniform screen (arXiv 2203.00074)](https://arxiv.org/pdf/2203.00074), [Nagaraj+22 (arXiv 2202.05102)](https://arxiv.org/pdf/2202.05102)
- Dust emission: [Casey 12 (arXiv 1206.1595)](https://pdf.arxiv.org/pdf/1206.1595), [Astrodust+PAH (arXiv 2208.12365)](https://arxiv.org/pdf/2208.12365), [Draine dust models](https://www.astro.princeton.edu/~draine/dust/dust.html), [benchmarking dust models in M101 (arXiv 2101.09236)](https://arxiv.org/pdf/2101.09236)
- Resolved energy balance: [Smith & Hayward 18 (arXiv 1802.02587)](https://arxiv.org/pdf/1802.02587), [resolved dust in ~800 galaxies (arXiv 2410.03835)](https://arxiv.org/pdf/2410.03835), [old-star heating in M31 bulge (arXiv 1206.2925)](https://arxiv.org/pdf/1206.2925)
- SFH priors: [Wan+24 stochastic prior (arXiv 2404.14494)](https://arxiv.org/pdf/2404.14494), [Carvajal-Bohorquez+25 (arXiv 2507.13160)](https://arxiv.org/pdf/2507.13160)
- Nebular: [Cameron+24 / nebular continuum at high z (arXiv 2408.03189)](https://arxiv.org/pdf/2408.03189)
- AGN: [SKIRTOR + polar dust in CIGALE](https://www.emergentmind.com/topics/x-cigale), [polar dust in type-1 QSOs (arXiv 2102.04620)](https://arxiv.org/pdf/2102.04620)
- IGM: [Inoue+14 (arXiv 1402.0677)](https://web3.arxiv.org/pdf/1402.0677)
- X-ray binaries: [Lehmer+16 (arXiv 1604.06461)](https://arxiv.org/abs/1604.06461)
- SPS libraries: [BPASS](https://bpass.auckland.ac.nz/6.html), [α-enhanced BPASS (arXiv 2410.23167)](https://arxiv.org/pdf/2410.23167)
