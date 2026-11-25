# Archived global-sampler plan — snapshot 2026-10-15

Historical snapshot before cleanup, including the pending K1b run-2 edit.
This is not an active work order. Read [the current plan](../new_plan.md).
The original contents below are preserved verbatim; relative paths in them
were written from `todo/`.

---

# Global sampler: work order

The active sampler plan:
- an ordered list of phases and steps, each with its status, a short
  description, the decisions taken and the outcome;
- the summary table, which points into that list.

Related documents:
- `archive/new_plan_log_2026-10-07.md`: the full design of maps A and B,
  Astra's exactness notes and every stage log up to 2026-10-07.
- `history.md`: condensed history of everything tried.
- `ideas.md`: deferred ideas.
- `archive/reviews_2026-10-08.md`: two independent reviews (verbatim);
  what was adopted is in Phase 3 (N1–N3, D1, P1) and "Plan changes".
- `n3_nrst_design.md`: the NRST design (revision 2, reviewed) and the N3
  screen's gate.
- `archive/review2.md` (2026-10-09): ranked suggestions after Phase 3b,
  with Codex's assessment and the corrections agreed with the author;
  what was adopted is in Phase 3c.
- `archive/review3_2026-10-13.md`: assessment of N3b, U1, U2 and A3e,
  and the A3b design (+S); adopted in "Plan changes" (39).
- `archive/review4_2026-10-14.md`: after A3b–U3: the transition
  explanation corrected, the temperature-plus-coordinate ensemble, and the
  coordinate sufficiency rule; adopted in "Plan changes" (42).
- `scripts/cells/`: the notebook cells for the current steps (README
  there).

**Goal:** a general global sampling pipeline: one adaptive procedure that
samples the full posterior of a scene fit.
- Under 10 h per source.
- Explores globally, without hand-identified regions or merged runs.
- Works across images, models, filter sets and degeneracies.
- Tested on the AGN host and the TNG galaxy.

**Standing rules:**
- Every change is evaluated on both images.
- Settings are chosen by automatic rules that are the same on every image.
  No design is keyed to a named mode or basin; basin labels are for
  diagnostics only.
- Settings are frozen for production. State-dependent compensation is
  recomputed at the current state.
- Exact moves only.
- One GPU job at a time, with short bounded tests before long runs.
- Ask before anything that could roughly double total sampling time.

**Where things stand (2026-10-14):** the local machinery is much better,
but no tested change has yet given adequate global exploration.
- **Diagnosis:** the work of 2026-10-13/14 (U1, U2, A3b, A3f, U3) turned the
  AGN host's problem into a concrete, automatically found picture: two
  galaxy-wide configurations at β = 1 that differ along at least two
  collective directions, with the front at β ≈ 0.018 being where they
  separate.
- **Not yet shown:** any move or bias that converts between them.

- **Baseline, worked and kept** (details: `history.md` §3.3–3.4):
  - exact independent prior draws for the reference;
  - the photometry emulator;
  - amplitude-map coordinates;
  - fixed-length HMC with short trajectories (MAMS roughly equal, an
    option);
  - per-temperature diagonal / low-rank metrics;
  - collective slice moves (including uniform field shifts such as
    `dust2:const`); these cover spatial fields only, so shared parameters
    move only through HMC.
  - the execution speedups (1.77× AGN, 1.13× TNG).
- **Driver:** non-reversible replica exchange (NRPT) on the prior path is
  the framework, but both pilots have 0 tours.
  - **NRST (N3):** failed its N3b gate on this path. It had 0 tours in
    3 h, NRPT also 0 (drivers not ranked), and β = 1 ESS/h was 0.40–0.49×
    NRPT's.
  - **Its diagnosis:** the evidence points primarily to relaxation in the
    coexistence band; it is not a complete causal separation from the
    weights, since it relies on estimated relaxed-state predictions.
    Further tuning of the weights or of this temperature path is
    deprioritized.
  - **Kept:** NRST stays a candidate driver for another level family.
- **Why each image fails (current reading):**
  - **TNG galaxy:** the path is long (Λ ≈ 51). Origin memory of ~1 sd in
    SFH and core mass sits at β 0.01–0.1.
    - At β = 1, U2 closed inconclusive with no hysteresis detected.
    - A3f's rule finds no slow start-set direction at β = 1 within U2's
      windows.
  - **AGN host:** two galaxy-wide configurations at β = 1 (findings
    below).
    - The pilot's: metal-poor, logzsol ≈ −1.7, dust1 ≈ 0.1.
    - The other: metal-rich, logzsol ≈ 0, dust1 ≈ 5, more mass, less dust4,
      a brighter core AGN.
    - They fit the real data equally well (V); their relative weight is
      not measured.
    - The sampler at β = 1 neither enters nor leaves the second one, on a
      mock as on the real data, so this is a sampler problem.
    - The direction that separates them collapses at the front, so the
      front and the β = 1 metastability are plausibly one problem: a
      first-order-like transition that temperature cannot carry states
      across.
    - U1's hidden shared-parameter gaps (Hβ ratios, dust_bump) at the
      front belong to the same family of slow, coupled galaxy-wide
      directions.
- **Tried and stopped, with the scope of each decision:**
  - tempered SMC (lineage collapse; parked);
  - fixed-ridge transport and fixed linear compensation (`shared_coupling`
    K ≠ 0: neutral);
  - affine/curvature transport swaps and learned subspace proposals (the
    tested families failed; transport in general is not ruled out);
  - compensated maps A/B at the **old** AGN bottleneck (per-move gains, but
    no clear relaxation per second; A3b rechecks on the new posterior, E2a
    at β = 1);
  - longer trajectories and more slice patterns (cost without gain);
  - jitter-based trajectory-length adaptation (unstable; needs a
    redesign);
  - the diagonal Gaussian reference (V0c on the TNG galaxy; the AGN bridge
    was cancelled under the both-images gate);
  - variance inflation and low-rank modes for q (did not reproduce);
  - per-temperature local-update allocation (**screened out on estimated
    cost** in A3a, not tested as an intervention);
  - NRST on the prior temperature path (N3b, above);
  - stand-alone +G: one field scaled with the others fixed has no useful
    reach (A3e fine grid). It remains possible as an NCMC driving step or
    a θ-space pattern; neither is validated.
- **Findings 2026-10-14** (details: summary rows A3b, A3f, U3 and
  `history.md`):
  - **A3b** (fixed-β relaxation at the front + cold β = 1 real/mock pair):
    - **Hot arms:** no arm (+S shared slices, bordered / unbordered map B)
      beat the base at equal time. Low power: the start sets differed by
      no more than the null.
    - **Cold pair:** the metal-rich / high-dust1 configuration is
      metastable at β = 1 on the mock too, and fits as well as the pilot's
      states. The pilot's β = 1 never visited it.
  - **A3f, a name-free slow-direction rule:**
    - **The rule:** the generalized eigenvector of the between-chain vs
      within-chain covariance of dispersed chains at one temperature, over
      the summary features (`jax_umbrella.quench_direction`).
    - **AGN host:** it finds the direction (ratio 149; held out on the mock
      152): the logzsol levels, dust1, dust4, the core AGN amplitude and
      the logmass levels.
    - **Along the pilot's ladder:** its spread collapses at the front
      (28 | 29). Replicas switch along it 50 per 1000 records below the
      front, against 3.7 above.
    - **TNG galaxy:** the same rule finds nothing (0.3 / 0.1), a negative
      control.
  - **U3** (umbrella scan at β = 1 along A3f's direction; stopped after
    `settle`):
    - **One coordinate does not convert the configurations.**
      Pilot-type chains stay at CV ≈ 78–83 under springs of 1.5–3.4 nats
      per unit, while metal-rich chains sit at the same CV values (85–118):
      hysteresis at a fixed CV. One conversion was seen in about ten
      strained chains over 200 sweeps.
    - **A second slow direction** holds out of sample (68 in-sample / 73
      held out), excluding the CV: the logmass level in every region with
      dust1. It is F0's "stuck mode = a uniform logmass shift". A chain
      converted along the CV still differs by 18 sd along it.
    - **So** a 1-D CV bias (B1 along this CV) cannot convert the
      configurations. That is the scope of this negative; a 2-D CV and
      other moves are open.
- **Literature on tempering at sharp transitions (2026-10-14;** the user's
  question "every tempering approach must hit this, so there must be a
  solution"):
  - **When the transition appears** (as corrected in review4,
    `archive/review4_2026-10-14.md`):
    - **The rate of change:** for regions A and B,
      d/dβ ln[P_β(A)/P_β(B)] = E_{β,A}[ln L] − E_{β,B}[ln L]. At β = 0 the
      ratio is their prior mass, not their geometric volume.
    - **Prior mass alone doesn't force a crossover:** unequal prior masses
      can leave one region dominant throughout. A crossover happens only if
      the dominance actually changes along β.
    - **Sharpness:** a crossover is sharp when the conditional mean log
      likelihoods differ a lot near it, which many coupled pixels make
      likely.
    - **Sharp is not the same as slow:** the serious bottleneck is a
      dominance exchange **and** a sampler that cannot convert between the
      regions or carry the rarer one through the ladder.
    - **Our path tempers the likelihood only:** heating does not remove
      prior-induced constraints or entropic bottlenecks.
    - **Not universal:** this is a recognized failure mechanism, not a
      failure of all multimodal tempering.
    - **A link, not yet a phase transition:** the AGN separation is
      associated with the front, but one equilibrium phase transition is
      not established (the cold coordinate extrapolates poorly to hot
      states).
  - **Proven torpid (exponentially slow) mixing** of parallel and
    simulated tempering:
    - under "persistence", narrow and wide peaks of comparable mass
      (Woodard, Schmidler & Huber 2009);
    - first example: the mean-field Potts model at its first-order
      transition (Bhatnagar & Randall);
    - in physics, "supercritical slowing down" (Berg & Neuhaus).
  - **Fixes**, each needing learned information about the order parameter
    or the modes:
    1. **Order-parameter bias** (multicanonical, umbrella, Wang–Landau):
       polynomial instead of exponential time if the order parameter is
       complete; residual slowdown if it is not (Neuhaus & Hager).
    2. **Weight-preserving tempering** (Tawn, Roberts & Rosenthal 2020;
       Bhatnagar–Randall's Flat-Swap): each mode keeps its weight at every
       β. It needs mode points and Hessians, found before or during the
       run.
    3. **ALPS** (Tawn, Moores & Roberts): anneal colder than the target and
       jump between modes with a Laplace-mixture independence proposal.
       It needs a mode search; cost about O(d³).
    4. **Reference / path changes** (variational reference, Surjanovic et
       al. 2022; spline paths, Syed et al. 2021): our V2.
    5. **Multi-dimensional replica exchange** around the coexistence line
       (lattice QCD 2022; multi-coupling 2016).
  - **Rule (user, 2026-10-14):** learned mode or direction information is
    allowed when the procedure is the same on every image and needs no
    per-image code, like the adapted metric. No hand-made catalogue.
- **Review4's recommended general procedure** (`archive/review4_2026-10-14.md`):
  an adaptive temperature-plus-collective-coordinate ensemble, a
  generalized expanded ensemble (Invernizzi, Piaggi & Parrinello).
  1. Discover across temperatures, then follow configurations toward colder
     targets by relaxing dispersed warmup states at several temperatures and
     at β = 1. Hot occupancy and quench success are not posterior weights.
  2. Learn a small set of slow coordinates and test what remains slow after
     controlling them (the between/within rule, conditioned step by step).
     The answer is not fixed to two basins or two coordinates.
  3. Build a sparse, connected network of auxiliary distributions
     p L^β exp[−B_j(ξ)] through the difficult region, with an unbiased
     β = 1 member, exact exchanges, and adaptation frozen for production.
  4. Require actual communication before expanding: repeated relaxed
     conversion, loss of start dependence, ESS per hour. Apply the same to
     the TNG galaxy at β 0.01–0.1.

  **When to stop adding coordinates:** when the rest equilibrates fast
  enough for the needed precision and budget; too short to tell means
  *unresolved*. Hidden barriers perpendicular to biased coordinates are a
  known limit of umbrella sampling, and a curved 1-D coordinate may do what
  two linear ones do. If rigid moves fail, NCMC along the learned coupled
  directions is the reviewer's next proposal test.
- **Decision (2026-10-14): N-D umbrella before mode-aware tempering**
  (reviewer and Claude; the user left the choice to Claude).
  - **For the umbrella:**
    - It uses the existing machinery: the bias hook takes several CVs, and
      MBAR is generic in the restraint energies.
    - Its first step is a cheap completeness test (U4).
    - It measures what any next step needs: whether the two directions
      form a complete order parameter, and the configurations' relative
      weights.
  - **Against mode-aware tempering here:**
    - It rests on local Gaussian (Laplace) approximations at the modes, and
      Laplace / fitted-map weights failed by thousands of nats in ~24k
      dimensions.
    - The posterior piles up at prior bounds.
    - Its theory assumes fast mixing within modes, which the AGN host
      lacks.
    - It would be a new driver.
  - **Fallback:** if U4 shows the 2-D order parameter is incomplete, then
    ALPS-type mode jumping, which needs no order parameter.
  - **The line-profile test is dropped (user):** a translation may hold
    here and fail on another image, so it would not inform the general
    pipeline. The cell stays unrun.
    - **Review4 would keep it** as a cheap screen: success gives a cheap
      collective proposal, and failure only rejects rigid translation. The
      user has the final say.
- **Candidates, none adopted yet:**
  - **U4, a pull test along a 2-D path** (`u4_path_pull_cell.py`, GPU
    ~25 min; next).
    - **Path:** s1 = the quench CV and s2 = the next direction at a fixed
      s1 window, both found by the name-free rule.
      - **Revised after the first plan run:** the two clusters differ
        almost only in s1 (straight-line direction (+1.00, +0.06), s2
        170.9 vs 172.7), while U3's start sets differ in s2 at
        intermediate s1. So the low route need not be straight; review4
        warned about this ("coordinates that distinguish the endpoints may
        miss an intermediate bottleneck").
      - **Route nodes**, string-method style: in each U3 window, the
        late-half (s1, s2) of the chain that sat nearest its centre.
        Windows are evenly spaced in s1, with s2 on the route.
      - **Revised again after the second plan run:** U3's restrained chains
        sit in at least three regions in (s1, s2):
        - L ≈ (77, 165): pilot;
        - M ≈ (89, 180): the U1-side chains of windows 4–9, which stayed
          near s1 ≈ 90 even with centres up to 100;
        - H ≈ (113, 173): the U1-side chains of windows 11–15;
        - and, for pulled pilot-side chains only, P ≈ (104, 157).

        A3b's two-cluster split had hidden M: its "pilot-side" centre is
        the mix of L and about 180 U1-side states near M. The node-per-
        window route zig-zagged between regions, so it was not run.
      - **Now:** configurations come from k-means of the unrestrained
        quench states in (s1, s2), with k the largest that keeps every
        centre at least 5 sd apart and every cluster with states of 2 or
        more chains. The route is the minimum spanning tree path from the
        pilot-side cluster to the farthest one, with windows evenly spaced
        along it. This is the same rule on any image; it is review4's
        sparse network.
      - **Reading at the end** of the pull: pilot-side chains within one
        spacing in s1 and in the plane, per arm.
      - **Plan result (2026-10-14): M is a real unrestrained
        configuration.** The rule accepts k = 3 (k = 4 only splits M,
        centres 2.0 apart). Among A3b's 24 unrestrained cold chains:
        - L (76.7, 165.7): all 12 pilot-start chains and 2 U1-start
          chains (the two that "dropped");
        - M (89.2, 181.1): 7 U1-start chains;
        - H (113.1, 172.7): 3 U1-start chains.

        So the AGN host has at least three β = 1 configurations in this
        plane. The route is L → M → H (length 45.2), with 8 windows 6.46
        apart. Pilot-side starts sit a median 2.8 spacings from their
        centres (max 5.4); U1-side starts 0.39 (max 1.3).
      - **Pull result (300 sweeps, 21 min): the two coordinates convert
        positions but not the rest.**
        - **1-D arm (s1 only):** pilot-side chains stay 0.7–2.5 spacings
          short in s1 and 9–17 units below the route in s2. Reached: 1/6
          in s1, 0/6 in the plane. This is U3 again.
        - **2-D arm:** reached 4/6 in s1, 3/6 in the plane. Windows 3, 4
          and 7 (M, M → H, H) converted within 75–150 sweeps. Windows 5–6,
          between M and H, stayed 1.3–2 spacings short; in window 5 both
          start sets sit equally short (a steep profile, not hysteresis).
        - **At matched (s1, s2)** (windows 3, 4, 7), the converted
          pilot-side chains still fit 16–19 nats worse (V) than the
          U1-side chains.
        - **The residual direction holds out:** 2-D arm 7.4, against an
          autocorrelation-only level of 0.79 (τ 30). It is carried by
          dust_index +0.89, dust4 −0.85, log_lfeii +0.85, dust2[core]
          +0.84, dust2[mid] +0.66 and the broad Hβ ratio +0.65: the
          dust-curve / dust2-level / AGN-line family of U1 and the front.
          The 1-D arm gives 2.4 vs 0.17.
        - **Pre-registered reading:** the conversion part passes (2-D vs
          1-D); the residual part fails (well above its null). So two
          coordinates are not complete.
        - **`detail` (matched windows 0, 1, 3, 4, 7): unresolved.**
          - The V deficit at matched (s1, s2) does not decay: windows 3
            and 4 stay at −11 to −20 in every quarter; window 7 goes from
            −36 to −17, −13, −16. Within-chain V sd is 11–15, and the L
            windows 0–1 scatter between −12 and +10.
          - The residual direction held out at 5.1 against ~1.0. But its
            τ (37) sits at the batch-means ceiling of the 75-sweep held-out
            block, so it is slower than the block and the null is not
            resolved.
          - It is carried by the dust2 levels (+0.86 to +0.96),
            dust_index (+0.95), logmass[mid], log_hbeta, Fe II and the
            broad Hβ ratio.
          - In physical units the start-set differences in the converted
            windows are small: dust2 0.01–0.12, dust_index 0.00–0.07,
            broad Hβ 0.09–0.26. They are as large or larger inside L
            (window 0: dust2[core] 0.71 vs 0.93; window 1: broad Hβ −2.35
            vs −3.70).
          - **So it looks like a slow continuous family**, present within
            L as well (the front's dust2 level, U1's AGN-line
            parameters), rather than a third discrete configuration. That
            is not established.
          - **Next (pre-registered):** extend the pull to 900 sweeps
            (N_PULL = 900, ~40 min GPU, resumes).
            - **Decaying:** the mean V deficit over windows 3, 4 and 7
              falls to within 5 nats in the last third, and the residual
              direction's held-out ratio comes near its null, now that τ
              is resolvable over 225 sweeps. That reads as relaxation
              (time-limited): two coordinates connect the configurations,
              and the remaining cost is the relaxation time of the slow
              continuous family.
            - **Persistent:** the deficit stays near −15. That reads as a
              further barrier.
          - **900-sweep result (2026-10-14): persistent at M, relaxed
            toward H.**
            - `detail`: windows 3 and 4 stay at −14 to −21 in every
              quarter. Windows 6 and 7 decay from −27 / −22 to −10 / +3.
            - At M, the pilot-side chains keep L-like dust4 (1.25–1.39
              against 0.99–1.05), dust_bump and tau, while dust2 and
              logmass are matched. At H, dust4 matches.
            - The residual direction is barely resolvable (1.6 against
              0.91, τ 102).
            - Last quarter, 2-D arm: window 7 (H) +2.5 (relaxed); windows 3
              and 4 (M) −15.8 each (persistent). The mean over 3, 4, 7 is
              −9.7, between the two readings.
            - The residual is held out at 1.7 against 0.57 (τ 65), down
              from 7.4 against 0.79. It is carried mainly by shared
              parameters (dust4, tau, dust_bump, dust_index) and the core
              AGN luminosity.
            - Pilot-side chains reached: 5/6 in s1, 4/6 in the plane.
            - Windows 5 and 6 don't overlap (0.00 in both arms): any
              umbrella along this route needs more windows or a stiffer κ
              between M and H (`adjust_kappa`).
            - **Reading:** two coordinates connect L to H within about 900
              sweeps, but not L to M. The slow remainder at M is
              galaxy-wide, mostly shared parameters, which is the target of
              C1's "shared" family. An N-D umbrella over (s1, s2) is not
              justified on this evidence.
    - **Arms, in one run with identical starts:** the "1-D" arm restrains
      s1 only (as U3, but stiffer); the "2-D" arm also restrains s2 to the
      route.
    - **Reading:** pilot-side chains reaching their windows only in the 2-D
      arm, with a small held-out third direction, means a usable order
      parameter. Then the full N-D umbrella (MBAR over both directions),
      then B1.
    - **This is review4's "two-coordinate sufficiency test".** Its
      refinements, adopted:
      - the residual start dependence is compared at matched actual
        (λ, μ) values, not by window label;
      - fit and held-out blocks are separated;
      - the held-out ratio is compared with its autocorrelation-only level,
        2τ/n;
      - the λ overlap between neighbouring windows is reported.
    - **Not tested yet: repeated exchanges between windows.** Bias windows
      cannot swap in `jax_pt` yet (`exchange` is off with `bias`). That is
      needed for review4's network (step 3).
  - **The full N-D umbrella** (MBAR over both directions), if U4 passes:
    the analysis needs generalizing (`analyze_umbrella_run` refuses runs
    restrained on several CVs).
  - **C1, learned NCMC moves** (user's choice, 2026-10-14; review4's
    preferred proposal test; revised after review5, 2026-10-14). A screen
    first:
    `c1_ncmc_screen_cell.py`, GPU ~15–25 min.
    - **Question:** do learned collective displacements, interleaved with
      exact HMC relaxation, produce useful configuration changes at
      affordable cost?
    - **The move:** drive along a learned difference between adjacent
      configurations (the full per-pixel vector, or its shared part only)
      in K steps, with HMC relaxation between steps. U4's L–M–H route is a
      candidate route through discovered configurations, not an
      established transition path; mean differences are starting
      proposals.
    - **Exact when:** the reverse of a +D protocol is the −D protocol
      (inverse translations in reverse order); ±D are chosen with equal
      probability; the relaxation kernels are reversible, with frozen
      settings and independent randomness; and the maps are translations
      (unit Jacobian; transformed or state-dependent maps need their own
      accounting).
    - **Fixed after review5:** the first draft rebuilt every relaxation
      sweep from the pilot checkpoint, so it reused the pilot's key and
      replayed the same momenta. Fresh streams are now carried from call
      to call.
    - **Measured:**
      - accepted crossings per GPU hour in each direction, i.e. E[α ·
        1{ends in the target}] × protocol throughput (the primary
        quantity);
      - work quantiles, protocols leaving the box, relaxation acceptance
        and divergences;
      - endpoint mismatch beyond (s1, s2): z of every summary against the
        target's states;
      - a 25-sweep continuation (full production kernel) from accepted
        crossing endpoints.
    - **Pre-registered (revised before the first run):**
      - **Promising:** ≥ 10 accepted crossings per GPU hour in each
        direction of an edge for some setting, with continued endpoints
        staying in the target with V within one sd of its median. Then an
        exact move and an equal-time comparison.
      - **One-sided:** unresolved (relative weight or route); longer K from
        the poor side.
      - **No accepted crossing:** rejects these translations at K ≤ 20 with
        8 starts, not learned NCMC. It diagnoses inadequate relaxation
        (reached in (s1, s2), large W and shared-summary z) against an
        inadequate route (not reached, or out of the box).
      - **No weight estimates:** A3b's quench states are not established
        equilibrium samples within each configuration. The earlier a/b
        and BAR by-products are withdrawn, and so is reading a + b as a
        relaxation rate (a two-state approximation in a three-configuration
        system with hidden slow motion).
    - **Motivation:** treat the shared parameters as the drivers that force
      every pixel to adapt. Instant shared moves (+S) and fixed
      compensation (K ≠ 0, map B) failed because the pixels cannot follow.
      U4 at 900 sweeps found the stuck remainder at M in the shared
      parameters.
    - **Run 1 (physical θ): uninformative for "full".**
      - Every full translation left the prior box at its first step.
      - Shared-only: W fell from about 230 (K = 5) to about 50 (K = 20) on
        M↔H, roughly as 1/K, with no protocol reaching the target in
        (s1, s2).
      - Run 2 translates in the sampler's unconstrained coordinates u (no
        box; π_u includes the log-Jacobian), with K = 5, 20, 50 and W
        split into prior and likelihood parts. The pre-registered reading
        is unchanged, with K ≤ 50.
    - **Run 2 (u coordinates): no accepted crossing; these translation
      protocols are rejected (K ≤ 50, 8 starts).**
      - W falls about as 1/K (full L↔M 217 → 30; shared M↔H 40 → 2–4).
      - But the endpoints stay in their source configuration: the
        relaxation under the unchanged π undoes the translation.
      - The M↔H full direction is dominated by prior-dominated
        coordinates (prior work 560 at K = 50).
      - Shared-only driving is cheap but leaves the pixels (logzsol z ≈
        20) where they were.
      - **Untested:** NCMC with changing intermediate distributions
        (moving restraint, heating). A U4 likelihood deficit does not bound
        its work (review, 2026-10-14).
  - **C2, biased heating / cooling round trip** (review after C1,
    2026-10-14; `c2_biased_roundtrip_cell.py`, GPU ~30–45 min).
    - **Question:** can a temporary bias carry configurations through the
      front while heating lets the remaining parameters reorganize?
    - **Design:**
      - **Starts:** dispersed A3b cold states of every configuration.
      - **Arms:** "free" and "biased", in one batch with identical starts
        and matched cost.
      - **Heat:** unbiased, to the slot nearest β_front / 3. This gives
        each configuration's (s1, s2) branch per slot: the temperature-
        dependent centres and scales.
      - **Hold:** the biased arm is restrained to the mean branch centre
        there. Communication is the held-out slowest between-lane
        direction against 2τ/n.
      - **Cool:** the biased lanes are guided along an adjacent
        configuration's branch.
      - **Release:** the bias is removed completely, then 60 free sweeps.
      - **Measured:** each lane's end configuration, its persistence, V,
        the z of every summary (shared remainder included), and persistent
        conversions per GPU hour.
      - **Repetitions:** 2, with independent starts and streams.
    - **Pre-registered:**
      - **Promising:** the biased arm converts ≥ 1/3 of its lanes
        persistently, with V within one sd and median |z| ≤ 1.5× native,
        and more than the free arm does. Then an exact construction (a
        replica / expanded-ensemble network with an unbiased cold member,
        or a closed heat–steer–cool NCMC proposal), then both images.
      - **Free arm as good:** the ladder's flow, not a barrier, is the
        problem.
      - **Neither converts:** read the hold. Start dependence gone there
        but back after cooling means the memory lies in coordinates the
        bias does not hold; still there means a hotter h or a longer hold.
      - **Endpoint frequencies are not weights.**
    - **Result (2026-10-14, 2 × 32.5 min): conversion yes, quality no.**
      - Free arm 22/32 persistent conversions (all routes, mostly into M);
        biased 32/32 into the guided configuration.
      - In both arms, converted or not, V sits 10–33 below the
        configuration's median and median |z| is 0.3–0.9 (native 0.19).
        The laggards are Fe II, dust4, dust_bump, the dust2 levels and
        logmass[core].
      - Hot-side start dependence persists in the free hold. In the biased
        hold it persists in rep 1 and is gone in rep 2.
      - **Reading:** a plain round trip through the front reorganizes the
        configurations; the bias only chooses the destination. What fails
        is the arrival quality.
      - **Next:** C2b, the round trips' tempered-transition work (CPU, from
        the records; the schedule is asymmetric, 3 sweeps up and 5 down,
        so magnitude only). C2c, a 240-sweep β = 1 continuation of the
        64 endpoints.
      - **C2b result:** W ≈ 100–140 per round trip (acceptance about
        1e−30) in both arms. The work is spread across all β bands, about
        40 from β 0.13–1 alone. The V hysteresis grows from about 60
        (cold) to about 1500 (hot slots). So an exact tempered transition
        at this speed is hopeless, and slowing it to W ≈ 3 would need
        about 40× the sweeps. The cost is local relaxation at every
        temperature, not one barrier.
      - **C2c result (240 sweeps at β = 1):** no lane left its
        configuration.
        - Arrivals in L relax (dV +4 to +14, |z| 0.21–0.39).
        - Arrivals in H relax in V within about 200 sweeps (dV ≈ 0), but
          |z| stays at 0.30–0.50.
        - Arrivals in M persist at dV −14 to −17 (free H→M −7), with dust4
          and dust_bump high, from every route. It is the same "M′"
          sub-state as U4's pulled chains.
        - So M has a galaxy-wide inner distinction (dust4 is shared) that
          neither heating nor the pull removes.
  - **K1, joint shared–spatial relaxation at β = 1** (review after C2c,
    2026-10-15; the AGN intervention).
    - **Decision held fixed:** improve and validate joint parameter
      relaxation before more temperature or bias machinery.
    - **Test case:** M/M′. It is a repeatable failure with contrasting
      starting populations (A3b's M chains; the C2 arrivals in M′). Its
      weight is not measured first. Persistence there means slow mixing
      under the tested kernels, not necessarily a barrier.
    - **K1a (CPU; `c3a_m_residual_direction_cell.py`):** the name-free rule
      on all β = 1 chains in M (A3b M chains and C2c's M′ lanes), every
      summary, with whole chains held out (one split per C2 repetition)
      and separated time blocks.
      - This tests reproducibility across trajectories, not independent
        discovery: C2's starts came from A3b, and A3b's share ancestry.
      - The noise level is τ/n nominal (pooled_tau's 1 + 2Σρ convention);
        2τ/n is conservative. The thresholds are screening heuristics.
      - Agreement is checked for the leading vectors (|cos|) and for the
        leading 2-D subspaces (principal cosines), since nearby eigenvalues
        can swap single vectors.
      - **Reproducible:** held out ≥ 3× (2τ/n) both ways, τ ≤ T/10, and
        either the vectors or the subspaces agree (≥ 0.7). That direction
        or subspace is the basis of K1b.
      - **Unresolved:** τ > T/10, or strong held-out ratios with no
        agreement. That means more records, not another basis.
      - **Unsupported:** τ resolved and held out below the threshold.
      - **Result (200 records): unresolved** (τ 54–78 > T/10).
        - Whole-chain held out: 0.92 against 0.78, and 2.17 against 0.54.
        - Subspace principal cosines 0.96 and 0.69.
        - Time split: two slow directions. The leading one is the dust2
          levels / dust_index / logmass, shared by both populations. The
          next one is dust4 / tage / core AGN / dust_bump, the M′
          signature (held out 2.92 against 0.59).
        - **Next:** C2c extended to 600 sweeps, then K1a again with T ≤
          500.
      - **Result (T = 494): unresolved by the τ rule only** (τ 96 > T/10).
        - Held out 1.22 and 1.73 against 0.39 (both ≥ 3×). Leading
          directions |cos| 0.94.
        - One slow direction: dust4 / core AGN / tage / dust_bump / dust1
          / logzsol. The dust2-level family has equilibrated (0.66 against
          0.60).
        - The populations overlap along the direction, with A3b M at one
          end.
        - More records would need A3b M chains longer than their 494-sweep
          late half.
      - **Proceeding with the direction as provisional** (user,
        2026-10-15).
    - **K1b screen (`c3b_learned_slice_screen_cell.py`):** exact 1-D slices
      along d = Cov(θ, s)/Var(s), with s = K1a's projection fitted on split
      A.
      - Variants: raw, and smoothed over 5 × 5 patches.
      - Starts: held-out split-B states of A3b M and M′, 16 each, 30 moves,
        no HMC in between.
      - Frozen settings: W0 = 2 s-units, stepping-out budget 8, shrink ≤ 30.
      - **Pre-registered:** a variant with median support ≥ 2× the gap (and
        ≥ 2 units) and a mean squared displacement per move ≥ 3× the
        production HMC's at equal wall time, in both populations, moves on
        to the matched-time comparison. Otherwise the failure is scoped to
        this candidate, diagnosed as support-limited or
        conditional-limited.
      - **Run 1 (physical θ): fails, support-limited.** The box pinches the
        line at 0.05–0.35 units against a gap of 1.93, and brackets hit
        the box in 99% of moves (C1 run 1's problem).
      - **Run 2:**
        - adds u-coordinate variants (β = 1 band, no box, d_u = Cov(u,
          s)/Var(s));
        - names the parameters that bind the θ support;
        - compares at equal wall time on both sides (slice MSD over m moves
          against HMC over one sweep).
        - The same pre-registered reading applies; the u variants have no
          support criterion.
      - **Run 2 result: fails in both spaces.** θ is support-limited
        (log_lagn_5500 binds); u is conditional-limited (MSD at equal time
        0.016–0.019 against HMC's 0.27–0.38).
        - Analysis: the exact regression direction would move s by about
          one sd per slice move. The observed 0.04 sd shows the
          sample-regression d is noise-dominated (24k dimensions, about 24
          effective chains).
        - **Candidate run 3 (not built):** the population-learned summary
          direction w, with the joint response from the pilot's adapted
          β = 1 metric, d = Σ̂a/(aᵀΣ̂a), in band coordinates, with a fixed
          at a reference state.
    - **K1b (GPU, after K1a):** a learned joint direction as an exact slice
      move, in its own sweep, added to the baseline.
      - **The direction:** the regularized joint response of the whole
        state along K1a's projection, d = Cov(θ, s)/Var(s), with the
        spatial part smoothed. When s mostly separates the populations, d
        is close to a mean difference. The new ingredients against C1 are
        the regularization and the slice transition, not the regression.
      - **Its own sweep:** `_slice_tables` disables the conditional-table
        reuse for all patterns in a sweep once any pattern moves a shared
        parameter, and `_finish_local` then evaluates the full likelihood
        per trial. Mixing the direction into the existing pattern array
        would slow the baseline's spatial slices, which matters for a fair
        comparison.
      - **First a short support-and-displacement screen** with the
        direction frozen:
        - its support on held-out states of both populations, since slices
          act in physical θ and one pixel near a bound can limit the whole
          move, as in C1;
        - whether the slice reaches useful distances, since stepping out
          does not find distant disconnected pieces. Direction
          normalization, bracket width and expansion budget are frozen
          deliberately, and displacement and evaluation cost are recorded.
      - **Then, if useful:** baseline against baseline plus the learned
        slice sweep at matched wall time, from both populations.
      - **Success:** the two populations approach the same distribution
        (learned direction, withheld summaries, likelihood and prior parts,
        actual transitions) at matched cost. It is not "reaching M";
        unequal directional rates are legitimate. A failure is scoped to
        this candidate.
      - **Against the low-rank metric:** the metric can see
        between-population variation if both populations are in its
        training draws. The point here is to learn deliberately from
        dispersed populations the pilot may not have explored.
    - **K1c, only after a gain:** the problematic temperatures, then inside
      the unchanged exact ladder (cold sampling and communication per
      hour).
  - **Deprioritized (user, 2026-10-14): exact conditional draws for linear
    shared amplitudes.** The measured bottlenecks involve coupled colour,
    mass and shared-parameter changes, so learned collective moves come
    first. (The amplitude map improves coordinates; it is not an exact
    conditional draw, and does not show such draws would add little.)
  - **Mode-aware tempering / ALPS-type mode jumping:** the fallback if U4
    shows the order parameter is incomplete.
  - **NCMC:** drive along the directions with relaxation in between.
  - **The general recipe these feed:**
    1. replica-exchange warmup;
    2. quench dispersed warmup states to the target temperature;
    3. the name-free slow direction(s), repeated with earlier ones
       excluded;
    4. act along them (move, bias or ladder dimension), frozen;
    5. re-quench to check.

    No pilot in production. Limits: it only sees configurations some
    quenched state reaches; it works in the summary features (the line
    move is per pixel); agreement does not prove completeness.
  - **TNG:** the same rule at the temperatures of its memory (β
    0.01–0.1), with the pilot's origin labels (CPU, not yet written).
  - V2, the structured reference (V2a, assessed on the actual fitted q);
  - R1, fewer replicas (ideal-tour gain; no matched run yet);
  - E2a (A/B at β = 1, lower priority);
  - other escalation options: optimized annealing paths, reflective HMC
    in θ, multigrid slice patterns;
  - development tools: T0 (a reduced-size testbed);
  - a separate workflow, not the default: explore-then-weight (merged runs
    with umbrella weights). The goal excludes merged runs unless the user
    changes it;
  - deferred: tempered transitions, preconditioner re-estimation and
    coarse proposals;
  - E1–E5, the comparisons that decide adoption.
- **Data and model** (AGN host):
  - **adopted:** interim downscaling to native pixel scales with
    recalibrated σ (R0b), and the SMC AGN screen;
  - **included by the user's choice:** free Fe II UV and Balmer-continuum
    amplitudes;
  - **not supported as the main fix:** added line components, scattered
    light, or PSF/position corrections. The new pilot with these changes
    still shows the bottleneck.
  - **Checked (2026-10-13):** U1's Hβ gap is **not** a narrow / broad
    split.
    - It is a core trade-off: narrow-line amplitude (acting only in Y/J/H)
      against AGN disk plus stellar light, with the band totals differing
      beyond σ.
    - It lies in the bands where M1 found the core misfit, so this hidden
      coordinate may be a property of the misspecified posterior.
    - M9 separates the two readings. **A3b's cold pair answered it at
      β = 1:** the metal-rich configuration is as metastable on a mock
      without misspecification as on the real data, so it is mainly a
      sampler problem. The front question at β ≈ 0.018 is not
      mock-tested.
  - **χ²/N at a β = 1 pilot state (2026-10-14):** 0.24–0.71 per band on
    the real data (≈ 1 on the mock). The stated σ looks conservative
    band-wide (R0b σ factors, resampling-correlated noise); band averages
    can hide the core misfit.
- **Queue:**
  - **Decision (2026-10-15):** K1b run 3 (a metric-mapped direction), or
    a review first.
  - **CPU:** the TNG rule at β 0.01–0.1; V2a.

## Summary

| step | status | outcome |
|---|---|---|
| **Phase 1: compensated moves (Fable's plan, 2026-10-06)** | | |
| F0 existing data | done | The AGN high-dust1 basin is metastable at β = 1; its stuck mode is a uniform logmass shift. |
| F1 local cost along the move | done (AGN) | Compensated directions cost 8–140× less than frozen ones. |
| F2 orbit profiles, maps A and B | done (both) | A and B are exact and cheap. B beats A 4–25× on colour drivers, but makes no progress along the slow AGN direction at β 0.45. |
| P0 TNG pilot | done | 0 round trips in 1228 sweeps. |
| Execution speedups | done | 1.77× (AGN host), 1.13× (TNG galaxy). |
| **Phase 2: ladder diagnosis (2026-10-07)** | | |
| L1 ladder profile | done | AGN host: local relaxation limits it. TNG galaxy: the path length limits it. |
| L2 ideal-swap budget | done | #22 cannot rescue the TNG galaxy; Λ must drop at least 2×. |
| S1 repeatability | done | float32 rounding between compilations, amplified by discrete decisions; harmless |
| **Phase 3: compensated moves, variational reference, NRST, AGN data/model** | | |
| A1 compensated moves at the AGN bottleneck | done (old posterior) | no arm clearly faster than the base; the slow directions' entries were rarely accepted. Dropped for the old bottleneck; A3b rechecks on the new posterior, E2a at β = 1 |
| N2 NRST weight profile, BAR (offline) | done; AGN rerun on the new pilot | TNG galaxy: endpoint sd 0.5 nat, occupancy within ×0.6–1.4. AGN host (new pilot): endpoint sd 0.3–0.4, time halves 1.4 nats apart (old pilot: 8); origin groups still 7 nats apart over β 0.005–0.47 (memory, not noise) |
| N1 NRST barrier and budget (offline) | done; AGN rerun on the new pilot | TNG galaxy: NRST ≈ 10–19 ideal tours in 6 h at the measured (S3a) cost vs NRPT 0–2. AGN host (new pilot, measured cost): NRST 62–78 vs NRPT 49 (pilot ladder) / 64 (thinned 3×), ~1.0–1.2× the best NRPT, robust to weight errors; real tours limited by local relaxation (pilot 0 vs 32–49 ideal) |
| V0 #26 design | superseded: the diagonal q stopped at V0c; the structured family is V2 | `todo/v0_variational_reference.md` (revision 2) |
| V0b offline Λ_var screen | done (AGN) | inconclusive: weights collapse; band-1 u is far from N(0, I) (mean var 7.1) |
| V0c q-leg bridge pilot | done (TNG); AGN not needed | TNG: Λ_var matches the prior path round by round (10.8 / 26.0 / 46.1 vs 9.8 / 25.4 / 41.2): no shortening. Gate: stop #26 with the diagonal q |
| D0 q calibration on held-out β = 1 blocks | done | q calibrated per coordinate on both images (E[z²] 1.06 / 1.16); predicts λ(1) 9 on the AGN host vs 137 measured; inflation gains nothing |
| D0b dependence between coordinates | done | image-wide, same parameter across pixels (logzsol, dust2 / tau); none within a pixel; heavy-tailed marginals |
| D0c linear modes or shared scale | done | a shared scale, not linear modes: linear Σρ² is 2% / 27% of the excess, with no reproducible low-rank modes; a low-rank q is not supported |
| D0d what moves the shared scale | done | both images: posterior structure, not drift. Each field's spread follows its own level and pile-up at a prior bound (|r| 0.73–0.94), τ_int 1–4 |
| M1 misfit and bottleneck map | done | AGN core misfit is real (Euclid H/J: 9 pixels hold 36–40% of the χ²) but the bottleneck is not there (VIS, spread). χ²/pixel 0.07–0.45 on the AGN host: noise model suspect |
| M2 noise-model check | done (AGN) | resampled images: neighbouring residuals correlate 0.85–0.90 (DECam), 0.57–0.71 (Euclid NIR), χ²/pixel 0.05–0.07 at low S/N; the floor dominates nowhere |
| AGN host at native pixel scales | interim done (R0b downscaling, used by the new pilot); true native images later (user) | — |
| R0 downscale the resampled AGN bands | done (R0b: σ from M3) | `agn_native_obs.pkl`; DECam 26², Euclid NIR 23², VIS kept |
| M1 on native-scale data | done | H/J core misfit survives (χ² 46 / 34 per native pixel); the bottleneck trades the VIS inner region (+325) against the NIR/z core (−30 to −61, up to 55% in 9 pixels) |
| M4 core residual profile (PSF or SED?) | done | the AGN SED, not the PSF: the model core is too bright in g, r and too faint from i to H (data − model +1 to +5σ, PSF-shaped); J alone also looks sharper; NIR dipoles ≤ 2σ |
| AGN core model change | decided (user): SMC AGN screen; Fe II UV and Balmer continuum free | see the next rows |
| M5/M5b/M6 one-component and line-ratio checks | done | negligible: Balmer continuum +8 χ², extra Balmer lines 0, all line groups jointly +68 of ~3300 |
| M7 AGN reddening curve and scattered light | done | SMC +85 χ² (z, J), no new parameter → adopt; steeper power law −135; scattered light fraction 0 (not needed) |
| M8 point-source flux vs PSF width at the core | done | z: point source +81% removes 96 of 109 (Fe II UV / Mg II region); H, J, Y, VIS: flux + width recover only 15–40% |
| M8b position offset at the core | done | no misregistration: Euclid offsets ≤ 0.08 px, gains ≤ 13; the H/J/Y/VIS core residual is extended structure |
| AGN model for the new pilot | chosen (user): SMC AGN screen, plus Fe II UV and Balmer continuum free; `agn_native_obs.pkl` | Fe II UV +6 χ², Balmer continuum +8 in M5: included anyway, so the posterior can switch them off |
| S3a mixed-temperature batch cost (TNG) | done | measured 19.3 / 4.18 / 2.94 / 0.83 s per sweep for 171 / 32 / 16 / 8 chains; NRST ≈ 10–19 ideal tours in 6 h vs NRPT 0–2 → N3 justified |
| New AGN pilot on native-scale data | done (2026-10-09; `pt_pilot_agn.pkl`, replaces the old pilot) | unchanged picture: 80 replicas, Λ 22.9, 0 tours vs 32 ideal; origin memory ~1 sd (tage, dust2[core] at β 0.01–0.03; logmass, dust_index at 0.2–0.4); β = 1 slowest dust4 (~20–50 ESS/h, block-sensitive) |
| M3 per-band correlated-noise factor | done | the two effects nearly cancel: f 1.09–1.51 (DECam), 0.55–0.83 (Euclid); corrected target ≈ the pilot's at β* ≈ 1.24. Existing AGN diagnostics stand approximately |
| E2a compensated moves at β = 1 | to run (GPU, after N3 and A3b; lower priority) | — |
| N3 NRST driver arm (screen) | **N3b gate FAIL** (2026-10-10; scope: the prior temperature path; vs NRPT inconclusive; diagnosis 2026-10-13: the evidence points primarily to relaxation, not a complete causal separation from the weights): N3-T 9/10 pass (fixes since, rerun pending); N3a's first try (TNG) exposed degrading occupancy-SA weights and a validation that cannot pass on slow chains → revision 2026-10-09a (BAR weight rounds, validation over tested edges, batches of 8), 2026-10-09b (effective-sample weights in BAR); N3a rerun and its diagnosis done; N3b (TNG, 3 h, tours-only gate) FAIL; N3c (AGN) not run | **N3b:** 3927 production sweeps at 2.24 s/sweep, 0 tours, 0 round trips → gate FAIL (0–1); NRPT's matched prefix 0 too (comparison inconclusive); β = 1 ESS/h 0.40–0.49× NRPT (block-sensitive); production occupancy 0.09–2.48× uniform; origin memory ~1 sd in tage / tau / logmass[core] at β 0.01–0.1. N3a first try: 89 levels, 3.5 s/sweep (lockstep 0.35), weights degraded by SA, 0 tours in 50 sweeps. Rerun (2026-10-09b): 2.45 s/sweep (lockstep 0.48); BAR weights ~1 nat from the conversion, not settling; validation failed (implied occupancy 0.00–6.7×); chains cover 7–31 of 89 levels in 402 sweeps; 0 tours. Diagnosis: acceptance as predicted (0.60/0.61), carried-state bias in V (−0.22 / +0.44 sd by arrival side), walk ~0.4× ideal diffusion → ~4–8 tours per 6 h instead of N1's 10–19; weight error +0.78 per edge at β 0.008–0.025; the directional validation needs stationarity and cannot judge a short window |
| D1 reference shape diagnostics | folded into V2a | — |
| P1 feedback placement diagnostic | folded into A3a | — |
| A2 ladder segment with the winning arm (or A1b) | cancelled (A1 gate) | — |
| S3 Phase 0b profile and budget | deferred (S3a/N3a measure the costs N3 needs) | — |
| V1 #26 prototype, diagonal q | stopped (V0c gate) | the structured family is V2 |
| R1 #22 fewer replicas | to run (standalone; N1 suggests NRPT thinned 3× ≥ the pilot ladder) | — |
| **Phase 3b: restored lines after Astra's audit (2026-10-09)** | | |
| A3a bottleneck dwell and memory decay (offline, AGN host) | done | main band β 0.004–0.03 = a galaxy-wide dust2 level; memory does not decay within 160+ sweeps, passages 6–23 sweeps → ≥ 7× (likely ≫ 10×) local work needed |
| A3d two states or one slow state at the band (offline) | done | consistent with (not proof of) a first-order-like bottleneck at β* ≈ 0.015–0.02: a high-dust2 component (ΔV −200 to −530) held almost only by reference-origin replicas, one component above β 0.022; components overlap (sep/sd 1.1–1.6). The uniform dust2 shift is already a slice pattern |
| A3e scale-move (+G) screen: shape, support and density profile at the front | done (2026-10-13; scope: stand-alone +G) | over β 0.016–0.096 the largest origin difference is a logzsol level shift at equal spread (translation, not scaling); upper bound never binds. Fine grid (0.005): the 3-nat reach is < 0.005 in ln g for nearly every field (widest dust2, 0.045, vs 0.070 needed); the other level is inside the reach in 0% of states (logmass ref-origin 1/6) → stand-alone +G dropped; +G as an NCMC driving step or θ-space slice pattern untested |
| A3b fixed-β relaxation at the AGN front (v2) + cold β = 1 real/mock pair | done (2026-10-14, `a3b_relaxation_cell.py`, trace `a3b_trace_cell.py`; design v2 after the reviewer's critique, `archive/review3_2026-10-13.md`) | **Hot** (slots 26–30, β 0.015–0.019; 40 min matched sweep time). No arm beat the base. The test had little power: the start sets differed by 0.2–0.8 sd, at or below the permutation null's 95% point (0.84–1.0), and excess ≈ 0 in every arm. The base alone reached ≤ 0.32 sd in every category by 70 min. Cost per sweep: base 1.51 s, B 1.67, +S 2.95, Bb 4.52 (8 chains per map-B call after an out-of-memory error). Shared displacement per sweep was ~0.7 sd in every arm, so the slices and border added none. Map-B acceptance was unchanged by the border: dust4 / dust_index 0.06–0.09, tage 0.15, field levels 0.00–0.02. **Scope:** +S and +Bb do not beat the base at this front from these starts; no gain on a larger memory is excluded. Unbordered B's 1.0–1.1 sd dust2-level gap at 40 min is a slow excursion of the front's dust2 level; the base had the same one at 28 min, gone by 56–70 min. **Cold** (β = 1, base kernel; +1 = pilot β = 1 states, −1 = 12 snapshots of one U1 window-1 chain): a galaxy-wide **logzsol level** gap of 8.2 sd on the real data and 13.4 sd on the mock, in all regions, against ~1 sd within-chain spread; dust1 2.8 / 2.2 sd. Both persist through 40 min. V agrees at the end on the real data (0.49 < null 0.66), not on the mock (0.85). The permutation null is weak here (spatial null95 8.4, since the pooled chains are themselves bimodal); the gap / within-chain ratio carries the reading. **Pre-registered reading:** as slow on the mock as on the real data, so a sampler (relaxation) problem at β = 1, not mainly misspecification. **Caveats:** the −1 starts come from a restrained hot target and are correlated; the sd unit is the pilot's β = 1 sd. **Trace:** the −1 set is mixed. 3–4 of 12 chains dropped to the pilot's logzsol level within ~8 min, and the rest stayed at logzsol ≈ 0 with dust1 ≈ 5 for 40 min. None entered that state from the pilot's side. On the real data V is equal to the pilot's states. The pilot's β = 1 never visited logzsol above −1.58. So this is a metastable high-metallicity / high-dust1 configuration at β = 1 (F0's high-dust1 basin, on the new posterior); its posterior weight is not measured. χ²/N at the mock truth on the real data was 0.24–0.71 per band (mock ≈ 1): the stated σ looks conservative band-wide |
| +G prototype (bound-anchored scale move) | stand-alone form dropped (A3e fine grid); as an NCMC driving step, with the escalation options | — |
| A3c per-temperature local-update allocation | screened out on estimated cost (A3a: ≥ 1.3–6× a sweep extra); not tested as an intervention | the estimate is conditional on staying in the band (A3b measures fixed-β relaxation directly) |
| V2a structured reference (level-coupled field scales), offline screen | to run (CPU) | — |
| V2b structured-reference bridge pilot | per V2a gate | — |
| Escalation options (NCMC, optimized paths, tempered transitions, re-estimation, coarse proposals) | recorded, not queued | — |
| **Phase 3c: review2 lines (2026-10-09)** | | |
| U0 bias hook (per-chain CV bias in fixed-β runs), MBAR, CV rule, toy tests | done (tests pass): `jax_pt` `bias=` (2026-10-13a; summary-weight CVs `cv_weights` 2026-10-14a), `jax_umbrella.py` (+ `quench_direction` with `strata` / `exclude`, `ratio_along`, `cv_support`), `tests/test_umbrella.py`, cell `u_umbrella_scan_cell.py` (+ `settle` stage, `SCAN = "U3"`) | — |
| U1 umbrella scan at the AGN front | **FAIL (hysteresis), confirmed by the corrected re-analysis (2026-10-13)**: persisting stationary gaps in log_hbeta, the broad Hβ ratio and dust_index (w1) and in dust_bump (w15); V (w15) is now 'not yet a reading'. **Hβ check** (`u1_hbeta_check_cell.py`): not a narrow/broad split, but a core trade-off between narrow-line amplitude (only Y/J/H, +18 to +35σ) and AGN disk plus stellar light (−16 to −40σ), with totals differing beyond σ (w1: g −10σ, H −8σ; set 1 fits the aperture better). The control window w8 also differs by 6–19σ with the opposite sign, and within-chain spread is 2.7–4.2σ: a slow, coupled shared–spatial direction, located in the core bands where M1 found the model misfit → **M9 (mock) is the next scene test** | **Full (200 settle + 500 kept):** along dust2[mid] the start-set profiles agree (3.61 vs 3.66, borderline), halves 2.65, overlap min 0.088, one well. Persisting stationary gaps in 3 of 16 windows, all in **shared** parameters: w1 log_hbeta_to_l5500 +1.38 → +1.37 (z 9.8) and log_lhbeta_broad_to_l5500 +0.83 → +1.14 (w2 broad −0.79 → −0.46), i.e. likely the narrow / broad Hβ split, which broadband photometry constrains only in total; w15 dust_bump +0.76 → +0.68 and V −977 → −1410 (≈ 18 nats tempered at β 0.018). Slowest summaries are shared or galaxy-wide: dust4 τ 108, logzsol ~105 (not assessable, n/τ < 5). **Reading (provisional):** a hidden slow coordinate in galaxy-wide AGN-line / dust-curve parameters, orthogonal to the dust2 level. The dust2 level itself shows one broad well with no start-set difference (review3: dust2 alone has not exposed a trustworthy two-well structure, and restraining it has not removed the hidden memory; the front is **not** classified as kinetic, since a barrier in a shared parameter or joint direction is not excluded); no weights are reported. The narrow / broad Hβ mechanism is to be checked against the predicted line contributions. Shared parameters get no collective slice moves (patterns cover spatial fields only); they move only through HMC. Earlier stages: slot 29 (β 0.0179), CV dust2[mid] (origin score 0.63; dust_index / dust2[core] tied at 0.62), 16 windows 0.67–2.07. Timing (15 sweeps after 5): 3.5 s/sweep for 32 chains, acceptance 0.82–0.95 at the pilot slot's step size (restraint costs no step size). Mean force near 0 over windows 2–9 (s ≈ 0.86–1.5), steep at both ends (window 0: −18; windows 13–15: +41 to +57 nats per unit s); 15 sweeps from the starts, so partly transient. κ raised in the 7 edge windows (frozen). Projected adapt ~8 min, full ~21 min more. First adapt try stopped at its 16-min budget in round 0: the warmup started from the band coordinates (no metric), 264 leapfrog and 29–46 s/sweep. Fixed: `fixed_temperature_start(keep_adaptation=True)` re-adapts from the slot's step size, metric and integration time (the umbrella default). **Adapt done** (50 sweeps, ~134 since the restraint): overlap min 0.071 (connected); one region; mean force: F falls to s ≈ 1.0, flat over 1.0–1.6, rises above 1.65. Its preliminary "FAIL" (12 windows; dust4, dust2[core], tage) is **not a hysteresis reading**: 10-sweep blocks against τ_int up to ~70 (dust4) underestimate the errors, and the chains had ~2 τ to relax. The analysis now uses autocorrelation-aware errors (pooled τ), marks summaries with n/τ < 5 as not assessable, requires a persisting gap (late ≥ 0.5 × early) and stationary chains (Geweke) before a fail. Full stage next (300 kept sweeps: dust4 n/τ ≈ 4, so likely not assessable → inconclusive at best; a longer run would be a separate decision) |
| U2 umbrella scan at β = 1, TNG galaxy | **closed at the cap (2026-10-13): INCONCLUSIVE, no hysteresis detected** | CV tau[outer] (τ_int fallback); start set 0 = multistart optima relaxed at β = 1, set 1 = pilot. Adapt: large start gaps at fixed tau[outer] (outer/mid tage ~−4.4, dust2 +1.6) that closed by the full stage. Full, extension and a pre-registered fresh 500-sweep validation: no within-window start disagreement in any (fresh: max \|z\| 3.19 vs 4.11), profiles and halves agree, one well. Fresh-run blockers: stationarity not testable for 3 summaries (τ 55–64; 500 < 10 τ, a shortfall of the pre-registration) and one Geweke flag (logmass[core] w15g0). Limits (review3): the multistart CV values began outside the window range; the CV missed the between-start coordinate. Details: `history.md` (U2) |
| A3f name-free slow direction (quench rule) | done (2026-10-14, `a3f_quench_direction_cell.py`, CPU) | **AGN** (A3b's 24 cold chains): between/within 149 (next 37), held out on the mock 152; carried by the logzsol levels +0.91, dust4 −0.87, dust1 +0.87, core AGN +0.82, logmass +0.75. Along the pilot's ladder its spread collapses at the front's boundary 28 \| 29 (10% quantile −5 → +59 within-chain sd), and the logzsol level goes from prior-like −0.9 through −1.13…−1.55 over slots 25–29. Replica switches along it per 1000 records: 50.5 below the front, 53 in it, 3.7 above. A second step at β 0.4–0.85 (bimodal +77 / +90). **TNG** (U2's restrained chains, window means removed): 0.3 in-sample, 0.1 held out, start sets equal, so nothing slow (a negative control). Caveats: the side-B fraction of the first AGN run counted only the far tail; the projection extrapolates poorly to hot states |
| U3 umbrella scan at β = 1 along A3f's direction, AGN host | **stopped after `settle` (2026-10-14): the CV alone does not convert the configurations** | Plan: 16 windows over CV 72–118 (spacing 3.05 within-chain sd), starts from A3b's cold states (pilot side: CV 75–78; U1 side: 76–114). Timing: 4.0 s/sweep, acceptance ~0.9; κ raised in 6 windows. The first adapt stalled: a pilot-side chain in transit ran 511–1023 leapfrog trees, at 56 s per sweep. **Settle** (200 restrained sweeps, pilot settings): windows 0–3 agree; in windows 4–9 and 11–14 the pilot-side chains are stationary at CV ≈ 78–83 under springs of 1.5–3.4 nats per unit, while the U1-side chains sit at the centres (hysteresis at a fixed CV). One conversion (window 10, within ~100 sweeps); window 15's stiffer spring pulled one halfway (≈ 105). **Second direction** (`u3_second_direction_cell.py`; CV excluded, windows as strata): 68 in-sample, 73 held out; carried by the logmass levels +0.97–0.98 and dust1 +0.92 (dust_bump −0.70, core AGN +0.70, dust4 −0.67). Start sets differ by 7–18 within-chain sd in windows 4–15 and agree in 0–3; the converted chain in window 10 still differs by 18. This is F0's uniform-logmass stuck mode. **Scope:** a 1-D bias along this CV cannot convert the configurations (at these κ, 200 sweeps); adapt / full not run. Next: U4, the 2-D pull test (the line profile was dropped, plan change 41) |
| B1 frozen CV-bias ladder at β = 1 | after U1/U2 show conditional exploration; toys first (incl. a missed slow coordinate) | — |
| M9 AGN mock without misspecification | to run (GPU, 1–2 h, after U1) | — |
| T0 reduced-size testbed | development tool, when B1 needs scene screens | — |
| Reflective HMC in θ; multigrid slice patterns | later local screens (after cheaper ones) | — |
| Explore-then-weight | recorded as a separate workflow, not the default | — |
| **Phase 4: evaluation and production** | | |
| E1–E4 | to run | — |
| E5 production | to run | — |

## Phase 1: compensated collective moves (2026-10-06/07)

**Question:**
- Do collective moves with state-dependent compensation move the slow
  galaxy-wide modes faster, per wall time, than HMC plus slice moves?
- A driver (a shared parameter, or a field level) moves; each pixel's
  followers shift to cancel the change in its model fluxes at the current
  state.
- The maps are summarised under "Reference" below.

**F0. Existing data (AGN host).** Done.
- The high-dust1 basin is metastable at β = 1 for ≥ 80 min, about 35 nats
  below.
- Basin occupancies are not at equilibrium: log-odds rise 5.0, against 13.4
  from the V gap.
- The stuck mode is a uniform +0.65–0.71 dex logmass shift at every flux
  level.

**F1. Local cost along the move (AGN host).** Done; go.
- Compensated directions cost far less than frozen ones:
  - dust4 −9…−14 (B tangent) against −960…−1740 frozen;
  - tage −41 (A) against −1707.
- Reach stays under 1 slot sd.
- Decision: drop smoothed shifts; keep per-pixel compensation.
- The TNG F1 was folded into the TNG F2 battery.

**F2. Orbit profiles, maps A and B.** Done on both images.
- **Map A:**
  - Exact (inverse error 5e-7), about 6 ms per orbit point.
  - Decision: pinning weights βW/(βW + q_prior) for followers pinned by a
    prior. The radial AGN prior had cost hundreds of nats.
- **Map B:**
  - The first run failed: about 1% of the pixels were ill-conditioned.
  - Damped features (φ = P log f + Λc) and a stability screen fixed it. The
    error contract passes: AGN log-det error ~2e-4 per link; TNG ≤ 1e-3,
    except pixel ×0.05 at −1.9e-3, an adoption check.
  - 0.02–0.1 s per link.
  - On colour drivers B beats A 4–25×: dust4 −12 against A −185 and frozen
    −2232.
  - Useful reach is about ±0.5–1 slot sd.
- **Decisions:**
  - Drop the border: it failed nearly everywhere and added nothing where it
    ran.
  - Level damping by default; the damping is a per-driver setting chosen by
    the #24 rule.
- **Slow direction on the AGN host at β ≈ 0.45** (logmass level, dust1):
  B-only chains make no accepted progress.
  - The level drivers' roots sit within float32 resolution of other
    followers' bounds.
  - One AGN-core pixel (S/N ≤ 0.2) has no reachable root.
- **Deferred:**
  - edge-coordinate drivers (only a cleanup);
  - the corrected bound penalty (Astra's quartic R(z));
  - follower screening for unreliable pixels.
- **TNG galaxy:** no link failures. Summaries at β = 1 and 0.1 decorrelate
  within ≤ 5 sweeps.

**P0. TNG plain-swap pilot.** Done.
- 172 replicas (capped), Λ 50.7, 1228 production sweeps at 22 s.
- 0 round trips, 0 tours.
- β = 1 bulk ESS: min 176 / median 240.
- The AGN pilot for comparison: 80 replicas, Λ 23.6, 3442 sweeps at 9 s,
  0 round trips.

**Execution-only speedups.** Done.
- **Implemented (revision 2026-10-07a; 2026-10-07b adds the `extra_move`
  hook):**
  - fused V and summaries;
  - slice density carried between lines;
  - slice tables once per sweep;
  - fast-length batched PSF FFT;
  - B builds with and without the border;
  - the single-loop window.
- **Measured** against 72dd05b over 20 sweeps from each pilot checkpoint:

  | image | old s/sweep | new s/sweep | speedup | identical swap decisions |
  |---|---|---|---|---|
  | AGN host | 9.24 | 5.23 | 1.77× | all 20 sweeps |
  | TNG galaxy | 21.97 | 19.40 | 1.13× | first 10 sweeps |

- **Not built:** #3, #6, #10–13, #16–19. Each waits for the S3 profile,
  with the gate f·(1 − 1/s) ≥ 0.05.

## Phase 2: ladder diagnosis (2026-10-07)

**L1. Ladder profile.** Done (`ladder_profile_cell.py`,
`ladder_profile2_cell.py`).
- **Method:**
  - Relaxation is measured along each replica's own path (identity
    records), with V and the summaries standardized per slot.
  - **Memory test:** at each slot, the mean of the replicas whose last end
    was the reference minus the mean of those whose last end was β = 1.
  - **Yardstick:** the same ladder simulated with independent swaps.
- **AGN host:**
  - 0 tours against 36.5 ideal; passages 7–14× below ideal at β
    0.006–0.024.
  - V relaxes within 10 sweeps there, but the summaries do not
    (zS@10 ≈ 0.2).
  - Memory at slots 30–34: V −1.0 sd; dust4 −1.5, log_hbeta_to_l5500
    +1.1, logzsol[outer] +0.8.
  - **Reading:** a relaxation-limited transition carried by galaxy-wide
    coordinates. The cold quarter (β ≥ 0.32) is also slow.
- **TNG galaxy:**
  - Ideal swaps also give 0 tours in 1228 sweeps; the pilot reaches
    0.5–0.75 of ideal passages, evenly along the ladder.
  - One replica's round trip takes ~25.6k sweeps (157 h).

**L2. Ideal-swap budget** (6 h production; `ladder_budget_cell.py`). Done.
- **AGN host:** 20 tours at N 80; 34 at N 48 (rejection 0.5).
  - Astra, with the measured 5.23 s/sweep: 46 at N 80, 63 at N 48.
- **TNG galaxy:** 0 tours at Λ 50.7 for every N; 12–22 at Λ/2; 48–66 at
  Λ/3.
  - Astra: with a fixed-prior leg, Λ/2 → 4 and Λ/3 → 12.
- **Decision (user + Astra):**
  - The AGN host needs better local relaxation; the TNG galaxy needs a
    shorter path.
  - Open #26's gate now.
  - #22 is a cheap comparison arm.
  - Λ is a property of the tempering path, so better local moves cannot
    rescue the TNG galaxy.

**S1. Repeatability.** Done.
- **The problem:** a second call in the same session differs from the first
  from sweep 0 on the AGN host (V up to 11), with the same pattern in both
  revisions. On the TNG galaxy, the calls diverge gradually after 7–12
  sweeps.
- **Diagnostic** (`repeat_diag_cell.py`): V of the 80 checkpoint states is
  bitwise identical under four freshly built targets, with sweeps run in
  between, and equal to the checkpoint's stored V.
  - The target is stable; no hidden state reaches the likelihood.
- **Leading explanation:**
  - Executables compiled separately round differently.
  - Discrete decisions (slice stepping-out and shrinkage, MH accept, HMC
    accept) turn rounding into different outcomes within one sweep.
  - The AGN host has the larger slice share.
- **Kernel check (confirmed):** batch leapfrog counts are identical between
  the calls. At sweep 0 the median |dV| is 1e-3, and only 7 of 80 replicas
  differ by more than 0.01 (max 11).
- **Decision:** acceptable. Exact resume stays a hard requirement within
  one compiled session (the toy tests); across sessions it holds to float32
  rounding, and trajectories may then diverge.

## Phase 3: two lines of work, plus an NRST feasibility check (2026-10-07/08)

Order (as of 2026-10-09):
- **Done:** A1, the N1/N2 offline checks (AGN host rerun on the new pilot),
  D0–D0d, V0c (TNG galaxy; #26 with the diagonal q stopped), the AGN core
  checks (M1–M8b), R0b, S3a and the new AGN pilot.
- **Now:** N3 (CPU tests, then N3a → N3b → N3c on the GPU, one job at a
  time).
- **Then:** Phase 3b (A3b on the GPU; V2a on the CPU), and E2a by its gate.
- D1 and P1 are folded into V2a and A3a.

**A1. Compensated moves at the AGN bottleneck.** Done (details:
`history.md` §3.9).
- **Outcome:** the origin difference relaxes in ~10³ sweeps at fixed β in
  every arm, the base included. A and B are not clearly faster per second
  (within the between-arm noise). The entries along the slowest summaries
  were rarely accepted (dust4 0.06; field levels 0.00), so the limit is
  acceptance, not reach: A1b's condition does not hold.
- **Decision (gate):** drop compensated moves for the bottleneck; A2 and
  A1b cancelled. The AGN host's line goes to the reference work (V0c/D0/V1)
  and the driver question (N1/N3).
- **Scope (agreed with Astra):** "no clear additional relaxation gain at
  the β ≈ 0.02 bottleneck in this screen", not a rejection of collective
  moves.
  - The collective slice moves (2.1× and 2.7× median ESS/h, +7–18% cost)
    are in the baseline sweep (HMC + slices + low-rank metric) and stay.
  - Type-A compensation's per-move gains (F1: e.g. tage at β = 1, −1707 →
    −41 nats per sd) remain valid; broader ESS benefits are unestablished.
    Whether A or B enters the production sweep is E2a's question.
- **Chains** (exchange off):
  - fixed-temperature chains at the 5 slots around the pilot's passage
    minimum, found automatically;
  - 12 chains started from reference-origin states and 12 from
    β = 1-origin states.
- **Arms**, each 20 min, compared at matched sweep seconds:
  - HMC + slices (the base);
  - plus map A (window L 5);
  - plus map B (unbordered, level damping, window L 3, Newton 3 + chord 2).
- **Menu** from the model, uniform: every shared parameter, 2 rotated
  directions, every field level. Settings fitted at the bottleneck's β.
- **Measured:**
  - how fast the difference between the two origin groups disappears in V
    and in the 5 summaries that differ most at the start;
  - the noise floor ~0.41 sd;
  - chains moved per sweep, by menu entry.
- **Code:** the `extra_move` hook in `replica_exchange` (revision
  2026-10-07b). It is generic, re-observes moved replicas and records
  per-sweep info. Test: `test_extra_move_keeps_the_posterior_and_resumes_exactly`.
- **Gate:**
  - An arm removes the difference clearly faster per second than the base
    → A2 with that arm.
  - An arm's moves are accepted but their reach limits relaxation → A1b
    (lifted moves, below) before A2.
  - Neither does → drop compensated moves for the bottleneck. The AGN
    host's line then also goes to the reference work (V0/V1).

**V0. #26 design: stabilized variational reference.** Revision 2 written
after Astra's review (`todo/v0_variational_reference.md`).
- **Construction:**
  - one joined ladder, prior end → target → q end, with one shared target
    slot;
  - per-slot coefficients over the stored (log r, log q, log π̃), which
    keeps the omitted-prior reference case;
  - q in the frozen β = 1 band's u, with J taken from the transform.
- **Family:** Gaussian, starting from a strongly shrunk diagonal. Low rank
  only if it reproduces on independent blocks (D0c: it does not); t, or a
  scale mixture with one scale per field (D0c's shared scale), only as a
  measured alternative.
- **Fitting:** damped refits over retained settled blocks; keep the last
  validated reference; frozen for production.
- **Allocation:** restart rates add per leg, and the prior leg's cost is
  elapsed time. Use measured rejections and costs. 30 prior arrivals per
  run as a provisional benchmark, met with high probability; otherwise
  exploration is reported as unresolved.
- **Budget** (`v0_budget_cell.py`, done):
  - AGN host: a prior leg at rejection ~0.5 keeps ~41–47 prior arrivals,
    and q adds 42–280 arrivals for Λ_var 20–5.
  - TNG galaxy: 0 prior arrivals in 6 h at any allocation.
  - Λ_var decides how much q helps.
- **Open:**
  - question 7: the TNG insurance leg (prior, a broad fixed Gaussian, or a
    chain of both);
  - question 8: the V0b thresholds.

**V0b. Offline Λ_var screen.** Done on the AGN host (`v0b_lambda_screen_cell.py`).
- **Inconclusive:** the reweighting weights collapse in both directions
  (shrunk diagonal: sd(W) 1425 under q, 246 under the posterior). Only the
  endpoint integrands are known: λ(0) 735, λ(1) 137.
- **The β = 1 states are far from N(0, I) in band-1 u** (mean |u| 1.57,
  mean var 7.1). The shrunk-diagonal fit beats N(0, I) by ~9e4 nats in
  held-out log q.
- **Per the gate:** bridge pilots (V0c). The TNG run of V0b is optional.

**V0c. The variational leg alone.** Done on the TNG galaxy and not run on
the AGN host. The gate stopped #26 with the diagonal q; an attempt on the
AGN host on 2026-10-09 ran out of GPU memory, in a kernel that still held
the pilot's targets. Original setup: 60 min on the AGN host, 90 min on the
TNG galaxy, resumable (`v0c_function_cell.py`). The first attempt ran out of GPU memory at the 1024 reference draws
(one vmapped call through the band-1 transform, ~44 GB); revision
2026-10-08a maps them in chunks of 32.
- **What it now tests:** the diagonal q misses a shared per-field scale
  (D0b, D0c). That costs a few units of Λ along the leg even though λ(1)
  is large (the mismatch decays once 1 − β exceeds 1/r), so the diagonal
  q's measured Λ_var decides #26.
- **Run:** NRPT from the fitted diagonal q to the posterior with the
  existing driver, `reference={"gaussian_u": (mu, var)}` (revision
  2026-10-07c). This uses the omitted-prior mechanism with R = log q −
  log p, with the β = 1 band only.
- **Measures:** the adaptive warmup measures Λ_var directly; a bounded run.
  Saves `v0c_qleg_{tag}.pkl` and `v0c_summary_{tag}.pkl`.
- **Sanity check:** the β = 1 summaries against the pilot's.
- **Outcome (TNG galaxy, 90 min, stopped in warmup round 3):** q fitted on
  118 β = 1 states. The warmup's Λ followed the prior path round by round:
  16 → 38 → 88 → 155 replicas, Λ 10.8 → 26.0 → 46.1 (prior path 9.8 →
  25.4 → 41.2 → 44.5 → 50.9, final 51.3). The diagonal q leg is no
  shorter than the prior path; the Gaussian-model estimates from D0/D0c
  (Λ_var ~12–15) were far too optimistic, so the non-Gaussian structure
  (D0d's level-dependent field spread at the bounds) dominates.
- **Decision (gate):** comparable → stop #26 with this q family. The AGN
  host's V0c is not needed (the gate requires both images). The one
  untested family, a q whose field scales follow the field level (D0d),
  goes to `ideas.md`; V1 is not started.
- **Gate:**
  - Λ_var clearly below the prior path's on both images → V1.
  - Comparable → stop #26, after reading D0 and D1: inflation chosen by D0
    is screened once if D0 says variances are too narrow; a pooled marginal
    transformation under the Gaussian is screened once if D1 says
    reproducible marginal shape dominates.

**D0. q calibration on held-out β = 1 blocks** (review 1's follow-up; GPU
kernel for the transform, ~1 min per image, `d0_q_calibration_cell.py`).
Done.
- **Outcome:** q is calibrated coordinate by coordinate on both images.
  - AGN host: held-out E[z²] 1.06, variance ratio median 1.01 (1% above
    2), debiased offsets ~0.07 sd in every group. Predicted λ(1) 9
    (variance 8, offsets 5) against V0b's measured 137; whole-leg Λ_var
    in the independent model 5.1.
  - TNG galaxy: E[z²] 1.16, median ratio 1.04; λ(1) 23, Λ_var 12.4
    (prior path 50.7); dust2 carries the largest offsets (−0.13).
  - Per-group inflation chosen on two quarters gains nothing on the other
    two. None of the reviewer's three causes (narrow variances, offsets)
    explains the AGN host's 137, so the remainder is dependence between
    coordinates or non-Gaussian shape, which a diagonal q cannot see → D0b.
  - No drift between training and held-out blocks.
- **Why:** on the AGN host, V0b's λ_var(1) = 137 at the target end is ~20×
  the prior path's λ(1) ≈ 6, so the q leg is steep where the prior path is
  flat. What it costs over the whole leg depends on the cause: variances
  too small by r ≈ 4 in ~10⁴ coordinates gives Λ_var ≈ 60, by r ≈ 30 in
  ~140 coordinates ≈ 16, mean offsets alone ≈ 137 (they never decay along
  the leg).
- **Method:** q refitted exactly as in V0c; on the held-out 40%,
  z = (u − μ)/√v per coordinate: offset and variance ratio, debiased by
  products across time quarters, grouped by parameter and by posterior sd
  over prior scale. λ(1) split into variance and offset parts; the whole
  leg's Λ_var in an independent-Gaussian model; per-group variance
  inflation chosen on two quarters and evaluated on the other two.
- **Reading:**
  - broad offsets, or E[z²] > 1 everywhere: q fitted to a slowly mixing
    chain is too narrow or offset along the slow modes (a circularity).
    Screen the inflated q once before stopping #26 on the AGN host;
  - excess in a few groups: those coordinates need more structure in q;
  - neither: marginal shape (D1).
- Held-out blocks come from the same chain: they show drift, not
  directions the chain never explored. The TNG galaxy mixes fast at β = 1,
  so its calibration should look better; V0c may give different verdicts
  on the two images.

**D0b. Dependence between coordinates** (GPU kernel for the transform,
~1 min per image, `d0b_dependence_cell.py`). Done.
- **Method:** z = empirically standardized band-1 u at β = 1. The excess
  Var(Σz²) − ΣVar(zᵢ²) equals 2Σ_{i≠j}ρᵢⱼ² for Gaussian u, and a diagonal
  q with matched marginals then has Var(log π − log q) = ¼ × excess at
  β = 1 (checked on a synthetic Gaussian). Split by scale (within a pixel,
  2×2 … 16×16 pixel patches, all) and by parameter pair within a pixel;
  block bootstrap; marginal kurtosis as a side check.
- **Reading:** if dependence gives λ(1) near 137, the q family needs it:
  - within a pixel → per-pixel full covariance blocks (shrunk);
  - PSF/GMRF scale → a sparse-precision (GMRF-structured) q;
  - global → low rank plus diagonal (already allowed if it reproduces).

  The family follows from the measured scale by the same rule on both
  images. If dependence does not explain it, marginal shape (D1) is next.
- **Outcome** (numbers: `history.md` §3.9): the dependence is image-wide.
  - Var(Σz²) is 22× (AGN host) and 3.8× (TNG galaxy) the independent value.
    Under a Gaussian reading it implies λ(1) ≈ 370 / 160; V0b measured 137
    on the AGN host, so it is not all linear-Gaussian.
  - None within a pixel (mass_chol handles that); 23% / 50% within 16×16
    pixel patches; the rest image-wide.
  - Carried by one parameter across pixels: logzsol (0.66) and dust2
    (0.36) on the AGN host; logzsol (0.79) and tau (0.43) on the TNG galaxy.
  - Marginals heavy-tailed: Var(z²)/2 median 1.86 / 1.52 (1 for Gaussian).
  - Two readings remain: a few image-wide linear modes (a low-rank q fixes
    them) or a shared scale (pixels' spread varying together, which no
    Gaussian q fixes) → D0c.

**D0c. Linear modes or shared scale** (GPU kernel for the transform, ~1 min
per image, `d0c_modes_cell.py`). Done.
- **Outcome: a shared scale, not low-rank linear structure.**
  - The PCA modes from one third (variances 128–161 AGN, 452–576 TNG) are
    sample noise from n ≪ d: on the held-out thirds they have variance
    2–8, and removing up to 50 of them leaves the linear dependence
    unchanged (0.95–1.06). A low-rank q fails V0's reproducibility rule.
  - Linear Σρ² is 2% (AGN host) and 27% (TNG galaxy) of the excess. As a
    Gaussian it would give λ(1) 54 / 88 and whole-leg Λ ≈ 2–3.
  - The rest is a shared scale: the spread of one parameter's z over all
    pixels rises and falls together. Var(mean z²) relative to independence:
    logzsol 36, dust2 27, logmass 4 (AGN host); logzsol 11, tau 6, tage 5,
    dust2 2 (TNG galaxy). It is uncorrelated with the mode amplitudes.
- **Consequence for #26:** a shared scale acts like a few one-dimensional
  variables (one per affected field) along which π is much broader than
  the diagonal q (e.g. logzsol: sd of mean z² 0.13 vs 0.022). Each costs
  roughly ln r/√(2π) ≈ 1–1.5 units of Λ over the leg, although λ(1) is
  large. So the diagonal q's Λ_var may still be well below the prior
  path's (rough expectation ~10 AGN, ~15–20 TNG vs 23.6 / 50.7). V0c
  measures it directly and is now the deciding run. If Λ_var is not small,
  the next q adds one random scale per field (a scale mixture), not low
  rank.
- Modes by PCA on the first third of the β = 1 states, checked on the
  other two: held-out mode variances and loadings; linear Σρ² by a cross
  product of independent thirds (checked on a synthetic low-rank Gaussian),
  before and after removing k = 1…50 modes; the residual's shared scale per
  parameter; whole-leg Λ in a Gaussian eigen-model for the diagonal q and
  for a q matching the modes.
- **Reading:** linear Σρ² ≈ half the excess, removed by a few reproducible
  modes → a low-rank + diagonal q (V0's allowed family). Excess left after
  the modes, or a large shared scale → not a Gaussian-family problem; D1
  and the t / scale-mixture alternative.

**M1. Where the misfit and the bottleneck live** (the user's question:
is the AGN host's difficulty a model shortfall at the quasar pixels?).
GPU kernel, ~5 min per image, `m1_misfit_map_cell.py`. Done (and rerun on native-scale data).
- **Known so far:** map B's solver failed at one AGN-core model pixel
  (32,27); curvature transport failed through 2 core pixels whose data
  curvature exceeds the prior's; several slow summaries are [core]
  summaries or AGN-line shared parameters. Whether the β ≈ 0.02 bottleneck
  and the β = 1 dependence come from the core has not been measured.
- **Measures:** per band, χ² per pixel at stored β = 1 states (the
  worst pixels' share, and which pixels carry the fluctuation of V); at
  the bottleneck slots, the per-pixel χ² difference between
  reference-origin and β = 1-origin states.
- **Reading:**
  - Both concentrated in a few core pixels with χ² far above their
    count → a model shortfall there drives the hard geometry. The remedy is
    a model decision (the user's): for example an error floor or a more
    flexible AGN component at the core, keeping the spatial AGN amplitude
    and RadialAGNPrior. The sampler is not tuned to that pixel, and
    evaluations also report summaries away from the core.
  - Spread over the image → the sampler work stands as planned.

**D0d. What moves the shared scale** (`d0d_shared_scale_cell.py`, run in
the D0c kernel; seconds). Done.
- Per field: the autocorrelation time, trend and halves of
  s_t = mean z²; its correlation with every shared parameter, each field's
  level and the fraction of pixels within 5% of a prior bound.
- **TNG galaxy (done):** posterior structure, not drift. Each field's
  shared scale follows its own level and pile-up at a prior bound:
  logzsol level −0.88 / at bound +0.80; tau −0.82 / +0.79; dust2 at bound
  +0.73, level −0.63; tage level +0.68. τ_int 1–3 kept states, halves
  equal. When a field's level nears a bound, many pixels crowd it and
  their spread in the sampler's bijection coordinate grows together. A
  diagonal q in u cannot follow that; if V0c's Λ_var is not small, the
  next q ties each field's scale to its level (or is built in θ, where the
  bound is natural; D1).
- **AGN host (done, on the resampled data):** the same structure, stronger:
  logzsol at bound +0.94, level −0.91; dust2 level −0.94, at bound +0.93,
  and with the shared dust parameters (dust_index −0.81, dust4 +0.67);
  logmass weaker (level −0.67); the AGN amplitude has none. τ_int 1–4,
  halves equal. It comes from the bounded priors and their bijections, not
  from the noise model, so it should survive the data change.
- **Both images:** the dependence a diagonal q misses is the bounded
  fields' level-dependent spread. It is a general property of the
  parameterization; the scientific priors stay as they are.
- **Reading:** a long autocorrelation or a trend → slow drift of the
  β = 1 chain (a mixing problem, which feeds E2a). Tied to a shared
  parameter, a level or bound pile-up → posterior structure (q needs the
  scale; bound pile-up also points to D1).

- **Outcome (M1, numbers in `history.md` §3.9):**
  - **The quasar core is misfit, in the Euclid bands.** At β = 1 the worst
    pixel in H has χ² 117 (obs pixel (32,31)); the worst 9 pixels hold 40%
    of H's χ² and 36% of J's; VIS's worst pixels have χ² 23–25. The pixel
    the user named, (row, col) = (32,30), has χ² 42 in H and 39 in J. These
    pixels also carry ~35% of the fluctuation of the Euclid χ² (of V).
  - **The bottleneck is not in the core.** At slots 34–36 (β
    0.024–0.028) the two origin groups differ mostly in VIS (χ² +325,
    against −54 Y, −42 z, ±5 H/J). The 9 largest pixels hold only 18% of
    it, just off the core (rows 33–36, cols 32–36). Fixing the core alone
    would not obviously remove it.
  - **The AGN host's noise model looks wrong.** χ² per pixel at posterior
    states is 0.07–0.10 in DECam, 0.08–0.45 in Euclid (0.16 overall),
    where ~1 is expected. All eight bands share one 3758-pixel grid, so
    some may have been resampled (smoothed, correlated noise). → M2.
  - **TNG galaxy:** no core issue; Roman f106–f184 (17×17) are worst at
    the image corners (χ² 7–12): an edge effect to check (footprint, PSF
    wings). Castor bands are also low (0.17–0.38 per pixel).

**M2. Noise-model check** (`m2_noise_check_cell.py`, in the M1 kernel;
seconds). Done on the AGN host.
- Per band: the error floor and the fraction of pixels it dominates; χ²
  per pixel by S/N class; neighbour correlation of the standardized
  residuals.
- **Reading:** low χ² only at high S/N → the floor; low at every S/N with
  uncorrelated residuals → σ maps too large; low with correlated residuals
  → resampled images. Either of the last two changes the AGN posterior
  (a σ off by ~2.5× changes χ² ~6×), so long AGN-host runs wait for the
  user's decision. The data and noise model are the user's call; spaSED
  can take each band at its native scale.

- **Outcome (M2, AGN host):** the images were resampled onto one 64×64
  grid. Standardized residuals of neighbouring pixels correlate 0.85–0.90
  in DECam and 0.57–0.71 in Euclid Y/J/H (0.22 in VIS); χ² per pixel is
  0.05–0.07 at S/N < 1 in those bands; the 2% floor dominates no pixel.
  - The independent-Gaussian likelihood then miscounts information: each
    native DECam pixel (0.263″) or Euclid NIR pixel (0.3″) appears as
    several correlated grid pixels, while the per-pixel σ does not match
    the smoothed noise. The AGN posterior sampled so far (pilot, A1, N2,
    D0–D0c, M1) is that of this likelihood.
  - The core χ² in H/J (79 per pixel at S/N 30–100) is inflated by the
    same overcounting; re-assess it on native data.
  - **Decision (user, 2026-10-08):** native-scale images will take time.
    Meanwhile keep this in mind when reading AGN-host diagnostics, and
    correct the likelihood per band (M3). Native images, with their σ maps
    and PSFs, replace the resampled ones when available.
  - The PSFs of the resampled bands should include the interpolation
    kernel; if they are native PSFs on the fine grid, a point source leaves
    residuals at the core exactly in the resampled bands (Y/J/H, DECam),
    one possible part of M1's core misfit. To check with how the PSFs were
    made.

**M3. Per-band correlated-noise factor** (AGN host; in the M1 kernel,
~1 min, `m3_noise_factor_cell.py`). Done.
- Per band, from residuals against the posterior-mean model in faint
  pixels: the noise variance per pixel v (in σ_map²) and the correlation
  area A; f = v·A is the standard correlated-noise correction (σ_eff² =
  f σ_map² gets native-scale information right in an independent-pixel
  likelihood). Checked on synthetic bilinear-resampled noise: the
  variance of a block mean is predicted within 9%. Residual-based v can
  be slightly low if the model absorbs some noise.
- **Use 1 (reinterpretation, no new run):** if f is similar across the
  bands that carry V, the corrected posterior is the pilot's tempered
  target at β* ≈ 1/f. Then the corrected path's Λ is the pilot's Λ from 0
  to β*, and the bottleneck (β 0.017–0.028) sits at corrected β = 0.02 f.
  All AGN-host diagnostics are read on that scale.
- **Use 2 (interim correction):** uncertainty × √f per band in the AGN
  setup. That changes the posterior, so it needs a new AGN pilot (a
  multi-hour job; ask first). It does not recover structure below the
  native pixel.
- f < 1 for a band means its current S/N is too low, not too high: the
  correction is per band, not a blanket S/N decrease.

**R0. Downscale the resampled AGN bands to their native scales** (the
user's suggestion; `r0_downscale_cell.py`, CPU-cheap in the M1/M3
kernel). Done (R0b: σ from M3; `agn_native_obs.pkl`). Preferred over M3's σ factors on the fine grid.
- DECam (0.2637″) and Euclid Y/J/H (0.3″) are area-summed with spaSED's
  exact overlap onto native grids; VIS stays. The native grid's phase is
  found from the data (the 4 × 4 sub-pixel offset with the least
  correlated residual noise). σ is the summed variance map calibrated so
  faint-pixel residuals give v·A = 1. Edge pixels use partial overlap
  (data and model alike); pixels touching masked ones are masked. The
  PSF is the fine-grid one passed at the model scale (nothing
  re-interpolated). Output: `agn_native_obs.pkl`, a new obs_list.
- Checked on synthetic bilinear-resampled noise: phase found within ~0.1
  native pixel. A short residual correlation remains (A ≈ 3–4, mostly
  adjacent native pixels), absorbed by the σ calibration. It removes the
  fake sub-native structure and the pixel overcounting, which σ factors
  alone cannot.
- Caveat: interpolation also broadens the effective PSF slightly (by the
  interpolation kernel); if core residuals remain on native-scale data,
  that is a candidate.
- **Then:** a new AGN pilot on these observations (multi-hour; ask
  first), and the AGN-host comparisons are redone on it. Existing AGN
  diagnostics are read with M3's factors until then.
- **Outcome (M3, R0):**
  - M3: f = v·A per band is 1.46, 1.51, 1.26, 1.09 (DECam g, r, i, z;
    σ × 1.05–1.23) and 0.82, 0.83, 0.55, 0.82 (VIS, Y, J, H; σ ×
    0.74–0.91). The overcounting and the oversized σ maps nearly cancel,
    so the information level is about right. The corrected target is
    close to the pilot's at β* ≈ 1.24 (V-weighted), just past the
    ladder's end; the bottleneck maps to β ≈ 0.014–0.023. The AGN
    diagnostics so far stand approximately; what the resampling adds is
    fake sub-native structure and correlated noise.
  - R0: DECam 64² → 26² at 0.2637″, Euclid Y/J/H 64² → 23² at 0.3″; VIS
    kept. Residual correlation area 2.8–3.9 for DECam and Y, as expected.
    R0's own σ factors match M3's √f within 7% for DECam and Y (area
    summing conserves information), but not for H (0.33 vs 0.91) and J
    (0.50 vs 0.74), where only 125–182 faint native pixels remain and the
    minimum-A phase choice biases A low. R0b uses M3's √f for every band.
- **M1 on the R0b observations** (evaluated at the old pilot's β = 1
  states, so indicative):
  - Away from the core the downscaled bands look like noise: χ² per pixel
    0.24–0.30 in DECam g/r/i, as expected for A ≈ 3–4 (≈ 1/A).
  - **The core misfit survives at native scale:** H worst pixel χ² 46,
    J 34, 30, 25; the worst 9 pixels hold 40% of each band's χ²; DECam z
    has χ² 9–10 at the core. It is not a resampling artefact.
  - **The bottleneck is a trade-off across bands:** reference-origin
    states fit the VIS inner region worse (χ² +325, spread, 18% in 9
    pixels) and the NIR/z core better (Y −61 with 55% in 9 core pixels, z
    −36 with 45%, J −36, H −31). Two configurations each fit one band
    group better: the signature of a model shortfall at the core, so the
    user's hypothesis holds for the AGN host's bottleneck after all.
- **Next:** M4 (PSF or SED at the core); the model change is the user's
  decision. The new AGN pilot runs on the R0b observations after the TNG
  GPU tests.

**M4. PSF or SED at the AGN core** (CPU, `m4_core_profile_cell.py`, in
the M1-native kernel). Done.
- Mean standardized residual in rings around each band's model peak, and
  a dipole across the centre. Same sign in the centre and first rings →
  the AGN flux or SED in that band; opposite signs → PSF width mismatch
  (resampled bands also carry the interpolation kernel); dipole →
  centring.

- **Outcome (M4, at the old pilot's β = 1 states on native-scale data):**
  mean standardized residual at the core (r = 0, 1, 2 native pixels):
  g −0.31/−0.22/−0.47, r −0.36/−0.13/−0.31, i +0.96/+1.20/+0.53, z
  +2.88/+2.49/+1.73, VIS +0.49/−0.49/−0.69, Y +2.15/+0.32/+1.11, J
  +5.41/−3.17/−1.07, H +3.70/+1.10/−0.14.
  - Mostly the same sign over the PSF core → the AGN spectrum at the core
    is too blue in the model: too bright in g/r, too faint from i to H.
    J alone has the PSF-mismatch sign pattern (sharper data).
  - Dipoles (Y +10/+9, J +7/+8, H −8/−6) are ≲ 2σ given the correlated
    noise: at most a hint of sub-pixel misregistration between the NIR
    bands.
  - If z ≈ 2.2 (inferred from the fit's rest-frame grid, 1083–7003 Å; to
    confirm), i/z/Y cover rest 2200–3800 Å (Fe II UV, Mg II, Balmer
    continuum: the small blue bump), J rest 3650–4750 Å, H 4750–6300 Å
    (Hβ, [OIII]); g/r cover Lyα–C III].
  - **Candidates (the user's decision; spatial AGN amplitude and
    RadialAGNPrior kept):** AGNBalmerContinuum + AGNFeII if absent; a
    free AGN continuum slope (`agn_alpha_nu` or broken slopes); a free
    `dust4_index` (AGN reddening curve); the narrow-line template's fixed
    ratios (narrow lines are unattenuated by default).

- **Model detail (user's sm):** AGNDisk (Temple+21 3-piece continuum,
  fixed shape), AGNLines (Richardson+14 narrow, unattenuated), AGNBroadLines
  (Vanden Berk+01 composite); no Balmer continuum or Fe II; `dust4_index`
  fixed. All broad lines share one amplitude with fixed ratios, so at
  z ≈ 2.2 brightening Hβ (H) and Hγ/Hδ (J) also brightens Lyα and C IV (g)
  and C III] (r), where the data want less. This tie is a third candidate
  next to the Balmer continuum and Fe II: an extra amplitude for the broad
  Balmer and He I lines only (one shared parameter; physically, Balmer
  lines vary relative to the UV lines between quasars).

**M5. One-component check** (CPU, `m5_agn_component_check_cell.py`). Done. Each candidate is built into a variant model with its parameter
fixed (θ unchanged); its images are linear in the amplitude, so the best
non-negative amplitude and the χ² drop per band follow per stored state.
First order (other parameters held at the old states): a lower bound on
the gain. Picks the one component to free before the new AGN pilot.

- **Outcome (M5, M5b, M6):** at first order, neither an added component
  nor re-weighted line groups fix the core. Balmer continuum: +8 χ² (i, z
  want it, VIS vetoes). Extra broad Balmer lines: H wants +1.1×, J −2.6×,
  net 0. All seven line groups jointly: +68 of ~3300 (broad lines carry
  1.6–8σ of flux in total; the reddened BLR hardly shows).
- **Reference model (arXiv:2601.17416, the same heavily reddened
  quasars):** qsogen (Temple+21): the same 3-piece continuum as AGNDisk's
  `temple21`; empirical UV–optical line templates scaled by `emline_type`
  (Baldwin effect; fixed from measured Hα EWs); a Grandi Balmer continuum;
  E(B−V) free (0.48–1.74, mean ~0.9) with the quasar extinction law of
  Temple+21 §2.6 (SMC-like at ≳ 1700 Å, greyer below, no 2175 Å bump); a
  1240 K hot-dust blackbody (beyond these bands at z ≈ 2.2); a scattered
  fraction F_UV of the quasar light for the rest-UV excess (kept when it
  gives ≥ 50% of the bluest band and Δχ² > 6.63); a host template only at
  z < 1.5. Fit range 1000 Å–3 μm rest.
- **Remaining candidate: the AGN reddening curve.** Ours: power law
  λ^−0.8 (fixed `dust4_index`) on top of the host's salim18 `dust2`. At
  E(B−V) ~ 0.9 a curve that grey cannot suppress the rest UV (g, r, VIS)
  enough relative to the optical (i–H): the M4 pattern.

**M7. AGN reddening curve and scattered light** (CPU, ~20 min,
`m7_agn_reddening_cell.py`). Done. Per stored state, refits dust4 and a
uniform shift of the AGN map for: the current power law; a steeper power
law (−1.3); Gordon+03 SMC (no new parameter; close to the qsogen law ≳
1700 Å); each with scattered light as the AGN screen's unobscured
fraction (`Screen.f_unobscured`, linear, solved exactly). Gains are
against the current curve refitted the same way.

- **Outcome (M7, 6 states):** refitting the AGN's dust4 and level alone
  barely moves the current model (3300 → 3296). SMC: 3206 (+85; z +69,
  J +13), dust4 τ_V 1.46 instead of 2.43, AGN −0.35 dex. Power law −1.3:
  −135 (H −62, J −113). Scattered light: fitted fraction 0 with either
  curve. **Proposed:** the AGN screen becomes `Screen("dust4",
  "g03_smc")` (zero parameters, as in the reference paper); no scattered
  light. Spectral changes together recover ≲ 150 χ² of a core excess of
  several hundred, so the remainder is probably spatial → M8.

**M8. Point-source flux or PSF width** (CPU, `m8_point_source_psf_cell.py`).
Done. In the core (r ≤ 3 native pixels), fits the residual with the
model's own AGN point source at a free flux per band, then with a
PSF-width term (its Laplacian) added. Large flux-only gain → the point
source's flux per band (spectral or calibration); large extra gain from
the width term → PSF mismatch in that band (sign: sharper or broader
data).

- **Outcome (M8, core r ≤ 3 native pixels, ~29 pixels per band; noise
  alone gives ~9 for the downscaled bands, ~15 for VIS):** core χ² g 7,
  r 8, i 16, z 109, VIS 103, H 141, J 168, Y 60. A free point-source flux
  per band: z wants +81% (gain 96 of 109), i +33% (9); the others ≤ ±12%
  with small gains. Adding a PSF-width term: H 22, J 66, Y 17, VIS 15. So
  z is a point-source flux shortfall at rest 2560–3130 Å (the UV Fe II
  hump and Mg II: the case for AGNFeII), while the H/J/Y/VIS residuals
  are not point-like → M8b (offset).

**M8b. Position offset at the core** (CPU, `m8b_offset_cell.py`). Done.
Adds the point source's x/y gradients; reports the per-band offset and its
spread over states. Consistent offsets with large gains → misregistered
bands (resampling); otherwise extended structure (host or extended line
emission).

- **Outcome (M8b):** Euclid offsets ≤ 0.08 native px (sd ≤ 0.01), extra
  gains 2–13; DECam i/z offsets 0.2–0.5 px (0.06–0.12″), small gains; g/r
  unconstrained. Not misregistration. The H/J/Y/VIS core residual (~400
  χ² over ~120 core pixels) is neither point-source flux, PSF width nor
  offset: extended structure within ~1″ (host inner region or extended
  narrow-line emission, e.g. [O III] in H, [O II] in J), below what the
  model's maps follow.
- **Summary of the core investigation (M1–M8b):** the core misfit is real
  and drives the AGN host's β ≈ 0.02 bottleneck. Spectral fixes recover
  part of it (SMC AGN curve +85 χ²; z's point-source shortfall at rest
  2560–3130 Å, +96 if Fe II supplies it). The rest is extended structure.
  Per the user's guidance, that residual is accepted rather than chased;
  the sampler work does not target it.

**S3a. Mixed-temperature batch cost** (GPU, TNG galaxy,
`s3a_mixed_batch_cost_cell.py`). Done.
- **Measured** (fixed-temperature chains at random pilot levels, revision
  2026-10-08a): all 171 slots 19.29 s per sweep; 32 chains 4.18; 16
  chains 2.94; 8 chains 0.83 (one random draw of levels, noisier). The
  run's own leapfrog-based predictions (4.6 / 3.5 / 0.6–1.3) match:
  sweep cost follows the summed lockstep-batch maxima. N1's "lin" model
  was close; its "bat" model (a full batch's time for any fill, plus a 2×
  mixing penalty) was pessimistic.
- **Consequence for N1 (TNG, 6 h, ideal local moves, thinning 3):** at the
  measured costs NRST reaches about 10 (M 16), 13 (M 32) and up to ~19
  (M 8) tours, against 0–2 for NRPT. With the pilot's 0.5–0.75 of ideal
  passages, a realistic 5–14. The N3 gate holds.
- Fixed-temperature chains (exchange off) at M = 32, 16, 8 levels drawn
  uniformly from the pilot's ladder, plus all slots as the baseline, with
  each slot's step size, metric and leapfrog count. Measured s/sweep
  against N1's "lin" and "bat" predictions: decides which N1 rows apply,
  i.e. the size of NRST's gain on the TNG galaxy, before N3 runs.

**N1. NRST barrier and budget** (offline, CPU; both images). Part 1 done
(numbers: `history.md` §3.9).
- **Barrier:** λ_ST/λ_PT per slot median 0.71 on both images (0.68–0.90),
  the Gaussian value; summed level rejection ~0.7–0.8× NRPT's on the same
  levels.
- **Cost model decides the size of the gain.** "lin" (cost ∝ leapfrog
  work) and "bat" (lockstep batches, each at its slowest lane) differ ~4×
  for small M; mixing temperatures in one batch costs ~2× in leapfrog
  maxima. N3 measures the real cost.
- **TNG galaxy (the deciding case): favourable.** 6 h, ideal local moves:
  NRPT 0–2 tours at any thinning. NRST 4–8 (bat, M 16–32, thinning 2–3)
  or 11–18 (lin, M 8–16); first tour after 1.6–2.4 h (bat) or 0.5–1 h
  (lin). The time-half weights change little.
- **AGN host: not favourable with realistic weights.** NRPT 46–54 tours
  (bat). NRST with BAR weights 60–70 (bat, M 16–32, thinned) or 130–146
  (lin), but with the time-half weights 10–24 (bat) or 31–45 (lin):
  below NRPT. The weight bias at the bottleneck decides it.
- **Corrections in this run:** the first run's integrated Λ (quadrature
  artefact near β = 0) and double-counted lockstep penalty were removed.
- **Why:** non-reversible simulated tempering (NRST; Biron-Lattes,
  Campbell & Bouchard-Côté 2023, arXiv:2309.05578) runs M chains, one GPU
  batch, over N levels, each chain walking the level index with a
  persistent direction. M no longer has to equal N. On the TNG galaxy
  NRPT's tagged round trip is ∝ Λ³ in wall time (~138–157 h); that is the
  case to test.
- **Barriers, from settled pilot records** (no Gaussian assumption):
  λ_ST(β) = ½E|V − EV| against λ_PT(β) = ½E|V − V′| per slot, integrated
  over β. The ratio lies between ½ and 1 (1/√2 for Gaussian V).
- **Budget:** add an NRST arm to the L2/V0 calculators, at equal compute.
  - Lifted index walk, M chains, idealized local moves (as in L2);
    finite-edge acceptance with the N2 weights, perturbed by their
    bootstrap spread.
  - Cost per sweep: provisionally the pilots' s/sweep per replica batch
    (S3 or N3 gives the measured cost of an M-chain batch with mixed
    temperatures); realistic initialization.
  - Part 1 (`n1_nrst_budget_cell.py`): the single prior ladder, thinned
    1–3×, M 8/16/32, against NRPT on the same levels. Weights: BAR, the
    bootstrap profiles (noise) and each time half's profile (noise plus
    the bias N2 found).
  - Part 2, after V0c: the two-leg design with uniform and biased
    occupancy (biasing changes directional acceptance and prior-arrival
    rates).
  - Reports: first-arrival distributions, completed reference → target
    excursions, target occupation, total compute; tagged latency and
    sustained throughput separately.
- Review 1's projections (TNG 10–20 round trips in 10 h, AGN 100–140 tours
  in 6 h) are hypotheses for N1 to test.

**N2. NRST weight profile** (offline, CPU; both images; run before N1,
`n2_bar_profile_cell.py`). Done (numbers: `history.md` §3.9).
- **TNG galaxy:** endpoint sd 0.44–0.49 nats; occupancy at β = 1 within
  ×0.7–1.4; time halves agree (−1.3 sd). The origin check cannot test bias
  there (no state crossed the ladder).
- **AGN host:** the bootstrap says 0.5–0.9 nats, but the time halves differ
  by 8 nats (4.6 sd) and the origin groups by 4.6 nats over the bottleneck
  edges (each −21 to −28 sd). Weights from the pilot are biased where the
  states keep their origin. For NRST, an error of that size at the
  bottleneck skews occupancy by e⁵–e⁸, so the AGN host would need weights
  adapted online, and the bottleneck's slow relaxation remains under
  either driver.
- Δlog Z between adjacent slots by BAR from the pilots' production V,
  using all occupation samples at each slot (repeats included).
- **Uncertainty of the whole profile:** contiguous time blocks bootstrapped
  jointly across slots (covariance between edges); the endpoint error is
  the criterion, not a per-edge one (0.1 nat × 100 edges = 10 nats).
- **Bias check:** compare time blocks and origin groups (reference-last
  against β = 1-last), especially at the AGN bottleneck (slots 29–33).
  Bootstrap precision inside a trapped region does not measure bias.

**N3. NRST driver arm.** Implemented (2026-10-08, `todo/n3_nrst_design.md`);
the screens are running. The gate passed on the TNG galaxy, and S3a's
measured cost confirms it (see below).
- **Design in brief:**
  - The NRPT warmup is unchanged.
  - Conversion: the levels are a subset of the final ladder at NRST edge
    rejection 0.5. Each level inherits its slot's band, metric, step size,
    integration time and independence flag. The weights start from BAR on
    the last warmup phase.
  - NRST warmup adapts the weights only, by Rao–Blackwellized occupancy
    stochastic approximation with a specified two-stage gain. A frozen
    validation segment follows (occupancy, directional acceptance).
  - Online weights do not remove origin memory: flat occupancy does not
    validate region occupancy, so the summary-memory monitors are reported.
  - Production runs M = 16 chains with a per-lane, per-chain-jittered
    leapfrog count.
  - The rules are the same on both images.
- **Estimators** (both drivers):
  - β = 1 ESS by a ratio estimator over wall-time blocks, empty blocks
    kept, with a block-length sensitivity check;
  - regeneration at the lifted atom (0, −1);
  - tours and round trips counted separately.
- **Steps:**
  - N3-T: 10 CPU tests (exactness, wrong-weight invariance, online weights
    against analytic log Z, resume, ratio estimator, regeneration counting,
    metastable toy). As of 2026-10-09, 9 pass; the tenth was fixed and
    exposed a driver bug (validation re-adapting weights it was given),
    also fixed.
  - N3a: TNG smoke run (~20 min).
  - N3b: TNG, 3 h, against the pilot's records (historical benchmark).
    Gate revised after the N3a diagnosis (Phase 3c): tours only, with the
    validation reported.
  - N3c: AGN host, 3 h from the new pilot's first production snapshot,
    after N1/N2 are rerun on it.
- **N3 is a screen** (pass, fail or inconclusive per image; design note
  §7). Adoption is decided in E1 with contemporary matched arms.
- **Allowed ESS trade (user, 2026-10-08):** down to 0.7× NRPT's
  slowest-summary ESS per hour.
- **Code (2026-10-08):** `spased/fitting/jax_st.py` and
  `tests/test_simulated_tempering.py`; per-lane leapfrog and the
  `warmup_end` snapshot in `jax_pt.py` (revision 2026-10-08b).
- **One procedure for both images.** NRST replaces NRPT for both images or
  for neither: adopted only if it clearly beats NRPT on the TNG galaxy and
  does not lose on the AGN host, at matched wall time; otherwise NRPT stays
  for both. No per-image switch.
- **The AGN host decides whether NRST is safe.** N1 there: with accurate
  weights NRST wins (~130–146 vs 68–75 ideal tours under the measured
  cost model); with the old pilot's biased weights (time halves 8 nats
  apart at β ≈ 0.02) it loses (31–45). The bias was measured on the old
  AGN posterior (resampled data, power-law AGN screen); N1 and N2 are
  rerun offline on the new native-scale AGN pilot before N3's GPU runs.
  **Rerun done (2026-10-09):** the time halves are 1.4 nats apart (8
  before); the origin groups are 7 nats apart over β 0.005–0.47. In ideal
  tours with the measured cost model, NRST is 62–78 against NRPT 49 (pilot
  ladder) or 64 (thinned 3×). Details: `history.md` §3.9.
- **AGN host (old pilot's reasoning, superseded by the rerun above):** the
  old pilot's biased weights motivated adapting them online, which the
  design keeps. On the new posterior, the expectation is a tie with NRPT
  at best: both are limited by the transition at β* ≈ 0.017 (A3d), so N3c
  is likely inconclusive, and N3 is decided by the TNG galaxy.
- **Cost:** N3a measures the mixed-temperature batch cost with per-chain
  leapfrog counts (S3a measured the batch-quantile rule).
- Prior reference first, bounded, both images, against the pilots.
- Reuses per-replica β, band and metric in the shared kernel, exact
  reference draws and respacing. New: the weights (fitted in warmup from
  NRPT-style records, then frozen), the per-chain direction, adaptation
  keyed by level.
- Weight errors change level occupancy and mixing, never the conditional
  target at a level.
- If adopted, Phase 3b's lines (A3, V2) are built on NRST; otherwise on
  NRPT.

**D1. Reference shape diagnostics** (both images; not a gate). Folded into
V2a (2026-10-09).
- In band-1 u on stored β = 1 states: marginal skewness and kurtosis,
  bound pile-up fractions, pooled by parameter and S/N class, and whether
  they reproduce across temporal blocks.
- These are diagnostics, not lower bounds on Λ_var (KL ≥ Σ marginal KL
  holds, but estimating the marginal KL from moments does not give a
  floor).
- **Score control variates** for q's mean: μ̂ = ū + C·mean(∇ log π_u), C
  fitted on separate blocks, validated by held-out log q. Gradients at
  stored states: a short GPU job. Variances still come from moment
  matching: the metric estimator √(Var u / Var g) is √(Σᵢᵢ/(Σ⁻¹)ᵢᵢ),
  too narrow under correlation.

**P1. Feedback placement diagnostic** (offline, CPU; both images). Done on
the AGN host inside A3a: f_up falls steepest at β 0.015–0.019. The TNG
galaxy is still to run.
- f_up per slot (the fraction whose last end was the reference) with
  block-bootstrap uncertainty, and whether the endpoint history is long
  enough to use it.
- The placement it implies (Katzgraber et al. 2006), against the current
  equal-rejection ladder.
- Its diffusion-based optimum is not automatically optimal for DEO with
  persistent local memory, so any change runs as a bounded arm inside A2,
  R1 or V1, not on its own.

**A1b. Lifted compensated moves.** Cancelled: A1's limit was acceptance,
not reach (kept for the record).
- A persistent direction per driver, kept on acceptance and reversed on
  rejection (guided walk, Gustafson 1998).
- **Exactness first:** inverse links, the actual Jacobian, symmetric
  treatment of solver failures, the direction's distribution preserved
  through swaps and HMC. "Flip on rejection" alone is not the proof.

**A2. Ladder segment with the winning arm.** Cancelled (A1 gate; kept for
the record).
- **What:** a short full-ladder (or segment) run with the move in the
  sweep, compared with the pilot's passages at the bottleneck.
- **Before integration:** minimal #24 (fixed menu probabilities, window
  and arm per driver class, chosen in warmup by the same rule on both
  images).
- **Cost:** the replica-aware cost rule; ask if it could approach 2×.

**E2a. Compensated moves at β = 1 (cold-chain ESS).** To run (GPU, after
N3 and A3b; ~1.5 h per image; A3b's +A/+B arms come first). A reduced E2, moved forward because A2 is cancelled.
- **Why:** A's and B's gains so far are per move. The only end-to-end
  number is A1's single β = 1 replica (min ESS per hour 14 base, 24 A,
  30 B; ESS 5–10, too noisy to read). The AGN host's cold quarter is slow
  (L1: logmass[core] and dust1 at β ≥ 0.32).
- **Chains:** 12 fixed-β chains at β = 1 from the pilot's settled states,
  exchange off; arms base, +A, +B, 30 min each at matched sweep seconds;
  menu and settings as in A1, fitted at β = 1.
- **Measured:** bulk ESS per hour (min and median over the summaries),
  R-hat across chains, per-sweep cost (A1: +23% A, +12% B).
- **Gate:** an arm clearly faster per hour on the slowest summaries, with
  no loss on the other image → it enters the production sweep (E2
  confirms). Otherwise compensated moves are closed.

**S3. Phase 0b profile and updated budget.** Deferred: S3a and N3a measure
the costs N3 needs. To run before production tuning (GPU, both images).
- **Profile:** HMC against slices; the observation; inside one gradient;
  slice trials and lane waiting; checkpoint time.
- **Then** #17 chunk tuning, and the L2 budget redone with measured costs.
- S3 also gives N1 its measured M-chain batch cost.

**V1. #26 prototype, diagonal q.** Stopped by V0c's gate (2026-10-08).
The structured family is V2 (Phase 3b).

**R1. #22 fewer replicas.** To run, standalone. The AGN N1 rerun gives
NRPT on a 3×-thinned ladder 64 ideal tours, against 49 on the pilot
ladder.
- Target rejection 0.4–0.5, as a comparison arm.
- Not a prerequisite for #26.

## Phase 3b: restored lines after Astra's audit (2026-10-09)

Astra's audit (2026-10-09): the negative results stop particular
implementations, not global exploration. With NRST at best ~1.0–1.2× NRPT
in ideal tours on the AGN host (N1 rerun), the AGN host's β ≈ 0.02
relaxation again needs an active line of its own. Order: N3 continues on
the GPU; A3a and V2a fill CPU time; A3b runs on the GPU after N3c.

**A3. Bottleneck relaxation on the new AGN posterior.**
- **Why:**
  - In A1 (old posterior), even the base arm removed the origin difference
    at fixed β in ~10³ sweeps. A relaxation timescale exists.
  - NRPT replicas may spend far fewer sweeps per passage near the
    bottleneck.
  - Earlier "more local work" screens (length ×2, 20 slice patterns) spent
    the work uniformly over all temperatures and were judged per sweep.
    Allocating repeated updates (fresh momenta) by temperature has not
    been tested.
  - Precedent: Bittner, Nußbaumer & Janke 2008.
- **A3a** (CPU, from `pt_pilot_agn.pkl`; includes P1):
  - per slot: the sweeps each replica spends per visit, and per passage
    through the memory band (β ~0.005–0.05 and the cold quarter);
  - the origin memory against sweeps since the last end, i.e. its decay
    under the actual dynamics;
  - P1's f_up profile with block-bootstrap errors.
  - **Output:** the extra local work each slot would need to relax memory
    within one passage, and its cost under lockstep batching.
- **A3b** (GPU, ~1.5 h, after N3c): A1's design on the new posterior.
  - Fixed-β chains at the automatically found bottleneck slots: 12 starting
    from reference-origin states and 12 from β = 1-origin states.
  - Arms: base, +A and +B, 20 min each at matched sweep seconds.
  - **Gives:** the relaxation time per second on the new posterior, and a
    recheck of A1's verdict, which was measured on the old data.
- **Gate:**
  - **Allocation:** if A3a/A3b put the extra work, weighted by the slots'
    share of the batches, at ≤ ~1× of today's sweep cost, go to A3c.
    A3c: an update count per temperature, chosen in warmup by one rule from
    the measured memory and dwell (the same rule on both images), frozen
    for production, and screened by passages per second and memory decay
    at matched wall time.
  - **Above ~1×:** allocation alone is too expensive (ask before doubling).
  - **A or B:** if either relaxes clearly faster per second than the base
    on the new posterior, it comes back for the bottleneck (A2 reopened);
    otherwise A1's verdict stands.
- **A3a result (2026-10-09):** the main band is β 0.004–0.03.
  - Its memory is a galaxy-wide dust2 level that does not decay within
    160+ sweeps in the band, while passages last 6–23 sweeps.
  - Relaxing it would need ≥ 7× (likely ≫ 10×) the local work there, so A3c
    is dropped. Details: `history.md` §3.9.
- **A3d** (CPU): per slot across the band, a 1- vs 2-component fit of the
  order parameter, the origin composition per component, the V gap, and
  switches along replica paths.
  - **Two coexisting states** (a first-order-like transition at
    β* ≈ 0.017, where P1's f_up drops steepest): the relevant lines are a
    path or reference that avoids the transition (V2, optimized paths) or
    a move between the two states.
  - **One slowly diffusing state:** A3b's recheck of A/B on the new
    posterior becomes the main remaining local option.
- **A3d result (2026-10-09):** consistent with a first-order-like
  bottleneck at β* ≈ 0.015–0.02. This is a hypothesis, not a
  classification: the order parameter was chosen from the same origin
  differences it is used to analyse, the BIC ignores correlation, and two
  Gaussians fit skew.
  - A high-dust2 state costs ~200–500 in V and is held almost only by
    replicas from the reference.
  - Above β 0.022 there is one component.
  - The components overlap (sep/sd 1.1–1.6), so this is not two clean
    states.
  - A uniform dust2 shift is already a slice pattern, and the memory
    persists, so a plain translation along the direction does not relax
    it.
  - **Proposed for A3b, a +G arm: a scale (group) move per bounded
    field.**
    - Move: x → lo + g (x − lo) for every pixel of the field, with g
      sampled by a slice on ln g under π(x(g)) gⁿ (n free pixels). This is
      Liu & Sabatti's generalized Gibbs and is exact.
    - Why: it changes a field's level and spread together, keeps its pixels
      on the same side of the bound, and preserves the pile-up structure
      that D0d linked to the level.
    - Generic: one move per bounded spatial field, the same on every image.
    - Cost: about one slice pattern per field (an estimate; to be
      measured).
- **Astra's review of +G (2026-10-09), adopted:**
  - **A3e first** (`a3e_scale_move_screen_cell.py`). It asks whether the
    front's origin differences resemble scaling: at stored front states,
    field means, spreads, quantiles and bound fractions by origin group.
    Scaling preserves sd/(mean − l) and the normalized pattern.
  - **Feasible g against the bounds.** Expansion is capped by the pixel
    closest to the upper bound; contraction (high → low dust2, the
    cold-ward direction) never is.
  - **The density along ln g at the state's β:** the useful reach, and
    whether the other group's level lies inside it.
  - **Exact density:** h(s) = ln π_β(T_s x) + n s with s = ln g, π_β in
    physical coordinates including every spatial prior, n the scaled free
    coordinates, and the n s term not tempered. Proposals outside the box
    are rejected, never clipped. The construction alone does not validate
    the boundary handling or the code, so tests come first.
  - **+G's failure rejects +G only.** It leaves other fields fixed (dust–mass
    or dust–age compensation may be needed), and translation being present
    does not mean it gets enough useful updates.
  - **Gate after A3b:** matched initial states and wall time, uncertainty
    on the memory decay, the other slow summaries checked, and the cost
    measured (evaluations, useful displacement, seconds). A win earns a
    ladder test and the TNG comparison before adoption.
  - **V2 keeps an independent exploration route and coverage checks:** a
    posterior-like reference avoiding the high-dust corridor does not show
    that the corridor holds no posterior mass.

**V2. Structured reference (reopens #26 with the family the diagnostics
point to).**
- **Why:** D0b–D0d showed what the diagonal q misses: a shared, per-field
  scale tied to the field's level and its pile-up at a prior bound. The
  structured family below is the measured alternative that V0's design
  already allowed. Stopping the diagonal q does not exhaust reference
  design.
- **Family:** one latent level per field (a linear coordinate, the field's
  mean in band-1 u), with the pixel spreads conditional on it. This is
  exactly sampleable and has an exact density (the level's density times
  the conditional, with a constant Jacobian from the linear split).
- **V2a** (CPU, both images, D0's protocol on held-out β = 1 blocks):
  - held-out log q against the diagonal q;
  - how much of D0b's dependence excess, Var(Σz²) − ΣVar(z²), it
    removes (the diagonal's failure mechanism);
  - the shape diagnostics formerly listed as D1 (skewness, kurtosis,
    bound pile-up).
  - A good held-out fit alone does not establish coverage of unseen
    regions.
- **Gate:** the structured q removes most of the dependence excess on both
  images → V2b: a bridge pilot as V0c on the TNG galaxy (~90 min), gate
  Λ_var ≤ ½ of the prior path. The independent prior reference route is
  kept either way.

**Escalation options** (recorded with their conditions, not queued):
- **NCMC around a collective perturbation** (Nilmeier et al. 2011; design
  in `ideas.md`):
  - It relaxes the followers during the change, which addresses the
    acceptance failure A/B met (bounds, spatial-prior cost).
  - Its gate no longer requires earlier A/B success, but it needs valid
    perturbations, exact path accounting and a strict cost comparison.
- **Optimized or staged annealing paths** (Syed et al. 2021):
  likelihood components entering at different rates, the same exact
  final posterior, and a generic adaptation rule.
- Tempered transitions, preconditioner re-estimation at visited states,
  and coarse-resolution proposals.

## Phase 3c: review2 lines (2026-10-09)

**Source:** `archive/review2.md`. Its author proposed measuring the β = 1
question (competing regions and their weights) directly, and replacing the
temperature path by a bias path along collective variables (CVs). Codex
reviewed it, and the author accepted the corrections.

**Agreed interpretation:**
- **Scans are evaluation evidence, never a completeness or stop rule.**
  Distinct joint regions can share every scanned marginal, so single-well
  profiles do not end global exploration.
- **Compare integrated region probabilities, not profile minima or a
  fixed 0.1% cutoff.** The effect of omitting a region on a reported mean
  is p(μ_R − μ_rest), with errors, against a declared scientific
  tolerance. This assesses discovered regions only.
- **Restrained windows do not equilibrate by construction.** They need
  dispersed starts, and the unrestrained variables must be compared
  between starts within each window. MBAR cannot reveal a state that
  every window missed.
- **The review's Appendix A (Λ of a CV ladder, the Gaussian-reference
  "shape floor") is scenario arithmetic, reproduced, not a bound.** In
  particular it is not a veto on V2.
- **A biased endpoint is not a reference.** A CV-bias ladder has no exact
  independent refresh, so endpoint visits are not regenerations. It needs
  a driver variant with local moves at every level.
- **A3b stays:** it measures relaxation per second, which a scan does not.
- **Our own N3a diagnosis agrees with the review's expectation:** the
  level walk runs at ~0.4× ideal diffusion, and there is a weight error
  in the TNG galaxy's coexistence band.

**N3b, revised gate** (the validation statistic needs stationarity,
which a short window on slow chains does not have):
- weight rounds (64, 128, 256), no extension, a 128-sweep validation
  reported but not gating, then production to 3 h;
- **pass:** ≥ 3 tours and more than NRPT's matched prefix (0–2);
  **fail:** 0–1 tours;
- origin memory at β 0.01–0.1 is reported (review2);
- expected from the diagnosis: ~2–3 tours, so likely inconclusive. It
  runs because the GPU is free while U0 is coded and both reviews asked
  to finish the bounded screens. Skip it if the GPU is needed;
- **N3c** (AGN host) only if N3b passes.
- **Result (2026-10-10): gate FAIL**, 0 tours and 0 round trips in 3 h
  (3927 production sweeps). N3c is not run.
  - **Scope:** NRST on the prior temperature path with these weights and
    this kernel. NRPT's matched prefix also had 0 tours, so it does not
    rank the drivers. It does not reject NRST as a driver for another
    level family.
  - **Before reading a cause into it** (CPU, the N3a diagnosis cell on
    the N3b checkpoint): does the occupancy minimum (0.09× uniform) sit
    where the cumulative weight error drops (weights, fixable), or is
    occupancy near uniform there with a large acceptance loss
    (relaxation, as review2 predicted)? The origin memory (~1 sd in
    tage, tau and logmass[core] at β 0.01–0.1) points to relaxation, but
    does not exclude the weights.
  - **Diagnosis (2026-10-13):** the evidence points primarily to
    relaxation in the coexistence band (review3's wording: not a complete
    causal separation, since the comparison uses estimated relaxed-state
    predictions). It is strong enough to deprioritize weight tuning.
    - The weights-implied occupancy is nearly flat and uncorrelated with
      the observed one (−0.11).
    - The realized acceptances reproduce the observed dip (0.97): small
      per-edge asymmetries, coherent over β 0.001–0.025, from carried
      states.
    - Slow-summary origin memory (~1 sd at β 0.01–0.1) is comparable to
      NRPT's.
    - NRST's gain is cost (~10× cheaper sweeps) and ladder movement, not
      shorter memory. The validation failure is mostly its SE assumption.
    - A weight fix would not address this. NRST stays a candidate driver
      for B1-type level families (where the band's barrier is biased
      away), not for this path as it is.

**U0. Code (CPU; tests per the lean-suite rule):**
- **Bias hook.** In fixed-temperature runs (`exchange=False`), each chain
  gets a bias B_k(s) on a vector of linear CVs s = Aᵀθ.
  - θ is physical, and A is the run's own summary matrix (the regional
    field means and shared parameters that every run records). The CV
    list and chart are therefore the same on every image and fixed
    before any validation segment.
  - Restraint: B_k = −½ Σ_j κ_kj (s_j − c_kj)². B1 later uses the same
    hook with B_k = (1 − b_k) B̂(s), where B̂ is frozen, smooth and bounded
    outside the fitted range.
  - Per-chain parameters enter the kernels as per-lane arrays (like β and
    the per-lane leapfrog count), so one compiled kernel serves every
    window.
  - Step sizes and metrics are re-adapted per window (fixed-temperature
    warmup), then frozen.
- **MBAR** in numpy. The bias depends only on s, so it needs only the
  recorded CVs.
  - Errors from a block bootstrap over time blocks and start sets.
  - The overlap matrix checks the window spacing.
- **CV rule** (automatic, the same on both images): among the run's
  recorded summaries, the largest standardized origin-group difference
  at the target β (A3a's memory statistic), with ties broken by the
  integrated autocorrelation time at β = 1.
  - **Front β:** the pilot slot whose P1 f_up is closest to 0.5.
  - **Scope:** one CV per scan in the first study.
- **Windows:**
  - Centres: 16, evenly spaced over the CV's 1st–99th percentile in the
    pilot's states of both origin groups at the target β, plus one
    spacing of margin.
  - Strength: κ = 1/Δs², raised where the measured mean force exceeds
    κΔs in the short timing test. Frozen before the kept segment.
- **Starts:** two chains per window, one from each origin group (the
  pilot states at that β whose CV is nearest the centre): 32 chains.
- **Records:**
  - every summary per sweep, not only the restrained one;
  - V, and states every 10 sweeps, so field spreads, bound fractions,
    mass and age can be computed offline.
- **Tests:**
  - per-lane biased kernel = a hand-built biased target;
  - MBAR recovers a known region probability on a toy double well;
  - a toy with a hidden bimodal coordinate independent of s: the two
    start sets must disagree, and the scan is flagged.

**U0 as built (2026-10-13; tests written, not yet run):**
- **Hook:** `replica_exchange(bias={"cv", "center", "kappa"})`, fixed-β runs
  only. The restraint enters every kernel (NUTS, HMC, MAMS) as per-lane
  arrays, plus the slice moves, the metric gradients and the independence
  proposals. Recorded V stays unbiased, and the bias is inherited on
  continuation. Refused with swaps, transport and `extra_move`.
- **`jax_umbrella`:** origin labels, `front_slot`, `select_cv`,
  `window_centers`, `window_starts`, `umbrella_start` (fixed-β warmup per
  window), numpy MBAR with the overlap matrix, `window_check` and
  `adjust_kappa` (the frozen κ rule), and `umbrella_analysis` with the
  plan's verdict.
  - The verdict checks within-window start agreement of every summary,
    start-set and half profiles under block bootstrap, and overlap ≥ 0.03,
    each Bonferroni-corrected at α = 0.01.
  - Regions are wells separated by ≥ 1 nat; their probabilities and
    effects p(μ_R − μ_rest) carry bootstrap errors.
- **Two departures from the wording above, both forced by the data:**
  - **CV rule at β = 1:** every replica's last end there is β = 1, so
    the origin groups are degenerate. The rule falls back to the largest
    τ_int at the target slot, still generic and the same on both images.
  - **Starts:** the pilots keep only a few labelled states per slot (A3e:
    ~3–4 reference-origin states per front slot). A group with fewer
    states than windows is filled from the nearest slots, and the source
    slots are printed. Widening stops at a factor 2 in β.
  - **U2 start set 0:** the TNG pilot has 0 tours, so every β = 1 state
    descends from the cold start. The plan stage found reference-origin
    states only at β 0.007–0.027, ~87 spacings from the windows. Set 0 is
    therefore the multistart optima relaxed unrestrained at β = 1
    (`u_pool_cell.py`, ~10–20 min), as Codex asked (independently
    initialized starts per window).
- **Protocol rules learned in U1/U2 (2026-10-13), for every later scan:**
  - let the restrained chains settle before adapting step sizes; U2's
    dispersed chains, adapted in transit, ran at acceptance 0.37–0.66;
  - set the kept length from the τ measured in the adapt stage, at least
    10 τ_max, so that every summary's stationarity is testable;
  - choose the CV by dispersed-start differences first, with τ_int only
    as supplementary evidence (review3).
- **Short stages first** (user, 2026-10-13; review2 §2.1, measure cost
  before committing):
  1. plan (CPU);
  2. timing: 20 sweeps with the pilot slot's settings, measuring cost,
     acceptance and the κ rule;
  3. adapt: per-window warmup + 50 sweeps, with a preliminary start-set
     look;
  4. full: to 100 + 300 sweeps within the 1.5 h cap.

  Each stage is a separate short GPU call, so they fit daytime work. A3b
  runs in the evening or overnight.

**U1 (AGN front) and U2 (TNG galaxy, β = 1), each with its own verdict:**
- **Length:** a 20-sweep timing and scale test first; then ~100 settling
  and 300 kept sweeps. Each scan is capped at ~1.5 h; ask the user before
  more.
- **Pass:** all of
  - the profiles from the two start sets agree within block-bootstrap
    errors, and early and late halves agree;
  - the overlap matrix connects all windows;
  - the unrestrained summaries agree between the two starts within each
    window.

  Output: F(s), integrated region probabilities with errors, and their
  effect on reported quantities.
- **Fail (hysteresis):** a start-set disagreement beyond errors in any
  window. It is reported as a hidden slow coordinate, without region
  weights; the escalation is NCMC along the CV or a second CV.
- **Inconclusive:** otherwise.
- A failure of one scan does not veto the other, or global-sampler
  development.
- **At the AGN front:**
  - two wells, no hysteresis: supports the first-order reading, and a
    bias can flatten the barrier;
  - one broad well with slow motion: the front is kinetic, and faster
    moves along s are the remedy.

**B1. Frozen CV-bias ladder at β = 1** (candidate global sampler; only
after U1/U2 show conditional exploration):
- **Family:** π_b(x) ∝ π(x) exp[(1 − b) B̂(s)], with b = 1 the exact
  posterior.
- **Driver:** a generic replica-exchange arm with local kernels at every
  level and no reference refresh. Bias-level round trips are travel
  diagnostics only; adoption needs physical switching and independently
  reproduced estimates.
- **Toys first:**
  - known region probabilities;
  - a slow coordinate that the CV misses.
- **Then** a bounded comparison on both images, matched against the
  pilots.
- **Not assumed:** review2's Λ ≈ 2–8 (assumes the exact joint F,
  independent CVs and ideal conditional mixing).
- **Gate (review3, 2026-10-13):** a failure at the heated AGN front (U1)
  does not by itself block a ladder operating entirely at β = 1. The
  prerequisite is conditional exploration on the proposed cold biased
  targets, which a cold AGN screen addresses directly.
  - Because π_b(x | s) = π(x | s), a bias on dust2 does not change the
    conditional that holds U1's shared-parameter memory. Excursions in s
    might give an easier route, but that needs demonstration, so CV
    adequacy is tested before building the ladder.
- **No pilot in production** (user, 2026-10-13). U1/U2 may use the pilots,
  since they are evaluation evidence. B1 as a pipeline must obtain
  everything it needs from its own adaptation phase, by rules that are the
  same on every image:
  - the CVs: from its own warmup chains (dispersed starts: exact prior
    draws through the staged optimizations, relaxed at β = 1), by the same
    rule as `select_cv`;
  - the bias B̂: built during warmup by well-tempered metadynamics / OPES
    on the top level (review2 §2), then frozen;
  - the levels: by the same rules.

  The U-scans decide whether B1 is worth building and supply its
  validation, not its settings.

**M9. AGN mock without misspecification** (after U1, 1–2 GPU h):
- **Data:** simulated from a β = 1 state of the new pilot, with the same
  PSFs, σ maps and native-scale setup.
- **Front:** located anew, since it may move.
- **Test:** U1's scan or an A1-style two-origin fixed-β test.
- **Reading:**
  - The front disappears on one mock: the front is sensitive to the
    generating configuration, not proof that the real misfit causes it.
  - Model tension in real data remains a legitimate sampler workload.

**Other review2 items:**
- **V2a:**
  - **Measure:** the fitted q's endpoint λ(1) = ½E|W − W′| (W = ln π − ln
    q) on held-out β = 1 blocks, with temporal-block errors; q is fitted
    on training blocks.
  - **Not a measure:** Appendix A3's floor.
- **+G:** the stand-alone form is dropped (A3e fine grid, 2026-10-13:
  no useful reach at the front with the other fields fixed). Kept, as
  review2 advised, as a possible NCMC driving step or θ-space slice
  pattern.
- **T0 testbed:** a development tool for B1's scene screens.
  - Coarsening changes the likelihood and prior geometry.
  - Long runs on it count as references only after convergence checks.
- **Later local screens:**
  - reflective HMC in θ (diagonal metric first; specular reflection for
    a non-identity mass; amplitudes keep the amplitude map);
  - multigrid slice patterns (a frozen scale-selection rule; ESS per
    second on slow summaries).
- **Low priority:** SNAPER/ChEES. Their adaptation needs chains on one
  target, so temperature or bias levels cannot be pooled.
- **Not adopted:**
  - exact conditional amplitude draws (they need a prior change);
  - the well-tempered ensemble;
  - nested and multicanonical sampling;
  - weight-preserving tempering;
  - Riemannian HMC, full-space flows and larger SMC populations.
- **Explore-then-weight:** a separate workflow alternative, not the
  default; the goal excludes merged runs. Its weights would need a
  connected, equilibrated umbrella network.

## Phase 4: evaluation and production

**E1–E4.** To run, after N3 and Phase 3b (A2 and V1 are cancelled or stopped).
- All arms at matched wall time.
- **E1:** fixed-β relaxation from displaced starts.
- **E2:** β = 1 ESS per hour.
- **E3:** basin switching in the coexistence range.
- **E4:** ladder segment (passages, lineage flux, sweep cost).
- **Adopt** a change if it gains clearly per wall time on both images.

**E5. Production.** To run.
- Two independent 10 h runs per image.
- **Adequate exploration is a combined assessment, not one threshold:**
  - agreement across independently initialized runs;
  - ESS and Monte Carlo error adequate for the reported quantities;
  - stable distributions across production blocks;
  - origin-dependent differences that relax;
  - reference arrivals with real physical change.
- Otherwise keep the "exploration unresolved" flag and report only what is
  established.

## Reference: maps A and B

The full design and proofs are in the archive log.

- **Chart:**
  - Drivers move in the sampler's bijection coordinate u: a shared
    parameter, or a spatial parameter times a slice pattern.
  - Followers move in edge-damped z.
  - Density: π_β · |det DΘ|, with the coordinate factor untempered.
- **A:** each pixel's log-amplitudes shift by
  [ln g(φ) − ln g(φ′)]/ln 10, times the pinning weight.
  - A one-parameter group with unit Jacobian.
  - Window moves over lattice points (A1), or slice moves along s.
- **B:** a per-pixel Newton solve keeps the damped features
  φ = P log f + Λc constant along the followers U_p.
  - Settings from the data-vs-prior eigenproblem (λ > 1) over warmup
    states, then the stability screen.
  - log-Jacobian = log|det M| at the start minus at the end.
  - Window rule over stored iterates: r uniform, stop at the first failed
    link, links checked by the reverse solve.
  - Error contract: autodiff through the actual solver.
- **Code:** `spased/fitting/jax_compensated.py`; in the sampler only
  through `extra_move`.

## Plan changes

- **2026-10-14 (42): review4** (`archive/review4_2026-10-14.md`, two
  replies).
  - **The transition explanation is corrected:** prior mass, not volume; a
    crossover requires differing conditional mean log likelihoods; a sharp
    crossover is not the same as slow switching.
  - **The general procedure is recorded:** an adaptive temperature-plus-
    collective-coordinate ensemble, and the rule for adding coordinates.
  - **U4 = review4's sufficiency test**, with its refinements: matched-value
    residuals, separated blocks, an autocorrelation-only null, neighbour
    overlap.
  - **Disagreement:** review4 would keep the line profile; the user dropped
    it.
  - **Missing for review4's network:** exchanges between bias windows.

- **2026-10-14 (41): literature and decision.**
  - **Literature:** tempering is provably torpid when modes differ in
    width ("persistence"), so the AGN front is the textbook case. Fixes:
    order-parameter bias, weight-preserving tempering, ALPS, reference /
    path changes.
  - **Rule (user):** learned modes or directions are allowed when the
    procedure is the same on every image, with no per-image code.
  - **Decision:** an N-D umbrella first, starting with the U4 pull test
    (1-D vs 2-D restraint along the path between the two
    configurations). Mode-aware tempering is the fallback.
  - **Dropped:** the line-profile test (user: it would not inform the
    general pipeline).
  - **Code:** `jax_umbrella` takes several CVs (weights `(n_summaries,
    m)`, centres and kappa `(W, m)`); the test runs a free second CV
    column.

- **2026-10-14 (results, 40): A3b, A3f, U3; a name-free slow-direction
  rule.**
  - **A3b ran** (5.4 h; the bordered map B at 8 chains per call after an
    out-of-memory error).
    - **Hot:** no arm beat the base; a low-power test.
    - **Cold pair:** the AGN host's metal-rich / high-dust1 configuration
      is metastable at β = 1 on a mock too, so M9's question at β = 1 is
      answered: mainly a sampler problem.
  - **The user asked how this generalizes** (no named coordinates). That
    led to the quench rule, `jax_umbrella.quench_direction`: the between-
    vs within-chain eigenvector over dispersed chains.
    - It found the AGN direction, held out on the mock, and its collapse
      at the front.
    - It found nothing on the TNG galaxy.
    - It becomes the CV rule for scans at β = 1 (review3: dispersed-start
      differences first).
  - **U3** (scan along that CV at β = 1) was stopped after a new `settle`
    stage.
    - Hysteresis at a fixed CV, and a second slow direction (the logmass
      level with dust1, F0's stuck mode).
    - **So a 1-D CV bias is ruled out for these configurations;** B1
      along one CV is not built.
  - **Next:** a straight-line feasibility test along the per-pixel
    difference vector (`u3_line_profile_cell.py`) before any move is
    built. The user decides whether a direction learned from two
    discovered clusters fits the rule against basin catalogues.
  - **Code:**
    - `jax_pt` 2026-10-14a: summary-weight CVs (`bias["cv_weights"]`).
    - `jax_umbrella`: `quench_direction` (`strata`, `exclude`),
      `ratio_along`, `cv_support`, `centers_from_values`.
    - Tests: a toy for the rule and its exclude step; the restrained-window
      test runs with both CV forms.
    - Cells: `a3b_trace`, `a3f_quench_direction` (both images),
      `u_lane_cost`, `u3_second_direction`, `u3_line_profile`, and the
      scan cell's `settle` stage and `SCAN = "U3"` mode.
- **2026-10-13 (39): review3 and U1/U2 results.**
  - **Review3** (`archive/review3_2026-10-13.md`) is adopted.
  - **N3b's cause:** reworded to "points primarily to relaxation".
  - **U1:** the front is not classified as kinetic. The Hβ mechanism is to
    be checked against the line contributions.
  - **U2:** its limits are recorded; future CV selection prioritizes
    dispersed-start differences.
  - **B1:** gate clarified: cold-target conditional exploration, and the
    AGN front does not block it.
  - **A3b gains a +S arm** (shared-parameter slice moves, user's choice).
  - **Status block rewritten to the current state** (it was stale).
- **2026-10-13 (results, 38):**
  - **N3b** (TNG, finished 2026-10-10) failed the tours-only gate: 0
    tours, 0 round trips in 3 h; NRPT's matched prefix also 0. β = 1
    ESS/h was 0.40–0.49× NRPT's. N3c is not run, and NRST is not adopted
    on the prior temperature path. The cause is diagnosed on the CPU
    before any reading is built on it.
  - **A3e fine grid:** no useful reach for the stand-alone scale move, so
    that form of +G is dropped (NCMC driving step still possible). A3b
    runs base / +A / +B and no longer waits for N3c.
  - **Origin memory at β 0.01–0.1 on the TNG galaxy:** about 1 sd in
    tage, tau and logmass[core] (input for U2's CV rule, which is
    applied at β = 1).
  - **Next:** U0 code, then U1/U2.
  - **U0 coded** (same day; tests not yet run): the bias hook in
    `jax_pt` (revision 2026-10-13a), `jax_umbrella.py`,
    `tests/test_umbrella.py`, and a staged cell. Two departures: the CV
    rule falls back to τ_int at β = 1, and sparse start pools are widened
    to nearby slots. U1/U2 run in short stages by day; A3b runs overnight.
- **2026-10-06:** Phase 1 started: compensated collective moves inside NRPT
  (Fable's proposal, Astra's reviews); the ladder and reference kept fixed.
- **2026-10-07:** Phase 2 showed different limits on the two images.
  - Phase 3 has two lines: A (compensated moves at the AGN bottleneck) and
    V (#26, gate opened early).
  - B's tuning (#24) is reduced to what A1 and A2 need.
  - "≥ 10 round trips" is replaced by the combined assessment.
- **2026-10-08:** two independent reviews
  (`archive/reviews_2026-10-08.md`).
  - Added an NRST feasibility track (N1–N3), moved first at the user's
    request: offline barrier/budget and weight checks now, a driver arm
    only if they pass; V1 is built on whichever driver wins.
  - Added D1 (reference shape diagnostics; score control variates allowed
    for q's mean, variances by moment matching), P1 (feedback placement)
    and A1b (lifted compensated moves, conditional on A1).
  - Deferred to `ideas.md`: coarse-resolution explorer, cluster patterns,
    partial compensated swaps, marginal transformations of q.
  - The `_fit_metric` docstring no longer calls the diagonal estimator
    exact for a Gaussian.
- **2026-10-09 (results, 37):** the N3a diagnosis and review2.
  - **N3a diagnosis:** acceptance as predicted; the walk runs at ~0.4×
    ideal diffusion (carried-state memory); there is a weight error at β
    0.008–0.025; and the directional validation cannot judge a short
    non-stationary window. N3b's gate is revised to tours only, and N3c
    is conditional on it.
  - **review2:** with Codex's agreed corrections, it adds Phase 3c:
    - U0–U2, a bounded umbrella study with its own verdicts, as
      evaluation evidence and not a stop rule;
    - B1, a CV-bias ladder candidate, after U1/U2 and toys;
    - M9, an AGN mock;
    - T0, a testbed;
    - V2a's measure, which becomes the fitted q's held-out λ(1).

    Explore-then-weight is recorded as a separate workflow, not the
    default. Scaling warnings are added to the lessons in `history.md`
    §7.
- **2026-10-09 (results, 36):** N3a rerun: cost improved (2.45 s/sweep),
  but the weights do not settle, the validation fails and the level walk is
  far slower than N1's ideal. N3b is on hold until a CPU diagnosis separates
  weight error, unrelaxed carried states and validation noise.
- **2026-10-09 (35):** the slow-chain BAR test failed (0.75 nat):
  correlated visits by slow chains swamped the conversion samples.
  Revision 2026-10-09b weights each source's draws by their cluster
  effective sample size (design note, stage 3a).
- **2026-10-09 (results, 34):** N3a first try (TNG): the occupancy-SA
  weights degraded good conversion weights (chains slower than the
  ladder), and the validation gate could not pass on slow chains.
  Revision 2026-10-09a: BAR weight rounds (default), a validation over
  tested edges, batches of 8; N3a reruns before N3b. A3e: the front's
  origin difference is mostly a logzsol translation, and +G is blocked
  there; the dust2/logmass reach needs the fine-grid rerun.
- **2026-10-09 (results, 33):** the goal is restated as a general global
  sampling pipeline (also in CLAUDE.md). "Where things stand" now lists the
  kept baseline, what was tried and stopped (with each decision's scope),
  the candidates, the data/model decisions and the queue. The A1 and A3c
  rows state their scope.
- **2026-10-09 (results, 32):** Astra's +G review adopted:
  - A3e (shape, support and density-profile screen) before any +G code;
  - the exact density written down;
  - A3d's reading is provisional, and A3a's cost is a screening estimate;
  - the switch rate is apparent, not a bound;
  - the +G gate comes after A3b.
- **2026-10-09 (results, 31):** stale passages updated after Astra's
  audit:
  - the goal now names NRST as the N3 candidate, and a "where things
    stand" paragraph is added;
  - the V0, V0c, V1, R1, D1, P1, E2a, S3, E1–E4 and AGN-core rows and
    sections are current;
  - the M5–M8b and R0 sections are marked done;
  - N3's old-pilot AGN reasoning is marked superseded.
- **2026-10-09 (results, 30):** A3d: the AGN bottleneck is consistent
  with a first-order-like energy–entropy transition in the galaxy-wide
  dust2 level at β* ≈ 0.015–0.02 (the components overlap). The uniform
  dust2 shift is already in the sweep. Proposed: A3b gains a +G arm, a
  generic exact scale (group) move per bounded field about its bound.
- **2026-10-09 (results, 29):** A3a: the AGN bottleneck's memory is a
  galaxy-wide dust2 level that does not relax within 160+ sweeps, while
  passages last 6–23 sweeps. Local-update allocation (A3c) is dropped. A3d
  (CPU) tests for two coexisting states; if they exist, a path, a
  reference or a state-jumping move is the relevant line.
- **2026-10-09 (results, 28):** Astra's audit. Stale entries fixed:
  - the N1/N2 rows now describe the new AGN pilot;
  - V1 (diagonal q) is marked stopped;
  - R1 is standalone;
  - D1 is folded into V2a and P1 into A3a.

  Phase 3b restored: A3 (bottleneck relaxation and temperature-dependent
  local updates, AGN host) and V2 (structured reference). NCMC and
  optimized paths are recorded as escalation options.
- **2026-10-09 (results, 27):** N2/N1 on the new AGN pilot:
  - the pooled weights are stable (time halves 1.4 nats apart, against 8
    before), but the origin groups still differ by 7 nats through
    β 0.005–0.47 (memory);
  - with the measured cost model, NRST is ~1.0–1.2× the best NRPT in ideal
    tours, and is no longer hurt by the time-half weights;
  - N3c can run. Both drivers stay limited by local relaxation (pilot 0
    tours against 32–49 ideal).
- **2026-10-09 (results, 26):** new AGN pilot:
  - the same failure as the old one: Λ 22.9, 0 tours against 32 with ideal
    swaps, ~1 sd origin memory in galaxy-wide coordinates;
  - details in `history.md` §3.9.
  - V0c on the AGN host is not run (#26 stopped).
  - Cells now live in `scripts/cells/`.
  - Next: N2 and N1 on the new pilot (CPU), the CPU tests, then N3a.
- **2026-10-08 (results, 25):** the user accepts the 0.7× ESS allowance.
  N3 implemented (not yet run):
  - the weight gain is 0.3 (numpy toy);
  - the validation gates on the occupancy implied by directional
    acceptance (exact identity up/down = Z_{k+1}w_{k+1}/(Z_k w_k)); the
    measured occupancy is reported;
  - NRPT's batch loop is not refactored (NRST has its own).
- **2026-10-08 (results, 24):** N3 design revised after review
  (revision 2):
  - N3 is a screen; adoption moves to E1.
  - ratio-estimator ESS; lifted regeneration atom; frozen validation
    segment;
  - the claim that online weights escape origin memory is withdrawn;
  - per-chain jitter; dispersed start including both ends; warmup-end
    snapshot.
  - Allowed ESS trade: the user's decision.
- **2026-10-08 (results, 23):** new AGN pilot running (native-scale data,
  SMC screen; the user added Fe II UV and the Balmer continuum as free
  amplitudes). N3 design written (`todo/n3_nrst_design.md`): NRPT warmup
  → conversion → online weights → NRST production; steps N3-T, N3a–c.
- **2026-10-08 (results, 22):** N3 restated as one procedure for both
  images (adopt only if it wins on the TNG galaxy and does not lose on the
  AGN host); N1/N2 rerun on the new AGN pilot first.
- **2026-10-08 (results, 21):** V0c (TNG): the diagonal q leg is as long as
  the prior path → #26 stopped by its gate (level-coupled q to ideas).
  S3a: measured NRST sweep costs confirm N3 (~10–19 ideal tours vs 0–2).
  Next GPU job: the new AGN pilot; next code: N3.
- **2026-10-08 (results, 20):** Fe II tested (M5 variants): UV +6 χ²
  (z +15, i +4, VIS −13), optical 0; not added. z's core excess cannot be
  a spectral feature (anything adding flux in z also adds it in VIS);
  candidate cause: quasar variability between DECam epochs (Euclid bands
  agree with each other, DECam bands do not). AGN pilot model: current sm
  with the SMC AGN screen, native-scale observations; the remaining core
  residual is accepted.
- **2026-10-08 (results, 19):** the user adds a UV Fe II component and
  the SMC AGN screen; the setup builds the native-scale observations
  directly (`to_native`, same phases and σ factors as R0b).
- **2026-10-08 (results, 18):** M8b: no misregistration; the remaining
  core residual is extended structure. Core investigation closed; AGN
  model for the new pilot proposed (SMC screen, Fe II optional).
- **2026-10-08 (results, 17):** M8: z's core excess is point-source flux
  (Fe II UV region); H/J/Y/VIS core residuals are not point-like → M8b.
- **2026-10-08 (results, 16):** M7: SMC AGN screen proposed (+85 χ²,
  no parameter); scattered light not wanted. M8 tests whether the rest of
  the core misfit is point-source flux or PSF width.
- **2026-10-08 (results, 15):** line ratios and added components ruled
  out at first order (M5–M6); the reference paper's model (qsogen) points
  to the AGN extinction curve; M7 tests SMC vs power law and scattered
  light.
- **2026-10-08 (results, 14):** the broad lines' fixed UV-to-Balmer
  ratios added as a candidate cause of the core tension; M5 compares the
  one-parameter extensions on the CPU.
- **2026-10-08 (results, 13):** M4: the AGN core residual is spectral
  (model too blue), not the PSF; candidate model extensions listed for the
  user.
- **2026-10-08 (results, 12):** M1 on native-scale AGN data: the core
  misfit is real, and the bottleneck is a VIS-versus-NIR-core trade-off
  (the user's model-shortfall hypothesis holds) → M4. The GPU after the
  TNG galaxy's V0c: S3a (measured NRST batch cost); the new AGN pilot
  after that.
- **2026-10-08 (results, 11):** M3: per-band noise factors nearly cancel
  (β* ≈ 1.24), so the AGN diagnostics stand approximately. R0 calibration
  replaced by M3's factors (R0b). Next: M1 on native-scale data, then a
  new AGN pilot.
- **2026-10-08 (results, 10):** R0 added (user's suggestion): downscale
  the resampled AGN bands to native scales, with data-found grid phase and
  calibrated σ; preferred interim fix, then a new AGN pilot.
- **2026-10-08 (results, 9):** native AGN images will take time (user):
  the resampling is noted, AGN-host diagnostics are reinterpreted with
  per-band correlated-noise factors (M3), and an interim σ correction is
  available for a new AGN pilot.
- **2026-10-08 (results, 8):** D0d on the AGN host matches the TNG
  galaxy: the shared scale is bound pile-up tied to each field's level, on
  both images. If V0c's Λ_var is not small, the next q follows it.
- **2026-10-08 (results, 7):** M2: the AGN host's images were resampled
  to one grid (correlated noise, miscounted information); proposed native
  pixel scales and a new AGN pilot, the user's decision. D0d (TNG): the
  shared scale is the fields' bound pile-up, posterior structure.
- **2026-10-08 (results, 6):** M1: the AGN core misfit is real (Euclid
  H/J) but the bottleneck is not in the core. χ² ≪ 1 per pixel on the AGN
  host → M2 (noise model); long AGN-host runs wait for it. TNG-galaxy runs
  proceed.
- **2026-10-08 (results, 5):** D0c: the β = 1 dependence is a shared
  per-field scale, not low-rank modes; low-rank q dropped. V0c is the
  deciding #26 measurement and runs now; D0d checks whether the shared
  scale is chain drift or posterior structure.
- **2026-10-08 (results, 4):** added M1 at the user's request: whether
  the AGN host's bottleneck and misfit concentrate in the quasar core (a
  model question) before more sampler work is aimed at them.
- **2026-10-08 (results, 3):** N1 passes NRST on the TNG galaxy (4–18
  ideal tours vs 0–2) but not on the AGN host with realistic weights → N3
  to implement, with online weights. D0b: the diagonal q misses image-wide
  dependence (logzsol, dust2 / tau across pixels) → D0c (linear modes or
  shared scale). V0c shortened and moved off the critical path. A1's
  scope stated as agreed with Astra: slices stay; A/B's broader benefits
  are E2a's question.
- **2026-10-08 (results, 2):** D0: q is calibrated per coordinate; the AGN
  host's λ(1) = 137 is not from variances or offsets → D0b (dependence).
  V0c fixed (chunked reference draws, revision 2026-10-08a) and rerun on
  both images. N1 corrected (NRST rows, cost model). E2a added: whether
  compensated moves belong in the production sweep, judged by cold-chain
  ESS.
- **2026-10-08 (results):** A1 failed its gate (compensated moves dropped
  for the bottleneck; A2 and A1b cancelled). N2: TNG weights adequate, AGN
  weights biased by origin memory; N1 gets time-half weights. Added D0 (q
  calibration, review 1's follow-up) before the V0c verdict. The TNG
  galaxy's V0c is rerun with a lean, resumable function.
