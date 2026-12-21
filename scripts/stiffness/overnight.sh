#!/usr/bin/env bash
# Staged sequence for todo/stiffness_remedy_design.md (review 2026-12-20: gated). Run on the GPU server:
#
#   bash scripts/stiffness/run_tests.sh                       # first, separately: the tests of the code run here
#   bash scripts/stiffness/overnight.sh                       # default: GPU health, screen, the toy stages
#   bash scripts/stiffness/overnight.sh screen_retry          # retry + fixed-budget adaptive replay (even after screen exit 1)
#   bash scripts/stiffness/overnight.sh toy_preflight toy_timing toy_control toy_run toy_score  # toy stages only
#   TOY_CAP_HOURS=8 bash scripts/stiffness/overnight.sh health toy_preflight toy_timing toy_control toy_run toy_score
#                                                             # unattended: the comparison runs may use up to 8 h
#   GRID_N=3 PIXEL_SCALE=0.6 bash scripts/stiffness/overnight.sh reduced_generate   # bin all ten bands
#   GRID_N=3 PIXEL_SCALE=0.6 bash scripts/stiffness/overnight.sh reduced_fit dynesty_funnel dynesty_reduced
#   bash scripts/stiffness/overnight.sh reduced   # baseline and capped
#   bash scripts/stiffness/overnight.sh mock:retry            # the four-run test for ONE chosen arm (never by default)
#
# Every stage logs to scripts/stiffness/out/logs/<stage>.log; any non-zero exit stops the sequence (an unhealthy GPU,
# the screen not establishing the calibration rule, an unresolved reference, a run cut short). Stages are resumable.
# The reduced scene needs the user's confirmed grid: GRID_N and PIXEL_SCALE environment variables for
# reduced_generate / reduced_fit (reduced_mock.py prints the choices without them). The four-run test on the full
# mock is run for one arm named on the command line, after the toy and reduced-mock comparisons are read.
# The tolerable runaway rate per transition (validation): 5% (user, 2026-12-20), MAX_RUNAWAY below (an environment
# value overrides it), read by the screen and by scripts/stiffness/common.py (the arms). The screen's validation
# sample follows from it (step_calibration.min_transitions_for: 129 runaway-free transitions for 5% at 3 sigma).
# Deterministic GPU operations for every stage (user, 2026-12-20): without them the server GPU varies between identical
# runs (summation order), so reruns, resumes and the filling control from one frozen state would not repeat. The same
# flag for every stage keeps the timing stage's matched lengths valid. Logged at the start of each stage.
set -u -o pipefail
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true"
export MAX_RUNAWAY="${MAX_RUNAWAY:-0.05}"   # tolerable runaway rate per transition (user, 2026-12-20)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="$ROOT/scripts/stiffness/out/logs"
mkdir -p "$LOG"
STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(health screen toy_preflight toy_timing toy_control toy_run toy_score)
fi

run() {   # run <stage> <command...>; stop the whole sequence on failure
  local stage="$1"; shift
  echo "=== [$stage] $(date '+%F %T') XLA_FLAGS='$XLA_FLAGS' MAX_RUNAWAY=$MAX_RUNAWAY $*" | tee -a "$LOG/$stage.log"
  ( cd "$ROOT" && "$@" ) 2>&1 | tee -a "$LOG/$stage.log"
  local rc=${PIPESTATUS[0]}
  echo "=== [$stage] exit $rc at $(date '+%F %T')" | tee -a "$LOG/$stage.log"
  if [ "$rc" -ne 0 ]; then
    echo "stage $stage did not succeed (exit $rc): stopping; read $LOG/$stage.log" | tee -a "$LOG/$stage.log"
    exit "$rc"
  fi
}

for st in "${STAGES[@]}"; do
  case "$st" in
    health)   # the GPU runs and repeats the basic operations (2026-12-20: cuSolver failed mid-session)
      run health python scripts/stiffness/gpu_health.py ;;
    screen)
      run screen bash -c "cd tests/mock_galaxy && python calibration_screen.py ${MAX_RUNAWAY:+--max-runaway $MAX_RUNAWAY}" ;;
    screen_retry)  # read the saved screen's settings and ceilings, leave its verdict unchanged
      run screen_retry bash -c "cd tests/mock_galaxy && python -u calibration_screen.py --replay-retry" ;;
    toy_preflight|toy_timing|toy_control|toy_run|toy_score)
      if [ "$st" = toy_run ]; then   # remedy arms cannot become eligible without the user's tolerable runaway rate
        run "$st" python -c "import sys; sys.path.insert(0, 'scripts/stiffness'); import common; sys.exit(0 if common.MAX_RUNAWAY is not None else 'MAX_RUNAWAY is unset (the user decides the tolerable runaway rate): stopping before the comparison runs')"
      fi
      if [ "$st" = toy_run ]; then   # TOY_CAP_HOURS: wall-time cap of the comparison runs (default 3; resumable)
        run "$st" python scripts/stiffness/toy_arms.py run --cap-hours "${TOY_CAP_HOURS:-3}"
      else
        run "$st" python scripts/stiffness/toy_arms.py "${st#toy_}"
      fi ;;
    reduced_generate)
      run "$st" python scripts/stiffness/reduced_mock.py --generate --grid-n "${GRID_N:?set GRID_N}" --pixel-scale "${PIXEL_SCALE:?set PIXEL_SCALE}" ;;
    reduced_fit)
      run "$st" python scripts/stiffness/reduced_mock.py --fit --grid-n "${GRID_N:?set GRID_N}" --pixel-scale "${PIXEL_SCALE:?set PIXEL_SCALE}" ;;
    dynesty_funnel)
      run "$st" python scripts/stiffness/dynesty_reference.py --target funnel --n 3 --seeds 0 1 2 ;;
    dynesty_reduced)
      run "$st" python scripts/stiffness/dynesty_reference.py --target reduced --seeds 0 1 2 ;;
    reduced)
      for a in preflight timing control run score; do run "reduced_$a" python scripts/stiffness/reduced_arms.py "$a"; done ;;
    mock:none|mock:capped|mock:retry)
      arm="${st#mock:}"
      run "$st" bash -c "cd tests/mock_galaxy && python repeat_runs.py run --arm $arm --seed-offset 4 --cap-hours 8"
      run "$st" bash -c "cd tests/mock_galaxy && python reproducibility.py --arm $arm --seed-offset 4" ;;
    *)
      echo "unknown stage: $st"; exit 2 ;;
  esac
done
echo "done: logs in $LOG"
