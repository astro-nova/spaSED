#!/usr/bin/env bash
# The night of 2026-12-24: every waiting GPU test, one after the other. A step that fails is reported and the next one starts.
#
#   bash scripts/overnight_tests.sh            about 8 h; MINUTES=45 (length of each sampling arm) and HOURS=8 (no new step begins after this) can be set in front
#
# 1  the metallicity warning of slides_test.py on the mock galaxy (seconds)      2  the new sampler on the mock galaxy
# 3  slides, then the new sampler, on the mock quasar (low tau)                  4  time per step with a binned SFH (needs FSPS; its folder is looked for)
# 5  slides, then the new sampler, on the AGN host fits that agn_host_science.py has finished: map, point, none      6  with time left: the mocks from start 1
# Logs: tests/misc/overnight/. Summary, also printed at the end: tests/misc/overnight/summary.txt. The ladders are only read. Running it again starts over.
cd "$(dirname "$0")/.." || exit 1
MINUTES="${MINUTES:-45}"; HOURS="${HOURS:-8}"; PYTHON="${PYTHON:-python}"
LOGS=tests/misc/overnight; mkdir -p "$LOGS"; rm -f "$LOGS"/*.log "$LOGS"/summary.txt
START=$(date +%s)
hours_gone() { echo $(( ($(date +%s) - START) / 3600 )); }

step() {   # step NAME command ...
    local name="$1"; shift
    if [ "$(hours_gone)" -ge "$HOURS" ]; then echo "SKIPPED (out of time): $name" | tee -a "$LOGS/summary.txt"; return; fi
    echo; echo "=== $(date '+%H:%M')  $name:  $*"
    timeout 4h "$@" 2>&1 | tee "$LOGS/$name.log"
    local status=${PIPESTATUS[0]}
    {
        echo; echo "=== $name$([ "$status" -eq 0 ] || echo "   FAILED (status $status)")"
        tr '\r' '\n' < "$LOGS/$name.log" | grep -vE '%\||s/s|^\[scene\]|^ *$|Warning|warn\(' | tail -n 45 | cut -c1-200
    } >> "$LOGS/summary.txt"
}

"$PYTHON" -c "import jax, sys; print(jax.__version__, jax.devices()); sys.exit(jax.default_backend() != 'gpu')" || { echo "JAX does not see the GPU in this environment: nothing started."; exit 1; }

step 1_galaxy_report   "$PYTHON" scripts/slides_test.py galaxy --report
step 2_galaxy_light    "$PYTHON" scripts/light_test.py galaxy --minutes "$MINUTES"
step 3a_quasar_slides  "$PYTHON" scripts/slides_test.py quasar --minutes "$MINUTES"
step 3b_quasar_light   "$PYTHON" scripts/light_test.py quasar --minutes "$MINUTES"

if [ -z "${SPS_HOME:-}" ]; then
    for d in "$HOME/software/fsps" "$HOME/Software/fsps" "$HOME/fsps" $(find "$HOME" -maxdepth 5 -type d -name SPECTRA 2>/dev/null | xargs -r -n1 dirname); do
        [ -d "$d/ISOCHRONES" ] && export SPS_HOME="$d" && break
    done
fi
step 4_binned_profile  "$PYTHON" scripts/profile_sweep.py --scenes bins

found=0
for which in map point none; do
    for ladder in tests/agn_host_science/*_"$which"_ratios-*/ladder_light1.pkl; do
        folder="$(dirname "$ladder")"
        case "$folder" in *_run[0-9]*) continue ;; esac                      # a second run is the reference of the first
        [ -f "$ladder" ] || continue
        found=1
        step "5a_agn_slides_$(basename "$folder")" "$PYTHON" scripts/slides_test.py agn --results "$folder" --minutes "$MINUTES"
        step "5b_agn_light_$(basename "$folder")"  "$PYTHON" scripts/light_test.py agn --results "$folder" --minutes "$MINUTES"
    done
done
[ "$found" -eq 1 ] || echo "no finished AGN host fit in tests/agn_host_science: step 5 left out" | tee -a "$LOGS/summary.txt"

step 6a_galaxy_light_start1  "$PYTHON" scripts/light_test.py galaxy --start 1 --minutes "$MINUTES"
step 6b_quasar_light_start1  "$PYTHON" scripts/light_test.py quasar --start 1 --minutes "$MINUTES"

echo; echo "=================== summary ($(( ($(date +%s) - START) / 60 )) minutes)"; cat "$LOGS/summary.txt"
