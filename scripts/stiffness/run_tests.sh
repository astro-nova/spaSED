#!/usr/bin/env bash
# Tests of the code the stiffness sequence (scripts/stiffness/overnight.sh) runs. Run on the GPU server before it:
#
#   bash scripts/stiffness/run_tests.sh              # stops at the first failure; the next call resumes from it
#   bash scripts/stiffness/run_tests.sh --sw-reset   # forget the last failure and run everything from the start
#   bash scripts/stiffness/run_tests.sh --run-slow   # extra arguments go to pytest
#
# Stepwise (pytest --sw): after a fix, the tests that passed before the failing one are not rerun. If the fix touched
# code those tests use, run with --sw-reset (or name them).
#
# Deterministic GPU operations: the exact-resume tests compare runs bitwise, and the server GPU varies between
# identical runs without this (summation order; history 2026-12-20, scripts/archive/stiffness/resume_divergence.py).
set -u -o pipefail
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true"
cd "$(dirname "$0")/../.."
python -m pytest \
  tests/dev/test_step_ceiling.py tests/dev/test_adaptive_replay.py \
  tests/dev/test_stiffness_review.py tests/dev/test_stiffness_followup.py \
  tests/dev/test_nrpt_physical.py tests/mock_galaxy/test_mock_galaxy.py \
  --sw -q "$@"
