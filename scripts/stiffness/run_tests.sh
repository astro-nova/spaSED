#!/usr/bin/env bash
# Tests of the code the stiffness sequence (scripts/stiffness/overnight.sh) runs. Run on the GPU server before it:
#
#   bash scripts/stiffness/run_tests.sh              # stops at the first failure
#   bash scripts/stiffness/run_tests.sh --run-slow   # extra arguments go to pytest
set -u -o pipefail
cd "$(dirname "$0")/../.."
python -m pytest \
  tests/dev/test_step_ceiling.py tests/dev/test_stiffness_review.py tests/dev/test_stiffness_followup.py \
  tests/dev/test_nrpt_physical.py \
  -x -q "$@"
