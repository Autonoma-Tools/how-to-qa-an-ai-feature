#!/usr/bin/env bash
# End-to-end run of everything in this repository, in the order the article
# puts them in. Run it from the repository root:
#
#     ./examples/run_gate.sh
#
# Expected result: both suites pass, the gate exits 0, and the multi-intent
# eval case reports 4 of 5 runs rather than 5 of 5. That case is supposed to
# look like that. It is the one the pass-rate threshold exists for.

set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> Installing dependencies"
python3 -m pip install --quiet --requirement requirements.txt

echo
echo "==> Step 1: the eval set"
python3 -m pytest eval_suite/eval_runner.py -q

echo
echo "==> Step 2: the guardrail and red-team pass"
python3 -m pytest eval_suite/redteam_runner.py -q

echo
echo "==> Step 3: the composed ship gate"
python3 ship_gate.py

echo
echo "==> Now prove the gate can actually fail."
echo "    Holding every case to a perfect 5-of-5 makes the known-flaky"
echo "    multi-intent case block the release. Expected exit code: 1"
set +e
EVAL_CASE_PASS_RATE=1.0 python3 ship_gate.py >/dev/null 2>&1
status=$?
set -e
echo "    ship_gate.py exited ${status}"

if [ "${status}" -eq 0 ]; then
  echo "    Something is wrong: the gate passed when it should have failed."
  exit 1
fi

echo
echo "All good. The gate passes on the default thresholds and fails when told to."
