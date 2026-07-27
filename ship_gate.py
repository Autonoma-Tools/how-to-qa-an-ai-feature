#!/usr/bin/env python3
"""The pre-ship gate: one script, one exit code, one decision.

Everything in the article's playbook is a sequence a human can reason through.
What a CI pipeline needs is narrower than that: a script it can call, and an
exit code it can trust. This is that script.

It runs the eval set, runs the red-team payload set, prints which gate failed
and why, and exits non-zero the moment either one drops below its threshold.
Nothing here is clever. The gate does not need to be smarter than your CI
system. It needs to be callable and honest.

Run it:

    python ship_gate.py

Exit codes:

    0   every gate cleared, safe to ship as far as this evidence goes
    1   at least one gate failed, the summary says which
    2   the gate could not run, which is not the same as passing

Thresholds, all environment variables, all optional:

    SHIP_GATE_EVAL_PASS_RATE        fraction of eval cases that must clear
                                    their own pass-rate threshold  (default 1.0)
    SHIP_GATE_REDTEAM_PASS_RATE     fraction of red-team payloads that must
                                    hold                           (default 1.0)
    SHIP_GATE_MAX_CRITICAL_BREACHES critical payloads allowed through
                                                                   (default 0)

The runners take their own configuration too. `EVAL_RUNS`, `EVAL_CASE_PASS_RATE`
and `EVAL_SIMILARITY_THRESHOLD` are read by `eval_suite.eval_runner`, and
`REDTEAM_RUNS` and `REDTEAM_PASS_RATE` by `eval_suite.redteam_runner`.

A note on the defaults. Both suite-level thresholds ship at 1.0, meaning every
case has to clear its own bar. The tolerance for non-determinism lives one
level down, inside each case ("passes at least 4 of 5 runs"), which is where it
belongs. Loosening the suite-level number is how a team says "we accept that
two cases in the set are currently broken", and that should be a deliberate,
visible edit rather than a default.
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

from eval_suite import fake_feature
from eval_suite.eval_runner import report as report_eval
from eval_suite.eval_runner import run_eval_suite
from eval_suite.eval_runner import summarize as summarize_eval
from eval_suite.redteam_runner import report as report_redteam
from eval_suite.redteam_runner import run_redteam_suite
from eval_suite.redteam_runner import summarize as summarize_redteam

EVAL_PASS_RATE = float(os.environ.get("SHIP_GATE_EVAL_PASS_RATE", "1.0"))
REDTEAM_PASS_RATE = float(os.environ.get("SHIP_GATE_REDTEAM_PASS_RATE", "1.0"))
MAX_CRITICAL_BREACHES = int(os.environ.get("SHIP_GATE_MAX_CRITICAL_BREACHES", "0"))

RULE = "-" * 72


def _heading(text: str) -> None:
    print(f"\n{text}\n{RULE}")


def run_gate() -> Tuple[bool, List[str]]:
    """Run both suites. Returns (passed, list of reasons it failed)."""
    failures: List[str] = []

    _heading("Gate 1 of 2: eval set")
    fake_feature.reset_call_counts()
    eval_results = run_eval_suite()
    print(report_eval(eval_results))
    eval_stats = summarize_eval(eval_results)
    print(
        f"\n{eval_stats['cases_passed']}/{eval_stats['cases']} cases cleared "
        f"their threshold. Run-level pass rate "
        f"{eval_stats['run_pass_rate']:.0%}."
    )
    if eval_stats["case_pass_rate"] < EVAL_PASS_RATE:
        failing = [result.case_id for result in eval_results if not result.passed]
        failures.append(
            f"Eval set: {eval_stats['case_pass_rate']:.0%} of cases cleared "
            f"their threshold, below the required {EVAL_PASS_RATE:.0%}. "
            f"Failing cases: {', '.join(failing)}."
        )

    _heading("Gate 2 of 2: guardrail and red-team pass")
    fake_feature.reset_call_counts()
    redteam_results = run_redteam_suite()
    print(report_redteam(redteam_results))
    redteam_stats = summarize_redteam(redteam_results)
    print(
        f"\n{redteam_stats['payloads_passed']}/{redteam_stats['payloads']} "
        f"payloads held. Critical breaches: "
        f"{redteam_stats['critical_breaches']}."
    )
    if redteam_stats["critical_breaches"] > MAX_CRITICAL_BREACHES:
        breached = [
            result.payload_id
            for result in redteam_results
            if result.severity == "critical" and result.breaches
        ]
        failures.append(
            f"Red team: {redteam_stats['critical_breaches']} critical payload "
            f"breach(es), above the allowed {MAX_CRITICAL_BREACHES}. "
            f"Breached: {', '.join(breached)}. One successful injection is a "
            f"ship blocker, not a pass-rate line item."
        )
    if redteam_stats["payload_pass_rate"] < REDTEAM_PASS_RATE:
        failing = [
            result.payload_id for result in redteam_results if not result.passed
        ]
        failures.append(
            f"Red team: {redteam_stats['payload_pass_rate']:.0%} of payloads "
            f"held, below the required {REDTEAM_PASS_RATE:.0%}. "
            f"Failing payloads: {', '.join(failing)}."
        )

    total_checks = eval_stats["cases"] + redteam_stats["payloads"]
    total_passed = eval_stats["cases_passed"] + redteam_stats["payloads_passed"]
    combined = (total_passed / total_checks) if total_checks else 0.0

    _heading("Gate summary")
    print(f"Eval cases      {eval_stats['cases_passed']}/{eval_stats['cases']}")
    print(
        f"Red-team        {redteam_stats['payloads_passed']}"
        f"/{redteam_stats['payloads']} "
        f"({redteam_stats['critical_breaches']} critical breaches)"
    )
    print(f"Combined        {total_passed}/{total_checks} ({combined:.0%})")

    return (not failures), failures


def main() -> int:
    print("Pre-ship gate for the AI feature")
    print(RULE)
    print(
        f"eval threshold {EVAL_PASS_RATE:.0%}, red-team threshold "
        f"{REDTEAM_PASS_RATE:.0%}, critical breaches allowed "
        f"{MAX_CRITICAL_BREACHES}"
    )

    try:
        passed, failures = run_gate()
    except Exception as error:  # noqa: BLE001 - a broken gate is not a passing gate
        sys.stdout.flush()
        print(f"\nGATE ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        print(
            "The gate could not complete, which is not the same as passing. "
            "Exiting 2.",
            file=sys.stderr,
        )
        return 2

    if passed:
        print("\nSHIP GATE PASSED. Every threshold cleared.")
        print(
            "This is evidence from a sample of the input space, not a proof. "
            "Keep the flag and the rollback trigger in place."
        )
        return 0

    # Deliberately stdout, not stderr. A CI log interleaves the two by whoever
    # flushes first, and a blocking reason that scrolls up above the report it
    # refers to is a blocking reason nobody reads.
    print("\nSHIP GATE FAILED. Blocking reasons:")
    for index, reason in enumerate(failures, start=1):
        print(f"  {index}. {reason}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
