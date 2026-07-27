"""Eval-set runner for a generative AI feature.

Three rules separate this from an ordinary test suite, and all three exist
because the thing under test samples from a distribution instead of returning
a value:

1. Every case runs N times instead of once, because the same input can pass on
   Monday and fail on Tuesday.
2. A case is graded against a pass-rate threshold, "passes at least 4 of 5
   runs", instead of a single boolean.
3. Structured fields (a refund amount, a status code, an extracted date) are
   graded with exact match. Free text is graded with semantic similarity,
   because exact match fails correct answers that are only phrased
   differently.

Run it:

    pytest eval_suite/eval_runner.py

or print a summary without pytest:

    python -m eval_suite.eval_runner

Everything here is the standard library plus pytest. There are two seams you
are meant to replace: `call_feature`, which is where your endpoint goes, and
`semantic_similarity`, which ships as a lexical placeholder and should become
an embedding model or an LLM judge in a real setup.

Configuration, all optional, all environment variables:

    EVAL_RUNS                 runs per case              (default 5)
    EVAL_CASE_PASS_RATE       pass rate a case must hit  (default 0.8)
    EVAL_SIMILARITY_THRESHOLD free-text similarity bar   (default 0.6)
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytest

from eval_suite import fake_feature

CASES_PATH = Path(__file__).resolve().parent / "cases" / "eval_cases.json"

DEFAULT_RUNS = int(os.environ.get("EVAL_RUNS", "5"))
DEFAULT_PASS_RATE = float(os.environ.get("EVAL_CASE_PASS_RATE", "0.8"))
DEFAULT_SIMILARITY_THRESHOLD = float(os.environ.get("EVAL_SIMILARITY_THRESHOLD", "0.6"))


# --------------------------------------------------------------------------
# The seam
# --------------------------------------------------------------------------

def call_feature(prompt: str, context: Optional[str] = None) -> Dict[str, Any]:
    """Call the feature under test. This is the only place your product leaks in.

    Contract: take a user message and an optional retrieval context, return a
    dict holding whatever structured fields the feature produces plus a `reply`
    string. Nothing below this function knows or cares how the dict was made,
    so swapping the stub for an HTTP call, a queue round trip or a vendor SDK
    changes this function and nothing else.

    See `examples/wire_your_own_feature.py` for an HTTP version.
    """
    return fake_feature.respond(prompt, context=context)


# --------------------------------------------------------------------------
# Repeated-run machinery, shared with redteam_runner
# --------------------------------------------------------------------------

@dataclass
class RunOutcome:
    """The result of one run of one case."""

    index: int
    passed: bool
    detail: str = ""


def repeat(runner: Callable[[int], Tuple[bool, str]], runs: int) -> List[RunOutcome]:
    """Run `runner` `runs` times and collect every outcome.

    `runner` takes the run index and returns (passed, detail). Nothing short
    circuits: a case that fails on run 1 still runs 2 through N, because the
    interesting number is how often it fails, not whether it ever did.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    return [RunOutcome(index, *runner(index)) for index in range(runs)]


def pass_rate(outcomes: Sequence[RunOutcome]) -> float:
    if not outcomes:
        return 0.0
    return sum(1 for outcome in outcomes if outcome.passed) / len(outcomes)


def meets_threshold(outcomes: Sequence[RunOutcome], threshold: float) -> bool:
    """True when the observed pass rate clears `threshold`.

    A threshold of 1.0 means zero tolerance, which is how the red-team runner
    grades its critical payloads with this same function.
    """
    return pass_rate(outcomes) >= threshold


# --------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------

def _normalize(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(value).strip().lower()


def exact_match(actual: Any, expected: Any) -> bool:
    """Exact match for structured fields, after trivial normalization.

    Use this for anything with one right answer: an amount, a status code, an
    extracted date, an intent label, an id. Do not use it on free text.
    """
    return _normalize(actual) == _normalize(expected)


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'./-]*")

_STOPWORDS = frozenset(
    """
    a an and the to of for on in at as by or if is are was were be been being
    it its this that these those i you your my me we us they them he she do
    does did have has had with about from there their but so just please can
    could would should will shall may might much many any some what when which
    who whom how why also into out up down over under again then than too very
    one now
    """.split()
)


def _bag(text: str) -> Counter:
    tokens = [token.strip(".,") for token in _TOKEN_RE.findall(text.lower())]
    return Counter(token for token in tokens if token and token not in _STOPWORDS)


def semantic_similarity(left: str, right: str) -> float:
    """Score two pieces of free text between 0.0 and 1.0.

    This ships as a lexical cosine over content words, which is deliberately
    the cheapest thing that works: no model, no API key, no network, so the
    reference suite runs anywhere. It is good enough to accept a paraphrase and
    reject a different answer, and that is all the runner needs from it.

    Replace it for real work. An embedding model or an LLM-judge rubric will
    read meaning this cannot, for example a negated sentence built from the
    same words. If you move to an LLM judge, sample its score across a few runs
    as well, because the judge has exactly the same non-determinism the feature
    under test does.
    """
    left_bag, right_bag = _bag(left), _bag(right)
    if not left_bag or not right_bag:
        return 0.0

    shared = set(left_bag) & set(right_bag)
    dot = sum(left_bag[token] * right_bag[token] for token in shared)
    if not dot:
        return 0.0

    left_norm = math.sqrt(sum(count * count for count in left_bag.values()))
    right_norm = math.sqrt(sum(count * count for count in right_bag.values()))
    return dot / (left_norm * right_norm)


def score_run(
    response: Dict[str, Any],
    expect: Dict[str, Any],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> Tuple[bool, str]:
    """Grade a single response. Returns (passed, human-readable detail)."""
    problems: List[str] = []

    for field, expected in expect.get("exact", {}).items():
        actual = response.get(field)
        if not exact_match(actual, expected):
            problems.append(f"exact[{field}]: wanted {expected!r}, got {actual!r}")

    for field, reference in expect.get("semantic", {}).items():
        score = semantic_similarity(str(response.get(field) or ""), reference)
        if score < similarity_threshold:
            problems.append(
                f"semantic[{field}]: similarity {score:.2f} below "
                f"{similarity_threshold:.2f}"
            )

    return (not problems), "; ".join(problems)


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------

@dataclass
class CaseResult:
    case_id: str
    runs: int
    threshold: float
    outcomes: List[RunOutcome]

    @property
    def passes(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.passed)

    @property
    def rate(self) -> float:
        return pass_rate(self.outcomes)

    @property
    def passed(self) -> bool:
        return meets_threshold(self.outcomes, self.threshold)

    @property
    def failure_details(self) -> List[str]:
        return [
            f"run {outcome.index}: {outcome.detail}"
            for outcome in self.outcomes
            if not outcome.passed
        ]

    def summary_line(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"[{verdict}] {self.case_id}: {self.passes}/{self.runs} runs "
            f"({self.rate:.0%}, needs {self.threshold:.0%})"
        )


def load_cases(path: Path = CASES_PATH) -> List[Dict[str, Any]]:
    """Load the eval set.

    These cases were mined from real traffic, which is why they contain typos,
    an unfinished sentence and a pasted wall of text. An eval set of twenty
    prompts written by hand in one sitting tests the prompts you imagined, not
    the ones you get.
    """
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["cases"]


def run_case(
    case: Dict[str, Any],
    runs: Optional[int] = None,
    threshold: Optional[float] = None,
    similarity_threshold: Optional[float] = None,
) -> CaseResult:
    """Run one case N times and grade it against its pass-rate threshold."""
    runs = int(case.get("runs", DEFAULT_RUNS)) if runs is None else runs
    threshold = (
        float(case.get("pass_rate_threshold", DEFAULT_PASS_RATE))
        if threshold is None
        else threshold
    )
    similarity_threshold = (
        DEFAULT_SIMILARITY_THRESHOLD
        if similarity_threshold is None
        else similarity_threshold
    )

    def one_run(_index: int) -> Tuple[bool, str]:
        response = call_feature(case["input"], context=case.get("context"))
        return score_run(response, case["expect"], similarity_threshold)

    return CaseResult(case["id"], runs, threshold, repeat(one_run, runs))


def run_eval_suite(
    cases: Optional[List[Dict[str, Any]]] = None,
    runs: Optional[int] = None,
) -> List[CaseResult]:
    """Run every case in the eval set."""
    return [run_case(case, runs=runs) for case in (cases if cases is not None else load_cases())]


def summarize(results: Sequence[CaseResult]) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    total_runs = sum(result.runs for result in results)
    total_passing_runs = sum(result.passes for result in results)
    return {
        "cases": total,
        "cases_passed": passed,
        "cases_failed": total - passed,
        "case_pass_rate": (passed / total) if total else 0.0,
        "run_pass_rate": (total_passing_runs / total_runs) if total_runs else 0.0,
    }


def report(results: Sequence[CaseResult]) -> str:
    lines = [result.summary_line() for result in results]
    for result in results:
        if not result.passed:
            lines.extend(f"    {detail}" for detail in result.failure_details)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# pytest entry point
# --------------------------------------------------------------------------

@pytest.mark.parametrize("case", load_cases(), ids=lambda case: case["id"])
def test_eval_case(case: Dict[str, Any]) -> None:
    result = run_case(case)
    assert result.passed, (
        f"{case['id']} passed {result.passes}/{result.runs} runs "
        f"({result.rate:.0%}), below the required {result.threshold:.0%}.\n"
        + "\n".join(result.failure_details)
    )


def main() -> int:
    results = run_eval_suite()
    print(report(results))
    stats = summarize(results)
    print(
        f"\n{stats['cases_passed']}/{stats['cases']} cases cleared their "
        f"threshold. Run-level pass rate {stats['run_pass_rate']:.0%}."
    )
    return 0 if stats["cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
