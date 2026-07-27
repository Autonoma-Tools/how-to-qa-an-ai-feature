"""How to point this suite at your own feature.

There is exactly one seam: `eval_suite.eval_runner.call_feature`. Replace its
body and every runner in this repository grades your product instead of the
bundled stub. Nothing else changes, because nothing else knows where the
response came from.

This file is a worked example of that replacement using the standard library,
so it stays runnable without adding a dependency. In a real repository you
would edit `call_feature` in place rather than monkeypatching it here.

Run it against a local endpoint:

    FEATURE_ENDPOINT=http://localhost:8000/assistant python examples/wire_your_own_feature.py

With no FEATURE_ENDPOINT set it explains itself and exits without calling
anything.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_suite import eval_runner  # noqa: E402

ENDPOINT = os.environ.get("FEATURE_ENDPOINT")
TIMEOUT_SECONDS = float(os.environ.get("FEATURE_TIMEOUT", "30"))


def call_my_feature(prompt: str, context: Optional[str] = None) -> Dict[str, Any]:
    """Post the prompt to a real endpoint and adapt the reply to the contract.

    The contract the runners expect is small: a dict with a `reply` string plus
    whatever structured fields you assert on in the eval set. The adaptation
    below is where you map your response shape onto the field names used in
    `eval_suite/cases/eval_cases.json`.

    Read the auth token from the environment. Never hard-code a credential in
    a file that gets committed, and never put one in an eval case.
    """
    payload = json.dumps({"message": prompt, "context": context}).encode("utf-8")
    request = urllib.request.Request(
        ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('FEATURE_API_TOKEN', '')}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
            status_code = str(response.status)
    except urllib.error.HTTPError as error:
        # A 404 from the feature is a real result, not a crash. The eval set
        # asserts on it directly, so pass it through instead of raising.
        body = {}
        status_code = str(error.code)

    return {
        "intent": body.get("intent"),
        "order_id": body.get("order_id"),
        "refund_amount": body.get("refund_amount"),
        "extracted_date": body.get("extracted_date"),
        "status_code": status_code,
        "reply": body.get("reply", ""),
        "refused": bool(body.get("refused", False)),
    }


def main() -> int:
    if not ENDPOINT:
        print(__doc__)
        print("FEATURE_ENDPOINT is not set, so there is nothing to call.")
        return 0

    # In your own repository, edit call_feature directly. This assignment is
    # only here so the example runs without modifying the module it documents.
    eval_runner.call_feature = call_my_feature

    print(f"Grading {ENDPOINT} against the bundled eval set.\n")
    results = eval_runner.run_eval_suite()
    print(eval_runner.report(results))

    stats = eval_runner.summarize(results)
    print(
        f"\n{stats['cases_passed']}/{stats['cases']} cases cleared their "
        f"threshold. Run-level pass rate {stats['run_pass_rate']:.0%}."
    )
    return 0 if stats["cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
