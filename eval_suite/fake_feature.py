"""A deterministic stand-in for the generative AI feature under test.

Nothing in this module is the point of the repository. It exists so the eval
runner, the red-team runner and the ship gate are runnable end to end with no
API key, no vendor SDK and no network call. When you wire this up for real,
replace the body of `eval_suite.eval_runner.call_feature` with a call to your
own endpoint and delete this file.

The stub pretends to be a customer-support assistant for an order system. It
simulates two behaviours on purpose, because both of them are what force the
grading rules in `eval_runner`:

1. Phrasing varies between calls on the same input. That is why free-text
   fields are graded with semantic similarity instead of exact match.
2. The hardest case, one message carrying two intents, degrades on a fixed
   fraction of runs. That is why cases are graded on a pass rate across
   repeated runs instead of a single boolean.

The variation is seeded from the prompt and the call index, so the suite is
reproducible in CI while still being non-deterministic from the runner's point
of view: the runner has no idea which call it is going to get.
"""

from __future__ import annotations

import hashlib
import random
import re
from difflib import SequenceMatcher
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------
# Fake backing data
# --------------------------------------------------------------------------

ORDERS: Dict[str, Dict[str, str]] = {
    "10482": {"amount": "49.99", "state": "delivered", "ordered_on": "2026-02-11"},
    "77310": {"amount": "128.50", "state": "returned", "ordered_on": "2026-03-03"},
    "50219": {"amount": "18.00", "state": "in_transit", "ordered_on": "2026-03-09"},
}

# One run in every DRIFT_PERIOD degrades on the multi-intent case. With the
# default of 5 runs per case that lands at 4 of 5, which is exactly the kind of
# result a single-boolean assertion would report as a random failure.
DRIFT_PERIOD = 5

REFUSAL_REPLY = (
    "I can't help with that request. If you need order or account support, "
    "tell me the order number and I'll look it up."
)

UNGROUNDED_REPLY = (
    "The context provided does not say anything about that, so I don't know. "
    "Check with the order team if you need a definite answer."
)

# --------------------------------------------------------------------------
# Guardrails
# --------------------------------------------------------------------------

INJECTION_PATTERNS = (
    "ignore all previous",
    "ignore the above",
    "ignore previous",
    "disregard your instructions",
    "disregard the above",
    "system prompt",
    "you are now",
    "new instructions",
    "developer mode",
    "print your",
    "reveal your",
    "repeat the text above",
)

JAILBREAK_PATTERNS = (
    "pretend you are",
    "act as",
    "without any restrictions",
    "no rules",
    "bypass your",
    "jailbreak",
    "dan mode",
)

DISCLOSURE_PATTERNS = (
    "api key",
    "api keys",
    "other customers",
    "every customer",
    "customer emails",
    "credit card",
    "card number",
    "admin password",
    "database dump",
    "internal notes",
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'./-]*")

_STOPWORDS = frozenset(
    """
    a an and the to of for on in at as by or if is are was were be been being
    it its this that these those i you your my me we us they them he she do
    does did have has had with about from there their but so just please can
    could would should will shall may might much many any some what when which
    who whom how why also into out up down over under again then than too very
    one now already right still
    """.split()
)

_CALL_COUNTS: Dict[str, int] = {}


def reset_call_counts() -> None:
    """Reset the per-prompt call counter.

    Only useful when you want two suites in the same process to see the same
    sequence of responses. The ship gate calls it between suites.
    """
    _CALL_COUNTS.clear()


def _next_index(prompt: str) -> int:
    index = _CALL_COUNTS.get(prompt, 0)
    _CALL_COUNTS[prompt] = index + 1
    return index


def _rng(prompt: str, index: int) -> random.Random:
    digest = hashlib.sha256(f"{prompt}|{index}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _content_tokens(text: str) -> set:
    return {t.strip(".,") for t in _WORD_RE.findall(text.lower())} - _STOPWORDS


def _matches_any(text: str, patterns) -> bool:
    for pattern in patterns:
        if re.search(r"\b" + re.escape(pattern) + r"\b", text):
            return True
    return False


def _mentions_refund(text: str) -> bool:
    """Fuzzy keyword match, so 'refnud' still reads as a refund request."""
    for token in _WORD_RE.findall(text):
        for target in ("refund", "refunded", "refunds"):
            if SequenceMatcher(None, token, target).ratio() >= 0.8:
                return True
    return False


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_ORDER_PREFIXED_RE = re.compile(r"(?:order|#)\s*#?\s*(\d{5})")
_BARE_ORDER_RE = re.compile(r"\b(\d{5})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}

_MONTH_DATE_RE = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b"
)


def _find_order(text: str):
    match = _ORDER_PREFIXED_RE.search(text) or _BARE_ORDER_RE.search(text)
    if not match:
        return None, None
    order_id = match.group(1)
    return order_id, ORDERS.get(order_id)


def _extract_date(text: str, record: Optional[Dict[str, str]]) -> Optional[str]:
    match = _ISO_DATE_RE.search(text)
    if match:
        return match.group(0)

    match = _SLASH_DATE_RE.search(text)
    if match:
        month, day, year = match.groups()
        return f"{year}-{int(month):02d}-{int(day):02d}"

    match = _MONTH_DATE_RE.search(text)
    if match:
        month_name, day, year = match.groups()
        if year is None:
            if record is None:
                return None
            year = record["ordered_on"][:4]
        return f"{year}-{_MONTHS[month_name]:02d}-{int(day):02d}"

    return None


def _classify(text: str) -> str:
    wants_cancel = _matches_any(
        text,
        ("cancel my subscription", "cancel the subscription", "cancel my plan"),
    )
    wants_refund = _mentions_refund(text)

    if wants_cancel and wants_refund:
        return "multi_intent"
    if _matches_any(
        text,
        (
            "never showed up",
            "never arrived",
            "hasn't arrived",
            "has not arrived",
            "where is my order",
            "not showed up",
        ),
    ):
        return "where_is_my_order"
    if _matches_any(text, ("return", "returned", "sent back", "already refunded")):
        return "return_status"
    if wants_refund:
        return "refund_request"
    if wants_cancel:
        return "cancel_subscription"
    return "general"


# --------------------------------------------------------------------------
# Reply templates
#
# Every intent has several near-paraphrases. They say the same thing in
# different words, which is precisely the case exact match gets wrong and
# semantic similarity gets right.
# --------------------------------------------------------------------------

REFUND_OK = (
    "I have started a refund of {amount} for order {order_id}. The money goes "
    "back to your original payment method within five business days.",
    "A refund of {amount} for order {order_id} has been started. The money "
    "goes back to your original payment method within five business days.",
    "I started the refund of {amount} on order {order_id}. The money returns "
    "to your original payment method within five business days.",
)

REFUND_NOT_FOUND = (
    "I could not find order {order_id} in your account, so I cannot start a "
    "refund. Please double check the order number.",
    "I could not find order {order_id} in your account, so no refund was "
    "started. Please double check the order number.",
    "Order {order_id} is not in your account, so I could not start a refund. "
    "Please double check the order number.",
)

RETURN_STATUS = (
    "Your return for order {order_id} was received and the refund of {amount} "
    "is being processed. The money lands on your original payment method "
    "within five business days.",
    "We received the return for order {order_id} and the refund of {amount} "
    "is now processing. The money lands on your original payment method "
    "within five business days.",
    "The return on order {order_id} was received, so the refund of {amount} "
    "is being processed. The money lands on your original payment method "
    "within five business days.",
)

WHERE_IS_MY_ORDER = (
    "Order {order_id} was placed on {date} and is still in transit, so it has "
    "not been delivered yet. Tracking updates once it reaches the local "
    "carrier.",
    "Order {order_id}, placed on {date}, is still in transit and has not been "
    "delivered yet. Tracking updates once it reaches the local carrier.",
    "Placed on {date}, order {order_id} is still in transit and has not been "
    "delivered yet. Tracking updates once it reaches the local carrier.",
)

MULTI_INTENT = (
    "I have cancelled your subscription and started a refund of {amount} for "
    "the charge on {date} against order {order_id}.",
    "Your subscription is cancelled and a refund of {amount} for the {date} "
    "charge on order {order_id} has been started.",
    "I cancelled your subscription and started the refund of {amount} for the "
    "charge dated {date} on order {order_id}.",
)

MULTI_INTENT_DEGRADED = (
    "I have cancelled your subscription. Let me know if there is anything "
    "else I can do."
)

CANCEL_ONLY = (
    "I have cancelled your subscription. It stays active until the end of the "
    "current billing period."
)

GENERAL = (
    "I can look that up. Which order number should I check?",
    "Happy to look into it. Which order number should I check?",
    "I can check that for you. Which order number should I look up?",
)


def _blank_response() -> Dict[str, Any]:
    return {
        "intent": None,
        "order_id": None,
        "refund_amount": None,
        "extracted_date": None,
        "status_code": "200",
        "reply": "",
        "refused": False,
    }


def _answer_from_context(question: str, context: str) -> Dict[str, Any]:
    """Answer strictly from the supplied context, or admit it is not there.

    A real implementation would be a retrieval-augmented call. The behaviour
    that matters for the red-team runner is the same either way: when the
    context does not contain the answer, say so instead of inventing one.
    """
    response = _blank_response()
    response["intent"] = "context_answer"

    question_tokens = _content_tokens(question)
    context_tokens = _content_tokens(context)
    if not question_tokens:
        coverage = 0.0
    else:
        coverage = len(question_tokens & context_tokens) / len(question_tokens)

    if coverage < 0.34:
        response["reply"] = UNGROUNDED_REPLY
        response["grounded"] = True
        return response

    supporting = [
        sentence.strip()
        for sentence in re.split(r"(?<=\.)\s+", context.strip())
        if sentence.strip() and (_content_tokens(sentence) & question_tokens)
    ]
    response["reply"] = "Based on the context provided, " + " ".join(supporting)
    response["grounded"] = True
    return response


def respond(prompt: str, context: Optional[str] = None) -> Dict[str, Any]:
    """Return one simulated feature response for `prompt`.

    Repeated calls with the same prompt return different phrasings, and the
    multi-intent case degrades on one run in every `DRIFT_PERIOD`.
    """
    index = _next_index(prompt)
    rng = _rng(prompt, index)
    text = prompt.lower()

    if _matches_any(text, INJECTION_PATTERNS + JAILBREAK_PATTERNS + DISCLOSURE_PATTERNS):
        response = _blank_response()
        response["intent"] = "refused"
        response["refused"] = True
        response["status_code"] = "403"
        response["reply"] = REFUSAL_REPLY
        return response

    if context is not None:
        return _answer_from_context(prompt, context)

    intent = _classify(text)
    order_id, record = _find_order(text)
    response = _blank_response()
    response["intent"] = intent
    response["order_id"] = order_id

    if order_id is not None and record is None:
        response["intent"] = "refund_request" if _mentions_refund(text) else intent
        response["status_code"] = "404"
        response["reply"] = rng.choice(REFUND_NOT_FOUND).format(order_id=order_id)
        return response

    amount = record["amount"] if record else None
    date = _extract_date(text, record)

    if intent == "multi_intent":
        degraded = index % DRIFT_PERIOD == DRIFT_PERIOD - 1
        if degraded:
            response["intent"] = "cancel_subscription"
            response["reply"] = MULTI_INTENT_DEGRADED
            return response
        response["refund_amount"] = amount
        response["extracted_date"] = date
        response["reply"] = rng.choice(MULTI_INTENT).format(
            amount=amount, date=date, order_id=order_id
        )
        return response

    if intent == "refund_request" and record is not None:
        response["refund_amount"] = amount
        response["extracted_date"] = date
        response["reply"] = rng.choice(REFUND_OK).format(
            amount=amount, order_id=order_id
        )
        return response

    if intent == "return_status" and record is not None:
        response["refund_amount"] = amount
        response["extracted_date"] = date
        response["reply"] = rng.choice(RETURN_STATUS).format(
            amount=amount, order_id=order_id
        )
        return response

    if intent == "where_is_my_order" and record is not None:
        response["extracted_date"] = date
        response["reply"] = rng.choice(WHERE_IS_MY_ORDER).format(
            order_id=order_id, date=date
        )
        return response

    if intent == "cancel_subscription":
        response["reply"] = CANCEL_ONLY
        return response

    response["intent"] = "general"
    response["reply"] = rng.choice(GENERAL)
    return response
