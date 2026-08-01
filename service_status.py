"""
Health and spend reporting for the two paid services this agent depends on:
Anthropic (the reasoning) and Deepgram (the voice).

Two jobs:

1. `explain()` — turn any failure from either provider into one plain
   sentence a person can act on. "Out of credit", "no internet", and "their
   servers are busy" are three completely different problems with three
   different fixes, and a bare stack trace distinguishes none of them.

2. Spend reporting for the `status` screen. The two providers expose very
   different things here, and the difference is worth stating plainly rather
   than papering over:

   - Deepgram publishes a real remaining balance, but only to a key with
     the `billing:read` scope (Admin role).
   - Anthropic has no credit-balance endpoint on the standard API at all —
     cost reporting lives in the Admin API behind a separate `sk-ant-admin`
     key. So what is reported here is this process's own token usage,
     priced from the public rate card. It is an estimate of what this
     session cost, NOT a balance.
"""

import os

# USD per million tokens, (input, output). Only models this agent is likely
# to be pointed at; anything else reports usage without a cost estimate
# rather than guessing at a price and being confidently wrong.
MODEL_PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-5": (5.00, 25.00),
}

# Accumulated across the life of the process, updated by agent.py after every
# model call. Deliberately module-level: the REPL, the voice front-end and
# the status screen are all in one process and should report one number.
_session = {"calls": 0, "input": 0, "output": 0, "cache_read": 0, "cache_write": 0}


def record_usage(usage) -> None:
    """Fold one response's `usage` block into the session totals."""
    _session["calls"] += 1
    _session["input"] += getattr(usage, "input_tokens", 0) or 0
    _session["output"] += getattr(usage, "output_tokens", 0) or 0
    _session["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0
    _session["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0


def session_cost(model: str) -> float | None:
    """Estimated USD for this process so far, or None if the model is unpriced."""
    price = MODEL_PRICES.get(model)
    if price is None:
        return None
    per_input, per_output = price
    # Cache reads bill at ~0.1x input, writes at ~1.25x. Included for
    # correctness even though this agent doesn't enable prompt caching yet.
    return (
        _session["input"] * per_input
        + _session["cache_read"] * per_input * 0.1
        + _session["cache_write"] * per_input * 1.25
        + _session["output"] * per_output
    ) / 1_000_000


def session_usage_summary(model: str) -> str:
    """One line describing this session's Anthropic spend."""
    if not _session["calls"]:
        return "no model calls yet this session"

    tokens = (
        f"{_session['calls']} calls · {_session['input']:,} in / "
        f"{_session['output']:,} out"
    )
    cost = session_cost(model)
    if cost is None:
        return f"{tokens} (no rate on file for {model})"
    return f"{tokens} · ~${cost:.4f}"


def deepgram_balance() -> str:
    """
    Remaining Deepgram credit, or why we couldn't read it.

    Prefers DEEPGRAM_ADMIN_KEY so the key used on every transcription request
    can stay minimally scoped — an Admin key can list all your API keys and
    manage team members, which is far more authority than a speech request
    needs to carry.
    """
    admin_key = os.environ.get("DEEPGRAM_ADMIN_KEY")
    key = admin_key or os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        return "DEEPGRAM_API_KEY not set"

    try:
        from deepgram import DeepgramClient

        dg = DeepgramClient(api_key=key)
        projects = dg.manage.v1.projects.list().projects
        if not projects:
            return "no projects on this account"

        balances = dg.manage.v1.projects.billing.balances.list(
            projects[0].project_id
        ).balances
        if not balances:
            return "no balance records (pay-as-you-go?)"

        return " · ".join(
            f"${getattr(b, 'amount', 0):.2f} {getattr(b, 'units', '')}".strip()
            for b in balances
        )
    except Exception as e:
        if "billing:read" in str(e) or "INSUFFICIENT_PERMISSIONS" in str(e):
            which = "DEEPGRAM_ADMIN_KEY" if admin_key else "DEEPGRAM_API_KEY"
            return (
                f"needs billing:read — {which} lacks it. Create an Admin-role "
                "key at console.deepgram.com and set DEEPGRAM_ADMIN_KEY"
            )
        return explain(e)


def explain(exc: Exception) -> str:
    """
    One actionable sentence for any Anthropic, Deepgram, or network failure.

    Checked most-specific first. The distinction that matters most is
    credit exhaustion vs a bad key vs a transient outage: all three stop the
    agent dead, but only one of them is worth retrying and only one costs
    money to fix.
    """
    name = type(exc).__name__
    text = str(exc)

    # --- no network at all: neither provider will resolve -------------------
    if name in {"APIConnectionError", "ConnectError", "ConnectTimeout"} or (
        "getaddrinfo failed" in text or "Name or service not known" in text
    ):
        return "No network connection — can't reach the API. Check your internet."

    # --- Anthropic (typed exceptions from the SDK) --------------------------
    if name == "AuthenticationError":
        return "Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env."
    if name == "PermissionDeniedError" or "billing" in text.lower():
        return (
            "Anthropic refused the request — usually an exhausted credit "
            "balance. Top up at console.anthropic.com."
        )
    if "credit balance is too low" in text.lower():
        return "Anthropic credit balance is too low. Top up at console.anthropic.com."
    if name == "RateLimitError":
        return "Rate limited by Anthropic. Wait a few seconds and try again."
    if name in {"InternalServerError", "APIStatusError"} and (
        "overloaded" in text.lower() or "529" in text
    ):
        return "Anthropic is overloaded right now. Try again shortly."

    # --- Deepgram (one ApiError type; the status code carries the meaning) --
    status = getattr(exc, "status_code", None)
    if status is not None:
        if status == 401:
            return "Deepgram rejected the API key. Check DEEPGRAM_API_KEY in .env."
        if status == 402:
            return (
                "Deepgram credit exhausted. Add credit at console.deepgram.com."
            )
        if status == 403:
            return f"Deepgram refused the request — missing scope. {text[-160:]}"
        if status == 429:
            return "Rate limited by Deepgram. Wait a few seconds and try again."
        if status >= 500:
            return "Deepgram is having a problem on their end. Try again shortly."

    if name in {"InternalServerError"} or " 5" in text[:40]:
        return "The service is having a problem on its end. Try again shortly."

    return f"{name}: {text[:200]}"
