"""C1 · Request timeline → latency breakdown, goodput with an explicit denominator — reference solution.

vLLM records per-request timestamps (arrival, queued, scheduled, first token, last token) and
derives queue / prefill / decode / inference time from them (`RequestStateStats` and
`IterationStats.update_from_finished_request` in vllm/v1/metrics/stats.py). Dashboards that start
from those numbers and get the definitions wrong report a healthy service during an outage.

Rules (all tested):

- `breakdown(r)` for a record dict with keys arrival, scheduled, first_token, last_token (seconds,
  any may be None) and num_output_tokens:
      queue   = scheduled - arrival
      prefill = first_token - scheduled
      ttft    = first_token - arrival        (user-visible; includes queue)
      decode  = last_token - first_token
      tpot    = decode / (num_output_tokens - 1), or None when num_output_tokens < 2
      e2e     = last_token - arrival
  Any value whose inputs are missing is None. Timestamps going backwards raise ValueError.
- `is_good(r, slo)`: status == "ok", finish_reason in {"stop", "length"} (anything else, e.g.
  "abort" or None, is a cut stream even if HTTP said 200), ttft ≤ slo["ttft"] and
  (tpot is None or tpot ≤ slo["tpot"]).
- `goodput_ratio(records, slo, denominator)`:
      "offered"   → good / all records (rejections and failures count against you)
      "admitted"  → good / records whose status != "rejected"
      "completed" → good / records with status == "ok"
  An empty denominator returns 0.0. Unknown denominator → ValueError.
- `percentile(xs, p)`: nearest-rank: the value at rank ceil(p/100 · n) (1-based) of the sorted
  list; p in (0, 100]; empty → None.
- `summarize(records, slo)` → {"ttft_p50", "ttft_p99", "tpot_p99" (over good-status records with
  a value), "goodput_rps" (good count / (max last_token or arrival − min arrival)),
  "offered_ratio", "truncated" (status ok but finish_reason not stop/length)}.

API
    breakdown(r) -> dict ; is_good(r, slo) -> bool ; goodput_ratio(records, slo, denominator) -> float
    percentile(xs, p) -> float | None ; summarize(records, slo) -> dict
"""
from __future__ import annotations

import math

FINISHED_OK = {"stop", "length"}


def breakdown(r: dict) -> dict:
    """Latency components of one request (seconds)."""
    a, s, f, last = r.get("arrival"), r.get("scheduled"), r.get("first_token"), r.get("last_token")
    seq = [x for x in (a, s, f, last) if x is not None]
    if any(y < x for x, y in zip(seq, seq[1:])):
        # Mixed clocks (router wall time vs engine monotonic time) produce exactly this. Fail loud:
        # a negative queue time averaged into a dashboard hides real queueing.
        raise ValueError("timestamps go backwards")

    def d(x, y):
        return None if x is None or y is None else y - x

    n = r.get("num_output_tokens") or 0
    decode = d(f, last)
    return {"queue": d(a, s), "prefill": d(s, f), "ttft": d(a, f), "decode": decode,
            # n-1 gaps between n tokens: the first token's time is TTFT, not TPOT
            "tpot": (decode / (n - 1)) if (decode is not None and n >= 2) else None,
            "e2e": d(a, last)}


def is_good(r: dict, slo: dict) -> bool:
    """Did this request meet its SLO as the user experienced it?"""
    if r.get("status") != "ok" or r.get("finish_reason") not in FINISHED_OK:
        return False
    b = breakdown(r)
    if b["ttft"] is None or b["ttft"] > slo["ttft"]:
        return False
    return b["tpot"] is None or b["tpot"] <= slo["tpot"]


def goodput_ratio(records: list[dict], slo: dict, denominator: str = "offered") -> float:
    """Share of requests that were good, over an explicitly chosen population."""
    if denominator == "offered":
        pop = records
    elif denominator == "admitted":
        pop = [r for r in records if r.get("status") != "rejected"]
    elif denominator == "completed":
        pop = [r for r in records if r.get("status") == "ok"]
    else:
        raise ValueError(f"unknown denominator {denominator!r}")
    # Each denominator answers a different question. "completed" makes load shedding look free
    # (rejected requests vanish from the ratio), which is why SLO dashboards use "offered" and
    # admission-control tuning compares "offered" before and after.
    if not pop:
        return 0.0
    return sum(1 for r in pop if is_good(r, slo)) / len(pop)


def percentile(xs, p: float):
    """Nearest-rank percentile; None for an empty input."""
    if not 0 < p <= 100:
        raise ValueError("p must be in (0, 100]")
    xs = sorted(xs)
    if not xs:
        return None
    # Nearest rank returns a value that actually occurred, so p99 of 100 samples is the worst
    # but one request, not an interpolation between two. Report n alongside p99: with 50
    # samples "p99" is just the maximum.
    return xs[max(1, math.ceil(p / 100 * len(xs))) - 1]


def summarize(records: list[dict], slo: dict) -> dict:
    """The numbers an on-call engineer looks at first."""
    ok = [r for r in records if r.get("status") == "ok"]
    ttft = [breakdown(r)["ttft"] for r in ok if breakdown(r)["ttft"] is not None]
    tpot = [breakdown(r)["tpot"] for r in ok if breakdown(r)["tpot"] is not None]
    good = sum(1 for r in records if is_good(r, slo))
    t0 = min((r["arrival"] for r in records), default=0.0)
    t1 = max((r.get("last_token") or r["arrival"] for r in records), default=0.0)
    span = t1 - t0
    return {"ttft_p50": percentile(ttft, 50), "ttft_p99": percentile(ttft, 99), "tpot_p99": percentile(tpot, 99),
            "goodput_rps": good / span if span > 0 else 0.0,
            "offered_ratio": goodput_ratio(records, slo, "offered"),
            # HTTP 200 with a cut stream: the client got half an answer. The lab's pod-deletion
            # scenario produced 20 of these with zero non-200 codes.
            "truncated": sum(1 for r in ok if r.get("finish_reason") not in FINISHED_OK)}
