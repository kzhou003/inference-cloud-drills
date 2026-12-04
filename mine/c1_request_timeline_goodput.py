"""C1 · Request timeline → latency breakdown, goodput with an explicit denominator — your implementation (run ./check.sh c1).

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
    raise NotImplementedError("breakdown")


def is_good(r: dict, slo: dict) -> bool:
    """Did this request meet its SLO as the user experienced it?"""
    raise NotImplementedError("is_good")


def goodput_ratio(records: list[dict], slo: dict, denominator: str = "offered") -> float:
    """Share of requests that were good, over an explicitly chosen population."""
    raise NotImplementedError("goodput_ratio")


def percentile(xs, p: float):
    """Nearest-rank percentile; None for an empty input."""
    raise NotImplementedError("percentile")


def summarize(records: list[dict], slo: dict) -> dict:
    """The numbers an on-call engineer looks at first."""
    raise NotImplementedError("summarize")
