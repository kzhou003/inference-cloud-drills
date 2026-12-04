"""C2 · Capacity plan: Little's Law, KV blocks, N+1 and surge headroom, P/D break-even — reference solution.

The four capacity questions of the handbook, as arithmetic a planner (or an interviewer) can
check: Fit (does it load), Serve (does it meet the SLO at this rate), Survive (does it still
serve after losing a worker), Upgrade (is there room for a canary / surge pod).

Rules (all tested):

- `inflight(rate, residence_s)` = rate × residence (Little's Law, L = λW). Negative input → ValueError.
- `kv_blocks_needed(rate, residence_s, blocks_per_request, margin)` = ceil(L × blocks × (1 + margin)).
- `replicas(rate, good_rps_per_replica, headroom, n_plus=1, surge=1)` →
      serve   = ceil(rate / (good_rps_per_replica × (1 − headroom)))   (at least 1)
      survive = serve + n_plus
      upgrade = survive + surge
  headroom in [0, 1); good_rps_per_replica > 0, else ValueError.
- `transfer_ms(kv_gib, bandwidth_gib_s, concurrent=1)` = kv_gib / (bandwidth / concurrent) × 1000,
  for kv_gib ≥ 0, bandwidth > 0, concurrent ≥ 1 (else ValueError).
- `max_concurrent_transfers(kv_gib, bandwidth_gib_s, t_max_ms)` = largest integer n with
  transfer_ms(kv_gib, bw, n) ≤ t_max_ms (0 if even one transfer is too slow; kv_gib == 0 → ValueError
  because the answer is unbounded).
- `pd_decision(prefill, decode, single_q, prefill_q, decode_q, transfer, orch)` → dict with
  single = prefill + decode + single_q, disagg = prefill + decode + prefill_q + decode_q + transfer
  + orch, prefer_disagg = disagg < single, and margin_ms = single − disagg. Compute time appears on
  both sides and cancels: only queueing and transfer decide.

API
    inflight, kv_blocks_needed, replicas, transfer_ms, max_concurrent_transfers, pd_decision
"""
from __future__ import annotations

import math


def _nonneg(*xs):
    if any(x < 0 for x in xs):
        raise ValueError("values must be non-negative")


def inflight(rate: float, residence_s: float) -> float:
    """Average number of requests in the system (Little's Law)."""
    _nonneg(rate, residence_s)
    # L = λW holds for any stable system regardless of arrival distribution. It is an AVERAGE:
    # bursts and long-tailed residence times put the instantaneous L far above it, which is why
    # a margin follows and why the planner never sizes for the mean alone.
    return rate * residence_s


def kv_blocks_needed(rate: float, residence_s: float, blocks_per_request: float, margin: float = 0.2) -> int:
    """KV blocks to hold the average in-flight population plus a safety margin."""
    _nonneg(blocks_per_request, margin)
    return math.ceil(inflight(rate, residence_s) * blocks_per_request * (1 + margin))


def replicas(rate: float, good_rps_per_replica: float, headroom: float, n_plus: int = 1, surge: int = 1) -> dict:
    """Replica counts for Serve / Survive / Upgrade."""
    if good_rps_per_replica <= 0 or not 0 <= headroom < 1:
        raise ValueError("need good_rps_per_replica > 0 and 0 <= headroom < 1")
    _nonneg(rate, n_plus, surge)
    # Size on *good* requests per second at the SLO, measured, not on raw tokens/s: a replica
    # pushed to its max throughput is past its goodput cliff (the lab measured 59 good req/s at
    # 96 offered and 5 at 160 on two replicas).
    serve = max(1, math.ceil(rate / (good_rps_per_replica * (1 - headroom))))
    survive = serve + n_plus      # lose one worker and still meet the SLO
    return {"serve": serve, "survive": survive, "upgrade": survive + surge}  # a rollout needs a slot


def transfer_ms(kv_gib: float, bandwidth_gib_s: float, concurrent: int = 1) -> float:
    """Time to move one request's KV when `concurrent` transfers share the link fairly."""
    if kv_gib < 0 or bandwidth_gib_s <= 0 or concurrent < 1:
        raise ValueError("invalid transfer parameters")
    return kv_gib / (bandwidth_gib_s / concurrent) * 1000


def max_concurrent_transfers(kv_gib: float, bandwidth_gib_s: float, t_max_ms: float) -> int:
    """How many transfers can share the link while each stays under t_max_ms."""
    if kv_gib <= 0 or bandwidth_gib_s <= 0:
        raise ValueError("kv_gib and bandwidth must be positive")
    # Solve kv · n / bw · 1000 ≤ t  →  n ≤ t · bw / (1000 · kv). The small epsilon keeps exact
    # boundaries (n · kv / bw · 1000 == t) from losing a unit to float rounding.
    return max(0, math.floor(t_max_ms * bandwidth_gib_s / (1000 * kv_gib) + 1e-9))


def pd_decision(prefill: float, decode: float, single_q: float, prefill_q: float, decode_q: float,
                transfer: float, orch: float) -> dict:
    """Unified vs prefill/decode-disaggregated latency for one request (ms)."""
    single = prefill + decode + single_q
    disagg = prefill + decode + prefill_q + decode_q + transfer + orch
    # For ONE request disaggregation only wins if it removes more queueing (interference) than it
    # adds in transfer + orchestration. The bigger argument for P/D is fleet-level: prefill and
    # decode pools sized and placed independently, on different GPU types if useful.
    return {"single": single, "disagg": disagg, "prefer_disagg": disagg < single, "margin_ms": single - disagg}
