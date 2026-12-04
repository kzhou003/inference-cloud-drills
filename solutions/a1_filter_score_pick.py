"""A1 · Filter → Score → Pick — reference solution.

Worker-level routing in every serious router (Dynamo's scheduler, llm-d's EPP, the lab router's
`decide.py`) has the same three stages: hard constraints build the feasible set, a cost function
ranks only the feasible workers, and a deterministic pick returns one of them with a record of
why the others were rejected. Dynamo names its rejection reasons in
`lib/router/scheduler/src/filter.rs` (`WorkerEligibilityError`).

Rules (all of them are tested):

- Hard constraints are checked in this fixed order and the FIRST failing one is the reason:
  `unhealthy` → `model` (request.model not in worker.models) → `tenant` (worker.tenants is not
  None and request.tenant not in it) → `kv` (worker.free_kv_blocks < request.kv_blocks).
  A rejected worker never gets a score, however cheap it looks.
- score = w.queue·queue_ms + w.prefill·prefill_ms + w.decode·decode_ms + w.transfer·transfer_ms.
- Stale telemetry: a feasible worker whose `observed_at` is more than `max_age_s` before
  `request.now` is still feasible, but `stale_penalty_ms` is added to its score and its id is
  listed in `Decision.stale`. (Its numbers may be wrong in either direction; penalise, do not trust.)
- Pick the lowest score; ties go to the lexicographically smallest worker_id, so the result does
  not depend on the order of the input list.
- No feasible worker → `Decision.worker_id is None` (the caller queues or sheds the request).
- Negative weights, a negative `max_age_s` or duplicate worker ids raise ValueError.

API
    Worker, Request, Weights                       dataclasses (given)
    select(request, workers, weights, max_age_s=2.0, stale_penalty_ms=1000.0) -> Decision
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Worker:
    worker_id: str
    models: frozenset
    healthy: bool = True
    free_kv_blocks: int = 0
    queue_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    transfer_ms: float = 0.0
    observed_at: float = 0.0          # when the router last refreshed this worker's numbers (s)
    tenants: frozenset | None = None  # None = serves every tenant


@dataclass(frozen=True)
class Request:
    model: str
    kv_blocks: int
    tenant: str = "default"
    now: float = 0.0


@dataclass(frozen=True)
class Weights:
    queue: float = 1.0
    prefill: float = 1.0
    decode: float = 1.0
    transfer: float = 1.0


@dataclass
class Decision:
    worker_id: str | None
    scores: dict = field(default_factory=dict)     # feasible worker_id -> score
    rejected: dict = field(default_factory=dict)   # infeasible worker_id -> reason
    stale: list = field(default_factory=list)      # feasible workers whose telemetry was stale


def select(request: Request, workers: list[Worker], weights: Weights, max_age_s: float = 2.0,
           stale_penalty_ms: float = 1000.0) -> Decision:
    """Filter, score and pick one worker. See the module docstring for every rule."""
    # Validate first: a negative weight would *reward* queueing, which turns the cost function
    # into a trap that no amount of tuning will find.
    if min(weights.queue, weights.prefill, weights.decode, weights.transfer) < 0:
        raise ValueError("weights must be non-negative")
    if max_age_s < 0:
        raise ValueError("max_age_s must be non-negative")
    ids = [w.worker_id for w in workers]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate worker_id")

    d = Decision(worker_id=None)
    for w in workers:
        # Stage 1 · filter. The order matters only for the *reason* we log, but logging the
        # right reason is what makes "why was nothing routable?" answerable at 3 a.m.
        reason = None
        if not w.healthy:
            reason = "unhealthy"
        elif request.model not in w.models:
            reason = "model"
        elif w.tenants is not None and request.tenant not in w.tenants:
            reason = "tenant"
        elif w.free_kv_blocks < request.kv_blocks:
            reason = "kv"
        if reason:
            d.rejected[w.worker_id] = reason
            continue
        # Stage 2 · score, only for feasible workers. Folding the constraints into the score as a
        # big penalty (the "1e9 trick") looks equivalent but is not: with enough weight on another
        # term an infeasible worker wins, and the penalty hides why.
        s = (weights.queue * w.queue_ms + weights.prefill * w.prefill_ms
             + weights.decode * w.decode_ms + weights.transfer * w.transfer_ms)
        if request.now - w.observed_at > max_age_s:
            # Telemetry older than the refresh budget: the worker may have filled up since. Keep
            # it routable (dropping it would turn a slow metrics pipeline into an outage) but make
            # it lose to any worker we have fresh numbers for.
            s += stale_penalty_ms
            d.stale.append(w.worker_id)
        d.scores[w.worker_id] = s
    if d.scores:
        # Stage 3 · pick. (score, id) makes ties deterministic and order-independent; Dynamo
        # breaks ties uniformly at random instead, and seeds the RNG when it needs replay.
        d.worker_id = min(d.scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
    d.stale.sort()
    return d
