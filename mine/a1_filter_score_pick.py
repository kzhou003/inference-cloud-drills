"""A1 · Filter → Score → Pick — your implementation (run ./check.sh a1).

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
    raise NotImplementedError("select")
