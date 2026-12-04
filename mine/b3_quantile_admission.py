"""B3 · Output-length quantile reservation: shrunk quantiles, coverage test, reservation gate — your implementation (run ./check.sh b3).

At arrival the router knows the prompt length and the client's ceiling (max_tokens) but not the
real output length (OSL). Reserving the ceiling wastes KV; reserving nothing lets the engine
over-admit and preempt. Reserving `prompt + q_p(OSL | task)` is the knob between them (URSA's
quantile reservation; the lab's `Decider.reserve_for`). Measured on the lab cluster (2 replicas,
16 req/s overload): no reservation 24% SLO attainment, ceiling 12%, p50 76%, p90 59%.

Rules (all tested):

- `quantile(xs, q)`: linear interpolation between order statistics (given).
- `fit_table(samples, qs, n0)`: samples are (task, osl). For every task and for "*" (all samples
  pooled), value_q = w·quantile(task) + (1-w)·quantile(pooled) with w = n_task / (n_task + n0).
  "*" uses w = 1. Returns {task: {q: value, "n": count}}. No samples → ValueError.
- `coverage(table, holdout, q)`: per task (and "*"), the share of holdout osl ≤ the table value
  used for that task (unknown tasks use "*"). Returns {task: (coverage, n)}.
- `passes(cov_report, q, tol)`: fails only on SIGNIFICANT under-coverage: a task fails when
  coverage + 1.645·sqrt(q(1-q)/n) < q - tol. Over-coverage never fails (it only wastes KV).
- `reserve_tokens(isl, ceiling, task, table, q)` = isl + min(ceiling, table[task or "*"][q]),
  rounded up to an int.
- `Gate(capacity)`: `admit(req_id, tokens)` succeeds if reserved + tokens ≤ capacity, OR if the
  gate holds nothing (a request larger than the whole budget must still be able to run alone).
  `release(req_id)` frees it (False if unknown). Duplicate ids are rejected.

API
    quantile(xs, q) -> float                            (given)
    fit_table(samples, qs=(0.5, 0.9, 0.99), n0=10) -> dict
    coverage(table, holdout, q) -> dict[str, tuple[float, int]]
    passes(cov_report, q, tol=0.05) -> bool
    reserve_tokens(isl, ceiling, task, table, q) -> int
    Gate(capacity).admit(req_id, tokens) -> bool ; .release(req_id) -> bool ; .reserved
"""
from __future__ import annotations

import math


def quantile(xs, q: float) -> float:
    """Linear-interpolated quantile of a non-empty sequence."""
    xs = sorted(xs)
    if not xs:
        raise ValueError("empty")
    k = (len(xs) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return float(xs[f]) if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def fit_table(samples, qs=(0.5, 0.9, 0.99), n0: int = 10) -> dict:
    """Per-task OSL quantiles shrunk toward the pooled distribution."""
    raise NotImplementedError("fit_table")


def coverage(table: dict, holdout, q: float) -> dict:
    """Share of holdout outputs that fit inside the reserved quantile, per task and overall."""
    raise NotImplementedError("coverage")


def passes(cov_report: dict, q: float, tol: float = 0.05) -> bool:
    """True unless some task is significantly under-covered."""
    raise NotImplementedError("passes")


def reserve_tokens(isl: int, ceiling: int, task: str, table: dict, q: float) -> int:
    """KV tokens to hold for one request at arrival."""
    raise NotImplementedError("reserve_tokens")


class Gate:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._held: dict[str, int] = {}

    @property
    def reserved(self) -> int:
        return sum(self._held.values())

    def admit(self, req_id: str, tokens: int) -> bool:
        """Hold `tokens` of KV for req_id if the budget allows."""
        raise NotImplementedError("Gate.admit")

    def release(self, req_id: str) -> bool:
        """Free a finished request's reservation."""
        raise NotImplementedError("Gate.release")
