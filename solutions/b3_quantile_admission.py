"""B3 · Output-length quantile reservation: shrunk quantiles, coverage test, reservation gate — reference solution.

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
    if not samples:
        raise ValueError("no samples")
    by: dict[str, list] = {}
    for task, osl in samples:
        by.setdefault(task, []).append(osl)
    pooled = [osl for _, osl in samples]
    table = {"*": {q: quantile(pooled, q) for q in qs} | {"n": len(pooled)}}
    for task, ys in by.items():
        # Shrinkage: a task seen 5 times has a very noisy p90. Pull it toward the pooled p90 in
        # proportion to how little data it has. n0 is "how many samples count as one prior".
        # Note the trade: if tasks differ a lot (code p90 900 vs extract p90 100), heavy shrinkage
        # biases small tasks badly, so n0 should stay small once a task has real traffic.
        w = len(ys) / (len(ys) + n0)
        table[task] = {q: w * quantile(ys, q) + (1 - w) * table["*"][q] for q in qs} | {"n": len(ys)}
    return table


def coverage(table: dict, holdout, q: float) -> dict:
    """Share of holdout outputs that fit inside the reserved quantile, per task and overall."""
    hits: dict[str, list] = {"*": [0, 0]}
    for task, osl in holdout:
        v = table.get(task, table["*"])[q]
        ok = osl <= v
        for k in (task, "*"):
            h = hits.setdefault(k, [0, 0])
            h[0] += ok
            h[1] += 1
    return {k: (h[0] / h[1], h[1]) for k, h in hits.items() if h[1]}


def passes(cov_report: dict, q: float, tol: float = 0.05) -> bool:
    """True unless some task is significantly under-covered."""
    # Why a one-sided test: with n=19 the standard error of a coverage estimate is ~0.07, so a
    # measured 0.79 for a target 0.90 is noise, not a broken predictor (the lab's first gate
    # rejected exactly that). And why one-sided at all: under-coverage means reservations are too
    # small → preemptions; over-coverage (e.g. a task with constant output length always covers
    # 100%) only costs KV and must not block a release.
    for cov, n in cov_report.values():
        se = math.sqrt(q * (1 - q) / n)
        if cov + 1.645 * se < q - tol:
            return False
    return True


def reserve_tokens(isl: int, ceiling: int, task: str, table: dict, q: float) -> int:
    """KV tokens to hold for one request at arrival."""
    pred = table.get(task, table["*"])[q]
    # Never above the ceiling: generation stops there, so reserving more is pure waste.
    return math.ceil(isl + min(ceiling, pred))


class Gate:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._held: dict[str, int] = {}

    @property
    def reserved(self) -> int:
        return sum(self._held.values())

    def admit(self, req_id: str, tokens: int) -> bool:
        """Hold `tokens` of KV for req_id if the budget allows."""
        if req_id in self._held or tokens < 0:
            return False
        # The "empty gate always admits one" rule: a 30K-token request on a worker budgeted at
        # 23K would otherwise wait forever. The engine itself can still run it alone (and will
        # preempt if the estimate was wrong), which beats a request that can never start.
        if self._held and self.reserved + tokens > self.capacity:
            return False
        self._held[req_id] = tokens
        return True

    def release(self, req_id: str) -> bool:
        """Free a finished request's reservation."""
        return self._held.pop(req_id, None) is not None
