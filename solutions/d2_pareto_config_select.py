"""D2 · Constrained, noise-aware config selection with a Pareto front — reference solution.

The Worker Optimizer's last step: several candidate engine configs, each benchmarked several times
on an isolated worker with a fixed trace. Pick the one to canary. Two things make this harder
than `max(throughput)`: constraints are hard (an OOM-prone config is not "slightly worse"), and
benchmarks are noisy, so a config that met the TTFT SLO once may not meet it reliably.

Rules (all tested):

- `aggregate(runs)`: runs are dicts {config, goodput, ttft_p95, tpot_p95, oom (bool), mem_gib}.
  Group by config and return {config: {"n", "goodput" (mean over runs WITHOUT oom), "ttft_p95"
  (max over all runs), "tpot_p95" (max), "oom_rate" (oom runs / n), "mem_gib" (max)}}. A config
  whose every run OOMed has goodput 0 and ttft_p95 / tpot_p95 = inf.
- `feasible(agg, c)`: c has min_runs, ttft_p95, tpot_p95, max_oom_rate. Feasible iff
  n ≥ min_runs and the worst observed ttft_p95 ≤ c["ttft_p95"] and worst tpot_p95 ≤ c["tpot_p95"]
  and oom_rate ≤ c["max_oom_rate"]. (Worst-case across repeats: the conservative reading of noise.)
- `pareto_front(aggs, names)`: among `names`, the configs not dominated on (goodput ↑,
  ttft_p95 ↓, mem_gib ↓). A dominates B if A is at least as good on all three and strictly better
  on one. Return sorted names.
- `select(runs, c)` → {"choice": best feasible by goodput (ties: lower ttft_p95, then name) or None,
  "feasible": sorted feasible names, "front": pareto_front over feasible, "rejected": {name: reason}}
  with reason the FIRST failing check in the order "runs", "ttft", "tpot", "oom".

API
    aggregate(runs) -> dict ; feasible(agg, c) -> bool ; pareto_front(aggs, names) -> list[str]
    select(runs, c) -> dict
"""
from __future__ import annotations

import math


def aggregate(runs: list[dict]) -> dict:
    """Per-config summary across repeated benchmark runs."""
    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(r["config"], []).append(r)
    out = {}
    for name, rs in by.items():
        ok = [r for r in rs if not r["oom"]]
        out[name] = {
            "n": len(rs),
            # An OOM run has no meaningful goodput; averaging a 0 in would blur "crashes 1 in 3"
            # into "a bit slower". The OOM rate carries that fact separately, as a constraint.
            "goodput": sum(r["goodput"] for r in ok) / len(ok) if ok else 0.0,
            # Max, not mean: the SLO must hold on a bad run too. With 3 repeats the max is a crude
            # upper quantile; with more runs use a bootstrap upper bound instead.
            "ttft_p95": max((r["ttft_p95"] for r in ok), default=math.inf),
            "tpot_p95": max((r["tpot_p95"] for r in ok), default=math.inf),
            "oom_rate": (len(rs) - len(ok)) / len(rs),
            "mem_gib": max(r["mem_gib"] for r in rs),
        }
    return out


def _reason(a: dict, c: dict) -> str | None:
    if a["n"] < c["min_runs"]:
        return "runs"
    if a["ttft_p95"] > c["ttft_p95"]:
        return "ttft"
    if a["tpot_p95"] > c["tpot_p95"]:
        return "tpot"
    if a["oom_rate"] > c["max_oom_rate"]:
        return "oom"
    return None


def feasible(agg: dict, c: dict) -> bool:
    """Does this config meet every hard constraint, reliably?"""
    return _reason(agg, c) is None


def pareto_front(aggs: dict, names) -> list[str]:
    """Configs not dominated on (goodput up, ttft down, memory down)."""
    names = list(names)

    def dominates(a, b):
        A, B = aggs[a], aggs[b]
        ge = A["goodput"] >= B["goodput"] and A["ttft_p95"] <= B["ttft_p95"] and A["mem_gib"] <= B["mem_gib"]
        gt = A["goodput"] > B["goodput"] or A["ttft_p95"] < B["ttft_p95"] or A["mem_gib"] < B["mem_gib"]
        return ge and gt
    # The front is what you show a human: "you can have +8% goodput for +3 GiB, or the same
    # goodput with 40 ms less TTFT". The automatic choice below is one point on it.
    return sorted(n for n in names if not any(dominates(o, n) for o in names if o != n))


def select(runs: list[dict], c: dict) -> dict:
    """Pick the config to canary."""
    aggs = aggregate(runs)
    rejected = {n: _reason(a, c) for n, a in aggs.items() if _reason(a, c)}
    ok = sorted(n for n in aggs if n not in rejected)
    choice = min(ok, key=lambda n: (-aggs[n]["goodput"], aggs[n]["ttft_p95"], n)) if ok else None
    return {"choice": choice, "feasible": ok, "front": pareto_front(aggs, ok), "rejected": rejected}
