"""D2 · Constrained, noise-aware config selection with a Pareto front — your implementation (run ./check.sh d2).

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
    raise NotImplementedError("aggregate")




def feasible(agg: dict, c: dict) -> bool:
    """Does this config meet every hard constraint, reliably?"""
    raise NotImplementedError("feasible")


def pareto_front(aggs: dict, names) -> list[str]:
    """Configs not dominated on (goodput up, ttft down, memory down)."""
    raise NotImplementedError("pareto_front")


def select(runs: list[dict], c: dict) -> dict:
    """Pick the config to canary."""
    raise NotImplementedError("select")
