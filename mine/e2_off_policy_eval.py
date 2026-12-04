"""E2 · Off-policy evaluation: IPS, SNIPS, doubly robust, effective sample size — your implementation (run ./check.sh e2).

Before a learned routing policy gets real traffic, estimate what it would have earned on logs
collected by another (behaviour) policy. The lab's pipeline does this for its profile bandit
(`evolve/learn/ope.py`); on the real cluster the estimate (0.82 vs 0.69) matched a randomised
30% canary (0.81 vs 0.71). In simulation the same estimator ranked a system-degrading policy
first, because request-level OPE cannot see how an action changes the load later requests meet.

Rules (all tested). A logged row has x (context), action, propensity mu(action|x) > 0, reward.
`target(row)` returns the target policy's probability distribution over actions as a dict.

- weights: w_i = target(row_i).get(action_i, 0) / propensity_i.
- `ips(rows, target)` = mean(w_i · r_i).
- `snips(rows, target)` = Σ w_i r_i / Σ w_i (0.0 if Σ w_i == 0).
- `dr(rows, target, q)` = mean( Σ_a π(a|x_i) q(x_i, a)  +  w_i · (r_i − q(x_i, action_i)) ).
- `ess(rows, target)` = (Σ w_i)² / Σ w_i² (0.0 if all weights are 0).
- `evaluate(rows, target, q=None, min_ess=50.0)` → dict:
    no rows → {"verdict": "no_data"};
    every propensity ≥ 0.999 → {"verdict": "refuse_deterministic", "n": n};
    otherwise {"n", "ess", "ips", "snips", "dr" (only if q is given), "logged" (mean reward),
    "verdict": "ok" if ess ≥ min_ess else "refuse_low_ess"}.
- `greedy(choose)` (given): wraps a deterministic choose(x) -> action as a target.
- Rows with propensity ≤ 0 raise ValueError (the logging is broken, not the estimator).

API
    greedy(choose) -> target                          (given)
    ips, snips, dr, ess, evaluate
"""
from __future__ import annotations


def greedy(choose):
    """Turn a deterministic policy x -> action into a target distribution."""
    return lambda row: {choose(row["x"]): 1.0}




def ips(rows: list[dict], target) -> float:
    """Inverse propensity scoring: unbiased, high variance."""
    raise NotImplementedError("ips")


def snips(rows: list[dict], target) -> float:
    """Self-normalised IPS: small bias, much lower variance."""
    raise NotImplementedError("snips")


def dr(rows: list[dict], target, q) -> float:
    """Doubly robust: reward model plus an importance-weighted correction of its error."""
    raise NotImplementedError("dr")


def ess(rows: list[dict], target) -> float:
    """Effective sample size of the importance weights."""
    raise NotImplementedError("ess")


def evaluate(rows: list[dict], target, q=None, min_ess: float = 50.0) -> dict:
    """All estimates, with an explicit refusal when the logs cannot answer the question."""
    raise NotImplementedError("evaluate")
