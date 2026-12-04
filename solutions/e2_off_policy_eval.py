"""E2 · Off-policy evaluation: IPS, SNIPS, doubly robust, effective sample size — reference solution.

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


def _w(rows, target):
    ws = []
    for r in rows:
        if r["propensity"] is None or r["propensity"] <= 0:
            raise ValueError("propensity must be > 0 for every logged row")
        ws.append(target(r).get(r["action"], 0.0) / r["propensity"])
    return ws


def ips(rows: list[dict], target) -> float:
    """Inverse propensity scoring: unbiased, high variance."""
    ws = _w(rows, target)
    # Each logged reward stands in for 1/mu "copies" of itself under the logging policy; keep only
    # the copies the target would also have produced. Unbiased if mu > 0 wherever pi > 0 (overlap).
    return sum(w * r["reward"] for w, r in zip(ws, rows)) / len(rows)


def snips(rows: list[dict], target) -> float:
    """Self-normalised IPS: small bias, much lower variance."""
    ws = _w(rows, target)
    s = sum(ws)
    # Dividing by Σw instead of n cancels the noise in how many matching actions happened to be
    # logged. Also makes the estimate invariant to adding a constant to all rewards.
    return sum(w * r["reward"] for w, r in zip(ws, rows)) / s if s else 0.0


def dr(rows: list[dict], target, q) -> float:
    """Doubly robust: reward model plus an importance-weighted correction of its error."""
    ws = _w(rows, target)
    tot = 0.0
    for w, r in zip(ws, rows):
        pi = target(r)
        model = sum(p * q(r["x"], a) for a, p in pi.items())
        # If q is right the correction averages to 0; if the weights are right the correction
        # removes q's bias. Either one being right is enough: that is the "doubly".
        tot += model + w * (r["reward"] - q(r["x"], r["action"]))
    return tot / len(rows)


def ess(rows: list[dict], target) -> float:
    """Effective sample size of the importance weights."""
    ws = _w(rows, target)
    sq = sum(w * w for w in ws)
    # 1000 rows where the target agrees with the logger 3% of the time is ~30 rows of evidence.
    # ESS says that out loud; a confidence interval alone often hides it.
    return (sum(ws) ** 2) / sq if sq else 0.0


def evaluate(rows: list[dict], target, q=None, min_ess: float = 50.0) -> dict:
    """All estimates, with an explicit refusal when the logs cannot answer the question."""
    if not rows:
        return {"verdict": "no_data"}
    if all(r["propensity"] is not None and r["propensity"] >= 0.999 for r in rows):
        # A deterministic logger never tried the other actions. No estimator can invent their
        # rewards; any number reported here would be the reward model's opinion, not evidence.
        return {"verdict": "refuse_deterministic", "n": len(rows)}
    out = {"n": len(rows), "ess": ess(rows, target), "ips": ips(rows, target), "snips": snips(rows, target),
           "logged": sum(r["reward"] for r in rows) / len(rows)}
    if q is not None:
        out["dr"] = dr(rows, target, q)
    out["verdict"] = "ok" if out["ess"] >= min_ess else "refuse_low_ess"
    return out
