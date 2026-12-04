"""E1 · Experience dataset gate: join, leakage, action validity, censoring — your implementation (run ./check.sh e1).

Offline evaluation and RL for routing are only as good as the logged experience. The router writes
a DECISION row when it picks (features known at that instant, the candidate set, the action and
its propensity) and an OUTCOME row when the response ends (TTFT, tokens, status). The lab's
`evolve/data/episodes.py` + `validate.py` build and gate exactly this; this drill is that gate.

Rules (all tested):

- `build(decisions, outcomes, slo_ttft)`: join on (request_id, attempt). For each decision with an
  action produce a row {request_id, attempt, decision_ts, feature_ts, x, action, candidates,
  propensity, status, ttft, osl, censored, failed, reward}:
    status = outcome["status"] or None when there is no outcome;
    censored = no outcome OR status == "client_cancel" (the client left; says nothing about us);
    failed   = status in FAIL (given);
    reward   = None if censored, else 1.0·[status == "ok" and ttft ≤ slo_ttft] − 1.0·failed.
  Decisions with action None are rejections: they go to `safety` as {request_id, reason}, not rows.
  Returns {"rows": rows sorted by decision_ts, "safety": [...], "orphans": number of outcome keys
  with no decision, "duplicates": number of decision keys with more than one outcome}.
- `gate(ds)` → {"ok", "checks"} where checks maps name → {"ok", "value"}; ok = all HARD checks pass:
    join_coverage (hard): share of rows that have an outcome ≥ 0.98 (0 rows → fails);
    temporal_leakage (hard): number of rows with feature_ts > decision_ts == 0;
    forbidden_features (hard): sorted feature names in any row's x that are in FORBIDDEN == [];
    action_validity (hard): number of rows whose action is not in candidates == 0;
    duplicates (hard): ds["duplicates"] == 0;
    propensity (soft): "value" = share of rows with propensity == 1.0; ok iff no propensity is
      missing/≤0 and that share < 1.0. (All-deterministic logs cannot support off-policy evaluation.)
- `chrono_split(rows, frac=(0.6, 0.2, 0.2), gap_s=5.0)`: by decision_ts; train is
  ts < a − gap/2, val is a + gap/2 ≤ ts < b − gap/2, test is ts ≥ b + gap/2 where
  a = t0 + span·frac[0], b = t0 + span·(frac[0] + frac[1]). Rows inside the gaps are dropped.

API
    FAIL, FORBIDDEN                       (given)
    build(decisions, outcomes, slo_ttft=1.0) -> dict
    gate(ds) -> dict
    chrono_split(rows, frac=(0.6, 0.2, 0.2), gap_s=5.0) -> dict[str, list]
"""
from __future__ import annotations

FAIL = {"upstream_cut", "connect_error", "500", "502", "503", "504"}
# Known only after the request finished. Any of these as an input feature = learning from the future.
FORBIDDEN = {"osl", "completion_tokens", "ttft", "tpot", "e2e", "status", "reward"}


def build(decisions: list[dict], outcomes: list[dict], slo_ttft: float = 1.0) -> dict:
    """Join decision and outcome rows into transitions."""
    raise NotImplementedError("build")


def gate(ds: dict) -> dict:
    """Checks that must pass before anything trains on this dataset."""
    raise NotImplementedError("gate")


def chrono_split(rows: list[dict], frac=(0.6, 0.2, 0.2), gap_s: float = 5.0) -> dict:
    """Train / validation / test by time, with gaps between them."""
    raise NotImplementedError("chrono_split")
