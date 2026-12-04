"""E1 · Experience dataset gate: join, leakage, action validity, censoring — reference solution.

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
    outs: dict[tuple, list] = {}
    for o in outcomes:
        outs.setdefault((o["request_id"], o.get("attempt", 0)), []).append(o)
    keys = set()
    rows, safety = [], []
    for d in decisions:
        k = (d["request_id"], d.get("attempt", 0))
        keys.add(k)
        if d.get("action") is None:
            # Rejected by admission: there was no routing action to learn from, but dropping these
            # would teach a model that the system never overloads.
            safety.append({"request_id": d["request_id"], "reason": d.get("reject_reason")})
            continue
        o = (outs.get(k) or [None])[0]
        status = o["status"] if o else None
        censored = o is None or status == "client_cancel"
        failed = status in FAIL
        ttft = o.get("ttft") if o else None
        good = status == "ok" and ttft is not None and ttft <= slo_ttft
        rows.append({"request_id": d["request_id"], "attempt": k[1], "decision_ts": d["decision_ts"],
                     "feature_ts": d.get("feature_ts", d["decision_ts"]), "x": d.get("x", {}),
                     "action": d["action"], "candidates": d.get("candidates", []), "propensity": d.get("propensity"),
                     "status": status, "ttft": ttft, "osl": o.get("osl") if o else None,
                     "censored": censored, "failed": failed,
                     # Censored rows keep their place in the dataset (coverage, safety stats) but get
                     # no reward: a cancel is not a failure, and pretending it is biases toward
                     # whatever action clients happened to abandon.
                     "reward": None if censored else float(good) - float(failed)})
    rows.sort(key=lambda r: r["decision_ts"])
    return {"rows": rows, "safety": safety,
            "orphans": sum(1 for k in outs if k not in keys),
            "duplicates": sum(1 for k in keys if len(outs.get(k, [])) > 1)}


def gate(ds: dict) -> dict:
    """Checks that must pass before anything trains on this dataset."""
    rows = ds["rows"]
    n = len(rows)
    checks = {}
    matched = sum(1 for r in rows if r["status"] is not None)
    checks["join_coverage"] = {"ok": n > 0 and matched / n >= 0.98, "value": matched / n if n else 0.0, "hard": True}
    leaks = sum(1 for r in rows if r["feature_ts"] > r["decision_ts"])
    checks["temporal_leakage"] = {"ok": leaks == 0, "value": leaks, "hard": True}
    bad = sorted({k for r in rows for k in r["x"]} & FORBIDDEN)
    checks["forbidden_features"] = {"ok": not bad, "value": bad, "hard": True}
    invalid = sum(1 for r in rows if r["action"] not in r["candidates"])
    checks["action_validity"] = {"ok": invalid == 0, "value": invalid, "hard": True}
    checks["duplicates"] = {"ok": ds["duplicates"] == 0, "value": ds["duplicates"], "hard": True}
    missing = sum(1 for r in rows if r["propensity"] is None or r["propensity"] <= 0)
    det = sum(1 for r in rows if r["propensity"] == 1.0) / n if n else 0.0
    # Soft: deterministic logs are still useful (calibration, supervised predictors), they just
    # cannot evaluate a different policy. The pipeline restricts what it does instead of failing.
    checks["propensity"] = {"ok": missing == 0 and det < 1.0, "value": det, "hard": False}
    return {"ok": all(c["ok"] for c in checks.values() if c["hard"]), "checks": checks}


def chrono_split(rows: list[dict], frac=(0.6, 0.2, 0.2), gap_s: float = 5.0) -> dict:
    """Train / validation / test by time, with gaps between them."""
    rows = sorted(rows, key=lambda r: r["decision_ts"])
    if not rows:
        return {"train": [], "val": [], "test": []}
    t0, t1 = rows[0]["decision_ts"], rows[-1]["decision_ts"]
    a = t0 + (t1 - t0) * frac[0]
    b = t0 + (t1 - t0) * (frac[0] + frac[1])
    # Random splits leak: requests seconds apart share the same queue state, so a random test row
    # has a near-twin in train. Time splits with a gap test what deployment actually faces: the future.
    return {"train": [r for r in rows if r["decision_ts"] < a - gap_s / 2],
            "val": [r for r in rows if a + gap_s / 2 <= r["decision_ts"] < b - gap_s / 2],
            "test": [r for r in rows if r["decision_ts"] >= b + gap_s / 2]}
