import random

import pytest

from drill import load

m = load("e1_experience_gate")


def logs(n=100, seed=0, det=False):
    rng = random.Random(seed)
    dec, out = [], []
    for i in range(n):
        arm = "w0" if det else rng.choice(["w0", "w1"])
        dec.append({"request_id": f"r{i}", "decision_ts": float(i), "feature_ts": i - 0.5, "x": {"load": rng.random()},
                    "action": arm, "candidates": ["w0", "w1"], "propensity": 1.0 if det else 0.5})
        out.append({"request_id": f"r{i}", "status": "ok", "ttft": rng.choice([0.2, 1.5]), "osl": 100})
    return dec, out


def test_build_rewards_and_order():
    dec, out = logs(10)
    ds = m.build(dec, out, slo_ttft=1.0)
    assert [r["request_id"] for r in ds["rows"]] == [f"r{i}" for i in range(10)]
    for r in ds["rows"]:
        assert r["reward"] == (1.0 if r["ttft"] <= 1.0 else 0.0)
    assert ds["orphans"] == 0 and ds["duplicates"] == 0


def test_failures_censoring_and_rejections():
    dec = [{"request_id": "a", "decision_ts": 1, "action": "w0", "candidates": ["w0"], "propensity": 1.0},
           {"request_id": "b", "decision_ts": 2, "action": "w0", "candidates": ["w0"], "propensity": 1.0},
           {"request_id": "c", "decision_ts": 3, "action": "w0", "candidates": ["w0"], "propensity": 1.0},
           {"request_id": "d", "decision_ts": 4, "action": None, "reject_reason": "queue_full"}]
    out = [{"request_id": "a", "status": "upstream_cut", "ttft": 0.1},
           {"request_id": "b", "status": "client_cancel", "ttft": 0.1},
           {"request_id": "zzz", "status": "ok", "ttft": 0.1}]
    ds = m.build(dec, out)
    rows = {r["request_id"]: r for r in ds["rows"]}
    assert rows["a"]["failed"] and rows["a"]["reward"] == -1.0
    assert rows["b"]["censored"] and rows["b"]["reward"] is None
    assert rows["c"]["censored"] and rows["c"]["status"] is None
    assert ds["safety"] == [{"request_id": "d", "reason": "queue_full"}]
    assert ds["orphans"] == 1


def test_attempts_join_separately_and_duplicates_are_counted():
    dec = [{"request_id": "a", "attempt": 0, "decision_ts": 1, "action": "w0", "candidates": ["w0", "w1"], "propensity": .5},
           {"request_id": "a", "attempt": 1, "decision_ts": 2, "action": "w1", "candidates": ["w1"], "propensity": 1.0}]
    out = [{"request_id": "a", "attempt": 0, "status": "connect_error"},
           {"request_id": "a", "attempt": 1, "status": "ok", "ttft": 0.3},
           {"request_id": "a", "attempt": 1, "status": "ok", "ttft": 0.3}]
    ds = m.build(dec, out)
    assert [r["status"] for r in ds["rows"]] == ["connect_error", "ok"]
    assert ds["duplicates"] == 1 and not m.gate(ds)["ok"]


def test_clean_stochastic_logs_pass():
    g = m.gate(m.build(*logs(200)))
    assert g["ok"] and g["checks"]["propensity"]["ok"]


def test_deterministic_logs_pass_hard_gates_but_flag_propensity():
    g = m.gate(m.build(*logs(200, det=True)))
    assert g["ok"] and not g["checks"]["propensity"]["ok"] and g["checks"]["propensity"]["value"] == 1.0


@pytest.mark.parametrize("breakage,check", [
    ("leak_ts", "temporal_leakage"), ("leak_feature", "forbidden_features"),
    ("bad_action", "action_validity"), ("missing_outcomes", "join_coverage")])
def test_each_hard_gate_catches_its_breakage(breakage, check):
    dec, out = logs(100)
    if breakage == "leak_ts":
        dec[5]["feature_ts"] = dec[5]["decision_ts"] + 1
    elif breakage == "leak_feature":
        dec[5]["x"]["osl"] = 100
    elif breakage == "bad_action":
        dec[5]["action"] = "w9"
    else:
        out = out[:95]
    g = m.gate(m.build(dec, out))
    assert not g["ok"] and not g["checks"][check]["ok"]
    assert sum(1 for c in g["checks"].values() if c["hard"] and not c["ok"]) == 1


def test_empty_dataset_fails_gate():
    assert not m.gate(m.build([], []))["ok"]


def test_chrono_split_has_gaps_and_order():
    rows = [{"decision_ts": float(i)} for i in range(101)]
    s = m.chrono_split(rows, gap_s=4)
    assert max(r["decision_ts"] for r in s["train"]) < 58
    assert min(r["decision_ts"] for r in s["val"]) >= 62 and max(r["decision_ts"] for r in s["val"]) < 78
    assert min(r["decision_ts"] for r in s["test"]) >= 82
    assert m.chrono_split([]) == {"train": [], "val": [], "test": []}
