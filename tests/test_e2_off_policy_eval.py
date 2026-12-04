import random

import pytest

from drill import load

m = load("e2_off_policy_eval")
ARMS = ["cache", "least", "slo"]


def true_mean(x, a):
    return {"cache": 0.8 if x["hot"] else 0.2, "least": 0.6, "slo": 0.3}[a]


def uniform_logs(n=3000, seed=0):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        x = {"hot": rng.random() < 0.5}
        a = rng.choice(ARMS)
        rows.append({"x": x, "action": a, "propensity": 1 / 3, "reward": true_mean(x, a) + rng.gauss(0, 0.1)})
    return rows


def best(x):
    return "cache" if x["hot"] else "least"


def test_hand_computed_tiny_example():
    rows = [{"x": {}, "action": "a", "propensity": 0.5, "reward": 1.0},
            {"x": {}, "action": "b", "propensity": 0.5, "reward": 0.0},
            {"x": {}, "action": "a", "propensity": 0.25, "reward": 0.5}]
    t = m.greedy(lambda x: "a")
    # weights 2, 0, 4
    assert m.ips(rows, t) == pytest.approx((2 * 1 + 0 + 4 * 0.5) / 3)
    assert m.snips(rows, t) == pytest.approx((2 + 2) / 6)
    assert m.ess(rows, t) == pytest.approx(36 / 20)


def test_estimators_recover_the_truth_of_a_better_policy():
    rows = uniform_logs()
    t = m.greedy(best)
    truth = 0.5 * 0.8 + 0.5 * 0.6
    assert m.ips(rows, t) == pytest.approx(truth, abs=0.04)
    assert m.snips(rows, t) == pytest.approx(truth, abs=0.03)
    assert m.dr(rows, t, lambda x, a: 0.0) == pytest.approx(m.ips(rows, t))      # q = 0 → DR = IPS
    assert m.dr(rows, t, true_mean) == pytest.approx(truth, abs=0.01)           # good q → low variance


def test_dr_with_a_biased_model_is_still_corrected():
    rows = uniform_logs()
    t = m.greedy(best)
    biased = lambda x, a: true_mean(x, a) + 0.3   # noqa: E731
    assert m.dr(rows, t, biased) == pytest.approx(0.7, abs=0.04)


def test_stochastic_target():
    rows = uniform_logs()
    target = lambda row: {"cache": 0.5, "least": 0.5}   # noqa: E731
    truth = 0.5 * (0.5 * 0.8 + 0.5 * 0.2) + 0.5 * 0.6
    assert m.snips(rows, target) == pytest.approx(truth, abs=0.03)


def test_snips_is_shift_invariant_ips_is_not():
    rows = uniform_logs(600, seed=4)
    shifted = [dict(r, reward=r["reward"] + 10) for r in rows]
    t = m.greedy(best)
    assert m.snips(shifted, t) == pytest.approx(m.snips(rows, t) + 10)
    assert abs(m.ips(shifted, t) - (m.ips(rows, t) + 10)) > 0.05


def test_ess_tracks_overlap():
    rows = uniform_logs(3000)
    assert m.ess(rows, m.greedy(best)) == pytest.approx(1000, rel=0.1)
    assert m.ess(rows, lambda r: {"nope": 1.0}) == 0.0


def test_evaluate_verdicts():
    assert m.evaluate([], m.greedy(best)) == {"verdict": "no_data"}
    det = [{"x": {"hot": True}, "action": "least", "propensity": 1.0, "reward": 0.6}] * 100
    assert m.evaluate(det, m.greedy(best))["verdict"] == "refuse_deterministic"
    small = uniform_logs(90)
    assert m.evaluate(small, m.greedy(best), min_ess=50)["verdict"] == "refuse_low_ess"
    res = m.evaluate(uniform_logs(), m.greedy(best), q=true_mean)
    assert res["verdict"] == "ok" and set(res) == {"n", "ess", "ips", "snips", "dr", "logged", "verdict"}
    assert res["dr"] > res["logged"] + 0.1
    assert "dr" not in m.evaluate(uniform_logs(), m.greedy(best))


def test_zero_propensity_is_a_logging_bug():
    with pytest.raises(ValueError):
        m.ips([{"x": {}, "action": "a", "propensity": 0.0, "reward": 1}], m.greedy(lambda x: "a"))
