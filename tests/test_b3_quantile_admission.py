import math
import random

import pytest

from drill import load

m = load("b3_quantile_admission")


def lognormal(rng, task, med, sigma, n):
    return [(task, max(1, int(med * math.exp(sigma * rng.gauss(0, 1))))) for _ in range(n)]


def test_shrinkage_weight():
    samples = [("chat", 100)] * 10 + [("code", 1000)] * 30
    t = m.fit_table(samples, qs=(0.5,), n0=10)
    pooled = m.quantile([100] * 10 + [1000] * 30, 0.5)
    assert t["*"][0.5] == pooled and t["*"]["n"] == 40
    assert t["chat"][0.5] == pytest.approx(0.5 * 100 + 0.5 * pooled)
    assert t["code"][0.5] == pytest.approx(0.75 * 1000 + 0.25 * pooled)
    assert t["chat"]["n"] == 10


def test_n0_zero_means_no_shrinkage():
    t = m.fit_table([("a", 1), ("a", 3), ("b", 100)], qs=(0.5,), n0=0)
    assert t["a"][0.5] == 2 and t["b"][0.5] == 100


def test_empty_samples_raise():
    with pytest.raises(ValueError):
        m.fit_table([])


def test_calibrated_on_held_out_data():
    rng = random.Random(1)
    train = lognormal(rng, "chat", 120, 0.6, 600) + lognormal(rng, "code", 450, 0.5, 600)
    test = lognormal(rng, "chat", 120, 0.6, 600) + lognormal(rng, "code", 450, 0.5, 600)
    t = m.fit_table(train, qs=(0.5, 0.9), n0=10)
    cov = m.coverage(t, test, 0.9)
    for k in ("chat", "code", "*"):
        assert abs(cov[k][0] - 0.9) < 0.04 and cov[k][1] == (1200 if k == "*" else 600)
    assert m.passes(cov, 0.9)


def test_unknown_task_uses_pooled_row():
    t = m.fit_table([("a", 10)] * 5 + [("b", 1000)] * 5, qs=(0.9,))
    cov = m.coverage(t, [("new", 5)], 0.9)
    assert cov["new"] == (1.0, 1) and cov["*"] == (1.0, 1)


def test_gate_is_one_sided_and_sample_size_aware():
    assert m.passes({"x": (1.0, 500)}, 0.9)                 # over-coverage never fails
    assert m.passes({"x": (0.79, 19)}, 0.9)                 # n=19: not significant
    assert not m.passes({"x": (0.79, 400)}, 0.9)            # n=400: it is
    assert not m.passes({"x": (0.95, 100), "y": (0.5, 200)}, 0.9)


def test_reserve_tokens_clamps_to_ceiling_and_rounds_up():
    t = {"*": {0.9: 300.2}, "chat": {0.9: 264.3}}
    assert m.reserve_tokens(100, 1024, "chat", t, 0.9) == 365
    assert m.reserve_tokens(100, 128, "chat", t, 0.9) == 228
    assert m.reserve_tokens(100, 1024, "other", t, 0.9) == 401


def test_gate_budget_and_oversize_request():
    g = m.Gate(1000)
    assert g.admit("a", 600) and not g.admit("b", 500) and g.admit("c", 400)
    assert g.reserved == 1000 and not g.admit("a", 1)
    assert g.release("a") and not g.release("a")
    big = m.Gate(1000)
    assert big.admit("huge", 5000)          # alone on an empty gate
    assert not big.admit("next", 1)
    assert not big.admit("neg", -1)
