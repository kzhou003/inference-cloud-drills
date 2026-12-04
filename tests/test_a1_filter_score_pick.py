import random

import pytest

from drill import load

m = load("a1_filter_score_pick")
W, R, Wt = m.Worker, m.Request, m.Weights


def w(wid, **kw):
    base = dict(models=frozenset({"qwen3"}), healthy=True, free_kv_blocks=100, queue_ms=10, prefill_ms=10,
                decode_ms=10, transfer_ms=0, observed_at=0.0)
    base.update(kw)
    return W(wid, **base)


def test_picks_lowest_weighted_score():
    ws = [w("a", queue_ms=50), w("b", queue_ms=5)]
    d = m.select(R("qwen3", 10), ws, Wt())
    assert d.worker_id == "b"
    assert d.scores == {"a": 70, "b": 25}


def test_cheap_worker_without_kv_is_never_chosen():
    ws = [w("cheap", queue_ms=0, prefill_ms=0, decode_ms=0, free_kv_blocks=3), w("ok", queue_ms=500)]
    d = m.select(R("qwen3", 10), ws, Wt())
    assert d.worker_id == "ok" and d.rejected == {"cheap": "kv"}
    assert "cheap" not in d.scores


def test_rejection_reason_follows_fixed_order():
    ws = [w("u", healthy=False, models=frozenset(), free_kv_blocks=0),
          w("m", models=frozenset({"other"}), free_kv_blocks=0),
          w("t", tenants=frozenset({"acme"}), free_kv_blocks=0),
          w("k", free_kv_blocks=0)]
    d = m.select(R("qwen3", 10, tenant="globex"), ws, Wt())
    assert d.rejected == {"u": "unhealthy", "m": "model", "t": "tenant", "k": "kv"}
    assert d.worker_id is None and d.scores == {}


def test_tenant_allowlist_admits_listed_tenant():
    d = m.select(R("qwen3", 1, tenant="acme"), [w("t", tenants=frozenset({"acme"}))], Wt())
    assert d.worker_id == "t"


def test_tie_break_is_smallest_id_and_order_independent():
    ws = [w("w2"), w("w10"), w("w1")]
    for _ in range(10):
        random.shuffle(ws)
        assert m.select(R("qwen3", 1), ws, Wt()).worker_id == "w1"


def test_weights_change_the_choice():
    a = w("a", queue_ms=5, prefill_ms=10, decode_ms=30, transfer_ms=0)
    b = w("b", queue_ms=5, prefill_ms=30, decode_ms=10, transfer_ms=0)
    lat = Wt(0.4, 0.4, 0.1, 0.1)     # TTFT-sensitive: queue + prefill dominate
    thr = Wt(0.1, 0.1, 0.7, 0.1)     # decode-heavy batch work
    assert m.select(R("qwen3", 1), [a, b], lat).worker_id == "a"
    assert m.select(R("qwen3", 1), [a, b], thr).worker_id == "b"


def test_source_handbook_example_actually_picks_b_twice():
    # the practice handbook claims latency→A; the arithmetic says 12.4 vs 11.8
    a = w("a", queue_ms=12, prefill_ms=20, decode_ms=7, transfer_ms=2)
    b = w("b", queue_ms=4, prefill_ms=28, decode_ms=4, transfer_ms=10)
    d = m.select(R("qwen3", 1), [a, b], Wt(0.4, 0.3, 0.2, 0.1))
    assert d.worker_id == "b" and d.scores["a"] == pytest.approx(12.4) and d.scores["b"] == pytest.approx(11.8)


def test_stale_worker_is_penalised_not_dropped():
    fresh = w("fresh", queue_ms=300, observed_at=9.5)
    stale = w("stale", queue_ms=0, observed_at=0.0)
    d = m.select(R("qwen3", 1, now=10.0), [fresh, stale], Wt(), max_age_s=2.0, stale_penalty_ms=1000)
    assert d.worker_id == "fresh" and d.stale == ["stale"]
    assert d.scores["stale"] == 20 + 1000
    # when it is the only feasible worker it still serves
    d = m.select(R("qwen3", 1, now=10.0), [stale], Wt())
    assert d.worker_id == "stale"


def test_exactly_max_age_is_not_stale():
    d = m.select(R("qwen3", 1, now=2.0), [w("a", observed_at=0.0)], Wt(), max_age_s=2.0)
    assert d.stale == []


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        m.select(R("qwen3", 1), [w("a")], Wt(queue=-1))
    with pytest.raises(ValueError):
        m.select(R("qwen3", 1), [w("a"), w("a")], Wt())
    with pytest.raises(ValueError):
        m.select(R("qwen3", 1), [w("a")], Wt(), max_age_s=-1)


def test_never_picks_infeasible_over_random_fleets():
    rng = random.Random(0)
    for _ in range(300):
        ws = [w(f"w{i}", healthy=rng.random() > 0.2, free_kv_blocks=rng.randint(0, 20),
                queue_ms=rng.random() * 100, models=frozenset(rng.sample(["qwen3", "llama"], rng.randint(1, 2))))
              for i in range(6)]
        req = R(rng.choice(["qwen3", "llama"]), rng.randint(0, 20))
        d = m.select(req, ws, Wt())
        if d.worker_id is not None:
            ch = {x.worker_id: x for x in ws}[d.worker_id]
            assert ch.healthy and req.model in ch.models and ch.free_kv_blocks >= req.kv_blocks
            assert d.scores[d.worker_id] == min(d.scores.values())
        assert set(d.scores) | set(d.rejected) == {x.worker_id for x in ws}
