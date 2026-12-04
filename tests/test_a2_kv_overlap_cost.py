import math

import pytest

from drill import load

m = load("a2_kv_overlap_cost")


def test_only_full_blocks_are_hashed():
    assert len(m.block_hashes(list(range(35)), 16)) == 2
    assert m.block_hashes(list(range(15)), 16) == []


def test_hash_is_chained_prefix_identity():
    a = m.block_hashes(list(range(48)), 16)
    b = m.block_hashes(list(range(32)) + [999] * 16, 16)
    c = m.block_hashes([999] * 16 + list(range(16, 48)), 16)
    assert a[:2] == b[:2] and a[2] != b[2]
    # same tokens in block 1 and 2 but a different block 0: no shared hash at all
    assert not set(a) & set(c)


def test_salt_isolates_tenants():
    t = list(range(64))
    assert not set(m.block_hashes(t, 16, "acme")) & set(m.block_hashes(t, 16, "globex"))
    assert m.block_hashes(t, 16, "acme") == m.block_hashes(t, 16, "acme")


def test_overlap_stops_at_first_miss():
    h = m.block_hashes(list(range(64)), 16)
    assert m.overlap_blocks(h, {h[0], h[1], h[3]}) == 2
    assert m.overlap_blocks(h, {h[1], h[2]}) == 0
    assert m.overlap_blocks(h, set(h)) == 4


def req(n=64, salt=""):
    return m.KVRequest(list(range(n)), 16, salt)


def test_logit_formula_without_decay():
    r = req(64)
    hot = m.WorkerKV("hot", set(m.block_hashes(r.tokens, 16)[:3]), active_prefill_tokens=32, decode_blocks=10, active_requests=4)
    wts = m.ScoreWeights(overlap_credit=1.0, credit_decay=0.0, prefill_load_scale=1.0, active_request_weight=0.5)
    # raw = (32+64)/16 = 6 blocks, credit 3 → prefill 3; + decode 10 + 0.5*4
    assert m.worker_logit(r, hot, 0, wts) == pytest.approx(3 + 10 + 2)


def test_credit_cannot_drive_prefill_below_zero():
    r = req(64)
    w = m.WorkerKV("w", set(m.block_hashes(r.tokens, 16)))
    assert m.worker_logit(r, w, 0, m.ScoreWeights(overlap_credit=10.0)) == 0.0


def test_cache_hit_does_not_reduce_decode_cost():
    r = req(64)
    a = m.WorkerKV("a", set(m.block_hashes(r.tokens, 16)), decode_blocks=50)
    b = m.WorkerKV("b", set(), decode_blocks=50)
    wts = m.ScoreWeights(overlap_credit=1.0)
    assert m.worker_logit(r, a, 0, wts) == pytest.approx(50.0)
    assert m.worker_logit(r, b, 0, wts) == pytest.approx(54.0)


def test_decay_shrinks_credit_of_backlogged_cache_hot_worker():
    r = req(64)
    hs = set(m.block_hashes(r.tokens, 16))
    hot_busy = m.WorkerKV("hot", hs, active_prefill_tokens=640)
    cold_idle = m.WorkerKV("cold", set(), active_prefill_tokens=0)
    no_decay = m.ScoreWeights(overlap_credit=1.0, credit_decay=0.0)
    decay = m.ScoreWeights(overlap_credit=1.0, credit_decay=1.0)
    # without decay the full credit (4 blocks) is subtracted: 44 - 4 = 40 vs cold 4
    assert m.worker_logit(r, hot_busy, 0, no_decay) == pytest.approx(40.0)
    # excess = 40 blocks, request = 4 blocks → decay = 1/(1+10) → credit 4/11
    assert m.worker_logit(r, hot_busy, 0, decay) == pytest.approx(44 - 4 / 11)
    # the worker at the load floor keeps full credit
    floor_worker = m.WorkerKV("floor", hs, active_prefill_tokens=640)
    assert m.worker_logit(r, floor_worker, 640, decay) == pytest.approx(40.0)


def test_select_prefers_hit_when_loads_equal_and_load_when_hot_is_swamped():
    r = req(256)
    hs = set(m.block_hashes(r.tokens, 16))
    wts = m.ScoreWeights(overlap_credit=1.0, credit_decay=1.0)
    hot = m.WorkerKV("hot", hs)
    cold = m.WorkerKV("cold", set())
    assert m.select(r, [cold, hot], wts)[0] == "hot"
    hot.active_prefill_tokens = 4096
    assert m.select(r, [cold, hot], wts)[0] == "cold"


def test_softmax_uniform_when_costs_equal_and_scale_free():
    assert m.softmax_probs({"a": 5, "b": 5}, 1.0) == {"a": 0.5, "b": 0.5}
    p1 = m.softmax_probs({"a": 1, "b": 2, "c": 3}, 0.5)
    p2 = m.softmax_probs({"a": 100, "b": 200, "c": 300}, 0.5)
    for k in p1:
        assert p1[k] == pytest.approx(p2[k])
    assert p1["a"] > p1["b"] > p1["c"]
    assert p1["a"] / p1["c"] == pytest.approx(math.exp(2.0))
    assert sum(p1.values()) == pytest.approx(1.0)


def test_softmax_handles_huge_costs():
    p = m.softmax_probs({"a": 1e300, "b": 2e300}, 1.0)
    assert p["a"] > p["b"] and sum(p.values()) == pytest.approx(1.0)


def test_softmax_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        m.softmax_probs({"a": 1}, 0.0)


def test_pick_greedy_ties_and_sampling():
    assert m.pick({"b": 1.0, "a": 1.0, "c": 3.0}, 0.0, 0.99) == "a"
    costs = {"a": 0.0, "b": 1.0}
    p = m.softmax_probs(costs, 1.0)
    assert m.pick(costs, 1.0, 0.0) == "a"
    assert m.pick(costs, 1.0, p["a"] - 1e-9) == "a"
    assert m.pick(costs, 1.0, p["a"] + 1e-9) == "b"
    assert m.pick(costs, 1.0, 0.999999999999) == "b"


def test_sampling_frequencies_match_probabilities():
    costs = {"a": 0.0, "b": 1.0, "c": 2.0}
    p = m.softmax_probs(costs, 0.7)
    n = 20000
    counts = {k: 0 for k in costs}
    for i in range(n):
        counts[m.pick(costs, 0.7, (i + 0.5) / n)] += 1
    for k in costs:
        assert counts[k] / n == pytest.approx(p[k], abs=1e-3)
