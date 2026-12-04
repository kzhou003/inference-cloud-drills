import pytest

from drill import load

m = load("a3_session_affinity")


def loads(**kw):
    return dict(kw)


def test_rendezvous_is_stable_and_minimal_disruption():
    ws = [f"w{i}" for i in range(5)]
    keys = [f"s{i}" for i in range(400)]
    before = {k: m.rendezvous(k, ws) for k in keys}
    assert before == {k: m.rendezvous(k, list(reversed(ws))) for k in keys}  # order-independent
    after = {k: m.rendezvous(k, [w for w in ws if w != "w2"]) for k in keys}
    moved = [k for k in keys if before[k] != after[k]]
    assert moved and all(before[k] == "w2" for k in moved)
    assert 40 < sum(1 for k in keys if before[k] == "w2") < 140  # roughly 1/5 land on each worker


def test_new_then_hit_and_version():
    t = m.AffinityTable(ttl_s=30)
    L = loads(w0=0, w1=0, w2=0)
    w, why = t.route("s", 0, L, 8)
    assert why == "new" and w == m.rendezvous("s", ["w0", "w1", "w2"])
    assert t.route("s", 10, L, 8) == (w, "hit")
    assert t.binding("s")["version"] == 1 and t.binding("s")["last_seen"] == 10


def test_new_session_avoids_full_workers():
    t = m.AffinityTable(30)
    L = {w: 0 for w in ["w0", "w1", "w2"]}
    first = m.rendezvous("s", list(L))
    L[first] = 8
    w, why = t.route("s", 0, L, 8)
    assert why == "new" and w != first


def test_spill_keeps_binding_and_returns_when_load_drops():
    t = m.AffinityTable(30)
    L = {"w0": 0, "w1": 0, "w2": 0}
    home, _ = t.route("s", 0, L, 8)
    L[home] = 8
    w, why = t.route("s", 1, L, 8)
    assert why == "spill" and w != home
    assert t.binding("s")["worker"] == home and t.binding("s")["version"] == 1
    L[home] = 2
    assert t.route("s", 2, L, 8) == (home, "hit")


def test_spill_with_everyone_full_stays_home():
    t = m.AffinityTable(30)
    L = {"w0": 0, "w1": 0}
    home, _ = t.route("s", 0, L, 4)
    assert t.route("s", 1, {"w0": 9, "w1": 9}, 4) == (home, "spill")


def test_failover_rebinds_and_bumps_version():
    t = m.AffinityTable(30)
    L = {"w0": 0, "w1": 0, "w2": 0}
    home, _ = t.route("s", 0, L, 8)
    del L[home]
    w, why = t.route("s", 1, L, 8)
    assert why == "failover" and w != home
    assert t.binding("s")["worker"] == w and t.binding("s")["version"] == 2
    assert t.route("s", 2, L, 8) == (w, "hit")


def test_ttl_expiry_and_lease_extension():
    t = m.AffinityTable(ttl_s=10)
    L = {"w0": 0, "w1": 0}
    t.route("a", 0, L, 8)
    t.route("b", 0, L, 8)
    assert t.open_lease("b")
    assert t.expire(10) == []          # exactly ttl: still live
    assert t.expire(10.5) == ["a"]     # b is leased (a long stream)
    assert t.close_lease("b")
    assert t.expire(10.6) == ["b"]
    assert t.binding("a") is None


def test_expired_binding_routes_as_new_with_higher_version():
    t = m.AffinityTable(ttl_s=5)
    L = {"w0": 0, "w1": 0}
    t.route("s", 0, L, 8)
    w, why = t.route("s", 100, L, 8)
    assert why == "new" and t.binding("s")["version"] == 2


def test_lease_edge_cases():
    t = m.AffinityTable(5)
    assert not t.open_lease("nope") and not t.close_lease("nope")
    t.route("s", 0, {"w0": 0}, 8)
    assert not t.close_lease("s")


def test_no_healthy_worker_raises():
    with pytest.raises(ValueError):
        m.AffinityTable(5).route("s", 0, {}, 8)
