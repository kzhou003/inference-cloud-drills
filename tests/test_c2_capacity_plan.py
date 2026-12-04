import pytest

from drill import load

m = load("c2_capacity_plan")


def test_littles_law_and_kv_blocks():
    assert m.inflight(24, 1.5) == pytest.approx(36)
    assert m.kv_blocks_needed(24, 1.5, 18, 0.20) == 778       # ceil(777.6)
    assert m.kv_blocks_needed(24, 1.5, 18, 0.0) == 648
    with pytest.raises(ValueError):
        m.inflight(-1, 1)


def test_replicas_serve_survive_upgrade():
    r = m.replicas(rate=100, good_rps_per_replica=25, headroom=0.2)
    assert r == {"serve": 5, "survive": 6, "upgrade": 7}       # ceil(100/20)
    assert m.replicas(0, 25, 0.2)["serve"] == 1
    assert m.replicas(100, 25, 0.0, n_plus=0, surge=0) == {"serve": 4, "survive": 4, "upgrade": 4}
    for bad in ((100, 0, 0.2), (100, 25, 1.0), (100, 25, -0.1)):
        with pytest.raises(ValueError):
            m.replicas(*bad)


def test_transfer_time_and_fair_sharing():
    assert m.transfer_ms(3.2, 40) == pytest.approx(80)
    assert m.transfer_ms(3.2, 40, 4) == pytest.approx(320)
    with pytest.raises(ValueError):
        m.transfer_ms(3.2, 0)
    with pytest.raises(ValueError):
        m.transfer_ms(3.2, 40, 0)


def test_max_concurrent_transfers():
    assert m.max_concurrent_transfers(3.2, 40, 150) == 1
    assert m.max_concurrent_transfers(3.2, 40, 79) == 0
    assert m.max_concurrent_transfers(1.0, 40, 100) == 4       # exact boundary: 4 × 25 ms
    with pytest.raises(ValueError):
        m.max_concurrent_transfers(0, 40, 100)


def test_pd_break_even():
    d = m.pd_decision(80, 160, 20, 8, 12, 25, 5)
    assert d == {"single": 260, "disagg": 290, "prefer_disagg": False, "margin_ms": -30}
    # heavy interference on the unified worker flips it, compute time is irrelevant
    d2 = m.pd_decision(80, 160, 120, 8, 12, 25, 5)
    assert d2["prefer_disagg"] and d2["margin_ms"] == 70
    assert m.pd_decision(1, 1, 120, 8, 12, 25, 5)["margin_ms"] == 70
