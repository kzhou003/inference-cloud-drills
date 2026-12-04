import math

import pytest

from drill import load

m = load("c3_cost_levers")


def test_economics():
    a = m.economics(4.00, 92000)
    b = m.economics(5.20, 141000)
    assert a["cost_per_good"] == pytest.approx(4 / 92000)
    assert b["good_per_dollar"] == pytest.approx(141000 / 5.2)
    assert b["cost_per_good"] < a["cost_per_good"]
    z = m.economics(4.0, 0)
    assert z["cost_per_good"] == math.inf and z["good_per_dollar"] == 0.0


def test_quality_floor_beats_lower_cost():
    cfgs = [{"name": "A", "hourly_cost": 4.0, "good_requests": 92000, "quality_pass": 0.97, "quality_min": 0.95},
            {"name": "B", "hourly_cost": 5.2, "good_requests": 141000, "quality_pass": 0.90, "quality_min": 0.95}]
    assert m.cheapest(cfgs) == "A"
    cfgs[1]["quality_pass"] = 0.96
    assert m.cheapest(cfgs) == "B"
    assert m.cheapest([dict(cfgs[0], quality_pass=0.5)]) is None


def test_cheapest_ties_by_name():
    cfgs = [{"name": "z", "hourly_cost": 2, "good_requests": 100}, {"name": "a", "hourly_cost": 4, "good_requests": 200}]
    assert m.cheapest(cfgs) == "a"


def test_prefix_savings_respect_blocks_and_last_token():
    assert m.prefix_saved_tokens(8000, 6000, 0.7, 16) == pytest.approx(4200)      # 6000 = 375 blocks
    assert m.prefix_saved_tokens(8000, 6000, 0.7, 64) == pytest.approx(0.7 * 5952)  # 93 whole blocks
    # whole prompt shared: the last token is recomputed, so at most floor(7999/16)*16
    assert m.prefix_saved_tokens(8000, 8000, 1.0, 16) == 7984
    assert m.prefix_saved_tokens(64, 64, 1.0, 16) == 48
    assert m.prefix_saved_tokens(100, 10, 1.0, 16) == 0


def test_kv_headroom():
    assert m.kv_headroom_gib(80, 90, 0) == -10
    assert m.kv_headroom_gib(80, 55, 0) == 25


def test_spec_expected_tokens_geometric():
    assert m.spec_expected_tokens(0.0, 5) == 1.0
    assert m.spec_expected_tokens(1.0, 3) == 4.0
    assert m.spec_expected_tokens(0.6, 3) == pytest.approx(1 + 0.6 + 0.36 + 0.216)
    assert m.spec_expected_tokens(0.6, 8) < 2.5          # diminishing returns
    with pytest.raises(ValueError):
        m.spec_expected_tokens(1.2, 3)


def test_spec_cost_can_be_worse_than_plain_decoding():
    assert m.spec_cost_per_token(0.8, 4, 0.05) < 1
    assert m.spec_cost_per_token(0.1, 4, 0.3) > 1
    # the handbook's simplified "3 accepted per round" case
    assert (1 + 0.2) / 3 == pytest.approx(0.4)


def test_acceptance_from_counters_matches_vllm_convention():
    r = m.acceptance_from_counters(num_drafts=100, num_draft_tokens=400, num_accepted=250)
    assert r["acceptance_rate"] == pytest.approx(0.625)
    assert r["mean_acceptance_length"] == pytest.approx(3.5)
    with pytest.raises(ValueError):
        m.acceptance_from_counters(0, 0, 0)
