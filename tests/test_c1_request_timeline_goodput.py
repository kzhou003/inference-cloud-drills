import pytest

from drill import load

m = load("c1_request_timeline_goodput")
SLO = {"ttft": 1.0, "tpot": 0.05}


def rec(a=0.0, s=0.1, f=0.3, last=2.3, n=101, status="ok", fr="stop"):
    return {"arrival": a, "scheduled": s, "first_token": f, "last_token": last, "num_output_tokens": n,
            "status": status, "finish_reason": fr}


def test_breakdown_components():
    b = m.breakdown(rec())
    assert b["queue"] == pytest.approx(0.1) and b["prefill"] == pytest.approx(0.2)
    assert b["ttft"] == pytest.approx(0.3) and b["decode"] == pytest.approx(2.0)
    assert b["tpot"] == pytest.approx(0.02) and b["e2e"] == pytest.approx(2.3)


def test_single_token_has_no_tpot_and_missing_fields_are_none():
    assert m.breakdown(rec(n=1))["tpot"] is None
    b = m.breakdown({"arrival": 0.0, "scheduled": None, "first_token": None, "last_token": None})
    assert all(b[k] is None for k in ("queue", "prefill", "ttft", "decode", "tpot", "e2e"))


def test_backwards_timestamps_raise():
    with pytest.raises(ValueError):
        m.breakdown(rec(s=0.5, f=0.4))


def test_is_good_rules():
    assert m.is_good(rec(), SLO)
    assert not m.is_good(rec(f=1.5, last=3.0), SLO)              # ttft
    assert not m.is_good(rec(last=10.3), SLO)                    # tpot 0.1
    assert not m.is_good(rec(fr="abort"), SLO)                   # cut stream, still HTTP 200
    assert not m.is_good(rec(fr=None), SLO)
    assert m.is_good(rec(n=1, last=0.3, fr="length"), SLO)       # 1 token: tpot not applicable
    assert not m.is_good(rec(status="error"), SLO)


def test_denominators_answer_different_questions():
    rs = [rec(), rec(), rec(status="rejected", s=None, f=None, last=None, n=0, fr=None),
          rec(status="error", fr=None), rec(f=2.0, last=4.0)]
    assert m.goodput_ratio(rs, SLO, "offered") == pytest.approx(2 / 5)
    assert m.goodput_ratio(rs, SLO, "admitted") == pytest.approx(2 / 4)
    assert m.goodput_ratio(rs, SLO, "completed") == pytest.approx(2 / 3)
    assert m.goodput_ratio([], SLO) == 0.0
    with pytest.raises(ValueError):
        m.goodput_ratio(rs, SLO, "nope")


def test_nearest_rank_percentile():
    xs = list(range(1, 101))
    assert m.percentile(xs, 50) == 50 and m.percentile(xs, 99) == 99 and m.percentile(xs, 100) == 100
    assert m.percentile([5, 1, 3], 50) == 3
    assert m.percentile([7], 99) == 7 and m.percentile([], 99) is None
    with pytest.raises(ValueError):
        m.percentile([1], 0)


def test_summarize_counts_truncations_and_goodput_rate():
    rs = [rec(a=0), rec(a=1, s=1.1, f=1.3, last=3.3), rec(a=2, s=2.1, f=2.2, last=4.0, fr="abort"),
          {"arrival": 3.0, "status": "rejected", "finish_reason": None}]
    s = m.summarize(rs, SLO)
    assert s["truncated"] == 1
    assert s["goodput_rps"] == pytest.approx(2 / 4.0)
    assert s["offered_ratio"] == pytest.approx(0.5)
    assert s["ttft_p50"] == pytest.approx(0.3)
