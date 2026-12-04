import math

from drill import load

m = load("d2_pareto_config_select")
C = {"min_runs": 3, "ttft_p95": 500, "tpot_p95": 50, "max_oom_rate": 0.0}


def runs(name, goodputs, ttfts, tpots=(40, 40, 40), ooms=(False, False, False), mem=10.0):
    return [{"config": name, "goodput": g, "ttft_p95": t, "tpot_p95": p, "oom": o, "mem_gib": mem}
            for g, t, p, o in zip(goodputs, ttfts, tpots, ooms)]


def test_aggregate_uses_worst_case_latency_and_excludes_oom_from_goodput():
    a = m.aggregate(runs("x", (100, 110, 0), (400, 480, 999), ooms=(False, False, True)))["x"]
    assert a["n"] == 3 and a["goodput"] == 105 and a["ttft_p95"] == 480
    assert math.isclose(a["oom_rate"], 1 / 3)
    allbad = m.aggregate(runs("y", (0, 0, 0), (1, 1, 1), ooms=(True, True, True)))["y"]
    assert allbad["goodput"] == 0.0 and allbad["ttft_p95"] == math.inf


def test_highest_throughput_loses_to_constraints():
    rs = (runs("A", (800, 810, 790), (420, 430, 410)) +
          runs("B", (950, 940, 960), (380, 390, 370), tpots=(55, 52, 54)) +
          runs("C", (1000, 990, 1010), (480, 470, 460), ooms=(False, True, False)) +
          runs("D", (760, 770, 750), (490, 480, 485)))
    s = m.select(rs, C)
    assert s["choice"] == "A"
    assert s["rejected"] == {"B": "tpot", "C": "oom"}
    assert s["feasible"] == ["A", "D"]


def test_one_bad_repeat_makes_a_config_infeasible():
    rs = runs("lucky", (900, 900, 900), (300, 320, 650)) + runs("steady", (850, 850, 850), (450, 460, 470))
    s = m.select(rs, C)
    assert s["rejected"] == {"lucky": "ttft"} and s["choice"] == "steady"


def test_not_enough_runs_is_its_own_reason():
    rs = runs("short", (999, 999), (100, 100))
    assert m.select(rs, C)["rejected"] == {"short": "runs"} and m.select(rs, C)["choice"] is None


def test_ties_break_on_ttft_then_name():
    rs = runs("b", (500, 500, 500), (300, 300, 300)) + runs("a", (500, 500, 500), (300, 300, 300)) + \
        runs("c", (500, 500, 500), (200, 200, 200))
    assert m.select(rs, C)["choice"] == "c"
    rs2 = runs("b", (500, 500, 500), (300, 300, 300)) + runs("a", (500, 500, 500), (300, 300, 300))
    assert m.select(rs2, C)["choice"] == "a"


def test_pareto_front():
    rs = (runs("fast", (900, 900, 900), (450, 450, 450), mem=14) +
          runs("lean", (700, 700, 700), (300, 300, 300), mem=8) +
          runs("dominated", (690, 690, 690), (310, 310, 310), mem=9) +
          runs("mid", (800, 800, 800), (400, 400, 400), mem=10))
    s = m.select(rs, C)
    assert s["front"] == ["fast", "lean", "mid"]
    assert s["choice"] == "fast"
    aggs = m.aggregate(rs)
    assert m.pareto_front(aggs, ["lean", "dominated"]) == ["lean"]
