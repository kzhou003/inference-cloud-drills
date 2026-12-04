from drill import load

m = load("d4_canary_analysis")
S, F, I, E, R = "Successful", "Failed", "Inconclusive", "Error", "Running"


def test_pending_running_and_terminating():
    assert m.assess_metric([]) == "Pending"
    assert m.assess_metric([], terminating=True) == "Successful"
    assert m.assess_metric([S, R]) == "Running"
    assert m.assess_metric([S, S]) == "Running"
    assert m.assess_metric([S, S], terminating=True) == "Successful"


def test_failure_limit():
    assert m.assess_metric([S, F], failure_limit=0) == "Failed"
    assert m.assess_metric([S, F], failure_limit=1) == "Running"
    assert m.assess_metric([F, F, F], failure_limit=-1) == "Running"   # failures not applicable


def test_inconclusive_and_error_override_order():
    assert m.assess_metric([I], inconclusive_limit=0) == "Inconclusive"
    assert m.assess_metric([F, I]) == "Inconclusive"                    # later rule overrides
    assert m.assess_metric([F, I, E, E, E, E, E]) == "Error"


def test_only_consecutive_errors_count():
    assert m.assess_metric([E, E, E, E, S]) == "Running"
    assert m.assess_metric([E, E, E, E]) == "Running"                   # 4 is not > 4
    assert m.assess_metric([E, E, E, E, E]) == "Error"
    assert m.assess_metric([E, E, S, E, E, E], consecutive_error_limit=2) == "Error"


def test_count_and_consecutive_success():
    assert m.assess_metric([S, S, S], count=3) == "Successful"
    assert m.assess_metric([S, S], count=3) == "Running"
    assert m.assess_metric([F, S, S], failure_limit=-1, consecutive_success_limit=2) == "Successful"
    assert m.assess_metric([S, F, S], failure_limit=-1, consecutive_success_limit=2, count=3) == "Failed"
    assert m.assess_metric([S, F, S], failure_limit=1, consecutive_success_limit=2, count=3) == "Inconclusive"


BASE = {"samples": 5000, "error_rate": 0.002, "goodput": 50.0, "ttft_p95": 0.40}


def test_measure_rules():
    ok = dict(BASE, samples=1200)
    assert m.measure(BASE, ok) == S
    assert m.measure(BASE, dict(ok, samples=999)) == I
    assert m.measure(BASE, dict(ok, error_rate=0.013)) == F                 # +1.1 points absolute
    assert m.measure(BASE, dict(ok, error_rate=0.011)) == S
    assert m.measure(BASE, dict(ok, goodput=47.4)) == F                     # -5.2%
    assert m.measure(BASE, dict(ok, goodput=47.6)) == S
    assert m.measure(BASE, dict(ok, ttft_p95=0.49)) == F                    # +22.5%
    assert m.measure(BASE, {k: v for k, v in ok.items() if k != "goodput"}) == E
    assert m.measure(dict(BASE, goodput=0, ttft_p95=0), dict(ok, goodput=0, ttft_p95=9)) == S


def test_decide():
    assert m.decide({"slo": S, "errors": S}) == "PROMOTE"
    assert m.decide({"slo": S, "errors": I}) == "PAUSE"
    assert m.decide({"slo": F, "errors": I}) == "ABORT"
    assert m.decide({"slo": E}) == "ABORT"
    assert m.decide({"slo": S, "errors": R}) == "WAIT"
    assert m.decide({}) == "WAIT"


def test_end_to_end_three_windows():
    windows = [dict(BASE, samples=400), dict(BASE, samples=1500), dict(BASE, samples=1500, goodput=49)]
    phases = [m.measure(BASE, w) for w in windows]
    assert phases == [I, S, S]
    assert m.assess_metric(phases, inconclusive_limit=1, count=3) == "Successful"
    assert m.assess_metric(phases, inconclusive_limit=0, count=3) == "Inconclusive"
