from drill import load

m = load("d1_bottleneck_diagnosis")


def causes(sig):
    return [f.cause for f in m.diagnose(sig)]


def test_queue_with_busy_gpu_is_capacity():
    f = m.diagnose({"queue_ms": 250, "gpu_util": 0.93})
    assert [x.cause for x in f] == ["capacity"]
    assert f[0].evidence == ["queue_ms=250", "gpu_util=0.93"]
    assert f[0].actions == m.ACTIONS["capacity"]


def test_queue_with_idle_gpu_and_busy_cpu_is_host_side():
    assert causes({"queue_ms": 250, "gpu_util": 0.40, "cpu_util": 0.95}) == ["host_or_api"]


def test_queue_with_idle_gpu_but_no_cpu_signal_is_not_guessed():
    assert causes({"queue_ms": 250, "gpu_util": 0.40}) == ["insufficient_evidence"]


def test_kv_pressure_takes_priority_and_either_signal_suffices():
    assert causes({"kv_usage": 0.95, "queue_ms": 250, "gpu_util": 0.93}) == ["kv_pressure", "capacity"]
    f = m.diagnose({"preemption_rate": 0.08})
    assert f[0].cause == "kv_pressure" and f[0].evidence == ["preemption_rate=0.08"]
    assert causes({"kv_usage": 0.89, "preemption_rate": 0.049}) == ["insufficient_evidence"]


def test_decode_side_split_batch_vs_launch():
    base = {"tpot_ms": 80, "tpot_slo_ms": 50}
    assert causes(dict(base, running=64, gpu_util=0.95)) == ["decode_batch"]
    assert causes(dict(base, running=4, gpu_util=0.30, cpu_util=0.9)) == ["launch_or_sync"]
    assert causes(dict(base, running=64, gpu_util=0.70, cpu_util=0.2)) == ["insufficient_evidence"]


def test_high_throughput_low_goodput_is_over_concurrency():
    assert causes({"throughput_ratio": 1.2, "goodput_ratio": 0.6, "timeout_rate": 0.05}) == ["over_concurrency"]
    assert causes({"throughput_ratio": 1.2, "goodput_ratio": 0.6, "timeout_rate": 0.0}) == ["insufficient_evidence"]


def test_prefix_and_underloaded():
    assert causes({"prefix_hit": 0.2, "prefix_hit_expected": 0.7}) == ["prefix_locality"]
    assert causes({"gpu_util": 0.1, "queue_ms": 0, "throughput_ratio": 0.2}) == ["underloaded"]


def test_insufficient_evidence_lists_missing_signals():
    f = m.diagnose({"gpu_util": 0.5, "queue_ms": 20})
    assert len(f) == 1 and f[0].cause == "insufficient_evidence"
    assert "missing:kv_usage" in f[0].evidence and "missing:gpu_util" not in f[0].evidence
    assert f[0].evidence == sorted(f[0].evidence)


def test_actions_are_copies():
    f = m.diagnose({"queue_ms": 250, "gpu_util": 0.93})
    f[0].actions.append("x")
    assert "x" not in m.ACTIONS["capacity"]
