import random

from drill import load

m = load("d3_drain_lifecycle")


def test_drain_waits_for_inflight_and_kv_refs():
    w = m.Worker()
    t = w.ticket()
    assert w.admit(t) and w.admit(t)
    w.acquire_kv()
    assert w.begin_drain(0, 60) and w.state == "DRAINING"
    assert not w.terminate()
    assert w.finish() and w.finish()
    assert w.state == "DRAINING"          # a KV reference is still out
    assert w.release_kv() and w.state == "QUIESCENT"
    assert w.terminate() and w.history == ["SERVING", "DRAINING", "QUIESCENT", "TERMINATED"]


def test_fence_rejects_request_routed_before_drain():
    w = m.Worker()
    late = w.ticket()                      # router picked this worker...
    w.begin_drain(0, 60)                   # ...then the drain started
    assert not w.admit(late)
    assert not w.admit(w.ticket())         # and nothing new is admitted while draining
    assert w.epoch == 1 and w.inflight == 0


def test_idle_worker_goes_quiescent_immediately():
    w = m.Worker()
    w.begin_drain(0, 60)
    assert w.state == "QUIESCENT"


def test_begin_drain_is_idempotent_and_keeps_deadline():
    w = m.Worker()
    w.admit(w.ticket())
    w.begin_drain(0, 10)
    assert w.begin_drain(5, 1000) and w.epoch == 1
    assert w.tick(9) == []
    assert w.tick(10) == ["timeout", "quiescent"]


def test_timeout_aborts_and_records():
    w = m.Worker()
    for _ in range(3):
        w.admit(w.ticket())
    w.acquire_kv()
    w.begin_drain(100, 30)
    assert w.tick(129.9) == [] and w.state == "DRAINING"
    assert w.tick(130) == ["timeout", "quiescent"]
    assert w.aborted == 3 and w.inflight == 0 and w.kv_refs == 0
    assert w.tick(200) == []


def test_illegal_transitions_and_counters():
    w = m.Worker()
    assert not w.finish() and not w.release_kv()
    assert not w.terminate()
    w.begin_drain(0, 1)
    assert not w.acquire_kv()              # QUIESCENT: KV is about to be released
    assert w.terminate()
    assert not w.begin_drain(1, 1) and not w.admit(w.ticket())


def test_random_interleavings_never_terminate_with_work_outstanding():
    rng = random.Random(11)
    for trial in range(200):
        w = m.Worker()
        tickets = []
        now = 0.0
        for _ in range(60):
            now += rng.random()
            op = rng.choice(["ticket", "admit", "finish", "kv+", "kv-", "drain", "tick", "term"])
            if op == "ticket":
                tickets.append(w.ticket())
            elif op == "admit" and tickets:
                ok = w.admit(tickets.pop(0))
                assert not (ok and w.state != "SERVING")
            elif op == "finish":
                w.finish()
            elif op == "kv+":
                allowed = w.state in ("SERVING", "DRAINING")
                assert w.acquire_kv() == allowed
            elif op == "kv-":
                w.release_kv()
            elif op == "drain":
                w.begin_drain(now, rng.choice([1, 5, 50]))
            elif op == "tick":
                w.tick(now)
            elif op == "term":
                was = (w.state, w.inflight, w.kv_refs)
                if w.terminate():
                    assert was[0] == "QUIESCENT" and was[1] == 0 and was[2] == 0
            assert w.inflight >= 0 and w.kv_refs >= 0
            if w.state in ("DRAINING", "QUIESCENT", "TERMINATED"):
                assert w.epoch == 1
