import random

from drill import load

m = load("b1_reservation_ledger")


def test_reserve_until_full_then_fail_without_side_effects():
    L = m.Ledger(100)
    assert L.try_reserve("a", 60, 0, 30, 0)
    assert L.try_reserve("b", 40, 0, 30, 0)
    assert L.free == 0
    assert not L.try_reserve("c", 1, 0, 30, 0)
    assert L.reserved == 100
    assert L.release("a", 0) and L.free == 60
    assert L.try_reserve("c", 60, 0, 30, 0)


def test_duplicate_and_negative_requests_change_nothing():
    L = m.Ledger(10)
    assert L.try_reserve("a", 3, 0, 30, 0)
    assert not L.try_reserve("a", 1, 0, 30, 0)
    assert not L.try_reserve("x", -1, 0, 30, 0)
    assert L.reserved == 3


def test_zero_block_reservation_is_allowed_on_full_worker():
    L = m.Ledger(1)
    assert L.try_reserve("a", 1, 0, 30, 0)
    assert L.try_reserve("z", 0, 0, 30, 0)


def test_release_is_idempotent_and_unknown_is_false():
    L = m.Ledger(10)
    L.try_reserve("a", 5, 0, 30, 0)
    assert L.release("a", 0)
    assert not L.release("a", 0)
    assert not L.release("nope", 0)
    assert L.reserved == 0


def test_lease_expiry_reclaims_leaks_and_renew_extends():
    L = m.Ledger(10)
    L.try_reserve("leaky", 4, 0, 10, 0)
    L.try_reserve("streaming", 4, 0, 10, 0)
    assert L.reap(10) == []            # expires_at == now is not expired yet
    assert L.renew("streaming", 9, 10)
    assert L.reap(10.5) == ["leaky"]
    assert L.reserved == 4
    assert not L.renew("leaky", 11, 10)
    assert L.reap(19.5) == ["streaming"]


def test_epoch_bump_drops_bookings_and_fences_stale_messages():
    L = m.Ledger(10)
    L.try_reserve("a", 5, 0, 30, 0)
    assert L.bump_epoch() == 1 and L.reserved == 0
    assert not L.try_reserve("b", 1, 0, 30, 0)     # router still on epoch 0
    assert L.try_reserve("a", 7, 0, 30, 1)         # client retry reuses the id
    assert not L.release("a", 0)                    # late release from before the restart
    assert L.reserved == 7
    assert L.release("a", 1)


def test_invariant_holds_over_random_operations():
    rng = random.Random(7)
    L = m.Ledger(64)
    live: dict[str, tuple[int, int]] = {}
    now = 0.0
    for i in range(5000):
        now += rng.random()
        op = rng.random()
        if op < 0.5:
            rid, n = f"r{rng.randrange(200)}", rng.randint(0, 20)
            before = L.reserved
            ok = L.try_reserve(rid, n, now, rng.choice([2, 5, 50]), L.epoch)
            assert ok == (rid not in live and before + n <= 64)
            if ok:
                live[rid] = (n, L.epoch)
            else:
                assert L.reserved == before
        elif op < 0.8 and live:
            rid = rng.choice(sorted(live))
            assert L.release(rid, live[rid][1])
            del live[rid]
        elif op < 0.97:
            for rid in L.reap(now):
                del live[rid]
        else:
            L.bump_epoch()
            live.clear()
        assert 0 <= L.reserved <= 64
        assert L.reserved == sum(n for n, _ in live.values())
