"""B1 · Atomic admission ledger: reservations, lease expiry, epoch fencing — your implementation (run ./check.sh b1).

Before a request touches a worker, the router (or the worker's admission stage) books the KV
blocks it will need. Dynamo's slot tracker does this bookkeeping per worker
(`lib/router/slot-tracker`, "booking"); the lab router keeps `reserved_kv` per worker. Three
failure modes make it harder than `reserved += n`: two requests checking capacity at the same
time (over-booking), a client or router that crashes and never releases (leak), and a worker
that restarts while old "release" messages are still in flight (releasing someone else's booking).

Rules (all tested):

- `capacity` blocks; `reserved` is the sum of live bookings; `free = capacity - reserved`.
- `try_reserve(req_id, blocks, now, lease_s, epoch)` succeeds only if blocks ≥ 0, req_id has no
  booking, `epoch == self.epoch` and `reserved + blocks <= capacity`. The check and the write
  are one step: on failure NOTHING changes. Success stores the booking with
  `expires_at = now + lease_s` and returns True.
- `renew(req_id, now, lease_s)` moves expires_at to now + lease_s for an existing booking.
- `release(req_id, epoch)` frees a booking only if it exists AND was made in `epoch`; otherwise
  returns False and changes nothing. Releasing twice returns False the second time.
- `reap(now)` frees every booking with `expires_at < now` and returns their ids sorted.
- `bump_epoch()` (worker restarted, its KV is gone) drops every booking and returns the new epoch.
  After that, releases and reservations carrying the old epoch are rejected.
- Invariant at every point: 0 ≤ reserved ≤ capacity.

API
    Ledger(capacity)
        .epoch ; .reserved ; .free                                          (given properties)
        .try_reserve(req_id, blocks, now, lease_s, epoch) -> bool
        .renew(req_id, now, lease_s) -> bool
        .release(req_id, epoch) -> bool
        .reap(now) -> list[str]
        .bump_epoch() -> int
"""
from __future__ import annotations


class Ledger:
    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self._epoch = 0
        self._book: dict[str, tuple[int, float, int]] = {}   # req -> (blocks, expires_at, epoch)
        self._reserved = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def reserved(self) -> int:
        return self._reserved

    @property
    def free(self) -> int:
        return self.capacity - self._reserved

    def try_reserve(self, req_id: str, blocks: int, now: float, lease_s: float, epoch: int) -> bool:
        """Book `blocks` for `req_id` if everything checks out; otherwise change nothing."""
        raise NotImplementedError("Ledger.try_reserve")

    def renew(self, req_id: str, now: float, lease_s: float) -> bool:
        """Extend a live booking (a long stream sends heartbeats)."""
        raise NotImplementedError("Ledger.renew")

    def release(self, req_id: str, epoch: int) -> bool:
        """Free one booking made in `epoch`."""
        raise NotImplementedError("Ledger.release")

    def reap(self, now: float) -> list[str]:
        """Free bookings whose lease expired before `now` (crashed clients, lost releases)."""
        raise NotImplementedError("Ledger.reap")

    def bump_epoch(self) -> int:
        """The worker restarted: every booking refers to KV that no longer exists."""
        raise NotImplementedError("Ledger.bump_epoch")
