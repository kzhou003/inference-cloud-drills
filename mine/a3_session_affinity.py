"""A3 · Session soft affinity: TTL bindings, stream leases, spill and failover — your implementation (run ./check.sh a3).

Multi-turn chats and agents resend a growing prefix, so sending a session back to the worker that
holds its KV saves prefill. Dynamo keeps this as a binding table (`lib/router/session-affinity`):
a session binds to the worker that served it, the binding lives while requests keep arriving
within a TTL, a lease keeps it alive for as long as a response is still streaming, and bindings
are versioned so router replicas can merge them. Affinity is a *preference*: health and load win.

Rules (all tested):

- `route(session_id, now, loads, max_load)`: `loads` maps every currently healthy worker id to
  its active-request count. Returns `(worker_id, reason)`:
    * no live binding → choose `rendezvous(session_id, under)` where `under` = workers with
      load < max_load (or all healthy workers if none is under), bind, reason "new";
    * bound worker healthy and load < max_load → same worker, reason "hit";
    * bound worker missing from `loads` (unhealthy / gone) → rebind as for a new session,
      reason "failover";
    * bound worker healthy but load ≥ max_load → serve this request on the rendezvous choice
      among the other under-limit workers (or the bound worker if there is none), keep the
      binding unchanged, reason "spill".
  No healthy worker at all → ValueError.
- Every bind or rebind increments that session's `version` (1 for the first bind).
- A binding is live if it has an open lease, or `now - last_seen <= ttl_s`. "hit" and "spill"
  refresh `last_seen`; binding sets it.
- `open_lease(session_id)` / `close_lease(session_id)` count streams in flight; closing an unknown
  or zero lease returns False. Closing the last lease refreshes nothing (TTL counts from last_seen).
- `expire(now)` removes dead bindings and returns their ids sorted.
- `rendezvous(key, workers)` = the worker with the highest `stable_hash(key, worker)` (given):
  removing one worker only remaps the sessions that were on it.

API
    stable_hash(*parts) -> int                     (given)
    rendezvous(key, workers) -> str
    AffinityTable(ttl_s)
        .route(session_id, now, loads, max_load) -> (worker_id, reason)
        .open_lease(session_id) -> bool ; .close_lease(session_id) -> bool
        .expire(now) -> list[str] ; .binding(session_id) -> dict | None   (given)
"""
from __future__ import annotations

import hashlib


def stable_hash(*parts) -> int:
    """A process-independent 64-bit hash."""
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "big")


def rendezvous(key: str, workers) -> str:
    """Highest-random-weight choice of a worker for `key`."""
    raise NotImplementedError("rendezvous")


class AffinityTable:
    def __init__(self, ttl_s: float):
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")
        self.ttl_s = ttl_s
        self._b: dict[str, dict] = {}   # session -> {"worker", "last_seen", "leases", "version"}

    def binding(self, session_id: str) -> dict | None:
        """A copy of the binding record, or None."""
        b = self._b.get(session_id)
        return dict(b) if b else None


    def route(self, session_id: str, now: float, loads: dict, max_load: int) -> tuple[str, str]:
        """Choose a worker for one request of `session_id`."""
        raise NotImplementedError("AffinityTable.route")

    def open_lease(self, session_id: str) -> bool:
        """Mark one more response stream in flight for this session."""
        raise NotImplementedError("AffinityTable.open_lease")

    def close_lease(self, session_id: str) -> bool:
        """Mark one stream finished. False for unknown sessions or no open lease."""
        raise NotImplementedError("AffinityTable.close_lease")

    def expire(self, now: float) -> list[str]:
        """Drop bindings that are neither leased nor seen within the TTL."""
        raise NotImplementedError("AffinityTable.expire")
