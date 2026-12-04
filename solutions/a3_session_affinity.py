"""A3 · Session soft affinity: TTL bindings, stream leases, spill and failover — reference solution.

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
    workers = list(workers)
    if not workers:
        raise ValueError("no workers")
    # Compare with `hash(key) % len(workers)`: adding or removing one worker changes len() and
    # remaps almost every key, i.e. every session loses its cache at once. With rendezvous each
    # key keeps its winner unless the winner itself disappears.
    return max(workers, key=lambda w: (stable_hash(key, w), w))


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

    def _live(self, b: dict, now: float) -> bool:
        return b["leases"] > 0 or now - b["last_seen"] <= self.ttl_s

    def route(self, session_id: str, now: float, loads: dict, max_load: int) -> tuple[str, str]:
        """Choose a worker for one request of `session_id`."""
        if not loads:
            raise ValueError("no healthy workers")
        under = [w for w, n in loads.items() if n < max_load]
        b = self._b.get(session_id)
        if b is not None and not self._live(b, now):
            b = None  # expired: behave exactly like a new session
        if b is None or b["worker"] not in loads:
            # New or failover: pick by rendezvous among workers with room. Falling back to all
            # healthy workers when everyone is full keeps the session routable; admission control,
            # not affinity, is the place to say "no".
            target = rendezvous(session_id, under or list(loads))
            # The version keeps counting across expiry: replicas merge bindings by version, so a
            # stale replica's "v1 → worker A" must never overwrite our newer binding.
            old = self._b.get(session_id)
            self._b[session_id] = {"worker": target, "last_seen": now,
                                   # an expired binding has no leases; a failed-over one keeps the
                                   # count of streams still in flight for the session
                                   "leases": old["leases"] if old else 0,
                                   "version": (old["version"] if old else 0) + 1}
            return target, ("failover" if b is not None else "new")
        b["last_seen"] = now
        if loads[b["worker"]] < max_load:
            return b["worker"], "hit"
        # Soft affinity: the bound worker is healthy but full. Serve this request elsewhere and
        # KEEP the binding, because the cache is still there and the overload is usually brief.
        # Rebinding here would make the session flap between workers and lose its cache twice.
        others = [w for w in under if w != b["worker"]]
        if not others:
            return b["worker"], "spill"
        return rendezvous(session_id, others), "spill"

    def open_lease(self, session_id: str) -> bool:
        """Mark one more response stream in flight for this session."""
        b = self._b.get(session_id)
        if b is None:
            return False
        b["leases"] += 1
        return True

    def close_lease(self, session_id: str) -> bool:
        """Mark one stream finished. False for unknown sessions or no open lease."""
        b = self._b.get(session_id)
        if b is None or b["leases"] == 0:
            return False
        b["leases"] -= 1
        return True

    def expire(self, now: float) -> list[str]:
        """Drop bindings that are neither leased nor seen within the TTL."""
        dead = sorted(s for s, b in self._b.items() if not self._live(b, now))
        for s in dead:
            del self._b[s]
        return dead
