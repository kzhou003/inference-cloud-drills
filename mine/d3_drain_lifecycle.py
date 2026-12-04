"""D3 · Worker drain lifecycle with an admission fence — your implementation (run ./check.sh d3).

A Pod's termination knows nothing about streams in flight, KV references, or a request the router
picked a millisecond ago that has not arrived yet. The handbook's safe order is: mark DRAINING →
close admission (with a fence for in-flight routing decisions) → remove from eligibility → wait
for in-flight work and KV references to reach zero → QUIESCENT → only then terminate.
(`preStop: sleep` only buys time for endpoint propagation; it proves nothing. The lab measured 20
truncated streams with the default deletion and 0 after a real drain.)

Rules (all tested):

- States: SERVING → DRAINING → QUIESCENT → TERMINATED. `epoch` starts at 0.
- `ticket()` → the current epoch; the router takes one when it picks this worker.
- `admit(ticket)` succeeds only in SERVING and only if ticket == epoch; it increments inflight.
  (begin_drain bumps the epoch, so a request routed before the drain but arriving after it is
  refused: the fence.)
- `finish()` decrements inflight (False if already 0); `acquire_kv()` / `release_kv()` count KV
  references held by other components (async KV transfer, prefix shared with a migrating request).
  acquire_kv only succeeds in SERVING or DRAINING (False after QUIESCENT: nobody may grab KV that
  is about to be released); release below 0 → False.
- `begin_drain(now, timeout_s)`: SERVING → DRAINING, epoch += 1, deadline = now + timeout_s;
  returns True. Called again while DRAINING or QUIESCENT: returns True and changes nothing
  (idempotent). From TERMINATED: False.
- DRAINING becomes QUIESCENT as soon as inflight == 0 and kv_refs == 0 (checked on finish,
  release_kv, begin_drain and tick).
- `tick(now)`: if DRAINING and now ≥ deadline, the drain times out: record `aborted =
  inflight`, set inflight = 0, kv_refs = 0, go QUIESCENT. Returns the list of events that happened
  in this call ("quiescent", "timeout").
- `terminate()` only from QUIESCENT (True); anything else False.
- `history` lists every state the worker entered, starting with "SERVING".

API
    Worker() with .state .epoch .inflight .kv_refs .aborted .history  (given attributes)
    ticket, admit, finish, acquire_kv, release_kv, begin_drain, tick, terminate
"""
from __future__ import annotations


class Worker:
    def __init__(self):
        self.state = "SERVING"
        self.epoch = 0
        self.inflight = 0
        self.kv_refs = 0
        self.aborted = 0
        self.deadline = None
        self.history = ["SERVING"]

    def _go(self, s: str) -> None:
        self.state = s
        self.history.append(s)

    def _maybe_quiescent(self) -> bool:
        if self.state == "DRAINING" and self.inflight == 0 and self.kv_refs == 0:
            self._go("QUIESCENT")
            return True
        return False

    def ticket(self) -> int:
        """The epoch a router records when it selects this worker."""
        raise NotImplementedError("Worker.ticket")

    def admit(self, ticket: int) -> bool:
        """Accept a request routed with `ticket`."""
        raise NotImplementedError("Worker.admit")

    def finish(self) -> bool:
        """A request completed (or was cancelled by the client)."""
        raise NotImplementedError("Worker.finish")

    def acquire_kv(self) -> bool:
        """Another component takes a reference to this worker's KV."""
        raise NotImplementedError("Worker.acquire_kv")

    def release_kv(self) -> bool:
        """Drop one KV reference."""
        raise NotImplementedError("Worker.release_kv")

    def begin_drain(self, now: float, timeout_s: float) -> bool:
        """Stop admitting; start waiting for in-flight work and KV references."""
        raise NotImplementedError("Worker.begin_drain")

    def tick(self, now: float) -> list[str]:
        """Advance time; enforce the drain timeout."""
        raise NotImplementedError("Worker.tick")

    def terminate(self) -> bool:
        """Release the GPU. Only safe when nothing references this worker any more."""
        raise NotImplementedError("Worker.terminate")
