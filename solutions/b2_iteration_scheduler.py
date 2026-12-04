"""B2 · One vLLM v1 scheduler step: running first, long-prefill cap, chunked prefill, preemption — reference solution.

vLLM's `Scheduler.schedule()` (vllm/v1/core/sched/scheduler.py) has no "prefill phase" and
"decode phase": every request just has `num_tokens` (prompt + generated so far) and
`num_computed_tokens`, and each step hands out a token budget so the computed count catches up.
A decode is a request that is 1 token behind; a prefill is a request many tokens behind.

Rules of `schedule()` (all tested), following the pinned vLLM code with FCFS policy:

1. RUNNING pass, in list order, while budget > 0:
   n = num_tokens - num_computed; if 0 < long_prefill_threshold < n: n = threshold;
   n = min(n, budget); skip the request if n == 0.
   Ask the KV pool for blocks covering num_computed + n tokens. While that fails, preempt the
   LAST request of `running` (pop it, free its KV, set num_computed = 0, num_preemptions += 1,
   insert it at the FRONT of `waiting`, record its id in `preempted`). If the victim is the
   request itself, stop the whole RUNNING pass. Otherwise schedule n tokens for it.
2. WAITING pass runs only if nothing was preempted in this step. While waiting is non-empty,
   budget > 0 and len(running) < max_num_seqs, look at the head:
   n = num_tokens - num_computed, apply long_prefill_threshold as above;
   if chunked_prefill is False and n > budget: skip this request (it stays in waiting, in its
   original position relative to other skipped requests) and look at the next one;
   n = min(n, budget); if the KV pool cannot cover num_computed + n: stop the pass (no
   preemption for new work); else move it to the end of `running` and schedule n tokens.
3. Finally every scheduled request's num_computed += its tokens.
Return StepOut(scheduled={req_id: tokens} in scheduling order, preempted=[ids]).

Invariants: sum(scheduled) ≤ token_budget; the KV pool never over-allocates; len(running) only
grows up to max_num_seqs in the waiting pass.

API
    Req, KVPool, State, StepOut, advance(state, out)            (given)
    schedule(state, token_budget, max_num_seqs, long_prefill_threshold=0, chunked_prefill=True) -> StepOut
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(eq=False)
class Req:
    req_id: str
    num_tokens: int              # prompt + output tokens so far
    max_new_tokens: int = 1      # finishes after generating this many
    num_computed: int = 0
    generated: int = 0
    num_preemptions: int = 0


class KVPool:
    """Counts blocks per request. allocate() is all-or-nothing."""

    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks, self.block_size = num_blocks, block_size
        self.held: dict[str, int] = {}

    @property
    def free_blocks(self) -> int:
        return self.num_blocks - sum(self.held.values())

    def allocate(self, req: Req, total_tokens: int) -> bool:
        need = math.ceil(total_tokens / self.block_size) - self.held.get(req.req_id, 0)
        if need > self.free_blocks:
            return False
        if need > 0:
            self.held[req.req_id] = self.held.get(req.req_id, 0) + need
        return True

    def free(self, req: Req) -> None:
        self.held.pop(req.req_id, None)


@dataclass
class State:
    running: list
    waiting: list
    kv: KVPool


@dataclass
class StepOut:
    scheduled: dict = field(default_factory=dict)
    preempted: list = field(default_factory=list)


def advance(st: State, out: StepOut) -> list[str]:
    """Pretend the GPU ran the step: a request whose computed count caught up samples one token;
    a request that reached max_new_tokens finishes and frees its KV. Returns finished ids."""
    done = []
    for r in list(st.running):
        if r.req_id in out.scheduled and r.num_computed == r.num_tokens:
            r.num_tokens += 1
            r.generated += 1
            if r.generated >= r.max_new_tokens:
                st.running.remove(r)
                st.kv.free(r)
                done.append(r.req_id)
    return done


def schedule(st: State, token_budget: int, max_num_seqs: int, long_prefill_threshold: int = 0,
             chunked_prefill: bool = True) -> StepOut:
    """Plan one engine step. Mutates the state as described in the module docstring."""
    out = StepOut()
    budget = token_budget

    # ---- RUNNING first. Already-admitted work gets the budget before new work: a request that
    # is mid-decode holds KV and a user is watching its stream, so starving it to start a new
    # prompt hurts TPOT for everyone already admitted. This is "decode-first" in effect, though
    # the code never says "decode": a running request 1 token behind just asks for 1 token.
    i = 0
    stop = False
    while i < len(st.running) and budget > 0 and not stop:
        r = st.running[i]
        n = r.num_tokens - r.num_computed
        if 0 < long_prefill_threshold < n:
            # Cap how much of one long prompt runs per step, so a 30K-token prompt cannot take the
            # whole budget and stall every decode in the batch (the TTFT-for-others vs ITL trade).
            n = long_prefill_threshold
        n = min(n, budget)
        if n == 0:
            i += 1
            continue
        while not st.kv.allocate(r, r.num_computed + n):
            # Out of KV. FCFS evicts the most recently admitted request (end of the list): it has
            # the least work invested, so recomputing it wastes the least. Recompute, not swap:
            # its KV is simply dropped and it re-prefills prompt + generated tokens later.
            victim = st.running.pop()
            st.kv.free(victim)
            victim.num_computed = 0
            victim.num_preemptions += 1
            st.waiting.insert(0, victim)   # front: it goes back in before newer arrivals
            out.preempted.append(victim.req_id)
            if victim is r:
                stop = True                # nothing left to preempt for this request
                break
        if stop:
            break
        out.scheduled[r.req_id] = n
        budget -= n
        i += 1

    # ---- WAITING only if this step did not preempt. Admitting new work in the same step we just
    # evicted someone for lack of KV would evict-then-refill: thrash.
    if not out.preempted:
        skipped = []
        while st.waiting and budget > 0 and len(st.running) < max_num_seqs:
            r = st.waiting[0]
            n = r.num_tokens - r.num_computed
            if 0 < long_prefill_threshold < n:
                n = long_prefill_threshold
            if not chunked_prefill and n > budget:
                # Without chunking a prompt must fit in one step. Skip it (keep its place) and let
                # a smaller request behind it use the budget: this is where non-chunked engines
                # starve long prompts under load.
                skipped.append(st.waiting.pop(0))
                continue
            n = min(n, budget)
            if not st.kv.allocate(r, r.num_computed + n):
                break                      # head-of-line: no preemption to admit new work
            st.waiting.pop(0)
            st.running.append(r)
            out.scheduled[r.req_id] = n
            budget -= n
        st.waiting[0:0] = skipped          # skipped requests return to the front, in order

    by_id = {r.req_id: r for r in st.running}
    for rid, n in out.scheduled.items():
        by_id[rid].num_computed += n
    return out
