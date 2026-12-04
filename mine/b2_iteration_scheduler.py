"""B2 · One vLLM v1 scheduler step: running first, long-prefill cap, chunked prefill, preemption — your implementation (run ./check.sh b2).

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
    raise NotImplementedError("schedule")
