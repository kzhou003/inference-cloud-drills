"""A2 · KV-aware worker cost: chained prefix hashes, decaying overlap credit, softmax pick — reference solution.

This is the cost function of NVIDIA Dynamo's KV router (`DefaultWorkerScorer::worker_logit` in
`lib/router/scheduler/src/selector/reference.rs`) and its picker (`softmax_sample_index` in
`lib/router/worker-selection/src/reference_picker.rs`), cut down to one device tier. Prefix
identity uses vLLM-style chained block hashes (`hash_block_tokens` in vllm/v1/core/kv_cache_utils.py).

Rules (all tested):

1. `block_hashes(tokens, block_size, salt)`: one hash per FULL block; hash i covers blocks 0..i
   (chain: h_i = H(h_{i-1}, tokens of block i, salt)). The partial last block gets no hash.
   Different salts (tenants) never share hashes. Use `stable_hash` (given), never Python's hash().
2. `overlap_blocks(req_hashes, cached)`: length of the longest prefix of req_hashes that is in
   the worker's `cached` set (stop at the first miss: chained hashes make later hits meaningless).
3. `worker_logit(req, w, min_active_prefill_tokens, weights)` (lower is better):
       request_blocks   = ceil(isl / block_size), at least 1
       excess_blocks    = max(0, w.active_prefill_tokens - min_active_prefill_tokens) / block_size
       decay            = 1 / (1 + credit_decay * excess_blocks / request_blocks)
       credit_blocks    = overlap_credit * decay * overlap_blocks
       raw_prefill      = (w.active_prefill_tokens + isl) / block_size
       prefill_cost     = prefill_load_scale * max(0, raw_prefill - credit_blocks)
       logit            = prefill_cost + w.decode_blocks + active_request_weight * w.active_requests
   `min_active_prefill_tokens` is the minimum over the candidate workers of this request.
4. `softmax_probs(costs, temperature)`: temperature > 0; all costs equal → uniform; otherwise
   p_i ∝ exp(-(c_i - c_min) / ((c_max - c_min) * temperature)). Costs are normalised by their
   range, so temperature is scale-free.
5. `pick(costs, temperature, u)`: temperature == 0 → lowest cost, ties → smallest worker id;
   else walk the softmax in sorted-worker-id order and return the first id with cumulative ≥ u
   (u in [0, 1); the last id if rounding leaves u above the total).
6. `select(req, workers, weights, temperature, u)` → (worker_id, {worker_id: logit}).

API
    stable_hash(*parts) -> int                                  (given)
    WorkerKV, KVRequest, ScoreWeights                           (given dataclasses)
    block_hashes(tokens, block_size, salt="") -> list[int]
    overlap_blocks(req_hashes, cached) -> int
    worker_logit(req, worker, min_active_prefill_tokens, weights) -> float
    softmax_probs(costs, temperature) -> dict[str, float]
    pick(costs, temperature, u) -> str
    select(req, workers, weights, temperature=0.0, u=0.0) -> tuple[str, dict[str, float]]
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field


def stable_hash(*parts) -> int:
    """A process-independent 64-bit hash (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "big")


@dataclass
class WorkerKV:
    worker_id: str
    cached: set = field(default_factory=set)   # block hashes resident in this worker's KV cache
    active_prefill_tokens: int = 0             # prefill work already queued on the worker
    decode_blocks: float = 0.0                 # KV blocks of sequences currently decoding
    active_requests: int = 0


@dataclass
class KVRequest:
    tokens: list
    block_size: int = 16
    salt: str = ""

    @property
    def isl(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class ScoreWeights:
    overlap_credit: float = 1.0
    credit_decay: float = 0.0
    prefill_load_scale: float = 1.0
    active_request_weight: float = 0.0


def block_hashes(tokens: list, block_size: int, salt: str = "") -> list[int]:
    """Chained hashes of the full blocks of `tokens`."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    out, parent = [], None
    for i in range(len(tokens) // block_size):
        # The parent hash is part of the key, so equal hash i implies equal blocks 0..i. That is
        # what lets the index store blocks independently and still answer "longest common prefix".
        # The salt is vLLM's "extra keys" slot (LoRA id, multimodal hash, cache_salt): without it
        # two tenants with the same system prompt would share KV, a cross-tenant side channel.
        parent = stable_hash(parent, tuple(tokens[i * block_size:(i + 1) * block_size]), salt)
        out.append(parent)
    return out


def overlap_blocks(req_hashes: list[int], cached: set) -> int:
    """Number of leading request blocks the worker already holds."""
    n = 0
    for h in req_hashes:
        if h not in cached:
            break  # a later block can only be reused if every block before it is reused
        n += 1
    return n


def worker_logit(req: KVRequest, worker: WorkerKV, min_active_prefill_tokens: int, weights: ScoreWeights) -> float:
    """Dynamo's default logit for one worker, in blocks."""
    bs = req.block_size
    request_blocks = max(1, math.ceil(req.isl / bs))
    ov = overlap_blocks(block_hashes(req.tokens, bs, req.salt), worker.cached)
    # The decay is the fix for the trap "cache-hot worker with a long queue": its credit shrinks as
    # its prefill backlog exceeds the least-loaded candidate's, measured in units of *this*
    # request's size. A worker at the load floor keeps its full credit (decay = 1).
    excess_blocks = max(0, worker.active_prefill_tokens - min_active_prefill_tokens) / bs
    decay = 1.0 / (1.0 + weights.credit_decay * excess_blocks / request_blocks)
    credit_blocks = weights.overlap_credit * decay * ov
    # Prefill cost counts the backlog AND this request's full prompt, then subtracts the credit:
    # cached blocks are prefill this worker does not have to do. Clamp at 0 so a huge credit
    # cannot make a worker look like it has negative work (downstream code assumes cost ≥ 0).
    raw_prefill = (worker.active_prefill_tokens + req.isl) / bs
    prefill_cost = weights.prefill_load_scale * max(0.0, raw_prefill - credit_blocks)
    # Decode cost is not reduced by cache hits: a hit saves prefill FLOPs, not decode KV.
    return prefill_cost + worker.decode_blocks + weights.active_request_weight * worker.active_requests


def softmax_probs(costs: dict[str, float], temperature: float) -> dict[str, float]:
    """Probability of each worker under the range-normalised softmax."""
    if temperature <= 0:
        raise ValueError("temperature must be positive for softmax")
    if not costs:
        raise ValueError("no candidates")
    lo, hi = min(costs.values()), max(costs.values())
    if lo == hi:
        return {k: 1.0 / len(costs) for k in costs}
    # Normalising by the range makes temperature dimensionless: T=1 means "the worst worker is
    # e^-1 as likely as the best", whatever the cost units. Subtracting the min first keeps
    # exp() from underflowing when costs are large (the same trick as max-subtraction in softmax).
    rng = hi - lo
    raw = {k: math.exp(-(c - lo) / (rng * temperature)) for k, c in costs.items()}
    z = sum(raw.values())
    return {k: v / z for k, v in raw.items()}


def pick(costs: dict[str, float], temperature: float, u: float) -> str:
    """Greedy at temperature 0, otherwise one softmax sample driven by u in [0, 1)."""
    if not costs:
        raise ValueError("no candidates")
    if temperature == 0:
        return min(costs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    probs = softmax_probs(costs, temperature)
    acc = 0.0
    order = sorted(probs)
    # Why sample at all? With many routers making decisions from the same stale snapshot, pure
    # argmin sends every request in a burst to the same "best" worker (herding). A little
    # temperature spreads a burst while still preferring cheap workers.
    for k in order:
        acc += probs[k]
        if u <= acc:
            return k
    return order[-1]


def select(req: KVRequest, workers: list[WorkerKV], weights: ScoreWeights, temperature: float = 0.0,
           u: float = 0.0) -> tuple[str, dict[str, float]]:
    """Score every candidate and pick one."""
    if not workers:
        raise ValueError("no candidates")
    floor = min(w.active_prefill_tokens for w in workers)
    logits = {w.worker_id: worker_logit(req, w, floor, weights) for w in workers}
    return pick(logits, temperature, u), logits
