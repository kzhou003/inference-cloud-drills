"""A2 · KV-aware worker cost: chained prefix hashes, decaying overlap credit, softmax pick — your implementation (run ./check.sh a2).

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
    raise NotImplementedError("block_hashes")


def overlap_blocks(req_hashes: list[int], cached: set) -> int:
    """Number of leading request blocks the worker already holds."""
    raise NotImplementedError("overlap_blocks")


def worker_logit(req: KVRequest, worker: WorkerKV, min_active_prefill_tokens: int, weights: ScoreWeights) -> float:
    """Dynamo's default logit for one worker, in blocks."""
    raise NotImplementedError("worker_logit")


def softmax_probs(costs: dict[str, float], temperature: float) -> dict[str, float]:
    """Probability of each worker under the range-normalised softmax."""
    raise NotImplementedError("softmax_probs")


def pick(costs: dict[str, float], temperature: float, u: float) -> str:
    """Greedy at temperature 0, otherwise one softmax sample driven by u in [0, 1)."""
    raise NotImplementedError("pick")


def select(req: KVRequest, workers: list[WorkerKV], weights: ScoreWeights, temperature: float = 0.0,
           u: float = 0.0) -> tuple[str, dict[str, float]]:
    """Score every candidate and pick one."""
    raise NotImplementedError("select")
