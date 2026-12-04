"""B4 · Engine config validation and memory fit — reference solution.

Before a Worker Revision is built, the platform must reject configs that cannot start or cannot
serve: vLLM itself refuses some at startup (`SchedulerConfig._verify_args` in
vllm/config/scheduler.py; `check_enough_kv_cache_memory` in vllm/v1/core/kv_cache_utils.py), and
others start fine but turn into OOM or preemption storms under load. Catching both in CI is
cheaper than a canary that crash-loops (the lab's E9 lost 15 minutes to exactly that).

Rules (all tested):

- `kv_bytes_per_token(m)` = 2 (K and V) × num_layers × num_kv_heads × head_dim × dtype_bytes.
- `plan_memory(m, c, gpu_bytes, activation_bytes)`:
    budget      = gpu_bytes × c.gpu_memory_utilization
    kv_bytes    = c.kv_cache_memory_bytes if set, else budget − weight_bytes − activation_bytes
                  (never below 0)
    num_blocks  = kv_bytes // (kv_bytes_per_token × block_size)       (whole blocks only)
    kv_tokens   = num_blocks × block_size
    max_concurrency = kv_tokens / max_model_len  (float: how many full-length requests fit)
  returns a dict with exactly these keys plus "budget".
- `validate(m, c, gpu_bytes, activation_bytes)` returns error strings "<code>: <detail>" in this
  order (codes are what the tests check):
    1 `max_num_seqs`            max_num_seqs ≤ 0
    2 `batched_tokens`          max_num_batched_tokens ≤ 0
    3 `batched_lt_seqs`         max_num_batched_tokens < max_num_seqs (vLLM rejects it)
    4 `unchunked_lt_model_len`  chunked prefill off and max_num_batched_tokens < max_model_len
    5 `model_len`               max_model_len > m.max_position_embeddings
    6 `utilization`             gpu_memory_utilization not in (0, 1]
    7 `memory`                  explicit kv: weights + activation + kv_bytes > gpu_bytes (the
                                physical card: with an explicit KV size vLLM does not use the
                                utilization fraction to size KV); derived kv: kv_bytes == 0
                                (nothing left for KV after weights and activations)
    8 `kv_too_small`            kv_tokens < max_model_len; detail must contain
                                "estimated max len <kv_tokens>"
  Rules 7–8 are skipped if rule 6 failed (there is no meaningful budget).

API
    ModelSpec, EngineConfig                                   (given dataclasses)
    kv_bytes_per_token(m) -> int
    plan_memory(m, c, gpu_bytes, activation_bytes) -> dict
    validate(m, c, gpu_bytes, activation_bytes) -> list[str]
"""
from __future__ import annotations

from dataclasses import dataclass

GiB = 2**30
MiB = 2**20


@dataclass(frozen=True)
class ModelSpec:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int
    weight_bytes: int
    max_position_embeddings: int


@dataclass(frozen=True)
class EngineConfig:
    max_model_len: int
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    chunked_prefill: bool = True
    gpu_memory_utilization: float = 0.9
    kv_cache_memory_bytes: int | None = None
    block_size: int = 16


def kv_bytes_per_token(m: ModelSpec) -> int:
    """Bytes of K and V cache per token across all layers."""
    # GQA is why kv_heads (not attention heads) appears here: Qwen3-1.7B has 16 query heads but
    # 8 KV heads, which halves the KV footprint. MLA / sliding-window / hybrid models break this
    # formula (it becomes an upper bound): read the engine's own KV spec for those.
    return 2 * m.num_layers * m.num_kv_heads * m.head_dim * m.dtype_bytes


def plan_memory(m: ModelSpec, c: EngineConfig, gpu_bytes: int, activation_bytes: int) -> dict:
    """How much KV the config buys and how many full-length requests it can hold."""
    budget = gpu_bytes * c.gpu_memory_utilization
    if c.kv_cache_memory_bytes is not None:
        kv = c.kv_cache_memory_bytes
    else:
        # The derived path is what --gpu-memory-utilization does: whatever is left after weights
        # and the profiled activation peak becomes KV. On a GPU shared by several engines this
        # profile is wrong (it sees the others' memory as used), which is why the lab pinned
        # --kv-cache-memory-bytes per worker instead.
        kv = max(0, int(budget - m.weight_bytes - activation_bytes))
    per_block = kv_bytes_per_token(m) * c.block_size
    num_blocks = kv // per_block            # partial blocks are unusable
    kv_tokens = num_blocks * c.block_size
    return {"budget": budget, "kv_bytes": kv, "num_blocks": num_blocks, "kv_tokens": kv_tokens,
            "max_concurrency": kv_tokens / c.max_model_len}


def validate(m: ModelSpec, c: EngineConfig, gpu_bytes: int, activation_bytes: int) -> list[str]:
    """Every reason this config should not become a Worker Revision, in a fixed order."""
    errs = []
    if c.max_num_seqs <= 0:
        errs.append("max_num_seqs: must be positive")
    if c.max_num_batched_tokens <= 0:
        errs.append("batched_tokens: must be positive")
    if 0 < c.max_num_batched_tokens < c.max_num_seqs:
        # one step must be able to give every running sequence at least one decode token
        errs.append(f"batched_lt_seqs: max_num_batched_tokens {c.max_num_batched_tokens} < max_num_seqs {c.max_num_seqs}")
    if not c.chunked_prefill and 0 < c.max_num_batched_tokens < c.max_model_len:
        # without chunking a prompt must fit in one step, so the effective context limit would
        # silently become max_num_batched_tokens
        errs.append(f"unchunked_lt_model_len: {c.max_num_batched_tokens} < max_model_len {c.max_model_len}")
    if c.max_model_len > m.max_position_embeddings:
        errs.append(f"model_len: {c.max_model_len} > model limit {m.max_position_embeddings}")
    if not 0 < c.gpu_memory_utilization <= 1:
        errs.append("utilization: gpu_memory_utilization must be in (0, 1]")
        return errs
    p = plan_memory(m, c, gpu_bytes, activation_bytes)
    used = m.weight_bytes + activation_bytes + p["kv_bytes"]
    # Explicit KV is checked against the physical card, not the utilization budget. The lab ran
    # every worker with --gpu-memory-utilization=0.15 (4.8 GiB) and --kv-cache-memory-bytes=2560M,
    # i.e. 7.3 GiB per worker: vLLM accepted it because the explicit size overrides the fraction.
    # A validator that compared against the fraction would reject a config that is in production.
    if c.kv_cache_memory_bytes is not None and used > gpu_bytes:
        errs.append(f"memory: weights+activation+kv {used / GiB:.2f} GiB > GPU {gpu_bytes / GiB:.2f} GiB")
    elif c.kv_cache_memory_bytes is None and p["kv_bytes"] == 0:
        errs.append("memory: no memory left for KV cache after weights and activations")
    if p["kv_tokens"] < c.max_model_len:
        # vLLM's own startup check: the cache must hold at least ONE request of max_model_len,
        # and it tells you the length that would fit, which is the useful part of the message.
        errs.append(f"kv_too_small: {p['kv_tokens']} KV tokens < max_model_len {c.max_model_len}; "
                    f"estimated max len {p['kv_tokens']}")
    return errs
