"""B4 · Engine config validation and memory fit — your implementation (run ./check.sh b4).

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
    7 `memory`                  weights + activation + kv_bytes > budget (explicit kv) or no
                                memory left for KV (derived kv_bytes == 0)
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
    raise NotImplementedError("kv_bytes_per_token")


def plan_memory(m: ModelSpec, c: EngineConfig, gpu_bytes: int, activation_bytes: int) -> dict:
    """How much KV the config buys and how many full-length requests it can hold."""
    raise NotImplementedError("plan_memory")


def validate(m: ModelSpec, c: EngineConfig, gpu_bytes: int, activation_bytes: int) -> list[str]:
    """Every reason this config should not become a Worker Revision, in a fixed order."""
    raise NotImplementedError("validate")
