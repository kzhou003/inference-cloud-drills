"""C3 · Serving cost levers: cost per good request, prefix reuse, quantization headroom, speculative decoding — your implementation (run ./check.sh c3).

The objective is cost per SLO-good request under a quality floor, not tokens/s. Each lever has a
back-of-envelope model that tells you whether it is worth a benchmark. vLLM reports speculative
decoding in exactly the counters used below (`SpecDecodingLogging.log` in
vllm/v1/spec_decode/metrics.py): mean acceptance length = 1 + accepted / drafts.

Rules (all tested):

- `economics(hourly_cost, good_requests, quality_pass, quality_min)` → {"cost_per_good",
  "good_per_dollar", "feasible"}; good_requests ≤ 0 → cost_per_good = inf, good_per_dollar = 0;
  feasible = quality_pass ≥ quality_min.
- `cheapest(configs)`: configs are dicts with name, hourly_cost, good_requests, quality_pass,
  quality_min. Return the name of the feasible config with the lowest cost_per_good (ties → name),
  or None. Infeasible configs never win, however cheap.
- `prefix_saved_tokens(prompt_tokens, shared_tokens, share_of_requests, block_size)`: expected
  prefill tokens saved per request. Only whole blocks of the shared prefix are reusable, and at
  least one prompt token is always recomputed (the engine needs logits for the last position):
  reusable = min(floor(shared / block_size) × block_size, floor((prompt − 1) / block_size) × block_size);
  result = share_of_requests × reusable.
- `kv_headroom_gib(gpu_gib, weight_gib, overhead_gib)` = gpu − weights − overhead (may be negative:
  "does not fit").
- `spec_expected_tokens(alpha, k)`: tokens produced per target forward pass with k draft tokens,
  each accepted independently with probability alpha, stopping at the first rejection, plus the
  bonus token: (1 − alpha^(k+1)) / (1 − alpha); alpha == 1 → k + 1. alpha ∉ [0, 1] or k < 0 → ValueError.
- `spec_cost_per_token(alpha, k, draft_cost)`: (1 + k · draft_cost) / spec_expected_tokens, in
  target-token-equivalents; plain decoding costs 1.
- `acceptance_from_counters(num_drafts, num_draft_tokens, num_accepted)` → {"acceptance_rate":
  accepted / draft_tokens, "mean_acceptance_length": 1 + accepted / drafts}; zero drafts → ValueError.

API
    economics, cheapest, prefix_saved_tokens, kv_headroom_gib,
    spec_expected_tokens, spec_cost_per_token, acceptance_from_counters
"""
from __future__ import annotations

import math


def economics(hourly_cost: float, good_requests: float, quality_pass: float = 1.0, quality_min: float = 0.0) -> dict:
    """Unit economics of one configuration over one hour."""
    raise NotImplementedError("economics")


def cheapest(configs: list[dict]) -> str | None:
    """Lowest cost per good request among configs that meet the quality floor."""
    raise NotImplementedError("cheapest")


def prefix_saved_tokens(prompt_tokens: int, shared_tokens: int, share_of_requests: float, block_size: int) -> float:
    """Expected prefill tokens skipped per request thanks to prefix caching."""
    raise NotImplementedError("prefix_saved_tokens")


def kv_headroom_gib(gpu_gib: float, weight_gib: float, overhead_gib: float) -> float:
    """Memory left for KV after weights and runtime overhead (negative = does not fit)."""
    raise NotImplementedError("kv_headroom_gib")


def spec_expected_tokens(alpha: float, k: int) -> float:
    """Expected tokens per target verification step (accepted drafts + 1 bonus)."""
    raise NotImplementedError("spec_expected_tokens")


def spec_cost_per_token(alpha: float, k: int, draft_cost: float) -> float:
    """Target-token-equivalent cost per generated token with speculative decoding."""
    raise NotImplementedError("spec_cost_per_token")


def acceptance_from_counters(num_drafts: int, num_draft_tokens: int, num_accepted: int) -> dict:
    """The two numbers vLLM logs for speculative decoding."""
    raise NotImplementedError("acceptance_from_counters")
