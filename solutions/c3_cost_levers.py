"""C3 · Serving cost levers: cost per good request, prefix reuse, quantization headroom, speculative decoding — reference solution.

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
    if good_requests <= 0:
        return {"cost_per_good": math.inf, "good_per_dollar": 0.0, "feasible": quality_pass >= quality_min}
    return {"cost_per_good": hourly_cost / good_requests, "good_per_dollar": good_requests / hourly_cost,
            "feasible": quality_pass >= quality_min}


def cheapest(configs: list[dict]) -> str | None:
    """Lowest cost per good request among configs that meet the quality floor."""
    best = None
    for c in configs:
        e = economics(c["hourly_cost"], c["good_requests"], c.get("quality_pass", 1.0), c.get("quality_min", 0.0))
        # Quality is a constraint, not a term in the objective: a 10% cheaper config that fails
        # the eval is not "a bit worse", it is not shippable. Same pattern as filter-then-score.
        if not e["feasible"]:
            continue
        key = (e["cost_per_good"], c["name"])
        if best is None or key < best:
            best = key
    return best[1] if best else None


def prefix_saved_tokens(prompt_tokens: int, shared_tokens: int, share_of_requests: float, block_size: int) -> float:
    """Expected prefill tokens skipped per request thanks to prefix caching."""
    if block_size <= 0 or not 0 <= share_of_requests <= 1:
        raise ValueError("bad block_size or share")
    # Two engine facts the naive "70% × 6000" misses: KV is cached in whole blocks, so a shared
    # prefix of 6000 tokens with block 16 reuses 5984; and a fully cached prompt still recomputes
    # its last token, because sampling needs that position's logits.
    reusable = min((shared_tokens // block_size) * block_size, ((prompt_tokens - 1) // block_size) * block_size)
    return share_of_requests * max(0, reusable)


def kv_headroom_gib(gpu_gib: float, weight_gib: float, overhead_gib: float) -> float:
    """Memory left for KV after weights and runtime overhead (negative = does not fit)."""
    return gpu_gib - weight_gib - overhead_gib


def spec_expected_tokens(alpha: float, k: int) -> float:
    """Expected tokens per target verification step (accepted drafts + 1 bonus)."""
    if not 0 <= alpha <= 1 or k < 0:
        raise ValueError("alpha in [0, 1], k >= 0")
    if alpha == 1:
        return float(k + 1)
    # Draft i is kept only if drafts 1..i all are: P = alpha^i. Sum over i=0..k of alpha^i is the
    # geometric series below (i=0 is the bonus token the target always produces). This is why a
    # longer draft has diminishing returns: with alpha = 0.6, k=3 gives 2.18 tokens and k=8 only 2.47.
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def spec_cost_per_token(alpha: float, k: int, draft_cost: float) -> float:
    """Target-token-equivalent cost per generated token with speculative decoding."""
    return (1 + k * draft_cost) / spec_expected_tokens(alpha, k)


def acceptance_from_counters(num_drafts: int, num_draft_tokens: int, num_accepted: int) -> dict:
    """The two numbers vLLM logs for speculative decoding."""
    if num_drafts <= 0 or num_draft_tokens <= 0:
        raise ValueError("no drafts")
    return {"acceptance_rate": num_accepted / num_draft_tokens,
            # "conventionally includes the bonus token" (vLLM's comment), hence the 1 +
            "mean_acceptance_length": 1 + num_accepted / num_drafts}
