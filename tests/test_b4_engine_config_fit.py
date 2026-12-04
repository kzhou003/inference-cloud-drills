import pytest

from drill import load

m = load("b4_engine_config_fit")
GiB, MiB = 2**30, 2**20

QWEN3_17B = m.ModelSpec(num_layers=28, num_kv_heads=8, head_dim=128, dtype_bytes=2,
                        weight_bytes=int(3.8 * GiB), max_position_embeddings=40960)
QWEN3_8B = m.ModelSpec(36, 8, 128, 2, int(15.3 * GiB), 40960)


def codes(errs):
    return [e.split(":")[0] for e in errs]


def test_kv_bytes_per_token_uses_kv_heads():
    assert m.kv_bytes_per_token(QWEN3_17B) == 114688
    assert m.kv_bytes_per_token(QWEN3_8B) == 147456


def test_plan_matches_the_lab_measurement():
    # lab: --kv-cache-memory-bytes=2560M, vLLM block 64 → 365 blocks, 23,360 tokens
    c = m.EngineConfig(max_model_len=8192, kv_cache_memory_bytes=2560 * MiB, block_size=64, gpu_memory_utilization=0.9)
    p = m.plan_memory(QWEN3_17B, c, 32 * GiB, GiB)
    assert p["num_blocks"] == 365 and p["kv_tokens"] == 23360
    assert p["max_concurrency"] == pytest.approx(23360 / 8192)


def test_derived_kv_from_utilization():
    c = m.EngineConfig(max_model_len=8192, gpu_memory_utilization=0.5, block_size=16)
    p = m.plan_memory(QWEN3_17B, c, 32 * GiB, 2 * GiB)
    assert p["kv_bytes"] == int(16 * GiB - QWEN3_17B.weight_bytes - 2 * GiB)
    assert p["kv_tokens"] % 16 == 0 and p["kv_tokens"] == p["num_blocks"] * 16


def test_valid_config_has_no_errors():
    c = m.EngineConfig(max_model_len=8192, max_num_seqs=64, max_num_batched_tokens=8192)
    assert m.validate(QWEN3_17B, c, 32 * GiB, GiB) == []


def test_scheduler_rules_in_order():
    c = m.EngineConfig(max_model_len=8192, max_num_seqs=256, max_num_batched_tokens=128, chunked_prefill=False)
    assert codes(m.validate(QWEN3_17B, c, 32 * GiB, GiB)) == ["batched_lt_seqs", "unchunked_lt_model_len"]
    c = m.EngineConfig(max_model_len=8192, max_num_seqs=0, max_num_batched_tokens=0)
    assert codes(m.validate(QWEN3_17B, c, 32 * GiB, GiB))[:2] == ["max_num_seqs", "batched_tokens"]


def test_chunked_prefill_allows_small_token_budget():
    c = m.EngineConfig(max_model_len=32768, max_num_seqs=64, max_num_batched_tokens=2048, chunked_prefill=True)
    assert m.validate(QWEN3_17B, c, 32 * GiB, GiB) == []


def test_model_len_over_model_limit():
    c = m.EngineConfig(max_model_len=65536)
    assert "model_len" in codes(m.validate(QWEN3_17B, c, 80 * GiB, GiB))


def test_bad_utilization_stops_memory_checks():
    c = m.EngineConfig(max_model_len=8192, gpu_memory_utilization=1.5)
    assert codes(m.validate(QWEN3_17B, c, 32 * GiB, GiB)) == ["utilization"]


def test_explicit_kv_is_checked_against_the_card_not_the_fraction():
    # the lab's real worker config: 0.15 utilization, 2560M KV → 7.3 GiB per worker, and it runs
    lab = m.EngineConfig(max_model_len=8192, gpu_memory_utilization=0.15, kv_cache_memory_bytes=2560 * MiB, block_size=64)
    assert m.validate(QWEN3_17B, lab, 32 * GiB, GiB) == []
    too_big = m.EngineConfig(max_model_len=8192, gpu_memory_utilization=0.15, kv_cache_memory_bytes=28 * GiB)
    assert codes(m.validate(QWEN3_17B, too_big, 32 * GiB, GiB)) == ["memory"]


def test_weights_leave_no_room_for_kv():
    c = m.EngineConfig(max_model_len=8192, gpu_memory_utilization=0.5)
    errs = m.validate(QWEN3_8B, c, 32 * GiB, 2 * GiB)
    assert codes(errs) == ["memory", "kv_too_small"]


def test_kv_too_small_reports_estimated_max_len():
    c = m.EngineConfig(max_model_len=32768, kv_cache_memory_bytes=2560 * MiB, block_size=64, gpu_memory_utilization=0.9)
    errs = m.validate(QWEN3_17B, c, 32 * GiB, GiB)
    assert codes(errs) == ["kv_too_small"] and "estimated max len 23360" in errs[0]
