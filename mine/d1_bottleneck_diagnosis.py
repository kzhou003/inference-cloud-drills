"""D1 · Evidence-based bottleneck diagnosis — your implementation (run ./check.sh d1).

Before anything changes a vLLM flag, the Worker Optimizer must name a bottleneck and show the
evidence. One metric is never enough: "TTFT high" means capacity if the GPU is busy and the host
if it is not. This drill is the handbook's symptom → hypothesis matrix as code, with the two
properties that make it usable by automation: every finding lists the signals that fired it, and
"not enough evidence" is an answer.

Rules (all tested). Input: a dict of signals; any may be missing. Thresholds are in TH (given).

Findings, emitted in THIS priority order (several can fire at once):
 1 "kv_pressure"         kv_usage ≥ 0.90 OR preemption_rate ≥ 0.05
 2 "capacity"            queue_ms > 100 AND gpu_util ≥ 0.85
 3 "host_or_api"         queue_ms > 100 AND gpu_util < 0.85 AND cpu_util ≥ 0.80
 4 "decode_batch"        tpot_ms > tpot_slo_ms AND running ≥ 32 AND gpu_util ≥ 0.85
 5 "launch_or_sync"      tpot_ms > tpot_slo_ms AND gpu_util < 0.50 AND cpu_util ≥ 0.80
 6 "over_concurrency"    throughput_ratio ≥ 1.0 AND goodput_ratio < 0.90 AND timeout_rate > 0.01
 7 "prefix_locality"     prefix_hit_expected − prefix_hit ≥ 0.30
 8 "underloaded"         gpu_util < 0.30 AND queue_ms < 10 AND throughput_ratio < 0.50
Rule 1 fires on either signal alone (whichever are present); every other rule fires only if ALL
the signals it reads are present. Each Finding has `cause`, `evidence` (a list of "name=value"
strings, one per signal the rule read and found, in the order listed above) and `actions` (a copy
of ACTIONS[cause], given).
If nothing fires, return a single Finding("insufficient_evidence", evidence=[sorted names of the
expected signals that are missing, as "missing:<name>"], actions=ACTIONS["insufficient_evidence"]).
EXPECTED (given) lists every signal name.

API
    TH, ACTIONS, EXPECTED, Finding          (given)
    diagnose(signals) -> list[Finding]
"""
from __future__ import annotations

from dataclasses import dataclass, field

TH = {"kv_usage": 0.90, "preemption_rate": 0.05, "queue_ms": 100, "gpu_high": 0.85, "cpu_high": 0.80,
      "running": 32, "gpu_low": 0.50, "goodput": 0.90, "timeout": 0.01, "prefix_gap": 0.30,
      "gpu_idle": 0.30, "queue_idle": 10, "throughput_low": 0.50}

ACTIONS = {
    "kv_pressure": ["tighten admission / KV reservation", "lower max_num_seqs or max_model_len", "add KV budget or replicas"],
    "capacity": ["scale out", "enable admission control", "route to another pool"],
    "host_or_api": ["profile tokenizer / API server CPU", "add api-server processes", "check scheduler gaps"],
    "decode_batch": ["lower max_num_seqs for this profile", "split interactive and batch pools", "evaluate KV dtype / quantization"],
    "launch_or_sync": ["check CUDA graphs / compile", "profile host launch overhead"],
    "over_concurrency": ["cap concurrency per worker", "protect interactive class", "switch worker profile"],
    "prefix_locality": ["check token-level prefix identity", "enable cache-aware routing", "check eviction"],
    "underloaded": ["replay a fixed trace before tuning", "check upstream supply / client limits"],
    "insufficient_evidence": ["collect the missing signals before acting"],
}

EXPECTED = ["kv_usage", "preemption_rate", "queue_ms", "gpu_util", "cpu_util", "tpot_ms", "tpot_slo_ms", "running",
            "throughput_ratio", "goodput_ratio", "timeout_rate", "prefix_hit", "prefix_hit_expected"]


@dataclass
class Finding:
    cause: str
    evidence: list = field(default_factory=list)
    actions: list = field(default_factory=list)


def diagnose(signals: dict) -> list[Finding]:
    """All causes the evidence supports, most urgent first."""
    raise NotImplementedError("diagnose")
