"""D1 · Evidence-based bottleneck diagnosis — reference solution.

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
    s = signals
    out: list[Finding] = []

    def have(*names):
        return all(s.get(n) is not None for n in names)

    def ev(*names):
        return [f"{n}={s[n]}" for n in names]

    def add(cause, names):
        out.append(Finding(cause, ev(*names), list(ACTIONS[cause])))

    # 1. KV first: once the cache is full the engine preempts and recomputes, which shows up as
    # queueing AND high GPU, so rule 2 would also fire; but adding replicas or "scaling" will not
    # help the preemption loop on the existing ones, and raising concurrency makes it worse.
    # Either signal alone is enough, and only the signals that are present are cited.
    kv_names = [n for n in ("kv_usage", "preemption_rate") if s.get(n) is not None]
    if (s.get("kv_usage") is not None and s["kv_usage"] >= TH["kv_usage"]) or \
            (s.get("preemption_rate") is not None and s["preemption_rate"] >= TH["preemption_rate"]):
        add("kv_pressure", kv_names)
    if have("queue_ms", "gpu_util") and s["queue_ms"] > TH["queue_ms"] and s["gpu_util"] >= TH["gpu_high"]:
        add("capacity", ["queue_ms", "gpu_util"])
    # 3. Queueing with an idle GPU means requests are stuck BEFORE the GPU: tokenizer, API
    # server, a single-threaded detokenizer, or scheduling holes. More GPUs fix nothing here.
    if have("queue_ms", "gpu_util", "cpu_util") and s["queue_ms"] > TH["queue_ms"] and \
            s["gpu_util"] < TH["gpu_high"] and s["cpu_util"] >= TH["cpu_high"]:
        add("host_or_api", ["queue_ms", "gpu_util", "cpu_util"])
    if have("tpot_ms", "tpot_slo_ms", "running", "gpu_util") and s["tpot_ms"] > s["tpot_slo_ms"] and \
            s["running"] >= TH["running"] and s["gpu_util"] >= TH["gpu_high"]:
        add("decode_batch", ["tpot_ms", "tpot_slo_ms", "running", "gpu_util"])
    if have("tpot_ms", "tpot_slo_ms", "gpu_util", "cpu_util") and s["tpot_ms"] > s["tpot_slo_ms"] and \
            s["gpu_util"] < TH["gpu_low"] and s["cpu_util"] >= TH["cpu_high"]:
        add("launch_or_sync", ["tpot_ms", "tpot_slo_ms", "gpu_util", "cpu_util"])
    # 6. "Throughput is great" and "users are unhappy" at the same time: the system is buying
    # tokens/s with tail latency. The fix is LESS concurrency, the opposite of the instinct.
    if have("throughput_ratio", "goodput_ratio", "timeout_rate") and s["throughput_ratio"] >= 1.0 and \
            s["goodput_ratio"] < TH["goodput"] and s["timeout_rate"] > TH["timeout"]:
        add("over_concurrency", ["throughput_ratio", "goodput_ratio", "timeout_rate"])
    if have("prefix_hit", "prefix_hit_expected") and s["prefix_hit_expected"] - s["prefix_hit"] >= TH["prefix_gap"]:
        add("prefix_locality", ["prefix_hit", "prefix_hit_expected"])
    # 8. Low utilisation with no queue is not a GPU problem: there is no work. Tuning engine flags
    # under this load measures nothing; replay a trace that actually loads the worker first.
    if have("gpu_util", "queue_ms", "throughput_ratio") and s["gpu_util"] < TH["gpu_idle"] and \
            s["queue_ms"] < TH["queue_idle"] and s["throughput_ratio"] < TH["throughput_low"]:
        add("underloaded", ["gpu_util", "queue_ms", "throughput_ratio"])
    if not out:
        # An explicit "I don't know" is a feature: automation that must always name a root cause
        # will name a wrong one and then act on it.
        missing = sorted(n for n in EXPECTED if s.get(n) is None)
        out.append(Finding("insufficient_evidence", [f"missing:{n}" for n in missing], list(ACTIONS["insufficient_evidence"])))
    return out
