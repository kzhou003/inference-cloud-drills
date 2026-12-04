"""D4 · Canary analysis: Argo-style metric assessment plus an inference SLO measurement — reference solution.

Argo Rollouts runs an AnalysisRun at each canary step: a metric is measured repeatedly, each
measurement is Successful / Failed / Inconclusive / Error, and `assessMetricStatus` +
`assessMetricFailureInconclusiveOrError` (analysis/analysis.go) turn the sequence into the
metric's phase. The rollout aborts on Failed or Error and pauses for a human on Inconclusive.
This drill rebuilds that assessment and an inference-aware measurement (goodput, error rate,
TTFT against the stable baseline, with a minimum sample size).

Rules (all tested):

`assess_metric(phases, failure_limit=0, inconclusive_limit=0, consecutive_error_limit=4,
count=None, consecutive_success_limit=0, terminating=False)`; `phases` is the list of measurement
phases so far, oldest first.
 1. No measurements: "Successful" if terminating else "Pending".
 2. Last measurement "Running": "Running".
 3. failed = #"Failed", inconclusive = #"Inconclusive", consecutive_error = length of the trailing
    run of "Error", consecutive_success = length of the trailing run of "Successful".
    Evaluate in this order, a later match overriding an earlier one (as in Argo):
    failure_limit ≥ 0 and failed > failure_limit → "Failed";
    inconclusive > inconclusive_limit → "Inconclusive";
    consecutive_error > consecutive_error_limit → "Error".
    If any of these matched, return it.
 4. consecutive_success_limit > 0 and consecutive_success ≥ it → "Successful".
 5. count is not None and len(phases) ≥ count: if failure_limit ≥ 0 and
    consecutive_success_limit > 0 → "Inconclusive"; elif consecutive_success_limit > 0 → "Failed";
    else "Successful".
 6. Otherwise "Successful" if terminating else "Running".

`measure(base, cand, min_samples=1000)` → one measurement phase. base/cand have keys samples,
error_rate, goodput, ttft_p95:
    any key missing in either → "Error"; cand samples < min_samples → "Inconclusive";
    cand.error_rate − base.error_rate > 0.01 (absolute) → "Failed";
    base.goodput > 0 and cand.goodput < 0.95 × base.goodput (relative) → "Failed";
    base.ttft_p95 > 0 and cand.ttft_p95 > 1.20 × base.ttft_p95 → "Failed"; else "Successful".

`decide(metric_phases)` (dict metric → phase): any "Failed" or "Error" → "ABORT";
else any "Inconclusive" → "PAUSE"; else all "Successful" → "PROMOTE"; else "WAIT".

API
    assess_metric(...) -> str ; measure(base, cand, min_samples=1000) -> str ; decide(metric_phases) -> str
"""
from __future__ import annotations

KEYS = ("samples", "error_rate", "goodput", "ttft_p95")


def _trailing(phases: list[str], value: str) -> int:
    n = 0
    for p in reversed(phases):
        if p != value:
            break
        n += 1
    return n


def assess_metric(phases: list[str], failure_limit: int = 0, inconclusive_limit: int = 0,
                  consecutive_error_limit: int = 4, count: int | None = None,
                  consecutive_success_limit: int = 0, terminating: bool = False) -> str:
    """The phase of one metric given its measurements so far."""
    if not phases:
        # Told to stop before measuring anything: Argo treats that as success (nothing failed).
        return "Successful" if terminating else "Pending"
    if phases[-1] == "Running":
        return "Running"
    failed = phases.count("Failed")
    inconclusive = phases.count("Inconclusive")
    phase = None
    # failure_limit = -1 means "failures don't fail the metric" (used with consecutiveSuccessLimit).
    if failure_limit >= 0 and failed > failure_limit:
        phase = "Failed"
    if inconclusive > inconclusive_limit:
        phase = "Inconclusive"
    # Errors are about the MEASUREMENT (Prometheus down, query broken), not the canary. Only a
    # run of them counts: one flaky scrape must not abort a release, four in a row must, because
    # "we can't see the canary" is not evidence it is healthy.
    if _trailing(phases, "Error") > consecutive_error_limit:
        phase = "Error"
    if phase:
        return phase
    if consecutive_success_limit > 0 and _trailing(phases, "Successful") >= consecutive_success_limit:
        return "Successful"
    if count is not None and len(phases) >= count:
        if failure_limit >= 0 and consecutive_success_limit > 0:
            return "Inconclusive"   # neither limit decided it within the allowed measurements
        if consecutive_success_limit > 0:
            return "Failed"
        return "Successful"
    return "Successful" if terminating else "Running"


def measure(base: dict, cand: dict, min_samples: int = 1000) -> str:
    """One measurement comparing the canary window with the stable baseline."""
    if any(k not in base or k not in cand for k in KEYS):
        return "Error"
    # Sample size first: with 80 requests a 3-point goodput drop is noise, and a promote decision
    # on noise is how bad releases ship. "Inconclusive" pauses instead of guessing.
    if cand["samples"] < min_samples:
        return "Inconclusive"
    # Absolute for error rate (0.1% → 1.2% is a disaster even though "1.1 points" sounds small);
    # relative for goodput and latency, whose scale depends on the model and the load.
    if cand["error_rate"] - base["error_rate"] > 0.01:
        return "Failed"
    if base["goodput"] > 0 and cand["goodput"] < 0.95 * base["goodput"]:
        return "Failed"
    if base["ttft_p95"] > 0 and cand["ttft_p95"] > 1.20 * base["ttft_p95"]:
        return "Failed"
    return "Successful"


def decide(metric_phases: dict) -> str:
    """Rollout action from the phases of all metrics of this step."""
    ps = set(metric_phases.values())
    if ps & {"Failed", "Error"}:
        return "ABORT"
    if "Inconclusive" in ps:
        return "PAUSE"
    if ps and ps == {"Successful"}:
        return "PROMOTE"
    return "WAIT"
