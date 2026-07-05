# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import Any

from vllm.entrypoints.openai.engine.protocol import UsageInfo
from vllm.outputs import RequestOutput


_DLLM_STAT_KEYS = (
    "prefill_steps",
    "decode_steps",
    "prefill_time_s",
    "decode_time_s",
    "prefill_output_tokens",
    "decode_output_tokens",
)


def _get_dllm_stats(request_output: RequestOutput) -> dict[str, Any] | None:
    metrics = request_output.metrics
    if metrics is None:
        return None
    stats = getattr(metrics, "dllm_stats", None)
    return stats if isinstance(stats, dict) else None


def _positive_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def apply_dllm_usage_metrics(
    usage: UsageInfo,
    request_outputs: Iterable[RequestOutput],
) -> UsageInfo:
    totals: dict[str, float] = {key: 0.0 for key in _DLLM_STAT_KEYS}
    has_stats = False
    for request_output in request_outputs:
        stats = _get_dllm_stats(request_output)
        if not stats:
            continue
        has_stats = True
        for key in _DLLM_STAT_KEYS:
            totals[key] += float(stats.get(key, 0.0))

    if not has_stats:
        return usage

    prefill_steps = int(totals["prefill_steps"])
    decode_steps = int(totals["decode_steps"])
    prefill_output_tokens = int(totals["prefill_output_tokens"])
    decode_output_tokens = int(totals["decode_output_tokens"])
    prefill_time = float(totals["prefill_time_s"])
    decode_time = float(totals["decode_time_s"])
    e2e_time = prefill_time + decode_time
    completion_tokens = float(usage.completion_tokens or 0)

    decode_tpf = _positive_div(float(decode_output_tokens), float(decode_steps))
    decode_tps = _positive_div(float(decode_output_tokens), decode_time)
    e2e_tps = _positive_div(completion_tokens, e2e_time)

    usage.dllm_prefill_steps = prefill_steps
    usage.dllm_decode_steps = decode_steps
    usage.dllm_prefill_output_tokens = prefill_output_tokens
    usage.dllm_decode_output_tokens = decode_output_tokens
    usage.prefill_time_s = prefill_time
    usage.decode_time_s = decode_time
    usage.e2e_time_s = e2e_time
    usage.nfe = decode_steps
    usage.num_steps = decode_steps
    usage.decode_steps = decode_steps
    usage.dllm_steps = decode_steps
    usage.num_forward_steps = prefill_steps + decode_steps
    usage.tpf = decode_tpf
    usage.decode_tpf = decode_tpf
    usage.prefill_tps = _positive_div(float(usage.prompt_tokens), prefill_time)
    usage.decode_tps = decode_tps
    usage.e2e_tps = e2e_tps
    # Per-response usage cannot know the global wall-clock batch timeline.
    # Evaluators should aggregate the raw dllm_* counters across responses.
    usage.aggregate_decode_tps = decode_tps
    usage.avg_decode_tps = decode_tps
    usage.aggregate_e2e_tps = e2e_tps
    usage.avg_e2e_tps = e2e_tps
    usage.dllm_time_semantics = "server_cuda_event_model_step_time_per_request"
    return usage
