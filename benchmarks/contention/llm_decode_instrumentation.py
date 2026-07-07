"""Token-level timing for ReKV response generation.

The functions here mirror the model-specific ``question_answering`` loops in
``model/*_rekv.py`` while adding CUDA-synchronized timestamps. They do not
change retrieval, cache policy, or token selection.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Dict, List, Optional

import torch


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _now() -> float:
    _sync()
    return time.perf_counter()


def _is_video_llava(model: Any) -> bool:
    return model.__class__.__name__.lower().startswith("videollava")


def _tokenize(model: Any, text: str, strip_bos: bool = False) -> torch.Tensor:
    ids = model.processor.tokenizer(text).input_ids
    if strip_bos and ids:
        ids = ids[1:]
    return torch.as_tensor([ids], device=model.device)


def _extract_logits(model: Any, output: Any) -> torch.Tensor:
    if hasattr(output, "logits") and output.logits is not None:
        return output.logits
    hidden = output["last_hidden_state"] if isinstance(output, dict) else output.last_hidden_state
    return model.lm_head(hidden)


def collect_retrieval_profile_summary(model: Any) -> Dict[str, Any]:
    """Collect non-invasive telemetry recorded by ContextManager.get_retrieved_kv."""

    profiles: List[Dict[str, Any]] = []
    for layer_kv in getattr(model, "kv_cache", []) or []:
        profile = getattr(layer_kv, "last_retrieval_profile", None)
        if isinstance(profile, dict):
            profiles.append(profile)

    if not profiles:
        return {
            "retrieval_layers_profiled": 0,
            "retrieval_profile_available": False,
        }

    first = profiles[0]

    def sum_number(name: str) -> float:
        return float(sum(float(profile.get(name, 0.0) or 0.0) for profile in profiles))

    def first_int(name: str) -> Optional[int]:
        value = first.get(name)
        return int(value) if value is not None else None

    actual_context_tokens = first_int("actual_context_kv_tokens_total")
    cpu_loaded_tokens = first_int("cpu_loaded_kv_tokens_total")
    offloaded_tokens = first_int("num_global_block")
    if offloaded_tokens is not None:
        offloaded_tokens *= int(first.get("block_size", 0) or 0)
    ratio = None
    if offloaded_tokens and actual_context_tokens is not None:
        ratio = actual_context_tokens / offloaded_tokens

    kv_bytes_per_token = int(sum_number("bytes_per_token_per_layer"))
    return {
        "retrieval_profile_available": True,
        "retrieval_layers_profiled": len(profiles),
        "retrieval_source": first.get("source"),
        "retrieval_num_global_block": first_int("num_global_block"),
        "retrieval_block_size": first_int("block_size"),
        "retrieval_requested_blocks": first_int("requested_blocks_total"),
        "retrieval_actual_context_blocks": first_int("actual_context_blocks_total"),
        "retrieval_cpu_loaded_blocks": first_int("cpu_loaded_blocks_total"),
        "retrieval_cache_hit_blocks": first_int("cache_hit_blocks_total"),
        "actual_reloaded_kv_tokens": actual_context_tokens,
        "actual_cpu_loaded_kv_tokens": cpu_loaded_tokens,
        "actual_offloaded_kv_tokens": offloaded_tokens,
        "actual_reloaded_kv_ratio": ratio,
        "retrieval_selection_wall_s_sum_layers": sum_number("selection_wall_s"),
        "retrieval_reload_wall_s_sum_layers": sum_number("reload_wall_s"),
        "retrieval_reload_cuda_ms_sum_layers": sum_number("reload_cuda_ms"),
        "retrieval_total_wall_s_sum_layers": sum_number("total_wall_s"),
        "retrieval_cpu_loaded_bytes_sum_layers": int(sum_number("cpu_loaded_bytes_per_layer")),
        "retrieval_retrieved_bytes_sum_layers": int(sum_number("retrieved_bytes_per_layer")),
        "kv_bytes_per_token_estimate": kv_bytes_per_token,
        "estimated_reloaded_kv_bytes": int((actual_context_tokens or 0) * kv_bytes_per_token),
        "estimated_cpu_loaded_kv_bytes": int((cpu_loaded_tokens or 0) * kv_bytes_per_token),
        "retrieval_first_layer_profile": first,
        "retrieval_layer_profiles": profiles,
    }


def summarize_token_timings(token_events: List[Dict[str, Any]], decode_start_time: float, decode_end_time: float) -> Dict[str, Any]:
    token_times = [event["timestamp"] for event in token_events]
    itl = [token_times[i] - token_times[i - 1] for i in range(1, len(token_times))]
    after_first = max(0, len(token_events) - 1)
    decode_after_first = (decode_end_time - token_times[0]) if token_times else None

    def percentile(values: List[float], pct: float) -> Optional[float]:
        if not values:
            return None
        values = sorted(values)
        idx = min(len(values) - 1, max(0, round((pct / 100.0) * (len(values) - 1))))
        return values[idx]

    return {
        "generated_tokens": len(token_events),
        "decode_latency_s": decode_end_time - decode_start_time,
        "first_token_offset_s": token_times[0] - decode_start_time if token_times else None,
        "itl_count": len(itl),
        "itl_mean_s": statistics.mean(itl) if itl else None,
        "itl_median_s": statistics.median(itl) if itl else None,
        "itl_p90_s": percentile(itl, 90),
        "itl_p95_s": percentile(itl, 95),
        "itl_p99_s": percentile(itl, 99),
        "tpot_s": (decode_after_first / after_first) if after_first and decode_after_first is not None else None,
        "tps": len(token_events) / (decode_end_time - decode_start_time) if decode_end_time > decode_start_time else None,
    }


def add_phase_summary(
    summary: Dict[str, Any],
    token_events: List[Dict[str, Any]],
    timing_events: Dict[str, Any],
    request_start_time: Optional[float],
) -> None:
    retrieval_start = timing_events.get("retrieval_start_time")
    retrieval_end = timing_events.get("retrieval_end_time")
    decode_start = timing_events.get("decode_start_time")
    decode_end = timing_events.get("decode_end_time")
    first_token_time = token_events[0]["timestamp"] if token_events else None
    first_step_start = token_events[0]["step_start_time"] if token_events else None

    summary["retrieval_latency_s"] = (retrieval_end - retrieval_start) if retrieval_start is not None and retrieval_end is not None else None
    summary["pre_first_token_overhead_s"] = (first_step_start - retrieval_end) if first_step_start is not None and retrieval_end is not None else None
    summary["prompt_prefill_first_token_latency_s"] = token_events[0]["step_latency_s"] if token_events else None
    summary["post_first_decode_latency_s"] = (decode_end - first_token_time) if decode_end is not None and first_token_time is not None else None
    summary["trigger_to_first_token_s"] = (first_token_time - request_start_time) if request_start_time is not None and first_token_time is not None else None
    summary["trigger_to_last_token_s"] = (decode_end - request_start_time) if request_start_time is not None and decode_end is not None else None


@torch.inference_mode()
def timed_no_retrieval_answering(
    model: Any,
    input_text: Dict[str, str],
    max_new_tokens: int = 128,
    request_start_time: Optional[float] = None,
    stop_on_eos: bool = True,
) -> Dict[str, Any]:
    """Run prompt-only LLM decode without activating ReKV retrieval.

    This is used for ``llm_only_baseline``. ``model.kv_cache`` should already
    contain the initial system/user prefix from ``encode_init_prompt()``. No
    video cache or global-block retrieval is used.
    """

    device = model.device
    tokenizer = model.processor.tokenizer
    stop_token_ids = [tokenizer.eos_token_id]
    strip_bos = _is_video_llava(model)
    decode_start_time = _now()
    past_key_values = model.kv_cache
    output_ids: List[int] = []
    token_events: List[Dict[str, Any]] = []
    stopped = False
    prompt_token_count: Optional[int] = None

    for token_index in range(max_new_tokens):
        if token_index == 0:
            prompt_ids = _tokenize(model, input_text["prompt"], strip_bos=strip_bos)
            prompt_token_count = int(prompt_ids.size(-1))
            inputs_embeds = model.get_input_embeddings()(prompt_ids)
            step_start = _now()
            out = model.language_model(inputs_embeds=inputs_embeds, use_cache=True, past_key_values=past_key_values)
            past_key_values = out.past_key_values
            logits = _extract_logits(model, out)
        else:
            step_start = _now()
            out = model.language_model(
                input_ids=torch.as_tensor([[token]], device=device),
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = out.past_key_values
            logits = _extract_logits(model, out)

        last_token_logits = logits[0, -1, :]
        _, indices = torch.topk(last_token_logits, 2)
        tokens = [int(index) for index in indices.tolist()]
        token = tokens[0]
        step_end = _now()

        output_ids.append(token)
        token_events.append(
            {
                "token_index": token_index,
                "token_id": token,
                "top2_token_ids": tokens,
                "timestamp": step_end,
                "step_start_time": step_start,
                "step_latency_s": step_end - step_start,
                "is_first_token": token_index == 0,
                "is_stop_token": token in stop_token_ids,
            }
        )

        stopped = token in stop_token_ids
        if token_index == max_new_tokens - 1 or (stop_on_eos and stopped):
            break

    decode_end_time = _now()
    text = tokenizer.decode(
        output_ids,
        skip_special_tokens=True,
        spaces_between_special_tokens=False,
        clean_up_tokenization_spaces=True,
    )
    timing_events = {
        "decode_start_time": decode_start_time,
        "retrieval_start_time": None,
        "retrieval_end_time": None,
        "decode_end_time": decode_end_time,
    }
    summary = summarize_token_timings(token_events, decode_start_time, decode_end_time)
    if request_start_time is not None and token_events:
        summary["ttft_request_s"] = token_events[0]["timestamp"] - request_start_time
        summary["total_response_latency_s"] = decode_end_time - request_start_time
    else:
        summary["ttft_request_s"] = None
        summary["total_response_latency_s"] = None
    summary["ttft_decode_s"] = summary["first_token_offset_s"]
    summary["prompt_tokens"] = prompt_token_count
    summary["question_tokens"] = None
    add_phase_summary(summary, token_events, timing_events, request_start_time)

    return {
        "text": text,
        "output_ids": output_ids,
        "token_events": token_events,
        "timing_events": timing_events,
        "summary": summary,
        "stopped": stopped,
    }


@torch.inference_mode()
def timed_question_answering(
    model: Any,
    input_text: Dict[str, str],
    max_new_tokens: int = 128,
    retrieved_indices: Optional[Any] = None,
    request_start_time: Optional[float] = None,
    stop_on_eos: bool = True,
) -> Dict[str, Any]:
    """Run ReKV QA with retrieval and per-token timing.

    This preserves the original model-specific behavior:
    - retrieval is activated before answering;
    - internal retrieval uses question-only input;
    - first generation step uses the full prompt embedding;
    - token choice uses ``torch.topk(..., 2)[0]`` exactly as the original code.
    """

    device = model.device
    tokenizer = model.processor.tokenizer
    stop_token_ids = [tokenizer.eos_token_id]
    strip_bos = _is_video_llava(model)
    events: Dict[str, Any] = {}

    decode_start_time = _now()
    events["decode_start_time"] = decode_start_time

    retrieval_start_time = _now()
    question_ids = _tokenize(model, input_text["question"], strip_bos=strip_bos)
    question_token_count = int(question_ids.size(-1))
    for layer_kv in model.kv_cache:
        layer_kv.set_retrieval()

    if retrieved_indices is None:
        out = model.language_model(input_ids=question_ids, use_cache=True, past_key_values=model.kv_cache)
        past_key_values = out.past_key_values
    else:
        for layer_kv in model.kv_cache:
            assert layer_kv.block_size == model.n_frame_tokens, f"block_size: {layer_kv.block_size}, n_frame_tokens: {model.n_frame_tokens}"
            layer_kv.set_retrieved_block_indices(retrieved_indices)
        out = model.language_model(input_ids=question_ids, use_cache=True, past_key_values=model.kv_cache)
        past_key_values = out.past_key_values

    for layer_kv in model.kv_cache:
        layer_kv.reset_retrieval()
    retrieval_end_time = _now()
    events["retrieval_start_time"] = retrieval_start_time
    events["retrieval_end_time"] = retrieval_end_time

    output_ids: List[int] = []
    token_events: List[Dict[str, Any]] = []
    stopped = False
    prompt_token_count: Optional[int] = None

    for token_index in range(max_new_tokens):
        if token_index == 0:
            prompt_ids = _tokenize(model, input_text["prompt"], strip_bos=strip_bos)
            prompt_token_count = int(prompt_ids.size(-1))
            inputs_embeds = model.get_input_embeddings()(prompt_ids)
            step_start = _now()
            out = model.language_model(inputs_embeds=inputs_embeds, use_cache=True, past_key_values=past_key_values)
            past_key_values = out.past_key_values
            logits = _extract_logits(model, out)
        else:
            step_start = _now()
            out = model.language_model(
                input_ids=torch.as_tensor([[token]], device=device),
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = out.past_key_values
            logits = _extract_logits(model, out)

        last_token_logits = logits[0, -1, :]
        _, indices = torch.topk(last_token_logits, 2)
        tokens = [int(index) for index in indices.tolist()]
        token = tokens[0]
        step_end = _now()

        output_ids.append(token)
        token_events.append(
            {
                "token_index": token_index,
                "token_id": token,
                "top2_token_ids": tokens,
                "timestamp": step_end,
                "step_start_time": step_start,
                "step_latency_s": step_end - step_start,
                "is_first_token": token_index == 0,
                "is_stop_token": token in stop_token_ids,
            }
        )

        stopped = token in stop_token_ids
        if token_index == max_new_tokens - 1 or (stop_on_eos and stopped):
            break

    decode_end_time = _now()
    text = tokenizer.decode(
        output_ids,
        skip_special_tokens=True,
        spaces_between_special_tokens=False,
        clean_up_tokenization_spaces=True,
    )
    timing_events = events | {"decode_end_time": decode_end_time}
    summary = summarize_token_timings(token_events, decode_start_time, decode_end_time)
    if request_start_time is not None and token_events:
        summary["ttft_request_s"] = token_events[0]["timestamp"] - request_start_time
        summary["total_response_latency_s"] = decode_end_time - request_start_time
    else:
        summary["ttft_request_s"] = None
        summary["total_response_latency_s"] = None
    summary["ttft_decode_s"] = summary["first_token_offset_s"]
    summary["prompt_tokens"] = prompt_token_count
    summary["question_tokens"] = question_token_count
    summary.update(collect_retrieval_profile_summary(model))
    add_phase_summary(summary, token_events, timing_events, request_start_time)

    return {
        "text": text,
        "output_ids": output_ids,
        "token_events": token_events,
        "timing_events": timing_events,
        "summary": summary,
        "stopped": stopped,
    }
