#!/usr/bin/env python3
"""Aggregate the L40S ReKV token-length contention sweep."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


EXTERNAL_CONDITIONS = {
    "gpu_vit_external_contention",
    "gpu_vit_external_mps",
    "gpu_vit_external_mps_tuned",
}
EXPECTED_TOKENS = (16, 32, 64, 128)
EXPECTED_CONDITIONS = (
    "rekv_no_concurrent_vit",
    "gpu_vit_external_contention",
    "gpu_vit_external_mps",
    "gpu_vit_external_mps_tuned",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate ReKV token sweep outputs.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reuse-manifest", default=None)
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_read_error": repr(exc)}


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield {"_read_error": line}


def to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def to_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False


def ms_mean(rows: List[Dict[str, Any]], field: str) -> Optional[float]:
    vals = [to_float(row.get(field)) for row in rows]
    vals = [v * 1000.0 for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def percentile(values: List[float], pct: float) -> Optional[float]:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    idx = min(len(values) - 1, max(0, round((pct / 100.0) * (len(values) - 1))))
    return values[idx]


def bootstrap_mean_ci(values: List[float], seed: int = 20260705, samples: int = 2000) -> Tuple[Optional[float], Optional[float]]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(samples):
        means.append(sum(values[rng.randrange(n)] for _i in range(n)) / n)
    return percentile(means, 2.5), percentile(means, 97.5)


def compact_path(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


def load_reuse_sources(path: Optional[str]) -> Dict[str, str]:
    sources: Dict[str, str] = {}
    if not path:
        return sources
    manifest = Path(path)
    for row in iter_jsonl(manifest):
        run_dir = row.get("reuse_run_dir") or row.get("run_dir")
        if run_dir:
            sources[str(Path(run_dir).resolve())] = row.get("status", "reuse")
    return sources


def find_run_dirs(root: Path, reuse_sources: Dict[str, str]) -> List[Path]:
    dirs = {path.parent.resolve() for path in root.rglob("metrics.json")}
    for run_dir in reuse_sources:
        path = Path(run_dir)
        if (path / "metrics.json").exists():
            dirs.add(path.resolve())
    return sorted(dirs)


def config_value(config: Dict[str, Any], field: str) -> Any:
    return config.get(field)


def protocol_errors(config: Dict[str, Any], rows: List[Dict[str, Any]], token: int, condition: str) -> List[str]:
    errors: List[str] = []

    def require(field: str, expected: Any) -> None:
        actual = config_value(config, field)
        if actual != expected:
            errors.append(f"{field}={actual!r} expected {expected!r}")

    def require_int(field: str, expected: int) -> None:
        actual = to_int(config_value(config, field))
        if actual != expected:
            errors.append(f"{field}={actual!r} expected {expected!r}")

    def require_float(field: str, expected: float, tol: float = 1e-9) -> None:
        actual = to_float(config_value(config, field))
        if actual is None or abs(actual - expected) > tol:
            errors.append(f"{field}={actual!r} expected {expected!r}")

    require("model", "llava_ov_7b")
    require("frame_source", "synthetic")
    require_float("sample_fps", 10.0)
    require_int("context_frames", 82)
    require_int("encode_chunk_size", 16)
    require_int("vit_batch_size", 16)
    require_float("retrieved_ratio", 0.25)
    require_int("retrieve_size", 21)
    require_int("n_local", 4116)
    require_int("retrieve_chunk_size", 1)
    require_int("max_new_tokens", token)
    require_int("repeats", 15)
    require_int("warmup", 3)
    require_int("response_warmup_repeats", 3)
    require_int("response_warmup_max_new_tokens", 1)
    require("attn_implementation", "sdpa")

    for flag in (
        "force_decode_tokens",
        "require_exact_generated_tokens",
        "evict_main_vision_after_encode",
        "require_main_vision_evicted",
    ):
        if not boolish(config_value(config, flag)):
            errors.append(f"{flag} is not true")

    conditions = config_value(config, "conditions")
    if isinstance(conditions, list):
        if condition not in conditions:
            errors.append(f"condition {condition!r} missing from conditions={conditions!r}")
    else:
        errors.append(f"conditions={conditions!r} is not a list")

    if condition in EXTERNAL_CONDITIONS:
        require("external_worker_model_type", "llava_onevision")
        if not config_value(config, "external_worker_model_path"):
            errors.append("external_worker_model_path is empty")
    if condition == "gpu_vit_external_mps_tuned":
        require_int("mps_worker_active_thread_percentage", 20)

    if len(rows) != 15:
        errors.append(f"measured_repeat_count={len(rows)} expected 15")
    for row in rows:
        if to_int(row.get("generated_tokens")) != token:
            errors.append(f"repeat {row.get('repeat_index')} generated_tokens={row.get('generated_tokens')} expected {token}")
        if not boolish(row.get("generated_tokens_valid")):
            errors.append(f"repeat {row.get('repeat_index')} generated_tokens_valid is false")
        if not boolish(row.get("main_vision_evicted_ok")):
            errors.append(f"repeat {row.get('repeat_index')} main_vision_evicted_ok is false")
        if condition in EXTERNAL_CONDITIONS:
            if to_int(row.get("vit_worker_batches") or 0) <= 0:
                errors.append(f"repeat {row.get('repeat_index')} vit_worker_batches={row.get('vit_worker_batches')}")
            if row.get("vit_worker_error"):
                errors.append(f"repeat {row.get('repeat_index')} vit_worker_error={row.get('vit_worker_error')}")
    return errors


def summarize_group(
    run_dir: Path,
    config: Dict[str, Any],
    rows: List[Dict[str, Any]],
    source_status: str,
    token: int,
    condition: str,
) -> Dict[str, Any]:
    total_ms = [v * 1000.0 for v in (to_float(row.get("total_response_latency_s")) for row in rows) if v is not None]
    ci_low, ci_high = bootstrap_mean_ci(total_ms)
    fps_vals = [to_float(row.get("vit_achieved_fps")) for row in rows]
    fps_vals = [v for v in fps_vals if v is not None]
    protocol = protocol_errors(config, rows, token, condition)
    gpu_info = config.get("gpu_info") or {}
    gpu_uuid = config.get("gpu_label") or gpu_info.get("visible_physical_uuid") or gpu_info.get("cuda_visible_devices")
    mps_pct = 20 if condition == "gpu_vit_external_mps_tuned" else to_int(config.get("mps_worker_active_thread_percentage") or 0) or 0
    if condition == "gpu_vit_external_mps_tuned":
        mps_setting = f"worker_active_thread_percentage={mps_pct}"
    elif condition == "gpu_vit_external_mps":
        mps_setting = "default"
    else:
        mps_setting = "none"

    return {
        "token_length": token,
        "condition": condition,
        "gpu_uuid": gpu_uuid,
        "source_status": source_status,
        "run_dir": compact_path(run_dir),
        "repeat_count": len(rows),
        "total_response_latency_mean_ms": statistics.mean(total_ms) if total_ms else None,
        "total_response_latency_median_ms": statistics.median(total_ms) if total_ms else None,
        "total_response_latency_p95_ms": percentile(total_ms, 95),
        "total_response_latency_p99_ms": percentile(total_ms, 99),
        "bootstrap_95ci_low_ms": ci_low,
        "bootstrap_95ci_high_ms": ci_high,
        "baseline_overhead_mean_percent": None,
        "baseline_overhead_p99_percent": None,
        "ttft_mean_ms": ms_mean(rows, "ttft_request_s"),
        "ttft_decode_mean_ms": ms_mean(rows, "ttft_decode_s"),
        "itl_p50_mean_ms": ms_mean(rows, "itl_median_s"),
        "itl_p95_mean_ms": ms_mean(rows, "itl_p95_s"),
        "itl_p99_mean_ms": ms_mean(rows, "itl_p99_s"),
        "tpot_mean_ms": ms_mean(rows, "tpot_s"),
        "decode_latency_mean_ms": ms_mean(rows, "decode_latency_s"),
        "retrieval_latency_mean_ms": ms_mean(rows, "retrieval_latency_s"),
        "context_assembly_or_pre_first_overhead_mean_ms": ms_mean(rows, "pre_first_token_overhead_s"),
        "prompt_prefill_first_token_mean_ms": ms_mean(rows, "prompt_prefill_first_token_latency_s"),
        "post_first_decode_mean_ms": ms_mean(rows, "post_first_decode_latency_s"),
        "generated_token_validation": "pass" if all(to_int(row.get("generated_tokens")) == token and boolish(row.get("generated_tokens_valid")) for row in rows) else "fail",
        "main_vision_eviction_validation": "pass" if all(boolish(row.get("main_vision_evicted_ok")) for row in rows) else "fail",
        "vit_worker_fps_mean": statistics.mean(fps_vals) if fps_vals else None,
        "vit_worker_fps_validation": "not_applicable" if condition not in EXTERNAL_CONDITIONS else ("pass" if fps_vals and statistics.mean(fps_vals) >= 9.5 else "fail"),
        "mps_setting": mps_setting,
        "mps_worker_active_thread_percentage": mps_pct,
        "latency_breakdown_component": (
            "retrieval_latency_mean_ms;"
            "context_assembly_or_pre_first_overhead_mean_ms;"
            "prompt_prefill_first_token_mean_ms;"
            "post_first_decode_mean_ms"
        ),
        "protocol_validation": "pass" if not protocol else "fail",
        "protocol_validation_errors": "; ".join(dict.fromkeys(protocol)),
    }


def collect_rows(run_dir: Path, reuse_sources: Dict[str, str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    metrics = read_json(run_dir / "metrics.json")
    config = read_json(run_dir / "config.json")
    failed: List[Dict[str, Any]] = []
    summary: List[Dict[str, Any]] = []

    if metrics.get("_read_error"):
        failed.append({"run_dir": compact_path(run_dir), "status": "failed", "reason": metrics["_read_error"]})
        return summary, failed
    if metrics.get("status") in {"failed", "skipped"}:
        for row in metrics.get("runs", []):
            failed.append(
                {
                    "run_dir": compact_path(run_dir),
                    "status": row.get("status", metrics.get("status")),
                    "condition": row.get("condition") or row.get("conditions"),
                    "token_length": row.get("max_new_tokens"),
                    "reason": row.get("failure_error") or row.get("skip_error") or row.get("skip_reason"),
                }
            )
        return summary, failed
    if metrics.get("status") != "ok":
        failed.append({"run_dir": compact_path(run_dir), "status": metrics.get("status", "unknown"), "reason": "metrics status is not ok"})
        return summary, failed

    source_status = reuse_sources.get(str(run_dir.resolve()), "measured")
    runs = metrics.get("runs", [])
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for row in runs:
        if row.get("repeat_kind") != "measure":
            continue
        token = to_int(row.get("max_new_tokens") or config.get("max_new_tokens"))
        condition = row.get("condition")
        if token is None or not condition:
            continue
        groups.setdefault((token, str(condition)), []).append(row)

    for (token, condition), rows in groups.items():
        summary.append(summarize_group(run_dir, config, rows, source_status, token, condition))
    return summary, failed


def add_baseline_overheads(rows: List[Dict[str, Any]]) -> None:
    by_token = {row["token_length"]: row for row in rows if row["condition"] == "rekv_no_concurrent_vit"}
    for row in rows:
        base = by_token.get(row["token_length"])
        if not base or row["condition"] == "rekv_no_concurrent_vit":
            row["baseline_overhead_mean_percent"] = 0.0 if base else None
            row["baseline_overhead_p99_percent"] = 0.0 if base else None
            continue
        base_mean = to_float(base.get("total_response_latency_mean_ms"))
        row_mean = to_float(row.get("total_response_latency_mean_ms"))
        base_p99 = to_float(base.get("total_response_latency_p99_ms"))
        row_p99 = to_float(row.get("total_response_latency_p99_ms"))
        if base_mean and row_mean is not None:
            row["baseline_overhead_mean_percent"] = (row_mean / base_mean - 1.0) * 100.0
        if base_p99 and row_p99 is not None:
            row["baseline_overhead_p99_percent"] = (row_p99 / base_p99 - 1.0) * 100.0


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def md_table(rows: List[Dict[str, Any]], fields: List[str]) -> str:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value).replace("\n", " ")

    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field)) for field in fields) + " |")
    return "\n".join(lines) + "\n"


def write_report(path: Path, rows: List[Dict[str, Any]], failed: List[Dict[str, Any]]) -> None:
    lines = [
        "ReKV L40S token-length contention sweep",
        "",
        "Purpose: measure response-phase overhead when an external LLaVA-OneVision ViT worker shares the same single L40S GPU as the ReKV response process after an 82-frame KV prefix is prepared.",
        "Execution invariant: no layer sharding, tensor parallelism, or DDP is used; each run loads one full LLaVA-OneVision ReKV model instance on exactly one GPU UUID.",
        "Fixed configuration: synthetic 82 frames at 10 FPS, encode chunk size 16, ViT batch size 16, retrieved ratio 0.25, retrieve size 21, n_local 4116, retrieve chunk size 1, sdpa attention, warmup 3, measured repeats 15, response warmup 3 x 1 token, exact generated-token validation, and main vision eviction before response.",
        "",
        "Summary:",
        md_table(
            rows,
            [
                "token_length",
                "condition",
                "repeat_count",
                "total_response_latency_mean_ms",
                "total_response_latency_p99_ms",
                "baseline_overhead_mean_percent",
                "ttft_mean_ms",
                "itl_p99_mean_ms",
                "tpot_mean_ms",
                "protocol_validation",
            ],
        ),
    ]
    if failed:
        lines.extend(["", "Failures or skipped rows:", md_table(failed, ["run_dir", "status", "condition", "token_length", "reason"])])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reuse_sources = load_reuse_sources(args.reuse_manifest)
    all_rows: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    for run_dir in find_run_dirs(root, reuse_sources):
        rows, failures = collect_rows(run_dir, reuse_sources)
        all_rows.extend(rows)
        failed.extend(failures)

    add_baseline_overheads(all_rows)
    all_rows.sort(key=lambda row: (int(row.get("token_length") or 0), EXPECTED_CONDITIONS.index(row["condition"]) if row.get("condition") in EXPECTED_CONDITIONS else 99))

    expected = {(token, condition) for token in EXPECTED_TOKENS for condition in EXPECTED_CONDITIONS}
    observed = {(to_int(row.get("token_length")), row.get("condition")) for row in all_rows}
    for token, condition in sorted(expected - observed):
        failed.append({"run_dir": "", "status": "missing", "condition": condition, "token_length": token, "reason": "no complete metrics found"})

    fields = [
        "token_length",
        "condition",
        "gpu_uuid",
        "source_status",
        "repeat_count",
        "total_response_latency_mean_ms",
        "total_response_latency_median_ms",
        "total_response_latency_p95_ms",
        "total_response_latency_p99_ms",
        "bootstrap_95ci_low_ms",
        "bootstrap_95ci_high_ms",
        "baseline_overhead_mean_percent",
        "baseline_overhead_p99_percent",
        "ttft_mean_ms",
        "ttft_decode_mean_ms",
        "itl_p50_mean_ms",
        "itl_p95_mean_ms",
        "itl_p99_mean_ms",
        "tpot_mean_ms",
        "decode_latency_mean_ms",
        "retrieval_latency_mean_ms",
        "context_assembly_or_pre_first_overhead_mean_ms",
        "prompt_prefill_first_token_mean_ms",
        "post_first_decode_mean_ms",
        "generated_token_validation",
        "main_vision_eviction_validation",
        "vit_worker_fps_mean",
        "vit_worker_fps_validation",
        "mps_setting",
        "mps_worker_active_thread_percentage",
        "latency_breakdown_component",
        "protocol_validation",
        "protocol_validation_errors",
        "run_dir",
    ]
    write_csv(output_dir / "token_sweep_summary.csv", all_rows, fields)
    write_csv(output_dir / "failed_or_skipped.csv", failed, ["run_dir", "status", "condition", "token_length", "reason"])
    (output_dir / "token_sweep_summary.md").write_text(md_table(all_rows, fields[:14] + ["protocol_validation"]), encoding="utf-8")
    write_report(output_dir / "final_report.md", all_rows, failed)

    validation = {
        "summary_rows": len(all_rows),
        "failed_or_missing_rows": len(failed),
        "all_protocol_pass": all(row.get("protocol_validation") == "pass" for row in all_rows),
        "all_expected_rows_present": not any(row.get("status") == "missing" for row in failed),
    }
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
