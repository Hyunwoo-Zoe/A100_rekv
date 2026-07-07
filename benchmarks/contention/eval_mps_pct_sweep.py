#!/usr/bin/env python3
"""Select token-specific best MPS worker active-thread percentage."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


TOKENS = (16, 32, 64, 128)
BASE_CONDITIONS = (
    "rekv_no_concurrent_vit",
    "gpu_vit_external_contention",
    "gpu_vit_external_mps",
    "gpu_vit_external_mps_tuned",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate MPS percentage sweep and update tuned rows.")
    parser.add_argument("--base-root", required=True, help="Original token sweep root with baseline/default/raw 20pct runs.")
    parser.add_argument("--sweep-root", required=True, help="MPS percentage sweep root.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fps-threshold", type=float, default=9.5)
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_read_error": repr(exc)}


def to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def to_int(value: Any) -> Optional[int]:
    if value in (None, ""):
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


def percentile(values: List[float], pct: float) -> Optional[float]:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    idx = min(len(values) - 1, max(0, round((pct / 100.0) * (len(values) - 1))))
    return values[idx]


def bootstrap_mean_ci(values: List[float], seed: int = 20260706, samples: int = 2000) -> Tuple[Optional[float], Optional[float]]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)]
    return percentile(means, 2.5), percentile(means, 97.5)


def ms_mean(rows: List[Dict[str, Any]], field: str) -> Optional[float]:
    vals = [to_float(row.get(field)) for row in rows]
    vals = [v * 1000.0 for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def complete_measure_rows(metrics_path: Path, token: int, condition: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    run_dir = metrics_path.parent
    config = read_json(run_dir / "config.json")
    metrics = read_json(metrics_path)
    errors: List[str] = []
    if config.get("_read_error"):
        errors.append(f"config read error: {config['_read_error']}")
    if metrics.get("_read_error"):
        errors.append(f"metrics read error: {metrics['_read_error']}")
    if metrics.get("status") != "ok":
        errors.append(f"metrics status={metrics.get('status')!r}")
    rows = [
        row
        for row in metrics.get("runs", [])
        if row.get("repeat_kind") == "measure"
        and row.get("condition") == condition
        and to_int(row.get("max_new_tokens")) == token
    ]
    if len(rows) != 15:
        errors.append(f"measured rows={len(rows)} expected 15")
    for row in rows:
        if to_int(row.get("generated_tokens")) != token:
            errors.append(f"repeat {row.get('repeat_index')} generated_tokens={row.get('generated_tokens')} expected {token}")
        if not boolish(row.get("generated_tokens_valid")):
            errors.append(f"repeat {row.get('repeat_index')} generated_tokens_valid false")
        if not boolish(row.get("main_vision_evicted_ok")):
            errors.append(f"repeat {row.get('repeat_index')} main_vision_evicted_ok false")
        if to_int(row.get("vit_worker_batches") or 0) <= 0:
            errors.append(f"repeat {row.get('repeat_index')} vit_worker_batches={row.get('vit_worker_batches')}")
        if row.get("vit_worker_error"):
            errors.append(f"repeat {row.get('repeat_index')} vit_worker_error={row.get('vit_worker_error')}")
    return rows, config, errors


def summarize_candidate(
    run_dir: Path,
    config: Dict[str, Any],
    rows: List[Dict[str, Any]],
    token: int,
    percentage: int,
    candidate_kind: str,
    fps_threshold: float,
    errors: List[str],
) -> Dict[str, Any]:
    total_ms = [v * 1000.0 for v in (to_float(row.get("total_response_latency_s")) for row in rows) if v is not None]
    ci_low, ci_high = bootstrap_mean_ci(total_ms)
    fps_vals = [to_float(row.get("vit_achieved_fps")) for row in rows]
    fps_vals = [v for v in fps_vals if v is not None]
    fps_mean = statistics.mean(fps_vals) if fps_vals else None
    fps_valid = fps_mean is not None and fps_mean >= fps_threshold
    protocol_valid = not errors
    if candidate_kind == "default_no_cap":
        setting = "default_no_percentage_cap"
        source_condition = "gpu_vit_external_mps"
    else:
        setting = f"worker_active_thread_percentage={percentage}"
        source_condition = "gpu_vit_external_mps_tuned"
    gpu_info = config.get("gpu_info") or {}
    gpu_uuid = config.get("gpu_label") or gpu_info.get("visible_physical_uuid") or gpu_info.get("cuda_visible_devices")
    return {
        "token_length": token,
        "candidate_kind": candidate_kind,
        "source_condition": source_condition,
        "mps_worker_active_thread_percentage": percentage,
        "mps_setting": setting,
        "gpu_uuid": gpu_uuid,
        "run_dir": str(run_dir.resolve()),
        "repeat_count": len(rows),
        "total_response_latency_mean_ms": statistics.mean(total_ms) if total_ms else None,
        "total_response_latency_median_ms": statistics.median(total_ms) if total_ms else None,
        "total_response_latency_p95_ms": percentile(total_ms, 95),
        "total_response_latency_p99_ms": percentile(total_ms, 99),
        "bootstrap_95ci_low_ms": ci_low,
        "bootstrap_95ci_high_ms": ci_high,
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
        "vit_worker_fps_mean": fps_mean,
        "vit_worker_fps_validation": "pass" if fps_valid else "fail",
        "protocol_validation": "pass" if protocol_valid else "fail",
        "protocol_validation_errors": "; ".join(dict.fromkeys(errors)),
        "eligible_for_tuned_selection": "yes" if protocol_valid and fps_valid and total_ms else "no",
    }


def load_measured_summary(base_root: Path) -> List[Dict[str, Any]]:
    agg = base_root / "aggregate"
    raw_backup = agg / "token_sweep_summary_measured_raw_before_mps_tuned_best.csv"
    src = raw_backup if raw_backup.exists() else agg / "token_sweep_summary.csv"
    with src.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_base_metric(base_root: Path, token: int, condition: str) -> Optional[Path]:
    candidates = sorted((base_root / "raw" / f"tok{token}" / condition).glob("*/metrics.json"))
    return candidates[0] if candidates else None


def find_sweep_metrics(sweep_root: Path) -> Iterable[Path]:
    yield from sorted((sweep_root / "raw").glob("pct*/tok*/*/metrics.json"))


def candidate_from_metric(metrics_path: Path, fps_threshold: float) -> Optional[Dict[str, Any]]:
    config = read_json(metrics_path.parent / "config.json")
    token = to_int(config.get("max_new_tokens"))
    condition = (config.get("conditions") or [""])[0] if isinstance(config.get("conditions"), list) else None
    pct = to_int(config.get("mps_worker_active_thread_percentage") or 0)
    if token is None or condition != "gpu_vit_external_mps_tuned" or pct is None:
        return None
    rows, config, errors = complete_measure_rows(metrics_path, token, condition)
    return summarize_candidate(metrics_path.parent, config, rows, token, pct, "worker_pct", fps_threshold, errors)


def add_overhead(candidate: Dict[str, Any], baseline_by_token: Dict[int, Dict[str, Any]]) -> None:
    baseline = baseline_by_token.get(int(candidate["token_length"]))
    if not baseline:
        candidate["baseline_overhead_mean_percent"] = None
        candidate["baseline_overhead_p99_percent"] = None
        return
    base_mean = to_float(baseline.get("total_response_latency_mean_ms"))
    base_p99 = to_float(baseline.get("total_response_latency_p99_ms"))
    mean = to_float(candidate.get("total_response_latency_mean_ms"))
    p99 = to_float(candidate.get("total_response_latency_p99_ms"))
    candidate["baseline_overhead_mean_percent"] = (mean / base_mean - 1.0) * 100.0 if base_mean and mean is not None else None
    candidate["baseline_overhead_p99_percent"] = (p99 / base_p99 - 1.0) * 100.0 if base_p99 and p99 is not None else None


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, selection: List[Dict[str, Any]]) -> None:
    lines = [
        "# MPS percentage sweep tuned selection",
        "",
        "Default MPS is the no-cap setting where `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is unset.",
        "Tuned MPS selects the lowest mean total response latency among candidates that passed protocol validation and ViT worker FPS validation.",
        "",
        "| token | selected setting | selected mean ms | default no-cap mean ms | selected overhead % | FPS mean | candidates |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in selection:
        def fmt(value: Any) -> str:
            try:
                return f"{float(value):.2f}"
            except Exception:
                return "" if value is None else str(value)

        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("token_length")),
                    str(row.get("selected_mps_setting")),
                    fmt(row.get("selected_mean_ms")),
                    fmt(row.get("default_no_cap_mean_ms")),
                    fmt(row.get("selected_overhead_percent")),
                    fmt(row.get("selected_vit_worker_fps_mean")),
                    str(row.get("eligible_candidate_count")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_root = Path(args.base_root)
    sweep_root = Path(args.sweep_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    measured_rows = load_measured_summary(base_root)
    baseline_by_token = {
        int(row["token_length"]): row
        for row in measured_rows
        if row.get("condition") == "rekv_no_concurrent_vit"
    }

    candidates: List[Dict[str, Any]] = []
    for token in TOKENS:
        default_metric = find_base_metric(base_root, token, "gpu_vit_external_mps")
        if default_metric:
            rows, config, errors = complete_measure_rows(default_metric, token, "gpu_vit_external_mps")
            candidates.append(summarize_candidate(default_metric.parent, config, rows, token, 0, "default_no_cap", args.fps_threshold, errors))
        pct20_metric = find_base_metric(base_root, token, "gpu_vit_external_mps_tuned")
        if pct20_metric:
            rows, config, errors = complete_measure_rows(pct20_metric, token, "gpu_vit_external_mps_tuned")
            candidates.append(summarize_candidate(pct20_metric.parent, config, rows, token, 20, "worker_pct", args.fps_threshold, errors))

    seen = {(int(c["token_length"]), int(c["mps_worker_active_thread_percentage"]), c["candidate_kind"]) for c in candidates}
    for metric_path in find_sweep_metrics(sweep_root):
        cand = candidate_from_metric(metric_path, args.fps_threshold)
        if not cand:
            continue
        key = (int(cand["token_length"]), int(cand["mps_worker_active_thread_percentage"]), cand["candidate_kind"])
        if key in seen:
            continue
        candidates.append(cand)
        seen.add(key)

    for cand in candidates:
        add_overhead(cand, baseline_by_token)

    candidates.sort(key=lambda row: (int(row["token_length"]), int(row["mps_worker_active_thread_percentage"]), row["candidate_kind"]))
    candidate_fields = [
        "token_length",
        "candidate_kind",
        "source_condition",
        "mps_worker_active_thread_percentage",
        "mps_setting",
        "eligible_for_tuned_selection",
        "protocol_validation",
        "protocol_validation_errors",
        "vit_worker_fps_validation",
        "vit_worker_fps_mean",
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
        "itl_p99_mean_ms",
        "tpot_mean_ms",
        "gpu_uuid",
        "run_dir",
    ]
    write_csv(output_dir / "mps_pct_sweep_candidates.csv", candidates, candidate_fields)

    selected_by_token: Dict[int, Dict[str, Any]] = {}
    selection_rows: List[Dict[str, Any]] = []
    for token in TOKENS:
        token_candidates = [c for c in candidates if int(c["token_length"]) == token]
        eligible = [c for c in token_candidates if c.get("eligible_for_tuned_selection") == "yes"]
        if not eligible:
            continue
        best = min(eligible, key=lambda row: float(row["total_response_latency_mean_ms"]))
        default = next((c for c in token_candidates if c["candidate_kind"] == "default_no_cap"), None)
        selected_by_token[token] = best
        selection_rows.append(
            {
                "token_length": token,
                "selected_candidate_kind": best["candidate_kind"],
                "selected_source_condition": best["source_condition"],
                "selected_percentage": best["mps_worker_active_thread_percentage"],
                "selected_mps_setting": best["mps_setting"],
                "selected_mean_ms": best["total_response_latency_mean_ms"],
                "selected_p99_ms": best["total_response_latency_p99_ms"],
                "selected_overhead_percent": best["baseline_overhead_mean_percent"],
                "selected_vit_worker_fps_mean": best["vit_worker_fps_mean"],
                "default_no_cap_mean_ms": default.get("total_response_latency_mean_ms") if default else None,
                "default_no_cap_p99_ms": default.get("total_response_latency_p99_ms") if default else None,
                "eligible_candidate_count": len(eligible),
                "total_candidate_count": len(token_candidates),
                "selection_rule": f"min total_response_latency_mean_ms among protocol-pass and vit_worker_fps_mean>={args.fps_threshold}",
                "selected_run_dir": best["run_dir"],
            }
        )
    write_csv(
        output_dir / "mps_tuned_best_selection.csv",
        selection_rows,
        [
            "token_length",
            "selected_candidate_kind",
            "selected_source_condition",
            "selected_percentage",
            "selected_mps_setting",
            "selected_mean_ms",
            "selected_p99_ms",
            "selected_overhead_percent",
            "selected_vit_worker_fps_mean",
            "default_no_cap_mean_ms",
            "default_no_cap_p99_ms",
            "eligible_candidate_count",
            "total_candidate_count",
            "selection_rule",
            "selected_run_dir",
        ],
    )

    base_fields = list(measured_rows[0].keys())
    extra = [
        "mps_default_semantics",
        "mps_tuned_selection_rule",
        "mps_tuned_source_condition",
        "mps_tuned_source_mps_setting",
        "mps_tuned_source_percentage",
        "mps_tuned_candidate_count",
        "mps_tuned_sweep_root",
    ]
    fields = base_fields + [field for field in extra if field not in base_fields]

    final_rows: List[Dict[str, Any]] = []
    for row in measured_rows:
        out = dict(row)
        for field in extra:
            out.setdefault(field, "")
        condition = out.get("condition")
        token = int(out["token_length"])
        if condition == "gpu_vit_external_mps":
            out["mps_setting"] = "default_no_percentage_cap"
            out["mps_default_semantics"] = "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE unset; no active-thread percentage cap"
        elif condition == "gpu_vit_external_mps_tuned" and token in selected_by_token:
            best = selected_by_token[token]
            for key in (
                "gpu_uuid",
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
                "protocol_validation",
                "protocol_validation_errors",
                "run_dir",
            ):
                if key in best:
                    out[key] = best[key]
            out["mps_setting"] = f"best_mps_worker_combo:{best['mps_setting']}"
            out["mps_worker_active_thread_percentage"] = best["mps_worker_active_thread_percentage"]
            out["mps_tuned_selection_rule"] = f"lowest mean total latency among valid MPS candidates in percentage sweep; fps_threshold={args.fps_threshold}"
            out["mps_tuned_source_condition"] = best["source_condition"]
            out["mps_tuned_source_mps_setting"] = best["mps_setting"]
            out["mps_tuned_source_percentage"] = best["mps_worker_active_thread_percentage"]
            out["mps_tuned_candidate_count"] = len([c for c in candidates if int(c["token_length"]) == token])
            out["mps_tuned_sweep_root"] = str(sweep_root.resolve())
        final_rows.append(out)

    final_rows.sort(key=lambda row: (int(row["token_length"]), BASE_CONDITIONS.index(row["condition"]) if row.get("condition") in BASE_CONDITIONS else 99))
    write_csv(output_dir / "token_sweep_summary.csv", final_rows, fields)
    write_md(output_dir / "token_sweep_summary.md", selection_rows)
    validation = {
        "tokens": list(TOKENS),
        "candidate_rows": len(candidates),
        "selection_rows": len(selection_rows),
        "all_tokens_selected": len(selection_rows) == len(TOKENS),
        "fps_threshold": args.fps_threshold,
        "base_root": str(base_root.resolve()),
        "sweep_root": str(sweep_root.resolve()),
    }
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
