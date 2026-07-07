#!/usr/bin/env python3
"""Aggregate ReKV contention benchmark result directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def load_metrics(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        metrics = load_metrics(metrics_path)
        run_dir = metrics_path.parent
        if metrics.get("status") == "ok":
            for row in metrics.get("runs", []):
                if row.get("repeat_kind") == "measure":
                    has_vit_worker = row.get("condition") in {
                        "gpu_vit_decode_contention",
                        "gpu_vit_external_contention",
                        "gpu_vit_external_mps",
                    }
                    if has_vit_worker and row.get("vit_worker_error"):
                        skipped.append(
                            {
                                "run_dir": str(run_dir),
                                "status": "failed",
                                "failure_stage": "vit_worker",
                                "failure_error": row.get("vit_worker_error"),
                                **row,
                            }
                        )
                    elif has_vit_worker and int(row.get("vit_worker_batches") or 0) == 0:
                        skipped.append(
                            {
                                "run_dir": str(run_dir),
                                "status": "failed",
                                "failure_stage": "vit_worker",
                                "failure_error": "gpu_vit_decode_contention produced zero ViT worker forwards",
                                **row,
                            }
                        )
                    else:
                        rows.append({"run_dir": str(run_dir), **row})
        elif metrics.get("status") == "failed":
            for row in metrics.get("runs", []):
                skipped.append({"run_dir": str(run_dir), **row})
        else:
            for row in metrics.get("runs", []):
                skipped.append({"run_dir": str(run_dir), **row})

    fields = [
        "run_dir", "model", "gpu", "condition", "external_worker_model_type", "external_worker_model_path",
        "context_bucket", "context_frames", "encode_chunk_size",
        "vit_batch_size", "sample_fps", "n_local", "retrieve_size", "retrieved_ratio", "retrieve_chunk_size",
        "visual_tokens_per_frame", "num_frames", "visual_kv_tokens", "text_tokens", "question_tokens",
        "special_tokens", "total_prefill_tokens", "actual_cached_kv_tokens", "actual_offloaded_kv_tokens",
        "actual_reloaded_kv_tokens", "actual_cpu_loaded_kv_tokens", "actual_reloaded_kv_ratio",
        "kv_bytes_per_token", "estimated_total_kv_bytes", "estimated_reloaded_kv_bytes",
        "estimated_cpu_loaded_kv_bytes", "generated_tokens", "ttft_request_s", "ttft_decode_s",
        "trigger_to_first_token_s", "total_response_latency_s", "trigger_to_last_token_s",
        "decode_latency_s", "retrieval_latency_s", "pre_first_token_overhead_s",
        "retrieval_reload_cuda_ms_sum_layers", "retrieval_reload_wall_s_sum_layers",
        "retrieval_cpu_loaded_bytes_sum_layers", "retrieval_retrieved_bytes_sum_layers",
        "prompt_prefill_first_token_latency_s", "post_first_decode_latency_s",
        "itl_mean_s", "itl_p95_s", "itl_p99_s", "tpot_s", "tps", "setup_latency_s",
        "video_encode_latency_s", "vit_worker_batches", "vit_achieved_fps", "vit_forward_time_mean_s",
    ]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "skipped.json").open("w", encoding="utf-8") as f:
        json.dump(skipped, f, indent=2, sort_keys=True)
        f.write("\n")

    report = [
        "ReKV contention aggregate",
        f"root: {root}",
        f"measured rows: {len(rows)}",
        f"skipped rows: {len(skipped)}",
        "",
    ]
    if skipped:
        report.append("Skipped/failed reasons:")
        for row in skipped[:20]:
            stage = row.get("skip_stage") or row.get("failure_stage")
            error = row.get("skip_error") or row.get("failure_error")
            report.append(f"- {row.get('run_dir')}: {stage} {error}")
    (output_dir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "skipped": len(skipped), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
