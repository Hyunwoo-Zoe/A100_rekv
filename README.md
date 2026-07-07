# ReKV ViT Contention Experiments

This repository contains the code and essential artifacts used for the ReKV + LLaVA-OneVision ViT contention experiments.

The included L40S result corresponds to the final figure:

`results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_mean_iqr_outlier_removed_and_mps_percentage_heatmap.png`

## Contents

- `benchmarks/contention/`
  - Benchmark runner, external ViT worker, decode instrumentation, evaluators, and launch scripts.
- `model/`
  - ReKV core files modified for instrumentation and compatibility.
- `patches/rekv_contention_instrumentation.patch`
  - Patch against upstream ReKV commit `1fd9a3dbf5dbff7f27069ae2f4463674c495e830`.
- `results/l40s_token_sweep/`
  - Final L40S token-length sweep aggregate, plots, configs, environment snapshot, and raw metadata.
- `results/l40s_mps_pct_sweep/`
  - Full MPS worker active-thread percentage sweep aggregate/config/raw metadata.
- `docs/A100_REPRODUCTION_PROTOCOL.md`
  - A100 one-GPU reproduction plan with fast/slow runtime-regime audit.

## Experiment Summary

The experiment measures how much total response latency increases when a LLaVA-OneVision ViT worker runs on the same GPU during the ReKV LLM response phase.

Fixed workload:

- Model: LLaVA-OneVision-7B
- Context frames: `82`
- Synthetic video source
- Sample FPS: `10`
- Output tokens: `16, 32, 64, 128`
- Encode chunk size: `16`
- ViT batch size: `16`
- Retrieved ratio: `0.25`
- Retrieve size: `21`
- `n_local`: `4116`
- Retrieve chunk size: `1`
- Attention backend: `sdpa`
- Warmup: `3`
- Measured repeats: `15`
- Response warmup: `3 x 1 token`
- Exact generated-token validation enabled
- Main vision tower/projector eviction before response enabled

Compared conditions:

- `rekv_no_concurrent_vit`
- `gpu_vit_external_contention`
- `gpu_vit_external_mps`
- `gpu_vit_external_mps_tuned`

The CPU KV offload/reload path and retrieval ratio are identical across conditions. The measured overhead is therefore the additional GPU contention from the external ViT worker, not a change in retrieved KV amount.

## Key Result Files

Final aggregate:

- `results/l40s_token_sweep/aggregate/token_sweep_summary.csv`
- `results/l40s_token_sweep/aggregate/mps_pct_sweep_candidates.csv`
- `results/l40s_token_sweep/aggregate/mps_tuned_best_selection.csv`

Plots:

- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_mean_and_mps_percentage_heatmap.png`
- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_median_and_mps_percentage_heatmap.png`
- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_p50_and_mps_percentage_heatmap.png`
- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_p99_and_mps_percentage_heatmap.png`
- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_mean_iqr_outlier_removed_and_mps_percentage_heatmap.png`
- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_relative_saving_grouped_bar_mps_variance.png`

Outlier report:

- `results/l40s_token_sweep/aggregate/plots/rekv_l40s_token_latency_mean_iqr_outlier_removed_and_mps_percentage_heatmap_outlier_report.csv`

## Notes

Raw model weights are not included. The `raw_metadata` directories include config/metrics/events/report files sufficient for aggregate checks and outlier analysis without copying the full raw output tree.

The clean upstream ReKV commit used as a base was:

`1fd9a3dbf5dbff7f27069ae2f4463674c495e830`

