# A100 Reproduction Protocol

This document describes how to reproduce the L40S ReKV + LLaVA-OneVision ViT contention experiment on a server with one A100 GPU.

## Goal

Reproduce the L40S-compatible protocol on A100 while changing only the GPU. Robustness should be added through pass repetition, order rotation, validity audit, and block-level rerun, not by changing the workload.

## Required Setup

Record the A100 mapping before running:

```bash
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total --format=csv
nvidia-smi
```

Use GPU UUID pinning:

```bash
CUDA_VISIBLE_DEVICES=<A100_GPU_UUID>
```

Do not use sharding, tensor parallelism, DDP, GPU clock locking, or custom CPU affinity for the primary A100 run. Use `INTER_RUN_IDLE_S=2`.

## Fixed Workload

- Model: `llava_ov_7b`
- Model path: use the server's LLaVA-OneVision-7B HF path
- Context frames: `82`
- Frame source: `synthetic`
- Sample FPS: `10`
- Output tokens: `16, 32, 64, 128`
- Encode chunk size: `16`
- ViT batch size: `16`
- Retrieved ratio: `0.25`
- Retrieve size: `21`
- `n_local`: `4116`
- Retrieve chunk size: `1`
- Attention implementation: `sdpa`
- Warmup: `3`
- Repeats: `15`
- Response warmup repeats: `3`
- Response warmup max new tokens: `1`
- Force decode tokens: enabled
- Require exact generated tokens: enabled
- Evict main vision after encode: enabled
- Require main vision evicted: enabled

## Conditions

- `rekv_no_concurrent_vit`
- `gpu_vit_external_contention`
- `gpu_vit_external_mps`
- `gpu_vit_external_mps_tuned`

MPS default means `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is unset.

Full MPS sweep candidates:

```text
5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100
```

Metric-specific best should be selected separately for raw mean, median/p50, p99, and IQR outlier-removed mean.

## Robustness Plan

Run the same L40S-compatible protocol in multiple passes:

- Pass 1: L40S order
- Pass 2: condition order reversed or rotated
- Pass 3: output-length order reversed or rotated

Each cell still uses 15 measured repeats. Save pass-level summaries and pass variance.

## Fast/Slow Runtime-Regime Audit

A100 may show fast/slow TPOT regimes. This is a validity problem if baseline and condition cells fall into different regimes.

For every cell, record:

- TPOT per repeat
- Fast-repeat count
- Slow-repeat count
- Mixed-regime flag
- Regime threshold used

Invalid cases include:

- generated token mismatch
- output ID mismatch
- KV loaded token mismatch
- main vision eviction failure
- ViT FPS/period validation failure
- worker response-window coverage failure
- GPU throttle/thermal anomaly
- baseline and condition compared under different TPOT regimes
- mixed fast/slow cluster that dominates mean or p99

If a token-length block is invalid, rerun the full block rather than one hand-picked cell.

## Required Plots

Generate the same plot family as the L40S result:

- raw mean latency heatmap
- median latency heatmap
- p50 latency heatmap
- p99 latency heatmap
- IQR outlier-removed mean heatmap
- relative latency saving grouped bar graph

For the grouped bar graph, use IQR outlier-removed mean:

```text
relative_latency_saving_percent =
  (CPU_baseline_latency_ms - condition_latency_ms) / CPU_baseline_latency_ms * 100
```

Negative values mean added latency compared with CPU ViT baseline.

Expected A100 filename:

```text
rekv_a100_token_latency_relative_saving_grouped_bar_mps_variance.png
```

## Output Requirements

Save:

- raw run directories
- aggregate CSV/Markdown
- plot PNG/PDF/source CSV
- outlier report CSV
- invalid/rerun report CSV
- `experiment_config.json`
- `nvidia_smi_gpus.csv`
- `nvidia_smi_snapshot.txt`
- `job_plan.tsv`
- `job_status.tsv`

The final report should clearly separate:

- L40S-derived policy applied on A100
- A100-derived MPS best from full sweep
- invalid or rerun blocks
- fast/slow regime audit findings

