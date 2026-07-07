#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

MODEL="${MODEL:-llava_ov_7b}"
MODEL_PATH="${MODEL_PATH:-/data/models/llava-onevision-qwen2-7b-ov}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/contention/pilot_l40s_llava_ov_$(date +%Y%m%d_%H%M%S)}"
GPU_UUID="${GPU_UUID:-GPU-c6c3c237-f516-2292-5e58-d4070370dcb3}"
FRAME_SOURCE="${FRAME_SOURCE:-synthetic}"
VIDEO_PATH="${VIDEO_PATH:-}"
SAMPLE_FPS="${SAMPLE_FPS:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
REPEATS="${REPEATS:-3}"
WARMUP="${WARMUP:-1}"
CONTEXT_BUCKETS="${CONTEXT_BUCKETS:-short}"
CHUNK_SIZES="${CHUNK_SIZES:-16}"

mkdir -p "$OUTPUT_ROOT"

CUDA_VISIBLE_DEVICES="$GPU_UUID" python benchmarks/contention/audit_rekv_pipeline.py \
  --model "$MODEL" \
  --model-path "$MODEL_PATH" \
  --runtime-probe \
  --sample-fps "$SAMPLE_FPS" \
  --output-dir "$OUTPUT_ROOT/audit"

for context_bucket in $CONTEXT_BUCKETS; do
  for chunk_size in $CHUNK_SIZES; do
    out_dir="$OUTPUT_ROOT/${MODEL}_${context_bucket}_chunk${chunk_size}"
    args=(
      benchmarks/contention/run_rekv_latency_contention.py
      --model "$MODEL"
      --model-path "$MODEL_PATH"
      --output-dir "$out_dir"
      --conditions sequential_rekv gpu_vit_decode_contention cpu_vit_or_no_gpu_vit_baseline
      --sample-fps "$SAMPLE_FPS"
      --encode-chunk-size "$chunk_size"
      --vit-batch-size "$chunk_size"
      --context-bucket "$context_bucket"
      --frame-source "$FRAME_SOURCE"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --repeats "$REPEATS"
      --warmup "$WARMUP"
      --gpu-label "$GPU_UUID"
      --allow-skip-on-load-failure
    )
    if [[ "$FRAME_SOURCE" == "actual" ]]; then
      args+=(--video-path "$VIDEO_PATH")
    fi
    CUDA_VISIBLE_DEVICES="$GPU_UUID" python "${args[@]}" >"$out_dir.stdout.log" 2>"$out_dir.stderr.log" || true
  done
done

python benchmarks/contention/eval_contention_results.py --root "$OUTPUT_ROOT" --output-dir "$OUTPUT_ROOT/aggregate"
echo "$OUTPUT_ROOT"

