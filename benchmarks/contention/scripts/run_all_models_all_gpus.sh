#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

MODEL_LIST="${MODEL_LIST:-llava_ov_7b}"
MODEL_PATH="${MODEL_PATH:-/data/models/llava-onevision-qwen2-7b-ov}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/contention/all_gpus_$(date +%Y%m%d_%H%M%S)}"
GPU_LIST="${GPU_LIST:-GPU-c6c3c237-f516-2292-5e58-d4070370dcb3 GPU-55606f9c-2f65-5976-f579-1e6aac1ce59e GPU-0b446420-727f-a25a-6249-85432654b226 GPU-d08c1264-b491-f06f-84e4-46dac71753a2 GPU-4449dffa-fabd-401b-2300-9c07e693ebbe GPU-bdcc822e-0055-5043-6100-6ba34e44a777}"
FRAME_SOURCE="${FRAME_SOURCE:-synthetic}"
VIDEO_PATH="${VIDEO_PATH:-}"
SAMPLE_FPS="${SAMPLE_FPS:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
REPEATS="${REPEATS:-3}"
WARMUP="${WARMUP:-1}"
CHUNK_SIZES="${CHUNK_SIZES:-16 32 64}"
CONTEXT_BUCKETS="${CONTEXT_BUCKETS:-short medium long}"

mkdir -p "$OUTPUT_ROOT/logs"
read -r -a gpus <<< "$GPU_LIST"
max_jobs="${#gpus[@]}"
job_idx=0

run_job() {
  local gpu="$1"
  local model="$2"
  local context_bucket="$3"
  local chunk_size="$4"
  local out_dir="$OUTPUT_ROOT/${model}_${context_bucket}_chunk${chunk_size}_${gpu//:/_}"
  local log_prefix="$OUTPUT_ROOT/logs/${model}_${context_bucket}_chunk${chunk_size}_${gpu//:/_}"
  mkdir -p "$out_dir"
  local args=(
    benchmarks/contention/run_rekv_latency_contention.py
    --model "$model"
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
    --gpu-label "$gpu"
    --allow-skip-on-load-failure
  )
  if [[ "$FRAME_SOURCE" == "actual" ]]; then
    args+=(--video-path "$VIDEO_PATH")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" python "${args[@]}" >"${log_prefix}.stdout.log" 2>"${log_prefix}.stderr.log" || true
}

for model in $MODEL_LIST; do
  for context_bucket in $CONTEXT_BUCKETS; do
    for chunk_size in $CHUNK_SIZES; do
      gpu="${gpus[$((job_idx % max_jobs))]}"
      run_job "$gpu" "$model" "$context_bucket" "$chunk_size" &
      job_idx=$((job_idx + 1))
      if (( job_idx % max_jobs == 0 )); then
        wait
      fi
    done
  done
done
wait

python benchmarks/contention/eval_contention_results.py --root "$OUTPUT_ROOT" --output-dir "$OUTPUT_ROOT/aggregate"
echo "$OUTPUT_ROOT"
