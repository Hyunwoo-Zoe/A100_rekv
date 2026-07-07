#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

REKV_MAIN_MODEL="${REKV_MAIN_MODEL:-llava_ov_7b}"
MODEL_PATH="${MODEL_PATH:-/data/models/llava-onevision-qwen2-7b-ov-hf}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/contention/offload_reload_sweep_$(date +%Y%m%d_%H%M%S)}"

L40S_GPU_LIST="${L40S_GPU_LIST:-GPU-c6c3c237-f516-2292-5e58-d4070370dcb3 GPU-55606f9c-2f65-5976-f579-1e6aac1ce59e GPU-0b446420-727f-a25a-6249-85432654b226 GPU-d08c1264-b491-f06f-84e4-46dac71753a2}"
RTX_GPU_LIST="${RTX_GPU_LIST:-GPU-4449dffa-fabd-401b-2300-9c07e693ebbe GPU-bdcc822e-0055-5043-6100-6ba34e44a777}"
INCLUDE_RTX="${INCLUDE_RTX:-1}"
GPU_LIST="${GPU_LIST:-$L40S_GPU_LIST}"
if [[ "$INCLUDE_RTX" == "1" ]]; then
  GPU_LIST="$GPU_LIST $RTX_GPU_LIST"
fi

FRAME_COUNTS="${FRAME_COUNTS:-12 68 82}"
CHUNK_SIZES="${CHUNK_SIZES:-16 32 64}"
RETRIEVED_RATIOS="${RETRIEVED_RATIOS:-0.25 0.5 0.75 1.0}"
WORKER_MODEL_TYPES="${WORKER_MODEL_TYPES:-llava_onevision}"
FRAME_SOURCE="${FRAME_SOURCE:-synthetic}"
SAMPLE_FPS="${SAMPLE_FPS:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
REPEATS="${REPEATS:-3}"
WARMUP="${WARMUP:-1}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
EVICT_MAIN_VISION_AFTER_ENCODE="${EVICT_MAIN_VISION_AFTER_ENCODE:-0}"
RUN_NOMPS="${RUN_NOMPS:-1}"
RUN_MPS="${RUN_MPS:-1}"
MAX_JOBS="${MAX_JOBS:-}"

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/mps" "$OUTPUT_ROOT/skips"
echo "$OUTPUT_ROOT" > "$OUTPUT_ROOT/output_root.txt"

python - "$OUTPUT_ROOT/unsupported_rekv_main_models.json" <<'PY'
import json, sys
path = sys.argv[1]
data = {
    "status": "skipped_for_rekv_main_pipeline",
    "reason": "Current ReKV repo exposes main ReKV adapters for llava_ov/video_llava/longva/flash_vstream families. Qwen2.5-VL-7B and InternVL2.5-8B are only supported here as external background ViT workers, not as main ReKV offload/reload pipelines.",
    "requested_main_models": ["Qwen2.5-VL-7B", "LLaVA-OneVision-7B", "InternVL2.5-8B"],
    "executed_main_model": "llava_ov_7b"
}
open(path, "w", encoding="utf-8").write(json.dumps(data, indent=2, sort_keys=True) + "\n")
PY

read -r -a gpus <<< "$GPU_LIST"
if [[ -z "$MAX_JOBS" ]]; then
  MAX_JOBS="${#gpus[@]}"
fi
if (( MAX_JOBS > ${#gpus[@]} )); then
  MAX_JOBS="${#gpus[@]}"
fi
active_gpus=()
for ((i = 0; i < MAX_JOBS; i++)); do
  active_gpus+=("${gpus[$i]}")
done

worker_path() {
  case "$1" in
    llava_onevision) echo "${LLAVA_WORKER_MODEL_PATH:-$MODEL_PATH}" ;;
    qwen2_5_vl) echo "${QWEN2_5_VL_MODEL_PATH:-/home/hyunwoo/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5}" ;;
    internvl2_5) echo "${INTERNVL2_5_MODEL_PATH:-/data/models/internvl2_5-8b}" ;;
    *) echo "$MODEL_PATH" ;;
  esac
}

worker_python() {
  case "$1" in
    llava_onevision) echo "${LLAVA_WORKER_PYTHON:-$(command -v python)}" ;;
    qwen2_5_vl|internvl2_5) echo "${VIDEO_LLM_WORKER_PYTHON:-/home/hyunwoo/miniconda3/envs/videollm-online/bin/python}" ;;
    *) echo "$(command -v python)" ;;
  esac
}

topk_for_ratio() {
  python - "$1" "$2" <<'PY'
import math, sys
frames = int(sys.argv[1])
ratio = float(sys.argv[2])
print(max(1, min(frames, math.ceil(frames * ratio))))
PY
}

nlocal_for_frames_chunk_topk() {
  local frames="$1"
  local chunk="$2"
  local topk="$3"
  local min_frames="$frames"
  if (( chunk < min_frames )); then
    min_frames="$chunk"
  fi
  if (( topk > min_frames )); then
    min_frames="$topk"
  fi
  echo $(( min_frames * 196 ))
}

append_manifest() {
  python - "$OUTPUT_ROOT/job_manifest.jsonl" "$@" <<'PY'
import json, sys, time
path = sys.argv[1]
keys = ["gpu", "mode", "worker_type", "frames", "chunk", "ratio", "n_local", "topk", "out_dir"]
row = {"created_at": time.time()}
row.update(dict(zip(keys, sys.argv[2:])))
with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(row, sort_keys=True) + "\n")
PY
}

write_skip() {
  local out_dir="$1"
  local reason="$2"
  mkdir -p "$out_dir"
  python - "$out_dir/metrics.json" "$out_dir/report.txt" "$reason" <<'PY'
import json, sys
metrics_path, report_path, reason = sys.argv[1:4]
row = {"status": "skipped", "skip_stage": "script_preflight", "skip_reason": reason}
open(metrics_path, "w", encoding="utf-8").write(json.dumps({"runs": [row]}, indent=2, sort_keys=True) + "\n")
open(report_path, "w", encoding="utf-8").write(f"SKIPPED\nstage=script_preflight\nreason={reason}\n")
PY
}

run_runner() {
  local gpu="$1"
  local mode="$2"
  local worker_type="$3"
  local frames="$4"
  local chunk="$5"
  local ratio="$6"
  local n_local="$7"
  local topk="$8"
  local out_dir="$9"
  shift 9
  local conditions=("$@")
  local ratio_label="${ratio//./p}"
  local log_prefix="$OUTPUT_ROOT/logs/${mode}_${worker_type}_frames${frames}_chunk${chunk}_ratio${ratio_label}_${gpu//:/_}"
  mkdir -p "$out_dir"
  append_manifest "$gpu" "$mode" "$worker_type" "$frames" "$chunk" "$ratio" "$n_local" "$topk" "$out_dir"

	  local cmd=(
    python benchmarks/contention/run_rekv_latency_contention.py
    --model "$REKV_MAIN_MODEL"
    --model-path "$MODEL_PATH"
    --output-dir "$out_dir"
    --conditions "${conditions[@]}"
    --frame-source "$FRAME_SOURCE"
    --sample-fps "$SAMPLE_FPS"
    --context-frames "$frames"
    --context-bucket short
    --encode-chunk-size "$chunk"
    --vit-batch-size "$chunk"
    --n-local "$n_local"
    --retrieve-size "$topk"
    --retrieved-ratio "$ratio"
    --retrieve-chunk-size 1
    --max-new-tokens "$MAX_NEW_TOKENS"
    --warmup "$WARMUP"
    --repeats "$REPEATS"
    --gpu-label "$gpu"
    --allow-skip-on-load-failure
    --external-worker-model-type "$worker_type"
    --external-worker-model-path "$(worker_path "$worker_type")"
	    --external-worker-python "$(worker_python "$worker_type")"
	    --attn-implementation "$ATTN_IMPLEMENTATION"
	  )
	  if [[ "$EVICT_MAIN_VISION_AFTER_ENCODE" == "1" ]]; then
	    cmd+=(--evict-main-vision-after-encode)
	  fi

  if [[ "$mode" == "mps" ]]; then
    if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
      write_skip "$out_dir" "nvidia-cuda-mps-control not available"
      return
    fi
    local pipe_dir="$OUTPUT_ROOT/mps/${mode}_${worker_type}_frames${frames}_chunk${chunk}_ratio${ratio_label}_${gpu//:/_}/pipe"
    local log_dir="$OUTPUT_ROOT/mps/${mode}_${worker_type}_frames${frames}_chunk${chunk}_ratio${ratio_label}_${gpu//:/_}/log"
    mkdir -p "$pipe_dir" "$log_dir"
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" CUDA_MPS_PIPE_DIRECTORY="$pipe_dir" CUDA_MPS_LOG_DIRECTORY="$log_dir" \
      nvidia-cuda-mps-control -d >"${log_prefix}.mps_start.stdout.log" 2>"${log_prefix}.mps_start.stderr.log"
    local mps_status=$?
    for _ in $(seq 1 30); do
      [[ -s "$log_dir/control.log" || -p "$pipe_dir/log" ]] && break
      sleep 0.1
    done
    if (( mps_status != 0 )) && [[ ! -s "$log_dir/control.log" && ! -p "$pipe_dir/log" ]]; then
      set -e
      write_skip "$out_dir" "failed to start nvidia-cuda-mps-control; see ${log_prefix}.mps_start.stderr.log"
      return 0
    fi
    sleep 0.5
    CUDA_VISIBLE_DEVICES="$gpu" CUDA_MPS_PIPE_DIRECTORY="$pipe_dir" CUDA_MPS_LOG_DIRECTORY="$log_dir" \
      "${cmd[@]}" >"${log_prefix}.stdout.log" 2>"${log_prefix}.stderr.log"
    local status=$?
    echo quit | CUDA_VISIBLE_DEVICES="$gpu" CUDA_MPS_PIPE_DIRECTORY="$pipe_dir" nvidia-cuda-mps-control >/dev/null 2>&1 || true
    set -e
    return "$status"
  fi

  CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" >"${log_prefix}.stdout.log" 2>"${log_prefix}.stderr.log"
}

JOB_PLAN="$OUTPUT_ROOT/job_plan.tsv"
: > "$JOB_PLAN"
job_index=0
add_plan_job() {
  local mode="$1"
  local worker_type="$2"
  local frames="$3"
  local chunk="$4"
  local ratio="$5"
  local n_local="$6"
  local topk="$7"
  local out_dir="$8"
  local condition="$9"
  local gpu="${active_gpus[$((job_index % ${#active_gpus[@]}))]}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$gpu" "$mode" "$worker_type" "$frames" "$chunk" "$ratio" "$n_local" "$topk" "$out_dir" "$condition" >> "$JOB_PLAN"
  job_index=$((job_index + 1))
}

for worker_type in $WORKER_MODEL_TYPES; do
  for frames in $FRAME_COUNTS; do
    for chunk in $CHUNK_SIZES; do
      for ratio in $RETRIEVED_RATIOS; do
        topk="$(topk_for_ratio "$frames" "$ratio")"
        n_local="$(nlocal_for_frames_chunk_topk "$frames" "$chunk" "$topk")"
        ratio_label="${ratio//./p}"
        if [[ "$RUN_NOMPS" == "1" ]]; then
          out_dir="$OUTPUT_ROOT/${worker_type}_frames${frames}_chunk${chunk}_ratio${ratio_label}_baseline"
          add_plan_job "baseline" "$worker_type" "$frames" "$chunk" "$ratio" "$n_local" "$topk" "$out_dir" "rekv_no_concurrent_vit"

          out_dir="$OUTPUT_ROOT/${worker_type}_frames${frames}_chunk${chunk}_ratio${ratio_label}_contention"
          add_plan_job "contention" "$worker_type" "$frames" "$chunk" "$ratio" "$n_local" "$topk" "$out_dir" "gpu_vit_external_contention"
        fi
        if [[ "$RUN_MPS" == "1" ]]; then
          out_dir="$OUTPUT_ROOT/${worker_type}_frames${frames}_chunk${chunk}_ratio${ratio_label}_mps"
          add_plan_job "mps" "$worker_type" "$frames" "$chunk" "$ratio" "$n_local" "$topk" "$out_dir" "gpu_vit_external_mps"
        fi
      done
    done
  done
done

for gpu in "${active_gpus[@]}"; do
  (
    while IFS=$'\t' read -r job_gpu mode worker_type frames chunk ratio n_local topk out_dir condition; do
      [[ "$job_gpu" == "$gpu" ]] || continue
      run_runner "$job_gpu" "$mode" "$worker_type" "$frames" "$chunk" "$ratio" "$n_local" "$topk" "$out_dir" "$condition" || true
    done < "$JOB_PLAN"
  ) &
done
wait || true

python benchmarks/contention/eval_contention_results.py --root "$OUTPUT_ROOT" --output-dir "$OUTPUT_ROOT/aggregate"
echo "$OUTPUT_ROOT"
