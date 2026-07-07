#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/hyunwoo/miniconda3/envs/rekv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data/models/llava-onevision-qwen2-7b-ov-hf}"
BASE_ROOT="${BASE_ROOT:-/home/hyunwoo/ReKV_HW/rekv/outputs/contention/rekv_token_sweep_l40s4_single_gpu_20260705_192654}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/contention/rekv_mps_pct_sweep_l40s4_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="$(mkdir -p "$OUTPUT_ROOT" && cd "$OUTPUT_ROOT" && pwd)"
TOKENS="${TOKENS:-16 32 64 128}"
PCTS="${PCTS:-5 10 15 20 25 30 40 50 60 70 80 90 100}"
L40S_GPU_LIST="${L40S_GPU_LIST:-GPU-c6c3c237-f516-2292-5e58-d4070370dcb3 GPU-55606f9c-2f65-5976-f579-1e6aac1ce59e GPU-0b446420-727f-a25a-6249-85432654b226 GPU-d08c1264-b491-f06f-84e4-46dac71753a2}"

mkdir -p "$OUTPUT_ROOT/env" "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/raw" "$OUTPUT_ROOT/aggregate"

timeout 15s nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total --format=csv > "$OUTPUT_ROOT/env/nvidia_smi_gpus.csv" || true
timeout 15s nvidia-smi > "$OUTPUT_ROOT/env/nvidia_smi_snapshot.txt" || true
git rev-parse HEAD > "$OUTPUT_ROOT/env/git_head.txt" || true
git status --short > "$OUTPUT_ROOT/env/git_status_short.txt" || true

cat > "$OUTPUT_ROOT/experiment_config.json" <<EOF
{
  "purpose": "ReKV LLaVA-OneVision MPS worker active-thread percentage sweep",
  "base_root": "$BASE_ROOT",
  "model_path": "$MODEL_PATH",
  "tokens": "$TOKENS",
  "percentages": "$PCTS",
  "mps_default_semantics": "default no-cap is reused from base root; CUDA_MPS_ACTIVE_THREAD_PERCENTAGE unset",
  "fixed_config": {
    "model": "llava_ov_7b",
    "condition": "gpu_vit_external_mps_tuned",
    "context_frames": 82,
    "sample_fps": 10,
    "frame_source": "synthetic",
    "encode_chunk_size": 16,
    "vit_batch_size": 16,
    "retrieved_ratio": 0.25,
    "retrieve_size": 21,
    "n_local": 4116,
    "retrieve_chunk_size": 1,
    "repeats": 15,
    "warmup": 3,
    "response_warmup_repeats": 3,
    "response_warmup_max_new_tokens": 1,
    "attn_implementation": "sdpa",
    "force_decode_tokens": true,
    "require_exact_generated_tokens": true,
    "evict_main_vision_after_encode": true,
    "require_main_vision_evicted": true
  }
}
EOF

export OUTPUT_ROOT BASE_ROOT TOKENS PCTS L40S_GPU_LIST
"$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUTPUT_ROOT"])
base = Path(os.environ["BASE_ROOT"])
tokens = [int(x) for x in os.environ["TOKENS"].split()]
pcts = [int(x) for x in os.environ["PCTS"].split()]
gpus = os.environ["L40S_GPU_LIST"].split()

jobs = []
reuse = []
job_idx = 0
for pct in pcts:
    for token in tokens:
        if pct == 20:
            base_matches = sorted((base / "raw" / f"tok{token}" / "gpu_vit_external_mps_tuned").glob("*/metrics.json"))
            if base_matches:
                reuse.append({
                    "status": "reuse_pct20_from_base",
                    "token_length": token,
                    "percentage": pct,
                    "run_dir": str(base_matches[0].parent),
                })
                continue
        gpu = gpus[job_idx % len(gpus)]
        safe_gpu = gpu.replace("GPU-", "gpu_").replace("-", "_")
        run_dir = out / "raw" / f"pct{pct}" / f"tok{token}" / safe_gpu
        metrics = run_dir / "metrics.json"
        if metrics.exists():
            reuse.append({
                "status": "reuse_existing_output_root",
                "token_length": token,
                "percentage": pct,
                "run_dir": str(run_dir),
            })
            continue
        jobs.append({
            "job_id": f"job{job_idx:03d}",
            "token_length": token,
            "percentage": pct,
            "gpu_uuid": gpu,
            "output_dir": str(run_dir),
        })
        job_idx += 1

with (out / "job_plan.tsv").open("w", encoding="utf-8") as f:
    f.write("job_id\ttoken_length\tpercentage\tgpu_uuid\toutput_dir\n")
    for row in jobs:
        f.write("\t".join(str(row[k]) for k in ("job_id", "token_length", "percentage", "gpu_uuid", "output_dir")) + "\n")
with (out / "reuse_manifest.jsonl").open("w", encoding="utf-8") as f:
    for row in reuse:
        f.write(json.dumps(row, sort_keys=True) + "\n")
(out / "plan.json").write_text(json.dumps({"jobs": jobs, "reuse": reuse}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"job_count": len(jobs), "reuse_count": len(reuse), "output_root": str(out)}, indent=2, sort_keys=True))
PY

run_one_job() {
    local job_id="$1"
    local token_length="$2"
    local pct="$3"
    local gpu_uuid="$4"
    local output_dir="$5"
    local log_file="$OUTPUT_ROOT/logs/${job_id}_pct${pct}_tok${token_length}.log"
    local mps_root="$OUTPUT_ROOT/mps/${job_id}_pct${pct}_tok${token_length}"
    mkdir -p "$output_dir" "$mps_root/pipe" "$mps_root/log"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job_id" "start" "$gpu_uuid" "$pct" "$output_dir" >> "$OUTPUT_ROOT/job_status.tsv"

    local rc=0
    (
        set +e
        export CUDA_VISIBLE_DEVICES="$gpu_uuid"
        export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
        export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
        nvidia-cuda-mps-control -d
        sleep 2
        "$PYTHON" benchmarks/contention/run_rekv_latency_contention.py \
            --model llava_ov_7b \
            --model-path "$MODEL_PATH" \
            --output-dir "$output_dir" \
            --conditions gpu_vit_external_mps_tuned \
            --frame-source synthetic \
            --sample-fps 10 \
            --context-frames 82 \
            --context-bucket long \
            --encode-chunk-size 16 \
            --vit-batch-size 16 \
            --n-local 4116 \
            --retrieve-size 21 \
            --retrieved-ratio 0.25 \
            --retrieve-chunk-size 1 \
            --max-new-tokens "$token_length" \
            --warmup 3 \
            --repeats 15 \
            --response-warmup-repeats 3 \
            --response-warmup-max-new-tokens 1 \
            --force-decode-tokens \
            --require-exact-generated-tokens \
            --evict-main-vision-after-encode \
            --require-main-vision-evicted \
            --external-worker-model-type llava_onevision \
            --external-worker-model-path "$MODEL_PATH" \
            --external-worker-python "$PYTHON" \
            --attn-implementation sdpa \
            --mps-worker-active-thread-percentage "$pct" \
            --gpu-label "$gpu_uuid"
        rc_inner=$?
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        exit "$rc_inner"
    ) > "$log_file" 2>&1 || rc=$?

    if [[ "$rc" == "0" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job_id" "ok" "$gpu_uuid" "$pct" "$output_dir" >> "$OUTPUT_ROOT/job_status.tsv"
    else
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job_id" "failed_rc_${rc}" "$gpu_uuid" "$pct" "$output_dir" >> "$OUTPUT_ROOT/job_status.tsv"
    fi
    return "$rc"
}

run_gpu_queue() {
    local gpu_uuid="$1"
    local rc=0
    while IFS=$'\t' read -r job_id token_length pct job_gpu output_dir; do
        if [[ "$job_id" == "job_id" || "$job_gpu" != "$gpu_uuid" ]]; then
            continue
        fi
        run_one_job "$job_id" "$token_length" "$pct" "$job_gpu" "$output_dir" || rc=1
    done < "$OUTPUT_ROOT/job_plan.tsv"
    return "$rc"
}

: > "$OUTPUT_ROOT/job_status.tsv"
printf 'time\tjob_id\tstatus\tgpu_uuid\tpercentage\toutput_dir\n' >> "$OUTPUT_ROOT/job_status.tsv"

IFS=' ' read -r -a GPUS <<< "$L40S_GPU_LIST"
declare -a PIDS=()
for gpu_uuid in "${GPUS[@]}"; do
    run_gpu_queue "$gpu_uuid" > "$OUTPUT_ROOT/logs/queue_${gpu_uuid}.log" 2>&1 &
    PIDS+=("$!")
done

overall_rc=0
set +e
for pid in "${PIDS[@]}"; do
    wait "$pid" || overall_rc=1
done
set -e

"$PYTHON" benchmarks/contention/eval_mps_pct_sweep.py \
    --base-root "$BASE_ROOT" \
    --sweep-root "$OUTPUT_ROOT" \
    --output-dir "$OUTPUT_ROOT/aggregate" \
    > "$OUTPUT_ROOT/aggregate/eval.log" 2>&1 || overall_rc=1

echo "$OUTPUT_ROOT" > "$OUTPUT_ROOT/LATEST_OUTPUT_ROOT.txt"
echo "output_root=$OUTPUT_ROOT"
echo "overall_rc=$overall_rc"
exit "$overall_rc"
