#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/hyunwoo/miniconda3/envs/rekv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data/models/llava-onevision-qwen2-7b-ov-hf}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/contention/rekv_token_sweep_l40s4_single_gpu_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="$(mkdir -p "$OUTPUT_ROOT" && cd "$OUTPUT_ROOT" && pwd)"
REUSE_SEARCH_ROOTS="${REUSE_SEARCH_ROOTS:-outputs/contention}"
TOKENS="${TOKENS:-16 32 64 128}"
MPS_TUNED_PCT="${MPS_TUNED_PCT:-20}"
L40S_GPU_LIST="${L40S_GPU_LIST:-GPU-c6c3c237-f516-2292-5e58-d4070370dcb3 GPU-55606f9c-2f65-5976-f579-1e6aac1ce59e GPU-0b446420-727f-a25a-6249-85432654b226 GPU-d08c1264-b491-f06f-84e4-46dac71753a2}"

mkdir -p "$OUTPUT_ROOT/env" "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/raw" "$OUTPUT_ROOT/aggregate"

nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total --format=csv > "$OUTPUT_ROOT/env/nvidia_smi_gpus.csv"
nvidia-smi > "$OUTPUT_ROOT/env/nvidia_smi_snapshot.txt"
git rev-parse HEAD > "$OUTPUT_ROOT/env/git_head.txt" || true
git status --short > "$OUTPUT_ROOT/env/git_status_short.txt" || true

"$PYTHON" - <<'PY' > "$OUTPUT_ROOT/env/python_env.json"
import json
import torch
import transformers
import numpy

print(json.dumps({
    "python": __import__("sys").version,
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_device_count": torch.cuda.device_count(),
    "transformers": transformers.__version__,
    "numpy": numpy.__version__,
}, indent=2, sort_keys=True))
PY

cat > "$OUTPUT_ROOT/experiment_config.json" <<EOF
{
  "model": "llava_ov_7b",
  "model_path": "$MODEL_PATH",
  "output_root": "$OUTPUT_ROOT",
  "tokens": "$TOKENS",
  "conditions": "rekv_no_concurrent_vit gpu_vit_external_contention gpu_vit_external_mps gpu_vit_external_mps_tuned",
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
  "require_main_vision_evicted": true,
  "mps_tuned_worker_active_thread_percentage": $MPS_TUNED_PCT,
  "gpu_uuid_pinning": "$L40S_GPU_LIST",
  "reuse_search_roots": "$REUSE_SEARCH_ROOTS"
}
EOF

export OUTPUT_ROOT MODEL_PATH REUSE_SEARCH_ROOTS TOKENS MPS_TUNED_PCT L40S_GPU_LIST
"$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

EXTERNAL = {"gpu_vit_external_contention", "gpu_vit_external_mps", "gpu_vit_external_mps_tuned"}
CONDITIONS = [
    ("rekv_no_concurrent_vit", 0, 0),
    ("gpu_vit_external_contention", 0, 0),
    ("gpu_vit_external_mps", 0, 1),
    ("gpu_vit_external_mps_tuned", int(os.environ["MPS_TUNED_PCT"]), 1),
]

out = Path(os.environ["OUTPUT_ROOT"])
model_path = os.environ["MODEL_PATH"]
tokens = [int(x) for x in os.environ["TOKENS"].split()]
gpus = os.environ["L40S_GPU_LIST"].split()
search_roots = [Path(x) for x in os.environ["REUSE_SEARCH_ROOTS"].split(":") if x]


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def to_int(value):
    try:
        return int(value)
    except Exception:
        return None


def to_float(value):
    try:
        return float(value)
    except Exception:
        return None


def boolish(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False


def check_config(config, token, condition, pct):
    errors = []

    def req(field, expected):
        actual = config.get(field)
        if actual != expected:
            errors.append(f"{field}={actual!r} expected {expected!r}")

    def req_int(field, expected):
        actual = to_int(config.get(field))
        if actual != expected:
            errors.append(f"{field}={actual!r} expected {expected!r}")

    def req_float(field, expected):
        actual = to_float(config.get(field))
        if actual is None or abs(actual - expected) > 1e-9:
            errors.append(f"{field}={actual!r} expected {expected!r}")

    req("model", "llava_ov_7b")
    req("model_path", model_path)
    req("frame_source", "synthetic")
    req_float("sample_fps", 10.0)
    req_int("context_frames", 82)
    req_int("encode_chunk_size", 16)
    req_int("vit_batch_size", 16)
    req_float("retrieved_ratio", 0.25)
    req_int("retrieve_size", 21)
    req_int("n_local", 4116)
    req_int("retrieve_chunk_size", 1)
    req_int("max_new_tokens", token)
    req_int("repeats", 15)
    req_int("warmup", 3)
    req_int("response_warmup_repeats", 3)
    req_int("response_warmup_max_new_tokens", 1)
    req("attn_implementation", "sdpa")
    for flag in ("force_decode_tokens", "require_exact_generated_tokens", "evict_main_vision_after_encode", "require_main_vision_evicted"):
        if not boolish(config.get(flag)):
            errors.append(f"{flag} is not true")
    conditions = config.get("conditions")
    if not isinstance(conditions, list) or condition not in conditions:
        errors.append(f"condition {condition!r} missing from conditions={conditions!r}")
    if condition in EXTERNAL:
        req("external_worker_model_type", "llava_onevision")
        req("external_worker_model_path", model_path)
    if condition == "gpu_vit_external_mps_tuned":
        req_int("mps_worker_active_thread_percentage", pct)
    return errors


def complete_candidate(run_dir, token, condition, pct):
    config = read_json(run_dir / "config.json")
    metrics = read_json(run_dir / "metrics.json")
    if not config or not metrics or metrics.get("status") != "ok":
        return False, ["missing config/metrics or status is not ok"]
    errors = check_config(config, token, condition, pct)
    rows = [
        row for row in metrics.get("runs", [])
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
            errors.append(f"repeat {row.get('repeat_index')} generated_tokens_valid is false")
        if not boolish(row.get("main_vision_evicted_ok")):
            errors.append(f"repeat {row.get('repeat_index')} main_vision_evicted_ok is false")
        if condition in EXTERNAL:
            if to_int(row.get("vit_worker_batches") or 0) <= 0:
                errors.append(f"repeat {row.get('repeat_index')} vit_worker_batches={row.get('vit_worker_batches')}")
            if row.get("vit_worker_error"):
                errors.append(f"repeat {row.get('repeat_index')} vit_worker_error={row.get('vit_worker_error')}")
    return not errors, errors


candidates = []
output_root = out.resolve()
for root in search_roots:
    if not root.exists():
        continue
    for metrics_path in root.rglob("metrics.json"):
        run_dir = metrics_path.parent.resolve()
        if output_root in run_dir.parents or run_dir == output_root:
            continue
        candidates.append(run_dir)

reuse_rows = []
jobs = []
job_idx = 0
for token in tokens:
    for condition, pct, use_mps in CONDITIONS:
        found = None
        found_errors = []
        for run_dir in candidates:
            complete, errors = complete_candidate(run_dir, token, condition, pct)
            if complete:
                found = run_dir
                break
            if errors and len(found_errors) < 5:
                found_errors.append({"run_dir": str(run_dir), "errors": errors[:5]})
        if found:
            reuse_rows.append({
                "status": "reuse",
                "token_length": token,
                "condition": condition,
                "mps_worker_active_thread_percentage": pct,
                "reuse_run_dir": str(found),
            })
            continue
        gpu = gpus[job_idx % len(gpus)]
        safe_uuid = gpu.replace("GPU-", "gpu_").replace("-", "_")
        out_dir = out / "raw" / f"tok{token}" / condition / safe_uuid
        jobs.append({
            "job_id": f"job{job_idx:03d}",
            "token_length": token,
            "condition": condition,
            "mps_worker_active_thread_percentage": pct,
            "use_mps": use_mps,
            "gpu_uuid": gpu,
            "output_dir": str(out_dir),
        })
        job_idx += 1

with (out / "reuse_manifest.jsonl").open("w", encoding="utf-8") as f:
    for row in reuse_rows:
        f.write(json.dumps(row, sort_keys=True) + "\n")

with (out / "job_plan.tsv").open("w", encoding="utf-8") as f:
    f.write("job_id\ttoken_length\tcondition\tmps_worker_active_thread_percentage\tuse_mps\tgpu_uuid\toutput_dir\n")
    for row in jobs:
        f.write("\t".join(str(row[k]) for k in ("job_id", "token_length", "condition", "mps_worker_active_thread_percentage", "use_mps", "gpu_uuid", "output_dir")) + "\n")

(out / "plan.json").write_text(json.dumps({"reuse": reuse_rows, "jobs": jobs}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"reuse_count": len(reuse_rows), "job_count": len(jobs), "output_root": str(out)}, indent=2, sort_keys=True))
PY

run_one_job() {
    local job_id="$1"
    local token_length="$2"
    local condition="$3"
    local pct="$4"
    local use_mps="$5"
    local gpu_uuid="$6"
    local output_dir="$7"
    local log_file="$OUTPUT_ROOT/logs/${job_id}_${condition}_tok${token_length}.log"
    mkdir -p "$output_dir"
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job_id" "start" "$gpu_uuid" "$output_dir" >> "$OUTPUT_ROOT/job_status.tsv"

    local common_args=(
        benchmarks/contention/run_rekv_latency_contention.py
        --model llava_ov_7b
        --model-path "$MODEL_PATH"
        --output-dir "$output_dir"
        --conditions "$condition"
        --frame-source synthetic
        --sample-fps 10
        --context-frames 82
        --context-bucket long
        --encode-chunk-size 16
        --vit-batch-size 16
        --n-local 4116
        --retrieve-size 21
        --retrieved-ratio 0.25
        --retrieve-chunk-size 1
        --max-new-tokens "$token_length"
        --warmup 3
        --repeats 15
        --response-warmup-repeats 3
        --response-warmup-max-new-tokens 1
        --force-decode-tokens
        --require-exact-generated-tokens
        --evict-main-vision-after-encode
        --require-main-vision-evicted
        --external-worker-model-type llava_onevision
        --external-worker-model-path "$MODEL_PATH"
        --external-worker-python "$PYTHON"
        --attn-implementation sdpa
        --mps-worker-active-thread-percentage "$pct"
        --gpu-label "$gpu_uuid"
    )

    local rc=0
    if [[ "$use_mps" == "1" ]]; then
        local mps_root="$OUTPUT_ROOT/mps/${job_id}"
        mkdir -p "$mps_root/pipe" "$mps_root/log"
        (
            set +e
            export CUDA_VISIBLE_DEVICES="$gpu_uuid"
            export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
            export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
            nvidia-cuda-mps-control -d
            sleep 2
            "$PYTHON" "${common_args[@]}"
            rc_inner=$?
            echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
            exit "$rc_inner"
        ) > "$log_file" 2>&1 || rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu_uuid" "$PYTHON" "${common_args[@]}" > "$log_file" 2>&1 || rc=$?
    fi

    if [[ "$rc" == "0" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job_id" "ok" "$gpu_uuid" "$output_dir" >> "$OUTPUT_ROOT/job_status.tsv"
    else
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job_id" "failed_rc_${rc}" "$gpu_uuid" "$output_dir" >> "$OUTPUT_ROOT/job_status.tsv"
    fi
    return "$rc"
}

run_gpu_queue() {
    local gpu_uuid="$1"
    local rc=0
    while IFS=$'\t' read -r job_id token_length condition pct use_mps job_gpu output_dir; do
        if [[ "$job_id" == "job_id" || "$job_gpu" != "$gpu_uuid" ]]; then
            continue
        fi
        run_one_job "$job_id" "$token_length" "$condition" "$pct" "$use_mps" "$job_gpu" "$output_dir" || rc=1
    done < "$OUTPUT_ROOT/job_plan.tsv"
    return "$rc"
}

: > "$OUTPUT_ROOT/job_status.tsv"
printf 'time\tjob_id\tstatus\tgpu_uuid\toutput_dir\n' >> "$OUTPUT_ROOT/job_status.tsv"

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

"$PYTHON" benchmarks/contention/eval_rekv_token_sweep.py \
    --root "$OUTPUT_ROOT" \
    --output-dir "$OUTPUT_ROOT/aggregate" \
    --reuse-manifest "$OUTPUT_ROOT/reuse_manifest.jsonl" \
    > "$OUTPUT_ROOT/aggregate/eval.log" 2>&1 || overall_rc=1

echo "$OUTPUT_ROOT" > "$OUTPUT_ROOT/LATEST_OUTPUT_ROOT.txt"
echo "output_root=$OUTPUT_ROOT"
echo "overall_rc=$overall_rc"
exit "$overall_rc"
