#!/usr/bin/env python3
"""Run ReKV latency/contention measurements without changing core ReKV logic."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.contention.llm_decode_instrumentation import timed_no_retrieval_answering, timed_question_answering
from benchmarks.contention.vit_background_worker import VitBackgroundWorker, VitWorkerResult, make_pixel_batches


MODEL_LOADERS = {
    "llava_ov_0.5b": ("model.llava_onevision_rekv", "load_model", "model_zoo/llava-onevision-qwen2-0.5b-ov-hf", 196),
    "llava_ov_7b": ("model.llava_onevision_rekv", "load_model", "model_zoo/llava-onevision-qwen2-7b-ov-hf", 196),
    "llava_ov_72b": ("model.llava_onevision_rekv", "load_model", "model_zoo/llava-onevision-qwen2-72b-ov-hf", 196),
    "video_llava_7b": ("model.video_llava_rekv", "load_model", "model_zoo/Video-LLaVA-7B-hf", 257),
    "longva_7b": ("model.longva_rekv", "load_model", "model_zoo/LongVA-7B", 144),
}
CONDITIONS = (
    "llm_only_baseline",
    "sequential_rekv",
    "gpu_vit_decode_contention",
    "cpu_vit_or_no_gpu_vit_baseline",
    "rekv_no_concurrent_vit",
    "gpu_vit_external_contention",
    "gpu_vit_external_mps",
    "gpu_vit_external_mps_tuned",
)
EXTERNAL_VIT_CONDITIONS = {"gpu_vit_external_contention", "gpu_vit_external_mps", "gpu_vit_external_mps_tuned"}


def install_logzero_stub() -> None:
    if "logzero" in sys.modules:
        return
    mod = types.ModuleType("logzero")

    class _Logger:
        def info(self, *args, **kwargs):
            print(*args)

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            print(*args, file=sys.stderr)

        def error(self, *args, **kwargs):
            print(*args, file=sys.stderr)

    mod.logger = _Logger()
    mod.loglevel = lambda *_args, **_kwargs: None
    sys.modules["logzero"] = mod


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReKV decode latency contention benchmark")
    parser.add_argument("--model", default="llava_ov_7b", choices=sorted(MODEL_LOADERS))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--conditions", nargs="+", default=["sequential_rekv", "gpu_vit_decode_contention"], choices=CONDITIONS)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--encode-chunk-size", type=int, required=True)
    parser.add_argument("--vit-batch-size", type=int, default=None)
    parser.add_argument("--context-bucket", choices=["short", "medium", "long"], default="short")
    parser.add_argument("--context-frames", type=int, default=None)
    parser.add_argument("--frame-source", choices=["actual", "synthetic"], default="actual")
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--synthetic-height", type=int, default=384)
    parser.add_argument("--synthetic-width", type=int, default=384)
    parser.add_argument("--question", default="Describe the video briefly.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--response-warmup-repeats", type=int, default=0)
    parser.add_argument("--response-warmup-max-new-tokens", type=int, default=1)
    parser.add_argument("--force-decode-tokens", action="store_true")
    parser.add_argument("--require-exact-generated-tokens", action="store_true")
    parser.add_argument("--n-local", type=int, default=15000)
    parser.add_argument("--retrieve-size", type=int, default=64)
    parser.add_argument("--retrieved-ratio", type=float, default=None)
    parser.add_argument("--retrieve-chunk-size", type=int, default=1)
    parser.add_argument("--gpu-label", default=None)
    parser.add_argument("--allow-skip-on-load-failure", action="store_true")
    parser.add_argument("--gpu-stats-interval", type=float, default=0.5)
    parser.add_argument("--external-worker-ready-timeout", type=float, default=600.0)
    parser.add_argument("--external-worker-python", default=None)
    parser.add_argument("--external-worker-model-type", choices=["llava_onevision", "qwen2_5_vl", "internvl2_5"], default="llava_onevision")
    parser.add_argument("--external-worker-model-path", default=None)
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa", "flash_attention_2"], default=None)
    parser.add_argument(
        "--mps-worker-active-thread-percentage",
        type=int,
        default=0,
        help="If positive, set CUDA_MPS_ACTIVE_THREAD_PERCENTAGE only for the separate external ViT worker process.",
    )
    parser.add_argument(
        "--evict-main-vision-after-encode",
        action="store_true",
        help="Move the main model's vision tower/projector to CPU after video KV encoding, before response-phase contention measurement.",
    )
    parser.add_argument(
        "--require-main-vision-evicted",
        action="store_true",
        help="Fail measurement if main-model vision modules still have GPU parameters immediately before response trigger.",
    )
    return parser.parse_args()


def jsonl_append(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def get_gpu_info() -> Dict[str, Any]:
    info = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available() and torch.cuda.device_count():
        info["torch_device_name_0"] = torch.cuda.get_device_name(0)
        try:
            props = torch.cuda.get_device_properties(0)
            info["torch_device_total_memory_bytes"] = props.total_memory
        except Exception as exc:
            info["torch_device_properties_error"] = repr(exc)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        physical = []
        for line in out.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 3:
                physical.append({"index": parts[0], "uuid": parts[1], "name": parts[2]})
        info["nvidia_smi_physical_gpus"] = physical
        visible = info.get("cuda_visible_devices")
        if visible and visible.startswith("GPU-"):
            for item in physical:
                if item["uuid"] == visible:
                    info["visible_physical_index"] = item["index"]
                    info["visible_physical_uuid"] = item["uuid"]
                    info["visible_physical_name"] = item["name"]
                    break
    except Exception as exc:
        info["nvidia_smi_query_error"] = repr(exc)
    return info


class NvidiaSmiSampler:
    def __init__(self, output_path: Path, interval_s: float) -> None:
        self.output_path = output_path
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="nvidia-smi-sampler", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5.0)

    def _run(self) -> None:
        query = "timestamp,index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"
        while not self.stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2.0,
                )
                for line in out.strip().splitlines():
                    parts = [part.strip() for part in line.split(",")]
                    if len(parts) >= 9:
                        jsonl_append(
                            self.output_path,
                            {
                                "sample_time": time.perf_counter(),
                                "timestamp": parts[0],
                                "index": parts[1],
                                "uuid": parts[2],
                                "name": parts[3],
                                "gpu_util_pct": parts[4],
                                "mem_util_pct": parts[5],
                                "memory_used_mib": parts[6],
                                "memory_total_mib": parts[7],
                                "power_w": parts[8],
                            },
                        )
            except Exception as exc:
                jsonl_append(self.output_path, {"sample_time": time.perf_counter(), "error": repr(exc)})
            self.stop_event.wait(self.interval_s)


class ExternalVitProcessWorker:
    """Control a separate ViT process for CUDA context/MPS contention tests."""

    def __init__(
        self,
        args: argparse.Namespace,
        context_frames: int,
        condition: str,
        repeat_kind: str,
        repeat_index: int,
        output_dir: Path,
    ) -> None:
        safe_name = f"{condition}_{repeat_kind}_{repeat_index}"
        self.args = args
        self.ready_file = output_dir / f"{safe_name}.ready.json"
        self.go_file = output_dir / f"{safe_name}.go"
        self.stop_file = output_dir / f"{safe_name}.stop"
        self.events_file = output_dir / f"{safe_name}.vit_events.jsonl"
        self.proc: Optional[subprocess.Popen[str]] = None
        self.context_frames = context_frames
        self.condition = condition
        self.repeat_kind = repeat_kind
        self.repeat_index = repeat_index

    def start(self) -> None:
        for path in (self.ready_file, self.go_file, self.stop_file, self.events_file):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        cmd = [
            self.args.external_worker_python or sys.executable,
            str(REPO_ROOT / "benchmarks/contention/external_vit_worker.py"),
            "--model-path",
            self.args.external_worker_model_path or self.args.model_path or str(REPO_ROOT / MODEL_LOADERS[self.args.model][2]),
            "--model-type",
            self.args.external_worker_model_type,
            "--frame-source",
            self.args.frame_source,
            "--context-frames",
            str(self.context_frames),
            "--sample-fps",
            str(self.args.sample_fps),
            "--batch-size",
            str(self.args.vit_batch_size or self.args.encode_chunk_size),
            "--target-fps",
            str(self.args.sample_fps),
            "--synthetic-height",
            str(self.args.synthetic_height),
            "--synthetic-width",
            str(self.args.synthetic_width),
            "--ready-file",
            str(self.ready_file),
            "--go-file",
            str(self.go_file),
            "--stop-file",
            str(self.stop_file),
            "--events-file",
            str(self.events_file),
        ]
        if self.args.frame_source == "actual":
            cmd.extend(["--video-path", self.args.video_path])
        if self.args.attn_implementation:
            cmd.extend(["--attn-implementation", self.args.attn_implementation])

        env = os.environ.copy()
        if self.condition == "gpu_vit_external_mps_tuned" and int(self.args.mps_worker_active_thread_percentage or 0) > 0:
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(self.args.mps_worker_active_thread_percentage))

        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        deadline = time.perf_counter() + self.args.external_worker_ready_timeout
        while time.perf_counter() < deadline:
            if self.ready_file.exists():
                try:
                    ready = json.loads(self.ready_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise RuntimeError(f"external ViT worker wrote invalid ready file: {exc}") from exc
                if ready.get("status") == "ready":
                    return
                raise RuntimeError(f"external ViT worker failed during setup: {ready}")
            if self.proc.poll() is not None:
                stdout, stderr = self.proc.communicate(timeout=1)
                raise RuntimeError(f"external ViT worker exited before ready: code={self.proc.returncode} stdout={stdout[-1000:]} stderr={stderr[-2000:]}")
            time.sleep(0.1)
        self.stop()
        raise TimeoutError(f"external ViT worker was not ready after {self.args.external_worker_ready_timeout}s")

    def go(self) -> None:
        self.go_file.write_text("go\n", encoding="utf-8")

    def stop(self) -> VitWorkerResult:
        self.stop_file.write_text("stop\n", encoding="utf-8")
        error = None
        if self.proc is not None:
            try:
                stdout, stderr = self.proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                stdout, stderr = self.proc.communicate(timeout=10)
                error = "external ViT worker did not stop cleanly"
            if self.proc.returncode not in (0, None) and error is None:
                error = f"external ViT worker exited with code={self.proc.returncode}; stdout={stdout[-1000:]}; stderr={stderr[-2000:]}"

        events: List[Dict[str, Any]] = []
        if self.events_file.exists():
            with self.events_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        event = json.loads(line)
                        if "error" in event:
                            error = error or event["error"]
                        else:
                            events.append(event)

        result = VitWorkerResult(
            mode=self.condition,
            target_fps=self.args.sample_fps,
            batch_size=self.args.vit_batch_size or self.args.encode_chunk_size,
            events=events,
            error=error,
        )
        return result


def load_model(args: argparse.Namespace):
    install_logzero_stub()
    module_name, loader_name, default_path, _ = MODEL_LOADERS[args.model]
    model_path = args.model_path or str(REPO_ROOT / default_path)
    module = importlib.import_module(module_name)
    loader = getattr(module, loader_name)
    kwargs = {
        "model_path": model_path,
        "n_local": args.n_local,
        "topk": args.retrieve_size,
        "chunk_size": args.retrieve_chunk_size,
    }
    if args.attn_implementation:
        kwargs["attn_implementation"] = args.attn_implementation
    try:
        return loader(**kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        return loader(**kwargs)


def load_or_make_video(args: argparse.Namespace, num_frames: int):
    if args.frame_source == "actual":
        if not args.video_path:
            raise ValueError("--frame-source actual requires --video-path")
        from decord import VideoReader, cpu

        vr = VideoReader(args.video_path, ctx=cpu(0), num_threads=1)
        fps = max(1, round(vr.get_avg_fps()))
        step = max(1, int(fps / args.sample_fps))
        frame_idx = list(range(0, len(vr), step))[:num_frames]
        if not frame_idx:
            raise ValueError(f"no frames sampled from {args.video_path}")
        frames = vr.get_batch(frame_idx).asnumpy()
        if len(frames) < num_frames:
            pad = np.repeat(frames[-1:], num_frames - len(frames), axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        return torch.from_numpy(frames), {"source": "actual", "video_path": args.video_path, "sampled_frames": len(frame_idx), "source_fps": fps, "sample_step": step}

    frames = np.zeros((num_frames, args.synthetic_height, args.synthetic_width, 3), dtype=np.uint8)
    return torch.from_numpy(frames), {"source": "synthetic", "height": args.synthetic_height, "width": args.synthetic_width}


def default_context_frames(args: argparse.Namespace, n_frame_tokens: int) -> int:
    targets = {"short": 4096, "medium": 8192, "long": 16384}
    if args.context_frames is not None:
        return args.context_frames
    return max(1, int(np.ceil(targets[args.context_bucket] / n_frame_tokens)))


MAIN_VISION_MODULE_NAMES = (
    "vision_tower",
    "multi_modal_projector",
    "vision_resampler",
    "mm_projector",
)


def _module_device(module: Any) -> Optional[str]:
    try:
        param = next(module.parameters())
        return str(param.device)
    except StopIteration:
        return None
    except Exception:
        return None


def _module_parameter_bytes(module: Any) -> int:
    total = 0
    try:
        for param in module.parameters(recurse=True):
            total += int(param.numel() * param.element_size())
    except Exception:
        return 0
    return total


def main_vision_residency_summary(model: Any) -> Dict[str, Any]:
    modules = {}
    total_bytes = 0
    gpu_bytes = 0
    for name in MAIN_VISION_MODULE_NAMES:
        module = getattr(model, name, None)
        if module is None:
            continue
        device = _module_device(module)
        param_bytes = _module_parameter_bytes(module)
        total_bytes += param_bytes
        if device and device.startswith("cuda"):
            gpu_bytes += param_bytes
        modules[name] = {
            "device": device,
            "parameter_bytes": param_bytes,
        }
    return {
        "modules": modules,
        "total_parameter_bytes": total_bytes,
        "gpu_parameter_bytes": gpu_bytes,
        "all_on_cpu": bool(modules) and gpu_bytes == 0,
    }


def move_main_vision_modules(model: Any, device: str, dtype: Optional[torch.dtype] = None) -> Dict[str, Any]:
    """Move resident main-model vision modules without changing ReKV cache logic."""

    before = main_vision_residency_summary(model)
    moved = []
    errors = {}
    for name in MAIN_VISION_MODULE_NAMES:
        module = getattr(model, name, None)
        if module is None:
            continue
        try:
            if dtype is not None and device != "cpu":
                module.to(device=device, dtype=dtype)
            else:
                module.to(device=device)
            moved.append(name)
        except Exception as exc:
            errors[name] = repr(exc)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    after = main_vision_residency_summary(model)
    return {
        "target_device": device,
        "moved_modules": moved,
        "errors": errors,
        "before": before,
        "after": after,
    }


def kv_cache_summary(model: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {"available": hasattr(model, "kv_cache"), "layers": 0}
    kv_cache = getattr(model, "kv_cache", None)
    if not kv_cache:
        return result
    result["layers"] = len(kv_cache)
    first = kv_cache[0]
    for attr in ("length", "n_init", "n_local", "block_size", "topk", "chunk_size", "max_cached_block", "pin_memory", "fattn", "load_count", "num_global_block"):
        if hasattr(first, attr):
            value = getattr(first, attr)
            try:
                json.dumps(value)
                result[attr] = value
            except TypeError:
                result[attr] = str(value)
    if hasattr(model, "calc_memory_usage"):
        try:
            result["cpu_kv_memory_bytes"] = model.calc_memory_usage()
        except Exception as exc:
            result["cpu_kv_memory_error"] = repr(exc)
    try:
        result["cached_blocks_layer0"] = sum(len(x) for x in getattr(first, "cached_blocks", []))
        result["global_blocks_layer0"] = sum(len(x) for x in getattr(first, "global_blocks", []))
    except Exception:
        pass
    try:
        result["local_k_tokens_layer0"] = int(first.local_k.size(-2))
        result["global_remainder_tokens_layer0"] = int(first.global_remainder[0].size(-2))
        result["init_tokens_layer0"] = int(first.init_k.size(-2))
        result["offloaded_kv_tokens_layer0"] = int(first.num_global_block * first.block_size)
        result["gpu_cached_global_kv_tokens_layer0"] = int(sum(len(x) for x in getattr(first, "cached_blocks", [])) * first.block_size)
        result["actual_cached_kv_tokens_layer0"] = int(result["local_k_tokens_layer0"] + result["gpu_cached_global_kv_tokens_layer0"])
        bytes_per_elem = first.local_k.element_size()
        result["kv_bytes_per_token_per_layer"] = int(2 * first.unit_size_kv * first.dim_head * bytes_per_elem)
        result["kv_bytes_per_token_all_layers"] = int(result["layers"] * result["kv_bytes_per_token_per_layer"])
    except Exception as exc:
        result["kv_token_accounting_error"] = repr(exc)
    return result


def input_text_for_model(model: Any, question: str) -> Dict[str, str]:
    return {"question": question, "prompt": model.get_prompt(question)}


def frame_kv_accounting(
    args: argparse.Namespace,
    model: Any,
    video: torch.Tensor,
    qa_summary: Dict[str, Any],
    pre_response_kv: Dict[str, Any],
) -> Dict[str, Any]:
    visual_tokens_per_frame = int(getattr(model, "n_frame_tokens", MODEL_LOADERS[args.model][3]))
    num_frames = int(video.shape[0])
    visual_kv_tokens = num_frames * visual_tokens_per_frame
    special_tokens = pre_response_kv.get("init_tokens_layer0")
    if special_tokens is None:
        special_tokens = pre_response_kv.get("n_init", 0)
    text_tokens = qa_summary.get("prompt_tokens")
    total_prefill_tokens = visual_kv_tokens + int(text_tokens or 0) + int(special_tokens or 0)
    kv_bytes_per_token = qa_summary.get("kv_bytes_per_token_estimate") or pre_response_kv.get("kv_bytes_per_token_all_layers")
    actual_reloaded_kv_tokens = qa_summary.get("actual_reloaded_kv_tokens")
    actual_cpu_loaded_kv_tokens = qa_summary.get("actual_cpu_loaded_kv_tokens")
    return {
        "visual_tokens_per_frame": visual_tokens_per_frame,
        "num_frames": num_frames,
        "visual_kv_tokens": visual_kv_tokens,
        "text_tokens": text_tokens,
        "question_tokens": qa_summary.get("question_tokens"),
        "special_tokens": special_tokens,
        "total_prefill_tokens": total_prefill_tokens,
        "actual_cached_kv_tokens": pre_response_kv.get("actual_cached_kv_tokens_layer0"),
        "actual_local_kv_tokens": pre_response_kv.get("local_k_tokens_layer0"),
        "actual_gpu_cached_global_kv_tokens": pre_response_kv.get("gpu_cached_global_kv_tokens_layer0"),
        "actual_offloaded_kv_tokens": pre_response_kv.get("offloaded_kv_tokens_layer0"),
        "actual_reloaded_kv_tokens": actual_reloaded_kv_tokens,
        "actual_cpu_loaded_kv_tokens": actual_cpu_loaded_kv_tokens,
        "actual_reloaded_kv_ratio": qa_summary.get("actual_reloaded_kv_ratio"),
        "kv_bytes_per_token": kv_bytes_per_token,
        "estimated_total_kv_bytes": int(total_prefill_tokens * kv_bytes_per_token) if kv_bytes_per_token else None,
        "estimated_reloaded_kv_bytes": int(actual_reloaded_kv_tokens * kv_bytes_per_token) if kv_bytes_per_token and actual_reloaded_kv_tokens is not None else None,
        "estimated_cpu_loaded_kv_bytes": int(actual_cpu_loaded_kv_tokens * kv_bytes_per_token) if kv_bytes_per_token and actual_cpu_loaded_kv_tokens is not None else None,
    }


def run_one_measurement(
    args: argparse.Namespace,
    model: Any,
    video: torch.Tensor,
    pixel_batches: List[torch.Tensor],
    condition: str,
    repeat_kind: str,
    repeat_index: int,
    output_dir: Path,
) -> Dict[str, Any]:
    tokens_path = output_dir / "tokens.jsonl"
    events_path = output_dir / "events.jsonl"

    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    row_base = {
        "model": args.model,
        "gpu": args.gpu_label,
        "condition": condition,
        "repeat_kind": repeat_kind,
        "repeat_index": repeat_index,
        "encode_chunk_size": args.encode_chunk_size,
        "vit_batch_size": args.vit_batch_size or args.encode_chunk_size,
        "sample_fps": args.sample_fps,
        "context_bucket": args.context_bucket,
        "context_frames": int(video.shape[0]),
        "max_new_tokens": args.max_new_tokens,
        "required_generated_tokens": args.max_new_tokens,
        "force_decode_tokens": args.force_decode_tokens,
        "require_exact_generated_tokens": args.require_exact_generated_tokens,
        "n_local": args.n_local,
        "retrieve_size": args.retrieve_size,
        "retrieved_ratio": args.retrieved_ratio,
        "retrieve_chunk_size": args.retrieve_chunk_size,
        "attn_implementation": args.attn_implementation,
        "evict_main_vision_after_encode": args.evict_main_vision_after_encode,
        "require_main_vision_evicted": args.require_main_vision_evicted,
        "mps_worker_active_thread_percentage": args.mps_worker_active_thread_percentage if condition == "gpu_vit_external_mps_tuned" else 0,
        "external_worker_model_type": args.external_worker_model_type if condition in EXTERNAL_VIT_CONDITIONS else "none",
        "external_worker_model_path": args.external_worker_model_path if condition in EXTERNAL_VIT_CONDITIONS else None,
    }

    request_setup_start = time.perf_counter()
    jsonl_append(events_path, row_base | {"event": "request_setup_start", "time": request_setup_start})

    model.clear_cache()
    t0 = time.perf_counter()
    model.encode_init_prompt()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    jsonl_append(events_path, row_base | {"event": "encode_init_prompt", "start_time": t0, "end_time": t1, "latency_s": t1 - t0})

    video_encode_latency = None
    main_vision_restore_info = None
    main_vision_evict_info = None
    if condition != "llm_only_baseline":
        if args.evict_main_vision_after_encode:
            main_vision_restore_info = move_main_vision_modules(model, device=str(model.device), dtype=getattr(model, "dtype", None))
            jsonl_append(events_path, row_base | {"event": "main_vision_restore_before_encode", "info": main_vision_restore_info, "time": time.perf_counter()})
        t0 = time.perf_counter()
        model.encode_video(video, encode_chunk_size=args.encode_chunk_size)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        video_encode_latency = t1 - t0
        jsonl_append(events_path, row_base | {"event": "video_encode", "start_time": t0, "end_time": t1, "latency_s": video_encode_latency})
        if args.evict_main_vision_after_encode:
            main_vision_evict_info = move_main_vision_modules(model, device="cpu")
            jsonl_append(events_path, row_base | {"event": "main_vision_evict_after_encode", "info": main_vision_evict_info, "time": time.perf_counter()})
    main_vision_pre_response = main_vision_residency_summary(model)
    main_vision_evicted_ok = int(main_vision_pre_response.get("gpu_parameter_bytes") or 0) == 0
    if args.require_main_vision_evicted and condition != "llm_only_baseline" and not main_vision_evicted_ok:
        raise RuntimeError(
            "main vision modules are still resident on GPU before response: "
            f"{main_vision_pre_response}"
        )
    pre_response_kv = kv_cache_summary(model)
    jsonl_append(events_path, row_base | {"event": "pre_response_kv_cache_summary", "kv_cache_summary": pre_response_kv, "time": time.perf_counter()})

    external_worker = None
    if condition in EXTERNAL_VIT_CONDITIONS:
        external_worker = ExternalVitProcessWorker(
            args=args,
            context_frames=int(video.shape[0]),
            condition=condition,
            repeat_kind=repeat_kind,
            repeat_index=repeat_index,
            output_dir=output_dir,
        )
        external_worker.start()
        jsonl_append(events_path, row_base | {"event": "external_vit_worker_ready", "time": time.perf_counter()})

    worker = None
    worker_result = None
    if condition == "gpu_vit_decode_contention":
        worker = VitBackgroundWorker(
            model=model,
            pixel_batches=pixel_batches,
            batch_size=args.vit_batch_size or args.encode_chunk_size,
            target_fps=args.sample_fps,
            mode=f"{args.frame_source}_preprocessed",
        )
        worker.start()
        jsonl_append(events_path, row_base | {"event": "vit_worker_ready", "time": time.perf_counter()})
    elif external_worker is not None:
        external_worker.go()
        jsonl_append(events_path, row_base | {"event": "external_vit_worker_go", "time": time.perf_counter()})

    trigger_start = time.perf_counter()
    jsonl_append(events_path, row_base | {"event": "trigger_start", "time": trigger_start})

    qa_func = timed_no_retrieval_answering if condition == "llm_only_baseline" else timed_question_answering
    try:
        qa = qa_func(
            model,
            input_text_for_model(model, args.question),
            max_new_tokens=args.max_new_tokens,
            request_start_time=trigger_start,
            stop_on_eos=not args.force_decode_tokens,
        )
    finally:
        if worker is not None:
            worker_result = worker.stop()
        elif external_worker is not None:
            worker_result = external_worker.stop()

    if worker_result is not None:
        for event in worker_result.events:
            jsonl_append(events_path, row_base | {"event": "vit_worker_forward", **event})
        if worker_result.error:
            jsonl_append(events_path, row_base | {"event": "vit_worker_error", "error": worker_result.error})

    for token_event in qa["token_events"]:
        jsonl_append(tokens_path, row_base | token_event)

    end = time.perf_counter()
    gpu_memory = {}
    if torch.cuda.is_available():
        gpu_memory = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "allocated_bytes_end": torch.cuda.memory_allocated(),
            "reserved_bytes_end": torch.cuda.memory_reserved(),
        }

    kv_accounting = frame_kv_accounting(args, model, video, qa["summary"], pre_response_kv)
    generated_tokens = int(qa["summary"].get("generated_tokens") or 0)
    generated_tokens_valid = generated_tokens == int(args.max_new_tokens)
    if args.require_exact_generated_tokens and repeat_kind == "measure" and not generated_tokens_valid:
        raise RuntimeError(
            f"generated token count mismatch: generated={generated_tokens} required={args.max_new_tokens} "
            f"condition={condition} repeat={repeat_index}"
        )

    metric = row_base | qa["summary"] | kv_accounting | {
        "request_setup_start_time": request_setup_start,
        "trigger_start_time": trigger_start,
        "request_end_time": end,
        "setup_latency_s": trigger_start - request_setup_start,
        "video_encode_latency_s": video_encode_latency,
        "pred_text": qa["text"],
        "pre_response_kv_cache_summary": pre_response_kv,
        "kv_cache_summary": kv_cache_summary(model),
        "gpu_memory": gpu_memory,
        "main_vision_residency_pre_response": main_vision_pre_response,
        "main_vision_restore_info": main_vision_restore_info,
        "main_vision_evict_info": main_vision_evict_info,
        "main_vision_evicted_ok": main_vision_evicted_ok,
        "main_vision_gpu_parameter_bytes_pre_response": main_vision_pre_response.get("gpu_parameter_bytes"),
        "generated_tokens_valid": generated_tokens_valid,
        "vit_worker_batches": len(worker_result.events) if worker_result else 0,
        "vit_worker_error": worker_result.error if worker_result else None,
        "vit_achieved_fps": worker_result.achieved_fps if worker_result else None,
        "vit_forward_time_mean_s": statistics.mean([e["wall_time_s"] for e in worker_result.events]) if worker_result and worker_result.events else None,
        "vit_forward_time_p95_s": sorted([e["wall_time_s"] for e in worker_result.events])[max(0, round(0.95 * (len(worker_result.events) - 1)))] if worker_result and worker_result.events else None,
    }
    jsonl_append(events_path, row_base | {"event": "request_end", "time": end, "trigger_latency_s": end - trigger_start, "setup_latency_s": trigger_start - request_setup_start})
    return metric


def write_skipped(output_dir: Path, args: argparse.Namespace, reason: str, stage: str, error: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"gpu_info": get_gpu_info(), "status": "skipped", "skip_stage": stage, "skip_reason": reason, "skip_error": error}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    skipped = {
        "model": args.model,
        "gpu": args.gpu_label,
        "conditions": args.conditions,
        "evict_main_vision_after_encode": args.evict_main_vision_after_encode,
        "require_main_vision_evicted": args.require_main_vision_evicted,
        "max_new_tokens": args.max_new_tokens,
        "response_warmup_repeats": args.response_warmup_repeats,
        "response_warmup_max_new_tokens": args.response_warmup_max_new_tokens,
        "force_decode_tokens": args.force_decode_tokens,
        "require_exact_generated_tokens": args.require_exact_generated_tokens,
        "mps_worker_active_thread_percentage": args.mps_worker_active_thread_percentage,
        "attn_implementation": args.attn_implementation,
        "encode_chunk_size": args.encode_chunk_size,
        "vit_batch_size": args.vit_batch_size or args.encode_chunk_size,
        "context_bucket": args.context_bucket,
        "context_frames": args.context_frames,
        "retrieved_ratio": args.retrieved_ratio,
        "status": "skipped",
        "skip_stage": stage,
        "skip_reason": reason,
        "skip_error": error,
    }
    (output_dir / "metrics.json").write_text(json.dumps({"runs": [skipped]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "report.txt").write_text(f"SKIPPED\nstage={stage}\nreason={reason}\nerror={error}\n", encoding="utf-8")


def write_failed(output_dir: Path, args: argparse.Namespace, stage: str, error: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    failed = {
        "model": args.model,
        "gpu": args.gpu_label,
        "conditions": args.conditions,
        "evict_main_vision_after_encode": args.evict_main_vision_after_encode,
        "require_main_vision_evicted": args.require_main_vision_evicted,
        "max_new_tokens": args.max_new_tokens,
        "response_warmup_repeats": args.response_warmup_repeats,
        "response_warmup_max_new_tokens": args.response_warmup_max_new_tokens,
        "force_decode_tokens": args.force_decode_tokens,
        "require_exact_generated_tokens": args.require_exact_generated_tokens,
        "mps_worker_active_thread_percentage": args.mps_worker_active_thread_percentage,
        "attn_implementation": args.attn_implementation,
        "encode_chunk_size": args.encode_chunk_size,
        "vit_batch_size": args.vit_batch_size or args.encode_chunk_size,
        "context_bucket": args.context_bucket,
        "context_frames": args.context_frames,
        "retrieved_ratio": args.retrieved_ratio,
        "status": "failed",
        "failure_stage": stage,
        "failure_error": error,
    }
    (output_dir / "metrics.json").write_text(json.dumps({"status": "failed", "runs": [failed]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "report.txt").write_text(f"FAILED\nstage={stage}\nerror={error}\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.vit_batch_size = args.vit_batch_size or args.encode_chunk_size
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(2024)
    np.random.seed(2024)
    torch.manual_seed(2024)

    config = vars(args) | {"gpu_info": get_gpu_info(), "created_at": time.strftime("%Y%m%d_%H%M%S")}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    try:
        load_start = time.perf_counter()
        model, _processor = load_model(args)
        torch.cuda.synchronize()
        load_end = time.perf_counter()
    except Exception as exc:
        if args.allow_skip_on_load_failure:
            write_skipped(output_dir, args, "model load failed in current environment", "load_model", repr(exc))
            print(json.dumps({"status": "skipped", "output_dir": str(output_dir), "error": repr(exc)}, indent=2))
            return
        raise

    n_frame_tokens = int(getattr(model, "n_frame_tokens", MODEL_LOADERS[args.model][3]))
    context_frames = default_context_frames(args, n_frame_tokens)
    video, video_info = load_or_make_video(args, context_frames)
    pixel_batches = make_pixel_batches(model, video, args.vit_batch_size)

    sampler = NvidiaSmiSampler(output_dir / "gpu_stats.jsonl", args.gpu_stats_interval)
    sampler.start()
    runs: List[Dict[str, Any]] = []
    try:
        try:
            for condition in args.conditions:
                if args.response_warmup_repeats > 0:
                    response_warmup_args = argparse.Namespace(**vars(args))
                    response_warmup_args.max_new_tokens = args.response_warmup_max_new_tokens
                    for warmup_idx in range(args.response_warmup_repeats):
                        runs.append(run_one_measurement(response_warmup_args, model, video, pixel_batches, condition, "response_warmup", warmup_idx, output_dir))
                for warmup_idx in range(args.warmup):
                    runs.append(run_one_measurement(args, model, video, pixel_batches, condition, "warmup", warmup_idx, output_dir))
                for repeat_idx in range(args.repeats):
                    runs.append(run_one_measurement(args, model, video, pixel_batches, condition, "measure", repeat_idx, output_dir))
        except Exception as exc:
            write_failed(output_dir, args, "measurement", repr(exc))
            print(json.dumps({"status": "failed", "output_dir": str(output_dir), "error": repr(exc)}, indent=2))
            return
    finally:
        sampler.stop()
        try:
            model.clear_cache()
        except Exception:
            pass

    measured = [row for row in runs if row["repeat_kind"] == "measure"]
    result = {
        "status": "ok",
        "model_load_time_s": load_end - load_start,
        "video_info": video_info,
        "n_frame_tokens": n_frame_tokens,
        "runs": runs,
        "aggregate": aggregate_runs(measured),
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_summary_csv(output_dir / "summary.csv", measured)
    write_report(output_dir / "report.txt", result)
    print(json.dumps({"status": "ok", "output_dir": str(output_dir), "measured_runs": len(measured)}, indent=2))


def aggregate_runs(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        key = "|".join(str(row.get(k)) for k in ("condition", "context_bucket", "encode_chunk_size", "vit_batch_size"))
        grouped.setdefault(key, []).append(row)
    out = {}
    for key, values in grouped.items():
        metrics = {}
        for metric_name in (
            "ttft_request_s",
            "ttft_decode_s",
            "trigger_to_first_token_s",
            "total_response_latency_s",
            "trigger_to_last_token_s",
            "decode_latency_s",
            "retrieval_latency_s",
            "pre_first_token_overhead_s",
            "prompt_prefill_first_token_latency_s",
            "post_first_decode_latency_s",
            "itl_mean_s",
            "itl_p95_s",
            "itl_p99_s",
            "tpot_s",
            "tps",
            "vit_achieved_fps",
            "vit_forward_time_mean_s",
            "actual_reloaded_kv_ratio",
            "retrieval_reload_cuda_ms_sum_layers",
            "retrieval_reload_wall_s_sum_layers",
            "retrieval_cpu_loaded_bytes_sum_layers",
        ):
            nums = [row[metric_name] for row in values if row.get(metric_name) is not None]
            metrics[metric_name] = statistics.mean(nums) if nums else None
        metrics["count"] = len(values)
        out[key] = metrics
    return out


def write_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "model", "gpu", "condition", "external_worker_model_type", "external_worker_model_path",
        "evict_main_vision_after_encode", "require_main_vision_evicted", "main_vision_evicted_ok",
        "main_vision_gpu_parameter_bytes_pre_response",
        "max_new_tokens", "required_generated_tokens", "force_decode_tokens",
        "require_exact_generated_tokens", "generated_tokens_valid",
        "mps_worker_active_thread_percentage", "attn_implementation",
        "context_bucket", "context_frames", "encode_chunk_size", "vit_batch_size",
        "sample_fps", "n_local", "retrieve_size", "retrieved_ratio", "retrieve_chunk_size",
        "visual_tokens_per_frame", "num_frames", "visual_kv_tokens", "text_tokens", "question_tokens",
        "special_tokens", "total_prefill_tokens", "actual_cached_kv_tokens", "actual_offloaded_kv_tokens",
        "actual_reloaded_kv_tokens", "actual_cpu_loaded_kv_tokens", "actual_reloaded_kv_ratio",
        "kv_bytes_per_token", "estimated_total_kv_bytes", "estimated_reloaded_kv_bytes",
        "estimated_cpu_loaded_kv_bytes", "generated_tokens", "ttft_request_s", "ttft_decode_s", "total_response_latency_s",
        "trigger_to_first_token_s", "trigger_to_last_token_s", "decode_latency_s", "retrieval_latency_s",
        "retrieval_reload_cuda_ms_sum_layers", "retrieval_reload_wall_s_sum_layers",
        "retrieval_cpu_loaded_bytes_sum_layers", "retrieval_retrieved_bytes_sum_layers",
        "pre_first_token_overhead_s", "prompt_prefill_first_token_latency_s", "post_first_decode_latency_s",
        "itl_mean_s", "itl_p95_s", "itl_p99_s", "tpot_s", "tps", "setup_latency_s", "video_encode_latency_s",
        "vit_worker_batches", "vit_achieved_fps", "vit_forward_time_mean_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, result: Dict[str, Any]) -> None:
    lines = [
        "ReKV contention benchmark report",
        f"status: {result['status']}",
        f"model_load_time_s: {result.get('model_load_time_s')}",
        f"n_frame_tokens: {result.get('n_frame_tokens')}",
        "",
        "Aggregate:",
    ]
    lines.append(json.dumps(result.get("aggregate", {}), indent=2, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
