#!/usr/bin/env python3
"""External ViT process for ReKV GPU contention and MPS measurements."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaVA-OneVision ViT forwards until stopped.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-type", choices=["llava_onevision", "qwen2_5_vl", "internvl2_5"], default="llava_onevision")
    parser.add_argument("--frame-source", choices=["actual", "synthetic"], default="actual")
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--context-frames", type=int, required=True)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-fps", type=float, default=10.0)
    parser.add_argument("--synthetic-height", type=int, default=384)
    parser.add_argument("--synthetic-width", type=int, default=384)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--go-file", required=True)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--events-file", required=True)
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa", "flash_attention_2"], default=None)
    return parser.parse_args()


def jsonl_append(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_or_make_video(args: argparse.Namespace):
    if args.frame_source == "actual":
        if not args.video_path:
            raise ValueError("--frame-source actual requires --video-path")
        from decord import VideoReader, cpu

        vr = VideoReader(args.video_path, ctx=cpu(0), num_threads=1)
        fps = max(1, round(vr.get_avg_fps()))
        step = max(1, int(fps / args.sample_fps))
        frame_idx = list(range(0, len(vr), step))[: args.context_frames]
        if not frame_idx:
            raise ValueError(f"no frames sampled from {args.video_path}")
        frames = vr.get_batch(frame_idx).asnumpy()
        if len(frames) < args.context_frames:
            pad = np.repeat(frames[-1:], args.context_frames - len(frames), axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        return torch.from_numpy(frames)

    frames = np.zeros((args.context_frames, args.synthetic_height, args.synthetic_width, 3), dtype=np.uint8)
    return torch.from_numpy(frames)


def make_llava_pixel_batches(processor, video: torch.Tensor, batch_size: int, device: torch.device) -> List[Dict[str, torch.Tensor]]:
    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, int(video.shape[0]), batch_size):
        chunk = video[start : min(start + batch_size, int(video.shape[0]))]
        if len(chunk) < batch_size:
            pad_count = batch_size - len(chunk)
            chunk = torch.cat([chunk, chunk[-1:].repeat((pad_count, 1, 1, 1))], dim=0)
        pixel_values = processor.video_processor(chunk, return_tensors="pt").pixel_values_videos
        batches.append(
            {
                "pixel_values": pixel_values.to(device=device, dtype=torch.float16),
                "frame_count": torch.tensor([batch_size], device=device),
            }
        )
    return batches


def make_qwen_pixel_batches(processor, video: torch.Tensor, batch_size: int, device: torch.device) -> List[Dict[str, torch.Tensor]]:
    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, int(video.shape[0]), batch_size):
        chunk = video[start : min(start + batch_size, int(video.shape[0]))]
        if len(chunk) < batch_size:
            pad_count = batch_size - len(chunk)
            chunk = torch.cat([chunk, chunk[-1:].repeat((pad_count, 1, 1, 1))], dim=0)
        video_np = chunk.cpu().numpy()
        encoded = processor(text=["test"], videos=[video_np], return_tensors="pt")
        batches.append(
            {
                "pixel_values_videos": encoded["pixel_values_videos"].to(device=device, dtype=torch.float16),
                "video_grid_thw": encoded["video_grid_thw"].to(device=device),
                "frame_count": torch.tensor([batch_size], device=device),
            }
        )
    return batches


def make_internvl_pixel_batches(video: torch.Tensor, batch_size: int, device: torch.device) -> List[Dict[str, torch.Tensor]]:
    batches: List[Dict[str, torch.Tensor]] = []
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    for start in range(0, int(video.shape[0]), batch_size):
        chunk = video[start : min(start + batch_size, int(video.shape[0]))]
        if len(chunk) < batch_size:
            pad_count = batch_size - len(chunk)
            chunk = torch.cat([chunk, chunk[-1:].repeat((pad_count, 1, 1, 1))], dim=0)
        pixel_values = chunk.permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        pixel_values = F.interpolate(pixel_values, size=(448, 448), mode="bicubic", align_corners=False)
        pixel_values = (pixel_values - mean) / std
        batches.append(
            {
                "pixel_values": pixel_values.to(device=device, dtype=torch.bfloat16),
                "frame_count": torch.tensor([batch_size], device=device),
            }
        )
    return batches


def load_vision_only_model(model_path: str, model_type: str, device: torch.device, attn_implementation: str | None = None):
    if model_type == "qwen2_5_vl":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        load_kwargs = {}
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            **load_kwargs,
        )
        visual = model.visual
        model.model = None
        model.lm_head = None
        model.visual = visual
        visual.to(device=device, dtype=torch.float16).eval()
        return {"type": model_type, "model": model, "visual": visual, "processor": processor, "attn_implementation": attn_implementation}

    if model_type == "internvl2_5":
        from transformers import AutoModel

        load_kwargs = {}
        if attn_implementation == "flash_attention_2":
            load_kwargs["use_flash_attn"] = True
        elif attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        try:
            model = AutoModel.from_pretrained(
                model_path,
                low_cpu_mem_usage=True,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                **load_kwargs,
            )
        except TypeError:
            model = AutoModel.from_pretrained(
                model_path,
                low_cpu_mem_usage=True,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        model.language_model = None
        gc.collect()
        model.vision_model.to(device=device, dtype=torch.bfloat16)
        model.mlp1.to(device=device, dtype=torch.bfloat16)
        model.eval()
        return {"type": model_type, "model": model, "attn_implementation": attn_implementation}

    if model_type != "llava_onevision":
        raise NotImplementedError(f"model_type={model_type} is not implemented yet")

    from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor

    processor = LlavaOnevisionProcessor.from_pretrained(model_path)
    load_kwargs = {}
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        **load_kwargs,
    )

    # Keep only the modules needed for the exact LLaVA-OneVision video feature path.
    model.language_model = None
    if hasattr(model, "lm_head"):
        model.lm_head = None
    gc.collect()

    model.vision_tower.to(device=device, dtype=torch.float16)
    model.multi_modal_projector.to(device=device, dtype=torch.float16)
    model.eval()
    return {"type": model_type, "model": model, "processor": processor, "attn_implementation": attn_implementation}


@torch.inference_mode()
def get_llava_video_features(model, pixel_values_videos: torch.Tensor) -> torch.Tensor:
    batch_size, frames, channels, height, width = pixel_values_videos.shape
    pixel_values_videos = pixel_values_videos.view(batch_size * frames, channels, height, width)
    video_features = model.vision_tower(pixel_values_videos, output_hidden_states=True)
    selected = video_features.hidden_states[model.config.vision_feature_layer]
    if model.config.vision_feature_select_strategy == "default":
        selected = selected[:, 1:]
    elif model.config.vision_feature_select_strategy != "full":
        raise ValueError(f"unknown vision_feature_select_strategy={model.config.vision_feature_select_strategy}")
    projected = model.multi_modal_projector(selected)
    pooled = model.apply_pooling(projected)
    return pooled.reshape(batch_size, frames * pooled.shape[1], -1)


@torch.inference_mode()
def worker_forward(worker_model: Dict[str, Any], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    if worker_model["type"] == "qwen2_5_vl":
        return worker_model["visual"](batch["pixel_values_videos"], grid_thw=batch["video_grid_thw"])
    if worker_model["type"] == "internvl2_5":
        return worker_model["model"].extract_feature(batch["pixel_values"])
    return get_llava_video_features(worker_model["model"], batch["pixel_values"])


def wait_for_go_or_stop(go_file: Path, stop_file: Path) -> bool:
    while True:
        if stop_file.exists():
            return False
        if go_file.exists():
            return True
        time.sleep(0.01)


def main() -> None:
    args = parse_args()
    ready_file = Path(args.ready_file)
    go_file = Path(args.go_file)
    stop_file = Path(args.stop_file)
    events_file = Path(args.events_file)
    events_file.parent.mkdir(parents=True, exist_ok=True)
    for path in (ready_file, go_file, stop_file):
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    start_load = time.perf_counter()
    try:
        worker_model = load_vision_only_model(args.model_path, args.model_type, device, args.attn_implementation)
        video = load_or_make_video(args)
        if args.model_type == "qwen2_5_vl":
            pixel_batches = make_qwen_pixel_batches(worker_model["processor"], video, args.batch_size, device)
        elif args.model_type == "internvl2_5":
            pixel_batches = make_internvl_pixel_batches(video, args.batch_size, device)
        else:
            pixel_batches = make_llava_pixel_batches(worker_model["processor"], video, args.batch_size, device)
        torch.cuda.synchronize()
        load_end = time.perf_counter()
        ready_file.write_text(
            json.dumps(
                {
                    "status": "ready",
                    "device": str(device),
                    "batch_count": len(pixel_batches),
                    "batch_size": args.batch_size,
                    "model_type": args.model_type,
                    "attn_implementation_requested": args.attn_implementation,
                    "cuda_mps_active_thread_percentage": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""),
                    "load_latency_s": load_end - start_load,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        ready_file.write_text(json.dumps({"status": "error", "error": repr(exc)}, sort_keys=True) + "\n", encoding="utf-8")
        raise

    if not wait_for_go_or_stop(go_file, stop_file):
        return

    interval_s = args.batch_size / args.target_fps if args.target_fps > 0 else 0.0
    next_start = time.perf_counter()
    batch_idx = 0
    while not stop_file.exists():
        now = time.perf_counter()
        if interval_s > 0 and now < next_start:
            time.sleep(min(0.01, next_start - now))
            continue

        scheduled_start = next_start
        batch = pixel_batches[batch_idx % len(pixel_batches)]
        batch_idx += 1
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            _ = worker_forward(worker_model, batch)
            ender.record()
            ender.synchronize()
            cuda_ms = starter.elapsed_time(ender)
            torch.cuda.synchronize()
            end = time.perf_counter()
            jsonl_append(
                events_file,
                {
                    "worker_batch_index": batch_idx - 1,
                    "batch_size": int(batch["frame_count"].item()),
                    "scheduled_start_time": scheduled_start,
                    "start_time": start,
                    "end_time": end,
                    "wall_time_s": end - start,
                    "cuda_event_ms": cuda_ms,
                    "cuda_mps_active_thread_percentage": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""),
                    "queue_lag_s": max(0.0, start - scheduled_start),
                    "tensor_shape": {key: list(value.shape) for key, value in batch.items() if hasattr(value, "shape")},
                    "tensor_dtype": {key: str(value.dtype) for key, value in batch.items() if hasattr(value, "dtype")},
                    "tensor_device": {key: str(value.device) for key, value in batch.items() if hasattr(value, "device")},
                },
            )
        except Exception as exc:
            jsonl_append(events_file, {"error": repr(exc), "time": time.perf_counter()})
            raise

        next_start = scheduled_start + interval_s if interval_s > 0 else time.perf_counter()


if __name__ == "__main__":
    main()
