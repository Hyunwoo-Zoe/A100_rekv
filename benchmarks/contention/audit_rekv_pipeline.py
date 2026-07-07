#!/usr/bin/env python3
"""Audit ReKV vision/KV pipeline settings for contention experiments.

This script is intentionally read-mostly. It does not change ReKV cache policy,
retrieval, prompts, or model code. Runtime probing is best-effort and records a
skipped/failed reason when the active environment cannot load a model.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
import platform
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_SPECS = {
    "llava_ov_0.5b": {
        "module": "model.llava_onevision_rekv",
        "class_name": "LlavaOneVision_ReKV",
        "model_path": "model_zoo/llava-onevision-qwen2-0.5b-ov-hf",
        "loader": "load_model",
    },
    "llava_ov_7b": {
        "module": "model.llava_onevision_rekv",
        "class_name": "LlavaOneVision_ReKV",
        "model_path": "model_zoo/llava-onevision-qwen2-7b-ov-hf",
        "loader": "load_model",
    },
    "llava_ov_72b": {
        "module": "model.llava_onevision_rekv",
        "class_name": "LlavaOneVision_ReKV",
        "model_path": "model_zoo/llava-onevision-qwen2-72b-ov-hf",
        "loader": "load_model",
    },
    "video_llava_7b": {
        "module": "model.video_llava_rekv",
        "class_name": "VideoLlava_ReKV",
        "model_path": "model_zoo/Video-LLaVA-7B-hf",
        "loader": "load_model",
    },
    "longva_7b": {
        "module": "model.longva_rekv",
        "class_name": "LongVA_ReKV",
        "model_path": "model_zoo/LongVA-7B",
        "loader": "load_model",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit ReKV model/ViT/KV settings.")
    parser.add_argument("--model", default="llava_ov_7b", choices=sorted(MODEL_SPECS))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--runtime-probe", action="store_true")
    parser.add_argument("--no-runtime-probe", action="store_true")
    parser.add_argument("--probe-frames", type=int, default=None)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--n-local", type=int, default=15000)
    parser.add_argument("--retrieve-size", type=int, default=64)
    parser.add_argument("--retrieve-chunk-size", type=int, default=1)
    return parser.parse_args()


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


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_model_path(model: str, explicit_path: Optional[str]) -> Path:
    if explicit_path:
        return Path(explicit_path)
    return REPO_ROOT / MODEL_SPECS[model]["model_path"]


def _get_function_node(module_path: Path, func_name: str, class_name: Optional[str] = None):
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    if class_name is None:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return node
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == func_name:
                    return item
    return None


def _literal_default(fn_node: ast.FunctionDef, arg_name: str):
    args = fn_node.args.args
    defaults = fn_node.args.defaults
    offset = len(args) - len(defaults)
    for idx, arg in enumerate(args):
        if arg.arg != arg_name:
            continue
        default_idx = idx - offset
        if default_idx < 0:
            return None
        try:
            return ast.literal_eval(defaults[default_idx])
        except Exception:
            return None
    return None


def _assigned_constant(fn_node: ast.FunctionDef, name: str):
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    try:
                        return ast.literal_eval(node.value)
                    except Exception:
                        return None
    return None


def static_code_audit(model: str, model_path: Path) -> Dict[str, Any]:
    spec = MODEL_SPECS[model]
    module_rel = Path(*spec["module"].split(".")).with_suffix(".py")
    module_path = REPO_ROOT / module_rel
    abstract_path = REPO_ROOT / "model" / "abstract_rekv.py"
    base_path = REPO_ROOT / "video_qa" / "base.py"

    load_fn = _get_function_node(module_path, "load_model")
    class_encode = _get_function_node(module_path, "encode_video", spec["class_name"])
    abstract_encode = _get_function_node(abstract_path, "encode_video", "Abstract_ReKV")
    base_load_video = _get_function_node(base_path, "load_video", "BaseVQA")
    base_work = _get_function_node(base_path, "work")

    class_default_chunk = _literal_default(class_encode, "encode_chunk_size") if class_encode else None
    abstract_default_chunk = _literal_default(abstract_encode, "encode_chunk_size") if abstract_encode else None
    effective_chunk = class_default_chunk if class_default_chunk is not None else abstract_default_chunk

    config = read_json(model_path / "config.json") or {}
    preprocessor = read_json(model_path / "preprocessor_config.json") or {}

    return {
        "repo_root": str(REPO_ROOT),
        "model": model,
        "model_module": spec["module"],
        "model_class": spec["class_name"],
        "model_path": str(model_path),
        "model_path_exists": model_path.exists(),
        "module_path": str(module_path),
        "n_frame_tokens_code": _assigned_constant(load_fn, "n_frame_tokens") if load_fn else None,
        "encode_chunk_size_default_class": class_default_chunk,
        "encode_chunk_size_default_abstract": abstract_default_chunk,
        "encode_chunk_size_default_effective": effective_chunk,
        "base_sample_fps_default": _literal_default(base_work, "sample_fps") if base_work else None,
        "load_video_sampling_rule": "frame_idx = range(0, len(video), int(round(avg_fps) / sample_fps))",
        "base_load_video_function_found": base_load_video is not None,
        "vision_tower_from_config": config.get("mm_vision_tower") or config.get("vision_tower"),
        "vision_config": config.get("vision_config"),
        "image_processor_type": preprocessor.get("image_processor_type"),
        "preprocessor_size": preprocessor.get("size"),
        "vision_select_layer": config.get("mm_vision_select_layer") or config.get("vision_feature_layer"),
        "vision_select_feature": config.get("mm_vision_select_feature") or config.get("vision_feature_select_strategy"),
        "mm_hidden_size": config.get("mm_hidden_size"),
        "mm_projector_type": config.get("mm_projector_type"),
        "config_architectures": config.get("architectures"),
        "config_model_type": config.get("model_type"),
        "kv_offload_static_config": {
            "patch_hf_used": True,
            "fattn": True,
            "block_size": _assigned_constant(load_fn, "n_frame_tokens") if load_fn else None,
            "topk_from_cli": True,
            "chunk_size_from_cli": True,
            "max_cached_block": 128,
            "pin_memory": True,
            "exc_block_size": _assigned_constant(load_fn, "n_frame_tokens") if load_fn else None,
        },
        "kv_transfer_audit": {
            "explicit_layer_head_page_scheduler": False,
            "scheduling_note": "No separate layer/head/page transfer scheduler was found. ReKV calls ContextManager independently per decoder layer; each layer retrieves selected frame-sized blocks through MemoryUnit.load().",
            "offload_unit": "MemoryUnit per batch item, per decoder layer, per block",
            "block_semantics": "For LLaVA-OneVision, block_size equals n_frame_tokens, so one block corresponds to one encoded video frame.",
            "selection_unit": "block-level top-k/chunked retrieval over representative block keys",
            "cache_policy": "per-layer GPU cached_blocks LRU with max_cached_block",
        },
    }


def env_audit() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        result.update(
            {
                "torch_version": torch.__version__,
                "torch_cuda_available": torch.cuda.is_available(),
                "torch_cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "torch_cuda_device_name_0": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() else None,
            }
        )
    except Exception as exc:
        result["torch_import_error"] = repr(exc)
    try:
        import transformers

        result["transformers_version"] = transformers.__version__
        class_status = {}
        for name in (
            "LlavaOnevisionProcessor",
            "LlavaOnevisionForConditionalGeneration",
            "VideoLlavaProcessor",
            "VideoLlavaForConditionalGeneration",
        ):
            class_status[name] = hasattr(transformers, name)
        result["transformers_class_status"] = class_status
    except Exception as exc:
        result["transformers_import_error"] = repr(exc)
    return result


def count_parameters(module: Any) -> int:
    return sum(param.numel() for param in module.parameters())


def find_vision_module(model: Any) -> Optional[Any]:
    for attr in ("vision_tower",):
        if hasattr(model, attr):
            return getattr(model, attr)
    if hasattr(model, "get_vision_tower"):
        return model.get_vision_tower()
    if hasattr(model, "get_model") and hasattr(model.get_model(), "get_vision_tower"):
        return model.get_model().get_vision_tower()
    return None


def module_dtype(module: Any) -> Optional[str]:
    try:
        return str(next(module.parameters()).dtype)
    except StopIteration:
        return None
    except Exception as exc:
        return f"unavailable: {exc!r}"


def runtime_probe(args: argparse.Namespace, model_path: Path, static: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {"attempted": True, "status": "unknown"}
    install_logzero_stub()
    sys.path.insert(0, str(REPO_ROOT))

    try:
        import numpy as np
        import torch
    except Exception as exc:
        result.update({"status": "failed", "stage": "import_runtime_dependencies", "error": repr(exc)})
        return result

    if not torch.cuda.is_available():
        result.update({"status": "skipped", "stage": "cuda_check", "reason": "CUDA is not available"})
        return result

    try:
        module = importlib.import_module(MODEL_SPECS[args.model]["module"])
        load_func = getattr(module, MODEL_SPECS[args.model]["loader"])
    except Exception as exc:
        result.update({"status": "failed", "stage": "import_model_loader", "error": repr(exc)})
        return result

    try:
        torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        model, processor = load_func(
            model_path=str(model_path),
            n_local=args.n_local,
            topk=args.retrieve_size,
            chunk_size=args.retrieve_chunk_size,
        )
        torch.cuda.synchronize()
        load_time_s = time.perf_counter() - load_start
    except Exception as exc:
        result.update({"status": "failed", "stage": "load_model", "error": repr(exc)})
        return result

    result.update(
        {
            "status": "loaded",
            "load_time_s": load_time_s,
            "post_load_allocated_bytes": torch.cuda.memory_allocated(),
            "post_load_reserved_bytes": torch.cuda.memory_reserved(),
            "post_load_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "post_load_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    )

    vision = find_vision_module(model)
    if vision is not None:
        result["vision_module_class"] = vision.__class__.__name__
        result["vision_parameter_count"] = count_parameters(vision)
        result["vision_dtype"] = module_dtype(vision)
        result["vision_device"] = str(getattr(vision, "device", "unknown"))
        result["vision_name"] = str(getattr(vision, "vision_tower_name", static.get("vision_tower_from_config")))

    encode_chunk_size = static.get("encode_chunk_size_default_effective") or 1
    probe_frames = args.probe_frames or int(encode_chunk_size)
    probe_frames = max(1, min(probe_frames, int(encode_chunk_size)))
    size = static.get("preprocessor_size") or {"height": 384, "width": 384}
    height = int(size.get("height") or size.get("shortest_edge") or 384)
    width = int(size.get("width") or size.get("shortest_edge") or 384)
    dummy = np.zeros((probe_frames, height, width, 3), dtype=np.uint8)

    try:
        model.clear_cache()
        model.encode_init_prompt()
        shapes = {}
        original_get = model._get_video_features

        def wrapped(pixel_values_videos):
            shapes["pixel_values_videos"] = list(pixel_values_videos.shape)
            shapes["pixel_values_videos_dtype"] = str(pixel_values_videos.dtype)
            shapes["pixel_values_videos_device"] = str(pixel_values_videos.device)
            output = original_get(pixel_values_videos)
            shapes["video_features"] = list(output.shape)
            shapes["video_features_dtype"] = str(output.dtype)
            shapes["video_features_device"] = str(output.device)
            return output

        model._get_video_features = wrapped
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.encode_video(torch.from_numpy(dummy), encode_chunk_size=probe_frames)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        result.update(
            {
                "probe_status": "ok",
                "probe_frames": probe_frames,
                "probe_encode_chunk_size": probe_frames,
                "runtime_shapes": shapes,
                "runtime_frame_tokens": int(shapes["video_features"][1] / probe_frames) if shapes.get("video_features") else None,
                "probe_encode_time_s": t1 - t0,
                "probe_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "probe_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        )
    except Exception as exc:
        result.update({"probe_status": "failed", "probe_stage": "encode_probe", "probe_error": repr(exc)})
    finally:
        try:
            model.clear_cache()
        except Exception:
            pass
        del model
        torch.cuda.empty_cache()
    return result


def write_report(audit: Dict[str, Any], output_dir: Path) -> None:
    static = audit["static"]
    runtime = audit["runtime"]
    lines = [
        "# ReKV Pipeline Audit",
        "",
        f"- model: `{static['model']}`",
        f"- model_path: `{static['model_path']}`",
        f"- model_path_exists: `{static['model_path_exists']}`",
        f"- vision_tower_from_config: `{static.get('vision_tower_from_config')}`",
        f"- image_processor_type: `{static.get('image_processor_type')}`",
        f"- preprocessor_size: `{static.get('preprocessor_size')}`",
        f"- n_frame_tokens_code: `{static.get('n_frame_tokens_code')}`",
        f"- encode_chunk_size_default_effective: `{static.get('encode_chunk_size_default_effective')}`",
        f"- sample_fps_requested_for_experiment: `{audit['requested_sample_fps']}`",
        "",
        "## KV Offloading Static Config",
        "",
        "```json",
        json.dumps(static["kv_offload_static_config"], ensure_ascii=False, indent=2, sort_keys=True),
        "```",
        "",
        "## KV Transfer / Scheduling Audit",
        "",
        "```json",
        json.dumps(static["kv_transfer_audit"], ensure_ascii=False, indent=2, sort_keys=True),
        "```",
        "",
        "## Runtime Probe",
        "",
        f"- attempted: `{runtime.get('attempted')}`",
        f"- status: `{runtime.get('status')}`",
    ]
    for key in ("stage", "error", "reason", "vision_module_class", "vision_parameter_count", "vision_dtype", "vision_device", "probe_status", "runtime_shapes", "runtime_frame_tokens", "probe_encode_time_s"):
        if key in runtime:
            lines.append(f"- {key}: `{runtime[key]}`")
    lines.extend(
        [
            "",
            "## Environment",
            "",
            "```json",
            json.dumps(audit["environment"], ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    (output_dir / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    model_path = resolve_model_path(args.model, args.model_path)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or (REPO_ROOT / "outputs" / "contention" / f"audit_{args.model}_{timestamp}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    static = static_code_audit(args.model, model_path)
    environment = env_audit()
    should_runtime_probe = args.runtime_probe and not args.no_runtime_probe
    runtime = {"attempted": False, "status": "skipped", "reason": "runtime probe not requested"}
    if should_runtime_probe:
        runtime = runtime_probe(args, model_path, static)

    audit = {
        "created_at": timestamp,
        "requested_sample_fps": args.sample_fps,
        "requested_n_local": args.n_local,
        "requested_retrieve_size": args.retrieve_size,
        "requested_retrieve_chunk_size": args.retrieve_chunk_size,
        "static": static,
        "environment": environment,
        "runtime": runtime,
    }
    (output_dir / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(audit, output_dir)
    print(json.dumps({"output_dir": str(output_dir), "runtime_status": runtime.get("status"), "runtime_stage": runtime.get("stage"), "runtime_error": runtime.get("error")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
