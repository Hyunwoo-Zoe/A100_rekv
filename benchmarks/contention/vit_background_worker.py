"""Background ViT worker used during ReKV decode contention tests."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import torch


@dataclass
class VitWorkerResult:
    mode: str
    target_fps: float
    batch_size: int
    events: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def achieved_fps(self) -> Optional[float]:
        if not self.events:
            return None
        elapsed = self.events[-1]["end_time"] - self.events[0]["start_time"]
        frames = sum(event["batch_size"] for event in self.events)
        return frames / elapsed if elapsed > 0 else None


class VitBackgroundWorker:
    """Run repeated real vision-tower forwards on a side CUDA stream."""

    def __init__(
        self,
        model: Any,
        pixel_batches: Iterable[torch.Tensor],
        batch_size: int,
        target_fps: float = 10.0,
        mode: str = "actual_preprocessed",
    ) -> None:
        self.model = model
        self.pixel_batches = list(pixel_batches)
        self.batch_size = batch_size
        self.target_fps = target_fps
        self.mode = mode
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.result = VitWorkerResult(mode=mode, target_fps=target_fps, batch_size=batch_size)
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="rekv-vit-contention-worker", daemon=True)
        self.thread.start()
        self.ready_event.wait(timeout=10.0)

    def stop(self) -> VitWorkerResult:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=30.0)
        return self.result

    def _run(self) -> None:
        if not self.pixel_batches:
            self.result.error = "no pixel batches provided"
            self.ready_event.set()
            return

        interval_s = self.batch_size / self.target_fps if self.target_fps > 0 else 0.0
        batch_idx = 0
        next_start = time.perf_counter()
        stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.ready_event.set()

        while not self.stop_event.is_set():
            now = time.perf_counter()
            if interval_s > 0 and now < next_start:
                time.sleep(min(0.01, next_start - now))
                continue

            scheduled_start = next_start
            batch = self.pixel_batches[batch_idx % len(self.pixel_batches)]
            batch_idx += 1

            try:
                start = time.perf_counter()
                if stream is not None:
                    starter = torch.cuda.Event(enable_timing=True)
                    ender = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(stream):
                        starter.record()
                        _ = self.model._get_video_features(batch)
                        ender.record()
                    ender.synchronize()
                    cuda_ms = starter.elapsed_time(ender)
                else:
                    _ = self.model._get_video_features(batch)
                    cuda_ms = None
                end = time.perf_counter()
                self.result.events.append(
                    {
                        "worker_batch_index": batch_idx - 1,
                        "batch_size": int(batch.shape[1] if batch.dim() == 5 else batch.shape[0]),
                        "scheduled_start_time": scheduled_start,
                        "start_time": start,
                        "end_time": end,
                        "wall_time_s": end - start,
                        "cuda_event_ms": cuda_ms,
                        "queue_lag_s": max(0.0, start - scheduled_start),
                        "tensor_shape": list(batch.shape),
                        "tensor_dtype": str(batch.dtype),
                        "tensor_device": str(batch.device),
                    }
                )
            except Exception as exc:
                self.result.error = repr(exc)
                return

            next_start = scheduled_start + interval_s if interval_s > 0 else time.perf_counter()


def make_pixel_batches(model: Any, video, batch_size: int) -> List[torch.Tensor]:
    """Preprocess video chunks into tensors accepted by ``model._get_video_features``."""
    batches: List[torch.Tensor] = []
    model_name = model.__class__.__name__.lower()
    device = model.device
    dtype = model.dtype
    num_frames = int(video.shape[0])
    if num_frames == 0:
        return batches

    for start in range(0, num_frames, batch_size):
        chunk = video[start : min(start + batch_size, num_frames)]
        if len(chunk) < batch_size:
            pad_count = batch_size - len(chunk)
            chunk = torch.cat([chunk, chunk[-1:].repeat((pad_count, 1, 1, 1))], dim=0) if isinstance(chunk, torch.Tensor) else __import__("numpy").concatenate([chunk, __import__("numpy").repeat(chunk[-1:], pad_count, axis=0)], axis=0)

        if model_name.startswith("videollava"):
            pixel_values = model.processor.video_processor(images=None, videos=chunk, return_tensors="pt").pixel_values_videos
        elif model_name.startswith("longva") or model_name.startswith("flashvstream"):
            pixel_values = model.processor.preprocess(chunk, return_tensors="pt").pixel_values
        else:
            pixel_values = model.processor.video_processor(chunk, return_tensors="pt").pixel_values_videos
        batches.append(pixel_values.to(device, dtype))
    return batches

