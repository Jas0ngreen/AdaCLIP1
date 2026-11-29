"""End-to-End CUDA Event Latency & Throughput Benchmark for AdaCLIP / PeerCal-AdaCLIP."""
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


def count_trainable_parameters(trainer) -> Dict[str, int]:
    total_trainable = 0
    peercal_trainable = 0
    for name, param in trainer.clip_model.named_parameters():
        if any(key in name for key in trainer.learnable_paramter_list):
            num = int(param.numel())
            total_trainable += num
            if "peer_calibrator" in name:
                peercal_trainable += num
    return {
        "total_learnable_params": total_trainable,
        "peercal_added_params": peercal_trainable,
    }


def run_latency_benchmark(
    trainer,
    batch_size: int = 1,
    image_size: int = 518,
    class_name: str = "candle",
    warmup: int = 50,
    iters: int = 500,
    save_json_path: str = "",
    logger=None,
) -> Dict[str, object]:
    device = trainer.device
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    model = trainer.clip_model
    model.eval()

    dummy_img = torch.randn(batch_size, 3, image_size, image_size, device=device)
    cls_names = [class_name] * batch_size

    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    forward_times_ms = []
    e2e_times_ms = []

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_cuda):
        for _ in range(warmup):
            am, sc = model(dummy_img, cls_names, aggregation=True)
            _ = am.cpu().numpy()
            _ = sc.cpu().numpy()
        if use_cuda:
            torch.cuda.synchronize()

        for _ in range(iters):
            if use_cuda:
                start_evt = torch.cuda.Event(enable_timing=True)
                mid_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                am, sc = model(dummy_img, cls_names, aggregation=True)
                mid_evt.record()
                torch.cuda.synchronize()
                fwd_ms = float(start_evt.elapsed_time(mid_evt))

                t_post0 = time.perf_counter()
                am_np = am.float().cpu().numpy()
                _ = sc.float().cpu().numpy()
                for b in range(am_np.shape[0]):
                    _ = gaussian_filter(am_np[b], sigma=4)
                post_ms = (time.perf_counter() - t_post0) * 1000.0
                e2e_ms = fwd_ms + post_ms
            else:
                t0 = time.perf_counter()
                am, sc = model(dummy_img, cls_names, aggregation=True)
                t1 = time.perf_counter()
                am_np = am.float().cpu().numpy()
                _ = sc.float().cpu().numpy()
                for b in range(am_np.shape[0]):
                    _ = gaussian_filter(am_np[b], sigma=4)
                t2 = time.perf_counter()
                fwd_ms = (t1 - t0) * 1000.0
                e2e_ms = (t2 - t0) * 1000.0

            forward_times_ms.append(fwd_ms)
            e2e_times_ms.append(e2e_ms)

    fwd_arr = np.array(forward_times_ms, dtype=np.float64)
    e2e_arr = np.array(e2e_times_ms, dtype=np.float64)
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if use_cuda else 0.0
    )

    param_counts = count_trainable_parameters(trainer)
    report = {
        "device": str(device),
        "cuda_timing": use_cuda,
        "peercal_mode": getattr(trainer, "peercal_mode", "none"),
        "use_hsf": bool(model.use_hsf),
        "batch_size": batch_size,
        "image_size": image_size,
        "warmup_iters": warmup,
        "measured_iters": iters,
        **param_counts,
        "peak_cuda_memory_mb": peak_mem_mb,
        "pure_forward_batch_ms": {
            "mean": float(fwd_arr.mean()),
            "std": float(fwd_arr.std()),
            "p50": float(np.quantile(fwd_arr, 0.50)),
            "p95": float(np.quantile(fwd_arr, 0.95)),
            "per_image_ms": float(fwd_arr.mean() / batch_size),
            "throughput_fps": float(batch_size * 1000.0 / fwd_arr.mean()),
        },
        "end_to_end_with_postproc_batch_ms": {
            "mean": float(e2e_arr.mean()),
            "std": float(e2e_arr.std()),
            "p50": float(np.quantile(e2e_arr, 0.50)),
            "p95": float(np.quantile(e2e_arr, 0.95)),
            "per_image_ms": float(e2e_arr.mean() / batch_size),
            "throughput_fps": float(batch_size * 1000.0 / e2e_arr.mean()),
        },
    }

    if logger is not None:
        logger.info("Latency benchmark summary: " + json.dumps(report, allow_nan=False))

    if save_json_path:
        out_path = Path(save_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    return report
