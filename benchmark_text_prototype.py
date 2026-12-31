"""Measure trained text prototype inference in one fresh process per method."""

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch


MODES = ("baseline", "uniform", "patch", "local")


def sample_indices(metadata, per_group, seed):
    groups = {}
    for index, item in enumerate(metadata):
        group = (item["cls_name"], int(item["anomaly"]))
        groups.setdefault(group, []).append(index)
    rng = random.Random(seed)
    selected = []
    for group in sorted(groups):
        selected.extend(rng.sample(groups[group], min(per_group, len(groups[group]))))
    if not selected:
        raise ValueError("The benchmark dataset is empty")
    return selected


def summarize(values):
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "p95": float(np.percentile(values, 95)),
        "min": min(values),
        "max": max(values),
    }


def measured_inference(model, image, class_name, device):
    """Wall time includes CPU HSF. Pipeline also includes transfers and smoothing."""
    from scipy.ndimage import gaussian_filter

    torch.cuda.synchronize(device)
    started = time.perf_counter()
    gpu_image = image.to(device)
    torch.cuda.synchronize(device)
    forward_started = time.perf_counter()
    with torch.no_grad(), torch.cuda.amp.autocast():
        anomaly_map, anomaly_score = model(gpu_image, [class_name], aggregation=True)
    torch.cuda.synchronize(device)
    forward_finished = time.perf_counter()
    map_cpu = anomaly_map.float().cpu().numpy()
    score_cpu = anomaly_score.float().cpu().numpy()
    smoothed = gaussian_filter(map_cpu[0], sigma=4)
    torch.cuda.synchronize(device)
    finished = time.perf_counter()
    if not np.isfinite(smoothed).all() or not np.isfinite(score_cpu).all():
        raise RuntimeError("Non-finite inference output")
    return {
        "forward_ms": (forward_finished - forward_started) * 1000,
        "pipeline_ms": (finished - started) * 1000,
    }


def run_worker(args):
    from PIL import Image
    from dataset import dataset_dict
    from method import AdaCLIP_Trainer
    from method.text_prototype import DEFAULT_LOCAL_KERNEL_SIZE, prototype_baseline_signature
    from tools import setup_seed

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    setup_seed(args.seed)
    with open(Path("model_configs") / f"{args.model}.json") as handle:
        config = json.load(handle)
    stride = config["vision_cfg"]["layers"] // 4
    trainer = AdaCLIP_Trainer(
        backbone=args.model, feat_list=[stride * i for i in range(1, 5)],
        input_dim=config["vision_cfg"]["width"], output_dim=config["embed_dim"],
        learning_rate=0.0, device=device, image_size=args.image_size,
        prompting_depth=args.prompting_depth, prompting_length=args.prompting_length,
        prompting_branch=args.prompting_branch, prompting_type=args.prompting_type,
        use_hsf=args.use_hsf, k_clusters=args.k_clusters, fusion_mode=args.fusion_mode,
    ).to(device)
    trainer.load(args.ckt_path, require_complete=True)
    signature = prototype_baseline_signature(args)
    checkpoint_path = None
    added_parameters = 0
    if args.worker_mode != "baseline":
        checkpoint_path = Path(args.prototype_root) / (
            f"text_prototype_{args.worker_mode}_s{args.prototype_seed}"
        ) / "text_prototype_final.pth"
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if checkpoint["mode"] != args.worker_mode or checkpoint["baseline"] != signature:
            raise ValueError(f"Prototype mode/baseline configuration mismatch: {checkpoint_path}")
        adapter = trainer.attach_text_prototypes(
            args.worker_mode, checkpoint.get("local_kernel_size", DEFAULT_LOCAL_KERNEL_SIZE),
        )
        adapter.load_state_dict(checkpoint["state_dict"], strict=True)
        if any(not torch.isfinite(value).all() for value in adapter.state_dict().values()):
            raise ValueError("Non-finite prototype checkpoint")
        added_parameters = sum(parameter.numel() for parameter in adapter.parameters())
        del checkpoint
    trainer.requires_grad_(False)
    trainer.eval()
    model = trainer.clip_model
    versions = [(value, value._version) for value in model.parameters()]

    classes, _, data_root = dataset_dict[args.testing_data]
    with open(Path(data_root) / "meta.json") as handle:
        metadata = json.load(handle)["test"]
    population = [row for name in classes for row in metadata[name]]
    indices = sample_indices(population, args.samples_per_group, args.seed)
    samples = []
    for index in indices:
        row = population[index]
        image_path = Path(data_root) / row["img_path"]
        # Only RGB input is decoded. The mask is unnecessary for timing.
        with Image.open(image_path) as image:
            image_tensor = trainer.preprocess(image.convert("RGB")).unsqueeze(0)
        samples.append((image_tensor, row["cls_name"], {
            "index": index, "class": row["cls_name"], "anomaly": int(row["anomaly"]),
            "image_path": str(image_path),
        }))

    print(f"{args.worker_mode}: warming up {args.warmup} calls, "
          f"measuring {len(samples)} images x {args.repeats} rounds", flush=True)
    for index in range(args.warmup):
        image, name, _ = samples[index % len(samples)]
        measured_inference(model, image, name, device)
    torch.cuda.synchronize(device)
    # Keep warmed allocator pools, then measure active allocations separately.
    torch.cuda.reset_peak_memory_stats(device)
    start_allocated = torch.cuda.memory_allocated(device)
    start_reserved = torch.cuda.memory_reserved(device)
    records = []
    for repeat in range(args.repeats):
        setup_seed(args.seed + repeat)
        for image, name, info in samples:
            timing = measured_inference(model, image, name, device)
            records.append({"repeat": repeat, "sample_index": info["index"], **timing})
        print(f"{args.worker_mode}: round {repeat + 1}/{args.repeats} complete", flush=True)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    if any(value._version != version for value, version in versions):
        raise RuntimeError("Model parameters changed during inference")
    forward = summarize([row["forward_ms"] for row in records])
    pipeline = summarize([row["pipeline_ms"] for row in records])
    report = {
        "mode": args.worker_mode, "baseline": signature,
        "prototype_checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "prototype_seed": args.prototype_seed,
        "samples": [info for _, _, info in samples], "records": records,
        "added_parameters": added_parameters,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "forward_ms": forward, "pipeline_ms": pipeline,
        "pipeline_fps": 1000 / pipeline["mean"],
        "memory_mib": {
            "start_allocated": start_allocated / 2**20,
            "peak_allocated": peak_allocated / 2**20,
            "transient_allocated": (peak_allocated - start_allocated) / 2**20,
            "start_reserved": start_reserved / 2**20, "peak_reserved": peak_reserved / 2**20,
        },
        "gpu": torch.cuda.get_device_name(device),
        "gpu_total_memory_mib": torch.cuda.get_device_properties(device).total_memory / 2**20,
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpu_threads": torch.get_num_threads(),
    }
    output = Path(args.save_path) / f"{args.worker_mode}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckt_path", required=True, help="The original add checkpoint")
    parser.add_argument("--prototype_root", required=True, help="Parent of text_prototype_MODE_sSEED directories")
    parser.add_argument("--prototype_seed", type=int, default=111)
    parser.add_argument("--testing_data", choices=("visa", "mpdd", "btad"), default="visa")
    parser.add_argument("--samples_per_group", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=111, help="Sampling and paired inference RNG seed")
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--model", default="ViT-L-14-336")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--prompting_depth", type=int, default=4)
    parser.add_argument("--prompting_length", type=int, default=5)
    parser.add_argument("--prompting_branch", default="VL")
    parser.add_argument("--prompting_type", default="SD")
    parser.add_argument("--fusion_mode", choices=("add",), default="add")
    parser.add_argument("--use_hsf", type=lambda value: value.lower() in ("true", "1"), default=True)
    parser.add_argument("--k_clusters", type=int, default=20)
    parser.add_argument("--worker_mode", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.samples_per_group, args.repeats, args.warmup) < 1:
        parser.error("samples_per_group, repeats and warmup must be positive")
    if args.worker_mode:
        run_worker(args)
        return
    if not Path(args.ckt_path).is_file():
        raise FileNotFoundError(args.ckt_path)
    for mode in MODES[1:]:
        path = Path(args.prototype_root) / f"text_prototype_{mode}_s{args.prototype_seed}" / "text_prototype_final.pth"
        if not path.is_file():
            raise FileNotFoundError(path)
    output = Path(args.save_path)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for mode in MODES:
        # A fresh process gives each method its own CUDA context and allocator.
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker_mode", mode]
        subprocess.run(command, check=True)
        results[mode] = json.loads((output / f"{mode}.json").read_text())
    reference = results["baseline"]
    for result in results.values():
        if result["samples"] != reference["samples"] or result["baseline"] != reference["baseline"]:
            raise RuntimeError("Benchmark methods used different inputs or baseline configurations")
        result["forward_overhead_percent"] = 100 * (
            result["forward_ms"]["mean"] / reference["forward_ms"]["mean"] - 1
        )
        result["pipeline_overhead_percent"] = 100 * (
            result["pipeline_ms"]["mean"] / reference["pipeline_ms"]["mean"] - 1
        )
    report = {
        "status": "complete", "configuration": vars(args),
        "protocol": {
            "batch_size": 1, "precision": "CUDA autocast, matching test.py",
            "forward": "GPU-resident input through full AdaCLIP, including dynamic prompts, text encoder and CPU HSF",
            "pipeline": "CPU preprocessed tensor to GPU, full forward, output to CPU, Gaussian sigma=4",
            "excluded": "model loading, image file reading, preprocessing, GT masks and metric calculation",
            "timing": "synchronized perf_counter wall time, including CPU operations",
            "memory": "PyTorch allocator peaks after warmup, including resident model and activations",
            "isolation": "one fresh process per method, fixed baseline/uniform/patch/local order",
            "inputs": "same stratified class/normal-anomaly sample and order for all modes",
        }, "methods": results,
    }
    (output / "text_prototype_efficiency.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        f"Dataset={args.testing_data}, prototype_seed={args.prototype_seed}, GPU={reference['gpu']}",
        "Wall time includes CPU HSF. Pipeline also includes H2D/D2H and Gaussian smoothing.",
        "Image decoding/preprocessing and model loading are excluded.",
        "Peaks report the PyTorch CUDA allocator, not nvidia-smi total GPU use.",
        "mode | forward mean/p95 ms | pipeline mean ms | overhead % | peak allocated MiB | added params",
    ]
    for mode, result in results.items():
        lines.append(
            f"{mode} | {result['forward_ms']['mean']:.3f}/{result['forward_ms']['p95']:.3f} | "
            f"{result['pipeline_ms']['mean']:.3f} | {result['pipeline_overhead_percent']:+.2f} | "
            f"{result['memory_mib']['peak_allocated']:.2f} | {result['added_parameters']}"
        )
    summary = "\n".join(lines) + "\n"
    (output / "text_prototype_efficiency.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
