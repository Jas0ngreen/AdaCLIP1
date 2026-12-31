"""Render paired baseline/patch/local predictions with a shared color scale."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_text_prototype import sample_indices


MODES = ("baseline", "patch", "local")


def render_comparison(image, mask, maps, title, output, color_scale):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if color_scale == "probability":
        lower, upper = 0.0, 1.0
    else:
        lower = min(float(value.min()) for value in maps.values())
        upper = max(float(value.max()) for value in maps.values())
        if upper == lower:
            upper = lower + 1e-6
    figure, axes = plt.subplots(1, 5, figsize=(16, 3.8), constrained_layout=True)
    axes[0].imshow(image)
    axes[0].set_title("Image")
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")
    for axis, mode in zip(axes[2:], MODES):
        axis.imshow(image)
        heatmap = axis.imshow(maps[mode], cmap="jet", vmin=lower, vmax=upper, alpha=0.5)
        axis.set_title("AdaCLIP" if mode == "baseline" else mode)
    for axis in axes:
        axis.axis("off")
    figure.colorbar(heatmap, ax=list(axes[2:]), shrink=0.75,
                   label="Anomaly score (shared across methods)")
    figure.suptitle(title)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return {"vmin": lower, "vmax": upper}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckt_path", required=True)
    parser.add_argument("--prototype_root", required=True)
    parser.add_argument("--prototype_seed", type=int, default=111)
    parser.add_argument("--testing_data", choices=("visa", "mpdd", "btad"), default="btad")
    parser.add_argument("--samples_per_group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=111, help="Sampling and paired inference seed")
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--color_scale", choices=("shared", "probability"), default="shared",
                        help="Shared uses one range per image across all methods; probability uses [0,1]")
    parser.add_argument("--model", default="ViT-L-14-336")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--prompting_depth", type=int, default=4)
    parser.add_argument("--prompting_length", type=int, default=5)
    parser.add_argument("--prompting_branch", default="VL")
    parser.add_argument("--prompting_type", default="SD")
    parser.add_argument("--fusion_mode", choices=("add",), default="add")
    parser.add_argument("--k_clusters", type=int, default=20)
    parser.add_argument("--use_hsf", action="store_true", default=True)
    parser.add_argument("--no_hsf", action="store_false", dest="use_hsf")
    args = parser.parse_args()
    if args.samples_per_group < 1:
        parser.error("samples_per_group must be positive")

    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from dataset import get_data
    from method import AdaCLIP_Trainer
    from method.text_prototype import DEFAULT_LOCAL_KERNEL_SIZE, prototype_baseline_signature
    from tools import setup_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Paired visualization requires the CUDA evaluation environment")
    output = Path(args.save_path)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    signature = prototype_baseline_signature(args)
    checkpoints = {}
    checkpoint_paths = {}
    for mode in MODES[1:]:
        path = Path(args.prototype_root) / (
            f"text_prototype_{mode}_s{args.prototype_seed}"
        ) / "text_prototype_final.pth"
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint["mode"] != mode or checkpoint["baseline"] != signature:
            raise ValueError(f"Prototype/baseline configuration mismatch: {path}")
        if any(not torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
            raise ValueError(f"Non-finite prototype parameters: {path}")
        checkpoints[mode] = checkpoint
        checkpoint_paths[mode] = str(path.resolve())

    setup_seed(args.seed)
    device = torch.device("cuda:0")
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
    adapters = {"baseline": None}
    for mode in MODES[1:]:
        checkpoint = checkpoints[mode]
        adapter = trainer.attach_text_prototypes(
            mode, checkpoint.get("local_kernel_size", DEFAULT_LOCAL_KERNEL_SIZE),
        )
        adapter.load_state_dict(checkpoint["state_dict"], strict=True)
        adapter.requires_grad_(False)
        adapter.eval()
        adapters[mode] = adapter
    trainer.requires_grad_(False)
    trainer.eval()
    versions = [(value, value._version) for value in trainer.parameters()]
    for adapter in adapters.values():
        if adapter is not None:
            versions.extend((value, value._version) for value in adapter.parameters())

    _, dataset, _ = get_data(args.testing_data, trainer.preprocess, trainer.transform, training=False)
    indices = sample_indices(dataset.data_all, args.samples_per_group, args.seed)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "configuration": vars(args), "baseline": signature,
        "prototype_checkpoints": checkpoint_paths,
        "protocol": {
            "sampling": "Fixed random sample per class and normal/anomalous group, before predictions",
            "inference": "Same preprocessed tensor, restored RNG seed per image/method, CUDA autocast",
            "smoothing": "Gaussian sigma=4, matching test.py",
            "color_scale": args.color_scale,
            "shared_scale": "One joint min/max per image across baseline/patch/local; compare methods within a row",
            "scope": "Qualitative sampled comparisons; full dataset metrics are reported separately",
        },
        "samples": [],
    }
    report_path = output / "text_prototype_visualization.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    for index in indices:
        item = dataset[index]
        image_tensor = item["img"].unsqueeze(0).to(device)
        mask = (item["img_mask"].squeeze(0).numpy() > 0.5).astype(np.uint8)
        with Image.open(item["img_path"]) as handle:
            image = np.array(handle.convert("RGB").resize(
                (args.image_size, args.image_size), Image.BICUBIC))
        maps, scores = {}, {}
        for mode in MODES:
            trainer.clip_model.text_prototype_adapter = adapters[mode]
            setup_seed(args.seed + index)
            with torch.no_grad(), torch.cuda.amp.autocast():
                anomaly_map, image_score = trainer.clip_model(
                    image_tensor, [item["cls_name"]], aggregation=True)
            # Preserve the evaluation dtype through smoothing before saving as float32.
            prediction = gaussian_filter(anomaly_map.cpu().numpy()[0], sigma=4)
            if prediction.shape != mask.shape or not np.isfinite(prediction).all():
                raise RuntimeError(f"Invalid anomaly map for {item['img_path']}")
            maps[mode] = prediction.astype(np.float32)
            scores[mode] = float(image_score.float().cpu().reshape(-1)[0])
            if not np.isfinite(scores[mode]):
                raise RuntimeError(f"Invalid image score for {item['img_path']}")
        stem = f"{item['cls_name']}_{index:05d}_{'anomaly' if item['anomaly'] else 'normal'}"
        np.savez_compressed(output / f"{stem}.npz", image=image, mask=mask, **maps)
        limits = render_comparison(image, mask, maps, stem, output / f"{stem}.png", args.color_scale)
        record = {"index": index, "class": item["cls_name"], "anomaly": int(item["anomaly"]),
                  "image_path": item["img_path"], "panel": f"{stem}.png", "arrays": f"{stem}.npz",
                  "color_limits": limits, "image_scores": scores}
        report["samples"].append(record)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {len(report['samples'])}/{len(indices)}: {stem}.png", flush=True)
    if any(value._version != version for value, version in versions):
        raise RuntimeError("Model parameters changed during visualization")
    report["status"] = "complete"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
