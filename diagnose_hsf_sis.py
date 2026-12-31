"""Compare fixed HSF weights, patch selection and global/local complementarity."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmark_text_prototype import sample_indices


ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
GRID = tuple(f"hsf_a{alpha:g}" for alpha in ALPHAS)
GLOBAL = "hsf_a0"
BASELINE = "hsf_a0.2"


def image_logits(global_feature, local_feature, text, alpha):
    feature = global_feature
    if alpha != 0:
        feature = F.normalize(alpha * local_feature + (1 - alpha) * global_feature, dim=1)
    return (100.0 * feature.unsqueeze(1) @ text).squeeze(1)


def compare_image(model, adapters, image, class_name, check_baseline=False):
    global_feature, patches, text = model.extract_feat(image, [class_name])
    raw = model.patch_match_logits(patches, text)

    # sklearn KMeans uses NumPy's global RNG. Pair the starting state for
    # each selector, then advance the stream exactly as the baseline did.
    rng_before = np.random.get_state()
    selected = model.HSF.select_tokens(patches, raw)
    local_feature = model.HSF.aggregate_clusters(selected)
    rng_after = np.random.get_state()
    mean_feature = F.normalize(torch.cat(selected, dim=1).mean(dim=1), dim=1)
    logits = {key: image_logits(global_feature, local_feature, text, alpha)
              for key, alpha in zip(GRID, ALPHAS)}
    try:
        if check_baseline:
            np.random.set_state(rng_before)
            _, reference_score = model.visual_text_similarity(global_feature, patches, text, True)
            if not torch.equal(logits[BASELINE].softmax(dim=1)[:, 1], reference_score):
                raise RuntimeError("Diagnostic alpha 0.2 differs from the original HSF score")
        alternatives = {"topk_mean": mean_feature}
        for mode, adapter in adapters.items():
            np.random.set_state(rng_before)
            revised = adapter(patches, text, global_feature, raw)
            alternatives[f"{mode}_hsf"] = model.HSF(patches, revised)
        for name, feature in alternatives.items():
            for alpha in (0.2, 1.0):
                logits[f"{name}_a{alpha:g}"] = image_logits(global_feature, feature, text, alpha)
    finally:
        np.random.set_state(rng_after)

    # Retain the original precision for ranking metrics and the logit
    # margin for stable cross-entropy even if softmax saturates under AMP.
    keys = list(logits)
    stacked = torch.cat(list(logits.values()), dim=0)
    scores = stacked.softmax(dim=1)[:, 1].float().cpu().numpy()
    stacked = stacked.float().cpu().numpy()
    margins = stacked[:, 1] - stacked[:, 0]
    if not np.isfinite(scores).all() or not np.isfinite(margins).all():
        raise RuntimeError("Non-finite HSF prediction")
    return (dict(zip(keys, scores.tolist())), dict(zip(keys, margins.tolist())))


def summarize_predictions(records, calculate_im_metrics):
    labels = np.array([row["label"] for row in records], dtype=np.int64)
    classes = np.array([row["class"] for row in records])
    by_class = {name: classes == name for name in sorted(set(classes))}
    valid = {name: mask for name, mask in by_class.items() if np.unique(labels[mask]).size == 2}
    metric_names = ("i_ap", "i_auroc", "i_f1_max")
    summary, losses = {}, {}
    for key in records[0]["scores"]:
        scores = np.array([row["scores"][key] for row in records])
        margins = np.array([row["margins"][key] for row in records])
        with np.errstate(divide="ignore", invalid="ignore"):
            metrics = {name: dict(zip(metric_names, map(float, calculate_im_metrics(labels[mask], scores[mask]))))
                       for name, mask in valid.items()}
        macro = {metric: float(np.mean([row[metric] for row in metrics.values()])) if metrics else None
                 for metric in metric_names}
        losses[key] = np.logaddexp(0.0, (1 - 2 * labels) * margins)
        summary[key] = {"macro": macro, "by_class": {name: metrics.get(name) for name in by_class},
                        "mean_bce": float(losses[key].mean())}

    for key, result in summary.items():
        if key == GLOBAL or key.endswith("_a1"):
            continue
        local_key = key.rsplit("_a", 1)[0] + "_a1"
        result["relative_fusion_gain_pct"] = {}
        for metric, fused in result["macro"].items():
            if fused is None:
                gain = None
            else:
                strongest = max(summary[GLOBAL]["macro"][metric], summary[local_key]["macro"][metric])
                gain = 100 * (fused - strongest) / strongest if strongest > 0 else None
            result["relative_fusion_gain_pct"][metric] = gain

    global_correct = np.array([row["margins"][GLOBAL] > 0 for row in records]) == labels
    local_correct = np.array([row["margins"]["hsf_a1"] > 0 for row in records]) == labels
    groups = {"both_correct": global_correct & local_correct,
              "global_only_correct": global_correct & ~local_correct,
              "local_only_correct": ~global_correct & local_correct,
              "both_wrong": ~global_correct & ~local_correct}
    grid_losses = np.stack([losses[key] for key in GRID], axis=1)
    oracle_choices = grid_losses.argmin(axis=1)
    oracle_losses = grid_losses.min(axis=1)
    best_fixed = min(GRID, key=lambda key: summary[key]["mean_bce"])
    for i, row in enumerate(records):
        row["bce_gain_vs_global"] = {key: float(losses[GLOBAL][i] - losses[key][i]) for key in GRID}
        row["oracle_alpha"] = ALPHAS[oracle_choices[i]]
        row["oracle_bce_gain_vs_baseline"] = float(losses[BASELINE][i] - oracle_losses[i])

    complementarity = {
        "correctness_counts": {name: int(mask.sum()) for name, mask in groups.items()},
        "correctness_pct": {name: float(100 * mask.mean()) for name, mask in groups.items()},
        "oracle_alpha_counts": {f"{alpha:g}": int((oracle_choices == i).sum())
                                for i, alpha in enumerate(ALPHAS)},
        "oracle_mean_bce": float(oracle_losses.mean()),
        "oracle_gain_vs_a0.2_bce": float((losses[BASELINE] - oracle_losses).mean()),
        "best_fixed_same_data_by_bce": best_fixed,
        "oracle_gain_vs_best_fixed_bce": float((losses[best_fixed] - oracle_losses).mean()),
    }
    return summary, complementarity


def run_dataset(args, name, trainer, adapters, device, signature, checkpoint_paths):
    import cv2
    from PIL import Image
    from dataset import dataset_dict
    from tools import setup_seed
    from tools.metrics import calculate_im_metrics

    classes, _, root = dataset_dict[name]
    root = Path(root)
    metadata = json.loads((root / "meta.json").read_text())["test"]
    samples = [row for class_name in classes for row in metadata[class_name]]
    indices = (sorted(sample_indices(samples, args.samples_per_group, args.seed))
               if args.samples_per_group else list(range(len(samples))))
    if not indices:
        raise ValueError(f"Empty evaluation dataset: {name}")

    setup_seed(args.seed)
    records = []
    with torch.no_grad(), torch.cuda.amp.autocast():
        for position, index in enumerate(indices):
            row = samples[index]
            path = root / row["img_path"]
            if path.suffix == ".tif":
                # Match BaseDataset's decoding of TIFF inputs.
                source = Image.fromarray(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
                image = trainer.preprocess(source)
            else:
                with Image.open(path) as source:
                    image = trainer.preprocess(source.convert("RGB"))
            scores, margins = compare_image(trainer.clip_model, adapters, image.unsqueeze(0).to(device),
                                            row["cls_name"], check_baseline=(position == 0))
            records.append({"index": index, "class": row["cls_name"], "label": int(row["anomaly"]),
                            "image_path": row["img_path"], "scores": scores, "margins": margins})
            if position == 0:
                print(f"{name}: alpha 0.2 matches the original HSF on the first image", flush=True)
            if (position + 1) % 100 == 0 or position + 1 == len(indices):
                print(f"{name}: {position + 1}/{len(indices)} images", flush=True)

    metrics, complementarity = summarize_predictions(records, calculate_im_metrics)
    output = Path(args.save_path) / name
    output.mkdir(parents=True, exist_ok=False)
    with (output / "hsf_sis_predictions.csv").open("w", newline="") as handle:
        fields = ["index", "class", "label", "image_path", "oracle_alpha", "oracle_bce_gain_vs_baseline"]
        keys = list(metrics)
        writer = csv.writer(handle)
        writer.writerow(fields + [f"score_{key}" for key in keys] + [f"margin_{key}" for key in keys]
                        + [f"bce_gain_vs_global_{key}" for key in GRID])
        for row in records:
            writer.writerow([row[field] for field in fields] + [row["scores"][key] for key in keys]
                            + [row["margins"][key] for key in keys]
                            + [row["bce_gain_vs_global"][key] for key in GRID])
    report = {"dataset": name, "images": len(records), "arguments": vars(args), "baseline": signature,
              "prototype_checkpoints": checkpoint_paths, "metrics": metrics,
              "complementarity": complementarity,
              "protocol": {
                  "metrics": "Image-level percentages; macro average across categories with both labels; F1 is maximum along the PR curve.",
                  "hsf": "Default HSF selects from raw logits. Patch/local prototypes alter only HSF selection logits. Top-K mean uses the same raw-selected tokens as default HSF.",
                  "relative_fusion_gain": "SIS-inspired gain (%) relative to the stronger standalone branch for the same metric; global is shared, local uses the corresponding aggregation.",
                  "correctness": "Binary class argmax, with ties predicted normal. Counts are sample-level, not macro averages.",
                  "oracle": "Per-image minimum BCE over the default HSF grid using true labels. Same-data upper bound for BCE, for diagnosis only.",
                  "split": "Dataset metadata test split. MVTec overlaps auxiliary training of the existing baseline and is exploratory. Target labels are used for reporting only.",
              }}
    path = output / "hsf_sis_summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key, result in metrics.items():
        print(f"{name:5s} {key:17s} {result['macro']}")
    print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckt_path", required=True)
    parser.add_argument("--prototype_root", required=True)
    parser.add_argument("--prototype_seed", type=int, default=111)
    parser.add_argument("--testing_data", choices=("mvtec", "visa", "mpdd", "btad"), nargs="+", default=["mvtec"])
    parser.add_argument("--samples_per_group", type=int, default=0, help="0 evaluates all images; positive values sample each class/label group")
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--model", default="ViT-L-14-336")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--prompting_depth", type=int, default=4)
    parser.add_argument("--prompting_length", type=int, default=5)
    parser.add_argument("--prompting_branch", default="VL")
    parser.add_argument("--prompting_type", default="SD")
    parser.add_argument("--k_clusters", type=int, default=20)
    parser.set_defaults(fusion_mode="add", use_hsf=True)
    args = parser.parse_args()
    if args.samples_per_group < 0 or args.k_clusters < 1:
        parser.error("samples_per_group must be nonnegative and k_clusters must be positive")
    if len(set(args.testing_data)) != len(args.testing_data):
        parser.error("testing_data must not contain duplicates")
    for name in args.testing_data:
        if (Path(args.save_path) / name).exists():
            parser.error(f"Results already exist for {name}; choose a new save_path or omit that dataset")
    if not torch.cuda.is_available():
        raise RuntimeError("HSF diagnostics require the CUDA evaluation environment")

    from method import AdaCLIP_Trainer
    from method.text_prototype import DEFAULT_LOCAL_KERNEL_SIZE, prototype_baseline_signature
    from tools import setup_seed

    signature = prototype_baseline_signature(args)
    checkpoints, checkpoint_paths = {}, {}
    for mode in ("patch", "local"):
        path = (Path(args.prototype_root) / f"text_prototype_{mode}_s{args.prototype_seed}"
                / "text_prototype_final.pth")
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint["mode"] != mode or checkpoint["baseline"] != signature:
            raise ValueError(f"Prototype mode/baseline configuration mismatch: {path}")
        if any(not torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
            raise ValueError(f"Non-finite prototype parameters: {path}")
        checkpoints[mode] = checkpoint
        checkpoint_paths[mode] = str(path.resolve())

    setup_seed(args.seed)
    device = torch.device("cuda:0")
    config = json.loads((Path("model_configs") / f"{args.model}.json").read_text())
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
    adapters = {}
    for mode, checkpoint in checkpoints.items():
        adapter = trainer.attach_text_prototypes(
            mode, checkpoint.get("local_kernel_size", DEFAULT_LOCAL_KERNEL_SIZE),
        )
        adapter.load_state_dict(checkpoint["state_dict"], strict=True)
        adapters[mode] = adapter.eval().requires_grad_(False)
    trainer.clip_model.text_prototype_adapter = None
    trainer.eval().requires_grad_(False)

    for name in args.testing_data:
        run_dataset(args, name, trainer, adapters, device, signature, checkpoint_paths)


if __name__ == "__main__":
    main()
