"""Step 0 Zero-Retraining Geometry Probe for PeerCal-AdaCLIP on Source-Val only.

Evaluates an existing unmodified AdaCLIP baseline checkpoint on held-out source
categories (e.g. MVTec ['carpet', 'metal_nut', 'pill']), comparing:
- baseline:   Original AdaCLIP scoring + HSF
- m1_nprc:    Closed-form Non-Local Peer Residual Calibration + HSF
- m2_cfrp:    Closed-form NPRC + Cluster-Free Residual Pooling (no KMeans)
- c1_local:   Local 3x3 + 5x5 neighborhood subtraction control (CGVA style)
- c2_uniform: Non-local uniform mean subtraction control

No target dataset is loaded, no gradient update is performed, and saved detector
parameters are verified bit-for-bit unchanged before and after the probe.
"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from method.peercal import NonLocalPeerCalibrator
from tools.gate_equivalence import _rng_state, _restore_rng
from tools.logger import format_metric_line
from tools.metrics import calculate_metric, calculate_average_metric, calculate_size_bucket_metrics


PROBE_MODES = ("baseline", "m1_nprc", "m2_cfrp", "c1_local", "c2_uniform")


def _upsample_margin(patch_margin: torch.Tensor, image_size: int) -> torch.Tensor:
    batch, num_patches = patch_margin.shape
    side = int(round(num_patches ** 0.5))
    grid = patch_margin.float().view(batch, 1, side, side)
    up = F.interpolate(grid, size=image_size, mode="bilinear", align_corners=True)
    return torch.sigmoid(up).clamp(min=1e-6, max=1.0 - 1e-6).squeeze(1)


def run_peercal_zero_retrain_probe(trainer, args, logger, get_source_split_data) -> Dict[str, object]:
    out_dir = Path(args.save_path) / "diagnostics"
    report_path = out_dir / "peercal_zero_retrain_probe.json"
    if report_path.exists():
        raise FileExistsError(f"Probe report already exists; use a new --save_path: {report_path}")

    split = get_source_split_data(
        dataset_type_list=args.source_data,
        val_cls_names=args.source_val_classes,
        transform=trainer.preprocess,
        target_transform=trainer.transform,
    )
    val_cls_names: List[str] = split["val_cls_names"]
    val_loader = torch.utils.data.DataLoader(split["val_data"], batch_size=1, shuffle=False)

    logger.info(
        f"Step 0 PeerCal Zero-Retrain Probe: sources={args.source_data}, "
        f"source_val_classes={val_cls_names}, samples={len(split['val_data'])}; "
        "--testing_data is ignored."
    )

    model = trainer.clip_model
    before_state = {
        k: v.detach().cpu().clone()
        for k, v in trainer.state_dict().items()
        if any(part in k for part in trainer.base_parameter_names)
    }
    saved_rng = _rng_state()
    training_flags = [(m, m.training) for m in model.modules()]

    num_layers = len(trainer.feat_list)
    embed_dim = model.cls_token_layer.head[0].out_features
    calibrators = {
        mode: NonLocalPeerCalibrator(
            num_layers=num_layers,
            embed_dim=embed_dim,
            mode=mode,
            excl_radius=args.peer_excl_radius,
            k_top=args.peer_k_top,
            alpha=args.peer_alpha,
            init_beta=args.probe_beta,
            init_gamma=args.probe_gamma,
            init_lambda=args.probe_lambda,
            init_kappa=args.probe_kappa,
        ).to(trainer.device).eval()
        for mode in PROBE_MODES
        if mode != "baseline"
    }

    buffers = {
        mode: {
            "cls_names": [],
            "imgs_gts": [],
            "imgs_masks": [],
            "anomaly_maps": [],
            "anomaly_scores": [],
        }
        for mode in PROBE_MODES
    }

    try:
        model.eval()
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            for items in val_loader:
                image = items["img"].to(trainer.device)
                cls_name = items["cls_name"]
                gt_mask = items["img_mask"].clone()
                gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
                gt_np = gt_mask[0].squeeze(0).numpy()
                gt_im = int(items["anomaly"][0])

                # Extract visual & text features ONCE per image for strict paired comparison
                image_features, patch_tokens, text_features = model.extract_feat(image, cls_name)
                paired_rng = _rng_state()

                # 1. Baseline scoring
                orig_cal = model.peer_calibrator
                model.peer_calibrator = None
                try:
                    _restore_rng(paired_rng)
                    base_map, base_score = model.visual_text_similarity(
                        image_features, patch_tokens, text_features, aggregation=True
                    )
                finally:
                    model.peer_calibrator = orig_cal

                base_map_np = gaussian_filter(base_map.squeeze(1)[0].float().cpu().numpy(), sigma=4)
                base_score_val = float(base_score[0].float().cpu().item())
                buffers["baseline"]["cls_names"].append(cls_name[0])
                buffers["baseline"]["imgs_gts"].append(gt_im)
                buffers["baseline"]["imgs_masks"].append(gt_np)
                buffers["baseline"]["anomaly_maps"].append(base_map_np)
                buffers["baseline"]["anomaly_scores"].append(base_score_val)

                # 2. PeerCal probe modes on the exact same extracted features
                for mode, calibrator in calibrators.items():
                    _restore_rng(paired_rng)
                    out = calibrator(
                        image_feature=image_features,
                        patch_tokens=patch_tokens,
                        text_feature=text_features,
                        hsf_module=model.HSF if model.use_hsf else None,
                    )
                    prob_map = _upsample_margin(out["fused_patch_margin"], model.image_size)
                    map_np = gaussian_filter(prob_map[0].float().cpu().numpy(), sigma=4)
                    score_val = float(out["score_abn"][0].float().cpu().item())

                    buffers[mode]["cls_names"].append(cls_name[0])
                    buffers[mode]["imgs_gts"].append(gt_im)
                    buffers[mode]["imgs_masks"].append(gt_np)
                    buffers[mode]["anomaly_maps"].append(map_np)
                    buffers[mode]["anomaly_scores"].append(score_val)

        after_state = trainer.state_dict()
        if any(not torch.equal(v, after_state[k].detach().cpu()) for k, v in before_state.items()):
            raise RuntimeError("Zero-retrain probe mutated baseline detector parameters!")

        summary_modes = {}
        for mode in PROBE_MODES:
            per_cls = {obj: calculate_metric(buffers[mode], obj) for obj in val_cls_names}
            per_cls["Average"] = calculate_average_metric(per_cls)
            size_buckets = calculate_size_bucket_metrics(buffers[mode])
            summary_modes[mode] = {
                "metrics": per_cls,
                "size_buckets": size_buckets,
            }
            logger.info(f"=== Probe Mode: {mode} ===")
            for tag, m_data in per_cls.items():
                logger.info(format_metric_line(tag, m_data))
            peak_stats = size_buckets.get("normal_peak_stats", {})
            if peak_stats.get("count", 0) > 0:
                logger.info(
                    f"    Normal peak stats ({mode}): mean={peak_stats['mean']:.4f}, "
                    f"p90={peak_stats['p90']:.4f}, p99={peak_stats['p99']:.4f}, max={peak_stats['max']:.4f}"
                )

        base_avg = summary_modes["baseline"]["metrics"]["Average"]
        deltas_vs_baseline = {}
        for mode in PROBE_MODES:
            if mode == "baseline":
                continue
            cur_avg = summary_modes[mode]["metrics"]["Average"]
            deltas_vs_baseline[mode] = {
                k: float(cur_avg[k] - base_avg[k]) for k in base_avg.keys()
            }

        report = {
            "metadata": {
                "checkpoint": str(Path(args.ckt_path).resolve()),
                "sources": list(args.source_data),
                "source_val_classes": val_cls_names,
                "num_val_images": len(split["val_data"]),
                "peer_excl_radius": args.peer_excl_radius,
                "peer_k_top": args.peer_k_top,
                "peer_alpha": args.peer_alpha,
                "probe_beta": args.probe_beta,
                "probe_gamma": args.probe_gamma,
                "probe_lambda": args.probe_lambda,
                "probe_kappa": args.probe_kappa,
                "unchanged_detector_tensors": len(before_state),
            },
            "modes": summary_modes,
            "average_delta_vs_baseline": deltas_vs_baseline,
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        with report_path.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        logger.info(f"PeerCal zero-retrain probe: DONE; report={report_path}")
        return report
    finally:
        for mod, flag in training_flags:
            mod.training = flag
        _restore_rng(saved_rng)
