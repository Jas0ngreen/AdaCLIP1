import numpy as np
from scipy.ndimage import label as ndimage_label, find_objects
from sklearn.metrics import auc, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score


def rescale(x):
    denom = x.max() - x.min()
    if denom <= 0:
        return np.zeros_like(x, dtype=np.float64)
    return (x - x.min()) / denom


def is_one_class(gt: np.ndarray):
    gt_ravel = gt.ravel()
    return gt_ravel.sum() == 0 or gt_ravel.sum() == gt_ravel.shape[0]


def calculate_aupro_px(gt_px: np.ndarray, pr_px: np.ndarray, max_fpr: float = 0.3, num_bins: int = 1000) -> float:
    """Fast vectorized Per-Region Overlap (AUPRO) integrated over FPR in [0, max_fpr]."""
    if is_one_class(gt_px):
        return 0.0

    gt_bool = gt_px.astype(bool)
    pr_float = pr_px.astype(np.float64)
    p_min = float(pr_float.min())
    p_max = float(pr_float.max())
    if not np.isfinite(p_min) or not np.isfinite(p_max) or p_max <= p_min:
        return 0.0

    bins = np.clip(
        ((pr_float - p_min) / (p_max - p_min) * (num_bins - 1)).astype(np.int32),
        0,
        num_bins - 1,
    )

    neg_mask = ~gt_bool
    total_neg = int(neg_mask.sum())
    if total_neg == 0:
        return 0.0

    neg_hist = np.bincount(bins[neg_mask], minlength=num_bins).astype(np.float64)
    # Threshold at bin b means predicting positive for bins >= b
    fp_cum = np.cumsum(neg_hist[::-1])[::-1]
    fpr_desc = fp_cum / float(total_neg)

    structure = np.ones((3, 3), dtype=np.int32)
    region_hist_sum = np.zeros(num_bins, dtype=np.float64)
    num_regions = 0

    for img_idx in range(gt_bool.shape[0]):
        if not gt_bool[img_idx].any():
            continue
        labeled, n_comp = ndimage_label(gt_bool[img_idx], structure=structure)
        if n_comp == 0:
            continue
        slices = find_objects(labeled)
        img_bins = bins[img_idx]
        for comp_id, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            comp_mask = labeled[slc] == comp_id
            comp_size = int(comp_mask.sum())
            if comp_size == 0:
                continue
            comp_bins = img_bins[slc][comp_mask]
            comp_hist = np.bincount(comp_bins, minlength=num_bins).astype(np.float64)
            region_hist_sum += comp_hist / float(comp_size)
            num_regions += 1

    if num_regions == 0:
        return 0.0

    pro_desc = np.cumsum((region_hist_sum / float(num_regions))[::-1])[::-1]

    # Convert to ascending FPR starting at (0.0, 0.0)
    fpr_asc = np.concatenate(([0.0], fpr_desc[::-1]))
    pro_asc = np.concatenate(([0.0], pro_desc[::-1]))

    valid = fpr_asc <= max_fpr
    if valid.sum() < 2:
        # Interpolate cleanly if the very first bin jump crosses max_fpr
        pro_at_limit = float(np.interp(max_fpr, fpr_asc, pro_asc))
        return 0.5 * pro_at_limit * 100.0

    fpr_clipped = fpr_asc[valid]
    pro_clipped = pro_asc[valid]
    if fpr_clipped[-1] < max_fpr:
        pro_at_limit = float(np.interp(max_fpr, fpr_asc, pro_asc))
        fpr_clipped = np.append(fpr_clipped, max_fpr)
        pro_clipped = np.append(pro_clipped, pro_at_limit)

    return float(auc(fpr_clipped, pro_clipped) / max_fpr * 100.0)


def calculate_fpr95_im(gt_im: np.ndarray, pr_im: np.ndarray, tpr_target: float = 0.95) -> float:
    """False positive rate (%) on normal images when anomaly recall >= 95%."""
    if is_one_class(gt_im):
        return 0.0
    fpr, tpr, _ = roc_curve(gt_im.ravel(), pr_im.ravel())
    idx = np.searchsorted(tpr, tpr_target, side='left')
    idx = min(int(idx), len(fpr) - 1)
    return float(fpr[idx] * 100.0)


def calculate_px_metrics(gt_px, pr_px):
    if is_one_class(gt_px):  # In case there are only normal pixels or no pixel-level labels
        return 0.0, 0.0, 0.0, 0.0

    auroc_px = roc_auc_score(gt_px.ravel(), pr_px.ravel())
    precisions, recalls, _ = precision_recall_curve(gt_px.ravel(), pr_px.ravel())
    with np.errstate(divide='ignore', invalid='ignore'):
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
    finite_f1 = f1_scores[np.isfinite(f1_scores)]
    f1_px = np.max(finite_f1) if finite_f1.size > 0 else 0.0
    ap_px = average_precision_score(gt_px.ravel(), pr_px.ravel())
    aupro_px = calculate_aupro_px(gt_px, pr_px)

    return auroc_px * 100, f1_px * 100, ap_px * 100, aupro_px


def calculate_im_metrics(gt_im, pr_im):
    if is_one_class(gt_im):  # In case there are only normal samples or no image-level labels
        return 0.0, 0.0, 0.0, 0.0

    auroc_im = roc_auc_score(gt_im.ravel(), pr_im.ravel())
    precisions, recalls, _ = precision_recall_curve(gt_im.ravel(), pr_im.ravel())
    with np.errstate(divide='ignore', invalid='ignore'):
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
    finite_f1 = f1_scores[np.isfinite(f1_scores)]
    f1_im = np.max(finite_f1) if finite_f1.size > 0 else 0.0
    ap_im = average_precision_score(gt_im, pr_im)
    fpr95_im = calculate_fpr95_im(gt_im, pr_im)

    return ap_im * 100, auroc_im * 100, f1_im * 100, fpr95_im


def calculate_average_metric(metrics: dict):
    average = {}
    for obj, metric in metrics.items():
        for k, v in metric.items():
            if k not in average:
                average[k] = []
            average[k].append(v)

    for k, v in average.items():
        average[k] = float(np.mean(v))

    return average


def calculate_metric(results, obj):
    gt_px = []
    pr_px = []

    gt_im = []
    pr_im = []

    for idx in range(len(results['cls_names'])):
        if results['cls_names'][idx] == obj:
            gt_px.append(results['imgs_masks'][idx])
            pr_px.append(results['anomaly_maps'][idx])

            gt_im.append(results['imgs_gts'][idx])
            pr_im.append(results['anomaly_scores'][idx])

    gt_px = np.array(gt_px)
    pr_px = np.array(pr_px)

    gt_im = np.array(gt_im)
    pr_im = np.array(pr_im)

    auroc_px, f1_px, ap_px, aupro_px = calculate_px_metrics(gt_px, pr_px)
    ap_im, auroc_im, f1_im, fpr95_im = calculate_im_metrics(gt_im, pr_im)

    metric = {
        'auroc_px': auroc_px,
        'auroc_im': auroc_im,
        'f1_px': f1_px,
        'f1_im': f1_im,
        'ap_px': ap_px,
        'ap_im': ap_im,
        'aupro_px': aupro_px,
        'fpr95_im': fpr95_im,
    }

    return metric


def calculate_size_bucket_metrics(results: dict) -> dict:
    """Stratify anomalous images by defect area ratio (<0.5%, 0.5%-5%, >5%) plus all normal images."""
    masks = [np.asarray(m) > 0.5 for m in results['imgs_masks']]
    maps = [np.asarray(p, dtype=np.float64) for p in results['anomaly_maps']]
    gts = [int(g) for g in results['imgs_gts']]

    normal_indices = [i for i, g in enumerate(gts) if g == 0]
    buckets = {
        'tiny_lt_0.5pct': [],
        'medium_0.5_to_5pct': [],
        'large_gt_5pct': [],
    }

    for idx, (gt_label, mask) in enumerate(zip(gts, masks)):
        if gt_label == 0 or mask.sum() == 0:
            continue
        ratio = float(mask.mean())
        if ratio < 0.005:
            buckets['tiny_lt_0.5pct'].append(idx)
        elif ratio <= 0.05:
            buckets['medium_0.5_to_5pct'].append(idx)
        else:
            buckets['large_gt_5pct'].append(idx)

    summary = {}
    for bucket_name, pos_indices in buckets.items():
        if not pos_indices:
            summary[bucket_name] = {
                'anomalous_images': 0,
                'auroc_px': None,
                'aupro_px': None,
                'f1_px': None,
                'ap_px': None,
            }
            continue
        eval_indices = normal_indices + pos_indices
        gt_sub = np.stack([masks[i].astype(np.uint8) for i in eval_indices], axis=0)
        pr_sub = np.stack([maps[i] for i in eval_indices], axis=0)
        auroc_px, f1_px, ap_px, aupro_px = calculate_px_metrics(gt_sub, pr_sub)
        summary[bucket_name] = {
            'anomalous_images': len(pos_indices),
            'normal_images': len(normal_indices),
            'auroc_px': float(auroc_px),
            'aupro_px': float(aupro_px),
            'f1_px': float(f1_px),
            'ap_px': float(ap_px),
        }

    if normal_indices:
        normal_peaks = np.array([float(maps[i].max()) for i in normal_indices], dtype=np.float64)
        summary['normal_peak_stats'] = {
            'count': len(normal_indices),
            'mean': float(normal_peaks.mean()),
            'std': float(normal_peaks.std()),
            'p90': float(np.quantile(normal_peaks, 0.90)),
            'p99': float(np.quantile(normal_peaks, 0.99)),
            'max': float(normal_peaks.max()),
        }
    else:
        summary['normal_peak_stats'] = {'count': 0}

    return summary
