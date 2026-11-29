import os
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from loss import BinaryDiceLoss, FocalLoss, HardNegativeMarginLoss
from method.adaclip import AdaCLIP, PromptLayer, TextEmbebddingLayer
from method.peercal import (
    NonLocalPeerCalibrator,
    PEERCAL_MODES,
    mode_uses_cfrp,
    mode_uses_hnm_loss,
    mode_uses_nprc,
)
from tools.metrics import (
    calculate_aupro_px,
    calculate_fpr95_im,
    calculate_metric,
    calculate_size_bucket_metrics,
)


class _TinyResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads=4)
        self.ln_2 = nn.LayerNorm(width)
        self.proj = nn.Linear(width, width)

    def forward(self, q_x, k_x=None, v_x=None, attn_mask=None):
        norm_q = self.ln_1(q_x)
        attn_out, _ = self.attn(norm_q, norm_q, norm_q, need_weights=False, attn_mask=attn_mask)
        x = q_x + attn_out
        out = x + 0.1 * self.proj(self.ln_2(x))
        return out, None


class _TinyVisual(nn.Module):
    def __init__(self, image_size=56, patch_size=14, width=32, output_dim=24, layers=4):
        super().__init__()
        self.image_size = (image_size, image_size)
        self.patch_size = (patch_size, patch_size)
        grid = image_size // patch_size
        self.grid_size = (grid, grid)
        self.input_patchnorm = False
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.randn(width) * 0.02)
        self.positional_embedding = nn.Parameter(torch.randn(grid * grid + 1, width) * 0.02)
        self.patch_dropout = nn.Identity()
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([_TinyResBlock(width) for _ in range(layers)])
        self.attn_pool = None
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.randn(width, output_dim) * 0.02)

    def _global_pool(self, x):
        return x[:, 0], x[:, 1:]

    def forward(self, x, out_layers):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)
        tokens = []
        for idx, block in enumerate(self.transformer.resblocks):
            x, _ = block(x)
            if (idx + 1) in out_layers:
                tokens.append(x.permute(1, 0, 2))
        x = x.permute(1, 0, 2)
        pooled = self.ln_post(x[:, 0]) @ self.proj
        return pooled, tokens


class _TinyTextTransformer(nn.Module):
    def __init__(self, width=24, layers=4):
        super().__init__()
        self.resblocks = nn.ModuleList([_TinyResBlock(width) for _ in range(layers)])

    def get_cast_dtype(self):
        return torch.float32


class _TinyFreezeCLIP(nn.Module):
    def __init__(self, image_size=56, patch_size=14, visual_width=32, text_width=24, layers=4):
        super().__init__()
        self.visual = _TinyVisual(image_size, patch_size, visual_width, text_width, layers)
        self.transformer = _TinyTextTransformer(text_width, layers)
        self.token_embedding = nn.Embedding(49408, text_width)
        self.positional_embedding = nn.Parameter(torch.randn(77, text_width) * 0.02)
        self.ln_final = nn.LayerNorm(text_width)
        self.text_projection = nn.Parameter(torch.eye(text_width))
        self.register_buffer("attn_mask", torch.zeros(77, 77))


class TestPeerCalAdaCLIP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(111)
        np.random.seed(111)

    def test_parameter_counts_and_all_modes_forward_backward(self):
        batch, side, dim = 2, 6, 16
        num_patches = side * side
        img_feat = F.normalize(torch.randn(batch, dim), dim=-1)
        txt_feat = F.normalize(torch.randn(batch, dim, 2), dim=1)

        for mode in PEERCAL_MODES:
            if mode == "none":
                continue
            cal = NonLocalPeerCalibrator(
                num_layers=4, embed_dim=dim, mode=mode, excl_radius=1, k_top=4, bottleneck_rank=4
            )
            n_params = sum(p.numel() for p in cal.parameters())
            if mode == "b1_clean":
                self.assertEqual(n_params, 4)
            elif mode == "m1_nprc":
                self.assertEqual(n_params, 16)
            elif mode in ("m2_cfrp", "m3_full"):
                self.assertEqual(n_params, 17)
            elif mode in ("c1_local", "c2_uniform"):
                self.assertEqual(n_params, 9)
            elif mode == "m3_lr":
                self.assertEqual(n_params, 17 + 4 * 2 * dim * 4)
            elif mode == "c3_lr_nopeer":
                self.assertEqual(n_params, 5 + 4 * 2 * dim * 4)

            patches = [
                F.normalize(torch.randn(batch, num_patches, dim), dim=-1).requires_grad_(True)
                for _ in range(4)
            ]
            out = cal(img_feat, patches, txt_feat, hsf_module=None)
            self.assertEqual(out["fused_patch_margin"].shape, (batch, num_patches))
            self.assertEqual(out["score_abn"].shape, (batch,))
            self.assertTrue(torch.isfinite(out["fused_patch_margin"]).all())
            self.assertTrue(torch.isfinite(out["score_abn"]).all())

            loss = out["fused_patch_margin"].mean() + out["score_abn"].mean()
            loss.backward()
            for p in cal.parameters():
                self.assertIsNotNone(p.grad, f"Missing grad in mode={mode}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in mode={mode}")

    def test_four_analytical_geometry_scenarios(self):
        """Verify NPRC suppresses repeating normal FPs, preserves unique normal parts,
        amplifies tiny defects, and avoids interior hollowing on large lesions vs c1_local."""
        side, dim = 10, 8
        num_patches = side * side
        # Text axis: e_1 is abnormal, e_0 is normal -> d_text = e_1 - e_0
        t_n = torch.zeros(1, dim)
        t_n[0, 0] = 1.0
        t_a = torch.zeros(1, dim)
        t_a[0, 1] = 1.0
        txt_feat = torch.stack([t_n, t_a], dim=-1)  # (1, dim, 2)
        img_feat = t_n.clone()

        cal_nprc = NonLocalPeerCalibrator(
            num_layers=1, embed_dim=dim, mode="m3_full", excl_radius=1,
            init_beta=30.0, init_gamma=2.0, init_lambda=0.8,
        ).eval()
        cal_local = NonLocalPeerCalibrator(
            num_layers=1, embed_dim=dim, mode="c1_local", excl_radius=1,
            init_beta=30.0, init_gamma=2.0, init_lambda=0.8,
        ).eval()

        bg_vec = F.normalize(torch.tensor([0.9, -0.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]), dim=0)

        # Scenario 1: Repeating normal structure that falsely aligns with t_A (e.g. 6 dispersed pins)
        grid1 = bg_vec.unsqueeze(0).repeat(num_patches, 1)
        fp_pin_vec = F.normalize(torch.tensor([0.1, 0.3, 0.0, 0.94, 0.0, 0.0, 0.0, 0.0]), dim=0)
        pin_positions = [0, 9, 40, 49, 90, 99]  # Well separated (> excl_radius=1)
        for pos in pin_positions:
            grid1[pos] = fp_pin_vec
        raw_margin_pin = float(100.0 * (fp_pin_vec @ (t_a[0] - t_n[0])))
        out1 = cal_nprc(img_feat, [grid1.unsqueeze(0)], txt_feat)
        calibrated_pin_margin = out1["fused_patch_margin"][0, 0].item()
        self.assertGreater(raw_margin_pin, 15.0)
        # Convex NPRC cancels ~80% of the repeating false-positive logit (lam = 0.8 -> 0.2 * raw)!
        self.assertLess(calibrated_pin_margin, 0.25 * raw_margin_pin)

        # Scenario 2: Unique normal part (low peer similarity, but semantically normal)
        grid2 = bg_vec.unsqueeze(0).repeat(num_patches, 1)
        unique_logo_vec = F.normalize(torch.tensor([0.85, -0.1, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]), dim=0)
        grid2[55] = unique_logo_vec
        out2 = cal_nprc(img_feat, [grid2.unsqueeze(0)], txt_feat)
        self.assertLess(out2["fused_patch_margin"][0, 55].item(), -20.0)  # Remains strongly normal

        # Scenario 3: Tiny 1-patch defect at center (55)
        grid3 = bg_vec.unsqueeze(0).repeat(num_patches, 1)
        defect_vec = F.normalize(torch.tensor([0.1, 0.5, 0.3, 0.0, 0.0, 0.8, 0.0, 0.0]), dim=0)
        grid3[55] = defect_vec
        raw_defect_margin = float(100.0 * (defect_vec @ (t_a[0] - t_n[0])))
        out3 = cal_nprc(img_feat, [grid3.unsqueeze(0)], txt_feat)
        self.assertGreater(out3["fused_patch_margin"][0, 55].item(), raw_defect_margin + 5.0)

        # Scenario 4: Large 5x5 contiguous lesion (rows 2..6, cols 2..6) -> interior at (4, 4) = idx 44
        grid4 = bg_vec.unsqueeze(0).repeat(num_patches, 1)
        lesion_vec = F.normalize(torch.tensor([-0.2, 0.6, 0.2, 0.0, 0.0, 0.0, 0.75, 0.0]), dim=0)
        for r in range(2, 7):
            for c in range(2, 7):
                grid4[r * side + c] = lesion_vec
        out4_nprc = cal_nprc(img_feat, [grid4.unsqueeze(0)], txt_feat)
        out4_local = cal_local(img_feat, [grid4.unsqueeze(0)], txt_feat)
        # Inside the 5x5 lesion, c1_local subtracts lesion from itself (hollowing!),
        # whereas non-local normality-weighted NPRC preserves higher interior margin!
        self.assertGreater(
            out4_nprc["fused_patch_margin"][0, 44].item(),
            out4_local["fused_patch_margin"][0, 44].item() + 20.0,
        )

    def test_batch_invariance_in_adaclip_and_peercal(self):
        """Verify batched forward (B=3) matches 3 individual B=1 forwards."""
        freeze_clip = _TinyFreezeCLIP(image_size=56, patch_size=14, visual_width=32, text_width=24, layers=4)
        freeze_clip.eval()
        model = AdaCLIP(
            freeze_clip=freeze_clip,
            text_channel=24,
            visual_channel=32,
            prompting_length=3,
            prompting_depth=2,
            prompting_branch="VL",
            prompting_type="SD",
            use_hsf=False,
            k_clusters=4,
            output_layers=[1, 2, 3, 4],
            device="cpu",
            image_size=56,
            fusion_mode="add",
            peercal_mode="m3_full",
            peer_excl_radius=1,
            peer_k_top=3,
        ).eval()

        imgs = torch.randn(3, 3, 56, 56)
        classes = ["candle", "bottle", "metal_nut"]

        with torch.no_grad():
            batch_maps, batch_scores = model(imgs, classes, aggregation=True)
            single_maps, single_scores = [], []
            for i in range(3):
                m_i, s_i = model(imgs[i:i + 1], [classes[i]], aggregation=True)
                single_maps.append(m_i)
                single_scores.append(s_i)
            single_maps = torch.cat(single_maps, dim=0)
            single_scores = torch.cat(single_scores, dim=0)

        self.assertTrue(torch.allclose(batch_maps, single_maps, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(batch_scores, single_scores, atol=1e-5, rtol=1e-4))

    def test_hard_negative_margin_loss_gradients_on_all_normal_and_mixed_batches(self):
        loss_fn = HardNegativeMarginLoss(k_hard=4, margin=2.0)

        # Case A: 100% normal batch (where BinaryDiceLoss positive channel had ~1e-8 dead gradient)
        margins_norm = torch.zeros(2, 16, requires_grad=True)
        gt_norm = torch.zeros(2, 1, 56, 56)
        labels_norm = torch.zeros(2)
        loss_n = loss_fn(margins_norm, gt_norm, labels_norm)
        loss_n.backward()
        self.assertTrue(torch.isfinite(loss_n))
        self.assertGreater(float(margins_norm.grad.abs().max()), 0.05)

        # Case B: Mixed batch with thin 2-pixel scratch in sample 1
        margins_mix = torch.zeros(2, 16, requires_grad=True)
        gt_mix = torch.zeros(2, 1, 56, 56)
        gt_mix[1, 0, 10:12, 10:20] = 1.0  # Thin 2px scratch!
        labels_mix = torch.tensor([0.0, 1.0])
        loss_m = loss_fn(margins_mix, gt_mix, labels_mix)
        loss_m.backward()
        self.assertTrue(torch.isfinite(loss_m))
        # Positive patch gradients should be negative (pushing margins UP), hard neg positive (pushing DOWN)
        self.assertLess(float(margins_mix.grad[1].min()), -0.05)
        self.assertGreater(float(margins_mix.grad[1].max()), 0.05)

    def test_aupro_fpr95_and_size_buckets(self):
        gt_px = np.zeros((4, 40, 40), dtype=np.uint8)
        pr_px = np.random.uniform(0.0, 0.1, size=(4, 40, 40))
        # Two normal images (0, 1), one tiny defect (2: 2x2 = 4/1600 = 0.25%), one large defect (3: 15x15 = 14%)
        gt_px[2, 5:7, 5:7] = 1
        pr_px[2, 5:7, 5:7] = 0.95
        gt_px[3, 10:25, 10:25] = 1
        pr_px[3, 10:25, 10:25] = 0.92

        aupro = calculate_aupro_px(gt_px, pr_px)
        self.assertGreater(aupro, 90.0)
        self.assertLessEqual(aupro, 100.0)

        gt_im = np.array([0, 0, 1, 1])
        pr_im = np.array([0.1, 0.2, 0.85, 0.95])
        self.assertAlmostEqual(calculate_fpr95_im(gt_im, pr_im), 0.0, places=4)

        results = {
            "cls_names": ["candle"] * 4,
            "imgs_masks": list(gt_px),
            "anomaly_maps": list(pr_px),
            "imgs_gts": list(gt_im),
            "anomaly_scores": list(pr_im),
        }
        m = calculate_metric(results, "candle")
        self.assertIn("aupro_px", m)
        self.assertIn("fpr95_im", m)

        buckets = calculate_size_bucket_metrics(results)
        self.assertEqual(buckets["tiny_lt_0.5pct"]["anomalous_images"], 1)
        self.assertEqual(buckets["large_gt_5pct"]["anomalous_images"], 1)
        self.assertEqual(buckets["medium_0.5_to_5pct"]["anomalous_images"], 0)
        self.assertGreater(buckets["tiny_lt_0.5pct"]["aupro_px"], 90.0)
        self.assertEqual(buckets["normal_peak_stats"]["count"], 2)

    def test_end_to_end_training_step_and_latency_benchmark(self):
        """Verify full AdaCLIP training forward+backward in m3_full and latency benchmark."""
        freeze_clip = _TinyFreezeCLIP(image_size=56, patch_size=14, visual_width=32, text_width=24, layers=4)
        freeze_clip.eval()
        for p in freeze_clip.parameters():
            p.requires_grad_(False)

        model = AdaCLIP(
            freeze_clip=freeze_clip,
            text_channel=24,
            visual_channel=32,
            prompting_length=3,
            prompting_depth=2,
            prompting_branch="VL",
            prompting_type="SD",
            use_hsf=False,
            k_clusters=4,
            output_layers=[1, 2, 3, 4],
            device="cpu",
            image_size=56,
            fusion_mode="add",
            peercal_mode="m3_full",
            peer_excl_radius=1,
            peer_k_top=3,
            fix_text_layer0=True,
        )

        # Build dummy trainer-like loss step
        focal = FocalLoss()
        dice = BinaryDiceLoss()
        hnm = HardNegativeMarginLoss(k_hard=3, margin=2.0)

        trainable = [
            p for n, p in model.named_parameters()
            if any(k in n for k in (
                "text_prompter", "visual_prompter", "patch_token_layer",
                "cls_token_layer", "dynamic_visual_prompt_generator",
                "dynamic_text_prompt_generator", "peer_calibrator",
            ))
        ]
        optimizer = torch.optim.AdamW(trainable, lr=1e-3)

        imgs = torch.randn(2, 3, 56, 56)
        gt = torch.zeros(2, 56, 56)
        gt[1, 14:28, 14:28] = 1.0
        is_anom = torch.tensor([0.0, 1.0])

        maps, scores = model(imgs, ["candle", "bottle"], aggregation=False)
        self.assertEqual(len(maps), 5)  # 1 fused + 4 auxiliary layers
        cls_loss = focal(scores, is_anom.unsqueeze(1))
        seg_loss = focal(maps[0], gt) + dice(maps[0][:, 0], 1.0 - gt) + dice(maps[0][1:2, 1], gt[1:2])
        hnm_loss = hnm(model.last_peercal_outputs["fused_patch_margin"], gt, is_anom)
        total = cls_loss + seg_loss + 0.5 * hnm_loss
        optimizer.zero_grad()
        total.backward()
        # Verify layer-0 text static prompt actually received non-zero gradient when fix_text_layer0=True!
        self.assertIsNotNone(model.text_prompter.static_prompts[0].grad)
        self.assertGreater(float(model.text_prompter.static_prompts[0].grad.abs().max()), 0.0)
        optimizer.step()

        # Smoke-test latency benchmark utility on CPU
        class _DummyTrainer:
            device = "cpu"
            peercal_mode = "m3_full"
            learnable_paramter_list = ["peer_calibrator", "patch_token_layer"]
            clip_model = model

        from tools.benchmark_latency import run_latency_benchmark
        with tempfile.TemporaryDirectory() as tmpdir:
            json_out = os.path.join(tmpdir, "bench.json")
            rep = run_latency_benchmark(
                _DummyTrainer(), batch_size=2, image_size=56, warmup=1, iters=2, save_json_path=json_out
            )
            self.assertTrue(os.path.isfile(json_out))
            self.assertEqual(rep["peercal_added_params"], 17)
            self.assertGreater(rep["pure_forward_batch_ms"]["throughput_fps"], 0.0)

    def test_source_split_disjointness_and_no_augmentation_leakage(self):
        """Verify get_source_split_data enforces disjoint classes/paths and disables val aug."""
        import json as _json
        import dataset as ds_pkg
        from dataset.base_dataset import BaseDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            meta = {"train": {}, "test": {}}
            for cls_name in ("carpet", "bottle", "pill"):
                meta["train"][cls_name] = []
                meta["test"][cls_name] = [
                    {"img_path": f"{cls_name}_0.png", "mask_path": "", "cls_name": cls_name, "anomaly": 0},
                    {"img_path": f"{cls_name}_1.png", "mask_path": f"{cls_name}_1_m.png", "cls_name": cls_name, "anomaly": 1},
                ]
            with open(os.path.join(tmpdir, "meta.json"), "w", encoding="utf8") as f:
                _json.dump(meta, f)

            class _MockMVTec(BaseDataset):
                def __init__(self, transform, target_transform, clsnames, aug_rate=0.2, root=tmpdir, training=True):
                    super().__init__(clsnames=clsnames, transform=transform, target_transform=target_transform,
                                     root=root, aug_rate=aug_rate, training=training)

            orig_entry = ds_pkg.dataset_dict["mvtec"]
            ds_pkg.dataset_dict["mvtec"] = (["carpet", "bottle", "pill"], _MockMVTec, tmpdir)
            try:
                split = ds_pkg.get_source_split_data(
                    dataset_type_list=["mvtec"],
                    val_cls_names=["carpet"],
                    transform=None,
                    target_transform=None,
                )
                self.assertEqual(split["train_cls_names"], ["bottle", "pill"])
                self.assertEqual(split["val_cls_names"], ["carpet"])
                self.assertEqual(len(split["train_data"]), 4)
                self.assertEqual(len(split["val_data"]), 2)
                self.assertFalse(split["val_data"].training)
                self.assertEqual(split["val_data"].aug_rate, 0.0)
                # Ensure Source-Train meta_info does NOT even contain 'carpet' (zero combine_img leakage!)
                self.assertNotIn("carpet", split["train_data"].meta_info)
            finally:
                ds_pkg.dataset_dict["mvtec"] = orig_entry


if __name__ == "__main__":
    unittest.main()
