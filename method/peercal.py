"""PeerCal-AdaCLIP: Intra-Image Non-Local Peer Residual Calibration & Cluster-Free Focusing.

Implements the controlled progression and mechanism-falsification modes:
- none:           Original AdaCLIP forward/loss behavior (bit-for-bit compatible).
- b1_clean:       Unified pre-sigmoid multi-layer logit fusion + batch-preserving loss
                  with positive Dice masked to anomalous samples only.
- m1_nprc:        b1_clean + closed-form Non-Local Peer Residual Calibration (16 scalars),
                  retaining legacy HSF for image-level classification.
- m2_cfrp:        m1_nprc + Cluster-Free Residual Pooling (CFRP, 17 scalars total),
                  removing CPU sklearn KMeans HSF and unlocking batch_size > 1.
- m3_full:        m2_cfrp + Hard-Negative Peak & Intra-Image Margin Loss (L_hnm).
- c1_local:       Mechanism control A (SCRA-CLIP CGVA style): replaces non-local peer
                  matching with local 3x3 + 5x5 neighborhood mean reference.
- c2_uniform:     Mechanism control B: replaces similarity-and-normality peer attention
                  with uniform weights over non-local patches.
- m3_lr:          Optional rank-r bottleneck residual projection on orthogonal peer residuals.
- c3_lr_nopeer:   Equal-parameter/equal-loss control for m3_lr without peer residuals.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


PEERCAL_MODES = (
    "none",
    "b1_clean",
    "m1_nprc",
    "m2_cfrp",
    "m3_full",
    "c1_local",
    "c2_uniform",
    "m3_lr",
    "c3_lr_nopeer",
)


def mode_uses_nprc(mode: str) -> bool:
    return mode in ("m1_nprc", "m2_cfrp", "m3_full", "c1_local", "c2_uniform", "m3_lr")


def mode_uses_similarity_attention(mode: str) -> bool:
    return mode in ("m1_nprc", "m2_cfrp", "m3_full", "m3_lr")


def mode_uses_cfrp(mode: str) -> bool:
    return mode in ("m2_cfrp", "m3_full", "c1_local", "c2_uniform", "m3_lr", "c3_lr_nopeer")


def mode_uses_hnm_loss(mode: str) -> bool:
    return mode in ("m3_full", "c1_local", "c2_uniform", "m3_lr", "c3_lr_nopeer")


def mode_uses_bottleneck(mode: str) -> bool:
    return mode in ("m3_lr", "c3_lr_nopeer")


def _inv_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("softplus target must be positive")
    if value > 20.0:
        return float(value)
    return math.log(math.expm1(value))


class LowRankResidualHead(nn.Module):
    """Zero-initialized low-rank bottleneck projection for equal-parameter controls."""

    def __init__(self, dim: int, rank: int = 16):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(x)))


class NonLocalPeerCalibrator(nn.Module):
    """Calibrates patch-text logits via intra-image non-local peer residuals and CFRP.

    Convex combination between absolute cross-modal margin m_sem and peer-residual margin
    m_rel = m_sem - s_peer * m_peer yields:
        m_cal = (1 - lambda) * m_sem + lambda * (m_sem - s_peer * m_peer)
              = m_sem - lambda * s_peer * m_peer.
    """

    def __init__(
        self,
        num_layers: int = 4,
        embed_dim: int = 768,
        mode: str = "m3_full",
        excl_radius: int = 2,
        k_top: int = 10,
        alpha: float = 0.2,
        init_beta: float = 25.0,
        init_gamma: float = 3.0,
        init_lambda: float = 0.6,
        init_kappa: float = 2.0,
        prior_temp_scale: float = 10.0,
        bottleneck_rank: int = 16,
    ):
        super().__init__()
        if mode not in PEERCAL_MODES or mode == "none":
            raise ValueError(f"Invalid NonLocalPeerCalibrator mode: {mode}")
        if excl_radius < 0:
            raise ValueError("excl_radius must be nonnegative")
        if k_top < 1:
            raise ValueError("k_top must be positive")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 < init_lambda < 1.0:
            raise ValueError("init_lambda must be in (0, 1)")

        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.mode = mode
        self.excl_radius = excl_radius
        self.k_top = k_top
        self.alpha = alpha
        self.prior_temp_scale = float(prior_temp_scale)

        self.use_nprc = mode_uses_nprc(mode)
        self.use_sim_attn = mode_uses_similarity_attention(mode)
        self.use_cfrp = mode_uses_cfrp(mode)
        self.use_bottleneck = mode_uses_bottleneck(mode)

        # Layer fusion logits (4 scalars)
        self.layer_eta = nn.Parameter(torch.zeros(num_layers))

        if self.use_sim_attn:
            self.raw_beta = nn.Parameter(
                torch.full((num_layers,), _inv_softplus(init_beta))
            )
            self.raw_gamma = nn.Parameter(
                torch.full((num_layers,), _inv_softplus(init_gamma))
            )
        else:
            self.register_parameter("raw_beta", None)
            self.register_parameter("raw_gamma", None)

        if self.use_nprc:
            init_lam_logit = math.log(init_lambda / (1.0 - init_lambda))
            self.raw_lambda = nn.Parameter(
                torch.full((num_layers,), init_lam_logit)
            )
        else:
            self.register_parameter("raw_lambda", None)

        if self.use_cfrp:
            self.raw_kappa = nn.Parameter(
                torch.tensor(_inv_softplus(init_kappa))
            )
        else:
            self.register_parameter("raw_kappa", None)

        if self.use_bottleneck:
            self.residual_heads = nn.ModuleList(
                [LowRankResidualHead(embed_dim, rank=bottleneck_rank) for _ in range(num_layers)]
            )
        else:
            self.residual_heads = None

        self._spatial_cache: Dict[Tuple[int, int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_spatial_kernels(
        self, side: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (side, self.excl_radius, device)
        if key not in self._spatial_cache:
            total = side * side
            idx = torch.arange(total, device=device)
            coords = torch.stack([idx // side, idx % side], dim=-1)  # (L, 2)
            diff = (coords.unsqueeze(1) - coords.unsqueeze(0)).float()  # (L, L, 2)
            chebyshev = diff.abs().max(dim=-1)[0]  # (L, L), Torch 1.10 compatible
            excl_mask = (chebyshev <= self.excl_radius)
            euclid = (diff * diff).sum(dim=-1).sqrt()
            sigma_d = max(float(side) * 0.40, float(self.excl_radius + 1))
            prox_kernel = torch.exp(-(euclid * euclid) / (2.0 * sigma_d * sigma_d))
            disp_weight = (euclid / max(float(side) * 0.45, 1.0)).clamp(min=0.0, max=1.0)
            self._spatial_cache[key] = (excl_mask, prox_kernel, disp_weight)
        return self._spatial_cache[key]

    @staticmethod
    def _compute_local_context(f_l: torch.Tensor, side: int) -> torch.Tensor:
        """Mechanism control C1: 3x3 + 5x5 local spatial neighborhood mean (CGVA style)."""
        batch, _, channels = f_l.shape
        grid = f_l.transpose(1, 2).contiguous().view(batch, channels, side, side)
        ctx_3 = F.avg_pool2d(grid, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        ctx_5 = F.avg_pool2d(grid, kernel_size=5, stride=1, padding=2, count_include_pad=False)
        ctx = (ctx_3 + ctx_5).view(batch, channels, side * side).transpose(1, 2).contiguous()
        return F.normalize(ctx, dim=-1, eps=1e-6)

    def _compute_peer_reference(
        self,
        layer_idx: int,
        f_l: torch.Tensor,
        m_sem_detached: torch.Tensor,
        excl_mask: torch.Tensor,
        prox_kernel: torch.Tensor,
        disp_weight: torch.Tensor,
        side: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "c1_local":
            f_loc = self._compute_local_context(f_l, side)
            return f_loc, torch.ones_like(m_sem_detached)

        if self.mode == "c2_uniform":
            valid = (~excl_mask).float()  # (L, L)
            denom = valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
            attn_weights = (valid / denom).unsqueeze(0).expand(f_l.shape[0], -1, -1)
            f_uni = F.normalize(torch.bmm(attn_weights, f_l), dim=-1, eps=1e-6)
            rho = (attn_weights * disp_weight.unsqueeze(0)).sum(dim=-1)
            return f_uni, rho

        beta = F.softplus(self.raw_beta[layer_idx])
        gamma = F.softplus(self.raw_gamma[layer_idx])

        scaled_m = m_sem_detached / self.prior_temp_scale
        log_q_norm = F.logsigmoid(-scaled_m).unsqueeze(1)  # (B, 1, L) <= 0
        abn_excess = F.relu(scaled_m).unsqueeze(1)  # (B, 1, L) >= 0
        blob_repulsion = 2.0 * gamma * abn_excess * prox_kernel.unsqueeze(0)  # (B, L, L)

        sim_mat = torch.bmm(f_l, f_l.transpose(1, 2))  # (B, L, L)
        attn_logits = beta * sim_mat + gamma * log_q_norm - blob_repulsion
        attn_logits = attn_logits.masked_fill(excl_mask.unsqueeze(0), -1e9)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        f_peer = F.normalize(torch.bmm(attn_weights, f_l), dim=-1, eps=1e-6)
        # Expected normalized spatial dispersion of matched peers in [0, 1]
        rho = (attn_weights * disp_weight.unsqueeze(0)).sum(dim=-1)
        return f_peer, rho

    def forward(
        self,
        image_feature: torch.Tensor,
        patch_tokens: List[torch.Tensor],
        text_feature: torch.Tensor,
        hsf_module: Optional[nn.Module] = None,
    ) -> Dict[str, object]:
        """Compute calibrated patch margins, layer margins, and image anomaly probabilities."""
        if len(patch_tokens) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} patch token layers, got {len(patch_tokens)}"
            )

        with torch.cuda.amp.autocast(enabled=False):
            img_feat = F.normalize(image_feature.float(), dim=-1, eps=1e-6)
            txt_feat = text_feature.float()
            d_text = txt_feat[:, :, 1] - txt_feat[:, :, 0]  # (B, C), t_A - t_N

            _, num_patches, _ = patch_tokens[0].shape
            side = int(round(math.sqrt(num_patches)))
            if side * side != num_patches:
                raise ValueError(f"Patch count {num_patches} is not a square grid")
            excl_mask, prox_kernel, disp_weight = self._get_spatial_kernels(side, img_feat.device)

            cal_margins: List[torch.Tensor] = []
            sem_logits_2ch: List[torch.Tensor] = []

            for l_idx, raw_tokens in enumerate(patch_tokens):
                f_l = F.normalize(raw_tokens.float(), dim=-1, eps=1e-6)  # (B, L, C)
                m_sem = 100.0 * torch.einsum("blc,bc->bl", f_l, d_text)  # (B, L)

                if not self.use_nprc and self.HSF_needed(hsf_module):
                    sem_logits_2ch.append(100.0 * torch.bmm(f_l, txt_feat))

                if self.use_nprc:
                    f_peer, rho_disp = self._compute_peer_reference(
                        l_idx, f_l, m_sem.detach(), excl_mask, prox_kernel, disp_weight, side
                    )
                    s_peer = (f_l * f_peer).sum(dim=-1).clamp(min=0.0, max=1.0)
                    m_peer = 100.0 * torch.einsum("blc,bc->bl", f_peer, d_text)
                    lam = torch.sigmoid(self.raw_lambda[l_idx])
                    # When peer is semantically normal (m_peer <= 0), full contrast boost applies (w=1);
                    # when peer is positive (m_peer > 0), weight suppression by spatial dispersion rho_disp
                    # so dispersed repeating normal textures cancel while compact lesions never self-hollow.
                    eff_weight = torch.where(m_peer > 0.0, rho_disp, torch.ones_like(rho_disp))
                    m_cal = m_sem - lam * s_peer * eff_weight * m_peer

                    if self.use_bottleneck and self.residual_heads is not None:
                        ortho_res = f_l - s_peer.unsqueeze(-1) * f_peer
                        delta_feat = self.residual_heads[l_idx](ortho_res)
                        m_cal = m_cal + 100.0 * torch.einsum("blc,bc->bl", delta_feat, d_text)

                    if not self.use_cfrp and hsf_module is not None:
                        half = 0.5 * m_cal
                        sem_logits_2ch.append(torch.stack([-half, half], dim=-1))
                elif self.mode == "c3_lr_nopeer" and self.residual_heads is not None:
                    f_adapted = F.normalize(f_l + self.residual_heads[l_idx](f_l), dim=-1, eps=1e-6)
                    m_cal = 100.0 * torch.einsum("blc,bc->bl", f_adapted, d_text)
                else:
                    m_cal = m_sem

                cal_margins.append(m_cal)

            pi = torch.softmax(self.layer_eta, dim=0)
            m_bar = sum(pi[i] * cal_margins[i] for i in range(self.num_layers))  # (B, L)

            if self.use_cfrp:
                kappa = F.softplus(self.raw_kappa)
                focus_w = torch.softmax(kappa * m_bar, dim=-1).unsqueeze(-1)  # (B, L, 1)
                f_focus = sum(
                    pi[i] * (focus_w * F.normalize(patch_tokens[i].float(), dim=-1, eps=1e-6)).sum(dim=1)
                    for i in range(self.num_layers)
                )
                f_focus = F.normalize(f_focus, dim=-1, eps=1e-6)
                f_img = F.normalize((1.0 - self.alpha) * img_feat + self.alpha * f_focus, dim=-1, eps=1e-6)
                s_global = torch.sigmoid(100.0 * (f_img * d_text).sum(dim=-1))

                p_bar = torch.sigmoid(m_bar)
                k = min(self.k_top, num_patches)
                s_local = torch.topk(p_bar, k=k, dim=-1).values.mean(dim=-1)
                score_abn = (0.5 * (s_global + s_local)).clamp(min=1e-6, max=1.0 - 1e-6)
            else:
                if hsf_module is not None:
                    clustered = hsf_module.forward(
                        [F.normalize(t.float(), dim=-1, eps=1e-6) for t in patch_tokens],
                        sem_logits_2ch,
                    )
                    cur_img = F.normalize(
                        self.alpha * clustered.float() + (1.0 - self.alpha) * img_feat,
                        dim=-1,
                        eps=1e-6,
                    )
                else:
                    cur_img = img_feat
                score_abn = torch.sigmoid(100.0 * (cur_img * d_text).sum(dim=-1)).clamp(
                    min=1e-6, max=1.0 - 1e-6
                )

            return {
                "fused_patch_margin": m_bar,
                "layer_patch_margins": cal_margins,
                "score_abn": score_abn,
                "layer_weights": pi.detach(),
            }

    def HSF_needed(self, hsf_module: Optional[nn.Module]) -> bool:
        return (not self.use_cfrp) and (hsf_module is not None)
