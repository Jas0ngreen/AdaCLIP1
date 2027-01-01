import math
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F


PROTOTYPE_MODES = ("single", "uniform", "image", "patch", "local")
DEFAULT_LOCAL_KERNEL_SIZE = 3
LOCAL_KERNEL_SIZES = (3, 5, 7)
DEFAULT_LOCAL_RESIDUAL_COUNT = 3
LOCAL_RESIDUAL_COUNTS = (1, 3)


def validate_local_prototype_options(mode, local_kernel_size, local_residual_count):
    if type(local_kernel_size) is not int or local_kernel_size not in LOCAL_KERNEL_SIZES:
        raise ValueError(f"Local prototype kernel size must be one of {LOCAL_KERNEL_SIZES}")
    if local_kernel_size != DEFAULT_LOCAL_KERNEL_SIZE and mode != "local":
        raise ValueError("--prototype_local_kernel_size requires --prototype_mode local")
    if type(local_residual_count) is not int or local_residual_count not in LOCAL_RESIDUAL_COUNTS:
        raise ValueError(f"Local prototype residual count must be one of {LOCAL_RESIDUAL_COUNTS}")
    if local_residual_count != DEFAULT_LOCAL_RESIDUAL_COUNT and mode != "local":
        raise ValueError("--prototype_local_residual_count requires --prototype_mode local")


def prototype_variant(mode, local_kernel_size, local_residual_count=DEFAULT_LOCAL_RESIDUAL_COUNT):
    validate_local_prototype_options(mode, local_kernel_size, local_residual_count)
    variant = mode
    if local_kernel_size != DEFAULT_LOCAL_KERNEL_SIZE:
        variant = f"{variant}_k{local_kernel_size}"
    if local_residual_count != DEFAULT_LOCAL_RESIDUAL_COUNT:
        variant = f"{variant}_r{local_residual_count}"
    return variant


def prototype_checkpoint_options(checkpoint):
    return {
        "local_kernel_size": checkpoint.get("local_kernel_size", DEFAULT_LOCAL_KERNEL_SIZE),
        "local_residual_count": checkpoint.get("local_residual_count", DEFAULT_LOCAL_RESIDUAL_COUNT),
    }


class TextPrototypeAdapter(nn.Module):
    """Apply spatially routed residuals to the abnormal text match."""

    def __init__(self, dimension, mode, local_kernel_size=DEFAULT_LOCAL_KERNEL_SIZE,
                 local_residual_count=DEFAULT_LOCAL_RESIDUAL_COUNT):
        super().__init__()
        if mode not in PROTOTYPE_MODES:
            raise ValueError(f"Unknown prototype mode: {mode}")
        validate_local_prototype_options(mode, local_kernel_size, local_residual_count)
        self.mode = mode
        self.local_kernel_size = local_kernel_size
        self.local_residual_count = local_residual_count
        self.mean_patch_routing = False
        if mode == "local":
            count = local_residual_count
        else:
            count = 1 if mode == "single" else 3
        self.down = nn.ModuleList(nn.Linear(dimension, 8, bias=False) for _ in range(count))
        self.up = nn.ModuleList(nn.Linear(8, dimension, bias=False) for _ in range(count))
        for layer in self.up:
            nn.init.zeros_(layer.weight)
        if mode in ("image", "patch", "local"):
            self.router = nn.Sequential(
                nn.Linear(2 * dimension, 64), nn.GELU(), nn.Linear(64, count + 1)
            )
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)

    def forward(self, patch_layers, text_features, image_features, base_logits):
        with torch.cuda.amp.autocast(enabled=False):
            abnormal = text_features[..., 1].float()
            unit_abnormal = F.normalize(abnormal, dim=-1)
            directions = [
                F.normalize(abnormal + up(down(abnormal)), dim=-1) - unit_abnormal
                for down, up in zip(self.down, self.up)
            ]
            if self.mode != "single":
                directions.insert(0, torch.zeros_like(abnormal))
            directions = torch.stack(directions, dim=-1)

            if self.mode == "image":
                image = image_features.float().unsqueeze(1)
                weights = self._route(image, torch.zeros_like(image))

            adapted_logits = []
            for patches, logits in zip(patch_layers, base_logits):
                patches = patches.float()
                scores = 100.0 * (patches @ directions)
                if self.mode in ("local", "patch"):
                    difference = torch.zeros_like(patches)
                    if self.mode == "local":
                        batch, count, dimension = patches.shape
                        side = math.isqrt(count)
                        grid = patches.transpose(1, 2).reshape(batch, dimension, side, side)
                        neighborhood = F.avg_pool2d(
                            grid, self.local_kernel_size, stride=1,
                            padding=self.local_kernel_size // 2, count_include_pad=False,
                        )
                        difference = patches - neighborhood.flatten(2).transpose(1, 2)
                    weights = self._route(patches, difference)
                    if self.mean_patch_routing:
                        # Each image and feature layer keeps its own mean routing probabilities.
                        weights = weights.mean(dim=1, keepdim=True)

                if self.mode in ("single", "uniform"):
                    correction = scores.mean(dim=-1, keepdim=True)
                else:
                    correction = (weights * scores).sum(dim=-1, keepdim=True)
                abnormal_logit = (logits[..., 1:2].float() + correction).to(logits.dtype)
                adapted_logits.append(torch.cat((logits[..., :1], abnormal_logit), dim=-1))
            return adapted_logits

    def _route(self, features, difference):
        return self.router(torch.cat((features, difference), dim=-1)).softmax(dim=-1)


def prototype_baseline_signature(args):
    digest = sha256()
    with open(args.ckt_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    fields = ("model", "fusion_mode", "image_size", "prompting_type", "prompting_branch",
              "prompting_length", "prompting_depth", "use_hsf", "k_clusters")
    return {"checkpoint_sha256": digest.hexdigest(), **{field: getattr(args, field) for field in fields}}
