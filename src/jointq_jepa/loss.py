"""Mean squared reconstruction error and per-property boundary supervision."""

import math

import torch
from torch.nn import functional as F


DEFAULT_BOUNDARY_LOSS = {
    "edge_weight": 0.05,
    "edge_kappa": 0.1,
    "edge_positive_weight": 4.0,
    "dice_weight": 1.0,
}


def _maps(x, name):
    if not torch.is_tensor(x) or x.ndim != 4 or x.shape[1] != 2:
        raise ValueError(f"{name} must be a [B,2,x,z] tensor")
    if x.shape[0] < 1 or min(x.shape[-2:]) < 1 or not x.is_floating_point():
        raise ValueError(f"{name} requires nonempty floating-point spatial axes")


def _gaussian(x):
    """Separable sigma-one Gaussian; reflection with a three-sigma radius."""
    for axis in (-2, -1):
        radius = min(3, x.shape[axis] - 1)
        if not radius:
            continue
        positions = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        kernel = torch.exp(-0.5 * positions.square())
        kernel = kernel / kernel.sum()
        shape = (1, 1, -1, 1) if axis == -2 else (1, 1, 1, -1)
        kernel = kernel.reshape(shape).expand(x.shape[1], 1, *kernel.reshape(shape).shape[-2:])
        padding = (0, 0, radius, radius) if axis == -2 else (radius, radius, 0, 0)
        x = F.conv2d(F.pad(x, padding, mode="reflect"), kernel, groups=x.shape[1])
    return x


def _sobel(x):
    """Normalized Sobel derivatives via paired differences (zero on constants)."""
    # The normal training maps are 128x256.  Replication handles a singleton
    # test axis, on which a spatial derivative cannot be observed.
    p = F.pad(x, (1, 1, 0, 0), mode="reflect" if x.shape[-1] > 1 else "replicate")
    p = F.pad(p, (0, 0, 1, 1), mode="reflect" if x.shape[-2] > 1 else "replicate")
    dz = (
        (p[..., :-2, 2:] - p[..., :-2, :-2])
        + 2 * (p[..., 1:-1, 2:] - p[..., 1:-1, :-2])
        + (p[..., 2:, 2:] - p[..., 2:, :-2])
    ) / 8
    dx = (
        (p[..., 2:, :-2] - p[..., :-2, :-2])
        + 2 * (p[..., 2:, 1:-1] - p[..., :-2, 1:-1])
        + (p[..., 2:, 2:] - p[..., :-2, 2:])
    ) / 8
    return dx, dz


def soft_edges(target_normalized, kappa=0.1):
    """Independent SoS/ATT soft edges: 1-exp(-|Sobel(Gaussian(GT))|/kappa).

    Target values are normalized by the existing training property standard
    deviations.  No common edge label is inferred across the two properties.
    """
    _maps(target_normalized, "target_normalized")
    if not math.isfinite(float(kappa)) or kappa <= 0:
        raise ValueError("kappa must be finite and positive")
    with torch.autocast(device_type=target_normalized.device.type, enabled=False):
        dx, dz = _sobel(_gaussian(target_normalized.float()))
        magnitude = torch.linalg.vector_norm(torch.stack((dx, dz), dim=0), dim=0)
        return -torch.expm1(-magnitude / float(kappa))


def loss_maps(pred, target):
    """Average the two property MSEs over all pixels of normalized maps."""
    _maps(pred, "maps")
    _maps(target, "target")
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes must agree")
    return F.mse_loss(pred.float(), target.float())


def regression_loss(output, target_normalized, cfg=None):
    """Joint MSE + weighted boundary loss. Empty targets contribute only BCE."""
    pred, logits = output["maps"], output["edge_logits"]
    if logits.shape != pred.shape:
        raise ValueError("Each property needs a matching boundary logit map")
    opts = (cfg or {}).get("boundary_loss", {})
    unknown = set(opts).difference(DEFAULT_BOUNDARY_LOSS)
    if unknown:
        raise ValueError(f"Unknown boundary options: {sorted(unknown)}")
    options = {**DEFAULT_BOUNDARY_LOSS, **opts}
    if any(not math.isfinite(v) or v < 0 for v in options.values()):
        raise ValueError("Boundary parameters must be finite and nonnegative")
    if options["edge_positive_weight"] < 1:
        raise ValueError("Positive weight must be at least 1")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        target = target_normalized.detach().float()
        base = loss_maps(pred, target)
        logits = logits.float()
        edge_target = soft_edges(target, options["edge_kappa"])
        weights = 1 + (float(options["edge_positive_weight"]) - 1) * edge_target
        bce_pixels = F.binary_cross_entropy_with_logits(logits, edge_target, reduction="none")
        bce = ((bce_pixels * weights).sum((-2, -1)) / weights.sum((-2, -1))).mean()
        probability = logits.sigmoid()
        numerator = 2 * (probability * edge_target).sum((-2, -1))
        denominator = probability.square().sum((-2, -1)) + edge_target.square().sum((-2, -1))
        dice_each = 1 - (numerator + 1e-6) / (denominator + 1e-6)
        nonempty = edge_target.sum((-2, -1)) > 1e-4
        dice = (dice_each * nonempty).sum() / nonempty.sum().clamp_min(1)
        edge = bce + float(options["dice_weight"]) * dice
        total = base + options["edge_weight"] * edge
    return total, {
        "mse": base.detach(),
        "edge_bce": bce.detach(),
        "edge_dice": dice.detach(),
        "edge_loss": edge.detach(),
    }
