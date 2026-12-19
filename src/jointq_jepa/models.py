"""JointQ-JEPA layers, acquisition masks, encoders, SSL and joint-map decoder."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


# --- Shared layers ---
# Shared convolution block; parameter names retain checkpoint compatibility.


class Conv(nn.Sequential):
    def __init__(self, a, b, stride=1):
        super().__init__(
            nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(math.gcd(b, 8), b),
            nn.GELU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.GroupNorm(math.gcd(b, 8), b),
            nn.GELU(),
        )


# --- Acquisition-grid masking ---
# Each visible context is the complement of the union of its target blocks.

DEFAULT_MASK_CONFIG = {
    "targets": 4,
    "scale": [0.25, 0.35],
    "minimum_context_fraction": 0.1,
    "retries": 64,
    "strategies": ["depth_band", "lateral_stripe", "rectangle"],
}


def _uniform(generator):
    # Sampling on the generator's device also permits a CPU generator when the
    # model/input live on CUDA. Only the completed masks move to the IQ device.
    device = generator.device if generator is not None else "cpu"
    return float(torch.rand((), generator=generator, device=device).item())


def _integer(low, high, generator):
    return low + min(int(_uniform(generator) * (high - low)), high - low - 1)


def _block(grid_shape, strategy, fraction, generator):
    rows, cols = grid_shape
    if strategy == "depth_band":
        height, width = max(1, round(rows * fraction)), cols
    elif strategy == "lateral_stripe":
        height, width = rows, max(1, round(cols * fraction))
    else:
        # Aspect ratios refer to fractions of each acquisition axis, so the
        # long time axis does not force every rectangle into a thin stripe.
        aspect = math.exp(math.log(0.5) + _uniform(generator) * math.log(4.0))
        height = max(1, min(rows, round(rows * math.sqrt(fraction / aspect))))
        width = max(1, min(cols, round(cols * math.sqrt(fraction * aspect))))
    top = _integer(0, rows - height + 1, generator)
    left = _integer(0, cols - width + 1, generator)
    block = torch.zeros((rows, cols), dtype=torch.bool)
    block[top : top + height, left : left + width] = True
    return block.flatten()


def validate_masks(masks, batch_size, num_tokens, device=None):
    """Validate disjoint context/target data access; preserve target overlaps."""
    if not isinstance(masks, dict) or "context" not in masks or "targets" not in masks:
        raise ValueError("masks must contain boolean context and targets tensors")
    context, targets = masks["context"], masks["targets"]
    if context.dtype != torch.bool or targets.dtype != torch.bool:
        raise ValueError("mask tensors must have boolean dtype")
    if tuple(context.shape) != (batch_size, num_tokens):
        raise ValueError("context shape must be (batch, tokens)")
    if targets.ndim != 3 or targets.shape[0] != batch_size or targets.shape[2] != num_tokens:
        raise ValueError("targets shape must be (batch, blocks, tokens)")
    if targets.shape[1] < 1 or not bool(targets.any(dim=-1).all()):
        raise ValueError("every sample and target block must contain a target")
    if not bool(context.any(dim=-1).all()):
        raise ValueError("every sample must retain visible context")
    if not torch.equal(context, ~targets.any(dim=1)):
        raise ValueError("context must equal each sample's own target-union complement")
    return {"context": context.to(device=device), "targets": targets.to(device=device)}


def sample_masks(batch_size, grid_shape, cfg=None, generator=None, device=None):
    """Draw rectangular target blocks and their exact per-sample complement.

    Block extents round to patch counts; nominal scales are consequently
    quantized, particularly across Feigin's four receiver-axis patches.
    Impossible configurations raise rather than silently changing the policy.
    """
    config = dict(DEFAULT_MASK_CONFIG)
    if cfg is not None:
        config.update(cfg)
    rows, cols = map(int, grid_shape)
    count, retries = int(config["targets"]), int(config["retries"])
    low, high = map(float, config["scale"])
    minimum = float(config["minimum_context_fraction"])
    strategies = config["strategies"]
    if batch_size < 1 or rows < 1 or cols < 1 or rows * cols < 2:
        raise ValueError("masks require a positive batch and at least two patches")
    if count < 1 or retries < 1 or not (0 < low <= high < 1) or not (0 < minimum < 1):
        raise ValueError("invalid target count, retry count, scale, or context fraction")
    if not strategies or any(s not in DEFAULT_MASK_CONFIG["strategies"] for s in strategies):
        raise ValueError("unknown or empty mask strategies")
    targets, contexts = [], []
    minimum_count = math.ceil(minimum * rows * cols)
    for _ in range(batch_size):
        for _attempt in range(retries):
            blocks = []
            for _target in range(count):
                strategy = strategies[_integer(0, len(strategies), generator)]
                fraction = low + _uniform(generator) * (high - low)
                blocks.append(_block((rows, cols), strategy, fraction, generator))
            block_tensor = torch.stack(blocks)
            context = ~block_tensor.any(dim=0)
            if int(context.sum()) >= minimum_count:
                targets.append(block_tensor)
                contexts.append(context)
                break
        else:
            raise RuntimeError("could not sample targets with the configured minimum context")
    return validate_masks(
        {"context": torch.stack(contexts), "targets": torch.stack(targets)},
        batch_size,
        rows * cols,
        device,
    )


def pack_indices(mask):
    """Gather per-sample variable lengths, padding only with invalid index zero."""
    if mask.ndim != 2 or mask.dtype != torch.bool or not bool(mask.any(dim=1).all()):
        raise ValueError("packing requires a nonempty boolean mask per sample")
    lengths = mask.sum(dim=1)
    maximum = int(lengths.max().item())
    indices = torch.zeros((mask.shape[0], maximum), dtype=torch.long, device=mask.device)
    valid = torch.arange(maximum, device=mask.device)[None, :] < lengths[:, None]
    for sample in range(mask.shape[0]):
        selected = torch.nonzero(mask[sample], as_tuple=False).flatten()
        indices[sample, : selected.numel()] = selected
    return indices, valid


# Based on Sode & Pinton, arXiv:2607.22351v1, sections II-D--H and appendices
# A/B/G. Each input has one plane wave and a per-sample context.
#
# The paper does not specify the residual at the conjugate-product transition.
# Here the attention residual is phase-equivariant; the invariant conjugate
# product REPLACES that stream. Adding the equivariant stream across that
# transition would destroy the claimed invariance. All complex learned maps
# have no bias, and complex normalization has real scale with no offset.

DEFAULT_MODEL_CONFIG = {
    "input_shape": [2048, 64],
    "patch_size": [16, 16],
    "complex_dim": 192,
    "real_depth": 11,
    "heads": 6,
    "mlp_ratio": 4,
    "predictor_width": 384,
    "predictor_depth": 6,
    "output_shape": [128, 256],
    "gradient_checkpointing": False,
    "dropout": 0.0,
}


def _complex(real, imaginary):
    # Complex arithmetic stays float32 under CUDA autocast; real projections
    # and fused SDPA remain eligible for the selected autocast dtype.
    if real.dtype in (torch.float16, torch.bfloat16):
        real, imaginary = real.float(), imaginary.float()
    return torch.complex(real, imaginary)


def _zero_padding(x, valid):
    return x if valid is None else x * valid.unsqueeze(-1).to(x.dtype)


def _positions(indices, grid_shape):
    return torch.stack((indices // grid_shape[1], indices % grid_shape[1]), dim=-1)


def _gather(x, indices):
    return torch.gather(x, 1, indices[..., None].expand(-1, -1, x.shape[-1]))


class ComplexLinear(nn.Module):
    """Bias-free Cauchy-Riemann map with separately stored real parameters."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight_real = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_imag = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.trunc_normal_(self.weight_real, std=0.02 / math.sqrt(2))
        nn.init.trunc_normal_(self.weight_imag, std=0.02 / math.sqrt(2))

    def forward(self, x):
        real = F.linear(x.real, self.weight_real) - F.linear(x.imag, self.weight_imag)
        imaginary = F.linear(x.real, self.weight_imag) + F.linear(x.imag, self.weight_real)
        return _complex(real, imaginary)


class ComplexLayerNorm(nn.Module):
    """Complex centering/RMS normalization, exactly global-phase equivariant."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = (centered.real.square() + centered.imag.square()).mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.scale


class ComplexPatchEmbed(nn.Module):
    """Nonoverlapping complex strided convolution via patch-unfold/linear.

    Gather raw visible patches *before* the learned map so hidden target
    features are never computed by, or passed into, the student encoder.
    """

    def __init__(self, input_shape, patch_size, dim):
        super().__init__()
        self.input_shape, self.patch_size = tuple(input_shape), tuple(patch_size)
        self.projection = ComplexLinear(math.prod(self.patch_size), dim)

    def forward(self, iq, indices=None, valid=None):
        if iq.ndim != 4 or iq.shape[1] != 2 or tuple(iq.shape[-2:]) != self.input_shape:
            raise ValueError("IQ shape must be (batch, 2, time, receiver) matching input_shape")
        if not iq.is_floating_point():
            raise ValueError("IQ must contain real floating-point I and Q channels")
        patches = F.unfold(iq, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        area = math.prod(self.patch_size)
        if indices is not None:
            patches = _gather(patches, indices)
            patches = _zero_padding(patches, valid)
        tokens = _complex(patches[..., :area], patches[..., area:])
        return _zero_padding(self.projection(tokens), valid)


def complex_rope(x, positions):
    """2D phase rotation of B,H,N,D complex queries/keys at original positions."""
    dim = x.shape[-1]
    if dim % 2:
        raise ValueError("complex head width must be even for two-dimensional RoPE")
    half = dim // 2
    frequency = 10000.0 ** (-torch.arange(half, device=x.device, dtype=x.real.dtype) / half)
    angles = torch.cat(
        (positions[..., 0, None] * frequency, positions[..., 1, None] * frequency), dim=-1
    ).unsqueeze(1)
    return x * _complex(angles.cos(), angles.sin())


def real_rope(x, positions):
    """Real rotate-half RoPE, independently for time and receiver axes."""
    dim = x.shape[-1]
    if dim % 4:
        raise ValueError("real head width must be divisible by four for 2D RoPE")
    axis_dim, pairs = dim // 2, dim // 4
    frequency = 10000.0 ** (-torch.arange(pairs, device=x.device, dtype=torch.float32) / pairs)
    parts = []
    for axis in range(2):
        value = x[..., axis * axis_dim : (axis + 1) * axis_dim]
        angle = (positions[..., axis, None].float() * frequency).unsqueeze(1)
        cosine, sine = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        first, second = value[..., :pairs], value[..., pairs:]
        parts.append(torch.cat((first * cosine - second * sine, first * sine + second * cosine), dim=-1))
    return torch.cat(parts, dim=-1)


def normalize_complex_vector(x, eps=1e-6):
    """Unit complex head-vector magnitude per token, preserving global phase.

    Appendix B specifies magnitude-normalized queries and keys. Clamp the
    squared norm before its square root to keep zero-vector gradients finite;
    this is division by max(complex-vector magnitude, eps).
    """
    squared_norm = (x.real.square() + x.imag.square()).sum(dim=-1, keepdim=True)
    return x * torch.rsqrt(squared_norm.clamp_min(eps * eps))


def hermitian_attention(q, k, v, valid=None, dropout=0.0, training=False, fused=True):
    """Exact real SDPA reduction with the COMPLEX head dimension score scale.

    q/k/v have B,H,N,D complex layout. valid masks keys; padded queries are
    zeroed by the caller. ``fused=False`` is a numerical reference for tests.
    """
    scale = q.shape[-1] ** -0.5
    if fused:
        query = torch.cat((q.real, q.imag), dim=-1)
        key = torch.cat((k.real, k.imag), dim=-1)
        value = torch.cat((v.real, v.imag), dim=-1)
        key_mask = None if valid is None else valid[:, None, None, :]
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=key_mask,
            dropout_p=dropout if training else 0.0,
            scale=scale,
        )
        return _complex(out[..., : v.shape[-1]], out[..., v.shape[-1] :])
    scores = (q @ k.conj().transpose(-2, -1)).real * scale
    if valid is not None:
        scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
    weights = scores.softmax(dim=-1)
    weights = F.dropout(weights, p=dropout, training=training)
    return weights.to(v.dtype) @ v


class HermitianAttention(nn.Module):
    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv, self.projection = ComplexLinear(dim, 3 * dim), ComplexLinear(dim, dim)
        self.dropout = dropout

    def forward(self, x, positions, valid=None):
        batch, count, dim = x.shape
        qkv = self.qkv(x).reshape(batch, count, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = complex_rope(q, positions), complex_rope(k, positions)
        q, k = normalize_complex_vector(q), normalize_complex_vector(k)
        out = hermitian_attention(q, k, v, valid, self.dropout, self.training)
        out = out.transpose(1, 2).reshape(batch, count, dim)
        return _zero_padding(self.projection(out), valid)


class ConjugateProductFFN(nn.Module):
    def __init__(self, dim, mlp_ratio):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.u, self.w = ComplexLinear(dim, hidden), ComplexLinear(dim, hidden)
        self.norm, self.projection = ComplexLayerNorm(hidden), ComplexLinear(hidden, dim)

    def forward(self, x):
        product = self.u(x) * self.w(x).conj()
        return self.projection(self.norm(product))


class ComplexFrontBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.norm_attention = ComplexLayerNorm(dim)
        self.attention = HermitianAttention(dim, heads, dropout)
        self.norm_ffn = ComplexLayerNorm(dim)
        self.ffn = ConjugateProductFFN(dim, mlp_ratio)

    def attention_stream(self, x, positions, valid=None):
        return _zero_padding(x + self.attention(self.norm_attention(x), positions, valid), valid)

    def forward(self, x, positions, valid=None):
        equivariant = self.attention_stream(x, positions, valid)
        # No equivariant residual is added to the invariant product output.
        return _zero_padding(self.ffn(self.norm_ffn(equivariant)), valid)


class RealAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv, self.projection = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x, positions, valid=None):
        batch, count, dim = x.shape
        qkv = self.qkv(x).reshape(batch, count, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = real_rope(q, positions), real_rope(k, positions)
        key_mask = None if valid is None else valid[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(batch, count, dim)
        return _zero_padding(self.projection(out), valid)


class RealBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.norm_attention, self.norm_ffn = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = RealAttention(dim, heads, dropout)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, positions, valid=None):
        x = _zero_padding(x + self.attention(self.norm_attention(x), positions, valid), valid)
        return _zero_padding(x + self.ffn(self.norm_ffn(x)), valid)


class _HermitianEncoder(nn.Module):
    def __init__(self, model_cfg=None):
        super().__init__()
        self.config = dict(DEFAULT_MODEL_CONFIG)
        if model_cfg is not None:
            self.config.update(model_cfg)
        self.input_shape, self.patch_size = (
            tuple(self.config["input_shape"]),
            tuple(self.config["patch_size"]),
        )
        if (
            len(self.input_shape) != 2
            or len(self.patch_size) != 2
            or any(p < 1 or s < 1 or s % p for s, p in zip(self.input_shape, self.patch_size))
        ):
            raise ValueError("positive input axes must divide exactly into nonoverlapping patches")
        self.grid_shape = tuple(s // p for s, p in zip(self.input_shape, self.patch_size))
        self.num_tokens = math.prod(self.grid_shape)
        dim, heads = int(self.config["complex_dim"]), int(self.config["heads"])
        if dim < 1 or heads < 1 or dim % heads or (dim // heads) % 2:
            raise ValueError("complex_dim must give an even complex width per head")
        if int(self.config["real_depth"]) < 0 or float(self.config["mlp_ratio"]) <= 0:
            raise ValueError("invalid depth or MLP ratio")
        dropout = float(self.config["dropout"])
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.output_dim = dim * 2
        self.gradient_checkpointing = bool(self.config["gradient_checkpointing"])
        self.patch_embed = ComplexPatchEmbed(self.input_shape, self.patch_size, dim)
        self.front = ComplexFrontBlock(dim, heads, self.config["mlp_ratio"], dropout)
        self.blocks = nn.ModuleList(
            [
                RealBlock(self.output_dim, heads, self.config["mlp_ratio"], dropout)
                for _ in range(int(self.config["real_depth"]))
            ]
        )
        self.norm = nn.LayerNorm(self.output_dim)


class _LatentPredictor(nn.Module):
    """Predict each block using context latents and learned position queries."""

    def __init__(self, encoder_dim, config):
        super().__init__()
        width, heads = int(config["predictor_width"]), int(config["heads"])
        if width < 1 or width % heads or (width // heads) % 4 or int(config["predictor_depth"]) < 1:
            raise ValueError("predictor requires positive depth and real head width divisible by four")
        self.context_projection = nn.Linear(encoder_dim, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                RealBlock(width, heads, config["mlp_ratio"], config["dropout"])
                for _ in range(int(config["predictor_depth"]))
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.gradient_checkpointing = bool(config["gradient_checkpointing"])


class _TeacherStudent(nn.Module):
    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum):
        if not 0 <= momentum <= 1:
            raise ValueError("teacher momentum must be in [0, 1]")
        for target, source in zip(self.teacher.parameters(), self.student.parameters()):
            target.mul_(momentum).add_(source, alpha=1 - momentum)
        for target, source in zip(self.teacher.buffers(), self.student.buffers()):
            if target.is_floating_point():
                target.mul_(momentum).add_(source, alpha=1 - momentum)
            else:
                target.copy_(source)


# Intermediate features use zero-based indices into the real-valued blocks.
DEEP_LAYER_INDICES = (2, 5, 8, 10)


class EnvelopeEncoder(_HermitianEncoder):
    """Preserve the complex front end; add pointwise envelope patch features.

    The real envelope projection uses precisely the same nonoverlapping patch
    layout and gathered visible indices as the complex branch. Hidden patches
    are never inputs to a learned student projection. Four independently
    normalized real-layer outputs are exposed for SSL and downstream fusion.
    """

    layer_indices = DEEP_LAYER_INDICES

    def __init__(self, model_cfg=None):
        super().__init__(model_cfg)
        if len(self.blocks) != 11:
            raise ValueError("EnvelopeEncoder keeps the fixed 11-real-block backbone")
        self.envelope_projection = nn.Linear(math.prod(self.patch_size), self.output_dim)
        self.intermediate_norms = nn.ModuleList(
            [nn.LayerNorm(self.output_dim) for _ in self.layer_indices[:-1]]
        )
        # Descriptive aliases for downstream decoders. They are not additional
        # modules or state-dict entries.
        self.grid_size, self.dim = self.grid_shape, self.output_dim

    def _visible_indices(self, iq, indices, valid):
        if indices is None:
            if valid is not None:
                raise ValueError("valid requires explicit visible token indices")
            indices = torch.arange(self.num_tokens, device=iq.device)[None, :].expand(iq.shape[0], -1)
        else:
            if indices.ndim != 2 or indices.shape[0] != iq.shape[0] or indices.dtype != torch.long:
                raise ValueError("indices must be (batch, visible tokens) int64")
            if indices.shape[1] == 0 or bool((indices < 0).any()) or bool((indices >= self.num_tokens).any()):
                raise ValueError("visible token indices are empty or out of bounds")
            if valid is None:
                valid = torch.ones_like(indices, dtype=torch.bool)
            if valid.shape != indices.shape or valid.dtype != torch.bool or not bool(valid.any(dim=1).all()):
                raise ValueError("valid must be boolean with at least one visible token per sample")
        return indices, valid

    def _envelope_tokens(self, iq, indices, valid):
        # vector_norm has a finite zero-vector derivative, unlike an unguarded
        # sqrt(I**2 + Q**2). This transform is strictly pointwise: it cannot
        # spread a hidden patch's contents into visible patch inputs.
        envelope = torch.linalg.vector_norm(iq.float(), dim=1, keepdim=True).log1p()
        patches = F.unfold(envelope, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        patches = _zero_padding(_gather(patches, indices), valid)
        return _zero_padding(self.envelope_projection(patches), valid)

    def forward_layers(self, iq, indices=None, valid=None):
        indices, valid = self._visible_indices(iq, indices, valid)
        positions = _positions(indices, self.grid_shape)
        tokens = self.patch_embed(iq, indices, valid)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            tokens = checkpoint(self.front, tokens, positions, valid, use_reentrant=False)
        else:
            tokens = self.front(tokens, positions, valid)
        tokens = torch.cat((tokens.real, tokens.imag), dim=-1)
        tokens = _zero_padding(tokens + self._envelope_tokens(iq, indices, valid), valid)
        outputs = []
        for index, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, positions, valid, use_reentrant=False)
            else:
                tokens = block(tokens, positions, valid)
            if index in self.layer_indices:
                norm = self.norm if index == self.layer_indices[-1] else self.intermediate_norms[len(outputs)]
                outputs.append(_zero_padding(norm(tokens), valid))
        return tuple(outputs)

    def forward(self, iq, indices=None, valid=None):
        return self.forward_layers(iq, indices, valid)[-1]


class DenseDeepPredictor(_LatentPredictor):
    """One fused four-depth context and four-depth outputs for both streams."""

    def __init__(self, encoder_dim, config):
        super().__init__(encoder_dim, config)
        self.encoder_dim, self.levels = int(encoder_dim), len(DEEP_LAYER_INDICES)
        self.fusion = nn.Sequential(
            nn.Linear(self.levels * encoder_dim, encoder_dim),
            nn.GELU(),
            nn.Linear(encoder_dim, encoder_dim),
        )
        self.output_projection = nn.Linear(int(config["predictor_width"]), self.levels * encoder_dim)

    def forward(self, context_layers, context_positions, context_valid, target_positions, target_valid):
        if len(context_layers) != self.levels:
            raise ValueError("the dense predictor requires exactly four encoder levels")
        context = self.fusion(
            torch.cat([F.layer_norm(value, (self.encoder_dim,)) for value in context_layers], dim=-1)
        )
        visible = _zero_padding(self.context_projection(context), context_valid)
        queries = self.mask_token.expand(context.shape[0], target_positions.shape[1], -1)
        tokens = torch.cat((visible, queries), dim=1)
        positions = torch.cat((context_positions, target_positions), dim=1)
        valid = torch.cat((context_valid, target_valid), dim=1)
        tokens = _zero_padding(tokens, valid)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, positions, valid, use_reentrant=False)
            else:
                tokens = block(tokens, positions, valid)
        predictions = _zero_padding(self.output_projection(self.norm(tokens)), valid)
        context_predictions = predictions[:, : visible.shape[1]].split(self.encoder_dim, dim=-1)
        target_predictions = predictions[:, visible.shape[1] :].split(self.encoder_dim, dim=-1)
        return target_predictions, context_predictions


def _per_sample_token_mean(values, valid):
    """Equal sample contribution despite variable numbers of packed tokens."""
    return ((values * valid.to(values.dtype)).sum(dim=1) / valid.sum(dim=1)).mean()


class DenseDeepJEPA(_TeacherStudent):
    """Fresh mixed-data SSL: four-level masked plus distance-weighted context.

    Each term is averaged over tokens within a sample, then over samples,
    target-block calls and depth levels. A context token may be predicted in
    all four block calls, but this averaging prevents a fourfold loss scale.
    Overlapping masked targets keep the baseline's per-block multiplicity.
    """

    context_lambda_max = 0.2
    context_warmup = (0.2, 0.4)

    def __init__(self, model_cfg=None, mask_cfg=None, beta=1.0):
        super().__init__()
        if beta <= 0:
            raise ValueError("smooth-L1 beta must be positive")
        self.student = EnvelopeEncoder(model_cfg)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.predictor = DenseDeepPredictor(self.student.output_dim, self.student.config)
        self.mask_cfg, self.beta = copy.deepcopy(mask_cfg), float(beta)
        self.register_buffer("progress", torch.tensor(0.0), persistent=True)

    def set_progress(self, fraction):
        fraction = float(fraction)
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("SSL progress must be a finite fraction in [0, 1]")
        self.progress.fill_(fraction)

    @property
    def context_coefficient(self):
        start, end = self.context_warmup
        ramp = min(1.0, max(0.0, (float(self.progress.item()) - start) / (end - start)))
        return self.context_lambda_max * ramp

    @staticmethod
    def _distance_weights(context_positions, target_positions, target_valid):
        # Distances are in acquisition patch steps, never tissue millimetres.
        # Padded target index zero must not become a nearest masked token.
        distances = torch.cdist(context_positions.float(), target_positions.float(), p=2)
        distances = distances.masked_fill(~target_valid[:, None, :], torch.inf)
        minimum = distances.amin(dim=-1).clamp_min(1.0)
        return minimum.rsqrt()

    def forward(self, iq, masks=None, generator=None):
        if masks is None:
            masks = sample_masks(iq.shape[0], self.student.grid_shape, self.mask_cfg, generator, iq.device)
        else:
            masks = validate_masks(masks, iq.shape[0], self.student.num_tokens, iq.device)
        ci, cv = pack_indices(masks["context"])
        cp = _positions(ci, self.student.grid_shape)
        context_layers = self.student.forward_layers(iq, ci, cv)
        with torch.no_grad():
            teacher_layers = tuple(
                F.layer_norm(value, (value.shape[-1],)) for value in self.teacher.forward_layers(iq)
            )
            teacher_context = tuple(_gather(value, ci) for value in teacher_layers)
        masked_by_block, context_by_block, distance_means = [], [], []
        for block in range(masks["targets"].shape[1]):
            ti, tv = pack_indices(masks["targets"][:, block])
            tp = _positions(ti, self.student.grid_shape)
            masked_predictions, context_predictions = self.predictor(context_layers, cp, cv, tp, tv)
            weights = self._distance_weights(cp, tp, tv)
            masked_by_level, context_by_level = [], []
            for level, target_features in enumerate(teacher_layers):
                expected = _gather(target_features, ti)
                masked_error = F.smooth_l1_loss(
                    masked_predictions[level], expected, reduction="none", beta=self.beta
                ).mean(dim=-1)
                context_error = F.smooth_l1_loss(
                    context_predictions[level], teacher_context[level], reduction="none", beta=self.beta
                ).mean(dim=-1)
                masked_by_level.append(_per_sample_token_mean(masked_error, tv))
                context_by_level.append(_per_sample_token_mean(context_error * weights, cv))
            masked_by_block.append(torch.stack(masked_by_level).mean())
            context_by_block.append(torch.stack(context_by_level).mean())
            distance_means.append(_per_sample_token_mean(weights, cv))
        latent_loss = torch.stack(masked_by_block).mean()
        context_loss = torch.stack(context_by_block).mean()
        coefficient = self.context_coefficient
        weighted_context = coefficient * context_loss
        return {
            "loss": latent_loss + weighted_context,
            "latent_loss": latent_loss.detach(),
            "context_loss": context_loss.detach(),
            "weighted_context_loss": weighted_context.detach(),
            "context_lambda": latent_loss.new_tensor(coefficient),
            "context_distance_weight_mean": torch.stack(distance_means).mean().detach(),
            "teacher_token_std": torch.stack(
                [value.flatten(0, 1).std(dim=0, unbiased=False).mean() for value in teacher_layers]
            )
            .mean()
            .detach(),
            "student_token_std": torch.stack(
                [value[cv].std(dim=0, unbiased=False).mean() for value in context_layers]
            )
            .mean()
            .detach(),
            "target_fraction": masks["targets"].any(dim=1).float().mean().detach(),
            "context_fraction": masks["context"].float().mean().detach(),
            "deep_levels": latent_loss.new_tensor(len(DEEP_LAYER_INDICES)),
        }


# --- Joint SoS and attenuation decoder ---
# C70 multi-depth spatial decoder and independent boundary-guided property heads.


def to_output_grid(features):
    """Exactly one depth/lateral -> lateral/depth transpose."""
    return features.transpose(-2, -1).contiguous()


def _resize(x, shape):
    return F.interpolate(x, size=tuple(shape), mode="bilinear", align_corners=False)


def deterministic_spatial_mean(x, shape):
    """Adaptive-mean semantics without CUDA adaptive-pool backward.

    Every production reduction has divisible axes, hence uses fixed average
    pooling. The explicit bins cover small/non-divisible test configurations
    without weakening the process-wide deterministic-algorithm requirement.
    """
    shape = tuple(int(v) for v in shape)
    if len(shape) != 2 or any(v < 1 for v in shape):
        raise ValueError("Spatial reduction shape must have two positive axes")
    height, width = x.shape[-2:]
    if (height, width) == shape:
        return x
    if height % shape[0] == 0 and width % shape[1] == 0:
        kernel = (height // shape[0], width // shape[1])
        return F.avg_pool2d(x, kernel_size=kernel, stride=kernel)
    rows = []
    for row in range(shape[0]):
        start_z = row * height // shape[0]
        end_z = ((row + 1) * height + shape[0] - 1) // shape[0]
        cells = []
        for column in range(shape[1]):
            start_x = column * width // shape[1]
            end_x = ((column + 1) * width + shape[1] - 1) // shape[1]
            cells.append(x[..., start_z:end_z, start_x:end_x].mean(dim=(-2, -1)))
        rows.append(torch.stack(cells, dim=-1))
    return torch.stack(rows, dim=-2)


class LearnedSpatialProjection(nn.Module):
    """Learn separate time->depth and receiver->lateral coordinate mappings.

    Pooling sets a fixed acquisition-feature support; learned affine axis
    maps, a channel projection and learned output positions define a new
    physical feature grid. No input waveform is resized before encoding.
    """

    def __init__(self, channels, out_channels, source_shape, spatial_shape):
        super().__init__()
        self.source_shape, self.spatial_shape = tuple(source_shape), tuple(spatial_shape)
        self.channels = nn.Conv2d(channels, out_channels, 1)
        self.time_to_depth = nn.Linear(self.source_shape[0], self.spatial_shape[0])
        self.receiver_to_lateral = nn.Linear(self.source_shape[1], self.spatial_shape[1])
        self.position = nn.Parameter(torch.zeros(1, out_channels, *self.spatial_shape))
        nn.init.trunc_normal_(self.position, std=0.01)

    def forward(self, x):
        x = self.channels(deterministic_spatial_mean(x, self.source_shape))
        x = self.receiver_to_lateral(x)
        x = self.time_to_depth(x.transpose(-2, -1)).transpose(-2, -1)
        return x + self.position


class BoundaryGuidedPropertyHead(nn.Module):
    """One property's own predicted edge guides only that property regressor."""

    def __init__(self, channels):
        super().__init__()
        edge_width = max(channels // 2, 4)
        self.edge = nn.Conv2d(channels, 1, 1)
        self.edge_embedding = nn.Sequential(nn.Conv2d(1, edge_width, 3, padding=1), nn.GELU())
        self.regression = nn.Conv2d(channels + edge_width, 1, 1)

    def forward(self, features):
        logits = self.edge(features)
        guided = torch.cat((features, self.edge_embedding(logits.sigmoid())), dim=1)
        return self.regression(guided), logits


class _JointOutputs(nn.Module):
    input_axis_order = ("time", "receiver")
    internal_axis_order = ("z", "x")
    output_axis_order = ("x", "z")
    uses_gt_in_forward = False

    def _outputs(self, sos, att):
        sos_map, sos_edges = self.sos_head(sos)
        att_map, att_edges = self.att_head(att)
        return {
            "maps": to_output_grid(torch.cat((sos_map, att_map), dim=1)),
            "edge_logits": to_output_grid(torch.cat((sos_edges, att_edges), dim=1)),
        }

    def forward(self, iq):
        return self.forward_with_edges(iq)["maps"]


class JointQJEPA(_JointOutputs):
    """Four encoder depths fused into the progressive spatial decoder."""

    four_depth_fusion = True

    def __init__(self, config=None):
        super().__init__()
        config = dict(config or {})
        self.encoder = EnvelopeEncoder(config)
        self.output_shape = tuple(self.encoder.config["output_shape"])
        fusion = int(config.get("fusion_width", 128))
        widths = tuple(config.get("decoder_widths", (96, 64, 48, 32)))
        if len(widths) != 4:
            raise ValueError("decoder_widths must contain four progressive levels")
        z, x = self.output_shape[1], self.output_shape[0]
        self.sizes = (
            (max(math.ceil(z / 2), 2), max(math.ceil(x / 8), 2)),
            (z, max(math.ceil(x / 4), 2)),
            (z, max(math.ceil(x / 2), 2)),
            (z, x),
        )
        self.depth_mappings = nn.ModuleList(
            [
                LearnedSpatialProjection(
                    self.encoder.output_dim, fusion, self.encoder.grid_shape, self.sizes[0]
                )
                for _ in range(4)
            ]
        )
        self.first = Conv(fusion, widths[0])
        self.skip_second = nn.Conv2d(fusion, widths[0], 1)
        self.second = Conv(widths[0], widths[1])
        self.skip_third = nn.Conv2d(fusion, widths[1], 1)
        self.sos_third, self.att_third = Conv(widths[1], widths[2]), Conv(widths[1], widths[2])
        self.skip_fourth = nn.Conv2d(fusion, widths[2], 1)
        self.sos_fourth, self.att_fourth = Conv(widths[2], widths[3]), Conv(widths[2], widths[3])
        self.sos_head, self.att_head = (
            BoundaryGuidedPropertyHead(widths[3]),
            BoundaryGuidedPropertyHead(widths[3]),
        )

    def _spatial_depths(self, layers):
        if len(layers) != 4:
            raise ValueError("Exactly four intermediate encoder depths are required")
        spatial = []
        for tokens, mapping in zip(layers, self.depth_mappings):
            if tokens.ndim != 3 or tokens.shape[1] != math.prod(self.encoder.grid_shape):
                raise ValueError("Encoder layer must preserve the complete token grid")
            acquisition = tokens.transpose(1, 2).reshape(
                tokens.shape[0], tokens.shape[-1], *self.encoder.grid_shape
            )
            spatial.append(mapping(acquisition))
        return spatial

    def _shared_decoder_features(self, iq):
        """Shared decoder stem and highest-resolution skip input."""
        levels = self._spatial_depths(self.encoder.forward_layers(iq))
        first = self.first(levels[3])
        second = self.second(_resize(first + self.skip_second(levels[2]), self.sizes[1]))
        third = _resize(second, self.sizes[2]) + _resize(self.skip_third(levels[1]), self.sizes[2])
        return third, levels[0]

    def forward_with_edges(self, iq):
        third, shallow = self._shared_decoder_features(iq)
        sos, att = self.sos_third(third), self.att_third(third)
        skip = _resize(self.skip_fourth(shallow), self.sizes[3])
        sos = self.sos_fourth(_resize(sos, self.sizes[3]) + skip)
        att = self.att_fourth(_resize(att, self.sizes[3]) + skip)
        return self._outputs(sos, att)
