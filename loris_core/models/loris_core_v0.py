#!/usr/bin/env python3
r"""LorisCoreV0 -- a two-stage per-base splice-site model (self-contained, torch-only).

A drop-in sibling of :class:`loris_core.models.spliceai.SpliceAI` that keeps the same
I/O contract but replaces the single dilated-CNN trunk with a *two-stage* design:

1. **Stage 1 (local).** A conv :class:`Stem` feeds a ResNet-style dilated-conv tower
   (:class:`DilatedTower`) with an analytic receptive field of ~815 bp. Its full-
   resolution hidden states drive an auxiliary head (deep supervision).
2. **Stage 2 (long-range).** A U-Net (:class:`Downsample1d` attention-pooling encoder
   + :class:`UpBlock` decoder) shrinks the sequence to <=~2 K positions, a RoPE
   transformer (:class:`TransformerLayer`) mixes global context at the bottleneck, and
   the restored features are fused back onto the stage-1 states (coarse-to-fine).

Layout (fixed, ``channel_last`` output -- identical to :class:`SpliceAI`)
-------------------------------------------------------------------------
input  ``(B, 4, L)``  one-hot, ``L = window + 2 * flanking_size``
output ``(B, W, num_classes)`` logits over the central window ``W = L - 2*flanking``

Head convention (differs from :class:`SpliceAI`)
------------------------------------------------
The head emits ``num_classes == 2`` **independent** channels ``[donor, acceptor]``
scored with independent sigmoids (``BCEWithLogitsLoss``), *not* the 3-class softmax
(``{none, donor, acceptor}``) that vanilla SpliceAI uses. Both the final stage-2
logits and the stage-1 auxiliary logits are returned; train on a weighted sum and use
``logits`` (stage 2) at inference.

This module is deliberately self-contained (no ``alphagenome`` / ``transformers`` /
``seedat`` import): the AlphaGenome-pytorch ``DownResBlock`` / ``UpResBlock`` /
``apply_rope`` / ``Pool1d`` designs are *ported* here in simplified form, and the
checkpoint glue (``config_dict`` / ``from_config``) duck-types with
:mod:`loris_core.train.checkpoint` exactly like :class:`SpliceAI`.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

#: RoPE max relative distance (ported from AlphaGenome ``_MAX_RELATIVE_DISTANCE``).
_ROPE_MAX_POSITION = 8192

#: Default stage-1 schedule: 10 pre-activation dilated ResBlocks. The first eight
#: (kernel 11, dilations 1/1/1/1/4/4/4/4) give RF ~= 430 bp; the extra two at
#: dilation 10 lift it to ~= 815 bp (see :func:`stage1_receptive_field`).
STAGE1_KERNELS: tuple[int, ...] = (11, 11, 11, 11, 11, 11, 11, 11, 11, 11)
STAGE1_DILATIONS: tuple[int, ...] = (1, 1, 1, 1, 4, 4, 4, 4, 10, 10)


# --------------------------------------------------------------------------- #
# Configurable factories (satisfy the draft's "make it configurable" comments)
# --------------------------------------------------------------------------- #
def _make_activation(name: str) -> nn.Module:
    """Build the point-wise activation selected by ``name`` (``relu``/``gelu``/``silu``)."""
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"unknown activation {name!r}")


class _ChannelNorm(nn.Module):
    """Wrap a last-dim normalizer (LayerNorm/RMSNorm) to act on channels of ``(B, C, L)``.

    Reuses the :class:`~loris_core.models.spliceai.ChannelLayerNorm` transpose trick: the
    wrapped module normalizes the last dim, so we transpose ``(B, C, L) -> (B, L, C)``,
    normalize the channel axis per position (batch-independent), and transpose back.
    """

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, L)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def _num_groups(channels: int, target: int = 32) -> int:
    """Largest group count ``<= target`` that divides ``channels`` (for GroupNorm)."""
    return math.gcd(target, channels)


def _make_norm(name: str, channels: int) -> nn.Module:
    """Build a normalization that acts on the **channel** dim of ``(B, C, L)`` tensors.

    Parameters
    ----------
    name : {"rmsnorm", "layernorm", "groupnorm", "batchnorm", "none"}
        ``rmsnorm`` / ``layernorm`` wrap :class:`torch.nn.RMSNorm` / ``LayerNorm`` on the
        transposed last dim (batch-independent, per-position); ``groupnorm`` /
        ``batchnorm`` act natively on the channel dim; ``none`` is :class:`Identity`.
    channels : int
        Channel width to normalize over.
    """
    if name == "rmsnorm":
        return _ChannelNorm(nn.RMSNorm(channels))
    if name == "layernorm":
        return _ChannelNorm(nn.LayerNorm(channels))
    if name == "groupnorm":
        return nn.GroupNorm(_num_groups(channels), channels)
    if name == "batchnorm":
        return nn.BatchNorm1d(channels)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {name!r}")


def stage1_receptive_field(
    step_kernel_size: int,
    kernels: tuple[int, ...],
    dilations: tuple[int, ...],
) -> int:
    """Analytic receptive field (bp) of stage 1 (stem + dilated tower).

    All convolutions are stride 1, so the field grows additively: the stem conv adds
    ``step_kernel_size - 1`` and each :class:`DilatedResBlock` adds ``2 * (k - 1) * d``
    (two convs per block). Starting from a single position, the default schedule gives
    ``1 + 14 + 800 = 815`` bp.
    """
    rf = 1 + (step_kernel_size - 1)
    for k, d in zip(kernels, dilations):
        rf += 2 * (k - 1) * d
    return rf


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class LorisCoreV0Config:
    """LorisCoreV0 architecture configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    in_channels : int, default 4
        Input channels (ACGT one-hot).
    hidden_dim : int, default 128
        Stem / stage-1 dilated-tower width.
    step_kernel_size : int, default 15
        Stem convolution kernel size.
    stage1_kernels, stage1_dilations : tuple of int
        Per-ResBlock kernel / dilation of the stage-1 tower (equal length; defines
        depth). Default schedule -> ~815 bp receptive field.
    activation : {"relu", "gelu", "silu"}, default "gelu"
        Point-wise activation used throughout the conv paths and transformer MLP.
    norm : {"rmsnorm", "layernorm", "groupnorm", "batchnorm", "none"}, default "rmsnorm"
        Normalization for the conv paths (stem, ResBlocks, U-Net conv blocks).
    dropout : float, default 0.0
        Dropout probability (stem + transformer MLP; ``0`` disables).
    num_classes : int, default 2
        Output channels ``[donor, acceptor]`` (independent sigmoids).
    d_model : int or None, default None
        Stage-2 (U-Net + transformer) width. ``None`` -> ``hidden_dim`` (then the
        stage-1 -> stage-2 projection is an identity and ``fused = h1 + decoder_out``).
    n_down : int, default 3
        U-Net downsampling levels. Choose so ``L / 2**n_down <= max_stage2_len``
        (``L=15000 -> 1875`` with the default 3).
    pool : {"softmax", "max", "mean"}, default "softmax"
        Stride-2 downsample operator (``softmax`` = Enformer-style attention pooling).
    n_transformer_layers : int, default 4
        RoPE transformer layers at the U-Net bottleneck.
    n_heads : int, default 8
        Attention heads (``d_model`` must be divisible by it; head dim must be even).
    mlp_ratio : int, default 4
        Transformer feed-forward expansion factor.
    max_stage2_len : int, default 2048
        Advisory target for the bottleneck length (used only for documentation /
        ``__main__`` reporting; the model itself is length-dynamic).
    flanking_size : int, default 5000
        Context nt per side; the trunk output is cropped by this many positions per end
        so the heads only score the central window ``W = L - 2 * flanking_size``.
    """

    in_channels: int = 4
    hidden_dim: int = 128
    step_kernel_size: int = 15
    stage1_kernels: tuple[int, ...] = field(default_factory=lambda: STAGE1_KERNELS)
    stage1_dilations: tuple[int, ...] = field(default_factory=lambda: STAGE1_DILATIONS)
    activation: str = "gelu"
    norm: str = "rmsnorm"
    dropout: float = 0.0
    num_classes: int = 2
    d_model: int | None = None
    n_down: int = 3
    pool: str = "softmax"
    n_transformer_layers: int = 4
    n_heads: int = 8
    mlp_ratio: int = 4
    max_stage2_len: int = 2048
    flanking_size: int = 5000

    def __post_init__(self) -> None:
        # JSON round-trips (checkpoints) turn tuples into lists; normalize back.
        self.stage1_kernels = tuple(self.stage1_kernels)
        self.stage1_dilations = tuple(self.stage1_dilations)
        if len(self.stage1_kernels) != len(self.stage1_dilations):
            raise ValueError("stage1_kernels and stage1_dilations must have equal length")
        if any(k % 2 == 0 for k in self.stage1_kernels):
            raise ValueError("stage1_kernels must be odd (same-padding assumes odd kernels)")
        if self.d_model is None:
            self.d_model = self.hidden_dim
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head dim (d_model // n_heads) must be even for RoPE")
        if self.pool not in ("softmax", "max", "mean"):
            raise ValueError(f"unknown pool {self.pool!r}")


# --------------------------------------------------------------------------- #
# Stage-1 blocks
# --------------------------------------------------------------------------- #
class Stem(nn.Module):
    """Input stem: ``Conv1d(4 -> hidden)`` -> act -> norm -> dropout."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        kernel_size: int,
        activation: str,
        norm: str,
        dropout: float,
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.act = _make_activation(activation)
        self.norm = _make_norm(norm, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(self.act(self.conv(x))))


class DilatedResBlock(nn.Module):
    """Pre-activation dilated residual block: ``(norm -> act -> conv) x2`` + skip."""

    def __init__(self, channels: int, kernel: int, dilation: int, activation: str, norm: str):
        super().__init__()
        padding = dilation * (kernel - 1) // 2  # "same" padding (odd kernel, stride 1)
        self.block1 = nn.Sequential(
            _make_norm(norm, channels),
            _make_activation(activation),
            nn.Conv1d(channels, channels, kernel, dilation=dilation, padding=padding),
        )
        self.block2 = nn.Sequential(
            _make_norm(norm, channels),
            _make_activation(activation),
            nn.Conv1d(channels, channels, kernel, dilation=dilation, padding=padding),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        return out + x


class DilatedTower(nn.Module):
    """Stage-1 dilated-CNN trunk with periodic dense 1x1 skip accumulation.

    Mirrors :class:`loris_core.models.spliceai._Encoder`: an accumulated ``h`` seeded by a
    1x1 conv, plus a dense 1x1 skip every 4 blocks (and at the last block).
    """

    def __init__(
        self,
        channels: int,
        kernels: tuple[int, ...],
        dilations: tuple[int, ...],
        activation: str,
        norm: str,
    ):
        super().__init__()
        self.skip = nn.Conv1d(channels, channels, 1)
        self.resblocks = nn.ModuleList()
        self.convs = nn.ModuleList()
        n = len(kernels)
        for i in range(n):
            self.resblocks.append(
                DilatedResBlock(channels, kernels[i], dilations[i], activation, norm)
            )
            if ((i + 1) % 4 == 0) or ((i + 1) == n):
                self.convs.append(nn.Conv1d(channels, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.skip(x)  # accumulated dense-skip sum
        j = 0
        n = len(self.resblocks)
        for i in range(n):
            x = self.resblocks[i](x)
            if ((i + 1) % 4 == 0) or ((i + 1) == n):
                h = h + self.convs[j](x)
                j += 1
        return h


# --------------------------------------------------------------------------- #
# Stage-2 U-Net blocks
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    """Pre-activation conv block (``norm -> act -> conv``), NCL format ``(B, C, L)``."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, activation: str, norm: str):
        super().__init__()
        self.norm = _make_norm(norm, in_ch)
        self.act = _make_activation(activation)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.act(self.norm(x)))


class Downsample1d(nn.Module):
    """Stride-2 downsample: attention (``softmax``), ``max``, or ``mean`` pooling.

    SAME-padding (output length = ``ceil(L / stride)``) ported from AlphaGenome's
    ``Pool1d``. For ``softmax`` (Enformer-style attention pooling) a learned 1x1 conv
    produces per-channel logits; a softmax over each non-overlapping stride-``k`` window
    weights the sum. The logit conv is zero-initialized, so pooling *starts* as an exact
    mean and learns to deviate.
    """

    def __init__(self, channels: int, mode: str = "softmax", kernel_size: int = 2, stride: int = 2):
        super().__init__()
        self.mode = mode
        self.kernel_size = kernel_size
        self.stride = stride
        if mode == "softmax":
            if kernel_size != stride:
                raise ValueError("softmax pooling requires kernel_size == stride (non-overlapping)")
            self.to_logits = nn.Conv1d(channels, channels, 1, bias=False)
            nn.init.zeros_(self.to_logits.weight)  # start as mean pooling

    def _same_pad(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-1]
        output_size = (input_size + self.stride - 1) // self.stride  # ceil
        pad_total = max((output_size - 1) * self.stride + self.kernel_size - input_size, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        if pad_total > 0:
            x = F.pad(x, (pad_left, pad_right))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, L)
        x = self._same_pad(x)
        if self.mode == "max":
            return F.max_pool1d(x, self.kernel_size, self.stride)
        if self.mode == "mean":
            return F.avg_pool1d(x, self.kernel_size, self.stride)
        # softmax attention pooling (non-overlapping windows)
        b, c, length = x.shape
        n_win = length // self.kernel_size
        logits = self.to_logits(x).reshape(b, c, n_win, self.kernel_size)
        weights = torch.softmax(logits, dim=-1)
        windows = x.reshape(b, c, n_win, self.kernel_size)
        return (windows * weights).sum(dim=-1)


class UpBlock(nn.Module):
    """U-Net decoder block: ``repeat_interleave`` upsample + additive encoder skip.

    Simplified port of AlphaGenome's ``UpResBlock``: a pre-activation residual conv, a
    2x length upsample (nearest, via ``repeat_interleave``), a learned residual scale,
    an additive 1x1-projected skip from the matching encoder level, and an output conv.
    """

    def __init__(self, channels: int, kernel_size: int, activation: str, norm: str):
        super().__init__()
        self.conv_in = ConvBlock(channels, channels, kernel_size, activation, norm)
        self.skip_proj = ConvBlock(channels, channels, 1, activation, norm)
        self.conv_out = ConvBlock(channels, channels, kernel_size, activation, norm)
        self.residual_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        out = self.conv_in(x) + x                             # (B, C, S)
        out = torch.repeat_interleave(out, 2, dim=-1)         # (B, C, 2S)
        out = out * self.residual_scale
        out = out + self.skip_proj(skip)                      # skip: (B, C, 2S)
        return out + self.conv_out(out)


# --------------------------------------------------------------------------- #
# Transformer (RoPE) bottleneck
# --------------------------------------------------------------------------- #
def apply_rope(x: torch.Tensor, max_position: int = _ROPE_MAX_POSITION) -> torch.Tensor:
    """Apply Rotary Position Embeddings to ``x`` of shape ``(B, S, H, D)`` (``D`` even).

    Minimal port of AlphaGenome-pytorch ``apply_rope``: geometric ``inv_freq`` schedule,
    interleaved (even/odd) rotation. Angles are computed in float32 and cast to ``x``'s
    dtype so RoPE stays stable under AMP (float16/bfloat16).
    """
    _, s, _, d = x.shape
    device = x.device
    positions = torch.arange(s, device=device, dtype=torch.float32)
    num_freq = d // 2
    base_freqs = torch.logspace(
        0.0, math.log10(max_position - num_freq + 1),
        steps=num_freq, base=10.0, device=device, dtype=torch.float32,
    )
    inv_freq = 1.0 / (torch.arange(num_freq, device=device, dtype=torch.float32) + base_freqs)
    theta = torch.einsum("s,f->sf", positions, inv_freq)        # (S, num_freq)
    theta = torch.repeat_interleave(theta, 2, dim=-1).view(1, s, 1, d)
    cos = torch.cos(theta).to(x.dtype)
    sin = torch.sin(theta).to(x.dtype)
    x_rot = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(start_dim=-2)
    return x * cos + x_rot * sin


class RoPEAttention(nn.Module):
    """Multi-head self-attention with RoPE on q/k, core via ``scaled_dot_product_attention``."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, S, d_model)
        b, s, d = x.shape
        qkv = self.qkv(x).reshape(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                        # each (B, S, H, head_dim)
        q = apply_rope(q)
        k = apply_rope(k)
        q = q.transpose(1, 2)                              # (B, H, S, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)      # (B, H, S, head_dim)
        out = out.transpose(1, 2).reshape(b, s, d)
        return self.proj(out)


class TransformerLayer(nn.Module):
    """Pre-norm transformer layer: ``x = x + MHA(norm(x)); x = x + MLP(norm(x))``."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int, activation: str, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, S, d_model)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# --------------------------------------------------------------------------- #
# Output + model
# --------------------------------------------------------------------------- #
@dataclass
class LorisCoreV0Output:
    """Forward output: final stage-2 ``logits`` + stage-1 ``aux_logits`` (deep supervision).

    Two *optional* intermediate taps are exposed for feature distillation / probing and
    are ``None`` unless the corresponding ``forward`` flag is set. Neither adds
    parameters, so :meth:`LorisCoreV0.config_dict` / the strict checkpoint reload are
    unaffected:

    * ``last_hidden_state`` -- the fused, full-resolution stage-2 features ``(B, d_model, L)``
      (pre-crop), enabled by ``output_last_hidden_state``.
    * ``bottleneck`` -- the post-transformer U-Net bottleneck ``(B, d_model, S')`` at
      ``S' = L / 2**n_down`` (8 bp/token with the default ``n_down=3``), enabled by
      ``output_bottleneck``. This is the most *general* internal state (it carries the
      long-range transformer context) and its 8 bp stride pools exactly onto
      AlphaGenome's 128 bp teacher bins -- the tap used by the ``loris_distill_v0``
      distillation.
    """

    logits: torch.Tensor
    aux_logits: torch.Tensor
    last_hidden_state: torch.Tensor | None = None
    bottleneck: torch.Tensor | None = None


class LorisCoreV0(nn.Module):
    """Two-stage per-base splice-site classifier: ``(B, 4, L)`` -> ``(B, W, C)`` logits.

    Stage 1 (local dilated CNN) drives an auxiliary head; stage 2 (U-Net + RoPE
    transformer) refines it with global context. Both crop the trunk by ``flanking_size``
    per end before their 1x1/MLP heads, so the output window ``W = L - 2*flanking_size``.
    """

    def __init__(self, config: LorisCoreV0Config):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        d = config.d_model
        assert d is not None  # __post_init__ resolves None -> hidden_dim
        self.flanking_size = config.flanking_size
        self.n_down = config.n_down
        self.num_classes = config.num_classes

        # -- stage 1: stem + dilated tower ------------------------------------
        self.stem = Stem(
            config.in_channels, h, config.step_kernel_size,
            config.activation, config.norm, config.dropout,
        )
        self.dilated_tower = DilatedTower(
            h, config.stage1_kernels, config.stage1_dilations, config.activation, config.norm,
        )
        # stage-1 auxiliary head: 2-layer MLP as 1x1 convs (deep supervision).
        self.aux_head = nn.Sequential(
            nn.Conv1d(h, h, 1),
            _make_activation(config.activation),
            nn.Conv1d(h, config.num_classes, 1),
        )

        # -- stage 2: U-Net (attention-pool encoder + RoPE transformer + decoder)
        self.in_proj: nn.Module = nn.Identity() if d == h else nn.Conv1d(h, d, 1)
        self.enc_blocks = nn.ModuleList(
            [ConvBlock(d, d, 5, config.activation, config.norm) for _ in range(config.n_down)]
        )
        self.downsamples = nn.ModuleList(
            [Downsample1d(d, mode=config.pool) for _ in range(config.n_down)]
        )
        self.transformer = nn.ModuleList([
            TransformerLayer(d, config.n_heads, config.mlp_ratio, config.activation, config.dropout)
            for _ in range(config.n_transformer_layers)
        ])
        self.up_blocks = nn.ModuleList(
            [UpBlock(d, 5, config.activation, config.norm) for _ in range(config.n_down)]
        )
        # stage-2 head: 1x1 classifier on the fused features (mirrors SpliceAI).
        self.head = nn.Conv1d(d, config.num_classes, 1)

    # ---- helpers ------------------------------------------------------------
    def _crop(self, h: torch.Tensor) -> torch.Tensor:
        """Crop ``(B, C, L)`` by ``flanking_size`` per end -> ``(B, C, W)``."""
        if self.flanking_size > 0:
            return h[:, :, self.flanking_size:-self.flanking_size]
        return h

    def _unet(
        self, s: torch.Tensor, return_bottleneck: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the stage-2 U-Net on ``(B, d_model, L)`` and return ``(B, d_model, L)``.

        With ``return_bottleneck=True`` also return the post-transformer bottleneck
        ``(B, d_model, S')`` (``S' = L / 2**n_down``, before the decoder up-path). The
        default single-tensor return path is byte-for-byte unchanged, so a forward with
        the tap disabled is identical to before this method grew the flag.
        """
        length = s.shape[-1]
        factor = 2 ** self.n_down
        pad = (factor - length % factor) % factor
        if pad:
            s = F.pad(s, (0, pad))  # right-pad to a multiple of 2**n_down (exact halving)

        skips: list[torch.Tensor] = []
        for level in range(self.n_down):
            s = self.enc_blocks[level](s)
            skips.append(s)                       # pre-downsample features -> decoder skip
            s = self.downsamples[level](s)        # halve the length

        t = s.transpose(1, 2)                     # (B, S', d_model) channel-last
        for layer in self.transformer:
            t = layer(t)
        s = t.transpose(1, 2).contiguous()        # (B, d_model, S') post-transformer bottleneck
        bottleneck = s                            # aliased tensor (free); returned only if asked

        for level in reversed(range(self.n_down)):
            s = self.up_blocks[level](s, skips[level])

        if pad:
            s = s[..., :length]
        if return_bottleneck:
            return s, bottleneck
        return s

    # ---- forward ------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        output_last_hidden_state: bool = False,
        output_bottleneck: bool = False,
    ) -> LorisCoreV0Output:
        h = self.stem(input_ids)                  # (B, H, L)
        h1 = self.dilated_tower(h)                # (B, H, L), stage-1 local states

        # stage-1 auxiliary head (cropped to the output window)
        aux_logits = self.aux_head(self._crop(h1))            # (B, 2, W)
        aux_logits = aux_logits.permute(0, 2, 1).contiguous()  # (B, W, 2) channel_last

        # stage-2 U-Net refinement, fused coarse-to-fine onto the stage-1 states
        stage2_in = self.in_proj(h1)              # (B, d_model, L) (== h1 if d_model==H)
        if output_bottleneck:
            decoder_out, bottleneck = self._unet(stage2_in, return_bottleneck=True)
        else:
            decoder_out = self._unet(stage2_in)   # (B, d_model, L)
            bottleneck = None
        fused = stage2_in + decoder_out           # residual refinement

        logits = self.head(self._crop(fused))                  # (B, 2, W)
        logits = logits.permute(0, 2, 1).contiguous()          # (B, W, 2) channel_last

        return LorisCoreV0Output(
            logits=logits,
            aux_logits=aux_logits,
            last_hidden_state=fused if output_last_hidden_state else None,
            bottleneck=bottleneck,
        )

    # ---- checkpoint glue (used by loris_core.train.checkpoint) ---------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "LorisCoreV0":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(LorisCoreV0Config(**config_kwargs))


if __name__ == "__main__":
    cfg = LorisCoreV0Config()
    model = LorisCoreV0(cfg).eval()
    n_params = sum(p.numel() for p in model.parameters())
    rf = stage1_receptive_field(cfg.step_kernel_size, cfg.stage1_kernels, cfg.stage1_dilations)

    length = 15000  # window 5000 + 2 * flank 5000
    x = torch.randn(2, cfg.in_channels, length)
    with torch.no_grad():
        out = model(x)
    w = length - 2 * cfg.flanking_size
    s_prime = length // (2 ** cfg.n_down)

    assert out.logits.shape == (2, w, cfg.num_classes), out.logits.shape
    assert out.aux_logits.shape == (2, w, cfg.num_classes), out.aux_logits.shape

    print(f"LorisCoreV0: params={n_params:,}")
    print(f"stage-1 analytic receptive field ~= {rf} bp")
    print(f"stage-2 bottleneck length {s_prime} (<= max_stage2_len {cfg.max_stage2_len}: "
          f"{s_prime <= cfg.max_stage2_len})")
    print(f"logits {tuple(out.logits.shape)}  aux_logits {tuple(out.aux_logits.shape)}")
