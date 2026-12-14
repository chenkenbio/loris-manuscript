#!/usr/bin/env python3
r"""LorisCoreMobile2k -- a MobileNet/LegNet-ized ``loris_core_conv2k`` (lightweight, wider).

A self-contained sibling of :class:`loris_core.models.loris_core_conv2k.LorisCoreConv2k`
that keeps every part of conv2k's validated design **except the residual block internals**,
which are swapped from a *full* dilated ``Conv1d(H, H, k)`` pair to a LegNet-style
**MBConv inverted-residual block** (depthwise-separable + squeeze-excitation).

Why
---
conv2k's cost scales as ``~348 * H^2`` because every trunk conv is a full
``Conv1d(H, H, k)``. Doubling the width to get a richer 64-filter PWM bank and wider
representations therefore *quadruples* params (h32 0.36M -> full-conv h64 1.43M) -- the
opposite of "lightweight". The MBConv factorization replaces each ``Conv1d(H, H, k)``
with ``expand (1x1) -> depthwise (kxk, groups=inner) -> project (1x1)``, breaking the
``H^2`` scaling: at ``hidden_size=64, expansion=4`` the model is ``~0.60M`` params --
**2.4x lighter than the naive full-conv h64**, comparable to conv2k's h32, at double the
width.

What is kept verbatim from conv2k (so the two are drop-in comparable)
--------------------------------------------------------------------
* the PWM-inspectable first conv ``Conv1d(4, hidden_size, first_kernel_size=11)``;
* the 12-unit 2k dilation schedule (``kernel_size`` / ``atrous_rate``);
* the :class:`_Encoder` dense-skip topology (initial 1x1 skip + accumulated 1x1 every
  4 blocks -- the Pangolin pattern);
* the ``flanking_size=1000`` crop, the ``Conv1d(H, 3, 1)`` head, the ``channel_last``
  ``(B, W, 3)`` output, and the ``config_dict()`` / ``from_config()`` checkpoint glue.

What changes (block internals only)
-----------------------------------
conv2k's :class:`ResBlock` (``2 x [RMSNorm -> ReLU -> full dilated Conv1d]`` + skip)
becomes a :class:`MBConvBlock` (LegNet EffBlock recipe, ported from
``related-works/LegNet/dream_ablation/{effblock,se_layer}.py``)::

    MBConvBlock(hidden H, inner = e*H, kernel k, dilation a):
      expand    Conv1d(H, inner, 1, bias=False)                         -> RMSNorm -> SiLU
      depthwise Conv1d(inner, inner, k, dilation=a, groups=inner, same) -> RMSNorm -> SiLU  # RF conv #1
      depthwise Conv1d(inner, inner, k, dilation=a, groups=inner, same) -> RMSNorm -> SiLU  # RF conv #2
      se        SELayer(inp=H, oup=inner, reduction=4)   # global-avg squeeze on inner chans
      project   Conv1d(inner, H, 1, bias=False)                         -> RMSNorm
      return x + block(x)                                               # additive residual

Two depthwise dilated convs per block (not one) is deliberate: it mirrors conv2k's
"2 convs/block", so the dilation schedule and the convolutional receptive field are
**identical** to conv2k. The 1x1 expand / project and the SE branch have kernel 1 and so
contribute 0 to the convolutional RF.

Receptive field -- unchanged vs conv2k
--------------------------------------
``trunk = 2 * sum(AR * (K - 1)) = 2000`` for the default 2k schedule; the ``k=11`` first
conv adds ``first_kernel_size - 1 = 10`` -> RF ~= 2010, and ``flanking_size = 1000`` is
kept. ``__main__`` asserts ``context_length == 2000`` and ``RF == 2010`` (the
RF-unchanged guarantee). The SE branch does a global average pool, so it technically adds
a whole-window context path; the RF figure quoted here is the *convolutional* receptive
field (the quantity the ``flanking_size`` crop is sized against), exactly as in conv2k.

I/O contract (identical to :class:`LorisCoreConv2k`)
---------------------------------------------------
input  ``(B, 4, L)``  one-hot, ``L = window + 2 * flanking_size``
output ``(B, W, num_classes)`` logits over the central window ``W = L - 2 * flanking``,
class order ``{0: none, 1: donor, 2: acceptor}`` scored with a 3-class softmax.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

#: Default residual-trunk width (wider than SpliceAI's 32; the MBConv keeps it cheap).
HIDDEN_SIZE = 64
#: Default motif-scanning first-conv kernel (bakes a PWM-like scan into layer 1).
FIRST_KERNEL_SIZE = 11
#: 2k schedule -- convolution kernel size per residual unit (identical to conv2k).
KERNEL_SIZE: tuple[int, ...] = (11, 11, 11, 11, 11, 11, 11, 11,
                                21, 21, 21, 21)
#: 2k schedule -- atrous (dilation) rate per residual unit (identical to conv2k).
ATROUS_RATE: tuple[int, ...] = (1, 1, 1, 1, 4, 4, 4, 4,
                                10, 10, 10, 10)
#: MBConv inverted-residual expansion factor (inner = expansion * hidden_size).
EXPANSION = 4
#: Squeeze-excitation reduction (bottleneck width = hidden_size // se_reduction).
SE_REDUCTION = 4


def context_length(kernel_size: tuple[int, ...], atrous_rate: tuple[int, ...]) -> int:
    """Analytic trunk context ``CL = 2 * sum(AR * (K - 1))`` (nt seen per output base).

    Two stride-1 dilated (depthwise) convs per :class:`MBConvBlock` each add
    ``AR * (K - 1)`` to the span, so the residual trunk covers ``2 * sum(AR * (K - 1))``;
    the default 2k schedule gives ``2 * 1000 = 2000`` -- matched by ``flanking_size =
    1000``. Identical to :func:`loris_core.models.loris_core_conv2k.context_length`.
    """
    return 2 * sum(a * (k - 1) for k, a in zip(kernel_size, atrous_rate))


# --------------------------------------------------------------------------- #
# Normalization (batch-independent RMS/Layer, mirrored from loris_core_conv2k)
# --------------------------------------------------------------------------- #
class _ChannelNorm(nn.Module):
    """Wrap a last-dim normalizer (LayerNorm/RMSNorm) to act on channels of ``(B, C, L)``.

    The wrapped module normalizes the last dim, so we transpose ``(B, C, L) -> (B, L, C)``,
    normalize the channel axis per position (batch-independent), and transpose back.
    """

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, L)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def _make_norm(name: str, channels: int) -> nn.Module:
    """Build a normalization that acts on the **channel** dim of ``(B, C, L)`` tensors.

    Parameters
    ----------
    name : {"rmsnorm", "layernorm", "batchnorm", "none"}
        ``rmsnorm`` / ``layernorm`` wrap :class:`torch.nn.RMSNorm` / ``LayerNorm`` on the
        transposed last dim (batch-independent, per-position); ``batchnorm`` acts
        natively on the channel dim; ``none`` is :class:`torch.nn.Identity`.
    channels : int
        Channel width to normalize over.
    """
    if name == "rmsnorm":
        return _ChannelNorm(nn.RMSNorm(channels))
    if name == "layernorm":
        return _ChannelNorm(nn.LayerNorm(channels))
    if name == "batchnorm":
        return nn.BatchNorm1d(channels)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {name!r}")


def _make_activation(name: str) -> nn.Module:
    """Build the block activation (LegNet uses SiLU; conv2k used ReLU).

    Parameters
    ----------
    name : {"silu", "relu", "gelu"}
        ``silu`` is the LegNet-faithful default; ``relu`` recovers conv2k's activation;
        ``gelu`` is offered for parity with transformer-style trunks.
    """
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unknown activation {name!r}")


# --------------------------------------------------------------------------- #
# Squeeze-and-Excitation (ported from LegNet dream_ablation/se_layer.py)
# --------------------------------------------------------------------------- #
class SELayer(nn.Module):
    """Channel squeeze-and-excitation on ``(B, C, L)`` (LegNet ``se_layer.SELayer``).

    Global-average-pools over length to a per-channel descriptor, passes it through a
    two-layer bottleneck MLP with a sigmoid gate, and rescales the input channels. The
    bottleneck width is ``inp // reduction`` (``inp`` is the *block* width ``H``); the
    gate acts on the ``oup`` channels of the tensor it is applied to (``inner``).

    Parameters
    ----------
    inp : int
        Block input width ``H``; sets the bottleneck width ``inp // reduction``.
    oup : int
        Channel count of the tensor being recalibrated (``inner = expansion * H``).
    reduction : int, default 4
        Squeeze reduction factor.
    """

    def __init__(self, inp: int, oup: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(oup, inp // reduction),
            nn.SiLU(),
            nn.Linear(inp // reduction, oup),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, L)
        y = x.mean(dim=2)                # (B, C) global-avg squeeze over length
        y = self.fc(y).unsqueeze(-1)     # (B, C, 1) excitation gate
        return x * y


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class LorisCoreMobile2kConfig:
    """LorisCoreMobile2k architecture configuration (also the checkpoint-rebuild kwargs).

    A superset of :class:`LorisCoreConv2kConfig`: same first-conv / schedule / crop /
    norm knobs, plus the three MBConv knobs (``expansion``, ``se_reduction``,
    ``activation``).

    Parameters
    ----------
    in_channels : int, default 4
        Input channels (ACGT one-hot).
    hidden_size : int, default 64
        Residual-trunk width **and** the number of first-layer PWM filters. The MBConv
        factorization makes ``64`` affordable (``~0.60M`` params).
    first_kernel_size : int, default 11
        Kernel of the motif-scanning first conv (``Conv1d(in_channels, hidden_size,
        first_kernel_size)``). Odd (same-length padding assumes an odd kernel).
    kernel_size, atrous_rate : tuple of int
        Per-block kernel / dilation (equal length; defines the stack depth). Default 2k
        schedule -> ``context_length = 2000``.
    num_classes : int, default 3
        Output classes (none / donor / acceptor); 3-class softmax head.
    flanking_size : int, default 1000
        Context nt per side; the trunk output is cropped by this many positions on each
        end so the head only scores the central window ``W = L - 2 * flanking_size``.
    norm : {"rmsnorm", "layernorm", "batchnorm", "none"}, default "rmsnorm"
        Normalization used throughout each :class:`MBConvBlock` (batch-independent by
        default, as in conv2k).
    expansion : int, default 4
        MBConv inverted-residual expansion factor (``inner = expansion * hidden_size``).
    se_reduction : int, default 4
        Squeeze-excitation reduction (bottleneck width ``hidden_size // se_reduction``).
    activation : {"silu", "relu", "gelu"}, default "silu"
        Block activation (LegNet-faithful SiLU by default).
    """

    in_channels: int = 4
    hidden_size: int = HIDDEN_SIZE
    first_kernel_size: int = FIRST_KERNEL_SIZE
    kernel_size: tuple[int, ...] = KERNEL_SIZE
    atrous_rate: tuple[int, ...] = ATROUS_RATE
    num_classes: int = 3
    flanking_size: int = 1000
    norm: Literal["rmsnorm", "layernorm", "batchnorm", "none"] = "rmsnorm"
    expansion: int = EXPANSION
    se_reduction: int = SE_REDUCTION
    activation: Literal["silu", "relu", "gelu"] = "silu"

    def __post_init__(self) -> None:
        # JSON round-trips (checkpoints) turn tuples into lists; normalize back.
        self.kernel_size = tuple(self.kernel_size)
        self.atrous_rate = tuple(self.atrous_rate)
        if len(self.kernel_size) != len(self.atrous_rate):
            raise ValueError("kernel_size and atrous_rate must have equal length")
        if any(k % 2 == 0 for k in self.kernel_size):
            raise ValueError("kernel_size entries must be odd (same-padding assumes odd kernels)")
        if self.first_kernel_size % 2 == 0:
            raise ValueError("first_kernel_size must be odd (same-padding assumes odd kernels)")
        if self.norm not in ("rmsnorm", "layernorm", "batchnorm", "none"):
            raise ValueError(f"unknown norm {self.norm!r}")
        if self.activation not in ("silu", "relu", "gelu"):
            raise ValueError(f"unknown activation {self.activation!r}")
        if self.expansion < 1:
            raise ValueError("expansion must be >= 1")
        if self.se_reduction < 1:
            raise ValueError("se_reduction must be >= 1")


# --------------------------------------------------------------------------- #
# Backbone -- MBConv block replaces conv2k.ResBlock; _Encoder topology unchanged
# --------------------------------------------------------------------------- #
class MBConvBlock(nn.Module):
    """LegNet-style MBConv inverted-residual block (depthwise-separable + SE).

    Replaces conv2k's :class:`ResBlock`. The two dilated depthwise convs (``groups =
    inner``) carry the full 2k receptive field; the 1x1 expand / project and the SE
    branch have kernel 1 and add nothing to the convolutional RF. ``H`` in == ``H`` out,
    so the block is wrapped in an additive residual.
    """

    def __init__(self, hidden_size: int, kernel_size: int, atrous_rate: int,
                 norm: str, expansion: int, se_reduction: int, activation: str):
        super().__init__()
        inner = expansion * hidden_size
        padding = atrous_rate * (kernel_size - 1) // 2  # "same" padding (odd kernel, stride 1)
        self.expand = nn.Sequential(
            nn.Conv1d(hidden_size, inner, 1, bias=False),
            _make_norm(norm, inner),
            _make_activation(activation),
        )
        self.depthwise1 = nn.Sequential(
            nn.Conv1d(inner, inner, kernel_size, dilation=atrous_rate, padding=padding, groups=inner),
            _make_norm(norm, inner),
            _make_activation(activation),
        )
        self.depthwise2 = nn.Sequential(
            nn.Conv1d(inner, inner, kernel_size, dilation=atrous_rate, padding=padding, groups=inner),
            _make_norm(norm, inner),
            _make_activation(activation),
        )
        self.se = SELayer(inp=hidden_size, oup=inner, reduction=se_reduction)
        self.project = nn.Sequential(
            nn.Conv1d(inner, hidden_size, 1, bias=False),
            _make_norm(norm, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.expand(x)
        out = self.depthwise1(out)
        out = self.depthwise2(out)
        out = self.se(out)
        out = self.project(out)
        return out + x


class _Encoder(nn.Module):
    """Residual dilated-CNN trunk with periodic dense 1x1 skips (Pangolin pattern).

    Identical topology to :class:`loris_core.models.loris_core_conv2k._Encoder`; only the
    per-unit block type is :class:`MBConvBlock` instead of ``ResBlock``.
    """

    def __init__(self, config: LorisCoreMobile2kConfig):
        super().__init__()
        self.kernel_size = config.kernel_size
        self.atrous_rate = config.atrous_rate
        self.skip = nn.Conv1d(config.hidden_size, config.hidden_size, 1)
        self.resblocks = nn.ModuleList()
        self.convs = nn.ModuleList()
        n = len(self.kernel_size)
        for i in range(n):
            self.resblocks.append(
                MBConvBlock(
                    config.hidden_size, self.kernel_size[i], self.atrous_rate[i],
                    config.norm, config.expansion, config.se_reduction, config.activation,
                )
            )
            if ((i + 1) % 4 == 0) or ((i + 1) == n):
                self.convs.append(nn.Conv1d(config.hidden_size, config.hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.skip(x)  # accumulated dense-skip sum
        j = 0
        n = len(self.kernel_size)
        for i in range(n):
            x = self.resblocks[i](x)
            if ((i + 1) % 4 == 0) or ((i + 1) == n):
                h = h + self.convs[j](x)
                j += 1
        return h


# --------------------------------------------------------------------------- #
# Output + model
# --------------------------------------------------------------------------- #
@dataclass
class LorisCoreMobile2kOutput:
    """Lightweight forward output (replaces ``transformers.utils.ModelOutput``)."""

    logits: torch.Tensor
    last_hidden_state: torch.Tensor | None = None


class LorisCoreMobile2k(nn.Module):
    """MobileNet/LegNet-ized SpliceAI-2k token classifier with a PWM-inspectable first conv.

    ``(B, 4, L)`` one-hot -> ``(B, W, C)`` logits. The trunk output is cropped by
    ``flanking_size`` on each side before the 1x1 classifier head, so the output window
    ``W = L - 2 * flanking_size`` is scored with full receptive-field context. Same I/O
    contract as :class:`loris_core.models.loris_core_conv2k.LorisCoreConv2k`.
    """

    def __init__(self, config: LorisCoreMobile2kConfig):
        super().__init__()
        self.config = config
        self.flanking_size = config.flanking_size
        # Motif-scanning first layer: the PWM bank whose weights render as logos.
        self.embedding = nn.Conv1d(
            config.in_channels, config.hidden_size, config.first_kernel_size,
            padding=config.first_kernel_size // 2,
        )
        self.encoder = _Encoder(config)
        self.classifier = nn.Conv1d(config.hidden_size, config.num_classes, 1)

    def forward(self, input_ids: torch.Tensor, output_last_hidden_state: bool = False) -> LorisCoreMobile2kOutput:
        x = self.embedding(input_ids)          # (B, H, L)
        h = self.encoder(x)                    # (B, H, L)
        if self.flanking_size > 0:
            h = h[:, :, self.flanking_size:-self.flanking_size]   # crop to window
        logits = self.classifier(h)            # (B, C, W)
        logits = logits.permute(0, 2, 1).contiguous()            # (B, W, C) channel_last
        return LorisCoreMobile2kOutput(
            logits=logits,
            last_hidden_state=h if output_last_hidden_state else None,
        )

    # ---- checkpoint glue (used by loris_core.train.checkpoint) ---------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "LorisCoreMobile2k":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(LorisCoreMobile2kConfig(**config_kwargs))


if __name__ == "__main__":
    cfg = LorisCoreMobile2kConfig()  # h64, e4, se4, rmsnorm, silu
    model = LorisCoreMobile2k(cfg).eval()
    n_params = sum(p.numel() for p in model.parameters())
    length = 7000  # window 5000 + 2 * flank 1000
    x = torch.randn(2, cfg.in_channels, length)
    with torch.no_grad():
        out = model(x)
    w = length - 2 * cfg.flanking_size
    assert out.logits.shape == (2, w, cfg.num_classes), out.logits.shape
    assert tuple(model.embedding.weight.shape) == (cfg.hidden_size, cfg.in_channels, cfg.first_kernel_size)
    cl = context_length(cfg.kernel_size, cfg.atrous_rate)
    rf = cl + cfg.first_kernel_size - 1
    # RF-unchanged guarantee (byte-identical to conv2k's 2k schedule).
    assert cl == 2000, f"context_length {cl} != 2000 (RF changed!)"
    assert rf == 2010, f"RF {rf} != 2010 (RF changed!)"
    print(f"hidden={cfg.hidden_size} expansion={cfg.expansion} se_reduction={cfg.se_reduction} "
          f"norm={cfg.norm} activation={cfg.activation}: params={n_params:,} "
          f"logits={tuple(out.logits.shape)} embedding={tuple(model.embedding.weight.shape)} "
          f"context_length={cl} RF={rf}")
