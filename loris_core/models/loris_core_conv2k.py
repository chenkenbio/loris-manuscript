#!/usr/bin/env python3
r"""LorisCoreConv2k -- a SpliceAI-2k conv model with a PWM-inspectable first layer.

A self-contained sibling of :class:`loris_core.models.spliceai.SpliceAI` that keeps
SpliceAI's proven residual dilated-CNN backbone (2000 nt context) but changes three
things to serve both accuracy and *interpretability*:

1. **Real motif-scanning first layer.** SpliceAI's first layer is ``Conv1d(4, H, 1)``
   -- a pure per-position re-embedding with no motif structure, so its weights are not
   readable. Here it becomes a real ``Conv1d(4, hidden_size, first_kernel_size)``
   (same-length, ``first_kernel_size=11`` by default), so layer 1 is a bank of
   PWM-like filters whose ``(hidden_size, 4, first_kernel_size)`` weights can be
   rendered as sequence logos. (With ``hidden_size=64`` this is the ``(64, 4, 11)``
   bank; ``hidden_size=32`` gives a 32-filter bank -- conv2k-d32 is then *literally*
   SpliceAI-2k with the embedding kernel changed from 1 to 11.)
2. **Wider trunk** -- ``hidden_size`` is a knob (SpliceAI's 32 vs a wider 64).
3. **Modern normalization** -- RMSNorm / LayerNorm (batch-independent) instead of
   BatchNorm, whose batch-coupling is undesirable for genomic token classification.

Everything else mirrors the validated SpliceAI design: the Pangolin-style
pre-activation :class:`ResBlock` v2 stack and the dense 1x1 skip every 4 blocks
(:class:`_Encoder`). The framework couplings are removed just like ``spliceai.py``
(``transformers.utils.ModelOutput`` -> :class:`LorisCoreConv2kOutput`; a plain
:class:`torch.nn.Module` + a :meth:`LorisCoreConv2k.from_config` classmethod so
checkpoint I/O lives in :mod:`loris_core.train.checkpoint`).

Layout (fixed, ``channel_last`` output -- identical to :class:`SpliceAI`)
-------------------------------------------------------------------------
input  ``(B, 4, L)``  one-hot, ``L = window + 2 * flanking_size``
output ``(B, W, num_classes)`` logits over the central window ``W = L - 2*flanking``

Class order for the ``num_classes == 3`` head is ``{0: none, 1: donor, 2: acceptor}``
(the loris_core / tsplice convention), scored with a 3-class softmax exactly like
:class:`SpliceAI`.

2k schedule (12 residual units, context ``CL = 2 * sum(AR * (K-1)) = 2000``)
---------------------------------------------------------------------------
``kernel_size = (11,11,11,11, 11,11,11,11, 21,21,21,21)``
``atrous_rate = ( 1, 1, 1, 1,  4, 4, 4, 4, 10,10,10,10)`` -> ``flanking_size = 1000``.
The kernel-11 first conv adds ``first_kernel_size - 1 = 10`` to the receptive field
(RF ~= 2010 vs 2*flank = 2000), a negligible <=5 nt underlap only at the extreme
window edges -- ``flanking_size=1000`` is kept.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

#: Default residual-trunk width (wider than SpliceAI's 32; the sweep also trains 32).
HIDDEN_SIZE = 64
#: Default motif-scanning first-conv kernel (bakes a PWM-like scan into layer 1).
FIRST_KERNEL_SIZE = 11
#: 2k schedule -- convolution kernel size per residual unit.
KERNEL_SIZE: tuple[int, ...] = (11, 11, 11, 11, 11, 11, 11, 11,
                                21, 21, 21, 21)
#: 2k schedule -- atrous (dilation) rate per residual unit.
ATROUS_RATE: tuple[int, ...] = (1, 1, 1, 1, 4, 4, 4, 4,
                                10, 10, 10, 10)


def context_length(kernel_size: tuple[int, ...], atrous_rate: tuple[int, ...]) -> int:
    """Analytic trunk context ``CL = 2 * sum(AR * (K - 1))`` (nt seen per output base).

    Two stride-1 dilated convs per :class:`ResBlock` each add ``AR * (K - 1)`` to the
    span, so the residual trunk alone covers ``2 * sum(AR * (K - 1))``; the default 2k
    schedule gives ``2 * 1000 = 2000`` -- matched by ``flanking_size = 1000``.
    """
    return 2 * sum(a * (k - 1) for k, a in zip(kernel_size, atrous_rate))


# --------------------------------------------------------------------------- #
# Normalization (batch-independent RMS/Layer, ported from loris_core_v0._make_norm)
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


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class LorisCoreConv2kConfig:
    """LorisCoreConv2k architecture configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    in_channels : int, default 4
        Input channels (ACGT one-hot).
    hidden_size : int, default 64
        Residual-trunk width **and** the number of first-layer PWM filters. The sweep
        trains ``32`` (SpliceAI's width) and ``64``.
    first_kernel_size : int, default 11
        Kernel of the motif-scanning first conv (``Conv1d(in_channels, hidden_size,
        first_kernel_size)``). Odd (same-length padding assumes an odd kernel).
    kernel_size, atrous_rate : tuple of int
        Per-residual-unit kernel / dilation (equal length; defines the stack depth).
        Default 2k schedule -> ``context_length = 2000``.
    num_classes : int, default 3
        Output classes (none / donor / acceptor); 3-class softmax head.
    flanking_size : int, default 1000
        Context nt per side; the trunk output is cropped by this many positions on each
        end so the head only scores the central window ``W = L - 2 * flanking_size``.
    norm : {"rmsnorm", "layernorm", "batchnorm", "none"}, default "rmsnorm"
        Pre-activation normalization in every :class:`ResBlock`.
    """

    in_channels: int = 4
    hidden_size: int = HIDDEN_SIZE
    first_kernel_size: int = FIRST_KERNEL_SIZE
    kernel_size: tuple[int, ...] = KERNEL_SIZE
    atrous_rate: tuple[int, ...] = ATROUS_RATE
    num_classes: int = 3
    flanking_size: int = 1000
    norm: Literal["rmsnorm", "layernorm", "batchnorm", "none"] = "rmsnorm"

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


# --------------------------------------------------------------------------- #
# Backbone (mirrors spliceai.ResBlock / spliceai._Encoder, minus attention modes)
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    """Pangolin-style ResBlock v2: pre-activation ``(norm -> ReLU -> dilated Conv1d) x2`` + skip."""

    def __init__(self, hidden_size: int, kernel_size: int, atrous_rate: int, norm: str):
        super().__init__()
        padding = atrous_rate * (kernel_size - 1) // 2  # "same" padding (odd kernel, stride 1)
        self.block1 = nn.Sequential(
            _make_norm(norm, hidden_size),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, dilation=atrous_rate, padding=padding),
        )
        self.block2 = nn.Sequential(
            _make_norm(norm, hidden_size),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, dilation=atrous_rate, padding=padding),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        return out + x


class _Encoder(nn.Module):
    """Residual dilated-CNN trunk with periodic dense 1x1 skip connections (Pangolin pattern)."""

    def __init__(self, config: LorisCoreConv2kConfig):
        super().__init__()
        self.kernel_size = config.kernel_size
        self.atrous_rate = config.atrous_rate
        self.skip = nn.Conv1d(config.hidden_size, config.hidden_size, 1)
        self.resblocks = nn.ModuleList()
        self.convs = nn.ModuleList()
        n = len(self.kernel_size)
        for i in range(n):
            self.resblocks.append(
                ResBlock(config.hidden_size, self.kernel_size[i], self.atrous_rate[i], config.norm)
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
class LorisCoreConv2kOutput:
    """Lightweight forward output (replaces ``transformers.utils.ModelOutput``)."""

    logits: torch.Tensor
    last_hidden_state: torch.Tensor | None = None


class LorisCoreConv2k(nn.Module):
    """SpliceAI-2k token classifier with a PWM-inspectable first conv.

    ``(B, 4, L)`` one-hot -> ``(B, W, C)`` logits. The trunk output is cropped by
    ``flanking_size`` on each side before the 1x1 classifier head, so the output window
    ``W = L - 2 * flanking_size`` is scored with full receptive-field context.
    """

    def __init__(self, config: LorisCoreConv2kConfig):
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

    def forward(self, input_ids: torch.Tensor, output_last_hidden_state: bool = False) -> LorisCoreConv2kOutput:
        x = self.embedding(input_ids)          # (B, H, L)
        h = self.encoder(x)                    # (B, H, L)
        if self.flanking_size > 0:
            h = h[:, :, self.flanking_size:-self.flanking_size]   # crop to window
        logits = self.classifier(h)            # (B, C, W)
        logits = logits.permute(0, 2, 1).contiguous()            # (B, W, C) channel_last
        return LorisCoreConv2kOutput(
            logits=logits,
            last_hidden_state=h if output_last_hidden_state else None,
        )

    # ---- checkpoint glue (used by loris_core.train.checkpoint) ---------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "LorisCoreConv2k":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(LorisCoreConv2kConfig(**config_kwargs))


if __name__ == "__main__":
    for hidden in (32, 64):
        cfg = LorisCoreConv2kConfig(hidden_size=hidden)
        model = LorisCoreConv2k(cfg).eval()
        n_params = sum(p.numel() for p in model.parameters())
        length = 7000  # window 5000 + 2 * flank 1000
        x = torch.randn(2, cfg.in_channels, length)
        with torch.no_grad():
            out = model(x)
        w = length - 2 * cfg.flanking_size
        assert out.logits.shape == (2, w, cfg.num_classes), out.logits.shape
        assert tuple(model.embedding.weight.shape) == (hidden, cfg.in_channels, cfg.first_kernel_size)
        cl = context_length(cfg.kernel_size, cfg.atrous_rate)
        print(f"hidden={hidden}: params={n_params:,} logits={tuple(out.logits.shape)} "
              f"embedding={tuple(model.embedding.weight.shape)} context_length={cl} "
              f"RF~={cl + cfg.first_kernel_size - 1}")
