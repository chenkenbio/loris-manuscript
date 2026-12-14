#!/usr/bin/env python3
r"""Vendored SpliceAI (moved from ``analysis/spliceai-pangolin_FT/pilot-tests``).

A self-contained SpliceAI-style residual dilated-CNN token classifier with no
``seedat`` / ``transformers`` dependency. The architecture is byte-for-byte the
validated design (Pangolin-style ResBlock v2 stack, ``vanilla`` / ``se`` / ``eca``
channel-attention modes); only the framework couplings are removed:

- ``transformers.utils.ModelOutput`` -> the local :class:`SpliceAIOutput` dataclass.
- ``seedat.modules.base_model.SeedatBaseModel`` -> plain :class:`torch.nn.Module`
  plus a :meth:`SpliceAI.from_config` classmethod (checkpoint rebuild) so I/O lives
  in :mod:`loris_core.train.checkpoint`.

Layout (fixed, ``channel_last`` output)
--------------------------------------
input  ``(B, 4, L)``  one-hot, ``L = window + 2 * flanking_size``
output ``(B, W, num_classes)`` logits over the central window ``W = L - 2*flanking``

Class order for the ``num_classes == 3`` head is ``{0: none, 1: donor, 2: acceptor}``
(the loris_core / tsplice convention). Note this differs from the published Illumina
SpliceAI head order ``{0: none, 1: acceptor, 2: donor}`` -- warm-starting from an
official checkpoint therefore permutes the classifier channels 1<->2 (see
:mod:`loris_core.models.warmstart`).

Author: Ken Chen (chenkenbio@gmail.com), ported from work by the same author.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

#: Reference SpliceAI-10k residual-unit hyperparameters (hidden=32).
HIDDEN_SIZE = 32
#: Convolution kernel size per residual unit.
KERNEL_SIZE: tuple[int, ...] = (11, 11, 11, 11, 11, 11, 11, 11,
                                21, 21, 21, 21, 41, 41, 41, 41)
#: Atrous (dilation) rate per residual unit.
ATROUS_RATE: tuple[int, ...] = (1, 1, 1, 1, 4, 4, 4, 4,
                                10, 10, 10, 10, 25, 25, 25, 25)


@dataclass
class SpliceAIConfig:
    """SpliceAI architecture configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    mode : {"vanilla", "se", "eca"}
        Residual-unit channel attention. ``vanilla`` = none, ``se`` =
        Squeeze-Excitation, ``eca`` = Efficient Channel Attention.
    in_channels : int, default 4
        Input channels (ACGT one-hot).
    hidden_size : int, default 32
        Residual-trunk width.
    kernel_size, atrous_rate : tuple of int
        Per-residual-unit kernel / dilation (length defines the stack depth).
    num_classes : int, default 3
        Output classes (none / donor / acceptor).
    flanking_size : int, default 5000
        Context nt per side; the trunk output is cropped by this many positions on
        each end so the head only scores the central window.
    se_reduction : int, default 8
        SE bottleneck reduction (``mode="se"``).
    eca_gamma, eca_beta : int
        ECA gating parameters (``mode="eca"``).
    add_bn : bool, default False
        Add a norm layer before each dense skip 1x1 conv.
    norm : {"batch", "layer", "none"}, default "batch"
        Pre-activation normalization in every :class:`ResBlock` (and the optional
        ``add_bn`` dense-skip path). ``batch`` = BatchNorm1d (reference default,
        keeps existing checkpoints loadable), ``layer`` = batch-independent
        :class:`ChannelLayerNorm`, ``none`` = no normalization.
    bn_eps : float, default 1e-5
        Epsilon for ``norm="batch"`` :class:`torch.nn.BatchNorm1d` layers. The
        PyTorch default (``1e-5``) is used for from-scratch training and Pangolin
        warm-starts. The published Illumina SpliceAI trained with ``1e-3``; setting
        this to ``1e-3`` when remapping an official checkpoint keeps the vanilla
        copy numerically faithful (see :mod:`loris_core.models.warmstart`). Persisted
        in the config so the value travels with the checkpoint; ignored for the
        other ``norm`` modes.
    bn_momentum : float, default 0.1
        Running-stat momentum for ``norm="batch"`` layers (PyTorch convention:
        ``running = (1 - m) * running + m * batch``). ``0.1`` is the PyTorch default
        (old checkpoints load unchanged); ``0.01`` matches Keras' ``momentum=0.99``
        used by the original SpliceAI training.
    """

    mode: Literal["vanilla", "se", "eca"] = "vanilla"
    in_channels: int = 4
    hidden_size: int = HIDDEN_SIZE
    kernel_size: tuple[int, ...] = KERNEL_SIZE
    atrous_rate: tuple[int, ...] = ATROUS_RATE
    num_classes: int = 3
    flanking_size: int = 5000
    se_reduction: int = 8
    eca_gamma: int = 2
    eca_beta: int = 1
    add_bn: bool = False
    norm: Literal["batch", "layer", "none"] = "batch"
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1

    def __post_init__(self) -> None:
        # JSON round-trips (checkpoints) turn tuples into lists; normalize back.
        self.kernel_size = tuple(self.kernel_size)
        self.atrous_rate = tuple(self.atrous_rate)
        if len(self.kernel_size) != len(self.atrous_rate):
            raise ValueError("kernel_size and atrous_rate must have equal length")
        if self.norm not in ("batch", "layer", "none"):
            raise ValueError(f"unknown norm {self.norm!r}")


class SENet1d(nn.Module):
    """Squeeze-and-Excitation channel attention (1D)."""

    def __init__(self, channel: int, reduction: int):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


class ECA1d(nn.Module):
    """Efficient Channel Attention (1D)."""

    def __init__(self, in_channels: int, gamma: int = 2, beta: int = 1):
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)          # (b, c, 1)
        y = self.conv(y)              # (b, c, 1)
        y = torch.sigmoid(y)
        return x * (self.gamma * y + self.beta)


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels for ``(B, C, L)`` tensors (per-position, batch-independent)."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, L)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def _make_norm(norm: str, num_channels: int, bn_eps: float = 1e-5,
               bn_momentum: float = 0.1) -> nn.Module:
    """Build the pre-activation normalization layer selected by ``norm``.

    Parameters
    ----------
    norm : {"batch", "layer", "none"}
        ``batch`` = :class:`torch.nn.BatchNorm1d` (reference SpliceAI default),
        ``layer`` = :class:`ChannelLayerNorm` (batch-independent), ``none`` =
        :class:`torch.nn.Identity` (no normalization).
    num_channels : int
        Channel width to normalize over.
    bn_eps : float, default 1e-5
        Epsilon for the ``batch`` case (ignored otherwise).
    bn_momentum : float, default 0.1
        Running-stat momentum for the ``batch`` case (ignored otherwise).
    """
    if norm == "batch":
        return nn.BatchNorm1d(num_channels, eps=bn_eps, momentum=bn_momentum)
    if norm == "layer":
        return ChannelLayerNorm(num_channels)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {norm!r}")


class ResBlock(nn.Module):
    """Pangolin-style ResBlock v2 (pre-activation, dilated) + optional attention."""

    def __init__(
        self,
        *,
        mode: str,
        hidden_size: int,
        kernel_size: int,
        dilation_rate: int,
        se_reduction: int = 8,
        eca_gamma: int = 2,
        eca_beta: int = 1,
        norm: str = "batch",
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
    ):
        super().__init__()
        # "same" padding for a stride-1 dilated conv with an odd kernel.
        padding = dilation_rate * (kernel_size - 1) // 2
        self.block1 = nn.Sequential(
            _make_norm(norm, hidden_size, bn_eps, bn_momentum),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, dilation=dilation_rate, padding=padding),
        )
        self.block2 = nn.Sequential(
            _make_norm(norm, hidden_size, bn_eps, bn_momentum),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, dilation=dilation_rate, padding=padding),
        )
        if mode == "vanilla":
            self.block3: nn.Module = nn.Identity()
        elif mode == "se":
            self.block3 = SENet1d(hidden_size, reduction=se_reduction)
        elif mode == "eca":
            self.block3 = ECA1d(hidden_size, gamma=eca_gamma, beta=eca_beta)
        else:
            raise NotImplementedError(f"unknown mode {mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)
        return out + x


class _Encoder(nn.Module):
    """Residual dilated-CNN trunk with periodic dense skip connections."""

    def __init__(self, config: SpliceAIConfig):
        super().__init__()
        self.kernel_size = config.kernel_size
        self.atrous_rate = config.atrous_rate
        attn_kw = dict(
            se_reduction=config.se_reduction,
            eca_gamma=config.eca_gamma,
            eca_beta=config.eca_beta,
        )
        self.skip = nn.Conv1d(config.hidden_size, config.hidden_size, 1)
        self.resblocks = nn.ModuleList()
        self.convs = nn.ModuleList()
        for i in range(len(self.kernel_size)):
            self.resblocks.append(
                ResBlock(
                    mode=config.mode,
                    hidden_size=config.hidden_size,
                    kernel_size=self.kernel_size[i],
                    dilation_rate=self.atrous_rate[i],
                    norm=config.norm,
                    bn_eps=config.bn_eps,
                    bn_momentum=config.bn_momentum,
                    **attn_kw,
                )
            )
            if ((i + 1) % 4 == 0) or ((i + 1) == len(self.kernel_size)):
                if config.add_bn:
                    self.convs.append(nn.Sequential(
                        _make_norm(config.norm, config.hidden_size, config.bn_eps,
                                   config.bn_momentum),
                        nn.Conv1d(config.hidden_size, config.hidden_size, 1),
                    ))
                else:
                    self.convs.append(nn.Conv1d(config.hidden_size, config.hidden_size, 1))

    def forward(
        self, x: torch.Tensor, output_block_hidden_states: list[int] | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run the trunk; optionally also return per-block residual-stream taps.

        When ``output_block_hidden_states`` is a non-empty list of 1-indexed block
        numbers, the residual stream ``x`` captured *after* each requested block's
        residual add is collected into a dict and returned alongside ``h`` as
        ``(h, taps)``. When ``None``/empty the legacy ``h`` is returned unchanged.
        """
        h = self.skip(x)  # accumulated dense-skip sum
        want = set(output_block_hidden_states) if output_block_hidden_states else None
        taps: dict[int, torch.Tensor] = {}
        j = 0
        for i in range(len(self.kernel_size)):
            x = self.resblocks[i](x)
            if want is not None and (i + 1) in want:
                taps[i + 1] = x
            if ((i + 1) % 4 == 0) or ((i + 1) == len(self.kernel_size)):
                h = h + self.convs[j](x)
                j += 1
        if want is not None:
            return h, taps
        return h


@dataclass
class SpliceAIOutput:
    """Lightweight forward output (replaces ``transformers.utils.ModelOutput``)."""

    logits: torch.Tensor
    last_hidden_state: torch.Tensor | None = None
    block_hidden_states: dict[int, torch.Tensor] | None = None


class SpliceAI(nn.Module):
    """SpliceAI token classifier: ``(B, 4, L)`` one-hot -> ``(B, W, C)`` logits.

    The trunk output is cropped by ``flanking_size`` on each side before the 1x1
    classifier head, so the output window ``W = L - 2 * flanking_size`` is scored
    with full receptive-field context.
    """

    def __init__(self, config: SpliceAIConfig):
        super().__init__()
        self.config = config
        self.flanking_size = config.flanking_size
        self.embedding = nn.Conv1d(config.in_channels, config.hidden_size, 1)
        self.encoder = _Encoder(config)
        self.classifier = nn.Conv1d(config.hidden_size, config.num_classes, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        output_last_hidden_state: bool = False,
        output_block_hidden_states: list[int] | None = None,
    ) -> SpliceAIOutput:
        x = self.embedding(input_ids)          # (B, H, L)
        if output_block_hidden_states:
            h, taps = self.encoder(x, output_block_hidden_states=output_block_hidden_states)
        else:
            h = self.encoder(x)                # (B, H, L)
            taps = None
        if self.flanking_size > 0:
            h = h[:, :, self.flanking_size:-self.flanking_size]   # crop to window
            if taps is not None:
                # crop each tap with the SAME slice as h so it is 1:1 aligned with logits
                taps = {b: t[:, :, self.flanking_size:-self.flanking_size] for b, t in taps.items()}
        logits = self.classifier(h)            # (B, C, W)
        logits = logits.permute(0, 2, 1).contiguous()            # (B, W, C) channel_last
        return SpliceAIOutput(
            logits=logits,
            last_hidden_state=h if output_last_hidden_state else None,
            block_hidden_states=taps,
        )

    # ---- checkpoint glue (used by loris_core.train.checkpoint) ---------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "SpliceAI":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(SpliceAIConfig(**config_kwargs))
