#!/usr/bin/env python3
r"""Domain-adversarial wrapper for SpliceAI (DANN; Ganin & Lempitsky 2015/2016).

Attaches an auxiliary discriminator to :class:`~loris_core.models.spliceai.SpliceAI`'s
shared trunk through a **Gradient-Reversal Layer (GRL)**. The auxiliary head is
trained to recover a *coding* signal (codon phase or coding-status) from the trunk
representation; the GRL negates that head's gradient as it flows back into the trunk,
pushing the shared features to become **invariant** to the coding signal while the
splice head keeps training normally. Net effect: SpliceAI is forced to predict
donors/acceptors *without* being able to read out coding / 3-nt-periodicity information.

Components
----------
* :class:`GradientReversal` -- ``autograd.Function``: identity forward, ``-lambda *
  grad`` backward.
* :class:`GradientReversalLayer` -- ``nn.Module`` holding a *mutable* ``lambda_`` set
  each optimizer step from :func:`lambda_schedule`.
* :class:`AdversarialHead` -- ``Conv1d(H,mid,1) -> ReLU -> Conv1d(mid, n_aux, 1)`` over
  the ``(B, H, W)`` trunk features.
* :class:`AdversarialSpliceAI` -- taps ``SpliceAI.forward(..., output_last_hidden_state
  =True)`` for the cropped ``(B, H, W)`` features (aligned 1:1 with the logits) and
  returns both the splice logits and the aux logits. The backbone is **untouched**, so
  ``model.backbone`` is a plain ``SpliceAI`` that the eval / csp001 tooling loads
  unchanged.
* :func:`lambda_schedule` -- the DANN warmup + sigmoid ramp for ``lambda``.

The GRL sits **between** the trunk and the head (``h -> grl -> aux_head``), so the
head's own gradient never passes through the GRL: during the ``lambda == 0`` warmup the
head trains into a competent discriminator on the (already informative) pretrained
features while the trunk receives *zero* adversarial gradient. By the time ``lambda > 0``
the reversed gradient is meaningful, not noise -- what makes the ramp safe.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from loris_core.models.spliceai import SpliceAI


class GradientReversal(torch.autograd.Function):
    r"""Identity in the forward pass; sign-flipped + scaled gradient in the backward.

    Implements the DANN gradient-reversal operator: ``forward(x) = x`` and
    ``backward(grad) = -lambda * grad``. ``lambda_`` is passed per call (a plain
    Python float), so the layer can update it every optimizer step without rebuilding
    the graph.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambda_: float) -> torch.Tensor:  # noqa: D102
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # noqa: D102
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """Gradient-reversal layer holding a mutable ``lambda_`` (set from the schedule).

    Parameters
    ----------
    lambda_ : float, default 0.0
        Initial reversal strength. The trainer overwrites ``self.lambda_`` each
        optimizer step via :func:`lambda_schedule`.
    """

    def __init__(self, lambda_: float = 0.0):
        super().__init__()
        self.lambda_ = float(lambda_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversal.apply(x, self.lambda_)


class AdversarialHead(nn.Module):
    """Per-position auxiliary discriminator over the trunk features.

    ``Conv1d(hidden, mid, 1) -> ReLU -> Conv1d(mid, n_aux_classes, 1)``; operates on
    ``(B, hidden, W)`` and returns ``(B, n_aux_classes, W)``. Kept deliberately small
    (two 1x1 convs) -- it is a *readout probe*, not a second model.

    Parameters
    ----------
    n_aux_classes : int
        Number of auxiliary classes (3 for codon phase, 2 for coding status).
    hidden : int, default 32
        Trunk feature width (``SpliceAI`` hidden size).
    mid : int, default 64
        Hidden width of the head's 1x1-conv bottleneck.
    """

    def __init__(self, n_aux_classes: int, hidden: int = 32, mid: int = 64):
        super().__init__()
        self.n_aux_classes = int(n_aux_classes)
        self.hidden = int(hidden)
        self.mid = int(mid)
        self.net = nn.Sequential(
            nn.Conv1d(self.hidden, self.mid, 1),
            nn.ReLU(),
            nn.Conv1d(self.mid, self.n_aux_classes, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # (B, hidden, W) -> (B, n_aux, W)
        return self.net(h)


@dataclass
class AdversarialOutput:
    """Forward output of :class:`AdversarialSpliceAI`.

    Attributes
    ----------
    logits : torch.Tensor
        Splice logits ``(B, W, num_classes)`` from the backbone (unchanged).
    aux_logits : torch.Tensor
        Auxiliary logits ``(B, W, n_aux_classes)`` from the GRL + aux head.
    """

    logits: torch.Tensor
    aux_logits: torch.Tensor | list[torch.Tensor]


class AdversarialSpliceAI(nn.Module):
    """SpliceAI + gradient-reversed auxiliary head (domain-adversarial training).

    Parameters
    ----------
    backbone : SpliceAI
        The splice-site model whose trunk representation is de-confounded. Saved back
        out (``model.backbone``) as a clean vanilla ``SpliceAI`` after training.
    aux_head : AdversarialHead
        The auxiliary discriminator.
    grl : GradientReversalLayer
        The gradient-reversal layer between trunk and head.
    """

    def __init__(self, backbone: SpliceAI, aux_head: AdversarialHead, grl: GradientReversalLayer):
        super().__init__()
        self.backbone = backbone
        self.aux_head = aux_head
        self.grl = grl

    def forward(self, input_ids: torch.Tensor) -> AdversarialOutput:
        out = self.backbone(input_ids, output_last_hidden_state=True)
        h = out.last_hidden_state                  # (B, H, W): cropped, aligned to logits
        aux_logits = self.aux_head(self.grl(h))    # (B, n_aux, W)
        aux_logits = aux_logits.permute(0, 2, 1).contiguous()   # (B, W, n_aux)
        return AdversarialOutput(logits=out.logits, aux_logits=aux_logits)

    # ---- checkpoint glue (so best.adv.pt reloads via loris_core.train.checkpoint) ----
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this wrapper (backbone config + head dims)."""
        return {
            "backbone_config": self.backbone.config_dict(),
            "n_aux_classes": self.aux_head.n_aux_classes,
            "aux_mid": self.aux_head.mid,
        }

    @classmethod
    def from_config(
        cls, *, backbone_config: dict[str, Any], n_aux_classes: int, aux_mid: int = 64
    ) -> "AdversarialSpliceAI":
        """Rebuild a wrapper from a flat config dict (checkpoint reconstruction)."""
        backbone = SpliceAI.from_config(**backbone_config)
        aux_head = AdversarialHead(
            n_aux_classes=n_aux_classes, hidden=backbone.config.hidden_size, mid=aux_mid
        )
        return cls(backbone, aux_head, GradientReversalLayer(0.0))


class ShallowAdversarialSpliceAI(AdversarialSpliceAI):
    r"""SpliceAI + gradient-reversed aux heads on **shallow, small-RF residual taps** (adv004).

    Where :class:`AdversarialSpliceAI` attaches one aux head to the full-RF (~10 kb)
    aggregated trunk ``h``, this variant attaches **one aux head per requested ResBlock
    tap** (via ``SpliceAI.forward(..., output_block_hidden_states=tap_blocks)``), each with
    a small receptive field (block 4 -> 81 nt, block 6 -> 241 nt, block 8 -> 401 nt). A
    lnc-vs-mRNA discriminator on a small-RF tap can only separate on **local sequence
    content** (codon usage / coding), so the shared GRL scrubs only that local shortcut and
    leaves long-range exon/intron length signal (blocks 8-16) untouched.

    All taps share **one** :class:`GradientReversalLayer` (attribute name ``grl`` kept so the
    trainer's ``model.grl.lambda_ = ...`` works unchanged). Each tap is the 32-channel
    residual stream, so :class:`AdversarialHead` (``hidden=32``) is reused per tap. The
    per-tap aux logits are returned as a **list** (aligned 1:1 with the logits / aux label);
    the trainer averages the per-tap aux losses so the tuned ``lambda_max`` transfers.

    Parameters
    ----------
    backbone : SpliceAI
        The splice-site model whose shallow representation is de-confounded (saved back out
        as a clean vanilla ``SpliceAI`` -- ``state_dict`` byte-identical to csp001).
    aux_heads : nn.ModuleList of AdversarialHead
        One discriminator per tap (same order as ``tap_blocks``).
    grl : GradientReversalLayer
        The single shared gradient-reversal layer between every tap and its head.
    tap_blocks : list of int
        1-indexed ResBlock numbers to tap (e.g. ``[4]``, ``[6]``, ``[8]``).
    """

    def __init__(
        self,
        backbone: SpliceAI,
        aux_heads: nn.ModuleList,
        grl: GradientReversalLayer,
        tap_blocks: list[int],
    ):
        nn.Module.__init__(self)
        self.backbone = backbone
        self.aux_heads = aux_heads
        self.grl = grl
        self.tap_blocks = list(tap_blocks)

    def forward(self, input_ids: torch.Tensor) -> AdversarialOutput:
        out = self.backbone(input_ids, output_block_hidden_states=self.tap_blocks)
        taps = out.block_hidden_states               # {block: (B, H, W)}, cropped, aligned
        aux_logits = []
        for b, head in zip(self.tap_blocks, self.aux_heads):
            a = head(self.grl(taps[b]))              # (B, n_aux, W)
            aux_logits.append(a.permute(0, 2, 1).contiguous())   # (B, W, n_aux)
        return AdversarialOutput(logits=out.logits, aux_logits=aux_logits)

    # ---- checkpoint glue (so last.adv.pt reloads via loris_core.train.checkpoint) ----
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this wrapper (backbone + head dims + taps)."""
        return {
            "backbone_config": self.backbone.config_dict(),
            "n_aux_classes": self.aux_heads[0].n_aux_classes,
            "aux_mid": self.aux_heads[0].mid,
            "tap_blocks": list(self.tap_blocks),
        }

    @classmethod
    def from_config(
        cls, *, backbone_config: dict[str, Any], n_aux_classes: int,
        tap_blocks: list[int], aux_mid: int = 64,
    ) -> "ShallowAdversarialSpliceAI":
        """Rebuild a shallow-tap wrapper from a flat config dict (checkpoint reconstruction)."""
        backbone = SpliceAI.from_config(**backbone_config)
        aux_heads = nn.ModuleList([
            AdversarialHead(n_aux_classes=n_aux_classes, hidden=backbone.config.hidden_size, mid=aux_mid)
            for _ in tap_blocks
        ])
        return cls(backbone, aux_heads, GradientReversalLayer(0.0), list(tap_blocks))


def lambda_schedule(
    p: float, lambda_max: float, gamma: float = 10.0, warmup_frac: float = 0.1
) -> float:
    r"""DANN gradient-reversal weight schedule.

    Returns ``0`` during the warmup fraction (so the aux head learns on a *static*
    trunk first), then ramps to ``lambda_max`` along the DANN sigmoid
    ``2 / (1 + exp(-gamma * p')) - 1``, where ``p'`` is training progress rescaled to
    ``[0, 1]`` over the post-warmup phase.

    Parameters
    ----------
    p : float
        Training progress ``opt_step / total_steps`` in ``[0, 1]``.
    lambda_max : float
        Maximum reversal strength (the value the ramp approaches at ``p = 1``).
    gamma : float, default 10.0
        Sigmoid steepness (canonical DANN value).
    warmup_frac : float, default 0.1
        Fraction of training with ``lambda = 0`` (head warms up, trunk untouched).

    Returns
    -------
    float
        The gradient-reversal weight ``lambda`` for this step.
    """
    if lambda_max <= 0.0:
        return 0.0
    if p < warmup_frac:
        return 0.0
    p2 = (p - warmup_frac) / max(1e-8, 1.0 - warmup_frac)   # rescale to [0, 1]
    return float(lambda_max * (2.0 / (1.0 + math.exp(-gamma * p2)) - 1.0))
