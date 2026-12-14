#!/usr/bin/env python3
r"""SpliceAI + a per-base signal-regression auxiliary head (multi-task, no GRL).

:class:`SignalAuxSpliceAI` taps ``SpliceAI.forward(..., output_last_hidden_state=True)``
for the cropped ``(B, H, W)`` trunk features (aligned 1:1 with the splice logits) and
regresses one channel per signal track (e.g. H3K36me3 log1p fold change per cell line)
with a single ``Conv1d(H, C, 1)``; if ``signal_bin > 1`` the prediction is mean-pooled
to ``W // signal_bin`` -- the same binning as
:class:`~loris_core.datasets.splice_bed_signal.SpliceSiteBedSignalDataset`.

Same structure as :class:`~loris_core.models.adversarial.AdversarialSpliceAI` minus the
gradient reversal: the aux gradient flows into the shared trunk with its normal sign.
The backbone is untouched, so ``model.backbone`` is a plain ``SpliceAI`` that the eval /
csp001 tooling loads unchanged.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from loris_core.models.spliceai import SpliceAI


@dataclass
class SignalAuxOutput:
    """Forward output of :class:`SignalAuxSpliceAI`.

    Attributes
    ----------
    logits : torch.Tensor
        Splice logits ``(B, W, num_classes)`` from the backbone (unchanged).
    signal_pred : torch.Tensor
        Signal prediction ``(B, C, W // signal_bin)``.
    """

    logits: torch.Tensor
    signal_pred: torch.Tensor


class SignalAuxSpliceAI(nn.Module):
    """SpliceAI + 1x1-conv signal-regression head on the shared trunk.

    Parameters
    ----------
    backbone : SpliceAI
        The splice-site model (saved back out as a clean vanilla ``SpliceAI``).
    n_channels : int
        Number of signal channels (tracks) to regress.
    signal_bin : int, default 1
        Mean-pooling bin of the prediction; must match the dataset's ``signal_bin``.
    """

    def __init__(self, backbone: SpliceAI, n_channels: int, signal_bin: int = 1):
        super().__init__()
        self.backbone = backbone
        self.n_channels = int(n_channels)
        self.signal_bin = int(signal_bin)
        self.signal_head = nn.Conv1d(backbone.config.hidden_size, self.n_channels, 1)

    def forward(self, input_ids: torch.Tensor) -> SignalAuxOutput:
        out = self.backbone(input_ids, output_last_hidden_state=True)
        pred = self.signal_head(out.last_hidden_state)      # (B, C, W)
        if self.signal_bin > 1:
            pred = F.avg_pool1d(pred, self.signal_bin)       # (B, C, W // bin)
        return SignalAuxOutput(logits=out.logits, signal_pred=pred)

    # ---- checkpoint glue (so aux/*.aux.pt reloads via loris_core.train.checkpoint) ----
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this wrapper (backbone config + head dims)."""
        return {
            "backbone_config": self.backbone.config_dict(),
            "n_channels": self.n_channels,
            "signal_bin": self.signal_bin,
        }

    @classmethod
    def from_config(
        cls, *, backbone_config: dict[str, Any], n_channels: int, signal_bin: int = 1
    ) -> "SignalAuxSpliceAI":
        """Rebuild a wrapper from a flat config dict (checkpoint reconstruction)."""
        return cls(SpliceAI.from_config(**backbone_config), n_channels, signal_bin)
