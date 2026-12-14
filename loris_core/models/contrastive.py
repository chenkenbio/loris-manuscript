#!/usr/bin/env python3
r"""Site-level contrastive adversary for SpliceAI (codon-frame de-biasing).

A variant of the domain-adversarial wrapper (:mod:`loris_core.models.adversarial`) whose
adversary discriminates **shuffle-generated views** (in-frame vs off-frame exon-body
shuffles) read off the **donor/acceptor site embedding**, rather than per-position codon
phase off a conv head. A :class:`~loris_core.models.adversarial.GradientReversalLayer`
negates the adversary's gradient into the trunk, so the site representation is pushed to
be **invariant to codon-frame** -- the model cannot base its splice call on exon-body
coding structure (codon usage / reading-frame register).

Why this differs from csp003 (and why it matters)
-------------------------------------------------
csp003's adversary predicted raw per-position codon phase from a conv head; the adversary
reached chance yet a fresh probe recovered phase *better* than baseline (fooled, not
removed). Here the adversary discriminates a **well-posed binary** derived from the shuffle
test -- "is this exon body an in-frame (codon-coherent) or off-frame (codon-broken)
shuffle?" -- read off the **site** embedding the splice head actually uses. The two views
differ *only* by codon coherence (byte-identical positions / composition / per-position
register; see :mod:`loris_core.datasets._shuffle`), so a defeated adversary means the site
embedding truly cannot separate codon-coherent from codon-broken bodies.

Components
----------
* :class:`SiteAdversaryHead` -- ``Linear(hidden -> mid) -> ReLU -> Linear(mid -> n_dom)``
  over **gathered** site embeddings ``(N_sites, hidden)`` (not a per-position conv).
* :class:`SiteAdversarialSpliceAI` -- wraps a clean :class:`~loris_core.models.spliceai.SpliceAI`;
  ``forward`` just delegates to the backbone (``output_last_hidden_state=True`` gives the
  ``(B, H, W)`` trunk features aligned 1:1 with the logits). The trainer gathers site
  embeddings via a per-window ``site_mask`` (:meth:`SiteAdversarialSpliceAI.gather_sites`)
  and scores them through GRL + head (:meth:`SiteAdversarialSpliceAI.adv_logits`). The
  backbone is **untouched**, so ``model.backbone`` saves out as a plain ``SpliceAI``.

Reuses :class:`~loris_core.models.adversarial.GradientReversalLayer` and
:func:`~loris_core.models.adversarial.lambda_schedule`.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from loris_core.models.adversarial import GradientReversalLayer
from loris_core.models.spliceai import SpliceAI


class SiteAdversaryHead(nn.Module):
    """MLP discriminator over gathered site embeddings.

    ``Linear(hidden, mid) -> ReLU -> Linear(mid, n_dom)``; operates on ``(N_sites, hidden)``
    and returns ``(N_sites, n_dom)``. Deliberately small (a readout probe, not a model).

    Parameters
    ----------
    n_dom : int, default 2
        Number of shuffle-view domains (2 = in-frame vs off-frame).
    hidden : int, default 32
        Trunk feature width (``SpliceAI`` hidden size).
    mid : int, default 64
        Hidden width of the MLP bottleneck.
    """

    def __init__(self, n_dom: int = 2, hidden: int = 32, mid: int = 64):
        super().__init__()
        self.n_dom = int(n_dom)
        self.hidden = int(hidden)
        self.mid = int(mid)
        self.net = nn.Sequential(
            nn.Linear(self.hidden, self.mid),
            nn.ReLU(),
            nn.Linear(self.mid, self.n_dom),
        )

    def forward(self, site_emb: torch.Tensor) -> torch.Tensor:  # (N, hidden) -> (N, n_dom)
        return self.net(site_emb)


@dataclass
class SiteAdversarialOutput:
    """Forward output of :class:`SiteAdversarialSpliceAI` (delegates to the backbone).

    Attributes
    ----------
    logits : torch.Tensor
        Splice logits ``(B, W, num_classes)`` from the backbone.
    last_hidden_state : torch.Tensor or None
        Cropped trunk features ``(B, H, W)`` (present when requested), from which the
        trainer gathers site embeddings.
    """

    logits: torch.Tensor
    last_hidden_state: torch.Tensor | None = None


class SiteAdversarialSpliceAI(nn.Module):
    """SpliceAI + gradient-reversed site-level shuffle-view adversary.

    The adversary is applied by the trainer (gather site embeddings -> GRL -> head), not in
    :meth:`forward`, because gathering depends on a per-window ``site_mask`` and produces a
    variable number of sites. :meth:`forward` therefore just delegates to the backbone; the
    trainer calls it for each of the real / in-frame / off-frame views.

    Parameters
    ----------
    backbone : SpliceAI
        The splice-site model whose site representation is de-confounded. Saved out
        (``model.backbone``) as a clean vanilla ``SpliceAI``.
    heads : SiteAdversaryHead or nn.ModuleList
        The adversary head(s). A single head (default) for the ``codon_identity`` /
        ``frame_register`` contrasts; a 2-head ``ModuleList`` reserved for the ``both``
        contrast (not yet wired in the dataset/trainer).
    grl : GradientReversalLayer
        The gradient-reversal layer between the site embedding and the head(s).
    """

    def __init__(
        self,
        backbone: SpliceAI,
        heads: SiteAdversaryHead | nn.ModuleList,
        grl: GradientReversalLayer,
    ):
        super().__init__()
        self.backbone = backbone
        self.heads = heads if isinstance(heads, nn.ModuleList) else nn.ModuleList([heads])
        self.grl = grl

    def forward(self, input_ids: torch.Tensor, output_last_hidden_state: bool = True) -> SiteAdversarialOutput:
        out = self.backbone(input_ids, output_last_hidden_state=output_last_hidden_state)
        return SiteAdversarialOutput(logits=out.logits, last_hidden_state=out.last_hidden_state)

    @staticmethod
    def gather_sites(h: torch.Tensor, site_mask: torch.Tensor) -> torch.Tensor:
        """Gather site embeddings ``(N_sites, H)`` from trunk features ``(B, H, W)``.

        Parameters
        ----------
        h : torch.Tensor
            Cropped trunk features ``(B, H, W)`` (aligned 1:1 with the output window).
        site_mask : torch.Tensor
            Boolean ``(B, W)`` marking the donor/acceptor output indices to read.

        Returns
        -------
        torch.Tensor
            ``(N_sites, H)`` gathered embeddings (row order = flattened ``(b, w)`` order).
        """
        return h.permute(0, 2, 1)[site_mask]           # (B, W, H) -> (N_sites, H)

    def adv_logits(self, site_emb: torch.Tensor, head_idx: int = 0) -> torch.Tensor:
        """Score gathered site embeddings through the GRL and adversary ``head_idx``."""
        return self.heads[head_idx](self.grl(site_emb))

    # ---- checkpoint glue (so last.adv.pt reloads via loris_core.train.checkpoint) ----
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this wrapper (backbone config + head dims)."""
        h0 = self.heads[0]
        return {
            "backbone_config": self.backbone.config_dict(),
            "n_dom": h0.n_dom,
            "adv_mid": h0.mid,
            "n_heads": len(self.heads),
        }

    @classmethod
    def from_config(
        cls, *, backbone_config: dict[str, Any], n_dom: int = 2, adv_mid: int = 64, n_heads: int = 1
    ) -> "SiteAdversarialSpliceAI":
        """Rebuild a wrapper from a flat config dict (checkpoint reconstruction)."""
        backbone = SpliceAI.from_config(**backbone_config)
        hidden = backbone.config.hidden_size
        heads = nn.ModuleList(
            [SiteAdversaryHead(n_dom=n_dom, hidden=hidden, mid=adv_mid) for _ in range(max(1, n_heads))]
        )
        return cls(backbone, heads, GradientReversalLayer(0.0))
