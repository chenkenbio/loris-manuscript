#!/usr/bin/env python3
r"""Load the **genuine published Pangolin** as single-track members for the shuffle probe.

Genuine Pangolin has **no donor/acceptor split**. Its head is a per-tissue 2-class
softmax ``[not-site, is-site]``; :meth:`Pangolin.forward` softmaxes internally
(``related-works/Pangolin/pangolin/model.py`` lines 73-81), so output channels
``[1, 4, 7, 10]`` are already **post-softmax** ``P(splice) in [0, 1]`` for the 4 tissue
heads (heart/liver/brain/testis). Donor vs acceptor is only ever a *positional* label,
so the probe reads one merged splice track at the donor position and at the acceptor
position, yielding a donor and an acceptor number from the *same* head (caveated).

This module isolates the Pangolin file-path import (cloned from the validated
``analysis/applications_clinvar/pipeline/score_pangolin_published.py``): the 12 v2 splice
nets ``related-works/Pangolin/pangolin/models/final.{r}.{t}.3.v2`` (outer tissue
``t in {0,2,4,6}``, inner replicate ``r in {1,2,3}``; tissue index ``k`` is read at
channel ``TISSUE_CH[k] = [1,4,7,10][k]``). Its 5000/side crop is **identical window
geometry** to the probe's SpliceAI arms, so the members drop into the same scoring loop.

Each member is a :class:`PangolinSingleTrackMember`: ``forward((B,4,L) ACGT one-hot)``
returns an object with ``.logits`` of shape ``(B, W, 3)`` where ``ch1 = ch2 = P(splice)``
for that member's tissue and ``ch0 = 1 - P``, and sets ``already_prob = True`` so the
scorer reads it *without* a further softmax (a 3-way softmax cannot carry the same
``> 0.5`` probability in two channels). ``.flanking_size = 5000`` matches the SpliceAI
members, so the shared window geometry / ``_window_max`` idiom applies unchanged.

Env: ``$HOME/opt/miniforge3/envs/torch/bin/python`` (needs torch). The Pangolin package
is imported lazily inside :func:`load_pangolin_orig_members` (file-path import), so merely
importing this module has no heavy dependency.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import os
import sys
from collections import namedtuple
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger("pangolin_orig")

#: Pangolin output channels for the 4 tissue splice-usage tracks (pangolin.py convention).
TISSUE_CH = [1, 4, 7, 10]
#: tissue-major order matching pangolin.py: outer tissue t in {0,2,4,6}, inner replicate r in {1,2,3}.
_TISSUES = [0, 2, 4, 6]
_REPLICATES = [1, 2, 3]
#: crop per side of the genuine Pangolin trunk (CL/2 = 5000) -- matches SpliceAI flanking_size.
PANGOLIN_FLANK = 5000

#: tiny output shim so a member's return mirrors SpliceAI's ``.logits`` interface.
_TrackOutput = namedtuple("_TrackOutput", ["logits"])


class PangolinSingleTrackMember(nn.Module):
    """One genuine-Pangolin model read as a single merged ``P(splice)`` track.

    Wraps one published Pangolin net (tissue ``k``, replicate ``r``) and exposes it with
    the SpliceAI member interface the shuffle scorer expects: a ``forward`` returning an
    object with a ``(B, W, 3)`` ``.logits`` tensor and a ``flanking_size`` attribute.
    Because Pangolin's channel ``TISSUE_CH[k]`` is already ``P(splice)`` (post-softmax in
    the trunk), the returned tensor holds **probabilities**, not logits, and
    ``already_prob = True`` tells the scorer to skip its softmax. ``ch0 = 1 - P`` and
    ``ch1 = ch2 = P`` so the existing ``_window_max(..., DONOR=1)`` / ``(..., ACCEPTOR=2)``
    reads both return ``P(splice)`` -- a donor and an acceptor number from the same head.

    Parameters
    ----------
    model : torch.nn.Module
        A loaded published :class:`pangolin.model.Pangolin` (all 12 output channels).
    channel : int
        This member's tissue splice-usage channel (one of :data:`TISSUE_CH`).
    """

    #: probabilities in, probabilities out -- the scorer must not softmax this member.
    already_prob = True

    def __init__(self, model: nn.Module, channel: int):
        super().__init__()
        self.model = model
        self.channel = int(channel)
        self.flanking_size = PANGOLIN_FLANK

    def forward(self, x: torch.Tensor) -> "_TrackOutput":
        """``(B, 4, L)`` ACGT one-hot -> ``.logits`` = ``(B, W, 3)`` P(splice) track.

        The Pangolin trunk crops ``CL/2 = 5000`` per side, so ``W = L - 10000`` (identical
        to the SpliceAI members). The chosen tissue channel is broadcast into channels 1
        and 2 (donor/acceptor positional reads) with channel 0 = ``1 - P``.
        """
        out = self.model(x)                     # (B, 12, W); channels [1,4,7,10] are P(splice)
        p = out[:, self.channel, :].float().clamp_(0.0, 1.0)   # (B, W) P(splice), safe range
        logits = torch.stack([1.0 - p, p, p], dim=-1)          # (B, W, 3) = {none, donor, acc}
        return _TrackOutput(logits=logits)


def load_pangolin_orig_members(
    pangolin_root: str | os.PathLike[str],
    device: str,
) -> tuple[list[PangolinSingleTrackMember], list[str]]:
    """Load the 12 published Pangolin v2 splice nets as single-track probe members.

    Clones the loader convention of
    ``analysis/applications_clinvar/pipeline/score_pangolin_published.py``: iterate tissue
    ``t in {0,2,4,6}`` (outer) x replicate ``r in {1,2,3}`` (inner), loading
    ``final.{r}.{t}.3.v2`` and pairing it with its tissue channel ``TISSUE_CH[k]``. Each
    net is wrapped in a :class:`PangolinSingleTrackMember`, so the arm's ensemble mean over
    all 12 members = "average across the 4 tissue channels x 3 replicates".

    Parameters
    ----------
    pangolin_root : str or os.PathLike
        Root holding ``pangolin/model.py`` and ``pangolin/models/final.*.v2`` (``~`` /
        env-vars expanded).
    device : str
        Torch device to map + move each model onto.

    Returns
    -------
    tuple
        ``(members, handles)`` -- 12 members and their labels ``pangolin.base::t{t}r{r}``
        (tissue value ``t`` in {0,2,4,6}, replicate ``r`` in {1,2,3}).

    Raises
    ------
    FileNotFoundError
        If any of the 12 expected weight files is missing.
    """
    root = Path(os.path.expandvars(os.path.expanduser(str(pangolin_root))))
    sys.path.insert(0, str(root))
    from pangolin.model import Pangolin, L, W, AR              # noqa: E402 (file-path import)

    members: list[PangolinSingleTrackMember] = []
    handles: list[str] = []
    for k, t in enumerate(_TISSUES):            # tissue index k -> channel TISSUE_CH[k]
        ch = TISSUE_CH[k]
        for r in _REPLICATES:
            ckpt = root / "pangolin" / "models" / f"final.{r}.{t}.3.v2"
            if not ckpt.exists():
                raise FileNotFoundError(f"missing Pangolin weights: {ckpt}")
            m = Pangolin(L, W, AR)
            m.load_state_dict(torch.load(ckpt, map_location=device))
            member = PangolinSingleTrackMember(m, ch).to(device).eval()
            members.append(member)
            handles.append(f"pangolin.base::t{t}r{r}")
    logger.info("loaded %d genuine published Pangolin members from %s (channels %s)",
                len(members), root, TISSUE_CH)
    return members, handles
