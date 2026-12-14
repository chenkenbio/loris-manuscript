#!/usr/bin/env python3
r"""Load a loris_core **SpliceBERT** checkpoint (``SpliceBERTForSpliceSite``) as a probe member.

SpliceBERT is a 1,024-nt token classifier (single-nt tokens, ``max_position_embeddings =
1026`` = 1,024 bases + ``[CLS]``/``[SEP]``), so it cannot see the probe's whole exon window.
This member reads each splice site from **its own site-centred 1,024-nt crop**:

    flanking_size F = 512 - pad   ->  the probe fetches L = exon_len + 1024 sense bases
    acceptor = input index 512 (exon base 0)          crop x[..., :1024]      (site at 512)
    donor    = input index 512 + exon_len - 1         crop x[..., L - 1024:]  (site at 511)

Both crops run through the model (micro-batched) and are softmaxed; the per-base probs are
scattered back into the probe's output frame ``W = exon_len + 2*pad`` (output ``j`` <->
input ``j + F``). Output ``j < W//2`` comes from the acceptor crop and ``j >= W//2`` from the
donor crop, so each site's read always uses its own site-centred
window; positions no crop covers (the middle of exons longer than ~1 kb) are 0. The scorer
only reads the two site windows. Each site therefore sees +/-512 nt, i.e. only the first
(acceptor) or last (donor) 512 exonic bases; for an exon longer than 1,024 nt the middle of
the body is seen by neither site (inherent to SpliceBERT).

The checkpoint (``flanking_size = 0``) returns logits ``(b, 1024, 3)`` in the loris_core order
``{0: none, 1: donor, 2: acceptor}``; one-hot ``(b, 4, 1024)`` in, all-zero columns = N (the
model maps them to its ``N`` token). ``already_prob = True``. Used weights (one per model):
the mRNA (SpliceAI-GTEx) seed-2020 base ``splicebert/gtex_wrapped/SpliceBERT.SpliceAI-
GTEx.2020.ckpt.pt`` and the csp002 lncRNA fine-tune ``seed2020/best.pt`` (trained from
SpliceBERT-1024nt, not from the GTEx base).

Env: the torch env with ``transformers`` (``$HOME/opt/miniforge3/envs/torch``);
``loris_core.train.checkpoint.load_model`` is the vendored ``loris_core`` at the repo root, which
``run_shuffle_test.py`` puts on ``sys.path``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import os
from collections import namedtuple
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger("splicebert_adapter")

#: SpliceBERT input length (bases) and the site position inside each crop.
SB_LENGTH = 1024
SB_HALF = SB_LENGTH // 2

#: tiny output shim so a member's return mirrors SpliceAI's ``.logits`` interface.
_TrackOutput = namedtuple("_TrackOutput", ["logits"])


class SplicebertCkptMember(nn.Module):
    """A loris_core ``SpliceBERTForSpliceSite`` checkpoint as a shuffle-probe member.

    Presents ``forward((B, 4, L)) -> obj.logits (B, W, 3)`` probabilities with ``L =
    exon_len + 1024`` and ``W = exon_len + 2*pad`` (module docstring for the two-crop
    geometry). ``already_prob = True``.

    Parameters
    ----------
    model : torch.nn.Module
        A loaded model taking ``(b, 4, 1024)`` one-hot and returning ``.logits (b, 1024, 3)``
        (``SpliceBERTForSpliceSite`` with ``flanking_size = 0``; eval mode).
    site_pad : int
        The probe's ``--site-pad`` (``flanking_size = 512 - site_pad``).
    micro_batch : int, default 64
        Max forward chunk size (over the stacked acceptor + donor crops).
    """

    #: probabilities in, probabilities out -- the scorer must not softmax this member.
    already_prob = True

    def __init__(self, model: nn.Module, site_pad: int, micro_batch: int = 64):
        super().__init__()
        self.model = model
        self.site_pad = int(site_pad)
        self.micro_batch = max(1, int(micro_batch))
        self.flanking_size = SB_HALF - self.site_pad
        if self.flanking_size <= 0:
            raise ValueError(f"512 - site_pad = {self.flanking_size} <= 0 (site_pad too large).")

    def forward(self, x: torch.Tensor) -> "_TrackOutput":
        """``(B, 4, L)`` ACGT one-hot -> ``.logits`` = ``(B, W, 3)`` ``{none, donor, acceptor}`` probs."""
        b, _, length_in = x.shape
        f = self.flanking_size
        w = length_in - 2 * f                        # == exon_len + 2*pad
        if length_in < SB_LENGTH or w <= 0:
            raise ValueError(f"input L={length_in} < {SB_LENGTH}; cannot crop the site windows.")
        lo_d = length_in - SB_LENGTH                 # donor-crop start (input index)
        crops = torch.cat([x[:, :, :SB_LENGTH], x[:, :, lo_d:]], dim=0).contiguous()  # (2B, 4, 1024)
        chunks = [torch.softmax(self.model(crops[s:s + self.micro_batch]).logits.float(), dim=-1)
                  for s in range(0, crops.shape[0], self.micro_batch)]
        prob = torch.cat(chunks, dim=0)              # (2B, 1024, 3)
        acc, don = prob[:b], prob[b:]

        out = torch.zeros((b, w, 3), dtype=prob.dtype, device=prob.device)
        half = w // 2
        # acceptor crop covers input [0, 1024) -> output [0, 1024 - F); keep j < W//2
        j1 = min(half, SB_LENGTH - f)
        out[:, :j1] = acc[:, f:f + j1]
        # donor crop covers input [L - 1024, L) -> output [L - 1024 - F, W); keep j >= W//2
        j0 = max(half, lo_d - f)
        out[:, j0:] = don[:, j0 + f - lo_d:w + f - lo_d]
        return _TrackOutput(logits=out)


def load_splicebert_ckpt_members(
    name: str,
    ckpt_path: str | os.PathLike[str],
    site_pad: int,
    device: str,
    micro_batch: int = 64,
) -> tuple[list[SplicebertCkptMember], list[str]]:
    """Load one loris_core ``SpliceBERTForSpliceSite`` checkpoint as a single-member arm.

    Rebuilds the model with ``loris_core.train.checkpoint.load_model`` (the checkpoint's own
    ``model_class`` + ``config``) from the vendored ``loris_core`` at the repo root
    (``run_shuffle_test.py`` puts it on ``sys.path``); the env must have ``transformers``.

    Parameters
    ----------
    name : str
        Arm label; the single member handle and output ``handle``.
    ckpt_path : str or os.PathLike
        Checkpoint path; ``~`` / env-vars expanded.
    site_pad : int
        The probe's ``--site-pad``.
    device : str
        Torch device.
    micro_batch : int, default 64
        Max forward chunk size.

    Returns
    -------
    tuple
        ``(members, handles)`` -- a one-element member list and ``[name]``.

    Raises
    ------
    FileNotFoundError
        If the checkpoint is missing.
    ValueError
        If the checkpoint crops a flank (``flanking_size != 0``) -- the crops assume 1:1
        logits over the 1,024-nt input.
    """
    from loris_core.train.checkpoint import load_model    # vendored loris_core (repo root on sys.path)

    path = Path(os.path.expandvars(os.path.expanduser(str(ckpt_path))))
    if not path.exists():
        raise FileNotFoundError(f"--splicebert-ckpt {name}: checkpoint not found: {path}")
    model = load_model(path, map_location=device)
    if int(getattr(model, "flanking_size", 0)) != 0:
        raise ValueError(f"--splicebert-ckpt {name}: flanking_size={model.flanking_size}, expected 0")
    member = SplicebertCkptMember(model, site_pad=site_pad, micro_batch=micro_batch)
    logger.info("loaded SpliceBERT checkpoint %s from %s (crop %d nt, probe flank=%d, micro_batch=%d)",
                name, path, SB_LENGTH, member.flanking_size, member.micro_batch)
    return [member], [name]
