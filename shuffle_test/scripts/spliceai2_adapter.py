#!/usr/bin/env python3
r"""Load **SpliceAI2** (Illumina, 2026) members for the shuffle probe (csh009).

SpliceAI2 emits two independent per-base sigmoids (donor, acceptor). The core wrapper
:class:`loris_core.models.spliceai2.SpliceAI2ForSpliceSite` handles the upstream specifics
(14-channel one-hot, N -> A, the per-channel site shift into the loris_core last-exonic /
first-exonic convention, memory-lean head accumulation, the ``L % 16`` check); this module
only adapts it to the probe's member interface ``forward((B,4,L)) -> .logits (B, W, 3)``
with ``already_prob = True``: channels ``{none, donor, acceptor}`` = ``{max(0, 1 - pd - pa),
pd, pa}`` (the scorer reads only donor / acceptor).

Geometry: the released models were trained at a fixed input ``S = 196,608`` (central
65,536 outputs; RF about +-56 kb), so this member advertises ``flanking_size = S//2 - pad``.
The probe then fetches ``L = exon_len + S`` sense bases; :meth:`forward` crops the central
``S`` (exon centred in real genomic flank), runs the core (``flank = 65,536``) and slices the
65,536 outputs to the probe's ``W = exon_len + 2*pad`` window.

Precision: strict fp32 -- the core's ``compute = "fp32"`` disables any caller autocast (the
probe's fp16 included), and :func:`load_spliceai2_members` turns TF32 off for convs and
matmuls (C is a difference of small ΔPs).

Ensembles: one member per checkpoint (Illumina ``model.ckpt`` or a loris_core FT ``best*.pt``;
:func:`loris_core.models.spliceai2.load_spliceai2` reads both); member labels ``<arm>.m01``,
``<arm>.m02`` (a trailing ``.ens`` in the arm name is replaced). The probe averages member
probabilities for the ensemble rows.

**License:** SpliceAI2 code/weights are internal-use only (no redistribution of derivatives;
outputs must not train other models).

Env: torch + lightning (lab0 ``torch``; randi ``miniforge3.202511/envs/torch``).
``loris_core`` is the vendored package at the repo root, which ``run_shuffle_test.py`` puts on
``sys.path``; the upstream clone comes from ``--spliceai2-root`` / ``$SPLICEAI2_ROOT``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import os
from collections import namedtuple

import torch
import torch.nn as nn

logger = logging.getLogger("spliceai2_adapter")

#: SpliceAI2 training input length (``in_len``); output = central 65,536.
SPLICEAI2_LENGTH = 196_608
SPLICEAI2_FLANK = 65_536

_TrackOutput = namedtuple("_TrackOutput", ["logits"])


class SpliceAI2Member(nn.Module):
    """One SpliceAI2 model exposed with the shuffle-probe member interface.

    Parameters
    ----------
    model : loris_core.models.spliceai2.SpliceAI2ForSpliceSite
        Loaded core model (``flank = 65,536``, ``compute = "fp32"``).
    site_pad : int
        The probe's ``--site-pad`` (``flanking_size = S//2 - pad``).
    micro_batch : int, default 8
        Max rows per forward (the probe hands one exon's whole variant set as one batch).
    length : int, default 196,608
        Input context ``S``.
    """

    already_prob = True

    def __init__(self, model: nn.Module, site_pad: int, micro_batch: int = 8,
                 length: int = SPLICEAI2_LENGTH):
        super().__init__()
        self.model = model
        self.length = int(length)
        self.micro_batch = max(1, int(micro_batch))
        self.flanking_size = self.length // 2 - int(site_pad)
        if self.length % 16 or self.length <= 2 * model.flanking_size:
            raise ValueError(f"bad SpliceAI2 length {self.length} for flank {model.flanking_size}")

    def forward(self, x: torch.Tensor) -> "_TrackOutput":
        """``(B, 4, L)`` one-hot -> ``.logits`` = ``(B, W, 3)`` probabilities ``{none, donor, acceptor}``."""
        length_in, s = x.shape[-1], self.length
        a = (length_in - s) // 2                                  # crop start (== exon_len // 2)
        if a < 0:
            raise ValueError(f"input L={length_in} < S={s}; cannot crop central S.")
        w = length_in - 2 * self.flanking_size                    # probe window (exon_len + 2*pad)
        j0 = self.flanking_size - a - self.model.flanking_size    # probe window start in core output
        if j0 < 0 or j0 + w > s - 2 * self.model.flanking_size:
            raise ValueError(f"probe window [{j0}, {j0 + w}) outside the core output")
        chunks = []
        for start in range(0, x.shape[0], self.micro_batch):
            p = self.model.probs(x[start:start + self.micro_batch, :, a:a + s])[:, j0:j0 + w]
            none = (1.0 - p.sum(dim=-1, keepdim=True)).clamp(min=0.0)
            chunks.append(torch.cat([none, p], dim=-1))
        return _TrackOutput(logits=torch.cat(chunks, dim=0))


def member_labels(name: str, n: int) -> list[str]:
    """``spliceai2.base.ens`` -> ``[spliceai2.base.m01, spliceai2.base.m02, ...]``."""
    stem = name[:-len(".ens")] if name.endswith(".ens") else name
    return [f"{stem}.m{i + 1:02d}" for i in range(n)]


def load_spliceai2_members(
    name: str,
    spliceai2_root: str | os.PathLike[str],
    ckpt_paths: list[str],
    site_pad: int,
    device: str,
    micro_batch: int = 8,
) -> tuple[list[SpliceAI2Member], list[str]]:
    """Load one SpliceAI2 arm (one member per checkpoint), strict fp32 with TF32 off.

    Parameters
    ----------
    name : str
        Arm label (output ``handle``), e.g. ``spliceai2.base.ens``.
    spliceai2_root : str or os.PathLike
        Upstream clone (exported as ``$SPLICEAI2_ROOT`` for the core import).
    ckpt_paths : list of str
        Illumina ``model.ckpt`` or loris_core ``best*.pt`` files, in member order (m01, m02).
    site_pad : int
        The probe's ``--site-pad``.
    device : str
        Torch device.
    micro_batch : int, default 8
        Max rows per forward.

    Returns
    -------
    tuple
        ``(members, member_labels)``.

    Raises
    ------
    FileNotFoundError
        If a checkpoint is missing.
    """
    os.environ["SPLICEAI2_ROOT"] = os.path.expandvars(os.path.expanduser(str(spliceai2_root)))
    from loris_core.models.spliceai2 import load_spliceai2, sha256_file   # vendored loris_core (repo root on sys.path)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    members = []
    for path in ckpt_paths:
        path = os.path.expandvars(os.path.expanduser(path))
        if not os.path.exists(path):
            raise FileNotFoundError(f"SpliceAI2 checkpoint not found: {path}")
        model = load_spliceai2(path, compute="fp32", flank=SPLICEAI2_FLANK).to(device).eval()
        members.append(SpliceAI2Member(model, site_pad=site_pad, micro_batch=micro_batch))
        logger.info("loaded SpliceAI2 %s (sha256=%s) S=%d flank=%d micro_batch=%d fp32, TF32 off",
                    path, sha256_file(path)[:16], SPLICEAI2_LENGTH, members[-1].flanking_size,
                    micro_batch)
    return members, member_labels(name, len(members))
