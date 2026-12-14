#!/usr/bin/env python3
r"""Load the **AlphaGenome** (PyTorch reimpl) splice-sites head as a probe member.

AlphaGenome emits a per-base *splice-sites classification* head at 1 bp resolution. Its
5 classes are ``[Donor+, Acceptor+, Donor-, Acceptor-, Not-a-splice-site]`` (source:
``src/alphagenome_pytorch/heads.py::SpliceSitesClassificationHead`` docstring), returned
**softmaxed** as ``out["splice_sites"]["probs"]`` of shape ``(B, S, 5)`` (NLC). Because the
shuffle probe feeds **sense-oriented** sequence (it reverse-complements ``-`` strand genes),
the exon's true sites always sit on the input's ``+`` strand, so this member reads the
``Donor+`` (channel 0) and ``Acceptor+`` (channel 1) tracks and maps them into the probe's
``{0: none, 1: donor, 2: acceptor}`` convention (``none`` ← the ``Not`` channel 4). The
``Donor-``/``Acceptor-`` channels are ignored. ``already_prob = True`` (probs, not logits).

Context sweep: AlphaGenome takes a fixed input length ``S`` per run (the ``--alphagenome-
length`` sweep, ``S % 2048 == 0``). This member advertises ``flanking_size = S//2 - pad`` so
the probe fetches ``L = exon_len + S`` sense bases (``S//2`` REAL genomic flank each side);
:meth:`forward` crops the central ``S`` (which centers the exon in real flank -- the shuffle
only touches the exon body, so the flanks are identical across variants), runs the model,
and slices the ``S`` per-base outputs back to the probe's ``W = L - 2*flank = exon_len +
2*pad`` window (exon at output ``[pad, pad+exon_len)``).

Single weight, no ensembling: the local ``weights/model_all_folds.safetensors`` loads via
``AlphaGenome.from_pretrained`` as **one** model (677 keys, no fold prefix -- the
"all_folds" name notwithstanding, its ``load_state_dict`` errors on unexpected keys), so
there is no fold index to select. For the longest ``S`` use ``mixed_precision`` (bf16
compute, lower VRAM). Only the ``splice_sites`` head is requested -- never contact maps.

``--ag-ckpt`` arms (:class:`AlphaGenomeCkptMember`) instead load a loris_core
``AlphaGenomeForSpliceSite`` checkpoint (csp027 base ``init/ag.head.*.init.pt`` or a
fine-tune) with the same crop-central-``S`` geometry; that model returns 3-way logits for
its central ``W = S - 2F``, softmaxed here.

Env: ``~/opt/miniforge3.202511/envs/alphagenome`` (x86 A100 gpuq/sxmq; PyTorch 2.11+cu129).
The ``alphagenome_pytorch`` package is imported lazily inside
:func:`load_alphagenome_members` (with a ``<root>/src`` sys.path fallback), so merely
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

logger = logging.getLogger("alphagenome_adapter")

#: AlphaGenome splice-sites classification channels (heads.py docstring order).
_AG_DONOR_PLUS = 0
_AG_ACCEPTOR_PLUS = 1
_AG_NOT = 4

#: tiny output shim so a member's return mirrors SpliceAI's ``.logits`` interface.
_TrackOutput = namedtuple("_TrackOutput", ["logits"])


class AlphaGenomeMember(nn.Module):
    """AlphaGenome's splice-sites head exposed with the shuffle-probe member interface.

    Wraps a loaded ``alphagenome_pytorch.AlphaGenome`` and presents the
    ``forward((B,4,L)) -> obj.logits (B, W, 3)`` contract the scorer expects. The input is
    transposed to AlphaGenome's ``(B, S, 4)`` NLC one-hot after cropping the central ``S``
    bp; the softmaxed ``splice_sites`` probs are read at ``Donor+`` / ``Acceptor+`` and
    remapped to ``{none, donor, acceptor}``. ``already_prob = True`` (skip the softmax).

    Parameters
    ----------
    model : torch.nn.Module
        A loaded :class:`alphagenome_pytorch.AlphaGenome` (num_organisms=2 default).
    length : int
        Input context ``S`` (even; ``S % 2048 == 0``). Fixed for this member's run.
    site_pad : int
        The probe's ``--site-pad`` (so ``flanking_size = S//2 - pad`` gives the probe an
        ``L = exon_len + S`` window; must match the run's ``--site-pad``).
    organism_index : int, default 0
        AlphaGenome organism index (0 = human, 1 = mouse).
    """

    #: probabilities in, probabilities out -- the scorer must not softmax this member.
    already_prob = True

    def __init__(self, model: nn.Module, length: int, site_pad: int, organism_index: int = 0,
                 micro_batch: int = 8):
        super().__init__()
        if length % 2 != 0:
            raise ValueError(f"AlphaGenome length S={length} must be even (S % 2048 == 0).")
        self.model = model
        self.length = int(length)
        self.organism_index = int(organism_index)
        self.micro_batch = max(1, int(micro_batch))
        self.flanking_size = length // 2 - int(site_pad)
        if self.flanking_size <= 0:
            raise ValueError(f"length//2 - site_pad = {self.flanking_size} <= 0 (S too small).")

    def _splice_probs(self, xin: torch.Tensor) -> torch.Tensor:
        """Run the model on ``(b, S, 4)`` NLC one-hot -> softmaxed ``splice_sites`` probs ``(b, S, 5)``."""
        org = torch.full((xin.shape[0],), self.organism_index, dtype=torch.long, device=xin.device)
        # Let AlphaGenome's own DtypePolicy govern precision -- locally disable the probe's
        # outer fp16 autocast (a no-op when the run is already fp32/CPU). Splice head only.
        with torch.autocast(device_type="cuda", enabled=False):
            out = self.model(xin, org, heads=("splice_sites",), resolutions=(1,))
        return out["splice_sites"]["probs"]          # (b, S, 5): [D+, A+, D-, A-, Not]

    def forward(self, x: torch.Tensor) -> "_TrackOutput":
        """``(B, 4, L)`` ACGT one-hot -> ``.logits`` = ``(B, W, 3)`` ``{none, donor, acceptor}``.

        Crops the central ``S`` of the ``L = exon_len + S`` input (centering the exon in real
        genomic flank), runs AlphaGenome's ``splice_sites`` head at 1 bp, then slices the ``S``
        per-base outputs to the probe's ``W = L - 2*flank`` window so the exon lands at output
        ``[pad, pad+exon_len)``. The probe hands one exon's whole variant set as a single batch;
        for the long contexts a 450M-param model cannot fit batch-40, so the forward is run in
        ``micro_batch``-sized chunks and re-concatenated (identical result, bounded VRAM).
        """
        length_in = x.shape[-1]
        s = self.length
        a = (length_in - s) // 2                     # crop start; == exon_len//2 (L = exon_len + S)
        if a < 0:
            raise ValueError(f"input L={length_in} < S={s}; cannot crop central S.")
        xin = x[:, :, a:a + s].transpose(1, 2).contiguous()   # (B, S, 4) NLC one-hot
        flank = self.flanking_size
        w = length_in - 2 * flank                    # == exon_len + 2*pad
        j0 = flank - a                               # model-output index of the probe window start

        chunks = []
        for start in range(0, xin.shape[0], self.micro_batch):
            probs = self._splice_probs(xin[start:start + self.micro_batch])   # (b, S, 5)
            sl = probs[:, j0:j0 + w, :].float()
            chunks.append(torch.stack(
                [sl[:, :, _AG_NOT], sl[:, :, _AG_DONOR_PLUS], sl[:, :, _AG_ACCEPTOR_PLUS]], dim=-1
            ))
        logits = torch.cat(chunks, dim=0)            # (B, W, 3) = {none, donor, acceptor}
        return _TrackOutput(logits=logits)


def load_alphagenome_members(
    name: str,
    alphagenome_root: str | os.PathLike[str],
    weights_path: str | os.PathLike[str],
    length: int,
    site_pad: int,
    device: str,
    mixed_precision: bool = False,
    organism_index: int = 0,
    micro_batch: int = 8,
) -> tuple[list[AlphaGenomeMember], list[str]]:
    """Load AlphaGenome as a single-member arm for one context length ``S``.

    Parameters
    ----------
    name : str
        Arm label; used as the single member handle (per-member rows) and output ``handle``.
    alphagenome_root : str or os.PathLike or None
        Root of the AlphaGenome-PyTorch repo (for a ``<root>/src`` import fallback); ``~`` /
        env-vars expanded. ``None``: the installed ``alphagenome_pytorch`` only.
    weights_path : str or os.PathLike
        Path to ``model_all_folds.safetensors`` (loads as one model via ``from_pretrained``).
    length : int
        Input context ``S`` for this run (even; ``S % 2048 == 0``).
    site_pad : int
        The probe's ``--site-pad`` (so ``flanking_size = S//2 - pad``).
    device : str
        Torch device.
    mixed_precision : bool, default False
        Use ``DtypePolicy.mixed_precision()`` (bf16 compute) -- for the longest ``S``.
    organism_index : int, default 0
        AlphaGenome organism index (0 = human).
    micro_batch : int, default 8
        Max forward chunk size (the probe hands one exon's whole variant set as one batch;
        smaller values bound VRAM for the long contexts). Use 1-2 for the longest ``S``.

    Returns
    -------
    tuple
        ``(members, handles)`` -- a one-element member list and ``[name]``.

    Raises
    ------
    FileNotFoundError
        If ``weights_path`` is missing.
    """
    weights = Path(os.path.expandvars(os.path.expanduser(str(weights_path))))
    if not weights.exists():
        raise FileNotFoundError(f"AlphaGenome weights not found: {weights}")

    try:
        from alphagenome_pytorch import AlphaGenome                       # env install
        from alphagenome_pytorch.config import DtypePolicy
    except ImportError:                                                   # <root>/src fallback
        if not alphagenome_root:
            raise ImportError("alphagenome_pytorch is not installed; pass --alphagenome-root "
                              "or set $AG_ROOT") from None
        root = Path(os.path.expandvars(os.path.expanduser(str(alphagenome_root))))
        sys.path.insert(0, str(root / "src"))
        from alphagenome_pytorch import AlphaGenome                       # noqa: E402
        from alphagenome_pytorch.config import DtypePolicy                # noqa: E402

    dtype_policy = DtypePolicy.mixed_precision() if mixed_precision else None
    model = AlphaGenome.from_pretrained(str(weights), device=device, dtype_policy=dtype_policy)
    model.eval()
    member = AlphaGenomeMember(model, length=length, site_pad=site_pad,
                               organism_index=organism_index, micro_batch=micro_batch)
    logger.info("loaded AlphaGenome from %s (S=%d, flank=%d, mixed_precision=%s, micro_batch=%d)",
                weights, length, member.flanking_size, mixed_precision, member.micro_batch)
    return [member], [name]


class AlphaGenomeCkptMember(nn.Module):
    """A loris_core ``AlphaGenomeForSpliceSite`` checkpoint (base or fine-tune) as a probe member.

    The ``--ag-ckpt`` sibling of :class:`AlphaGenomeMember`, for the csp027 delta checkpoints
    (``init/ag.head.*.init.pt`` = the frozen base, ``runs/*/best.lncrna*.pt`` = a fine-tune).
    The wrapped model takes exactly ``S = sequence_length`` bases and returns 3-way logits
    ``{none, donor, acceptor}`` for its central ``W = S - 2F`` positions (``none =
    logsumexp(Not, Donor-, Acceptor-)``, so the softmax gives AG's 5-way ``p(Donor+)`` /
    ``p(Acceptor+)``). As in :class:`AlphaGenomeMember` this member advertises
    ``flanking_size = S//2 - pad`` (the probe fetches ``L = exon_len + S``), crops the central
    ``S``, softmaxes the logits and slices them to the probe's ``W_probe = exon_len + 2*pad``
    window. ``already_prob = True``; the model's own autocast sets its precision.

    Parameters
    ----------
    model : torch.nn.Module
        A loaded ``loris_core.models.alphagenome.AlphaGenomeForSpliceSite`` (eval mode).
    site_pad : int
        The probe's ``--site-pad``.
    micro_batch : int, default 8
        Max forward chunk size.
    """

    #: probabilities in, probabilities out -- the scorer must not softmax this member.
    already_prob = True

    def __init__(self, model: nn.Module, site_pad: int, micro_batch: int = 8):
        super().__init__()
        self.model = model
        self.length = int(model.config.sequence_length)
        self.flank_model = int(model.config.flank)
        self.micro_batch = max(1, int(micro_batch))
        self.flanking_size = self.length // 2 - int(site_pad)
        if self.flanking_size <= 0:
            raise ValueError(f"S//2 - site_pad = {self.flanking_size} <= 0 (S too small).")

    def forward(self, x: torch.Tensor) -> "_TrackOutput":
        """``(B, 4, L)`` ACGT one-hot -> ``.logits`` = ``(B, W_probe, 3)`` probabilities."""
        length_in, s = x.shape[-1], self.length
        a = (length_in - s) // 2                     # crop start; == exon_len//2 (L = exon_len + S)
        if a < 0:
            raise ValueError(f"input L={length_in} < S={s}; cannot crop central S.")
        w = length_in - 2 * self.flanking_size       # == exon_len + 2*pad
        j0 = self.flanking_size - a - self.flank_model   # model-output index of the probe window
        if j0 < 0 or j0 + w > s - 2 * self.flank_model:
            raise ValueError(f"probe window ({w} nt) exceeds the model output "
                             f"W = {s - 2 * self.flank_model} (exon too long for S={s}).")
        xin = x[:, :, a:a + s].contiguous()          # (B, 4, S) channels-first, as the model takes
        chunks = []
        for start in range(0, xin.shape[0], self.micro_batch):
            logits = self.model(xin[start:start + self.micro_batch]).logits    # (b, W, 3)
            chunks.append(torch.softmax(logits[:, j0:j0 + w, :].float(), dim=-1))
        return _TrackOutput(logits=torch.cat(chunks, dim=0))


def load_alphagenome_ckpt_members(
    name: str,
    ckpt_path: str | os.PathLike[str],
    site_pad: int,
    device: str,
    micro_batch: int = 8,
) -> tuple[list[AlphaGenomeCkptMember], list[str]]:
    """Load one loris_core ``AlphaGenomeForSpliceSite`` checkpoint as a single-member arm.

    Rebuilds the model with ``loris_core.train.checkpoint.load_model`` (the checkpoint's own
    ``model_class`` + ``config``; the frozen base is reloaded from ``$ALPHAGENOME_WEIGHTS`` or
    the config's ``base_weights`` and sha256-checked): the vendored ``loris_core`` at the repo
    root (``run_shuffle_test.py`` puts it on ``sys.path``), and the env must have
    ``alphagenome_pytorch``.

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
    micro_batch : int, default 8
        Max forward chunk size.

    Returns
    -------
    tuple
        ``(members, handles)`` -- a one-element member list and ``[name]``.
    """
    from loris_core.train.checkpoint import load_model    # vendored loris_core (repo root on sys.path)

    path = Path(os.path.expandvars(os.path.expanduser(str(ckpt_path))))
    if not path.exists():
        raise FileNotFoundError(f"--ag-ckpt {name}: checkpoint not found: {path}")
    model = load_model(path, map_location=device)
    member = AlphaGenomeCkptMember(model, site_pad=site_pad, micro_batch=micro_batch)
    cfg = model.config
    logger.info("loaded AG checkpoint %s from %s (mode=%s compute=%s S=%d F=%d, probe flank=%d, "
                "micro_batch=%d)", name, path, cfg.mode, cfg.compute, cfg.sequence_length,
                cfg.flank, member.flanking_size, member.micro_batch)
    return [member], [name]
