#!/usr/bin/env python3
r"""Load **SpliceTransformer** (SpTransformer) as a single-member arm for the shuffle probe.

SpliceTransformer (You et al., Nat. Commun. 2024) is a SpliceAI-lineage CNN + Sinkhorn-
attention model that emits a per-base 3-class splice head ``{0: no-splice, 1: acceptor,
2: donor}`` (source comment ``tasks_annotate_mutations.py`` lines 26-27; confirmed by
``motif_analyze.py`` reading ``pred[:, 1]`` as Acceptor / ``pred[:, 2]`` as Donor) plus 15
tissue-usage channels that this probe ignores. Its ``forward`` crops ``context_len = 4000``
per side, so ``flanking_size = 4000`` (identical window geometry to a SpliceAI member).

The reference driver (``SpTransformerDriver`` in ``tasks_annotate_mutations.py``) builds the
net as ``SpTransformer(128, context_len=4000, tissue_num=15, max_seq_len=8192,
attn_depth=8)`` and loads ``save_dict["state_dict"]`` from ``SpTransformer_pytorch.ckpt``;
its ``post_decorate`` applies ``softmax`` over the 3 splice channels. This member replays
exactly that: raw ``forward``, then ``softmax`` over ``{no-splice, acceptor, donor}``,
re-ordered into the probe's ``{none, donor, acceptor}`` channel convention, with
``already_prob = True`` so the scorer reads the probabilities without a second softmax.

Attention cap caveat: ``SpTransformer.forward`` crops the middle to ``max_seq_len = 8192``
before the Sinkhorn block and crops the output back to ``L - 2*context_len``. This is exact
for ``L in [8192, 16192]``; for a short exon whose ``L < 8192`` the features are zero-padded
up to 8192 (real +/-4000 genomic flank is untouched, so the edge effect is negligible), and
for ``L > 16192`` (exon > ~8 kb) the output crop would go negative -- guarded here.

Env: an isolated ``torch >= 1.10.2`` + ``sinkhorn-transformer`` + ``axial-positional-
embedding`` interpreter (Python 3.8; see ``requirements_splicetransformer.txt``). The
SpliceTransformer package is imported lazily inside :func:`load_sptransformer_members`
(file-path import), so merely importing this module has no heavy dependency.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from collections import namedtuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("sptransformer_adapter")

#: SpliceTransformer crops ``context_len`` per side -> matches a SpliceAI member's flank.
SPT_FLANK = 4000
#: attention cap: forward crops the middle to this before the Sinkhorn block.
SPT_MAX_SEQ_LEN = 8192
#: default SpTransformerDriver construction args (must match the checkpoint to load).
SPT_DIM = 128
SPT_TISSUE_NUM = 15
SPT_ATTN_DEPTH = 8

#: tiny output shim so a member's return mirrors SpliceAI's ``.logits`` interface.
_TrackOutput = namedtuple("_TrackOutput", ["logits"])


class SpTransformerMember(nn.Module):
    """One SpliceTransformer net exposed with the shuffle-probe member interface.

    Wraps a loaded ``model.model.SpTransformer`` and presents the ``forward((B,4,L)) ->
    obj.logits (B, W, 3)`` contract the scorer expects. The 3-class splice head is softmaxed
    (mirroring the reference ``post_decorate``) and its native ``{no-splice, acceptor,
    donor}`` order is remapped to the probe's ``{none, donor, acceptor}``; the 15 tissue
    channels are dropped. ``already_prob = True`` tells the scorer to skip its softmax.

    Parameters
    ----------
    model : torch.nn.Module
        A loaded :class:`model.model.SpTransformer` (splice + tissue heads).
    """

    #: probabilities in, probabilities out -- the scorer must not softmax this member.
    already_prob = True

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.flanking_size = SPT_FLANK

    def forward(self, x: torch.Tensor) -> "_TrackOutput":
        """``(B, 4, L)`` ACGT one-hot -> ``.logits`` = ``(B, W, 3)`` ``{none, donor, acceptor}``.

        SpTransformer returns ``(B, 3 + 15, W)`` with ``W = L - 2*context_len`` and the first
        three channels being the ``{no-splice, acceptor, donor}`` splice head (raw logits). We
        softmax those three, drop the tissue channels, and re-order into the probe's
        ``{none, donor, acceptor}`` convention.
        """
        length = x.shape[-1]
        if length > SPT_MAX_SEQ_LEN + 2 * SPT_FLANK:
            raise ValueError(
                f"SpliceTransformer input L={length} exceeds max_seq_len+2*flank="
                f"{SPT_MAX_SEQ_LEN + 2 * SPT_FLANK} (exon too long for the attention cap)."
            )
        # Run in the model's native fp32 (the reference driver uses no autocast). Locally
        # disable the probe's outer fp16 autocast so the Sinkhorn attention / BatchNorm are
        # not silently down-cast (a no-op context when the run is already fp32/CPU).
        with torch.autocast(device_type="cuda", enabled=False):
            out = self.model(x)                          # (B, 3+15, W)
        splice = F.softmax(out[:, :3, :].float(), dim=1)  # (B, 3, W): {no-splice, acceptor, donor}
        # remap to probe's {none, donor, acceptor} = {ch0, ch2, ch1}
        logits = torch.stack([splice[:, 0, :], splice[:, 2, :], splice[:, 1, :]], dim=-1)
        return _TrackOutput(logits=logits)              # (B, W, 3)


def load_sptransformer_members(
    name: str,
    sptransformer_root: str | os.PathLike[str],
    ckpt_path: str | os.PathLike[str],
    device: str,
) -> tuple[list[SpTransformerMember], list[str]]:
    """Load the single published SpliceTransformer checkpoint as a one-member arm.

    Replays ``SpTransformerDriver.__init__``: builds ``SpTransformer(128, context_len=4000,
    tissue_num=15, max_seq_len=8192, attn_depth=8)`` and loads ``save_dict["state_dict"]``.
    The SpliceTransformer repo (holding ``model/model.py``) is put on ``sys.path`` for the
    file-path import.

    Parameters
    ----------
    name : str
        Arm label; the caller uses it as the single member handle (per-member rows) and the
        output ``handle`` column.
    sptransformer_root : str or os.PathLike
        Root of the cloned SpliceTransformer repo (holds ``model/model.py``); ``~`` / env-vars
        expanded.
    ckpt_path : str or os.PathLike
        Path to ``SpTransformer_pytorch.ckpt`` (payload with a ``state_dict`` key).
    device : str
        Torch device to map + move the model onto.

    Returns
    -------
    tuple
        ``(members, handles)`` -- a one-element member list and ``[name]``.

    Raises
    ------
    FileNotFoundError
        If ``sptransformer_root`` or ``ckpt_path`` is missing.
    """
    root = Path(os.path.expandvars(os.path.expanduser(str(sptransformer_root))))
    ckpt = Path(os.path.expandvars(os.path.expanduser(str(ckpt_path))))
    model_py = root / "model" / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(f"SpliceTransformer model/model.py not under root: {root}")
    if not ckpt.exists():
        raise FileNotFoundError(f"SpliceTransformer checkpoint not found: {ckpt}")

    # Load model/model.py by file path under a UNIQUE module name: the probe already put a
    # different top-level ``model`` package (loris_spliceai_series) on sys.path, so a plain
    # ``from model.model import ...`` would collide. model.py has no sibling ``model.*`` imports
    # (only torch / sinkhorn_transformer / axial_positional_embedding), so it loads standalone.
    spec = importlib.util.spec_from_file_location("sptransformer_model_model", str(model_py))
    assert spec is not None and spec.loader is not None
    spt_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(spt_mod)
    SpTransformer = spt_mod.SpTransformer

    net = SpTransformer(SPT_DIM, context_len=SPT_FLANK, tissue_num=SPT_TISSUE_NUM,
                        max_seq_len=SPT_MAX_SEQ_LEN, attn_depth=SPT_ATTN_DEPTH, training=False)
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)  # full ckpt (has opt_dict)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    # axial-positional-embedding drifted its ParameterList naming: the checkpoint stores
    # ``attn.pos_emb.weights_0`` / ``weights_1`` (older attribute style) but the installed
    # version registers ``attn.pos_emb.weights.0`` / ``weights.1``. Rename those keys (same
    # tensors) so the strict load succeeds without pinning an old package version.
    state = {re.sub(r"\.weights_(\d+)$", r".weights.\1", k): v for k, v in state.items()}
    net.load_state_dict(state)
    member = SpTransformerMember(net).to(device).eval()
    logger.info("loaded SpliceTransformer from %s (ckpt %s) flank=%d", root, ckpt, SPT_FLANK)
    return [member], [name]
