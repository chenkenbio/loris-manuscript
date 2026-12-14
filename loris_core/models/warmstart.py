#!/usr/bin/env python3
r"""Warm-start a vanilla :class:`~loris_core.models.spliceai.SpliceAI` from published
SpliceAI or Pangolin weights.

Both published families share the *same* 16-block dilated-CNN trunk as the vanilla
``SpliceAI`` (hidden=32, kernel/dilation schedule 11/11/11/11 x1 | ...x4 | 21x10 |
41x25); they differ only in module *names* and output *heads*. Warm-starting is
therefore a deterministic **state-dict key remap** -- every tensor shape already
matches, no interpolation or surgery.

Two remappers, both returning a state dict for a (mostly) strict load into
``SpliceAI(mode="vanilla")``:

* :func:`remap_pangolin_to_spliceai` -- Pangolin trunk -> vanilla trunk; the 8
  tissue heads are dropped and the 3-class ``classifier`` is left **random**
  (missing on load). Ported verbatim from ``tsplice.model.pangolin_init``.
* :func:`remap_spliceai_official_to_vanilla` -- the Keras-port
  :class:`SpliceAIModel` (``conv1d_*`` / ``batch_normalization_*``) -> vanilla keys,
  including the ``conv1d_39`` **classifier transferred with a 1<->2 channel
  permutation** (official head order ``{0:none, 1:acceptor, 2:donor}`` vs vanilla
  ``{0:none, 1:donor, 2:acceptor}``). A full-coverage remap (no missing keys).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger("loris_core.models.warmstart")


# --------------------------------------------------------------------------- #
# shared checkpoint-unwrap helper
# --------------------------------------------------------------------------- #

def _load_state_dict(path: str | os.PathLike[str]) -> dict[str, torch.Tensor]:
    """Load a raw or ``{"state_dict"|"model": ...}``-wrapped state dict from ``path``."""
    ckpt = torch.load(
        Path(os.path.expanduser(str(path))), map_location="cpu", weights_only=False
    )
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    if not isinstance(ckpt, dict):
        raise TypeError(f"checkpoint is not a state dict: {path}")
    return ckpt


# --------------------------------------------------------------------------- #
# Pangolin -> vanilla SpliceAI (trunk only; classifier stays random)
# --------------------------------------------------------------------------- #

#: The only two SpliceAI keys with no Pangolin source -- the fresh 3-class head.
PANGOLIN_EXPECTED_MISSING = {"classifier.weight", "classifier.bias"}

#: Pangolin ResBlock sub-module -> SpliceAI ``ResBlock`` Sequential slot.
_RESBLOCK_SUBMAP = {
    "bn1": "block1.0.",
    "conv1": "block1.2.",
    "bn2": "block2.0.",
    "conv2": "block2.2.",
}

_RESBLOCK_RE = re.compile(r"resblocks\.(\d+)\.(bn1|conv1|bn2|conv2)\.(.+)")


def remap_pangolin_to_spliceai(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename Pangolin trunk keys to vanilla-SpliceAI keys, dropping the tissue heads.

    Parameters
    ----------
    state : dict of str -> torch.Tensor
        A Pangolin state dict (already unwrapped of any ``state_dict`` envelope).

    Returns
    -------
    dict of str -> torch.Tensor
        The remapped trunk weights, keyed for a
        :class:`~loris_core.models.spliceai.SpliceAI` model. The ``classifier`` head
        is intentionally absent (stays random).

    Raises
    ------
    ValueError
        If a non-head key does not match any known trunk pattern (guards against
        silently dropping unrecognized weights).
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("conv_last"):
            continue  # Pangolin multi-tissue heads: intentionally dropped
        if key.startswith("conv1."):
            new_key = "embedding." + key[len("conv1."):]
        elif key.startswith("skip."):
            new_key = "encoder.skip." + key[len("skip."):]
        elif key.startswith("convs."):
            new_key = "encoder.convs." + key[len("convs."):]
        elif key.startswith("resblocks."):
            m = _RESBLOCK_RE.fullmatch(key)
            if m is None:
                raise ValueError(f"unrecognized Pangolin resblock key: {key!r}")
            idx, sub, rest = m.groups()
            new_key = f"encoder.resblocks.{idx}.{_RESBLOCK_SUBMAP[sub]}{rest}"
        else:
            raise ValueError(f"unexpected Pangolin key (cannot remap): {key!r}")
        out[new_key] = value
    return out


def load_pangolin_backbone(model: nn.Module, ckpt_path: str | os.PathLike[str]) -> nn.Module:
    """Warm-start ``model``'s trunk from a Pangolin checkpoint (in place).

    Loads with ``strict=False`` and **asserts** the only missing keys are the fresh
    3-class ``classifier`` and that nothing is unexpected -- the correctness gate
    proving the trunk transferred completely.

    Parameters
    ----------
    model : nn.Module
        A :class:`~loris_core.models.spliceai.SpliceAI` (``mode="vanilla"``) instance.
    ckpt_path : str or os.PathLike
        Path to a Pangolin checkpoint (wrapped or raw state dict).

    Returns
    -------
    nn.Module
        The same ``model``, trunk initialized from Pangolin.
    """
    state = _load_state_dict(ckpt_path)
    remapped = remap_pangolin_to_spliceai(state)
    result = model.load_state_dict(remapped, strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    if missing != PANGOLIN_EXPECTED_MISSING or unexpected:
        raise AssertionError(
            "Pangolin -> SpliceAI remap did not land cleanly.\n"
            f"  missing (expected exactly {PANGOLIN_EXPECTED_MISSING}): {sorted(missing)}\n"
            f"  unexpected (expected none): {sorted(unexpected)}"
        )
    logger.info(
        "initialized SpliceAI trunk from Pangolin checkpoint %s "
        "(%d trunk tensors transferred; classifier left random)",
        ckpt_path, len(remapped),
    )
    return model


# --------------------------------------------------------------------------- #
# official Illumina SpliceAI (Keras port) -> vanilla SpliceAI (full remap)
# --------------------------------------------------------------------------- #

#: The 16 residual blocks of the official ``SpliceAIModel``, in trunk order, each
#: as ``(bn1, conv1, bn2, conv2)``. Mirrors the ``stage{1..4}_blocks`` specs of
#: ``spliceai/pytorch_model.py`` (4 stages x 4 blocks). Kept here as a constant so
#: this module needs no import of the external Keras-port repo.
OFFICIAL_RESBLOCKS: tuple[tuple[str, str, str, str], ...] = (
    ("batch_normalization_1", "conv1d_3", "batch_normalization_2", "conv1d_4"),
    ("batch_normalization_3", "conv1d_5", "batch_normalization_4", "conv1d_6"),
    ("batch_normalization_5", "conv1d_7", "batch_normalization_6", "conv1d_8"),
    ("batch_normalization_7", "conv1d_9", "batch_normalization_8", "conv1d_10"),
    ("batch_normalization_9", "conv1d_12", "batch_normalization_10", "conv1d_13"),
    ("batch_normalization_11", "conv1d_14", "batch_normalization_12", "conv1d_15"),
    ("batch_normalization_13", "conv1d_16", "batch_normalization_14", "conv1d_17"),
    ("batch_normalization_15", "conv1d_18", "batch_normalization_16", "conv1d_19"),
    ("batch_normalization_17", "conv1d_21", "batch_normalization_18", "conv1d_22"),
    ("batch_normalization_19", "conv1d_23", "batch_normalization_20", "conv1d_24"),
    ("batch_normalization_21", "conv1d_25", "batch_normalization_22", "conv1d_26"),
    ("batch_normalization_23", "conv1d_27", "batch_normalization_24", "conv1d_28"),
    ("batch_normalization_25", "conv1d_30", "batch_normalization_26", "conv1d_31"),
    ("batch_normalization_27", "conv1d_32", "batch_normalization_28", "conv1d_33"),
    ("batch_normalization_29", "conv1d_34", "batch_normalization_30", "conv1d_35"),
    ("batch_normalization_31", "conv1d_36", "batch_normalization_32", "conv1d_37"),
)

#: Official dense-skip 1x1 convs (after stage 1..4) -> vanilla ``encoder.convs.{j}``.
OFFICIAL_DENSE_SKIPS: tuple[str, ...] = ("conv1d_11", "conv1d_20", "conv1d_29", "conv1d_38")

#: ``ResBlock`` Sequential slot for each of the block's four sub-modules, in the
#: ``(bn1, conv1, bn2, conv2)`` order of :data:`OFFICIAL_RESBLOCKS`.
_OFFICIAL_BLOCK_SLOTS = ("block1.0", "block1.2", "block2.0", "block2.2")

#: Gather order that turns official head channels ``{0:none, 1:acceptor, 2:donor}``
#: into vanilla ``{0:none, 1:donor, 2:acceptor}`` -- i.e. take official rows 0,2,1.
CLASSIFIER_PERM = (0, 2, 1)


def _official_key_map() -> dict[str, str]:
    """Build the official-``SpliceAIModel`` -> vanilla ``SpliceAI`` module-name map.

    Maps *module prefixes* (without the trailing ``.weight`` / ``.bias`` /
    ``.running_*`` leaf), because conv and BN carry several leaves under one module.
    The ``conv1d_39`` classifier is handled separately (channel permutation).
    """
    mapping: dict[str, str] = {
        "conv1d_1": "embedding",        # 4->32 input embedding
        "conv1d_2": "encoder.skip",     # initial dense-skip from the embedding output
    }
    for j, name in enumerate(OFFICIAL_DENSE_SKIPS):
        mapping[name] = f"encoder.convs.{j}"
    for i, block in enumerate(OFFICIAL_RESBLOCKS):
        for official_sub, slot in zip(block, _OFFICIAL_BLOCK_SLOTS):
            mapping[official_sub] = f"encoder.resblocks.{i}.{slot}"
    return mapping


def remap_spliceai_official_to_vanilla(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remap an official Keras-port ``SpliceAIModel`` state dict to vanilla keys.

    Every official tensor is transferred: the trunk by name and the ``conv1d_39``
    classifier with its output channels permuted 1<->2 (official
    ``{none, acceptor, donor}`` -> vanilla ``{none, donor, acceptor}``). The result
    is a **full** state dict for a strict load into ``SpliceAI(mode="vanilla",
    num_classes=3)`` -- no missing, no unexpected keys.

    Parameters
    ----------
    state : dict of str -> torch.Tensor
        An official ``SpliceAIModel`` state dict (e.g. from ``load_h5_weights``).

    Returns
    -------
    dict of str -> torch.Tensor
        The remapped weights keyed for a vanilla
        :class:`~loris_core.models.spliceai.SpliceAI`.

    Raises
    ------
    ValueError
        If a key's module prefix is not recognized (guards silent drops).
    """
    module_map = _official_key_map()
    perm = torch.as_tensor(CLASSIFIER_PERM, dtype=torch.long)
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        module, _, leaf = key.rpartition(".")
        if module == "conv1d_39":
            # 3-class classifier: permute output channels (dim 0) 1<->2.
            out[f"classifier.{leaf}"] = value.index_select(0, perm).clone()
            continue
        new_module = module_map.get(module)
        if new_module is None:
            raise ValueError(f"unrecognized official SpliceAI key (cannot remap): {key!r}")
        out[f"{new_module}.{leaf}"] = value
    return out
