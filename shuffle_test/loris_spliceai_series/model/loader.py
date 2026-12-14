#!/usr/bin/env python3
r"""Refactor-proof loader for the frozen csp001 SpliceAI-series release.

The single most important property here: loading **never imports live loris_core
model code**. Each checkpoint records ``model_class ==
"loris_core.models.spliceai.SpliceAI"``, but this loader **ignores that string** and
rebuilds the architecture from the frozen local copy
(:class:`model.spliceai.SpliceAI`) using the checkpoint's own ``config`` dict. A
future refactor of the live ``loris_core.models.spliceai`` therefore cannot change
what these weights load into, or break loading -- the arch<->weights mapping is
pinned to this snapshot.

Handle scheme (see ``references/models.md`` / ``manifest.json``)::

    spliceai.{lncrna,mrna}.m{1..5}         SpliceAI fine-tunes  -> spliceai/{arm}/m{n}/best.pt
    spliceai.base.m{1..5}                  published SpliceAI   -> init/spliceai_m{n}.init.pt
    spliceai.mrna-base.s{0..4}             in-house mRNA base   -> spliceai/mrna-base/s{S}/best.pt
    pangolin.{lncrna,mrna}.r{1,2,3}t{0,2,4,6}  Pangolin fine-tunes -> pangolin/{arm}/{r}/best.pt
    pangolin.base.r{r}t{t}                 Pangolin warm-start  -> init/pangolin_r{r}_t{t}.init.pt
    <family>.<arm>.ens                     mean over that family+arm's members

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .spliceai import SpliceAI

logger = logging.getLogger(__name__)

#: Skill root == the folder that holds ``manifest.json`` and ``weights/``.
SKILL_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = SKILL_ROOT / "manifest.json"

#: Softmax channel order shared by every checkpoint (NOT Illumina's {0, acc, don}).
CHANNEL_ORDER = {0: "none", 1: "donor", 2: "acceptor"}

_MANIFEST_CACHE: dict[str, Any] | None = None


def load_manifest(path: str | Path = MANIFEST_PATH) -> dict[str, Any]:
    """Load (and cache) the committed ``manifest.json``.

    Parameters
    ----------
    path : str or Path
        Manifest location (defaults to the one beside this package).

    Returns
    -------
    dict
        The parsed manifest (``{"models": {handle: entry, ...}, ...}``).
    """
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None or Path(path) != MANIFEST_PATH:
        with open(path) as fh:
            manifest = json.load(fh)
        if Path(path) == MANIFEST_PATH:
            _MANIFEST_CACHE = manifest
        return manifest
    return _MANIFEST_CACHE


def sha256_of(path: str | Path, chunk: int = 1 << 20) -> str:
    """Return the hex sha256 digest of a file (streamed in 1 MiB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(handle: str, manifest: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Map a single (non-ensemble) handle to its ``(weight_path, manifest_entry)``."""
    models = manifest["models"]
    if handle not in models:
        raise KeyError(
            f"unknown handle {handle!r}; known handles: {sorted(models)} "
            f"(or an ensemble '<family>.<arm>.ens')"
        )
    entry = models[handle]
    return SKILL_ROOT / entry["rel_path"], entry


def load_model(handle: str, device: str = "cpu", verify_sha256: bool = True) -> SpliceAI:
    """Load one frozen ``SpliceAI`` checkpoint by handle, in ``eval`` mode.

    Rebuilds the architecture from the frozen :class:`model.spliceai.SpliceAI` using
    the checkpoint's own ``config`` -- the stored ``model_class`` string is **never
    read**.

    Parameters
    ----------
    handle : str
        A single-model handle (not ``*.ens``); see the module docstring.
    device : str, default "cpu"
        Device to map tensors onto and move the model to.
    verify_sha256 : bool, default True
        If ``True``, checksum the weight file against the manifest and warn on
        mismatch (a silent bad-copy / drift guard).

    Returns
    -------
    SpliceAI
        The rebuilt model with weights loaded (strict), on ``device``, in ``eval``.
    """
    manifest = load_manifest()
    path, entry = _resolve(handle, manifest)
    if not path.exists():
        raise FileNotFoundError(
            f"weight file for {handle!r} is absent: {path}\n"
            f"weights are git-ignored; re-fetch per weights/README.md "
            f"(cluster source: {entry.get('source_path', 'see manifest')})"
        )
    if verify_sha256 and entry.get("sha256"):
        got = sha256_of(path)
        if got != entry["sha256"]:
            logger.warning("sha256 mismatch for %s: manifest=%s file=%s (loading anyway)",
                           handle, entry["sha256"], got)

    payload = torch.load(path, map_location=device, weights_only=False)
    # --- the refactor-proofing move: rebuild the FROZEN class from the ckpt config,
    #     ignoring payload["model_class"] entirely. ---
    model = SpliceAI.from_config(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


class Ensemble:
    """A set of frozen ``SpliceAI`` members averaged at inference (the winning result).

    ``predict_probs`` softmax-means over members; ``score_variants`` ΔPSI-means over
    members (identical to averaging per-member scores). Reproduces the ``*.ens`` rows.

    Parameters
    ----------
    members : sequence of SpliceAI
        The loaded member models.
    handles : sequence of str
        Their handles (for provenance / ``repr``).
    family, arm : str
        The family (``spliceai`` / ``pangolin``) and arm (``lncrna`` / ``mrna`` /
        ``base`` / ``mrna-base``) this ensemble spans.
    """

    def __init__(self, members: Sequence[SpliceAI], handles: Sequence[str],
                 family: str, arm: str):
        if not members:
            raise ValueError("an Ensemble needs at least one member")
        self.members = list(members)
        self.handles = list(handles)
        self.family = family
        self.arm = arm

    def __len__(self) -> int:
        return len(self.members)

    def __repr__(self) -> str:
        return f"Ensemble({self.family}.{self.arm}, n={len(self)} members={self.handles})"

    def to(self, device: str) -> "Ensemble":
        """Move every member to ``device`` (in place); returns self."""
        for m in self.members:
            m.to(device)
        return self

    def predict_probs(self, seq_or_onehot, device: str = "cpu") -> np.ndarray:
        """Softmax-mean per-base probabilities ``(W, 3)`` over the members."""
        from .inference import predict_probs_mean
        return predict_probs_mean(self.members, seq_or_onehot, device=device)

    def score_variants(self, rows: list[dict], genome_h5: str, **kw) -> dict[str, Any]:
        """ΔPSI-mean variant scoring over the members (see ``inference.score_variants``)."""
        from .inference import score_variants
        return score_variants(self.members, rows, genome_h5, **kw)


def ensemble_members(family: str, arm: str, manifest: dict[str, Any] | None = None) -> list[str]:
    """Return the sorted member handles for ``(family, arm)`` from the manifest."""
    manifest = manifest or load_manifest()
    members = [h for h, e in manifest["models"].items()
               if e["family"] == family and e["arm"] == arm]
    if not members:
        raise KeyError(f"no members for family={family!r} arm={arm!r}")
    return sorted(members)


def load_ensemble(family: str, arm: str, device: str = "cpu",
                  verify_sha256: bool = True) -> Ensemble:
    """Load every member of ``(family, arm)`` and wrap them in an :class:`Ensemble`.

    Parameters
    ----------
    family : {"spliceai", "pangolin"}
        Model family.
    arm : {"lncrna", "mrna", "base", "mrna-base"}
        Training arm.
    device : str, default "cpu"
        Device for every member.
    verify_sha256 : bool, default True
        Passed through to :func:`load_model`.

    Returns
    -------
    Ensemble
        All members for that family+arm, in ``eval`` mode.
    """
    handles = ensemble_members(family, arm)
    members = [load_model(h, device=device, verify_sha256=verify_sha256) for h in handles]
    return Ensemble(members, handles, family, arm)


def load(handle: str, device: str = "cpu", verify_sha256: bool = True) -> SpliceAI | Ensemble:
    """Dispatch a handle to :func:`load_model` or :func:`load_ensemble`.

    A ``<family>.<arm>.ens`` handle loads the ensemble; anything else loads a single
    model. Convenience entry point for the CLIs.
    """
    if handle.endswith(".ens"):
        parts = handle.split(".")
        if len(parts) != 3:
            raise ValueError(f"malformed ensemble handle {handle!r} (want <family>.<arm>.ens)")
        family, arm, _ = parts
        return load_ensemble(family, arm, device=device, verify_sha256=verify_sha256)
    return load_model(handle, device=device, verify_sha256=verify_sha256)
