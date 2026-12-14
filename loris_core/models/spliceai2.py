#!/usr/bin/env python3
r"""SpliceAI2 (Illumina, 2026) splice-site adapter for inference and fine-tuning (csh009 / csp028).

Wraps the upstream ``SpliceAI2`` network (https://github.com/Illumina/SpliceAI2,
``spliceai2/model.py``) so it looks like every other loris_core splice model -- a plain
:class:`torch.nn.Module` whose ``forward`` takes a one-hot ``(B, 4, L)`` tensor and returns
``.logits`` of shape ``(B, W, 3)`` -- and works unchanged with the shared trainer
(:mod:`loris_core.train.finetune`), ``predict_to_npz.py``, the MPRA scorer and
:mod:`loris_core.train.checkpoint`.

**License: internal use only.** The SpliceAI2 code and weights are licensed for
non-commercial research; derivatives (fine-tuned weights) may not be distributed and their
outputs may not train other models. The upstream code is therefore *imported from a local
clone* (``$SPLICEAI2_ROOT`` or ``config.root``), never vendored, and checkpoints stay
git-ignored.

Input / output contract
-----------------------
input  ``(B, 4, L)`` one-hot ACGT, sense strand (all-zero column = N). ``L % 16 == 0``
       (the deepest block pools by 16; other lengths silently lose positions upstream, so
       this wrapper raises). ``flanking_size = flank``; output ``W = L - 2 * flank``.
output ``.logits`` ``(B, W, 3)`` pseudo-logits ``[log(1 - pd - pa), log pd, log pa]`` in the
       loris_core class order ``{0: none, 1: donor, 2: acceptor}``, so a caller's softmax
       returns SpliceAI2's own sigmoids ``pd`` / ``pa`` (exact while ``pd + pa < 1``; the
       ``none`` term is clamped otherwise). ``.ss_logits`` ``(B, W, 2)`` are the raw
       site-shifted logits ``[donor, acceptor]``. :meth:`probs` returns the sigmoids
       ``(B, W, 2)`` directly.

Upstream facts this wrapper handles
-----------------------------------
* Input channels: 14 = ACGT + 10 species one-hot; ``assembly`` (default ``GRCh38``,
  channel 4) is set constant. N is encoded as **A** upstream (``channel_map.get(n, 0)``),
  so all-zero input columns are mapped to A; :attr:`n_windows_with_n` counts the affected
  windows.
* Output: 2 **independent sigmoids** (ch0 donor, ch1 acceptor) = mean of the 20 per-block
  ``_ss_heads``. Targets were cube-root junction usage, so the probability scale differs
  from SpliceAI's softmax. The junction heads (``_jxn_heads``) are unused and frozen.
* **Site convention:** SpliceAI2 labels the donor at the first intronic base and the
  acceptor at the last intronic base; loris_core uses the last exonic / first exonic base.
  So ``loris_core_donor[p] = sai2_donor[p + donor_shift]`` (``+1``) and
  ``loris_core_acceptor[p] = sai2_acceptor[p + acceptor_shift]`` (``-1``): the trunk output is
  cropped to ``W + 2`` positions and each channel sliced separately.
* Memory: upstream ``forward`` keeps a cropped *view* of every block output, which holds
  each full-length tensor alive (~4 GB per 196,608-nt sequence in fp32). This wrapper
  re-implements the block loop and adds each head's output as it goes, on a contiguous crop.
* BatchNorm in every block: the wrapped network is **always in eval mode** (running stats;
  :meth:`train` only flips the wrapper's own flag), so BN buffers never change. Upstream has
  no dropout, so this is the only train/eval difference.

Fine-tuning (``trainable``)
---------------------------
The 20 ``_ss_heads`` are trainable in every arm; ``_jxn_heads`` are always frozen.

* ``full``    -- every other parameter too (10,576,680).
* ``partial`` -- + blocks ``partial_from``..19 (default 12: the 8-16 bp, long-range blocks;
  4,235,304); blocks below run under ``no_grad``.
* ``lora``    -- + rank-``lora_rank`` LoRA (:class:`~loris_core.models.alphagenome.SameLoCon`,
  k = 1) on ``_ffn_proj_up`` / ``_ffn_proj_down`` of all blocks (419,880 at rank 8). The
  up-projections are zero-initialized, so the arm starts exactly at the base output.
* ``head``    -- nothing else (10,280); the trunk runs under ``no_grad``.

Blocks whose output needs gradients are gradient-checkpointed (``grad_ckpt``) as upstream
trains.

Precision (``compute``)
-----------------------
``fp32`` = autocast disabled; ``bf16`` = the wrapper's own ``torch.autocast(bfloat16)``
around the network (upstream trained ``bf16-mixed``). Either way the wrapper's autocast
overrides any caller autocast (e.g. a scorer's fp16), and the pseudo-logits are computed in
fp32. Train with ``finetune --no-amp``. TF32 is a global backend flag, set by the caller.

Checkpoints
-----------
:meth:`state_dict` is the full upstream state dict under ``net.`` (13.4M params, ~54 MB;
``lora`` stores the wrapped convs under ``….base.`` plus the 0.4M adapter tensors);
:meth:`from_config` builds the architecture only (needs the upstream clone), so a loris_core
``best.pt`` reloads through :func:`loris_core.train.checkpoint.load_model`.
:func:`load_spliceai2` loads either an Illumina Lightning ``model.ckpt`` (any arm, via
:meth:`~SpliceAI2ForSpliceSite.load_upstream_state`) or a loris_core checkpoint.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from loris_core.models.alphagenome import SameLoCon

logger = logging.getLogger(__name__)

#: Upstream clone: no default; ``$SPLICEAI2_ROOT`` (or an explicit ``root``) names it.
DEFAULT_ROOT = ""

#: Upstream species channels 4..13 (``spliceai2/dataset.py::_one_hot_encode``).
ASSEMBLIES = ("GRCh38", "NHGRI_mPanTro3-v2.0", "Panubis1.0", "T2T-MFA8v1.1", "Mmul_10",
              "ARS-UCD2.0", "ARS-UI_Ramb_v3.0", "Sscrofa11.1", "GRCm38", "GRCr8")
#: Upstream output channels.
SAI2_DONOR, SAI2_ACCEPTOR = 0, 1
#: Length multiple required by the deepest AvgPool1d(16).
LEN_MULTIPLE = 16
TRAINABLE = ("full", "partial", "lora", "head")
#: FFN 1x1 convs wrapped by the ``lora`` arm (per block)
LORA_TARGETS = ("_ffn_proj_up", "_ffn_proj_down")


def resolve_root(root: str) -> Path:
    """Return the upstream clone: ``$SPLICEAI2_ROOT`` if set, else ``root`` (``~`` expanded)."""
    path = os.environ.get("SPLICEAI2_ROOT") or root
    if not path:
        raise ImportError("SpliceAI2 clone not given: set $SPLICEAI2_ROOT (or pass root)")
    return Path(os.path.expandvars(os.path.expanduser(path))).resolve()


def import_upstream(root: str) -> Any:
    """Import ``spliceai2.model`` from the clone at ``root`` (``$SPLICEAI2_ROOT`` overrides).

    Raises
    ------
    ImportError
        If the clone is missing, or a different ``spliceai2`` package is already imported.
    """
    path = resolve_root(root)
    if not (path / "spliceai2" / "model.py").exists():
        raise ImportError(f"SpliceAI2 clone not found at {path} (set $SPLICEAI2_ROOT)")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import spliceai2.model as upstream
    got = Path(upstream.__file__).resolve().parents[1]
    if got != path:
        raise ImportError(f"spliceai2 imported from {got}, expected the clone at {path}")
    return upstream


def upstream_provenance(root: str) -> dict[str, str]:
    """Upstream git commit + md5 of ``spliceai2/model.py`` (best effort for the commit)."""
    path = resolve_root(root)
    try:
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "unknown"
    md5 = hashlib.md5((path / "spliceai2" / "model.py").read_bytes()).hexdigest()
    return {"upstream_root": str(path), "upstream_commit": commit, "model_py_md5": md5}


def sha256_file(path: str | Path, chunk: int = 1 << 23) -> str:
    """Return the hex sha256 of a file (streamed in 8 MB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class SpliceAI2Config:
    """SpliceAI2-adapter configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    root : str
        Upstream clone; ``$SPLICEAI2_ROOT`` overrides it (differs between machines).
    num_features, num_blocks, kernel_size : int
        Upstream architecture (the released 13M models: 256 / 20 / 5).
    flank : int, default 65536
        Context per side; output ``W = L - 2 * flank``. Exposed as ``flanking_size``.
        The released models were trained at ``L = 196,608`` (``crop_len = 131,072``).
    donor_shift, acceptor_shift : int, default +1 / -1
        ``loris_core_site[p] = sai2_site[p + shift]`` (see the module docstring).
    assembly : str, default "GRCh38"
        Species channel set to 1 (one of :data:`ASSEMBLIES`).
    trainable : {"full", "partial", "lora", "head"}, default "full"
        Fine-tuning arm (see the module docstring).
    partial_from : int, default 12
        ``partial`` arm: first trainable block.
    lora_rank, lora_alpha : int, float, default 8 / 16
        ``lora`` arm: adapter rank and scale numerator.
    compute : {"fp32", "bf16"}, default "fp32"
        Network precision (see the module docstring).
    grad_ckpt : bool, default True
        Gradient-checkpoint each block when the trunk is trained (as upstream).
    """

    root: str = DEFAULT_ROOT
    num_features: int = 256
    num_blocks: int = 20
    kernel_size: int = 5
    flank: int = 65536
    donor_shift: int = 1
    acceptor_shift: int = -1
    assembly: str = "GRCh38"
    trainable: str = "full"
    partial_from: int = 12
    lora_rank: int = 8
    lora_alpha: float = 16.0
    compute: str = "fp32"
    grad_ckpt: bool = True


@dataclass
class SpliceAI2Output:
    """Forward output, mirroring :class:`loris_core.models.spliceai.SpliceAIOutput`."""

    logits: torch.Tensor
    ss_logits: torch.Tensor | None = None


class SpliceAI2ForSpliceSite(nn.Module):
    """SpliceAI2 splice-site model: ``(B, 4, L)`` one-hot -> ``(B, W, 3)`` pseudo-logits.

    ``self.net`` is the upstream ``SpliceAI2`` module (random init; load weights with
    :func:`load_spliceai2` or ``load_state_dict``). See the module docstring.
    """

    def __init__(self, config: SpliceAI2Config):
        super().__init__()
        if config.trainable not in TRAINABLE:
            raise ValueError(f"trainable must be one of {TRAINABLE}, got {config.trainable!r}")
        if config.compute not in ("fp32", "bf16"):
            raise ValueError(f"compute must be fp32 or bf16, got {config.compute!r}")
        if config.assembly not in ASSEMBLIES:
            raise ValueError(f"unknown assembly {config.assembly!r}; one of {ASSEMBLIES}")
        if config.flank + min(config.donor_shift, config.acceptor_shift, 0) < 0:
            raise ValueError("flank too small for the site shifts")
        if not 0 <= config.partial_from < config.num_blocks:
            raise ValueError(f"partial_from must be in [0, {config.num_blocks}), got {config.partial_from}")
        self.config = config
        self.flanking_size = int(config.flank)

        upstream = import_upstream(config.root)
        self.net = upstream.SpliceAI2(config.num_features, config.num_blocks,
                                      kernel_size=config.kernel_size, crop_len=2 * config.flank)
        self.net._jxn_heads.requires_grad_(False)
        if config.trainable != "full":
            self.net.requires_grad_(False)
            if config.trainable == "partial":
                self.net._blocks[config.partial_from:].requires_grad_(True)
            elif config.trainable == "lora":                  # adapters are created trainable
                for block in self.net._blocks:
                    for name in LORA_TARGETS:
                        setattr(block, name, SameLoCon(getattr(block, name), config.lora_rank,
                                                       config.lora_alpha))
            self.net._ss_heads.requires_grad_(True)
        species = torch.zeros(len(ASSEMBLIES), 1)
        species[ASSEMBLIES.index(config.assembly)] = 1.0
        self.register_buffer("species", species, persistent=False)
        #: windows seen / windows containing >= 1 N (mapped to A), for logging by callers
        self.n_windows_seen = 0
        self.n_windows_with_n = 0
        self.train()

    def train(self, mode: bool = True) -> "SpliceAI2ForSpliceSite":
        """Set the wrapper's train flag; the network itself always stays in eval mode (BN pinned)."""
        super().train(mode)
        self.net.eval()
        return self

    # ---- core ------------------------------------------------------------------
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 4, L)`` one-hot -> upstream ``(B, 14, L)`` input (N -> A, species channel set)."""
        x = x.float()
        is_n = x.sum(dim=1, keepdim=True) == 0                        # (B, 1, L)
        n_rows = int(is_n.any(dim=2).sum())
        self.n_windows_seen += x.shape[0]
        self.n_windows_with_n += n_rows
        if n_rows:
            x = torch.cat([x[:, :1] + is_n.float(), x[:, 1:]], dim=1)
        species = self.species.to(x.dtype).expand(x.shape[0], -1, x.shape[2])
        return torch.cat([x, species], dim=1)

    def first_grad_block(self) -> int:
        """First block whose output needs gradients (``num_blocks`` = none); earlier blocks run ``no_grad``."""
        cfg = self.config
        return {"full": 0, "lora": 0, "partial": cfg.partial_from, "head": cfg.num_blocks}[cfg.trainable]

    def _trunk(self, x: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
        """Upstream ``forward`` + ``forward_1d`` restricted to positions ``[lo, hi)`` -> ``(B, 2, hi-lo)``.

        Same operations and summation order as upstream, but each block's head is applied as
        soon as the block is done, on a contiguous crop, so no full-length block output is kept.
        Blocks below :meth:`first_grad_block` (and the embedding, unless ``full``) run under
        ``no_grad``; the heads always follow the caller's grad mode.
        """
        net, nb = self.net, self.config.num_blocks
        grad = torch.is_grad_enabled()
        first = self.first_grad_block() if grad else nb
        out: torch.Tensor | float = 0.0
        with torch.set_grad_enabled(grad and self.config.trainable == "full"):
            h = net._embed(x)
        for b in range(nb):
            trunk_grad = b >= first
            with torch.set_grad_enabled(trunk_grad):
                h = net._downsamplers[b](h)
                if trunk_grad and self.config.grad_ckpt:
                    h = checkpoint(net._blocks[b], h, use_reentrant=False)
                else:
                    h = net._blocks[b](h)
                h = net._upsamplers[b](h)
                feat = h[..., lo:hi].contiguous()
            out = out + (1 / nb) * net._ss_heads[b](feat)
        return out

    def ss_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Site-shifted SpliceAI2 logits ``(B, W, 2)`` = ``[donor, acceptor]`` in loris_core convention.

        Raises
        ------
        ValueError
            If ``L % 16 != 0`` or ``L <= 2 * flank``.
        """
        cfg = self.config
        L = x.shape[-1]
        if L % LEN_MULTIPLE:
            raise ValueError(f"SpliceAI2 input length must be a multiple of {LEN_MULTIPLE}, got {L}")
        W = L - 2 * cfg.flank
        if W <= 0:
            raise ValueError(f"input length {L} <= 2 * flank ({2 * cfg.flank})")
        s_min = min(cfg.donor_shift, cfg.acceptor_shift, 0)
        s_max = max(cfg.donor_shift, cfg.acceptor_shift, 0)
        lo, hi = cfg.flank + s_min, cfg.flank + W + s_max
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=cfg.compute == "bf16"):
            z = self._trunk(self._encode(x), lo, hi)                  # (B, 2, W + s_max - s_min)
        z = z.float()
        d0, a0 = cfg.donor_shift - s_min, cfg.acceptor_shift - s_min
        return torch.stack([z[:, SAI2_DONOR, d0:d0 + W], z[:, SAI2_ACCEPTOR, a0:a0 + W]], dim=-1)

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        """SpliceAI2 sigmoids ``(B, W, 2)`` = ``[donor, acceptor]`` (loris_core site convention)."""
        return torch.sigmoid(self.ss_logits(x))

    def forward(self, x: torch.Tensor) -> SpliceAI2Output:
        z = self.ss_logits(x)                                         # (B, W, 2) fp32
        with torch.autocast(device_type=x.device.type, enabled=False):
            log_p = F.logsigmoid(z)
            p_site = torch.sigmoid(z).sum(dim=-1)
            none = torch.log1p(-p_site.clamp(max=1.0 - 1e-6))
            logits = torch.cat([none.unsqueeze(-1), log_p], dim=-1)  # (B, W, 3)
        return SpliceAI2Output(logits=logits, ss_logits=z)

    # ---- checkpoint glue (used by loris_core.train.checkpoint) -------------------
    def num_trainable(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "SpliceAI2ForSpliceSite":
        """Build the architecture (random init) from a flat config dict."""
        return cls(SpliceAI2Config(**config_kwargs))

    def load_upstream_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load an upstream ``SpliceAI2`` state dict into :attr:`net` (any arm).

        For ``lora`` the wrapped convs' keys move under ``.base.``; the adapters keep their
        init (zero up-projection), and must be the only keys the upstream state lacks.

        Raises
        ------
        RuntimeError
            On unexpected keys, or missing keys other than the LoRA adapters.
        """
        if self.config.trainable == "lora":
            targets = tuple(f".{name}." for name in LORA_TARGETS)
            state_dict = {next((k.replace(t, f"{t}base.") for t in targets if t in k), k): v
                          for k, v in state_dict.items()}
        missing, unexpected = self.net.load_state_dict(state_dict, strict=False)
        bad = [k for k in missing if not k.endswith((".down.weight", ".up.weight"))]
        if unexpected or bad or (missing and self.config.trainable != "lora"):
            raise RuntimeError(f"upstream state mismatch: missing={bad or missing} unexpected={unexpected}")


def load_illumina_state(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Read an Illumina Lightning ``model.ckpt`` -> ``(state_dict, hyper_parameters)``."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return payload["state_dict"], dict(payload.get("hyper_parameters", {}))


def load_spliceai2(path: str | Path, **overrides: Any) -> SpliceAI2ForSpliceSite:
    """Load SpliceAI2 from an Illumina ``model.ckpt`` or a loris_core checkpoint (eval mode, CPU).

    Parameters
    ----------
    path : str or Path
        Illumina Lightning checkpoint (``hyper_parameters`` + ``state_dict``) or a loris_core
        self-describing checkpoint (``model_class`` + ``config`` + ``state_dict``).
    **overrides
        Config fields to override (e.g. ``compute="fp32"``, ``trainable="lora"``). For an
        Illumina checkpoint, ``trainable="lora"`` starts the adapters at zero (= base output).

    Returns
    -------
    SpliceAI2ForSpliceSite
        The model with weights loaded (strict), in eval mode.

    Raises
    ------
    ValueError
        If an Illumina checkpoint's architecture disagrees with the config.
    """
    path = Path(os.path.expandvars(os.path.expanduser(str(path))))
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model_class" in payload:                                      # loris_core checkpoint
        model = SpliceAI2ForSpliceSite.from_config(**{**payload["config"], **overrides})
        model.load_state_dict(payload["state_dict"])
        return model.eval()
    hp = dict(payload.get("hyper_parameters", {}))
    model = SpliceAI2ForSpliceSite(SpliceAI2Config(**overrides))
    cfg = model.config
    want = {"num_features": cfg.num_features, "num_blocks": cfg.num_blocks,
            "kernel_size": cfg.kernel_size}
    bad = {k: (hp[k], v) for k, v in want.items() if k in hp and hp[k] != v}
    if bad:
        raise ValueError(f"{path}: architecture mismatch (ckpt, config): {bad}")
    if hp.get("crop_len") not in (None, 2 * cfg.flank):
        logger.info("%s: trained crop_len=%s, running with flank=%d", path, hp["crop_len"], cfg.flank)
    model.load_upstream_state(payload["state_dict"])
    return model.eval()
