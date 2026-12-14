#!/usr/bin/env python3
r"""AlphaGenome (AG) splice-site adapter with parameter-efficient fine-tuning (csp027).

Makes AlphaGenome (Avsec et al. 2025; PyTorch port ``alphagenome_pytorch``,
https://github.com/genomicsxai/alphagenome-pytorch) look like every other loris_core splice
model -- a plain :class:`torch.nn.Module` whose ``forward`` takes a one-hot ``(B, 4, L)``
tensor and returns ``.logits`` of shape ``(B, W, 3)`` -- so the shared trainer
(:mod:`loris_core.train.finetune`), evaluator (``analysis/**/predict_to_npz.py``), MPRA scorer
and checkpoint I/O (:mod:`loris_core.train.checkpoint`) all work unchanged.

Input / output contract (matches :class:`loris_core.models.spliceai.SpliceAI`)
---------------------------------------------------------------------------
input  ``(B, 4, S)`` one-hot ACGT (all-zero column = N), ``S = sequence_length`` exactly
       (AG needs ``S % 2048 == 0``); ``flanking_size = flank`` so callers fetch
       ``L = W + 2 * flank = S``.
output ``.logits``  ``(B, W, 3)``, ``W = S - 2 * flank``, class order ``{0: none, 1: donor,
       2: acceptor}``. ``.logits5`` ``(B, W, 5)`` is the raw AG splice-site head
       ``[Donor+, Acceptor+, Donor-, Acceptor-, Not]``.

The sequence is sense-oriented (loris_core reverse-complements ``-`` strand genes), so the
gene's sites are AG's ``+`` channels. ``none = logsumexp(Not, Donor-, Acceptor-)``: the
3-way softmax then gives exactly AG's 5-way ``p(Donor+)`` / ``p(Acceptor+)``. Dropping the
antisense channels instead would renormalize them away and inflate scores wherever an
antisense transcript overlaps (common at lncRNA loci).

Network path and fine-tuning arms (``mode``)
--------------------------------------------
Splice calls come from the 1-bp path: encoder (CNN, 1 bp -> 128 bp) -> transformer tower
(128 bp) -> U-Net decoder (128 bp -> 1 bp) -> ``embedder_1bp`` (1536 ch) -> 1x1 head. The
base (450.5M params) is frozen in the PEFT arms; the trainable set is

* ``head``  -- only the splice head (7,685 params); the trunk runs under ``no_grad``.
* ``dec``   -- :class:`SameLoCon` (rank ``rank``) on all 21 decoder convs and on
  ``embedder_1bp.project_in``, + head (960,005 at rank 8).
* ``tower`` -- the port's ``LoRA`` on the 54 tower ``q/k/v_proj``, ``linear_embedding``,
  ``fc1``, ``fc2`` Linears, + head (1,320,965 at rank 8). Gradients flow back through the
  frozen decoder.
* ``full``  -- every base module the 1-bp logits reach (:data:`FULL_MODULES`: encoder,
  ``organism_embed``, tower, decoder, ``embedder_128bp`` via the 1-bp skip, ``embedder_1bp``)
  + head (403,926,156). The 128-bp / pair / track heads (46.5M) never reach the splice
  logits and stay frozen.

Adapter up-projections are zero-initialized (and ``full`` starts from the base weights), so
every arm starts at the base logits. The
head is the wrapper's own fp32 ``Conv1d(1536, 5, 1)`` initialized from AG's human slice
(the original two-organism head stays frozen and unused) and is applied only to the ``W``
output positions.

Precision (``compute``)
-----------------------
``bf16`` = AG's training regime: ``DtypePolicy.mixed_precision()`` (fp32 params, bf16
compute) inside the wrapper's own ``torch.autocast(bfloat16)`` -- the policy alone crashes
without autocast, exactly as ``AlphaGenome.predict`` wraps it. ``fp32`` = full fp32 with
autocast disabled. Either way the wrapper's autocast overrides any caller autocast (e.g. the
MPRA scorer's forced fp16), and the head runs in fp32. Train with ``finetune --no-amp``.

Delta checkpoints
-----------------
:meth:`state_dict` returns only the trainable tensors (adapters + head, ~5 MB; ``full``:
the 1-bp path in fp32, 1.6 GB) and :meth:`load_state_dict` requires exactly that key set;
:meth:`from_config` reloads the frozen base from ``base_weights`` (``$ALPHAGENOME_WEIGHTS``
overrides the path, since it differs between machines) and checks its sha256. A full fp32
state dict would be 1.8 GB, >99% an upcast copy of the bf16 weights file.

Train/eval mode is irrelevant to AG (no dropout; ``RMSBatchNorm`` only reads stored
statistics -- under ``full`` its affine parameters train, its ``running_var`` stays frozen);
:meth:`train` still pins the base to eval mode as a guard.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Default weights location (lab0); ``$ALPHAGENOME_WEIGHTS`` overrides it.
DEFAULT_WEIGHTS = "/data1/Documents/from_github/alphagenome-pytorch/weights/model_all_folds.safetensors"

#: AG splice-site head channels.
AG_DONOR_PLUS, AG_ACCEPTOR_PLUS, AG_DONOR_MINUS, AG_ACCEPTOR_MINUS, AG_NOT = range(5)

#: Exact tower Linear suffixes for the ``tower`` arm (the port's ``apply_lora`` matches
#: substrings, so a bare ``"mlp"`` would also hit ``pair_update.pair_mlp.*``).
TOWER_LORA_TARGETS = (".mha.q_proj", ".mha.k_proj", ".mha.v_proj", ".mha.linear_embedding",
                      ".mlp.fc1", ".mlp.fc2")
N_TOWER_LORA = 54                        # 6 Linears x 9 blocks
N_DEC_LOCON = 22                         # 7 up-blocks x 3 convs + embedder_1bp.project_in
#: ``full`` arm: the base modules the 1-bp splice logits reach (backward-pinned by the tests)
FULL_MODULES = ("encoder", "organism_embed", "tower", "decoder", "embedder_128bp", "embedder_1bp")
N_FULL_TRAINABLE = 403_926_156           # FULL_MODULES 403,918,471 + head 7,685
MODES = ("head", "dec", "tower", "full")


def sha256_file(path: str | Path, chunk: int = 1 << 23) -> str:
    """Return the hex sha256 of a file (streamed in 8 MB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def resolve_weights(base_weights: str) -> Path:
    """Return the base weights path: ``$ALPHAGENOME_WEIGHTS`` if set, else ``base_weights``."""
    path = os.environ.get("ALPHAGENOME_WEIGHTS") or base_weights
    return Path(os.path.expandvars(os.path.expanduser(path)))


class SameLoCon(nn.Module):
    """Low-rank conv branch in parallel with a frozen ``Conv1d``, with ``'same'`` padding.

    ``y = base(x) + (alpha / rank) * up(down(pad(x)))`` with ``down = Conv1d(C_in, rank, k)``
    and ``up = Conv1d(rank, C_out, 1)`` (no biases; ``up`` zero-initialized, so the wrapped
    layer starts as the identity on ``base``). Padding is ``(k - 1) // 2`` left and the
    rest right, as AG's ``StandardizedConv1d`` pads its input (the port's ``Locon`` copies
    that layer's ``padding=0`` and returns ``S - k + 1`` positions). ``k = 1`` is LoRA.

    Parameters
    ----------
    base : nn.Conv1d
        The frozen layer (stride 1, dilation 1, groups 1).
    rank : int
        Adapter rank.
    alpha : float
        Scale numerator.
    """

    def __init__(self, base: nn.Conv1d, rank: int, alpha: float):
        super().__init__()
        if base.stride != (1,) or base.dilation != (1,) or base.groups != 1:
            raise ValueError("SameLoCon supports stride 1, dilation 1, groups 1 only")
        k = int(base.kernel_size[0])
        self.base = base
        self.pad = ((k - 1) // 2, k - 1 - (k - 1) // 2)
        self.down = nn.Conv1d(base.in_channels, rank, k, bias=False)
        self.up = nn.Conv1d(rank, base.out_channels, 1, bias=False)
        self.scale = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, self.pad) if self.pad != (0, 0) else x
        return self.base(x) + self.up(self.down(h)) * self.scale


@dataclass
class AlphaGenomeConfig:
    """AlphaGenome-adapter configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    base_weights : str
        Path to ``model_all_folds.safetensors``; ``$ALPHAGENOME_WEIGHTS`` overrides it.
    base_sha256 : str, default ""
        Expected sha256 of the weights file; ``""`` skips the check.
    sequence_length : int, default 16384
        Model input length ``S`` (``S % 2048 == 0``).
    flank : int, default 4096
        Context per side; output ``W = S - 2 * flank``. Exposed as ``flanking_size``.
    mode : {"head", "dec", "tower", "full"}, default "head"
        Fine-tuning arm (see the module docstring).
    rank : int, default 8
        Adapter rank (``dec`` / ``tower``).
    alpha : int, default 16
        Adapter scale numerator (scale = ``alpha / rank``).
    compute : {"bf16", "fp32"}, default "bf16"
        Trunk precision (see the module docstring).
    grad_ckpt : bool, default False
        Gradient checkpointing of the tower blocks and decoder up-blocks.
    organism_index : int, default 0
        AG organism (0 = human); also selects the head slice.
    """

    base_weights: str = DEFAULT_WEIGHTS
    base_sha256: str = ""
    sequence_length: int = 16384
    flank: int = 4096
    mode: str = "head"
    rank: int = 8
    alpha: int = 16
    compute: str = "bf16"
    grad_ckpt: bool = False
    organism_index: int = 0


@dataclass
class AlphaGenomeOutput:
    """Forward output, mirroring :class:`loris_core.models.spliceai.SpliceAIOutput`."""

    logits: torch.Tensor
    logits5: torch.Tensor | None = None


def _load_base(config: AlphaGenomeConfig) -> nn.Module:
    """Load the frozen AG base on CPU (lazy port import; sha256-checked when configured)."""
    try:
        from alphagenome_pytorch import AlphaGenome
        from alphagenome_pytorch.config import DtypePolicy
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise ImportError("AlphaGenomeForSpliceSite needs the `alphagenome_pytorch` port "
                          "(randi/lab0 `alphagenome` / `torch` envs)") from exc
    path = resolve_weights(config.base_weights)
    if not path.exists():
        raise FileNotFoundError(f"AlphaGenome weights not found: {path} (set $ALPHAGENOME_WEIGHTS)")
    if config.base_sha256:
        digest = sha256_file(path)
        if digest != config.base_sha256:
            raise ValueError(f"AlphaGenome weights sha256 mismatch for {path}: "
                             f"{digest} != expected {config.base_sha256}")
    policy = DtypePolicy.mixed_precision() if config.compute == "bf16" else DtypePolicy.full_float32()
    return AlphaGenome.from_pretrained(str(path), dtype_policy=policy)


class AlphaGenomeForSpliceSite(nn.Module):
    """AlphaGenome splice-site classifier: ``(B, 4, S)`` one-hot -> ``(B, W, 3)`` logits.

    Wraps an ``alphagenome_pytorch.AlphaGenome`` (``self.ag``, frozen except under ``full``)
    plus the arm's adapters and an own fp32 head (``self.head``). See the module docstring.
    """

    def __init__(self, config: AlphaGenomeConfig):
        super().__init__()
        if config.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {config.mode!r}")
        if config.compute not in ("bf16", "fp32"):
            raise ValueError(f"compute must be bf16 or fp32, got {config.compute!r}")
        if config.sequence_length % 2048 or not 0 < 2 * config.flank < config.sequence_length:
            raise ValueError(f"need S % 2048 == 0 and 0 < 2 * flank < S "
                             f"(S={config.sequence_length}, flank={config.flank})")
        self.config = config
        self.flanking_size = int(config.flank)

        ag = _load_base(config)
        ag.requires_grad_(False)
        ag.tower.gradient_checkpointing = bool(config.grad_ckpt)
        ag.decoder.gradient_checkpointing = bool(config.grad_ckpt)
        self.ag = ag

        src = ag.splice_sites_classification_head.conv          # MultiOrganismConv1d (2, 5, 1536)
        self.head = nn.Conv1d(src.in_channels, src.out_channels, 1)
        with torch.no_grad():
            self.head.weight.copy_(src.weight[config.organism_index].float().unsqueeze(-1))
            self.head.bias.copy_(src.bias[config.organism_index].float())

        if config.mode == "tower":
            from alphagenome_pytorch.extensions.finetuning.adapters import LoRA, apply_lora
            apply_lora(ag.tower, list(TOWER_LORA_TARGETS), rank=config.rank, alpha=config.alpha)
            n = sum(isinstance(m, LoRA) for m in ag.tower.modules())
            if n != N_TOWER_LORA:
                raise RuntimeError(f"tower LoRA wrapped {n} Linears, expected {N_TOWER_LORA}")
        elif config.mode == "dec":
            for block in ag.decoder.up_blocks:
                for name in ("conv_in", "pointwise", "conv_out"):
                    conv_block = getattr(block, name)
                    conv_block.conv = SameLoCon(conv_block.conv, config.rank, config.alpha)
            ag.embedder_1bp.project_in = SameLoCon(ag.embedder_1bp.project_in, config.rank, config.alpha)
            n = sum(isinstance(m, SameLoCon) for m in ag.modules())
            if n != N_DEC_LOCON:
                raise RuntimeError(f"decoder LoCon wrapped {n} convs, expected {N_DEC_LOCON}")
        elif config.mode == "full":
            for name in FULL_MODULES:
                getattr(ag, name).requires_grad_(True)
            n = sum(p.numel() for p in self.parameters() if p.requires_grad)
            if n != N_FULL_TRAINABLE:
                raise RuntimeError(f"full arm has {n} trainable params, expected {N_FULL_TRAINABLE}")

        #: the delta = every trainable tensor at construction (adapters / 1-bp path + head)
        self._delta_keys = tuple(n for n, p in self.named_parameters() if p.requires_grad)
        self.train()

    def train(self, mode: bool = True) -> "AlphaGenomeForSpliceSite":
        """Set train/eval mode, but always keep the AG base in eval mode (guard)."""
        super().train(mode)
        self.ag.eval()
        return self

    def forward(self, x: torch.Tensor) -> AlphaGenomeOutput:
        S, flank = self.config.sequence_length, self.config.flank
        if x.shape[-1] != S:
            raise ValueError(f"input length {x.shape[-1]} != sequence_length {S}")
        org = torch.full((x.shape[0],), self.config.organism_index, dtype=torch.long, device=x.device)
        bf16 = self.config.compute == "bf16"
        # own autocast: bf16 for the mixed policy, off for fp32; overrides any caller autocast
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=bf16):
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.config.mode != "head"):
                emb = self.ag.encode(x.float().transpose(1, 2), org, resolutions=(1,),
                                     channels_last=False)["embeddings_1bp"]   # (B, 1536, S)
        emb = emb[:, :, flank:S - flank]
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits5 = self.head(emb.float()).transpose(1, 2)                 # (B, W, 5) fp32
        none = torch.logsumexp(logits5[..., [AG_NOT, AG_DONOR_MINUS, AG_ACCEPTOR_MINUS]], dim=-1)
        logits = torch.stack([none, logits5[..., AG_DONOR_PLUS], logits5[..., AG_ACCEPTOR_PLUS]], dim=-1)
        return AlphaGenomeOutput(logits=logits, logits5=logits5)

    # ---- delta state dict ----------------------------------------------------
    def num_trainable(self) -> int:
        """Number of trainable (delta) parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_dict(self, *args: Any, destination: dict | None = None, prefix: str = "",
                   keep_vars: bool = False) -> dict[str, torch.Tensor]:
        """Return only the delta (trainable) tensors -- see the module docstring."""
        full = super().state_dict(prefix=prefix, keep_vars=keep_vars)
        keep = set(self._delta_keys)
        out = OrderedDict((k, v) for k, v in full.items() if k[len(prefix):] in keep)
        if destination is not None:
            destination.update(out)
            return destination
        return out

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        """Load a delta state dict; with ``strict`` its keys must equal the delta key set."""
        keys, expected = set(state_dict), set(self._delta_keys)
        if not keys <= expected or (strict and keys != expected):
            raise RuntimeError(f"delta state_dict mismatch: missing {sorted(expected - keys)[:5]}, "
                               f"unexpected {sorted(keys - expected)[:5]}")
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        return result._replace(missing_keys=[k for k in expected if k not in keys])

    # ---- checkpoint glue (used by loris_core.train.checkpoint) -------------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "AlphaGenomeForSpliceSite":
        """Rebuild a model (reloads and sha-checks the base) from a flat config dict."""
        return cls(AlphaGenomeConfig(**config_kwargs))
