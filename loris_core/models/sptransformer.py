#!/usr/bin/env python3
r"""SpliceTransformer (SpT) splice-site adapter, fine-tunable (csp026).

Makes the published SpliceTransformer (You et al., Nat. Commun. 2024) look like every
other loris_core splice model -- a plain :class:`torch.nn.Module` whose ``forward`` takes a
one-hot ``(B, 4, L)`` tensor and returns ``.logits`` of shape ``(B, W, 3)`` -- so the
shared trainer (:mod:`loris_core.train.finetune`), evaluator
(``analysis/**/predict_to_npz.py``) and checkpoint I/O (:mod:`loris_core.train.checkpoint`)
all work unchanged.

Vendored code
-------------
``ResBlock``, ``SpEncoder_L``, ``SpEncoder2_L``, ``AttnBlock`` and ``SpTransformer`` are
copied from ``model/model.py`` of https://github.com/ShenLab-Genomics/SpliceTransformer
at commit ``b67a51d`` (Apache License 2.0). Module names and parameter layout are kept,
so the published ``SpTransformer_pytorch.ckpt`` state dict loads strictly. Changes:

* ``SpTransformer.load_pretrain`` loses its ``training`` branch (hard-coded cluster
  paths); it only builds the two encoders.
* The encoder ``torch.no_grad()`` in ``SpTransformer.forward`` becomes
  ``torch.set_grad_enabled(not freeze_encoder and torch.is_grad_enabled())`` so the
  encoders can be unfrozen (the ``full`` arm).
* ``SpEncoder2_L.forward``'s non-feature head path is dropped: it referenced undefined
  ``conv_last0`` / ``conv_last1`` and is never called (``SpTransformer`` only uses
  ``feature=True``).

Input / output contract (matches :class:`loris_core.models.spliceai.SpliceAI`)
---------------------------------------------------------------------------
input  ``(B, 4, L)``  one-hot ACGT (all-zero column = N; same as SpT's ``IN_MAP``),
       ``L = W + 2 * context_len``.
output ``.logits``       ``(B, W, 3)`` raw logits, class order ``{0: none, 1: donor,
       2: acceptor}`` (SpT's native ``{none, acceptor, donor}`` permuted by ``[0, 2, 1]``).
       ``.usage_logits`` ``(B, W, tissue_num)`` raw tissue-usage head (not trained here).

Native geometry: SpT trained on ``W = 1000`` label blocks with ``context_len = 4000`` nt
per side (``L = 9000``). The attention block uses absolute (axial) position embeddings
over a fixed ``max_seq_len = 8192`` crop of the middle of the encoder features.

Frozen encoders and BatchNorm
-----------------------------
The two CNN encoders (10.6M params) were frozen in the published final stage. With
``freeze_encoder=True`` they run without autograd and get ``requires_grad=False``.
In **both** settings :meth:`SpliceTransformerForSpliceSite.train` keeps the encoders in
eval mode, so their BatchNorm layers use the pretrained running stats: train-mode BN
would otherwise update ``running_mean/var`` even under ``no_grad``, and results would
depend on the micro-batch size. The encoders hold no dropout, so eval mode only affects
BatchNorm.

LoRA arm (csp045)
-----------------
``lora_rank > 0`` (needs ``freeze_encoder=True``) freezes all of ``net`` and wraps the
Sinkhorn transformer's ``to_q`` / ``to_kv`` / ``to_out`` / ``w1`` / ``w2`` Linears (5 per
layer, 40 at the default depth 8) in :class:`LoRALinear`; trainable = the LoRA ``A`` / ``B``
matrices + the splice head (279,299 at rank 8 on the default architecture). ``B`` starts at
zero, so the arm starts at the base logits. Checkpoints keep the full state dict, with the
wrapped weights under ``<name>.base.*``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: SpT splice head is ``{none, acceptor, donor}``; this reorders it to ``{none, donor, acceptor}``.
SPT_TO_LORIS_CORE = [0, 2, 1]
#: Sinkhorn-transformer Linears wrapped by the LoRA arm (attention q / kv / out, MLP w1 / w2).
LORA_TARGETS = ("to_q", "to_kv", "to_out", "w1", "w2")


class LoRALinear(nn.Module):
    """Low-rank update in parallel with a frozen ``nn.Linear`` (Hu et al. 2021).

    ``y = base(x) + (alpha / rank) * x A^T B^T`` with ``A`` (rank x in) Kaiming-uniform and
    ``B`` (out x rank) zero-initialized, so the wrapped layer starts as ``base``.

    Parameters
    ----------
    base : nn.Linear
        The frozen layer.
    rank : int
        Adapter rank.
    alpha : float
        Scale numerator.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


# ---------------------------------------------------------------------------
# Vendored from SpliceTransformer model/model.py (commit b67a51d, Apache-2.0)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):

    def __init__(self, L, W, AR, pad=True):
        super(ResBlock, self).__init__()
        self.bn1 = nn.BatchNorm1d(L)
        s = 1
        # padding calculation:
        # https://discuss.pytorch.org/t/how-to-keep-the-shape-of-input-and-output-same-when-dilation-conv/14338/2
        if pad:
            padding = int(1 / 2 * (1 - L + AR * (W - 1) - s + L * s))
        else:
            padding = 0
        self.conv1 = nn.Conv1d(L, L, W, dilation=AR, padding=padding)
        self.bn2 = nn.BatchNorm1d(L)
        self.conv2 = nn.Conv1d(L, L, W, dilation=AR, padding=padding)

    def forward(self, x):
        out = self.bn1(x)
        out = torch.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = torch.relu(out)
        out = self.conv2(out)
        out = out + x
        return out


class AttnBlock(nn.Module):
    def __init__(self, dim=256, depth=6, causal=False, max_seq_len=8192, reversible=False) -> None:
        super().__init__()
        from axial_positional_embedding import AxialPositionalEmbedding  # lazy: optional deps
        from sinkhorn_transformer import SinkhornTransformer

        bucket_size = 64
        axial_position_shape = ((max_seq_len // bucket_size), bucket_size)
        self.pos_emb = AxialPositionalEmbedding(dim, axial_position_shape)
        self.attn = SinkhornTransformer(
            dim, depth,
            heads=8,
            n_local_attn_heads=2,
            max_seq_len=max_seq_len,
            attn_layer_dropout=0.1,
            layer_dropout=0.1,
            ff_dropout=0.1,
            ff_chunks=10, causal=causal, reversible=reversible, non_permutative=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = torch.transpose(x, 1, 2).contiguous()
        x = x + self.pos_emb(x)
        x = self.attn(x)
        x = self.norm(x)
        x = torch.transpose(x, 1, 2).contiguous()
        return x


class SpEncoder_L(nn.Module):
    def __init__(self, L, tissue_cnt=15, context_len=4000):
        super(SpEncoder_L, self).__init__()
        self.W = np.asarray([11, 11, 11, 11, 11, 11, 11, 11,
                             21, 21, 21, 21, 21, 21, 21, 21])
        self.AR = np.asarray([1, 1, 1, 1, 4, 4, 4, 4,
                              10, 10, 10, 10, 20, 20, 20, 20])
        self.n_chans = L
        self.conv1 = nn.Conv1d(4, L, 1)
        self.skip = nn.Conv1d(L, L, 1)
        self.resblocks, self.convs = nn.ModuleList(), nn.ModuleList()
        for i in range(len(self.W)):
            self.resblocks.append(ResBlock(L, self.W[i], self.AR[i]))
            if (((i + 1) % 4 == 0) or ((i + 1) == len(self.W))):
                self.convs.append(nn.Conv1d(L, L, 1))
        self.splice_output = nn.Conv1d(L, 3, 1)
        self.tissue_output = nn.Conv1d(L, tissue_cnt, 1)
        self.context_len = context_len

    def forward(self, x, feature=False):
        x = x[:, 0:4, :]
        conv = self.conv1(x)
        skip = self.skip(conv)
        j = 0
        for i in range(len(self.W)):
            conv = self.resblocks[i](conv)  # important
            if (((i + 1) % 4 == 0) or ((i + 1) == len(self.W))):
                dense = self.convs[j](conv)
                j += 1
                skip = skip + dense
        if feature:
            return skip
        skip = F.pad(skip, (-self.context_len, -self.context_len))
        out_splice = self.splice_output(skip)
        out_usage = self.tissue_output(skip)
        return torch.concat([out_splice, out_usage], dim=1)


class SpEncoder2_L(nn.Module):
    def __init__(self, L, tissue_cnt=4, context_len=4000):
        super(SpEncoder2_L, self).__init__()
        # convolution window size in residual units
        self.W = np.asarray([11, 11, 11, 11, 11, 11, 11, 11,
                             21, 21, 21, 21, 21, 21, 21, 21])
        # atrous rate in residual units
        self.AR = np.asarray([1, 1, 1, 1, 4, 4, 4, 4,
                              10, 10, 10, 10, 20, 20, 20, 20])
        self.n_chans = L
        self.conv1 = nn.Conv1d(4, L, 1)
        self.skip = nn.Conv1d(L, L, 1)
        self.resblocks, self.convs = nn.ModuleList(), nn.ModuleList()
        for i in range(len(self.W)):
            self.resblocks.append(ResBlock(L, self.W[i], self.AR[i]))
            if (((i + 1) % 4 == 0) or ((i + 1) == len(self.W))):
                self.convs.append(nn.Conv1d(L, L, 1))
        self.context_len = context_len

    def forward(self, x, feature=True):
        # upstream's feature=False branch is dropped (undefined conv_last0/1; never used)
        x = x[:, 0:4, :]
        conv = self.conv1(x)
        skip = self.skip(conv)
        j = 0
        for i in range(len(self.W)):
            conv = self.resblocks[i](conv)  # important
            if (((i + 1) % 4 == 0) or ((i + 1) == len(self.W))):
                dense = self.convs[j](conv)
                j += 1
                skip = skip + dense
        return skip


class SpTransformer(nn.Module):
    def __init__(self, dim=32, context_len=4000, tissue_num=15, max_seq_len=8192, attn_depth=6,
                 freeze_encoder=True) -> None:
        super().__init__()
        self.context_len = context_len
        self.encoderL = 128 + 64
        self.tissue_num = tissue_num
        self.freeze_encoder = freeze_encoder
        self.encoder = self.load_pretrain()
        self.conv1 = nn.Sequential(
            nn.Conv1d(4, dim, 1),
            nn.Conv1d(dim, dim, 1),
        )
        self.conv2 = nn.Conv1d(dim+self.encoderL, dim*2, 1)
        #
        self.max_seq_len = max_seq_len
        self.attn = AttnBlock(
            dim*2, depth=attn_depth, max_seq_len=self.max_seq_len)
        self.splice = nn.Conv1d(dim*2, 3, 1)
        self.usage = nn.Conv1d(dim*2, tissue_num, 1)

    def load_pretrain(self):
        model1 = SpEncoder_L(128, tissue_cnt=self.tissue_num,
                             context_len=self.context_len)
        model2 = SpEncoder2_L(64, tissue_cnt=self.tissue_num,
                              context_len=self.context_len)
        return nn.ModuleList([model1, model2])

    def forward(self, x):
        target_output_len = x.size(2) - 2 * self.context_len
        target_mid_len = self.max_seq_len
        odd_fix = x.size(2) & 1
        #
        with torch.set_grad_enabled(not self.freeze_encoder and torch.is_grad_enabled()):
            feat1 = [self.encoder[i](x, feature=True) for i in [0, 1]]
        feat1 = torch.concat(feat1, dim=1)
        #
        feat2 = self.conv1(x)
        # clip 1
        seq_len = x.size(2)
        feat1 = F.pad(feat1, (-(seq_len-target_mid_len) //
                      2, -(seq_len-target_mid_len)//2+odd_fix))
        feat2 = F.pad(feat2, (-(seq_len-target_mid_len) //
                      2, -(seq_len-target_mid_len)//2+odd_fix))
        #
        emb = torch.concat([feat1, feat2], dim=1)
        emb = self.conv2(emb)
        attn = self.attn(emb)

        splice_out = self.splice(attn)
        usage_out = self.usage(attn)

        out = torch.concat([splice_out, usage_out], dim=1)

        seq_len = out.size(2)
        out = F.pad(out, (-(seq_len-target_output_len) //
                    2+odd_fix, -(seq_len-target_output_len)//2))
        return out
# ---------------------------------------------------------------------------
# end of vendored code
# ---------------------------------------------------------------------------


@dataclass
class SpliceTransformerConfig:
    """SpliceTransformer-adapter configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    dim : int, default 128
        Width of the raw-sequence branch; attention runs at ``2 * dim``.
    context_len : int, default 4000
        Context nt per side; the output covers ``W = L - 2 * context_len``. Exposed as
        the model's ``flanking_size``.
    tissue_num : int, default 15
        Tissue-usage channels of the (untrained-here) usage head.
    max_seq_len : int, default 8192
        Width of the middle crop fed to the Sinkhorn attention (fixed by the axial
        position embedding).
    attn_depth : int, default 8
        Sinkhorn transformer depth.
    freeze_encoder : bool, default True
        Run the two CNN encoders without autograd and with ``requires_grad=False``
        (the published recipe). ``False`` = the ``full`` arm.
    lora_rank : int, default 0
        ``> 0`` = the ``lora`` arm (see the module docstring); ``0`` = off.
    lora_alpha : float, default 16.0
        LoRA scale numerator (scale = ``lora_alpha / lora_rank``).
    """

    dim: int = 128
    context_len: int = 4000
    tissue_num: int = 15
    max_seq_len: int = 8192
    attn_depth: int = 8
    freeze_encoder: bool = True
    lora_rank: int = 0
    lora_alpha: float = 16.0


@dataclass
class SpliceTransformerOutput:
    """Forward output, mirroring :class:`loris_core.models.spliceai.SpliceAIOutput`."""

    logits: torch.Tensor
    usage_logits: torch.Tensor | None = None


class SpliceTransformerForSpliceSite(nn.Module):
    """SpliceTransformer splice-site classifier: ``(B, 4, L)`` one-hot -> ``(B, W, 3)`` logits.

    Wraps the vendored :class:`SpTransformer` (``self.net``) and adapts its channel-first,
    ``{none, acceptor, donor}`` output to the channel-last ``{none, donor, acceptor}``
    contract of the other loris_core splice models. See the module docstring.
    """

    def __init__(self, config: SpliceTransformerConfig):
        super().__init__()
        self.config = config
        self.flanking_size = int(config.context_len)
        self.net = SpTransformer(
            config.dim, context_len=config.context_len, tissue_num=config.tissue_num,
            max_seq_len=config.max_seq_len, attn_depth=config.attn_depth,
            freeze_encoder=config.freeze_encoder,
        )
        if config.freeze_encoder:
            self.net.encoder.requires_grad_(False)
        if config.lora_rank > 0:
            self._apply_lora()
        self.train()  # a fresh module is all-train; put the encoder BN in eval right away

    def _apply_lora(self) -> None:
        """Freeze ``net``, wrap the :data:`LORA_TARGETS` Linears, keep the splice head trainable."""
        cfg = self.config
        if not cfg.freeze_encoder:
            raise ValueError("the LoRA arm needs freeze_encoder=True")
        self.net.requires_grad_(False)
        tower = self.net.attn.attn                                  # SinkhornTransformer
        targets = [name for name, m in tower.named_modules()
                   if isinstance(m, nn.Linear) and name.rsplit(".", 1)[-1] in LORA_TARGETS]
        if len(targets) != len(LORA_TARGETS) * cfg.attn_depth:
            raise RuntimeError(f"LoRA found {len(targets)} target Linears, "
                               f"expected {len(LORA_TARGETS) * cfg.attn_depth}")
        for name in targets:
            parent, _, child = name.rpartition(".")
            owner = tower.get_submodule(parent)
            setattr(owner, child, LoRALinear(getattr(owner, child), cfg.lora_rank, cfg.lora_alpha))
        self.net.splice.requires_grad_(True)

    def train(self, mode: bool = True) -> "SpliceTransformerForSpliceSite":
        """Set train/eval mode, but always keep the encoders (BatchNorm) in eval mode."""
        super().train(mode)
        self.net.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> SpliceTransformerOutput:
        # SpT must run fp32: sinkhorn-transformer's differentiable_topk breaks under
        # autocast, so any caller autocast is switched off here (no-op for fp32 callers).
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.net(x.float())                              # (B, 3 + tissue_num, W)
        logits = out[:, SPT_TO_LORIS_CORE].transpose(1, 2)           # (B, W, 3) none/donor/acceptor
        usage = out[:, 3:].transpose(1, 2)                         # (B, W, tissue_num)
        return SpliceTransformerOutput(logits=logits.contiguous(), usage_logits=usage.contiguous())

    # ---- checkpoint glue (used by loris_core.train.checkpoint) -------------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "SpliceTransformerForSpliceSite":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(SpliceTransformerConfig(**config_kwargs))

    @classmethod
    def from_pretrained_base(
        cls,
        ckpt: str | Path,
        freeze_encoder: bool = True,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
    ) -> "SpliceTransformerForSpliceSite":
        """Build the published SpliceTransformer from ``SpTransformer_pytorch.ckpt``.

        Renames the axial position-embedding keys (the checkpoint stores
        ``attn.pos_emb.weights_N``; the installed ``axial-positional-embedding`` registers
        ``attn.pos_emb.weights.N``) and loads strictly into the default architecture.
        With ``lora_rank > 0`` the LoRA adapters are added after the strict load.

        Parameters
        ----------
        ckpt : str or Path
            Published checkpoint (a dict with a ``state_dict`` key, or a bare state dict).
        freeze_encoder : bool, default True
            Freeze the two CNN encoders (see :class:`SpliceTransformerConfig`).
        lora_rank : int, default 0
            ``> 0`` = the LoRA arm (needs ``freeze_encoder=True``).
        lora_alpha : float, default 16.0
            LoRA scale numerator.

        Returns
        -------
        SpliceTransformerForSpliceSite
            The model in train mode (encoders in eval mode).
        """
        payload = torch.load(Path(ckpt).expanduser(), map_location="cpu", weights_only=False)
        state = payload["state_dict"] if "state_dict" in payload else payload
        state = {re.sub(r"\.weights_(\d+)$", r".weights.\1", k): v for k, v in state.items()}
        model = cls(SpliceTransformerConfig(freeze_encoder=freeze_encoder))
        model.net.load_state_dict(state, strict=True)
        if lora_rank > 0:
            model.config = replace(model.config, lora_rank=lora_rank, lora_alpha=lora_alpha)
            model._apply_lora()
        return model
