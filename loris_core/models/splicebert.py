#!/usr/bin/env python3
r"""SpliceBERT token-classification adapter (the one bridge for csp002).

Makes a HuggingFace SpliceBERT (`BertForTokenClassification`) look like every other
loris_core splice model -- a plain :class:`torch.nn.Module` whose ``forward`` takes a
one-hot ``(B, 4, L)`` tensor and returns ``.logits`` of shape ``(B, W, 3)`` -- so the
shared trainer (:mod:`loris_core.train.finetune`), evaluator
(``analysis/**/predict_to_npz.py``) and checkpoint I/O
(:mod:`loris_core.train.checkpoint`) all work unchanged.

Input / output contract (matches :class:`loris_core.models.spliceai.SpliceAI`)
---------------------------------------------------------------------------
input  ``(B, 4, L)``  one-hot ACGT, ``L = window + 2 * flanking_size``
output ``(B, W, 3)``  logits over the central window ``W = L - 2 * flanking_size``,
       class order ``{0: none, 1: donor, 2: acceptor}`` (the loris_core convention,
       matching the eval skill's ``--donor-index 1 --acceptor-index 2``).

One-hot -> token-id decode (inside :meth:`forward`)
---------------------------------------------------
The dataset emits one-hot columns from ``ONEHOT_NP = [zeros; eye(4)]`` (channel order
A/C/G/T), so a channel ``argmax`` gives ``0/1/2/3`` for ``A/C/G/T`` and an *all-zero*
column marks ``N``. SpliceBERT's vocab is ``[PAD]0 [UNK]1 [CLS]2 [SEP]3 [MASK]4 N5 A6
C7 G8 T9``, so ``A/C/G/T`` map to ids ``6/7/8/9`` (``argmax + 6``) and ``N`` to ``5``.
A ``[CLS]=2`` is prepended and ``[SEP]=3`` appended; after the forward the two special
positions are stripped (``logits[:, 1:-1]``) to restore 1:1 nt alignment, then the
window is cropped by ``flanking_size`` on each side.

Reload portability
-------------------
:class:`SpliceBERTConfig` stores the full HF config as a plain dict (``hf_config``), so
:meth:`from_config` rebuilds the architecture with ``BertConfig(**hf_config)`` and never
reads the original base-model directory -- checkpoints are self-contained and portable
to the cluster. ``transformers`` is imported lazily (only when a model is actually
constructed) so ``import loris_core.models`` stays dependency-light.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

#: SpliceBERT vocab ids (``vocab.txt``): [PAD]0 [UNK]1 [CLS]2 [SEP]3 [MASK]4 N5 A6 C7 G8 T9.
CLS_ID = 2
SEP_ID = 3
N_ID = 5
#: one-hot channel argmax (A/C/G/T = 0/1/2/3) + this offset -> A/C/G/T ids 6/7/8/9.
BASE_OFFSET = 6


@dataclass
class SpliceBERTConfig:
    """SpliceBERT-adapter configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    hf_config : dict
        The wrapped HuggingFace ``BertConfig.to_dict()`` (architecture + ``num_labels``).
        Stored verbatim so :meth:`SpliceBERTForSpliceSite.from_config` can rebuild with
        ``BertConfig(**hf_config)`` without touching the original model directory.
    num_classes : int, default 3
        Output classes (none / donor / acceptor). Redundant with ``hf_config`` but kept
        explicit so the checkpoint records the training convention.
    flanking_size : int, default 0
        Context nt per side; the per-nt logits are cropped by this many positions on each
        end so the head only scores the central window ``W = L - 2 * flanking_size``.
    base_model_path : str, default ""
        Provenance only -- the base-model dir the weights came from (not read on reload).
    """

    hf_config: dict[str, Any] = field(default_factory=dict)
    num_classes: int = 3
    flanking_size: int = 0
    base_model_path: str = ""


@dataclass
class SpliceBERTOutput:
    """Lightweight forward output, mirroring :class:`loris_core.models.spliceai.SpliceAIOutput`."""

    logits: torch.Tensor
    last_hidden_state: torch.Tensor | None = None


class SpliceBERTForSpliceSite(nn.Module):
    """SpliceBERT splice-site token classifier: ``(B, 4, L)`` one-hot -> ``(B, W, 3)`` logits.

    Wraps a HuggingFace ``BertForTokenClassification`` (``self.bert``) and adapts its
    token-id interface to the one-hot / channel-last-logits contract shared by the other
    loris_core splice models. See the module docstring for the decode recipe.
    """

    def __init__(self, config: SpliceBERTConfig):
        super().__init__()
        from transformers import AutoModelForTokenClassification, BertConfig

        self.config = config
        self.flanking_size = int(config.flanking_size)
        # Architecture only -- weights arrive via the state_dict on load / warm-start.
        self.bert = AutoModelForTokenClassification.from_config(BertConfig(**config.hf_config))

    def forward(self, input_ids: torch.Tensor, output_last_hidden_state: bool = False) -> SpliceBERTOutput:
        # input_ids is the one-hot (B, 4, L); the argument name mirrors SpliceAI.forward.
        onehot = input_ids
        b, _, length = onehot.shape
        codes = onehot.argmax(dim=1)                    # (B, L) in {0,1,2,3}; all-zero -> 0
        is_n = onehot.sum(dim=1) == 0                   # (B, L) True where the column is N
        ids = codes + BASE_OFFSET                       # A/C/G/T -> 6/7/8/9
        ids = ids.masked_fill(is_n, N_ID)               # N -> 5
        cls = torch.full((b, 1), CLS_ID, dtype=ids.dtype, device=ids.device)
        sep = torch.full((b, 1), SEP_ID, dtype=ids.dtype, device=ids.device)
        ids = torch.cat([cls, ids, sep], dim=1)         # (B, L+2)
        attention_mask = torch.ones_like(ids)
        out = self.bert(input_ids=ids, attention_mask=attention_mask)
        logits = out.logits[:, 1:-1]                    # strip [CLS]/[SEP] -> (B, L, 3)
        if self.flanking_size > 0:
            logits = logits[:, self.flanking_size:length - self.flanking_size]  # -> (B, W, 3)
        logits = logits.contiguous()
        return SpliceBERTOutput(
            logits=logits,
            last_hidden_state=out.hidden_states[-1] if output_last_hidden_state else None,
        )

    # ---- checkpoint glue (used by loris_core.train.checkpoint) -------------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "SpliceBERTForSpliceSite":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(SpliceBERTConfig(**config_kwargs))

    @classmethod
    def from_pretrained_base(
        cls,
        base_path: str,
        num_classes: int = 3,
        flanking_size: int = 0,
    ) -> "SpliceBERTForSpliceSite":
        """Warm-start from a pretrained SpliceBERT dir (BERT body + fresh N-class head).

        Loads ``AutoModelForTokenClassification.from_pretrained(base_path,
        num_labels=num_classes)`` -- the pretrained BERT trunk plus a randomly-initialised
        token-classification head -- and captures its ``config.to_dict()`` so the resulting
        checkpoint is fully self-describing. Seed ``torch`` before calling this if the head
        init must be reproducible (done once in ``convert_splicebert.py``).
        """
        from transformers import AutoModelForTokenClassification

        pretrained = AutoModelForTokenClassification.from_pretrained(base_path, num_labels=num_classes)
        config = SpliceBERTConfig(
            hf_config=pretrained.config.to_dict(),
            num_classes=num_classes,
            flanking_size=flanking_size,
            base_model_path=str(base_path),
        )
        model = cls(config)
        model.bert.load_state_dict(pretrained.state_dict())
        return model
