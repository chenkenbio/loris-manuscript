#!/usr/bin/env python3
r"""Minimal fine-tune loop for a vanilla ``SpliceAI`` warm-start (1 or N species).

Fine-tunes one warm-started :class:`~loris_core.models.spliceai.SpliceAI` (loaded from
a self-describing ``*.init.pt``) on one **or more** arms' splice sites -- train and
val are drawn **on-the-fly** from a tabix ``bed.gz`` (no HDF5 build; sites are sparse)
via :class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset`.

* **Single arm** (one ``--bed`` / ``--genome-h5`` pair): the original path -- best
  epoch selected by that arm's held-out **average top-1L donor/acceptor accuracy**
  (K = ``n_pos`` per class), early stopping (patience 5). Behaviour is unchanged, so
  csp001 single-BED runs (and the two-stage stage-2 human-only refit) reproduce.
* **Multiple arms** (repeat ``--bed`` / ``--genome-h5``; e.g. human + mouse lncRNA):
  ``train`` is a :class:`~torch.utils.data.ConcatDataset` over the per-arm train
  splits; each arm keeps its **own** gene-disjoint ``chr1,3,5,7,9`` test hold-out and
  1000-gene val (splits come for free per BED). Validation runs per arm and the
  early-stop objective is the **mean of per-arm objectives** (label arms with
  ``--val-name``).

Deliberately small: no adversary, no HDF5 build -- everything the SpliceAI
fine-tune matrix (and the csp009 multi-species recipe) needs and nothing else.

Two additive, default-off knobs (backward compatible; other experiments unaffected):

* **Validation-only arms** (``--val-bed`` / ``--val-genome-h5``, repeatable): the
  early-stop val set is drawn from these BEDs' ``split="val"`` genes instead of the
  train arms' own val splits, and their train split is **not** concatenated into
  training. Lets a narrow-domain fine-tune (e.g. lncRNA-only) be model-selected on a
  broader held-out distribution (e.g. combined gtex+lncRNA) -- the hyp002 recipe.
* **auPRC selector** (``--objective auprc``): the per-epoch early-stop objective
  becomes the mean exact donor/acceptor average-precision instead of mean top-1L.
* **Approximate-AP selector** (``--objective approx_ap``): selects on the mean donor/
  acceptor :func:`~loris_core.utils.metrics.approximate_ap` (fast auPRC surrogate).
* **Per-arm selection** (``--select-per-arm``, needs >= 2 val arms): instead of one
  ``best.pt`` on the mean objective, save ``best.<val_name>.pt`` at each arm's own
  best epoch plus ``best.gmean.pt`` at the best geometric mean of the per-arm
  objectives; patience resets while **any** selector improves (the hyp2 convention), or
  only while ``--patience-on NAME`` improves (e.g. ``lncrna`` = csp001's lncRNA-val stop).
* **Per-epoch checkpoints** (``--ckpt-prefix PREFIX``, needs ``--select-per-arm``):
  instead of ``best.<selector>.pt`` copies, write ONE file per improving epoch,
  ``PREFIX.<EE>.<arm1_obj>-<arm2_obj>.pt`` (see :func:`epoch_ckpt_name`); no duplicates.
* **Subset training** (``--train-num-val-genes N``, needs ``--val-bed``): val-gene holdout
  for the train arms only (e.g. 0 for a BED pre-filtered to another BED's train split).
* **Fixed epoch size** (``--samples-per-epoch N``): N windows per epoch drawn by
  concatenated random permutations, so steps/epoch match a larger reference train set.
* **SpliceAI LR schedule** (``--schedule constant_halvings``): flat LR for the first
  ``--decay-start-frac`` of the optimizer steps, then ``--n-halvings`` equal segments each
  halving it again (:func:`constant_halvings`; the original "halve every epoch after
  epoch 6" of a 10-epoch run). Default ``cosine`` (unchanged).
* **Every-epoch checkpoints** (``--save-every-epoch``, needs ``--ckpt-prefix``): write the
  ``PREFIX.<EE>.<obj1>-<obj2>.pt`` file every epoch (not only improving ones) and add a
  ``last`` selector (final epoch) to ``summary.json`` ``per_selector``.
* **Original SpliceAI data path** (``--tx-table TXT [TXT ...]``, one table per train arm
  [+ ``--shard-genes 100``, one arm only]): train windows tile whole transcripts with ``N`` /
  ignored labels outside them
  (``SpliceSiteBedDataset(tx_table=...)``; val/test untouched), and ``--shard-genes`` draws
  batches like ``train_model.py``: a random gene shard (with replacement), shuffled, split
  into ``grad_accum`` equal micro-batches per step (:class:`ShardBatchSampler`).
* **Train label mask** (``--mask-bed BED``): stranded ``chrom start end strand`` intervals
  set to ignore in the TRAIN labels (e.g. low RNA-seq coverage); fully ignored windows are
  dropped (``SpliceSiteBedDataset(mask_bed_path=...)``; val/test untouched).
* **Window-independent labels** (``--label-tile T``): train AND val label only the extent a
  ``W = T`` tiling would (``SpliceSiteBedDataset(label_tile=T)``), so a large-``W`` model
  (csp027 AlphaGenome, W = 8192) is selected on csp026's ``W = 1000`` labelled set.
* **Signal auxiliary head** (``--signal-track H5`` repeatable [+ ``--signal-bin``,
  ``--aux-weight λ``]): train/val arms become
  :class:`~loris_core.datasets.splice_bed_signal.SpliceSiteBedSignalDataset` and the model
  is wrapped in :class:`~loris_core.models.signal_aux.SignalAuxSpliceAI`; loss =
  ``CE + λ * masked MSE`` (NaN targets excluded, :func:`masked_mse`); ``--aux-weight-end``
  [+ ``--aux-decay-frac``] decays λ log-linearly to that value, then holds it
  (:func:`log_linear_decay`). Validation adds
  per-channel Pearson r / MSE (``aux_*`` keys). Every checkpoint holds the **backbone**
  (vanilla ``SpliceAI``, loadable by every eval tool); the full wrapper goes to
  ``aux/<stem>.aux.pt``.
* **Pangolin label smoothing** (``--label-smoothing EPS``): cross-entropy against soft
  targets (:class:`SmoothedSpliceCE`; Zeng & Li 2022 use EPS = 0.05) instead of one-hot.
  Logged train loss then carries an entropy floor (not comparable to EPS = 0 runs).
* **Additive model** (``--prefix-loss`` / ``--periodic-ckpt CKPT``): wrap the model in
  :class:`~loris_core.models.additive.AdditiveSpliceAI` (per-dense-skip-group logits);
  ``--periodic-ckpt`` adds a frozen stage-1
  :class:`~loris_core.models.additive.PeriodicExpert` as ``z_per``, ``--prefix-loss`` trains
  every prefix ``z_per + z_1 + .. + z_k`` (loss = sum of their CEs, equal weights; per-prefix
  CE logged per epoch). Checkpoints hold the full wrapper (its ``logits`` = the sum).

Recipe (fixed defaults; see ``--help`` to override)
---------------------------------------------------
AdamW (lr 1e-4, wd 1e-4) + cosine schedule over ``--max-epochs`` optimizer steps
(``--schedule constant_halvings`` for the SpliceAI schedule);
AMP; effective batch 64 via micro-batch + gradient accumulation; cross-entropy with
``ignore_index=-100`` over the ``(B, W, 3)`` logits.

**Validation reports top-1L accuracy by default**; ``--objective auprc`` additionally
computes the exact per-class average-precision over the val positions (an O(n log n)
sort, a few seconds/epoch) and selects on it. Full test-time auPRC/PR curves are still
the eval skill's job in the §5 pipeline.

Artifacts written to ``--out-dir``
----------------------------------
``best.pt`` (self-describing, git-ignored; ``best.<selector>.pt`` instead under
``--select-per-arm``), ``config.json`` (recipe knobs),
``summary.json`` (best objective, per-class top1L, n_true, provenance),
``epoch_checkpoints.tsv`` (per-epoch val ledger), ``train.log`` (timestamps + cmd).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

from loris_core.datasets.splice_bed import SpliceSiteBedDataset
from loris_core.datasets.splice_bed_signal import SpliceSiteBedSignalDataset
from loris_core.models.additive import AdditiveSpliceAI
from loris_core.models.signal_aux import SignalAuxSpliceAI
from loris_core.train.checkpoint import load_checkpoint, resolve_model_class, save_checkpoint
from loris_core.utils.metrics import approximate_ap, topk_accuracy

logger = logging.getLogger("loris_core.train.finetune")

#: Class indices in the vanilla SpliceAI 3-class head.
DONOR_INDEX = 1
ACCEPTOR_INDEX = 2
IGNORE_INDEX = -100


def set_seed(seed: int) -> None:
    """Seed Python / NumPy / torch RNGs for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model_from_init(init_ckpt: str, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the warm-started model from a self-describing ``*.init.pt``.

    Returns the model (on ``device``, ``train`` mode) and the checkpoint's ``meta``
    dict (init provenance -- family / member / source), threaded into ``summary``.
    """
    payload = load_checkpoint(init_ckpt, map_location="cpu")
    cls = resolve_model_class(payload["model_class"])
    model = cls.from_config(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).train(), dict(payload.get("meta", {}))


def masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the non-NaN entries of ``target`` (NaN = no data).

    Masks with ``where`` instead of boolean indexing, so there is no host-device sync;
    returns a zero that still depends on ``pred`` (so ``backward`` works) when no
    target entry is finite.
    """
    valid = ~torch.isnan(target)
    sq = torch.where(valid, pred - target.nan_to_num(0.0), 0.0).square()
    return sq.sum() / valid.sum().clamp(min=1)


class SmoothedSpliceCE(nn.Module):
    """Cross-entropy against Pangolin-style label-smoothed (none, donor, acceptor) targets.

    Pangolin (Zeng & Li 2022) trains on unspliced -> (0.95, 0.05), spliced -> (0.05, 0.95).
    In the 3-class head a ``none`` position splits its ``eps`` mass evenly between donor
    and acceptor; a donor / acceptor site puts ``eps`` on ``none`` and 0 on the other site
    class. ``IGNORE_INDEX`` positions are excluded; like :func:`masked_mse`, masks with
    ``where`` (no host-device sync). ``eps = 0`` equals
    ``nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)``.

    Parameters
    ----------
    eps : float
        Smoothing mass moved off the true class.
    """

    table: torch.Tensor

    def __init__(self, eps: float) -> None:
        super().__init__()
        table = torch.tensor([[1.0 - eps, eps / 2, eps / 2],   # none
                              [eps, 1.0 - eps, 0.0],           # donor
                              [eps, 0.0, 1.0 - eps]])          # acceptor
        self.register_buffer("table", table)

    def forward(self, logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """Mean soft-target NLL of ``logits`` ``(N, 3)`` over the non-ignored ``label`` ``(N,)``."""
        valid = label != IGNORE_INDEX
        target = self.table[torch.where(valid, label, 0)]
        nll = -(target * torch.log_softmax(logits.float(), dim=-1)).sum(-1)
        return torch.where(valid, nll, 0.0).sum() / valid.sum().clamp(min=1)


def save_run_checkpoint(path: Path, model: nn.Module, meta: dict[str, Any]) -> None:
    """Save ``model`` to ``path``; a :class:`SignalAuxSpliceAI` saves its **backbone** there.

    The full signal-aux wrapper additionally goes to ``<path.parent>/aux/<stem>.aux.pt``
    (a subdir, so ``<prefix>.*.pt`` globs only see the vanilla backbones).
    """
    if isinstance(model, SignalAuxSpliceAI):
        save_checkpoint(path.parent / "aux" / f"{path.stem}.aux.pt", model, meta=meta)
        model = model.backbone
    save_checkpoint(path, model, meta=meta)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    objective: str = "top1l",
    signal_names: list[str] | None = None,
) -> dict[str, float]:
    """Compute per-class donor/acceptor validation metrics over the whole val split.

    Flattens every non-ignore window position and ranks by the per-class softmax
    probability. **Always** reports top-1L (K = ``n_pos``) for donor (class 1) and
    acceptor (class 2). The early-stop ``objective`` is one of:

    * ``"top1l"`` (default, unchanged) -- ``0.5 * (donor_top1L + acceptor_top1L)``.
    * ``"auprc"`` -- ``0.5 * (AP_donor + AP_acceptor)`` using exact
      :func:`sklearn.metrics.average_precision_score` over the **same** score/label
      arrays already assembled here (only the summary statistic differs). This is the
      forgetting-aware selector used when fine-tuning on a narrow domain but validating
      for broad splice-site quality (hyp002); it also records ``donor_ap``/``acceptor_ap``.
    * ``"approx_ap"`` -- ``0.5 * (donor_aap + acceptor_aap)`` using
      :func:`~loris_core.utils.metrics.approximate_ap` (O(N) auPRC surrogate).

    ``donor_aap`` / ``acceptor_aap`` and ``n_positions`` are always reported.

    A model with a signal head (:class:`SignalAuxSpliceAI`, loader items
    ``(seq, label, signal, index)``) also reports, over the non-NaN targets, ``aux_mse``
    (pooled over channels), per-channel Pearson ``aux_r_<name>`` (``signal_names``,
    default ``"0", "1", ...``) and their mean ``aux_r_mean``.
    """
    model.eval()
    labels_all: list[np.ndarray] = []
    donor_all: list[np.ndarray] = []
    acceptor_all: list[np.ndarray] = []
    sums: torch.Tensor | None = None              # (6, C) masked n, Σp, Σt, Σp², Σt², Σpt
    for seq, label, *rest in loader:
        seq = seq.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(seq)
        logits = out.logits                       # (B, W, 3)
        pred = getattr(out, "signal_pred", None)  # (B, C, W // bin) or None
        if pred is not None:
            t = rest[0].to(device, non_blocking=True).double().transpose(0, 1).flatten(1)
            p = pred.double().transpose(0, 1).flatten(1)          # (C, B * W // bin)
            valid = ~torch.isnan(t)
            t, p = t.nan_to_num(0.0), p * valid
            batch = torch.stack([valid.sum(1).double(), p.sum(1), t.sum(1),
                                 (p * p).sum(1), (t * t).sum(1), (p * t).sum(1)])
            sums = batch if sums is None else sums + batch
        probs = torch.softmax(logits.float(), dim=-1)
        label = label.reshape(-1)                 # (B*W,)
        keep = label != IGNORE_INDEX
        probs = probs.reshape(-1, probs.shape[-1])[keep.to(device)]
        labels_all.append(label[keep].numpy().astype(np.int8))
        donor_all.append(probs[:, DONOR_INDEX].float().cpu().numpy().astype(np.float32))
        acceptor_all.append(probs[:, ACCEPTOR_INDEX].float().cpu().numpy().astype(np.float32))
    labels = np.concatenate(labels_all)
    donor_scores = np.concatenate(donor_all)
    acceptor_scores = np.concatenate(acceptor_all)
    donor_pos = (labels == DONOR_INDEX).astype(int)
    acceptor_pos = (labels == ACCEPTOR_INDEX).astype(int)
    donor_top1l = topk_accuracy(donor_pos, donor_scores)[1.0]
    acceptor_top1l = topk_accuracy(acceptor_pos, acceptor_scores)[1.0]
    model.train()
    result = {
        "donor_top1L": float(donor_top1l),
        "acceptor_top1L": float(acceptor_top1l),
        "n_true_donor": int(donor_pos.sum()),
        "n_true_acceptor": int(acceptor_pos.sum()),
        "n_positions": int(labels.size),
        "donor_aap": approximate_ap(donor_pos, donor_scores),
        "acceptor_aap": approximate_ap(acceptor_pos, acceptor_scores),
    }
    if objective == "auprc":
        from sklearn.metrics import average_precision_score  # lazy: top1l path stays sklearn-free
        donor_ap = float(average_precision_score(donor_pos, donor_scores))
        acceptor_ap = float(average_precision_score(acceptor_pos, acceptor_scores))
        result["donor_ap"] = donor_ap
        result["acceptor_ap"] = acceptor_ap
        result["objective"] = 0.5 * (donor_ap + acceptor_ap)
    elif objective == "approx_ap":
        result["objective"] = 0.5 * (result["donor_aap"] + result["acceptor_aap"])
    else:
        result["objective"] = 0.5 * (float(donor_top1l) + float(acceptor_top1l))
    if sums is not None:
        n, sp, st, spp, stt, spt = sums.cpu().numpy()
        # MSE = Σ(p - t)² / n, pooled over channels; Pearson r per channel from the same sums
        result["aux_mse"] = float((spp - 2 * spt + stt).sum() / max(1.0, n.sum()))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (n * spt - sp * st) / np.sqrt((n * spp - sp ** 2) * (n * stt - st ** 2))
        names = signal_names or [str(c) for c in range(len(r))]
        for name, rc in zip(names, r):
            result[f"aux_r_{name}"] = float(rc)
        result["aux_r_mean"] = float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")
    return result


def validate_arms(
    model: nn.Module,
    val_loaders: list[DataLoader],
    val_names: list[str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    objective: str = "top1l",
    signal_names: list[str] | None = None,
) -> tuple[float, dict[str, dict[str, float]]]:
    """Validate each arm independently; return the mean objective + per-arm metrics.

    Calls :func:`validate` once per ``(name, loader)`` (with the shared ``objective``
    selector) and averages the per-arm ``objective``. With a single arm the mean equals
    that arm's objective, so single-pair selection is unchanged.
    """
    per_arm = {
        name: validate(model, loader, device, use_amp, amp_dtype, objective, signal_names)
        for name, loader in zip(val_names, val_loaders)
    }
    mean_obj = sum(m["objective"] for m in per_arm.values()) / len(per_arm)
    return mean_obj, per_arm


class PerArmSelector:
    """Per-val-arm + geometric-mean model selection with one shared patience counter.

    Selectors are the val-arm names plus ``"gmean"`` (geometric mean of the per-arm
    objectives, e.g. ``sqrt(mrna * lncrna)`` for two arms). Each selector keeps its
    own best objective / epoch; ``wait`` resets when **any** selector improves, or
    only when ``patience_on`` improves if it is set.

    Parameters
    ----------
    val_names : list[str]
        Validation-arm labels (distinct; ``"gmean"`` is reserved).
    min_delta : float
        Minimum objective gain that counts as an improvement.
    patience_on : str or None
        Selector whose improvement alone resets ``wait`` (``None`` = any selector).
    """

    def __init__(self, val_names: list[str], min_delta: float = 0.0,
                 patience_on: str | None = None) -> None:
        self.names = [*val_names, "gmean"]
        if patience_on is not None and patience_on not in self.names:
            raise ValueError(f"patience_on={patience_on!r} not in {self.names}")
        self.patience_on = patience_on
        self.min_delta = min_delta
        self.best_obj = {s: -math.inf for s in self.names}
        self.best_epoch = {s: 0 for s in self.names}
        self.wait = 0

    @staticmethod
    def objectives(arm_obj: dict[str, float]) -> dict[str, float]:
        """Return the per-arm objectives plus their geometric mean under ``"gmean"``."""
        vals = list(arm_obj.values())
        return {**arm_obj, "gmean": math.prod(vals) ** (1.0 / len(vals))}

    def step(self, epoch: int, arm_obj: dict[str, float]) -> list[str]:
        """Update with one epoch's per-arm objectives; return the improved selectors."""
        objs = self.objectives(arm_obj)
        improved = [s for s in self.names if objs[s] > self.best_obj[s] + self.min_delta]
        for s in improved:
            self.best_obj[s] = objs[s]
            self.best_epoch[s] = epoch
        reset = improved if self.patience_on is None else self.patience_on in improved
        self.wait = 0 if reset else self.wait + 1
        return improved


def epoch_ckpt_name(prefix: str, epoch: int, arm_obj: dict[str, float],
                    val_names: list[str]) -> str:
    """Per-epoch checkpoint filename: ``<prefix>.<EE>.<obj1>-<obj2>...pt``.

    Per-arm objectives are written to 4 decimals in ``val_names`` order, e.g.
    ``epoch_ckpt_name("joint-base.s0", 7, {"mrna": 0.91234, "lncrna": 0.80121},
    ["mrna", "lncrna"]) == "joint-base.s0.07.0.9123-0.8012.pt"``.
    """
    scores = "-".join(f"{arm_obj[n]:.4f}" for n in val_names)
    return f"{prefix}.{epoch:02d}.{scores}.pt"


def constant_halvings(total_steps: int, decay_start_frac: float = 0.6,
                      n_halvings: int = 4) -> Callable[[int], float]:
    """SpliceAI LR schedule as a ``LambdaLR`` multiplier (port of tsplice, no warmup).

    Flat (``1.0``) until ``int(decay_start_frac * total_steps)``, then ``n_halvings``
    equal segments of ``(total_steps - decay_start) // n_halvings`` steps with
    multipliers ``0.5, 0.25, ...`` (steps past the last boundary stay at the last one).
    E.g. 10 epochs x S steps, 0.6, 4 -> 1.0 for epochs 1-6, then 0.5 / 0.25 / 0.125 /
    0.0625 for epochs 7 / 8 / 9 / 10.

    Parameters
    ----------
    total_steps : int
        Optimizer-step budget of the run.
    decay_start_frac : float, default 0.6
        Fraction of ``total_steps`` trained at the base LR.
    n_halvings : int, default 4
        Number of halving segments over the remaining steps.

    Returns
    -------
    Callable[[int], float]
        ``step -> multiplier`` (``step`` = optimizer steps taken so far, 0-based).
    """
    decay_start = int(decay_start_frac * total_steps)
    seg_len = max(1, (total_steps - decay_start) // n_halvings)

    def fn(step: int) -> float:
        if step < decay_start:
            return 1.0
        seg = min((step - decay_start) // seg_len, n_halvings - 1)
        return 0.5 ** (seg + 1)

    return fn


def log_linear_decay(start: float, end: float, total_steps: int,
                     decay_frac: float = 1.0) -> Callable[[int], float]:
    """Log-linear (geometric) decay from ``start`` to ``end``, then held at ``end``.

    ``value(s) = start * (end / start) ** (min(s, n) / n)`` with
    ``n = max(1, int(decay_frac * total_steps))``. E.g. ``start=1, end=1e-3``, 10 epochs,
    ``decay_frac=0.6`` -> 10x lower every 2 epochs, reaching ``1e-3`` at the end of epoch 6
    (where :func:`constant_halvings` starts halving), then constant.

    Parameters
    ----------
    start, end : float
        Values at step 0 and from step ``n`` on (both > 0).
    total_steps : int
        Optimizer-step budget of the run.
    decay_frac : float, default 1.0
        Fraction of ``total_steps`` over which the value decays.

    Returns
    -------
    Callable[[int], float]
        ``step -> value`` (``step`` = optimizer steps taken so far, 0-based).
    """
    n = max(1, int(decay_frac * total_steps))
    ratio = end / start

    def fn(step: int) -> float:
        return start * ratio ** (min(step, n) / n)

    return fn


class ShardBatchSampler:
    """Micro-batch index stream of the original SpliceAI trainer (``train_model.py``).

    Each draw picks a random shard **with replacement**, permutes its windows and cuts
    them into batches of ``batch_size`` (last one partial), each yielded as ``n_parts``
    equal micro-batches -- one Keras ``fit`` call on a shard, with the batch split across
    ``n_parts`` GPUs (BatchNorm statistics per micro-batch). Shards are first trimmed to a
    multiple of ``n_parts`` by dropping their last windows (``clip_datapoints``). An
    epoch is a fixed ``steps_per_epoch`` batches (default ``sum(ceil(|shard| /
    batch_size))``, one pass-equivalent); the stream (RNG + unfinished shard) continues
    across epochs, so LR halvings land exactly on epoch ends.

    Parameters
    ----------
    shards : list[list[int]]
        Dataset indices per shard (e.g. ``SpliceSiteBedDataset.gene_shards(100)``).
    batch_size : int
        Samples per optimizer step (the effective batch).
    n_parts : int
        Micro-batches per step (gradient-accumulation steps); must divide ``batch_size``.
    steps_per_epoch : int, optional
        Override the per-epoch step count (smoke runs).
    seed : int, default 0
        Seed of the ``np.random.default_rng`` shard/permutation stream.
    """

    def __init__(self, shards: list[list[int]], batch_size: int, n_parts: int,
                 steps_per_epoch: int | None = None, seed: int = 0) -> None:
        if batch_size % n_parts:
            raise ValueError(f"batch_size={batch_size} not divisible by n_parts={n_parts}")
        self.shards = [s[:len(s) - len(s) % n_parts] for s in shards]
        if not all(self.shards):
            raise ValueError(f"a shard has fewer than n_parts={n_parts} windows")
        self.batch_size = batch_size
        self.n_parts = n_parts
        self.steps_per_epoch = steps_per_epoch or sum(
            math.ceil(len(s) / batch_size) for s in self.shards)
        self.rng = np.random.default_rng(seed)
        self._pending: list[list[int]] = []   # unfinished shard's remaining batches

    def __len__(self) -> int:
        return self.steps_per_epoch * self.n_parts

    def __iter__(self):
        # generator: state only advances when consumed (DataLoader calls iter() eagerly)
        for _ in range(self.steps_per_epoch):
            if not self._pending:
                shard = self.shards[self.rng.integers(len(self.shards))]
                order = [shard[i] for i in self.rng.permutation(len(shard))]
                self._pending = [order[i:i + self.batch_size]
                                 for i in range(0, len(order), self.batch_size)]
            batch = self._pending.pop(0)
            m = len(batch) // self.n_parts
            for k in range(self.n_parts):
                yield batch[k * m:(k + 1) * m]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    grad_accum: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    opt_step: int,
    max_steps: int | None,
    aux_weight: float | Callable[[int], float] = 0.0,
    prefix_loss: bool = False,
) -> tuple[int, float, float]:
    """Run one training epoch (micro-batch + gradient accumulation).

    Returns the updated global optimizer-step count, the mean micro-batch splice
    (cross-entropy) loss and the mean aux loss (``nan`` without a signal head). With a
    signal head the optimized loss is ``CE + aux_weight * masked_mse(signal_pred, signal)``;
    a callable ``aux_weight`` is evaluated per micro-batch at the current ``opt_step``.
    With ``prefix_loss`` (an :class:`AdditiveSpliceAI`) the CE is summed over every prefix
    in ``out.prefix_logits`` (the returned splice loss stays the full-model CE) and the
    mean per-prefix CE is logged at epoch end.
    Stops early inside the epoch if ``max_steps`` is reached.
    """
    running_loss = 0.0
    running_aux = torch.zeros((), device=device)                 # summed on-device: no extra sync
    running_prefix = torch.zeros((), device=device)
    n_micro = 0
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    for seq, label, *rest in loader:
        seq = seq.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True).reshape(-1)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(seq)
            logits = out.logits                              # (B, W, 3)
            if prefix_loss:                                  # (B, W, G, 3) -> one CE per prefix
                prefix = out.prefix_logits
                per = torch.stack([criterion(prefix[:, :, k].reshape(-1, prefix.shape[-1]), label)
                                   for k in range(prefix.shape[2])])
                running_prefix = running_prefix + per.detach()
                loss, total = per[-1], per.sum()
            else:
                loss = criterion(logits.reshape(-1, logits.shape[-1]), label)
                total = loss
            pred = getattr(out, "signal_pred", None)         # (B, C, W // bin) or None
            if pred is not None:
                aux = masked_mse(pred.float(), rest[0].to(device, non_blocking=True))
                running_aux += aux.detach()
                w = aux_weight(opt_step) if callable(aux_weight) else aux_weight
                total = total + w * aux
        scaler.scale(total / grad_accum).backward()
        running_loss += float(loss.detach())
        n_micro += 1
        accum_count += 1
        if accum_count == grad_accum:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            opt_step += 1
            accum_count = 0
            if max_steps is not None and opt_step >= max_steps:
                break
    # flush a partial accumulation window at epoch end so no gradient is wasted
    if accum_count > 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        opt_step += 1
    mean_aux = float(running_aux) / max(1, n_micro) if getattr(model, "n_channels", 0) else math.nan
    if prefix_loss:
        names = model.component_names[-len(running_prefix):]
        logger.info("prefix CE (mean over %d micro-batches): %s", n_micro, "  ".join(
            f"<={n}={float(v) / max(1, n_micro):.5f}" for n, v in zip(names, running_prefix)))
    return opt_step, running_loss / max(1, n_micro), mean_aux


def parse_args() -> argparse.Namespace:
    """Parse the fine-tune CLI."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--init-ckpt", required=True, help="self-describing warm-start *.init.pt")
    p.add_argument("--bed", required=True, action="append", metavar="BED",
                   help="tabix-indexed arm bed.gz (train+val drawn from it); repeat for "
                        "multi-species stage-1 (pair each with a --genome-h5, same order)")
    p.add_argument("--genome-h5", required=True, action="append", metavar="H5",
                   help="integer-encoded genome HDF5 (GenomeH5); repeat to pair with each --bed")
    p.add_argument("--val-bed", action="append", default=None, metavar="BED",
                   help="validation-ONLY tabix bed.gz: its split='val' genes become the "
                        "early-stop val set but are NOT added to train; repeat + pair with "
                        "--val-genome-h5 (same order). Default: each --bed arm's own held-out "
                        "val split (behavior unchanged when omitted).")
    p.add_argument("--val-genome-h5", action="append", default=None, metavar="H5",
                   help="genome HDF5 paired with each --val-bed (same order)")
    p.add_argument("--objective", choices=["top1l", "auprc", "approx_ap"], default="top1l",
                   help="early-stop selection metric over the val split: mean donor/acceptor "
                        "top-1L (default, unchanged), mean exact average-precision (auPRC), "
                        "or mean approximate AP (loris_core.utils.metrics.approximate_ap)")
    p.add_argument("--val-name", nargs="+", default=None, metavar="NAME",
                   help="labels for the validation arms, one per --val-bed (or per --bed when "
                        "--val-bed is omitted); only used for logging/ledger when >1 val arm")
    p.add_argument("--select-per-arm", action="store_true",
                   help="(>=2 val arms) save best.<val_name>.pt per arm + best.gmean.pt "
                        "(geometric mean of per-arm objectives) instead of one best.pt on the "
                        "mean; early stop when no selector improves for --patience epochs")
    p.add_argument("--ckpt-prefix", default=None, metavar="PREFIX",
                   help="(needs --select-per-arm) write one checkpoint per improving epoch, "
                        "PREFIX.<EE>.<arm1_obj>-<arm2_obj>.pt, instead of best.<selector>.pt")
    p.add_argument("--save-every-epoch", action="store_true",
                   help="(needs --ckpt-prefix) write the PREFIX.<EE>.*.pt checkpoint every "
                        "epoch and add selector 'last' (final epoch) to summary.json")
    p.add_argument("--window", type=int, default=5000, help="model output-window length W")
    p.add_argument("--flank", type=int, default=5000, help="context nt per side (flanking_size)")
    p.add_argument("--num-val-genes", type=int, default=1000,
                   help="non-test gene groups held out for validation")
    p.add_argument("--train-num-val-genes", type=int, default=None, metavar="N",
                   help="(needs --val-bed) val-gene holdout applied to the TRAIN arms only "
                        "(default: --num-val-genes); e.g. 0 for a BED already restricted to "
                        "another BED's train split")
    p.add_argument("--samples-per-epoch", type=int, default=None, metavar="N",
                   help="draw N train windows per epoch (concatenated random permutations, "
                        "no replacement within a pass) instead of one shuffled pass; fixes "
                        "steps/epoch independent of the train-set size")
    p.add_argument("--tx-table", nargs="+", default=None, metavar="TXT",
                   help="SpliceAI transcript table (e.g. gtex_dataset.GRCh37.txt), one per train "
                        "arm (--bed order): TRAIN windows tile whole transcripts, N sequence + "
                        "ignored labels outside them (val/test unchanged)")
    p.add_argument("--mask-bed", default=None, metavar="BED",
                   help="stranded intervals (chrom start end strand) set to ignore (-100) in "
                        "the TRAIN labels; windows left fully ignored are dropped (val/test "
                        "unchanged)")
    p.add_argument("--label-tile", type=int, default=None, metavar="T",
                   help="train + val label only positions a window-T tiling would label "
                        "(SpliceSiteBedDataset label_tile); default off")
    p.add_argument("--shard-genes", type=int, default=None, metavar="N",
                   help="(needs --tx-table) original SpliceAI batching: random N-gene shard (table "
                        "order, with replacement) per draw, shuffled, each effective batch split "
                        "into grad_accum micro-batches; steps/epoch = one pass-equivalent "
                        "(--samples-per-epoch overrides: ceil(N / effective batch))")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seed fixing the gene-disjoint train/val partition")
    p.add_argument("--out-dir", required=True, help="run directory for artifacts")
    p.add_argument("--max-epochs", type=int, default=20, help="max passes over train")
    p.add_argument("--max-steps", type=int, default=None,
                   help="optimizer-step cap for smoke tests (overrides epoch budget)")
    p.add_argument("--patience", type=int, default=5, help="epochs without val improvement")
    p.add_argument("--patience-on", default=None, metavar="NAME",
                   help="(needs --select-per-arm) count --patience on this selector only (a "
                        "--val-name or 'gmean'); default: reset while any selector improves")
    p.add_argument("--min-delta", type=float, default=0.0,
                   help="minimum objective gain to count as an improvement")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--schedule", choices=["cosine", "constant_halvings"], default="cosine",
                   help="LR schedule over the step budget: cosine annealing to 0 (default) or "
                        "the SpliceAI flat-then-halvings schedule (see --decay-start-frac)")
    p.add_argument("--decay-start-frac", type=float, default=0.6,
                   help="(constant_halvings) fraction of steps at the base LR")
    p.add_argument("--n-halvings", type=int, default=4,
                   help="(constant_halvings) number of LR halvings over the remaining steps")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.0, metavar="EPS",
                   help="Pangolin-style soft targets (SmoothedSpliceCE; 0.05 = Pangolin). "
                        "Default 0: plain one-hot cross-entropy")
    p.add_argument("--effective-batch", type=int, default=64, help="post-accumulation batch")
    p.add_argument("--micro-batch", type=int, default=8, help="per-forward batch (GPU-sized)")
    p.add_argument("--val-batch", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--amp-dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--device", default="", help="torch device (default: cuda if available)")
    p.add_argument("--signal-track", action="append", default=None, metavar="H5",
                   help="per-base signal HDF5 (SignalTrackH5 layout) regressed by an aux head on "
                        "the shared trunk; repeat for one channel each (channel name = file name "
                        "up to the first '.'). Default: no aux head (behavior unchanged)")
    p.add_argument("--signal-bin", type=int, default=1,
                   help="(with --signal-track) mean-pooling bin of the signal target/prediction")
    p.add_argument("--aux-weight", type=float, default=0.0,
                   help="(with --signal-track) loss = CE + aux_weight * masked MSE")
    p.add_argument("--aux-weight-end", type=float, default=None,
                   help="(with --signal-track) decay the aux weight log-linearly from "
                        "--aux-weight to this value (then hold). Default: constant --aux-weight")
    p.add_argument("--aux-decay-frac", type=float, default=1.0,
                   help="(with --aux-weight-end) fraction of the total steps over which the "
                        "aux weight decays")
    p.add_argument("--prefix-loss", action="store_true",
                   help="wrap in AdditiveSpliceAI and train every prefix z_per + z_1 + .. + z_k "
                        "(loss = sum of the prefix CEs). Default off")
    p.add_argument("--periodic-ckpt", default=None, metavar="CKPT",
                   help="stage-1 PeriodicExpert checkpoint added FROZEN as z_per of an "
                        "AdditiveSpliceAI wrapper. Default: none")
    return p.parse_args()


def _git_commit() -> str:
    """Best-effort current git commit of the loris_core checkout."""
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "uninitialized"


def main() -> None:
    """Fine-tune one warm-start on one domain and write all run artifacts."""
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / "train.log", mode="w"),
        ],
    )
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())

    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    use_amp = (not args.no_amp) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    grad_accum = max(1, math.ceil(args.effective_batch / args.micro_batch))
    logger.info("device=%s amp=%s(%s) grad_accum=%d (micro=%d -> eff=%d)",
                device, use_amp, args.amp_dtype, grad_accum, args.micro_batch,
                grad_accum * args.micro_batch)

    # --- data (on-the-fly: N paired tabix bed.gz + genome HDF5; no HDF5 build) ---
    beds, genomes = args.bed, args.genome_h5
    if len(beds) != len(genomes):
        raise SystemExit(
            f"--bed ({len(beds)}) and --genome-h5 ({len(genomes)}) must be given in "
            "matched pairs (repeat both, same order)"
        )
    n_arms = len(beds)

    # Validation arms: dedicated validation-ONLY beds (--val-bed/--val-genome-h5) when
    # given -- their split='val' genes are the early-stop set but their train split is
    # NOT concatenated into training; else each train arm's own held-out val split
    # (original behavior). `val_only` toggles the extra provenance/logging.
    val_only = bool(args.val_bed or args.val_genome_h5)
    if val_only:
        val_beds, val_genomes = args.val_bed or [], args.val_genome_h5 or []
        if len(val_beds) != len(val_genomes) or not val_beds:
            raise SystemExit(
                f"--val-bed ({len(val_beds)}) and --val-genome-h5 ({len(val_genomes)}) must "
                "be given in matched, non-empty pairs (repeat both, same order)"
            )
    else:
        val_beds, val_genomes = beds, genomes
    n_val_arms = len(val_beds)

    if args.val_name is not None:
        if len(args.val_name) != n_val_arms:
            raise SystemExit(f"--val-name ({len(args.val_name)}) must have one label per val arm ({n_val_arms})")
        val_names = list(args.val_name)
    else:
        val_names = ["val"] if n_val_arms == 1 else [Path(b).name.split(".")[0] for b in val_beds]
    if args.select_per_arm and (n_val_arms < 2 or len(set(val_names)) != n_val_arms
                                or "gmean" in val_names):
        raise SystemExit("--select-per-arm needs >=2 val arms with distinct --val-name "
                         f"labels other than 'gmean' (got {val_names})")
    if args.patience_on is not None and (not args.select_per_arm
                                         or args.patience_on not in [*val_names, "gmean"]):
        raise SystemExit("--patience-on requires --select-per-arm and one of "
                         f"{[*val_names, 'gmean']} (got {args.patience_on!r})")
    if args.ckpt_prefix and not args.select_per_arm:
        raise SystemExit("--ckpt-prefix requires --select-per-arm")
    if args.save_every_epoch and not args.ckpt_prefix:
        raise SystemExit("--save-every-epoch requires --ckpt-prefix")
    # a train arm's own val split would otherwise be both held out and the val set
    if args.train_num_val_genes is not None and not val_only:
        raise SystemExit("--train-num-val-genes requires --val-bed (validation-only arms)")
    train_num_val_genes = (args.num_val_genes if args.train_num_val_genes is None
                           else args.train_num_val_genes)
    if args.tx_table and len(args.tx_table) != n_arms:
        raise SystemExit(f"--tx-table ({len(args.tx_table)}) needs one table per train arm "
                         f"(--bed: {n_arms})")
    if args.shard_genes is not None and not (args.tx_table and n_arms == 1):
        raise SystemExit("--shard-genes requires --tx-table with exactly one train arm")
    if (args.aux_weight or args.signal_bin != 1) and not args.signal_track:
        raise SystemExit("--aux-weight / --signal-bin require --signal-track")
    if args.aux_weight_end is not None and not (
            args.signal_track and args.aux_weight > 0 and args.aux_weight_end > 0
            and 0 < args.aux_decay_frac <= 1):
        raise SystemExit("--aux-weight-end requires --signal-track, --aux-weight > 0, "
                         "--aux-weight-end > 0 and 0 < --aux-decay-frac <= 1")
    signal_names = [Path(t).name.split(".")[0] for t in args.signal_track or []]
    ds_cls, sig_kw = SpliceSiteBedDataset, {}
    if args.signal_track:  # items become (seq, label, signal, index)
        ds_cls = SpliceSiteBedSignalDataset
        sig_kw = {"signal_tracks": args.signal_track, "signal_bin": args.signal_bin}
    tx_kws = ([{"tx_table": t} for t in args.tx_table] if args.tx_table
              else [{} for _ in beds])  # per train arm
    mask_kw = {"mask_bed_path": args.mask_bed} if args.mask_bed else {}

    common = dict(window_size=args.window, flanking_size=args.flank,
                  seed=args.split_seed, num_val_genes=args.num_val_genes)
    if args.label_tile is not None:
        common["label_tile"] = args.label_tile
    train_datasets = [ds_cls(split="train", bed_path=b, genome_h5=g,
                             **{**common, "num_val_genes": train_num_val_genes}, **tx_kw,
                             **mask_kw, **sig_kw)
                      for b, g, tx_kw in zip(beds, genomes, tx_kws)]
    val_datasets = [ds_cls(split="val", bed_path=b, genome_h5=g, **common, **sig_kw)
                    for b, g in zip(val_beds, val_genomes)]
    train_ds = train_datasets[0] if n_arms == 1 else ConcatDataset(train_datasets)

    if n_arms == 1:
        logger.info("train windows=%d  (train bed=%s genome=%s)",
                    len(train_datasets[0]), train_datasets[0].dataset, train_datasets[0].genome)
    else:
        logger.info("multi-arm train stage: %d arms, concat train windows=%d", n_arms, len(train_ds))
        for tds in train_datasets:
            logger.info("  train arm windows=%d (bed=%s genome=%s)",
                        len(tds), tds.dataset, tds.genome)
    for name, vds in zip(val_names, val_datasets):
        logger.info("  %s arm %-8s val windows=%d (bed=%s genome=%s)",
                    "validation-only" if val_only else "val",
                    name, len(vds), vds.dataset, vds.genome)

    if args.tx_table:
        for b, t in zip(beds, args.tx_table):
            logger.info("tx mode (train only): %s <- %s", Path(b).name, t)
    if args.mask_bed:
        logger.info("label mask (train only): %s; fully-ignored windows dropped per arm: %s",
                    args.mask_bed, [tds.n_mask_dropped for tds in train_datasets])
    if args.shard_genes is not None:
        # original SpliceAI batching: random gene shard w/ replacement -> steps of 2+ micro-batches
        shards = train_ds.gene_shards(args.shard_genes)
        eff = grad_accum * args.micro_batch
        batch_sampler = ShardBatchSampler(
            shards, batch_size=eff, n_parts=grad_accum, seed=args.seed,
            steps_per_epoch=(None if args.samples_per_epoch is None
                             else math.ceil(args.samples_per_epoch / eff)))
        sizes = [len(s) for s in shards]
        logger.info("shard sampler: %d shards x %d genes (last takes the remainder), windows/shard "
                    "min=%d median=%d max=%d, %d windows trimmed to multiples of %d; "
                    "steps/epoch=%d (batch %d = %d x %d)",
                    len(shards), args.shard_genes, min(sizes), int(np.median(sizes)), max(sizes),
                    sum(sizes) - sum(len(s) for s in batch_sampler.shards), grad_accum,
                    batch_sampler.steps_per_epoch, eff, grad_accum, args.micro_batch)
        train_loader = DataLoader(
            train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"), persistent_workers=args.num_workers > 0,
        )
    else:
        # default: one shuffled pass per epoch (unchanged); --samples-per-epoch: N draws/epoch
        sampler = (None if args.samples_per_epoch is None else
                   RandomSampler(train_ds, replacement=False, num_samples=args.samples_per_epoch))
        if sampler is not None:
            logger.info("samples/epoch=%d (%.2f passes over %d train windows)",
                        args.samples_per_epoch, args.samples_per_epoch / len(train_ds), len(train_ds))
        train_loader = DataLoader(
            train_ds, batch_size=args.micro_batch, shuffle=sampler is None, sampler=sampler,
            drop_last=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
            persistent_workers=args.num_workers > 0,
        )
    val_loaders = [
        DataLoader(
            vds, batch_size=args.val_batch, shuffle=False,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
            persistent_workers=args.num_workers > 0,
        )
        for vds in val_datasets
    ]

    # --- model / optim / schedule --------------------------------------------
    model, init_meta = build_model_from_init(args.init_ckpt, device)
    if args.signal_track:
        model = SignalAuxSpliceAI(model, len(args.signal_track), args.signal_bin).to(device).train()
        logger.info("signal aux head: %d channels %s, bin=%d, aux_weight=%g",
                    len(signal_names), signal_names, args.signal_bin, args.aux_weight)
    if args.prefix_loss or args.periodic_ckpt:
        periodic = None
        if args.periodic_ckpt:
            periodic, per_meta = build_model_from_init(args.periodic_ckpt, device)
            logger.info("periodic expert (frozen): %s epoch=%s", args.periodic_ckpt,
                        per_meta.get("epoch"))
        model = AdditiveSpliceAI(model, periodic).to(device).train()
        logger.info("additive model: components=%s prefix_loss=%s",
                    model.component_names, args.prefix_loss)
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = args.max_steps or steps_per_epoch * args.max_epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    if args.schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, constant_halvings(total_steps, args.decay_start_frac, args.n_halvings))
        decay_start = int(args.decay_start_frac * total_steps)
        seg_len = max(1, (total_steps - decay_start) // args.n_halvings)
        logger.info("constant_halvings: lr %g for steps [0, %d), then x0.5 at steps %s",
                    args.lr, decay_start,
                    [decay_start + i * seg_len for i in range(args.n_halvings)])
    aux_weight: float | Callable[[int], float] = args.aux_weight
    if args.aux_weight_end is not None:
        aux_weight = log_linear_decay(args.aux_weight, args.aux_weight_end, total_steps,
                                      args.aux_decay_frac)
        logger.info("aux weight: log-linear %g -> %g over steps [0, %d), then held",
                    args.aux_weight, args.aux_weight_end,
                    max(1, int(args.aux_decay_frac * total_steps)))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    if args.label_smoothing > 0:
        criterion = SmoothedSpliceCE(args.label_smoothing).to(device)
        logger.info("loss: label-smoothed CE, eps=%g", args.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    logger.info("params=%d trainable=%d steps/epoch=%d total_steps=%d init_meta=%s",
                num_params, num_trainable, steps_per_epoch, total_steps,
                {k: init_meta.get(k) for k in ("family", "member", "source")})

    # --- config.json (recipe knobs) ------------------------------------------
    config = {
        "init_ckpt": str(args.init_ckpt),
        "bed": str(beds[0]) if n_arms == 1 else [str(b) for b in beds],
        "genome_h5": str(genomes[0]) if n_arms == 1 else [str(g) for g in genomes],
        "window": args.window,
        "flank": args.flank,
        "num_val_genes": args.num_val_genes,
        "split_seed": args.split_seed,
        "model": "vanilla",
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "num_params": num_params,
        "num_trainable": num_trainable,
        "flanking": int(getattr(getattr(model, "backbone", model), "flanking_size", 5000)),
        "optimizer": "adamw",
        "schedule": args.schedule,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "effective_batch": grad_accum * args.micro_batch,
        "micro_batch": args.micro_batch,
        "grad_accum": grad_accum,
        "max_epochs": args.max_epochs,
        "max_steps": args.max_steps,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "seed": args.seed,
        "amp": use_amp,
        "amp_dtype": args.amp_dtype,
        "objective": args.objective,  # early-stop selector (top1l default, or auprc)
    }
    if args.label_smoothing > 0:
        config["label_smoothing"] = args.label_smoothing
    if n_val_arms > 1:
        config["val_names"] = val_names
    if args.select_per_arm:
        config["select_per_arm"] = True
    if args.patience_on is not None:
        config["patience_on"] = args.patience_on
    if args.ckpt_prefix:
        config["ckpt_prefix"] = args.ckpt_prefix
    if args.train_num_val_genes is not None:
        config["train_num_val_genes"] = args.train_num_val_genes
    if args.samples_per_epoch is not None:
        config["samples_per_epoch"] = args.samples_per_epoch
    if args.schedule != "cosine":
        config["decay_start_frac"] = args.decay_start_frac
        config["n_halvings"] = args.n_halvings
    if args.save_every_epoch:
        config["save_every_epoch"] = True
    if args.tx_table:
        config["tx_table"] = (str(args.tx_table[0]) if len(args.tx_table) == 1
                              else [str(t) for t in args.tx_table])
    if args.mask_bed:
        config["mask_bed"] = str(args.mask_bed)
    if args.label_tile is not None:
        config["label_tile"] = args.label_tile
    if args.signal_track:
        config["signal_tracks"] = [str(t) for t in args.signal_track]
        config["signal_names"] = signal_names
        config["signal_bin"] = args.signal_bin
        config["aux_weight"] = args.aux_weight
        if args.aux_weight_end is not None:
            config["aux_weight_end"] = args.aux_weight_end
            config["aux_decay_frac"] = args.aux_decay_frac
    if args.shard_genes is not None:
        config["shard_genes"] = args.shard_genes
    if args.prefix_loss:
        config["prefix_loss"] = True
    if args.periodic_ckpt:
        config["periodic_ckpt"] = str(args.periodic_ckpt)
    if val_only:  # dedicated validation-only arms -- record for provenance
        config["val_bed"] = str(val_beds[0]) if n_val_arms == 1 else [str(b) for b in val_beds]
        config["val_genome_h5"] = str(val_genomes[0]) if n_val_arms == 1 else [str(g) for g in val_genomes]
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # --- fine-tune loop ------------------------------------------------------
    best_ckpt = out_dir / "best.pt"
    ledger = out_dir / "epoch_checkpoints.tsv"
    if n_val_arms == 1:
        ledger.write_text("epoch\topt_step\tobjective\tval_top1L_donor\tval_top1L_acceptor\tis_best\n")
    else:
        with_aap = args.objective == "approx_ap"
        with_aux = bool(args.signal_track)
        arm_cols = "".join(
            f"{n}_objective\t{n}_donor_top1L\t{n}_acceptor_top1L\t"
            + (f"{n}_donor_aap\t{n}_acceptor_aap\t" if with_aap else "")
            + (f"{n}_aux_mse\t{n}_aux_r_mean\t" if with_aux else "")
            for n in val_names
        )
        if args.select_per_arm:
            flag_cols = "\t".join(f"is_best_{s}" for s in [*val_names, "gmean"])
            ledger.write_text(f"epoch\topt_step\tmean_objective\t{arm_cols}gmean_objective\t{flag_cols}\n")
        else:
            ledger.write_text(f"epoch\topt_step\tmean_objective\t{arm_cols}is_best\n")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_obj = -math.inf
    best_per: dict[str, dict[str, float]] = {}
    best_epoch = 0
    selector = (PerArmSelector(val_names, args.min_delta, args.patience_on)
                if args.select_per_arm else None)
    sel_per: dict[str, dict[str, dict[str, float]]] = {}   # selector -> per-arm metrics at its best
    sel_ckpt: dict[str, Path] = {}                          # selector -> its best checkpoint file
    last_ckpt: Path | None = None                           # --save-every-epoch: final epoch's file
    wait = 0
    opt_step = 0
    t0 = time.time()
    for epoch in range(1, args.max_epochs + 1):
        opt_step, mean_loss, mean_aux = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, device,
            grad_accum, use_amp, amp_dtype, opt_step, args.max_steps, aux_weight,
            prefix_loss=args.prefix_loss,
        )
        if args.schedule != "cosine":
            logger.info("epoch %d done at opt_step %d; lr for the next step %.4g",
                        epoch, opt_step, scheduler.get_last_lr()[0])
        # single val arm -> mean_obj == that arm's objective (selection unchanged vs csp001)
        mean_obj, per_arm = validate_arms(model, val_loaders, val_names, device, use_amp,
                                          amp_dtype, args.objective, signal_names)
        if args.signal_track:
            logger.info("Aux: epoch=%d aux_weight=%.4g train_aux_mse=%.4f  %s", epoch,
                        aux_weight(opt_step) if callable(aux_weight) else aux_weight,
                        mean_aux, "  ".join(
                f"{n}[mse={per_arm[n]['aux_mse']:.4f} r_mean={per_arm[n]['aux_r_mean']:.4f} "
                + " ".join(f"{c}={per_arm[n][f'aux_r_{c}']:.3f}" for c in signal_names) + "]"
                for n in val_names))
        improved = mean_obj > best_obj + args.min_delta
        arm_obj = {n: per_arm[n]["objective"] for n in val_names}
        improved_sels = selector.step(epoch, arm_obj) if selector is not None else []

        if n_val_arms == 1:
            v = per_arm[val_names[0]]
            ap_str = (f" donor_AP={v['donor_ap']:.4f} acceptor_AP={v['acceptor_ap']:.4f}"
                      if "donor_ap" in v else "")
            logger.info(
                "Val: epoch=%d opt_step=%d loss=%.4f objective(%s)=%.4f%s donor_top1L=%.4f "
                "acceptor_top1L=%.4f (n_true d/a=%d/%d)",
                epoch, opt_step, mean_loss, args.objective, v["objective"], ap_str,
                v["donor_top1L"], v["acceptor_top1L"], v["n_true_donor"], v["n_true_acceptor"],
            )
            with ledger.open("a") as fh:
                fh.write(f"{epoch}\t{opt_step}\t{v['objective']:.6f}\t"
                         f"{v['donor_top1L']:.6f}\t{v['acceptor_top1L']:.6f}\t"
                         f"{int(improved)}\n")
        else:
            arm_str = "  ".join(
                f"{n}[obj={per_arm[n]['objective']:.4f} "
                f"d={per_arm[n]['donor_top1L']:.4f} a={per_arm[n]['acceptor_top1L']:.4f} "
                f"aap_d={per_arm[n]['donor_aap']:.4f} aap_a={per_arm[n]['acceptor_aap']:.4f}]"
                for n in val_names
            )
            logger.info("Val: epoch=%d opt_step=%d loss=%.4f mean_objective=%.4f  %s",
                        epoch, opt_step, mean_loss, mean_obj, arm_str)
            if epoch == 1:
                for n in val_names:
                    logger.info("  %s val sites: n_donor=%d n_acceptor=%d n_positions=%d", n,
                                per_arm[n]["n_true_donor"], per_arm[n]["n_true_acceptor"],
                                per_arm[n]["n_positions"])
            with ledger.open("a") as fh:
                cells = "".join(
                    f"{per_arm[n]['objective']:.6f}\t{per_arm[n]['donor_top1L']:.6f}\t"
                    f"{per_arm[n]['acceptor_top1L']:.6f}\t"
                    + (f"{per_arm[n]['donor_aap']:.6f}\t{per_arm[n]['acceptor_aap']:.6f}\t"
                       if with_aap else "")
                    + (f"{per_arm[n]['aux_mse']:.6f}\t{per_arm[n]['aux_r_mean']:.6f}\t"
                       if with_aux else "")
                    for n in val_names
                )
                if selector is not None:
                    gmean = PerArmSelector.objectives(arm_obj)["gmean"]
                    flags = "\t".join(str(int(s in improved_sels)) for s in selector.names)
                    fh.write(f"{epoch}\t{opt_step}\t{mean_obj:.6f}\t{cells}{gmean:.6f}\t{flags}\n")
                else:
                    fh.write(f"{epoch}\t{opt_step}\t{mean_obj:.6f}\t{cells}{int(improved)}\n")

        if selector is not None:
            # per-arm selection: best.<sel>.pt at each selector's own best epoch; no best.pt
            wait = selector.wait
            if args.ckpt_prefix and (improved_sels or args.save_every_epoch):
                # one file per improving epoch (every epoch under --save-every-epoch),
                # shared by every selector that improved
                ckpt = out_dir / epoch_ckpt_name(args.ckpt_prefix, epoch, arm_obj, val_names)
                last_ckpt = ckpt
                save_run_checkpoint(ckpt, model, meta={
                    "improved": improved_sels,
                    "objective_kind": args.objective,
                    "arm_objective": arm_obj,
                    "gmean_objective": PerArmSelector.objectives(arm_obj)["gmean"],
                    "per_arm": per_arm,
                    "val_names": val_names,
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "init": init_meta,
                    "config": config,
                })
                for sel in improved_sels:
                    sel_per[sel] = per_arm
                    sel_ckpt[sel] = ckpt
                logger.info("  improved %s @ epoch %d -> %s",
                            ",".join(improved_sels) or "none", epoch, ckpt)
            for sel in ([] if args.ckpt_prefix else improved_sels):
                ckpt = out_dir / f"best.{sel}.pt"
                sel_per[sel] = per_arm
                save_run_checkpoint(ckpt, model, meta={
                    "selector": sel,
                    "objective": selector.best_obj[sel],
                    "objective_kind": args.objective,
                    "gmean_objective": PerArmSelector.objectives(arm_obj)["gmean"],
                    "mean_objective": mean_obj,
                    "per_arm": per_arm,
                    "val_names": val_names,
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "init": init_meta,
                    "config": config,
                })
                logger.info("  new best %s=%.4f @ epoch %d -> %s",
                            sel, selector.best_obj[sel], epoch, ckpt)
            if not improved_sels:
                logger.info("  no selector improved (best %s); wait=%d/%d",
                            ", ".join(f"{s}={selector.best_obj[s]:.4f}@{selector.best_epoch[s]}"
                                      for s in selector.names), wait, args.patience)
            elif wait:  # --patience-on: other selectors improved, the patience one did not
                po = selector.patience_on
                logger.info("  %s did not improve (best %.4f @ epoch %d); wait=%d/%d", po,
                            selector.best_obj[po], selector.best_epoch[po], wait, args.patience)
        elif improved:
            best_obj = mean_obj
            best_per = per_arm
            best_epoch = epoch
            wait = 0
            if n_val_arms == 1:
                v = per_arm[val_names[0]]
                meta = {
                    "objective": v["objective"],
                    "objective_kind": args.objective,
                    "val_top1L_donor": v["donor_top1L"],
                    "val_top1L_acceptor": v["acceptor_top1L"],
                    "n_true_donor": v["n_true_donor"],
                    "n_true_acceptor": v["n_true_acceptor"],
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "init": init_meta,
                    "config": config,
                }
                if "donor_ap" in v:
                    meta["val_ap_donor"] = v["donor_ap"]
                    meta["val_ap_acceptor"] = v["acceptor_ap"]
            else:
                meta = {
                    "objective": mean_obj,       # mean of per-arm objectives
                    "objective_kind": args.objective,
                    "mean_objective": mean_obj,
                    "per_arm": per_arm,
                    "val_names": val_names,
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "init": init_meta,
                    "config": config,
                }
            save_run_checkpoint(best_ckpt, model, meta=meta)
            logger.info("  new best %s=%.4f @ epoch %d -> %s",
                        "objective" if n_val_arms == 1 else "mean_objective",
                        best_obj, epoch, best_ckpt)
        else:
            wait += 1
            logger.info("  no improvement (best=%.4f @ epoch %d); wait=%d/%d",
                        best_obj, best_epoch, wait, args.patience)
        if wait >= args.patience:
            logger.info("early stop: patience %d%s reached at epoch %d", args.patience,
                        f" on {args.patience_on}" if args.patience_on else "", epoch)
            break
        if args.max_steps is not None and opt_step >= args.max_steps:
            logger.info("stop: max_steps %d reached at epoch %d", args.max_steps, epoch)
            break

    # If the run never improved (e.g. a 20-step smoke run), best.pt would be
    # missing; save the final model so downstream steps always find a checkpoint.
    if selector is not None and args.ckpt_prefix:
        missing = [s for s in selector.names if s not in sel_ckpt]
        if missing:
            ckpt = out_dir / epoch_ckpt_name(args.ckpt_prefix, epoch, arm_obj, val_names)
            if not ckpt.exists():
                save_run_checkpoint(ckpt, model, meta={"improved": [], "epoch": epoch,
                                                   "note": "no improving epoch; final model saved",
                                                   "init": init_meta, "config": config})
            sel_ckpt.update({s: ckpt for s in missing})
    elif selector is not None:
        for sel in selector.names:
            ckpt = out_dir / f"best.{sel}.pt"
            if not ckpt.exists():
                save_run_checkpoint(ckpt, model, meta={"selector": sel, "objective": selector.best_obj[sel],
                                                   "note": "no improving epoch; final model saved",
                                                   "init": init_meta, "config": config})
    elif not best_ckpt.exists():
        save_run_checkpoint(best_ckpt, model, meta={"objective": best_obj,
                                                "note": "no improving epoch; final model saved",
                                                "init": init_meta, "config": config})

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else 0.0
    )
    bed_field = str(beds[0]) if n_arms == 1 else [str(b) for b in beds]
    genome_field = str(genomes[0]) if n_arms == 1 else [str(g) for g in genomes]
    if n_val_arms == 1:
        best_arm = best_per.get(val_names[0], {})
        summary = {
            "objective": best_obj if math.isfinite(best_obj) else None,
            "objective_kind": args.objective,
            "val_top1L_donor": best_arm.get("donor_top1L"),
            "val_top1L_acceptor": best_arm.get("acceptor_top1L"),
            "val_ap_donor": best_arm.get("donor_ap"),
            "val_ap_acceptor": best_arm.get("acceptor_ap"),
            "n_true_donor": best_arm.get("n_true_donor"),
            "n_true_acceptor": best_arm.get("n_true_acceptor"),
            "best_epoch": best_epoch,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "wait_at_stop": wait,
            "num_params": num_params,
            "num_trainable": num_trainable,
            "family": init_meta.get("family"),
            "member": init_meta.get("member"),
            "source": init_meta.get("source"),
            "init_ckpt": str(args.init_ckpt),
            "bed": bed_field,
            "genome_h5": genome_field,
            "train_seconds": time.time() - t0,
            "peak_vram_mb": peak_vram_mb,
            "git_commit": _git_commit(),
            "out_dir": str(out_dir.resolve()),
            "best_ckpt": str(best_ckpt.resolve()),
        }
    else:
        summary = {
            "objective": best_obj if math.isfinite(best_obj) else None,   # mean of per-arm
            "objective_kind": args.objective,
            "mean_objective": best_obj if math.isfinite(best_obj) else None,
            "per_arm": best_per,
            "val_names": val_names,
            "best_epoch": best_epoch,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "wait_at_stop": wait,
            "num_params": num_params,
            "num_trainable": num_trainable,
            "family": init_meta.get("family"),
            "member": init_meta.get("member"),
            "source": init_meta.get("source"),
            "init_ckpt": str(args.init_ckpt),
            "bed": bed_field,
            "genome_h5": genome_field,
            "train_seconds": time.time() - t0,
            "peak_vram_mb": peak_vram_mb,
            "git_commit": _git_commit(),
            "out_dir": str(out_dir.resolve()),
            "best_ckpt": str(best_ckpt.resolve()),
        }
    if val_only:
        summary["val_bed"] = str(val_beds[0]) if n_val_arms == 1 else [str(b) for b in val_beds]
    if selector is not None:  # per-arm selection: no mean-objective best / best.pt
        for k in ("objective", "mean_objective", "per_arm", "best_epoch", "best_ckpt"):
            summary.pop(k)
        summary["per_selector"] = {
            s: {
                "epoch": selector.best_epoch[s],
                "objective": selector.best_obj[s] if math.isfinite(selector.best_obj[s]) else None,
                "per_arm": sel_per.get(s, {}),
                "best_ckpt": str(sel_ckpt.get(s, out_dir / f"best.{s}.pt").resolve()),
            }
            for s in selector.names
        }
        if args.save_every_epoch and last_ckpt is not None:
            # 'last' = final epoch; objective = its gmean of the per-arm objectives
            summary["per_selector"]["last"] = {
                "epoch": epoch,
                "objective": PerArmSelector.objectives(arm_obj)["gmean"],
                "per_arm": per_arm,
                "best_ckpt": str(last_ckpt.resolve()),
            }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if selector is not None:
        logger.info("done: %s in %.1fs (peak VRAM %.0f MB)",
                    ", ".join(f"best.{s}={selector.best_obj[s]:.4f}@ep{selector.best_epoch[s]}"
                              for s in selector.names), summary["train_seconds"], peak_vram_mb)
    else:
        logger.info("done: best objective=%.4f @ epoch %d in %.1fs (peak VRAM %.0f MB)",
                    best_obj, best_epoch, summary["train_seconds"], peak_vram_mb)


if __name__ == "__main__":
    main()
