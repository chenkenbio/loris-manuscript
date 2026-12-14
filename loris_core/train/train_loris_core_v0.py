#!/usr/bin/env python3
r"""From-scratch trainer for :class:`loris_core.models.loris_core_v0.LorisCoreV0`.

Trains a two-stage :class:`LorisCoreV0` from random init (no warm-start) on one arm's
splice sites, drawn **on-the-fly** from a single tabix ``bed.gz`` via
:class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset`. The structure mirrors
:mod:`loris_core.train.finetune` (AdamW + cosine + AMP, micro-batch + gradient
accumulation, early stopping, the same ``train.log`` / ``config.json`` / ``summary.json``
/ ``epoch_checkpoints.tsv`` artifacts); the differences are all downstream of the model:

* **Model** is built from CLI knobs (:class:`LorisCoreV0Config`), not a ``*.init.pt``.
* **Head / loss** is the 2-channel independent-sigmoid ``[donor, acceptor]`` head with
  ``BCEWithLogitsLoss``, plus a *deep-supervision* term on the stage-1 auxiliary head:
  ``loss = bce(stage2, tgt)[valid] + aux_weight * bce(stage1, tgt)[valid]``. The
  ``{0,1,2,-100}`` class labels are converted to a ``(B, W, 2)`` float target with a
  per-position ``valid`` mask (``-100`` -> ignored). ``--pos-weight`` up-weights the
  (rare) positive positions.
* **Validation** ranks the sigmoid outputs: top-1L donor accuracy from channel 0 vs
  ``label == 1`` and acceptor from channel 1 vs ``label == 2``;
  ``objective = 0.5 * (donor_top1L + acceptor_top1L)``.

Stage 2 (final ``logits``) is what is selected and used at inference; the stage-1
``aux_logits`` term only shapes training.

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
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from loris_core.datasets.splice_bed import SpliceSiteBedDataset
from loris_core.models.loris_core_v0 import LorisCoreV0, LorisCoreV0Config
from loris_core.train.checkpoint import save_checkpoint
from loris_core.utils.metrics import topk_accuracy

logger = logging.getLogger("loris_core.train.train_loris_core_v0")

#: Class *label* values in the dataset (loris_core / tsplice 3-class order).
DONOR_LABEL = 1
ACCEPTOR_LABEL = 2
IGNORE_INDEX = -100
#: Corresponding *output channels* of the 2-channel ``[donor, acceptor]`` head.
DONOR_CH = 0
ACCEPTOR_CH = 1


def set_seed(seed: int) -> None:
    """Seed Python / NumPy / torch RNGs for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args: argparse.Namespace, device: torch.device) -> tuple[LorisCoreV0, LorisCoreV0Config]:
    """Build a :class:`LorisCoreV0` from the CLI architecture knobs (from scratch)."""
    config = LorisCoreV0Config(
        hidden_dim=args.hidden_dim,
        step_kernel_size=args.step_kernel_size,
        activation=args.activation,
        norm=args.norm,
        dropout=args.dropout,
        num_classes=2,
        d_model=args.d_model,
        n_down=args.n_down,
        pool=args.pool,
        n_transformer_layers=args.n_transformer_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        max_stage2_len=args.max_stage2_len,
        flanking_size=args.flank,
    )
    model = LorisCoreV0(config).to(device).train()
    return model, config


def labels_to_targets(label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``{0,1,2,-100}`` labels ``(B, W)`` to a BCE target and validity mask.

    Returns ``(target, valid)`` where ``target`` is ``(B, W, 2)`` float with channel 0 =
    donor (``label == 1``), channel 1 = acceptor (``label == 2``), and ``valid`` is the
    ``(B, W)`` float mask ``(label != -100)``. Donor/acceptor collisions (already
    ``-100`` in the dataset) are masked out of both channels.
    """
    donor = (label == DONOR_LABEL)
    acceptor = (label == ACCEPTOR_LABEL)
    target = torch.stack([donor, acceptor], dim=-1).float()   # (B, W, 2)
    valid = (label != IGNORE_INDEX).float()                   # (B, W)
    return target, valid


def _masked_mean(per_element: torch.Tensor, valid2: torch.Tensor) -> torch.Tensor:
    """Mean of ``per_element`` over positions where ``valid2`` is nonzero (nan-safe)."""
    return (per_element * valid2).sum() / valid2.sum().clamp(min=1.0)


def compute_loss(
    out,
    label: torch.Tensor,
    bce: nn.Module,
    aux_weight: float,
) -> torch.Tensor:
    """Deep-supervised BCE loss: stage-2 term + ``aux_weight`` * stage-1 term."""
    target, valid = labels_to_targets(label)          # (B, W, 2), (B, W)
    valid2 = valid.unsqueeze(-1).expand_as(target)    # (B, W, 2)
    loss_stage2 = _masked_mean(bce(out.logits, target), valid2)
    loss_stage1 = _masked_mean(bce(out.aux_logits, target), valid2)
    return loss_stage2 + aux_weight * loss_stage1


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Average top-1L donor/acceptor accuracy over the val split (2-channel sigmoid).

    Ranks each class by its independent sigmoid probability: donor = channel 0 vs
    ``label == 1``, acceptor = channel 1 vs ``label == 2``. Uses the stage-2 ``logits``
    (the inference head). ``objective = 0.5 * (donor_top1L + acceptor_top1L)``.
    """
    model.eval()
    labels_all: list[np.ndarray] = []
    donor_all: list[np.ndarray] = []
    acceptor_all: list[np.ndarray] = []
    for seq, label, _ in loader:
        seq = seq.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(seq).logits            # (B, W, 2)
        probs = torch.sigmoid(logits.float())     # (B, W, 2) independent sigmoids
        label = label.reshape(-1)                 # (B*W,)
        keep = label != IGNORE_INDEX
        probs = probs.reshape(-1, probs.shape[-1])[keep.to(device)]
        labels_all.append(label[keep].numpy().astype(np.int8))
        donor_all.append(probs[:, DONOR_CH].float().cpu().numpy().astype(np.float32))
        acceptor_all.append(probs[:, ACCEPTOR_CH].float().cpu().numpy().astype(np.float32))
    labels = np.concatenate(labels_all)
    donor_scores = np.concatenate(donor_all)
    acceptor_scores = np.concatenate(acceptor_all)
    donor_top1l = topk_accuracy((labels == DONOR_LABEL).astype(int), donor_scores)[1.0]
    acceptor_top1l = topk_accuracy((labels == ACCEPTOR_LABEL).astype(int), acceptor_scores)[1.0]
    model.train()
    return {
        "donor_top1L": float(donor_top1l),
        "acceptor_top1L": float(acceptor_top1l),
        "objective": 0.5 * (float(donor_top1l) + float(acceptor_top1l)),
        "n_true_donor": int((labels == DONOR_LABEL).sum()),
        "n_true_acceptor": int((labels == ACCEPTOR_LABEL).sum()),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    bce: nn.Module,
    aux_weight: float,
    device: torch.device,
    grad_accum: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    opt_step: int,
    max_steps: int | None,
) -> tuple[int, float]:
    """Run one training epoch (micro-batch + gradient accumulation).

    Returns the updated global optimizer-step count and the mean micro-batch loss.
    Stops early inside the epoch if ``max_steps`` is reached.
    """
    running_loss = 0.0
    n_micro = 0
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    for seq, label, _ in loader:
        seq = seq.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)          # (B, W)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(seq)                                  # logits/aux_logits (B, W, 2)
            loss = compute_loss(out, label, bce, aux_weight)
        scaler.scale(loss / grad_accum).backward()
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
                return opt_step, running_loss / max(1, n_micro)
    # flush a partial accumulation window at epoch end so no gradient is wasted
    if accum_count > 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        opt_step += 1
    return opt_step, running_loss / max(1, n_micro)


def parse_args() -> argparse.Namespace:
    """Parse the from-scratch trainer CLI."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # --- data ---------------------------------------------------------------
    p.add_argument("--bed", required=True, help="tabix-indexed arm bed.gz (train+val drawn from it)")
    p.add_argument("--genome-h5", required=True, help="integer-encoded genome HDF5 (GenomeH5)")
    p.add_argument("--window", type=int, default=5000, help="model output-window length W")
    p.add_argument("--flank", type=int, default=5000, help="context nt per side (flanking_size)")
    p.add_argument("--num-val-genes", type=int, default=1000,
                   help="non-test gene groups held out for validation")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seed fixing the gene-disjoint train/val partition")
    p.add_argument("--out-dir", required=True, help="run directory for artifacts")
    # --- model (LorisCoreV0Config knobs) -------------------------------------
    p.add_argument("--hidden-dim", type=int, default=128, help="stem / stage-1 tower width")
    p.add_argument("--d-model", type=int, default=None, help="stage-2 width (default: hidden-dim)")
    p.add_argument("--step-kernel-size", type=int, default=15, help="stem conv kernel size")
    p.add_argument("--n-down", type=int, default=3, help="U-Net downsampling levels")
    p.add_argument("--pool", choices=["softmax", "max", "mean"], default="softmax",
                   help="stride-2 downsample operator")
    p.add_argument("--n-transformer-layers", type=int, default=4, help="bottleneck transformer depth")
    p.add_argument("--n-heads", type=int, default=8, help="attention heads")
    p.add_argument("--mlp-ratio", type=int, default=4, help="transformer feed-forward expansion")
    p.add_argument("--activation", choices=["relu", "gelu", "silu"], default="gelu")
    p.add_argument("--norm", choices=["rmsnorm", "layernorm", "groupnorm", "batchnorm", "none"],
                   default="rmsnorm")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--max-stage2-len", type=int, default=2048, help="advisory bottleneck-length target")
    # --- loss ---------------------------------------------------------------
    p.add_argument("--aux-weight", type=float, default=0.3,
                   help="deep-supervision weight on the stage-1 auxiliary head")
    p.add_argument("--pos-weight", type=float, default=None,
                   help="BCE positive-class weight (both channels) for the pos/neg imbalance")
    # --- optimization -------------------------------------------------------
    p.add_argument("--max-epochs", type=int, default=20, help="max passes over train")
    p.add_argument("--max-steps", type=int, default=None,
                   help="optimizer-step cap for smoke tests (overrides epoch budget)")
    p.add_argument("--patience", type=int, default=5, help="epochs without val improvement")
    p.add_argument("--min-delta", type=float, default=0.0,
                   help="minimum objective gain to count as an improvement")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--effective-batch", type=int, default=64, help="post-accumulation batch")
    p.add_argument("--micro-batch", type=int, default=8, help="per-forward batch (GPU-sized)")
    p.add_argument("--val-batch", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--amp-dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--device", default="", help="torch device (default: cuda if available)")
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
    """Train one LorisCoreV0 from scratch on one arm and write all run artifacts."""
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

    # --- data (on-the-fly: tabix bed.gz + genome HDF5; no HDF5 build) ---------
    ds_kwargs = dict(
        bed_path=args.bed, genome_h5=args.genome_h5,
        window_size=args.window, flanking_size=args.flank,
        seed=args.split_seed, num_val_genes=args.num_val_genes,
    )
    train_ds = SpliceSiteBedDataset(split="train", **ds_kwargs)
    val_ds = SpliceSiteBedDataset(split="val", **ds_kwargs)
    logger.info("train windows=%d  val windows=%d  (bed=%s genome=%s)",
                len(train_ds), len(val_ds), train_ds.dataset, train_ds.genome)
    train_loader = DataLoader(
        train_ds, batch_size=args.micro_batch, shuffle=True, drop_last=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.val_batch, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=args.num_workers > 0,
    )

    # --- model / optim / schedule --------------------------------------------
    model, model_config = build_model(args, device)
    num_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = args.max_steps or steps_per_epoch * args.max_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    pos_weight = (
        torch.tensor([args.pos_weight, args.pos_weight], device=device)
        if args.pos_weight is not None else None
    )
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    logger.info("params=%d steps/epoch=%d total_steps=%d aux_weight=%.3f pos_weight=%s",
                num_params, steps_per_epoch, total_steps, args.aux_weight, args.pos_weight)

    # --- config.json (recipe knobs + model config) ---------------------------
    config = {
        "model": "loris_core_v0",
        "model_config": asdict(model_config),
        "bed": str(args.bed),
        "genome_h5": str(args.genome_h5),
        "window": args.window,
        "flank": args.flank,
        "num_val_genes": args.num_val_genes,
        "split_seed": args.split_seed,
        "aux_weight": args.aux_weight,
        "pos_weight": args.pos_weight,
        "optimizer": "adamw",
        "schedule": "cosine",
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
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # --- train loop ----------------------------------------------------------
    best_ckpt = out_dir / "best.pt"
    ledger = out_dir / "epoch_checkpoints.tsv"
    ledger.write_text("epoch\topt_step\tloss\tobjective\tval_top1L_donor\tval_top1L_acceptor\tis_best\n")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best = {"objective": -math.inf}
    best_epoch = 0
    wait = 0
    opt_step = 0
    t0 = time.time()
    for epoch in range(1, args.max_epochs + 1):
        opt_step, mean_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, bce, args.aux_weight, device,
            grad_accum, use_amp, amp_dtype, opt_step, args.max_steps,
        )
        val = validate(model, val_loader, device, use_amp, amp_dtype)
        improved = val["objective"] > best["objective"] + args.min_delta
        logger.info(
            "Val: epoch=%d opt_step=%d loss=%.4f objective=%.4f donor_top1L=%.4f "
            "acceptor_top1L=%.4f (n_true d/a=%d/%d)",
            epoch, opt_step, mean_loss, val["objective"], val["donor_top1L"],
            val["acceptor_top1L"], val["n_true_donor"], val["n_true_acceptor"],
        )
        with ledger.open("a") as fh:
            fh.write(f"{epoch}\t{opt_step}\t{mean_loss:.6f}\t{val['objective']:.6f}\t"
                     f"{val['donor_top1L']:.6f}\t{val['acceptor_top1L']:.6f}\t{int(improved)}\n")
        if improved:
            best = val
            best_epoch = epoch
            wait = 0
            save_checkpoint(
                best_ckpt, model,
                meta={
                    "objective": val["objective"],
                    "val_top1L_donor": val["donor_top1L"],
                    "val_top1L_acceptor": val["acceptor_top1L"],
                    "n_true_donor": val["n_true_donor"],
                    "n_true_acceptor": val["n_true_acceptor"],
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "config": config,
                },
            )
            logger.info("  new best objective=%.4f @ epoch %d -> %s",
                        best["objective"], epoch, best_ckpt)
        else:
            wait += 1
            logger.info("  no improvement (best=%.4f @ epoch %d); wait=%d/%d",
                        best["objective"], best_epoch, wait, args.patience)
        if wait >= args.patience:
            logger.info("early stop: patience %d reached at epoch %d", args.patience, epoch)
            break
        if args.max_steps is not None and opt_step >= args.max_steps:
            logger.info("stop: max_steps %d reached at epoch %d", args.max_steps, epoch)
            break

    # If the run never improved (e.g. a short smoke run), best.pt would be missing;
    # save the final model so downstream steps always find a checkpoint.
    if not best_ckpt.exists():
        save_checkpoint(best_ckpt, model, meta={"objective": best["objective"],
                                                "note": "no improving epoch; final model saved",
                                                "config": config})

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else 0.0
    )
    summary = {
        "objective": best["objective"] if math.isfinite(best["objective"]) else None,
        "val_top1L_donor": best.get("donor_top1L"),
        "val_top1L_acceptor": best.get("acceptor_top1L"),
        "n_true_donor": best.get("n_true_donor"),
        "n_true_acceptor": best.get("n_true_acceptor"),
        "best_epoch": best_epoch,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "wait_at_stop": wait,
        "num_params": num_params,
        "model": "loris_core_v0",
        "bed": str(args.bed),
        "genome_h5": str(args.genome_h5),
        "train_seconds": time.time() - t0,
        "peak_vram_mb": peak_vram_mb,
        "git_commit": _git_commit(),
        "out_dir": str(out_dir.resolve()),
        "best_ckpt": str(best_ckpt.resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("done: best objective=%.4f @ epoch %d in %.1fs (peak VRAM %.0f MB)",
                best["objective"], best_epoch, summary["train_seconds"], peak_vram_mb)


if __name__ == "__main__":
    main()
