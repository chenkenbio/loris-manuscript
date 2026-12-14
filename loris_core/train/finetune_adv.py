#!/usr/bin/env python3
r"""Domain-adversarial fine-tune loop for SpliceAI (DANN de-confounding; csp003).

A fork of :mod:`loris_core.train.finetune` (the "no adversary" single-domain loop) that
attaches a gradient-reversed auxiliary head to a warm-started
:class:`~loris_core.models.spliceai.SpliceAI` to strip a *coding* signal (codon phase or
coding-status) from the shared trunk while the splice head trains normally. Everything
from the base loop is reused verbatim -- AdamW + cosine + AMP, micro-batch + gradient
accumulation, early stop on held-out avg top-1L, the artifact set,
``build_model_from_init``, ``save_checkpoint`` -- with three additions:

1. The model is :class:`~loris_core.models.adversarial.AdversarialSpliceAI` wrapping the
   warm-started backbone; data is :class:`~loris_core.datasets.splice_bed_aux.SpliceSiteBedAuxDataset`
   (4-tuples with a per-base aux label).
2. Loss ``L = CE(splice_logits, label) + adv_weight * CE(aux_logits, aux_label)`` (both
   ``ignore_index=-100``). The GRL negates the *trunk* gradient of the second term; the
   aux head itself trains normally. ``grl.lambda_`` is set each optimizer step from
   :func:`~loris_core.models.adversarial.lambda_schedule` (``0`` for ``--adv-warmup-frac``
   of steps, then the DANN sigmoid ramp to ``--adv-lambda-max``). Set
   ``--adv-lambda-max 0`` for the GRCh38 lambda=0 **baseline**.
3. Model selection stays on the splice objective ``0.5 * (donor_top1L + acceptor_top1L)``;
   validation **additionally logs adversary accuracy** (a diagnostic -- expect it to fall
   toward chance, 1/3 for phase / class-prior for coding, as lambda ramps).

``best.pt`` is saved as the **clean** ``model.backbone`` (a vanilla ``SpliceAI`` the eval
skill loads unchanged); ``best.adv.pt`` is the full wrapper (for the phase/coding probe).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from loris_core.datasets.splice_bed_aux import SpliceSiteBedAuxDataset
from loris_core.models.adversarial import (
    AdversarialHead,
    AdversarialSpliceAI,
    GradientReversalLayer,
    lambda_schedule,
)
from loris_core.train.checkpoint import save_checkpoint
from loris_core.train.finetune import (
    ACCEPTOR_INDEX,
    DONOR_INDEX,
    IGNORE_INDEX,
    _git_commit,
    build_model_from_init,
    logger as _base_logger,
    set_seed,
)
from loris_core.utils.metrics import topk_accuracy

import logging

logger = logging.getLogger("loris_core.train.finetune_adv")


@torch.no_grad()
def validate(
    model: AdversarialSpliceAI,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Compute the splice objective (top-1L) **and** the adversary accuracy.

    The splice metrics are identical to :func:`loris_core.train.finetune.validate`
    (ranked top-1L over all non-ignore positions, ``objective = 0.5 * (donor + acceptor)``).
    The adversary accuracy is the per-position argmax accuracy of the aux head over all
    ``aux_label != -100`` positions -- the control signal that should fall toward chance
    as lambda ramps.
    """
    model.eval()
    labels_all: list[np.ndarray] = []
    donor_all: list[np.ndarray] = []
    acceptor_all: list[np.ndarray] = []
    aux_correct = 0
    aux_total = 0
    for seq, label, aux_label, _ in loader:
        seq = seq.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(seq)
        probs = torch.softmax(out.logits.float(), dim=-1)
        label = label.reshape(-1)
        keep = label != IGNORE_INDEX
        probs = probs.reshape(-1, probs.shape[-1])[keep.to(device)]
        labels_all.append(label[keep].numpy().astype(np.int8))
        donor_all.append(probs[:, DONOR_INDEX].float().cpu().numpy().astype(np.float32))
        acceptor_all.append(probs[:, ACCEPTOR_INDEX].float().cpu().numpy().astype(np.float32))
        # adversary accuracy over labeled positions
        aux_pred = out.aux_logits.argmax(dim=-1).reshape(-1).cpu()
        aux_label = aux_label.reshape(-1)
        aux_keep = aux_label != IGNORE_INDEX
        aux_correct += int((aux_pred[aux_keep] == aux_label[aux_keep]).sum())
        aux_total += int(aux_keep.sum())
    labels = np.concatenate(labels_all)
    donor_scores = np.concatenate(donor_all)
    acceptor_scores = np.concatenate(acceptor_all)
    donor_top1l = topk_accuracy((labels == DONOR_INDEX).astype(int), donor_scores)[1.0]
    acceptor_top1l = topk_accuracy((labels == ACCEPTOR_INDEX).astype(int), acceptor_scores)[1.0]
    model.train()
    return {
        "donor_top1L": float(donor_top1l),
        "acceptor_top1L": float(acceptor_top1l),
        "objective": 0.5 * (float(donor_top1l) + float(acceptor_top1l)),
        "n_true_donor": int((labels == DONOR_INDEX).sum()),
        "n_true_acceptor": int((labels == ACCEPTOR_INDEX).sum()),
        "adv_acc": (aux_correct / aux_total) if aux_total else float("nan"),
        "aux_n": aux_total,
    }


def train_one_epoch(
    model: AdversarialSpliceAI,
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
    total_steps: int,
    max_steps: int | None,
    *,
    adv_weight: float,
    adv_lambda_max: float,
    adv_gamma: float,
    adv_warmup_frac: float,
    max_grad_norm: float = 0.0,
) -> tuple[int, float, float, float]:
    """Run one adversarial training epoch (micro-batch + gradient accumulation).

    Sets ``model.grl.lambda_`` each micro-batch from the DANN schedule (constant within
    an accumulation window since ``opt_step`` is), then optimizes ``splice_loss +
    adv_weight * aux_loss``. Returns the updated optimizer-step count, the mean splice
    loss, the mean aux loss, and the last ``lambda`` used.
    """
    running_splice = 0.0
    running_aux = 0.0
    n_micro = 0
    n_aux_micro = 0
    last_lambda = 0.0
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    for seq, label, aux_label, _ in loader:
        model.grl.lambda_ = lambda_schedule(
            opt_step / max(1, total_steps), adv_lambda_max, adv_gamma, adv_warmup_frac
        )
        last_lambda = model.grl.lambda_
        seq = seq.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True).reshape(-1)
        aux_label = aux_label.to(device, non_blocking=True).reshape(-1)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(seq)
            splice_loss = criterion(out.logits.reshape(-1, out.logits.shape[-1]), label)
            aux_logits = out.aux_logits.reshape(-1, out.aux_logits.shape[-1])
            # CrossEntropyLoss(reduction="mean") over an all-ignored target is nan;
            # such micro-batches (UTR/intron-only mRNA windows, or ANY lncRNA window in
            # M3 -- phase-free by design) contribute splice signal but no aux signal, so
            # zero-out the aux term for them (keeps the loss finite; the AMP scaler would
            # otherwise treat the nan as a non-finite gradient and skip the whole step).
            has_aux = (aux_label != IGNORE_INDEX).any()
            if has_aux:
                aux_loss = criterion(aux_logits, aux_label)
            else:
                aux_loss = aux_logits.sum() * 0.0   # differentiable zero, no aux gradient
            loss = splice_loss + adv_weight * aux_loss
        scaler.scale(loss / grad_accum).backward()
        running_splice += float(splice_loss.detach())
        if has_aux:
            running_aux += float(aux_loss.detach())
            n_aux_micro += 1
        n_micro += 1
        accum_count += 1
        if accum_count == grad_accum:
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            opt_step += 1
            accum_count = 0
            if max_steps is not None and opt_step >= max_steps:
                break
    # flush a partial accumulation window at epoch end so no gradient is wasted
    if accum_count > 0 and not (max_steps is not None and opt_step >= max_steps):
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        opt_step += 1
    return (
        opt_step,
        running_splice / max(1, n_micro),
        running_aux / max(1, n_aux_micro),   # mean over micro-batches that had aux labels
        last_lambda,
    )


def parse_args() -> argparse.Namespace:
    """Parse the adversarial fine-tune CLI (base knobs + the ``--adv-*`` / ``--aux-*``)."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # --- base knobs (identical to loris_core.train.finetune) --------------------
    p.add_argument("--init-ckpt", required=True, help="self-describing warm-start *.init.pt")
    p.add_argument("--bed", required=True, help="tabix-indexed arm bed.gz (train+val drawn from it)")
    p.add_argument("--genome-h5", required=True, help="integer-encoded genome HDF5 (GenomeH5)")
    p.add_argument("--window", type=int, default=5000, help="model output-window length W")
    p.add_argument("--flank", type=int, default=5000, help="context nt per side (flanking_size)")
    p.add_argument("--num-val-genes", type=int, default=1000,
                   help="non-test gene groups held out for validation")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seed fixing the gene-disjoint train/val partition")
    p.add_argument("--out-dir", required=True, help="run directory for artifacts")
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
    # --- adversarial knobs ----------------------------------------------------
    p.add_argument("--aux-mode", choices=["phase", "coding", "cds_vs_lnc"], required=True,
                   help="phase = codon frame 0/1/2 (ORF track); "
                        "coding = CDS vs non-coding exon (UTR+lncRNA, exon-type track); "
                        "cds_vs_lnc = CDS vs lncRNA-exon, mRNA UTR ignored (cds_vs_lnc track)")
    p.add_argument("--aux-track", required=True,
                   help="aux HDF5 track: ORF track (phase) or exon-type track (coding)")
    p.add_argument("--adv-lambda-max", type=float, default=1.0,
                   help="max gradient-reversal weight (0 = baseline: no trunk adversary)")
    p.add_argument("--adv-gamma", type=float, default=10.0, help="DANN sigmoid steepness")
    p.add_argument("--adv-warmup-frac", type=float, default=0.1,
                   help="fraction of steps with lambda=0 (head warms up on a static trunk)")
    p.add_argument("--adv-weight", type=float, default=1.0,
                   help="constant scale on the whole aux-loss term (keep ~1 for a strong head)")
    p.add_argument("--max-grad-norm", type=float, default=0.0,
                   help="clip global grad-norm before each optimizer step (0 = off); "
                        "stabilizes adversarial training against aux-loss blow-ups")
    p.add_argument("--aux-mid", type=int, default=64, help="aux head 1x1-conv bottleneck width")
    return p.parse_args()


def main() -> None:
    """Adversarially fine-tune one warm-start and write all run artifacts."""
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

    # --- data (on-the-fly: tabix bed.gz + genome HDF5 + aux track; no HDF5 build) --
    ds_kwargs = dict(
        bed_path=args.bed, genome_h5=args.genome_h5,
        window_size=args.window, flanking_size=args.flank,
        seed=args.split_seed, num_val_genes=args.num_val_genes,
        aux_mode=args.aux_mode, aux_track=args.aux_track,
    )
    train_ds = SpliceSiteBedAuxDataset(split="train", **ds_kwargs)
    val_ds = SpliceSiteBedAuxDataset(split="val", **ds_kwargs)
    n_aux_classes = train_ds.n_aux_classes
    logger.info("train windows=%d  val windows=%d  aux_mode=%s (n_aux=%d, track=%s)",
                len(train_ds), len(val_ds), args.aux_mode, n_aux_classes,
                Path(args.aux_track).name)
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

    # --- model (warm-started backbone + GRL + aux head) / optim / schedule -----
    backbone, init_meta = build_model_from_init(args.init_ckpt, device)
    aux_head = AdversarialHead(
        n_aux_classes=n_aux_classes, hidden=backbone.config.hidden_size, mid=args.aux_mid
    )
    model = AdversarialSpliceAI(backbone, aux_head, GradientReversalLayer(0.0)).to(device).train()
    num_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = args.max_steps or steps_per_epoch * args.max_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    logger.info("params=%d steps/epoch=%d total_steps=%d init_meta=%s",
                num_params, steps_per_epoch, total_steps,
                {k: init_meta.get(k) for k in ("family", "member", "source")})

    # --- config.json (recipe knobs) ------------------------------------------
    config = {
        "init_ckpt": str(args.init_ckpt),
        "bed": str(args.bed),
        "genome_h5": str(args.genome_h5),
        "aux_mode": args.aux_mode,
        "aux_track": str(args.aux_track),
        "n_aux_classes": n_aux_classes,
        "adv_lambda_max": args.adv_lambda_max,
        "adv_gamma": args.adv_gamma,
        "adv_warmup_frac": args.adv_warmup_frac,
        "adv_weight": args.adv_weight,
        "max_grad_norm": args.max_grad_norm,
        "aux_mid": args.aux_mid,
        "window": args.window,
        "flank": args.flank,
        "num_val_genes": args.num_val_genes,
        "split_seed": args.split_seed,
        "model": "vanilla",
        "flanking": int(getattr(backbone, "flanking_size", 5000)),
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

    # --- fine-tune loop ------------------------------------------------------
    best_ckpt = out_dir / "best.pt"          # clean backbone (vanilla SpliceAI)
    best_adv_ckpt = out_dir / "best.adv.pt"  # full wrapper (for the probe)
    ledger = out_dir / "epoch_checkpoints.tsv"
    ledger.write_text(
        "epoch\topt_step\tlambda\tsplice_loss\taux_loss\tobjective\t"
        "val_top1L_donor\tval_top1L_acceptor\tadv_acc\tis_best\n"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best = {"objective": -math.inf}
    best_epoch = 0
    epoch = 0
    wait = 0
    opt_step = 0
    last_val: dict[str, float] = {}
    t0 = time.time()
    for epoch in range(1, args.max_epochs + 1):
        opt_step, splice_loss, aux_loss, last_lambda = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, device,
            grad_accum, use_amp, amp_dtype, opt_step, total_steps, args.max_steps,
            adv_weight=args.adv_weight, adv_lambda_max=args.adv_lambda_max,
            adv_gamma=args.adv_gamma, adv_warmup_frac=args.adv_warmup_frac,
            max_grad_norm=args.max_grad_norm,
        )
        val = validate(model, val_loader, device, use_amp, amp_dtype)
        last_val = val
        improved = val["objective"] > best["objective"] + args.min_delta
        logger.info(
            "Val: epoch=%d opt_step=%d lambda=%.3f splice_loss=%.4f aux_loss=%.4f "
            "objective=%.4f donor_top1L=%.4f acceptor_top1L=%.4f adv_acc=%.4f "
            "(aux_n=%d, n_true d/a=%d/%d)",
            epoch, opt_step, last_lambda, splice_loss, aux_loss, val["objective"],
            val["donor_top1L"], val["acceptor_top1L"], val["adv_acc"], val["aux_n"],
            val["n_true_donor"], val["n_true_acceptor"],
        )
        with ledger.open("a") as fh:
            fh.write(f"{epoch}\t{opt_step}\t{last_lambda:.6f}\t{splice_loss:.6f}\t"
                     f"{aux_loss:.6f}\t{val['objective']:.6f}\t{val['donor_top1L']:.6f}\t"
                     f"{val['acceptor_top1L']:.6f}\t{val['adv_acc']:.6f}\t{int(improved)}\n")
        if improved:
            best = val
            best_epoch = epoch
            wait = 0
            ckpt_meta = {
                "objective": val["objective"],
                "val_top1L_donor": val["donor_top1L"],
                "val_top1L_acceptor": val["acceptor_top1L"],
                "adv_acc": val["adv_acc"],
                "aux_mode": args.aux_mode,
                "adv_lambda_max": args.adv_lambda_max,
                "epoch": epoch,
                "opt_step": opt_step,
                "init": init_meta,
                "config": config,
            }
            # best.pt = clean vanilla SpliceAI (eval / csp001 tooling loads it unchanged)
            save_checkpoint(best_ckpt, model.backbone, meta=ckpt_meta)
            # best.adv.pt = full wrapper (self-describing; for the phase/coding probe)
            save_checkpoint(best_adv_ckpt, model, meta=ckpt_meta)
            logger.info("  new best objective=%.4f @ epoch %d -> %s (+%s)",
                        best["objective"], epoch, best_ckpt.name, best_adv_ckpt.name)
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

    # If the run never improved (e.g. a 20-step smoke run), best.pt would be missing;
    # save the final model so downstream steps always find a checkpoint.
    if not best_ckpt.exists():
        fallback_meta = {"objective": best["objective"],
                         "note": "no improving epoch; final model saved",
                         "aux_mode": args.aux_mode, "adv_lambda_max": args.adv_lambda_max,
                         "adv_acc": last_val.get("adv_acc"),
                         "init": init_meta, "config": config}
        save_checkpoint(best_ckpt, model.backbone, meta=fallback_meta)
        save_checkpoint(best_adv_ckpt, model, meta=fallback_meta)

    # Always also save the FINAL-epoch model. For adversarial runs the best-objective
    # epoch is the lambda~0 warmup (== baseline), so best.pt is NOT de-confounded; the
    # de-confounded model lives at the last (plateau) epoch. Save it explicitly so the
    # probe/eval can load the actually-de-confounded weights.
    last_ckpt = out_dir / "last.pt"
    last_adv_ckpt = out_dir / "last.adv.pt"
    last_meta = {"objective": last_val.get("objective"),
                 "adv_acc": last_val.get("adv_acc"),
                 "epoch": epoch,
                 "note": "final-epoch model (de-confounded plateau for adversarial runs)",
                 "aux_mode": args.aux_mode, "adv_lambda_max": args.adv_lambda_max,
                 "init": init_meta, "config": config}
    save_checkpoint(last_ckpt, model.backbone, meta=last_meta)
    save_checkpoint(last_adv_ckpt, model, meta=last_meta)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else 0.0
    )
    summary = {
        "objective": best["objective"] if math.isfinite(best["objective"]) else None,
        "val_top1L_donor": best.get("donor_top1L"),
        "val_top1L_acceptor": best.get("acceptor_top1L"),
        "best_adv_acc": best.get("adv_acc"),
        "final_adv_acc": last_val.get("adv_acc"),
        "n_true_donor": best.get("n_true_donor"),
        "n_true_acceptor": best.get("n_true_acceptor"),
        "best_epoch": best_epoch,
        "last_epoch": epoch,
        "last_objective": last_val.get("objective"),
        "last_ckpt": str(last_ckpt.resolve()),
        "last_adv_ckpt": str(last_adv_ckpt.resolve()),
        "aux_mode": args.aux_mode,
        "aux_track": str(args.aux_track),
        "adv_lambda_max": args.adv_lambda_max,
        "adv_gamma": args.adv_gamma,
        "adv_warmup_frac": args.adv_warmup_frac,
        "adv_weight": args.adv_weight,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "wait_at_stop": wait,
        "num_params": num_params,
        "family": init_meta.get("family"),
        "member": init_meta.get("member"),
        "source": init_meta.get("source"),
        "init_ckpt": str(args.init_ckpt),
        "bed": str(args.bed),
        "genome_h5": str(args.genome_h5),
        "train_seconds": time.time() - t0,
        "peak_vram_mb": peak_vram_mb,
        "git_commit": _git_commit(),
        "out_dir": str(out_dir.resolve()),
        "best_ckpt": str(best_ckpt.resolve()),
        "best_adv_ckpt": str(best_adv_ckpt.resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("done: best objective=%.4f @ epoch %d (adv_acc best=%.4f final=%.4f) "
                "in %.1fs (peak VRAM %.0f MB)",
                best["objective"], best_epoch, best.get("adv_acc", float("nan")),
                last_val.get("adv_acc", float("nan")), summary["train_seconds"], peak_vram_mb)


if __name__ == "__main__":
    # keep the base module logger quiet-duplicate-free: it shares the root config
    _base_logger.setLevel(logging.INFO)
    main()
