#!/usr/bin/env python3
r"""Two-domain trainer for :class:`loris_core.models.loris_core_conv2k.LorisCoreConv2k`.

One reusable script; the two-stage recipe (joint ``mRNA + lncRNA`` -> ``lncRNA``-only)
is two *invocations* (per the single-target CLAUDE.md rule). Splice sites are drawn
**on-the-fly** from one or more tabix ``bed.gz`` files via
:class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset` (no HDF5 build).

The loop mirrors :mod:`loris_core.train.finetune` / :mod:`loris_core.train.train_loris_core_v0`
(AdamW + cosine + AMP, micro-batch + gradient accumulation, early stopping, the same
``train.log`` / ``config.json`` / ``summary.json`` / ``epoch_checkpoints.tsv`` artifacts);
the differences serve the 2-stage lncRNA-specialization design:

* **Model** is built from CLI knobs (:class:`LorisCoreConv2kConfig`) for stage 1, or
  warm-started from a stage-1 ``best.pt`` via ``--init`` (architecture-agnostic
  :func:`loris_core.train.checkpoint.load_model`) for stage 2.
* **Train data** is a :class:`torch.utils.data.ConcatDataset` over the ``--train-bed``
  arms (stage 1 = ``mRNA`` + ``lncRNA``; stage 2 = ``lncRNA`` only).
* **Loss** is the 3-class softmax ``CrossEntropyLoss(ignore_index=-100)`` over the
  ``(B, W, 3)`` logits (SpliceAI convention; class order ``{0 none, 1 donor, 2 acceptor}``).
* **Validation & monitor** run **two** per-domain val loaders (mRNA, lncRNA). Per class
  it computes top-1L (``K = n_pos``, so precision == recall), then::

      mrna_score = 0.5 * (mrna_donor_top1L + mrna_acceptor_top1L)
      lnc_score  = 0.5 * (lnc_donor_top1L  + lnc_acceptor_top1L)
      monitor    = sqrt(mrna_score * lnc_score)   # gmean of the two per-domain means

  **Best checkpoint = max ``monitor``** (both stages). ``--save-every-epoch`` also
  writes ``epoch_XXX.pt`` (stage 2, for watching the layer-1 PWMs emerge).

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
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from loris_core.datasets.splice_bed import SpliceSiteBedDataset
from loris_core.models.loris_core_conv2k import (
    ATROUS_RATE,
    KERNEL_SIZE,
    LorisCoreConv2k,
    LorisCoreConv2kConfig,
)
from loris_core.train.checkpoint import load_checkpoint, save_checkpoint
from loris_core.utils.metrics import topk_accuracy

logger = logging.getLogger("loris_core.train.train_conv2k")

#: Class indices in the 3-class SpliceAI-style head (loris_core / tsplice order).
DONOR_INDEX = 1
ACCEPTOR_INDEX = 2
IGNORE_INDEX = -100

#: Selectable residual-stack presets ``(kernel_size, atrous_rate)`` for ``--schedule``.
#: ``2k`` reuses :data:`LorisCoreConv2k`'s own default tuples (12 units, 3 dilation
#: groups, RF 2000) so a run without ``--schedule`` builds a byte-identical config; ``10k``
#: appends SpliceAI's original 4th dilation group (16 units, RF 10000, flank 5000).
SCHEDULES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "2k": (KERNEL_SIZE, ATROUS_RATE),
    "10k": (
        (11, 11, 11, 11, 11, 11, 11, 11, 21, 21, 21, 21, 41, 41, 41, 41),
        (1, 1, 1, 1, 4, 4, 4, 4, 10, 10, 10, 10, 25, 25, 25, 25),
    ),
}


def set_seed(seed: int) -> None:
    """Seed Python / NumPy / torch RNGs for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args: argparse.Namespace, device: torch.device) -> tuple[LorisCoreConv2k, dict[str, Any]]:
    """Build a :class:`LorisCoreConv2k` -- from CLI knobs, or warm-started from ``--init``.

    With ``--init`` set (stage 2), the model architecture is inherited from the
    checkpoint's own config (architecture-agnostic reload) and the CLI arch knobs are
    ignored; the checkpoint ``meta`` is returned for provenance. Otherwise (stage 1) the
    model is built from scratch from the CLI knobs and an empty meta is returned.
    """
    if args.init:
        payload = load_checkpoint(args.init, map_location="cpu")
        model = LorisCoreConv2k.from_config(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        logger.info("warm-start from %s (config=%s)", args.init, payload["config"])
        return model.to(device).train(), dict(payload.get("meta", {}))
    kernel_size, atrous_rate = SCHEDULES[args.schedule]
    config = LorisCoreConv2kConfig(
        hidden_size=args.hidden,
        first_kernel_size=args.first_kernel,
        kernel_size=kernel_size,
        atrous_rate=atrous_rate,
        norm=args.norm,
        num_classes=3,
        flanking_size=args.flank,
    )
    model = LorisCoreConv2k(config).to(device).train()
    return model, {}


@torch.no_grad()
def validate_domain(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Average top-1L donor/acceptor accuracy over one domain's val split (3-class softmax).

    Flattens every non-ignore window position, ranks by the per-class softmax
    probability, and reports top-1L (``K = n_pos``) for donor (class 1) and acceptor
    (class 2). ``mean = 0.5 * (donor_top1L + acceptor_top1L)``.
    """
    model.eval()
    labels_all: list[np.ndarray] = []
    donor_all: list[np.ndarray] = []
    acceptor_all: list[np.ndarray] = []
    for seq, label, _ in loader:
        seq = seq.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(seq).logits            # (B, W, 3)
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
    donor_top1l = topk_accuracy((labels == DONOR_INDEX).astype(int), donor_scores)[1.0]
    acceptor_top1l = topk_accuracy((labels == ACCEPTOR_INDEX).astype(int), acceptor_scores)[1.0]
    model.train()
    return {
        "donor_top1L": float(donor_top1l),
        "acceptor_top1L": float(acceptor_top1l),
        "mean": 0.5 * (float(donor_top1l) + float(acceptor_top1l)),
        "n_true_donor": int((labels == DONOR_INDEX).sum()),
        "n_true_acceptor": int((labels == ACCEPTOR_INDEX).sum()),
    }


def _gmean_monitor(mrna_mean: float, lnc_mean: float) -> float:
    """Geometric mean of the two per-domain means, guarding NaN / non-positive to 0.

    A domain mean is NaN when its class is degenerate on the val split; a 0 there would
    make the product 0. Guarding to 0.0 (rather than propagating NaN) keeps the monitor
    orderable so a genuinely-improving epoch is never masked by a NaN comparison.
    """
    if not (math.isfinite(mrna_mean) and math.isfinite(lnc_mean)):
        return 0.0
    if mrna_mean <= 0.0 or lnc_mean <= 0.0:
        return 0.0
    return math.sqrt(mrna_mean * lnc_mean)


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
        label = label.to(device, non_blocking=True).reshape(-1)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(seq).logits                       # (B, W, 3)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), label)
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
    """Parse the conv2k trainer CLI."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # --- data ---------------------------------------------------------------
    p.add_argument("--train-bed", required=True, nargs="+",
                   help="one or more tabix bed.gz arms -> ConcatDataset (stage1: mRNA lncRNA)")
    p.add_argument("--val-bed-mrna", required=True, help="mRNA arm bed.gz for per-domain val")
    p.add_argument("--val-bed-lncrna", required=True, help="lncRNA arm bed.gz for per-domain val")
    p.add_argument("--genome-h5", required=True, help="integer-encoded genome HDF5 (GenomeH5)")
    p.add_argument("--window", type=int, default=5000, help="model output-window length W")
    p.add_argument("--flank", type=int, default=1000, help="context nt per side (flanking_size)")
    p.add_argument("--num-val-genes", type=int, default=1000,
                   help="non-test gene groups held out for validation (per arm)")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seed fixing the gene-disjoint train/val partition")
    p.add_argument("--out-dir", required=True, help="run directory for artifacts")
    # --- model (LorisCoreConv2kConfig knobs; ignored when --init is set) -------
    p.add_argument("--schedule", choices=list(SCHEDULES), default="2k",
                   help="residual-stack preset: 2k (12 units, RF 2000) or 10k "
                        "(16 units / SpliceAI's full 4-group stack, RF 10000)")
    p.add_argument("--hidden", type=int, default=64, help="residual-trunk width / PWM-filter count")
    p.add_argument("--first-kernel", type=int, default=11, help="motif-scanning first-conv kernel")
    p.add_argument("--norm", choices=["rmsnorm", "layernorm", "batchnorm", "none"],
                   default="rmsnorm", help="pre-activation normalization")
    p.add_argument("--init", default=None,
                   help="warm-start ckpt (stage-2): rebuild + load via checkpoint.load_model")
    # --- optimization -------------------------------------------------------
    p.add_argument("--max-epochs", type=int, default=100, help="max passes over train")
    p.add_argument("--max-steps", type=int, default=None,
                   help="optimizer-step cap for smoke tests (overrides epoch budget)")
    p.add_argument("--patience", type=int, default=5, help="epochs without monitor improvement")
    p.add_argument("--min-delta", type=float, default=0.0,
                   help="minimum monitor gain to count as an improvement")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--effective-batch", type=int, default=64, help="post-accumulation batch")
    p.add_argument("--micro-batch", type=int, default=16, help="per-forward batch (GPU-sized)")
    p.add_argument("--val-batch", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every-epoch", action="store_true",
                   help="also write epoch_XXX.pt each epoch (stage 2: PWM-emergence analysis)")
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
    """Train one LorisCoreConv2k (stage 1 or stage 2) and write all run artifacts."""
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
        genome_h5=args.genome_h5, window_size=args.window, flanking_size=args.flank,
        seed=args.split_seed, num_val_genes=args.num_val_genes,
    )
    train_parts = [
        SpliceSiteBedDataset(split="train", bed_path=bed, **ds_kwargs) for bed in args.train_bed
    ]
    train_ds: Any = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    val_mrna = SpliceSiteBedDataset(split="val", bed_path=args.val_bed_mrna, **ds_kwargs)
    val_lnc = SpliceSiteBedDataset(split="val", bed_path=args.val_bed_lncrna, **ds_kwargs)
    logger.info("train windows=%d (%s)  val mRNA=%d  val lncRNA=%d",
                len(train_ds), " + ".join(f"{p.dataset}:{len(p)}" for p in train_parts),
                len(val_mrna), len(val_lnc))

    loader_kw = dict(num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.micro_batch, shuffle=True,
                              drop_last=False, **loader_kw)
    val_mrna_loader = DataLoader(val_mrna, batch_size=args.val_batch, shuffle=False, **loader_kw)
    val_lnc_loader = DataLoader(val_lnc, batch_size=args.val_batch, shuffle=False, **loader_kw)

    # --- model / optim / schedule --------------------------------------------
    model, init_meta = build_model(args, device)
    model_config = model.config_dict()
    num_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = args.max_steps or steps_per_epoch * args.max_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    logger.info("params=%d steps/epoch=%d total_steps=%d model_config=%s init=%s",
                num_params, steps_per_epoch, total_steps, model_config, args.init)

    # --- config.json (recipe knobs + model config) ---------------------------
    config = {
        "model": "loris_core_conv2k",
        "model_config": model_config,
        "train_bed": [str(b) for b in args.train_bed],
        "val_bed_mrna": str(args.val_bed_mrna),
        "val_bed_lncrna": str(args.val_bed_lncrna),
        "genome_h5": str(args.genome_h5),
        "window": args.window,
        "flank": args.flank,
        "num_val_genes": args.num_val_genes,
        "split_seed": args.split_seed,
        "init": str(args.init) if args.init else None,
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
        "save_every_epoch": args.save_every_epoch,
        "monitor": "gmean(0.5*(mrna_d+mrna_a), 0.5*(lnc_d+lnc_a))",
        "seed": args.seed,
        "amp": use_amp,
        "amp_dtype": args.amp_dtype,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # --- train loop ----------------------------------------------------------
    best_ckpt = out_dir / "best.pt"
    ledger = out_dir / "epoch_checkpoints.tsv"
    ledger.write_text(
        "epoch\topt_step\tloss\tmonitor\tmrna_donor_top1L\tmrna_acceptor_top1L\t"
        "lnc_donor_top1L\tlnc_acceptor_top1L\tis_best\n"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best: dict[str, Any] = {"monitor": -math.inf}
    best_epoch = 0
    wait = 0
    opt_step = 0
    t0 = time.time()
    for epoch in range(1, args.max_epochs + 1):
        opt_step, mean_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, device,
            grad_accum, use_amp, amp_dtype, opt_step, args.max_steps,
        )
        mrna = validate_domain(model, val_mrna_loader, device, use_amp, amp_dtype)
        lnc = validate_domain(model, val_lnc_loader, device, use_amp, amp_dtype)
        monitor = _gmean_monitor(mrna["mean"], lnc["mean"])
        improved = monitor > best["monitor"] + args.min_delta
        logger.info(
            "Val: epoch=%d opt_step=%d loss=%.4f monitor=%.4f | mRNA d/a=%.4f/%.4f "
            "(mean %.4f) | lncRNA d/a=%.4f/%.4f (mean %.4f)",
            epoch, opt_step, mean_loss, monitor,
            mrna["donor_top1L"], mrna["acceptor_top1L"], mrna["mean"],
            lnc["donor_top1L"], lnc["acceptor_top1L"], lnc["mean"],
        )
        with ledger.open("a") as fh:
            fh.write(f"{epoch}\t{opt_step}\t{mean_loss:.6f}\t{monitor:.6f}\t"
                     f"{mrna['donor_top1L']:.6f}\t{mrna['acceptor_top1L']:.6f}\t"
                     f"{lnc['donor_top1L']:.6f}\t{lnc['acceptor_top1L']:.6f}\t{int(improved)}\n")

        epoch_meta = {
            "epoch": epoch, "opt_step": opt_step, "monitor": monitor,
            "mrna": mrna, "lncrna": lnc, "init": init_meta, "config": config,
        }
        if args.save_every_epoch:
            save_checkpoint(out_dir / f"epoch_{epoch:03d}.pt", model, meta=epoch_meta)
        if improved:
            best = {"monitor": monitor, "epoch": epoch, "opt_step": opt_step,
                    "mrna": mrna, "lncrna": lnc}
            best_epoch = epoch
            wait = 0
            save_checkpoint(best_ckpt, model, meta=epoch_meta)
            logger.info("  new best monitor=%.4f @ epoch %d -> %s", monitor, epoch, best_ckpt)
        else:
            wait += 1
            logger.info("  no improvement (best=%.4f @ epoch %d); wait=%d/%d",
                        best["monitor"], best_epoch, wait, args.patience)
        if wait >= args.patience:
            logger.info("early stop: patience %d reached at epoch %d", args.patience, epoch)
            break
        if args.max_steps is not None and opt_step >= args.max_steps:
            logger.info("stop: max_steps %d reached at epoch %d", args.max_steps, epoch)
            break

    # If the run never improved (e.g. a short smoke run), best.pt would be missing;
    # save the final model so downstream steps always find a checkpoint.
    if not best_ckpt.exists():
        save_checkpoint(best_ckpt, model, meta={"monitor": best["monitor"],
                                                "note": "no improving epoch; final model saved",
                                                "init": init_meta, "config": config})

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else 0.0
    )
    summary = {
        "monitor": best["monitor"] if math.isfinite(best["monitor"]) else None,
        "best_epoch": best_epoch,
        "mrna": best.get("mrna"),
        "lncrna": best.get("lncrna"),
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "wait_at_stop": wait,
        "num_params": num_params,
        "model": "loris_core_conv2k",
        "model_config": model_config,
        "train_bed": [str(b) for b in args.train_bed],
        "genome_h5": str(args.genome_h5),
        "init": str(args.init) if args.init else None,
        "train_seconds": time.time() - t0,
        "peak_vram_mb": peak_vram_mb,
        "git_commit": _git_commit(),
        "out_dir": str(out_dir.resolve()),
        "best_ckpt": str(best_ckpt.resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("done: best monitor=%.4f @ epoch %d in %.1fs (peak VRAM %.0f MB)",
                best["monitor"], best_epoch, summary["train_seconds"], peak_vram_mb)


if __name__ == "__main__":
    main()
