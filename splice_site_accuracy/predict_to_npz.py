#!/usr/bin/env python3
r"""Score a test split into a transient ``.npz`` for the eval skill.

Loads one or more self-describing checkpoints (``best.pt`` / ``*.init.pt``), scores a
:class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset` **test** split on the fly,
and writes an ``.npz`` of raw arrays consumed by
``loris_evaluate_splice_site_prediction``:

* ``y_true`` ``(N,)`` int8 -- class id per evaluated position (``0 none / 1 donor /
  2 acceptor``), over every window position with ``label != -100``.
* ``y_prob`` ``(N, 3)`` float16 -- softmax probabilities (rank metrics are invariant
  to the float16 downcast).

Passing **several** checkpoints averages their softmax probabilities into a single
family-mean **ensemble** prediction -- and does so in ONE dataset pass (each window's
sequence is fetched once and forwarded through every member), since the on-the-fly
genome I/O, not the CNN forward, is the bottleneck.

``--per-member`` keeps the members **separate** in that same single pass: it writes
``y_prob`` ``(N, M, 3)`` (member axis in the middle) plus ``members`` ``(M,)`` (per-member
labels), so a downstream metric can report per-seed **mean +- std** across the M members
and recover the ensemble as ``y_prob.mean(axis=1)``. Default (off) is unchanged: the
float32-summed, float16-stored family-mean ``y_prob`` ``(N, 3)``.

The npz is deliberately transient (float16, one model at a time): the caller
(``run_eval.sh``) deletes it right after the eval-skill row is produced.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from loris_core.datasets.splice_bed import SpliceSiteBedDataset
from loris_core.train.checkpoint import load_model

logger = logging.getLogger("predict_to_npz")

IGNORE_INDEX = -100


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True,
                   help="one checkpoint (single model) or many (family-mean ensemble)")
    p.add_argument("--bed", required=True, help="tabix bed.gz of the TEST arm")
    p.add_argument("--ignore-bed", default=None,
                   help="optional BED of sites to mask as -100 (ignore); e.g. csp012 "
                        "liftOver train-leaks. Excludes them without making them negatives.")
    p.add_argument("--mask-bed", default=None,
                   help="optional stranded intervals (chrom start end strand) set to ignore "
                        "(SpliceSiteBedDataset mask_bed_path); e.g. csp027's off-target mask "
                        "for a 'clean' row. Windows left fully ignored are dropped.")
    p.add_argument("--label-tile", type=int, default=None,
                   help="label only positions a window-T tiling would label "
                        "(SpliceSiteBedDataset label_tile), so a large --window scores the "
                        "same labelled set as --window T")
    p.add_argument("--per-member", action="store_true",
                   help="keep each ensemble member's softmax SEPARATE instead of averaging: "
                        "write y_prob (N, M, 3) + members (M,) in one dataset pass, so a metric "
                        "can report per-seed mean+-std (and recover the ensemble as the member "
                        "mean). Default off = the single family-mean ensemble y_prob (N, 3).")
    p.add_argument("--genome-h5", required=True, help="integer-encoded genome HDF5")
    p.add_argument("--out-npz", required=True, help="output .npz (transient)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--window", type=int, default=5000)
    p.add_argument("--flank", type=int, default=5000)
    p.add_argument("--num-val-genes", type=int, default=1000)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit-windows", type=int, default=None,
                   help="score only the first N windows (plumbing checks only)")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--amp-dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--device", default="")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    use_amp = (not args.no_amp) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16

    models = [load_model(c, map_location=str(device)) for c in args.ckpt]
    for m in models:
        m.eval()
    logger.info("loaded %d model(s): %s", len(models), ", ".join(Path(c).name for c in args.ckpt))

    ds = SpliceSiteBedDataset(
        bed_path=args.bed, genome_h5=args.genome_h5, split=args.split,
        window_size=args.window, flanking_size=args.flank,
        seed=args.split_seed, num_val_genes=args.num_val_genes,
        ignore_bed_path=args.ignore_bed, mask_bed_path=args.mask_bed,
        label_tile=args.label_tile,
    )
    if args.limit_windows is not None:
        ds.samples = ds.samples[: args.limit_windows]
        ds.n = len(ds.samples)
    logger.info("scoring %s split: %d windows (bed=%s)", args.split, len(ds), ds.dataset)
    loader = DataLoader(
        ds, batch_size=args.micro_batch, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    y_true_chunks: list[np.ndarray] = []
    y_prob_chunks: list[np.ndarray] = []
    n_windows = 0
    for seq, label, _ in loader:
        seq = seq.to(device, non_blocking=True)
        label = label.reshape(-1)                         # (B*W,)
        keep = label != IGNORE_INDEX
        keep_dev = keep.to(device)
        y_true_chunks.append(label[keep].numpy().astype(np.int8))
        if args.per_member:
            # keep each member's softmax separate -> (n_keep, M, 3); same single I/O pass
            member_probs = []
            for m in models:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = m(seq).logits                # (B, W, 3)
                p = torch.softmax(logits.float(), dim=-1).reshape(-1, 3)
                member_probs.append(p[keep_dev].to(torch.float16).cpu().numpy())
            y_prob_chunks.append(np.stack(member_probs, axis=1))  # (n_keep, M, 3)
        else:
            prob_sum = None
            for m in models:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = m(seq).logits                # (B, W, 3)
                p = torch.softmax(logits.float(), dim=-1)
                prob_sum = p if prob_sum is None else prob_sum + p
            probs = (prob_sum / len(models)).reshape(-1, 3)   # (B*W, 3)
            y_prob_chunks.append(probs[keep_dev].to(torch.float16).cpu().numpy())
        n_windows += seq.shape[0]

    y_true = np.concatenate(y_true_chunks)
    y_prob = np.concatenate(y_prob_chunks)
    out = Path(args.out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.per_member:
        # per-member label: FT arms are <m>/best.pt (training run) or <model>/<model>.<m>.pt
        # (release), base is spliceai_<m>.init.pt
        members = np.array([
            (Path(c).parent.name if Path(c).name == "best.pt"
             else Path(c).stem.removeprefix(Path(c).parent.name + "."))
            for c in args.ckpt
        ])
        np.savez(out, y_true=y_true, y_prob=y_prob, members=members)
    else:
        np.savez(out, y_true=y_true, y_prob=y_prob)
    n_don = int((y_true == 1).sum())
    n_acc = int((y_true == 2).sum())
    logger.info("wrote %s  N=%d y_prob%s (donor=%d acceptor=%d)  %.1fs",
                out, y_true.shape[0], tuple(y_prob.shape), n_don, n_acc, time.time() - t0)


if __name__ == "__main__":
    main()
