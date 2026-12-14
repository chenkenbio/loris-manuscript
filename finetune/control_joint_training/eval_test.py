#!/usr/bin/env python3
"""Score every saved checkpoint of one joint-base run on each domain's test split.

For each ``<prefix>.*.pt`` in ``--run-dir`` (``<prefix>`` = the run-dir name, e.g.
``joint-base.s0``), rebuild the model and call :func:`loris_core.train.finetune.validate`
on ``SpliceSiteBedDataset(split="test")`` of every ``--bed`` (exact AP, approximate AP,
top-1L + site counts; no new metric code). Adds a ``composite`` row per checkpoint:
geometric mean across domains of every metric, sum of every count.

Writes ``<run-dir>/test_metrics.tsv`` (one row per checkpoint x domain; ``--out`` to override,
e.g. a second test BED). Without ``summary.json`` (e.g. a pseudo-run of released weights) every
checkpoint is scored with an empty ``selected_by``; ``--selected-only`` scores only the checkpoints
named in ``summary.json`` ``per_selector``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shlex
import sys
import time
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import DataLoader, Subset

from loris_core.datasets.splice_bed import SpliceSiteBedDataset
from loris_core.train.checkpoint import load_checkpoint, load_model
from loris_core.train.finetune import validate

logger = logging.getLogger("eval_test")

METRICS = ["ap", "donor_ap", "acceptor_ap", "aap", "donor_aap", "acceptor_aap",
           "top1L", "donor_top1L", "acceptor_top1L"]
COUNTS = ["n_donor", "n_acceptor", "n_sites", "n_positions"]


def domain_row(m: dict[str, float]) -> dict[str, float]:
    """Flatten one :func:`validate` result into the TSV metric/count columns."""
    return {
        "ap": 0.5 * (m["donor_ap"] + m["acceptor_ap"]),
        "donor_ap": m["donor_ap"],
        "acceptor_ap": m["acceptor_ap"],
        "aap": 0.5 * (m["donor_aap"] + m["acceptor_aap"]),
        "donor_aap": m["donor_aap"],
        "acceptor_aap": m["acceptor_aap"],
        "top1L": 0.5 * (m["donor_top1L"] + m["acceptor_top1L"]),
        "donor_top1L": m["donor_top1L"],
        "acceptor_top1L": m["acceptor_top1L"],
        "n_donor": m["n_true_donor"],
        "n_acceptor": m["n_true_acceptor"],
        "n_sites": m["n_true_donor"] + m["n_true_acceptor"],
        "n_positions": m["n_positions"],
    }


def composite_row(rows: list[dict[str, float]]) -> dict[str, float]:
    """Geometric mean of each metric across domains; sum of each count."""
    out = {k: math.prod(r[k] for r in rows) ** (1.0 / len(rows)) for k in METRICS}
    out.update({k: sum(r[k] for r in rows) for k in COUNTS})
    return out


def selected_by(run_dir: Path) -> dict[str, list[str]]:
    """Map checkpoint filename -> selectors whose final best it is (from summary.json).

    Returns ``{}`` (every ``selected_by`` empty) when the run has no ``summary.json``.
    """
    if not (run_dir / "summary.json").exists():
        logger.warning("no summary.json in %s -- selected_by left empty", run_dir)
        return {}
    summary = json.loads((run_dir / "summary.json").read_text())
    out: dict[str, list[str]] = {}
    for sel, info in summary.get("per_selector", {}).items():
        out.setdefault(Path(info["best_ckpt"]).name, []).append(sel)
    return out


def parse_args() -> argparse.Namespace:
    """Parse the CLI."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="run dir holding <prefix>.*.pt + summary.json")
    p.add_argument("--prefix", default=None, help="checkpoint prefix (default: run-dir name)")
    p.add_argument("--bed", required=True, action="append", help="tabix bed.gz; repeat per domain")
    p.add_argument("--name", required=True, nargs="+", help="domain labels, one per --bed")
    p.add_argument("--genome-h5", required=True, help="integer-encoded genome HDF5")
    p.add_argument("--window", type=int, default=5000)
    p.add_argument("--flank", type=int, default=5000)
    p.add_argument("--num-val-genes", type=int, default=1000,
                   help="must match training (defines the train/val/test partition)")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--micro-batch", type=int, default=32, help="eval batch size")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit-windows", type=int, default=None,
                   help="smoke only: score the first N test windows per domain")
    p.add_argument("--amp-dtype", choices=["bfloat16", "float16", "none"], default="bfloat16")
    p.add_argument("--out", default=None,
                   help="output TSV (default: <run-dir>/test_metrics.tsv; log: <out minus .tsv>.log)")
    p.add_argument("--selected-only", action="store_true",
                   help="score only the checkpoints named in summary.json per_selector")
    return p.parse_args()


def main() -> None:
    """Score all checkpoints and write test_metrics.tsv."""
    args = parse_args()
    run_dir = Path(os.path.expandvars(args.run_dir)).expanduser()
    prefix = args.prefix or run_dir.name
    out = Path(os.path.expandvars(args.out)).expanduser() if args.out else run_dir / "test_metrics.tsv"
    log = (run_dir / "eval_test.log" if args.out is None
           else out.with_name(out.name.removesuffix(".tsv") + ".log"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log, mode="w")])
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())
    t0 = time.time()
    if len(args.bed) != len(args.name):
        raise SystemExit(f"--bed ({len(args.bed)}) and --name ({len(args.name)}) must pair up")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp_dtype != "none" and device.type == "cuda"
    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16

    loaders = {}
    for name, bed in zip(args.name, args.bed):
        ds = SpliceSiteBedDataset(split="test", bed_path=bed, genome_h5=args.genome_h5,
                                  window_size=args.window, flanking_size=args.flank,
                                  seed=args.split_seed, num_val_genes=args.num_val_genes)
        if args.limit_windows:
            ds = Subset(ds, range(min(args.limit_windows, len(ds))))
        logger.info("%s test windows=%d (bed=%s)", name, len(ds), bed)
        loaders[name] = DataLoader(ds, batch_size=args.micro_batch, shuffle=False,
                                   num_workers=args.num_workers,
                                   pin_memory=device.type == "cuda",
                                   persistent_workers=args.num_workers > 0)

    ckpts = sorted(run_dir.glob(f"{prefix}.*.pt"))
    chosen = selected_by(run_dir)
    if args.selected_only:
        ckpts = [c for c in ckpts if c.name in chosen]
    if not ckpts:
        raise SystemExit(f"no {prefix}.*.pt in {run_dir}")
    rows = []
    for ckpt in ckpts:
        epoch = load_checkpoint(ckpt)["meta"].get("epoch")
        model = load_model(ckpt, map_location=str(device))
        per_domain = {}
        for name, loader in loaders.items():
            per_domain[name] = domain_row(validate(model, loader, device, use_amp, amp_dtype,
                                                   objective="auprc"))
        per_domain["composite"] = composite_row(list(per_domain.values()))
        sel = ",".join(chosen.get(ckpt.name, []))
        for domain, r in per_domain.items():
            rows.append({"ckpt": ckpt.name, "epoch": epoch, "selected_by": sel,
                         "domain": domain, **r})
        logger.info("%s [%s] %s", ckpt.name, sel or "-", "  ".join(
            f"{d}: AP={r['ap']:.4f} aAP={r['aap']:.4f} top1L={r['top1L']:.4f}"
            for d, r in per_domain.items()))

    pl.DataFrame(rows).write_csv(out, separator="\t", float_precision=6)
    logger.info("wrote %s (%d ckpts) in %.1fs", out, len(ckpts), time.time() - t0)


if __name__ == "__main__":
    main()
