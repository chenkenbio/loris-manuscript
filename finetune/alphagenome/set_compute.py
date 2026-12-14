#!/usr/bin/env python3
r"""csp027 -- copy a delta checkpoint with a different trunk precision (``config["compute"]``).

Gate G6 failed for bf16 MPRA scoring (2,000 bridge SNVs: score Spearman 0.986, median
per-exon rho shift 0.015 vs exact fp32) and passed for fp32 with TF32 tensor cores (1.000 /
0.0035), so MPRA scores every model in fp32 (TF32 allowed). The scorer rebuilds models via
``load_model``, so the precision must live in the checkpoint: this writes ``OUT`` = ``CKPT``
with only ``config["compute"]`` replaced (delta tensors, meta and model class unchanged; a
``set_compute`` note is added to meta) and verifies it reloads to the same delta.

Usage::

    python analysis/alphagenome_ft/pipeline/set_compute.py runs/dec.lr5e-4/best.lncrna.pt \
        runs/dec.lr5e-4/best.lncrna.fp32.pt --compute fp32

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging

import torch

from loris_core.train.checkpoint import atomic_torch_save, load_checkpoint, load_model

logger = logging.getLogger("set_compute")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--compute", choices=["bf16", "fp32"], required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    payload = load_checkpoint(args.ckpt)
    old = payload["config"].get("compute")
    payload["config"]["compute"] = args.compute
    payload["meta"]["set_compute"] = {"from": args.ckpt, "old": old, "new": args.compute}
    atomic_torch_save(payload, args.out)
    reloaded = load_model(args.out).state_dict()
    ref = payload["state_dict"]
    if list(reloaded) != list(ref) or not all(torch.equal(reloaded[k], ref[k]) for k in ref):
        raise SystemExit(f"reload mismatch for {args.out}")
    logger.info("wrote %s (compute %s -> %s, %d delta tensors) -- reload OK", args.out, old, args.compute, len(ref))


if __name__ == "__main__":
    main()
