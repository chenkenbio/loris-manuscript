#!/usr/bin/env python3
r"""csp027 -- write the AlphaGenome PEFT warm-starts ``init/ag.<mode>.S<S>.F<F>.init.pt``.

One self-describing *delta* checkpoint per arm (:class:`loris_core.models.alphagenome.
AlphaGenomeForSpliceSite`): only the adapters + own splice head are stored (KB-MB); the
config pins the base weights by sha256 so ``load_model`` / ``finetune --init-ckpt`` reload
and verify the frozen base (``$ALPHAGENOME_WEIGHTS`` overrides the path on randi). Each init
pins the random LoRA ``A`` / LoCon ``down`` draws (``--seed``); the ``up`` / ``B`` matrices
are zero, so every init reproduces the base logits. ``ag.head.*`` is also the base model
(``ag.base``) for evaluation and MPRA scoring. ``--modes full`` (whole 1-bp path trainable)
writes a 1.6 GB init: its delta is the fp32 1-bp path.

``meta`` records the port version and the md5 of its core source files (lab0 and randi
must match). Every written init is reloaded and its delta compared to the in-memory model
(gate G1).

Usage::

    python analysis/alphagenome_ft/pipeline/build_init.py --sequence-length 16384 --flank 4096
    python analysis/alphagenome_ft/pipeline/build_init.py --modes head --sequence-length 131072 --flank 61440
    python analysis/alphagenome_ft/pipeline/build_init.py --modes full --sequence-length 32768 --flank 4096

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shlex
import sys
import time
from pathlib import Path

import torch

from loris_core.models.alphagenome import (
    DEFAULT_WEIGHTS,
    AlphaGenomeConfig,
    AlphaGenomeForSpliceSite,
    resolve_weights,
    sha256_file,
)
from loris_core.train.checkpoint import load_model, save_checkpoint

logger = logging.getLogger("build_init")

EXP_DIR = Path(__file__).resolve().parents[1]
PORT_FILES = ("model.py", "heads.py", "convolutions.py", "attention.py", "layers.py",
              "embeddings.py", "config.py", "extensions/finetuning/adapters.py")


def port_provenance() -> dict[str, object]:
    """Version + md5 of the port's core source files."""
    import alphagenome_pytorch
    root = Path(alphagenome_pytorch.__file__).parent
    md5 = {f: hashlib.md5((root / f).read_bytes()).hexdigest() for f in PORT_FILES}
    return {"port_version": getattr(alphagenome_pytorch, "__version__", "?"), "port_md5": md5}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="+", default=["head", "dec", "tower"], choices=["head", "dec", "tower", "full"])
    p.add_argument("--sequence-length", type=int, default=16384)
    p.add_argument("--flank", type=int, default=4096)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--compute", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS,
                   help="base weights path stored in the config ($ALPHAGENOME_WEIGHTS overrides)")
    p.add_argument("--seed", type=int, default=0, help="adapter-init seed")
    p.add_argument("--out-dir", default=str(EXP_DIR / "init"))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())
    t0 = time.time()

    weights = resolve_weights(args.weights)
    sha = sha256_file(weights)
    prov = port_provenance()
    logger.info("base %s sha256=%s port=%s", weights, sha, prov["port_version"])
    out_dir = Path(args.out_dir)
    tag = f"S{args.sequence_length}.F{args.flank}"
    suffix = "" if args.compute == "bf16" else f".{args.compute}"
    for mode in args.modes:
        torch.manual_seed(args.seed)
        cfg = AlphaGenomeConfig(base_weights=str(args.weights), base_sha256=sha,
                                sequence_length=args.sequence_length, flank=args.flank, mode=mode,
                                rank=args.rank, alpha=args.alpha, compute=args.compute)
        model = AlphaGenomeForSpliceSite(cfg)
        path = out_dir / f"ag.{mode}.{tag}{suffix}.init.pt"
        save_checkpoint(path, model, meta={"family": "alphagenome", "member": mode,
                                           "source": str(weights), "base_sha256": sha,
                                           "seed": args.seed, **prov})
        reloaded = load_model(path)
        ref, got = model.state_dict(), reloaded.state_dict()
        if list(ref) != list(got) or not all(torch.equal(ref[k], got[k]) for k in ref):
            raise SystemExit(f"G1 FAIL: {path} does not reload to the same delta")
        logger.info("wrote %s (%s; trainable=%d, %d delta tensors, %.1f KB) -- reload OK",
                    path, mode, model.num_trainable(), len(ref), path.stat().st_size / 1024)
        del model, reloaded
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
