#!/usr/bin/env python3
r"""Build the csp026 warm-start init checkpoints from the published SpliceTransformer.

Writes one self-describing init per arm (same published weights):

* ``init/sptransformer.frozen.init.pt`` -- encoders frozen (the published recipe);
* ``init/sptransformer.full.init.pt``   -- encoders trainable;
* ``init/sptransformer.lora.init.pt``   -- csp045: all frozen + rank-8 LoRA (alpha 16) on the
  40 Sinkhorn Linears + trainable splice head; ``A`` drawn with seed 0, ``B`` = 0. Extra
  gate: logits bit-identical to the published model.

``--arms`` picks which to (re)write (default ``frozen full``, the csp026 pair).

Each is built with
:meth:`~loris_core.models.sptransformer.SpliceTransformerForSpliceSite.from_pretrained_base`
(key rename + strict load) and saved with :func:`loris_core.train.checkpoint.save_checkpoint`.
Round-trip gate: reload with :func:`loris_core.train.checkpoint.load_model`, forward a
random ``(1, 4, window + 2 * 4000)`` one-hot and require bit-identical logits to the
in-memory model, shape ``(1, window, 3)``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from pathlib import Path

import torch

from loris_core.models.sptransformer import SpliceTransformerForSpliceSite
from loris_core.train.checkpoint import load_model, save_checkpoint

logger = logging.getLogger("convert_sptransformer")

EXP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = "$SPT_ROOT/model/weights/SpTransformer_pytorch.ckpt"  # SPT_ROOT = upstream clone
#: arm -> from_pretrained_base kwargs
ARMS = {"frozen": dict(freeze_encoder=True), "full": dict(freeze_encoder=False),
        "lora": dict(freeze_encoder=True, lora_rank=8, lora_alpha=16.0)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-ckpt", default=DEFAULT_CKPT, help="published SpTransformer_pytorch.ckpt (default: %(default)s)")
    p.add_argument("--out-dir", default=str(EXP_DIR / "init"), help="where the init checkpoints go")
    p.add_argument("--window", type=int, default=1000, help="round-trip check window length")
    p.add_argument("--arms", nargs="+", default=["frozen", "full"], choices=list(ARMS))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())
    t0 = time.time()

    base = Path(os.path.expandvars(os.path.expanduser(args.base_ckpt)))
    if not base.exists():
        raise FileNotFoundError(base)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(0)
    for arm in args.arms:
        kw = ARMS[arm]
        freeze = kw["freeze_encoder"]
        torch.manual_seed(0)                                      # LoRA A draw (lora arm)
        model = SpliceTransformerForSpliceSite.from_pretrained_base(base, **kw).eval()
        n_all = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("[%s] params=%d trainable=%d flank=%d", arm, n_all, n_train, model.flanking_size)

        out = out_dir / f"sptransformer.{arm}.init.pt"
        save_checkpoint(out, model, meta={
            "family": "sptransformer", "member": arm, "source": str(base),
            "upstream_commit": "b67a51d", **kw,
            "note": "published SpliceTransformer (You et al. 2024); class order permuted to "
                    "{0:none,1:donor,2:acceptor}; csp026 warm-start init",
        })
        logger.info("[%s] saved -> %s", arm, out)

        # --- round-trip gate -------------------------------------------------
        length = args.window + 2 * model.flanking_size
        idx = torch.randint(0, 4, (1, length), generator=g)
        x = torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()
        reloaded = load_model(out, map_location="cpu")
        with torch.no_grad():
            a, b = model(x).logits, reloaded(x).logits
        if tuple(b.shape) != (1, args.window, 3) or not torch.equal(a, b):
            raise AssertionError(f"[{arm}] round-trip failed: shape {tuple(b.shape)}, "
                                 f"max|diff|={(a - b).abs().max().item():.3g}")
        if any(p.requires_grad == freeze for p in reloaded.net.encoder.parameters()):
            raise AssertionError(f"[{arm}] encoder requires_grad does not match freeze={freeze}")
        logger.info("[%s] round-trip OK: logits %s bit-identical", arm, tuple(b.shape))
        if kw.get("lora_rank"):
            with torch.no_grad():
                ref = SpliceTransformerForSpliceSite.from_pretrained_base(base).eval()(x).logits
            if not torch.equal(a, ref):
                raise AssertionError(f"[{arm}] init logits differ from the published model: "
                                     f"max|diff|={(a - ref).abs().max().item():.3g}")
            logger.info("[%s] init logits == published model", arm)
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
