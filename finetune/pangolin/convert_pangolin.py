#!/usr/bin/env python3
r"""Warm-start init checkpoints from the **published Pangolin** weights.

For each of the 12 selected Pangolin models ``final.{r}.{t}.3.v2`` (r in {1,2,3} CV
folds, t in {0,2,4,6} output heads) under ``related-works/Pangolin/pangolin/models``
this:

1. loads the raw state dict (trunk + 8 tissue heads);
2. warm-starts a fresh ``SpliceAI(mode="vanilla")`` trunk via
   :func:`loris_core.models.warmstart.load_pangolin_backbone`, which remaps the 236
   trunk tensors and **asserts** the only missing keys are the fresh 3-class
   ``classifier`` (the 8 tissue heads are dropped; nothing unexpected);
3. saves a self-describing ``init/pangolin_r{r}_t{t}.init.pt``.

Unlike the SpliceAI inits, the Pangolin classifier is **random** (Pangolin has no
shared 3-class head to transfer), so these are *near-random* epoch-0 baselines --
labelled honestly in ``meta``. Default BN epsilon (``1e-5``) is kept.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from pathlib import Path

from loris_core.models.spliceai import SpliceAI, SpliceAIConfig
from loris_core.models.warmstart import load_pangolin_backbone
from loris_core.train.checkpoint import save_checkpoint

logger = logging.getLogger("convert_pangolin")

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "related-works" / "Pangolin" / "pangolin" / "models"
FOLDS = (1, 2, 3)
HEADS = (0, 2, 4, 6)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pangolin-dir", default=str(DEFAULT_DIR),
                   help="dir with final.{r}.{t}.3.v2 checkpoints")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "init"),
                   help="output dir for pangolin_r{r}_t{t}.init.pt")
    p.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    p.add_argument("--heads", type=int, nargs="+", default=list(HEADS))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())

    src_dir = Path(args.pangolin_dir).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n = 0
    for r in args.folds:
        for t in args.heads:
            src = src_dir / f"final.{r}.{t}.3.v2"
            if not src.exists():
                raise FileNotFoundError(src)
            model = SpliceAI(SpliceAIConfig(mode="vanilla"))   # bn_eps=1e-5 (default)
            # load_pangolin_backbone asserts exactly {classifier.weight, classifier.bias}
            # are missing and nothing is unexpected -- the warm-start correctness gate.
            load_pangolin_backbone(model, src)
            out = out_dir / f"pangolin_r{r}_t{t}.init.pt"
            save_checkpoint(
                out, model,
                meta={
                    "family": "pangolin", "member": f"r{r}t{t}",
                    "source": str(src), "bn_eps": 1e-5,
                    "note": "Pangolin trunk warm-start; classifier RANDOM (near-random epoch-0)",
                },
            )
            n += 1
            logger.info("pangolin final.%d.%d.3.v2 -> %s (classifier random)", r, t, out)
    logger.info("done: %d Pangolin init checkpoints in %.1fs", n, time.time() - t0)


if __name__ == "__main__":
    main()
