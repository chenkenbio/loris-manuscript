#!/usr/bin/env python3
r"""Warm-start init checkpoints from the **official Illumina SpliceAI** weights.

For each of the five published models (``spliceai{1..5}.h5``, the Keras-port under
``$SPLICEAI_ROOT/spliceai``, ``SPLICEAI_ROOT`` = a local Illumina/SpliceAI clone) this:

1. loads it into the external :class:`SpliceAIModel` (``load_h5_weights``);
2. remaps its state dict to vanilla ``SpliceAI`` keys via
   :func:`loris_core.models.warmstart.remap_spliceai_official_to_vanilla` (full 238-tensor
   coverage; the ``conv1d_39`` classifier is transferred with a 1<->2 channel
   permutation, official ``{none,acceptor,donor}`` -> vanilla ``{none,donor,acceptor}``);
3. strict-loads it into ``SpliceAI(mode="vanilla", bn_eps=1e-3)`` -- the ``1e-3`` BN
   epsilon is what the published model used, so the vanilla copy is *numerically
   faithful* (a genuine published-SpliceAI epoch-0 baseline);
4. **asserts** the vanilla copy reproduces the official probabilities to ``< 1e-4`` on
   a random 11k input (post 1<->2 perm) -- the correctness gate; and
5. saves a self-describing ``init/spliceai_m{m}.init.pt`` (rebuildable via
   :func:`loris_core.train.checkpoint.load_model`).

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

from loris_core.models.spliceai import SpliceAI, SpliceAIConfig
from loris_core.models.warmstart import CLASSIFIER_PERM, remap_spliceai_official_to_vanilla
from loris_core.train.checkpoint import save_checkpoint

logger = logging.getLogger("convert_spliceai_official")

DEFAULT_REPO = "$SPLICEAI_ROOT/spliceai"  # SPLICEAI_ROOT = local Illumina/SpliceAI clone
#: BN epsilon that makes the vanilla copy match the published model (see module doc).
OFFICIAL_BN_EPS = 1e-3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--official-repo", default=DEFAULT_REPO,
                   help="dir with pytorch_model.py + models/spliceai{1..5}.h5 (default: %(default)s)")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "init"),
                   help="output dir for spliceai_m{m}.init.pt")
    p.add_argument("--members", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--tol", type=float, default=1e-4, help="max |prob| mismatch tolerated")
    p.add_argument("--input-len", type=int, default=11000, help="equivalence-check input length")
    return p.parse_args()


def _random_onehot(length: int, seed: int = 0) -> torch.Tensor:
    """A deterministic ``(1, 4, length)`` one-hot ACGT input for the equivalence check."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(1, 4, length)
    idx = torch.randint(0, 4, (length,), generator=g)
    x[0, idx, torch.arange(length)] = 1.0
    return x


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())

    repo = Path(os.path.expandvars(args.official_repo)).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from pytorch_model import SpliceAIModel  # type: ignore  # noqa: E402

    perm = list(CLASSIFIER_PERM)
    x = _random_onehot(args.input_len)
    t0 = time.time()
    for m in args.members:
        h5 = repo / "models" / f"spliceai{m}.h5"
        if not h5.exists():
            raise FileNotFoundError(h5)
        official = SpliceAIModel().load_h5_weights(str(h5)).eval()
        remapped = remap_spliceai_official_to_vanilla(official.state_dict())
        van = SpliceAI(SpliceAIConfig(mode="vanilla", bn_eps=OFFICIAL_BN_EPS)).eval()
        result = van.load_state_dict(remapped, strict=True)
        assert not result.missing_keys and not result.unexpected_keys, result

        with torch.no_grad():
            off = official(x).permute(0, 2, 1)                 # (1,W,3) probs {none,acc,don}
            van_probs = torch.softmax(van(x).logits, dim=-1)   # (1,W,3) {none,don,acc}
        max_abs = (van_probs[..., perm] - off).abs().max().item()
        if max_abs >= args.tol:
            raise AssertionError(f"spliceai{m}: max prob mismatch {max_abs:.2e} >= tol {args.tol:.0e}")

        out = out_dir / f"spliceai_m{m}.init.pt"
        save_checkpoint(
            out, van,
            meta={
                "family": "spliceai", "member": f"m{m}",
                "source": str(h5), "bn_eps": OFFICIAL_BN_EPS,
                "equivalence_max_abs": max_abs,
                "note": "official published SpliceAI; faithful epoch-0 baseline",
            },
        )
        logger.info("spliceai%d: equivalence max|dprob|=%.2e (<%.0e) -> %s",
                    m, max_abs, args.tol, out)
    logger.info("done: %d SpliceAI init checkpoints in %.1fs", len(args.members), time.time() - t0)


if __name__ == "__main__":
    main()
