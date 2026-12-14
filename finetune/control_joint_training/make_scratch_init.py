#!/usr/bin/env python3
r"""Mint a from-scratch (random-init) SpliceAI checkpoint (hyp001 Phase 0.1).

Both trainers in this repo (:mod:`loris_core.train.finetune` and
:mod:`loris_core.train.finetune_adv`) unconditionally *warm-start* from a
self-describing ``--init-ckpt``. To train **from scratch** without editing either
trainer, we hand them a checkpoint whose weights are a freshly-constructed
(randomly initialized) :class:`~loris_core.models.spliceai.SpliceAI` -- warm-starting
from noise is training from scratch.

Vanilla defaults reproduce the reference SpliceAI-10k architecture
(``hidden_size=32``, the 16-unit kernel/atrous stack, ``flanking_size=5000``,
``norm="batch"``, ``bn_eps=1e-5``, 3-class head) = **696,739 parameters**. The RNG is
seeded before construction so the init is byte-reproducible; the seed / provenance
travels in the checkpoint ``meta``.

The same init feeds all four Part-1 arms (a0/b0/c0 via ``finetune``, d0 via
``finetune_adv``) so every arm starts from the *identical* random weights -- the only
difference between arms is the training data / adversary, not the initialization.

Usage
-----
    python -m ... make_scratch_init.py --out data/spliceai.scratch.init.pt --seed 0

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch

from loris_core.models.spliceai import SpliceAI, SpliceAIConfig
from loris_core.train.checkpoint import load_model, save_checkpoint

logger = logging.getLogger("hyp001.make_scratch_init")

#: The reference SpliceAI-10k arch is the ``SpliceAIConfig`` default; we assert this
#: parameter count so an accidental arch change is caught immediately.
EXPECTED_NUM_PARAMS = 696_739


def set_seed(seed: int) -> None:
    """Seed Python / NumPy / torch RNGs so the random init is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """Parse the CLI."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True, help="output *.init.pt path")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for the random init")
    return p.parse_args()


def main() -> None:
    """Build a random-init vanilla SpliceAI and save it as a warm-start checkpoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    out = Path(args.out).expanduser()

    set_seed(args.seed)
    # Vanilla defaults == reference SpliceAI-10k (flank=5000, window scored = L-10000,
    # bn_eps=1e-5, 3-class {none,donor,acceptor}). No overrides on purpose.
    config = SpliceAIConfig()
    model = SpliceAI(config)
    num_params = sum(p.numel() for p in model.parameters())
    logger.info("built SpliceAI: params=%d flanking=%d hidden=%d norm=%s bn_eps=%s",
                num_params, config.flanking_size, config.hidden_size, config.norm,
                config.bn_eps)
    if num_params != EXPECTED_NUM_PARAMS:
        raise SystemExit(
            f"parameter count {num_params} != expected {EXPECTED_NUM_PARAMS}; the "
            "SpliceAIConfig defaults changed -- refusing to mint an off-spec init"
        )

    save_checkpoint(
        out,
        model,
        meta={
            "family": "spliceai",
            "member": "scratch",
            "source": f"random-init seed={args.seed}",
            "num_params": num_params,
        },
    )
    logger.info("wrote %s", out.resolve())

    # Verify the round-trip: load_model must rebuild the identical arch + param count.
    reloaded = load_model(out, map_location="cpu")
    reloaded_params = sum(p.numel() for p in reloaded.parameters())
    if reloaded_params != num_params:
        raise SystemExit(
            f"round-trip param mismatch: saved {num_params}, reloaded {reloaded_params}"
        )
    logger.info("round-trip OK: load_model rebuilt %d params", reloaded_params)


if __name__ == "__main__":
    main()
