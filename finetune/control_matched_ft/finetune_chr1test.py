#!/usr/bin/env python3
"""Run ``loris_core.train.finetune`` with only chr1 held out as the test chromosome.

``splice_bed.TEST_CHROMS`` (SpliceAI's held-out chr1/3/5/7/9) is read at call time inside
``SpliceSiteBedDataset._build_split_samples``. csp060 trains on the chr3/5/7/9 genes, so this
wrapper sets ``TEST_CHROMS = ("chr1",)`` before ``finetune.main()`` builds any dataset: the
chr3/5/7/9-only BEDs then form the whole non-test pool, ``--num-val-genes`` of it is the reserved
val set, and the rest is train. No package code is edited. All CLI arguments go to
``finetune.main()`` unchanged (``sys.argv`` is passed through).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging

import loris_core.datasets.splice_bed as splice_bed
from loris_core.train import finetune

TEST_CHROMS = ("chr1",)


def main() -> None:
    """Patch the test chromosomes, then hand over to ``finetune.main()``."""
    default = splice_bed.TEST_CHROMS
    splice_bed.TEST_CHROMS = TEST_CHROMS
    finetune.main()  # configures logging; the patch line below lands in train.log afterwards too
    logging.getLogger("csp060").info("TEST_CHROMS patched %s -> %s for this run", default, TEST_CHROMS)


if __name__ == "__main__":
    print(f"csp060: splice_bed.TEST_CHROMS {splice_bed.TEST_CHROMS} -> {TEST_CHROMS}", flush=True)
    main()
