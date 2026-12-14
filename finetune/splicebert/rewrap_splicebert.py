#!/usr/bin/env python3
"""csp039: re-wrap the published SpliceBERT models (mlm-mRNA-ft) at their native read-out.

The analysis repo's ``splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.<year>
.ckpt.pt`` (``convert_gtex_splicebert.py``, read-only here) read out every input position
(``flanking_size`` 0). SpliceBERT-analysis fine-tuned and tested these 5 models on 900-nt
inputs read out at the central 300 nt (``benchmark_spliceai-gtex``), so this copies each
checkpoint with ``flanking_size`` = :data:`FLANK` (only the config changes, the weights are
the same tensors) for ``score_splicebert.sh`` (``--window 300 --flank 300``).

Check (asserted): on random sequence, the re-wrapped model's 300-nt logits equal the
flank-0 model's central 300 (float32, CPU).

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

from loris_core.train.checkpoint import load_model  # this repository (repo root on PYTHONPATH)

HERE = Path(__file__).resolve().parent
LOGGER = logging.getLogger("rewrap_splicebert")
#: input checkpoints (step 1 of the init chain) in the analysis tree; data only
SRC = Path(os.path.expanduser("~/Documents/cisplice/cisplice/analysis/splicebert_ft/splicebert/gtex_wrapped"))
YEARS = (2020, 2021, 2022, 2023, 2024)
FLANK = 300  # 300 + 300 + 300 = 900 nt input, central 300 read out
TOL = 1e-5


def main() -> None:
    """CLI entry point: copy each checkpoint with the new flank, then check it."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-dir", default=str(SRC), help="gtex_wrapped checkpoint dir")
    parser.add_argument("--out-dir", default=str(HERE / "data/scores/ckpt"),
                        help="output dir of the re-wrapped checkpoints")
    args = parser.parse_args()
    out_dir = Path(os.path.expandvars(args.out_dir)).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    torch.manual_seed(0)
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 3 * FLANK)), 4).float()
    x = x.transpose(1, 2)  # (B, 4, 900)
    for year in YEARS:
        src = Path(args.src_dir) / f"SpliceBERT.SpliceAI-GTEx.{year}.ckpt.pt"
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        assert ckpt["config"]["flanking_size"] == 0, ckpt["config"]["flanking_size"]
        ckpt["config"]["flanking_size"] = FLANK
        ckpt["meta"] = {**ckpt["meta"], "flanking_size": FLANK, "rewrapped_from": str(src),
                        "rewrap_note": "csp039: central 300 nt of a 900-nt input, as "
                                       "SpliceBERT-analysis benchmark_spliceai-gtex"}
        out = out_dir / src.name
        torch.save(ckpt, out)

        old, new = (load_model(p, map_location="cpu").eval() for p in (src, out))
        with torch.no_grad():
            ref = old(x).logits[:, FLANK:2 * FLANK]
            got = new(x).logits
        diff = (got - ref).abs().max().item()
        assert got.shape == (2, FLANK, 3) and diff <= TOL, (got.shape, diff)
        LOGGER.info("%s -> %s (logits %s, max |delta| vs flank-0 centre %.1e)", src.name, out,
                    tuple(got.shape), diff)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
