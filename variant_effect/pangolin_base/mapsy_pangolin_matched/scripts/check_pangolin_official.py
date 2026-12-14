#!/usr/bin/env python3
r"""Check the aggregated ``pangolin.v2.ens.paper`` site scores against Pangolin's own code.

For a few MaPSy variants, rebuild the input exactly as ``pangolin.py`` does (FASTA slice
``seq[pos-5001-d : pos+len(ref)+4999+d]``, alt spliced in at ``5000+d``), run the
unmodified ``pangolin.pangolin.compute_score`` with the 12 v2 nets in ``pangolin.py``'s
load order, and apply ``--score_exons``'s site rule (``[loss, gain][argmax |.|]`` at
index ``site - (pos - d)``, here unrounded). The result must equal the
``donor_delta`` / ``acceptor_delta`` of ``<preds-dir>/pangolin.v2.ens.paper.tsv``,
which validates our window geometry, strand handling and aggregation end to end.
(``compute_score`` hardcodes 3 replicates per tissue, so only v2 can be checked this way.)

Runs on CPU (fp32), so it does not compete for the GPU.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import types

import numpy as np
import polars as pl
import torch
from pyfaidx import Fasta

logger = logging.getLogger("check_pangolin_official")


def import_compute_score(root: str):
    """Import ``compute_score`` from ``pangolin/pangolin.py`` (CLI-only deps stubbed)."""
    for mod in ("gffutils", "pyfastx"):               # used only by the CLI's GTF/FASTA I/O
        sys.modules.setdefault(mod, types.ModuleType(mod))
    sys.path.insert(0, root)
    from pangolin.pangolin import compute_score      # noqa: E402
    from pangolin.model import Pangolin, L, W, AR    # noqa: E402
    models = []
    for t in (0, 2, 4, 6):                            # pangolin.py main(): tissue-major, 3 reps
        for r in (1, 2, 3):
            m = Pangolin(L, W, AR)
            m.load_state_dict(torch.load(os.path.join(root, f"pangolin/models/final.{r}.{t}.3.v2"),
                                         map_location="cpu"))
            models.append(m.eval())
    return compute_score, models


def site_score(loss: np.ndarray, gain: np.ndarray, p: int) -> float:
    """``--score_exons`` rule at index ``p`` (without its 2-decimal rounding)."""
    s = [loss[p], gain[p]]
    return float(s[int(np.argmax(np.abs(s)))])


def main() -> None:
    """CLI entrypoint."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="mapsy.hg19.tsv")
    ap.add_argument("--fasta", required=True, help="GRCh37 FASTA (+ .fai)")
    ap.add_argument("--pangolin-root", required=True)
    ap.add_argument("--preds-dir", required=True, help="dir holding pangolin.v2.ens.paper.tsv")
    ap.add_argument("--out", required=True, help="output comparison TSV")
    ap.add_argument("--tol", type=float, default=1e-4, help="max |official - ours| allowed")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    logger.info("CLI: %s  cwd=%s", " ".join(sys.argv), os.getcwd())
    torch.set_num_threads(8)

    ours = pl.read_csv(os.path.join(args.preds_dir, "pangolin.v2.ens.paper.tsv"), separator="\t")
    tab = (pl.read_csv(args.table, separator="\t", infer_schema_length=10_000)
           .filter(pl.col("set") == "train").join(ours, on="variant_key"))
    # 3 cases: first + strand, first - strand, and the largest |paper score|
    picks = pl.concat([tab.filter(pl.col("strand") == "+").head(1),
                       tab.filter(pl.col("strand") == "-").head(1),
                       tab.sort(pl.col("score").abs(), descending=True).head(1)])

    compute_score, models = import_compute_score(os.path.expanduser(args.pangolin_root))
    fasta = Fasta(os.path.expanduser(args.fasta))
    recs = []
    for r in picks.iter_rows(named=True):
        pos, ref, alt = r["pos"], r["ref"], r["alt"]
        d = max(abs(r["pos"] - r["donor_pos"]), abs(r["pos"] - r["acceptor_pos"])) + 5
        seq = fasta[r["chrom"]][pos - 5001 - d:pos + len(ref) + 4999 + d].seq
        assert seq[5000 + d:5000 + d + len(ref)].upper() == ref, "REF mismatch"
        alt_seq = seq[:5000 + d] + alt + seq[5000 + d + len(ref):]
        loss, gain = compute_score(seq, alt_seq, r["strand"], d, models)
        for site in ("donor", "acceptor"):
            off = site_score(loss, gain, r[f"{site}_pos"] - (pos - d))
            mine = r[f"{site}_delta"]
            recs.append({"variant_key": r["variant_key"], "strand": r["strand"], "site": site,
                         "official": off, "ours": mine, "abs_diff": abs(off - mine)})
    df = pl.DataFrame(recs).with_columns((pl.col("abs_diff") <= args.tol).alias("pass"))
    df.write_csv(args.out, separator="\t")
    with pl.Config(tbl_rows=20, tbl_width_chars=200, fmt_str_lengths=60):
        logger.info("official compute_score vs aggregated paper score:\n%s", df)
    ok = bool(df["pass"].all())
    logger.info("%s (tol %.0e) -> %s", "PASS" if ok else "FAIL", args.tol, args.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
