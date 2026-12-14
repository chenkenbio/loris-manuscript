#!/usr/bin/env python3
r"""Invocation smoke gate: compare fresh per-variant scores against stored predictions.

Each ``--pair name=NEW,REF`` joins a freshly scored TSV (first N rows of a benchmark)
with the stored prediction TSV of the same model on the key column, and reports
``n``, max |Δ| and Pearson r of ``score`` / ``donor_delta`` / ``acceptor_delta``
(columns absent from REF are skipped). A pair passes when every compared column has
max |Δ| <= ``--max-abs`` and r >= ``--min-r``. Exits non-zero if any pair fails.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import polars as pl

logger = logging.getLogger("compare_smoke")
COLS = ("score", "donor_delta", "acceptor_delta")


def compare(name: str, new: str, ref: str, key: str, max_abs: float, min_r: float) -> list[dict]:
    """Compare one NEW/REF pair; return one record per compared column."""
    a = pl.read_csv(new, separator="\t")
    b = pl.read_csv(ref, separator="\t")
    cols = [c for c in COLS if c in a.columns and c in b.columns]
    j = a.select(key, *cols).join(b.select(key, *cols), on=key, how="inner", suffix="_ref")
    assert j.height == a.height, f"{name}: only {j.height}/{a.height} new keys found in REF"
    recs = []
    for c in cols:
        x, y = j[c].to_numpy(), j[f"{c}_ref"].to_numpy()
        d = float(np.abs(x - y).max())
        r = float(np.corrcoef(x, y)[0, 1])
        recs.append({"model": name, "column": c, "n": j.height, "max_abs_diff": d,
                     "pearson_r": r, "pass": d <= max_abs and r >= min_r})
    return recs


def main() -> None:
    """CLI entrypoint."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", action="append", required=True, help="name=NEW_TSV,REF_TSV (repeatable)")
    p.add_argument("--key-col", required=True, help="per-variant key column shared by NEW and REF")
    p.add_argument("--max-abs", type=float, default=0.01, help="max |score difference| allowed")
    p.add_argument("--min-r", type=float, default=0.999, help="min Pearson r allowed")
    p.add_argument("--out", required=True, help="output comparison TSV")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    logger.info("CLI: %s", " ".join(sys.argv))

    recs = []
    for pair in args.pair:
        name, paths = pair.split("=", 1)
        new, ref = paths.split(",")
        recs.extend(compare(name, new, ref, args.key_col, args.max_abs, args.min_r))
    df = pl.DataFrame(recs)
    df.write_csv(args.out, separator="\t")
    with pl.Config(tbl_rows=100, tbl_width_chars=160):
        logger.info("smoke comparison:\n%s", df)
    n_fail = int((~df["pass"]).sum())
    logger.info("%s: %d/%d column checks passed -> %s", "PASS" if n_fail == 0 else "FAIL",
                df.height - n_fail, df.height, args.out)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
