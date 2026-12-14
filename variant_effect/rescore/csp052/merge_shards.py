#!/usr/bin/env python3
"""csp052: merge SMV ``--num-shards N`` outputs back into one member TSV per (member, subset).

SMV shard I holds rows I::N of the subset-filtered table, so row r of shard I is global row
r*N + I; the merge re-interleaves them (original table order). Checks: every shard present,
shard sizes differ by <= 1, keys unique, total == ``--n-expected``. Never overwrites.

Input:  <arm>/preds/shards/<member>.<sub>.<i>of<N>.tsv
Output: <arm>/preds/<out-template formatted>   (default "{member}.tsv")

Usage (lab0):
    python merge_shards.py --arm-dir <W>/scores/opensplice_snv/exact.csp052 --sub snv \\
        --n-expected 306343 --members spliceai.base.m1 ... [--out-template '{member}.{sub}.tsv']

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
from pathlib import Path

import polars as pl

logger = logging.getLogger("csp052.merge")


def merge_one(shard_dir: Path, member: str, sub: str, n: int) -> pl.DataFrame:
    parts = []
    for i in range(n):
        p = shard_dir / f"{member}.{sub}.{i}of{n}.tsv"
        if not p.is_file():
            raise FileNotFoundError(p)
        df = pl.read_csv(p, separator="\t", infer_schema_length=0)  # all Utf8: values copied verbatim
        parts.append(df.with_columns((pl.int_range(pl.len(), dtype=pl.Int64) * n + i).alias("_g")))
    sizes = [d.height for d in parts]
    if max(sizes) - min(sizes) > 1:
        raise ValueError(f"{member}.{sub}: uneven shard sizes {sizes}")
    cols = parts[0].columns
    for d in parts[1:]:
        if d.columns != cols:
            raise ValueError(f"{member}.{sub}: shard columns differ")
    out = pl.concat(parts).sort("_g")
    if out["_g"].to_list() != list(range(out.height)):
        raise ValueError(f"{member}.{sub}: interleave gap")
    return out.drop("_g")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--sub", required=True, choices=["snv", "indel"])
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--n-expected", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--key-col", default="variant_id")
    ap.add_argument("--out-template", default="{member}.tsv")
    a = ap.parse_args()
    preds = a.arm_dir / "preds"
    logdir = a.arm_dir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(
                            logdir / f"merge.{a.sub}.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    logger.info("CLI: %s | host=%s cwd=%s", " ".join(sys.argv), socket.gethostname(), os.getcwd())
    outs = {m: preds / a.out_template.format(member=m, sub=a.sub) for m in a.members}
    clash = [str(p) for p in outs.values() if p.exists()]
    if clash:
        raise SystemExit(f"refusing to overwrite: {clash}")
    keys0 = None
    for m, out in outs.items():
        df = merge_one(preds / "shards", m, a.sub, a.num_shards)
        k = df[a.key_col]
        if k.n_unique() != df.height:
            raise ValueError(f"{m}: duplicate keys")
        if df.height != a.n_expected:
            raise ValueError(f"{m}: {df.height} rows != expected {a.n_expected}")
        if keys0 is None:
            keys0 = k
        elif not k.equals(keys0):
            raise ValueError(f"{m}: key order differs from {a.members[0]}")
        df.write_csv(out, separator="\t")
        logger.info("wrote %s (%d rows)", out, df.height)
    logger.info("done: %d members", len(outs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
