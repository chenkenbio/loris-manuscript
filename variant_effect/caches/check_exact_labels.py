#!/usr/bin/env python
"""csp052: check the exact label tables against the stored ones.

Every row outside GNAO1_e2 must equal the stored table (all columns, exact); GNAO1_e2 rows
may differ (the fixed donor). Reports, per table, how many GNAO1_e2 rows and which columns
changed, plus the region / frame relabel counts that downstream metric n changes must match
(written to ``caches/gnao1_relabel.tsv``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import polars as pl

LOGGER = logging.getLogger("check_exact_labels")
HERE = Path(__file__).resolve().parent
FT = HERE.parent.parent
STORED_DIR = FT / "mpra-eval/eval_opensplice_del/inputs"
STOP_STORED = (Path.home() / "Documents/cisplice/cisplice-manuscript/figures"
               / "fig1_1nt3nt_deletions/data/stop_gain/stop_gain.tsv")
CACHE = HERE / "caches"
TABLES = {  # name -> (stored, exact, key)
    "partitioned": (STORED_DIR / "opensplice.mpra.partitioned.parquet",
                    CACHE / "del_inputs/opensplice.mpra.partitioned.parquet", "variant_id"),
    "deletion_frame": (STORED_DIR / "deletion_frame.parquet",
                       CACHE / "del_inputs/deletion_frame.parquet", "variant_key"),
    "stop_gain": (STOP_STORED, CACHE / "stop_gain/stop_gain.tsv", "variant_id"),
}
GNAO1 = "GNAO1_e2_"


def read(path: Path) -> pl.DataFrame:
    """Read a parquet or TSV table."""
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, separator="\t", infer_schema_length=None)


def compare(name: str, stored: pl.DataFrame, exact: pl.DataFrame, key: str) -> pl.DataFrame:
    """Assert non-GNAO1 rows identical; return the GNAO1_e2 rows (stored vs exact, joined)."""
    assert stored.columns == exact.columns, (name, stored.columns, exact.columns)
    is_g = pl.col(key).str.starts_with(GNAO1)
    a, b = stored.filter(~is_g).sort(key), exact.filter(~is_g).sort(key)
    assert a.height == b.height, (name, a.height, b.height)
    assert a.equals(b, null_equal=True), f"{name}: non-GNAO1_e2 rows differ (skill drift?)"
    ga, gb = stored.filter(is_g), exact.filter(is_g)
    LOGGER.info("%s: %d non-GNAO1_e2 rows identical; GNAO1_e2 rows stored %d / exact %d",
                name, a.height, ga.height, gb.height)
    j = ga.join(gb, on=key, how="full", suffix="_x", coalesce=True)
    for c in stored.columns:
        if c == key:
            continue
        n = j.filter(~pl.col(c).eq_missing(pl.col(f"{c}_x"))).height
        if n:
            LOGGER.info("  %-22s %4d GNAO1_e2 rows change", c, n)
    return j


def main() -> None:
    """Run the three table checks and write the GNAO1_e2 relabel table."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    out = {}
    for name, (s, x, key) in TABLES.items():
        out[name] = compare(name, read(s), read(x), key)
    p = out["partitioned"]
    rel = (p.group_by("mut_type", "partition", "partition_x").len()
           .filter(pl.col("partition") != pl.col("partition_x")).sort("mut_type", "partition"))
    LOGGER.info("GNAO1_e2 MPRA-region relabels (stored -> exact):\n%s", rel)
    f = out["deletion_frame"]
    frel = (f.group_by("frame_class", "frame_class_x").len()
            .filter(pl.col("frame_class") != pl.col("frame_class_x")))
    LOGGER.info("GNAO1_e2 frame_class relabels:\n%s", frel)
    g = out["stop_gain"]
    LOGGER.info("GNAO1_e2 stop_gain rows: stored %d / exact %d",
                g["frame_class"].is_not_null().sum(), g["frame_class_x"].is_not_null().sum())
    rel.write_csv(CACHE / "gnao1_relabel.tsv", separator="\t")
    LOGGER.info("PASS; wrote %s", CACHE / "gnao1_relabel.tsv")


if __name__ == "__main__":
    main()
