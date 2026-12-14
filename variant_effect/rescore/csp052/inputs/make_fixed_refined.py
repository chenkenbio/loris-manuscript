#!/usr/bin/env python3
"""csp052: OpenSplice refined table with exon boundaries taken from OpenSplice's own metadata.

``cisplice-data/.../opensplice.refined.GRCh38.tsv`` re-resolves every exon's boundaries from
GENCODE v46 by ``ensembl_exon_id`` (``tsplice/scripts/opensplice_prep.py``). For one exon,
GNAO1_e2 (ENSE00003519494), that gives a 123-nt exon, but OpenSplice assayed a 43-nt exon
(``related-works/OpenSplice/libraries_design/02_mutagenesis_libraries/exon_list_with_metadata.tsv``:
chr16:56,192,574-56,192,616 +, 5'ss GAAG|GTAAGT), so every lab scorer read its donor 80 nt
inside the intron (REF donor probability ~0; all 777 variants). OpenSplice's published
predictor scores and the official-Pangolin bundle use the assayed exon.

This writes a csp052-local copy (the original is read-only and unchanged) in which every
site-derived column is recomputed from OpenSplice's metadata coordinates with the refined
table's own formulas (``tsplice/scripts/{opensplice_prep,annotate_mpra_benchmark}.py``):

* ``exon_start`` / ``exon_end``  0-based (= metadata 1-based - 1)
* ``acceptor_pos`` / ``donor_pos``  1-based; + strand acceptor = start, donor = end
* ``dist_to_donor`` / ``dist_to_acceptor``  transcript-oriented (+: pos - site; -: site - pos)
* ``region_label``  upstream_intron (dist_to_acceptor < 0) | downstream_intron
  (dist_to_donor > 0) | exon
* ``acc_deleted`` / ``don_deleted``  deletion's closed 0-based span covers the 0-based site

Self-check: every row outside the corrected exon(s) must reproduce the original values
exactly (proves the formulas), and only exons whose metadata boundaries differ may change.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import socket
import sys
import time
from pathlib import Path

import polars as pl

logger = logging.getLogger("csp052.fix_refined")
SRC = Path("/data1/Documents/cisplice/cisplice-data/data/benchmark-MPRA/opensplice.refined.GRCh38.tsv")
META = Path("/data1/Documents/cisplice/cisplice/related-works/OpenSplice/libraries_design/"
            "02_mutagenesis_libraries/exon_list_with_metadata.tsv")
DERIVED = ["exon_start", "exon_end", "acceptor_pos", "donor_pos", "dist_to_donor",
           "dist_to_acceptor", "region_label", "acc_deleted", "don_deleted"]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def recompute(df: pl.DataFrame) -> pl.DataFrame:
    """Recompute the site-derived columns from ``_s0`` / ``_e0`` (0-based exon bounds)."""
    plus = pl.col("strand") == "+"
    return df.with_columns(
        pl.col("_s0").alias("exon_start"), pl.col("_e0").alias("exon_end"),
        (pl.when(plus).then(pl.col("_s0")).otherwise(pl.col("_e0")) + 1).alias("acceptor_pos"),
        (pl.when(plus).then(pl.col("_e0")).otherwise(pl.col("_s0")) + 1).alias("donor_pos"),
    ).with_columns(
        pl.when(plus).then(pl.col("pos_hg38") - pl.col("donor_pos"))
        .otherwise(pl.col("donor_pos") - pl.col("pos_hg38")).alias("dist_to_donor"),
        pl.when(plus).then(pl.col("pos_hg38") - pl.col("acceptor_pos"))
        .otherwise(pl.col("acceptor_pos") - pl.col("pos_hg38")).alias("dist_to_acceptor"),
    ).with_columns(
        pl.when(pl.col("dist_to_acceptor") < 0).then(pl.lit("upstream_intron"))
        .when(pl.col("dist_to_donor") > 0).then(pl.lit("downstream_intron"))
        .otherwise(pl.lit("exon")).alias("region_label"),
        ((pl.col("del_len") > 0) & (pl.col("del_start") <= pl.col("acceptor_pos") - 1)
        & (pl.col("acceptor_pos") - 1 <= pl.col("del_end"))).alias("acc_deleted"),
        ((pl.col("del_len") > 0) & (pl.col("del_start") <= pl.col("donor_pos") - 1)
        & (pl.col("donor_pos") - 1 <= pl.col("del_end"))).alias("don_deleted"),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(str(args.out) + ".log"))
    logger.info("CLI: %s", " ".join(sys.argv))
    logger.info("host=%s cwd=%s src=%s (md5 %s) meta=%s (md5 %s)", socket.gethostname(),
                os.getcwd(), SRC, md5(SRC), META, md5(META))

    raw = SRC.read_text().splitlines(keepends=True)
    df = pl.read_csv(SRC, separator="\t", infer_schema_length=0)  # all Utf8: exact round trip
    cols = df.columns
    meta = pl.read_csv(META, separator="\t", infer_schema_length=0).select(
        "exon_id", (pl.col("coord_start_exon").cast(pl.Int64) - 1).alias("_s0"),
        (pl.col("coord_end_exon").cast(pl.Int64) - 1).alias("_e0"))
    num = df.select(
        "variant_id", "exon_id", "strand",
        *[pl.col(c).cast(pl.Int64) for c in ("pos_hg38", "del_len", "del_start", "del_end",
                                             "exon_start", "exon_end")]
    ).join(meta, on="exon_id", how="left")
    assert num["_s0"].null_count() == 0, "exon without OpenSplice metadata"
    changed_exons = num.filter((pl.col("_s0") != pl.col("exon_start"))
                               | (pl.col("_e0") != pl.col("exon_end")))["exon_id"].unique().to_list()
    logger.info("exons whose metadata boundaries differ from the refined table: %s", changed_exons)

    # derived columns -> strings in the source's own formatting
    rec = recompute(num.with_columns(pl.col("del_len").fill_null(0)))
    bool_s = {True: "true", False: "false"}
    ex = df["acc_deleted"].unique().to_list()
    if set(ex) - {"true", "false"}:
        bool_s = {True: "True", False: "False"}
    rec_str = rec.select(
        "variant_id",
        *[pl.col(c).cast(pl.Utf8) for c in DERIVED[:6]],
        pl.col("region_label"),
        *[pl.col(c).replace_strict(bool_s, return_dtype=pl.Utf8) for c in ("acc_deleted", "don_deleted")])

    # self-check: outside changed exons every derived value equals the source string
    cmp = df.select("variant_id", "exon_id", *DERIVED).join(rec_str, on="variant_id", suffix="_new")
    keep = cmp.filter(~pl.col("exon_id").is_in(changed_exons))
    for c in DERIVED:
        n = keep.filter(pl.col(c) != pl.col(f"{c}_new")).height
        assert n == 0, f"formula for {c} does not reproduce the source on {n} unchanged rows"
    logger.info("self-check passed: %d rows outside %s reproduce all %d derived columns",
                keep.height, changed_exons, len(DERIVED))

    fix = cmp.filter(pl.col("exon_id").is_in(changed_exons))
    for c in DERIVED:
        logger.info("  %s: %d / %d rows change", c, fix.filter(pl.col(c) != pl.col(f"{c}_new")).height, fix.height)
    new = {r["variant_id"]: r for r in rec_str.filter(
        pl.col("variant_id").is_in(fix["variant_id"].to_list())).iter_rows(named=True)}

    # write: header + every line verbatim, except the corrected rows' derived fields
    ci = {c: i for i, c in enumerate(cols)}
    n_mod = 0
    with open(args.out, "w") as out:
        out.write(raw[0])
        for line in raw[1:]:
            vid = line.split("\t", 1)[0]
            if vid in new:
                f = line.rstrip("\n").split("\t")
                for c in DERIVED:
                    f[ci[c]] = new[vid][c]
                line = "\t".join(f) + "\n"
                n_mod += 1
            out.write(line)
    logger.info("wrote %s: %d lines, %d rows corrected; md5 %s; %.1fs", args.out,
                len(raw) - 1, n_mod, md5(args.out), time.time() - t0)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
