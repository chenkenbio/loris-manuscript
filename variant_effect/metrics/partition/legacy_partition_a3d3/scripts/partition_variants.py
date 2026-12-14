#!/usr/bin/env python3
"""Partition variants into splice_site / exonic / intronic by splice context.

The partition is a **pure function** of two signed, transcript-oriented distances
(junction = 0) and four per-junction, per-side window half-widths:

- ``dist_to_acceptor`` -- ``> 0`` into the exon, ``< 0`` into the upstream intron.
- ``dist_to_donor``    -- ``< 0`` into the exon, ``> 0`` into the downstream intron.

Region membership follows from the two distances alone: a variant is **in an exon**
iff ``dist_to_acceptor >= 0 AND dist_to_donor <= 0``, otherwise it is **in an
intron** (no dataset-specific label needed).

Rules, applied in order (half-widths: acceptor ``(a_ex, a_in)``, donor
``(d_ex, d_in)``):

1. ``splice_site`` -- inside a junction window:
   ``-a_in <= dist_to_acceptor <= a_ex``  **OR**  ``-d_ex <= dist_to_donor <= d_in``
   (also ``splice_site`` if a deletion's footprint spans a junction, when a
   variant length is supplied via ``--var-len-col``).
2. ``exonic`` -- else, if in an exon (``dist_to_acceptor >= 0 AND dist_to_donor <= 0``).
3. ``intronic`` -- everything else.

Input is **any** table carrying the two distance columns (names configurable via
``--acceptor-dist-col`` / ``--donor-dist-col``). For a raw ``chrom,pos`` variant
list lacking them, ``--annotate-gencode`` derives the two distances from GENCODE
canonical-transcript junctions (nearest-junction assignment).

Sign math mirrors ``loris_core/datasets/splice_bed.py::target_index`` (a ``-``-strand
genomic offset is negated to transcript orientation).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger("partition_variants")

PARTITIONS = ("splice_site", "exonic", "intronic")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--table", required=True, help="input TSV or parquet")
    parser.add_argument("--out", required=True, help="output table (TSV or parquet)")
    parser.add_argument(
        "--acceptor-dist-col", default="dist_to_acceptor",
        help="signed transcript-oriented distance to the acceptor (3'SS)",
    )
    parser.add_argument(
        "--donor-dist-col", default="dist_to_donor",
        help="signed transcript-oriented distance to the donor (5'SS)",
    )

    cut = parser.add_argument_group("cutoffs (mode preset, JSON file, or four flags)")
    cut.add_argument(
        "--mode", choices=["maxentscan", "mpra"], default="maxentscan",
        help="preset window: 'maxentscan' (motif spans, default) or 'mpra' "
             "(OpenSplice ΔPSI-calibrated). Overridden by --cutoffs / the four flags.",
    )
    cut.add_argument("--cutoffs", help="cutoffs.json with a_ex/a_in/d_ex/d_in")
    cut.add_argument("--a-ex", type=int, help="acceptor exon-side half-width")
    cut.add_argument("--a-in", type=int, help="acceptor intron-side half-width")
    cut.add_argument("--d-ex", type=int, help="donor exon-side half-width")
    cut.add_argument("--d-in", type=int, help="donor intron-side half-width")

    parser.add_argument(
        "--var-len-col", default=None,
        help="optional variant footprint length column; a deletion whose footprint "
             "reaches a junction is forced to splice_site",
    )

    gc = parser.add_argument_group("--annotate-gencode (raw chrom,pos lists)")
    gc.add_argument(
        "--annotate-gencode", action="store_true",
        help="derive the two distance columns from GENCODE canonical junctions",
    )
    gc.add_argument("--chrom-col", default="chrom")
    gc.add_argument("--pos-col", default="pos_hg38", help="1-based genomic position")
    gc.add_argument("--buildver", default="hg38")
    gc.add_argument(
        "--exon-bed", default=None,
        help="canonical-transcript exon BED6; default derived from seedat resources",
    )
    return parser.parse_args()


def read_table(path: str) -> pl.DataFrame:
    """Read a TSV (default) or parquet table by file extension."""
    if path.endswith((".parquet", ".pq")):
        return pl.read_parquet(path)
    return pl.read_csv(path, separator="\t", infer_schema_length=20000)


def write_table(df: pl.DataFrame, path: str) -> None:
    """Write a TSV (default) or parquet table by file extension."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if path.endswith((".parquet", ".pq")):
        df.write_parquet(path)
    else:
        df.write_csv(path, separator="\t")


# --mode preset -> shipped cutoffs file (relative to the skill root)
MODE_FILES = {"maxentscan": "cutoffs.default.json", "mpra": "cutoffs.mpra.json"}


def resolve_cutoffs(args: argparse.Namespace) -> tuple[dict[str, int], str]:
    """Resolve the four half-widths and record their source.

    Precedence (highest wins): explicit ``--a-ex/--a-in/--d-ex/--d-in`` flags,
    then a ``--cutoffs FILE``, then the ``--mode`` preset (default ``maxentscan``,
    which is always available as a fallback).

    Returns
    -------
    cut : dict[str, int]
        The four resolved half-widths (``a_ex``, ``a_in``, ``d_ex``, ``d_in``).
    source : str
        Human-readable description of where the base values came from (for logging).
    """
    flags = {"a_ex": args.a_ex, "a_in": args.a_in, "d_ex": args.d_ex, "d_in": args.d_in}
    if args.cutoffs:
        base_file = Path(args.cutoffs)
        source = f"--cutoffs {base_file}"
    else:
        skill_root = Path(__file__).resolve().parent.parent
        base_file = skill_root / MODE_FILES[args.mode]
        source = f"--mode {args.mode} ({base_file.name})"
    cfg = json.loads(base_file.read_text())
    cut = {k: int(cfg[k]) for k in ("a_ex", "a_in", "d_ex", "d_in")}
    # explicit flags override the base file / preset
    overrides = {k: int(v) for k, v in flags.items() if v is not None}
    if overrides:
        cut.update(overrides)
        source += f" + flags {overrides}"
    return cut, source


def default_exon_bed(buildver: str) -> str:
    """Locate the canonical-transcript exon BED from the seedat resource registry."""
    from seedat.resources import get_seedat_data

    gtf = Path(str(get_seedat_data(buildver).gtf))  # .../vNN/gencode.vNN.annotation.gtf
    prefix = gtf.name.replace(".annotation.gtf", "")  # gencode.vNN
    bed = gtf.parent / "regions" / f"{prefix}.exon.canonical.bed"
    if not bed.exists():
        raise SystemExit(f"canonical exon BED not found: {bed} (pass --exon-bed)")
    return str(bed)


def annotate_gencode(
    df: pl.DataFrame, chrom_col: str, pos_col: str, exon_bed: str,
    acc_col: str, don_col: str,
) -> pl.DataFrame:
    """Add signed junction-distance columns from canonical GENCODE junctions.

    Each variant is assigned to the exon whose nearest junction (acceptor or donor)
    is closest to it; both signed distances are then computed relative to that
    exon's two junctions. This is an approximate convenience for raw coordinate
    lists (canonical transcript only) -- tables with native distance columns should
    not use it.
    """
    ex = pl.read_csv(
        exon_bed, separator="\t", has_header=False,
        new_columns=["chrom", "start", "end", "name", "feature", "strand"],
    )
    # acceptor = exon 5' end, donor = exon 3' end (1-based); see module docstring.
    ex = ex.with_columns(
        pl.when(pl.col("strand") == "+").then(pl.col("start") + 1)
          .otherwise(pl.col("end")).alias("acceptor_pos"),
        pl.when(pl.col("strand") == "+").then(pl.col("end"))
          .otherwise(pl.col("start") + 1).alias("donor_pos"),
    )
    # per-chrom sorted junction arrays; each junction carries its exon's two sites
    junc: dict[str, tuple] = {}
    twice = pl.concat([
        ex.select(["chrom", "strand", "acceptor_pos", "donor_pos"])
          .with_columns(pl.col("acceptor_pos").alias("jpos")),
        ex.select(["chrom", "strand", "acceptor_pos", "donor_pos"])
          .with_columns(pl.col("donor_pos").alias("jpos")),
    ])
    for (chrom,), sub in twice.group_by(["chrom"]):
        chrom = str(chrom)
        s = sub.sort("jpos")
        junc[chrom] = (
            s["jpos"].to_numpy(), s["strand"].to_numpy(),
            s["acceptor_pos"].to_numpy(), s["donor_pos"].to_numpy(),
        )

    da_out = np.full(df.height, np.nan)
    dd_out = np.full(df.height, np.nan)
    for (chrom,), sub in df.select([chrom_col, pos_col]).with_row_index("_ri").group_by(
        [chrom_col], maintain_order=False
    ):
        chrom = str(chrom)
        if chrom not in junc:
            logger.warning("chrom %s absent from exon BED; left as NaN", chrom)
            continue
        jpos, strand, acc, don = junc[chrom]
        ri = sub["_ri"].to_numpy()
        pos = sub[pos_col].to_numpy()
        i = np.searchsorted(jpos, pos)
        i0 = np.clip(i - 1, 0, len(jpos) - 1)
        i1 = np.clip(i, 0, len(jpos) - 1)
        pick = np.where(np.abs(jpos[i0] - pos) <= np.abs(jpos[i1] - pos), i0, i1)
        st, a, d = strand[pick], acc[pick], don[pick]
        plus = st == "+"
        da_out[ri] = np.where(plus, pos - a, a - pos)
        dd_out[ri] = np.where(plus, pos - d, d - pos)

    n_bad = int(np.isnan(da_out).sum())
    if n_bad:
        logger.warning("%d/%d variants unassigned (missing chrom)", n_bad, df.height)
    return df.with_columns(
        pl.Series(acc_col, da_out).cast(pl.Int64, strict=False),
        pl.Series(don_col, dd_out).cast(pl.Int64, strict=False),
    )


def partition_expr(
    acc_col: str, don_col: str, cut: dict[str, int], var_len_col: str | None
) -> pl.Expr:
    """Build the partition expression from the two distances and four half-widths."""
    da, dd = pl.col(acc_col), pl.col(don_col)
    in_ss = (
        (da >= -cut["a_in"]) & (da <= cut["a_ex"])
    ) | (
        (dd >= -cut["d_ex"]) & (dd <= cut["d_in"])
    )
    if var_len_col is not None:
        # a deletion of footprint L reaches a junction if |dist| < L on either side
        span = (da.abs() < pl.col(var_len_col)) | (dd.abs() < pl.col(var_len_col))
        in_ss = in_ss | span
    in_exon = (da >= 0) & (dd <= 0)
    return (
        pl.when(in_ss).then(pl.lit("splice_site"))
        .when(in_exon).then(pl.lit("exonic"))
        .otherwise(pl.lit("intronic"))
    )


def main() -> None:
    """Partition the input table and write the annotated table + counts."""
    t0 = time.time()
    args = parse_args()
    logger.info("cwd=%s", Path.cwd())
    logger.info("cmd=%s", " ".join(sys.argv))

    df = read_table(args.table)
    logger.info("loaded %s rows=%d", args.table, df.height)

    if args.annotate_gencode:
        exon_bed = args.exon_bed or default_exon_bed(args.buildver)
        logger.info("annotate-gencode: exon_bed=%s", exon_bed)
        df = annotate_gencode(
            df, args.chrom_col, args.pos_col, exon_bed,
            args.acceptor_dist_col, args.donor_dist_col,
        )

    for col in (args.acceptor_dist_col, args.donor_dist_col):
        if col not in df.columns:
            raise SystemExit(
                f"column {col!r} missing (use --annotate-gencode or set "
                f"--acceptor-dist-col/--donor-dist-col)"
            )

    cut, cut_source = resolve_cutoffs(args)
    logger.info("cutoffs source: %s", cut_source)
    logger.info("cutoffs: acceptor (a_ex=%d, a_in=%d)  donor (d_ex=%d, d_in=%d)",
                cut["a_ex"], cut["a_in"], cut["d_ex"], cut["d_in"])

    da, dd = pl.col(args.acceptor_dist_col), pl.col(args.donor_dist_col)
    nearest_is_acc = da.abs() <= dd.abs()
    df = df.with_columns(
        partition_expr(
            args.acceptor_dist_col, args.donor_dist_col, cut, args.var_len_col
        ).alias("partition"),
        pl.when(nearest_is_acc).then(pl.lit("acceptor")).otherwise(pl.lit("donor"))
          .alias("nearest_site"),
        pl.when(nearest_is_acc).then(da).otherwise(dd).alias("signed_dist"),
    )

    counts = (
        df.group_by("partition").len().rename({"len": "n"})
        .sort("partition")
    )
    order = {p: i for i, p in enumerate(PARTITIONS)}
    counts = counts.with_columns(
        pl.col("partition").replace_strict(order, default=99).alias("_o")
    ).sort("_o").drop("_o")
    total = counts["n"].sum()
    assert total == df.height, f"counts {total} != height {df.height}"

    write_table(df, args.out)
    counts_path = str(Path(args.out).with_suffix("")) + ".partition_counts.tsv"
    counts.write_csv(counts_path, separator="\t")

    logger.info("partition counts (sum=%d):", total)
    for row in counts.iter_rows(named=True):
        logger.info("  %-11s %8d  (%.1f%%)", row["partition"], row["n"],
                    100.0 * row["n"] / total)
    logger.info("wrote %s and %s", args.out, counts_path)
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
