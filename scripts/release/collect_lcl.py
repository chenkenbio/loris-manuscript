#!/usr/bin/env python3
r"""LCL427 rare-variant benchmark rows + RNA-seq accessions (``data/lcl/``; ED Fig. 9a-e, Supplementary Data 1).

**Benchmark** (``lcl427_benchmark.tsv.gz`` + ``.columns.tsv``). Source: the manuscript's Supplementary Data
table ``lcl427_splice_benchmark.tsv.gz`` (219,445 variant-site pairs = rare headline, positives + testable nulls,
co-carried rare neighbours dropped; written by ``fig2_lcl_variants/export_benchmark.py``). Kept: the rows of the
two precision-recall tasks (``fig2_lcl_variants/compute_pr.py --rows ascertainable``, copied as
``lcl/compute_pr.py``):

* gain task: ``ascertainable_gain`` and (``label == gain`` or (``label == null`` and ``testable``));
* loss task: ``ascertainable_loss`` and (``label == loss`` or (``label == null`` and ``testable``)).

Every source column is copied as text (source row order), plus ``in_gain_task`` / ``in_loss_task`` and ``rid``,
the paired-bootstrap unit (variant / gene-strand record id), taken from the analysis dataset
``fig2_lcl_variants/data/dataset/lcl427_rare.sites.tsv.gz``: the rows ``export_benchmark.py`` kept, in order,
every exported column text-equal to the Supplementary Data table. ``rid`` runs over 0..396,626, the 396,627
testable variant records of the scoring input (``data/inputs/variants.tsv.gz`` ``in_p2``): the bootstrap draws
396,627 records per resample, also those without a row here, so that number is passed to the compute code.

Gates (any failure exits non-zero; fidelity rows in ``<fidelity-dir>/lcl.tsv``): per task and site type,
positive / negative site rows, variant records (``rid``) and variant ids = ``data/compute_ascertainable/counts.tsv``
(Methods: 2,760 gain + 124,185 null; 5,723 loss + 57,817 null); AP recomputed from the written file (score +delta
for gains, -delta for losses) = ``compute_ascertainable/auprc.tsv`` and the ED Fig. 9a plot data ``auprc.csv``
(6 decimals); the loss-task nulls per site type = the ED Fig. 9b-e null sets (28,502 acceptor / 29,315 donor) and
the four case ranks recomputed from the file = the panels' ``ranks.csv``.

**RNA-seq accessions** (``lcl427_rnaseq_accessions.csv`` = Supplementary Data 1): the 427 rows of
``Supplementary_Data_1.xlsx`` (cell line, 1000 Genomes sample, ENCODE experiment, FASTQ R1 / R2) as CSV; checked
against ``lcl427_rnaseq_accessions.csv`` of the manuscript folder (same rows and order; its constant ``Assay``
column is not in the workbook) and the 1000 Genomes id rule (cell line with ``NA`` in place of ``GM``).

Usage (base env)::

    python collect_lcl.py --data-dir data --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import openpyxl
import polars as pl

from fidelity_rows import Fidelity
from release_io import (MANUSCRIPT, average_precision, expand, read_tsv_str, reread_equal, setup_logging,
                        tmp_path, write_tsv, write_tsv_gz)

LOGGER = logging.getLogger("collect_lcl")
SUPP = MANUSCRIPT / "manuscripts/supplementary_data"
SRC = SUPP / "lcl427_splice_benchmark.tsv.gz"
SRC_COLS = SUPP / "lcl427_splice_benchmark.columns.tsv"
SD1_XLSX = SUPP / "Supplementary_Data_1.xlsx"
SD1_CSV = SUPP / "lcl427_rnaseq_accessions.csv"
LCL = MANUSCRIPT / "figures/fig2_lcl_variants/data"
DATASET = LCL / "dataset/lcl427_rare.sites.tsv.gz"
INPUTS = LCL / "inputs/variants.tsv.gz"
COMPUTE = LCL / "compute_ascertainable"
PR_PLOT = LCL / "fig2_lcl_pr_loris_spliceai.v2"
CASES = LCL / "fig2_lcl_cases_2x2"
N_SRC = 219445
N_VAR = 396627
#: Methods counts: task -> (positives, nulls)
N_TASK = {"gain": (2760, 124185), "loss": (5723, 57817)}
N_NULL_SITE = {"acceptor": 28502, "donor": 29315}
#: model value in the figure repository's compute_pr tables -> score column prefix
MODELS = {"cisplice": "loris", "base": "spliceai"}
SIGN = {"gain": 1.0, "loss": -1.0}
#: benchmark column -> analysis dataset column (export_benchmark.RENAME, inverted)
DATASET_NAME = {"loris_ref": "fresp_ref", "loris_alt": "fresp_alt", "loris_delta": "fresp_delta"}
NEW_COLS = {
    "in_gain_task": ("Boolean", "row of the splice-site gain task: ascertainable_gain and (label = gain, or label = "
                     "null and testable)"),
    "in_loss_task": ("Boolean", "row of the splice-site loss task: ascertainable_loss and (label = loss, or label = "
                     "null and testable); its null rows of a site type are the null-rank reference set"),
    "rid": ("Int64", f"paired-bootstrap unit: id of the (variant_id, strand) record, 0-based, < {N_VAR} (the "
            f"{N_VAR:,} testable variant records of the scoring input; each resample draws {N_VAR:,} records with "
            "replacement, also records without a row in this table); rows sharing a rid are resampled together"),
}
SD1_HEADER = ("Cell line", "1000 Genomes sample", "ENCODE experiment", "FASTQ R1", "FASTQ R2")
#: Supplementary Data 1 column -> column of the manuscript folder's CSV
SD1_CSV_NAME = {"Cell line": "Cell line", "ENCODE experiment": "Experiment", "FASTQ R1": "FASTQ R1",
                "FASTQ R2": "FASTQ R2"}
N_LCL = 427


def task_expr(direction: str) -> pl.Expr:
    """Row filter of one task (``compute_pr.task_rows`` + ``--rows ascertainable``)."""
    return ((pl.col(f"ascertainable_{direction}") == "true")
            & ((pl.col("label") == direction) | ((pl.col("label") == "null") & (pl.col("testable") == "true"))))


def dataset_rid(src: pl.DataFrame) -> pl.Series:
    """``rid`` of every Supplementary Data row: the dataset rows ``export_benchmark.py`` kept, text-equal, in order."""
    ds = read_tsv_str(DATASET)
    keep = ((pl.col("rare_headline") == "true") & ((pl.col("label") != "null") | (pl.col("testable") == "true"))
            & (pl.col("ambiguous") == "false"))
    k = ds.filter(keep)
    assert k.height == src.height, f"dataset keeps {k.height} rows, Supplementary Data has {src.height}"
    exported = k.select([pl.col(DATASET_NAME.get(c, c)).alias(c) for c in src.columns])
    assert exported.equals(src), "dataset rows (export filter) != Supplementary Data rows, text for text"
    LOGGER.info("rid: %d dataset rows -> %d kept by the export filter, every exported column text-equal (%d cols)",
                ds.height, k.height, src.width)
    rid = k["rid"].cast(pl.Int64)
    # rid = the (variant_id, strand) record: 1:1 with that pair; < N_VAR = the in_p2 rows of the scoring input
    pairs = k.select("variant_id", "strand").with_columns(rid=rid)
    assert pairs.unique().height == pairs["rid"].n_unique() == pairs.select("variant_id", "strand").unique().height
    inp = pl.read_csv(INPUTS, separator="\t", columns=["rid", "in_p2"])
    assert inp["in_p2"].sum() == N_VAR, f"in_p2 rows {inp['in_p2'].sum()} != {N_VAR}"
    assert inp.filter(pl.col("in_p2"))["rid"].sort().equals(pl.Series("rid", range(N_VAR)), check_names=False)
    assert 0 <= rid.min() and rid.max() < N_VAR, f"rid range {rid.min()}..{rid.max()}"
    LOGGER.info("rid: %d distinct (variant, strand) records in the table, range %d..%d < %d bootstrap units "
                "(in_p2 rows of the scoring input)", rid.n_unique(), rid.min(), rid.max(), N_VAR)
    return rid


def gate_counts_ap(x: pl.DataFrame, fid: Fidelity) -> None:
    """Task counts vs ``counts.tsv`` / Methods, AP vs ``auprc.tsv`` / the ED Fig. 9a ``auprc.csv``."""
    counts = pl.read_csv(COMPUTE / "counts.tsv", separator="\t")
    ap_tab = pl.read_csv(COMPUTE / "auprc.tsv", separator="\t")
    ap_fig = pl.read_csv(PR_PLOT / "auprc.csv")
    for direction in ("gain", "loss"):
        t = x.filter(pl.col(f"in_{direction}_task") == "true")
        for site_type in ("all", "acceptor", "donor"):
            y = t if site_type == "all" else t.filter(pl.col("site_type") == site_type)
            pos, neg = y.filter(pl.col("label") == direction), y.filter(pl.col("label") == "null")
            assert pos.height + neg.height == y.height
            layout = "pooled" if site_type == "all" else "split"
            ref = counts.filter(pl.col("layout") == layout, pl.col("direction") == direction,
                                pl.col("site_type") == site_type).row(0, named=True)
            got = {"n_pos_sites": pos.height, "n_pos_variants": pos["rid"].n_unique(),
                   "n_pos_variant_ids": pos["variant_id"].n_unique(), "n_neg_sites": neg.height,
                   "n_neg_variants": neg["rid"].n_unique(), "n_neg_variant_ids": neg["variant_id"].n_unique()}
            for k, v in got.items():
                fid.add("counts", "-", f"{layout}.{direction}.{site_type}", k, y.height, v, ref[k], 0.0,
                        COMPUTE / "counts.tsv")
            if site_type == "all":
                for k, v, w in (("n_pos_sites", pos.height, N_TASK[direction][0]),
                                ("n_neg_sites", neg.height, N_TASK[direction][1])):
                    fid.add("methods_counts", "-", f"pooled.{direction}.all", k, y.height, v, w, 0.0, None)
            yy = (y["label"] == direction).to_numpy()
            for m, prefix in MODELS.items():
                ap = average_precision(SIGN[direction] * y[f"{prefix}_delta"].cast(pl.Float64).to_numpy(), yy)
                r = ap_tab.filter(pl.col("layout") == layout, pl.col("direction") == direction,
                                  pl.col("site_type") == site_type, pl.col("model") == m)["auprc"][0]
                fid.add("ap", prefix, f"{layout}.{direction}.{site_type}", "AP vs auprc.tsv (6 decimals)",
                        y.height, ap, r, 5e-7, COMPUTE / "auprc.tsv")
                if site_type == "all":
                    f = ap_fig.filter(pl.col("direction") == direction, pl.col("model") == m)["auprc"][0]
                    fid.add("ap_plot", prefix, f"pooled.{direction}.all", "AP vs ED9a auprc.csv (6 decimals)",
                            y.height, ap, f, 5e-7, PR_PLOT / "auprc.csv")


def gate_ranks(x: pl.DataFrame, fid: Fidelity) -> None:
    """Loss-task nulls per site type = the null-rank sets; the 4 case ranks recomputed vs ``ranks.csv``."""
    nulls = x.filter(pl.col("in_loss_task") == "true", pl.col("label") == "null")
    for st, n in N_NULL_SITE.items():
        fid.add("null_set", "-", f"loss.{st}", "loss-task null rows (Methods)", n,
                nulls.filter(pl.col("site_type") == st).height, n, 0.0, None)
    for f in sorted(CASES.glob("*/ranks.csv")):
        r = pl.read_csv(f).row(0, named=True)
        gene, var, case = r["case_id"].split(".")
        chrom, pos, ref, alt = var.split("-")
        site_type, direction = case.split("_")
        assert direction == "loss" and r["n_null_ascu"] == N_NULL_SITE[site_type], r
        row = x.filter(pl.col("variant_id") == f"{chrom}:{pos}:{ref}:{alt}", pl.col("gene_name") == gene,
                       pl.col("site_type") == site_type, pl.col("label") == "loss")
        assert row.height == 1, f"{r['case_id']}: {row.height} case rows"
        ns = nulls.filter(pl.col("site_type") == site_type)
        for prefix in ("spliceai", "loris"):
            case_s = -float(row[f"{prefix}_delta"].cast(pl.Float64)[0])
            null_s = np.sort(-ns[f"{prefix}_delta"].cast(pl.Float64).to_numpy())
            pct = 100 * (len(null_s) - np.searchsorted(null_s, case_s, side="left")) / len(null_s)
            fid.add("case_rank", prefix, r["case_id"], "null rank (%) vs ranks.csv (6 decimals)", len(null_s), pct,
                    r[f"{prefix}_rank_prob_ascu_pct"], 5e-7, f)


def collect_benchmark(out: Path, fid: Fidelity) -> None:
    """Subset, add the task flags and ``rid``, write, re-read and gate the benchmark table."""
    src = read_tsv_str(SRC)
    assert src.height == N_SRC, f"source rows {src.height} != {N_SRC}"
    doc = read_tsv_str(SRC_COLS)
    assert doc["column"].to_list() == src.columns, "columns.tsv != source columns"
    full = src.with_columns(**{f"in_{d}_task": task_expr(d).cast(pl.String) for d in ("gain", "loss")},
                            rid=dataset_rid(src).cast(pl.String))
    tab = full.filter((pl.col("in_gain_task") == "true") | (pl.col("in_loss_task") == "true"))
    LOGGER.info("kept %d of %d rows (gain task %d, loss task %d, both %d)", tab.height, src.height,
                (tab["in_gain_task"] == "true").sum(), (tab["in_loss_task"] == "true").sum(),
                ((tab["in_gain_task"] == "true") & (tab["in_loss_task"] == "true")).sum())
    path = out / "lcl427_benchmark.tsv.gz"
    write_tsv_gz(tab, path)
    back = reread_equal(path, tab)
    # every kept row is its source row, text for text (source order)
    key = src.filter(task_expr("gain") | task_expr("loss"))
    assert back.drop(*NEW_COLS).equals(key), "kept rows != source rows"
    gate_counts_ap(back, fid)
    gate_ranks(back, fid)
    cols = pl.concat([doc, pl.DataFrame({"column": list(NEW_COLS), "type": [t for t, _ in NEW_COLS.values()],
                                         "description": [d for _, d in NEW_COLS.values()]})])
    write_tsv(cols, out / "lcl427_benchmark.columns.tsv")
    reread_equal(out / "lcl427_benchmark.columns.tsv", cols)
    assert cols["column"].to_list() == back.columns


def collect_sd1(out: Path, fid: Fidelity) -> None:
    """Supplementary Data 1 (workbook rows) as CSV, checked against the manuscript folder's CSV."""
    ws = openpyxl.load_workbook(SD1_XLSX, read_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    assert ws.title == "Supplementary Data 1" and rows[0][0] == "Supplementary Data 1", "not Supplementary Data 1"
    assert tuple(rows[3]) == SD1_HEADER, f"header row {rows[3]}"
    body = [list(r) for r in rows[4:]]
    assert all(isinstance(v, str) and v for r in body for v in r), "empty / non-text cell"
    x = pl.DataFrame(body, schema=list(SD1_HEADER), orient="row")
    csv = pl.read_csv(SD1_CSV, infer_schema=False)
    fid.add("sd1", "-", "rows", "cell lines (Methods: 427)", x.height, x.height, N_LCL, 0.0, SD1_XLSX)
    fid.add("sd1", "-", "rows", "rows vs lcl427_rnaseq_accessions.csv", x.height, x.height, csv.height, 0.0, SD1_CSV)
    for c, cc in SD1_CSV_NAME.items():
        fid.add("sd1", "-", c, f"rows != CSV column {cc!r} (same order)", x.height,
                int((x[c] != csv[cc]).sum()), 0, 0.0, SD1_CSV)
    fid.add("sd1", "-", "1000 Genomes sample", "rows != cell line with NA in place of GM", x.height,
            int((x["1000 Genomes sample"] != x["Cell line"].str.replace("^GM", "NA")).sum()), 0, 0.0, SD1_XLSX)
    assert x["Cell line"].n_unique() == x["ENCODE experiment"].n_unique() == x.height, "duplicate cell line / exp."
    assert csv["Assay"].unique().to_list() == ["total RNA-seq"], "CSV Assay column not constant"
    path = out / "lcl427_rnaseq_accessions.csv"
    tmp = tmp_path(path)
    x.write_csv(tmp)
    os.replace(tmp, path)
    assert pl.read_csv(path, infer_schema=False).equals(x), f"{path}: re-read differs"
    LOGGER.info("wrote %s (%d rows x %d cols; re-read equal)", path, x.height, x.width)


def main() -> None:
    """CLI entry point: benchmark table + Supplementary Data 1, gated."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="data/ folder")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables (writes lcl.tsv)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    out = expand(args.data_dir) / "lcl"
    fid = Fidelity("lcl")
    collect_benchmark(out, fid)
    collect_sd1(out, fid)
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("lcl DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
