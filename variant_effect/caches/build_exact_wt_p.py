#!/usr/bin/env python
"""csp052: exact-site per-exon WT P (SpliceAI 5-member mean REF donor / acceptor P).

The exact twin of the ``refP_*`` columns of
``performance-by-variant-type/per-exon-delta/results/exon_features.tsv`` (``04_exon_features.py
reference_p``: per member, the per-exon mean of ``donor_ref`` / ``acceptor_ref`` over the exon's
SNVs; then the mean over the 5 members; arms base = ``spliceai.base``, lnc =
``spliceai.lncrnaFT``), read from the csp052 exact SNV member files (fixed GNAO1_e2 donor).

Validation first: the same function on the stored ±3 preds dir must reproduce the stored
``refP_*`` columns (|Δ| < 1e-9). Writes ``caches/wt_p/exon_refP.exact.tsv``
(exon_key, refP_{donor,acceptor}_{base,lnc}, d_refP_{donor,acceptor}).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import polars as pl

LOGGER = logging.getLogger("build_exact_wt_p")
HERE = Path(__file__).resolve().parent
FT = HERE.parent.parent
GROUPED = FT / "performance-by-variant-type/results/opensplice/grouped_variants.parquet"
STORED_FEATURES = FT / "performance-by-variant-type/per-exon-delta/results/exon_features.tsv"
PM3_DIR = FT / "mpra-eval/eval_opensplice/preds"
EXACT_DIR = HERE.parent / "scores/opensplice_snv/exact.csp052/preds"
ARMS = {"base": "spliceai.base", "lnc": "spliceai.lncrnaFT"}
COLS = ["refP_donor_base", "refP_acceptor_base", "refP_donor_lnc", "refP_acceptor_lnc",
        "d_refP_donor", "d_refP_acceptor"]


def reference_p(preds_dir: Path, snvs: pl.DataFrame) -> pl.DataFrame:
    """Per-exon 5-member mean REF donor / acceptor P, base and lnc (04_exon_features logic)."""
    out = None
    for arm, prefix in ARMS.items():
        members = []
        for m in range(1, 6):
            pred = (pl.read_csv(preds_dir / f"{prefix}.m{m}.tsv", separator="\t",
                                columns=["variant_id", "donor_ref", "acceptor_ref"])
                    .join(snvs, left_on="variant_id", right_on="variant_key"))
            assert pred.height == snvs.height, (prefix, m, pred.height)
            spread = pred.group_by("exon_key").agg(
                (pl.col("donor_ref").max() - pl.col("donor_ref").min()).alias("d"),
                (pl.col("acceptor_ref").max() - pl.col("acceptor_ref").min()).alias("a"))
            assert spread.select(pl.max_horizontal("d", "a").max()).item() < 5e-3, prefix
            members.append(pred.group_by("exon_key").agg(pl.col("donor_ref", "acceptor_ref").mean()))
        mean = pl.concat(members).group_by("exon_key").agg(
            pl.col("donor_ref").mean().alias(f"refP_donor_{arm}"),
            pl.col("acceptor_ref").mean().alias(f"refP_acceptor_{arm}"))
        out = mean if out is None else out.join(mean, on="exon_key", how="full", coalesce=True)
    assert out is not None
    return out.with_columns(
        d_refP_donor=pl.col("refP_donor_lnc") - pl.col("refP_donor_base"),
        d_refP_acceptor=pl.col("refP_acceptor_lnc") - pl.col("refP_acceptor_base"),
    ).select("exon_key", *COLS).sort("exon_key")


def main() -> None:
    """Validate on ±3, then write the exact table."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    snvs = pl.read_parquet(GROUPED, columns=["variant_key", "exon_key"])
    LOGGER.info("grouped SNVs: %d rows, %d exons", snvs.height, snvs["exon_key"].n_unique())
    stored = pl.read_csv(STORED_FEATURES, separator="\t", columns=["exon_key", *COLS])
    pm3 = reference_p(PM3_DIR, snvs)
    j = pm3.join(stored, on="exon_key", suffix="_stored")
    assert j.height == stored.height == pm3.height
    d = max((j[c] - j[f"{c}_stored"]).abs().max() for c in COLS)
    LOGGER.info("±3 replay vs stored exon_features refP: max|d| %.2e over %d exons", d, j.height)
    assert d < 1e-9, d
    exact = reference_p(EXACT_DIR, snvs)
    assert exact.height == stored.height
    cmp = exact.join(stored, on="exon_key", suffix="_pm3")
    for c in COLS[:4]:
        dd = (cmp[c] - cmp[f"{c}_pm3"])
        LOGGER.info("  %-20s exact - pm3: median %.2e, max|d| %.3f (exon %s)", c, dd.median(),
                    dd.abs().max(), cmp["exon_key"][int(dd.abs().arg_max())])
    g = exact.filter(pl.col("exon_key") == "GNAO1_e2")
    LOGGER.info("GNAO1_e2 exact: %s", g.row(0, named=True))
    out = HERE / "caches/wt_p/exon_refP.exact.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    exact.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d exons)", out, exact.height)


if __name__ == "__main__":
    main()
