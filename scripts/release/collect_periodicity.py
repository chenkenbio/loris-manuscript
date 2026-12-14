#!/usr/bin/env python3
r"""Per-deletion change of the exon's 3-nt periodicity score, OpenSplice exonic 1-nt deletions (``data/periodicity/``).

Source: the manuscript's ``compute_periodicity_variant.py --group del1 --n-per-group 32155 --top-frac 1.0
--exact --whole`` table (``fig2_exon_gain_and_bias/periodicity_variants/all_exons/data/compute.exact.whole/
variants.del1.n32155.tsv``): every exonic 1-nt deletion whose deleted base lies in the exon's score window
(transcript offsets [3, L - 3)) and whose mutant exon is >= 36 nt, in the 599 scored OpenSplice exons;
whole-exon S_3nt of the WT and mutant exon, its shuffle expectation, the normalized score (excess), measured
ΔΨ and the inclusion-oriented SpliceAI / SpliceAI-LORIS ΔP. Copied as text (source row order = the
compute's seeded sample order) to ``opensplice_del1_s3nt.tsv.gz``.

Gates (any failure exits non-zero): source size / rows / unique ids; the written file re-reads equal to the
source text; d_excess = excess_mut − excess_wt and excess = score − expected (1e-12); the Fig. 2g statistics
recomputed from the written file with ``periodicity/fig2_exon_gain_and_bias/exon_rho.py`` (per-exon
Spearman ρ, n >= 5 deletions, bootstrap CIs, Wilcoxon tests) = the panel's plot data ``exon_rho.csv``,
``summary.csv`` and ``pairs.csv`` (``panel_periodicity_exon_rho.py --kind rho --style bar_v3 --all-only
--min-n 5 --x dexcess --exact --whole``), tolerance 1e-12. Fidelity rows: ``<fidelity-dir>/periodicity.tsv``.

Usage (base env)::

    python collect_periodicity.py --data-dir data --fidelity-dir data/logs/fidelity.<ts>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import polars as pl

from release_io import MANUSCRIPT, expand, read_tsv_str, rel_source, reread_equal, setup_logging, write_tsv, \
    write_tsv_gz

LOGGER = logging.getLogger("collect_periodicity")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "periodicity" / "fig2_exon_gain_and_bias"))
import exon_rho  # noqa: E402

VARIANTS = MANUSCRIPT / "figures/fig2_exon_gain_and_bias/periodicity_variants/all_exons/data"
SRC = VARIANTS / "compute.exact.whole/variants.del1.n32155.tsv"
FIG2G = VARIANTS / "periodicity_exon_rho.bar.v3.all.minn5.dexcess.exact.whole"
SRC_BYTES = 7_571_192
N_ROWS = 32_155
COLUMNS = ["variant_id", "exon_key", "group", "del_len", "offset", "score_wt", "score_mut", "expected_wt",
           "expected_mut", "excess_wt", "excess_mut", "d_excess", "delta_psi_pct", "spliceai", "loris"]
TOL = 1e-12
FID_COLUMNS = ["benchmark", "check", "arm", "column", "action", "metric", "n", "ours", "figure", "abs_diff",
               "tolerance", "gated", "metric_before", "metric_after", "source_csv"]


class Fidelity:
    """Fidelity rows (schema of ``data/predictions/fidelity.tsv``); every row is gated."""

    def __init__(self) -> None:
        self.rows: list[dict[str, str | None]] = []

    def add(self, check: str, arm: str, column: str, metric: str, n: int, ours: float, figure: float,
            source: Path) -> None:
        """One comparison row (logged)."""
        d = abs(ours - figure)
        self.rows.append({"benchmark": "periodicity", "check": check, "arm": arm, "column": column,
                          "action": "copied", "metric": metric, "n": str(n), "ours": repr(ours),
                          "figure": repr(figure), "abs_diff": repr(d), "tolerance": repr(TOL), "gated": "true",
                          "metric_before": None, "metric_after": None, "source_csv": rel_source(source)})
        LOGGER.info("fidelity %-10s %-9s %-14s %-34s n %5d ours %.12g figure %.12g |d| %.2e%s", check, arm,
                    column, metric, n, ours, figure, d, "" if d <= TOL else "  FAIL")

    def write(self, fid_dir: Path) -> None:
        """Write ``<fid_dir>/periodicity.tsv``; raise if any row exceeds its tolerance."""
        df = pl.DataFrame(self.rows, schema={c: pl.String for c in FID_COLUMNS})
        write_tsv(df, fid_dir / "periodicity.tsv")
        reread_equal(fid_dir / "periodicity.tsv", df)
        bad = df.filter(pl.col("abs_diff").cast(pl.Float64) > pl.col("tolerance").cast(pl.Float64))
        assert bad.is_empty(), f"fidelity FAIL ({bad.height} rows):\n{bad}"
        LOGGER.info("fidelity periodicity: %d rows PASS (max |d| %.3g)", df.height,
                    df["abs_diff"].cast(pl.Float64).max())


def gate_fig2g(path: Path, fid: Fidelity) -> None:
    """Per-exon ρ, summary and pairs recomputed from the written file vs the Fig. 2g plot data."""
    got = exon_rho.summarize(pl.read_csv(path, separator="\t"), exon_rho.MIN_N)
    keys = {"exon_rho": ["group", "exon_key"], "summary": ["group", "source"], "pairs": ["group", "a", "b"]}
    for name, key in keys.items():
        ref_path = FIG2G / f"{name}.csv"
        ref = pl.read_csv(ref_path)
        ours = got[name]
        assert ours.columns == ref.columns, f"{name}: columns {ours.columns} != {ref.columns}"
        both = ours.join(ref, on=key, how="full", coalesce=True, suffix="_fig")
        assert both.height == ours.height == ref.height, f"{name}: rows {ours.height} vs figure {ref.height}"
        for c in (c for c in ours.columns if c not in key):
            if name == "exon_rho":  # one row per column: max |d| over the exons
                d = float((both[c] - both[f"{c}_fig"]).abs().max())
                fid.add("fig2g", "del1", c, "max |d| over exons", both.height, d, 0.0, ref_path)
            else:
                for r in both.iter_rows(named=True):
                    arm = r["source"] if name == "summary" else f"{r['a']}-{r['b']}"
                    fid.add("fig2g", arm, c, f"{name} {c}", int(r["n_exons"]), float(r[c]), float(r[f"{c}_fig"]),
                            ref_path)


def main() -> None:
    """CLI entry point: copy, re-read, gate."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="data/ folder")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(sys.argv))
    assert SRC.stat().st_size == SRC_BYTES, f"{SRC}: {SRC.stat().st_size} bytes != {SRC_BYTES}"
    src = read_tsv_str(SRC)
    assert src.columns == COLUMNS, src.columns
    assert src.height == N_ROWS and src["variant_id"].is_unique().all(), src.height
    assert src["group"].unique().to_list() == ["del1"] and src["del_len"].unique().to_list() == ["1"]
    path = expand(args.data_dir) / "periodicity" / "opensplice_del1_s3nt.tsv.gz"
    write_tsv_gz(src, path)
    reread_equal(path, src)
    num = pl.read_csv(path, separator="\t")
    assert num.null_count().sum_horizontal().item() == 0, "null values"
    gaps = {"d_excess": (num["d_excess"] - (num["excess_mut"] - num["excess_wt"])).abs().max(),
            **{f"excess_{s}": (num[f"excess_{s}"] - (num[f"score_{s}"] - num[f"expected_{s}"])).abs().max()
               for s in ("wt", "mut")}}
    assert max(gaps.values()) <= TOL, gaps
    LOGGER.info("check: %d deletions, %d exons; identities |d| %s", num.height, num["exon_key"].n_unique(),
                {k: f"{v:.1e}" for k, v in gaps.items()})
    fid = Fidelity()
    gate_fig2g(path, fid)
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("periodicity DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
