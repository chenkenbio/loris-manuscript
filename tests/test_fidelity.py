"""Fidelity of the loris functions against the manuscript's analysis outputs (local data only).

Each test re-derives a stored manuscript result with the loris package and requires equality:

* ``shuffle_exon`` (stop-free path) reproduces the saved csh017 stop-free chunk orders that the
  mRNA shuffle test replayed;
* ``rpdpp`` reproduces Fig. 1 / 2's R_PD/PP of SpliceAI and SpliceAI-LORIS (csh019 exact-site
  shuffle scores -> ``fig2_shuffle_bias/data/compute_shuffle_bias.p3nt.exact``);
* ``s3nt_raw`` / ``s3nt_expected`` / ``s3nt_corr`` reproduce Fig. 1d's whole-exon scores
  (``fig1_pwm/data/compute/<biotype>.periodicity.exon.whole.parquet``).

The sources live in the analysis / manuscript repos and the GRCh37 genome HDF5; every test is
skipped when they are absent. Run: ``python -m pytest tests/test_fidelity.py -q``.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest

import loris

HOME = Path(os.path.expanduser("~"))
ANALYSIS = HOME / "Documents/cisplice/cisplice"
MANUSCRIPT = HOME / "Documents/cisplice/cisplice-manuscript"
COHORT = ANALYSIS / "analysis/shuffle-test/canonical-cohort"
MANIFEST = COHORT / "csh017.stopfree_plain_p3nt/manifest.margin3.plain.tsv"
PERMS = COHORT / "csh017.stopfree_plain_p3nt/perms.tsv.gz"
SCORES = COHORT / "csh019.stopfree_plain_p3nt_exact/m3.spliceai_series/tracks/shuffle_scores.parquet"
BIAS = MANUSCRIPT / "figures/fig2_shuffle_bias/data/compute_shuffle_bias.p3nt.exact"
PERIODICITY = MANUSCRIPT / "figures/fig1_pwm/data/compute"
GENOME = HOME / "db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
COMPLEMENT = np.array([0, 4, 3, 2, 1], dtype=np.int64)      # N/A/C/G/T -> N/T/G/C/A


def need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"local source missing: {missing}")


def exon_codes(f: h5py.File, chrom: str, start: int, end: int, strand: str) -> np.ndarray:
    """Sense-strand int codes N/A/C/G/T = 0..4 of the 0-based half-open [start, end)."""
    raw = f[chrom][start:end].astype(np.int64)
    return COMPLEMENT[raw[::-1]] if strand == "-" else raw


def test_stopfree_orders_match_csh017() -> None:
    need(MANIFEST, PERMS, GENOME)
    kept = pl.read_csv(MANIFEST, separator="\t").filter(pl.col("status") == "kept")
    perms = pl.read_csv(PERMS, separator="\t")
    rng = np.random.default_rng(0)
    # 10 random exons + the first and last (the MCMC replay is slow on long exons: ~20 min for 42)
    picks = sorted(set(rng.choice(kept.height, 10, replace=False).tolist()) | {0, kept.height - 1})
    n = 0
    with h5py.File(GENOME, "r") as f:
        for i in picks:
            ex = kept.row(i, named=True)
            codes = exon_codes(f, ex["chrom"], ex["exon_start"], ex["exon_end"], ex["strand"])
            rows = perms.filter(pl.col("exon_id") == ex["exon_id"])
            assert rows.height == 90 and set(rows["exon_index"]) == {i}
            for r in rows.iter_rows(named=True):
                order = np.array([int(x) for x in r["chunk_order"].split(",")])
                want = loris.block_shuffle(codes, r["span_start"], r["span_end"], r["k"], None,
                                           perm=order)
                got = loris.shuffle_exon(codes, r["k"], r["replicate"], exon_index=i,
                                         cds_grid0=ex["cds_region_start"])
                assert np.array_equal(got, want), (ex["exon_id"], r["k"], r["replicate"])
                n += 1
    assert n == 90 * len(picks)


@pytest.mark.parametrize("handle, arm", [("spliceai.base.m1", "spliceai.base"),
                                         ("spliceai.lncrna.m1", "spliceai.lncrna")])
def test_rpdpp_matches_figure(handle: str, arm: str) -> None:
    need(SCORES, BIAS / f"{arm}.tsv")
    scores = pl.read_parquet(SCORES).filter((pl.col("handle") == handle)
                                            & (pl.col("member") == handle))
    got = loris.rpdpp(loris.shuffle_deltas(scores)).row(0, named=True)        # site "both"
    want = (pl.read_csv(BIAS / f"{arm}.tsv", separator="\t")
            .filter((pl.col("score") == "RF_ge4") & (pl.col("stat") == "mean")).row(0, named=True))
    assert got["n_exon"] == want["n_exon"] == 591
    for key in ("R", "R_lo", "R_hi"):
        assert got[key] == pytest.approx(want[key], rel=1e-12, abs=0), key


@pytest.mark.parametrize("biotype", ["mrna", "lncrna"])
def test_s3nt_matches_fig1d(biotype: str) -> None:
    path = PERIODICITY / f"{biotype}.periodicity.exon.whole.parquet"
    need(path, GENOME)
    df = pl.read_parquet(path)
    df = df.sample(2000, seed=0) if df.height > 2000 else df
    with h5py.File(GENOME, "r") as f:
        for r in df.iter_rows(named=True):
            # fig1 reads seq[start - 1:end] (1-based inclusive) and codes A/C/G/T = 0..3
            codes = exon_codes(f, r["chrom"], r["start"] - 1, r["end"], r["strand"]) - 1
            assert loris.s3nt_raw(codes) == pytest.approx(r["score"], rel=1e-12, abs=1e-15)
            assert loris.s3nt_expected(codes) == pytest.approx(r["expected"], rel=1e-12)
            assert loris.s3nt_corr(codes) == pytest.approx(r["excess"], rel=1e-9, abs=1e-15)
