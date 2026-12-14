#!/usr/bin/env python3
r"""Block-shuffle scores of the manuscript (``data/shuffle/scores.*.tsv.gz``).

One file per call (``collect_release.sh`` runs the four steps in parallel):

* ``mrna``: ``scores.mrna.tsv.gz``, the 591-exon coding cohort (csh019: stop-free orders, exact
  annotated-site readout), base + LORIS of the 5 models and the AlphaGenome adapter arm;
* ``mrna_controls``: ``scores.mrna_controls.tsv.gz``, the three SpliceAI training controls of
  Fig. 2c on the same cohort (csp060 mRNA-FT / lncRNA-FT, csh019 joint training);
* ``lncrna``: ``scores.lncrna.tsv.gz``, the 571-exon lncRNA control cohort (csh020,
  unconstrained orders), the 5 base models;
* ``margin_sweep``: ``scores.margin_sweep.tsv.gz`` + ``exons/margin_sweep/<cohort>.m<M>.manifest.tsv``,
  SpliceAI base at protected margins 1 / 10 / 20 / 50 nt on the common exon set (csh021; margin 3 =
  the ``spliceai.base`` rows of ``scores.mrna`` / ``scores.lncrna`` on the same exons).

Figures use one weight per model (``fig1_shuffling_test/style.ARM_MEMBERS``): each model is the
``member`` rows of that weight in its run (``MODELS``: release name <- run, member, figure arm).
One tidy long table per file, one row per exon x model x (k, replicate): ``exon_id, exon_index``
(row of the cohort manifest, 0-based), ``model``, ``k`` (0 = the reference sequence, replicate =
seed = -1), ``replicate, seed`` (the scorer's), ``donor_orig, acceptor_orig`` (reference P at the
annotated donor = last exon base / acceptor = first exon base), ``donor_shuf, acceptor_shuf``
(P of the shuffled sequence; = the reference P on the k = 0 row). The margin file adds
``cohort, margin`` in front. Values are copied, not recomputed: polars' round-trip text of the
parquet float64 (bit-checked); rows in ``MODELS`` order, then exon_index, k, replicate. Model names
follow the ``predictions/`` columns (``<backbone>.<variant>``).

Self-checks per model: every manifest exon with 1 + 9 x 10 rows, the scorer's span = the manifest
span, one reference P per exon and site, reference rows P = reference P, no nulls / NaN; the
written file re-reads equal to the frame written.

Fidelity gate (fails loudly; rows to ``<fidelity-dir>/shuffle.<step>.tsv``, the schema of
``predictions/fidelity.tsv``): the figure numbers recomputed from the written table (re-read as
text) with ``loris.shuffle_deltas`` / ``loris.rpdpp`` / ``loris.shuffle_magnitudes`` (paired
differences: the same exon resamples, seed 0, 2,000 draws) vs the manuscript's plot data:

* mrna: Fig. 1d R_PD/PP [CI] (5 base models; SpliceAI2 not released), Fig. 2b R / ΔR [CI, p] of the
  5 pairs (``summary.p3nt.exact/{scores,pairs}.tsv``, ``changes.csv``), ED Fig. 2b-g per-exon ΔP /
  |ΔP|, per-k summary and per-site R, ED Fig. 5 per-exon ΔP and per-site R / ΔR, Fig. 1g and
  Supp. Fig. 2 mRNA bars;
* mrna_controls: Fig. 2c log2 R_PD/PP, csp060 ``rf_ratio.tsv``, the joint-base R table;
* lncrna: Fig. 1g lncRNA bars and CPC2-free rows, Supp. Fig. 2 lncRNA bars;
* margin_sweep: Supp. Fig. 3 R [CI], m_num / m_den, paired dlog2R vs 3 nt [CI] and the per-exon
  ΔP / |ΔP| of every margin.

Usage (base env)::

    python collect_shuffle.py --step mrna --data-dir data --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from release_io import (ANALYSIS, MANUSCRIPT, copy_verbatim, expand, rel_source, reread_equal,
                        setup_logging, write_tsv, write_tsv_gz)

ROOT = Path(__file__).resolve().parents[2]  # repository root (loris itself: the loris-splicing package)
sys.path.insert(0, str(ROOT))
import loris  # noqa: E402

LOGGER = logging.getLogger("collect_shuffle")
CSH019 = ANALYSIS / "analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact"
CSP060 = ANALYSIS / "analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/shuffle"
FIG = MANUSCRIPT / "figures"
LNC = FIG / "supp_lncRNA-shuffle-control"
CSH020 = LNC / "data/scores/csh020.shuffle_p3nt_exact"
SWEEP = FIG / "supp_margin_sweep"
CSH021 = SWEEP / "data/scores/csh021"
MANIFEST = {"mrna": CSH019 / "manifest.margin3.plain.tsv", "lncrna": LNC / "data/cohort/manifest.margin3.plain.tsv"}
CPC2FREE = LNC / "data/cohort/cpc2free.exons.tsv"
N_REP, KS = 10, tuple(range(1, 10))
TOL, TOL_EXON = 1e-9, 1e-12  # R / CI / ΔR values; per-exon and per-k means
SITES = ("donor", "acceptor")

#: step -> release model -> (scores parquet, member, figure arm key)
MODELS: dict[str, dict[str, tuple[Path, str, str]]] = {
    "mrna": {
        "spliceai.base": (CSH019 / "m3.spliceai_series", "spliceai.base.m1", "spliceai.base"),
        "spliceai.loris": (CSH019 / "m3.spliceai_series", "spliceai.lncrna.m1", "spliceai.lncrna"),
        "pangolin.base": (CSH019 / "m3.spliceai_series", "pangolin.base::t0r1", "pangolin.base"),
        "pangolin.loris": (CSH019 / "m3.spliceai_series", "pangolin.lncrna.r1t0", "pangolin.lncrna"),
        "alphagenome.published": (CSH019 / "m3.alphagenome_S16384", "alphagenome.S16384", "alphagenome.S16384"),
        "alphagenome.base": (CSH019 / "m3.alphagenome_ft_S16384", "alphagenome.base.S16384",
                             "alphagenome.base.S16384"),
        "alphagenome.loris": (CSH019 / "m3.alphagenome_ft_S16384", "alphagenome.lncrna.S16384",
                              "alphagenome.lncrna.S16384"),
        "splicebert.base": (CSH019 / "m3.splicebert", "splicebert.base.gtex2020", "splicebert.base"),
        "splicebert.loris": (CSH019 / "m3.splicebert", "splicebert.mlm-mrna-lncrna-ft.seed2020",
                             "splicebert.lncrna"),
        "sptransformer.base": (CSH019 / "m3.sptransformer", "sptransformer", "sptransformer"),
        "sptransformer.loris": (CSH019 / "m3.sptransformer_fullft", "sptransformer.lncrna.fullFT.lr1e-4",
                                "sptransformer.lncrna"),
    },
    "mrna_controls": {
        "spliceai.mrna_ft": (CSP060, "spliceai.novmrnaFT.m1", "spliceai.novmrnaFT"),
        "spliceai.lncrna_ft": (CSP060, "spliceai.novlncFT.m1", "spliceai.novlncFT"),
        "spliceai.joint": (CSH019 / "m3.joint_base", "joint-base.s0.ep09", "jointbase"),
    },
    "lncrna": {
        "spliceai.base": (CSH020 / "m3.spliceai_base", "spliceai.base.m1", "spliceai.base"),
        "pangolin.base": (CSH020 / "m3.pangolin_base", "pangolin.base::t0r1", "pangolin.base"),
        "alphagenome.published": (CSH020 / "m3.alphagenome_S16384", "alphagenome.S16384", "alphagenome.S16384"),
        "splicebert.base": (CSH020 / "m3.splicebert", "splicebert.base.gtex2020", "splicebert.base"),
        "sptransformer.base": (CSH020 / "m3.sptransformer", "sptransformer", "sptransformer"),
    },
}
#: base models of Fig. 1 (ED Fig. 2 tag -> release model); FT pairs of Fig. 2b / ED Fig. 5 (tag -> base, LORIS)
BASE = {"spliceai": "spliceai.base", "pangolin": "pangolin.base", "alphagenome": "alphagenome.published",
        "splicebert": "splicebert.base", "sptransformer": "sptransformer.base"}
PAIRS = {"spliceai": ("spliceai.base", "spliceai.loris"), "pangolin": ("pangolin.base", "pangolin.loris"),
         "alphagenome": ("alphagenome.base", "alphagenome.loris"),
         "splicebert": ("splicebert.base", "splicebert.loris"),
         "sptransformer": ("sptransformer.base", "sptransformer.loris")}
PAIR_NAMES = {"spliceai": "SpliceAI", "pangolin": "Pangolin", "alphagenome": "AlphaGenome",
              "splicebert": "SpliceBERT", "sptransformer": "SpliceTransformer"}
#: Supp. Fig. 2 versions (fig2_readingframe_bias.compute_readingframe_bias.VERSIONS): PD ks, PP ks
VERSIONS = {"fs_all": ((1, 2, 4, 5, 7, 8), (3, 6)), "fs_ge4": ((4, 5, 7, 8), (3, 6)),
            "pd45_pp3": ((4, 5), (3,)), "pd78_pp6": ((7, 8), (6,))}
#: Fig. 2c bar key -> release model (the 5 SpliceAI training arms)
FIG2C = {"spliceai": "spliceai.base", "novmrnaft": "spliceai.mrna_ft", "joint": "spliceai.joint",
         "novlncft": "spliceai.lncrna_ft", "loris": "spliceai.loris"}
MARGINS = (1, 10, 20, 50)  # csh021 margins in the file (3 = scores.mrna / scores.lncrna; 0 dropped)
SWEEP_COHORTS = ("mrna", "lncrna")
# plot data
ED2 = str(FIG / "fig1_shuffling_test/data/ladder_violin_raw_{}_sites.p3nt.exact")
ED5 = str(FIG / "fig2_shuffle_bias/data/ladder_violin_raw_{}_ft.p3nt.exact")
FIG1D = FIG / "fig1_shuffling_test/data/scatter_rdel_rpdpp.p3nt.noci.nomeas.exact.v3/points.csv"
SUMMARY = FIG / "fig2_shuffle_bias/data/summary.p3nt.exact"
CHANGES = FIG / "fig2_shuffle_bias/data/bias_dot-arrow.p3nt.ties.w72.exact.v2.log2/changes.csv"
FIG1G = LNC / "data/rshuffle_dot-arrow_mrna-lncrna.p3nt.exact/bars.csv"
RSHUFFLE = LNC / "data/compute_rshuffle.p3nt.exact"
SF2 = str(FIG / "fig2_readingframe_bias/data/rfratio_bars_mrna-lncrna_{}.p3nt.exact/bars.csv")
FIG2C_BARS = FIG / "extended_fig_training_arms/data/bias_perf_bars.v8_hbar/bars.csv"
JOINT = FIG / "extended_fig_joint_base/data/compute/shuffle_bias.p3nt.exact/jointbase.tsv"
RF_RATIO = CSP060 / "metrics/rf_ratio.tsv"
SF3 = SWEEP / "data/margin_sweep_rpdpp/points.csv"
SF3_K = {"raw": SWEEP / "data/margin_sweep_k1-9/per_exon.csv", "abs": SWEEP / "data/margin_sweep_k1-9.abs/per_exon.csv"}
COLUMNS = ["exon_id", "exon_index", "model", "k", "replicate", "seed", "donor_orig", "acceptor_orig",
           "donor_shuf", "acceptor_shuf"]
FLOATS = ["donor_orig", "acceptor_orig", "donor_shuf", "acceptor_shuf"]


# ------------------------------------------------------------------ fidelity rows
class Fidelity:
    """(check, arm, metric, ours, figure) rows of one step, schema of ``predictions/fidelity.tsv``."""

    COLUMNS = ["benchmark", "check", "arm", "column", "action", "metric", "n", "ours", "figure", "abs_diff",
               "tolerance", "gated", "metric_before", "metric_after", "source_csv"]

    def __init__(self, benchmark: str) -> None:
        self.benchmark, self.rows = benchmark, []

    def add(self, check: str, arm: str, column: str, metric: str, n: int, ours: float, figure: float,
            source: Path | None, tol: float = TOL) -> None:
        """One gated comparison row (logged; failures raised by :meth:`write`)."""
        d = abs(ours - figure)
        self.rows.append({"benchmark": self.benchmark, "check": check, "arm": arm, "column": column,
                          "action": "copied", "metric": metric, "n": str(n), "ours": repr(float(ours)),
                          "figure": repr(float(figure)), "abs_diff": repr(float(d)), "tolerance": repr(tol),
                          "gated": "true", "metric_before": None, "metric_after": None,
                          "source_csv": rel_source(source) if source else "-"})
        LOGGER.info("fidelity %-18s %-22s %-24s n %6d ours %.12g figure %.12g |d| %.2e%s", check, column, metric,
                    n, ours, figure, d, "" if d <= tol else "  FAIL")

    def max_diff(self, check: str, arm: str, column: str, metric: str, ours: pl.Series, figure: pl.Series,
                 source: Path, tol: float = TOL_EXON) -> None:
        """One row for a vector comparison: max |ours - figure| (figure := 0)."""
        assert ours.len() == figure.len() and ours.null_count() == figure.null_count() == 0, (check, column)
        d = float((ours.cast(pl.Float64) - figure.cast(pl.Float64)).abs().max())
        self.add(check, arm, column, f"max |d| {metric}", ours.len(), d, 0.0, source, tol)

    def write(self, fid_dir: Path) -> None:
        """Write ``<fid_dir>/<benchmark>.tsv``; raise if any row exceeds its tolerance."""
        df = pl.DataFrame(self.rows, schema={c: pl.String for c in self.COLUMNS})
        path = fid_dir / f"{self.benchmark}.tsv"
        write_tsv(df, path)
        reread_equal(path, df)
        bad = df.filter(pl.col("abs_diff").cast(pl.Float64) > pl.col("tolerance").cast(pl.Float64))
        assert bad.is_empty(), f"fidelity FAIL ({bad.height} rows):\n{bad}"
        LOGGER.info("fidelity %s: %d rows PASS (max |d| %.3g)", self.benchmark, df.height,
                    df["abs_diff"].cast(pl.Float64).max())


# ------------------------------------------------------------------ build
def manifest_index(path: Path) -> pl.DataFrame:
    """``exon_id, exon_index`` (row order), ``region_start, region_len`` of a cohort manifest."""
    m = pl.read_csv(path, separator="\t")
    if "status" in m.columns:
        assert (m["status"] == "kept").all(), f"{path}: non-kept rows"
    assert m["exon_id"].is_unique().all(), path
    return m.select("exon_id", pl.int_range(pl.len(), dtype=pl.Int64).alias("exon_index"), "region_start",
                    "region_len")


def member_table(run: Path, member: str, model: str, man: pl.DataFrame) -> pl.DataFrame:
    """Deposit rows (``COLUMNS``, typed) of one weight's rows in a scorer run, checked."""
    path = run / "tracks/shuffle_scores.parquet"
    src = pl.scan_parquet(path).filter(pl.col("member") == member).collect()
    n = man.height
    assert src.height == n * (1 + len(KS) * N_REP), f"{model}: {src.height} rows for {n} exons"
    assert set(src["exon_id"]) == set(man["exon_id"]), f"{model}: exons != manifest"
    assert (src["codon_offset"] == 0).all(), f"{model}: codon-offset rows"
    assert src.select("exon_id", "mode", "replicate").is_unique().all(), f"{model}: duplicate rows"
    span = src.select("exon_id", "region_start", "region_len").unique()
    j = span.join(man, on="exon_id", suffix="_man", validate="1:1")
    assert j.height == n and (j["region_start"] == j["region_start_man"]).all() \
        and (j["region_len"] == j["region_len_man"]).all(), f"{model}: scored span != manifest span"
    ref = src.filter(pl.col("mode") == "original")
    assert ref.height == n and (ref["replicate"] == -1).all() and (ref["seed"] == -1).all(), model
    for s in SITES:
        assert (ref[f"{s}_score"] == ref[f"orig_{s}_score"]).all(), f"{model}: reference P != orig P ({s})"
        nu = src.group_by("exon_id").agg(pl.col(f"orig_{s}_score").n_unique())[f"orig_{s}_score"]
        assert (nu == 1).all(), f"{model}: several reference P per exon ({s})"
    shuf = src.filter(pl.col("mode") != "original")
    reps = shuf.group_by("exon_id", "mode").agg(pl.col("replicate").sort())["replicate"]
    assert all(r.to_list() == list(range(N_REP)) for r in reps), f"{model}: replicates != 0..9"
    out = (src.join(man.select("exon_id", "exon_index"), on="exon_id", how="left", validate="m:1")
           .select("exon_id", "exon_index", pl.lit(model).alias("model"),
                   pl.col("mode").replace("original", "k0").str.strip_prefix("k").cast(pl.Int64).alias("k"),
                   "replicate", "seed",
                   pl.col("orig_donor_score").alias("donor_orig"), pl.col("orig_acceptor_score").alias("acceptor_orig"),
                   pl.col("donor_score").alias("donor_shuf"), pl.col("acceptor_score").alias("acceptor_shuf"))
           .sort("exon_index", "k", "replicate"))
    assert sorted(out["k"].unique().to_list()) == [0, *KS], f"{model}: modes"
    assert out.null_count().sum_horizontal().item() == 0 and not out.select(
        pl.any_horizontal(pl.col(FLOATS).is_nan())).to_series().any(), f"{model}: null / NaN"
    LOGGER.info("%s <- %s member %s: %s rows, %d exons", model, rel_source(path), member, f"{out.height:,}", n)
    return out


def as_text(df: pl.DataFrame) -> pl.DataFrame:
    """Every column -> String; float columns asserted to round-trip bit for bit."""
    out = df.with_columns(pl.all().cast(pl.String))
    for c in FLOATS:
        a = out[c].cast(pl.Float64).to_numpy().view(np.int64)
        assert np.array_equal(a, df[c].to_numpy().view(np.int64)), f"{c}: text round trip"
    return out


def typed(text: pl.DataFrame) -> pl.DataFrame:
    """A re-read deposit table (text) with integer / float columns typed."""
    ints = [c for c in ("margin", "exon_index", "k", "replicate", "seed") if c in text.columns]
    return text.with_columns(pl.col(ints).cast(pl.Int64), pl.col(FLOATS).cast(pl.Float64))


def write_scores(frames: list[pl.DataFrame], path: Path) -> pl.DataFrame:
    """Concatenate, write as text, re-read; returns the typed re-read table."""
    table = as_text(pl.concat(frames))
    write_tsv_gz(table, path)
    return typed(reread_equal(path, table))


# ------------------------------------------------------------------ metrics (loris)
def deltas(scores: pl.DataFrame, model: str, exons: list[str] | None = None) -> pl.DataFrame:
    """``loris.shuffle_deltas`` of one model of a deposit table (optionally an exon subset)."""
    sub = scores.filter(pl.col("model") == model)
    if exons is not None:
        sub = sub.filter(pl.col("exon_id").is_in(exons))
    return loris.shuffle_deltas(sub.select(
        "exon_id", pl.when(pl.col("k") == 0).then(pl.lit("original")).otherwise(pl.format("k{}", "k")).alias("mode"),
        "replicate", pl.col("donor_shuf").alias("donor_score"), pl.col("acceptor_shuf").alias("acceptor_score"),
        pl.col("donor_orig").alias("orig_donor_score"), pl.col("acceptor_orig").alias("orig_acceptor_score")))


def per_exon(d: pl.DataFrame) -> pl.DataFrame:
    """Per exon x site x k: ``value`` = mean ΔP, ``magnitude`` = mean |ΔP| (= ``loris.shuffle_magnitudes``)."""
    out = (d.group_by("exon_id", "site", "k")
           .agg(pl.col("delta").mean().alias("value"), pl.len().alias("n_rep")).sort("exon_id", "site", "k"))
    mag = loris.shuffle_magnitudes(d)
    assert out.select("exon_id", "site", "k").equals(mag.select("exon_id", "site", "k"))
    return out.with_columns(mag["m"].alias("magnitude"))


def class_means(d: pl.DataFrame, pd_k: tuple[int, ...], pp_k: tuple[int, ...]
                ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Sorted exon ids and the per exon x (donor, acceptor) mean |ΔP| over ``pd_k`` / ``pp_k``."""
    m = (loris.shuffle_magnitudes(d.filter(pl.col("k").is_in(pd_k + pp_k)))
         .with_columns(pl.format("{}_{}", "k", "site").alias("key"))
         .pivot(on="key", index="exon_id", values="m").sort("exon_id"))
    arr = {k: m.select(f"{k}_donor", f"{k}_acceptor").to_numpy() for k in pd_k + pp_k}
    return (m["exon_id"].to_list(), np.mean([arr[k] for k in pd_k], axis=0),
            np.mean([arr[k] for k in pp_k], axis=0))


def boot_r(m_pd: np.ndarray, m_pp: np.ndarray, sl: slice) -> np.ndarray:
    """Bootstrap R of one site selection (exon resamples: seed 0, 2,000 draws, as ``loris.rpdpp``)."""
    n = m_pd.shape[0]
    idx = np.random.default_rng(0).integers(0, n, size=(2000, n))
    a, b = m_pd[:, sl], m_pp[:, sl]
    return a[idx].reshape(2000, -1).mean(axis=1) / b[idx].reshape(2000, -1).mean(axis=1)


def paired(d_base: pl.DataFrame, d_ft: pl.DataFrame, site: str = "both", log2: bool = False
           ) -> dict[str, float]:
    """Paired difference ``R_ft - R_base`` (or of log2 R) [95 % CI, two-sided bootstrap p]."""
    sl = {"both": slice(None), "donor": slice(0, 1), "acceptor": slice(1, 2)}[site]
    (ids_b, pd_b, pp_b), (ids_f, pd_f, pp_f) = (class_means(x, loris.PD_K, loris.PP_K) for x in (d_base, d_ft))
    assert ids_b == ids_f, "the two arms are not on the same exons"
    f = np.log2 if log2 else (lambda x: x)  # noqa: E731
    draws = f(boot_r(pd_f, pp_f, sl)) - f(boot_r(pd_b, pp_b, sl))
    est = f(pd_f[:, sl].mean() / pp_f[:, sl].mean()) - f(pd_b[:, sl].mean() / pp_b[:, sl].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = max(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())), 1 / 2000)
    return {"d": float(est), "lo": float(lo), "hi": float(hi), "p": float(p)}


def rp(d: pl.DataFrame, site: str = "both", **kw: object) -> dict:
    """One site row of ``loris.rpdpp``."""
    return loris.rpdpp(d, **kw).filter(pl.col("site") == site).row(0, named=True)


def check_r(fid: Fidelity, check: str, arm: str, model: str, got: dict, ref: dict, src: Path,
            keys: dict[str, str] | None = None) -> None:
    """Gate R / R_lo / R_hi (``keys``: ours -> figure column) of one model."""
    for mine, theirs in (keys or {"R": "R", "R_lo": "R_lo", "R_hi": "R_hi"}).items():
        fid.add(check, arm, model, theirs, got["n_exon"], got[mine], ref[theirs], src)


# ------------------------------------------------------------------ gates
def ladder_gates(scores: pl.DataFrame, fid: Fidelity, man: pl.DataFrame) -> None:
    """ED Fig. 2b-g (5 base models) and ED Fig. 5 (5 pairs): per-exon ΔP / |ΔP|, summary, per-site R / ΔR."""
    for tag, model in BASE.items():
        arm = MODELS["mrna"][model][2]
        d = deltas(scores, model)
        mine = per_exon(d)
        src = Path(ED2.format(tag))
        ref = pl.read_csv(src / "per_exon.csv").filter(pl.col("arm") == arm)
        j = ref.join(mine, left_on=["exon_id", "site", "block_size"], right_on=["exon_id", "site", "k"],
                     how="full", suffix="_ours", validate="1:1")
        assert j.height == ref.height == mine.height == man.height * 2 * len(KS), (tag, j.height)
        assert (j["n_rep"] == j["n_rep_ours"]).all(), tag
        fid.max_diff("ed2_per_exon", arm, model, "value (mean dP)", j["value_ours"], j["value"], src / "per_exon.csv")
        fid.max_diff("ed2_per_exon", arm, model, "magnitude (mean |dP|)", j["magnitude_ours"], j["magnitude"],
                     src / "per_exon.csv")
        summ = (mine.group_by("site", "k").agg(pl.col("value").mean().alias("mean"), pl.col("value").std().alias("sd"),
                                               pl.col("value").median().alias("median"), pl.len().alias("n")))
        sref = pl.read_csv(src / "summary.csv").filter(pl.col("arm") == arm)
        js = sref.join(summ, left_on=["site", "block_size"], right_on=["site", "k"], suffix="_ours", validate="1:1")
        assert js.height == 2 * len(KS) and (js["n"] == js["n_ours"]).all(), tag
        for c in ("mean", "sd", "median"):
            fid.max_diff("ed2_summary", arm, model, f"per-k {c}", js[f"{c}_ours"], js[c], src / "summary.csv")
        bias = pl.read_csv(src / "bias.csv").filter(pl.col("arm") == arm)
        for site in SITES:
            check_r(fid, f"ed2_bias_{site}", arm, model, rp(d, site),
                    bias.filter(pl.col("site") == site).row(0, named=True), src / "bias.csv")
    for tag, (base, ft) in PAIRS.items():
        arms = [MODELS["mrna"][m][2] for m in (base, ft)]
        src = Path(ED5.format(tag))
        ref = pl.read_csv(src / "per_exon.csv")
        bias = pl.read_csv(src / "bias.csv").filter(pl.col("stat") == "mean")
        dd = {m: deltas(scores, m) for m in (base, ft)}
        for arm, model in zip(arms, (base, ft)):
            mine = per_exon(dd[model])
            j = ref.filter(pl.col("arm") == arm).join(mine, left_on=["exon_id", "site", "block_size"],
                                                      right_on=["exon_id", "site", "k"], suffix="_ours",
                                                      validate="1:1")
            assert j.height == mine.height == man.height * 2 * len(KS), (tag, arm)
            fid.max_diff("ed5_per_exon", arm, model, "value (mean dP)", j["value_ours"], j["value"],
                         src / "per_exon.csv")
            for site in SITES:
                got = rp(dd[model], site)
                check_r(fid, f"ed5_bias_{site}", arm, model, got,
                        bias.filter((pl.col("arm") == arm) & (pl.col("site") == site)).row(0, named=True),
                        src / "bias.csv")
                b = bias.filter((pl.col("arm") == arm) & (pl.col("site") == site)).row(0, named=True)
                fid.add(f"ed5_bias_{site}", arm, model, "m_num", got["n_exon"], got["m_pd"], b["m_num"], src / "bias.csv")
                fid.add(f"ed5_bias_{site}", arm, model, "m_den", got["n_exon"], got["m_pp"], b["m_den"], src / "bias.csv")
        pairs = pl.read_csv(src / "bias_pairs.csv").filter(pl.col("stat") == "mean")
        for site in SITES:
            got = paired(dd[base], dd[ft], site)
            ref_p = pairs.filter(pl.col("site") == site).row(0, named=True)
            for mine, theirs in (("d", "dR"), ("lo", "dR_lo"), ("hi", "dR_hi"), ("p", "p_boot")):
                fid.add(f"ed5_dR_{site}", f"{arms[0]}->{arms[1]}", ft, theirs, man.height, got[mine], ref_p[theirs],
                        src / "bias_pairs.csv")


def mrna_gates(scores: pl.DataFrame, fid: Fidelity, man: pl.DataFrame) -> None:
    """Fig. 1d, Fig. 2b (R, ΔR, log2 changes), ED Fig. 2 / 5, Fig. 1g and Supp. Fig. 2 mRNA rows."""
    dd = {m: deltas(scores, m) for m in MODELS["mrna"]}
    both = {m: rp(d) for m, d in dd.items()}
    fig1d = pl.read_csv(FIG1D)
    for model in BASE.values():
        arm = MODELS["mrna"][model][2]
        check_r(fid, "fig1d_rpdpp", arm, model, both[model], fig1d.filter(pl.col("arm") == arm).row(0, named=True),
                FIG1D, {"R": "R_pdpp", "R_lo": "R_pdpp_lo", "R_hi": "R_pdpp_hi"})
    scores_tsv = pl.read_csv(SUMMARY / "scores.tsv", separator="\t").filter(
        (pl.col("score") == "RF_ge4") & (pl.col("stat") == "mean"))
    for model, (_, _, arm) in MODELS["mrna"].items():
        ref = scores_tsv.filter(pl.col("arm") == arm).row(0, named=True)
        check_r(fid, "fig2b_rpdpp", arm, model, both[model], ref, SUMMARY / "scores.tsv")
        fid.add("fig2b_rpdpp", arm, model, "m_num", 591, both[model]["m_pd"], ref["m_num"], SUMMARY / "scores.tsv")
        fid.add("fig2b_rpdpp", arm, model, "m_den", 591, both[model]["m_pp"], ref["m_den"], SUMMARY / "scores.tsv")
    pairs = pl.read_csv(SUMMARY / "pairs.tsv", separator="\t").filter(
        (pl.col("score") == "RF_ge4") & (pl.col("stat") == "mean") & (pl.col("ft_kind") == "lncRNA-FT"))
    changes = pl.read_csv(CHANGES).filter(pl.col("metric") == "log2RF_ge4")
    for tag, (base, ft) in PAIRS.items():
        arms = (MODELS["mrna"][base][2], MODELS["mrna"][ft][2])
        ref = pairs.filter((pl.col("base") == arms[0]) & (pl.col("ft") == arms[1])).row(0, named=True)
        got = paired(dd[base], dd[ft])
        for mine, theirs in (("d", "dR"), ("lo", "dR_lo"), ("hi", "dR_hi"), ("p", "p_boot")):
            fid.add("fig2b_dR", f"{arms[0]}->{arms[1]}", ft, theirs, 591, got[mine], ref[theirs], SUMMARY / "pairs.tsv")
        ch = changes.filter(pl.col("backbone") == PAIR_NAMES[tag]).row(0, named=True)
        lb, lf = np.log2(both[base]["R"]), np.log2(both[ft]["R"])
        fid.add("fig2b_log2R", arms[0], base, "base", 591, lb, ch["base"], CHANGES)
        fid.add("fig2b_log2R", arms[1], ft, "ft", 591, lf, ch["ft"], CHANGES)
        fid.add("fig2b_log2R", arms[1], ft, "pct", 591, 100 * (lf - lb) / abs(lb), ch["pct"], CHANGES)
    ladder_gates(scores, fid, man)
    set_gates(dd, "mrna", fid)


def set_gates(dd: dict[str, pl.DataFrame], cohort: str, fid: Fidelity) -> None:
    """Fig. 1g and Supp. Fig. 2 bars of one cohort (the 5 base models; + CPC2-free rows for lncRNA)."""
    fig1g = pl.read_csv(FIG1G).filter(pl.col("set") == cohort)
    for model in BASE.values():
        arm = MODELS[cohort][model][2]
        got = rp(dd[model])
        check_r(fid, "fig1g_rpdpp", arm, model, got, fig1g.filter(pl.col("arm") == arm).row(0, named=True), FIG1G)
        for v, (pd_k, pp_k) in VERSIONS.items():
            sf2 = Path(SF2.format(v))
            bars = pl.read_csv(sf2)
            ref = bars.filter((pl.col("arm") == arm) & (pl.col("set") == cohort)).row(0, named=True)
            check_r(fid, f"sf2_{v}", arm, model, rp(dd[model], pd_k=pd_k, pp_k=pp_k), ref, sf2)
        if cohort == "lncrna":
            free = pl.read_csv(CPC2FREE, separator="\t")["exon_id"].to_list()
            sub = dd[model].filter(pl.col("exon_id").is_in(free))
            src = RSHUFFLE / f"{arm}.rf_ge4.tsv"
            for s, d in (("lncrna", dd[model]), ("cpc2free", sub)):
                ref = pl.read_csv(src, separator="\t").filter(pl.col("set") == s).row(0, named=True)
                got = rp(d)
                check_r(fid, f"fig1g_rshuffle_{s}", arm, model, got, ref, src)
                assert got["n_exon"] == ref["n_exon"], (model, s)


def controls_gates(scores: pl.DataFrame, fid: Fidelity) -> None:
    """Fig. 2c log2 R_PD/PP of the controls; csp060 rf_ratio.tsv; the joint-base R table."""
    bars = pl.read_csv(FIG2C_BARS).filter(pl.col("metric") == "log2RF_ge4")
    rf = pl.read_csv(RF_RATIO, separator="\t")
    for model, (_, member, arm) in MODELS["mrna_controls"].items():
        d = deltas(scores, model)
        got = rp(d)
        key = next(k for k, m in FIG2C.items() if m == model)
        fid.add("fig2c_log2R", arm, model, "value", got["n_exon"], got["log2R"],
                bars.filter(pl.col("key") == key)["value"].item(), FIG2C_BARS)
        if model == "spliceai.joint":
            ref = pl.read_csv(JOINT, separator="\t").filter((pl.col("score") == "RF_ge4") & (pl.col("stat") == "mean"))
            check_r(fid, "jointbase_rpdpp", arm, model, got, ref.row(0, named=True), JOINT)
            continue
        for site in ("both", *SITES):
            ref = rf.filter((pl.col("handle") == f"{member}::{member}") & (pl.col("site") == site)).row(0, named=True)
            check_r(fid, f"rf_ratio_{site}", arm, model, rp(d, site), ref, RF_RATIO)


def margin_reference(cohort: str, man: pl.DataFrame) -> pl.DataFrame:
    """Margin-3 ``spliceai.base`` rows on the common exons (= scores.mrna / scores.lncrna, from the source)."""
    run, member, _ = MODELS[cohort]["spliceai.base"]
    full = manifest_index(MANIFEST[cohort])
    t = member_table(run, member, "spliceai.base", full).filter(pl.col("exon_id").is_in(man["exon_id"].to_list()))
    return typed(as_text(t))


def sweep_gates(scores: pl.DataFrame, refs: dict[str, pl.DataFrame], fid: Fidelity) -> None:
    """Supp. Fig. 3: R [CI], m_num / m_den, dlog2R vs 3 nt [CI] and per-exon ΔP / |ΔP| per cohort x margin."""
    pts = pl.read_csv(SF3)
    per = {v: pl.read_csv(p) for v, p in SF3_K.items()}
    for cohort in SWEEP_COHORTS:
        d3 = deltas(refs[cohort], "spliceai.base")
        for margin in (3, *MARGINS):
            d = d3 if margin == 3 else deltas(
                scores.filter((pl.col("cohort") == cohort) & (pl.col("margin") == margin)), "spliceai.base")
            arm, col = f"{cohort}.m{margin}", "spliceai.base"
            ref = pts.filter((pl.col("cohort") == cohort) & (pl.col("margin") == margin)).row(0, named=True)
            got = rp(d)
            assert got["n_exon"] == ref["n_exon"], (cohort, margin)
            check_r(fid, "sf3_rpdpp", arm, col, got, ref, SF3)
            fid.add("sf3_rpdpp", arm, col, "m_num", got["n_exon"], got["m_pd"], ref["m_num"], SF3)
            fid.add("sf3_rpdpp", arm, col, "m_den", got["n_exon"], got["m_pp"], ref["m_den"], SF3)
            dl = paired(d3, d, log2=True)
            for mine, theirs in (("d", "dlog2R"), ("lo", "dlog2R_lo"), ("hi", "dlog2R_hi")):
                fid.add("sf3_dlog2R", arm, col, theirs, got["n_exon"], dl[mine], ref[theirs], SF3)
            pe = per_exon(d).pivot(on="site", index=["k", "exon_id"], values=["value", "magnitude"])
            for v, (c, stem) in {"raw": ("value", "dP"), "abs": ("magnitude", "absdP")}.items():
                r = per[v].filter((pl.col("cohort") == cohort) & (pl.col("margin") == margin))
                j = r.join(pe, on=["k", "exon_id"], validate="1:1")
                assert j.height == r.height == pe.height, (cohort, margin, v, j.height, r.height, pe.height)
                for s in SITES:
                    fid.max_diff("sf3_per_exon", arm, col, f"{stem}_{s}", j[f"{c}_{s}"], j[f"{stem}_{s}"],
                                 SF3_K[v])
                fid.max_diff("sf3_per_exon", arm, col, stem, (j[f"{c}_donor"] + j[f"{c}_acceptor"]) / 2, j[stem],
                             SF3_K[v])


# ------------------------------------------------------------------ steps
def step_scores(step: str, data: Path, fid: Fidelity) -> None:
    """``mrna`` / ``mrna_controls`` / ``lncrna``: build, write, re-read, gate."""
    cohort = "lncrna" if step == "lncrna" else "mrna"
    man = manifest_index(MANIFEST[cohort])
    frames = [member_table(run, member, model, man) for model, (run, member, _) in MODELS[step].items()]
    seeds = pl.concat([f.select("exon_index", "k", "replicate", "seed", "model") for f in frames])
    n_seed = seeds.group_by("exon_index", "k", "replicate").agg(pl.col("seed").n_unique())["seed"]
    LOGGER.info("%s: %d of %d (exon, k, replicate) keys share one seed across the %d models", step,
                int((n_seed == 1).sum()), n_seed.len(), len(frames))
    back = write_scores(frames, data / f"shuffle/scores.{step}.tsv.gz")
    assert back.height == len(frames) * man.height * (1 + len(KS) * N_REP)
    if step == "mrna":
        mrna_gates(back, fid, man)
    elif step == "mrna_controls":
        controls_gates(back, fid)
    else:
        set_gates({m: deltas(back, m) for m in MODELS["lncrna"]}, "lncrna", fid)


def step_margin_sweep(data: Path, fid: Fidelity) -> None:
    """``margin_sweep``: copy the margin manifests, build / write / re-read the scores, gate."""
    frames, exon_sets = [], {}
    for cohort in SWEEP_COHORTS:
        for margin in MARGINS:
            run = CSH021 / cohort / f"margin{margin}"
            src = run / f"manifest.margin{margin}.plain.tsv"
            copy_verbatim(src, data / f"exons/margin_sweep/{cohort}.m{margin}.manifest.tsv")
            man = manifest_index(src)
            assert (man["region_start"] == margin).all(), (cohort, margin)
            exon_sets.setdefault(cohort, man["exon_id"].to_list())
            assert man["exon_id"].to_list() == exon_sets[cohort], f"{cohort}: exon order differs across margins"
            t = member_table(run / f"m{margin}.spliceai_base", "spliceai.base.m1", "spliceai.base", man)
            frames.append(t.select(pl.lit(cohort).alias("cohort"), pl.lit(margin, pl.Int64).alias("margin"), pl.all()))
        full = manifest_index(MANIFEST[cohort])
        common = full.filter(pl.col("exon_id").is_in(exon_sets[cohort]))
        assert common["exon_id"].to_list() == exon_sets[cohort], f"{cohort}: common set != cohort order subset"
        LOGGER.info("%s common set: %d of %d cohort exons (same order)", cohort, common.height, full.height)
    back = write_scores(frames, data / "shuffle/scores.margin_sweep.tsv.gz")
    assert back.columns == ["cohort", "margin", *COLUMNS]
    refs = {c: margin_reference(c, pl.DataFrame({"exon_id": exon_sets[c]})) for c in SWEEP_COHORTS}
    sweep_gates(back, refs, fid)


def main() -> None:
    """CLI entry point: run one step."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--step", required=True, choices=["mrna", "mrna_controls", "lncrna", "margin_sweep"])
    p.add_argument("--data-dir", required=True, help="data/ folder")
    p.add_argument("--fidelity-dir", required=True, help="folder of the per-step fidelity tables")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    data = expand(args.data_dir)
    fid = Fidelity(f"shuffle.{args.step}")
    if args.step == "margin_sweep":
        step_margin_sweep(data, fid)
    else:
        step_scores(args.step, data, fid)
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("%s DONE (%.1f s)", args.step, time.time() - t0)


if __name__ == "__main__":
    main()
