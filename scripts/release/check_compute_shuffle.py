#!/usr/bin/env python3
r"""Gate: the ``shuffle_test/metrics`` compute scripts, run on the release ``data/``, reproduce the figures.

Reads the outputs of ``shuffle_test/metrics/run_all.sh`` (``--out-dir``, default
``runs/shuffle_metrics``) and compares every table with its stored compute output or plot-data
file in ``cisplice-manuscript/figures`` (``FIG``):

* ``compute_shuffle_bias/<arm>.{tsv,boot.tsv}``: the 11 mRNA arms vs
  ``fig2_shuffle_bias/data/compute_shuffle_bias.p3nt.exact`` (Fig. 1d, 2b), the joint-training arm
  vs ``extended_fig_joint_base/data/compute/shuffle_bias.p3nt.exact`` and the two FT controls vs
  csp060 ``shuffle/metrics/rf_ratio.tsv`` (Fig. 2c); Fig. 1d ``points.csv`` (R_PD/PP), Fig. 2b
  ``changes.csv`` (log2 R) and Fig. 2c ``bars.csv`` (log2 R) from the same tables;
* ``summary/{scores,pairs}.tsv``: ``fig2_shuffle_bias/data/summary.p3nt.exact`` (Fig. 2b R, paired
  ΔR [CI], p_boot);
* ``ladder/<model>/``, ``ft_ladder/<model>/``: ED Fig. 2b-g / ED Fig. 5 ``per_exon``, ``summary``,
  ``bias`` (+ ``bias_pairs``: per-site ΔR [CI], p_boot) CSVs;
* ``compute_rshuffle/<arm>.{rf_ge4.,}tsv``: ``supp_lncRNA-shuffle-control/data/compute_rshuffle.p3nt.exact``
  and Fig. 1g ``bars.csv``;
* ``compute_readingframe_bias/<arm>.<set>.{tsv,boot.tsv}``: ``fig2_readingframe_bias/data/compute.p3nt.exact``
  and the four Supp. Fig. 2 ``rfratio_bars_*`` ``bars.csv``;
* ``compute_margin_sweep/<cohort>.m<M>.tsv``, ``margin_sweep_k/{raw,abs}/``: ``supp_margin_sweep/data/compute``,
  Supp. Fig. 3 ``margin_sweep_rpdpp/points.csv`` (R, dlog2R [CI]) and ``margin_sweep_k1-9{,.abs}``;
* ``codon_pwm/``, ``codon_pwm_table/{all,stopfree}/``: ``fig1_shuffling_test/data/compute.p3nt``
  base counts and ED Fig. 2a ``shuffle_codon_pwm{,_stopfree}.p3nt/pwm.csv``.

Rows the release does not contain are dropped from the figure side first and logged (SpliceAI2,
``spliceai.mrna`` and the mRNA-FT pair it forms, margin 0). The remaining keys must match 1:1;
string columns must be equal (``src``: local paths, skipped); one fidelity row per file x numeric
column = max |ours - figure| (tolerance 1e-9; integer columns exact). Rows go to
``<fidelity-dir>/compute_shuffle.tsv`` (schema of ``predictions/fidelity.tsv``); exits non-zero
on any failure.

Usage (base env)::

    bash shuffle_test/metrics/run_all.sh data && python scripts/release/check_compute_shuffle.py --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

from collect_shuffle import CSP060, Fidelity
from release_io import MANUSCRIPT, expand, setup_logging

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("check_compute_shuffle")
FIG = MANUSCRIPT / "figures"
TOL = 1e-9
DROP_ARMS = ("spliceai2.base", "spliceai.mrna")  # not released (licence) / not a figure arm here
BASE = {"spliceai": "spliceai.base", "pangolin": "pangolin.base", "alphagenome": "alphagenome.S16384",
        "splicebert": "splicebert.base", "sptransformer": "sptransformer"}
PAIRS = {"spliceai": ("SpliceAI", "spliceai.base", "spliceai.lncrna"),
         "pangolin": ("Pangolin", "pangolin.base", "pangolin.lncrna"),
         "alphagenome": ("AlphaGenome", "alphagenome.base.S16384", "alphagenome.lncrna.S16384"),
         "splicebert": ("SpliceBERT", "splicebert.base", "splicebert.lncrna"),
         "sptransformer": ("SpliceTransformer", "sptransformer", "sptransformer.lncrna")}
MRNA_ARMS = sorted({a for a in BASE.values()} | {a for _, *ab in PAIRS.values() for a in ab})
CONTROLS = {"spliceai.novmrnaFT": "spliceai.novmrnaFT.m1", "spliceai.novlncFT": "spliceai.novlncFT.m1"}
FIG2C = {"spliceai": "spliceai.base", "novmrnaft": "spliceai.novmrnaFT", "joint": "jointbase",
         "novlncft": "spliceai.novlncFT", "loris": "spliceai.lncrna"}
SF2_VERSIONS = ("fs_all", "fs_ge4", "pd45_pp3", "pd78_pp6")
MARGINS = (1, 3, 10, 20, 50)

CSB = FIG / "fig2_shuffle_bias/data/compute_shuffle_bias.p3nt.exact"
JOINT = FIG / "extended_fig_joint_base/data/compute/shuffle_bias.p3nt.exact"
RF_RATIO = CSP060 / "metrics/rf_ratio.tsv"
SUMMARY = FIG / "fig2_shuffle_bias/data/summary.p3nt.exact"
FIG1D = FIG / "fig1_shuffling_test/data/scatter_rdel_rpdpp.p3nt.noci.nomeas.exact.v3/points.csv"
CHANGES = FIG / "fig2_shuffle_bias/data/bias_dot-arrow.p3nt.ties.w72.exact.v2.log2/changes.csv"
FIG2C_BARS = FIG / "extended_fig_training_arms/data/bias_perf_bars.v8_hbar/bars.csv"
ED2 = "fig1_shuffling_test/data/ladder_violin_raw_{}_sites.p3nt.exact"
ED5 = "fig2_shuffle_bias/data/ladder_violin_raw_{}_ft.p3nt.exact"
RSHUFFLE = FIG / "supp_lncRNA-shuffle-control/data/compute_rshuffle.p3nt.exact"
FIG1G = FIG / "supp_lncRNA-shuffle-control/data/rshuffle_dot-arrow_mrna-lncrna.p3nt.exact/bars.csv"
RFB = FIG / "fig2_readingframe_bias/data/compute.p3nt.exact"
SF2 = "fig2_readingframe_bias/data/rfratio_bars_mrna-lncrna_{}.p3nt.exact/bars.csv"
SWEEP = FIG / "supp_margin_sweep/data"
PWM = FIG / "fig1_shuffling_test/data"


def read(path: Path) -> pl.DataFrame:
    """Read a CSV / TSV (by suffix); missing files fail loudly."""
    assert path.is_file(), f"missing: {path}"
    return pl.read_csv(path, separator="\t" if path.suffix == ".tsv" else ",")


def drop_rows(ref: pl.DataFrame, cond: pl.Expr, what: str) -> pl.DataFrame:
    """Drop the figure rows the release does not contain (logged)."""
    out = ref.filter(~cond)
    if out.height < ref.height:
        LOGGER.info("  figure rows not released (%s): %d dropped", what, ref.height - out.height)
    return out


def compare(fid: Fidelity, check: str, arm: str, ours: pl.DataFrame, ref: pl.DataFrame, keys: list[str],
            src: Path, skip: tuple[str, ...] = ("src",)) -> None:
    """Gate ``ours`` against ``ref``: same keys (1:1), equal strings, max |Δ| per numeric column.

    Parameters
    ----------
    fid
        Fidelity collector (one row per numeric column).
    check, arm
        Labels of the rows.
    ours, ref
        Our compute output and the figure's table (``ref`` already restricted to released rows).
    keys
        Join columns (compared as text).
    src
        Figure file (``source_csv``).
    skip
        Columns not compared.
    """
    cols = [c for c in ref.columns if c not in keys and c not in skip]
    missing = set(cols) - set(ours.columns)
    assert not missing, f"{check} {arm}: columns missing in ours: {sorted(missing)}"
    k = [pl.col(c).cast(pl.String) for c in keys]
    j = ref.with_columns(k).join(ours.select(keys + cols).with_columns(k), on=keys, how="full",
                                 suffix="_ours", validate="1:1", coalesce=True)
    assert j.height == ref.height == ours.height, \
        f"{check} {arm}: keys differ (ours {ours.height}, figure {ref.height}, union {j.height})"
    for c in cols:
        a, b = j[f"{c}_ours"], j[c]
        if b.dtype.is_numeric() and a.dtype.is_numeric():
            a, b = a.cast(pl.Float64), b.cast(pl.Float64)
            assert (a.is_null() == b.is_null()).all() and (a.is_nan() == b.is_nan()).all(), (check, arm, c)
            ok = ~(a.is_null() | a.is_nan())
            d = float((a.filter(ok) - b.filter(ok)).abs().max() or 0.0)
            exact = ref[c].dtype.is_integer() and ours[c].dtype.is_integer()
            fid.add(check, arm, c, "max |d|", j.height, d, 0.0, src, 0.0 if exact else TOL)
        else:
            assert a.cast(pl.String).eq_missing(b.cast(pl.String)).all(), f"{check} {arm}: column {c} differs"


def with_log2(df: pl.DataFrame, cols: dict[str, str]) -> pl.DataFrame:
    """Add ``log2`` columns (new name -> source column)."""
    return df.with_columns(pl.col(src).log(2).alias(new) for new, src in cols.items())


def rf_mean(out: Path, arm: str) -> dict:
    """RF_ge4 / mean row of ``compute_shuffle_bias/<arm>.tsv``."""
    t = read(out / "compute_shuffle_bias" / f"{arm}.tsv")
    return t.filter((pl.col("score") == "RF_ge4") & (pl.col("stat") == "mean")).row(0, named=True)


# ------------------------------------------------------------------ checks
def check_bias(out: Path, fid: Fidelity) -> None:
    """Pooled R per arm (+ draws), the controls, the summary and the Fig. 1d / 2b / 2c values."""
    d = out / "compute_shuffle_bias"
    for arm in MRNA_ARMS:
        compare(fid, "fig2b_compute", arm, read(d / f"{arm}.tsv"), read(CSB / f"{arm}.tsv"),
                ["arm", "score", "stat"], CSB / f"{arm}.tsv")
        compare(fid, "fig2b_compute_boot", arm, read(d / f"{arm}.boot.tsv"), read(CSB / f"{arm}.boot.tsv"),
                ["draw"], CSB / f"{arm}.boot.tsv")
    for f in ("jointbase.tsv", "jointbase.boot.tsv"):
        compare(fid, "fig2c_jointbase", "jointbase", read(d / f), read(JOINT / f),
                ["draw"] if "boot" in f else ["arm", "score", "stat"], JOINT / f)
    rf = read(RF_RATIO).filter(pl.col("site") == "both")
    for arm, member in CONTROLS.items():
        r = rf_mean(out, arm)
        ours = pl.DataFrame([{"handle": f"{member}::{member}", **{c: r[c] for c in (
            "R", "R_lo", "R_hi", "n_exon", "n_obs", "n_boot")}, "m_of": r["m_num"], "m_if": r["m_den"],
            "log2R": np.log2(r["R"]), "log2R_lo": np.log2(r["R_lo"]), "log2R_hi": np.log2(r["R_hi"])}])
        ref = rf.filter(pl.col("handle") == f"{member}::{member}").drop("site", "k_of", "k_if")
        compare(fid, "fig2c_rf_ratio", arm, ours, ref, ["handle"], RF_RATIO)
    bars = read(FIG2C_BARS).filter(pl.col("metric") == "log2RF_ge4").select("key", "value")
    ours = pl.DataFrame([{"key": k, "value": float(np.log2(rf_mean(out, a)["R"]))} for k, a in FIG2C.items()])
    compare(fid, "fig2c_bars", "-", ours, bars, ["key"], FIG2C_BARS)

    scores = read(SUMMARY / "scores.tsv")
    compare(fid, "fig2b_summary", "-", read(out / "summary/scores.tsv"),
            drop_rows(scores, pl.col("arm").is_in(DROP_ARMS), "SpliceAI2, spliceai.mrna"),
            ["arm", "score", "stat"], SUMMARY / "scores.tsv")
    pairs = read(SUMMARY / "pairs.tsv")
    compare(fid, "fig2b_pairs", "-", read(out / "summary/pairs.tsv"),
            drop_rows(pairs, pl.col("ft").is_in(DROP_ARMS), "mRNA-FT pair"),
            ["pair", "ft_kind", "base", "ft", "score", "stat"], SUMMARY / "pairs.tsv")

    pts = read(FIG1D)
    ref = drop_rows(pts, pl.col("arm").is_in(DROP_ARMS), "SpliceAI2").select(
        "arm", "R_pdpp", "R_pdpp_lo", "R_pdpp_hi", "n_exon_shuffle", "log2_R_pdpp", "log2_R_pdpp_lo",
        "log2_R_pdpp_hi")
    rows = []
    for arm in BASE.values():
        r = rf_mean(out, arm)
        rows.append({"arm": arm, "R_pdpp": r["R"], "R_pdpp_lo": r["R_lo"], "R_pdpp_hi": r["R_hi"],
                     "n_exon_shuffle": r["n_exon"]})
    ours = with_log2(pl.DataFrame(rows), {"log2_R_pdpp": "R_pdpp", "log2_R_pdpp_lo": "R_pdpp_lo",
                                          "log2_R_pdpp_hi": "R_pdpp_hi"})
    compare(fid, "fig1d_points", "-", ours, ref, ["arm"], FIG1D)

    ch = read(CHANGES).filter(pl.col("metric") == "log2RF_ge4").select("backbone", "base", "ft", "pct")
    rows = []
    for name, base, ft in PAIRS.values():
        lb, lf = np.log2(rf_mean(out, base)["R"]), np.log2(rf_mean(out, ft)["R"])
        rows.append({"backbone": name, "base": lb, "ft": lf, "pct": 100 * (lf - lb) / abs(lb)})
    compare(fid, "fig2b_changes", "-", pl.DataFrame(rows), ch, ["backbone"], CHANGES)


def check_ladders(out: Path, fid: Fidelity) -> None:
    """ED Fig. 2b-g (base) and ED Fig. 5 (pairs) ladder tables."""
    keys = {"per_exon": ["arm", "site", "block_size", "exon_id"], "summary": ["arm", "site", "block_size"],
            "bias": ["arm", "site"], "bias_pairs": ["site", "stat"]}
    for tag, arm in BASE.items():
        for f in ("per_exon", "summary", "bias"):
            src = FIG / ED2.format(tag) / f"{f}.csv"
            compare(fid, f"ed2_{f}", arm, read(out / "ladder" / tag / f"{f}.csv"), read(src), keys[f], src)
    for tag, (_, base, ft) in PAIRS.items():
        for f in ("per_exon", "summary", "bias", "bias_pairs"):
            src = FIG / ED5.format(tag) / f"{f}.csv"
            ref = read(src)
            k = keys[f] + (["stat"] if f == "bias" and "stat" in ref.columns else [])
            compare(fid, f"ed5_{f}", f"{base}->{ft}", read(out / "ft_ladder" / tag / f"{f}.csv"), ref, k, src)


def check_sets(out: Path, fid: Fidelity) -> None:
    """Fig. 1g (mRNA vs lncRNA R_PD/PP) and Supp. Fig. 2 (frame-ratio variants)."""
    for arm in BASE.values():
        for f in (f"{arm}.rf_ge4.tsv", f"{arm}.tsv"):
            compare(fid, "fig1g_compute", arm, read(out / "compute_rshuffle" / f), read(RSHUFFLE / f),
                    ["arm", "set"], RSHUFFLE / f)
    ours = with_log2(pl.concat([read(out / "compute_rshuffle" / f"{a}.rf_ge4.tsv") for a in BASE.values()]),
                     {"log2_R": "R", "log2_R_lo": "R_lo", "log2_R_hi": "R_hi"})
    ref = drop_rows(read(FIG1G), pl.col("arm").is_in(DROP_ARMS), "SpliceAI2").select(
        "arm", "set", "R", "R_lo", "R_hi", "n_exon", "n_obs", "n_boot", "log2_R", "log2_R_lo", "log2_R_hi")
    compare(fid, "fig1g_bars", "-", ours.filter(pl.col("set").is_in(["mrna", "lncrna"])), ref, ["arm", "set"],
            FIG1G)

    runs = [(a, s) for a in BASE.values() for s in ("mrna", "lncrna")]
    runs += [(a, "mrna") for a in MRNA_ARMS if a not in BASE.values()]
    for arm, s in runs:
        for f, keys in ((f"{arm}.{s}.tsv", ["arm", "set", "version"]), (f"{arm}.{s}.boot.tsv", None)):
            ref = read(RFB / f)
            keys = keys or [c for c in ("set", "version", "draw") if c in ref.columns]
            compare(fid, "sf2_compute", f"{arm}.{s}", read(out / "compute_readingframe_bias" / f), ref, keys,
                    RFB / f)
    ours = with_log2(pl.concat([read(out / "compute_readingframe_bias" / f"{a}.{s}.tsv")
                                for a in BASE.values() for s in ("mrna", "lncrna")]),
                     {"log2_R": "R", "log2_R_lo": "R_lo", "log2_R_hi": "R_hi"})
    for v in SF2_VERSIONS:
        src = FIG / SF2.format(v)
        ref = drop_rows(read(src), pl.col("arm").is_in(DROP_ARMS), "SpliceAI2").drop("family", "label", "row")
        compare(fid, f"sf2_bars_{v}", "-", ours.filter(pl.col("version") == v), ref, ["arm", "set"], src)


def check_sweep(out: Path, fid: Fidelity) -> None:
    """Supp. Fig. 3: R and paired dlog2R per cohort x margin, per-k per-exon ΔP / |ΔP|."""
    rows = []
    for c in ("mrna", "lncrna"):
        for m in MARGINS:
            f = f"{c}.m{m}.tsv"
            ours = read(out / "compute_margin_sweep" / f)
            compare(fid, "sf3_compute", f"{c}.m{m}", ours, read(SWEEP / "compute" / f), ["cohort", "margin", "arm"],
                    SWEEP / "compute" / f)
            rows.append(ours.drop("src"))
    src = SWEEP / "margin_sweep_rpdpp/points.csv"
    compare(fid, "sf3_points", "-", pl.concat(rows), read(src), ["cohort", "margin"], src)
    for v, tag in (("raw", "margin_sweep_k1-9"), ("abs", "margin_sweep_k1-9.abs")):
        for f, keys in (("per_exon", ["cohort", "margin", "k", "exon_id"]), ("points", ["cohort", "margin", "k"])):
            src = SWEEP / tag / f"{f}.csv"
            ref = drop_rows(read(src), ~pl.col("margin").is_in(MARGINS), "margin 0")
            compare(fid, f"sf3_k_{f}", v, read(out / "margin_sweep_k" / v / f"{f}.csv"), ref, keys, src)


def check_codon(out: Path, fid: Fidelity) -> None:
    """ED Fig. 2a: codon-position base counts per k and the PWM tables."""
    names = [f"codon_pwm.k{k}.tsv" for k in range(10)] + [f"codon_pwm.unconstrained.k{k}.tsv" for k in range(1, 10)]
    for f in names:
        src = PWM / "compute.p3nt" / f
        compare(fid, "ed2a_counts", f.removesuffix(".tsv"), read(out / "codon_pwm" / f), read(src),
                ["k", "codon_pos", "base"], src)
    for tag, d in (("all", "shuffle_codon_pwm.p3nt"), ("stopfree", "shuffle_codon_pwm_stopfree.p3nt")):
        src = PWM / d / "pwm.csv"
        compare(fid, "ed2a_pwm", tag, read(out / "codon_pwm_table" / tag / "pwm.csv"), read(src),
                ["shuffle", "k", "codon_pos", "base"], src)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(ROOT / "runs/shuffle_metrics"),
                   help="outputs of shuffle_test/metrics/run_all.sh")
    p.add_argument("--fidelity-dir", required=True, help="folder of compute_shuffle.tsv")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    out = expand(args.out_dir)
    fid = Fidelity("compute_shuffle")
    for step in (check_bias, check_ladders, check_sets, check_sweep, check_codon):
        LOGGER.info("== %s", step.__name__)
        step(out, fid)
    df = pl.DataFrame(fid.rows).with_columns(pl.col("abs_diff").cast(pl.Float64))
    with pl.Config(tbl_rows=-1):
        LOGGER.info("max |d| per check:\n%s", df.group_by("check", maintain_order=True).agg(
            pl.len().alias("rows"), pl.col("abs_diff").max().alias("max_abs_diff")))
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
