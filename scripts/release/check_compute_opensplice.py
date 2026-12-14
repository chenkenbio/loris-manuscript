#!/usr/bin/env python3
r"""Gated check: the OpenSplice compute code, run on the release ``data/``, reproduces the plot data.

Groups (``--group``, default all):

* ``frames``: ``exact_inputs.use_release_data`` frames vs the csp049 caches the ``--exact`` figure
  scripts read, every column they read: MPRA metadata (exact), PRED per model and LAB_TSV per
  model (max |Δ| score), the deletion stop-codon reason of ``stop_status`` (mismatches).
* ``deletion_bias``: the stored outputs of ``deletion_bias/run_all.sh`` (``--runs-dir``) vs
  ``fig2_opensplice_performance/data/compute_del1v3.ties.exact`` (R_del / ρ rows + bootstrap
  replicates; Fig. 1b, 2b, 2c), csp060 ``tables/rdel.tsv`` + ``compute/rdel_boot`` (Fig. 2c
  control arms, if ``controls.opensplice.tsv.gz`` is released) and the Fig. 1a / ED1 / Fig. 1b
  plot data (``rdel_bars.py``).
* ``periodicity``: the stored outputs of ``periodicity/run_all.sh`` vs the stored figure compute
  outputs (``fig1_pwm/data/compute``, ``fig1_codon_phase/data/compute``,
  ``fig2_exon_gain_and_bias/data/compute.exact[.whole]``, the Fig. 2g variant table) and the plot
  data of Fig. 1e, 1f, 2e (+ the Wilcoxon line of the panel log), 2g, ED3a-d and SF4; also the
  deposits ``exons/periodicity_matched.tsv`` and ``periodicity/opensplice_del1_s3nt.tsv.gz``.

The checker compares stored outputs (the compute scripts run once, in the background, with their
logs beside the outputs); it recomputes nothing but the frames. Cells re-scored in the release
(``action == "replaced"`` in ``data/predictions/fidelity.tsv``: Pangolin base, SpliceBERT) differ
from the figure by design: their rows are logged, not gated. SpliceAI2 is not released: its rows
are skipped. Writes ``<fidelity-dir>/compute_opensplice.tsv`` (schema of ``fidelity.tsv``) and
exits non-zero if a gated row exceeds its tolerance.

Usage (base env)::

    python check_compute_opensplice.py --data-dir data --runs-dir runs/compute-opensplice \
        --fidelity-dir data/logs/fidelity.<ts>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from release_io import ANALYSIS, MANUSCRIPT, expand, read_tsv_str, rel_source, reread_equal, setup_logging, write_tsv

LOGGER = logging.getLogger("check_compute_opensplice")
REPO = Path(__file__).resolve().parents[2]
CACHE = ANALYSIS / "analysis/spliceai-pangolin_FT/csp049.exact_site_readout/figures_exact/caches"
FIG = MANUSCRIPT / "figures"
TOL = 1e-9
GROUPS = ("frames", "deletion_bias", "periodicity")


class Fidelity:
    """Comparison rows in the schema of ``data/predictions/fidelity.tsv``."""

    COLUMNS = ["benchmark", "check", "arm", "column", "action", "metric", "n", "ours", "figure", "abs_diff",
               "tolerance", "gated", "metric_before", "metric_after", "source_csv"]

    def __init__(self, replaced: set[str], data: Path) -> None:
        self.rows: list[dict] = []
        self.replaced = replaced
        self.data = data.resolve()

    def label(self, source: Path) -> str:
        """Source path as written: ``rel_source`` for the analysis repos, ``data/...`` for deposits."""
        if source.resolve().is_relative_to(self.data):
            return f"data/{source.resolve().relative_to(self.data)}"
        return rel_source(source)

    def add(self, check: str, arm: str, column: str, metric: str, n: int, ours: float, figure: float,
            source: Path, tol: float = TOL) -> None:
        """One row; gated unless ``arm`` is a replaced cell."""
        d = abs(ours - figure) if np.isfinite(ours) or np.isfinite(figure) else 0.0
        if np.isnan(ours) != np.isnan(figure):
            d = float("inf")
        action = "replaced" if arm in self.replaced else "copied" if arm != "-" else "-"
        gated = action != "replaced"
        self.rows.append({"benchmark": "compute_opensplice", "check": check, "arm": arm, "column": column,
                          "action": action, "metric": metric, "n": str(n), "ours": repr(float(ours)),
                          "figure": repr(float(figure)), "abs_diff": repr(float(d)), "tolerance": repr(tol),
                          "gated": str(gated).lower(), "metric_before": None, "metric_after": None,
                          "source_csv": self.label(source)})
        LOGGER.info("fidelity %-14s %-24s %-14s %-40s n %7d |d| %.2e%s", check, arm, column, metric, n, d,
                    "" if d <= tol else "  FAIL" if gated else "  (replaced cell: logged)")

    def write(self, fid_dir: Path) -> bool:
        """Write ``<fid_dir>/compute_opensplice.tsv``; log max |Δ| per check; True if every gated row passes."""
        df = pl.DataFrame(self.rows, schema={c: pl.String for c in self.COLUMNS})
        path = fid_dir / "compute_opensplice.tsv"
        write_tsv(df, path)
        reread_equal(path, df)
        d = df.with_columns(pl.col("abs_diff", "tolerance").cast(pl.Float64))
        over = pl.col("abs_diff") > pl.col("tolerance")
        summ = (d.group_by("check", "gated", maintain_order=True)
                .agg(pl.len().alias("rows"), pl.col("abs_diff").max().alias("max_abs_diff"),
                     over.sum().alias("over_tol")))
        with pl.Config(tbl_rows=80, tbl_width_chars=160):
            LOGGER.info("max |d| per check (gated = false: replaced cells, logged):\n%s", summ)
        bad = d.filter(over & (pl.col("gated") == "true"))
        if not bad.is_empty():
            with pl.Config(tbl_rows=80, tbl_cols=-1, tbl_width_chars=200):
                LOGGER.error("FAIL: %d gated rows over tolerance:\n%s", bad.height,
                             bad.select("check", "arm", "column", "metric", "ours", "figure", "abs_diff"))
        return bad.is_empty()


def import_exact_inputs():
    """``variant_effect/metrics/exact_inputs.py`` (the release copy)."""
    sys.path.insert(0, str(REPO / "variant_effect/metrics"))
    import exact_inputs
    return exact_inputs


# ------------------------------------------------------------------ frames
def check_frames(fid: Fidelity, data: Path) -> None:
    """Release-derived frames vs the csp049 caches, every column the compute scripts read."""
    ei = import_exact_inputs()
    ei.use_release_data(data)
    ours = pl.read_parquet(ei.MPRA)
    src = CACHE / "del_inputs/opensplice.mpra.partitioned.parquet"
    cols = [c for c in ours.columns if c != "variant_id"]
    ref = pl.read_parquet(src, columns=["variant_id", *[c for c in cols if c != "del_stop_status"]])
    j = ours.join(ref, on="variant_id", how="full", suffix="_ref", validate="1:1")
    fid.add("frames", "-", "variant_id", "rows missing on either side", j.height,
            float(j["variant_id"].null_count() + j["variant_id_ref"].null_count()), 0.0, src, 0)
    for c in ref.columns[1:]:
        a, b = j[c], j[f"{c}_ref"]
        if a.dtype.is_numeric():
            val = float((a.cast(pl.Float64) - b.cast(pl.Float64)).abs().max())
            fid.add("frames", "-", c, "MPRA: max |release - cache|", j.height, val, 0.0, src, 0)
        else:
            fid.add("frames", "-", c, "MPRA: rows differing", j.height, float(a.ne_missing(b).sum()), 0.0, src, 0)
    for kind, name in (("snv", "snv"), ("del", "del_inputs")):
        src = CACHE / name / "predictions.parquet"
        a = pl.read_parquet(ei.PRED[kind])
        b = pl.read_parquet(src).filter(pl.col("model").is_in(a["model"].unique().to_list()))
        j = a.join(b, on=["variant_key", "model"], how="full", suffix="_ref", validate="1:1")
        for m, g in j.group_by("model", maintain_order=True):
            m = m[0]
            fid.add("frames", m, "score", f"PRED[{kind}]: max |release - cache| (missing = inf)", g.height,
                    float((g["score"] - g["score_ref"]).abs().fill_null(float("inf")).max()), 0.0, src)
            same = (g["score_direction"] == g["score_direction_ref"]).all()
            fid.add("frames", m, "score_direction", f"PRED[{kind}]: direction differs", g.height,
                    float(not same), 0.0, src, 0)
    for m, path in ei.LAB_TSV.items():
        src = CACHE / "lab" / f"{m}.tsv"
        a = pl.read_csv(path, separator="\t", schema_overrides={"score": pl.Float64})
        b = pl.read_csv(src, separator="\t", columns=["variant_id", "score"], schema_overrides={"score": pl.Float64})
        j = a.join(b, on="variant_id", how="full", suffix="_ref", validate="1:1")
        fid.add("frames", m, "score", "LAB_TSV: max |release - cache| (missing = inf)", j.height,
                float((j["score"] - j["score_ref"]).abs().fill_null(float("inf")).max()), 0.0, src)
    # stop_status reason: release stand-ins vs the cache's frame_class + stop_gain
    reason = (pl.when(pl.col("frame_class") == "noncoding").then(pl.lit("kept"))
              .when(pl.col("frame_class") == "other").then(pl.lit("other"))
              .when(pl.col("stop_gain").is_null()).then(pl.lit("undetermined"))
              .when(pl.col("stop_gain")).then(pl.lit("stop_gain")).otherwise(pl.lit("kept")))

    def reasons(frame: Path, stop: Path) -> pl.DataFrame:
        f = pl.read_parquet(frame, columns=["variant_key", "frame_class"])
        s = pl.read_csv(stop, separator="\t", columns=["variant_id", "stop_gain"],
                        schema_overrides={"stop_gain": pl.Boolean})
        return (f.join(s, left_on="variant_key", right_on="variant_id", how="left", validate="1:1")
                .select("variant_key", reason.alias("reason")))

    src = CACHE / "stop_gain/stop_gain.tsv"
    j = reasons(ei.FRAME, ei.STOP_GAIN).join(
        reasons(CACHE / "del_inputs/deletion_frame.parquet", src), on="variant_key", how="full", validate="1:1")
    fid.add("frames", "-", "reason", "stop_status reason: deletions differing", j.height,
            float(j["reason"].ne_missing(j["reason_right"]).sum()), 0.0, src, 0)


# ------------------------------------------------------------------ table comparison
def max_abs_diff(a: pl.Series, b: pl.Series) -> float:
    """Max |a - b| over rows; both NaN / null = equal, one-sided NaN / null = inf."""
    x = a.cast(pl.Float64).fill_null(np.nan).to_numpy()
    y = b.cast(pl.Float64).fill_null(np.nan).to_numpy()
    nx, ny = np.isnan(x), np.isnan(y)
    if (nx ^ ny).any():
        return float("inf")
    with np.errstate(invalid="ignore"):
        d = np.where(nx | (x == y), 0.0, np.abs(x - y))  # x == y: equal infinities
    return float(d.max()) if d.size else 0.0


def compare(fid: Fidelity, check: str, ours: pl.DataFrame, ref: pl.DataFrame, keys: list[str],
            arm: str | pl.Expr, source: Path, skip: tuple[str, ...] = (), what: str = "") -> None:
    """Join on ``keys`` and add one row per (arm, column) of ``ref``: max |Δ| or text mismatches.

    ``arm`` is an arm name or an expression giving each row's arm (its replaced status gates the
    rows). Key rows of ``ref`` missing in ``ours`` (and vice versa) are one gated row.
    """
    j = ours.join(ref, on=keys, how="full", suffix="_ref", coalesce=True, nulls_equal=True)
    cols = [c for c in ref.columns if c not in keys and c not in skip and c in ours.columns]
    miss = j.filter(pl.any_horizontal(pl.col(c).is_null() & pl.col(f"{c}_ref").is_not_null() |
                                      pl.col(c).is_not_null() & pl.col(f"{c}_ref").is_null()
                                      for c in cols[:1]) if cols else pl.lit(False))
    fid.add(check, "-", ",".join(keys), f"{what}rows unmatched on {keys}", j.height, float(miss.height), 0.0,
            source, 0)
    j = j.with_columns((pl.lit(arm) if isinstance(arm, str) else arm).alias("_arm"))
    for (a,), g in j.group_by("_arm", maintain_order=True):
        for c in cols:
            if ours[c].dtype.is_numeric() or ref[c].dtype.is_numeric():
                fid.add(check, a, c, f"{what}max |ours - figure|", g.height, max_abs_diff(g[c], g[f"{c}_ref"]),
                        0.0, source)
            else:
                fid.add(check, a, c, f"{what}rows differing", g.height,
                        float(g[c].cast(pl.String).ne_missing(g[f"{c}_ref"].cast(pl.String)).sum()), 0.0, source, 0)


def read_csv(path: Path, sep: str = ",") -> pl.DataFrame:
    """A plot-data / output table (types inferred over every row)."""
    return pl.read_csv(path, separator=sep, infer_schema_length=None)


# ------------------------------------------------------------------ deletion_bias
DEL1V3_REF = FIG / "fig2_opensplice_performance/data/compute_del1v3.ties.exact"
CSP060 = ANALYSIS / "analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test"
FIG1 = FIG / "fig1_1nt3nt_deletions/data"
DEL_MODELS = ("measured", "spliceai.base.ens", "spliceai.lncrna.ens", "pangolin.base.ens12", "pangolin.lncrna.ens12",
              "ag.base.S16384", "ag.decFT.lr5e-4.S16384", "splicebert.base.ens", "splicebert.lncrna.ens", "spt.base",
              "spt.fullFT.lr1e-4")
CONTROLS = ("spliceai.novmrnaFT.ens", "spliceai.novlncFT.ens", "jointbase.ens")
#: ED Fig. 1 panel -> model (deletions.FAMILY_MEMBERS)
ED1_PANELS = {"spliceai_ens": "spliceai.base.ens", "pangolin_ens": "pangolin.base.ens12",
              "alphagenome_lab": "ag.base.S16384", "splicebert_ens": "splicebert.base.ens",
              "sptransformer_lab": "spt.base"}


def check_deletion_bias(fid: Fidelity, data: Path, runs: Path) -> None:
    """``deletion_bias/run_all.sh`` outputs vs the R_del tables and the Fig. 1a / 1b / ED1 plot data."""
    out = runs / "deletion_bias"
    del1v3 = out / "compute_del1v3.ties.exact"
    for sub in ("exonbody", "exonbody_nostop"):  # Fig. 1b, 2b (R_del), 2c (SpliceAI / LORIS rows)
        for m in DEL_MODELS:
            ref = DEL1V3_REF / sub / f"{m}.tsv"
            compare(fid, "rdel", read_csv(del1v3 / sub / f"{m}.tsv", "\t"), read_csv(ref, "\t"), ["model", "region"],
                    m, ref, what=f"{sub}: ")
            ref = DEL1V3_REF / sub / f"{m}.boot.tsv"
            compare(fid, "rdel_boot", read_csv(del1v3 / sub / f"{m}.boot.tsv", "\t"), read_csv(ref, "\t"), ["boot"],
                    m, ref, what=f"{sub}: ")
    if (data / "predictions/controls.opensplice.tsv.gz").exists():  # Fig. 2c control arms (csp060)
        ref = CSP060 / "tables/rdel.tsv"
        rdel = read_csv(ref, "\t")
        for m in CONTROLS:
            ours = read_csv(del1v3 / "exonbody" / f"{m}.tsv", "\t").select(rdel.columns)
            compare(fid, "rdel_controls", ours, rdel.filter(pl.col("model") == m), ["model"], m, ref)
            b = CSP060 / "compute/rdel_boot" / f"{m}.boot.tsv"
            compare(fid, "rdel_controls", read_csv(del1v3 / "exonbody" / f"{m}.boot.tsv", "\t").select("boot", "R"),
                    read_csv(b, "\t").select("boot", "R"), ["boot"], m, b, what="boot: ")
    else:
        LOGGER.warning("controls.opensplice.tsv.gz not released yet: Fig. 2c control-arm R_del not checked")
    bars = out / "rdel_bars"
    for name, ref_dir in (("bars", "del_1v3_ybreak_spliceai_exonic_intronic_abs.v10.ens.exact"),  # Fig. 1a
                          ("bars_nostop", "del_1v3_ybreak_spliceai_exonic_intronic_abs_nostop.v10.ens.exact")):  # ED1
        check = "fig1a" if name == "bars" else "ed1_nostop"
        arm = pl.when(pl.col("kind") == "measured").then(pl.lit("measured")).otherwise(pl.col("model"))
        compare(fid, check, read_csv(bars / name / "bars.csv"), read_csv(FIG1 / ref_dir / "bars.csv"),
                ["stop", "model", "region", "kind", "group"], arm, FIG1 / ref_dir / "bars.csv", what="bars: ")
        compare(fid, check, read_csv(bars / name / "tests.csv"), read_csv(FIG1 / ref_dir / "tests.csv"),
                ["stop", "model", "region", "kind"], arm, FIG1 / ref_dir / "tests.csv", what="tests: ")
    for name, ref_dir in (("rdel_models", "del_1v3_rdel_models.v8.ens.exact.log2"),  # Fig. 1b
                          ("rdel_models_nostop", "del_1v3_rdel_models_nostop.v8.ens.exact.log2")):
        ref = read_csv(FIG1 / ref_dir / "models.csv").filter(pl.col("family") != "spliceai2")  # not released
        compare(fid, "fig1b", read_csv(bars / name / "models.csv"), ref, ["model"], pl.col("model"),
                FIG1 / ref_dir / "models.csv", skip=("row",), what=f"{name}: ")
    ref_dir = FIG1 / "del_1v3_ybreak_models_exonic_all-nostop_intronic_abs.exact"  # ED Fig. 1
    arm = pl.col("panel").replace_strict(ED1_PANELS, default="measured")
    for t, keys in (("bars", ["stop", "panel", "region", "group"]), ("tests", ["stop", "panel", "region"])):
        ref = read_csv(ref_dir / f"{t}.csv").filter(pl.col("panel") != "spliceai2_ens").with_columns(
            pl.col("model").fill_null("-"))
        ours = read_csv(bars / "model_bars" / f"{t}.csv").with_columns(pl.col("model").fill_null("-"))
        compare(fid, "ed1", ours, ref, keys, arm, ref_dir / f"{t}.csv", what=f"{t}: ")


# ------------------------------------------------------------------ periodicity
PWM = FIG / "fig1_pwm/data"
CODON = FIG / "fig1_codon_phase/data"
F2 = FIG / "fig2_exon_gain_and_bias"
F2G = F2 / "periodicity_variants/all_exons/data"
SF4 = FIG / "fig1_pwm/supp_periodicity_score/data/supp_periodicity_score.whole"
PWM_KEYS = ["biotype", "site", "mode", "pos", "base", "phase"]
#: Fig. 2e Wilcoxon (panel_scatter.py --wilcoxon logs it, the plot data does not hold it)
F2E_LOG = F2 / "scatter_spliceai_eps0_subax-hist.v5.exact.20261201_154827.log"


def read_any(path: Path) -> pl.DataFrame:
    """Parquet, TSV or CSV (by suffix; ``.tsv.gz`` too)."""
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    return read_csv(path, "\t" if ".tsv" in path.name else ",")


def compare_rows(fid: Fidelity, check: str, ours: pl.DataFrame, ref: pl.DataFrame, arm: str, source: Path,
                 what: str = "") -> None:
    """Row-by-row comparison (same order; tables without a unique key)."""
    compare(fid, check, ours.with_row_index("row"), ref.with_row_index("row"), ["row"], arm, source, what=what)


def compare_subset(fid: Fidelity, check: str, ours: pl.DataFrame, ref: pl.DataFrame, keys: list[str], arm: str,
                   source: Path, what: str = "") -> None:
    """``ref`` is a subset of ``ours`` (plot data = some rows of a compute table): compare those rows."""
    keys = [k for k in keys if k in ref.columns]
    ref = ref.with_columns(pl.col(k).cast(ours.schema[k]) for k in keys)
    compare(fid, check, ours.join(ref.select(keys), on=keys, how="semi", nulls_equal=True), ref, keys, arm, source,
            what=what)


def check_periodicity(fid: Fidelity, data: Path, runs: Path) -> None:
    """``periodicity/run_all.sh`` outputs vs the stored compute outputs and the plot data."""
    out = runs / "periodicity"
    f1, cp, f2 = out / "fig1_pwm/compute", out / "fig1_codon_phase/compute", out / "fig2_exon_gain_and_bias"
    pc = PWM / "compute"
    for bt in ("mrna", "lncrna"):  # ED Fig. 3b-d: compute_site_pwm
        pwm = read_any(f1 / f"{bt}.pwm.tsv")
        compare(fid, "ed3_pwm", pwm, read_any(pc / f"{bt}.pwm.tsv"), PWM_KEYS, "-", pc / f"{bt}.pwm.tsv",
                what=f"{bt}.pwm: ")
        for name in (f"{bt}.sites.parquet", f"{bt}.junctions.parquet"):
            compare_rows(fid, "ed3_pwm", read_any(f1 / name), read_any(pc / name), "-", pc / name, f"{name}: ")
        for d in ("pwm_splice_site.v2", "pwm_splice_site", "pwm_splice_site_phase"):
            for f in sorted((PWM / d).glob(f"{bt}_*.csv")):
                compare_subset(fid, "ed3_pwm", pwm, read_any(f), PWM_KEYS, "-", f, f"{d}/{f.name}: ")
        stem = f"{bt}.periodicity.w90"  # Fig. 1e: compute_periodicity --length 90
        site = read_any(f1 / f"{stem}_pwm_site.tsv")
        for name in (f"{stem}.parquet", f"{stem}.tsv", f"{stem}_pwm.tsv", f"{stem}_pwm_exon.tsv",
                     f"{stem}_pwm_site.tsv"):
            compare_rows(fid, "fig1e", read_any(f1 / name), read_any(pc / name), "-", pc / name, f"{name}: ")
        for f in sorted((PWM / "pwm_periodicity.w90.violin.pwm.GU.overlay-mask.v2").glob(f"{bt}_*.csv")):
            compare_subset(fid, "fig1e", site, read_any(f), PWM_KEYS, "-", f, f"{f.parent.name}/{f.name}: ")
        name = f"{bt}.periodicity.exon.whole.parquet"  # Fig. 1f
        compare_rows(fid, "fig1f", read_any(f1 / name), read_any(pc / name), "-", pc / name, f"{name}: ")
    for name in ("mrna.cds_codon.tsv", "mrna.cds_codon_usage.tsv"):
        compare_rows(fid, "ed3_pwm", read_any(f1 / name), read_any(pc / name), "-", pc / name, f"{name}: ")
    matched = read_any(f1 / "periodicity.exon_matched.whole.parquet")
    for name in ("periodicity.exon_matched.whole.parquet", "periodicity.exon_matched.whole.tsv",
                 "periodicity.exon_matched.whole_len.tsv"):
        compare_rows(fid, "fig1f", read_any(f1 / name), read_any(pc / name), "-", pc / name, f"{name}: ")
    deposit = data / "exons/periodicity_matched.tsv"
    dep = read_csv(deposit, "\t").drop("name")  # name = chrom:start0-end(strand), added by collect_exons
    compare_rows(fid, "fig1f", matched.select(dep.columns), dep, "-", deposit, "deposit: ")
    fig1f = PWM / "pwm_periodicity.exon_matched.violin.overlay.es.whole.v2"
    compare_rows(fid, "fig1f", matched.select("biotype", "exon_len", pl.col("excess").round(6)),
                 read_any(fig1f / "scores.csv"), "-", fig1f / "scores.csv", "scores.csv: ")
    compare(fid, "fig1f", read_any(f1 / "periodicity.exon_matched.whole.tsv"), read_any(fig1f / "summary.csv"),
            ["biotype"], "-", fig1f / "summary.csv", skip=("cohen_d",), what="summary.csv: ")
    ls = out / "fig1_pwm/length_score"  # Supp. Fig. 4
    for name in ("bins", "lengths", "rho", "summary"):
        compare_rows(fid, "sf4", read_any(ls / f"{name}.csv"), read_any(SF4 / f"{name}.csv"), "-",
                     SF4 / f"{name}.csv", f"{name}.csv: ")
    cc = CODON / "compute"  # ED Fig. 3a
    counts = read_any(cp / "gencode_v50.phase_counts.tsv")
    compare(fid, "ed3a", counts, read_any(cc / "gencode_v50.phase_counts.tsv"), ["group", "phase"], "-",
            cc / "gencode_v50.phase_counts.tsv", what="phase_counts: ")
    compare_rows(fid, "ed3a", read_any(cp / "gencode_v50.junctions.parquet"),
                 read_any(cc / "gencode_v50.junctions.parquet"), "-", cc / "gencode_v50.junctions.parquet",
                 "junctions: ")
    ref = CODON / "codon_phase_main_gencode_v50/phase_fraction.csv"
    compare_subset(fid, "ed3a", counts, read_any(ref).drop("dataset"), ["group", "phase"], "-", ref, "plot: ")
    ce = F2 / "data/compute.exact"  # Fig. 2e (+ the pangolin twin)
    for fam, base, ft in (("spliceai", "spliceai.base.ens", "spliceai.lncrna.ens"),
                          ("pangolin", "pangolin.base.ens12", "pangolin.lncrna.ens12")):
        ours, ref = read_any(f2 / f"compute.exact/{fam}.per_exon.tsv"), read_any(ce / f"{fam}.per_exon.tsv")
        compare(fid, "fig2e", ours, ref, ["exon_key", "region"], ft, ce / f"{fam}.per_exon.tsv",
                skip=("rho_base", "delta"), what=f"{fam}.per_exon: ")
        compare(fid, "fig2e", ours.drop("rho_ft"), ref.drop("rho_ft"), ["exon_key", "region"], base,
                ce / f"{fam}.per_exon.tsv", skip=("n_var", "C_base", "C_ft", "S_base", "orig_P_base"),
                what=f"{fam}.per_exon: ")
    sc, ref = f2 / "scatter_spliceai_eps0", F2 / "data/scatter_spliceai_eps0_subax-hist.v5.exact/points.csv"
    compare(fid, "fig2e", read_any(sc / "points.csv"), read_any(ref), ["exon_key"], "spliceai.lncrna.ens", ref,
            what="points: ")
    w = read_any(sc / "wilcoxon.csv").row(0, named=True)
    hit = re.search(r"paired Wilcoxon .*: n (\d+), T (\S+), p (\S+)", F2E_LOG.read_text())
    n, t_stat, p = (float(x) for x in hit.groups())
    for col, ref_v, tol in (("n_exons", n, 0), ("T", t_stat, 0.5), ("p", p, 0.005 * p)):  # log: %d, %g, %.3g
        fid.add("fig2e", "spliceai.lncrna.ens", col, f"wilcoxon vs panel log ({col})", int(n), float(w[col]), ref_v,
                F2E_LOG, tol)
    groups = read_any(ref).group_by("group").len().sort("group")  # fixed row order in fidelity.tsv
    for g, k in groups.iter_rows():
        fid.add("fig2e", "spliceai.lncrna.ens", f"n_{g}", "winner count vs points.csv", int(n), float(w[f"n_{g}"]),
                float(k), ref, 0)
    cw = F2 / "data/compute.exact.whole"  # Fig. 2g
    compare(fid, "fig2g", read_any(f2 / "compute.exact.whole/opensplice.periodicity.exon.tsv"),
            read_any(cw / "opensplice.periodicity.exon.tsv"), ["exon_key"], "-", cw / "opensplice.periodicity.exon.tsv",
            what="exon scores: ")
    var = read_any(f2 / "variants.exact.whole/variants.del1.n32155.tsv")
    src = F2G / "compute.exact.whole/variants.del1.n32155.tsv"
    compare_rows(fid, "fig2g", var, read_any(src), "spliceai.lncrna.ens", src, "variants (sample order): ")
    dep = data / "periodicity/opensplice_del1_s3nt.tsv.gz"
    if dep.exists():
        compare_rows(fid, "fig2g", var, read_any(dep), "spliceai.lncrna.ens", dep, "deposit: ")
    plot = F2G / "periodicity_exon_rho.bar.v3.all.minn5.dexcess.exact.whole"
    for name, keys in (("exon_rho", ["group", "exon_key"]), ("summary", ["group", "source"]),
                       ("pairs", ["group", "a", "b"])):
        compare(fid, "fig2g", read_any(f2 / f"exon_rho/{name}.csv"), read_any(plot / f"{name}.csv"), keys,
                "spliceai.lncrna.ens", plot / f"{name}.csv", what=f"{name}: ")


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(REPO / "data"), help="release data/ folder")
    p.add_argument("--runs-dir", default=str(REPO / "runs/compute-opensplice"),
                   help="outputs of deletion_bias/run_all.sh and periodicity/run_all.sh")
    p.add_argument("--fidelity-dir", required=True, help="where compute_opensplice.tsv is written")
    p.add_argument("--group", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    data = expand(args.data_dir)
    fid_tab = read_tsv_str(data / "predictions/fidelity.tsv")
    replaced = set(fid_tab.filter((pl.col("benchmark") == "opensplice") & (pl.col("action") == "replaced"))["arm"])
    LOGGER.info("replaced OpenSplice cells (logged, not gated): %s", sorted(replaced))
    fid = Fidelity(replaced, data)
    if "frames" in args.group:
        check_frames(fid, data)
    if "deletion_bias" in args.group:
        check_deletion_bias(fid, data, expand(args.runs_dir))
    if "periodicity" in args.group:
        check_periodicity(fid, data, expand(args.runs_dir))
    ok =fid.write(expand(args.fidelity_dir))
    LOGGER.info("%s (%.1f s)", "PASS" if ok else "FAIL", time.time() - t0)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
