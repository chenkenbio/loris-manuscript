#!/usr/bin/env python3
"""csp060 rigorous_test: manuscript metrics of the two novel arms (5-member ensembles) + comparators.

Arms (``.ens`` = 5-member mean; members ``.m1`` .. ``.m5``):

* comparators (manuscript inputs, read-only): ``spliceai.base.ens`` (SpliceAI), ``spliceai.mrna.ens``
  (old csp001 mRNA-FT; the ``--set original`` figure gate only), ``jointbase.ens`` (joint training),
  ``spliceai.lncrna.ens`` (SpliceAI-LORIS);
* novel: ``spliceai.novmrnaFT`` (csp060 novel mRNA-FT, ``best.mrna.pt``) and ``spliceai.novlncFT``
  (novel lncRNA-FT, ``best.lncrna.pt``), scored in this folder (``mpra-eval/`` on randi,
  ``scores/`` on lab0, ``shuffle/`` on lab0).

Parts (one per process: the manuscript figure folders each ship a ``style.py``)::

    opensplice  OpenSplice ρ_all (pooled Spearman vs ΔΨ, 590,104 SNVs + deletions); writes the
                novel 590,104-row caches ``opensplice_lab/<model>.tsv`` that ``rdel`` reads
    small       Vex-seq ρ_all, MaPSy AP (consistent ESMs), MFASS AP (full set)
    fas         FAS exon 6 ρ_all (exact-site Σ (ALT − REF) vs PSI, by name, 7,918)
    rdel        R_del, exon-body 1 nt / 3 nt deletions with ties (Fig. 1's set), exact site
    shuffle     log2(R_PD/PP) of the m1 shuffles (``shuffle/metrics/rf_ratio.tsv``, site both)
    members     per-member values of both novel arms; novmrnaFT − novlncFT: Δ ens, Δ member
                means, full separation, exact two-sided Mann–Whitney (5 vs 5, p_min 0.0079)
    table       tables/{five_datasets,bias_perf,rdel,members}.{tsv,md}

Each metric part imports the manuscript's own ``extended_fig_training_arms/compute_*_arms.py``
(and the Fig. 2 modules under them) read-only and only registers the novel models in memory.
Release copy: the ``compute_*_arms.py`` copies in this folder (over ``variant_effect/metrics``
and ``deletion_bias``); the manuscript bars are inlined (``BIAS_BARS_LOG2RF``).
Gates (the part fails before writing):

* comparators equal the manuscript tables exactly (TOL 0): ``extended_fig_training_arms/data/
  compute.exact/{opensplice/pooled.metrics,mfass_full.auprc,vexseq_full.corr,mapsy_train.auprc}``,
  ``data/compute/fas/rho_all.tsv``, ``data/compute_del1v3.ties.exact/exonbody/<model>.tsv``
  (every column, the measured row too);
* shuffle: the base m1 re-score's R equals csh019's stored value (|Δ log2 R| ≤ 1e-3);
  comparators = ``panel_bias_bars_arms.load()`` (the manuscript bars);
* sanity (logged in ``compute/<part>.gates.tsv``, not fatal): the novel m1 rows equal v1's
  ``../mpra/mpra_headline.tsv`` (OpenSplice, Vex-seq, MFASS).

``--dry-run``: comparators only (no novel models), gates run, nothing written.

Usage (lab0, base env)::

    for p in opensplice small fas rdel shuffle members table; do
        python pipeline/compute_rigorous.py --part $p; done

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import socket
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent  # release copy: compute_*_arms.py are in this folder
RDIR = Path(__file__).resolve().parents[1]
VDIR = RDIR.parent
MS = Path(os.path.expanduser("~/Documents/cisplice/cisplice-manuscript/figures"))
TA = MS / "extended_fig_training_arms"  # the gate tables (data)
CSH019_RF = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/"
    "csh019.stopfree_plain_p3nt_exact/m3.spliceai_series/metrics/rf_ratio.tsv"))
V1_HEADLINE = VDIR / "mpra/mpra_headline.tsv"
MPRA = RDIR / "mpra-eval"
SCORES = RDIR / "scores"
LAB = RDIR / "opensplice_lab"
COMPUTE = RDIR / "compute"
TABLES = RDIR / "tables"

LOGGER = logging.getLogger("compute_rigorous")
COMP = ("spliceai.base.ens", "spliceai.mrna.ens", "jointbase.ens", "spliceai.lncrna.ens")
FAMS = ("spliceai.novmrnaFT", "spliceai.novlncFT")
MEMBERS = ("m1", "m2", "m3", "m4", "m5")
V1_M1 = {"spliceai.novmrnaFT.m1": "novmrna.mrna", "spliceai.novlncFT.m1": "novlnc.gmean"}
DATASETS = ("OpenSplice", "Vex-seq", "FAS", "MaPSy", "MFASS")  # manuscript row order
LABEL = {"spliceai.base.ens": "SpliceAI", "spliceai.mrna.ens": "SpliceAI(mRNA-FT, csp001)",
         "jointbase.ens": "joint training", "spliceai.lncrna.ens": "SpliceAI-LORIS",
         "spliceai.novmrnaFT.ens": "SpliceAI(novel mRNA-FT)",
         "spliceai.novlncFT.ens": "SpliceAI(novel lncRNA-FT)"}
TOL = 0.0
SHUFFLE_TOL = 1e-3
CSH019_BASE_M1_R = 1.555970221678368
#: release copy: the manuscript's log2(R_PD/PP) bars, inlined instead of importing the panel
#: script: ``extended_fig_training_arms/panel_bias_bars_arms.load("exonbody")["bars"]``, metric
#: ``log2RF_ge4`` (= its dump ``data/bias_bars_arms.exact/bars.csv``), in its model order
BIAS_BARS_LOG2RF = {"spliceai": 0.6378144501389906, "mrnaft": 0.6264190952089941,
                    "joint": 0.41700129618089643, "loris": 0.08926537636066488}


def novel_models(dry: bool) -> list[str]:
    """``spliceai.<fam>.{ens,m1..m5}`` of both novel arms (none in a dry run)."""
    return [] if dry else [f"{f}.{m}" for f in FAMS for m in ("ens", *MEMBERS)]


def gate(mine: pl.DataFrame, ref: pl.DataFrame, what: str, models: tuple[str, ...] = COMP) -> None:
    """Assert the ``models`` rows of ``mine`` equal ``ref`` (columns model, value) within TOL."""
    j = mine.filter(pl.col("model").is_in(models)).join(ref, on="model", how="inner",
                                                        suffix="_ref")
    assert j.height == len(models), (what, j)
    d = float((j["value"] - j["value_ref"]).abs().max())
    assert d <= TOL, (what, d, j)
    LOGGER.info("GATE %s: comparators == manuscript (max |d| %.1e)\n%s", what, d, j)


def sanity_v1(df: pl.DataFrame, dataset: str) -> list[dict]:
    """Novel m1 rows of ``df`` vs v1's ``mpra_headline.tsv`` (logged, not fatal)."""
    v1 = pl.read_csv(V1_HEADLINE, separator="\t").filter(pl.col("dataset") == dataset)
    rows = []
    for model, fam in V1_M1.items():
        mine = df.filter(pl.col("model") == model)
        if mine.is_empty():
            continue
        ref = v1.filter(pl.col("family") == fam)["m1"].item()
        d = mine["value"].item() - ref
        rows.append({"check": f"v1 m1 {dataset}", "model": model, "value": mine["value"].item(),
                     "ref": ref, "d": d, "pass": d == 0})
        LOGGER.log(logging.INFO if d == 0 else logging.WARNING,
                   "SANITY %s %s: %.16f vs v1 %s %.16f (d %.2e)", dataset, model,
                   mine["value"].item(), fam, ref, d)
    return rows


def part_opensplice(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
    """OpenSplice ρ_all: ``compute_opensplice_arms`` (pooled panel) + the novel caches."""
    sys.path.insert(0, str(HERE))
    import compute_opensplice_arms as coa  # noqa: E402  (read-only)

    cperf, exact_inputs = coa.cperf, coa.exact_inputs
    extra = novel_models(dry)
    n_all = cperf.N_SNV + sum(cperf.N_DEL.values())
    if extra:
        LAB.mkdir(parents=True, exist_ok=True)
    for x in extra:  # SNV + deletion preds -> one compute_performance.LAB_TSV file per model
        parts = [MPRA / f"eval_opensplice_{s}/preds/{x}.tsv" for s in ("snv", "del")]
        df = pl.concat([pl.read_csv(p, separator="\t", columns=["variant_id", "score"],
                                    schema_overrides={"score": pl.Float64}) for p in parts])
        assert df.height == n_all and df["variant_id"].is_unique().all(), (x, df.height)
        assert df["score"].is_finite().all(), x
        df.write_csv(LAB / f"{x}.tsv", separator="\t")
    for m, path in coa.LAB_EXACT.items():
        assert path.is_file(), f"{m}: missing {path}"
    exact_inputs.swap(cperf, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME", "STOP_GAIN",
                              "SPLICEAI2_TSV"])
    cperf.LAB_TSV = {**cperf.LAB_TSV, **coa.LAB_EXACT, **{x: LAB / f"{x}.tsv" for x in extra}}
    models = (*COMP, *extra)
    grouped = cperf.add_groups(cperf.load_variants(coa.PANEL), coa.PANEL, 5)
    metrics = cperf.compute(grouped, coa.PANEL, models, 5, 20)
    out = (metrics.filter((pl.col("region") == "all") & (pl.col("group") == "all")
                          & (pl.col("metric") == "pooled_spearman"))
           .select(pl.lit("OpenSplice").alias("dataset"), pl.lit("rho_all").alias("metric"),
                   "model", "value", "n"))
    assert out.height == len(models) and (out["n"] == n_all).all(), out
    ref = (pl.read_csv(TA / "data/compute.exact/opensplice/pooled.metrics.tsv", separator="\t")
           .filter((pl.col("region") == "all") & (pl.col("group") == "all")
                   & (pl.col("metric") == "pooled_spearman")).select("model", "value"))
    gate(out, ref, "OpenSplice rho_all")
    return out, sanity_v1(out, "OpenSplice")


def part_small(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
    """MFASS AP, Vex-seq ρ_all, MaPSy AP: ``compute_small_arms`` + the novel member files."""
    sys.path.insert(0, str(HERE))
    import compute_small_arms as csa  # noqa: E402  (read-only)

    cp, cm, cc = csa.cp, csa.cm, csa.cc
    csa.register_exact()  # use_exact + csp055's mRNA-FT / joint-base exact files
    extra = novel_models(dry)
    pr: dict[tuple[str, str, str], Path] = {}
    mapsy: dict[str, Path] = {}
    full: dict[tuple[str, str], list[Path]] = {}  # (model, base) -> member files, csp043 rows
    for x in extra:
        pr[(x, "mfass", "snv")] = MPRA / "eval_mfass/preds" / f"{x}.tsv"
        pr[(x, "vexseq", "snv")] = SCORES / "vexseq_snv/preds" / f"{x}.tsv"
        pr[(x, "vexseq", "del")] = SCORES / "vexseq_del/preds" / f"{x}.tsv"
        mapsy[x] = SCORES / "mapsy/preds" / f"{x}.tsv"
        stem, m = x.rsplit(".", 1)
        mem = [f"{stem}.{k}" for k in MEMBERS] if m == "ens" else [x]
        for base, d in csa.FULL_SRC.items():
            full[(x, base)] = [SCORES / d / "preds" / f"{k}.tsv" for k in mem]
    paths = [*pr.values(), *mapsy.values(), *(p for v in full.values() for p in v)]
    missing = [str(p) for p in paths if not p.is_file()]
    assert not missing, f"run run_mpra_eval.sh (randi) / score_small.sh first: {missing[:5]}"
    cp.JOINTBASE_SCORES = {**cp.JOINTBASE_SCORES, **pr}
    cm.JOINTBASE_SCORES = {**cm.JOINTBASE_SCORES, **mapsy}
    registered = cp.csp043_mean  # compute_small_arms' wrapper (mRNA-FT / joint-base)

    def csp043_mean(base: str, model: str) -> pl.DataFrame:
        """``compute_pr.csp043_mean`` with the novel models' member files."""
        if (model, base) not in full:
            return registered(base, model)
        keys = cp.full_new(base).select("variant_key")
        files = full[(model, base)]
        stacked = pl.concat([pl.read_csv(p, separator="\t", infer_schema_length=0)
                             .select(pl.first().alias("variant_key"),
                                     pl.col("score").cast(pl.Float64)) for p in files])
        out = (stacked.join(keys, on="variant_key", how="semi").group_by("variant_key")
               .agg(pl.col("score").mean(), pl.len().alias("k")))
        assert out.height == keys.height and (out["k"] == len(files)).all(), (model, base)
        return out.select("variant_key", "score")

    cp.csp043_mean = csp043_mean
    models = (*COMP, *extra)
    mod = cp.import_script("compute_group_metrics", cp.METRICS_SCRIPT)

    ds = "mfass_full"
    rows, _ = cp.compute(cp.load_full_variants(ds), ds, cp.FULL_CLASS[ds], ("all",), mod, models)
    mf = (pl.DataFrame(rows).filter((pl.col("class") == "snv") & (pl.col("region") == "all"))
          .select(pl.lit("MFASS").alias("dataset"), pl.lit("AP").alias("metric"), "model",
                  pl.col("auprc").alias("value"), "n"))

    ds = "vexseq_full"
    pooled = cp.FULL_CLASS[ds]
    variants = cp.load_full_variants(ds)
    vrows = []
    for model in models:  # compute_small_arms.vexseq_full's loop, any model list
        scores, direction, source = cp.load_scores(ds, pooled, model)
        frame = variants.join(scores, on="variant_key", how="left", validate="1:1")
        assert frame["score"].null_count() + frame["score"].is_nan().sum() == 0, model
        inclusion, loss = mod.orient_scores(frame["score"].to_numpy(), direction)
        frame = frame.with_columns(pl.Series("inclusion", inclusion), pl.Series("loss", loss))
        LOGGER.info("%s / %s: %s (%s)", ds, model, direction, source)
        c = cc.corr_values(frame, mod)
        vrows.append({"dataset": "Vex-seq", "metric": "rho_all", "model": model,
                      "value": c["spearman"], "n": c["n"]})
    vx = pl.DataFrame(vrows)

    mp = (pl.DataFrame(cm.compute(cm.load_variants("train"), "train", models)["auprc"])
          .filter((pl.col("class") == "consistent") & (pl.col("region") == "all"))
          .select(pl.lit("MaPSy").alias("dataset"), pl.lit("AP").alias("metric"), "model",
                  pl.col("auprc").alias("value"), "n"))

    ref = TA / "data/compute.exact"
    gate(mf, pl.read_csv(ref / "mfass_full.auprc.tsv", separator="\t")
         .filter(pl.col("class") == "snv").select("model", pl.col("auprc").alias("value")),
         "MFASS AP")
    gate(vx, pl.read_csv(ref / "vexseq_full.corr.tsv", separator="\t")
         .select("model", pl.col("spearman").alias("value")), "Vex-seq rho_all")
    gate(mp, pl.read_csv(ref / "mapsy_train.auprc.tsv", separator="\t")
         .filter((pl.col("class") == "consistent") & (pl.col("region") == "all"))
         .select("model", pl.col("auprc").alias("value")), "MaPSy AP")
    return (pl.concat([vx, mp, mf], how="vertical_relaxed"),
            sanity_v1(vx, "Vex-seq") + sanity_v1(mf, "MFASS"))


def part_fas(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
    """FAS exon 6 ρ_all: ``compute_fas.load_arm`` on the csp059 files + the novel member files."""
    sys.path.insert(0, str(HERE))
    import compute_fas_arms as cfa  # noqa: E402  (read-only)

    cf = cfa.cf
    table = pl.read_csv(cf.expand(str(cf.TABLE)), separator="\t", columns=["variant_id", "psi"])
    assert table.height == cfa.N_FAS, table.height
    psi = table["psi"].to_numpy()
    cf.exact_inputs.check_fas(list(COMP))
    rows = []
    for arm in COMP:
        score, _ = cf.load_arm(arm, table["variant_id"])
        rows.append({"dataset": "FAS", "metric": "rho_all", "model": arm,
                     "value": cf.spearman(psi, score), "n": len(psi)})
    if not dry:  # novel arms: same loader, member files in scores/fas/preds
        csp059 = cf.exact_inputs.FAS_PREDS
        cf.exact_inputs.FAS_PREDS = SCORES / "fas" / "preds"
        try:
            for fam in FAMS:
                arm = f"{fam}.ens"
                cf.exact_inputs.FAS_MEMBERS[arm] = [f"{fam}.{m}" for m in MEMBERS]
                cf.exact_inputs.check_fas([arm])
                score, members = cf.load_arm(arm, table["variant_id"])
                rows.append({"dataset": "FAS", "metric": "rho_all", "model": arm,
                             "value": cf.spearman(psi, score), "n": len(psi)})
                rows += [{"dataset": "FAS", "metric": "rho_all", "model": stem,
                          "value": cf.spearman(psi, s), "n": len(psi)}
                         for stem, s in members.items()]
        finally:
            cf.exact_inputs.FAS_PREDS = csp059
    out = pl.DataFrame(rows)
    assert out["value"].is_finite().all(), out
    ref = pl.read_csv(TA / "data/compute/fas/rho_all.tsv", separator="\t").select(
        pl.col("arm").alias("model"), pl.col("rho").alias("value"))
    gate(out, ref, "FAS rho_all")
    return out, []


def part_rdel(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
    """R_del: ``compute_rdel_arms.run_model`` on the exon-body (ties) set + the novel caches."""
    sys.path.insert(0, str(HERE))
    import compute_rdel_arms as cra  # noqa: E402  (read-only)

    cdb, cperf, exact_inputs = cra.cdb, cra.cperf, cra.exact_inputs
    extra = novel_models(dry)
    for m, path in {**cra.LAB_EXACT, **{x: LAB / f"{x}.tsv" for x in extra}}.items():
        assert path.is_file(), f"{m}: missing {path} (run --part opensplice first)"
    exact_inputs.swap(cperf, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME", "STOP_GAIN",
                              "SPLICEAI2_TSV"])
    exact_inputs.swap(cdb, ["MPRA"])
    cperf.LAB_TSV = {**cperf.LAB_TSV, **cra.LAB_EXACT, **{x: LAB / f"{x}.tsv" for x in extra}}
    mod = cdb.import_script("compute_group_metrics", cdb.METRICS_SCRIPT)
    pts = cdb.deletion_set("exonbody", no_stop=False, keep_ties=True)
    ref = TA / "data/compute_del1v3.ties.exact/exonbody"
    rows, boot_dir = [], COMPUTE / "rdel_boot"
    for model in (*cra.MODELS, *extra):
        row, boot = cra.run_model(pts, model, mod, "exonbody")
        if model in cra.MODELS:  # measured + the 4 comparators
            cra.same(row, ref / f"{model}.tsv")
            LOGGER.info("GATE R_del %s == %s (every column)", model, ref / f"{model}.tsv")
        if not dry:
            boot_dir.mkdir(parents=True, exist_ok=True)
            boot.write_csv(boot_dir / f"{model}.boot.tsv", separator="\t")
        rows.append(row)
    out = pl.concat(rows, how="diagonal_relaxed")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
        LOGGER.info("R_del:\n%s", out.select("model", "R", "R_lo", "R_hi", "n_1nt", "n_3nt",
                                             "n_exon"))
    return out, []


def part_shuffle(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
    """log2(R_PD/PP): novel m1 rows of ``shuffle/metrics/rf_ratio.tsv`` + the manuscript bars."""
    key = {"spliceai": "spliceai.base.ens", "mrnaft": "spliceai.mrna.ens",
           "joint": "jointbase.ens", "loris": "spliceai.lncrna.ens"}
    rows = [{"model": key[k], "value": v, "R": 2.0 ** v, "source": "manuscript "
             "panel_bias_bars_arms.load (csh019 exact p3nt, m1 / single weights)"}
            for k, v in BIAS_BARS_LOG2RF.items()]
    stored = pl.read_csv(CSH019_RF, separator="\t").filter(
        (pl.col("site") == "both") & (pl.col("handle") == "spliceai.base.m1::spliceai.base.m1"))
    assert stored["R"].item() == CSH019_BASE_M1_R, stored
    d_ms = abs(float(np.log2(CSH019_BASE_M1_R)) - rows[0]["value"])
    LOGGER.info("csh019 base m1 log2 R vs manuscript SpliceAI bar: d %.1e", d_ms)
    assert d_ms < 1e-12, d_ms
    checks = []
    if not dry:
        rf = (pl.read_csv(RDIR / "shuffle/metrics/rf_ratio.tsv", separator="\t")
              .filter(pl.col("site") == "both")
              .with_columns(pl.col("handle").str.split("::").list.first().alias("arm")))
        LOGGER.info("rf_ratio (site both):\n%s", rf.select("handle", "R", "R_lo", "R_hi",
                                                            "log2R", "n_exon"))
        base = rf.filter(pl.col("arm") == "spliceai.base.m1")
        d = abs(base["log2R"].item() - float(np.log2(CSH019_BASE_M1_R)))
        checks.append({"check": "shuffle base m1 re-score vs csh019", "model": "spliceai.base.m1",
                       "value": base["R"].item(), "ref": CSH019_BASE_M1_R,
                       "d": base["R"].item() - CSH019_BASE_M1_R, "pass": d <= SHUFFLE_TOL})
        LOGGER.info("GATE shuffle base m1: R %.15f vs csh019 %.15f (|d log2R| %.2e, tol %.0e)",
                    base["R"].item(), CSH019_BASE_M1_R, d, SHUFFLE_TOL)
        assert d <= SHUFFLE_TOL, d
        for fam in FAMS:
            r = rf.filter(pl.col("arm") == f"{fam}.m1")
            assert r.height == 1 and r["n_exon"].item() == 591, r
            rows.append({"model": f"{fam}.ens", "value": r["log2R"].item(), "R": r["R"].item(),
                         "source": f"shuffle/metrics/rf_ratio.tsv {fam}.m1 (m1 / single weights)"})
    return pl.DataFrame(rows), checks


def load_metric_long() -> pl.DataFrame:
    """Every metric part's rows (dataset, metric, model, value, n) + R_del as dataset ``R_del``."""
    long = pl.concat([pl.read_csv(COMPUTE / f"{p}.tsv", separator="\t")
                      for p in ("opensplice", "small", "fas")], how="vertical_relaxed")
    rdel = pl.read_csv(COMPUTE / "rdel.tsv", separator="\t").filter(
        pl.col("model") != "measured").select(
        pl.lit("R_del").alias("dataset"), pl.lit("R13").alias("metric"), "model",
        pl.col("R").alias("value"), (pl.col("n_1nt") + pl.col("n_3nt")).alias("n"))
    return pl.concat([long, rdel], how="vertical_relaxed")


def mannwhitney_exact(x: np.ndarray, y: np.ndarray) -> float:
    """Exact two-sided Mann–Whitney p (no ties assumed; 5 vs 5 -> p_min = 2 / 252)."""
    from scipy.stats import mannwhitneyu

    return float(mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue)


def part_members() -> tuple[pl.DataFrame, list[dict]]:
    """novmrnaFT vs novlncFT, member by member, every metric (ens + m1..m5)."""
    long = load_metric_long()
    rows = []
    for (dataset, metric), g in long.group_by("dataset", "metric", maintain_order=True):
        val = {(f, m): g.filter(pl.col("model") == f"{f}.{m}")["value"].item()
               for f in FAMS for m in ("ens", *MEMBERS)}
        a = np.array([val[(FAMS[0], m)] for m in MEMBERS])
        b = np.array([val[(FAMS[1], m)] for m in MEMBERS])
        sep = bool(a.max() < b.min() or a.min() > b.max())
        rows.append({"dataset": dataset, "metric": metric,
                     **{f"novmrnaFT.{m}": val[(FAMS[0], m)] for m in ("ens", *MEMBERS)},
                     **{f"novlncFT.{m}": val[(FAMS[1], m)] for m in ("ens", *MEMBERS)},
                     "d_ens": val[(FAMS[0], "ens")] - val[(FAMS[1], "ens")],
                     "d_member_mean": float(a.mean() - b.mean()),
                     "separated": sep, "mwu_p": mannwhitney_exact(a, b)})
    return pl.DataFrame(rows), []


def md_table(df: pl.DataFrame, digits: int = 4) -> str:
    """Markdown pipe table, floats at ``digits`` decimals."""
    def fmt(v: object) -> str:
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return "" if v is None else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join(lines)


def part_table() -> None:
    """tables/{five_datasets,bias_perf,rdel,members}.{tsv,md}."""
    TABLES.mkdir(parents=True, exist_ok=True)
    ens = (*COMP, *(f"{f}.ens" for f in FAMS))
    long = load_metric_long()
    five = (long.filter(pl.col("dataset").is_in(DATASETS) & pl.col("model").is_in(ens))
            .with_columns(pl.col("dataset").replace_strict({d: i for i, d in enumerate(DATASETS)},
                                                           return_dtype=pl.Int64).alias("_d"),
                          pl.col("model").replace_strict({m: i for i, m in enumerate(ens)},
                                                         return_dtype=pl.Int64).alias("_m"))
            .sort("_d", "_m").drop("_d", "_m"))
    assert five.height == len(DATASETS) * len(ens), five
    five.write_csv(TABLES / "five_datasets.tsv", separator="\t")

    rdel = pl.read_csv(COMPUTE / "rdel.tsv", separator="\t").select(
        "model", "R", "R_lo", "R_hi", "n_1nt", "n_3nt", "n_exon")
    rdel.filter(pl.col("model").is_in(("measured", *ens))).write_csv(TABLES / "rdel.tsv",
                                                                       separator="\t")
    shuffle = pl.read_csv(COMPUTE / "shuffle.tsv", separator="\t")
    os_ = five.filter(pl.col("dataset") == "OpenSplice")
    bp = pl.concat([
        rdel.filter(pl.col("model").is_in(ens)).select(
            "model", pl.lit("R13").alias("metric"), pl.col("R").alias("value"),
            pl.lit("compute/rdel.tsv (exact, exon body, ties)").alias("source")),
        shuffle.select("model", pl.lit("log2RF_ge4").alias("metric"), "value", "source"),
        os_.select("model", pl.lit("perf").alias("metric"), "value",
                   pl.lit("compute/opensplice.tsv (pooled ρ_all, exact)").alias("source"))])
    assert bp.height == 3 * len(ens), bp
    bp.write_csv(TABLES / "bias_perf.tsv", separator="\t")

    members = pl.read_csv(COMPUTE / "members.tsv", separator="\t")
    members.write_csv(TABLES / "members.tsv", separator="\t")

    def wide(df: pl.DataFrame, index: list[str]) -> pl.DataFrame:
        w = df.pivot(on="model", index=index, values="value").select(*index, *ens)
        return w.with_columns(
            (pl.col("spliceai.novmrnaFT.ens") - pl.col("spliceai.novlncFT.ens"))
            .alias("Δ novmrna − novlnc"),
            (pl.col("spliceai.novmrnaFT.ens") - pl.col("spliceai.mrna.ens"))
            .alias("Δ novmrna − old mRNA-FT")).rename(LABEL)

    n = {d: int(five.filter(pl.col("dataset") == d)["n"].max()) for d in DATASETS}
    (TABLES / "five_datasets.md").write_text(
        "# csp060 rigorous_test — 5 manuscript datasets (ens, exact site)\n\n"
        + md_table(wide(five, ["dataset", "metric"])) + "\n\nρ_all = pooled Spearman ρ (OpenSplice / "
        "Vex-seq ΔΨ, FAS PSI); AP = auPRC (MaPSy consistent ESMs, MFASS SDVs). n: "
        + "; ".join(f"{d} {n[d]:,}" for d in DATASETS)
        + ". Comparators = the manuscript values (gated, TOL 0); novel arms = 5-member means.\n")
    meas = rdel.filter(pl.col("model") == "measured")["R"].item()
    (TABLES / "bias_perf.md").write_text(
        "# csp060 rigorous_test — bias and OpenSplice performance (ens)\n\n"
        + md_table(wide(bp, ["metric"])) + f"\n\nR13 = R_del (exon body, ties, exact; measured "
        f"{meas:.4f}); log2RF_ge4 = log2(R_PD/PP), shuffle on m1 only (manuscript rule); perf = "
        "OpenSplice ρ_all.\n")
    (TABLES / "members.md").write_text(
        "# csp060 rigorous_test — novel mRNA-FT vs novel lncRNA-FT, per member\n\n"
        + md_table(members.select("dataset", "metric", "novmrnaFT.ens", "novlncFT.ens", "d_ens",
                                  "d_member_mean", "separated", "mwu_p"))
        + "\n\nd = novmrnaFT − novlncFT (R13: lower = less bias; the rest: higher = better). "
        "separated = every novmrnaFT member on one side of every novlncFT member; mwu_p = exact "
        "two-sided Mann–Whitney, 5 vs 5 (p_min = 0.0079). Member values in members.tsv.\n")
    LOGGER.info("wrote %s/{five_datasets,bias_perf,rdel,members}.{tsv,md}", TABLES)
    for f in ("five_datasets", "bias_perf", "members"):
        LOGGER.info("%s\n%s", f, (TABLES / f"{f}.md").read_text())


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True,
                   choices=["opensplice", "small", "fas", "rdel", "shuffle", "members", "table"])
    p.add_argument("--dry-run", action="store_true",
                   help="comparators only (gates run), nothing written")
    args = p.parse_args()
    COMPUTE.mkdir(parents=True, exist_ok=True)
    tag = ".dryrun" if args.dry_run else ""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(COMPUTE / f"compute_rigorous.{args.part}{tag}."
                                      f"{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s  host: %s", os.getcwd(), socket.gethostname())
    if args.part == "table":
        part_table()
    else:
        run = {"opensplice": part_opensplice, "small": part_small, "fas": part_fas,
               "rdel": part_rdel, "shuffle": part_shuffle}.get(args.part)
        if run is None:
            assert not args.dry_run, "--dry-run applies to the metric parts"
            df, checks = part_members()
        else:
            df, checks = run(args.dry_run)
        ck = pl.DataFrame(checks) if checks else None
        with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=6):
            LOGGER.info("%s:\n%s", args.part, df)
            if ck is not None:
                LOGGER.info("checks:\n%s", ck)
        if not args.dry_run:
            df.write_csv(COMPUTE / f"{args.part}.tsv", separator="\t")
            if ck is not None:
                ck.write_csv(COMPUTE / f"{args.part}.gates.tsv", separator="\t")
            LOGGER.info("wrote %s", COMPUTE / f"{args.part}.tsv")
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
