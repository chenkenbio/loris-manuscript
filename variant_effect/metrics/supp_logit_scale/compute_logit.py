#!/usr/bin/env python3
"""DIAGNOSTIC: ST1 / ST2 metrics of the 5 base vs LORIS pairs on the logit scale, one dataset.

Asks whether the base -> LORIS (lncRNA-FT) changes of Supplementary Table 1 (5 backbones x 5
benchmarks) and the OpenSplice region x class table (ST2) survive a logit readout, where a
weakening of a saturated site (REF ~ 1) is no longer compressed. The tables stay on the
probability Δ; this is a check only. Generalises
``../fig2_opensplice_performance/v2_4model-and-spliceai2/logit/compute_logit.py`` (OpenSplice,
SpliceAI only) to the 10 ``sources.FT_PAIRS`` models and the 5 ST1 datasets.

* **Scores.** Per (dataset, model), ``sources.SOURCES`` names the member files with the
  annotated-site REF / ALT probabilities (exact-site readout); they are averaged per site over
  the members (member-mean REF / ALT). ``--space prob``: Σ_sites (ALT − REF), the ST1 score;
  ``--space logit``: Σ_sites logit(ALT) − logit(REF), probabilities clipped to
  [``--eps``, 1 − ``--eps``] first. Both inclusion-positive.
* **Metrics**, from each dataset's own code (imported read-only, its constants swapped for the
  exact-site inputs as its ``--exact`` run does), on the ST1 variant sets:
  OpenSplice: ``compute_performance.add_groups`` + ``group_metrics`` for the panels ``pooled``
  (ST1 = all / all pooled Spearman ρ, 590,104 variants), ``pooled_class`` and ``region_class``
  (ST2); Vex-seq: ``compute_corr.corr_values`` on ``compute_pr.load_full_variants
  ("vexseq_full")`` (pooled ρ vs ΔΨ, 2,055); MFASS: ``compute_pr.pr_auprc`` on
  ``load_full_variants("mfass_full")`` (SDV AP, 27,733); MaPSy: ``compute_mapsy.compute``
  (train, consistent-ESM AP of |score|, 4,951; its ``load_scores`` is swapped at run time for
  these scores, its file is unchanged); FAS: ``compute_fas.spearman`` vs measured PSI over the
  7,918 variants of ``compute_fas.TABLE`` (by_name, class all).
* **Checks** (exit 1 on failure; nothing is written then). Every logit score is finite.
  ``--space prob`` only: (a) the figure's own per-variant scores (each dataset's
  ``load_scores``) through this metric code reproduce ST1's ``heatmap.csv`` and, for
  OpenSplice, the ``compute.exact`` panel tables (<= 1e-6: variant sets + metric code);
  (b) the member-mean score equals that figure score per variant (<= 1e-6: sources, keys,
  sign; re-scored models: logged only); (c) the member-mean metric reproduces the same tables
  (<= 1e-5, ``TOL_ROUND``: REF / ALT are float32 text, so scores move <= ~1.5e-7 and a few
  near-tied variants swap one rank, ~1e-6 of Vex-seq ρ each; the csp059 re-scores of a model
  ST1 read from another file, ``Source.rescored``: <= 0.002, every difference logged; a cell
  of ``sources.KNOWN_ST1_DEFECTS`` is logged, not failed: its ST1 source is wrong); in the
  OpenSplice tables (c) gates ST2's pooled ρ only (``ST2_GATED``; median per-exon ρ / auPRC
  logged: the stored float32 AG / SpT deltas tie where the text REF / ALT do not). FAS: ST1 =
  ``compute_fas.py`` on the same csp059 files (exact site since 2026-11-20, the ±50 readout
  retired), gated as the others. Missing member files fail the run
  unless ``--allow-missing`` (logged, skipped).

Outputs in ``--out-root``/<space>[.eps<ε>] (release default ``runs/supp_logit_scale``):
``heatmap/<dataset>.csv`` (ST1 schema: backbone, dataset, metric, n, base, lncrna, pct_change; a missing arm is empty),
``saturation/<dataset>.tsv`` (per model and site: median member-mean REF, % REF > 0.99, ...),
OpenSplice ``opensplice/{pooled,pooled_class,region_class}.metrics.tsv`` (the
``compute.exact`` schema) and ``compute.<dataset>.<ts>.log``. ``run_logit.sh`` stacks the
heatmaps.

**Release copy** (loris-manuscript ``variant_effect/metrics/supp_logit_scale/``): reads the release
``data/`` (``--data-dir``) only. REF / ALT = ``predictions/<dataset>.refalt.tsv.gz`` (the member-mean
REF / ALT of the 10 release arms; :func:`load_refalt` replaces ``load_sites`` on ``sources.SOURCES``).
Vex-seq / MFASS / MaPSy / FAS: variant set and labels from ``predictions/<dataset>.tsv.gz``, metric
as the figure code (:func:`bench_release`: scipy Spearman ρ, sklearn average precision); OpenSplice:
the figure code above on ``exact_inputs.use_release_data`` (the release frames). The checks against
the figure's own caches / ST1 (a)-(c) are not run (``scripts/release/check_compute_logit.py``
compares the outputs with the stored ones instead); ``heatmap`` rows take their metric / n from
:data:`METRIC_N`. Supplementary Tables 4 (heatmap) and 5 (OpenSplice region x class) of v10 are
the ``logit.eps1e-04`` outputs.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import logging
import os
import shlex
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import DATASETS, FT_PAIRS, MODELS, SITE_COLS  # noqa: E402

LOGGER = logging.getLogger("compute_logit")
FIGS = HERE.parent
FIG_OS = FIGS / "fig2_opensplice_performance"
FIG_MVM = FIGS / "fig2_mfass_vexseq_mapsy"
ROOT = HERE.parents[2]  # release: the repository root
#: release: the --data-dir folder (set by main)
DATA: Path = ROOT / "data"
#: release: model id -> release column (``data/predictions/<dataset>.refalt.tsv.gz`` prefix)
RELEASE_ARM: dict[str, str] = {
    "spliceai.base.ens": "spliceai.base", "spliceai.lncrna.ens": "spliceai.loris",
    "pangolin.base.ens12": "pangolin.base", "pangolin.lncrna.ens12": "pangolin.loris",
    "ag.base.S16384": "alphagenome.base", "ag.decFT.lr5e-4.S16384": "alphagenome.loris",
    "splicebert.base.ens": "splicebert.base", "splicebert.lncrna.ens": "splicebert.loris",
    "spt.base": "sptransformer.base", "spt.fullFT.lr1e-4": "sptransformer.loris"}
#: release: ST1 heatmap metric label and n per dataset (``ft_pairs_heatmap.5dataset.exact/heatmap.csv``)
METRIC_N: dict[str, tuple[str, int]] = {
    "opensplice": (r"$\rho_{\text{all}}$", 590_104), "vexseq": (r"$\rho_{\text{all}}$", 2_055),
    "fas": (r"$\rho_{\text{all}}$", 7_918), "mapsy": ("AP", 4_951), "mfass": ("AP", 27_733)}
OS_PANELS = ("pooled", "pooled_class", "region_class")
SITES = ("donor", "acceptor")
DIRECTION = "inclusion_positive"
MIN_EXON, MIN_CLASS = 5, 20  # compute_performance defaults (the figure's)


@dataclass
class Bench:
    """One dataset's variant set and metric code.

    Attributes
    ----------
    keys : pl.DataFrame
        ``key``: the evaluated variants.
    evaluate : callable
        model -> (key, score) frames => (model, value, n) rows of the ST1 metric + extra tables
        (OpenSplice: panel -> ``compute.exact``-schema metrics).
    """

    keys: pl.DataFrame
    evaluate: Callable[[dict[str, pl.DataFrame]], tuple[pl.DataFrame, dict[str, pl.DataFrame]]]


def import_file(name: str, path: Path) -> object:
    """Import a Python file under ``name`` (read-only; no ``sys.path`` change)."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def bench_opensplice() -> Bench:
    """OpenSplice: ``pooled`` (ST1) + ``pooled_class`` / ``region_class`` (ST2) groups."""

    sys.path.insert(0, str(FIG_OS))
    import compute_performance as cp  # main() is guarded
    sys.path.insert(0, str(FIGS))
    import exact_inputs

    exact_inputs.use_release_data(DATA)  # release: the OpenSplice frames from data/predictions/
    exact_inputs.swap(cp, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME", "STOP_GAIN",
                           "SPLICEAI2_TSV"])
    LOGGER.info("exact inputs: %s (MPRA %s)", exact_inputs.EXACT_ROOT, cp.MPRA)
    grouped = {p: cp.add_groups(cp.load_variants(p), p, MIN_EXON) for p in OS_PANELS}
    keys = cp.load_variants("pooled").select(pl.col("variant_id").alias("key"))
    mod = cp.import_script("compute_group_metrics", cp.METRICS_SCRIPT)
    LOGGER.info("metrics from %s", cp.METRICS_SCRIPT)

    def evaluate(scores: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        tables = {}
        for panel, frame in grouped.items():
            rows = []
            for model, s in scores.items():
                points = frame.join(s.rename({"key": "variant_id"}), on="variant_id", how="left",
                                    validate="m:1")
                assert points["score"].null_count() == 0, (panel, model)
                rows += cp.group_metrics(points, model, DIRECTION, mod, MIN_EXON, MIN_CLASS)
            order = pl.DataFrame(cp.PANEL_GROUPS[panel] + cp.EXTRA_GROUPS.get(panel, ()),
                                 schema=["region", "group"], orient="row").with_row_index("order")
            tables[panel] = (pl.DataFrame(rows).join(order, on=["region", "group"])
                             .with_columns(pl.col("model").replace_strict(
                                 {m: i for i, m in enumerate(MODELS)}, return_dtype=pl.Int64)
                                 .alias("model_order"))
                             .sort("order", "model_order", "metric")
                             .drop("order", "model_order"))
        st1 = (tables["pooled"].filter((pl.col("region") == "all") & (pl.col("group") == "all")
                                       & (pl.col("metric") == "pooled_spearman"))
               .select("model", "value", pl.col("n_eligible").alias("n")))
        return st1, tables

    return Bench(keys, evaluate)


def bench_release(dataset: str) -> Bench:
    """Release: variant set and labels of ``dataset`` from ``data/predictions/<dataset>.tsv.gz``.

    Metrics = the figure code's on the same variants: Vex-seq (2,055) Spearman ρ vs ΔΨ
    (``compute_corr.corr_values``), FAS exon 6 (7,918) Spearman ρ vs PSI (``compute_fas.spearman``),
    MFASS (27,733) SDV AP of −score (``compute_pr.pr_auprc``), MaPSy (the 4,951 CAGI5 train SNVs)
    consistent-ESM AP of |score| (``compute_mapsy.compute``).
    """

    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score

    labels = {"vexseq": ["delta_psi_pct"], "fas": ["variant_id", "psi"], "mfass": ["sdv"],
              "mapsy": ["fig2d_ed7_set", "esm_consistent"]}[dataset]
    path = DATA / "predictions" / f"{dataset}.tsv.gz"
    head = pl.read_csv(path, separator="\t", n_rows=0).columns
    table = pl.read_csv(path, separator="\t", columns=list(dict.fromkeys([head[0], *labels])),
                        infer_schema=False)
    if dataset == "mapsy":
        table = table.filter(pl.col("fig2d_ed7_set") == "true")
    keys = table.select(pl.col("variant_id" if dataset == "fas" else head[0]).alias("key"))
    LOGGER.info("%s: %s variants from %s", dataset, f"{table.height:,}", path)

    def evaluate(scores: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        rows = []
        for model, s in scores.items():
            x = keys.join(s, on="key", how="left", validate="1:1", maintain_order="left")["score"]
            assert x.null_count() == 0, model
            x = x.to_numpy()
            if dataset in ("vexseq", "fas"):
                y = table["psi" if dataset == "fas" else "delta_psi_pct"].cast(pl.Float64).to_numpy()
                value = spearmanr(x, y).statistic
            elif dataset == "mfass":
                value = average_precision_score((table["sdv"] == "true").to_numpy(), -x)
            else:
                value = average_precision_score((table["esm_consistent"] == "true").to_numpy(), np.abs(x))
            rows.append({"model": model, "value": float(value), "n": len(x)})
        return pl.DataFrame(rows), {}

    return Bench(keys, evaluate)


BENCHES: dict[str, Callable[[], Bench]] = {
    "opensplice": bench_opensplice, **{d: functools.partial(bench_release, d)
                                       for d in ("vexseq", "mfass", "mapsy", "fas")}}


@functools.cache
def refalt_table(dataset: str) -> pl.DataFrame:
    """Release: ``data/predictions/<dataset>.refalt.tsv.gz`` (``key`` + the 40 REF / ALT columns)."""

    path = DATA / "predictions" / f"{dataset}.refalt.tsv.gz"
    head = pl.read_csv(path, separator="\t", n_rows=0).columns
    table = pl.read_csv(path, separator="\t", schema_overrides={
        head[0]: pl.String, **{c: pl.Float64 for c in head[1:]}})
    if dataset == "fas":  # keyed by the release id; the FAS variant set by variant_id
        ids = pl.read_csv(DATA / "predictions/fas.tsv.gz", separator="\t", columns=["id", "variant_id"],
                          infer_schema=False)
        table = ids.join(table, on="id", how="left", validate="1:1", maintain_order="left").drop("id")
    LOGGER.info("REF / ALT of %s: %s rows from %s", dataset, f"{table.height:,}", path)
    return table.rename({table.columns[0]: "key"})


def load_refalt(dataset: str, model: str, keys: pl.DataFrame) -> pl.DataFrame:
    """Release ``load_sites``: member-mean donor / acceptor REF and ALT of every evaluated variant.

    Parameters
    ----------
    dataset
        ST1 benchmark.
    model
        Model id (``sources.MODELS``; column prefix :data:`RELEASE_ARM`).
    keys
        ``key`` of the evaluated variants (full coverage asserted; extra rows dropped).

    Returns
    -------
    pl.DataFrame
        key, donor_ref, donor_alt, acceptor_ref, acceptor_alt (one row per ``keys`` row).
    """

    cols = [f"{RELEASE_ARM[model]}.{c}" for c in SITE_COLS]
    sites = refalt_table(dataset).select("key", *cols).rename(dict(zip(cols, SITE_COLS)))
    out = keys.join(sites, on="key", how="left", validate="1:1", maintain_order="left")
    n_missing = out["donor_ref"].null_count()
    assert n_missing == 0, f"{n_missing} of {keys.height} variants have no REF / ALT"
    assert out.select(pl.all().exclude("key").is_between(0, 1).all()).row(0) \
        == (True,) * len(SITE_COLS), "probabilities outside [0, 1]"
    return out


def variant_score(sites: pl.DataFrame, space: str, eps: float) -> pl.Series:
    """Inclusion-oriented variant score summed over the two annotated sites.

    Parameters
    ----------
    sites
        ``load_sites`` table (``{donor,acceptor}_{ref,alt}``).
    space
        ``prob``: Σ (ALT − REF); ``logit``: Σ logit(ALT) − logit(REF) after clipping to
        [eps, 1 − eps].
    eps
        Clip bound of the logit (ignored for ``prob``).

    Returns
    -------
    pl.Series
        ``score``, one value per row of ``sites``.
    """

    def logit(col: str) -> pl.Expr:
        p = pl.col(col).clip(eps, 1 - eps)
        return (p / (1 - p)).log()

    if space == "prob":
        terms = [pl.col(f"{s}_alt") - pl.col(f"{s}_ref") for s in SITES]
    else:
        terms = [logit(f"{s}_alt") - logit(f"{s}_ref") for s in SITES]
    return sites.select(pl.sum_horizontal(terms).alias("score"))["score"]


def saturation(dataset: str, sites: dict[str, pl.DataFrame], eps: float) -> pl.DataFrame:
    """Per model and site, over the evaluated variants: member-mean REF summary + clipped share."""

    def clipped(x: pl.Series) -> float:  # % outside [eps, 1 − eps]; NaN for prob (eps NaN)
        return 100 * float(((x < eps) | (x > 1 - eps)).mean()) if eps == eps else np.nan

    rows = []
    for model, frame in sites.items():
        for s in SITES:
            ref, alt = frame[f"{s}_ref"], frame[f"{s}_alt"]
            rows.append({"dataset": dataset, "model": model, "site": s, "n": frame.height,
                         "median_ref": ref.median(), "mean_ref": ref.mean(),
                         "pct_ref_gt_0.99": 100 * float((ref > 0.99).mean()),
                         "pct_ref_gt_0.9": 100 * float((ref > 0.9).mean()),
                         "pct_ref_lt_0.01": 100 * float((ref < 0.01).mean()),
                         "pct_ref_clipped": clipped(ref), "pct_alt_clipped": clipped(alt)})
    return pl.DataFrame(rows)


def heatmap_rows(dataset: str, st1: pl.DataFrame) -> pl.DataFrame:
    """ST1-schema rows (backbone, dataset, metric, n, base, lncrna, pct_change); arms may be null."""

    metric, n_st1 = METRIC_N[dataset]  # release: ST1's heatmap.csv values
    value = dict(st1.select("model", "value").iter_rows())
    assert (st1["n"] == n_st1).all(), (st1, n_st1)
    rows = [{"backbone": bb, "dataset": dataset, "metric": metric, "n": n_st1,
             "base": value.get(base), "lncrna": value.get(lnc)}
            for bb, (base, lnc) in FT_PAIRS.items() if base in value or lnc in value]
    return (pl.DataFrame(rows, schema={"backbone": pl.String, "dataset": pl.String,
                                       "metric": pl.String, "n": pl.Int64, "base": pl.Float64,
                                       "lncrna": pl.Float64})
            .with_columns((100 * (pl.col("lncrna") - pl.col("base")) / pl.col("base"))
                          .alias("pct_change")))


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(DATASETS),
                        help="ST1 benchmark (one per run)")
    parser.add_argument("--space", required=True, choices=["prob", "logit"],
                        help="prob: Σ (ALT − REF), the ST1 score; logit: Σ logit ALT − logit REF")
    parser.add_argument("--eps", type=float, default=1e-4,
                        help="logit clip bound [eps, 1 − eps] (default 1e-4; ignored for prob)")
    parser.add_argument("--data-dir", default=str(ROOT / "data"),
                        help="release data/ folder: predictions/<dataset>{,.refalt}.tsv.gz "
                             "(default: %(default)s)")
    parser.add_argument("--out-root", default=str(ROOT / "runs/supp_logit_scale"),
                        help="output root; the run writes <out-root>/<space>[.eps<ε>]/ "
                             "(default: %(default)s)")
    args = parser.parse_args()
    global DATA
    DATA = Path(os.path.expandvars(os.path.expanduser(args.data_dir)))
    prob = args.space == "prob"
    eps = float("nan") if prob else args.eps
    tag = "prob" if prob else f"logit.eps{args.eps:.0e}"
    out_dir = Path(os.path.expandvars(os.path.expanduser(args.out_root))) / tag
    outputs = {"heatmap": out_dir / "heatmap" / f"{args.dataset}.csv",
               "saturation": out_dir / "saturation" / f"{args.dataset}.tsv",
               **({p: out_dir / "opensplice" / f"{p}.metrics.tsv" for p in OS_PANELS}
                  if args.dataset == "opensplice" else {})}
    for path in outputs.values():  # a failed run never leaves a stale table to stack
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
    log = out_dir / f"compute.{args.dataset}.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s, host: %s", os.getcwd(), socket.gethostname())
    LOGGER.info("log: %s", log)
    LOGGER.info("dataset %s, space %s, eps %g, data %s", args.dataset, args.space, eps, DATA)
    style = import_file("ft_pairs_style", FIG_MVM / "style.py")
    assert style.FT_PAIRS == FT_PAIRS, "sources.FT_PAIRS != fig2_mfass_vexseq_mapsy style.FT_PAIRS"

    bench = BENCHES[args.dataset]()
    LOGGER.info("%s: %s evaluated variants", args.dataset, f"{bench.keys.height:,}")
    fails: list[str] = []
    sites: dict[str, pl.DataFrame] = {}
    for model in MODELS:
        t1 = time.time()
        LOGGER.info("%s (release %s):", model, RELEASE_ARM[model])
        sites[model] = load_refalt(args.dataset, model, bench.keys)
        LOGGER.info("  %s loaded in %.1fs", model, time.time() - t1)

    scores: dict[str, pl.DataFrame] = {}
    for model, frame in sites.items():
        s = variant_score(frame, args.space, args.eps)
        n_bad = int((~s.is_finite()).sum())
        if n_bad:
            fails.append(f"{model}: {n_bad} non-finite scores")
        LOGGER.info("%s %s score: %s", model, args.space,
                    {k: round(v, 5) for k, v in s.describe().rows() if isinstance(v, float)})
        scores[model] = frame.select("key").with_columns(s.alias("score"))
    sat = saturation(args.dataset, sites, eps)
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, float_precision=3):
        LOGGER.info("saturation (member-mean REF over the evaluated variants):\n%s", sat)

    st1, tables = bench.evaluate(scores)
    if fails:
        for f in fails:
            LOGGER.error("CHECK FAILED: %s", f)
        sys.exit(1)
    LOGGER.info("all checks passed (finite scores)")

    heat = heatmap_rows(args.dataset, st1)
    heat.write_csv(outputs["heatmap"])
    sat.write_csv(outputs["saturation"], separator="\t")
    for panel, table in tables.items():
        table.write_csv(outputs[panel], separator="\t")
    with pl.Config(tbl_rows=20, tbl_width_chars=200, float_precision=4):
        LOGGER.info("%s heatmap rows (%s):\n%s", args.dataset, tag, heat)
    LOGGER.info("wrote %s", [str(p) for p in outputs.values() if p.exists()])
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
