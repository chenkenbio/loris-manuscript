#!/usr/bin/env python3
"""COMPUTE: score-vs-measurement correlations, Vex-seq / MFASS (ΔΨ) or MaPSy (allelic ratio).

A check beside the Fig. 2c auPRC panels; the Vex-seq pooled ``snv+del`` ρ is plotted by
``panel_vexseq_rho_bars.py`` / ``panel_vexseq_scatter.py`` and the extended
``panel_ft_pairs_{bars,scatter}.py`` (``run_all.sh`` runs ``--dataset vexseq``; the other
datasets are run by hand). For every model of ``style.ALL_MODELS`` (Vex-seq / MFASS:
``MODELS`` + the base vs lncRNA-FT pairs of ``style.FT_PAIRS``) or ``style.MODELS`` (MaPSy)
it computes the pooled Pearson r, the
pooled Spearman ρ and the median per-exon Spearman ρ (exons with >= ``MIN_EXON_N``
variants) of the inclusion-oriented score against the measured effect, on the same rows as
the auPRC panels.

* Vex-seq / MFASS (``--dataset vexseq | mfass``): target = measured ΔΨ (pp), every panel of
  ``style.ROWS`` (class x region). ρ and per-exon ρ come from ``calculate_metrics`` of the
  analysis repo's ``compute_group_metrics.py``, as in ``compute_pr.py``; variants, scores
  and orientation from ``compute_pr.load_variants`` / ``load_scores`` / ``orient_scores``.
  Vex-seq also gets the SNVs / MNVs and deletions pooled (class ``snv+del``, 2,046 variants),
  per-exon ρ on the shared hg19 exon key (every deletion exon is an SNV exon), for every
  region of ``style.REGIONS`` (deletion regions: ``partition_expr("del_len")``).
* MaPSy (``--dataset mapsy_train | mapsy_test``): targets = ``log2_vivo_ratio`` and
  ``log2_vitro_ratio`` (finite rows only), via ``pearson_cols`` / ``spearman_cols`` /
  ``per_exon_rho`` of the repo's ``eval_mapsy.py``; rows = ``compute_mapsy.load_variants``
  (the 11 far test rows dropped, as in the repo eval).
* ``--with-jointbase`` (opt-in, as in ``compute_pr.py``): + joint-base (``style.JOINTBASE``,
  csp038), scores from ``compute_pr.JOINTBASE_SCORES`` (MaPSy: ``compute_mapsy``'s); needs an
  ``--outdir`` other than this folder's ``data/compute``. Its points go to ``<ds>.points.tsv``.
* ``--with-lncbase`` (opt-in, the same way): + lncRNA-only (``style.LNCBASE``, csp040), scores
  from ``compute_pr.LNCBASE_SCORES`` (MaPSy: ``compute_mapsy``'s).
* Full sets (csp043, ``--dataset vexseq_full | mfass_full``): every variant
  (``compute_pr.load_full_variants`` / ``load_scores``), region ``all`` only: each class
  (Vex-seq: ``snv``, ``del``, ``ins``) and the classes pooled (``compute_pr.FULL_CLASS``:
  ``snv+del+ins``, 2,055 variants). Check: restricted to the base set's variants (Vex-seq: the
  2,046 SNVs / MNVs + deletions), the pooled values equal the base set's ``<ds>.corr.tsv``
  (``snv+del``; MFASS: ``snv``) exactly, where that table exists (this folder's
  ``data/compute``; joint-base / lncRNA-only rows: ``--outdir``'s). Points as Vex-seq's, without
  ``region``.

Checks: the SpliceAI / Pangolin SNV "all" ρ and per-exon ρ equal ``model_performance_master.tsv``;
the MaPSy r, ρ and per-exon ρ (and n, n exons) of the 4 models with existing scores equal
``mapsy_benchmark/eval/metrics.tsv``.

Writes ``<outdir>/<ds>.corr.tsv`` (dataset, class, region, target, model, n, n_exons, pearson,
spearman, median_exon_spearman) and a timestamped log beside it. Vex-seq also writes the
pooled points ``<ds>.points.tsv`` (variant_key, class, exon_key, region, delta_psi_pct, sdv,
model, inclusion), every model but SpliceAI2 (the 4 FT_PAIRS-only models last); SpliceAI2's go to
``<ds>.points.spliceai2.tsv`` (internal licence: git-ignored, never committed).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_mapsy  # noqa: E402
import compute_pr  # noqa: E402
from style import ALL_MODELS, HERE, JOINTBASE, LNCBASE, MODELS, REGIONS, ROWS  # noqa: E402

LOGGER = logging.getLogger("compute_corr")
MIN_EXON_N = 5  # = compute_pr's calculate_metrics call and eval_mapsy.py --min-exon-n
TARGETS: dict[str, str] = {"vivo": "log2_vivo_ratio", "vitro": "log2_vitro_ratio"}
METRICS = ["pearson", "spearman", "median_exon_spearman"]
POINT_COLS = ["variant_key", "class", "exon_key", "region", "delta_psi_pct", "sdv", "model",
              "inclusion"]
FULL_POINT_COLS = [c for c in POINT_COLS if c != "region"]  # full sets: pooled only
BASE_CLASS: dict[str, str] = {"vexseq": "snv+del", "mfass": "snv"}  # the base set's pooled class


def corr_values(frame: pl.DataFrame, mod: ModuleType) -> dict[str, object]:
    """n, n exons, r, ρ and per-exon ρ of one panel (oriented ``inclusion`` / ``loss``)."""

    inclusion, delta = frame["inclusion"].to_numpy(), frame["delta_psi_pct"].to_numpy()
    res = mod.calculate_metrics(inclusion, frame["loss"].to_numpy(), delta,
                                frame["sdv"].to_numpy(), frame["exon_key"].to_numpy(),
                                MIN_EXON_N, 1)
    return {"n": frame.height, "n_exons": res.n_exons_metric["median_exon_spearman"],
            "pearson": float(np.corrcoef(inclusion, delta)[0, 1]),
            "spearman": res.values["pooled_spearman"],
            "median_exon_spearman": res.values["median_exon_spearman"]}


def corr_pr(ds: str, mod: ModuleType, models: tuple[str, ...] | None = None
            ) -> tuple[list[dict[str, object]], pl.DataFrame | None]:
    """Vex-seq / MFASS: correlations with measured ΔΨ, every ``ROWS`` panel of ``ds``.

    With more than one variant class (Vex-seq SNVs / MNVs + deletions), also the classes
    pooled (class ``snv+del``, every region of ``REGIONS``), on the shared hg19 exon key.
    ``models`` defaults to ``ALL_MODELS``.

    Returns
    -------
    tuple
        The correlation rows and, for a pooled dataset, the pooled points (``POINT_COLS``,
        every model; ``class`` = each variant's own class), else None.
    """

    models = ALL_MODELS if models is None else models
    rows: list[dict[str, object]] = []
    pooled: dict[str, list[pl.DataFrame]] = {model: [] for model in models}
    for row_ds, vclass, _, regions in ROWS:
        if row_ds != ds:
            continue
        variants = compute_pr.load_variants(ds, vclass)
        for model in models:
            scores, direction, source = compute_pr.load_scores(ds, vclass, model)
            points = variants.join(scores, on="variant_key", how="left", validate="1:1")
            missing = points["score"].null_count() + points["score"].is_nan().sum()
            assert missing == 0, f"{model}: {missing} variants have no score"
            LOGGER.info("%s %s / %s: %s (%s)", ds, vclass, model, direction, source)
            inclusion, loss = mod.orient_scores(points["score"].to_numpy(), direction)
            points = points.with_columns(pl.Series("inclusion", inclusion),
                                         pl.Series("loss", loss), pl.lit(vclass).alias("class"))
            pooled[model].append(points)
            for region in regions:
                frame = points if region == "all" else points.filter(pl.col("region") == region)
                rows.append({"dataset": ds, "class": vclass, "region": region,
                             "target": "delta_psi", "model": model, **corr_values(frame, mod)})
    pooled_points: list[pl.DataFrame] = []
    for model, frames in pooled.items():
        if len(frames) < 2:
            continue
        frame = pl.concat(frames)
        pooled_points.append(frame.with_columns(pl.lit(model).alias("model")))
        assert frame["variant_key"].is_unique().all(), model
        LOGGER.info("%s snv+del / %s: %d variants, %d exons", ds, model, frame.height,
                    frame["exon_key"].n_unique())
        for region in REGIONS:
            sub = frame if region == "all" else frame.filter(pl.col("region") == region)
            rows.append({"dataset": ds, "class": "snv+del", "region": region,
                         "target": "delta_psi", "model": model, **corr_values(sub, mod)})
    return rows, (pl.concat(pooled_points).select(POINT_COLS) if pooled_points else None)


def corr_full(ds: str, mod: ModuleType, models: tuple[str, ...], outdir: Path
              ) -> tuple[list[dict[str, object]], pl.DataFrame]:
    """Full set (csp043): correlations with ΔΨ per class and pooled, region ``all``.

    Also checks the pooled values restricted to the base set against its ``corr.tsv``.

    Returns
    -------
    tuple
        The correlation rows and the pooled points (``FULL_POINT_COLS``, every model).
    """

    base, _ = compute_pr.FULL_SETS[ds]
    pooled = compute_pr.FULL_CLASS[ds]
    variants = compute_pr.load_full_variants(ds)
    classes = variants["class"].unique(maintain_order=True).to_list()
    new = compute_pr.full_new(base).select("variant_key")
    rows: list[dict[str, object]] = []
    points: list[pl.DataFrame] = []
    n_checked = 0
    for model in models:
        scores, direction, source = compute_pr.load_scores(ds, pooled, model)
        frame = variants.join(scores, on="variant_key", how="left", validate="1:1")
        missing = frame["score"].null_count() + frame["score"].is_nan().sum()
        assert missing == 0, f"{model}: {missing} variants have no score"
        LOGGER.info("%s / %s: %s (%s)", ds, model, direction, source)
        inclusion, loss = mod.orient_scores(frame["score"].to_numpy(), direction)
        frame = frame.with_columns(pl.Series("inclusion", inclusion), pl.Series("loss", loss))
        points.append(frame.with_columns(pl.lit(model).alias("model")))
        groups = [(pooled, frame)]
        if len(classes) > 1:
            groups += [(c, frame.filter(pl.col("class") == c)) for c in classes]
        for vclass, sub in groups:
            rows.append({"dataset": ds, "class": vclass, "region": "all", "target": "delta_psi",
                         "model": model, **corr_values(sub, mod)})
        src = outdir if model in (JOINTBASE, LNCBASE) else compute_pr.BASE_COMPUTE
        ref_path = src / f"{base}.corr.tsv"
        if ref_path.exists():  # the base set restricted: == its pooled row, exactly
            ref = pl.read_csv(ref_path, separator="\t").filter(
                (pl.col("class") == BASE_CLASS[base]) & (pl.col("region") == "all")
                & (pl.col("model") == model))
            assert ref.height == 1, (ref_path, model, ref.height)
            mine = corr_values(frame.join(new, on="variant_key", how="anti"), mod)
            for key, value in mine.items():
                assert value == ref[key].item(), (ds, model, key, value, ref[key].item())
            n_checked += 1
    LOGGER.info("check: %s restricted to the %s variants == %s.corr.tsv (%s, all), exactly "
                "(n, n_exons, r, ρ, per-exon ρ), %d / %d models", ds, base, base,
                BASE_CLASS[base], n_checked, len(models))
    return rows, pl.concat(points).select(FULL_POINT_COLS)


def corr_mapsy(split: str, mod: ModuleType,
               models: tuple[str, ...] | None = None) -> list[dict[str, object]]:
    """MaPSy: correlations with the in vivo / in vitro log2 allelic ratio, one CAGI5 split.

    ``models`` defaults to ``MODELS``.
    """

    keys = compute_mapsy.load_variants(split).select("variant_key")
    raw = pl.read_csv(compute_mapsy.MAPSY, separator="\t", infer_schema_length=10_000,
                      columns=["variant_key", "exon_key", *TARGETS.values()])
    table = keys.join(raw, on="variant_key", how="left", validate="1:1")
    rows: list[dict[str, object]] = []
    for model in MODELS if models is None else models:
        scores, source = compute_mapsy.load_scores(model)
        points = table.join(scores, on="variant_key", how="left", validate="1:1")
        missing = points["score"].null_count() + points["score"].is_nan().sum()
        assert missing == 0, f"{model}: {missing} variants have no score"
        LOGGER.info("mapsy_%s / %s (%s)", split, model, source)
        for target, col in TARGETS.items():
            d = points.filter(pl.col(col).is_finite()).with_row_index()
            y = d[col].to_numpy().astype(np.float64)
            s = d["score"].to_numpy().astype(np.float64)[:, None]
            groups = [np.asarray(g) for g in d.group_by("exon_key").agg("index")["index"]
                      if len(g) >= MIN_EXON_N]
            # test: ~1 variant per exon, so no exon qualifies -> NaN (as the repo eval)
            per_exon = (float(np.nanmedian(mod.per_exon_rho(y, s, groups)[:, 0]))
                        if groups else float("nan"))
            rows.append({"dataset": f"mapsy_{split}", "class": "snv", "region": "all",
                         "target": target, "model": model, "n": d.height,
                         "n_exons": len(groups),
                         "pearson": float(mod.pearson_cols(y, s)[0]),
                         "spearman": float(mod.spearman_cols(y, s)[0]),
                         "median_exon_spearman": per_exon})
    return rows


def check_pr(corr: pl.DataFrame, ds: str) -> None:
    """SpliceAI / Pangolin SNV "all" ρ and per-exon ρ equal ``REF_MASTER``."""

    ref = (pl.read_csv(compute_pr.REF_MASTER, separator="\t", infer_schema_length=0)
           .filter((pl.col("task") == "mpra") & (pl.col("dataset") == ds)
                   & (pl.col("stratum") == "all")
                   & pl.col("metric").is_in(["pooled_spearman", "median_exon_spearman"]))
           .select(pl.concat_str("family", "arm", "member", separator=".").alias("model"),
                   pl.col("metric").replace({"pooled_spearman": "spearman"}),
                   pl.col("value").cast(pl.Float64).alias("ref")).unique())
    mine = (corr.filter((pl.col("class") == "snv") & (pl.col("region") == "all"))
            .unpivot(["spearman", "median_exon_spearman"], index="model", variable_name="metric"))
    j = mine.join(ref, on=["model", "metric"], how="inner", validate="1:1")
    n_expected = 2 * sum(m.startswith(("spliceai.", "pangolin")) for m in ALL_MODELS)
    assert j.height == n_expected, (j.height, n_expected)
    d = float((j["value"] - j["ref"]).abs().max())  # type: ignore[arg-type]
    LOGGER.info("check vs %s: %d (model, metric) values, max |Δ| = %.2e", compute_pr.REF_MASTER,
                j.height, d)
    compute_pr.check_ref(d < 1e-9, d)


def check_mapsy(corr: pl.DataFrame, split: str) -> None:
    """r, ρ and per-exon ρ (with n, n exons) of the 4 existing MaPSy models == ``metrics.tsv``."""

    handle = {h: m for m, h in compute_mapsy.PREDS.items()}
    ref = (pl.read_csv(compute_mapsy.REF_METRICS, separator="\t")
           .filter((pl.col("set") == split) & pl.col("assay").is_in(list(TARGETS))
                   & (pl.col("score_col") == "score")
                   & pl.col("model").is_in(list(handle)))
           .select(pl.col("assay").alias("target"),
                   pl.col("model").replace(handle),
                   pl.col("metric").replace({"per_exon_spearman": "median_exon_spearman"}),
                   pl.col("value").alias("ref"), pl.col("n").alias("ref_n"),
                   pl.col("n_exons").alias("ref_n_exons")))
    mine = corr.unpivot(METRICS, index=["target", "model", "n", "n_exons"],
                        variable_name="metric")
    j = mine.join(ref, on=["target", "model", "metric"], how="inner", validate="1:1")
    assert j.height == len(compute_mapsy.PREDS) * len(TARGETS) * len(METRICS), j.height
    assert (j["n"] == j["ref_n"]).all(), j.filter(pl.col("n") != pl.col("ref_n"))
    per_exon = j.filter(pl.col("metric") == "median_exon_spearman")
    assert (per_exon["n_exons"] == per_exon["ref_n_exons"]).all(), per_exon
    assert (j["value"].is_nan() == j["ref"].is_nan()).all(), j  # NaN only where the repo has it
    j = j.filter(~pl.col("ref").is_nan())
    d = float((j["value"] - j["ref"]).abs().max())  # type: ignore[arg-type]
    LOGGER.info("check vs %s: %d (target, model, metric) values, n + n exons equal, "
                "max |Δ| = %.2e", compute_mapsy.REF_METRICS, j.height, d)
    compute_pr.check_ref(d < 1e-9, d)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True,
                        choices=["mfass", "vexseq", "mapsy_train", "mapsy_test",
                                 *compute_pr.FULL_SETS],
                        help="vexseq / mfass: vs ΔΨ; mapsy_<split>: vs log2 allelic ratio; "
                             "vexseq_full / mfass_full: every variant, pooled (csp043)")
    parser.add_argument("--outdir", default=None,
                        help="output dir for <ds>.corr.tsv and the log (default data/compute; "
                             "--exact: data/compute.exact)")
    parser.add_argument("--with-jointbase", action="store_true",
                        help=f"also {JOINTBASE} (csp038; opt-in, needs another --outdir)")
    parser.add_argument("--with-lncbase", action="store_true",
                        help=f"also {LNCBASE} (csp040; opt-in, needs another --outdir)")
    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                        help="csp052 exact-site readout (compute_pr.use_exact(): "
                             "../exact_inputs.py twins); default --outdir data/compute.exact")
    args = parser.parse_args()
    if args.exact and (args.with_jointbase or args.with_lncbase):
        parser.error("--exact: no exact scores for joint-base / lncRNA-only")
    outdir = Path(os.path.expandvars(os.path.expanduser(
        args.outdir or str(HERE / "data" / ("compute.exact" if args.exact else "compute")))))
    base = MODELS if args.dataset.startswith("mapsy_") else ALL_MODELS
    models = compute_pr.with_jointbase(base, args.with_jointbase, outdir, parser)
    models = compute_pr.with_lncbase(models, args.with_lncbase, outdir, parser)
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.dataset}.corr.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("log: %s", log)
    if args.exact:  # before any input is read (no joint-base / lncRNA-only: models = the set)
        compute_pr.use_exact(compute_mapsy, sys.modules[__name__])
        models = MODELS if args.dataset.startswith("mapsy_") else ALL_MODELS

    if args.dataset.startswith("mapsy_"):
        split = args.dataset.removeprefix("mapsy_")
        mod = compute_pr.import_script("eval_mapsy", compute_mapsy.EVAL_SCRIPT)
        corr = pl.DataFrame(corr_mapsy(split, mod, models))
        check_mapsy(corr, split)
    else:
        mod = compute_pr.import_script("compute_group_metrics", compute_pr.METRICS_SCRIPT)
        full = args.dataset in compute_pr.FULL_SETS
        if full:
            rows, points = corr_full(args.dataset, mod, models, outdir)
        else:
            rows, points = corr_pr(args.dataset, mod, models)
        corr = pl.DataFrame(rows)
        if not full:
            check_pr(corr, args.dataset)
        if points is not None:  # SpliceAI2: internal licence, its own git-ignored file
            is_sa2 = pl.col("model") == compute_pr.SPLICEAI2
            main_pts, sa2_pts = points.filter(~is_sa2), points.filter(is_sa2)
            assert not main_pts["model"].str.starts_with("spliceai2").any()
            assert sa2_pts["model"].unique().to_list() == [compute_pr.SPLICEAI2], sa2_pts
            assert sa2_pts.height == (2_055 if full else 2_046), sa2_pts.height
            for suffix, frame in (("", main_pts), (".spliceai2", sa2_pts)):
                out = outdir / f"{args.dataset}.points{suffix}.tsv"
                frame.write_csv(out, separator="\t")
                LOGGER.info("wrote %s (%d rows, %d models)", out, frame.height,
                            frame["model"].n_unique())
    LOGGER.info("metrics from %s", mod.__file__)

    out = outdir / f"{args.dataset}.corr.tsv"
    corr.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d rows)", out, corr.height)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        for metric in METRICS:
            LOGGER.info("%s:\n%s", metric, corr.pivot(
                on="model", index=["class", "region", "target", "n"], values=metric))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
