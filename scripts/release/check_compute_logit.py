#!/usr/bin/env python3
r"""Compute-code fidelity of ``variant_effect/metrics/supp_logit_scale/compute_logit.py`` (Supplementary Tables 4-5).

Reads the outputs of the release ``compute_logit.py`` (``--compute-dir`` = its ``--out-root``), run on the
release ``data/`` (``predictions/<dataset>{,.refalt}.tsv.gz``) for every dataset with ``--space prob`` and
``--space logit`` (ε = 1e-4), and compares them with the stored manuscript outputs
(``supp_logit_scale/data/{prob,logit.eps1e-04}/``):

* ``heatmap/<dataset>.csv``: base / LORIS value of each backbone (ST4 = ``logit.eps1e-04``; ``prob`` =
  the probability-scale table, a consistency check);
* ``opensplice/{pooled,pooled_class,region_class}.metrics.tsv``: every row (value + counts; NaN == NaN)
  and the ST5 plot data (``tables/data/supp_fig2b_pooled_class_lncrna_ft_all_dot.pooled_spearman.exact.logit/
  dots.csv``) against the run's panels;
* ``saturation/<dataset>.tsv``: every value per model and site.

Tolerance 1e-12 (same REF / ALT values, same metric definitions). Cells re-scored in the release
(``<rescored-dir>/<dataset>/<arm>.tsv.gz`` exists, as ``collect_refalt.py``) read other REF / ALT files
than the manuscript run: logged, not gated. Fidelity rows: ``<fidelity-dir>/compute_logit.tsv``.

Usage (base env)::

    python check_compute_logit.py --compute-dir runs/supp_logit_scale --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import polars as pl

from check_compute_controls import Rows
from collect_controls import write_fidelity
from collect_predictions import RENAME, ROOT
from release_io import MANUSCRIPT, expand, setup_logging

LOGGER = logging.getLogger("check_compute_logit")
LOGIT = MANUSCRIPT / "figures/supp_logit_scale"
CONFIGS = ("prob", "logit.eps1e-04")
DATASETS = ("opensplice", "vexseq", "fas", "mapsy", "mfass")
PANELS = ("pooled", "pooled_class", "region_class")
ST5 = LOGIT / "tables/data/supp_fig2b_pooled_class_lncrna_ft_all_dot.pooled_spearman.exact.logit/dots.csv"
FT_PAIRS = {"SpliceAI": ("spliceai.base.ens", "spliceai.lncrna.ens"),
            "Pangolin": ("pangolin.base.ens12", "pangolin.lncrna.ens12"),
            "AlphaGenome": ("ag.base.S16384", "ag.decFT.lr5e-4.S16384"),
            "SpliceBERT": ("splicebert.base.ens", "splicebert.lncrna.ens"),
            "SpliceTransformer": ("spt.base", "spt.fullFT.lr1e-4")}
COUNTS = ["n", "n_pos", "n_exons_total", "n_exons_metric", "n_eligible", "n_exons_eligible"]


def same(a: float | None, b: float | None) -> float:
    """|a − b|, 0 for NaN == NaN (or both null), inf for one-sided NaN / null."""
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    if math.isnan(a) or math.isnan(b):
        return 0.0 if math.isnan(a) and math.isnan(b) else math.inf
    return abs(a - b)


def main() -> None:
    """CLI entry point: compare, write the fidelity rows."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compute-dir", required=True, help="--out-root of the release compute_logit.py runs")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables (writes compute_logit.tsv)")
    p.add_argument("--rescored-dir", default=str(ROOT / "runs/score_variants"),
                   help="re-scored cells <dir>/<dataset>/<arm>.tsv.gz (default: %(default)s)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    comp, rescored_dir = expand(args.compute_dir), expand(args.rescored_dir)
    rescored = {(d, m) for d in DATASETS for m in RENAME if (rescored_dir / d / f"{RENAME[m]}.tsv.gz").exists()}
    LOGGER.info("re-scored cells (logged, not gated): %s", sorted(rescored))
    fid = Rows("supp_logit_scale", "compute_logit_")

    def put(check: str, arm: str, metric: str, n: int, ours: float, ref: float, source: Path, logged: bool) -> None:
        d = same(ours, ref)
        if d in (0.0, math.inf) and not (d == 0.0 and ours is not None and math.isfinite(ours)):
            fid.put(check, arm, f"{metric} |d| (NaN / null)", n, d, 0.0, source, logged)
        else:
            fid.put(check, arm, metric, n, ours, ref, source, logged)

    for cfg in CONFIGS:
        for ds in DATASETS:
            path = LOGIT / f"data/{cfg}/heatmap/{ds}.csv"
            ours, ref = pl.read_csv(comp / cfg / "heatmap" / f"{ds}.csv"), pl.read_csv(path)
            assert ours.select("backbone", "metric", "n").equals(ref.select("backbone", "metric", "n")), (cfg, ds)
            for o, r in zip(ours.iter_rows(named=True), ref.iter_rows(named=True)):
                for arm, model in zip(("base", "lncrna"), FT_PAIRS[o["backbone"]]):
                    put(f"heatmap.{cfg}", model, f"{ds} {o['metric']}", o["n"], o[arm], r[arm], path,
                        (ds, model) in rescored)
            path = LOGIT / f"data/{cfg}/saturation/{ds}.tsv"
            ours = pl.read_csv(comp / cfg / "saturation" / f"{ds}.tsv", separator="\t")
            ref = pl.read_csv(path, separator="\t")
            assert ours.select("model", "site", "n").equals(ref.select("model", "site", "n")), (cfg, ds)
            for o, r in zip(ours.iter_rows(named=True), ref.iter_rows(named=True)):
                for c in ours.columns[4:]:
                    put(f"saturation.{cfg}", o["model"], f"{ds} {o['site']} {c}", o["n"], o[c], r[c], path,
                        (ds, o["model"]) in rescored)
        for panel in PANELS:
            path = LOGIT / f"data/{cfg}/opensplice/{panel}.metrics.tsv"
            ours = pl.read_csv(comp / cfg / "opensplice" / f"{panel}.metrics.tsv", separator="\t")
            ref = pl.read_csv(path, separator="\t")
            key = ["region", "group", "model", "metric"]
            assert ours.select(key).equals(ref.select(key)) and ours.columns == ref.columns, (cfg, panel)
            for model in ref["model"].unique(maintain_order=True):
                o, r = ours.filter(pl.col("model") == model), ref.filter(pl.col("model") == model)
                dv = max(same(a, b) for a, b in zip(o["value"], r["value"]))
                dc = max(same(float(a), float(b)) for c in COUNTS for a, b in zip(o[c], r[c]))
                fid.put(f"opensplice.{cfg}", model, f"{panel} max |d value| ({r.height} rows)", r.height, dv, 0.0,
                        path, ("opensplice", model) in rescored)
                fid.put(f"opensplice.{cfg}", model, f"{panel} max |d counts|", r.height, dc, 0.0, path,
                        ("opensplice", model) in rescored)
    dots = pl.read_csv(ST5)
    panels = pl.concat([pl.read_csv(comp / "logit.eps1e-04/opensplice" / f"{p}.metrics.tsv", separator="\t")
                        .with_columns(pl.lit(p).alias("panel")) for p in PANELS])
    # the dots relabel region_class rows (region = snv / del); a row is identified by its group and counts
    on = ["panel", "model", "metric", "group", "n", "n_pos", "n_exons_metric", "n_eligible", "n_exons_eligible"]
    j = dots.join(panels.drop("region"), on=on, how="left", suffix="_ours", validate="1:1")
    assert j.height == dots.height and j["value_ours"].null_count() == 0, j.filter(pl.col("value_ours").is_null())
    for model in j["model"].unique(maintain_order=True):
        g = j.filter(pl.col("model") == model)
        fid.put("st5_dots", model, f"max |d value| ({g.height} dots)", g.height,
                max(same(a, b) for a, b in zip(g["value_ours"], g["value"])), 0.0, ST5,
                ("opensplice", model) in rescored)
    write_fidelity(fid, expand(args.fidelity_dir) / "compute_logit.tsv")
    LOGGER.info("check_compute_logit DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
