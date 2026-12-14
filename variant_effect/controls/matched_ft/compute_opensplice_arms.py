#!/usr/bin/env python3
"""csp055: OpenSplice ``pooled`` metrics of the 4 SpliceAI training arms at the exact site.

``fig2_opensplice_performance/compute_performance.py --exact`` refuses joint-base and drops
the mRNA-FT arm (no exact scores until csp055). Rather than relaxing its guards, this wrapper
imports it read-only and runs its own steps (``load_variants`` -> ``add_groups`` ->
``compute``, then ``main``'s checks and row order) for the 4 arms only, with two in-memory
changes:

* ``exact_inputs.swap`` of the same constants as its ``--exact`` (exact PRED / LAB_TSV,
  GNAO1_e2-fixed table and labels);
* ``LAB_TSV`` + ``spliceai.mrna.ens`` / ``jointbase.ens`` -> csp055's 590,104-row exact
  caches (``build_opensplice_exact.py``: member means of the csp052-replay scores).

``--check-pm3`` runs the same steps on the ±3 inputs (mRNA-FT from PRED, joint-base from its
stored LAB_TSV) and asserts the result equals ``extended_fig_joint_base/data/compute/
opensplice/pooled.metrics.tsv`` (the ``--with-jointbase`` run) for all 4 arms: the wrapper
reproduces the script. Writes nothing.

Default: writes ``data/compute.exact/opensplice/pooled.metrics.tsv`` (+ log) and asserts its
SpliceAI / LORIS rows equal ``fig2_opensplice_performance/data/compute.exact/
pooled.metrics.tsv``.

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

import polars as pl

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent  # data (the manuscript's figures folder)
METRICS = Path(__file__).resolve().parents[2] / "metrics"  # release copy: code from variant_effect/metrics
sys.path.insert(0, str(METRICS / "fig2_opensplice_performance"))
sys.path.insert(0, str(METRICS))
import compute_performance as cperf  # noqa: E402  (read-only)
import exact_inputs  # noqa: E402  (read-only)

LOGGER = logging.getLogger("compute_opensplice_arms")
PANEL = "pooled"
MODELS4 = ("spliceai.base.ens", "spliceai.mrna.ens", "jointbase.ens", "spliceai.lncrna.ens")
LAB_EXACT = {m: HERE / "data/scores/opensplice_exact/lab" / f"{m}.tsv"
             for m in ("spliceai.mrna.ens", "jointbase.ens")}
OUTDIR = HERE / "data/compute.exact/opensplice"
REF_PM3 = FIGS / "extended_fig_joint_base/data/compute/opensplice/pooled.metrics.tsv"
REF_EXACT = FIGS / "fig2_opensplice_performance/data/compute.exact/pooled.metrics.tsv"
KEY = ["region", "group", "model", "metric"]


def run(min_exon_variants: int = 5, min_class_count: int = 20) -> pl.DataFrame:
    """``compute_performance.main``'s pooled steps for ``MODELS4`` (inputs as already set)."""
    grouped = cperf.add_groups(cperf.load_variants(PANEL), PANEL, min_exon_variants)
    metrics = cperf.compute(grouped, PANEL, MODELS4, min_exon_variants, min_class_count)
    n_models = metrics.group_by("region", "group").agg(pl.col("n").n_unique().alias("k"))
    assert (n_models["k"] == 1).all(), n_models
    n = {(r, g): k for r, g, k in metrics.select("region", "group", "n").unique().iter_rows()}
    expected = {("snv", "all"): cperf.N_SNV,
                **{("del", f"{k}nt"): v for k, v in cperf.N_DEL.items()},
                ("all", "all"): cperf.N_SNV + sum(cperf.N_DEL.values())}
    assert {k: n.get(k) for k in expected} == expected, n
    order = pl.DataFrame(cperf.PANEL_GROUPS[PANEL] + cperf.EXTRA_GROUPS.get(PANEL, ()),
                         schema=["region", "group"], orient="row").with_row_index("order")
    return (metrics.join(order, on=["region", "group"])
            .with_columns(pl.col("model").replace_strict(
                {m: i for i, m in enumerate(MODELS4)}, return_dtype=pl.Int64)
                .alias("model_order"))
            .sort("order", "model_order", "metric").drop("order", "model_order"))


def compare(metrics: pl.DataFrame, ref_path: Path, models: tuple[str, ...]) -> None:
    """Assert ``metrics`` rows of ``models`` equal ``ref_path``'s (every column, exactly)."""
    ref = pl.read_csv(ref_path, separator="\t").filter(pl.col("model").is_in(models))
    mine = metrics.filter(pl.col("model").is_in(models))
    assert mine.height == ref.height > 0, (mine.height, ref.height)
    j = mine.join(ref, on=KEY, how="inner", suffix="_ref")
    assert j.height == ref.height, (j.height, ref.height)
    for c in (c for c in mine.columns if c not in KEY):
        a, b = j[c], j[f"{c}_ref"]
        same = (a == b) | (a.is_null() & b.is_null()) | (a.is_nan() & b.is_nan()
                                                         if a.dtype.is_float() else False)
        assert same.all(), (c, j.filter(~same).select(*KEY, c, f"{c}_ref"))
    LOGGER.info("%s rows (%d) == %s, every column exactly", models, ref.height, ref_path)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check-pm3", action="store_true",
                   help="±3 inputs; assert == the --with-jointbase table; write nothing")
    p.add_argument("--outdir", default=str(OUTDIR))
    args = p.parse_args()
    outdir = Path(os.path.expanduser(args.outdir))
    logdir = outdir if not args.check_pm3 else HERE / "data/compute.exact/logs"
    logdir.mkdir(parents=True, exist_ok=True)
    tag = "check_pm3" if args.check_pm3 else PANEL
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(logdir / f"compute_opensplice_arms.{tag}."
                                      f"{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s  host: %s", os.getcwd(), socket.gethostname())

    if args.check_pm3:
        metrics = run()
        compare(metrics, REF_PM3, MODELS4)
    else:
        for m, path in LAB_EXACT.items():
            assert path.is_file(), f"{m}: run build_opensplice_exact.py first ({path})"
        exact_inputs.swap(cperf, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME", "STOP_GAIN",
                                  "SPLICEAI2_TSV"])
        cperf.LAB_TSV = {**cperf.LAB_TSV, **LAB_EXACT}  # a copy: exact_inputs' dict untouched
        LOGGER.info("exact inputs from %s; + %s", exact_inputs.EXACT_ROOT, LAB_EXACT)
        metrics = run()
        compare(metrics, REF_EXACT, ("spliceai.base.ens", "spliceai.lncrna.ens"))
        outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / f"{PANEL}.metrics.tsv"
        metrics.write_csv(out, separator="\t")
        LOGGER.info("wrote %s (%d rows)", out, metrics.height)
    with pl.Config(tbl_cols=-1, float_precision=4):
        LOGGER.info("pooled Spearman ρ:\n%s",
                    metrics.filter(pl.col("metric") == "pooled_spearman")
                    .pivot(on="model", index=["region", "group", "n"], values="value"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
