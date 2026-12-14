#!/usr/bin/env python3
"""csp055: exact-site R_del (1 nt / 3 nt exon-body deletions) of the 4 SpliceAI training arms.

``fig2_opensplice_performance/compute_del1v3_bias.py --exact`` fails for mRNA-FT and joint
training (no exact deletion scores before csp055). This wrapper imports it read-only and runs
its own steps (``deletion_set`` -> ``score_points`` -> ``bias_stats``) on the
``--region exonbody --keep-ties`` set (Fig. 1's exonic set, the ``.ties`` tables) for the
assay (``measured``) and the 4 arms, with in-memory changes only:

* ``exact_inputs.swap`` of the same constants as its ``--exact``;
* ``compute_performance.LAB_TSV`` + ``spliceai.mrna.ens`` / ``jointbase.ens`` -> csp055's exact
  caches (``build_opensplice_exact.py``).

``--check-pm3`` runs the same steps on the ±3 inputs and asserts every column equals the
stored ±3 tables (``fig2_opensplice_performance/data/compute_del1v3.ties/exonbody/`` for
measured / SpliceAI / mRNA-FT / LORIS, ``extended_fig_joint_base/data/compute/del1v3.ties/
exonbody/`` for joint training). Writes nothing.

Default: writes ``data/compute_del1v3.ties.exact/exonbody/<model>.{tsv,boot.tsv}`` (+ log) and
asserts measured / SpliceAI / LORIS equal ``fig2_opensplice_performance/data/
compute_del1v3.ties.exact/exonbody/`` (every column).

* ``--region exonbody_nostop`` (round 3, 2026-11-18): the same on the stop-gain-free exon-body
  deletions -> ``data/compute_del1v3.ties.exact/exonbody_nostop/`` (the references and
  ``--check-pm3`` tables of that region); ``bias_bars_arms_nostop.exact`` reads it.
* ``--outdir``: the output root (default ``data/compute_del1v3.ties.exact``; scratch tests).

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
OS_DIR = FIGS / "fig2_opensplice_performance"
METRICS = Path(__file__).resolve().parents[2] / "metrics"  # release copy: code from variant_effect/metrics and deletion_bias
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "deletion_bias"))
sys.path.insert(0, str(METRICS / "fig2_opensplice_performance"))
sys.path.insert(0, str(METRICS))
import compute_del1v3_bias as cdb  # noqa: E402  (read-only)
import compute_performance as cperf  # noqa: E402  (read-only)
import exact_inputs  # noqa: E402  (read-only)

LOGGER = logging.getLogger("compute_rdel_arms")
REGIONS = ("exonbody", "exonbody_nostop")
MODELS = ("measured", "spliceai.base.ens", "spliceai.mrna.ens", "jointbase.ens",
          "spliceai.lncrna.ens")
LAB_EXACT = {m: HERE / "data/scores/opensplice_exact/lab" / f"{m}.tsv"
             for m in ("spliceai.mrna.ens", "jointbase.ens")}
OUTDIR = HERE / "data/compute_del1v3.ties.exact"


def refs(region: str) -> tuple[dict[str, Path], dict[str, Path]]:
    """The ±3 (``--check-pm3``) and exact reference dirs of ``region``, by model."""
    pm3 = {m: OS_DIR / "data/compute_del1v3.ties" / region for m in MODELS} | {
        "jointbase.ens": FIGS / "extended_fig_joint_base/data/compute/del1v3.ties" / region}
    exact = {m: OS_DIR / "data/compute_del1v3.ties.exact" / region
             for m in ("measured", "spliceai.base.ens", "spliceai.lncrna.ens")}
    return pm3, exact


def run_model(pts: pl.DataFrame, model: str, mod: object,
              region: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``compute_del1v3_bias.main``'s per-model steps: one summary row + bootstrap rows."""
    if model == cdb.MEASURED:
        direction = None
        pts = pts.with_columns(pl.col("delta_psi_pct").abs().alias("y"))
    else:
        pts, direction = cdb.score_points(pts, model)
        pts = pts.with_columns(pl.col("score").abs().alias("y"))
    row, boot = cdb.bias_stats(pts, mod, direction, 5, cdb.N_BOOT, cdb.SEED)
    return pl.DataFrame([{"model": model, "region": region, **row}]), boot


def same(a: pl.DataFrame, path: Path) -> None:
    """Assert ``a`` (one row) equals the stored table at ``path``, every column."""
    b = pl.read_csv(path, separator="\t")
    assert a.columns == b.columns, (path, a.columns, b.columns)
    for c in a.columns:
        x, y = a[c][0], b[c][0]
        assert x == y or (isinstance(x, float) and abs(x - y) <= 1e-12 * max(1, abs(y))), \
            (path, c, x, y)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check-pm3", action="store_true",
                   help="±3 inputs; assert == the stored .ties tables; write nothing")
    p.add_argument("--region", choices=REGIONS, default=REGIONS[0],
                   help="exon-body deletion set (default exonbody; exonbody_nostop = the "
                        "stop-gain-free deletions)")
    p.add_argument("--outdir", default=OUTDIR,
                   help="output root, <outdir>/<region>/ (default %(default)s)")
    args = p.parse_args()
    outdir = Path(os.path.expanduser(str(args.outdir))) / args.region
    logdir = HERE / "data/compute.exact/logs" if args.check_pm3 else outdir
    logdir.mkdir(parents=True, exist_ok=True)
    tag = "check_pm3" if args.check_pm3 else "exact"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(logdir / f"compute_rdel_arms.{tag}."
                                      f"{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s  host: %s", os.getcwd(), socket.gethostname())
    if not args.check_pm3:
        for m, path in LAB_EXACT.items():
            assert path.is_file(), f"{m}: run build_opensplice_exact.py first ({path})"
        exact_inputs.swap(cperf, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME", "STOP_GAIN",
                                  "SPLICEAI2_TSV"])
        exact_inputs.swap(cdb, ["MPRA"])
        cperf.LAB_TSV = {**cperf.LAB_TSV, **LAB_EXACT}  # a copy: exact_inputs' dict untouched
        LOGGER.info("exact inputs from %s; + %s", exact_inputs.EXACT_ROOT, LAB_EXACT)

    mod = cdb.import_script("compute_group_metrics", cdb.METRICS_SCRIPT)
    pts = cdb.deletion_set("exonbody", no_stop=args.region.endswith("_nostop"), keep_ties=True)
    ref_pm3, ref_exact = refs(args.region)
    ref = ref_pm3 if args.check_pm3 else ref_exact
    rows = []
    for model in MODELS:
        row, boot = run_model(pts, model, mod, args.region)
        if model in ref:
            same(row, ref[model] / f"{model}.tsv")
            LOGGER.info("%s == %s (every column)", model, ref[model] / f"{model}.tsv")
        if not args.check_pm3:
            outdir.mkdir(parents=True, exist_ok=True)
            row.write_csv(outdir / f"{model}.tsv", separator="\t")
            boot.write_csv(outdir / f"{model}.boot.tsv", separator="\t")
        rows.append(row)
    with pl.Config(tbl_cols=-1, float_precision=4):
        LOGGER.info("R_del (%s):\n%s", tag, pl.concat(rows, how="diagonal_relaxed").select(
            "model", "R", "R_lo", "R_hi", "n_1nt", "n_3nt", "n_exon"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
