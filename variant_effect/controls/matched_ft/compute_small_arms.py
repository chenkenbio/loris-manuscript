#!/usr/bin/env python3
"""csp055: MFASS / Vex-seq / MaPSy headline metrics of the 4 SpliceAI arms at the exact site.

The three FT-pair heatmap metrics, for SpliceAI, SpliceAI(mRNA-FT), joint training and
SpliceAI-LORIS:

* MFASS full set (27,733 SNVs): AP for SDVs (``compute_pr``: ``mfass_full``, class snv);
* Vex-seq full set (2,055): pooled Spearman ρ vs ΔΨ (``compute_corr.corr_full``'s pooled row,
  class snv+del+ins);
* MaPSy CAGI5 train: AP for consistent ESMs (``compute_mapsy``, every class of the split).

``fig2_mfass_vexseq_mapsy``'s compute scripts refuse ``--exact`` with joint-base and drop
mRNA-FT (no exact scores before csp055). Rather than relaxing their guards, this wrapper
imports them read-only and calls their own functions (``load_full_variants``, ``load_scores``,
``compute``, ``corr_values``, ``load_variants``) for the 4 arms, with in-memory changes only:

* ``compute_pr.use_exact(compute_mapsy, compute_corr)``, exactly as their ``--exact``;
* the two arms registered in the scripts' own member-mean routes (``JOINTBASE_SCORES`` of
  ``compute_pr`` / ``compute_mapsy``) -> csp055 exact ensembles (``score_arms_small.sh``:
  ``data/scores/small_exact/{mfass,vexseq_snv,vexseq_del,mapsy}/preds/<arm>.tsv``), which
  ``load_scores`` checks before any other route, so no ±3 file can leak in;
* ``compute_pr.csp043_mean`` (the full sets' extra rows: MFASS's 91 GRCh37 SNVs, Vex-seq's
  insertions) -> the member mean of the arms' exact ``mfass_g37`` / ``vexseq_g2`` files, the
  same computation; other models go to the original.

``--check-pm3`` runs the same calls on the ±3 inputs (no swaps; joint-base from its stored
files, mRNA-FT from the stored parquets / csp043 members) and asserts all 4 arms equal
``extended_fig_joint_base/data/compute/`` (the ``--with-jointbase`` tables) exactly: the
wrapper reproduces the scripts. Writes nothing.

Default: writes ``data/compute.exact/{mfass_full.auprc,vexseq_full.corr,mapsy_train.auprc}.tsv``
(+ log) and asserts their SpliceAI / LORIS rows equal ``fig2_mfass_vexseq_mapsy/data/
compute.exact/``.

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
FIGS = HERE.parent
M = FIGS / "fig2_mfass_vexseq_mapsy"  # data (the manuscript's figure folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "metrics" / "fig2_mfass_vexseq_mapsy"))  # release copy: code from variant_effect/metrics
import compute_corr as cc  # noqa: E402  (read-only; imports compute_pr / compute_mapsy)
import compute_mapsy as cm  # noqa: E402
import compute_pr as cp  # noqa: E402

LOGGER = logging.getLogger("compute_small_arms")
MODELS4 = ("spliceai.base.ens", "spliceai.mrna.ens", "jointbase.ens", "spliceai.lncrna.ens")
SHARED = ("spliceai.base.ens", "spliceai.lncrna.ens")
SMALL = HERE / "data/scores/small_exact"
MEMBERS: dict[str, tuple[str, ...]] = {  # arm -> member stems (score_arms_small.sh)
    "spliceai.mrna.ens": tuple(f"spliceai.mrna.m{k}" for k in range(1, 6)),
    "jointbase.ens": ("joint-base.s0.ep09", "joint-base.s1.ep07", "joint-base.s2.ep11",
                      "joint-base.s3.ep07", "joint-base.s4.ep11"),
}
FULL_SRC = {"mfass": "mfass_g37", "vexseq": "vexseq_g2"}  # csp043 extra rows
TABLES = {"mfass_full": "mfass_full.auprc.tsv", "vexseq_full": "vexseq_full.corr.tsv",
          "mapsy_train": "mapsy_train.auprc.tsv"}
KEYS = {"mfass_full": ["dataset", "class", "region", "model"],
        "vexseq_full": ["dataset", "class", "region", "target", "model"],
        "mapsy_train": ["dataset", "class", "region", "model"]}
REF = {False: FIGS / "extended_fig_joint_base/data/compute", True: M / "data/compute.exact"}
OUTDIR = HERE / "data/compute.exact"


def register_exact() -> None:
    """Swap in the exact inputs (``use_exact``) + csp055's exact files of the two arms."""
    cp.use_exact(cm, cc)
    pr, mapsy = {}, {}
    for arm in MEMBERS:
        pr[(arm, "mfass", "snv")] = SMALL / "mfass/preds" / f"{arm}.tsv"
        pr[(arm, "vexseq", "snv")] = SMALL / "vexseq_snv/preds" / f"{arm}.tsv"
        pr[(arm, "vexseq", "del")] = SMALL / "vexseq_del/preds" / f"{arm}.tsv"
        mapsy[arm] = SMALL / "mapsy/preds" / f"{arm}.tsv"
    for path in (*pr.values(), *mapsy.values()):
        assert path.is_file(), f"run score_arms_small.sh first: {path}"
    cp.JOINTBASE_SCORES = {**cp.JOINTBASE_SCORES, **pr}
    cm.JOINTBASE_SCORES = {**cm.JOINTBASE_SCORES, **mapsy}
    original = cp.csp043_mean

    def csp043_mean(base: str, model: str) -> pl.DataFrame:
        """``compute_pr.csp043_mean`` with the two arms' exact member files."""
        if model not in MEMBERS:
            return original(base, model)
        keys = cp.full_new(base).select("variant_key")
        paths = [SMALL / FULL_SRC[base] / "preds" / f"{m}.tsv" for m in MEMBERS[model]]
        stacked = pl.concat([pl.read_csv(p, separator="\t", infer_schema_length=0)
                             .select(pl.first().alias("variant_key"),
                                     pl.col("score").cast(pl.Float64)) for p in paths])
        out = (stacked.join(keys, on="variant_key", how="semi").group_by("variant_key")
               .agg(pl.col("score").mean(), pl.len().alias("k")))
        assert out.height == keys.height and (out["k"] == len(paths)).all(), (model, base)
        return out.select("variant_key", "score")

    cp.csp043_mean = csp043_mean
    LOGGER.info("exact: use_exact + %s + csp043 extra rows from %s", pr | mapsy, FULL_SRC)


GATE_SETS = (("mfass", "snv"), ("vexseq", "snv"), ("vexseq", "del"), ("mapsy", None))
RHO_MIN = 0.98  # csp052 build_exact_small_caches.RHO_MIN


def arm_scores() -> dict[tuple[str, str | None, str], pl.DataFrame]:
    """The two arms' scores per gate set, through the scripts' own loaders (current inputs)."""
    out = {}
    for ds, cls in GATE_SETS:
        for arm in MEMBERS:
            out[(ds, cls, arm)] = (cm.load_scores(arm)[0] if ds == "mapsy"
                                   else cp.load_scores(ds, cls, arm)[0])
    return out


def gate(pm3: dict, exact: dict) -> pl.DataFrame:
    """Spearman ρ of each arm's exact vs ±3 scores per set (>= ``RHO_MIN``, same keys)."""
    rows = []
    for key, old in pm3.items():
        j = (exact[key].join(old, on="variant_key", how="inner", suffix="_pm3")
             .filter(pl.col("score").is_finite() & pl.col("score_pm3").is_finite()))
        rho = j.select(pl.corr("score", "score_pm3", method="spearman")).item()
        ok = rho >= RHO_MIN and j.height >= 0.99 * old.height
        rows.append({"dataset": key[0], "class": key[1] or "all", "model": key[2],
                     "n_exact": exact[key].height, "n_pm3": old.height, "n_joined": j.height,
                     "spearman_vs_pm3": rho, "pass": ok})
    return pl.DataFrame(rows)


def mfass_full(mod: object) -> pl.DataFrame:
    """MFASS full-set auPRC rows (``compute_pr.compute``, region all)."""
    ds = "mfass_full"
    variants = cp.load_full_variants(ds)
    rows, _ = cp.compute(variants, ds, cp.FULL_CLASS[ds], ("all",), mod, MODELS4)
    return pl.DataFrame(rows)


def vexseq_full(mod: object) -> pl.DataFrame:
    """Vex-seq full-set pooled correlation rows (``compute_corr.corr_full``'s pooled class)."""
    ds = "vexseq_full"
    pooled = cp.FULL_CLASS[ds]
    variants = cp.load_full_variants(ds)
    rows = []
    for model in MODELS4:
        scores, direction, source = cp.load_scores(ds, pooled, model)
        frame = variants.join(scores, on="variant_key", how="left", validate="1:1")
        assert frame["score"].null_count() + frame["score"].is_nan().sum() == 0, model
        inclusion, loss = mod.orient_scores(frame["score"].to_numpy(), direction)
        frame = frame.with_columns(pl.Series("inclusion", inclusion), pl.Series("loss", loss))
        LOGGER.info("%s / %s: %s (%s)", ds, model, direction, source)
        rows.append({"dataset": ds, "class": pooled, "region": "all", "target": "delta_psi",
                     "model": model, **cc.corr_values(frame, mod)})
    return pl.DataFrame(rows)


def mapsy_train() -> pl.DataFrame:
    """MaPSy train auPRC rows (``compute_mapsy.compute``, every class of the split)."""
    return pl.DataFrame(cm.compute(cm.load_variants("train"), "train", MODELS4)["auprc"])


def compare(table: str, mine: pl.DataFrame, ref_dir: Path, models: tuple[str, ...]) -> None:
    """Assert ``mine``'s rows of ``models`` equal the reference table's (shared columns)."""
    path = ref_dir / TABLES[table]
    ref = pl.read_csv(path, separator="\t").filter(pl.col("model").is_in(models))
    a = mine.filter(pl.col("model").is_in(models))
    j = a.join(ref, on=KEYS[table], how="inner", suffix="_ref")
    assert j.height == a.height > 0, (table, j.height, a.height)
    for c in (c for c in a.columns if c not in KEYS[table] and f"{c}_ref" in j.columns):
        assert (j[c] == j[f"{c}_ref"]).all(), (table, c, j.select(*KEYS[table], c, f"{c}_ref"))
    LOGGER.info("%s: %s rows (%d) == %s exactly", table, models, a.height, path)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check-pm3", action="store_true",
                   help="±3 inputs; assert == the --with-jointbase tables; write nothing")
    p.add_argument("--outdir", default=str(OUTDIR))
    args = p.parse_args()
    outdir = Path(os.path.expanduser(args.outdir))
    logdir = HERE / "data/compute.exact/logs" if args.check_pm3 else outdir
    logdir.mkdir(parents=True, exist_ok=True)
    tag = "check_pm3" if args.check_pm3 else "exact"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(logdir / f"compute_small_arms.{tag}."
                                      f"{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s  host: %s", os.getcwd(), socket.gethostname())

    if not args.check_pm3:
        pm3 = arm_scores()
        register_exact()
        g = gate(pm3, arm_scores())
        outdir.mkdir(parents=True, exist_ok=True)
        g.write_csv(outdir / "small_exact.gates.tsv", separator="\t")
        with pl.Config(tbl_rows=-1, float_precision=5):
            LOGGER.info("score gate, exact vs ±3 (>= %.2f):\n%s", RHO_MIN, g)
        assert g["pass"].all(), "score gate failed: no table written"
    mod = cp.import_script("compute_group_metrics", cp.METRICS_SCRIPT)
    tables = {"mfass_full": mfass_full(mod), "vexseq_full": vexseq_full(mod),
              "mapsy_train": mapsy_train()}
    for name, df in tables.items():
        compare(name, df, REF[not args.check_pm3],
                MODELS4 if args.check_pm3 else SHARED)
        if not args.check_pm3:
            outdir.mkdir(parents=True, exist_ok=True)
            df.write_csv(outdir / TABLES[name], separator="\t")
            LOGGER.info("wrote %s (%d rows)", outdir / TABLES[name], df.height)
    with pl.Config(tbl_cols=-1, float_precision=4):
        head = pl.concat([
            tables["mfass_full"].filter(pl.col("class") == "snv").select("model", pl.lit(
                "MFASS AP").alias("metric"), pl.col("auprc").alias("value")),
            tables["vexseq_full"].select("model", pl.lit("Vex-seq rho").alias("metric"),
                                         pl.col("spearman").alias("value")),
            tables["mapsy_train"].filter((pl.col("class") == "consistent")
                                         & (pl.col("region") == "all"))
            .select("model", pl.lit("MaPSy AP").alias("metric"), pl.col("auprc").alias("value"))])
        LOGGER.info("headline:\n%s", head.pivot(on="model", index="metric", values="value"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
