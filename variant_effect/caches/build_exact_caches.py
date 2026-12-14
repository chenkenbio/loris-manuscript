#!/usr/bin/env python
"""csp052: build the exact-site OpenSplice prediction caches the ``--exact`` figures read.

Writes, under ``caches/`` (same schema as the stored ±3 files they stand in for):

* ``snv/predictions.parquet`` and ``del_inputs/predictions.parquet``: copies of the stored
  ``PRED`` parquets (``performance-by-variant-type/.../predictions.parquet``,
  ``mpra-eval/eval_opensplice_del/inputs/predictions.parquet``) with the in-scope rows
  replaced by exact-site scores and every out-of-scope model dropped:

  - ``spliceai.{base,lncrna}.{m1..m5,ens}`` <- csp052 ``spliceai.{base,lncrnaFT}.*``
  - ``pangolin.lncrna.{r*t*,ens12}`` <- csp052 ``pangolin.lncrnaFT.{r*t*,ens}``
  - ``pangolin.base.*`` kept (official scorer, already exact); deletions: the 365 GNAO1_e2
    rows replaced by ``rescore_gnao1/pangolin_base/gnao1_e2.fixed.deletions.tsv``
  - dropped: ``*.mrna.*``, ``spliceai_genome``, ``spliceai_official.ens5``

* ``lab/<model>.tsv`` (590,104 rows, the stored ``LAB_TSV`` schema): AlphaGenome-16k and
  SpliceTransformer (csp052 ``snv`` + ``indel``), SpliceBERT native ensembles
  (``score := score_exact``, GNAO1_e2 rows from ``rescore_gnao1/splicebert_*``; members in
  ``splicebert/<arm>/``).

Asserts: same key sets as stored; ensemble = member mean (< 1e-6); every replaced model vs
its ±3 counterpart Spearman >= 0.99; GNAO1_e2 is the only exon whose SpliceBERT / Pangolin
base rows change in the splice-in; non-GNAO1 SpliceBERT base rows equal csp033's own exact
ensemble.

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

LOGGER = logging.getLogger("build_exact_caches")
HERE = Path(__file__).resolve().parent
W = HERE.parent                                    # csp049.exact_site_readout
FT = W.parent                                      # spliceai-pangolin_FT
AN = FT.parent                                     # cisplice/analysis
CSP052 = {k: W / f"scores/opensplice_{k}/exact.csp052/preds" for k in ("snv", "del")}
PRED = {"snv": FT / "performance-by-variant-type/results/opensplice/predictions/predictions.parquet",
        "del": FT / "mpra-eval/eval_opensplice_del/inputs/predictions.parquet"}
OUT_PRED = {"snv": "snv/predictions.parquet", "del": "del_inputs/predictions.parquet"}
N_ROWS = {"snv": 306_343, "del": 283_761}
GNAO1 = "GNAO1_e2"
DROP = (pl.col("model").str.contains(r"\.mrna\.")
        | pl.col("model").is_in(["spliceai_genome", "spliceai_official.ens5"]))
SB = AN / "splicebert_ft"
SB_SRC = {  # arm -> (stored member dir, member prefix, stored ±3 ens)
    "base": (SB / "csp033.gtex_native_opensplice/preds", "splicebert.gtex",
             SB / "csp033.gtex_native_opensplice/preds/splicebert.gtex.ens.tsv"),
    "lncrna": (SB / "csp040.mlm-mrna-lncrna-ft/preds/opensplice", "splicebert.mlm-mrna-lncrna-ft",
               SB / "csp040.mlm-mrna-lncrna-ft/preds/opensplice/splicebert.mlm-mrna-lncrna-ft.ens.tsv"),
}
SB_EXACT_BASE = SB / "csp033.gtex_native_opensplice/preds/splicebert.gtex.ens.exact.tsv"
YEARS = (2020, 2021, 2022, 2023, 2024)
LAB_STORED = {  # model -> stored ±3 LAB_TSV (fig2_opensplice_performance/compute_performance.py)
    "ag.base.S16384": AN / "alphagenome_ft/mpra-eval/eval_opensplice/preds/ag.base.S16384.tsv",
    "ag.decFT.lr5e-4.S16384": AN / "alphagenome_ft/mpra-eval/eval_opensplice/preds"
    / "ag.decFT.lr5e-4.S16384.tsv",
    "spt.base": AN / "sptransformer_ft/mpra-eval/eval_opensplice/preds/spt.base.tsv",
    "spt.fullFT.lr1e-4": AN / "sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full"
    / "mpra-eval/eval_opensplice/preds/spt.fullFT.lr1e-4.tsv",
}


def read_tsv(path: Path, cols: list[str] | None = None) -> pl.DataFrame:
    """Read a tab-separated score file (``#`` comment lines skipped)."""
    return pl.read_csv(path, separator="\t", columns=cols, comment_prefix="#",
                       infer_schema_length=100_000)


def spearman(a: pl.DataFrame, b: pl.DataFrame, key: str = "variant_id") -> float:
    """Spearman rho of ``score`` between two frames joined on ``key``."""
    j = a.select(key, "score").join(b.select(key, pl.col("score").alias("b")), on=key)
    assert j.height == a.height == b.height, (j.height, a.height, b.height)
    return j.select(pl.corr("score", "b", method="spearman")).item()


def exact_pred_rows(kind: str) -> dict[str, pl.DataFrame]:
    """Exact-site replacement scores per PRED model name (variant_key, score)."""
    src = CSP052[kind]
    rows: dict[str, pl.DataFrame] = {}
    for arm, csp_arm in (("base", "base"), ("lncrna", "lncrnaFT")):
        for m in ("m1", "m2", "m3", "m4", "m5", "ens"):
            rows[f"spliceai.{arm}.{m}"] = read_tsv(src / f"spliceai.{csp_arm}.{m}.tsv",
                                                   ["variant_id", "score"])
    for r in (1, 2, 3):
        for t in (0, 2, 4, 6):
            rows[f"pangolin.lncrna.r{r}t{t}"] = read_tsv(
                src / f"pangolin.lncrnaFT.r{r}t{t}.tsv", ["variant_id", "score"])
    rows["pangolin.lncrna.ens12"] = read_tsv(src / "pangolin.lncrnaFT.ens.tsv",
                                             ["variant_id", "score"])
    if kind == "del":  # official Pangolin base: only GNAO1_e2 (exon fix) changes
        new = read_tsv(HERE / "rescore_gnao1/pangolin_base/gnao1_e2.fixed.deletions.tsv")
        for r in (1, 2, 3):
            for t in (0, 1, 2, 3):
                rows[f"pangolin.base.r{r}t{t}"] = new.select(
                    "variant_id", pl.col(f"t{t}_r{r}__exon_site_score").alias("score"))
        rows["pangolin.base.ens12"] = new.select(
            "variant_id", pl.col("ens12__exon_site_score").alias("score"))
    return {k: v.rename({"variant_id": "variant_key"}).with_columns(pl.col("score").cast(pl.Float64))
            for k, v in rows.items()}


def check_ensembles(df: pl.DataFrame, families: dict[str, tuple[str, list[str]]]) -> None:
    """Assert ensemble rows == mean of their member rows (< 1e-6)."""
    for ens, (_, members) in families.items():
        wide = (df.filter(pl.col("model").is_in([ens, *members]))
                .pivot(on="model", index="variant_key", values="score"))
        d = (wide[ens] - wide.select(pl.mean_horizontal(members)).to_series()).abs().max()
        LOGGER.info("  ensemble %s = mean(%d members): max|d| %.2e", ens, len(members), d)
        assert d < 1e-6, (ens, d)


def build_pred(kind: str, out_dir: Path) -> None:
    """Write the exact copy of one stored PRED parquet."""
    t0 = time.time()
    stored = pl.read_parquet(PRED[kind])
    LOGGER.info("[%s] stored %s: %s rows, %d models", kind, PRED[kind], f"{stored.height:,}",
                stored["model"].n_unique())
    repl = exact_pred_rows(kind)
    for model, r in repl.items():
        assert r["variant_key"].n_unique() == r.height, model
        assert r["score"].is_finite().all(), model
        full = model != "pangolin.base.ens12" and not model.startswith("pangolin.base.")
        if full or kind == "snv":
            assert r.height == N_ROWS[kind], (model, r.height)
    new = pl.concat([r.with_columns(pl.lit(m).alias("model")) for m, r in repl.items()])
    out = (stored.filter(~DROP)
           .join(new.rename({"score": "score_new"}), on=["variant_key", "model"], how="left",
                 validate="1:1"))
    # every replacement row must land on a stored row
    hit = out.filter(pl.col("score_new").is_not_null()).group_by("model").len()
    for model, r in repl.items():
        n = hit.filter(pl.col("model") == model)["len"].sum()
        assert n == r.height, (model, n, r.height)
    # rank check vs the ±3 (or pre-fix) counterpart, on every row of each replaced model
    for model in repl:
        s = out.filter(pl.col("model") == model)
        s = s.with_columns(pl.coalesce("score_new", "score").alias("score_x"))
        rho = s.select(pl.corr("score", "score_x", method="spearman")).item()
        LOGGER.info("  %-24s rows replaced %7d  rho(stored, exact) %.5f", model,
                    s["score_new"].is_not_null().sum(), rho)
        assert rho >= 0.99, (model, rho)
        if model.startswith("pangolin.base."):  # only GNAO1_e2 may change
            ch = s.filter(pl.col("score_new").is_not_null()
                          & ~pl.col("variant_key").str.starts_with(f"{GNAO1}_"))
            assert ch.height == 0, ch
    out = (out.with_columns(pl.coalesce("score_new", "score").alias("score"))
           .drop("score_new").select(stored.columns))
    # key sets: every kept model covers the stored key set
    keys = set(stored["variant_key"].unique().to_list())
    assert len(keys) == N_ROWS[kind]
    for model, g in out.group_by("model"):
        assert g.height == N_ROWS[kind] and set(g["variant_key"].to_list()) == keys, model
    fams: dict[str, tuple[str, list[str]]] = {}
    for model in out["model"].unique().to_list():
        if model.endswith(".ens") or model.endswith(".ens12"):
            stem = model.rsplit(".", 1)[0]
            mem = [m for m in out["model"].unique().to_list()
                   if m.startswith(stem + ".") and m != model]
            fams[model] = (stem, sorted(mem))
    check_ensembles(out, fams)
    path = out_dir / OUT_PRED[kind]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    LOGGER.info("[%s] wrote %s: %s rows, %d models (dropped %s) in %.0fs", kind, path,
                f"{out.height:,}", out["model"].n_unique(),
                sorted(set(stored["model"].unique().to_list()) - set(out["model"].unique().to_list())),
                time.time() - t0)


def build_lab(out_dir: Path) -> None:
    """Write ``lab/<model>.tsv`` (AG / SpT concat, SpliceBERT exact ensembles)."""
    lab = out_dir / "lab"
    lab.mkdir(parents=True, exist_ok=True)
    for model, stored_path in LAB_STORED.items():
        parts = [read_tsv(CSP052[k] / f"{model}.{s}.tsv") for k, s in (("snv", "snv"),
                                                                        ("del", "indel"))]
        assert [p.height for p in parts] == [N_ROWS["snv"], N_ROWS["del"]], model
        df = pl.concat(parts)
        stored = read_tsv(stored_path)
        assert df.columns == stored.columns, (model, df.columns, stored.columns)
        assert df["variant_id"].n_unique() == df.height == stored.height, model
        assert set(df["variant_id"].to_list()) == set(stored["variant_id"].to_list()), model
        assert df.select(pl.all().exclude("variant_id").is_finite().all()).row(0) == \
            (True,) * (df.width - 1), model
        rho = spearman(df, stored)
        g = df.filter(pl.col("variant_id").str.starts_with(f"{GNAO1}_"))
        LOGGER.info("  lab %-24s rho(±3, exact) %.5f; GNAO1_e2 donor_ref min %.3f", model, rho,
                    g["donor_ref"].min())
        assert rho >= 0.99 and g["donor_ref"].min() > 0.5, (model, rho)
        df.write_csv(lab / f"{model}.tsv", separator="\t")
    for arm, (src, prefix, stored_ens) in SB_SRC.items():
        mem_dir = out_dir / "splicebert" / arm
        mem_dir.mkdir(parents=True, exist_ok=True)
        cols = []
        ens = None
        for y in YEARS:
            old = read_tsv(src / f"{prefix}.{y}.tsv", ["variant_id", "score_exact"])
            fix = pl.concat([read_tsv(HERE / f"rescore_gnao1/splicebert_{arm}/fixed/{s}"
                                      f"/{prefix}.{y}.tsv", ["variant_id", "score_exact"])
                             for s in ("snv", "indel")])
            assert fix.height == 777 and fix["variant_id"].str.starts_with(f"{GNAO1}_").all()
            m = (old.join(fix.rename({"score_exact": "fix"}), on="variant_id", how="left")
                 .select("variant_id", pl.coalesce("fix", "score_exact").cast(pl.Float64)
                         .alias("score")))
            assert m.height == old.height == 590_104 and m["score"].is_finite().all()
            n_ch = (m["score"] != old["score_exact"]).sum()
            assert n_ch <= 777, (arm, y, n_ch)
            m.write_csv(mem_dir / f"{prefix}.{y}.tsv", separator="\t")
            cols.append(m["score"].to_numpy())
            ens = m.select("variant_id") if ens is None else ens
            assert (ens["variant_id"] == m["variant_id"]).all()
        ens = ens.with_columns(pl.Series("score", np.mean(np.stack(cols), axis=0)))
        rho = spearman(ens, read_tsv(stored_ens))
        LOGGER.info("  splicebert.%s.ens: 5 members, rho(±3 ens, exact ens) %.5f", arm, rho)
        assert rho >= 0.99, (arm, rho)
        if arm == "base":  # csp033 stored its own exact ensemble (old GNAO1_e2 table)
            ref = read_tsv(SB_EXACT_BASE)
            j = ens.join(ref.rename({"score": "ref"}), on="variant_id").filter(
                ~pl.col("variant_id").str.starts_with(f"{GNAO1}_"))
            d = (j["score"] - j["ref"]).abs().max()
            LOGGER.info("  splicebert.base.ens vs csp033 ens.exact (non-GNAO1, %d rows): "
                        "max|d| %.2e", j.height, d)
            assert d < 1e-8, d
        ens.write_csv(lab / f"splicebert.{arm}.ens.tsv", separator="\t")


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(HERE / "caches"))
    p.add_argument("--only", choices=["snv", "del", "lab"], nargs="*",
                   default=["snv", "del", "lab"])
    args = p.parse_args()
    out_dir = Path(os.path.expandvars(os.path.expanduser(args.out_dir)))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = HERE / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(log_dir / f"build_exact_caches.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("CLI: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("host=%s cwd=%s", socket.gethostname(), os.getcwd())
    for kind in ("snv", "del"):
        if kind in args.only:
            build_pred(kind, out_dir)
    if "lab" in args.only:
        build_lab(out_dir)
    LOGGER.info("done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
