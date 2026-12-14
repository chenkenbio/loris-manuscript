#!/usr/bin/env python
"""csp052 round 2: exact-site caches for the small MPRA sets (MFASS, Vex-seq, MaPSy).

Every cache mirrors a stored ±3 file or folder that ``fig2_mfass_vexseq_mapsy``'s compute
scripts read (same layout, file names, key column and schema), so ``--exact`` only re-points
paths (``cisplice-manuscript/figures/exact_inputs.py``, small-set block). Scores come from
``../scores/<set>/exact/preds`` (csp049 SpliceAI; csp052 the rest), copied byte for byte;
ensembles are float64 member means (as the stored pipelines and csp049 ``evaluate.py`` build
them). Under ``caches/small/``:

* ``pbv/results/{mfass,vexseq}/``: twin of ``performance-by-variant-type/results/<ds>/``.
  ``predictions/predictions.parquet`` = the stored parquet with ``spliceai.{base,lncrna}.*`` and
  ``pangolin.lncrna.*`` replaced, ``pangolin.base.*`` kept (official tool, already exact),
  ``*.mrna.*`` dropped; ``grouped_variants.parquet`` -> stored (symlink, labels unchanged);
  Vex-seq ``predictions/raw_csp001/`` = the exact SNV members (``check_vexseq_sources``).
* ``vexseq_del/``: twin of ``mpra-eval/eval_vexseq_del`` (``preds/`` SpliceAI + Pangolin-LORIS
  deletion members; ``inputs`` -> stored).
* ``rescored/{mfass,vexseq}/<m>.tsv``: AG / SpT SNVs (twin of ``compute_pr.RESCORED``; Vex-seq
  from the single shard ``shards/<m>.snv.0of1.tsv``).
* ``rescored_del/<m>.{deletions,snv50}.tsv``: AG / SpT Vex-seq deletions (``RESCORED_DEL``).
* ``splicebert/``: ``mfass_native/`` (``SB_MFASS_NATIVE``: native 900/300 ``score_exact``
  5-member means, key ``id``), ``vexseq_splicebert/preds/`` (``CSP037``: base ens snv /
  deletions), ``preds_lab/`` (``SB_FT/preds_lab``: ``ens/{vexseq_snv,vexseq_del,mapsy}/`` +
  members ``{vexseq_snv,vexseq_del,mapsy}/``).
* ``mapsy/preds/`` (``mapsy_benchmark/preds``: ``spliceai.{base,lncrna}.ens``, ``spt.base``,
  ``pangolin.published.ens`` <- ``pangolin_matched/preds/pangolin.v2.ens.exact.tsv``) and
  ``mapsy/members/`` (``compute_mapsy.CSP031`` + ``FT_PAIR_MAPSY``).
* ``full_set/{mfass,vexseq}/``: twin of ``fig2_mfass_vexseq_mapsy/data/scores/full_set``
  (csp043 member names; MFASS SpliceBERT ``score := score_exact`` of the stored GRCh37 rows;
  ``excluded_variants.tsv`` + ``inputs`` -> stored).

Asserts: key sets = the stored files'; ensemble = member mean (<= 1e-6 vs csp049/csp052's own
``.ens``); every replaced file vs its ±3 twin Spearman >= 0.98 (catches swapped files); Pangolin
base parquet rows identical to stored; MFASS AG / SpT ``<m>.tsv`` == ``<m>.snv.tsv`` and Vex-seq
cache == its shard (md5); SpliceBERT ±3 member means == the stored ensembles (right members).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shlex
import shutil
import socket
import sys
import time
from pathlib import Path

import polars as pl

LOGGER = logging.getLogger("build_exact_small_caches")
HERE = Path(__file__).resolve().parent
W = HERE.parent                                    # csp049.exact_site_readout
E = W / "scores"
FT = W.parent                                      # spliceai-pangolin_FT
AN = FT.parent                                     # cisplice/analysis
PBV = FT / "performance-by-variant-type"
F = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy"))
FS = F / "data/scores"
SB = AN / "splicebert_ft/csp040.mlm-mrna-lncrna-ft"
BENCH = AN / "mapsy_benchmark"
YEARS = (2020, 2021, 2022, 2023, 2024)
SAI = [f"spliceai.{arm}.m{i}" for arm in ("base", "lncrnaFT") for i in range(1, 6)]
PANG = [f"pangolin.lncrnaFT.r{r}t{t}" for r in (1, 2, 3) for t in (0, 2, 4, 6)]
LAB = ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base", "spt.fullFT.lr1e-4")
RESCORED_STORED = {  # model -> stored ±3 SNV file (compute_pr.RESCORED), {ds} = mfass / vexseq
    "ag.base.S16384": AN / "alphagenome_ft/mpra-eval/eval_{ds}/preds/ag.base.S16384.tsv",
    "ag.decFT.lr5e-4.S16384": AN / "alphagenome_ft/mpra-eval/eval_{ds}/preds/"
                                   "ag.decFT.lr5e-4.S16384.tsv",
    "spt.base": AN / "sptransformer_ft/mpra-eval/eval_{ds}/preds/spt.base.tsv",
    "spt.fullFT.lr1e-4": AN / "sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/"
                              "mpra-eval/eval_{ds}/preds/spt.fullFT.lr1e-4.tsv",
}
RHO_MIN = 0.98


def read(path: Path, cols: list[str] | None = None) -> pl.DataFrame:
    """Read a tab-separated score file; the key column (first) as string."""
    head = pl.read_csv(path, separator="\t", n_rows=1, infer_schema_length=0).columns
    return pl.read_csv(path, separator="\t", columns=cols, infer_schema_length=100_000,
                       schema_overrides={head[0]: pl.String})


def md5(path: Path) -> str:
    """md5 hex digest of a file."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def spearman(new: pl.DataFrame, old: pl.DataFrame, key: str, what: str) -> float:
    """Spearman of ``score`` between an exact file and its ±3 twin; asserts same key set."""
    assert new[key].n_unique() == new.height and set(new[key]) == set(old[key]), \
        (what, new.height, old.height)
    j = new.select(key, "score").join(old.select(key, pl.col("score").alias("old")), on=key)
    rho = j.select(pl.corr("score", "old", method="spearman")).item()
    LOGGER.info("  %-58s n=%6d  rho(±3, exact) %.5f", what, j.height, rho)
    assert rho >= RHO_MIN, (what, rho)
    return rho


def copy(src: Path, dst: Path, old: Path | None, what: str) -> None:
    """Copy an exact score file byte for byte; check it against its ±3 twin ``old``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert not dst.exists(), f"refusing to overwrite {dst}"
    shutil.copy2(src, dst)
    assert md5(src) == md5(dst)
    new = read(dst)
    assert new.null_count().sum_horizontal().item() == 0 and new["score"].is_finite().all(), src
    if old is not None:
        o = read(old)
        key = new.columns[0]
        assert new.columns == o.columns, (what, new.columns, o.columns)
        spearman(new, o, key, what)


def link(target: Path, dst: Path) -> None:
    """Read-only symlink ``dst`` -> stored ``target`` (labels / inputs, unchanged)."""
    assert target.exists(), target
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert not dst.exists() and not dst.is_symlink(), f"refusing to overwrite {dst}"
    dst.symlink_to(target)


def member_mean(paths: list[Path], key: str, cols: tuple[str, ...] = ("score",),
                score_col: str = "score") -> pl.DataFrame:
    """Float64 mean of ``cols`` over member files (``score_col`` read as ``score``)."""
    parts = []
    for p in paths:
        df = read(p)
        df = df.rename({df.columns[0]: key}) if df.columns[0] != key else df
        if score_col != "score":
            df = df.drop("score").rename({score_col: "score"})
        parts.append(df.select(key, *[pl.col(c).cast(pl.Float64) for c in cols]))
    stacked = pl.concat(parts)
    out = stacked.group_by(key, maintain_order=True).agg(
        *[pl.col(c).mean() for c in cols], pl.len().alias("k"))
    assert (out["k"] == len(paths)).all() and out.height == parts[0].height, paths[0]
    return out.drop("k")


def max_abs(a: pl.DataFrame, b: pl.DataFrame, key: str) -> float:
    """max |a.score - b.score| on the shared keys (asserts identical key sets)."""
    assert set(a[key]) == set(b[key]) and a.height == b.height, (a.height, b.height)
    j = a.select(key, "score").join(b.select(key, pl.col("score").alias("b")), on=key)
    return float((j["score"] - j["b"]).abs().max())


def write_ens(df: pl.DataFrame, dst: Path, old: Path | None, what: str,
              ref: Path | None = None) -> None:
    """Write an ensemble; check vs the scorer's own ``.ens`` (<= 1e-6) and its ±3 twin."""
    key = df.columns[0]
    if ref is not None:
        r = read(ref)
        d = max_abs(df, r.rename({r.columns[0]: key}), key)
        LOGGER.info("  %-58s ens = member mean vs %s: max|d| %.1e", what, ref.name, d)
        assert d <= 1e-6, (what, d)
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert not dst.exists(), f"refusing to overwrite {dst}"
    df.write_csv(dst, separator="\t")
    if old is not None:
        o = read(old)
        assert o.columns[0] == key, (what, o.columns, key)
        spearman(df, o, key, what)


# ---------------------------------------------------------------- PBV (SpliceAI / Pangolin SNVs)
def build_pbv(out: Path) -> None:
    """``pbv/results/{mfass,vexseq}/``: exact SpliceAI / Pangolin-LORIS SNV parquet twins."""
    for ds, es, key in (("mfass", "mfass", "id"), ("vexseq", "vexseq_snv", "variant_key")):
        src = E / es / "exact/preds"
        stored_path = PBV / f"results/{ds}/predictions/predictions.parquet"
        stored = pl.read_parquet(stored_path)
        keys = set(stored.filter(pl.col("model") == "spliceai.base.ens")["variant_key"])
        LOGGER.info("[pbv %s] stored %s: %s rows, %d models, %d keys", ds, stored_path,
                    f"{stored.height:,}", stored["model"].n_unique(), len(keys))
        repl: dict[str, pl.DataFrame] = {}
        for arm, farm in (("base", "base"), ("lncrna", "lncrnaFT")):
            mem = [src / f"spliceai.{farm}.m{i}.tsv" for i in range(1, 6)]
            for i, p in enumerate(mem, 1):
                repl[f"spliceai.{arm}.m{i}"] = read(p, [key, "score"])
            ens = member_mean(mem, key)
            d = max_abs(ens, read(src / f"spliceai.{farm}.ens.tsv", [key, "score"]), key)
            LOGGER.info("  spliceai.%s.ens = mean(m1-m5) vs %s: max|d| %.1e", arm,
                        f"spliceai.{farm}.ens.tsv", d)
            assert d <= 1e-6, d
            repl[f"spliceai.{arm}.ens"] = ens
        for m in PANG:
            repl[m.replace("lncrnaFT", "lncrna")] = read(src / f"{m}.tsv", [key, "score"])
        ens = member_mean([src / f"{m}.tsv" for m in PANG], key)
        if (src / "pangolin.lncrnaFT.ens.tsv").exists():
            d = max_abs(ens, read(src / "pangolin.lncrnaFT.ens.tsv", [key, "score"]), key)
            LOGGER.info("  pangolin.lncrna.ens12 = mean(12) vs pangolin.lncrnaFT.ens.tsv: "
                        "max|d| %.1e", d)
            assert d <= 1e-6, d
        repl["pangolin.lncrna.ens12"] = ens
        new = pl.concat([r.rename({key: "variant_key"})
                         .filter(pl.col("variant_key").is_in(list(keys)))
                         .select("variant_key", pl.col("score").cast(pl.Float64))
                         .with_columns(pl.lit(m).alias("model")) for m, r in repl.items()])
        kept = stored.filter(~pl.col("model").str.contains(r"\.mrna\."))
        res = kept.join(new.rename({"score": "score_new"}), on=["variant_key", "model"],
                        how="left", validate="1:1")
        for m in repl:
            s = res.filter(pl.col("model") == m)
            assert s.height == len(keys) and s["score_new"].null_count() == 0, (ds, m)
            rho = s.select(pl.corr("score", "score_new", method="spearman")).item()
            LOGGER.info("  %-24s rows %6d  rho(±3, exact) %.5f", m, s.height, rho)
            assert rho >= RHO_MIN, (m, rho)
        untouched = res.filter(~pl.col("model").is_in(list(repl)))
        assert untouched["score_new"].null_count() == untouched.height
        assert set(untouched["model"].unique()) == {
            m for m in stored["model"].unique() if m.startswith("pangolin.base.")}, ds
        res = (res.with_columns(pl.coalesce("score_new", "score").alias("score"))
               .drop("score_new").select(stored.columns))
        pb = pl.col("model").str.starts_with("pangolin.base.")
        assert res.filter(pb).sort("model", "variant_key").equals(
            stored.filter(pb).sort("model", "variant_key")), ds
        for m, g in res.group_by("model"):
            assert g.height == len(keys) and set(g["variant_key"]) == keys, m
        dst = out / f"pbv/results/{ds}/predictions/predictions.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        assert not dst.exists(), dst
        res.write_parquet(dst)
        link(PBV / f"results/{ds}/grouped_variants.parquet",
             out / f"pbv/results/{ds}/grouped_variants.parquet")
        LOGGER.info("[pbv %s] wrote %s: %s rows, %d models (pangolin.base.* identical to "
                    "stored; dropped %d *.mrna.*)", ds, dst, f"{res.height:,}",
                    res["model"].n_unique(), stored["model"].n_unique() - res["model"].n_unique())
        if ds == "vexseq":  # check_vexseq_sources: SNV member mean == parquet ensemble
            raw = PBV / "results/vexseq/predictions/raw_csp001"
            for m in SAI + PANG:
                copy(src / f"{m}.tsv", dst.parent / "raw_csp001" / f"{m}.tsv",
                     raw / f"{m}.tsv", f"raw_csp001/{m}")


# ---------------------------------------------------------------- Vex-seq deletions
def build_del(out: Path) -> None:
    """``vexseq_del/``: SpliceAI + Pangolin-LORIS deletion members (twin of eval_vexseq_del)."""
    stored = FT / "mpra-eval/eval_vexseq_del"
    LOGGER.info("[vexseq_del] stored %s", stored)
    for m in SAI + PANG:
        copy(E / "vexseq_del/exact/preds" / f"{m}.tsv", out / "vexseq_del/preds" / f"{m}.tsv",
             stored / "preds" / f"{m}.tsv", f"vexseq_del/{m}")
    link(stored / "inputs", out / "vexseq_del/inputs")


# ---------------------------------------------------------------- AG / SpT
def build_rescored(out: Path) -> None:
    """``rescored/{mfass,vexseq}/<m>.tsv`` and ``rescored_del/<m>.{deletions,snv50}.tsv``."""
    LOGGER.info("[rescored] AG / SpT SNVs + Vex-seq deletions")
    for m in LAB:
        mf = E / "mfass/exact/preds"
        assert md5(mf / f"{m}.tsv") == md5(mf / f"{m}.snv.tsv"), m
        copy(mf / f"{m}.tsv", out / f"rescored/mfass/{m}.tsv",
             Path(str(RESCORED_STORED[m]).format(ds="mfass")), f"rescored/mfass/{m}")
        shard = E / "vexseq_snv/exact/preds/shards" / f"{m}.snv.0of1.tsv"
        copy(shard, out / f"rescored/vexseq/{m}.tsv",
             Path(str(RESCORED_STORED[m]).format(ds="vexseq")), f"rescored/vexseq/{m} (shard)")
        stored_dir = FS / ("vexseq_del/preds" if m in ("ag.base.S16384", "spt.base")
                           else "vexseq_del_ft/preds")
        for kind in ("deletions", "snv50"):
            copy(E / "vexseq_del/exact/preds" / f"{m}.{kind}.tsv",
                 out / f"rescored_del/{m}.{kind}.tsv", stored_dir / f"{m}.{kind}.tsv",
                 f"rescored_del/{m}.{kind}")


# ---------------------------------------------------------------- SpliceBERT
def build_splicebert(out: Path) -> None:
    """``splicebert/``: MFASS native ``score_exact`` ens, Vex-seq + MaPSy lab-scorer ens."""
    o = out / "splicebert"
    LOGGER.info("[splicebert] MFASS native (score_exact), Vex-seq / MaPSy lab scorer (exact)")
    for arm, handle in (("base", "mlm-mrna-ft"), ("lncrna", "mlm-mrna-lncrna-ft")):
        mem = [SB / f"preds/mfass/splicebert.{handle}.{y}.tsv" for y in YEARS]
        stored = FS / f"mfass_splicebert_native/splicebert.{arm}.ens.tsv"
        pm3 = member_mean(mem, "id")
        d = max_abs(pm3, read(stored), "id")
        LOGGER.info("  mfass splicebert.%s: ±3 member mean vs stored ens: max|d| %.1e", arm, d)
        assert d <= 1e-6, d
        write_ens(member_mean(mem, "id", score_col="score_exact"),
                  o / f"mfass_native/splicebert.{arm}.ens.tsv", stored,
                  f"splicebert/mfass_native/splicebert.{arm}.ens")
    for c, es, name, key in (("snv", "vexseq_snv", "snv", "variant_key"),
                             ("del", "vexseq_del", "deletions", "ID")):
        mem = [E / es / f"exact/preds/splicebert.base.{y}.{name}.tsv" for y in YEARS]
        write_ens(member_mean(mem, key), o / f"vexseq_splicebert/preds/splicebert.base.ens.{name}.tsv",
                  FS / f"vexseq_splicebert/preds/splicebert.base.ens.{name}.tsv",
                  f"splicebert/vexseq_splicebert/base.ens.{name}")
    lab = SB / "preds_lab"
    for sub, es, key, handles in (("vexseq_snv", "vexseq_snv", "variant_key", ("mlm-mrna-lncrna-ft",)),
                                  ("vexseq_del", "vexseq_del", "ID", ("mlm-mrna-lncrna-ft",)),
                                  ("mapsy", "mapsy", "variant_key",
                                   ("mlm-mrna-ft", "mlm-mrna-lncrna-ft"))):
        for h in handles:
            mem = []
            for y in YEARS:
                dst = o / f"preds_lab/{sub}/splicebert.{h}.{y}.tsv"
                copy(E / es / f"exact/preds/splicebert.{h}.{y}.tsv", dst,
                     lab / f"{sub}/splicebert.{h}.{y}.tsv", f"splicebert/preds_lab/{sub}/{h}.{y}")
                mem.append(dst)
            write_ens(member_mean(mem, key), o / f"preds_lab/ens/{sub}/splicebert.{h}.ens.tsv",
                      lab / f"ens/{sub}/splicebert.{h}.ens.tsv", f"splicebert/preds_lab/ens/{sub}/{h}")


# ---------------------------------------------------------------- MaPSy
def build_mapsy(out: Path) -> None:
    """``mapsy/preds/`` (mapsy_benchmark/preds twin) and ``mapsy/members/`` (csp031 twin)."""
    src = E / "mapsy/exact/preds"
    LOGGER.info("[mapsy] preds + members")
    for arm, farm in (("base", "base"), ("lncrna", "lncrnaFT")):
        mem = [src / f"spliceai.{farm}.m{i}.tsv" for i in range(1, 6)]
        write_ens(member_mean(mem, "variant_key", ("score", "donor_delta", "acceptor_delta")),
                  out / f"mapsy/preds/spliceai.{arm}.ens.tsv",
                  BENCH / f"preds/spliceai.{arm}.ens.tsv", f"mapsy/preds/spliceai.{arm}.ens",
                  ref=src / f"spliceai.{farm}.ens.tsv")
    copy(src / "spt.base.tsv", out / "mapsy/preds/spt.base.tsv", BENCH / "preds/spt.base.tsv",
         "mapsy/preds/spt.base")
    pang = BENCH / "pangolin_matched/preds/pangolin.v2.ens.exact.tsv"
    dst = out / "mapsy/preds/pangolin.published.ens.tsv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert not dst.exists(), dst
    shutil.copy2(pang, dst)  # 4 of the stored file's 8 columns (only variant_key, score are read)
    spearman(read(dst), read(BENCH / "preds/pangolin.published.ens.tsv"), "variant_key",
             "mapsy/preds/pangolin.published.ens (<- pangolin_matched v2 exact)")
    stored = {m: FS / f"mapsy/members/{m}.tsv" for m in (*PANG, "ag.base.S16384",
                                                          "spt.fullFT.lr1e-4")}
    stored |= {f"spliceai.lncrnaFT.m{i}": FS / f"mapsy/members/spliceai.lncrnaFT.m{i}.tsv"
               for i in range(1, 6)}
    stored |= {f"spliceai.base.m{i}": BENCH / f"preds/members/spliceai.base.m{i}.tsv"
               for i in range(1, 6)}
    stored["ag.decFT.lr5e-4.S16384"] = (F.parent / "extended_fig_alphagenome_ft/data/scores/"
                                        "mapsy/members/ag.decFT.lr5e-4.S16384.tsv")
    for m, old in stored.items():
        same = read(old).columns == read(src / f"{m}.tsv").columns
        copy(src / f"{m}.tsv", out / f"mapsy/members/{m}.tsv", old if same else None,
             f"mapsy/members/{m}")
        if not same:  # BENCH base members carry 4 of the 8 columns
            spearman(read(src / f"{m}.tsv"), read(old), "variant_key", f"mapsy/members/{m}")


# ---------------------------------------------------------------- csp043 full sets
def build_full(out: Path) -> None:
    """``full_set/{mfass,vexseq}/``: csp043-named exact members of the GRCh37 / g2 rows."""
    stored = FS / "full_set"
    LOGGER.info("[full_set] stored %s", stored)
    for base, es in (("mfass", "mfass_g37"), ("vexseq", "vexseq_g2")):
        src = E / es / "exact/preds"
        names = [*SAI, *PANG, *LAB]
        if base == "vexseq":
            names += [f"splicebert.{h}.{y}" for h in ("base", "mlm-mrna-lncrna-ft") for y in YEARS]
        for m in names:
            copy(src / f"{m}.tsv", out / f"full_set/{base}/preds/{m}.tsv",
                 stored / f"{base}/preds/{m}.tsv", f"full_set/{base}/{m}")
        if base == "mfass":  # SpliceBERT native rows of the 141: score := score_exact
            for h in ("mlm-mrna-ft", "mlm-mrna-lncrna-ft"):
                for y in YEARS:
                    old_p = stored / f"mfass/preds/splicebert.{h}.{y}.tsv"
                    old = read(old_p)
                    new = old.with_columns(pl.col("score_exact").alias("score"))
                    dst = out / f"full_set/mfass/preds/splicebert.{h}.{y}.tsv"
                    assert not dst.exists(), dst
                    new.write_csv(dst, separator="\t")
                    spearman(read(dst), old, "variant_id", f"full_set/mfass/splicebert.{h}.{y}")
    link(stored / "excluded_variants.tsv", out / "full_set/excluded_variants.tsv")
    link(stored / "inputs", out / "full_set/inputs")


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(HERE / "caches/small"))
    args = p.parse_args()
    out = Path(os.path.expandvars(os.path.expanduser(args.out_dir)))
    assert not out.exists(), f"refusing to overwrite {out}"
    out.mkdir(parents=True)
    log = out / f"build_exact_small_caches.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("CLI: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("host=%s cwd=%s log=%s", socket.gethostname(), os.getcwd(), log)
    for step in (build_pbv, build_del, build_rescored, build_splicebert, build_mapsy, build_full):
        step(out)
    LOGGER.info("done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
