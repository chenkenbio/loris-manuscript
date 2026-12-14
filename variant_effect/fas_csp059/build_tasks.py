#!/usr/bin/env python3
"""csp059: the randi task table (``tasks.tsv``) of the exact-site REF / ALT re-score.

One row = one scorer call; rows sharing a ``task`` id run in sequence in one array element
(``csp059.sbatch``). Every call reads the exact site only (user 2026-11-20). Columns: task,
wave, set, group, env, n_expected (rows of each output), outs (comma list; a call whose
outputs all exist is skipped, a partial set is refused), script, args (``shlex.join``).
Release copy: ``script`` = the repository copy, repo-relative (``csp059.sbatch`` resolves it
against the repository root); ``W`` is only the run folder (inputs, outputs, logs).

* wave 0 = pilots + gates (``scores/<set>/pilot/preds/``): Pangolin base on <= 2,000 rows of
  every set it re-scores, SpliceBERT native on the scorer's 2,000-row gate slice (seed 0) of
  OpenSplice SNV / deletion shard 0 and MFASS, and the full FAS SpliceAI run (its 124 1 / 3 nt
  deletions = csp049 ``fas_del`` exact is the FAS gate).
* wave 1 = the full runs (``scores/<set>/preds/``; OpenSplice in shards under
  ``preds/shards/<family>.s<i>of<n>/``, merged by ``merge_shards.py``):
  - Pangolin base (12 official v2 nets, ``score_pangolin_refalt.py``): OpenSplice SNV /
    deletions (csp052 table, 4 shards each), MFASS + the 91-row GRCh37 set, Vex-seq SNV /
    deletions / g2 (insertions), FAS.
  - SpliceBERT base / LORIS (native 900/300, ``score_splicebert_native_refalt.py``):
    OpenSplice SNV / deletions (2 shards each), MFASS, MFASS GRCh37.
  - FAS, the 9 other models through their Vex-seq g2 scorer and flags (csp052
    ``tasks.small.fix.tsv``): the csp043 insertion wrapper over the lab scorers.
* wave 2 = FAS only, the arms outside the FT pairs that the FAS figures compare (2026-11-20,
  when FAS moved to the exact site and the ±50 readout was retired), same scorer + flags as
  their siblings: Pangolin-LORIS (LS) (``pangolin.lncrnaLS.r*t*``, csp029 ls0.05, as
  ``pangolin.lncrnaFT``), SpliceAI mRNA-FT (``spliceai.mrnaFT.m*``) and joint-base
  (``jointbase.s*.ep*``, the 5 seeds of ``extended_fig_training_arms/score_arms.sh``), both as
  ``spliceai``. Appended as tasks 27-29, so tasks 0-26 are unchanged.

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

import polars as pl

LOGGER = logging.getLogger("build_tasks")
HOME = Path(os.path.expanduser("~"))
#: csp059 run folder, $HOME-relative (not resolve(): lab0 ~/Documents -> /data1, randi's differs)
W = HOME / "Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact"
C = HOME / "Documents/cisplice/cisplice"                   # analysis repo root
AN = C / "analysis"
F = AN / "spliceai-pangolin_FT"
E = F / "csp049.exact_site_readout"
MF = HOME / "Documents/cisplice/cisplice-manuscript/figures"
DATA = HOME / "Documents/cisplice/cisplice-data/data"
G38 = HOME / "db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
G37 = HOME / "db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"

#: release copy: the scorers, repo-relative (were W / ... and MF / fig2_mfass_vexseq_mapsy / ...)
PANGOLIN_PY = Path("variant_effect/fas_csp059/score_pangolin_refalt.py")
NATIVE_PY = Path("variant_effect/fas_csp059/score_splicebert_native_refalt.py")
INS_PY = Path("variant_effect/scorer/score_mpra_insertions.py")

#: set -> (table, genome, key, pos, snv-filter-col, subset) in the lab scorers' terms
SETS: dict[str, tuple[Path, Path, str, str, str, str]] = {
    "opensplice_snv": (E / "inputs/opensplice.refined.GRCh38.csp052.tsv", G38, "variant_id",
                       "position", "mut_type", "snv"),
    "opensplice_del": (E / "inputs/opensplice.refined.GRCh38.csp052.tsv", G38, "variant_id",
                       "position", "mut_type", "indel"),
    "mfass": (DATA / "benchmark-MPRA/mfass.refined.GRCh38.tsv", G38, "id", "pos_hg38", "", "all"),
    "mfass_g37": (MF / "fig2_mfass_vexseq_mapsy/data/scores/full_set/inputs/mfass.grch37.tsv",
                  G37, "id", "pos_hg19", "", "all"),
    "vexseq_snv": (F / "performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv",
                   G38, "variant_key", "pos_hg38", "", "all"),
    "vexseq_del": (F / "mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv", G38, "ID",
                   "pos_hg38", "", "all"),
    "vexseq_g2": (MF / "fig2_mfass_vexseq_mapsy/data/scores/full_set/inputs/vexseq.g2.tsv", G38,
                  "ID", "pos_hg38", "", "all"),
    "fas": (W / "inputs/fas.refined.GRCh38.tsv", G38, "variant_id", "pos_hg38", "", "all"),
}
#: native-scorer tables (``--table``): OpenSplice = the csp052 table, MFASS GRCh37 = csp043's
NATIVE: dict[str, tuple[str, str, Path, Path]] = {
    "opensplice_snv": ("opensplice", "snv", SETS["opensplice_snv"][0], G38),
    "opensplice_del": ("opensplice", "indel", SETS["opensplice_del"][0], G38),
    "mfass": ("mfass", "snv", SETS["mfass"][0], G38),
    "mfass_g37": ("mfass", "snv",
                  MF / "fig2_mfass_vexseq_mapsy/data/scores/full_set/inputs/mfass.grch37.native.tsv",
                  G37),
}
NATIVE_ARMS = {"splicebert.base": "SpliceBERT.SpliceAI-GTEx.{y}.pt",
               "splicebert.lncrna": "csp040.{y}.pt"}
YEARS = (2020, 2021, 2022, 2023, 2024)
PANGOLIN_NETS = [f"pangolin.base.t{t}r{r}" for t in (0, 2, 4, 6) for r in (1, 2, 3)]
PILOT_N = 2_000
N_SHARDS = {"pangolin": 4, "splicebert": 2}

#: FAS lab-scorer families: group -> (env, scorer, members [(name, ckpt)], extra flags)
SAI = [(f"spliceai.base.m{m}", F / f"init/spliceai_m{m}.init.pt") for m in range(1, 6)] + \
      [(f"spliceai.lncrnaFT.m{m}", F / f"spliceai.ss-class.FT/lncrna/m{m}/best.pt")
       for m in range(1, 6)]
PLN = [(f"pangolin.lncrnaFT.r{r}t{t}", F / f"pangolin.ss-class.FT/lncrna/r{r}t{t}/best.pt")
       for r in (1, 2, 3) for t in (0, 2, 4, 6)]
#: wave 2 (FAS): Pangolin-LORIS (LS), SpliceAI mRNA-FT, joint-base (score_arms.sh names / ckpts)
PLS = [(f"pangolin.lncrnaLS.r{r}t{t}", F / f"csp029.lncrna-labelsmooth/results/r{r}t{t}/ls0.05/best.pt")
       for r in (1, 2, 3) for t in (0, 2, 4, 6)]
MRNA = [(f"spliceai.mrnaFT.m{m}", F / f"spliceai.ss-class.FT/mrna/m{m}/best.pt") for m in range(1, 6)]
JB = C / "dev/cisplice-bases/runs"
JOINT = [(f"jointbase.s{s}.ep{e}", JB / f"joint-base.s{s}/joint-base.s{s}.{e}.{v}.pt")
         for s, e, v in ((0, "09", "0.9098-0.6907"), (1, "07", "0.9076-0.6857"),
                         (2, "11", "0.9069-0.6935"), (3, "07", "0.9101-0.6940"),
                         (4, "11", "0.9099-0.6880"))]
FAS_LAB: dict[str, tuple[str, str, list[tuple[str, Path]], list[str]]] = {
    "spliceai": ("torch", "loris_core", SAI, ["--batch-size", "64", "--num-workers", "8"]),
    "pangolin.lncrnaFT": ("torch", "loris_core", PLN, ["--batch-size", "64", "--num-workers", "4"]),
    "ag.base.S16384": ("alphagenome", "loris_core", [
        ("ag.base.S16384", AN / "alphagenome_ft/init/ag.head.S16384.F4096.fp32.init.pt")],
        ["--window", "8192", "--batch-size", "4", "--num-workers", "4"]),
    "ag.decFT.lr5e-4.S16384": ("alphagenome", "loris_core", [
        ("ag.decFT.lr5e-4.S16384", AN / "alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/"
                                         "dec.lr5e-4.S16384/best.lncrna.fp32.pt")],
        ["--window", "8192", "--batch-size", "4", "--num-workers", "4"]),
    "spt.base": ("splicetransformer", "loris_core", [
        ("spt.base", AN / "sptransformer_ft/init/sptransformer.frozen.init.pt")],
        ["--window", "1000", "--batch-size", "8", "--num-workers", "4"]),
    "spt.fullFT.lr1e-4": ("splicetransformer", "loris_core", [
        ("spt.fullFT.lr1e-4", AN / "sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/runs/"
                                   "full.lr1e-4/best.lncrna.pt")],
        ["--window", "1000", "--batch-size", "8", "--num-workers", "4"]),
    **{f"splicebert.base.{y}": ("torch", "splicebert", [
        (f"splicebert.base.{y}",
         AN / f"splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.{y}.ckpt.pt")],
        ["--batch-size", "32", "--num-workers", "4"]) for y in YEARS},
    **{f"splicebert.lncrna.{y}": ("torch", "splicebert", [
        (f"splicebert.lncrna.{y}",
         AN / f"splicebert_ft/csp040.mlm-mrna-lncrna-ft/ckpt_flank0/csp040.seed{y}.flank0.ckpt.pt")],
        ["--batch-size", "128", "--num-workers", "4"]) for y in YEARS},
    # wave 2
    "pangolin.lncrnaLS": ("torch", "loris_core", PLS, ["--batch-size", "64", "--num-workers", "4"]),
    "spliceai.mrnaFT": ("torch", "loris_core", MRNA, ["--batch-size", "64", "--num-workers", "8"]),
    "jointbase": ("torch", "loris_core", JOINT, ["--batch-size", "64", "--num-workers", "8"]),
}


def table_rows(ds: str) -> pl.DataFrame:
    """The rows a lab-style scorer selects for ``ds`` (before shard / limit)."""

    path, _, key, _, filt, subset = SETS[ds]
    df = pl.read_csv(path, separator="\t", infer_schema_length=50_000)
    if filt and subset != "all":
        df = df.filter((pl.col(filt) == "sub") if subset == "snv" else (pl.col(filt) != "sub"))
    return df


def lab_args(ds: str) -> list[str]:
    """``--refined ... --subset`` flags of the lab scorers (and the Pangolin wrapper)."""

    path, genome, key, pos, filt, subset = SETS[ds]
    return ["--refined", str(path), "--genome-h5", str(genome), "--key-col", key,
            "--pos-col", pos, "--snv-filter-col", filt, "--subset", subset]


def pangolin_rows(ds: str, wave: int, pilot: bool) -> list[dict]:
    """Pangolin base calls of one set (OpenSplice: ``N_SHARDS`` shards)."""

    n_tab = table_rows(ds).height
    out = []
    shards = N_SHARDS["pangolin"] if ds.startswith("opensplice") and not pilot else 1
    for i in range(shards):
        sub = "pilot/preds" if pilot else ("preds" if shards == 1
                                           else f"preds/shards/pangolin.s{i}of{shards}")
        d = W / "scores" / ds / sub
        args = [*lab_args(ds), "--batch-size", "16", "--num-workers", "4",
                "--num-shards", str(shards), "--shard-index", str(i), "--out-dir", str(d)]
        n = len(range(i, n_tab, shards))
        if pilot:
            args += ["--limit", str(PILOT_N)]
            n = min(PILOT_N, n_tab)
        out.append(dict(wave=wave, set=ds, group="pangolin.base", env="torch", n_expected=n,
                        outs=[d / f"{m}.tsv" for m in PANGOLIN_NETS], script=PANGOLIN_PY,
                        args=args))
    return out


def native_rows(ds: str, arm: str, wave: int, pilot: bool) -> list[dict]:
    """SpliceBERT native calls of one set and arm (OpenSplice: ``N_SHARDS`` shards)."""

    table, subset, path, genome = NATIVE[ds]
    n_tab = table_rows(ds).height
    shards = N_SHARDS["splicebert"] if table == "opensplice" else 1
    out = []
    for i in range(1 if pilot else shards):
        sub = "pilot/preds" if pilot else ("preds" if shards == 1
                                           else f"preds/shards/splicebert.s{i}of{shards}")
        d = W / "scores" / ds / sub
        args = ["--table", table, "--subset", subset, "--shard", str(i), "--n-shards",
                str(shards), "--refined", str(path), "--genome-h5", str(genome),
                "--member-pattern", NATIVE_ARMS[arm], "--out-prefix", arm, "--out-dir", str(d)]
        n = len(range(i, n_tab, shards))
        if pilot:
            args += ["--limit", str(PILOT_N)]
            n = min(PILOT_N, n)
        out.append(dict(wave=wave, set=ds, group=arm, env="torch", n_expected=n,
                        outs=[d / f"{arm}.{y}.tsv" for y in YEARS], script=NATIVE_PY, args=args))
    return out


def fas_lab_rows(group: str, wave: int, sub: str = "preds") -> dict:
    """One FAS call of a lab-scorer family through the csp043 insertion wrapper."""

    env, scorer, members, extra = FAS_LAB[group]
    d = W / "scores/fas" / sub
    outs = [d / f"{name}.tsv" for name, _ in members]
    args = ["--scorer", scorer, "--ckpt", *(str(c) for _, c in members),
            "--out-tsv", *(str(o) for o in outs), *lab_args("fas"), *extra,
            "--site-halfwidth", "0"]
    return dict(wave=wave, set="fas", group=group, env=env, n_expected=table_rows("fas").height,
                outs=outs, script=INS_PY, args=args)


def build() -> pl.DataFrame:
    """All rows, with bundle (task) ids: pilots bundled per family, full runs per call."""

    bundles: list[list[dict]] = []
    # wave 0: pilots (Pangolin all sets in one bundle; SpliceBERT per arm) + FAS SpliceAI
    bundles.append([r for ds in SETS for r in pangolin_rows(ds, 0, pilot=True)])
    for arm in NATIVE_ARMS:
        bundles.append([r for ds in ("opensplice_snv", "opensplice_del", "mfass")
                        for r in native_rows(ds, arm, 0, pilot=True)])
    bundles.append([fas_lab_rows("spliceai", 0)])
    # wave 1: full runs
    for ds in ("opensplice_snv", "opensplice_del"):
        bundles += [[r] for r in pangolin_rows(ds, 1, pilot=False)]
        for arm in NATIVE_ARMS:
            bundles += [[r] for r in native_rows(ds, arm, 1, pilot=False)]
    bundles.append([r for ds in ("mfass", "mfass_g37") for r in pangolin_rows(ds, 1, False)])
    bundles.append([r for ds in ("vexseq_snv", "vexseq_del", "vexseq_g2", "fas")
                    for r in pangolin_rows(ds, 1, False)])
    for arm in NATIVE_ARMS:
        bundles.append([r for ds in ("mfass", "mfass_g37") for r in native_rows(ds, arm, 1, False)])
    bundles.append([fas_lab_rows("pangolin.lncrnaFT", 1)]
                   + [fas_lab_rows(g, 1) for g in FAS_LAB if g.startswith("splicebert")])
    bundles.append([fas_lab_rows("ag.base.S16384", 1), fas_lab_rows("ag.decFT.lr5e-4.S16384", 1)])
    bundles.append([fas_lab_rows("spt.base", 1), fas_lab_rows("spt.fullFT.lr1e-4", 1)])
    # wave 2: FAS arms outside the FT pairs (tasks 27-29)
    bundles += [[fas_lab_rows(g, 2)] for g in ("pangolin.lncrnaLS", "spliceai.mrnaFT", "jointbase")]

    rows = []
    for task, b in enumerate(bundles):
        assert len({r["wave"] for r in b}) == 1, b
        for r in b:
            rows.append({"task": task, "wave": r["wave"], "set": r["set"], "group": r["group"],
                         "env": r["env"], "n_expected": r["n_expected"],
                         "outs": ",".join(map(str, r["outs"])), "script": str(r["script"]),
                         "args": shlex.join(r["args"])})
    df = pl.DataFrame(rows)
    outs = [o for s in df["outs"] for o in s.split(",")]
    assert len(outs) == len(set(outs)), "two calls write the same output"
    return df


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(W / "tasks.tsv"))
    args = parser.parse_args()
    out = Path(os.path.expanduser(args.out))
    log = W / "logs" / f"build_tasks.{time.strftime('%Y%m%d_%H%M%S')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    for p in [s[0] for s in SETS.values()] + [n[2] for n in NATIVE.values()]:
        assert p.exists(), p
    for g, (_, _, members, _) in FAS_LAB.items():
        for _, c in members:
            assert c.exists(), (g, c)
    df = build()
    df.write_csv(out, separator="\t")
    for w, g in df.group_by("wave", maintain_order=True):
        LOGGER.info("wave %d: tasks %d-%d (%d calls): %s", w[0], g["task"].min(), g["task"].max(),
                    g.height, ", ".join(f"{t}:{s}/{gr}" for t, s, gr in
                                        g.select("task", "set", "group").iter_rows()))
    LOGGER.info("wrote %s (%d calls, %d tasks)", out, df.height, df["task"].n_unique())


if __name__ == "__main__":
    main()
