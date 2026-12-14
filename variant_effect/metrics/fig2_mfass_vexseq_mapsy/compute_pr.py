#!/usr/bin/env python3
"""COMPUTE: SDV precision-recall (auPRC + curves) per region, MFASS or Vex-seq.

For every panel of ``style.ROWS`` of ``--dataset`` (variant class x region, "all" =
regions pooled) and every model of ``style.ALL_MODELS`` (``MODELS`` + the extended
base vs lncRNA-FT pairs of ``style.FT_PAIRS``) it computes the SDV auPRC over all
variants of the panel (no per-exon median, no bootstrap) and the PR curve behind it.
Vex-seq's auPRC is no longer plotted (retired 2026-10-21; Vex-seq is shown as ρ) but is
still written, since ``--dataset vexseq`` also runs the Vex-seq score-source checks.

* auPRC: ``calculate_metrics`` of the analysis repo's ``compute_group_metrics.py``
  (``METRICS_SCRIPT``, imported read-only; its ``main()`` is guarded), with
  ``min_class_count=1`` so every panel has a value; scores are oriented by
  ``orient_scores`` (the auPRC ranks the loss-positive score).
* Curve: sklearn ``precision_recall_curve`` on the same loss score, kept at the points
  where recall increases (plus the (0, 1) start). Those are exactly the terms of average
  precision, sum((R_k - R_k-1) * P_k), so a step plot ("steps-pre") of the kept points
  integrates to the auPRC (asserted).
* SDV: measured ΔΨ <= -50 pp for MFASS (= the repo's ``sdv`` / ``strong_lof``), <= -20 pp
  for Vex-seq (the repo convention; <= -50 leaves 37 SDVs). Both asserted against ``sdv``.
* Region: MaxEntScan ``partition_expr()`` (``cutoffs.default.json``), deletions with
  ``var_len_col="del_len"``. MFASS is checked against the spine's ``partition_maxentscan``.

Sources (analysis repo, read-only):

* SNVs (MFASS 27,642; Vex-seq 1,971 = SNVs + 11 MNVs stored as their single changed base):
  ``performance-by-variant-type/results/<ds>/grouped_variants.parquet`` (variants) and
  ``.../predictions/predictions.parquet`` (the 6 SpliceAI / Pangolin arm ensembles; the
  MFASS spine is built from the same two files). AlphaGenome / SpliceTransformer: the
  lab's re-scores ``{alphagenome,sptransformer}_ft/mpra-eval/eval_<ds>/preds/``.
  SpliceBERT (``SPLICEBERT``, base = the 5 GTEx (mRNA) models, lncRNA-FT = mlm-mrna-lncrna-ft,
  those 5 models fine-tuned on lncRNA, ``splicebert_ft/csp040.mlm-mrna-lncrna-ft``; member
  means): MFASS = the native 900/300 scorer for both (this folder's
  ``data/scores/mfass_splicebert_native/``, copies of that folder's ``preds/mfass/``,
  ``SOURCE.md``); Vex-seq = the lab's 1024-nt scorer, base = this folder's csp037
  (``score_vexseq_splicebert.sh``), FT = that folder's ``preds_lab/ens/vexseq_{snv,del}/``.
  Until 2026-10-26 (backup 8634c72) lncRNA-FT = the 5 csp002 seeds (mlm-lncrna-ft) and MFASS
  = the lab scorer (``splicebert_ft/eval_mfass.v0/preds/{gtex,lncrnaFT}.ens.tsv``).
* Vex-seq deletions (75; the 9 insertions have no scorer): ``eval_vexseq_del/inputs/``.
  SpliceAI / Pangolin FT ensembles = mean of the csp001 members in ``eval_vexseq_del/preds/``
  (as ``gather_predictions.py`` builds the SNV ensembles); Pangolin base = the official
  GRCh37 bundle's ``ens12__exon_site_score`` (the SNV parquet's source); AlphaGenome /
  SpliceTransformer = this folder's csp030 re-scores (``score_vexseq_del.sbatch``); their
  lncRNA fine-tunes (``style.FT_PAIRS``) = csp036 (``score_vexseq_del_ft.sbatch``);
  SpliceBERT = csp037.
* SpliceAI2 (SNVs and deletions): the official CLI (checkpoints ``_01`` + ``_02``,
  Illumina's exact-site rule, inclusion-positive), this repo's ``supplementary_materials/
  spliceai2-eval/scores/<ds>.spliceai2_cli_scores.tsv.gz`` (git-ignored, internal licence).
* joint-base (``style.JOINTBASE``, csp038; opt-in, ``--with-jointbase``): member means of the
  5 seeds, inclusion-positive (``JOINTBASE_SCORES``): MFASS = the analysis repo's
  ``dev/cisplice-bases/mpra-eval/eval_mfass/preds/joint-base.gmean.ens.tsv``, Vex-seq SNVs /
  deletions = ``../extended_fig_joint_base/data/scores/vexseq/`` (its ``score_all.sh``). The
  flag appends it to ``ALL_MODELS`` and needs an ``--outdir`` other than this folder's
  ``data/compute``; without it nothing is read from there and every output is unchanged.
* lncRNA-only (``style.LNCBASE``, csp040; opt-in, ``--with-lncbase``, as joint-base): member
  means of the 5 seeds, inclusion-positive (``LNCBASE_SCORES``), all in
  ``../extended_fig_lncRNA-only/data/scores/{mfass,vexseq}/`` (its ``score_all.sh``).

``--dataset vexseq`` also checks the deletion-score construction on the SNVs: member
means of ``raw_csp001`` and the bundle reproduce the parquet's ensembles, and csp030's /
csp036's 50 re-scored SNVs match the existing AlphaGenome / SpliceTransformer (base / FT) SNV
scores, csp037's 50 re-scored MFASS SNVs match the lab-scorer SpliceBERT base MFASS scores, the
SpliceBERT lncRNA-FT Vex-seq ensembles equal their 5 members' mean, and the
SpliceAI2 CLI ranks the SNVs like the manuscript scorer (Spearman > 0.95). The SpliceAI /
Pangolin auPRCs are checked against the analysis repo's own tables (``REF_MASTER``,
``REF_REGION``).

Full sets (csp043, ``--dataset mfass_full | vexseq_full``; ``FULL_SETS``): every MFASS
(27,733, 1,050 SDVs) / Vex-seq (2,055 = SNVs / MNVs + deletions + insertions, 132 SDVs)
variant, regions pooled (``all`` only, no per-region results). The variants the other sets
leave out (``data/scores/full_set/excluded_variants.tsv``: MFASS's 91 ref != GRCh38 SNVs, scored
on GRCh37; Vex-seq's 9 insertions) are scored by ``score_full_set.sh`` / ``.sbatch`` (member
means of ``FULL_MEMBERS``; Pangolin base = the official hg19 bundles; SpliceAI2 = the csp043
GRCh37 CLI file / the Vex-seq CLI file); every other variant keeps its existing score (an
existing 27,733-row MFASS file's GRCh38 scores of the 91 are dropped). Checks: the variants and
scores of the full set restricted to the base set equal the base set's bit for bit, and so do
its auPRCs (``check_full_restricted``: the base set's tables in this folder's
``data/compute``; joint-base / lncRNA-only rows in ``--outdir``'s); the MFASS bundle reproduces
the parquet's ``pangolin.base.ens12``. The REF_MASTER / spine / region checks stay on the base
sets.

Writes ``<outdir>/<ds>.auprc.tsv`` (dataset, class, region, model, auprc, n, n_sdv,
prevalence), ``<ds>.pr_curves.tsv`` (dataset, class, region, model, recall, precision) and
a timestamped log beside them. ``import_script`` / ``partition_expr`` are copied from
``fig2_opensplice_performance/compute_performance.py``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import logging
import os
import re
import shlex
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (ALL_MODELS, ANALYSIS, HERE, JOINT_DIR, JOINTBASE, LNC_DIR,  # noqa: E402
                   LNCBASE, ROWS, SDV_PP)

LOGGER = logging.getLogger("compute_pr")
FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
PBV = FT / "performance-by-variant-type"
METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "helpers/compute_group_metrics.py"  # release copy
PARTITION_SKILL = Path(__file__).resolve().parents[1] / "partition/loris_partition_variants"  # release
RESCORED: dict[str, str] = {  # model -> lab re-score of the SNVs (dataset filled in)
    "ag.base.S16384": "analysis/alphagenome_ft/mpra-eval/eval_{ds}/preds/ag.base.S16384.tsv",
    "spt.base": "analysis/sptransformer_ft/mpra-eval/eval_{ds}/preds/spt.base.tsv",
    "ag.decFT.lr5e-4.S16384":
        "analysis/alphagenome_ft/mpra-eval/eval_{ds}/preds/ag.decFT.lr5e-4.S16384.tsv",
    "spt.frozenFT.lr3e-4":
        "analysis/sptransformer_ft/mpra-eval/eval_{ds}/preds/spt.frozenFT.lr3e-4.tsv",
    "spt.fullFT.lr1e-4": "analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/"
        "mpra-eval/eval_{ds}/preds/spt.fullFT.lr1e-4.tsv",
}
RESCORED_KEY: dict[str, str] = {"mfass": "id", "vexseq": "variant_key"}
RESCORE_TOL: dict[str, float] = {"spt.frozenFT.lr3e-4": 2e-2,  # snv50 max |Δ|; others 1e-2
                                  "spt.fullFT.lr1e-4": 2e-2}
SB_ENS_TOL = 1e-6  # SpliceBERT lncRNA-FT Vex-seq ensemble vs its member mean (text round trip)
DEL_DIR = FT / "mpra-eval/eval_vexseq_del"
DEL_TABLE = DEL_DIR / "inputs/vexseq.deletions.tsv"  # 75 deletions, key ID
SNV_MEMBERS = PBV / "results/vexseq/predictions/raw_csp001"  # csp001 members, SNVs
PANGOLIN_BUNDLE = Path(os.path.expanduser(
    "~/Documents/tsplice/benchmarks/vexseq/predictions/"
    "pangolin_v2_prob.12single_ens12.wide.tsv.gz"))  # official Pangolin, GRCh37, key ID
CSP030 = HERE / "data/scores/vexseq_del/preds"  # AlphaGenome / SpliceTransformer deletions
CSP036 = HERE / "data/scores/vexseq_del_ft/preds"  # their lncRNA fine-tunes' deletions
RESCORED_DEL: dict[str, Path] = {  # model -> preds dir of <model>.{deletions,snv50}.tsv
    "ag.base.S16384": CSP030, "spt.base": CSP030,
    "ag.decFT.lr5e-4.S16384": CSP036, "spt.frozenFT.lr3e-4": CSP036, "spt.fullFT.lr1e-4": CSP036,
}
CSP037 = HERE / "data/scores/vexseq_splicebert/preds"  # SpliceBERT, Vex-seq + mfass50
SB_MFASS = ANALYSIS / "analysis/splicebert_ft/eval_mfass.v0/preds"  # lab scorer (check only)
# SpliceBERT mlm-mrna-lncrna-ft (the GTEx models fine-tuned on lncRNA)
SB_FT = ANALYSIS / "analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
SB_MFASS_NATIVE = HERE / "data/scores/mfass_splicebert_native"  # copies of SB_FT's, SOURCE.md
SB_FT_VEXSEQ = SB_FT / "preds_lab"  # lab scorer: ens/vexseq_<c>/ + members vexseq_<c>/
SPLICEBERT: dict[tuple[str, str, str], Path] = {  # (model, ds, class) -> member-mean scores
    **{(f"splicebert.{arm}.ens", "mfass", "snv"): SB_MFASS_NATIVE / f"splicebert.{arm}.ens.tsv"
       for arm in ("base", "lncrna")},
    **{("splicebert.base.ens", "vexseq", c): CSP037 / f"splicebert.base.ens.{name}.tsv"
       for c, name in (("snv", "snv"), ("del", "deletions"))},
    **{("splicebert.lncrna.ens", "vexseq", c):
       SB_FT_VEXSEQ / f"ens/vexseq_{c}/splicebert.mlm-mrna-lncrna-ft.ens.tsv"
       for c in ("snv", "del")},
}
CSP038 = JOINT_DIR / "data/scores/vexseq"  # joint-base Vex-seq (score_all.sh there)
JOINTBASE_SCORES: dict[tuple[str, str, str], Path] = {  # as SPLICEBERT; --with-jointbase only
    (JOINTBASE, "mfass", "snv"):
        ANALYSIS / "dev/cisplice-bases/mpra-eval/eval_mfass/preds/joint-base.gmean.ens.tsv",
    (JOINTBASE, "vexseq", "snv"): CSP038 / "jointbase.ens.snv.tsv",
    (JOINTBASE, "vexseq", "del"): CSP038 / "jointbase.ens.deletions.tsv",
}
CSP040 = LNC_DIR / "data/scores"  # lncRNA-only MFASS / Vex-seq (score_all.sh there)
LNCBASE_SCORES: dict[tuple[str, str, str], Path] = {  # as SPLICEBERT; --with-lncbase only
    (LNCBASE, "mfass", "snv"): CSP040 / "mfass/lncbase.ens.tsv",
    (LNCBASE, "vexseq", "snv"): CSP040 / "vexseq/lncbase.ens.snv.tsv",
    (LNCBASE, "vexseq", "del"): CSP040 / "vexseq/lncbase.ens.deletions.tsv",
}
SPINE =FT / "mpra-arm-summary/mfass/spine.parquet"
SPLICEAI2 = "spliceai2.base.ens"
# official CLI + manuscript-scorer SpliceAI2 scores; git-ignored (internal licence)
SPLICEAI2_DIR = HERE.parents[1] / "supplementary_materials/spliceai2-eval/scores"
SPLICEAI2_FULL = SPLICEAI2_DIR / "mfass_grch37.spliceai2_cli_scores.tsv.gz"  # csp043, the 91
REF_MASTER = ANALYSIS / "analysis/comparative-analysis/model_performance_master.tsv"
REF_REGION = FT / "mpra-arm-summary/mfass/performance/region_maxentscan.metrics.tsv"
ARM_FILE: dict[str, str] = {"base": "base", "mrna": "mrnaFT", "lncrna": "lncrnaFT"}
N_MEMBERS: dict[str, int] = {"spliceai": 5, "pangolin": 12}
# csp043 full sets (pooled only): dataset -> (base dataset, variant classes pooled), its class
FULL_SETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "mfass_full": ("mfass", ("snv",)), "vexseq_full": ("vexseq", ("snv", "del", "ins"))}
FULL_CLASS: dict[str, str] = {"mfass_full": "snv", "vexseq_full": "snv+del+ins"}
FULL_DIR = HERE / "data/scores/full_set"  # build_full_inputs.py + score_full_set.{sh,sbatch}
FULL_EXCLUDED = FULL_DIR / "excluded_variants.tsv"  # the 91 + 9 variants csp043 scored
BASE_COMPUTE = HERE / "data" / "compute"  # base-set tables of the full-set checks (--exact: .exact)
# --exact (csp052 round 2, use_exact()): exact-site inputs; checks against ±3 references log only
EXACT = False
NO_EXACT: tuple[str, ...] = ("spliceai.mrna.ens", "pangolin.mrna.ens12")  # no exact scores
# model -> stem regex of its csp043 member files (FULL_DIR/<base>/preds/<stem>.tsv, first
# column = key, ``score`` inclusion-positive); ensemble = member mean. SpliceBERT base: native
# ``mlm-mrna-ft`` on MFASS, the lab scorer's ``base`` on Vex-seq (as the existing scores).
FULL_MEMBERS: dict[str, str] = {
    "spliceai.base.ens": r"spliceai\.base\.m[1-5]",
    "spliceai.mrna.ens": r"spliceai\.mrnaFT\.m[1-5]",
    "spliceai.lncrna.ens": r"spliceai\.lncrnaFT\.m[1-5]",
    "pangolin.mrna.ens12": r"pangolin\.mrnaFT\.r[1-3]t[0246]",
    "pangolin.lncrna.ens12": r"pangolin\.lncrnaFT\.r[1-3]t[0246]",
    "splicebert.base.ens": r"splicebert\.(mlm-mrna-ft|base)\.20\d\d",
    "splicebert.lncrna.ens": r"splicebert\.mlm-mrna-lncrna-ft\.20\d\d",
    JOINTBASE: r"joint-base\.s[0-4]\.ep\d\d",
    LNCBASE: r"lncbase\.s[0-4]",
    **{m: re.escape(m) for m in ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "ag.base",
                                 "ag.decFT.lr5e-4", "spt.base", "spt.frozenFT.lr3e-4",
                                 "spt.fullFT.lr1e-4")},
}
N_FULL_MEMBERS: dict[str, int] = {"spliceai": 5, "pangolin": 12, "splicebert": 5,
                                  "jointbase": 5, "lncbase": 5}  # model family -> n; else 1
PANGOLIN_BUNDLE_MFASS = Path("/data1/Documents/tsplice/benchmarks/mfass/predictions/"
                             "pangolin_v2_prob.12single_ensembles.wide.tsv.gz")  # hg19, key id
EXPECTED: dict[tuple[str, str, str], tuple[int, int]] = {  # (ds, class, region) -> (n, SDVs)
    ("mfass", "snv", "all"): (27_642, 1_048), ("mfass", "snv", "exonic"): (12_778, 378),
    ("mfass", "snv", "splice_site"): (5_365, 573), ("mfass", "snv", "intronic"): (9_499, 97),
    ("vexseq", "snv", "all"): (1_971, 127), ("vexseq", "snv", "exonic"): (961, 57),
    ("vexseq", "snv", "splice_site"): (373, 57), ("vexseq", "snv", "intronic"): (637, 13),
    ("vexseq", "del", "all"): (75, 5),
    ("mfass_full", "snv", "all"): (27_733, 1_050),
    ("vexseq_full", "snv+del+ins", "all"): (2_055, 132),
}


def use_exact(*modules: ModuleType) -> tuple[str, ...]:
    """``--exact`` (csp052 round 2): read the exact-site small-set inputs of ``../exact_inputs.py``.

    Swaps this module's root constants for their twins (``PBV``, ``DEL_DIR``, ``RESCORED``,
    ``RESCORED_DEL``, ``FULL_DIR``; ``PARTITION_SKILL`` = ``LEGACY_PARTITION``, the a_ex = d_ex = 3
    cut-offs of the stored tables) and rebuilds the values derived from them at import
    (``DEL_TABLE``, ``SNV_MEMBERS``, ``SPLICEBERT``, ``SB_FT_VEXSEQ``, ``FULL_EXCLUDED``);
    ``METRICS_SCRIPT`` (code) is kept. The full-set checks then compare against
    ``data/compute.exact`` (``BASE_COMPUTE``) and the checks against ±3 references log only
    (``EXACT``). A module of ``modules`` with ``CSP031`` (compute_mapsy) gets the MaPSy twins
    (``PREDS_DIR``, ``CSP031``, ``SPLICEBERT_MAPSY``, ``FT_PAIR_MAPSY``; its ``EVAL_SCRIPT`` is
    kept). ``NO_EXACT`` models are dropped from ``ALL_MODELS`` / ``MODELS`` here and in every
    module of ``modules`` that bound them (logged once each).

    Parameters
    ----------
    *modules
        The other modules of the run (compute_mapsy, compute_corr).

    Returns
    -------
    tuple of str
        This module's ``ALL_MODELS`` after the drop.
    """

    global EXACT, PBV, DEL_DIR, DEL_TABLE, SNV_MEMBERS, RESCORED, RESCORED_DEL, SPLICEBERT
    global SB_FT_VEXSEQ, FULL_DIR, FULL_EXCLUDED, PARTITION_SKILL, BASE_COMPUTE
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import exact_inputs as ei

    ei.check()
    EXACT = True
    PBV, DEL_DIR, FULL_DIR = ei.PBV_SMALL, ei.DEL_DIR_SMALL, ei.FULL_DIR_SMALL
    RESCORED, RESCORED_DEL = dict(ei.RESCORED_SMALL), dict(ei.RESCORED_DEL_SMALL)
    PARTITION_SKILL = ei.LEGACY_PARTITION
    DEL_TABLE = DEL_DIR / "inputs/vexseq.deletions.tsv"
    SNV_MEMBERS = PBV / "results/vexseq/predictions/raw_csp001"
    SPLICEBERT, SB_FT_VEXSEQ = dict(ei.SPLICEBERT_SMALL), ei.SB_LAB_SMALL
    FULL_EXCLUDED = FULL_DIR / "excluded_variants.tsv"
    BASE_COMPUTE = HERE / "data" / "compute.exact"
    class_keys.cache_clear()
    LOGGER.info("--exact: inputs from %s (PBV %s, DEL_DIR %s, FULL_DIR %s, partition %s); "
                "full-set checks vs %s; ±3 reference checks log only", ei.SMALL, PBV, DEL_DIR,
                FULL_DIR, PARTITION_SKILL, BASE_COMPUTE)
    dropped: dict[str, None] = {}
    for mod in (sys.modules[__name__], *modules):
        for name in ("ALL_MODELS", "MODELS"):
            if hasattr(mod, name):
                dropped |= dict.fromkeys(m for m in getattr(mod, name) if m in NO_EXACT)
                setattr(mod, name, tuple(m for m in getattr(mod, name) if m not in NO_EXACT))
        if hasattr(mod, "CSP031"):  # compute_mapsy
            mod.PREDS_DIR, mod.CSP031 = ei.MAPSY_PREDS, ei.MAPSY_MEMBERS
            mod.SPLICEBERT_MAPSY = dict(ei.SPLICEBERT_MAPSY_SMALL)
            mod.FT_PAIR_MAPSY = dict(ei.FT_PAIR_MAPSY)
            LOGGER.info("--exact: MaPSy preds %s, members %s", mod.PREDS_DIR, mod.CSP031)
    for model in dropped:
        LOGGER.info("--exact: %s dropped (no exact scores)", model)
    return ALL_MODELS


def check_ref(ok: bool, what: object) -> None:
    """Assert a check against a ±3 reference table / file; under ``--exact`` log a miss only."""

    if not EXACT:
        assert ok, what
    elif not ok:
        LOGGER.warning("--exact: differs from the ±3 reference (log only): %s", what)


def import_script(name: str, path: Path) -> ModuleType:
    """Import a Python file as a module (read-only; no ``sys.path`` change)."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


def partition_expr(var_len_col: str | None) -> pl.Expr:
    """MaxEntScan-mode region expression from the partition skill (imported read-only)."""

    path = PARTITION_SKILL / "scripts" / "partition_variants.py"
    mod = import_script("partition_variants", path)
    cut = json.loads((PARTITION_SKILL / "cutoffs.default.json").read_text())
    assert cut["mode"] == "maxentscan", cut
    LOGGER.info("partition: %s, cutoffs %s, var_len_col=%s", path,
                {k: cut[k] for k in ("a_ex", "a_in", "d_ex", "d_in")}, var_len_col)
    return mod.partition_expr("dist_to_acceptor", "dist_to_donor", cut,
                              var_len_col=var_len_col)


def load_variants(ds: str, vclass: str) -> pl.DataFrame:
    """Variants of one dataset / class with region, measured ΔΨ and SDV label.

    Returns
    -------
    pl.DataFrame
        variant_key, exon_key, region, delta_psi_pct, sdv.
    """

    sdv = (pl.col("delta_psi_pct") <= SDV_PP[ds]).alias("sdv")
    if vclass == "snv":
        path = PBV / f"results/{ds}/grouped_variants.parquet"
        raw = pl.read_parquet(path)
        assert (raw["ref"].str.len_chars() == 1).all() and (raw["alt"].str.len_chars() == 1).all()
        assert raw.select((pl.col("sdv") == sdv).all()).item(), f"{ds}: sdv != ΔΨ <= {SDV_PP[ds]}"
        out = raw.select("variant_key", "exon_key", partition_expr(None).alias("region"),
                         "delta_psi_pct", sdv)
    else:  # Vex-seq deletions; exon key = the SNVs' (Vex-seq's hg19 exon), for compute_corr
        path = DEL_TABLE
        raw = (pl.read_csv(path, separator="\t", infer_schema_length=0)
               .with_columns(pl.col("delta_psi_pct", "dist_to_acceptor", "dist_to_donor")
                             .cast(pl.Float64),
                             (pl.col("ref").str.len_chars() - pl.col("alt").str.len_chars())
                             .alias("del_len")))
        assert (raw["del_len"] > 0).all() and (raw["alt"].str.len_chars() == 1).all()
        out = raw.select(pl.col("ID").alias("variant_key"),
                         pl.concat_str("seqnames", "start", "end", separator=":")
                         .alias("exon_key"),
                         partition_expr("del_len").alias("region"), "delta_psi_pct", sdv)
        LOGGER.info("deletion lengths: %s", dict(raw.group_by("del_len").len().sort("del_len")
                                                 .iter_rows()))
    assert out["variant_key"].is_unique().all()
    assert out.null_count().sum_horizontal().item() == 0
    LOGGER.info("%s %s: %s variants (%s SDVs) from %s; regions %s", ds, vclass,
                f"{out.height:,}", f"{out['sdv'].sum():,}", path,
                dict(out.group_by("region").agg(pl.len(), pl.col("sdv").sum())
                     .select("region", pl.concat_list("len", "sdv")).iter_rows()))
    return out


def member_mean(directory: Path, model: str, key: str) -> pl.DataFrame:
    """Ensemble = mean of the csp001 member score files of ``model`` (as gather_predictions).

    Returns
    -------
    pl.DataFrame
        variant_key, score (inclusion-positive).
    """

    family, arm, _ = model.split(".")
    pat = re.compile(rf"^{family}\.{ARM_FILE[arm]}\.(m[1-5]|r[1-3]t[0-7])\.tsv$")
    paths = sorted(p for p in directory.glob("*.tsv") if pat.match(p.name))
    assert len(paths) == N_MEMBERS[family], (model, [p.name for p in paths])
    stacked = pl.concat([pl.read_csv(p, separator="\t", columns=[key, "score"])
                         for p in paths])
    out = stacked.group_by(key).agg(pl.col("score").mean(), pl.len().alias("k"))
    assert (out["k"] == len(paths)).all(), model
    return out.select(pl.col(key).alias("variant_key"), "score")


def load_bundle() -> pl.DataFrame:
    """Official Pangolin ens12 score (``loss_positive``) of every Vex-seq variant."""

    return (pl.read_csv(PANGOLIN_BUNDLE, separator="\t", comment_prefix="#",
                        columns=["ID", "ens12__exon_site_score"])
            .select(pl.col("ID").alias("variant_key"),
                    pl.col("ens12__exon_site_score").cast(pl.Float64).alias("score")))


def load_spliceai2(ds: str) -> pl.DataFrame:
    """Official SpliceAI2 CLI score (``inclusion_positive``) of every variant of ``ds``.

    Returns
    -------
    pl.DataFrame
        variant_key, score.
    """

    path = SPLICEAI2_DIR / f"{ds}.spliceai2_cli_scores.tsv.gz"
    return (pl.read_csv(path, separator="\t", columns=["variant_id", "score"],
                        schema_overrides={"variant_id": pl.String})
            .rename({"variant_id": "variant_key"}))


def load_scores(ds: str, vclass: str, model: str) -> tuple[pl.DataFrame, str, str]:
    """Scores of one model for one dataset / class.

    Returns
    -------
    tuple
        (variant_key, score) frame, its ``score_direction`` and the source (for the log).
    """

    if ds in FULL_SETS:
        return load_full_scores(ds, model)
    if model == SPLICEAI2:  # one CLI file per dataset, SNVs and deletions
        return load_spliceai2(ds), "inclusion_positive", \
            str(SPLICEAI2_DIR / f"{ds}.spliceai2_cli_scores.tsv.gz")
    member_means = SPLICEBERT | JOINTBASE_SCORES | LNCBASE_SCORES  # keyed by (model, ds, class)
    if (model, ds, vclass) in member_means:
        path = member_means[(model, ds, vclass)]
        key = "ID" if vclass == "del" else RESCORED_KEY[ds]
        pred = pl.read_csv(path, separator="\t", columns=[key, "score"],
                           schema_overrides={key: pl.String})
        return pred.rename({key: "variant_key"}), "inclusion_positive", str(path)
    if vclass == "del":
        if model in RESCORED:
            path = RESCORED_DEL[model] / f"{model}.deletions.tsv"
            pred = pl.read_csv(path, separator="\t", columns=["ID", "score"]).rename(
                {"ID": "variant_key"})
            return pred, "inclusion_positive", str(path)
        if model == "pangolin.base.ens12":
            return load_bundle(), "loss_positive", str(PANGOLIN_BUNDLE)
        return member_mean(DEL_DIR / "preds", model, "ID"), "inclusion_positive", \
            f"mean of csp001 members in {DEL_DIR / 'preds'}"
    if model in RESCORED:
        path = ANALYSIS / RESCORED[model].format(ds=ds)
        pred = pl.read_csv(path, separator="\t", columns=[RESCORED_KEY[ds], "score"],
                           schema_overrides={RESCORED_KEY[ds]: pl.String})
        return pred.rename({RESCORED_KEY[ds]: "variant_key"}), "inclusion_positive", str(path)
    path = PBV / f"results/{ds}/predictions/predictions.parquet"
    pred = (pl.scan_parquet(path).filter(pl.col("model") == model)
            .select("variant_key", "score", "score_direction").collect())
    directions = pred["score_direction"].unique().to_list()
    assert len(directions) == 1, directions
    return pred.select("variant_key", "score"), directions[0], str(path)


@functools.cache
def class_keys(ds: str, vclass: str) -> pl.DataFrame:
    """variant_key of one base dataset / class (``load_variants``, cached)."""

    return load_variants(ds, vclass).select("variant_key")


def full_new(base: str) -> pl.DataFrame:
    """The csp043 rows of a base dataset (``FULL_EXCLUDED``).

    Returns
    -------
    pl.DataFrame
        variant_key, exon_key, delta_psi_pct, sdv, class.
    """

    t = pl.read_csv(FULL_EXCLUDED, separator="\t").filter(pl.col("dataset") == base)
    sdv = pl.col("delta_psi_pct") <= SDV_PP[base]
    assert t.select((pl.col("sdv") == sdv).all()).item(), base
    return t.select(pl.col("id").alias("variant_key"), pl.col("exon").alias("exon_key"),
                    "delta_psi_pct", sdv.alias("sdv"), "class")


def load_full_variants(ds: str) -> pl.DataFrame:
    """Every variant of a full set: the base set's classes + its csp043 rows (no region).

    Returns
    -------
    pl.DataFrame
        variant_key, exon_key, delta_psi_pct, sdv, class.
    """

    base, classes = FULL_SETS[ds]
    parts = [load_variants(base, c).drop("region").with_columns(pl.lit(c).alias("class"))
             for c in classes if c != "ins"]
    out = pl.concat([*parts, full_new(base)])
    assert out["variant_key"].is_unique().all() and out.null_count().sum_horizontal().item() == 0
    LOGGER.info("%s: %s variants (%s SDVs), by class %s; csp043 rows from %s", ds,
                f"{out.height:,}", f"{out['sdv'].sum():,}",
                dict(out.group_by("class").agg(pl.len(), pl.col("sdv").sum())
                     .select("class", pl.concat_list("len", "sdv")).iter_rows()), FULL_EXCLUDED)
    return out


def load_bundle_mfass() -> pl.DataFrame:
    """Official Pangolin ens12 score (``loss_positive``) of every MFASS variant (hg19)."""

    return (pl.read_csv(PANGOLIN_BUNDLE_MFASS, separator="\t", comment_prefix="#",
                        columns=["id", "ens12__exon_site_score"])
            .select(pl.col("id").alias("variant_key"),
                    pl.col("ens12__exon_site_score").cast(pl.Float64).alias("score")))


def csp043_mean(base: str, model: str) -> pl.DataFrame:
    """Member mean of ``model``'s csp043 files (``FULL_MEMBERS``) over ``base``'s csp043 rows.

    Returns
    -------
    pl.DataFrame
        variant_key, score (inclusion-positive).
    """

    pat = re.compile(rf"^{FULL_MEMBERS[model]}$")
    paths = sorted(p for p in (FULL_DIR / base / "preds").glob("*.tsv") if pat.match(p.stem))
    n_members = N_FULL_MEMBERS.get(model.split(".")[0], 1)
    assert len(paths) == n_members, (model, base, [p.name for p in paths])
    keys = full_new(base).select("variant_key")
    stacked = pl.concat([pl.read_csv(p, separator="\t", infer_schema_length=0)
                         .select(pl.first().alias("variant_key"), pl.col("score").cast(pl.Float64))
                         for p in paths])
    out = (stacked.join(keys, on="variant_key", how="semi").group_by("variant_key")
           .agg(pl.col("score").mean(), pl.len().alias("k")))
    assert out.height == keys.height and (out["k"] == n_members).all(), (model, base, out.height)
    return out.select("variant_key", "score")


def load_full_scores(ds: str, model: str) -> tuple[pl.DataFrame, str, str]:
    """Scores of a full set: the existing ones (every base class) + csp043's for its new rows.

    Existing rows of the new keys (an MFASS file's GRCh38 scores of the 91) are dropped.

    Returns
    -------
    tuple
        (variant_key, score) frame, its ``score_direction`` and the sources (for the log).
    """

    base, classes = FULL_SETS[ds]
    new = full_new(base).select("variant_key")
    frames, directions, sources = [], set(), []
    for c in classes:
        if c == "ins":
            continue
        scores, direction, source = load_scores(base, c, model)
        frames.append(scores.join(class_keys(base, c), on="variant_key", how="semi")
                      .join(new, on="variant_key", how="anti"))
        directions.add(direction)
        sources.append(source)
    if model == "pangolin.base.ens12":
        bundle = load_bundle() if base == "vexseq" else load_bundle_mfass()
        add = bundle.join(new, on="variant_key", how="semi")
        direction, source = "loss_positive", str(PANGOLIN_BUNDLE if base == "vexseq"
                                                 else PANGOLIN_BUNDLE_MFASS)
    elif model == SPLICEAI2:
        add = load_spliceai2(base) if base == "vexseq" else (
            pl.read_csv(SPLICEAI2_FULL, separator="\t", columns=["variant_id", "score"],
                        schema_overrides={"variant_id": pl.String})
            .rename({"variant_id": "variant_key"}))
        add = add.join(new, on="variant_key", how="semi")
        direction = "inclusion_positive"
        source = str(SPLICEAI2_FULL if base == "mfass"
                     else SPLICEAI2_DIR / f"{base}.spliceai2_cli_scores.tsv.gz")
    else:
        add, direction = csp043_mean(base, model), "inclusion_positive"
        source = f"csp043 member mean ({FULL_DIR / base / 'preds'})"
    assert add.height == new.height, (model, add.height, new.height)
    directions.add(direction)
    assert len(directions) == 1, (model, directions)
    out = pl.concat([f.select("variant_key", pl.col("score").cast(pl.Float64))
                     for f in (*frames, add)])
    return out, directions.pop(), " + ".join([*sources, source])


def pr_points(sdv: np.ndarray, loss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PR curve at the recall-increase points, ascending recall, starting at (0, 1)."""

    precision, recall, _ = precision_recall_curve(sdv, loss)
    precision, recall = precision[::-1], recall[::-1]  # sklearn: recall descending
    keep = np.r_[True, np.diff(recall) > 0]
    return recall[keep], precision[keep]


def compute(variants: pl.DataFrame, ds: str, vclass: str, regions: tuple[str, ...],
            mod: ModuleType, models: tuple[str, ...] | None = None
            ) -> tuple[list[dict[str, object]], list[pl.DataFrame]]:
    """auPRC rows and PR curves of every model in every region of one dataset / class.

    ``models`` defaults to ``ALL_MODELS`` (``--with-jointbase``: + ``JOINTBASE``;
    ``--with-lncbase``: + ``LNCBASE``).
    """

    ids = variants.select("variant_key")
    rows: list[dict[str, object]] = []
    curves: list[pl.DataFrame] = []
    for model in ALL_MODELS if models is None else models:
        scores, direction, source = load_scores(ds, vclass, model)
        assert scores["variant_key"].is_unique().all(), model
        points = ids.join(scores, on="variant_key", how="left", validate="1:1")
        missing = points["score"].null_count() + points["score"].is_nan().sum()
        assert missing == 0, f"{model}: {missing} of {ids.height} variants have no score"
        points = variants.join(points, on="variant_key", validate="1:1")
        LOGGER.info("%s %s / %s: %s, %d of %d source rows used (%s)", ds, vclass, model, direction,
                    points.height, scores.height, source)
        for region in regions:
            frame = points if region == "all" else points.filter(pl.col("region") == region)
            auprc, recall, precision = pr_auprc(frame, direction, mod)
            n, n_sdv = frame.height, int(frame["sdv"].sum())
            assert (n, n_sdv) == EXPECTED[(ds, vclass, region)], (ds, vclass, region, n, n_sdv)
            key = {"dataset": ds, "class": vclass, "region": region, "model": model}
            rows.append({**key, "auprc": auprc, "n": n, "n_sdv": n_sdv,
                         "prevalence": n_sdv / n})
            curves.append(pl.DataFrame({"recall": recall, "precision": precision})
                          .with_columns(**{k: pl.lit(v) for k, v in key.items()}))
    return rows, curves


def pr_auprc(frame: pl.DataFrame, direction: str, mod: ModuleType
             ) -> tuple[float, np.ndarray, np.ndarray]:
    """auPRC (``calculate_metrics``) and PR curve of one panel; step sum == auPRC (asserted)."""

    inclusion, loss = mod.orient_scores(frame["score"].to_numpy(), direction)
    sdv = frame["sdv"].to_numpy()
    res = mod.calculate_metrics(inclusion, loss, frame["delta_psi_pct"].to_numpy(),
                                sdv, frame["exon_key"].to_numpy(), 5, 1)
    auprc = res.values["auprc"]
    recall, precision = pr_points(sdv, loss)
    steps = float(np.sum(np.diff(recall) * precision[1:]))
    assert np.isclose(steps, auprc, rtol=0, atol=1e-12), (steps, auprc)
    return auprc, recall, precision


def check_full_restricted(ds: str, variants: pl.DataFrame, mod: ModuleType,
                          models: tuple[str, ...], outdir: Path) -> None:
    """A full set restricted to each base class == the base set, bit for bit.

    Per class: the variants equal ``load_variants``'s; per model, the scores equal
    ``load_scores``'s, and the auPRC and PR curve equal the base set's table (this folder's
    ``data/compute``, ``--exact``: ``data/compute.exact`` = ``BASE_COMPUTE``; ``JOINTBASE`` /
    ``LNCBASE`` rows: ``outdir``'s, the only ones that have them).
    """

    base, classes = FULL_SETS[ds]
    for c in (c for c in classes if c != "ins"):
        old_v = load_variants(base, c).drop("region")
        new_v = (variants.filter(pl.col("class") == c).drop("class")
                 .join(old_v.select("variant_key"), on="variant_key", how="semi"))
        assert new_v.sort("variant_key").equals(old_v.sort("variant_key")), (ds, c)
        for model in models:
            src = outdir if model in (JOINTBASE, LNCBASE) else BASE_COMPUTE
            table = pl.read_csv(src / f"{base}.auprc.tsv", separator="\t")
            curve = (pl.read_csv(src / f"{base}.pr_curves.tsv", separator="\t")
                     .filter((pl.col("class") == c) & (pl.col("region") == "all")
                             & (pl.col("model") == model)))
            ref = table.filter((pl.col("class") == c) & (pl.col("region") == "all")
                               & (pl.col("model") == model))
            assert ref.height == 1, (src, c, model, ref.height)
            full, direction, _ = load_full_scores(ds, model)
            old, old_direction, _ = load_scores(base, c, model)
            a = old_v.join(full, on="variant_key", how="left", validate="1:1")
            b = old_v.join(old, on="variant_key", how="left", validate="1:1")
            assert direction == old_direction, (model, direction, old_direction)
            assert (a["score"] == b["score"].cast(pl.Float64)).all(), (ds, c, model)
            auprc, recall, precision = pr_auprc(a, direction, mod)
            assert auprc == ref["auprc"].item() and a.height == ref["n"].item(), \
                (ds, c, model, auprc, ref["auprc"].item(), a.height, ref["n"].item())
            assert np.array_equal(recall, curve["recall"].to_numpy()) \
                and np.array_equal(precision, curve["precision"].to_numpy()), (ds, c, model)
        LOGGER.info("check: %s restricted to %s %s (%d variants) == %s, bit for bit: the "
                    "variants, and the scores, auPRC and PR curve of %d models", ds, base, c,
                    old_v.height, base, len(models))


def check_mfass_bundle() -> None:
    """The MFASS Pangolin bundle's ens12 score == the parquet's ``pangolin.base.ens12``."""

    ref, _, _ = load_scores("mfass", "snv", "pangolin.base.ens12")
    n, d, med = abs_diff(load_bundle_mfass(), ref)
    LOGGER.info("check pangolin.base.ens12: %s vs the existing MFASS score, n=%d, max |Δ| = %.2e",
                PANGOLIN_BUNDLE_MFASS, n, d)
    assert n == EXPECTED[("mfass", "snv", "all")][0] and d < 1e-12, (n, d)


def abs_diff(a: pl.DataFrame, b: pl.DataFrame) -> tuple[int, float, float]:
    """Inner-join two (variant_key, score) frames: (n joined, max and median |a - b|)."""

    j = a.join(b, on="variant_key", validate="1:1")
    d = (j["score"] - j["score_right"]).abs()
    return j.height, float(d.max()), float(d.median())  # type: ignore[arg-type]


def check_vexseq_sources() -> None:
    """The deletion-score construction reproduces the existing Vex-seq SNV scores.

    Member means and the bundle must match exactly. The GPU re-scores (same scorer,
    checkpoint and geometry) differ only by numerical noise: TF32 convolutions with
    ``cudnn.benchmark`` algorithm choice per batch shape move even the reference-only site
    probabilities by ~1e-3, so they get a 1e-2 tolerance (``RESCORE_TOL``: 2e-2 for the
    SpT fine-tunes, whose reference-only probabilities move by 1.7e-2 under fp16 AMP; the
    frozen FT's max |Δ| is 1.2e-2, median 7e-4). SpliceBERT base is checked on MFASS instead: csp037's
    first 50 MFASS SNVs vs the lab-scorer MFASS ensemble ``SB_MFASS / "gtex.ens.tsv"`` (same
    scorer and checkpoints, so the same 1e-2; the figure's MFASS rows now use the native
    scorer, so not those). SpliceBERT lncRNA-FT (mlm-mrna-lncrna-ft): its Vex-seq SNV +
    deletion ensembles equal the mean of the 5 member files beside them (``SB_FT_VEXSEQ``,
    ``SB_ENS_TOL``). SpliceAI2 has no member files: its
    CLI score (rounded deltas, another site rule) must rank the SNVs like the manuscript
    scorer's ``base.ens`` (Spearman > 0.95), which ties its keys and orientation.
    """

    for model in ALL_MODELS:
        rescore = model in RESCORED or model.startswith("splicebert.")
        if model == SPLICEAI2:
            continue
        if model == "pangolin.base.ens12":
            ref, _, _ = load_scores("vexseq", "snv", model)
            n, d, med = abs_diff(load_bundle(), ref)
            what = "official bundle ens12__exon_site_score"
        elif model in RESCORED:
            ref, _, _ = load_scores("vexseq", "snv", model)
            path = RESCORED_DEL[model] / f"{model}.snv50.tsv"
            rescored = pl.read_csv(path, separator="\t",
                                   columns=["ID", "score"]).rename({"ID": "variant_key"})
            n, d, med = abs_diff(rescored, ref)
            assert n == 50, n
            job = ("exact" if EXACT else "csp030" if RESCORED_DEL[model] == CSP030
                   else "csp036")
            what = f"{job} re-score of 50 SNVs"
        elif model == "splicebert.base.ens":  # csp037's mfass50 vs the lab-scorer MFASS ens
            ref = pl.read_csv(SB_MFASS / "gtex.ens.tsv", separator="\t", columns=["id", "score"],
                              schema_overrides={"id": pl.String})
            path = CSP037 / f"{model}.mfass50.tsv"
            rescored = pl.read_csv(path, separator="\t", columns=["id", "score"],
                                   schema_overrides={"id": pl.String})
            n, d, med = abs_diff(rescored.rename({"id": "variant_key"}),
                                 ref.rename({"id": "variant_key"}))
            assert n == 50, n
            what = "csp037 re-score of the first 50 MFASS SNVs vs eval_mfass.v0's gtex.ens"
        elif rescore:  # SpliceBERT lncRNA-FT: the Vex-seq ensembles = mean of SB_FT's members
            ens = pl.concat([load_scores("vexseq", c, model)[0] for c in ("snv", "del")])
            means = []
            for c, key in (("snv", "variant_key"), ("del", "ID")):
                paths = sorted((SB_FT_VEXSEQ / f"vexseq_{c}").glob(
                    "splicebert.mlm-mrna-lncrna-ft.20[0-9][0-9].tsv"))
                assert len(paths) == 5, paths
                stacked = pl.concat([pl.read_csv(q, separator="\t", columns=[key, "score"],
                                                 schema_overrides={key: pl.String})
                                     for q in paths])
                agg = stacked.group_by(key).agg(pl.col("score").mean(), pl.len().alias("k"))
                assert (agg["k"] == len(paths)).all(), c
                means.append(agg.select(pl.col(key).alias("variant_key"), "score"))
            n, d, med = abs_diff(pl.concat(means), ens)
            assert n == ens.height == sum(m.height for m in means), (n, ens.height)
            what = f"mean of the 5 member files in {SB_FT_VEXSEQ}/vexseq_{{snv,del}}"
        else:
            ref, _, _ = load_scores("vexseq", "snv", model)
            n, d, med = abs_diff(member_mean(SNV_MEMBERS, model, "variant_key"), ref)
            what = "mean of raw_csp001 members"
        LOGGER.info("check %s: %s vs the existing SNV score, n=%d, max |Δ| = %.2e, "
                    "median |Δ| = %.2e", model, what, n, d, med)
        tol = (SB_ENS_TOL if model == "splicebert.lncrna.ens"
               else RESCORE_TOL.get(model, 1e-2) if rescore else 1e-12)
        if model == "splicebert.base.ens":  # --exact: ±3 files on both sides, log only
            check_ref(n >= 50 and d < tol, (model, n, d, tol))
            continue
        assert n >= 50 and d < tol, (model, n, d, tol)
    path = SPLICEAI2_DIR / "vexseq.spliceai2_scores.tsv.gz"
    ref = pl.read_csv(path, separator="\t", columns=["variant_id", "base.ens"])
    j = load_scores("vexseq", "snv", SPLICEAI2)[0].join(
        ref.rename({"variant_id": "variant_key"}), on="variant_key", validate="1:1")
    rho = j.select(pl.corr("score", "base.ens", method="spearman")).item()
    LOGGER.info("check %s: CLI vs the manuscript scorer's base.ens (%s), n=%d SNVs, "
                "Spearman %.3f", SPLICEAI2, path, j.height, rho)
    assert j.height == EXPECTED[("vexseq", "snv", "all")][0] and rho > 0.95, (j.height, rho)


def check_reference(auprc: pl.DataFrame, ds: str) -> None:
    """SpliceAI / Pangolin SNV auPRCs equal the repo's tables (all; MFASS also regions)."""

    master = (pl.read_csv(REF_MASTER, separator="\t", infer_schema_length=0)
              .filter((pl.col("task") == "mpra") & (pl.col("dataset") == ds)
                      & (pl.col("stratum") == "all") & (pl.col("metric") == "sdv_auprc"))
              .select(pl.lit("all").alias("region"),
                      pl.concat_str("family", "arm", "member", separator=".").alias("model"),
                      pl.col("value").cast(pl.Float64).alias("ref")).unique())
    refs = [master]
    if ds == "mfass":
        refs.append(pl.read_csv(REF_REGION, separator="\t", infer_schema_length=0)
                    .filter(pl.col("metric") == "sdv_auprc")
                    .select(pl.col("group").alias("region"),
                            pl.concat_str("family", "arm", "member", separator=".")
                            .alias("model"), pl.col("value").cast(pl.Float64).alias("ref")))
    ref = pl.concat(refs)
    mine = auprc.filter(pl.col("class") == "snv")
    j = mine.join(ref, on=["region", "model"], how="inner", validate="1:1")
    expected = mine.filter((pl.col("model").str.starts_with("spliceai.")
                            | pl.col("model").str.starts_with("pangolin"))
                           & pl.col("region").is_in(ref["region"].unique().implode()))
    assert j.height == expected.height, (j.height, expected.height)
    d = float((j["auprc"] - j["ref"]).abs().max())  # type: ignore[arg-type]
    LOGGER.info("check vs %s%s: %d (region, model) auPRCs, max |Δ| = %.2e", REF_MASTER,
                f" + {REF_REGION}" if ds == "mfass" else "", j.height, d)
    check_ref(d < 1e-9, d)


def check_spine_partition(variants: pl.DataFrame) -> None:
    """My MFASS MaxEntScan regions equal the spine's ``partition_maxentscan``."""

    spine = pl.read_parquet(SPINE, columns=["variant_key", "partition_maxentscan", "sdv"])
    j = variants.join(spine, on="variant_key", validate="1:1")
    assert j.height == variants.height == spine.height, (j.height, spine.height)
    assert (j["region"] == j["partition_maxentscan"]).all() and (j["sdv"] == j["sdv_right"]).all()
    LOGGER.info("check: regions + SDV labels == %s (%d variants)", SPINE, j.height)


def with_jointbase(models: tuple[str, ...], flag: bool, outdir: Path,
                   parser: argparse.ArgumentParser) -> tuple[str, ...]:
    """``models``, + ``JOINTBASE`` if ``flag`` (``--with-jointbase``; also compute_corr / _mapsy).

    The opt-in never writes into this folder's ``data/compute``, which keeps the default
    models: ``outdir`` must be elsewhere (normally ``JOINT_DIR / "data/compute"``).
    """

    if not flag:
        return models
    if outdir.resolve() == HERE / "data" / "compute":
        parser.error(f"--with-jointbase needs an --outdir outside {outdir} "
                     f"(e.g. {JOINT_DIR / 'data' / 'compute'})")
    return (*models, JOINTBASE)


def with_lncbase(models: tuple[str, ...], flag: bool, outdir: Path,
                 parser: argparse.ArgumentParser) -> tuple[str, ...]:
    """``models``, + ``LNCBASE`` if ``flag`` (``--with-lncbase``, csp040; as ``with_jointbase``).

    ``outdir`` must be outside this folder's ``data/compute`` (normally
    ``LNC_DIR / "data/compute"``).
    """

    if not flag:
        return models
    if outdir.resolve() == HERE / "data" / "compute":
        parser.error(f"--with-lncbase needs an --outdir outside {outdir} "
                     f"(e.g. {LNC_DIR / 'data' / 'compute'})")
    return (*models, LNCBASE)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=[*sorted(SDV_PP), *FULL_SETS],
                        help="mfass: SNVs; vexseq: SNVs / MNVs + deletions; mfass_full / "
                             "vexseq_full: every variant, pooled (csp043)")
    parser.add_argument("--outdir", default=None,
                        help="output dir for <ds>.auprc.tsv, <ds>.pr_curves.tsv and the log "
                             "(default data/compute; --exact: data/compute.exact)")
    parser.add_argument("--with-jointbase", action="store_true",
                        help=f"also {JOINTBASE} (csp038; opt-in, needs another --outdir)")
    parser.add_argument("--with-lncbase", action="store_true",
                        help=f"also {LNCBASE} (csp040; opt-in, needs another --outdir)")
    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                        help="csp052 exact-site readout (use_exact(): ../exact_inputs.py twins, "
                             f"without {', '.join(NO_EXACT)}); default --outdir "
                             "data/compute.exact")
    args = parser.parse_args()
    if args.exact and (args.with_jointbase or args.with_lncbase):
        parser.error("--exact: no exact scores for joint-base / lncRNA-only")
    outdir = Path(os.path.expandvars(os.path.expanduser(
        args.outdir or str(HERE / "data" / ("compute.exact" if args.exact else "compute")))))
    models = with_jointbase(ALL_MODELS, args.with_jointbase, outdir, parser)
    models = with_lncbase(models, args.with_lncbase, outdir, parser)
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.dataset}.pr.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("log: %s", log)
    if args.exact:  # before any input is read (no joint-base / lncRNA-only: models = ALL_MODELS)
        models = use_exact()

    mod = import_script("compute_group_metrics", METRICS_SCRIPT)
    LOGGER.info("metrics from %s", METRICS_SCRIPT)
    if args.dataset in ("vexseq", "vexseq_full"):
        check_vexseq_sources()
    rows: list[dict[str, object]] = []
    curves: list[pl.DataFrame] = []
    if args.dataset in FULL_SETS:
        if args.dataset == "mfass_full":
            check_mfass_bundle()
        variants = load_full_variants(args.dataset)
        rows, curves = compute(variants, args.dataset, FULL_CLASS[args.dataset], ("all",), mod,
                               models)
        check_full_restricted(args.dataset, variants, mod, models, outdir)
    for ds, vclass, _, regions in ROWS:
        if ds != args.dataset:
            continue
        variants = load_variants(ds, vclass)
        if ds == "mfass":
            check_spine_partition(variants)
        r, c = compute(variants, ds, vclass, regions, mod, models)
        rows += r
        curves += c
    auprc = pl.DataFrame(rows)
    if args.dataset not in FULL_SETS:
        check_reference(auprc, args.dataset)

    key = ["dataset", "class", "region", "model"]
    out = outdir / f"{args.dataset}.auprc.tsv"
    auprc.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d rows)", out, auprc.height)
    out = outdir / f"{args.dataset}.pr_curves.tsv"
    pl.concat(curves).select(*key, "recall", "precision").write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d points)", out, sum(c.height for c in curves))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        LOGGER.info("auPRC:\n%s", auprc.pivot(on="model", index=["class", "region", "n",
                                                                  "n_sdv"], values="auprc"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
