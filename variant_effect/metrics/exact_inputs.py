"""Path map of the exact-site (csp052) inputs read by every ``--exact`` figure script.

Round 1 (OpenSplice): the block up to ``EXTRA_PREDS``. Round 2 (MFASS / Vex-seq / MaPSy / FAS
deletions): the ``*_SMALL`` block below it. Round 3 (bias statistics, csh019 / csh020 / csp056):
the exact-site shuffle roots ``SHUFFLE_P3NT`` / ``SHUFFLE_LNC_P3NT`` and the extra arms' exact
deletions ``ARM_DEL``, checked by ``check_bias`` / swapped by ``swap_bias``. Round 4 (FAS, every
model; the ±50 readout retired): the csp059 member files ``FAS_PREDS`` / ``FAS_MEMBERS``, checked
by ``check_fas``.

The single place that names an exact-site file. Figure scripts import it with
``sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`` + ``import exact_inputs`` and
swap their module constants for these entries under ``--exact``. To move the csp052 outputs,
change ``EXACT_ROOT`` only.

Exact-site rule = OpenSplice's: each site probability is read at the single annotated base
(acceptor = first exon base, donor = last exon base; ALT = 0 when a deletion removes it),
``--site-halfwidth 0`` of the lab scorer. Every file below uses it, except the two
reference rows noted at ``SPLICEAI2_TSV`` / ``REFINED``. The GNAO1_e2 donor is the fixed one
(``REFINED``) for every re-scored model. The caches are built by
``EXACT_ROOT/figures_exact/{build_exact_caches.py,build_exact_labels.sh}`` (see its README).

Models NOT in the exact caches (``*.mrna.*``, ``spliceai_genome``, ``spliceai_official.ens5``,
joint-base, lncRNA-only, SpliceAI2 single nets, SpliceBERT v1 heads): an ``--exact`` panel that
asks for one fails with a missing-model error by design, unless it reads the model's round-3
``ARM_DEL`` file (OpenSplice deletions only).

Release copy: ``use_release_data(data_dir)`` (scripts given ``--data-dir``) re-points the
OpenSplice entries at frames derived from the release ``data/predictions/`` tables instead of
the csp049 caches (see its docstring).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os
from pathlib import Path

#: csp049 work folder that holds the csp052 scores (tentative location, user 2026-11-16)
EXACT_ROOT = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout"))
CACHE = EXACT_ROOT / "figures_exact" / "caches"
MANUSCRIPT = Path(__file__).resolve().parents[1]

#: OpenSplice table with the GNAO1_e2 donor fixed (only that exon's 777 rows differ)
REFINED = EXACT_ROOT / "inputs" / "opensplice.refined.GRCh38.csp052.tsv"

#: panel -> exact arm-ensemble + member predictions (variant_key, model, score, ...), the
#: schema of compute_performance.PRED. In scope: spliceai.{base,lncrna}.*,
#: pangolin.{base,lncrna}.*
PRED: dict[str, Path] = {
    "snv": CACHE / "snv" / "predictions.parquet",
    "del": CACHE / "del_inputs" / "predictions.parquet",
}

#: stand-in for mpra-eval/eval_opensplice_del/inputs (fig1 deletions.SRC): predictions.parquet,
#: opensplice.mpra.partitioned.parquet, deletion_frame.parquet on the fixed table
SRC = CACHE / "del_inputs"
MPRA = SRC / "opensplice.mpra.partitioned.parquet"
FRAME = SRC / "deletion_frame.parquet"
#: fig1_1nt3nt_deletions/stop_gain.py replayed on SRC
STOP_GAIN = CACHE / "stop_gain" / "stop_gain.tsv"

#: model -> lab-scored exact file (variant_id, score, ...), the schema of
#: compute_performance.LAB_TSV; SpliceBERT = native 900/300 score_exact 5-member means
LAB_TSV: dict[str, Path] = {
    m: CACHE / "lab" / f"{m}.tsv"
    for m in ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base", "spt.fullFT.lr1e-4",
              "splicebert.base.ens", "splicebert.lncrna.ens")
}

#: SpliceAI2 official CLI (Illumina's exact-site rule; reference row, not re-scored). Its
#: GNAO1_e2 rows still use the old donor (donor_score 0): fixed in the randi round.
SPLICEAI2_TSV = (MANUSCRIPT / "supplementary_materials" / "spliceai2-eval" / "scores"
                 / "opensplice.spliceai2_cli_scores.tsv.gz")

#: exact twin of the refP_* columns of performance-by-variant-type/per-exon-delta/results/
#: exon_features.tsv (per-exon WT P = SpliceAI 5-member mean REF donor / acceptor P, base and
#: lnc): exon_key, refP_{donor,acceptor}_{base,lnc}, d_refP_{donor,acceptor} only (the other
#: exon_features columns are readout-independent; join them from the stored file)
WT_P = CACHE / "wt_p" / "exon_refP.exact.tsv"

#: fig1 deletions.EXTRA_PREDS entries that have an exact counterpart
EXTRA_PREDS: dict[str, Path] = {
    "spliceai2.base.ens": SPLICEAI2_TSV,
    "splicebert.base.ens": LAB_TSV["splicebert.base.ens"],
    "ag.base.S16384": LAB_TSV["ag.base.S16384"],
    "spt.base": LAB_TSV["spt.base"],
}


# ---- small sets (csp052 round 2, 2026-11-16): MFASS / Vex-seq / MaPSy / FAS ----------------
# Caches built by EXACT_ROOT/figures_exact/build_exact_small_caches.py (log beside them). Each
# mirrors the stored ±3 file / folder it stands in for (layout, names, key, schema), so
# fig2_mfass_vexseq_mapsy's --exact only re-points its constants. Not re-scored and read
# from the stored files as before (already exact-rule): Pangolin base (official tool; kept
# in the parquets / read from the tsplice bundles), SpliceAI2 CLI (SPLICEAI2_DIR). Absent:
# *.mrna.*, spt.frozenFT.lr3e-4, the 32k AG arm, joint-base, lncRNA-only, SpliceBERT mfass50.
SMALL = CACHE / "small"
_LAB_MODELS = ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base", "spt.fullFT.lr1e-4")

#: twin of performance-by-variant-type (compute_pr.PBV): results/{mfass,vexseq}/
#: predictions/predictions.parquet (spliceai.{base,lncrna}.*, pangolin.lncrna.* exact,
#: pangolin.base.* = stored rows), grouped_variants.parquet (-> stored), and Vex-seq
#: predictions/raw_csp001/ (exact SNV members; compute_pr.SNV_MEMBERS)
PBV_SMALL = SMALL / "pbv"
#: twin of mpra-eval/eval_vexseq_del (compute_pr.DEL_DIR): preds/ = SpliceAI + Pangolin-LORIS
#: deletion members, inputs -> stored (DEL_TABLE = DEL_DIR_SMALL / "inputs/vexseq.deletions.tsv")
DEL_DIR_SMALL = SMALL / "vexseq_del"
#: compute_pr.RESCORED twin: model -> absolute path template, {ds} = mfass | vexseq
RESCORED_SMALL: dict[str, str] = {m: str(SMALL / "rescored" / "{ds}" / f"{m}.tsv")
                                  for m in _LAB_MODELS}
#: compute_pr.RESCORED_DEL twin: model -> dir of <model>.{deletions,snv50}.tsv
RESCORED_DEL_SMALL: dict[str, Path] = {m: SMALL / "rescored_del" for m in _LAB_MODELS}
#: twin of csp040 preds_lab (compute_pr.SB_FT_VEXSEQ, compute_mapsy SB_FT / "preds_lab"):
#: ens/{vexseq_snv,vexseq_del,mapsy}/splicebert.<handle>.ens.tsv + members in {vexseq_snv,...}/
SB_LAB_SMALL = SMALL / "splicebert" / "preds_lab"
#: compute_pr.SPLICEBERT twin, (model, ds, class) -> 5-member exact ensemble (MFASS: native
#: 900/300 score_exact, key id; Vex-seq: lab scorer)
SPLICEBERT_SMALL: dict[tuple[str, str, str], Path] = {
    **{(f"splicebert.{arm}.ens", "mfass", "snv"):
       SMALL / "splicebert" / "mfass_native" / f"splicebert.{arm}.ens.tsv"
       for arm in ("base", "lncrna")},
    **{("splicebert.base.ens", "vexseq", c):
       SMALL / "splicebert" / "vexseq_splicebert" / "preds" / f"splicebert.base.ens.{name}.tsv"
       for c, name in (("snv", "snv"), ("del", "deletions"))},
    **{("splicebert.lncrna.ens", "vexseq", c):
       SB_LAB_SMALL / "ens" / f"vexseq_{c}" / "splicebert.mlm-mrna-lncrna-ft.ens.tsv"
       for c in ("snv", "del")},
}
#: compute_mapsy.SPLICEBERT_MAPSY twin
SPLICEBERT_MAPSY_SMALL: dict[str, Path] = {
    "splicebert.base.ens": SB_LAB_SMALL / "ens" / "mapsy" / "splicebert.mlm-mrna-ft.ens.tsv",
    "splicebert.lncrna.ens": SB_LAB_SMALL / "ens" / "mapsy" / "splicebert.mlm-mrna-lncrna-ft.ens.tsv",
}
#: twin of mapsy_benchmark/preds (compute_mapsy reads BENCH / "preds" / <handle>.tsv):
#: spliceai.{base,lncrna}.ens, spt.base, pangolin.published.ens (<- mapsy_benchmark/
#: pangolin_matched/preds/pangolin.v2.ens.exact.tsv, official v2). No members/ subdir:
#: compute_mapsy.check_sources / check_reference compare against ±3 files (log-only).
MAPSY_PREDS = SMALL / "mapsy" / "preds"
#: compute_mapsy.CSP031 twin: pangolin.lncrnaFT.r*t*, spliceai.{base,lncrnaFT}.m*,
#: ag.base.S16384, ag.decFT.lr5e-4.S16384, spt.fullFT.lr1e-4
MAPSY_MEMBERS = SMALL / "mapsy" / "members"
#: compute_mapsy.FT_PAIR_MAPSY twin
FT_PAIR_MAPSY: dict[str, Path] = {m: MAPSY_MEMBERS / f"{m}.tsv"
                                  for m in ("ag.decFT.lr5e-4.S16384", "spt.fullFT.lr1e-4")}
#: compute_pr.FULL_DIR twin: {mfass,vexseq}/preds/ csp043-named exact members (MFASS SpliceBERT
#: score := score_exact), excluded_variants.tsv + inputs -> stored
FULL_DIR_SMALL = SMALL / "full_set"
#: partition skill snapshot with a_ex = d_ex = 3 (compute_pr.PARTITION_SKILL under --exact):
#: the cut-offs the stored small-set tables were made with ($F README, 2026-11-03 wrapper) and
#: csp049 evaluate.py used; the live skill's cutoffs.default.json is now 2 / 2
LEGACY_PARTITION = Path(__file__).resolve().parent / "partition" / "legacy_partition_a3d3"  # release copy
#: round-1 OpenSplice exact pooled metrics (panel_ft_pairs_heatmap.OPENSPLICE_METRICS,
#: panel_ft_pairs_dumbbell.OPENSPLICE_SRC)
OPENSPLICE_POOLED = (MANUSCRIPT / "figures" / "fig2_opensplice_performance" / "data"
                     / "compute.exact" / "pooled.metrics.tsv")
#: csp049 exact SpliceAI base / LORIS deletion scores (extended_fig_del1v3_fas/compute.py):
#: <stem>.tsv and <stem>.m1..m5.tsv, stems spliceai.{base,lncrnaFT}; FAS key = the stored
#: inputs' (inputs/ stays the stored one), Vex-seq key ID
FAS_DEL_PREDS = EXACT_ROOT / "scores" / "fas_del" / "exact" / "preds"
VEXSEQ_DEL_PREDS = EXACT_ROOT / "scores" / "vexseq_del" / "exact" / "preds"


# ---- bias statistics (round 3, 2026-11-18): R_shuffle re-scored + the extra arms' R_del ------
# csh019 / csh020 re-score the p3nt shuffles at the exact site (--site-halfwidth 0, lab0; same
# manifest, perms, seeds and members as csh017 / csh018); csp056 adds the exact OpenSplice
# deletions of the arms outside the caches above (csp055 = mRNA-FT / joint-base, lab0).
# check_bias() asserts these; swap_bias() swaps them (round-1/2 callers are unaffected while
# round 3 is still scoring).
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice/analysis"))
#: fig1_shuffling_test/style.P3NT_RUNS (the only shuffle source since 2026-11-19, when the ±3
#: readout was retired; csh019 = csh017 re-scored at the exact site): m3.<group>/ of every arm;
#: manifest.margin3.plain.tsv / perms.tsv.gz are symlinks to csh017's files. The env overrides
#: EXACT_SHUFFLE_P3NT / EXACT_SHUFFLE_LNC_P3NT (identity test: point them at csh017 / csh018,
#: then every shuffle table must equal its stored ±3 .p3nt one) are for that check only.
SHUFFLE_P3NT = Path(os.environ.get("EXACT_SHUFFLE_P3NT", ANALYSIS / "shuffle-test"
                                   / "canonical-cohort" / "csh019.stopfree_plain_p3nt_exact"))
#: lncRNA control (style.runs_for_margin(3, "lncrna"); csh020 = csh018 re-scored at the exact site,
#: unconstrained orders): m3.<suffix>/ of the 6 base models
SHUFFLE_LNC_P3NT = Path(os.environ.get("EXACT_SHUFFLE_LNC_P3NT", MANUSCRIPT / "figures"
                                       / "supp_lncRNA-shuffle-control" / "data" / "scores"
                                       / "csh020.shuffle_p3nt_exact"))
SHUFFLE_GROUPS = ("spliceai_series", "spliceai2_base", "alphagenome_S16384",
                  "alphagenome_ft_S16384", "sptransformer", "sptransformer_fullft",
                  "splicebert", "joint_base", "lncbase")
SHUFFLE_LNC_GROUPS = ("spliceai_base", "spliceai2_base", "pangolin_base", "alphagenome_S16384",
                      "splicebert", "sptransformer")
_ARMS = MANUSCRIPT / "figures" / "extended_fig_training_arms" / "data" / "scores" / "opensplice_exact"
_LNC = MANUSCRIPT / "figures" / "extended_fig_lncRNA-only" / "data" / "scores" / "opensplice_exact"
#: model -> exact OpenSplice deletion predictions (variant_id, score, ...; csp001 scorer schema)
#: of the arms outside the caches: mRNA-FT / joint-base (csp055, 283,761 rows), lncRNA-only
#: (csp056, 283,761), SpliceBERT GTEx gtex.2020 v1-scorer single net (csp056, 283,761), SpliceAI2
#: base m01 (csp056: only the 70,613 1 / 3 nt deletions inside the exon, the R_del rows)
ARM_DEL: dict[str, Path] = {
    **{m: _ARMS / "del" / "preds" / f"{m}.tsv"
       for m in ("spliceai.mrna.ens", *(f"spliceai.mrna.m{i}" for i in range(1, 6)),
                 "jointbase.ens", "joint-base.s0.ep09")},
    **{m: _LNC / "del" / "preds" / f"{m}.tsv" for m in ("lncbase.ens", "lncbase.s0")},
    "sai2.base.m01": (ANALYSIS / "spliceai2_ft" / "mpra-eval" / "csp056.opensplice_exact"
                      / "preds" / "sai2.base.m01.indel.tsv"),
    "splicebert.base.gtex2020": (ANALYSIS / "splicebert_ft" / "csp056.opensplice_exact"
                                 / "preds_indel" / "gtex.2020.tsv"),
}


def inexon_1v3_ids() -> set[str]:
    """variant_ids of the 1 / 3 nt deletions lying entirely inside the exon (``MPRA``).

    The rows csp056 scored for SpliceAI2 m01 (its ``build_subset.py``, same rule): both intact
    exonic gaps >= 0, exon and deletion 0-based closed.
    """
    import polars as pl

    m = pl.read_parquet(MPRA, columns=["variant_id", "del_len", "del_start", "exon_start",
                                       "exon_end"])
    keep = m.filter(pl.col("del_len").is_in([1, 3])
                    & (pl.col("del_start") >= pl.col("exon_start"))
                    & (pl.col("exon_end") >= pl.col("del_start") + pl.col("del_len") - 1))
    return set(keep["variant_id"])


#: ARM_DEL models scored on a subset by design: model -> function returning the variant_ids its
#: file covers. A loader restricts its deletion set to these ids before the coverage assert
#: (fig1 deletions.load); every R_del set of that model must be inside the subset.
ARM_DEL_SUBSET = {"sai2.base.m01": inexon_1v3_ids}


# ---- FAS exon 6 (round 4, 2026-11-20): exact site for every compared model ----------------------
# The ±50-nt max-Δ readout (the paper's rule) is retired (archived/pm50_readout/ of each folder).
# csp059 (supp_logit_scale/csp059.refalt_exact) scored REF / ALT at the 2 annotated sites for every
# member: waves 0-1 = the 10 FT-pair models, wave 2 = Pangolin-LORIS (LS), SpliceAI mRNA-FT and
# joint-base. Readers take the member-mean REF / ALT per site and score Σ (ALT − REF).
#: csp059 FAS member files ``<stem>.tsv`` (variant_id, score, donor_delta, acceptor_delta,
#: donor_ref, donor_alt, acceptor_ref, acceptor_alt; 7,918 rows each)
FAS_PREDS = (MANUSCRIPT / "figures" / "supp_logit_scale" / "csp059.refalt_exact" / "scores" / "fas"
             / "preds")
#: FAS arm id (fig2_fas_sub-ins-del / extended_fig_training_arms) -> csp059 member stems
FAS_MEMBERS: dict[str, list[str]] = {
    "spliceai.base.ens": [f"spliceai.base.m{i}" for i in range(1, 6)],
    "spliceai.lncrna.ens": [f"spliceai.lncrnaFT.m{i}" for i in range(1, 6)],
    "pangolin.published.ens": [f"pangolin.base.t{t}r{r}" for t in (0, 2, 4, 6) for r in (1, 2, 3)],
    "pangolin.lncrna.ls0.05.ens": [f"pangolin.lncrnaLS.r{r}t{t}" for r in (1, 2, 3)
                                   for t in (0, 2, 4, 6)],
    "pangolin.lncrna.ens12": [f"pangolin.lncrnaFT.r{r}t{t}" for r in (1, 2, 3) for t in (0, 2, 4, 6)],
    "splicebert.base.ens": [f"splicebert.base.{y}" for y in range(2020, 2025)],
    "splicebert.lncrna.ens": [f"splicebert.lncrna.{y}" for y in range(2020, 2025)],
    **{m: [m] for m in ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base",
                        "spt.fullFT.lr1e-4")},
    "spliceai.mrna.ens": [f"spliceai.mrnaFT.m{i}" for i in range(1, 6)],
    "jointbase.ens": [f"jointbase.s{s}.ep{e}" for s, e in ((0, "09"), (1, "07"), (2, "11"),
                                                            (3, "07"), (4, "11"))],
}


def check_fas(arms: list[str] | None = None) -> None:
    """Assert the csp059 FAS member files of ``arms`` (default: every ``FAS_MEMBERS`` arm) exist."""
    missing = [str(FAS_PREDS / f"{s}.tsv") for a in (arms or FAS_MEMBERS) for s in FAS_MEMBERS[a]
               if not (FAS_PREDS / f"{s}.tsv").exists()]
    assert not missing, f"exact FAS member files missing (csp059): {missing}"


def bias_paths() -> list[Path]:
    """Every round-3 file (shuffle parquets of both roots + ``ARM_DEL``), for ``check_bias``."""
    return [*(SHUFFLE_P3NT / f"m3.{g}" / "tracks" / "shuffle_scores.parquet" for g in SHUFFLE_GROUPS),
            *(SHUFFLE_LNC_P3NT / f"m3.{g}" / "tracks" / "shuffle_scores.parquet"
              for g in SHUFFLE_LNC_GROUPS),
            SHUFFLE_P3NT / "manifest.margin3.plain.tsv", SHUFFLE_P3NT / "perms.tsv.gz",
            *ARM_DEL.values()]


def check_bias(paths: list[Path] | None = None) -> None:
    """Assert round-3 files exist (default: all of ``bias_paths``).

    A bias panel never falls back to ±3 (that shuffle readout is retired): the shuffle roots
    are checked by ``style.runs_for_margin`` / ``swap_bias``, and a group / ``ARM_DEL`` file a panel needs but that is not scored yet raises in
    its loader (``style.read_arms`` "arms ... not found", file open), so panels without
    SpliceAI2 run before the SpliceAI2 step is done.
    """
    missing = [str(p) for p in (bias_paths() if paths is None else paths) if not p.exists()]
    assert not missing, f"exact bias inputs missing (csh019 / csh020 / csp056): {missing}"


def swap_bias(module: object, names: list[str]) -> None:
    """``swap`` for the round-3 names (``SHUFFLE_P3NT``, ``ARM_DEL``, ...).

    Runs ``check`` and ``check_bias`` on the swapped shuffle roots (``SHUFFLE_P3NT``: + the
    csh019 manifest / perms links).

    Parameters
    ----------
    module : module
        The figure script's module (``sys.modules[__name__]``).
    names : list of str
        Constants to set to this map's entry of the same name.
    """
    check()
    roots = {"SHUFFLE_P3NT": [SHUFFLE_P3NT, SHUFFLE_P3NT / "manifest.margin3.plain.tsv",
                              SHUFFLE_P3NT / "perms.tsv.gz"],
             "SHUFFLE_LNC_P3NT": [SHUFFLE_LNC_P3NT]}
    check_bias([p for n in names for p in roots.get(n, [])])
    for name in names:
        setattr(module, name, globals()[name])


def small_paths() -> list[Path]:
    """Every small-set file / folder of this map (for ``check``)."""
    return [PBV_SMALL / f"results/{ds}/{f}" for ds in ("mfass", "vexseq")
            for f in ("predictions/predictions.parquet", "grouped_variants.parquet")] + [
        PBV_SMALL / "results/vexseq/predictions/raw_csp001", DEL_DIR_SMALL / "preds",
        DEL_DIR_SMALL / "inputs/vexseq.deletions.tsv",
        *(Path(t.format(ds=ds)) for t in RESCORED_SMALL.values() for ds in ("mfass", "vexseq")),
        *(d / f"{m}.{k}.tsv" for m, d in RESCORED_DEL_SMALL.items() for k in ("deletions", "snv50")),
        *SPLICEBERT_SMALL.values(), *SPLICEBERT_MAPSY_SMALL.values(),
        *(MAPSY_PREDS / f"{h}.tsv" for h in ("spliceai.base.ens", "spliceai.lncrna.ens",
                                              "spt.base", "pangolin.published.ens")),
        MAPSY_MEMBERS / "ag.base.S16384.tsv", *FT_PAIR_MAPSY.values(),
        FULL_DIR_SMALL / "mfass/preds", FULL_DIR_SMALL / "vexseq/preds",
        FULL_DIR_SMALL / "excluded_variants.tsv",
        LEGACY_PARTITION / "scripts/partition_variants.py",
        LEGACY_PARTITION / "cutoffs.default.json", OPENSPLICE_POOLED,
        FAS_DEL_PREDS / "spliceai.base.ens.tsv", VEXSEQ_DEL_PREDS / "spliceai.base.ens.tsv"]


# ---- release data (loris-manuscript): the OpenSplice entries from data/predictions/ -----------
#: set by use_release_data(): PRED / SRC / MPRA / FRAME / STOP_GAIN / LAB_TSV / EXTRA_PREDS /
#: ARM_DEL are frames derived from the release tables, not the csp049 caches
RELEASE: Path | None = None
#: release score column -> exact model id (csp049 cache name): PRED (SpliceAI / Pangolin arm
#: ensembles, SpliceAI members) and LAB_TSV (one file per model)
RELEASE_PRED: dict[str, str] = {
    "spliceai.base": "spliceai.base.ens", "spliceai.loris": "spliceai.lncrna.ens",
    "pangolin.base": "pangolin.base.ens12", "pangolin.loris": "pangolin.lncrna.ens12",
    **{f"spliceai.{a}.m{i}": f"spliceai.{b}.m{i}" for a, b in (("base", "base"), ("loris", "lncrna"))
       for i in range(1, 6)}}
RELEASE_LAB: dict[str, str] = {
    "alphagenome.base": "ag.base.S16384", "alphagenome.loris": "ag.decFT.lr5e-4.S16384",
    "sptransformer.base": "spt.base", "sptransformer.loris": "spt.fullFT.lr1e-4",
    "splicebert.base": "splicebert.base.ens", "splicebert.loris": "splicebert.lncrna.ens"}
#: cache models stored loss-positive (ΔP REF − ALT); the release stores every score ALT − REF
RELEASE_LOSS_POSITIVE = ("pangolin.base.ens12",)
#: controls.opensplice.tsv.gz column -> ARM_DEL handle (Fig. 2c control arms, csp055 / csp060)
RELEASE_CONTROLS: dict[str, str] = {"spliceai.mrna_ft": "spliceai.novmrnaFT.ens",
                                    "spliceai.lncrna_ft": "spliceai.novlncFT.ens",
                                    "spliceai.joint": "jointbase.ens"}
_RELEASE_INT = ("pos", "acceptor_pos", "donor_pos", "exon_start", "exon_end", "del_len", "del_start",
                "del_end", "dist_to_acceptor", "dist_to_donor")


def use_release_data(data_dir: str | Path, cache_dir: str | Path | None = None) -> Path:
    """Point the OpenSplice entries at frames derived from the release ``data/`` (no csp049 cache).

    Builds, once per release table (stamp = size + mtime of the tables read), the csp049 layout
    the figure scripts read under ``cache_dir`` (default ``<repo>/runs/exact_inputs_release``):
    ``del_inputs/{opensplice.mpra.partitioned.parquet, predictions.parquet,
    deletion_frame.parquet}``, ``snv/predictions.parquet``, ``stop_gain/stop_gain.tsv``,
    ``lab/<model>.tsv`` and, if ``predictions/controls.opensplice.tsv.gz`` exists,
    ``arm_del/<handle>.tsv``. Then rebinds ``CACHE``, ``PRED``, ``SRC``, ``MPRA``, ``FRAME``,
    ``STOP_GAIN``, ``LAB_TSV``, ``EXTRA_PREDS`` (no SpliceAI2: not released) and ``ARM_DEL`` (the
    control arms only). ``REFINED``, ``SPLICEAI2_TSV``, ``WT_P`` and the small-set / shuffle / FAS
    entries are not released and keep their source paths (a script reading one fails on open).

    Scores keep the release text (parquet: parsed to float64); Pangolin base is negated back to
    the caches' loss-positive orientation. The release has no ``frame_class``, only
    ``del_stop_status`` (the ``stop_status`` reason), so ``FRAME`` / ``STOP_GAIN`` are stand-ins
    that give back that reason for every deletion: kept -> noncoding, other -> other,
    undetermined / stop_gain -> frameshift (del_len % 3 > 0) or aligned with stop_gain null /
    true. Frame-class groups (codon splits, ``del1_fs``) are therefore out of scope.

    Parameters
    ----------
    data_dir : str or Path
        The release ``data/`` folder.
    cache_dir : str or Path, optional
        Where the derived frames are written.

    Returns
    -------
    Path
        The cache dir.
    """
    import logging

    import polars as pl

    global RELEASE, CACHE, PRED, SRC, MPRA, FRAME, STOP_GAIN, LAB_TSV, EXTRA_PREDS, ARM_DEL
    log = logging.getLogger("exact_inputs")
    data_dir = Path(os.path.expandvars(os.path.expanduser(str(data_dir)))).resolve()
    table = data_dir / "predictions" / "opensplice.tsv.gz"
    controls = data_dir / "predictions" / "controls.opensplice.tsv.gz"
    cache = (Path(os.path.expanduser(str(cache_dir))) if cache_dir
             else Path(__file__).resolve().parents[2] / "runs" / "exact_inputs_release")
    sources = [p for p in (table, controls) if p.exists()]
    assert table in sources, f"release table missing: {table}"
    stamp = "\n".join(f"{p} {p.stat().st_size} {p.stat().st_mtime_ns}" for p in sources) + "\n"
    lab = {m: cache / "lab" / f"{m}.tsv" for m in RELEASE_LAB.values()}
    arm = {h: cache / "arm_del" / f"{h}.tsv" for h in RELEASE_CONTROLS.values()} if controls in sources else {}

    def put(path: Path, write) -> None:  # atomic: concurrent jobs never read a partial file
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        write(tmp)
        os.replace(tmp, path)

    if not (cache / "STAMP").exists() or (cache / "STAMP").read_text() != stamp:
        log.info("building release frames from %s -> %s", sources, cache)
        t = pl.read_csv(table, separator="\t", infer_schema=False)
        scores = {*RELEASE_PRED, *RELEASE_LAB}
        # metadata; not the release's own labels region / snv_class (the caches' "region" is
        # OpenSplice's, the scripts recompute the partition)
        meta = [c for c in t.columns if c not in scores and ".dP_" not in c and c not in ("region", "snv_class")]
        mpra = t.select(meta).with_columns(*[pl.col(c).cast(pl.Int64) for c in _RELEASE_INT],
                                           pl.col("delta_psi_pct").cast(pl.Float64)).rename({"pos": "position"})
        put(cache / "del_inputs" / "opensplice.mpra.partitioned.parquet", mpra.write_parquet)
        is_snv = pl.col("mut_type") == "sub"
        for kind, sel in (("snv", is_snv), ("del_inputs", ~is_snv)):
            long = (t.filter(sel).select("variant_id", *RELEASE_PRED)
                    .unpivot(index="variant_id", variable_name="model", value_name="score")
                    .with_columns(pl.col("model").replace_strict(RELEASE_PRED), pl.col("score").cast(pl.Float64)))
            flip = pl.col("model").is_in(RELEASE_LOSS_POSITIVE)
            part = pl.col("model").str.split(".")
            pred = long.select(
                pl.col("variant_id").alias("variant_key"),
                pl.when(flip).then(-pl.col("score")).otherwise("score").alias("score"), "model",
                part.list.get(0).alias("family"), part.list.get(1).alias("arm"),
                part.list.get(2).alias("member"), part.list.get(2).str.starts_with("ens").alias("is_ensemble"),
                pl.when(flip).then(pl.lit("loss_positive")).otherwise(pl.lit("inclusion_positive"))
                .alias("score_direction"))
            put(cache / kind / "predictions.parquet", pred.write_parquet)
        for col, m in RELEASE_LAB.items():  # release text as is
            put(lab[m], lambda p, col=col: t.select("variant_id", pl.col(col).alias("score"))
                .write_csv(p, separator="\t"))
        dels = t.filter(~is_snv).select("variant_id", pl.col("del_len").cast(pl.Int64), "del_stop_status")
        status = pl.col("del_stop_status")
        assert dels.filter(~status.is_in(["kept", "other", "undetermined", "stop_gain"])).is_empty()
        cls = pl.when(pl.col("del_len") % 3 != 0).then(pl.lit("frameshift")).otherwise(pl.lit("aligned"))
        frame = dels.select(pl.col("variant_id").alias("variant_key"),
                            pl.when(status == "kept").then(pl.lit("noncoding"))
                            .when(status == "other").then(pl.lit("other")).otherwise(cls).alias("frame_class"))
        put(cache / "del_inputs" / "deletion_frame.parquet", frame.write_parquet)
        stop = dels.filter(status.is_in(["undetermined", "stop_gain"])).select(
            "variant_id", cls.alias("frame_class"),
            pl.when(status == "stop_gain").then(pl.lit(True)).otherwise(pl.lit(None, pl.Boolean)).alias("stop_gain"))
        put(cache / "stop_gain" / "stop_gain.tsv", lambda p: stop.write_csv(p, separator="\t"))
        if arm:
            c = pl.read_csv(controls, separator="\t", infer_schema=False)
            key = c.columns[0]
            c = c.join(dels.select(pl.col("variant_id").alias(key)), on=key, how="semi", maintain_order="left")
            assert c.height == dels.height, (c.height, dels.height)
            for col, h in RELEASE_CONTROLS.items():
                put(arm[h], lambda p, col=col: c.select(pl.col(key).alias("variant_id"), pl.col(col).alias("score"))
                    .write_csv(p, separator="\t"))
        put(cache / "STAMP", lambda p: p.write_text(stamp))
    RELEASE, CACHE = data_dir, cache
    PRED = {"snv": cache / "snv" / "predictions.parquet", "del": cache / "del_inputs" / "predictions.parquet"}
    SRC = cache / "del_inputs"
    MPRA, FRAME = SRC / "opensplice.mpra.partitioned.parquet", SRC / "deletion_frame.parquet"
    STOP_GAIN = cache / "stop_gain" / "stop_gain.tsv"
    LAB_TSV = lab
    EXTRA_PREDS = {m: lab[m] for m in ("splicebert.base.ens", "ag.base.S16384", "spt.base")}
    ARM_DEL = arm
    log.info("release frames (%s): %s; ARM_DEL %s", data_dir, cache,
             sorted(arm) or f"none ({controls.name} absent)")
    return cache


def check() -> None:
    """Assert every mapped file exists (after ``use_release_data``: the derived frames)."""
    if RELEASE is not None:
        paths = [*PRED.values(), MPRA, FRAME, STOP_GAIN, *LAB_TSV.values(), *ARM_DEL.values()]
    else:
        paths = [REFINED, *PRED.values(), MPRA, FRAME, STOP_GAIN, WT_P, *LAB_TSV.values(),
                 *EXTRA_PREDS.values(), *small_paths()]
    missing = [str(p) for p in paths if not p.exists()]
    assert not missing, f"exact inputs missing: {missing}"


def swap(module: object, names: list[str]) -> None:
    """Set ``module.<name>`` to this map's entry of the same name, for each name.

    Parameters
    ----------
    module : module
        The figure script's module (``sys.modules[__name__]``).
    names : list of str
        Constants to swap (e.g. ``["PRED", "LAB_TSV", "REFINED"]``); each must exist here.
    """
    check()
    for name in names:
        setattr(module, name, globals()[name])


if __name__ == "__main__":
    import argparse
    import logging
    import sys

    p = argparse.ArgumentParser(description="Check the exact inputs; --data-dir: build the release frames.")
    p.add_argument("--data-dir", default=None, help="release data/ folder (use_release_data)")
    p.add_argument("--cache-dir", default=None, help="derived frames (default <repo>/runs/exact_inputs_release)")
    a = p.parse_args()
    if a.data_dir:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        use_release_data(a.data_dir, a.cache_dir)
        check()
        print("release frames OK:", CACHE)
        sys.exit(0)
    check()
    print("exact inputs OK:", EXACT_ROOT)
    missing = [str(p) for p in bias_paths() if not p.exists()]
    print(f"round 3 (bias): {len(bias_paths()) - len(missing)} / {len(bias_paths())} present;",
          "missing:", missing or "none")
    check_fas()
    print(f"round 4 (FAS): {sum(map(len, FAS_MEMBERS.values()))} member files of",
          f"{len(FAS_MEMBERS)} arms present ({FAS_PREDS})")
