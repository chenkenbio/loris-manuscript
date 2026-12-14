#!/usr/bin/env python3
"""Shared loader: OpenSplice deletions, measured ΔΨ with one base model's prediction.

:func:`load_measured` reads the OpenSplice measured ΔΨ (x, pp) of the deletion lengths a
split needs and assigns the region and the hue group (no model). :func:`load` joins it to
the predicted Δ of one base model (y; ``--family``: SpliceAI ``m1``, Pangolin ``r1t0``,
SpliceTransformer or AlphaGenome), for the 1 nt / 3 nt splits. Used by
``panel_del_violin.py`` and ``supp_inframe_codon/panel_inframe_codon.py``; reads the analysis
repo (``SRC``, ``REFINED``; read-only).

* SpliceAI: Δdonor + Δacceptor at the annotated sites (``inclusion_positive``), as is.
* SpliceTransformer / AlphaGenome: OpenSplice's **published** genome-context scores, the
  in-table columns of ``REFINED`` (``PUBLISHED``; not re-scored by us): mean of Δacceptor
  and Δdonor at the canonical sites (ALT = 0 for a deleted site), inclusion-oriented.
* Pangolin: ``loss_positive``, so negated; both share the measured sign
  (negative = skipping).
* SpliceAI2 (base ``m01``; ``EXTRA_PREDS``, csp028): Δdonor + Δacceptor, as SpliceAI.
  Extended Data only (licence).
* SpliceBERT (GTEx-trained splice-site head, weight ``gtex.2020``; ``EXTRA_PREDS``,
  ``splicebert_ft/eval_opensplice.v1``): Δdonor + Δacceptor, Δ = alt − ref, as SpliceAI.
* FRESP (SpliceAI lncRNA-FT ``m1``) and joint-base (seed 0, ``EXTRA_PREDS``, csp038's
  ``../extended_fig_joint_base/score_all.sh``): Δdonor + Δacceptor, as SpliceAI.
* lncRNA-only (seed 0, ``EXTRA_PREDS``, csp040's ``../extended_fig_lncRNA-only/score_all.sh``):
  Δdonor + Δacceptor, as SpliceAI.
* Region is recomputed in **MaxEntScan** mode (``cutoffs.default.json``) from the deleted
  bases (``var_len_col="del_len"`` + ``strand``: splice site if any deleted base falls in a
  junction window); the stored ``partition`` column is mpra-mode and unused.
* ``mask=True`` (SpliceAI only) reads the N-masked scores of ``mask/score_mask.py``
  (deleted bases -> N, so the donor-acceptor distance is unchanged).
* ``split="codon"`` keeps coding deletions only and splits the 3 nt hue by codon frame
  (``deletion_frame.parquet`` in ``SRC``, from the analysis repo's
  ``pipeline/assign_deletion_frame.py``): 1 nt (frameshift), 3 nt codon-aligned (aligned:
  removes whole codons) and 3 nt codon-offset (straddling: fuses two partial codons).
  Noncoding / other deletions are dropped. ``split="frame"`` (measured only): in-frame
  3 / 6 / 21 nt deletions, each codon-aligned or codon-offset.
* ``region="exon_body"`` (:func:`exon_body_expr`): deletions with >= ``BODY_FLANK`` intact
  exonic nt between them and each junction.
* ``no_stop=True`` (:func:`drop_stop_gain`): drop the deletions that gain, or may gain, a
  stop codon (``STOP_GAIN``, from ``stop_gain.py``); :func:`stop_status` labels each
  deletion instead (``panel_del_distance.py``).
* :func:`use_exact` (csp052, a panel's ``--exact``): ``SRC``, ``REFINED``, ``STOP_GAIN`` and
  ``EXTRA_PREDS`` swapped for the exact-site entries of ``../exact_inputs.py`` (OpenSplice's
  single-base site readout, GNAO1_e2 donor fixed; ``EXTRA_PREDS`` + round 3's ``ARM_DEL``:
  mRNA-FT / joint-base csp055, lncRNA-only, SpliceAI2 m01 and SpliceBERT gtex.2020 csp056); a
  model without an exact file, or ``mask=True``, then raises in :func:`load` (SpliceAI2 m01
  holds only the 1 / 3 nt deletions inside the exon (``exact_inputs.ARM_DEL_SUBSET``): its
  deletion set is restricted to them before the coverage assert, so only R_del sets inside the
  exon are valid for it).

Split out of the archived ``archived/panel_del_density.py`` (same code, minus the density
trend table).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
from pathlib import Path

import polars as pl

# release copy: fig1 style.py (matplotlib) constants inlined
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # source repo (unused after use_exact)
FAMILY_MEMBERS: dict[str, str] = {
    "spliceai_ens": "spliceai.base.ens", "spliceai2_ens": "spliceai2.base.ens",
    "pangolin_ens": "pangolin.base.ens12", "splicebert_ens": "splicebert.base.ens",
    "alphagenome_lab": "ag.base.S16384", "sptransformer_lab": "spt.base",
}
FRAME_SUFFIX: dict[str, str] = {"frameshift": "", "aligned": "_aligned", "straddling": "_offset"}
REGIONS: tuple[str, ...] = ("exonic", "intronic", "splice_site")
SPLITS: dict[str, tuple[str, ...]] = {
    "length": ("1nt", "3nt"), "codon": ("1nt", "3nt_aligned", "3nt_offset"),
    "frame": ("3nt_aligned", "3nt_offset", "6nt_aligned", "6nt_offset",
              "21nt_aligned", "21nt_offset"),
    "all_lengths": ("1nt", "3nt", "6nt", "21nt"),
}

LOGGER = logging.getLogger("deletions")
SRC = ANALYSIS / "analysis/spliceai-pangolin_FT/mpra-eval/eval_opensplice_del/inputs"
METRICS = Path(__file__).resolve().parents[1] / "variant_effect" / "metrics"  # release copy
PARTITION_SKILL = METRICS / "partition" / "loris_partition_variants"
HERE = Path(__file__).resolve().parent
MASK_SCORES = HERE / "mask/data/scores/spliceai.base.m1.mask.tsv"  # mask/score_mask.py
STOP_GAIN = HERE / "data/stop_gain/stop_gain.tsv"  # stop_gain.py
N_ROWS: dict[int, int] = {1: 71_810, 3: 72_638, 6: 71_340, 21: 67_973}  # per del_len
BODY_FLANK = 20  # exon body: intact exonic nt required between deletion and each junction
REFINED = ANALYSIS / "data/benchmark-MPRA/opensplice.refined.GRCh38.tsv"  # OpenSplice table
PUBLISHED: dict[str, str] = {  # model -> OpenSplice's in-table score column (genome context)
    "spt.published_genome": "splicetransformer_genome__splice_transformer_genomic_delta_mean",
    "ag.published_genome": "alphagenome_genome__mean_delta_splice",
    # OpenSplice's own SpliceAI / Pangolin runs (supp_inframe_codon/ only; Pangolin's is the
    # only published Pangolin score, labelled deprecated_v1 in the table)
    "spliceai.published_genome": "spliceai_genome__spliceai_genome_delta_mean",
    "pangolin.published_genome":
        "deprecated_v1__pangolin_genome__pangolin_genome_mean_delta_signed",
}
# model -> our own scores outside predictions.parquet (variant_id, score; inclusion_positive,
# csp001's scorer). SpliceAI2 base m01, csp028 (Extended Data only: licence); SpliceBERT
# GTEx head, one weight (gtex.2020, the first of the 5 shipped seeds)
EXTRA_PREDS: dict[str, Path] = {
    "sai2.base.m01": ANALYSIS / "analysis/spliceai2_ft/mpra-eval/eval_opensplice/preds"
                     / "sai2.base.m01.indel.tsv",
    "splicebert.base.gtex2020": ANALYSIS / "analysis/splicebert_ft/eval_opensplice.v1"
                                / "preds_indel/gtex.2020.tsv",
    # joint-base seed 0 (csp038: from-scratch SpliceAI-10k on mRNA + lncRNA, gmean ckpt)
    "joint-base.s0.ep09": HERE.parent / "extended_fig_joint_base/data/scores/opensplice_del"
                          / "joint-base.s0.ep09.tsv",
    # lncRNA-only seed 0 (csp040: from-scratch SpliceAI-10k on lncRNA only, lncRNA-val ckpt)
    "lncbase.s0": HERE.parent / "extended_fig_lncRNA-only/data/scores/opensplice_del"
                  / "lncbase.s0.tsv",
    # ensembles / lab-scored single networks, the files of
    # ../fig2_opensplice_performance/compute_performance.py (SPLICEAI2_TSV, LAB_TSV): SpliceAI2
    # official CLI (an ensemble; git-ignored, internal licence), SpliceBERT GTEx 5-model mean
    # (native 900/300 scorer, csp033), AlphaGenome csp027 16k, SpliceTransformer converted
    # published weights, joint-base 5-seed mean (csp038)
    "spliceai2.base.ens": HERE.parents[1] / "supplementary_materials/spliceai2-eval/scores"
                          / "opensplice.spliceai2_cli_scores.tsv.gz",
    "splicebert.base.ens": ANALYSIS / "analysis/splicebert_ft/csp033.gtex_native_opensplice"
                           / "preds/splicebert.gtex.ens.tsv",
    "ag.base.S16384": ANALYSIS / "analysis/alphagenome_ft/mpra-eval/eval_opensplice/preds"
                      / "ag.base.S16384.tsv",
    "spt.base": ANALYSIS / "analysis/sptransformer_ft/mpra-eval/eval_opensplice/preds"
                / "spt.base.tsv",
    "jointbase.ens": HERE.parent / "extended_fig_joint_base/data/scores/opensplice_del"
                     / "jointbase.ens.tsv",
}
EXACT = False  # True after use_exact(): the inputs above are the csp052 exact-site files
# use_exact(): exact_inputs.ARM_DEL_SUBSET (model -> ids its exact file covers, by design)
SUBSETS: dict = {}


def use_exact(data_dir: str | Path) -> None:
    """Swap this module's inputs for the csp052 exact-site files (``../exact_inputs.py``).

    Release copy: the files are derived from the release ``data_dir``
    (``exact_inputs.use_release_data``).

    ``SRC``, ``REFINED``, ``STOP_GAIN`` and ``EXTRA_PREDS`` become their ``exact_inputs``
    entries (``EXTRA_PREDS``: only the models with an exact file, + ``ARM_DEL``),
    ``MASK_SCORES`` None. The functions here read these globals at call time (no import-time
    defaults), so call this once, before any loader. Afterwards :func:`load` raises for ``mask=True`` and for a model
    without exact scores (mRNA-FT members other than ``ARM_DEL``'s, ...) instead of reading a
    ±3 nt file.
    """

    global EXACT, MASK_SCORES, EXTRA_PREDS, SUBSETS
    sys.path.insert(0, str(METRICS))  # release copy: variant_effect/metrics/exact_inputs.py
    import exact_inputs

    exact_inputs.use_release_data(data_dir)
    exact_inputs.swap(sys.modules[__name__], ["SRC", "REFINED", "STOP_GAIN", "EXTRA_PREDS"])
    EXTRA_PREDS = {**EXTRA_PREDS, **exact_inputs.ARM_DEL}  # round 3 (a copy of the map)
    SUBSETS = dict(exact_inputs.ARM_DEL_SUBSET)
    MASK_SCORES = None
    EXACT = True
    LOGGER.info("exact-site inputs (csp052, %s): SRC %s, REFINED %s, STOP_GAIN %s, "
                "EXTRA_PREDS %s", exact_inputs.EXACT_ROOT, SRC, REFINED, STOP_GAIN,
                sorted(EXTRA_PREDS))


def partition_expr() -> pl.Expr:
    """MaxEntScan-mode region expression from the partition skill (imported read-only)."""

    path = PARTITION_SKILL / "scripts" / "partition_variants.py"
    spec = importlib.util.spec_from_file_location("partition_variants", path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cut = json.loads((PARTITION_SKILL / "cutoffs.default.json").read_text())
    assert cut["mode"] == "maxentscan", cut
    LOGGER.info("partition: %s, cutoffs %s", path, {k: cut[k] for k in ("a_ex", "a_in",
                                                                     "d_ex", "d_in")})
    return mod.partition_expr("dist_to_acceptor", "dist_to_donor", cut, var_len_col="del_len")


def exon_body_expr(flank: int = BODY_FLANK) -> pl.Expr:
    """True if >= ``flank`` intact exonic nt lie between the deletion and each junction.

    The exon ``[exon_start, exon_end]`` and the deletion ``[del_start, del_end]`` are both
    0-based closed (``donor_pos - exon_end == 1``; ``del_end - del_start + 1 == del_len``),
    so the intact flanks are ``del_start - exon_start`` and ``exon_end - del_end`` and the
    rule does not depend on strand. It does not use ``dist_to_*``: both are anchored at the
    deletion's genomic-left base, and the acceptor anchor is off by one between strands.
    """

    return ((pl.col("del_start") - pl.col("exon_start") >= flank)
            & (pl.col("exon_end") - pl.col("del_end") >= flank))


def add_group(points: pl.DataFrame, split: str, frame_path: Path) -> pl.DataFrame:
    """Add the hue column ``group`` (``style.SPLITS[split]``).

    Parameters
    ----------
    points
        Deletions with ``variant_id``, ``region`` and ``del_len``.
    split
        ``"length"`` / ``"all_lengths"``: ``f"{del_len}nt"``. ``"codon"`` / ``"frame"``: the
        coding frame class
        of ``frame_path`` (frameshift / aligned / straddling), as
        ``f"{del_len}nt{style.FRAME_SUFFIX[frame_class]}"``; noncoding and other deletions
        are dropped.
    frame_path
        ``deletion_frame.parquet`` (variant_key, frame_class, first_phase, n_equiv).

    Returns
    -------
    pl.DataFrame
        ``points`` plus ``group``.
    """

    lens = pl.col("del_len").cast(pl.String) + "nt"
    if split in ("length", "all_lengths"):
        out = points.with_columns(lens.alias("group"))
    else:
        frame = pl.read_parquet(frame_path, columns=["variant_key", "frame_class", "n_equiv"])
        out = points.join(frame, left_on="variant_id", right_on="variant_key", how="inner",
                          validate="1:1", maintain_order="left")
        assert out.height == points.height, (out.height, points.height)
        LOGGER.info("frame classes (%s):\n%s", frame_path,
                    out.group_by("region", "del_len", "frame_class").len()
                    .sort("region", "del_len", "frame_class"))
        out = out.filter(pl.col("frame_class").is_in(list(FRAME_SUFFIX)))
        assert ((out["frame_class"] == "frameshift") == (out["del_len"] % 3 != 0)).all(), \
            "del_len does not match its frame class"
        out = out.with_columns(
            (lens + pl.col("frame_class").replace_strict(FRAME_SUFFIX)).alias("group"))
        # outcome-based classes: a deletion in a repeat has several equivalent placements
        LOGGER.info("unique placement (n_equiv == 1) per group:\n%s",
                    out.group_by("region", "group")
                    .agg(pl.len().alias("n"), (pl.col("n_equiv") == 1).sum().alias("n_unique"),
                         (pl.col("n_equiv") == 1).mean().alias("frac_unique"))
                    .sort("region", "group"))
    assert set(out["group"].unique()) <= set(SPLITS[split])
    return out.select(*points.columns, "group")


def stop_status(points: pl.DataFrame, frame_path: Path,
                stop_path: Path | None = None) -> pl.DataFrame:
    """Add the stop-codon gain status ``reason`` of every deletion.

    ``reason`` is ``"kept"`` (noncoding, or clean CDS with ``stop_gain == False`` in
    ``stop_path``, from ``stop_gain.py``), ``"stop_gain"``, ``"undetermined"`` (``stop_gain``
    null: the junction codon is not complete in the exon) or ``"other"`` (partial CDS or
    ambiguous phase, so stop gain cannot be ruled out).

    Parameters
    ----------
    points
        Deletions with ``variant_id``, ``region`` and ``group``.
    frame_path
        ``deletion_frame.parquet`` (variant_key, frame_class).
    stop_path
        ``stop_gain.tsv`` (variant_id, frame_class, stop_gain); default ``STOP_GAIN``.

    Returns
    -------
    pl.DataFrame
        ``points`` plus ``reason``.
    """

    stop_path = STOP_GAIN if stop_path is None else stop_path
    frame = pl.read_parquet(frame_path, columns=["variant_key", "frame_class"])
    stop = pl.read_csv(stop_path, separator="\t", columns=["variant_id", "frame_class",
                                                           "stop_gain"],
                       schema_overrides={"stop_gain": pl.Boolean})
    out = (
        points.join(frame, left_on="variant_id", right_on="variant_key", how="inner",
                    validate="1:1", maintain_order="left")
        .join(stop.rename({"frame_class": "stop_frame"}), on="variant_id", how="left",
              validate="1:1", maintain_order="left")
    )
    assert out.height == points.height, (out.height, points.height)
    # every clean-CDS deletion has a stop_gain row of the same class (else stale TSV)
    clean = pl.col("frame_class").is_in(list(FRAME_SUFFIX))
    assert out.select((clean == pl.col("stop_frame").is_not_null()).all()).item(), \
        f"{stop_path} does not match the clean-CDS deletions: rerun stop_gain.py"
    assert out.filter(clean).select((pl.col("frame_class") == pl.col("stop_frame")).all()) \
        .item(), f"{stop_path}: frame classes differ, rerun stop_gain.py"
    out = out.with_columns(
        pl.when(pl.col("frame_class") == "noncoding").then(pl.lit("kept"))
        .when(pl.col("frame_class") == "other").then(pl.lit("other"))
        .when(pl.col("stop_gain").is_null()).then(pl.lit("undetermined"))
        .when(pl.col("stop_gain")).then(pl.lit("stop_gain"))
        .otherwise(pl.lit("kept")).alias("reason"))
    with pl.Config(tbl_rows=40):
        LOGGER.info("stop-codon gain filter (%s), deletions per reason:\n%s", stop_path,
                    out.group_by("region", "group", "reason").len()
                    .pivot(on="reason", index=["region", "group"], values="len")
                    .fill_null(0).sort("region", "group"))
    return out.select(*points.columns, "reason")


def drop_stop_gain(points: pl.DataFrame, frame_path: Path,
                   stop_path: Path | None = None) -> pl.DataFrame:
    """Drop the deletions that gain, or may gain, a stop codon.

    Keeps the :func:`stop_status` ``"kept"`` rows: noncoding deletions and clean-CDS
    deletions with ``stop_gain == False``. Drops stop gain, undetermined and ``other``.

    Returns
    -------
    pl.DataFrame
        The kept rows of ``points``.
    """

    return (stop_status(points, frame_path, stop_path)
            .filter(pl.col("reason") == "kept").select(points.columns))


def load_published(model: str) -> pl.DataFrame:
    """OpenSplice's published score of ``model`` (a ``PUBLISHED`` key; inclusion-oriented).

    Returns
    -------
    pl.DataFrame
        variant_key, score (one row per OpenSplice variant).
    """

    col = PUBLISHED[model]
    pred = (pl.read_csv(REFINED, separator="\t", columns=["variant_id", col],
                        infer_schema_length=0)
            .select(pl.col("variant_id").alias("variant_key"),
                    pl.col(col).cast(pl.Float64).alias("score")))
    LOGGER.info("model %s (published, %s): %s rows from %s", model, col,
                f"{pred.height:,}", REFINED)
    return pred


def load_measured(region: str = "all", src: str | Path | None = None,
                  split: str = "length", no_stop: bool = False) -> pl.DataFrame:
    """OpenSplice deletions with their measured ΔΨ, region and hue group (no model).

    Parameters
    ----------
    region
        ``"all"``, one of ``style.REGIONS`` (keep that MaxEntScan region only) or
        ``"exon_body"`` (keep :func:`exon_body_expr` deletions; ``region`` relabelled).
    src
        ``eval_opensplice_del/inputs`` dir of the analysis repo; default ``SRC``.
    split
        Hue groups, ``style.SPLITS`` key (:func:`add_group`); the deletion lengths read are
        those its groups name.
    no_stop
        Drop the deletions that gain, or may gain, a stop codon (:func:`drop_stop_gain`).

    Returns
    -------
    pl.DataFrame
        variant_id, exon_id, region, del_len, group, x (measured ΔΨ, pp), sorted by
        region, del_len, variant_id.
    """

    assert region in ("all", *REGIONS, "exon_body"), region
    src = Path(SRC if src is None else src)
    lens = sorted({int(g.split("nt")[0]) for g in SPLITS[split]})
    mpra = (
        pl.read_parquet(src / "opensplice.mpra.partitioned.parquet",
                        columns=["variant_id", "exon_id", "strand", "del_len", "del_start",
                                 "del_end", "exon_start", "exon_end", "dist_to_acceptor",
                                 "dist_to_donor", "delta_psi_pct"])  # strand: partition_expr
        .filter(pl.col("del_len").is_in(lens))
        .with_columns(partition_expr().alias("region"), exon_body_expr().alias("exon_body"))
    )
    counts = dict(mpra.group_by("del_len").len().iter_rows())
    assert counts == {n: N_ROWS[n] for n in lens}, counts
    assert (mpra["del_end"] - mpra["del_start"] + 1 == mpra["del_len"]).all()
    LOGGER.info("exon body (>= %d intact exonic nt to both junctions) vs MaxEntScan "
                "region:\n%s", BODY_FLANK,
                mpra.group_by("region", "exon_body").len().sort("region", "exon_body"))
    points = mpra.select("variant_id", "exon_id", "region", "exon_body", "del_len",
                         pl.col("delta_psi_pct").alias("x"))
    assert points.null_count().sum_horizontal().item() == 0
    points = add_group(points, split, src / "deletion_frame.parquet")
    if no_stop:
        points = drop_stop_gain(points, src / "deletion_frame.parquet")
    counts = points.group_by("region", "group").len().sort("region", "group")
    LOGGER.info("points: %s rows\n%s", f"{points.height:,}", counts)
    if region == "exon_body":
        points = points.filter("exon_body").with_columns(region=pl.lit("exon_body"))
        LOGGER.info("exon body only: %s rows\n%s", f"{points.height:,}",
                    points.group_by("group").len().sort("group"))
    elif region != "all":
        points = points.filter(pl.col("region") == region)
        LOGGER.info("region %s only: %s rows", region, f"{points.height:,}")
    return (points.select("variant_id", "exon_id", "region", "del_len", "group", "x")
            .sort("region", "del_len", "variant_id"))


def load(family: str, region: str = "all", src: str | Path | None = None,
         mask: bool = False, split: str = "length",
         no_stop: bool = False) -> dict[str, pl.DataFrame]:
    """Measured vs predicted 1 nt / 3 nt deletions of one base model.

    Parameters
    ----------
    family
        ``style.FAMILY_MEMBERS`` key: ``"spliceai"``, ``"pangolin"``, ``"sptransformer"``,
        ``"alphagenome"`` (these two: OpenSplice's published scores, ``PUBLISHED``) or
        ``"spliceai2"`` (``EXTRA_PREDS``; Extended Data only) or ``"splicebert"``
        (``EXTRA_PREDS``).
    region
        ``"all"`` or one of ``style.REGIONS`` (keep that region only).
    src
        ``eval_opensplice_del/inputs`` dir of the analysis repo; default ``SRC``.
    mask
        Use the N-masked SpliceAI m1 scores (``MASK_SCORES``) instead of the published
        deletion predictions.
    split
        Hue groups, ``style.SPLITS`` key: ``"length"`` (1 nt / 3 nt) or ``"codon"``
        (coding deletions only; see :func:`add_group`).
    no_stop
        Drop the deletions that gain, or may gain, a stop codon (:func:`drop_stop_gain`).

    Returns
    -------
    dict
        ``points`` (variant_id, exon_id, region, del_len, group, x, y) and ``stats``
        (family, model, scoring, split, region, group, n, n_exon, spearman_rho; scoring =
        ``"deleted"`` or ``"N-masked"``).
    """

    src = Path(SRC if src is None else src)
    model = FAMILY_MEMBERS[family]
    measured = load_measured(region, src, split, no_stop)
    if mask:
        assert family == "spliceai", "N-masked scores exist for SpliceAI m1 only"
        if MASK_SCORES is None:
            raise FileNotFoundError("no exact-site N-masked scores (deletions.use_exact): "
                                    "out of scope under --exact")
        pred = pl.read_csv(MASK_SCORES, separator="\t", columns=["variant_id", "score"])
        pred = pred.rename({"variant_id": "variant_key"})
        sign = 1.0  # same scorer as the published run: inclusion_positive
        LOGGER.info("model %s, N-masked: %s rows from %s", model, f"{pred.height:,}",
                    MASK_SCORES)
    elif model in PUBLISHED:
        pred = load_published(model)
        sign = 1.0  # OpenSplice's deltas are inclusion-oriented
    elif model in EXTRA_PREDS:
        path = EXTRA_PREDS[model]
        pred = pl.read_csv(path, separator="\t", columns=["variant_id", "score"],
                           schema_overrides={"score": pl.Float64})
        pred = pred.rename({"variant_id": "variant_key"})
        sign = 1.0  # csp001's scorer: inclusion_positive
        LOGGER.info("model %s: %s rows from %s, inclusion_positive -> sign +1", model,
                    f"{pred.height:,}", path)
        if EXACT and model in SUBSETS:  # exact file = a subset by design (SpliceAI2 m01)
            ids = SUBSETS[model]()
            n0 = measured.height
            measured = measured.filter(pl.col("variant_id").is_in(list(ids)))
            LOGGER.info("model %s: exact file covers a subset (%s ids); deletion set %s -> %s "
                        "rows (callers' R_del sets must lie inside it)", model, f"{len(ids):,}",
                        f"{n0:,}", f"{measured.height:,}")
    else:
        pred = (pl.read_parquet(src / "predictions.parquet",
                                columns=["variant_key", "score", "model", "score_direction"])
                .filter(pl.col("model") == model))
        if EXACT and pred.height == 0:  # no silent fallback to a ±3 nt file
            raise KeyError(f"model {model}: no exact-site scores (not in "
                           f"{src / 'predictions.parquet'} nor exact_inputs.EXTRA_PREDS); "
                           "out of scope under --exact")
        directions = pred["score_direction"].unique().to_list()
        assert len(directions) == 1, directions
        sign = {"inclusion_positive": 1.0, "loss_positive": -1.0}[directions[0]]
        LOGGER.info("model %s: %s rows, %s -> sign %+.0f", model, f"{pred.height:,}",
                    directions[0], sign)
    assert pred["variant_key"].is_unique().all()

    points = (
        measured.join(pred.select("variant_key", "score"), left_on="variant_id",
                      right_on="variant_key", how="inner", validate="1:1",
                      maintain_order="left")
        .select(*measured.columns, (sign * pl.col("score")).alias("y"))
    )
    assert points.height == measured.height, (points.height, measured.height)
    assert points.null_count().sum_horizontal().item() == 0

    keys = ["region", "group"]
    stats = (
        points.group_by(keys)
        .agg(pl.len().alias("n"), pl.col("exon_id").n_unique().alias("n_exon"),
             pl.corr("x", "y", method="spearman").alias("spearman_rho"))
        .select(pl.lit(family).alias("family"), pl.lit(model).alias("model"),
                pl.lit("N-masked" if mask else "deleted").alias("scoring"),
                pl.lit(split).alias("split"), pl.all())
        .sort(keys)
    )
    LOGGER.info("stats:\n%s", stats)
    return {"points": points, "stats": stats}
