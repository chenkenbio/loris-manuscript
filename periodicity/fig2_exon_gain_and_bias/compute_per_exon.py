#!/usr/bin/env python3
"""COMPUTE: per-exon Spearman ρ (base vs lncRNA-FT) and the codon score C, one family.

For one family (``style.FAMILIES``: SpliceAI ``spliceai.{base,lncrna}.ens`` = SpliceAI →
FRESP; Pangolin ``pangolin.{base,lncrna}.ens12``) and every OpenSplice exon:

* **ρ_e**: Spearman(inclusion-oriented ensemble score, measured ΔΨ) over the exon's SNVs
  (``mut_type == "sub"``), per region: ``all`` SNVs, and the **MaxEntScan** ``exonic`` /
  ``intronic`` SNVs (``partition_expr(None)``, as Fig. 2b; splice-site SNVs are only in
  ``all``). Region ``all_variants`` takes every variant of the exon instead: SNVs + 1 / 3 /
  6 / 21 nt deletions, all regions (590,104 variants = the evaluate skill's ``all`` stratum;
  deletion scores from ``DEL_PRED``). Exons with < ``--min-var`` variants in a region have
  no row there. Δρ = ρ_ft − ρ_base. ``orient_scores`` / ``weighted_spearman`` are imported
  read-only from ``METRICS_SCRIPT``.
* **C** (codon score) from the analysis repo's codon-shuffle tracks, **ensemble-mean**
  predictions (the same models as Δρ), k = 3, keep (margin) = 20 nt. With ΔP = P′ − P per
  site and replicate, per exon::

      C = mean ΔP(δ=0) − ½ [mean ΔP(+1) + mean ΔP(−1)]     (> 0: codon-aligned shuffles hurt more)
      S = −mean ΔP(δ=0)                                    (exon-body shuffle sensitivity)

  site value = (donor + acceptor) / 2 (null unless both exist). C is null for exons outside
  the 336-exon coding cohort.

Cross-checks (asserted): all-SNV ρ equals the analysis repo's ``per_exon_delta.tsv`` (598
exons) and its win / loss / tie counts at ε = ``style.EPSILON``; C / S / WT P equal
``per_exon_codon.tsv`` (k 3, keep 20, site mean); SNV region counts equal Fig. 2b's;
deletion counts per length, and ``all_variants`` = 599 exons covering all 590,104 variants.

Writes ``<outdir>/<family>.per_exon.tsv`` (exon_key, region, n_var, rho_base, rho_ft, delta,
C_base, C_ft, S_base, orig_P_base) and a timestamped log beside it. ``import_script`` and
``partition_expr`` are copied from ``fig2_opensplice_performance/compute_performance.py``.

``--exact`` (csp052): ``MPRA`` and the SNV / deletion scores (``PRED`` / ``DEL_PRED``) from
``exact_inputs`` (exact-site readout, GNAO1_e2 donor fixed), default outdir
``data/compute.exact``. The ±3 references (``N_REGION``, ``per_exon_delta.tsv`` ρ and
``REF_WLT``) are logged, not asserted. C / S / WT P stay null: the codon-shuffle tracks are
±3 window-max reads with no exact counterpart (read by nothing live).

Families ``loris_vs_joint`` / ``loris_vs_mrna`` (exact only): joint training / SpliceAI(mRNA-FT)
as "base" from the csp055 lab caches (``ARM_TSV``), SpliceAI-LORIS as "ft" from ``PRED``;
``exact_check`` skipped (no ±3 reference), ``all_variants`` counts still asserted.

Release copy: ``--exact`` reads the frames ``exact_inputs.use_release_data(--data-dir)`` derives
from ``data/predictions/opensplice.tsv.gz``; metric code and partition skill are the copies in
``variant_effect/metrics/``; families ``spliceai`` / ``pangolin`` only (the csp055 caches of
``loris_vs_*`` are not released); ``exact_check`` (log only) is skipped without ``REF_DELTA``;
default outdir ``<repo>/runs/periodicity/fig2_exon_gain_and_bias/compute.exact``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl

# release copy: fig2 style constants inlined (FAMILIES: the released base / LORIS pairs)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # repo root
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # source repo (--no-exact)
FAMILIES: dict[str, dict[str, str]] = {
    "spliceai": {"base": "spliceai.base.ens", "ft": "spliceai.lncrna.ens"},
    "pangolin": {"base": "pangolin.base.ens12", "ft": "pangolin.lncrna.ens12"},
}
REGIONS: tuple[str, ...] = ("all", "exonic", "intronic")
EPSILON = 0.02  # tie half-width of the per-exon ρ scatter

LOGGER = logging.getLogger("compute_per_exon")
FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
PBVT = FT / "performance-by-variant-type"
MPRA = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
PRED = PBVT / "results/opensplice/predictions/predictions.parquet"  # SNV scores
DEL_PRED = FT / "mpra-eval/eval_opensplice_del/inputs/predictions.parquet"  # deletion scores
METRICS_SCRIPT = ROOT / "variant_effect/metrics/helpers/compute_group_metrics.py"  # release copy
PARTITION_SKILL = ROOT / "variant_effect/metrics/partition/loris_partition_variants"  # release copy
EXON_DELTA = PBVT / "per-exon-delta/results"
TRACKS = EXON_DELTA / "codon_shuffle/tracks"  # <family>.<arm>.keep<KEEP>.parquet
TRACK_ARMS: dict[str, str] = {"base": "base", "ft": "lncrna"}  # our arm -> track arm
REF_DELTA = EXON_DELTA / "per_exon_delta.tsv"  # cross-check only
REF_CODON = EXON_DELTA / "codon_shuffle/per_exon_codon.tsv"  # cross-check only
K, KEEP = 3, 20  # shuffle k-mer, untouched margin (nt) at each splice site: the Fig. 1 cell
SITES: tuple[str, ...] = ("donor", "acceptor")
N_SNV = 306_343  # mut_type == "sub"
N_REGION: dict[str, int] = {"exonic": 135_373, "splice_site": 56_570,
                            "intronic": 114_400}  # = Fig. 2b
N_EXON_ALL = 598  # exons with >= 5 SNVs (PTPRN2_e10 has 3)
N_DEL: dict[int, int] = {1: 71_810, 3: 72_638, 6: 71_340, 21: 67_973}  # del_len -> count
N_VAR = N_SNV + sum(N_DEL.values())  # 590,104 = the evaluate skill's "all" stratum
N_EXON_VAR = 599  # exons with >= 5 variants (PTPRN2_e10: 3 SNVs + 33 deletions)
N_CODON = 336  # coding cohort at keep 20
REF_WLT: dict[str, dict[str, int]] = {  # per_exon_delta README, ε 0.02 (a = base wins)
    "spliceai": {"a": 37, "b": 227, "tie": 334},
    "pangolin": {"a": 95, "b": 244, "tie": 259},
}
TOL = 1e-9
EXACT = False  # set by use_exact() (--exact): ±3 reference checks become log-only
# model -> csp055 exact-site lab cache (variant_id, score; inclusion-oriented 5-member mean,
# every SNV and deletion) = extended_fig_training_arms/compute_opensplice_arms.LAB_EXACT
ARM_TSV: dict[str, Path] = {}  # release copy: the csp055 lab caches are not released
ARM_FAMILIES: tuple[str, ...] = tuple(  # exact-only families (no ±3 references)
    f for f, arms in FAMILIES.items() if any(m in ARM_TSV for m in arms.values()))


def use_exact(data_dir: Path) -> None:
    """Swap ``MPRA`` / ``PRED`` / ``DEL_PRED`` for the exact-site inputs (release: derived
    from ``data_dir``'s prediction tables by ``exact_inputs.use_release_data``)."""

    global MPRA, PRED, DEL_PRED, EXACT
    sys.path.insert(0, str(ROOT / "variant_effect" / "metrics"))
    import exact_inputs  # noqa: E402  (only under --exact)

    exact_inputs.use_release_data(data_dir)
    exact_inputs.check()
    MPRA, PRED, DEL_PRED = exact_inputs.MPRA, exact_inputs.PRED["snv"], exact_inputs.PRED["del"]
    EXACT = True
    LOGGER.info("--exact: MPRA %s, PRED %s, DEL_PRED %s", MPRA, PRED, DEL_PRED)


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


def load_snvs(family: str, mod: ModuleType) -> pl.DataFrame:
    """OpenSplice SNVs with MaxEntScan region, ΔΨ and both arms' inclusion-oriented scores.

    Returns
    -------
    pl.DataFrame
        variant_id, exon_key, region, delta_psi_pct, base, ft.
    """

    snv = (pl.read_parquet(MPRA, columns=["variant_id", "exon_id", "mut_type",
                                          "dist_to_acceptor", "dist_to_donor",
                                          "delta_psi_pct"])
           .filter(pl.col("mut_type") == "sub")
           .select("variant_id", pl.col("exon_id").alias("exon_key"),
                   partition_expr(None).alias("region"), "delta_psi_pct"))
    assert snv.height == N_SNV and snv["variant_id"].is_unique().all(), snv.height
    counts = dict(snv.group_by("region").len().iter_rows())
    if EXACT:  # GNAO1_e2 relabels move SNVs between regions: log only
        LOGGER.info("--exact: SNV regions %s (±3 reference %s; log only)", counts, N_REGION)
    else:
        assert counts == N_REGION, counts
    LOGGER.info("%s SNVs from %s, %d exons; regions %s", f"{snv.height:,}", MPRA,
                snv["exon_key"].n_unique(), counts)
    return add_scores(snv, family, mod, PRED)


def load_deletions(family: str, mod: ModuleType) -> pl.DataFrame:
    """OpenSplice 1 / 3 / 6 / 21 nt deletions with ΔΨ and both arms' inclusion-oriented scores.

    Returns
    -------
    pl.DataFrame
        variant_id, exon_key, del_len, delta_psi_pct, base, ft.
    """

    dels = (pl.read_parquet(MPRA, columns=["variant_id", "exon_id", "del_len",
                                           "delta_psi_pct"])
            .filter(pl.col("del_len").is_in(list(N_DEL)))
            .select("variant_id", pl.col("exon_id").alias("exon_key"), "del_len",
                    "delta_psi_pct"))
    counts = dict(dels.group_by("del_len").len().iter_rows())
    assert counts == N_DEL and dels["variant_id"].is_unique().all(), counts
    LOGGER.info("%s deletions from %s, %d exons; by length %s", f"{dels.height:,}", MPRA,
                dels["exon_key"].n_unique(), dict(sorted(counts.items())))
    return add_scores(dels, family, mod, DEL_PRED)


def add_scores(variants: pl.DataFrame, family: str, mod: ModuleType,
               pred_path: Path) -> pl.DataFrame:
    """Join both arms' inclusion-oriented ensemble scores onto ``variants`` (1:1, no gaps).

    Parameters
    ----------
    variants
        Table with a ``variant_id`` column (= ``variant_key`` of ``pred_path``).
    family
        ``style.FAMILIES`` key.
    mod
        ``compute_group_metrics`` module (``orient_scores``).
    pred_path
        predictions.parquet with variant_key, score, model, score_direction.

    Returns
    -------
    pl.DataFrame
        ``variants`` plus columns ``base`` and ``ft``.
    """

    for arm, model in FAMILIES[family].items():
        if model in ARM_TSV:  # one file per model, every SNV and deletion (inclusion-oriented)
            src = ARM_TSV[model]
            pred = (pl.read_csv(src, separator="\t", columns=["variant_id", "score"],
                                schema_overrides={"score": pl.Float64})
                    .rename({"variant_id": "variant_key"}))
            direction = ["inclusion_positive"]
            assert pred["variant_key"].is_unique().all(), model
        else:
            src = pred_path
            pred = (pl.scan_parquet(pred_path).filter(pl.col("model") == model)
                    .select("variant_key", "score", "score_direction").collect())
            direction = pred["score_direction"].unique().to_list()
            assert len(direction) == 1 and pred["variant_key"].is_unique().all(), model
        inclusion, _ = mod.orient_scores(pred["score"].to_numpy(), direction[0])
        scores = pred.select(pl.col("variant_key").alias("variant_id"),
                             pl.Series(arm, inclusion))
        variants = variants.join(scores, on="variant_id", how="left", validate="1:1")
        missing = variants[arm].null_count() + variants[arm].is_nan().sum()
        assert missing == 0, f"{model}: {missing} of {variants.height} variants have no score"
        LOGGER.info("%s = %s (%s): %s scores from %s", arm, model, direction[0],
                    f"{pred.height:,}", src)
    return variants


def per_exon_rho(frame: pl.DataFrame, mod: ModuleType, min_n: int,
                 regions: tuple[str, ...]) -> pl.DataFrame:
    """ρ_base, ρ_ft and Δρ per exon x region, exons with >= ``min_n`` variants in the region.

    Region ``all`` takes every row of the exon; any other region filters ``frame["region"]``.

    Returns
    -------
    pl.DataFrame
        exon_key, region, n_var, rho_base, rho_ft, delta (finite ρ only).
    """

    rows: list[dict[str, object]] = []
    for (exon,), sub in sorted(frame.partition_by("exon_key", as_dict=True).items()):
        for region in regions:
            part = sub if region == "all" else sub.filter(pl.col("region") == region)
            if part.height < min_n:
                continue
            y = part["delta_psi_pct"].to_numpy()
            rho = {arm: mod.weighted_spearman(part[arm].to_numpy(), y)
                   for arm in ("base", "ft")}
            rows.append({"exon_key": exon, "region": region, "n_var": part.height,
                         "rho_base": rho["base"], "rho_ft": rho["ft"],
                         "delta": rho["ft"] - rho["base"]})
    out = pl.DataFrame(rows)
    n_nan = out.filter(~pl.col("delta").is_finite()).height
    LOGGER.info("per-exon ρ: %d exon x region rows, %d with a constant score/ΔΨ dropped",
                out.height, n_nan)
    return out.filter(pl.col("delta").is_finite())


def per_exon_c(path: Path) -> pl.DataFrame:
    """C, S and WT P per exon from one codon-shuffle track (ensemble mean, k = ``K``).

    Returns
    -------
    pl.DataFrame
        exon_key, C, S, orig_P (site mean of donor and acceptor).
    """

    track = (pl.scan_parquet(path)
             .filter((pl.col("member") == "ensemble_mean") & (pl.col("mode") == f"k{K}"))
             .collect())
    long = pl.concat([track.select(
        "exon_id", "codon_offset", "replicate", pl.lit(site).alias("site"),
        (pl.col(f"{site}_score") - pl.col(f"orig_{site}_score")).alias("dp"),
        pl.col(f"orig_{site}_score").alias("orig")) for site in SITES])
    offsets = long.group_by("exon_id", "site", "codon_offset").agg(
        pl.col("dp").mean(), pl.col("orig").first(), n_rep=pl.len(),
        n_orig=pl.col("orig").n_unique())
    assert offsets["n_rep"].n_unique() == 1 and (offsets["n_orig"] == 1).all(), path
    assert sorted(offsets["codon_offset"].unique()) == [-1, 0, 1], path

    def at(d: int) -> pl.Expr:
        return pl.col("dp").filter(pl.col("codon_offset") == d).first()

    per_site = offsets.group_by("exon_id", "site").agg(
        C=at(0) - 0.5 * (at(1) + at(-1)), S=-at(0), orig_P=pl.col("orig").first())
    out = per_site.group_by("exon_id").agg(  # both sites required, as the analysis repo
        pl.when(pl.col(c).is_not_null().sum() == len(SITES)).then(pl.col(c).mean()).alias(c)
        for c in ("C", "S", "orig_P"))
    LOGGER.info("%s: %d exons, %d replicates per offset", path, out.height,
                offsets["n_rep"][0])
    return out.rename({"exon_id": "exon_key"}).sort("exon_key")


def codon_scores(family: str) -> pl.DataFrame:
    """C of both arms plus the base arm's S and WT P, one row per cohort exon.

    Returns
    -------
    pl.DataFrame
        exon_key, C_base, C_ft, S_base, orig_P_base.
    """

    arms = {arm: per_exon_c(TRACKS / f"{family}.{t}.keep{KEEP}.parquet")
            for arm, t in TRACK_ARMS.items()}
    out = (arms["base"].rename({"C": "C_base", "S": "S_base", "orig_P": "orig_P_base"})
           .join(arms["ft"].select("exon_key", pl.col("C").alias("C_ft")), on="exon_key",
                 how="full", coalesce=True, validate="1:1")
           .select("exon_key", "C_base", "C_ft", "S_base", "orig_P_base"))
    assert out.height == N_CODON and out.null_count().sum_horizontal().item() == 0, out
    return out


def cross_check(table: pl.DataFrame, codon: pl.DataFrame, family: str) -> None:
    """Assert all-SNV ρ, win / loss / tie and C against the analysis repo's tables."""

    ref = (pl.read_csv(REF_DELTA, separator="\t").filter(pl.col("family") == family)
           .select("exon_key", "rho_base", pl.col("rho_lnc").alias("rho_ft")))
    ours = table.filter(pl.col("region") == "all")
    both = ours.join(ref, on="exon_key", how="full", coalesce=True, suffix="_ref")
    assert both.height == ours.height == ref.height == N_EXON_ALL, \
        (both.height, ours.height, ref.height)
    gap = max(float((both[c] - both[f"{c}_ref"]).abs().max()) for c in ("rho_base", "rho_ft"))
    assert gap < TOL, f"per-exon ρ differs from {REF_DELTA}: max |diff| {gap}"
    x, y = ours["rho_base"].to_numpy(), ours["rho_ft"].to_numpy()
    wlt = {"a": int((x > y + EPSILON).sum()), "b": int((y > x + EPSILON).sum())}
    wlt["tie"] = ours.height - wlt["a"] - wlt["b"]
    assert wlt == REF_WLT[family], wlt
    LOGGER.info("check ρ: %d exons = %s (max |diff| %.1e); ε %g base / ft / tie wins %s; "
                "median ρ %.3f -> %.3f, median Δρ %+.4f", ours.height, REF_DELTA.name, gap,
                EPSILON, wlt, np.median(x), np.median(y), np.median(y - x))

    ref_c = (pl.read_csv(REF_CODON, separator="\t")
             .filter((pl.col("family") == family) & (pl.col("k") == K)
                     & (pl.col("keep") == KEEP) & (pl.col("site") == "mean"))
             .pivot(on="arm", index="exon_key", values=["C", "S", "orig_P"])  # C_base, ...
             .rename(lambda c: c if c == "exon_key" else f"ref_{c}"))
    both = codon.join(ref_c, on="exon_key", how="full", coalesce=True)
    assert both.height == codon.height == ref_c.height == N_CODON
    pairs = {"C_base": "ref_C_base", "C_ft": "ref_C_lncrna", "S_base": "ref_S_base",
             "orig_P_base": "ref_orig_P_base"}
    gap = max(float((both[a] - both[b]).abs().max()) for a, b in pairs.items())
    assert gap < TOL, f"C differs from {REF_CODON}: max |diff| {gap}"
    LOGGER.info("check C: %d exons = %s (k %d, keep %d, site mean; max |diff| %.1e); "
                "mean C base %.3f, ft %.3f", codon.height, REF_CODON.name, K, KEEP, gap,
                codon["C_base"].mean(), codon["C_ft"].mean())


def exact_check(table: pl.DataFrame, family: str) -> None:
    """``--exact``: log the all-SNV ρ and win / loss / tie change vs the ±3 references."""

    ref = (pl.read_csv(REF_DELTA, separator="\t").filter(pl.col("family") == family)
           .select("exon_key", "rho_base", pl.col("rho_lnc").alias("rho_ft")))
    ours = table.filter(pl.col("region") == "all")
    both = ours.join(ref, on="exon_key", how="inner", suffix="_ref")
    gap = {c: (both[c] - both[f"{c}_ref"]).abs() for c in ("rho_base", "rho_ft")}
    x, y = ours["rho_base"].to_numpy(), ours["rho_ft"].to_numpy()
    wlt = {"a": int((x > y + EPSILON).sum()), "b": int((y > x + EPSILON).sum())}
    wlt["tie"] = ours.height - wlt["a"] - wlt["b"]
    LOGGER.info("--exact vs ±3 %s (log only): %d exons (±3 %d, shared %d); |Δρ| base max %.4f "
                "median %.4f, ft max %.4f median %.4f; ε %g base / ft / tie wins %s (±3 %s); "
                "median ρ %.3f -> %.3f, median Δρ %+.4f", REF_DELTA.name, ours.height,
                ref.height, both.height, gap["rho_base"].max(), gap["rho_base"].median(),
                gap["rho_ft"].max(), gap["rho_ft"].median(), EPSILON, wlt, REF_WLT[family],
                np.median(x), np.median(y), np.median(y - x))


def check_all_variants(table: pl.DataFrame, family: str) -> None:
    """Assert the ``all_variants`` exon / variant counts; log medians and ε win counts."""

    ours = table.filter(pl.col("region") == "all_variants")
    n_var = int(ours["n_var"].sum())
    assert ours.height == N_EXON_VAR and n_var == N_VAR, (ours.height, n_var)
    x, y = ours["rho_base"].to_numpy(), ours["rho_ft"].to_numpy()
    wlt = {"a": int((x > y + EPSILON).sum()), "b": int((y > x + EPSILON).sum())}
    wlt["tie"] = ours.height - wlt["a"] - wlt["b"]
    LOGGER.info("check all_variants (%s): %d exons, %s variants; ε %g base / ft / tie wins "
                "%s; median ρ %.3f -> %.3f, median Δρ %+.4f", family, ours.height,
                f"{n_var:,}", EPSILON, wlt, np.median(x), np.median(y), np.median(y - x))


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--family", required=True, choices=list(FAMILIES),
                        help="spliceai: SpliceAI -> FRESP; pangolin: base -> lncRNA-FT; "
                             "loris_vs_{joint,mrna}: joint training / SpliceAI(mRNA-FT) -> "
                             "SpliceAI-LORIS (exact only, ARM_TSV)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="release data/ (predictions/opensplice.tsv.gz)")
    parser.add_argument("--outdir", default=str(ROOT / "runs" / "periodicity" / HERE.name / "compute"),
                        help="output dir for <family>.per_exon.tsv and the log")
    parser.add_argument("--min-var", type=int, default=5,
                        help="min variants of an exon in a region for its ρ (default 5)")
    parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                        help="on by default (2026-11-19; --no-exact: the retired ±3 readout); "
                        "csp052 exact-site inputs (exact_inputs MPRA, PRED snv / del); "
                        "default outdir data/compute.exact; ±3 checks log only, C null")
    args = parser.parse_args()
    if args.family in ARM_FAMILIES and not args.exact:
        parser.error(f"--family {args.family}: the ARM_TSV caches are exact-site only")
    if args.exact and args.outdir == parser.get_default("outdir"):
        args.outdir += ".exact"
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.family}.per_exon.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("log: %s", log)
    if args.exact:
        use_exact(Path(os.path.expandvars(os.path.expanduser(args.data_dir))))

    mod = import_script("compute_group_metrics", METRICS_SCRIPT)
    LOGGER.info("metric code: %s", METRICS_SCRIPT)
    snv = load_snvs(args.family, mod)
    rho = per_exon_rho(snv, mod, args.min_var, REGIONS)
    cols = ["exon_key", "delta_psi_pct", "base", "ft"]
    variants = pl.concat([snv.select(cols), load_deletions(args.family, mod).select(cols)])
    rho_all = (per_exon_rho(variants, mod, args.min_var, ("all",))
               .with_columns(region=pl.lit("all_variants")))
    if EXACT:  # the codon-shuffle tracks are ±3 window-max reads, no exact counterpart
        codon = pl.DataFrame(schema={"exon_key": pl.String, "C_base": pl.Float64,
                                     "C_ft": pl.Float64, "S_base": pl.Float64,
                                     "orig_P_base": pl.Float64})
        LOGGER.info("--exact: C / S / WT P left null (codon-shuffle tracks are ±3 reads)")
    else:
        codon = codon_scores(args.family)
        outside = codon.join(rho.filter(pl.col("region") == "all"), on="exon_key", how="anti")
        assert codon.join(snv, on="exon_key", how="anti").height == 0, "cohort exon not in MPRA"
        LOGGER.info("codon cohort: %d exons, %d with < %d SNVs (no ρ): %s", codon.height,
                    outside.height, args.min_var, outside["exon_key"].to_list())
    if args.min_var == 5:
        if EXACT:
            if args.family in ARM_FAMILIES:  # REF_DELTA / REF_WLT cover spliceai / pangolin only
                LOGGER.info("%s: no ±3 reference, exact_check skipped", args.family)
            elif not REF_DELTA.exists():  # release copy: the ±3 reference is not released
                LOGGER.info("%s absent: exact_check (log only) skipped", REF_DELTA)
            else:
                exact_check(rho, args.family)
        else:
            cross_check(rho, codon, args.family)
        check_all_variants(rho_all, args.family)

    table = (pl.concat([rho, rho_all]).join(codon, on="exon_key", how="left")
             .sort("exon_key", "region"))
    out = outdir / f"{args.family}.per_exon.tsv"
    table.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d rows)", out, table.height)
    LOGGER.info("per region:\n%s", table.group_by("region").agg(
        n_exon=pl.len(), n_var=pl.col("n_var").sum(),
        n_with_C=pl.col("C_base").is_not_null().sum(),
        median_rho_base=pl.col("rho_base").median(), median_rho_ft=pl.col("rho_ft").median(),
        median_delta=pl.col("delta").median()).sort("region"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
