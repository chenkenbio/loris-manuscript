#!/usr/bin/env python3
"""COMPUTE: MaPSy ESM classification (auPRC + PR curves; AUROC as a reference), one CAGI5 split.

An exonic splicing mutation (ESM, CAGI5 MaPSy; Mount et al. 2019, *Hum Mutat* 40:1215)
changes the allelic ratio >= 1.5-fold and passes Fisher's exact test at 5% FDR, both in vivo
and in vitro (the table's ``esm`` / ``esm_direction``). For the panels of
``style.mapsy_row(--set)`` and every model of ``style.ALL_MODELS`` (``MODELS`` + the extended
base vs lncRNA-FT pairs of ``style.FT_PAIRS``, as ``compute_pr.py``) it computes the auPRC
(= average precision) over all SNVs of the split and the PR curve behind it. The figure
plots auPRC: at 3-9% prevalence it weighs the top of the ranking, where models differ,
while AUROC is dominated by the many easy negatives. CAGI5 itself scored ROC AUC, so the
AUROC is written too, as a reference value (not plotted).

* consistent (CAGI5's "definitive" set): official ESMs minus those whose direction differs
  in vivo vs in vitro (none on either split), ranked by ``|score|``: CAGI5 predictors
  submitted a direction-free P(ESM).
* mutant only: consistent ESMs that lower splicing in both assays (``esm_direction ==
  "lower"``); the gain ESMs count as negatives. Ranked by ``-score``.

Scores are inclusion-oriented (Δdonor + Δacceptor at the exon's annotated sites, csp001's
``score_mpra_variants.py``, GRCh37 window). CAGI5's overall agreement and odds ratio are not
computed: both need calibrated probabilities, which raw Δ scores are not.

* Rows: ``set == --set``, minus the rows with a site > 499 nt from the variant (11 test rows,
  long exons), for every model: SpliceTransformer's output window is variant +-500 nt, so
  its read there is meaningless. This is the analysis repo's ``eval_mapsy.py
  --max-site-dist 499``.
* auPRC: the step-sum of ``compute_pr.pr_points`` (the recall-increase points), asserted
  equal to sklearn ``average_precision_score``; the MFASS / Vex-seq rows use the same curve.
* AUROC: sklearn ``roc_auc_score`` of the same ranking.

Sources (read-only unless noted):

* Variants: ``data/MaPSy/mapsy.hg19.tsv``.
* ``analysis/mapsy_benchmark/preds/``: ``spliceai.{lncrna,base}.ens``, ``spt.base`` and
  ``pangolin.published.ens`` (official Pangolin v2, 12 nets, the lab scorer) as
  ``pangolin.base.ens12``.
* This folder's csp031 scores (``score_mapsy.sh`` -> ``data/scores/mapsy/members/``):
  SpliceAI mRNA-FT and Pangolin mRNA-/lncRNA-FT (ensemble = member mean, ``member_mean()``
  of ``compute_pr.py``), and ``ag.base.S16384``. Both cover all 5,698 rows (train + test).
* SpliceAI2: the official CLI, ``compute_pr.load_spliceai2("mapsy")`` (all 5,698 records,
  GRCh37 coordinates, inclusion-positive; git-ignored, internal licence).
* joint-base (``style.JOINTBASE``, csp038; opt-in, ``--with-jointbase``, as in
  ``compute_pr.py``): the member mean of ``../extended_fig_joint_base/data/scores/mapsy/``
  (its ``score_all.sh``, GRCh37 as ``score_mapsy.sh``; ``JOINTBASE_SCORES``), all 5,698 rows.
* lncRNA-only (``style.LNCBASE``, csp040; opt-in, ``--with-lncbase``, as joint-base): the
  member mean ``../extended_fig_lncRNA-only/data/scores/mapsy/lncbase.ens.tsv``
  (``LNCBASE_SCORES``), all 5,698 rows.
* SpliceBERT base (the 5 GTEx (mRNA) models) and lncRNA-FT (mlm-mrna-lncrna-ft, those models
  fine-tuned on lncRNA): the analysis folder ``splicebert_ft/csp040.mlm-mrna-lncrna-ft``'s
  ``preds_lab/ens/mapsy/`` member means (``SPLICEBERT_MAPSY``; the lab's 1024-nt scorer,
  GRCh37, the Vex-seq protocol), all 5,698 rows.
* AlphaGenome / SpliceTransformer lncRNA-FT (``FT_PAIR_MAPSY``, csp041): AG
  ``ag.decFT.lr5e-4.S16384`` = ``../extended_fig_alphagenome_ft``'s csp034 score (S16384);
  SpT ``spt.fullFT.lr1e-4`` (csp045; csp026's ``spt.frozenFT.lr3e-4`` until 2026-11-03) =
  this folder's ``data/scores/mapsy/members/`` (randi,
  ``../fig2_fas_sub-ins-del/archived/pm50_readout/score_fas_fixed.sbatch``: the scorer and args of ``spt.base``'s
  ``mapsy_benchmark`` run). One checkpoint each, all 5,698 rows.

Checks (every run):

* Source: csp031's re-scored SpliceAI lncRNA-FT members match the existing mapsy_benchmark
  members, and their mean matches ``preds/spliceai.lncrna.ens`` (GPU noise: 1e-2, as for
  csp030). The existing members' mean reproduces that ensemble exactly (1e-6, TSV rounding).
* Reference: the mutant-only auPRC (also via ``auprc_cols`` of ``eval_mapsy.py``, imported
  read-only) equals the repo's ``eval/metrics.tsv`` of the split for the 4 models with
  existing scores. This ties rows, labels, scores and orientation to the repo.
* Counts: (n, n ESMs) per answer set equal ``EXPECTED``.

Writes ``<outdir>/mapsy_<set>.auprc.tsv`` / ``.auroc.tsv`` (dataset, class, region, model,
auprc | auroc, n, n_esm, prevalence), ``.pr_curves.tsv`` (KEY, recall, precision) and a
timestamped log beside them.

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
from types import ModuleType

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_pr import (SPLICEAI2, SPLICEAI2_DIR, abs_diff, check_ref,  # noqa: E402
                        import_script, load_spliceai2, member_mean, pr_points, use_exact,
                        with_jointbase, with_lncbase)
from style import (ALL_MODELS, ANALYSIS, HERE, JOINT_DIR, JOINTBASE, LNC_DIR,  # noqa: E402
                   LNCBASE, mapsy_row)

LOGGER = logging.getLogger("compute_mapsy")
MAPSY = ANALYSIS / "data/MaPSy/mapsy.hg19.tsv"
BENCH = ANALYSIS / "analysis/mapsy_benchmark"
EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "helpers/eval_mapsy.py"  # release copy
REF_METRICS = BENCH / "eval/metrics.tsv"
CSP031 = HERE / "data/scores/mapsy/members"
MAX_SITE_DIST = 499  # = eval_mapsy.py --max-site-dist (SpliceTransformer reach)
PREDS_DIR = BENCH / "preds"  # of PREDS (--exact: exact_inputs.MAPSY_PREDS, compute_pr.use_exact)
PREDS: dict[str, str] = {  # model -> existing mapsy_benchmark/preds/<handle>.tsv
    "spliceai.lncrna.ens": "spliceai.lncrna.ens",
    "spliceai.base.ens": "spliceai.base.ens",
    "pangolin.base.ens12": "pangolin.published.ens",
    "spt.base": "spt.base",
}
JOINTBASE_SCORES: dict[str, Path] = {  # model -> score TSV of all rows; --with-jointbase only
    JOINTBASE: JOINT_DIR / "data/scores/mapsy/jointbase.ens.tsv",
}
LNCBASE_SCORES: dict[str, Path] = {  # as JOINTBASE_SCORES; --with-lncbase only
    LNCBASE: LNC_DIR / "data/scores/mapsy/lncbase.ens.tsv",
}
# SpliceBERT base (GTEx (mRNA) models) / lncRNA-FT (mlm-mrna-lncrna-ft): the lab's 1024-nt
# scorer, GRCh37, 5-member means of every row (build_ensembles.py there), as Vex-seq
SB_FT = ANALYSIS / "analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
SPLICEBERT_MAPSY: dict[str, Path] = {  # model -> score TSV of all rows (as JOINTBASE_SCORES)
    "splicebert.base.ens": SB_FT / "preds_lab/ens/mapsy/splicebert.mlm-mrna-ft.ens.tsv",
    "splicebert.lncrna.ens": SB_FT / "preds_lab/ens/mapsy/splicebert.mlm-mrna-lncrna-ft.ens.tsv",
}
# AG / SpT lncRNA-FT of the extended FT pairs (csp041): one checkpoint each, every row
FT_PAIR_MAPSY: dict[str, Path] = {  # model -> score TSV of all rows (as JOINTBASE_SCORES)
    "ag.decFT.lr5e-4.S16384": (HERE.parent / "extended_fig_alphagenome_ft/data/scores/mapsy/"
                               "members/ag.decFT.lr5e-4.S16384.tsv"),
    "spt.fullFT.lr1e-4": CSP031 / "spt.fullFT.lr1e-4.tsv",
}
N_MAPSY = 5_698  # rows of mapsy.hg19.tsv (train + test, far rows included)
EXPECTED: dict[tuple[str, str], tuple[int, int]] = {  # (split, answer set) -> (n, ESMs)
    ("train", "consistent"): (4_951, 440), ("train", "mutant_only"): (4_951, 353),
    ("test", "consistent"): (736, 25), ("test", "mutant_only"): (736, 19),
}


def load_variants(split: str) -> pl.DataFrame:
    """SNVs of one CAGI5 split with both answer-set labels.

    Returns
    -------
    pl.DataFrame
        variant_key, consistent, mutant_only (bool labels).
    """

    raw = (pl.read_csv(MAPSY, separator="\t", infer_schema_length=10_000)
           .filter(pl.col("set") == split))
    far = ((pl.col("dist_to_acceptor").abs() > MAX_SITE_DIST)
           | (pl.col("dist_to_donor").abs() > MAX_SITE_DIST))
    n_far = raw.filter(far).height
    raw = raw.filter(~far)
    esm = pl.col("esm") == 1
    assert raw.select((esm == (pl.col("esm_direction") != "none")).all()).item()
    same_sign = pl.col("log2_vivo_ratio").sign() == pl.col("log2_vitro_ratio").sign()
    out = raw.select("variant_key", (esm & same_sign).alias("consistent"),
                     (esm & same_sign & (pl.col("esm_direction") == "lower"))
                     .alias("mutant_only"))
    lower = raw.filter(esm & same_sign).select(
        ((pl.col("esm_direction") == "lower") == (pl.col("log2_vivo_ratio") < 0)).all()).item()
    assert lower, "esm_direction disagrees with the sign of the allelic ratios"
    assert out["variant_key"].is_unique().all() and out.null_count().sum_horizontal().item() == 0
    LOGGER.info("MaPSy %s: %s SNVs from %s (%d with a site > %d nt dropped); official ESMs %d, "
                "consistent %d, mutant only %d", split, f"{out.height:,}", MAPSY, n_far,
                MAX_SITE_DIST, int(raw.select(esm.sum()).item()), int(out["consistent"].sum()),
                int(out["mutant_only"].sum()))
    return out


def read_scores(path: Path) -> pl.DataFrame:
    """(variant_key, score) of one scorer TSV."""

    return pl.read_csv(path, separator="\t", columns=["variant_key", "score"])


def load_scores(model: str) -> tuple[pl.DataFrame, str]:
    """Inclusion-oriented scores of one model and their source (for the log)."""

    if model == SPLICEAI2:
        return load_spliceai2("mapsy"), str(SPLICEAI2_DIR / "mapsy.spliceai2_cli_scores.tsv.gz")
    if model in PREDS:
        path = PREDS_DIR / f"{PREDS[model]}.tsv"
        return read_scores(path), str(path)
    if model == "ag.base.S16384":
        path = CSP031 / f"{model}.tsv"
        return read_scores(path), str(path)
    member_means = JOINTBASE_SCORES | LNCBASE_SCORES | SPLICEBERT_MAPSY | FT_PAIR_MAPSY
    if model in member_means:  # every MaPSy row once, before the split
        path = member_means[model]
        scores = read_scores(path)
        assert scores.height == N_MAPSY and scores["variant_key"].is_unique().all(), scores.height
        return scores, str(path)
    return member_mean(CSP031, model, "variant_key"), f"mean of csp031 members in {CSP031}"


def compute(variants: pl.DataFrame, split: str,
            models: tuple[str, ...] | None = None) -> dict[str, list]:
    """auPRC rows, PR curves and AUROC rows of every model in both answer sets.

    ``models`` defaults to ``ALL_MODELS`` (``--with-jointbase``: + ``JOINTBASE``;
    ``--with-lncbase``: + ``LNCBASE``).
    """

    ds, _, panels = mapsy_row(split)
    out: dict[str, list] = {"auprc": [], "pr_curves": [], "auroc": []}
    for model in ALL_MODELS if models is None else models:
        scores, source = load_scores(model)
        assert scores["variant_key"].is_unique().all(), model
        points = variants.join(scores, on="variant_key", how="left", validate="1:1")
        missing = points["score"].null_count() + points["score"].is_nan().sum()
        assert missing == 0, f"{model}: {missing} of {variants.height} variants have no score"
        LOGGER.info("%s: %d of %d source rows used (%s)", model, points.height, scores.height,
                    source)
        score = points["score"].to_numpy()
        for vclass, region in panels:
            label = points[vclass].to_numpy()
            rank = np.abs(score) if vclass == "consistent" else -score
            n, n_esm = label.size, int(label.sum())
            assert (n, n_esm) == EXPECTED[(split, vclass)], (split, vclass, n, n_esm)
            key = {"dataset": ds, "class": vclass, "region": region, "model": model}
            stats = {"n": n, "n_esm": n_esm, "prevalence": n_esm / n}

            recall, precision = pr_points(label, rank)
            auprc = float(np.sum(np.diff(recall) * precision[1:]))
            ap = float(average_precision_score(label, rank))
            assert np.isclose(auprc, ap, rtol=0, atol=1e-12), (model, vclass, auprc, ap)
            out["auprc"].append({**key, "auprc": auprc, **stats})
            out["pr_curves"].append(pl.DataFrame({"recall": recall, "precision": precision})
                                    .with_columns(**{k: pl.lit(v) for k, v in key.items()}))
            out["auroc"].append({**key, "auroc": float(roc_auc_score(label, rank)), **stats})
    return out


def check_sources() -> None:
    """csp031's lncRNA-FT re-scores reproduce the existing MaPSy members and ensemble."""

    old_dir = BENCH / "preds/members"
    ens = read_scores(BENCH / "preds/spliceai.lncrna.ens.tsv")
    old = [read_scores(old_dir / f"spliceai.lncrna.m{i}.tsv") for i in range(1, 6)]
    for i, ref in enumerate(old, 1):
        n, d, med = abs_diff(read_scores(CSP031 / f"spliceai.lncrnaFT.m{i}.tsv"), ref)
        LOGGER.info("check spliceai.lncrnaFT.m%d: csp031 vs %s, n=%d, max |Δ| = %.2e, "
                    "median |Δ| = %.2e", i, old_dir, n, d, med)
        check_ref(n == ref.height and d < 1e-2, (i, n, d))
    old_mean = (pl.concat(old).group_by("variant_key").agg(pl.col("score").mean()))
    n, d, _ = abs_diff(old_mean, ens)
    LOGGER.info("check: mean of the existing members vs preds/spliceai.lncrna.ens, n=%d, "
                "max |Δ| = %.2e", n, d)
    check_ref(n == ens.height and d < 1e-6, (n, d))
    n, d, med = abs_diff(member_mean(CSP031, "spliceai.lncrna.ens", "variant_key"), ens)
    LOGGER.info("check: mean of the csp031 members vs preds/spliceai.lncrna.ens, n=%d, "
                "max |Δ| = %.2e, median |Δ| = %.2e", n, d, med)
    check_ref(n == ens.height and d < 1e-2, (n, d))


def check_reference(auprc: pl.DataFrame, variants: pl.DataFrame, split: str,
                    mod: ModuleType) -> None:
    """Mutant-only auPRC of the 4 models with existing scores == ``eval/metrics.tsv``."""

    ref = (pl.read_csv(REF_METRICS, separator="\t")
           .filter((pl.col("set") == split) & (pl.col("assay") == "esm")
                   & (pl.col("score_col") == "score") & (pl.col("metric") == "auprc")))
    for model, handle in PREDS.items():
        scores, _ = load_scores(model)
        points = variants.join(scores, on="variant_key", validate="1:1")
        label = points["mutant_only"].to_numpy()
        theirs = float(mod.auprc_cols(label, points["score"].to_numpy()[:, None])[0])
        mine = auprc.filter((pl.col("model") == model)
                            & (pl.col("class") == "mutant_only"))["auprc"].item()
        row = ref.filter(pl.col("model") == handle)
        assert row.height == 1, (handle, row.height)
        assert (row["n"].item(), row["n_pos"].item()) == (label.size, label.sum()), row
        value = row["value"].item()
        LOGGER.info("check %s: mutant-only auPRC %.4f (auprc_cols %.4f) vs %s %s %s %.4f, "
                    "|Δ| = %.1e", model, mine, theirs, REF_METRICS, split, handle, value,
                    abs(mine - value))
        assert abs(mine - theirs) < 1e-12, (model, mine, theirs)
        check_ref(abs(mine - value) < 1e-12, (model, mine, value))


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--set", dest="split", required=True, choices=["train", "test"],
                        help="CAGI5 split")
    parser.add_argument("--outdir", default=None,
                        help="output dir for mapsy_<set>.*.tsv and the log (default "
                             "data/compute; --exact: data/compute.exact)")
    parser.add_argument("--with-jointbase", action="store_true",
                        help=f"also {JOINTBASE} (csp038; opt-in, needs another --outdir)")
    parser.add_argument("--with-lncbase", action="store_true",
                        help=f"also {LNCBASE} (csp040; opt-in, needs another --outdir)")
    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                        help="csp052 exact-site readout (compute_pr.use_exact(): "
                             "../exact_inputs.py twins); default --outdir data/compute.exact")
    args = parser.parse_args()
    if args.exact and (args.with_jointbase or args.with_lncbase):
        parser.error("--exact: no exact scores for joint-base / lncRNA-only")
    outdir = Path(os.path.expandvars(os.path.expanduser(
        args.outdir or str(HERE / "data" / ("compute.exact" if args.exact else "compute")))))
    models = with_jointbase(ALL_MODELS, args.with_jointbase, outdir, parser)
    models = with_lncbase(models, args.with_lncbase, outdir, parser)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"mapsy_{args.split}"
    log = outdir / f"{stem}.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("log: %s", log)
    if args.exact:  # before any input is read (no joint-base / lncRNA-only: models = ALL_MODELS)
        models = use_exact(sys.modules[__name__])

    variants = load_variants(args.split)
    check_sources()
    tables = compute(variants, args.split, models)
    frames = {name: pl.concat(rows) if name == "pr_curves" else pl.DataFrame(rows)
              for name, rows in tables.items()}
    mod = import_script("eval_mapsy", EVAL_SCRIPT)
    LOGGER.info("auPRC check via %s", EVAL_SCRIPT)
    check_reference(frames["auprc"], variants, args.split, mod)

    key = ["dataset", "class", "region", "model"]
    for name, df in frames.items():
        out = outdir / f"{stem}.{name}.tsv"
        (df.select(*key, "recall", "precision") if name == "pr_curves" else df).write_csv(
            out, separator="\t")
        LOGGER.info("wrote %s (%d rows)", out, df.height)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        for name in ("auprc", "auroc"):
            LOGGER.info("%s:\n%s", name, frames[name].pivot(
                on="model", index=["class", "n", "n_esm"], values=name))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
