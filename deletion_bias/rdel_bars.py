#!/usr/bin/env python3
"""COMPUTE: 1 nt vs 3 nt |impact| bars, R_del tests and per-model R_del (Fig. 1a, 1b, ED Fig. 1).

Compute-only extract of the manuscript's ``fig1_1nt3nt_deletions/panel_del_1v3_ybreak.py``
(``pooled_bars``, ``ratio_test``, ``gap_sets``, ``model_bars_ens``, ``log2_models``, ``load``) and
``panel_del_1v3_ybreak_models.py`` (``load`` -> :func:`load_models`), with their helpers
``panel_del_distance_1v3.cluster_boot`` and ``panel_del_violin.p_stars``; the plotting code is not
copied. Inputs: ``deletions.py`` on the release ``data/`` (``exact_inputs.use_release_data``) and,
for ``--table rdel_models``, the ``compute_del1v3_bias.py --keep-ties`` outputs (``--del1v3-dir``).

* ``--table bars`` (Fig. 1a; ``--no-stop``: ED Fig. 1's stop-gain-free twin): the strand-correct
  exonic / intronic deletion sets (``gap_sets``, k = 3), measured |ΔΨ| and SpliceAI ensemble
  |ΔP| x 50 (``V4_PRED_SCALE``: 100 x |Δacc + Δdon| / 2) pooled means with exon-bootstrap CIs
  (``bars.csv``) and R_del with its paired exon-bootstrap CI + two-sided Mann-Whitney U
  (``tests.csv``) = ``panel_del_1v3_ybreak.py --v10 --ens --exact``'s dump.
* ``--table rdel_models`` (Fig. 1b): log2(R_del) of the measured row + the base models, R_del and
  CIs from ``compute_del1v3_bias`` (``models.csv``) = ``panel_del_1v3_ybreak.py --v8 --ens
  --exact --log2``'s dump.
* ``--table model_bars`` (ED Fig. 1): the bars and tests of every base model on the exonic, exonic
  stop-gain-free and intronic sets (``bars.csv``, ``tests.csv``) =
  ``panel_del_1v3_ybreak_models.py --exact``'s dump.

SpliceAI2 is not released (licence): its rows are skipped (logged).

Usage (base env)::

    python rdel_bars.py --table bars --outdir runs/deletion_bias/rdel_bars/bars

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

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deletions  # noqa: E402
from deletions import FAMILY_MEMBERS, stop_status  # noqa: E402
from deletions import load as load_deletions  # noqa: E402

LOGGER = logging.getLogger("rdel_bars")
HERE = Path(__file__).resolve().parent
# constants of the source modules (panel_del_distance, panel_del_distance_1v3, panel_del_1v3_ybreak,
# compose_del_ecdf_models, fig1 style)
KINDS: dict[str, str] = {"measured": "x", "pred": "y"}  # value -> points column
INTRON_MIN_NT: dict[str, int] = {"acceptor": 20, "donor": 6}
NOSTOP_TITLE = "stop-gain deletions excluded"
GROUPS: tuple[str, ...] = ("1nt", "3nt")
N_BOOT = 2000
SEED = 0
EXON_END_K = 3  # v2 exonic: no overlap with the exon's first / last k nt (MaxEntScan's 3)
V4_PRED_SCALE = 100 / 2
REGIONS: tuple[str, ...] = ("exonic", "intronic")
ALL_NOSTOP_FAMILIES: tuple[str, ...] = ("spliceai", "spliceai2", "pangolin", "alphagenome",
                                        "splicebert", "sptransformer")
FAMILY_LABELS: dict[str, str] = {"spliceai": "SpliceAI", "spliceai2": "SpliceAI2", "pangolin": "Pangolin",
                                 "alphagenome": "AlphaGenome", "splicebert": "SpliceBERT",
                                 "sptransformer": "SpliceTransformer"}
ENS_FAMILY = "spliceai_ens"
ENS_SRC = HERE.parent / "runs" / "deletion_bias" / "compute_del1v3.ties.exact"  # --del1v3-dir
ENS_MODELS: dict[str, str] = {
    "spliceai": "spliceai.base.ens", "spliceai2": "spliceai2.base.ens",
    "pangolin": "pangolin.base.ens12", "alphagenome": "ag.base.S16384",
    "splicebert": "splicebert.base.ens", "sptransformer": "spt.base",
}
# panel_del_1v3_ybreak_models: ALL_NOSTOP_FAMILIES -> its ensemble / lab-scored twin
ENS_TWINS: dict[str, str] = {
    "spliceai": "spliceai_ens", "spliceai2": "spliceai2_ens", "pangolin": "pangolin_ens",
    "alphagenome": "alphagenome_lab", "splicebert": "splicebert_ens",
    "sptransformer": "sptransformer_lab",
}
NOT_RELEASED = ("spliceai2",)  # release: no SpliceAI2 scores (licence)
FAMILIES: tuple[str, ...] = tuple(ENS_TWINS[f] for f in ALL_NOSTOP_FAMILIES if f not in NOT_RELEASED)
PANELS: tuple[str, ...] = ("measured", *FAMILIES)


def cluster_boot(s: np.ndarray, n: np.ndarray, n_boot: int, seed: int = SEED
                 ) -> tuple[float, float]:
    """95 % percentile CI of the pooled mean ``sum(s) / sum(n)``, resampling exons.

    Parameters
    ----------
    s, n
        Per-exon sum of the values and number of deletions.
    n_boot
        Bootstrap replicates.
    seed
        Seed of the replicate draws.

    Returns
    -------
    tuple[float, float]
        The 2.5 % and 97.5 % percentiles of the replicate pooled means.
    """

    idx = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    boot = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def p_stars(p: float) -> str:
    """``n.s.`` / ``*`` / ``**`` / ``***`` for p >= 0.05 / < 0.05 / < 0.01 / < 0.001."""

    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def pooled_bars(pts: pl.DataFrame, keys: list[str], n_boot: int) -> list[dict]:
    """Pooled mean |impact| and exon-bootstrap CI per (kind, ``keys``, length) cell.

    Parameters
    ----------
    pts
        Deletions with exon_id, group, x, y and ``keys``.
    keys
        Cell columns besides the length (``[]`` or ``["bin_lo"]``).
    n_boot
        Bootstrap replicates per cell.

    Returns
    -------
    list[dict]
        One row per cell: kind, ``keys``, group, n, n_exon, mean, ci_lo, ci_hi.
    """

    rows = []
    for kind, col in KINDS.items():
        per_exon = (pts.group_by(*keys, "group", "exon_id")
                    .agg(pl.len().alias("n"), pl.col(col).abs().sum().alias("s"))
                    .sort(*keys, "group", "exon_id"))  # fixed order: reproducible draws
        for cell in per_exon.partition_by(*keys, "group", maintain_order=True):
            s, n = cell["s"].to_numpy(), cell["n"].to_numpy()
            ci_lo, ci_hi = cluster_boot(s, n, n_boot)
            rows.append({"kind": kind, **{k: cell[k][0] for k in (*keys, "group")},
                         "n": int(n.sum()), "n_exon": len(n), "mean": s.sum() / n.sum(),
                         "ci_lo": ci_lo, "ci_hi": ci_hi})
    return rows


def ratio_test(pts: pl.DataFrame, n_boot: int, seed: int = SEED) -> list[dict]:
    """R_del = pooled mean |impact| 1 nt / 3 nt per kind, its CI, and a 1 nt vs 3 nt test.

    The CI: each replicate resamples the region's exons with both lengths kept together (as
    ``panel_del_distance_1v3_delta.paired_boot``). The test: a two-sided Mann-Whitney U of
    the per-deletion |impact|, 1 nt vs 3 nt (unit = one deletion).

    Parameters
    ----------
    pts
        Deletions of one region with exon_id, group, x and y.
    n_boot
        Bootstrap replicates of the CI.
    seed
        Seed of the replicate draws.

    Returns
    -------
    list[dict]
        One row per kind: kind, n_1nt, n_3nt, n_exon, mean_1nt, mean_3nt, R_del, ci_lo, ci_hi
        (95 % percentile paired exon-bootstrap CI), U (Mann-Whitney U of the 1 nt |impact|),
        p (its two-sided p), stars (``panel_del_violin.p_stars``), n_boot.
    """

    rows = []
    for kind, col in KINDS.items():
        per_exon = (pts.group_by("exon_id", "group")
                    .agg(pl.len().alias("n"), pl.col(col).abs().sum().alias("s"))
                    .pivot(on="group", index="exon_id", values=["s", "n"])
                    .fill_null(0)
                    .sort("exon_id"))  # reproducible draws
        s1, n1, s3, n3 = (per_exon[c].to_numpy().astype(float)
                          for c in ("s_1nt", "n_1nt", "s_3nt", "n_3nt"))
        idx = np.random.default_rng(seed).integers(0, len(n1), (n_boot, len(n1)))
        boot = (s1[idx].sum(axis=1) / n1[idx].sum(axis=1)) / (s3[idx].sum(axis=1)
                                                              / n3[idx].sum(axis=1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        a1, a3 = (pts.filter(pl.col("group") == g)[col].abs().to_numpy() for g in GROUPS)
        res = mannwhitneyu(a1, a3, alternative="two-sided")
        p = float(res.pvalue)
        mean1, mean3 = s1.sum() / n1.sum(), s3.sum() / n3.sum()
        rows.append({"kind": kind, "n_1nt": int(n1.sum()), "n_3nt": int(n3.sum()),
                     "n_exon": len(n1), "mean_1nt": mean1, "mean_3nt": mean3,
                     "R_del": mean1 / mean3, "ci_lo": float(lo), "ci_hi": float(hi),
                     "U": float(res.statistic), "p": p, "stars": p_stars(p),
                     "n_boot": n_boot})
    return rows


def gap_sets(no_stop: bool = False, k: int = EXON_END_K,
             family: str = ENS_FAMILY) -> dict[str, pl.DataFrame]:
    """Strand-correct exonic / intronic 1 nt and 3 nt deletions, by intact nt to the exon ends.

    Exon 0-based closed ``[exon_start, exon_end]``, deletion ``[del_start, del_start +
    del_len)`` (as :func:`panel_del_distance.in_exon_deletions`; ties at the exon centre
    kept). Exonic: >= ``k`` intact exonic nt to both junctions, i.e. no overlap with the
    exon's first / last ``k`` nt. Intronic: entirely in an intron, >= ``INTRON_MIN_NT`` intact
    intronic nt from its site (3′SS 20, 5′SS 6: past the MaxEntScan motif).

    Parameters
    ----------
    no_stop
        Keep the exonic deletions without stop-codon gain only (``stop_status`` ``"kept"``).
    k
        Exon-end nt a kept exonic deletion must not overlap.
    family
        ``style.FAMILY_MEMBERS`` key of the predictions (y).

    Returns
    -------
    dict
        ``exonic`` / ``intronic``: ``deletions.load`` points (variant_id, exon_id, region =
        the MaxEntScan label, unused, del_len, group, x, y).
    """

    pts = load_deletions(family, region="all")["points"]
    cols = pts.columns
    pts = stop_status(pts, Path(deletions.SRC) / "deletion_frame.parquet").join(
        pl.read_parquet(Path(deletions.SRC) / "opensplice.mpra.partitioned.parquet",
                        columns=["variant_id", "strand", "del_start", "exon_start",
                                 "exon_end"]),
        on="variant_id", how="inner", validate="1:1", maintain_order="left")
    end = pl.col("del_start") + pl.col("del_len")  # first base past the deletion
    in_left = pl.col("del_start") - pl.col("exon_start")  # intact exonic nt, genomic left
    in_right = pl.col("exon_end") - end + 1  # ... genomic right
    out_left = pl.col("exon_start") - end  # intact intronic nt, deletion left of the exon
    out_right = pl.col("del_start") - pl.col("exon_end") - 1  # ... right of the exon
    plus = pl.col("strand") == "+"
    acc = pl.when(plus).then(out_left).otherwise(out_right)  # the 3′SS intron
    don = pl.when(plus).then(out_right).otherwise(out_left)  # the 5′SS intron
    exonic = (in_left >= k) & (in_right >= k)
    if no_stop:
        exonic = exonic & (pl.col("reason") == "kept")
    intronic = (acc >= INTRON_MIN_NT["acceptor"]) | (don >= INTRON_MIN_NT["donor"])
    sets = {"exonic": pts.filter(exonic).select(cols),
            "intronic": pts.filter(intronic).select(cols)}
    LOGGER.info("strand-correct sets of %s (exonic: >= %d intact exonic nt to both ends%s; "
                "intronic: >= %s intact intronic nt): %s", family, k,
                f", {NOSTOP_TITLE}" if no_stop else "", INTRON_MIN_NT,
                {r: dict(s.group_by("group").len().sort("group").iter_rows())
                 for r, s in sets.items()})
    return sets


def model_bars_ens(no_stop: bool = False, k: int = EXON_END_K) -> pl.DataFrame:
    """:func:`model_bars` on Fig. 2f's models (``ENS_MODELS``), read from ``ENS_SRC``.

    R_del = ``compute_del1v3_bias`` R (pooled mean |Δ| 1 nt / 3 nt), its 95 % CI = R_lo / R_hi
    (multinomial exon-weight bootstrap, seed 0), p = its two-sided Mann-Whitney U of |Δ|. Its
    deletions must be :func:`gap_sets`' exonic set: the counts, the measured R_del and the
    SpliceAI row's R_del (vs ``ENS_FAMILY``'s points, :func:`load`'s ``pred`` bars) are asserted.

    Parameters
    ----------
    no_stop
        Exonic deletions without stop-codon gain only (``exonbody_nostop``).
    k
        :func:`gap_sets` exon-end nt; ``EXON_END_K`` only (``compute_del1v3_bias``'s floor).

    Returns
    -------
    pl.DataFrame
        :func:`model_bars`' columns, ``cliffs_delta`` in place of ``U``.
    """

    assert k == EXON_END_K, f"ENS_SRC holds the >= {EXON_END_K} nt exon body only"
    sub = "exonbody_nostop" if no_stop else "exonbody"
    pts = gap_sets(no_stop, k, family=ENS_FAMILY)["exonic"].filter(pl.col("group").is_in(GROUPS))
    mean = {kind: dict(pts.group_by("group").agg(pl.col(col).abs().mean()).iter_rows())
            for kind, col in KINDS.items()}
    n = dict(pts.group_by("group").len().iter_rows())
    want = {"n_1nt": n["1nt"], "n_3nt": n["3nt"], "n_exon": pts["exon_id"].n_unique()}
    meas = pl.read_csv(ENS_SRC / sub / "measured.tsv", separator="\t").row(0, named=True)
    r_meas = mean["measured"]["1nt"] / mean["measured"]["3nt"]
    assert np.isclose(meas["R"], r_meas, rtol=1e-9, atol=0), (meas["R"], r_meas)
    rows = []
    for row, fam in enumerate(ALL_NOSTOP_FAMILIES):
        model = ENS_MODELS[fam]
        if fam in NOT_RELEASED:  # release extract: no SpliceAI2 scores
            LOGGER.warning("%s (%s): not released, row skipped", fam, model)
            continue
        r = pl.read_csv(ENS_SRC / sub / f"{model}.tsv", separator="\t").row(0, named=True)
        got = {c: r[c] for c in want}
        assert r["region"] == sub and got == want, f"{model}: {r['region']} {got}, gap_sets {want}"
        rows.append({"stop": "excluded" if no_stop else "all", "family": fam,
                     "label": FAMILY_LABELS[fam], "model": model, "row": row, **want,
                     "mean_1nt": r["mean_1nt"], "mean_3nt": r["mean_3nt"], "R_del": r["R"],
                     "ci_lo": r["R_lo"], "ci_hi": r["R_hi"], "cliffs_delta": r["cliffs_delta"],
                     "p": r["mwu_p"], "stars": p_stars(r["mwu_p"]), "n_boot": r["n_boot"],
                     "R_del_measured": meas["R"]})
    models = pl.DataFrame(rows)
    r_pred = mean["pred"]["1nt"] / mean["pred"]["3nt"]
    r_sai = models.filter(pl.col("model") == FAMILY_MEMBERS[ENS_FAMILY])["R_del"].item()
    assert np.isclose(r_sai, r_pred, rtol=1e-9, atol=0), (r_sai, r_pred)
    with pl.Config(tbl_rows=10, tbl_cols=20, tbl_width_chars=200):
        LOGGER.info("per-model exonic R_del from %s/%s (Fig. 2f's models; measured %.3f):\n%s",
                    ENS_SRC, sub, meas["R"],
                    models.select("label", "model", "n_1nt", "n_3nt", "n_exon", "R_del",
                                  "ci_lo", "ci_hi", "p", "stars"))
    return models


def log2_models(models: pl.DataFrame, no_stop: bool = False) -> pl.DataFrame:
    """``--log2``'s plot table: a measured row 0 on top of :func:`model_bars_ens`' 6 models.

    The measured row is ``ENS_SRC/<exonbody[_nostop]>/measured.tsv`` (R, R_lo, R_hi: the same
    multinomial exon bootstrap as the models' CIs); the percentile CI maps exactly through
    log2.

    Parameters
    ----------
    models
        :func:`model_bars_ens` (or its dump).
    no_stop
        Exonic deletions without stop-codon gain only (``exonbody_nostop``).

    Returns
    -------
    pl.DataFrame
        ``models``' columns (measured: family / label / model ``"measured"``, row 0, the
        models at rows 1-6 by ascending R_del) + log2_R_del, log2_ci_lo, log2_ci_hi.
    """

    sub = "exonbody_nostop" if no_stop else "exonbody"
    m = pl.read_csv(ENS_SRC / sub / "measured.tsv", separator="\t").row(0, named=True)
    assert np.isclose(m["R"], models["R_del_measured"][0], rtol=1e-9, atol=0), (
        m["R"], models["R_del_measured"][0])
    counts = {c: m[c] for c in ("n_1nt", "n_3nt", "n_exon")}
    assert counts == models.select(*counts).row(0, named=True), (counts, models)
    meas = pl.DataFrame([{
        "stop": models["stop"][0], "family": "measured", "label": "measured",
        "model": "measured", "row": 0, **counts, "mean_1nt": m["mean_1nt"],
        "mean_3nt": m["mean_3nt"], "R_del": m["R"], "ci_lo": m["R_lo"], "ci_hi": m["R_hi"],
        "cliffs_delta": m["cliffs_delta"], "p": m["mwu_p"], "stars": p_stars(m["mwu_p"]),
        "n_boot": m["n_boot"], "R_del_measured": m["R"]}], schema=models.schema)
    models = models.sort("R_del").with_columns(row=pl.int_range(1, pl.len() + 1))  # by value
    d = pl.concat([meas, models]).with_columns(
        log2_R_del=pl.col("R_del").log(2), log2_ci_lo=pl.col("ci_lo").log(2),
        log2_ci_hi=pl.col("ci_hi").log(2))
    with pl.Config(tbl_rows=10, tbl_cols=20, tbl_width_chars=200):
        LOGGER.info("log2 R_del, measured row from %s/%s/measured.tsv:\n%s", ENS_SRC, sub,
                    d.select("row", "label", "R_del", "ci_lo", "ci_hi", "log2_R_del",
                             "log2_ci_lo", "log2_ci_hi"))
    return d


def load(by_distance: bool = False, no_stop: bool = False, n_boot: int = N_BOOT,
         stats: bool = False, k: int | None = None, models: bool = False,
         pred_scale: float = 1.0, family: str = ENS_FAMILY,
         ens: bool = False) -> dict[str, pl.DataFrame]:
    """Pooled mean |impact| and exon-bootstrap CI per (region, kind[, distance bin], length).

    Parameters
    ----------
    by_distance
        10-nt distance bins of the in-exon / every intronic deletion, instead of the
        MaxEntScan exonic / intronic regions.
    no_stop
        Keep the exonic deletions without stop-codon gain only (``stop_status`` ``"kept"``).
    n_boot
        Bootstrap replicates per bar.
    stats
        Also R_del and its test per region and kind (:func:`ratio_test`; not with
        ``by_distance``).
    k
        Strand-correct :func:`gap_sets` with this exon-end ``k`` instead of the MaxEntScan
        regions (``None``, default; not with ``by_distance``).
    models
        Also the per-model exonic R_del (:func:`model_bars`, with this ``k``).
    pred_scale
        Multiply the prediction (y) by this before the bars and tests (``--v4``:
        ``V4_PRED_SCALE``, %); bars and CIs scale with it, R_del and p do not. ``models`` keeps
        the raw Δ (its ratio is scale-free).
    family
        ``style.FAMILY_MEMBERS`` key of the predicted bars and tests (default ``FAMILY``,
        SpliceAI m1; ``--ens``: ``ENS_FAMILY``).
    ens
        ``models`` from :func:`model_bars_ens` (Fig. 2f's models) instead of
        :func:`model_bars`.

    Returns
    -------
    dict
        ``bars`` (stop, model, region, kind, [bin, bin_lo,] group, n, n_exon, mean, ci_lo,
        ci_hi; stop = ``"all"`` / ``"excluded"`` (exonic rows; intronic rows are always
        ``"all"``), region = ``"exonic"`` / ``"intronic"``, bin = ``"1–10"`` ..., bin_lo =
        its first distance (nt, 1-based); bin columns with ``by_distance`` only); with
        ``stats``, ``tests`` (stop, model, region and the :func:`ratio_test` columns); with
        ``models``, ``models`` (:func:`model_bars`).
    """

    assert not by_distance and k is not None and (ens or not models), (
        "release extract: the strand-correct gap_sets (k) and the --ens models only")
    sets = gap_sets(no_stop, k, family=family)
    keys = ["bin_lo"] if by_distance else []
    rows, tests = [], []
    for region, pts in sets.items():
        pts = pts.filter(pl.col("group").is_in(GROUPS))
        if pred_scale != 1.0:
            pts = pts.with_columns(pl.col(KINDS["pred"]) * pred_scale)
        stop = "excluded" if no_stop and region == "exonic" else "all"
        rows += [{"stop": stop, "region": region, **r} for r in pooled_bars(pts, keys, n_boot)]
        if stats:
            tests += [{"stop": stop, "model": FAMILY_MEMBERS[family], "region": region, **t}
                      for t in ratio_test(pts, n_boot)]
    bars = pl.DataFrame(rows)
    bars = bars.select("stop", pl.lit(FAMILY_MEMBERS[family]).alias("model"),
                       pl.all().exclude("stop"))

    index = ["region", "kind", *(["bin"] if by_distance else [])]
    wide = (bars.pivot(on="group", index=index, values=["n", "mean", "ci_lo", "ci_hi"])
            .with_columns(pl.when(pl.col("ci_hi_1nt") < pl.col("ci_lo_3nt")).then(pl.lit("<"))
                          .when(pl.col("ci_lo_1nt") > pl.col("ci_hi_3nt")).then(pl.lit(">"))
                          .otherwise(pl.lit("≈")).alias("1nt_vs_3nt")))
    with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=3, tbl_width_chars=200):
        LOGGER.info("1 nt vs 3 nt |impact| (%s; exonic %s; %d bootstrap replicates, exons "
                    "resampled; '<' / '>' = 95 %% CIs separate, '≈' = overlap):\n%s",
                    "10-nt distance bins" if by_distance else "MaxEntScan regions",
                    NOSTOP_TITLE if no_stop else "all", n_boot,
                    wide.select(*index, "n_1nt", "n_3nt", "mean_1nt", "1nt_vs_3nt",
                                "mean_3nt", "ci_lo_1nt", "ci_hi_1nt", "ci_lo_3nt",
                                "ci_hi_3nt"))
    out = {"bars": bars}
    if stats:
        out["tests"] = tests = pl.DataFrame(tests)
        with pl.Config(tbl_rows=10, tbl_cols=20, tbl_width_chars=200):
            LOGGER.info("R_del = mean |impact| 1 nt / 3 nt, 95 %% paired exon-bootstrap CI (%d "
                        "replicates); p = two-sided Mann-Whitney U, 1 nt vs 3 nt |impact| "
                        "(unit = deletion):\n%s", n_boot,
                        tests.select("region", "kind", "n_1nt", "n_3nt", "n_exon", "mean_1nt",
                                     "mean_3nt", "R_del", "ci_lo", "ci_hi", "U", "p", "stars"))
    if models:
        out["models"] = model_bars_ens(no_stop, k)
    return out


def load_models(n_boot: int = N_BOOT) -> dict[str, pl.DataFrame]:
    """1 nt / 3 nt bars and R_del tests per (panel, row) on the strand-correct sets.

    Parameters
    ----------
    n_boot
        Bootstrap replicates per bar / test.

    Returns
    -------
    dict
        ``bars`` (stop, panel, model, region, group, n, n_exon, mean, ci_lo, ci_hi) and
        ``tests`` (stop, panel, model, region and the :func:`ratio_test` columns); panel =
        ``"measured"`` (model null) or the ``FAMILIES`` key, (stop, region) = a
        ``ROWS`` entry.
    """

    bars, tests = [], []
    for fam in FAMILIES:
        sets = [("all", region, pts) for region, pts in gap_sets(
            False, EXON_END_K, family=fam).items()]  # the intronic set ignores no_stop
        sets.append(("excluded", "exonic", gap_sets(True, EXON_END_K, family=fam)["exonic"]))
        for stop, region, pts in sets:
            pts = pts.filter(pl.col("group").is_in(GROUPS))
            key = {"stop": stop, "family": fam, "region": region}
            bars += [{**key, **r} for r in pooled_bars(pts, [], n_boot)]
            tests += [{**key, **t} for t in ratio_test(pts, n_boot)]
    out = {}
    for name, rows in (("bars", bars), ("tests", tests)):
        df = pl.DataFrame(rows)
        meas = df.filter(pl.col("kind") == "measured").drop("kind")
        first = meas.filter(pl.col("family") == PANELS[1]).drop("family")
        for fam in PANELS[2:]:  # same deletions + seeded bootstrap -> identical measured cells
            assert_frame_equal(meas.filter(pl.col("family") == fam).drop("family"), first)
        pred = df.filter(pl.col("kind") == "pred").drop("kind").rename({"family": "panel"})
        out[name] = pl.concat([
            first.with_columns(panel=pl.lit("measured"), model=pl.lit(None, pl.String)),
            pred.with_columns(model=pl.col("panel").replace_strict(FAMILY_MEMBERS)),
        ], how="diagonal").select("stop", "panel", "model", pl.all().exclude(
            "stop", "panel", "model"))
    LOGGER.info("measured cells identical across %d models", len(FAMILIES))
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=220):
        LOGGER.info("R_del = mean |impact| 1 nt / 3 nt, 95 %% paired exon-bootstrap CI (%d "
                    "replicates); p = two-sided Mann-Whitney U, 1 nt vs 3 nt |impact| (unit = "
                    "deletion); stop = excluded: exonic, stop-codon gain dropped:\n%s", n_boot,
                    out["tests"].select("stop", "panel", "region", "n_1nt", "n_3nt", "n_exon",
                                        "mean_1nt", "mean_3nt", "R_del", "ci_lo", "ci_hi",
                                        "U", "p", "stars"))
    return out


def main() -> None:
    """CLI entry point."""
    global ENS_SRC
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, choices=["bars", "rdel_models", "model_bars"],
                   help="bars: Fig. 1a; rdel_models: Fig. 1b; model_bars: ED Fig. 1")
    p.add_argument("--no-stop", action="store_true", help="bars / rdel_models: stop-gain-free exonic set")
    p.add_argument("--data-dir", default=str(HERE.parent / "data"), help="release data/ folder")
    p.add_argument("--del1v3-dir", default=str(ENS_SRC),
                   help="rdel_models: parent of exonbody[_nostop]/<model>.tsv (compute_del1v3_bias "
                        "--keep-ties outputs)")
    p.add_argument("--n-boot", type=int, default=N_BOOT, help=f"bootstrap replicates (default {N_BOOT})")
    p.add_argument("--outdir", required=True, help="output dir of the CSVs and the log")
    args = p.parse_args()
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.table}.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", shlex.join(sys.argv))
    LOGGER.info("cwd: %s", os.getcwd())
    ENS_SRC = Path(os.path.expanduser(args.del1v3_dir))
    deletions.use_exact(args.data_dir)
    if args.table == "bars":  # panel_del_1v3_ybreak.py --v10 --ens --exact (bars + tests dumped)
        data = load(False, args.no_stop, args.n_boot, stats=True, k=EXON_END_K,
                    pred_scale=V4_PRED_SCALE, family=ENS_FAMILY, ens=True)
    elif args.table == "rdel_models":  # --v8 --ens --exact --log2
        data = {"models": log2_models(model_bars_ens(args.no_stop, EXON_END_K), args.no_stop)}
    else:  # panel_del_1v3_ybreak_models.py --exact
        data = load_models(args.n_boot)
    for key, df in data.items():
        df.write_csv(outdir / f"{key}.csv")
        LOGGER.info("wrote %s (%d rows)", outdir / f"{key}.csv", df.height)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
