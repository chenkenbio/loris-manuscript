#!/usr/bin/env python3
r"""Exact-site variant-effect predictions of one benchmark (``data/predictions/<benchmark>.tsv.gz``).

One benchmark per call (``collect_release.sh`` runs the five in parallel): ``opensplice``,
``vexseq``, ``mfass``, ``mapsy``, ``fas``. One row per variant: the assay's metadata (source text),
the labels the figures use, then one score column per arm of the five base / LORIS pairs of
Fig. 2d, the per-site ΔP of each arm (``<arm>.dP_donor``, ``<arm>.dP_acceptor``) and the
SpliceAI / SpliceAI-LORIS members.

Scorer columns (every table, its genome build, 1-based): ``chrom, pos, ref, alt, strand,
acceptor_pos, donor_pos`` (sites = first / last exonic base in transcript sense); the first
column is a unique key. MFASS is on GRCh37 for every row. Checked: ``pos − site`` (transcript
sense) = the ``dist_to_*`` of the tables the scorers read; REF = genome at
``[pos, pos + len(ref))`` on every row (0 mismatches); AG / GT|GC at the sites (logged).

Score = exact-site ΔP = (P_donor^ALT − P_donor^REF) + (P_acceptor^ALT − P_acceptor^REF) at the
exon's annotated donor (last exonic base) and acceptor (first exonic base); a site removed by a
deletion has P^ALT = 0; ensembles = member mean. Every score is copied from the file the
manuscript's ``--exact`` figure computes read (exact_inputs.py), as its source text (parquet
floats: polars' round-trip text, bit-checked). Three documented exceptions:

* the official Pangolin scores of OpenSplice / MFASS are loss-positive (ΔP_REF−ALT): negated
  (exact) so every column is ALT − REF;
* the ensembles the figure computes on the fly are computed the same way (member mean): Vex-seq
  deletions / insertions and the MFASS GRCh37 rows (SpliceAI, Pangolin-LORIS, AG / SpT /
  SpliceBERT csp043 members), MaPSy Pangolin-LORIS (12 members);
* labels the figures derive (OpenSplice ``region`` / ``snv_class`` / ``del_stop_status``, MaPSy
  ``fig2d_ed7_set`` / ``esm_consistent``) are rebuilt with the figures' rule and checked through
  the figures' numbers.

Per-site ΔP = member-mean ALT − member-mean REF at the site, from the exact-site REF / ALT member
files of ``supp_logit_scale/sources.SOURCES`` (:func:`load_sites`, copied), or from a re-scored
cell ``<--rescored-dir>/<benchmark>/<arm>.tsv.gz`` (``variant_effect/score_variants.py``) when that
file exists. Per cell (benchmark × arm): max |dP_donor + dP_acceptor − score| ≤ 1e-6 → the score is
kept (``copied``); else the Fig. 2d metric is recomputed with score := the per-site sum: within
0.01 of the figure → the score (+ SpliceAI members of a re-scored cell) is replaced
(``replaced``); else the old score stays and the new columns go to ``<benchmark>.v2.tsv.gz``
(``versioned``; their per-site columns are empty in the main table).

Fidelity gate (fails loudly): the Fig. 2d metric of every arm recomputed from the written table
(re-read as text) vs ``ft_pairs_heatmap_best.exact/heatmap.csv`` (≤ 1e-9), plus per-benchmark
checks of the other figures (OpenSplice per-exon ρ of ED8 / Fig. 2e / Fig. 2f, Vex-seq / FAS scatter
points, MaPSy ED7 curves), ``ens = member mean``, ``dP_donor + dP_acceptor = score`` and the genome
check. Figure checks of a ``replaced`` cell are logged, not gated (``gated = false``). Rows go to
``<fidelity-dir>/<benchmark>.tsv`` (merged by ``check_release.py``).

Usage (base env)::

    python collect_predictions.py --benchmark mapsy --data-dir data --fidelity-dir <dir> [--rescored-dir <dir>]

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import h5py
import numpy as np
import polars as pl
from scipy import stats

from release_io import (ANALYSIS, LORIS_DATA_REPO, HOME, MANUSCRIPT, average_precision, expand, read_tsv_str,
                        rel_source, reread_equal, setup_logging, spearman, write_tsv, write_tsv_gz)

sys.dont_write_bytecode = True  # importing the partition skill / sources.py copies must not write __pycache__ there
LOGGER = logging.getLogger("collect_predictions")
ROOT = Path(__file__).resolve().parents[2]  # repository root
FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
EXACT = FT / "csp049.exact_site_readout"
CACHE = EXACT / "figures_exact/caches"
SMALL = CACHE / "small"
FIG = MANUSCRIPT / "figures"
MVM = FIG / "fig2_mfass_vexseq_mapsy"
HEATMAP = MVM / "extended_ft_pairs/data/ft_pairs_heatmap_best.exact/heatmap.csv"
TOL = 1e-9

#: backbone (heatmap row) -> (base arm, LORIS arm) = style.FT_PAIRS
FT_PAIRS: dict[str, tuple[str, str]] = {
    "SpliceAI": ("spliceai.base.ens", "spliceai.lncrna.ens"),
    "Pangolin": ("pangolin.base.ens12", "pangolin.lncrna.ens12"),
    "AlphaGenome": ("ag.base.S16384", "ag.decFT.lr5e-4.S16384"),
    "SpliceBERT": ("splicebert.base.ens", "splicebert.lncrna.ens"),
    "SpliceTransformer": ("spt.base", "spt.fullFT.lr1e-4"),
}
ARMS = [m for pair in FT_PAIRS.values() for m in pair]
#: source arm -> release column
RENAME = {
    "spliceai.base.ens": "spliceai.base", "spliceai.lncrna.ens": "spliceai.loris",
    "pangolin.base.ens12": "pangolin.base", "pangolin.lncrna.ens12": "pangolin.loris",
    "ag.base.S16384": "alphagenome.base", "ag.decFT.lr5e-4.S16384": "alphagenome.loris",
    "splicebert.base.ens": "splicebert.base", "splicebert.lncrna.ens": "splicebert.loris",
    "spt.base": "sptransformer.base", "spt.fullFT.lr1e-4": "sptransformer.loris",
    **{f"spliceai.{a}.m{i}": f"spliceai.{b}.m{i}" for a, b in (("base", "base"), ("lncrna", "loris"))
       for i in range(1, 6)},
}
MEMBERS = [f"spliceai.{a}.m{i}" for a in ("base", "lncrna") for i in range(1, 6)]
SCORES = [RENAME[m] for m in ARMS + MEMBERS]
#: per-site ΔP columns: arm order, donor then acceptor (placed after the 10 arms)
PERSITE = [f"{RENAME[m]}.dP_{s}" for m in ARMS for s in ("donor", "acceptor")]
#: scorer input columns of every table (its build, 1-based; sites = first / last exonic base, sense)
SCORER = ["chrom", "pos", "ref", "alt", "strand", "acceptor_pos", "donor_pos"]
BUILD = {"opensplice": "GRCh38", "vexseq": "GRCh38", "fas": "GRCh38", "mapsy": "GRCh37", "mfass": "GRCh37"}
GENOME_H5 = {b: HOME / f"db/gencode/{b}/{b}.primary_assembly.genome.fa.h5" for b in ("GRCh37", "GRCh38")}
#: per-site REF / ALT member files (sources.SOURCES): the in-repo copy of the manuscript repo's
#: figures/supp_logit_scale/sources.py (identical, MANIFEST); its csp059 root (re-scored files, resolved
#: next to the copy) is pointed at the manuscript repo's files, the data the figures read
LOGIT_SOURCES = ROOT / "variant_effect/metrics/supp_logit_scale/sources.py"
CSP059_SCORES = FIG / "supp_logit_scale/csp059.refalt_exact/scores"
SITE_COLS = ("donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt")  # = sources.SITE_COLS
COPY_TOL, METRIC_TOL = 1e-6, 0.01                # copied: max |per-site sum − score|; replaced: |Δ Fig. 2d metric|
INTERNAL = {"ens_member_mean", "per_site_sum", "genome_ref"}  # checks gated whatever the cell's action
#: report the per-cell differences by (benchmark -> column)
GROUP = {"opensplice": "exon_id", "vexseq": "class", "mfass": "exon_id", "mapsy": "set", "fas": "class"}


# ------------------------------------------------------------------ helpers
def as_text(df: pl.DataFrame, col: str = "score") -> pl.DataFrame:
    """Float64 ``col`` -> String, asserted to round-trip bit for bit."""
    out = df.with_columns(pl.col(col).cast(pl.String))
    assert np.array_equal(out[col].cast(pl.Float64).to_numpy().view(np.int64),
                          df[col].cast(pl.Float64).to_numpy().view(np.int64)), f"{col}: text round trip"
    return out


def negate_text(s: pl.Series) -> pl.Series:
    """−x of a String float column (exact sign flip), as round-trip text."""
    neg = -s.cast(pl.Float64)
    out = neg.cast(pl.String)
    assert np.array_equal(out.cast(pl.Float64).to_numpy().view(np.int64), neg.to_numpy().view(np.int64))
    return out


def read_score(path: Path, key: str, name: str = "score") -> pl.DataFrame:
    """(variant_key, ``name``) of a per-variant score TSV, source text."""
    df = read_tsv_str(path, columns=[key, "score"]).rename({key: "variant_key", "score": name})
    assert df["variant_key"].is_unique().all() and df.null_count().sum_horizontal().item() == 0, path
    return df


def member_mean(paths: list[Path], keys: pl.DataFrame) -> pl.DataFrame:
    """Member mean of ``score`` over ``keys`` (= ``compute_pr.member_mean``), as round-trip text."""
    stacked = pl.concat([read_tsv_str(p).select(pl.first().alias("variant_key"), pl.col("score").cast(pl.Float64))
                         for p in paths])
    out = (stacked.join(keys, on="variant_key", how="semi").group_by("variant_key", maintain_order=True)
           .agg(pl.col("score").mean(), pl.len().alias("k")))
    assert out.height == keys.height and (out["k"] == len(paths)).all(), (paths[0], out.height)
    return as_text(out.select("variant_key", "score"))


def assemble(name: str, parts: list[tuple[pl.DataFrame, pl.DataFrame]], order: pl.DataFrame) -> pl.Series:
    """One score column: each (scores, keys) part restricted to its keys, stacked, in ``order``."""
    frames = []
    for frame, keys in parts:
        sub = frame.join(keys, on="variant_key", how="semi")
        assert sub.height == keys.height and sub["variant_key"].is_unique().all(), (name, sub.height, keys.height)
        frames.append(sub)
    col = order.join(pl.concat(frames), on="variant_key", how="left", validate="1:1",
                     maintain_order="left")["score"]
    assert col.null_count() == 0, (name, col.null_count())
    return col.alias(name)


def import_script(name: str, path: Path) -> ModuleType:
    """Import a read-only source file as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def logit_sources() -> dict[tuple[str, str], Any]:
    """``sources.SOURCES`` (benchmark, arm) -> member files, csp059 root = :data:`CSP059_SCORES`."""
    mod = import_script("sources", LOGIT_SOURCES)
    mod.CSP059 = CSP059_SCORES  # module global read by sources.csp059() while the table is built
    return mod.build_sources()


# Copied from cisplice-manuscript/figures/supp_logit_scale/compute_logit.py (sha256
# 740c71ecfc77159c94838b6c608462ce930c941087fdeac16291cb87dd735b77); body unchanged (the source's
# ``Source`` annotation is ``Any`` here).
def load_sites(source: Any, keys: pl.DataFrame, new_keys: set[str]) -> pl.DataFrame:
    """Member-mean donor / acceptor REF and ALT of every evaluated variant.

    Parameters
    ----------
    source
        ``sources.SOURCES`` entry.
    keys
        ``key`` of the evaluated variants (full coverage asserted; extra rows dropped).
    new_keys
        The csp043 rows, for ``Part.rows`` ``new`` / ``old``.

    Returns
    -------
    pl.DataFrame
        key, donor_ref, donor_alt, acceptor_ref, acceptor_alt (one row per ``keys`` row).
    """

    frames = []
    for part in source.parts:
        rename = {part.key: "key", **dict(zip(part.columns, SITE_COLS))}
        long = pl.concat([
            pl.read_csv(p, separator="\t", columns=[part.key, *part.columns],
                        schema_overrides={part.key: pl.String,
                                          **{c: pl.Float64 for c in part.columns}})
            .rename(rename) for p in part.paths])
        mean = long.group_by("key").agg(pl.len().alias("k"),
                                        *(pl.col(c).mean() for c in SITE_COLS))
        assert (mean["k"] == len(part.paths)).all(), f"{part.set}: members cover different rows"
        if part.rows != "all":
            is_new = pl.col("key").is_in(list(new_keys))
            mean = mean.filter(is_new if part.rows == "new" else ~is_new)
        LOGGER.info("  %s: %s rows (%s), member mean of %d files: %s", part.set,
                    f"{mean.height:,}", part.rows, len(part.paths), [str(p) for p in part.paths])
        frames.append(mean.drop("k"))
    sites = pl.concat(frames)
    assert sites["key"].is_unique().all(), "parts overlap"
    out = keys.join(sites, on="key", how="left", validate="1:1")
    n_missing = out["donor_ref"].null_count()
    assert n_missing == 0, f"{n_missing} of {keys.height} variants have no REF / ALT"
    assert out.select(pl.all().exclude("key").is_between(0, 1).all()).row(0) \
        == (True,) * len(SITE_COLS), "probabilities outside [0, 1]"
    return out


# Copied from cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/build_full_inputs.py (sha256
# c89ada82993bf7d8e98847c9a9d405c902a3359214995f79f7abf5842e2a87a7), unchanged.
def hg19_geometry(mfass: pl.DataFrame) -> pl.DataFrame:
    """Add the hg19 construct geometry: 0-based sites, ``dist_to_*`` and the region label.

    The construct spans ``[start, end]`` (1-based, inclusive) and is laid out
    ``[intron1_len][exon_len][intron2_len]`` in genomic order; ``dist = variant - site`` in
    the transcript direction (the analysis repo's ``signed_distance``).

    Returns
    -------
    pl.DataFrame
        ``mfass`` + ``pos_hg19``, ``acc0`` / ``don0`` (0-based acceptor / donor exon bases),
        ``dacc_hg19``, ``ddon_hg19`` and ``label_hg19``.
    """

    plus = pl.col("strand") == "+"
    lo = pl.col("start") - 1 + pl.col("intron1_len")  # 0-based first exon base, genomic order
    hi = lo + pl.col("exon_len") - 1
    p0 = pl.col("pos_hg19") - 1
    out = mfass.with_columns(pl.col("snp_position").cast(pl.Int64).alias("pos_hg19")).with_columns(
        pl.when(plus).then(lo).otherwise(hi).alias("acc0"),
        pl.when(plus).then(hi).otherwise(lo).alias("don0"))
    out = out.with_columns(
        pl.when(plus).then(p0 - pl.col("acc0")).otherwise(pl.col("acc0") - p0).alias("dacc_hg19"),
        pl.when(plus).then(p0 - pl.col("don0")).otherwise(pl.col("don0") - p0).alias("ddon_hg19"))
    return out.with_columns(
        pl.when(pl.col("dacc_hg19") < 0).then(pl.lit("upstr_intron"))
        .when(pl.col("ddon_hg19") > 0).then(pl.lit("downstr_intron"))
        .otherwise(pl.lit("exon")).alias("label_hg19"))


class Fidelity:
    """Collects (check, arm, metric, ours, figure) rows of one benchmark.

    ``cells`` (arm -> per-site decision, set by :func:`add_persite`) gives every row of an arm its
    ``action``; ``fig2d`` rows also get the Fig. 2d metric before / after. A row is gated (fails
    beyond its tolerance) unless it is a figure check of a ``replaced`` cell.
    """

    COLUMNS = ["benchmark", "check", "arm", "column", "action", "metric", "n", "ours", "figure", "abs_diff",
               "tolerance", "gated", "metric_before", "metric_after", "source_csv"]

    def __init__(self, benchmark: str) -> None:
        self.benchmark, self.rows = benchmark, []
        self.cells: dict[str, dict] = {}

    def add(self, check: str, arm: str, metric: str, n: int, ours: float, figure: float, source: Path | None,
            tol: float = TOL) -> None:
        """One comparison row (logged; failures are collected and raised by :meth:`write`)."""
        d = abs(ours - figure)
        cell = self.cells.get(arm)
        action = cell["action"] if cell else "-"
        gated = check in INTERNAL or action != "replaced"
        fig2d = check == "fig2d" and cell is not None
        self.rows.append({"benchmark": self.benchmark, "check": check, "arm": arm,
                          "column": RENAME.get(arm, arm), "action": action, "metric": metric, "n": str(n),
                          "ours": repr(ours), "figure": repr(figure), "abs_diff": repr(d), "tolerance": repr(tol),
                          "gated": str(gated).lower(), "metric_before": repr(cell["before"]) if fig2d else None,
                          "metric_after": repr(cell["after"]) if fig2d else None,
                          "source_csv": rel_source(source) if source else "-"})
        LOGGER.info("fidelity %-12s %-24s %-28s n %7d ours %.12f figure %.12f |d| %.2e%s", check, arm, metric,
                    n, ours, figure, d, "" if d <= tol else "  FAIL" if gated else "  (replaced cell: logged)")

    def write(self, fid_dir: Path) -> None:
        """Write ``<fid_dir>/<benchmark>.tsv``; raise if any gated row exceeds its tolerance."""
        df = pl.DataFrame(self.rows, schema={c: pl.String for c in self.COLUMNS})
        write_tsv(df, fid_dir / f"{self.benchmark}.tsv")
        reread_equal(fid_dir / f"{self.benchmark}.tsv", df)
        over = pl.col("abs_diff").cast(pl.Float64) > pl.col("tolerance").cast(pl.Float64)
        bad = df.filter(over & (pl.col("gated") == "true"))
        assert bad.is_empty(), f"fidelity FAIL ({bad.height} rows):\n{bad}"
        LOGGER.info("fidelity %s: %d rows PASS (max |d| of gated rows %.3g; %d rows of replaced cells over "
                    "tolerance, logged)", self.benchmark, df.height,
                    df.filter(pl.col("gated") == "true")["abs_diff"].cast(pl.Float64).max(),
                    df.filter(over & (pl.col("gated") == "false")).height)


def heatmap_value(dataset: str, arm: str) -> float:
    """The Fig. 2d value of ``arm`` on ``dataset`` (``heatmap.csv``)."""
    heat = pl.read_csv(HEATMAP).filter(pl.col("dataset") == dataset)
    for bb, (base, lnc) in FT_PAIRS.items():
        if arm in (base, lnc):
            return float(heat.filter(pl.col("backbone") == bb)["base" if arm == base else "lncrna"].item())
    raise KeyError(arm)


def common_checks(df: pl.DataFrame, fid: Fidelity) -> None:
    """ens = member mean (SpliceAI arms); every arm positively correlated with SpliceAI (orientation)."""
    for arm, b in (("spliceai.base.ens", "base"), ("spliceai.lncrna.ens", "loris")):
        mean = df.select(pl.mean_horizontal([pl.col(f"spliceai.{b}.m{i}").cast(pl.Float64)
                                             for i in range(1, 6)])).to_series()
        d = float((mean - df[f"spliceai.{b}"].cast(pl.Float64)).abs().max())
        fid.add("ens_member_mean", arm, "max |ens - mean(m1..m5)|", df.height, d, 0.0, None, tol=1e-12)
    ref = df["spliceai.base"].cast(pl.Float64).to_numpy()
    for c in SCORES[1:10]:
        r = spearman(ref, df[c].cast(pl.Float64).to_numpy())
        LOGGER.info("orientation: Spearman(%s, spliceai.base) = %.3f", c, r)
        assert r > 0.3, f"{c}: rho {r:.3f} vs spliceai.base (sign convention?)"


def finish(bench: str, table: pl.DataFrame, data: Path, versioned: set[str]) -> pl.DataFrame:
    """Rename arms, order columns, write ``predictions/<bench>.tsv.gz``, re-read it as text."""
    out = table.rename({m: RENAME[m] for m in ARMS + MEMBERS})
    meta = [c for c in out.columns if c not in SCORES + PERSITE]
    out = out.select(*meta, *SCORES[:10], *PERSITE, *SCORES[10:])
    assert out[out.columns[0]].is_unique().all() and out[out.columns[0]].null_count() == 0, "first column: key"
    assert set(SCORER) <= set(meta), f"{bench}: scorer columns missing"
    assert all(t == pl.String for t in out.dtypes), out.schema
    nulls = out.select(SCORES + SCORER).null_count().sum_horizontal().item()
    assert nulls == 0, f"{bench}: {nulls} null scores / scorer fields"
    for arm in ARMS:  # per-site: complete, or empty for a versioned cell
        n = out.select(pl.col(f"{RENAME[arm]}.dP_donor", f"{RENAME[arm]}.dP_acceptor").null_count()).sum_horizontal()
        assert n.item() == (2 * out.height if arm in versioned else 0), (bench, arm, n.item())
    path = data / f"predictions/{bench}.tsv.gz"
    write_tsv_gz(out, path)
    return reread_equal(path, out)


# ------------------------------------------------------------------ scorer columns + genome check
def by_strand(first: pl.Expr, last: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
    """(acceptor, donor) from the genomic first / last exonic base: (first, last) on ``+``, (last, first) on ``-``."""
    plus = pl.col("strand") == "+"
    return pl.when(plus).then(first).otherwise(last), pl.when(plus).then(last).otherwise(first)


def with_sites(t: pl.DataFrame, acceptor: pl.Expr, donor: pl.Expr) -> pl.DataFrame:
    """Add ``acceptor_pos`` / ``donor_pos`` (text) right after ``strand``."""
    t = t.with_columns(acceptor.cast(pl.Int64).cast(pl.String).alias("acceptor_pos"),
                       donor.cast(pl.Int64).cast(pl.String).alias("donor_pos"))
    cols = [c for c in t.columns if c not in ("acceptor_pos", "donor_pos")]
    i = cols.index("strand") + 1
    return t.select(*cols[:i], "acceptor_pos", "donor_pos", *cols[i:])


def check_dist(t: pl.DataFrame, refs: dict[str, pl.DataFrame], key: str | None = None) -> None:
    """``pos − site`` in transcript sense = ``dist_to_acceptor`` / ``dist_to_donor`` of the scorer tables.

    ``refs``: name -> (key, dist_to_acceptor, dist_to_donor); rows of a reference absent from ``t``
    are ignored, every row of ``t`` must be in at least one reference.
    """
    sgn = pl.when(pl.col("strand") == "-").then(-1).otherwise(1)
    pos = pl.col("pos").cast(pl.Int64)
    mine = t.select(pl.col(key or t.columns[0]).alias("key"),
                    (sgn * (pos - pl.col("acceptor_pos").cast(pl.Int64))).alias("a"),
                    (sgn * (pos - pl.col("donor_pos").cast(pl.Int64))).alias("d"))
    covered: set[str] = set()
    for name, ref in refs.items():
        j = mine.join(ref.select("key", pl.col("dist_to_acceptor").cast(pl.Int64), pl.col("dist_to_donor").cast(pl.Int64)),
                      on="key", how="inner", validate="1:1")
        bad = j.filter((pl.col("a") != pl.col("dist_to_acceptor")) | (pl.col("d") != pl.col("dist_to_donor")))
        assert bad.is_empty(), f"sites vs {name}: {bad.height} rows differ\n{bad.head()}"
        covered |= set(j["key"])
        LOGGER.info("sites: pos - site (sense) = dist_to_* of %s on all %s shared rows", name, f"{j.height:,}")
    assert covered == set(mine["key"]), f"{mine.height - len(covered)} rows in no scorer table"


CODES = np.zeros(256, np.uint8)
CODES[list(b"ACGT")] = [1, 2, 3, 4]  # genome h5 codes N/A/C/G/T = 0..4
RC = np.array([0, 4, 3, 2, 1], np.uint8)
BASES = np.array(list("NACGT"))


def dinuc(seq: np.ndarray, start: np.ndarray, minus: np.ndarray) -> np.ndarray:
    """Sense-strand dinucleotide at genomic ``[start, start + 2)`` of ``seq`` (reverse complement on ``-``)."""
    two = seq[start[:, None] + np.arange(2)]
    two[minus] = RC[two[minus][:, ::-1]]
    return np.char.add(BASES[two[:, 0]], BASES[two[:, 1]])


def genome_check(t: pl.DataFrame, build: str, fid: Fidelity) -> None:
    """REF = genome at ``[pos, pos + len(ref))`` on every row (0 mismatches, asserted); intron AG
    before the acceptor and GT / GC after the donor (sense strand; logged)."""
    g = t.select("chrom", "ref", "strand", *[pl.col(c).cast(pl.Int64) for c in ("pos", "acceptor_pos", "donor_pos")])
    assert g["ref"].str.contains("^[ACGT]+$").all(), "REF is not upper-case ACGT"
    g = g.with_row_index("i")
    acc, don = np.empty(g.height, "U2"), np.empty(g.height, "U2")
    n_bad = 0
    with h5py.File(GENOME_H5[build], "r") as h5:
        for (chrom,), s in g.group_by("chrom"):
            lo = int(min(s["pos"].min(), s["acceptor_pos"].min(), s["donor_pos"].min())) - 4
            hi = int(max((s["pos"] + s["ref"].str.len_chars()).max(), s["acceptor_pos"].max(), s["donor_pos"].max())) + 4
            seq = h5[chrom][lo:hi]
            for (length,), r in s.group_by(pl.col("ref").str.len_chars()):
                idx = (r["pos"].to_numpy() - 1 - lo)[:, None] + np.arange(length)
                want = CODES[np.frombuffer("".join(r["ref"]).encode(), np.uint8)].reshape(-1, length)
                n_bad += int((seq[idx] != want).any(axis=1).sum())
            minus = (s["strand"] == "-").to_numpy()
            a, d = s["acceptor_pos"].to_numpy(), s["donor_pos"].to_numpy()
            i = s["i"].to_numpy()
            acc[i] = dinuc(seq, np.where(minus, a, a - 3) - lo, minus)   # 1-based a-2, a-1 (+) / a+1, a+2 (-)
            don[i] = dinuc(seq, np.where(minus, d - 3, d) - lo, minus)   # 1-based d+1, d+2 (+) / d-2, d-1 (-)
    fid.add("genome_ref", "-", f"rows with REF != {build} at [pos, pos+len(ref))", g.height, float(n_bad), 0.0,
            None, tol=0.0)
    assert n_bad == 0, f"{n_bad} rows: REF != {build}"
    m = g.select("chrom", "strand", "acceptor_pos", "donor_pos").with_columns(pl.Series("ag", acc == "AG"),
                                                                               pl.Series("gt", don == "GT"),
                                                                               pl.Series("gc", don == "GC"))
    ex = m.unique(["chrom", "strand", "acceptor_pos", "donor_pos"])
    LOGGER.info("genome %s: REF = genome on %s / %s rows; AG acceptor %d, GT donor %d, GC donor %d of %d exons "
                "(rows: %d / %d / %d of %d)", build, f"{g.height:,}", f"{g.height:,}", ex["ag"].sum(), ex["gt"].sum(),
                ex["gc"].sum(), ex.height, m["ag"].sum(), m["gt"].sum(), m["gc"].sum(), m.height)
    odd = ex.filter(~pl.col("ag") | ~(pl.col("gt") | pl.col("gc")))
    if odd.height:
        LOGGER.info("exons with a non-canonical site:\n%s", odd)


# ------------------------------------------------------------------ per-site ΔP + copied / replaced / versioned
def fig2d_metric(bench: str, t: pl.DataFrame, x: np.ndarray) -> float:
    """The Fig. 2d metric of score ``x`` (ALT − REF) over the rows of ``t`` (= the ``*_checks`` fig2d rows)."""
    if bench in ("opensplice", "vexseq"):
        return spearman(x, t["delta_psi_pct"].cast(pl.Float64).to_numpy())
    if bench == "fas":
        return spearman(x, t["psi"].cast(pl.Float64).to_numpy())
    if bench == "mfass":
        return average_precision(-x, (t["sdv"] == "true").to_numpy())
    sel = (t["fig2d_ed7_set"] == "true").to_numpy()
    return average_precision(np.abs(x[sel]), (t["esm_consistent"] == "true").to_numpy()[sel])


def shown(path: Path) -> str:
    """``path`` relative to the repository root when inside it (logs)."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_rescored(path: Path, t: pl.DataFrame, arm: str) -> tuple[pl.DataFrame, dict[str, pl.Series]]:
    """A re-scored cell in table order (source text): (score, dP_donor, dP_acceptor) + SpliceAI members.

    The file is keyed by the table's first column; ``score.<member>`` columns are the members
    (SpliceAI: exactly 5, member k = the column ending in ``m<k>``).
    """
    key = t.columns[0]
    need = [key, "score", "dP_donor", "dP_acceptor", "donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt"]
    r = read_tsv_str(path)
    assert set(need) <= set(r.columns), f"{path}: columns {r.columns} lack {set(need) - set(r.columns)}"
    assert r[key].is_unique().all() and set(r[key]) == set(t[key]), f"{path}: keys != the table's"
    r = t.select(key).join(r, on=key, how="left", validate="1:1", maintain_order="left")
    assert r.select(need).null_count().sum_horizontal().item() == 0, f"{path}: empty fields"
    f = {c: r[c].cast(pl.Float64).to_numpy() for c in need[1:]}
    for what, d in (("dP_donor - (donor_alt - donor_ref)", f["dP_donor"] - f["donor_alt"] + f["donor_ref"]),
                    ("dP_acceptor - (acceptor_alt - acceptor_ref)", f["dP_acceptor"] - f["acceptor_alt"] + f["acceptor_ref"]),
                    ("dP_donor + dP_acceptor - score", f["dP_donor"] + f["dP_acceptor"] - f["score"])):
        assert np.abs(d).max() <= COPY_TOL, f"{path}: max |{what}| = {np.abs(d).max():.2e}"
    mcols = [c for c in r.columns if c.startswith("score.")]
    if mcols:
        d = np.abs(np.mean([r[c].cast(pl.Float64).to_numpy() for c in mcols], axis=0) - f["score"]).max()
        assert d <= COPY_TOL, f"{path}: max |mean(members) - score| = {d:.2e}"
    members: dict[str, pl.Series] = {}
    if arm.startswith("spliceai."):
        k = {int(mt.group(1)): c for c in mcols if (mt := re.search(r"m([1-5])$", c))}
        assert len(mcols) == 5 and sorted(k) == [1, 2, 3, 4, 5], f"{path}: SpliceAI members {mcols}"
        members = {f"{arm.removesuffix('.ens')}.m{i}": r[c] for i, c in k.items()}
    LOGGER.info("re-scored cell %s: %s rows, members %s", shown(path), f"{r.height:,}", mcols)
    return r.select("score", "dP_donor", "dP_acceptor"), members


def add_persite(bench: str, t: pl.DataFrame, rescored_dir: Path, fid: Fidelity) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Per-site columns of the 10 arms and the copied / replaced / versioned decision of each cell.

    Returns the table (per-site columns added; scores of replaced cells swapped) and the
    ``<bench>.v2`` frame of the versioned cells (``None`` if there is none). Decisions go to
    ``fid.cells``.
    """
    sources = logit_sources()
    key = t.columns[0]
    keys = t.select(pl.col("variant_id" if bench == "fas" else key).alias("key"))  # the scorers' key
    new = set(read_tsv_str(EXCLUDED).filter(pl.col("dataset") == bench)["id"])     # csp043 rows (Part.rows)
    v2 = t.select(key)
    for arm in ARMS:
        name = RENAME[arm]
        path = rescored_dir / bench / f"{name}.tsv.gz"
        members: dict[str, pl.Series] = {}
        if path.exists():
            site, members = read_rescored(path, t, arm)
            origin = f"re-scored {shown(path)}"
        else:
            src = sources[(bench, arm)]
            s = load_sites(src, keys, new)
            site = pl.DataFrame({"dP_donor": s["donor_alt"] - s["donor_ref"],
                                 "dP_acceptor": s["acceptor_alt"] - s["acceptor_ref"]})
            site = site.with_columns((pl.col("dP_donor") + pl.col("dP_acceptor")).alias("score"))
            for c in ("score", "dP_donor", "dP_acceptor"):
                site = as_text(site, c)
            origin = f"{src.origin} ({len(src.paths())} member files)"
        old, x = t[arm].cast(pl.Float64).to_numpy(), site["score"].cast(pl.Float64).to_numpy()
        d = np.abs(x - old)
        cell = {"action": "copied", "max_diff": float(d.max()), "n_1e6": int((d > COPY_TOL).sum()),
                "n_1e3": int((d > 1e-3).sum()), "before": fig2d_metric(bench, t, old),
                "after": fig2d_metric(bench, t, x), "figure": heatmap_value(bench, arm), "origin": origin}
        if cell["max_diff"] > COPY_TOL:
            cell["action"] = "replaced" if abs(cell["after"] - cell["figure"]) < METRIC_TOL else "versioned"
        fid.cells[arm] = cell
        LOGGER.info("per-site %s %s (%s): %s; max |per-site sum - score| %.3e, rows > 1e-6 %d, > 1e-3 %d; "
                    "Fig. 2d metric figure %.6f, score %.6f, per-site sum %.6f (diff to figure %+.2e)", bench, name,
                    origin, cell["action"].upper(), cell["max_diff"], cell["n_1e6"], cell["n_1e3"], cell["figure"],
                    cell["before"], cell["after"], cell["after"] - cell["figure"])
        if cell["n_1e6"]:
            big = t.select(key, GROUP[bench]).with_columns(pl.Series("d", d)).filter(pl.col("d") > COPY_TOL)
            with pl.Config(tbl_rows=12, tbl_width_chars=160):
                LOGGER.info("  rows > 1e-6: %d csp043 rows; by %s:\n%s\n  largest:\n%s", big[key].is_in(list(new)).sum(),
                            GROUP[bench], big.group_by(GROUP[bench]).agg(pl.len(), pl.col("d").max())
                            .sort("len", descending=True).head(10), big.sort("d", descending=True).head(5))
        cols = [site["dP_donor"].alias(f"{name}.dP_donor"), site["dP_acceptor"].alias(f"{name}.dP_acceptor")]
        if cell["action"] == "versioned":
            v2 = v2.with_columns(site["score"].alias(name), *cols, *[m.alias(RENAME[h]) for h, m in members.items()])
            cols = [pl.lit(None, pl.String).alias(c.name) for c in cols]
        t = t.with_columns(cols)
        if cell["action"] == "replaced":
            assert not arm.startswith("spliceai.") or members, f"{bench} {name}: SpliceAI replaced without members"
            t = t.with_columns(site["score"].alias(arm), *[m.alias(h) for h, m in members.items()])
    return t, (v2 if v2.width > 1 else None)


def persite_checks(df: pl.DataFrame, v2: pl.DataFrame | None, fid: Fidelity) -> None:
    """dP_donor + dP_acceptor = score per arm (main table; the v2 table for a versioned cell)."""
    for arm in ARMS:
        name = RENAME[arm]
        src = v2 if fid.cells[arm]["action"] == "versioned" else df
        d = src.select((pl.col(f"{name}.dP_donor").cast(pl.Float64) + pl.col(f"{name}.dP_acceptor").cast(pl.Float64)
                        - pl.col(name).cast(pl.Float64)).abs().max()).item()
        fid.add("per_site_sum", arm, "max |dP_donor + dP_acceptor - score|", src.height, d, 0.0, None, tol=COPY_TOL)


# ------------------------------------------------------------------ OpenSplice
OS_REFINED = EXACT / "inputs/opensplice.refined.GRCh38.csp052.tsv"                 # exact_inputs.REFINED
OS_MPRA = CACHE / "del_inputs/opensplice.mpra.partitioned.parquet"                  # exact_inputs.MPRA
OS_PRED = [CACHE / "snv/predictions.parquet", CACHE / "del_inputs/predictions.parquet"]  # exact_inputs.PRED
OS_FRAME = CACHE / "del_inputs/deletion_frame.parquet"                              # exact_inputs.FRAME
OS_STOP = CACHE / "stop_gain/stop_gain.tsv"                                         # exact_inputs.STOP_GAIN
OS_IMPACT = ANALYSIS / "data/benchmark-MPRA/analysis/protein-level-change/opensplice.protein_impact.tsv"
#: in-repo copy of the analysis repo's .claude/skills/cisplice_partition_variants (identical up to the rename)
PARTITION_SKILL = ROOT / "variant_effect/metrics/partition/loris_partition_variants"
OS_COMPUTE = FIG / "fig2_opensplice_performance/data/compute.exact"
OS_POOLED = OS_COMPUTE / "pooled.metrics.tsv"                                        # exact_inputs.OPENSPLICE_POOLED
OS_REGION = OS_COMPUTE / "region_class.metrics.tsv"                                  # ED Fig. 8
OS_PER_EXON = FIG / "fig2_exon_gain_and_bias/data/compute.exact/spliceai.per_exon.tsv"  # Fig. 2e
OS_POINTS = FIG / "fig2_exon_gain_and_bias/data/scatter_spliceai_eps0_noinset.exact/points.csv"
OS_DOTS = (FIG / "fig2_opensplice_performance/v2_4model-and-spliceai2/data"
           / "supp_fig2b_pooled_del1_stop_dot_loris-base.exact.annotated/dots.csv")  # Fig. 2f
OS_META = ["variant_id", "gene", "exon_id", "ensembl_exon_id", "chrom", "position", "ref", "alt", "strand",
           "exon_start", "exon_end", "mut_type", "del_len", "del_start", "del_end", "dist_to_acceptor",
           "dist_to_donor", "region_label", "delta_psi_pct"]
OS_LOSS_POSITIVE = {"pangolin.base.ens12"}  # official Pangolin exon_site_score = ΔP_REF−ALT
CODING = {"nonsynonymous SNV": "missense", "stopgain": "stop", "stoploss": "stop", "synonymous SNV": "synonymous"}
N_OS = 590_104


def per_exon_rho(exons: np.ndarray, x: np.ndarray, y: np.ndarray, min_n: int = 5) -> dict[str, float]:
    """Spearman ρ per exon (exons with ≥ ``min_n`` variants and a defined ρ)."""
    order = np.argsort(exons, kind="stable")
    ex, xs, ys = exons[order], x[order], y[order]
    cut = np.r_[0, np.flatnonzero(ex[1:] != ex[:-1]) + 1, ex.size]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a >= min_n:
                r = stats.spearmanr(xs[a:b], ys[a:b]).statistic
                if np.isfinite(r):
                    out[ex[a]] = float(r)
    return out


def opensplice_table() -> pl.DataFrame:
    """OpenSplice: metadata, region / class labels, 10 arms + SpliceAI members (text)."""
    meta = read_tsv_str(OS_REFINED, columns=OS_META).select(OS_META)
    assert meta.height == N_OS and meta["variant_id"].is_unique().all()
    mod = import_script("partition_variants", PARTITION_SKILL / "scripts/partition_variants.py")
    cut = json.loads((PARTITION_SKILL / "cutoffs.default.json").read_text())
    LOGGER.info("partition skill cutoffs %s (as compute_performance.py --exact)", cut)
    mpra = pl.read_parquet(OS_MPRA, columns=["variant_id", "mut_type", "del_len", "strand", "dist_to_acceptor",
                                             "dist_to_donor"])
    reg = pl.concat([
        mpra.filter(pl.col("mut_type") == "sub").with_columns(
            mod.partition_expr("dist_to_acceptor", "dist_to_donor", cut, var_len_col=None).alias("region")),
        mpra.filter(pl.col("mut_type") != "sub").with_columns(
            mod.partition_expr("dist_to_acceptor", "dist_to_donor", cut, var_len_col="del_len").alias("region")),
    ]).select("variant_id", "region")
    assert reg.height == N_OS and reg["region"].null_count() == 0
    t = meta.join(reg, on="variant_id", how="left", validate="1:1", maintain_order="left")
    # exonic-region SNV coding class (ANNOVAR refGene, compute_performance.coding_classes)
    imp = read_tsv_str(OS_IMPACT, columns=["key", "exonicfunc_refgene"]).rename({"key": "variant_id"})
    t = t.join(imp, on="variant_id", how="left", validate="1:1", maintain_order="left")
    assert t.filter(pl.col("mut_type") == "sub")["exonicfunc_refgene"].null_count() == 0
    t = t.with_columns(pl.when((pl.col("mut_type") == "sub") & (pl.col("region") == "exonic"))
                       .then(pl.col("exonicfunc_refgene").replace_strict(CODING, default=None))
                       .otherwise(None).alias("snv_class")).drop("exonicfunc_refgene")
    # deletion stop-codon status (compute_performance.stop_status)
    frame = pl.read_parquet(OS_FRAME, columns=["variant_key", "frame_class"]).rename({"variant_key": "variant_id"})
    stop = pl.read_csv(OS_STOP, separator="\t", columns=["variant_id", "stop_gain"],
                       schema_overrides={"stop_gain": pl.Boolean})
    dels = (t.filter(pl.col("mut_type") != "sub").select("variant_id")
            .join(frame, on="variant_id", how="left", validate="1:1")
            .join(stop, on="variant_id", how="left", validate="1:1"))
    assert dels["frame_class"].null_count() == 0
    dels = dels.select("variant_id", pl.when(pl.col("frame_class") == "noncoding").then(pl.lit("kept"))
                       .when(pl.col("frame_class") == "other").then(pl.lit("other"))
                       .when(pl.col("stop_gain").is_null()).then(pl.lit("undetermined"))
                       .when(pl.col("stop_gain")).then(pl.lit("stop_gain"))
                       .otherwise(pl.lit("kept")).alias("del_stop_status"))
    t = t.join(dels, on="variant_id", how="left", validate="1:1", maintain_order="left")
    # SpliceAI / Pangolin arms + SpliceAI members: the two exact PRED parquets (disjoint keys)
    models = ARMS[:4] + MEMBERS
    pred = (pl.concat([pl.scan_parquet(p) for p in OS_PRED]).filter(pl.col("model").is_in(models))
            .select("variant_key", "model", "score", "score_direction").collect())
    dirs = dict(pred.select("model", "score_direction").unique().iter_rows())
    assert {m for m, d in dirs.items() if d == "loss_positive"} == OS_LOSS_POSITIVE, dirs
    wide = pred.pivot(on="model", index="variant_key", values="score")
    assert wide.height == N_OS
    for m in models:
        wide = as_text(wide, m)
    wide = wide.with_columns(*[negate_text(wide[m]).alias(m) for m in OS_LOSS_POSITIVE])
    t = t.join(wide.rename({"variant_key": "variant_id"}), on="variant_id", how="left", validate="1:1",
               maintain_order="left")
    for m in ARMS[4:]:  # exact_inputs.LAB_TSV: AG / SpT / SpliceBERT, SNVs + deletions
        lab = read_score(CACHE / "lab" / f"{m}.tsv", "variant_id", m).rename({"variant_key": "variant_id"})
        assert lab.height == N_OS, m
        t = t.join(lab, on="variant_id", how="left", validate="1:1", maintain_order="left")
    # scorer columns: exon_start / exon_end are 0-based closed -> 1-based first / last exonic base
    t = with_sites(t.rename({"position": "pos"}), *by_strand(pl.col("exon_start").cast(pl.Int64) + 1,
                                                             pl.col("exon_end").cast(pl.Int64) + 1))
    check_dist(t, {"opensplice.refined.GRCh38.csp052.tsv": t.select(pl.col("variant_id").alias("key"),
                                                                    "dist_to_acceptor", "dist_to_donor")})
    return t


def opensplice_checks(df: pl.DataFrame, fid: Fidelity) -> None:
    """Fig. 2d ρ_all + median ρ_exon, ED8 region / class medians, Fig. 2e per-exon ρ, Fig. 2f medians."""
    y = df["delta_psi_pct"].cast(pl.Float64).to_numpy()
    exons = df["exon_id"].to_numpy()
    pooled = pl.read_csv(OS_POOLED, separator="\t").filter(pl.col("region") == "all", pl.col("group") == "all")
    rc = pl.read_csv(OS_REGION, separator="\t").filter(pl.col("metric") == "median_exon_spearman")
    del_len = df["del_len"].cast(pl.Int64).to_numpy()
    snv = (df["mut_type"] == "sub").to_numpy()
    region = df["region"].to_numpy()
    snv_class = df["snv_class"].fill_null("").to_numpy()
    x = {m: df[RENAME[m]].cast(pl.Float64).to_numpy() for m in ARMS}
    for m in ARMS:
        fid.add("fig2d", m, "rho_all (Spearman vs delta_psi_pct)", df.height, spearman(x[m], y),
                heatmap_value("opensplice", m), HEATMAP)
        r = pooled.filter(pl.col("model") == m)
        fid.add("pooled_metrics", m, "rho_all", df.height, spearman(x[m], y),
                float(r.filter(pl.col("metric") == "pooled_spearman")["value"].item()), OS_POOLED)
        rho = per_exon_rho(exons, x[m], y)
        fid.add("pooled_metrics", m, "median rho_exon (all variants)", len(rho), float(np.median(list(rho.values()))),
                float(r.filter(pl.col("metric") == "median_exon_spearman")["value"].item()), OS_POOLED)
        # ED Fig. 8: per region, SNVs + each deletion length; exonic SNV coding classes
        groups = {"all": snv, **{f"{k}nt": del_len == k for k in (1, 3, 6, 21)}}
        for reg in ("exonic", "splice_site", "intronic"):
            gs = dict(groups)
            if reg == "exonic":
                gs |= {c: snv_class == c for c in ("missense", "stop", "synonymous")}
            for g, mask in gs.items():
                sel = mask & (region == reg)
                ref = rc.filter(pl.col("region") == reg, pl.col("group") == g, pl.col("model") == m).row(0, named=True)
                assert int(sel.sum()) == ref["n"], f"ED8 {reg}/{g}: n {int(sel.sum())} != {ref['n']}"
                rho = per_exon_rho(exons[sel], x[m][sel], y[sel])
                fid.add("ed8", m, f"median rho_exon {reg}/{g}", len(rho), float(np.median(list(rho.values()))),
                        float(ref["value"]), OS_REGION)
    # Fig. 2e: per-exon ρ, all variants, SpliceAI vs SpliceAI-LORIS
    rb, rf = (per_exon_rho(exons, x[m], y) for m in ("spliceai.base.ens", "spliceai.lncrna.ens"))
    pe = (pl.read_csv(OS_PER_EXON, separator="\t").filter(pl.col("region") == "all_variants")
          .select("exon_key", "rho_base", "rho_ft"))
    pts = pl.read_csv(OS_POINTS).select("exon_key", "x", "y")
    assert set(pe["exon_key"]) == set(rb) == set(pts["exon_key"]), "Fig. 2e exon sets differ"
    for col, ours, m in (("rho_base", rb, "spliceai.base.ens"), ("rho_ft", rf, "spliceai.lncrna.ens")):
        d = max(abs(ours[e] - v) for e, v in pe.select("exon_key", col).iter_rows())
        fid.add("fig2e", m, "max |per-exon rho - spliceai.per_exon.tsv|", len(ours), d, 0.0, OS_PER_EXON)
    for col, ours, m in (("x", rb, "spliceai.base.ens"), ("y", rf, "spliceai.lncrna.ens")):
        d = max(abs(ours[e] - v) for e, v in pts.select("exon_key", col).iter_rows())
        fid.add("fig2e", m, "max |per-exon rho - points.csv|", len(ours), d, 0.0, OS_POINTS)
    wins = sum(rf[e] > rb[e] for e in rb)
    fid.add("fig2e", "spliceai.lncrna.ens", "exons with LORIS rho > SpliceAI rho", len(rb), float(wins), 490.0,
            OS_POINTS)
    # Fig. 2f: median per-exon ρ by variant group (+ exonic 1 nt deletions by stop gain)
    dots = pl.read_csv(OS_DOTS)
    stop = df["del_stop_status"].fill_null("").to_numpy()
    ex1 = (region == "exonic") & (del_len == 1)
    fgroups = {("snv", "all"): snv, **{("del", f"{k}nt"): del_len == k for k in (1, 3, 6, 21)},
               ("all", "all"): np.ones(df.height, bool), ("exonic", "1nt_all"): ex1,
               ("exonic", "1nt_stop"): ex1 & (stop == "stop_gain"), ("exonic", "1nt_other"): ex1 & (stop != "stop_gain")}
    for (reg, g), mask in fgroups.items():
        for m in ("spliceai.base.ens", "spliceai.lncrna.ens"):
            rho = per_exon_rho(exons[mask], x[m][mask], y[mask])
            v = dots.filter(pl.col("region") == reg, pl.col("group") == g, pl.col("model") == m)["value"].item()
            fid.add("fig2f", m, f"median rho_exon {reg}/{g}", len(rho), float(np.median(list(rho.values()))),
                    float(v), OS_DOTS)


# ------------------------------------------------------------------ MFASS / Vex-seq (csp043 full sets)
PBV = SMALL / "pbv/results"                                                   # exact_inputs.PBV_SMALL
FULL = SMALL / "full_set"                                                     # exact_inputs.FULL_DIR_SMALL
EXCLUDED = FULL / "excluded_variants.tsv"
MPRA_TABLES = LORIS_DATA_REPO / "data/benchmark-MPRA"
BUNDLE_MFASS = Path("/data1/Documents/tsplice/benchmarks/mfass/predictions/"
                    "pangolin_v2_prob.12single_ensembles.wide.tsv.gz")
CSP059_VEX = FIG / "supp_logit_scale/data/prob/scores/vexseq.pangolin.base.ens12.tsv"  # fix_cell source
#: Vex-seq tables the lab scorers read (name, path, key): SNVs / padded MNVs, deletions, g2 (insertions)
VEX_SCORER_TABLES = [
    ("normalized_snv_scoring.tsv", FT / "performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv",
     "variant_key"),
    ("vexseq.deletions.tsv", FT / "mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv", "ID"),
    ("vexseq.g2.tsv", MVM / "data/scores/full_set/inputs/vexseq.g2.tsv", "ID"),
]
MVM_COMPUTE = MVM / "data/compute.exact"
LAB = ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base", "spt.fullFT.lr1e-4")
#: arm -> (regex of its csp043 member file stems, count) = compute_pr.FULL_MEMBERS
CSP043 = {"spliceai.base.ens": (r"spliceai\.base\.m[1-5]", 5),
          "spliceai.lncrna.ens": (r"spliceai\.lncrnaFT\.m[1-5]", 5),
          "pangolin.lncrna.ens12": (r"pangolin\.lncrnaFT\.r[1-3]t[0246]", 12),
          "splicebert.base.ens": (r"splicebert\.(mlm-mrna-ft|base)\.20\d\d", 5),
          "splicebert.lncrna.ens": (r"splicebert\.mlm-mrna-lncrna-ft\.20\d\d", 5),
          **{m: (re.escape(m), 1) for m in LAB}}


def csp043_members(directory: Path, arm: str) -> list[Path]:
    """The csp043 member files of ``arm`` (sorted, count asserted)."""
    pat, n = CSP043[arm]
    paths = sorted(p for p in directory.glob("*.tsv") if re.fullmatch(pat, p.stem))
    assert len(paths) == n, (directory, arm, [p.name for p in paths])
    return paths


def parquet_model(ds: str, model: str) -> pl.DataFrame:
    """(variant_key, score text) of one model of the exact PBV predictions parquet."""
    p = (pl.read_parquet(PBV / ds / "predictions/predictions.parquet").filter(pl.col("model") == model)
         .select("variant_key", "score"))
    assert p.height > 0, model
    return as_text(p)


def mfass_table() -> pl.DataFrame:
    """MFASS 27,733 SNVs (compute_pr.load_full_variants order): metadata + scores."""
    grouped = pl.read_parquet(PBV / "mfass/grouped_variants.parquet")
    new = read_tsv_str(EXCLUDED).filter(pl.col("dataset") == "mfass").rename({"id": "variant_key"})
    k_old, k_new = grouped.select("variant_key"), new.select("variant_key")
    order = pl.concat([k_old, k_new])
    raw = read_tsv_str(MPRA_TABLES / "mfass.refined.GRCh38.tsv")
    assert raw.height == 27_733 and raw["id"].is_unique().all() and raw["snp_position"].str.ends_with(".0").all()
    m = order.join(raw.rename({"id": "variant_key"}), on="variant_key", how="left", validate="1:1",
                   maintain_order="left")
    # GRCh37 for every row: hg19 chrom / position / alleles / strand (build_full_inputs asserts the alleles
    # and the construct on GRCh37 for all rows); sites from its hg19 construct geometry
    geo = hg19_geometry(m.select("variant_key", "strand", "label", pl.col("snp_position").cast(pl.Float64),
                                     *[pl.col(c).cast(pl.Int64) for c in ("start", "intron1_len", "exon_len")]))
    assert (geo["label_hg19"] == geo["label"]).all() and (m["chr"] == m["chrom"]).all()
    m = with_sites(m.select("variant_key", pl.col("ensembl_id").alias("exon_id"), pl.col("chr").alias("chrom"),
                            pl.col("snp_position").str.strip_suffix(".0").alias("pos"),
                            pl.col("ref_allele").alias("ref"), pl.col("alt_allele").alias("alt"), "strand",
                            "delta_psi_pct", pl.col("strong_lof").alias("sdv"), pl.col("label").alias("mfass_label")),
                   geo["acc0"] + 1, geo["don0"] + 1)
    g37 = read_tsv_str(MVM / "data/scores/full_set/inputs/mfass.grch37.tsv")  # mfass_g37 scorer input (91 + 50 G1)
    check_dist(m, {"mfass.refined.GRCh38.tsv (rows scored on GRCh38)": raw.filter(
                       ~pl.col("id").is_in(k_new["variant_key"].implode())).select(
                       pl.col("id").alias("key"), "dist_to_acceptor", "dist_to_donor"),
                   "mfass.grch37.tsv": g37.select(pl.col("id").alias("key"), "dist_to_acceptor", "dist_to_donor")})
    j = m.join(grouped.select("variant_key", "exon_key", pl.col("delta_psi_pct").alias("g"), pl.col("sdv").alias("gs")),
               on="variant_key", how="inner")
    assert ((j["delta_psi_pct"].cast(pl.Float64) == j["g"]).all() and (j["sdv"] == j["gs"].cast(pl.String)).all()
            and (j["exon_id"] == j["exon_key"]).all()), "grouped_variants != refined table"
    j = m.join(new.select("variant_key", "exon", pl.col("delta_psi_pct").alias("e"), pl.col("sdv").alias("es")),
               on="variant_key", how="inner")
    assert (j["delta_psi_pct"] == j["e"]).all() and (j["sdv"] == j["es"]).all() and (j["exon_id"] == j["exon"]).all()
    assert (m["sdv"] == (m["delta_psi_pct"].cast(pl.Float64) <= -50.0).cast(pl.String)).all(), "sdv != dPSI <= -50"
    fs = FULL / "mfass/preds"
    src: dict[str, list[tuple[pl.DataFrame, pl.DataFrame]]] = {}
    for arm in ("spliceai.base.ens", "spliceai.lncrna.ens", "pangolin.lncrna.ens12"):
        src[arm] = [(parquet_model("mfass", arm), k_old), (member_mean(csp043_members(fs, arm), k_new), k_new)]
    bundle = (pl.read_csv(BUNDLE_MFASS, separator="\t", comment_prefix="#", infer_schema=False,
                          columns=["id", "ens12__exon_site_score"])
              .rename({"id": "variant_key", "ens12__exon_site_score": "score"}))
    src["pangolin.base.ens12"] = [(parquet_model("mfass", "pangolin.base.ens12"), k_old), (bundle, k_new)]
    for arm in LAB:
        src[arm] = [(read_score(SMALL / "rescored/mfass" / f"{arm}.tsv", "id"), k_old),
                    (member_mean(csp043_members(fs, arm), k_new), k_new)]
    for arm in ("splicebert.base.ens", "splicebert.lncrna.ens"):
        src[arm] = [(read_score(SMALL / "splicebert/mfass_native" / f"{arm}.tsv", "id"), k_old),
                    (member_mean(csp043_members(fs, arm), k_new), k_new)]
    for a, stem in (("base", "base"), ("lncrna", "lncrnaFT")):
        for i in range(1, 6):
            src[f"spliceai.{a}.m{i}"] = [(parquet_model("mfass", f"spliceai.{a}.m{i}"), k_old),
                                         (read_score(fs / f"spliceai.{stem}.m{i}.tsv", "id"), k_new)]
    t = m.with_columns([assemble(n, parts, order) for n, parts in src.items()])
    t = t.with_columns(negate_text(t["pangolin.base.ens12"]))  # official Pangolin: loss-positive
    return t.rename({"variant_key": "variant_id"})


def mfass_checks(df: pl.DataFrame, fid: Fidelity) -> None:
    """Fig. 2d SDV AP (score −ΔP) vs heatmap.csv and mfass_full.auprc.tsv."""
    sdv = (df["sdv"] == "true").to_numpy()
    assert df.height == 27_733 and sdv.sum() == 1_050
    ref = pl.read_csv(MVM_COMPUTE / "mfass_full.auprc.tsv", separator="\t").filter(
        pl.col("class") == "snv", pl.col("region") == "all")
    for m in ARMS:
        ap = average_precision(-df[RENAME[m]].cast(pl.Float64).to_numpy(), sdv)
        fid.add("fig2d", m, "AP (SDV, score -dP)", df.height, ap, heatmap_value("mfass", m), HEATMAP)
        fid.add("compute_exact", m, "AP (SDV, score -dP)", df.height, ap,
                float(ref.filter(pl.col("model") == m)["auprc"].item()), MVM_COMPUTE / "mfass_full.auprc.tsv")


def vexseq_table() -> pl.DataFrame:
    """Vex-seq 2,055 (SNVs, 75 deletions, 9 insertions): metadata + scores."""
    grouped = pl.read_parquet(PBV / "vexseq/grouped_variants.parquet")
    dels = read_tsv_str(SMALL / "vexseq_del/inputs/vexseq.deletions.tsv")      # exact_inputs.DEL_DIR_SMALL
    new = read_tsv_str(EXCLUDED).filter(pl.col("dataset") == "vexseq").rename({"id": "variant_key"})
    k_snv, k_new = grouped.select("variant_key"), new.select("variant_key")
    k_del = dels.select(pl.col("ID").alias("variant_key"))
    order = pl.concat([k_snv, k_del, k_new])
    cls = pl.concat([pl.Series(["snv"] * k_snv.height), pl.Series(["del"] * k_del.height), new["class"]])
    raw = read_tsv_str(MPRA_TABLES / "vexseq.refined.GRCh38.tsv")
    assert raw.height == 2_055 and raw["ID"].is_unique().all()
    m = order.join(raw.rename({"ID": "variant_key"}), on="variant_key", how="left", validate="1:1",
                   maintain_order="left")
    # sites: GRCh37 exon (seqnames:start:end, 1-based) shifted by the variant's hg19 -> hg38 offset
    shift = pl.col("pos_hg38").cast(pl.Int64) - pl.col("hg19_variant_position").cast(pl.Int64)
    acc, don = by_strand(pl.col("start").cast(pl.Int64) + shift, pl.col("end").cast(pl.Int64) + shift)
    n_ref = m.select(((acc != pl.col("acceptor_pos").cast(pl.Int64)) | (don != pl.col("donor_pos").cast(pl.Int64))).sum()).item()
    LOGGER.info("Vex-seq sites: %d of %d rows differ from the refined table's acceptor_pos / donor_pos", n_ref, m.height)
    m = m.select("variant_key", pl.concat_str("seqnames", "start", "end", separator=":").alias("exon_hg19"),
                 "chrom", pl.col("pos_hg38").alias("pos"), "ref", "alt", "strand",
                 acc.cast(pl.String).alias("acceptor_pos"), don.cast(pl.String).alias("donor_pos"),
                 pl.col("hg19_variant_position").alias("pos_hg19"), pl.col("reference").alias("ref_hg19"),
                 pl.col("variant").alias("alt_hg19"), pl.Series("class", cls), "region_label", "split",
                 "delta_psi_pct")
    check_dist(m, {name: read_tsv_str(path).select(pl.col(k).alias("key"), "dist_to_acceptor", "dist_to_donor")
                   for name, path, k in VEX_SCORER_TABLES})
    j = m.join(grouped.select("variant_key", "exon_key", pl.col("delta_psi_pct").alias("g")), on="variant_key")
    assert (j["delta_psi_pct"].cast(pl.Float64) == j["g"]).all() and (j["exon_hg19"] == j["exon_key"]).all()
    j = m.join(dels.select(pl.col("ID").alias("variant_key"), pl.col("delta_psi_pct").alias("d")), on="variant_key")
    assert j.height == 75 and (j["delta_psi_pct"] == j["d"]).all()
    j = m.join(new.select("variant_key", "exon", pl.col("delta_psi_pct").alias("e")), on="variant_key")
    assert j.height == 9 and (j["delta_psi_pct"] == j["e"]).all() and (j["exon_hg19"] == j["exon"]).all()
    fs, dd = FULL / "vexseq/preds", SMALL / "vexseq_del/preds"
    src: dict[str, list[tuple[pl.DataFrame, pl.DataFrame]]] = {}
    for arm in ("spliceai.base.ens", "spliceai.lncrna.ens", "pangolin.lncrna.ens12"):
        src[arm] = [(parquet_model("vexseq", arm), k_snv), (member_mean(csp043_members(dd, arm), k_del), k_del),
                    (member_mean(csp043_members(fs, arm), k_new), k_new)]
    src["pangolin.base.ens12"] = [(read_score(CSP059_VEX, "variant_key"), order)]  # Fig. 2d fix_cell scores
    for arm in LAB:
        src[arm] = [(read_score(SMALL / "rescored/vexseq" / f"{arm}.tsv", "variant_key"), k_snv),
                    (read_score(SMALL / "rescored_del" / f"{arm}.deletions.tsv", "ID"), k_del),
                    (member_mean(csp043_members(fs, arm), k_new), k_new)]
    sb = SMALL / "splicebert"
    sb_src = {"splicebert.base.ens": (sb / "vexseq_splicebert/preds/splicebert.base.ens.snv.tsv",
                                      sb / "vexseq_splicebert/preds/splicebert.base.ens.deletions.tsv"),
              "splicebert.lncrna.ens": tuple(sb / "preds_lab/ens" / f"vexseq_{c}" / "splicebert.mlm-mrna-lncrna-ft.ens.tsv"
                                             for c in ("snv", "del"))}
    for arm, (p_snv, p_del) in sb_src.items():
        src[arm] = [(read_score(p_snv, "variant_key"), k_snv), (read_score(p_del, "ID"), k_del),
                    (member_mean(csp043_members(fs, arm), k_new), k_new)]
    for a, stem in (("base", "base"), ("lncrna", "lncrnaFT")):
        for i in range(1, 6):
            src[f"spliceai.{a}.m{i}"] = [(parquet_model("vexseq", f"spliceai.{a}.m{i}"), k_snv),
                                         (read_score(dd / f"spliceai.{stem}.m{i}.tsv", "ID"), k_del),
                                         (read_score(fs / f"spliceai.{stem}.m{i}.tsv", "ID"), k_new)]
    t = m.with_columns([assemble(n, parts, order) for n, parts in src.items()])
    return t.rename({"variant_key": "variant_id"})


def vexseq_checks(df: pl.DataFrame, fid: Fidelity) -> None:
    """Fig. 2d ρ_all vs heatmap.csv (Pangolin base = the fix_cell value) and compute.exact; scatter points."""
    y = df["delta_psi_pct"].cast(pl.Float64).to_numpy()
    assert df.height == 2_055
    corr = pl.read_csv(MVM_COMPUTE / "vexseq_full.corr.tsv", separator="\t").filter(
        pl.col("class") == "snv+del+ins", pl.col("region") == "all", pl.col("target") == "delta_psi")
    pts = pl.read_csv(MVM_COMPUTE / "vexseq_full.points.tsv", separator="\t",
                      schema_overrides={"variant_key": pl.String, "inclusion": pl.Float64})
    st1 = pl.read_csv(MVM.parent / "supp_logit_scale/data/st1_corrected/heatmap.csv")
    for m in ARMS:
        x = df[RENAME[m]].cast(pl.Float64).to_numpy()
        rho = spearman(x, y)
        fid.add("fig2d", m, "rho_all (Spearman vs delta_psi_pct)", df.height, rho, heatmap_value("vexseq", m), HEATMAP)
        if m == "pangolin.base.ens12":  # compute.exact + points hold the hg19 bundle; Fig. 2d = csp059 (fix_cell)
            v = st1.filter(pl.col("backbone") == "Pangolin", pl.col("dataset") == "vexseq")["base"].item()
            fid.add("st1_corrected", m, "rho_all", df.height, rho, float(v),
                    MVM.parent / "supp_logit_scale/data/st1_corrected/heatmap.csv")
            continue
        fid.add("compute_exact", m, "rho_all", df.height, rho,
                float(corr.filter(pl.col("model") == m)["spearman"].item()), MVM_COMPUTE / "vexseq_full.corr.tsv")
        j = df.select(pl.col("variant_id").alias("variant_key"), pl.Series("x", x)).join(
            pts.filter(pl.col("model") == m), on="variant_key", validate="1:1")
        assert j.height == 2_055, m
        fid.add("points", m, "max |score - vexseq_full.points.tsv|", j.height,
                float((j["x"] - j["inclusion"]).abs().max()), 0.0, MVM_COMPUTE / "vexseq_full.points.tsv")


# ------------------------------------------------------------------ MaPSy
MAPSY_TABLE = ANALYSIS / "data/MaPSy/mapsy.hg19.tsv"
MAPSY_PREDS, MAPSY_MEMBERS = SMALL / "mapsy/preds", SMALL / "mapsy/members"   # exact_inputs.MAPSY_*
SB_MAPSY = SMALL / "splicebert/preds_lab/ens/mapsy"                           # exact_inputs.SPLICEBERT_MAPSY_SMALL
MAPSY_FILE = {
    "spliceai.base.ens": MAPSY_PREDS / "spliceai.base.ens.tsv",
    "spliceai.lncrna.ens": MAPSY_PREDS / "spliceai.lncrna.ens.tsv",
    "pangolin.base.ens12": MAPSY_PREDS / "pangolin.published.ens.tsv",
    "ag.base.S16384": MAPSY_MEMBERS / "ag.base.S16384.tsv",
    "ag.decFT.lr5e-4.S16384": MAPSY_MEMBERS / "ag.decFT.lr5e-4.S16384.tsv",
    "splicebert.base.ens": SB_MAPSY / "splicebert.mlm-mrna-ft.ens.tsv",
    "splicebert.lncrna.ens": SB_MAPSY / "splicebert.mlm-mrna-lncrna-ft.ens.tsv",
    "spt.base": MAPSY_PREDS / "spt.base.tsv",
    "spt.fullFT.lr1e-4": MAPSY_MEMBERS / "spt.fullFT.lr1e-4.tsv",
    **{f"spliceai.{a}.m{i}": MAPSY_MEMBERS / f"spliceai.{s}.m{i}.tsv" for a, s in (("base", "base"), ("lncrna", "lncrnaFT"))
       for i in range(1, 6)},
}
PANGOLIN_LORIS = [f"pangolin.lncrnaFT.r{r}t{t}" for r in (1, 2, 3) for t in (0, 2, 4, 6)]
MAPSY_AUPRC = MVM_COMPUTE / "mapsy_train.auprc.tsv"
MAPSY_CURVES = MVM / "extended_ft_pairs/data/mapsy_pr.exact/curves.csv"
MAX_SITE_DIST = 499  # compute_mapsy.MAX_SITE_DIST


def mapsy_table() -> pl.DataFrame:
    """MaPSy: all 5,698 rows of the variant table + Fig. 2d / ED7 flags + scores."""
    t = read_tsv_str(MAPSY_TABLE)
    n = t.height
    for arm, path in MAPSY_FILE.items():
        t = t.join(read_score(path, "variant_key", arm), on="variant_key", how="left", validate="1:1",
                   maintain_order="left")
    pm = pl.DataFrame({"variant_key": t["variant_key"]})
    for s in PANGOLIN_LORIS:
        pm = pm.join(read_score(MAPSY_MEMBERS / f"{s}.tsv", "variant_key", s), on="variant_key", how="left",
                     validate="1:1", maintain_order="left")
    assert pm.null_count().sum_horizontal().item() == 0
    mean = pm.select(pl.mean_horizontal([pl.col(s).cast(pl.Float64) for s in PANGOLIN_LORIS]).alias("score"))
    t = t.with_columns(as_text(mean)["score"].alias("pangolin.lncrna.ens12"))
    far = ((pl.col("dist_to_acceptor").cast(pl.Int64).abs() > MAX_SITE_DIST)
           | (pl.col("dist_to_donor").cast(pl.Int64).abs() > MAX_SITE_DIST))
    same_sign = (pl.col("log2_vivo_ratio").cast(pl.Float64).sign() == pl.col("log2_vitro_ratio").cast(pl.Float64).sign())
    t = t.with_columns(((pl.col("set") == "train") & ~far).cast(pl.String).alias("fig2d_ed7_set"),
                       ((pl.col("esm") == "1") & same_sign).cast(pl.String).alias("esm_consistent"))
    assert t.height == n == 5_698
    # scorer columns are the table's own (GRCh37, 1-based): sites = exon ends by strand, = dist_to_*
    acc, don = by_strand(pl.col("exon_start").cast(pl.Int64), pl.col("exon_end").cast(pl.Int64))
    assert t.select(((acc == pl.col("acceptor_pos").cast(pl.Int64)) & (don == pl.col("donor_pos").cast(pl.Int64))).all()).item()
    check_dist(t, {"mapsy.hg19.tsv": t.select(pl.col("variant_key").alias("key"), "dist_to_acceptor", "dist_to_donor")})
    return t


def mapsy_checks(df: pl.DataFrame, fid: Fidelity) -> None:
    """Fig. 2d AP (|ΔP|, consistent ESMs, CAGI5 train) vs heatmap.csv / mapsy_train.auprc.tsv; ED7 curves."""
    from sklearn.metrics import precision_recall_curve

    sub = df.filter(pl.col("fig2d_ed7_set") == "true")
    lab = (sub["esm_consistent"] == "true").to_numpy()
    assert (sub.height, int(lab.sum())) == (4_951, 440), (sub.height, lab.sum())
    ref = pl.read_csv(MAPSY_AUPRC, separator="\t").filter(pl.col("class") == "consistent")
    curves = pl.read_csv(MAPSY_CURVES)
    for m in ARMS:
        s = np.abs(sub[RENAME[m]].cast(pl.Float64).to_numpy())
        ap = average_precision(s, lab)
        fid.add("fig2d", m, "AP (consistent ESM, score |dP|)", sub.height, ap, heatmap_value("mapsy", m), HEATMAP)
        fid.add("compute_exact", m, "AP", sub.height, ap, float(ref.filter(pl.col("model") == m)["auprc"].item()),
                MAPSY_AUPRC)
        prec, rec, _ = precision_recall_curve(lab, s)
        prec, rec = prec[::-1], rec[::-1]
        keep = np.r_[True, np.diff(rec) > 0]
        c = curves.filter(pl.col("model") == m)
        assert c.height == int(keep.sum()), (m, c.height, int(keep.sum()))
        d = max(np.abs(c["recall"].to_numpy() - rec[keep]).max(), np.abs(c["precision"].to_numpy() - prec[keep]).max())
        fid.add("ed7_curve", m, "max |PR curve - curves.csv|", sub.height, float(d), 0.0, MAPSY_CURVES)


# ------------------------------------------------------------------ FAS exon 6
FAS_TABLE = LORIS_DATA_REPO / "data/DANGO/fas_indel.GRCh38.tsv"
FAS_COMPUTE = FIG / "fig2_fas_sub-ins-del/data/compute"                    # style.FAS_COMPUTE
FAS_PREDS = FIG / "supp_logit_scale/csp059.refalt_exact/scores/fas/preds"  # exact_inputs.FAS_PREDS
FAS_SCATTER = MVM / "extended_ft_pairs/data/fas_scatter.v2.exact/points.csv"  # ED Fig. 6 bottom
FAS_META = ["id", "class", "seq_group", "n_names_in_group", "chrom", "pos_hg38", "ref", "alt", "variant_id",
            "pos_hg19", "sequence", "psi", "es", "standard_error"]
FAS_INPUT = FIG / "supp_logit_scale/csp059.refalt_exact/inputs/fas.refined.GRCh38.tsv"  # make_fas_input.py output
FAS_ACCEPTOR, FAS_DONOR = 89_010_753, 89_010_815  # exon 6, GRCh38 first / last base (+) = make_inputs.ACCEPTOR / DONOR
#: arm -> (scores.tsv.gz column, csp059 member stems = exact_inputs.FAS_MEMBERS)
FAS_ARMS = {
    "spliceai.base.ens": ("spliceai.base.ens", [f"spliceai.base.m{i}" for i in range(1, 6)]),
    "spliceai.lncrna.ens": ("spliceai.lncrna.ens", [f"spliceai.lncrnaFT.m{i}" for i in range(1, 6)]),
    "pangolin.base.ens12": ("pangolin.published.ens", [f"pangolin.base.t{t}r{r}" for t in (0, 2, 4, 6) for r in (1, 2, 3)]),
    "pangolin.lncrna.ens12": ("pangolin.lncrna.ens12", PANGOLIN_LORIS),
    "ag.base.S16384": ("ag.base.S16384", ["ag.base.S16384"]),
    "ag.decFT.lr5e-4.S16384": ("ag.decFT.lr5e-4.S16384", ["ag.decFT.lr5e-4.S16384"]),
    "splicebert.base.ens": ("splicebert.base.ens", [f"splicebert.base.{y}" for y in range(2020, 2025)]),
    "splicebert.lncrna.ens": ("splicebert.lncrna.ens", [f"splicebert.lncrna.{y}" for y in range(2020, 2025)]),
    "spt.base": ("spt.base", ["spt.base"]),
    "spt.fullFT.lr1e-4": ("spt.fullFT.lr1e-4", ["spt.fullFT.lr1e-4"]),
}
SITE = ("donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt")


def fas_table() -> pl.DataFrame:
    """FAS 7,918 variants: DANGO metadata + compute_fas scores (text)."""
    t = read_tsv_str(FAS_TABLE).select(FAS_META)
    sc = read_tsv_str(FAS_COMPUTE / "scores.tsv.gz")
    assert t.height == sc.height == 7_918 and t["variant_id"].is_unique().all()
    for c in ("id", "class", "seq_group", "variant_id", "psi"):
        assert (t[c] == sc[c]).all(), f"scores.tsv.gz {c} != DANGO table"
    vid = pl.concat_str([t["chrom"], t["pos_hg38"], t["ref"], t["alt"], pl.lit("hg38")], separator="_")
    assert (t.select(vid.alias("v"))["v"] == t["variant_id"]).all() and t["id"].is_unique().all()
    t = t.rename({"pos_hg38": "pos"}).with_columns(pl.lit("+").alias("strand"))
    t = t.select(*FAS_META[:4], "chrom", "pos", "ref", "alt", "strand", *FAS_META[8:])
    t = with_sites(t, pl.lit(FAS_ACCEPTOR), pl.lit(FAS_DONOR))
    check_dist(t, {"fas.refined.GRCh38.tsv": read_tsv_str(FAS_INPUT).select(
        pl.col("variant_id").alias("key"), "dist_to_acceptor", "dist_to_donor")}, key="variant_id")
    return t.with_columns(*[sc[col].alias(arm) for arm, (col, _) in FAS_ARMS.items()], *[sc[m].alias(m) for m in MEMBERS])


def fas_checks(df: pl.DataFrame, fid: Fidelity) -> None:
    """Fig. 2d ρ_all (vs PSI) vs heatmap.csv / rho_by_class.tsv; scores = csp059 member means; ED6 points."""
    psi = df["psi"].cast(pl.Float64).to_numpy()
    rbc = pl.read_csv(FAS_COMPUTE / "rho_by_class.tsv", separator="\t").filter(
        pl.col("protocol") == "by_name", pl.col("class") == "all")
    pts = pl.read_csv(FAS_SCATTER, infer_schema=False)
    keys = df.select("variant_id")
    for arm, (col, stems) in FAS_ARMS.items():
        x = df[RENAME[arm]].cast(pl.Float64).to_numpy()
        rho = spearman(x, psi)
        fid.add("fig2d", arm, "rho_all (Spearman vs psi)", df.height, rho, heatmap_value("fas", arm), HEATMAP)
        fid.add("compute", arm, "rho_all", df.height, rho, float(rbc.filter(pl.col("predictor") == col)["rho"].item()),
                FAS_COMPUTE / "rho_by_class.tsv")
        # compute_fas.load_arm: member-mean REF / ALT per site, then Σ(ALT − REF)
        mem = [keys.join(read_tsv_str(FAS_PREDS / f"{s}.tsv"), on="variant_id", how="left", validate="1:1",
                         maintain_order="left") for s in stems]
        site = {c: np.mean(np.stack([f[c].cast(pl.Float64).to_numpy() for f in mem]), axis=0) for c in SITE}
        ens = (site["donor_alt"] - site["donor_ref"]) + (site["acceptor_alt"] - site["acceptor_ref"])
        fid.add("csp059_members", arm, "max |score - member-mean sum(ALT-REF)|", df.height,
                float(np.abs(ens - x).max()), 0.0, FAS_PREDS / f"{stems[0]}.tsv")
        p = pts.filter(pl.col("model") == arm)
        same = p.height == df.height and (p["id"] == df["id"]).all() and (p["score"] == df[RENAME[arm]]).all()
        fid.add("ed6_points", arm, "rows of points.csv with other score text", df.height,
                0.0 if same else float("inf"), 0.0, FAS_SCATTER)


# ------------------------------------------------------------------ CLI
BENCH = {"opensplice": (opensplice_table, opensplice_checks), "vexseq": (vexseq_table, vexseq_checks),
         "mfass": (mfass_table, mfass_checks), "mapsy": (mapsy_table, mapsy_checks), "fas": (fas_table, fas_checks)}


def main() -> None:
    """CLI entry point: build, write, re-read and gate one benchmark."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=list(BENCH))
    p.add_argument("--data-dir", required=True, help="data/ folder")
    p.add_argument("--fidelity-dir", required=True, help="folder of the per-benchmark fidelity tables")
    p.add_argument("--rescored-dir", default=str(ROOT / "runs/score_variants"),
                   help="re-scored cells <dir>/<benchmark>/<arm>.tsv.gz (score_variants.py), used when present "
                        "(default: runs/score_variants at the repository root)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    bench, data = args.benchmark, expand(args.data_dir)
    build, checks = BENCH[bench]
    fid = Fidelity(bench)
    table = build()
    LOGGER.info("%s: %d rows x %d columns built (%.1f s)", bench, table.height, table.width, time.time() - t0)
    genome_check(table, BUILD[bench], fid)
    table, v2 = add_persite(bench, table, expand(args.rescored_dir), fid)
    versioned = {a for a, c in fid.cells.items() if c["action"] == "versioned"}
    LOGGER.info("%s cells: %s", bench, {RENAME[a]: c["action"] for a, c in fid.cells.items()})
    back = finish(bench, table, data, versioned)
    v2_back = None
    if v2 is not None:
        path = data / f"predictions/{bench}.v2.tsv.gz"
        write_tsv_gz(v2, path)
        v2_back = reread_equal(path, v2)
    common_checks(back, fid)
    persite_checks(back, v2_back, fid)
    checks(back, fid)
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("%s DONE (%.1f s)", bench, time.time() - t0)


if __name__ == "__main__":
    main()
