#!/usr/bin/env python3
"""Release-data access for the shuffle-test metric scripts of this folder (new file, not a copy).

The figure scripts read the scorer runs (``<run>/tracks/shuffle_scores.parquet``) through
``fig1_shuffling_test/style.py`` (``runs_for_margin``, ``read_arms``, ``ARM_MEMBERS``,
``ARM_LABELS``) and ``supp_margin_sweep/build_inputs.py`` (``MARGINS``, ``common_exons``,
``run_dir``). Their copies here import the same names from this module, which reads the release
tables instead (``--data-dir``, default the repository's ``data/``):

* ``shuffle/scores.mrna.tsv.gz`` (+ ``scores.mrna_controls.tsv.gz``): the 591-exon mRNA cohort
  (``exons/shuffle_mrna.manifest.tsv``), margin 3;
* ``shuffle/scores.lncrna.tsv.gz``: the 571-exon lncRNA cohort (``exons/shuffle_lncrna.manifest.tsv``,
  CPC2-free subset ``exons/shuffle_lncrna_cpc2free.bed``), margin 3;
* ``shuffle/scores.margin_sweep.tsv.gz``: SpliceAI base at margins 1 / 10 / 20 / 50 nt on the common
  exon set (``exons/margin_sweep/<cohort>.m<M>.manifest.tsv``).

Arms keep the figure keys (``ARM_MODELS``: figure arm -> release model of the tables), so every
output equals its plot-data file column for column. ΔP = shuffled - reference P comes from
``loris.shuffle_deltas`` (the scorer's ``analyze_shuffle.to_long_deltas`` ``delta``); the deposit
holds the codon-aligned (δ = 0) rows only and no log2FC.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # loris (this repo's package, or the installed loris-splicing)
import loris  # noqa: E402

DATA = ROOT / "data"                 # release data folder (set_data_dir)
OUT = ROOT / "runs" / "shuffle_metrics"  # default output root of the metric scripts
DEFAULT_MARGIN = 3
MARGINS = (1, 3, 10, 20, 50)         # supp_margin_sweep/build_inputs.MARGINS
SITES = ("donor", "acceptor")
SCORE_FILES = {"mrna": ("shuffle/scores.mrna.tsv.gz", "shuffle/scores.mrna_controls.tsv.gz"),
               "lncrna": ("shuffle/scores.lncrna.tsv.gz",)}
SWEEP_FILE = "shuffle/scores.margin_sweep.tsv.gz"
MANIFESTS = {"mrna": "exons/shuffle_mrna.manifest.tsv", "lncrna": "exons/shuffle_lncrna.manifest.tsv"}
CPC2FREE = "exons/shuffle_lncrna_cpc2free.bed"

#: figure arm key (fig1_shuffling_test/style.ARM_MEMBERS) -> release model of the score tables
ARM_MODELS: dict[str, str] = {
    "spliceai.base": "spliceai.base", "spliceai.lncrna": "spliceai.loris",
    "pangolin.base": "pangolin.base", "pangolin.lncrna": "pangolin.loris",
    "alphagenome.S16384": "alphagenome.published", "alphagenome.base.S16384": "alphagenome.base",
    "alphagenome.lncrna.S16384": "alphagenome.loris",
    "splicebert.base": "splicebert.base", "splicebert.lncrna": "splicebert.loris",
    "sptransformer": "sptransformer.base", "sptransformer.lncrna": "sptransformer.loris",
    "spliceai.novmrnaFT": "spliceai.mrna_ft", "spliceai.novlncFT": "spliceai.lncrna_ft",
    "jointbase": "spliceai.joint",
}
#: provenance: the scorer member of each arm (style.ARM_MEMBERS; csp060 for the two FT controls)
ARM_MEMBERS: dict[str, str] = {
    "spliceai.base": "spliceai.base.m1", "spliceai.lncrna": "spliceai.lncrna.m1",
    "pangolin.base": "pangolin.base::t0r1", "pangolin.lncrna": "pangolin.lncrna.r1t0",
    "alphagenome.S16384": "alphagenome.S16384", "alphagenome.base.S16384": "alphagenome.base.S16384",
    "alphagenome.lncrna.S16384": "alphagenome.lncrna.S16384",
    "splicebert.base": "splicebert.base.gtex2020", "splicebert.lncrna": "splicebert.mlm-mrna-lncrna-ft.seed2020",
    "sptransformer": "sptransformer", "sptransformer.lncrna": "sptransformer.lncrna.fullFT.lr1e-4",
    "spliceai.novmrnaFT": "spliceai.novmrnaFT.m1", "spliceai.novlncFT": "spliceai.novlncFT.m1",
    "jointbase": "joint-base.s0.ep09",
}
#: figure labels (style.ARM_LABELS; Fig. 2c labels for the controls)
ARM_LABELS: dict[str, str] = {
    "spliceai.base": "SpliceAI", "spliceai.lncrna": "SpliceAI-LORIS", "pangolin.base": "Pangolin",
    "pangolin.lncrna": "Pangolin-LORIS", "alphagenome.S16384": "AlphaGenome",
    "alphagenome.base.S16384": "AlphaGenome", "alphagenome.lncrna.S16384": "AlphaGenome-LORIS",
    "splicebert.base": "SpliceBERT", "splicebert.lncrna": "SpliceBERT-LORIS",
    "sptransformer": "SpliceTransformer", "sptransformer.lncrna": "SpliceTransformer-LORIS",
    "spliceai.novmrnaFT": "mRNA-FT (control)", "spliceai.novlncFT": "lncRNA-FT (control)",
    "jointbase": "joint(mRNA+lncRNA)",
}


@dataclass(frozen=True)
class Source:
    """One scored cohort x protected margin of the release tables (replaces a run root)."""

    cohort: str
    margin: int = DEFAULT_MARGIN

    def __str__(self) -> str:
        f = SCORE_FILES[self.cohort][0] if self.margin == DEFAULT_MARGIN else SWEEP_FILE
        return f"{DATA / f} (cohort {self.cohort}, margin {self.margin} nt)"


def expand(path: str | Path) -> Path:
    """Expand ``~`` and environment variables."""
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def add_data_arg(parser: argparse.ArgumentParser) -> None:
    """Register ``--data-dir`` (the release ``data/`` folder)."""
    parser.add_argument("--data-dir", default=str(DATA),
                        help=f"release data folder (default {DATA})")


def add_margin_arg(parser: argparse.ArgumentParser) -> None:
    """Register ``--margin`` (protected exonic junction margin, nt; default 3), as style.add_margin_arg."""
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN,
                        help=f"protected exonic junction margin of the shuffle runs, nt (default {DEFAULT_MARGIN})")


def dump_data(data: dict[str, pl.DataFrame], datadir: str | Path) -> Path:
    """Write each table in ``data`` to ``<datadir>/<key>.csv`` (dir created), as style.dump_data."""
    datadir = expand(datadir)
    datadir.mkdir(parents=True, exist_ok=True)
    for key, df in data.items():
        df.write_csv(datadir / f"{key}.csv")
    return datadir


def set_data_dir(path: str | Path) -> Path:
    """Point every reader of this module at ``path`` (asserted to hold the score tables)."""
    global DATA
    DATA = expand(path)
    assert (DATA / SCORE_FILES["mrna"][0]).exists(), f"{DATA}: no {SCORE_FILES['mrna'][0]}"
    return DATA


def runs_for_margin(margin: int = DEFAULT_MARGIN, cohort: str = "mrna") -> Source:
    """The margin-3 cohort tables (style.runs_for_margin: only margin 3 is the standard protocol)."""
    if margin != DEFAULT_MARGIN:
        raise SystemExit(f"no standard {cohort} shuffle run for margin {margin} (margin sweep: run_dir)")
    return Source(cohort, margin)


def run_dir(cohort: str, margin: int) -> Source:
    """One margin-sweep cohort x margin (build_inputs.run_dir); margin 3 = the cohort tables."""
    assert margin in MARGINS, margin
    return Source(cohort, margin)


def manifest_path(cohort: str, margin: int = DEFAULT_MARGIN) -> Path:
    """Exon manifest of a cohort (margin 3) or of a margin-sweep run (row i = ``exon_index`` i)."""
    if margin == DEFAULT_MARGIN:
        return DATA / MANIFESTS[cohort]
    return DATA / f"exons/margin_sweep/{cohort}.m{margin}.manifest.tsv"


def manifest(cohort: str, margin: int = DEFAULT_MARGIN) -> pl.DataFrame:
    """The manifest table (``manifest_path``)."""
    return pl.read_csv(manifest_path(cohort, margin), separator="\t")


def common_exons(cohort: str) -> pl.DataFrame:
    """The margin-sweep exon set (build_inputs.common_exons: kept, L >= 150 nt), cohort order."""
    return manifest(cohort, 1).select("exon_id", "exon_len")


def cpc2free_exons() -> list[str]:
    """Exon ids of the 232 CPC2-free lncRNA exons (``exons/shuffle_lncrna_cpc2free.bed`` names)."""
    bed = pl.read_csv(DATA / CPC2FREE, separator="\t", has_header=False)
    return bed["column_4"].to_list()


@lru_cache(maxsize=None)
def _table(path: Path) -> pl.DataFrame:
    """A release score table, typed."""
    ints = {c: pl.Int64 for c in ("margin", "exon_index", "k", "replicate", "seed")}
    floats = {c: pl.Float64 for c in ("donor_orig", "acceptor_orig", "donor_shuf", "acceptor_shuf")}
    return pl.read_csv(path, separator="\t", schema_overrides={**ints, **floats})


def read_scores(src: Source, models: list[str]) -> pl.DataFrame:
    """Rows of ``models`` in the table(s) of ``src``: ``exon_id, exon_index, model, k, replicate,
    seed, donor_orig, acceptor_orig, donor_shuf, acceptor_shuf``."""
    if src.margin == DEFAULT_MARGIN:
        df = pl.concat([_table(DATA / f) for f in SCORE_FILES[src.cohort]])
    else:
        df = (_table(DATA / SWEEP_FILE).filter((pl.col("cohort") == src.cohort) & (pl.col("margin") == src.margin))
              .drop("cohort", "margin"))
    return df.filter(pl.col("model").is_in(models))


def scorer_rows(scores: pl.DataFrame) -> pl.DataFrame:
    """Release rows -> the scorer columns ``loris.shuffle_deltas`` reads (``mode`` = original / k<k>)."""
    return scores.select(
        "exon_id", pl.when(pl.col("k") == 0).then(pl.lit("original")).otherwise(pl.format("k{}", "k")).alias("mode"),
        "replicate", pl.col("donor_shuf").alias("donor_score"), pl.col("acceptor_shuf").alias("acceptor_score"),
        pl.col("donor_orig").alias("orig_donor_score"), pl.col("acceptor_orig").alias("orig_acceptor_score"))


def read_arms(src: Source, arms: list[str], margin: int = DEFAULT_MARGIN) -> pl.DataFrame:
    """Long ΔP table of ``arms`` (style.read_arms + to_long_deltas, δ = 0 rows): one row per arm x
    exon x site x k x replicate, ``arm, exon_id, exon_len, site, block_size, replicate, delta``.

    Raises if an arm is not in the tables of ``src`` or two arms name the same model.
    """
    assert margin == src.margin, (margin, src)
    models = [ARM_MODELS[a] for a in arms]
    assert len(set(models)) == len(models), f"arms {list(arms)} share a model"
    scores = read_scores(src, models)
    missing = [a for a, m in zip(arms, models) if m not in set(scores["model"])]
    if missing:
        raise SystemExit(f"arms {missing} not found in {src}")
    exon_len = manifest(src.cohort, src.margin).select("exon_id", "exon_len")
    parts = [loris.shuffle_deltas(scorer_rows(scores.filter(pl.col("model") == m))).with_columns(pl.lit(a).alias("arm"))
             for a, m in zip(arms, models)]
    long = pl.concat(parts).join(exon_len, on="exon_id", how="left", validate="m:1")
    assert long["exon_len"].null_count() == 0, f"{src}: exons missing from the manifest"
    return long.rename({"k": "block_size"}).select("arm", "exon_id", "exon_len", "site", "block_size", "replicate",
                                                   "delta")
