"""Per-site REF / ALT sources of the logit-scale check: (dataset, model) -> member files.

One table, :data:`SOURCES`, maps every (ST1 dataset, FT-pair model) to the files that hold the
annotated-site probabilities of its members: ``donor_ref, donor_alt, acceptor_ref,
acceptor_alt`` per variant (exact-site readout: acceptor = first exon base, donor = last exon
base; ALT = 0 when a deletion removes the site). ``compute_logit.py`` averages them over the
members per site (member-mean REF / ALT) and scores Σ_sites f(ALT) − f(REF).

* Sign: every file here is inclusion-positive (its ``score`` = Σ (ALT − REF)). The official
  Pangolin wide bundles (``ens12__exon_site_score``) are loss-positive, but they hold no REF /
  ALT and are not read here.
* Model ids = ``fig2_mfass_vexseq_mapsy/style.FT_PAIRS`` (asserted by ``compute_logit.py``),
  the ids of ST1's ``heatmap.csv`` / ``compute.exact`` tables.
* Roots: ``CSP049`` (csp052 exact-site scores, ``scores/<set>/exact[.csp052]/preds/``, + the
  OpenSplice lab caches), ``PANGOLIN_MAPSY`` (official Pangolin v2, 12 nets, MaPSy only;
  ``*_pdon_exact`` / ``*_pacc_exact`` columns) and ``CSP059`` (this folder's re-score, lands
  later: Pangolin base on OpenSplice / MFASS / Vex-seq, SpliceBERT on OpenSplice / MFASS, every
  model on FAS). A ``Source`` with ``rescored=True`` replaces a file of another pipeline that
  ST1 read (no REF / ALT there), so its prob metric is checked at 0.002, not 1e-6.
* Row subsets (``Part.rows``): MFASS's 91 ref != GRCh38 SNVs and Vex-seq's 9 insertions (the
  csp043 rows, ``compute_pr.full_new``) come from the GRCh37 / insertion files (``new``), the
  other rows from the main files (``old``), as the figure's full sets.
* csp059 files (``scores/<set>/preds/<member>.tsv``, shards merged; columns ``<key> score
  donor_delta acceptor_delta donor_ref donor_alt acceptor_ref acceptor_alt``): member names
  ``CSP059_MEMBERS`` (Pangolin base ``pangolin.base.t{0,2,4,6}r{1,2,3}``, SpliceBERT
  ``splicebert.{base,lncrna}.{2020..2024}``, the other models on FAS their csp049 stems;
  = ``csp059.refalt_exact/build_tasks.py``). Keys: the lab scorer's key of each set
  (``KEYS``), except SpliceBERT's native files, keyed ``variant_id`` in every set
  (``SPLICEBERT_NATIVE_KEY``: the native scorer renames MFASS ``id``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSP049 = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout"))
LAB = CSP049 / "figures_exact" / "caches" / "lab"  # = exact_inputs.LAB_TSV (OpenSplice)
PANGOLIN_MAPSY = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice/analysis/mapsy_benchmark/pangolin_matched/raw"))
CSP059 = HERE / "csp059.refalt_exact" / "scores"

SITE_COLS: tuple[str, str, str, str] = ("donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt")
#: ST1 columns, in ST1's order
DATASETS: tuple[str, ...] = ("opensplice", "vexseq", "fas", "mapsy", "mfass")
#: backbone -> (base, LORIS) model ids, ST1 row order (= style.FT_PAIRS, asserted at run time)
FT_PAIRS: dict[str, tuple[str, str]] = {
    "SpliceAI": ("spliceai.base.ens", "spliceai.lncrna.ens"),
    "Pangolin": ("pangolin.base.ens12", "pangolin.lncrna.ens12"),
    "AlphaGenome": ("ag.base.S16384", "ag.decFT.lr5e-4.S16384"),
    "SpliceBERT": ("splicebert.base.ens", "splicebert.lncrna.ens"),
    "SpliceTransformer": ("spt.base", "spt.fullFT.lr1e-4"),
}
MODELS: tuple[str, ...] = tuple(m for pair in FT_PAIRS.values() for m in pair)
#: score-file set -> its key column (the lab scorer's; csp059 keeps it but for SpliceBERT)
KEYS: dict[str, str] = {
    "opensplice_snv": "variant_id", "opensplice_del": "variant_id", "opensplice_lab": "variant_id",
    "mfass": "id", "mfass_g37": "id", "vexseq_snv": "variant_key", "vexseq_del": "ID",
    "vexseq_g2": "ID", "mapsy": "variant_key", "fas": "variant_id",
}
YEARS = range(2020, 2025)
SPLICEAI = {"spliceai.base.ens": [f"spliceai.base.m{i}" for i in range(1, 6)],
            "spliceai.lncrna.ens": [f"spliceai.lncrnaFT.m{i}" for i in range(1, 6)]}
PANGOLIN_LNC = [f"pangolin.lncrnaFT.r{r}t{t}" for r in (1, 2, 3) for t in (0, 2, 4, 6)]
PANGOLIN_BASE = [f"pangolin.base.t{t}r{r}" for t in (0, 2, 4, 6) for r in (1, 2, 3)]
SINGLE = ("ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base", "spt.fullFT.lr1e-4")
#: model -> member stems of its csp059 files (every csp059 set)
CSP059_MEMBERS: dict[str, list[str]] = {
    **SPLICEAI,
    "pangolin.base.ens12": PANGOLIN_BASE,
    "pangolin.lncrna.ens12": PANGOLIN_LNC,
    **{m: [m] for m in SINGLE},
    "splicebert.base.ens": [f"splicebert.base.{y}" for y in YEARS],
    "splicebert.lncrna.ens": [f"splicebert.lncrna.{y}" for y in YEARS],
}
#: key column of the csp059 SpliceBERT native-scorer files, every set (MFASS ``id`` renamed)
SPLICEBERT_NATIVE_KEY = "variant_id"
#: (dataset, model) -> reason: ST1 cells whose source file is known to be wrong. The member-mean
#: ST1 gate of ``compute_logit.py`` logs these cells instead of failing (the csp059 re-score is
#: the corrected value; ``make_st1_corrected.py`` puts it into the corrected ST1)
KNOWN_ST1_DEFECTS: dict[tuple[str, str], str] = {
    ("vexseq", "pangolin.base.ens12"):
        "official hg19 Vex-seq bundle, 54 corrupted indel scores (csp059 gate)",
}
#: official Pangolin v2 MaPSy columns read as SITE_COLS (the donor / acceptor heads' exact reads)
PANGOLIN_MAPSY_COLS = ("donor_ref_pdon_exact", "donor_alt_pdon_exact",
                       "acceptor_ref_pacc_exact", "acceptor_alt_pacc_exact")


@dataclass(frozen=True)
class Part:
    """Member files of one score set.

    Attributes
    ----------
    set : str
        Score-file set (a ``KEYS`` key).
    paths : tuple of Path
        One file per member; the member mean is taken per variant and site.
    rows : str
        ``all``; ``new``: only the full set's csp043 rows; ``old``: all but them.
    columns : tuple of str
        File columns read as ``SITE_COLS`` (same order).
    key_col : str or None
        Key column, if not the set's ``KEYS`` entry.
    """

    set: str
    paths: tuple[Path, ...]
    rows: str = "all"
    columns: tuple[str, str, str, str] = SITE_COLS
    key_col: str | None = None

    @property
    def key(self) -> str:
        """Key column of the files."""
        return self.key_col or KEYS[self.set]


@dataclass(frozen=True)
class Source:
    """Every part of one (dataset, model).

    Attributes
    ----------
    parts : tuple of Part
        Disjoint variant sets, concatenated.
    origin : str
        ``csp049`` | ``csp059`` | ``pangolin_matched`` (for the log).
    rescored : bool
        A re-score of a model whose ST1 value came from another file: prob check at 0.002.
    sign : str
        Score direction of Σ (ALT − REF) (all inclusion-positive).
    """

    parts: tuple[Part, ...]
    origin: str
    rescored: bool = False
    sign: str = "inclusion_positive"

    def paths(self) -> list[Path]:
        """Every member file."""
        return [p for part in self.parts for p in part.paths]

    def missing(self) -> list[Path]:
        """Member files not on disk."""
        return [p for p in self.paths() if not p.exists()]


def files(folder: Path, stems: list[str], suffix: str = ".tsv") -> tuple[Path, ...]:
    """``folder / <stem><suffix>`` for every stem."""
    return tuple(folder / f"{s}{suffix}" for s in stems)


def e_preds(score_set: str, sub: str = "exact") -> Path:
    """csp049 preds dir of one set (``scores/<set>/<sub>/preds``)."""
    return CSP049 / "scores" / score_set / sub / "preds"


def csp059(sets: dict[str, str], model: str, rescored: bool) -> Source:
    """csp059 source: set -> rows subset, members ``CSP059_MEMBERS[model]``."""
    key = SPLICEBERT_NATIVE_KEY if model.startswith("splicebert.") else None
    return Source(tuple(Part(s, files(CSP059 / s / "preds", CSP059_MEMBERS[model]), rows,
                             key_col=key) for s, rows in sets.items()), "csp059", rescored)


def build_sources() -> dict[tuple[str, str], Source]:
    """The (dataset, model) -> ``Source`` table (paths declared whether or not they exist)."""

    src: dict[tuple[str, str], Source] = {}
    os_sets = {"opensplice_snv": "all", "opensplice_del": "all"}
    mfass_sets = {"mfass": "old", "mfass_g37": "new"}
    vex_sets = {"vexseq_snv": "all", "vexseq_del": "all", "vexseq_g2": "new"}
    for model in MODELS:
        src[("fas", model)] = csp059({"fas": "all"}, model, rescored=False)  # ST1 = these files
    # SpliceAI and Pangolin-LORIS: csp049 members
    for model, stems in {**SPLICEAI, "pangolin.lncrna.ens12": PANGOLIN_LNC}.items():
        src[("opensplice", model)] = Source(tuple(
            Part(s, files(e_preds(s, "exact.csp052"), stems)) for s in os_sets), "csp049")
        src[("mfass", model)] = Source(tuple(
            Part(s, files(e_preds(s), stems), rows) for s, rows in mfass_sets.items()), "csp049")
        src[("vexseq", model)] = Source(tuple(
            Part(s, files(e_preds(s), stems), rows) for s, rows in vex_sets.items()), "csp049")
        src[("mapsy", model)] = Source((Part("mapsy", files(e_preds("mapsy"), stems)),), "csp049")
    # AlphaGenome / SpliceTransformer: one checkpoint each (Vex-seq SNVs: the 0of1 shard)
    for m in SINGLE:
        src[("opensplice", m)] = Source((Part("opensplice_lab", (LAB / f"{m}.tsv",)),), "csp049")
        src[("mfass", m)] = Source((Part("mfass", (e_preds("mfass") / f"{m}.tsv",), "old"),
                                    Part("mfass_g37", (e_preds("mfass_g37") / f"{m}.tsv",), "new")),
                                   "csp049")
        src[("vexseq", m)] = Source((
            Part("vexseq_snv", (e_preds("vexseq_snv") / "shards" / f"{m}.snv.0of1.tsv",)),
            Part("vexseq_del", (e_preds("vexseq_del") / f"{m}.deletions.tsv",)),
            Part("vexseq_g2", (e_preds("vexseq_g2") / f"{m}.tsv",), "new")), "csp049")
        src[("mapsy", m)] = Source((Part("mapsy", (e_preds("mapsy") / f"{m}.tsv",)),), "csp049")
    # Pangolin base (official v2, 12 nets): MaPSy = pangolin_matched, the rest = csp059
    src[("mapsy", "pangolin.base.ens12")] = Source((Part(
        "mapsy", files(PANGOLIN_MAPSY, [f"pangolin.v2.t{t}r{r}" for t in (0, 2, 4, 6)
                                         for r in (1, 2, 3)]),
        columns=PANGOLIN_MAPSY_COLS),), "pangolin_matched")
    src[("opensplice", "pangolin.base.ens12")] = csp059(os_sets, "pangolin.base.ens12", True)
    src[("mfass", "pangolin.base.ens12")] = csp059(mfass_sets, "pangolin.base.ens12", True)
    src[("vexseq", "pangolin.base.ens12")] = csp059(vex_sets, "pangolin.base.ens12", True)
    # SpliceBERT (5 seeds per arm): Vex-seq / MaPSy = csp049 lab scorer, OpenSplice / MFASS = csp059
    sb_stems = {  # (model, set) -> csp049 member stems
        ("splicebert.base.ens", "vexseq_snv"): [f"splicebert.base.{y}.snv" for y in YEARS],
        ("splicebert.base.ens", "vexseq_del"): [f"splicebert.base.{y}.deletions" for y in YEARS],
        ("splicebert.base.ens", "vexseq_g2"): [f"splicebert.base.{y}" for y in YEARS],
        ("splicebert.base.ens", "mapsy"): [f"splicebert.mlm-mrna-ft.{y}" for y in YEARS],
        **{("splicebert.lncrna.ens", s): [f"splicebert.mlm-mrna-lncrna-ft.{y}" for y in YEARS]
           for s in ("vexseq_snv", "vexseq_del", "vexseq_g2", "mapsy")},
    }
    for model in ("splicebert.base.ens", "splicebert.lncrna.ens"):
        src[("vexseq", model)] = Source(tuple(
            Part(s, files(e_preds(s), sb_stems[(model, s)]), rows)
            for s, rows in vex_sets.items()), "csp049")
        src[("mapsy", model)] = Source(
            (Part("mapsy", files(e_preds("mapsy"), sb_stems[(model, "mapsy")])),), "csp049")
        src[("opensplice", model)] = csp059(os_sets, model, True)
        src[("mfass", model)] = csp059(mfass_sets, model, True)
    assert set(src) == {(d, m) for d in DATASETS for m in MODELS}, "incomplete source table"
    return src


SOURCES: dict[tuple[str, str], Source] = build_sources()
