#!/usr/bin/env python3
"""Shared style + helpers for the Fig. 2 MFASS / MaPSy / Vex-seq panels (PR + ROC).

Copied from ``fig2_opensplice_performance/style.py`` (so this folder stays
self-contained); the bar groups are replaced by the PR / ROC layouts and model sets. Panels
follow the manuscript figure contract (see the manuscript-root ``CLAUDE.md``):

* ``load(...) -> dict[str, pl.DataFrame]`` reads plot-ready data and returns one
  tidy table per sub-plot.
* ``draw(subfig, data, ...)`` renders onto a ``Figure`` **or** ``SubFigure``.
* ``main()`` dumps the drawn tables into ``data/<stem>/`` via :func:`dump_data`;
  a composite can re-read them with :func:`read_data`.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure, FigureBase  # noqa: E402
from matplotlib.transforms import Bbox, TransformedBbox  # noqa: E402

LOGGER = logging.getLogger("style")

HERE = Path(__file__).resolve().parent
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # analysis repo root

# MaxEntScan partition (loris_partition_variants, cutoffs.default.json); "all" = pooled.
REGIONS: tuple[str, ...] = ("all", "exonic", "splice_site", "intronic")
REGION_TITLES: dict[str, str] = {"all": "all", "exonic": "exonic",
                                 "splice_site": "splice site", "intronic": "intronic"}
# PR rows (the unit compute_pr.py iterates): (dataset, variant class, row title, regions).
# SNVs / MNVs never shift the reading frame, deletions can, so Vex-seq keeps them apart; its
# 75 deletions (5 SDVs) are too few to split by region.
ROWS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("mfass", "snv", "MFASS SNVs (SDV: \u0394\u03a8 \u2264 \u221250)", REGIONS),
    ("vexseq", "snv", "Vex-seq SNVs / MNVs (SDV: \u0394\u03a8 \u2264 \u221220)", REGIONS),
    ("vexseq", "del", "Vex-seq deletions (SDV: \u0394\u03a8 \u2264 \u221220)", ("all",)),
)
SDV_PP: dict[str, float] = {"mfass": -50.0, "vexseq": -20.0}  # SDV: measured ΔΨ <= cut (pp)
FEW_SDVS = 20  # panels with fewer positives (SDVs; MaPSy: ESMs) get a "few ..." note

Row = tuple[str, str, tuple[tuple[str, str], ...]]  # (dataset, row title, (class, region)s)


def pr_row(row: tuple[str, str, str, tuple[str, ...]]) -> Row:
    """A ``ROWS`` entry as a layout row: one (class, region) panel per region."""

    ds, vclass, title, regions = row
    return ds, title, tuple((vclass, r) for r in regions)


def mapsy_row(split: str) -> Row:
    """MaPSy ESM PR row of one CAGI5 split (dataset ``mapsy_<split>``, compute_mapsy.py).

    MaPSy is exonic-only, so regions are pooled; one panel per CAGI5 ESM answer set, which
    takes the place of the variant class.
    """

    # a row title <= ~35 chars, or it widens column 1's margin in every row
    return (f"mapsy_{split}", f"MaPSy exonic SNVs, CAGI5 {split}",
            (("consistent", "all"), ("mutant_only", "all")))


CLASS_TITLES: dict[str, str] = {"consistent": "consistent ESMs",
                                "mutant_only": "mutant-only (loss) ESMs"}

Cell = tuple[str, str, str, str]  # one PR panel: (dataset, class, region, panel head)
GridRow = tuple[str, tuple[Cell, ...]]  # (row title, panels)


def grid_row(row: Row) -> GridRow:
    """A one-dataset row as grid panels, each headed by its region (MaPSy: answer set)."""

    ds, title, cells = row
    return title, tuple((ds, c, r, CLASS_TITLES[c] if c in CLASS_TITLES else REGION_TITLES[r])
                        for c, r in cells)


GRID_COLS = 4  # every layout uses the 4-column MFASS grid, so panel sizes match
# --layout -> grid rows; the shared legend fills the free cells of the last row. Vex-seq
# auPRC is retired (2026-10-21; Vex-seq is shown as Spearman ρ only): no "vexseq" layout,
# no Vex-seq panel in "all". compute_pr.py still computes it (ROWS), unplotted.
LAYOUTS: dict[str, tuple[GridRow, ...]] = {
    "mapsy": (grid_row(pr_row(ROWS[0])), grid_row(mapsy_row("train"))),
    "mapsy_test": (grid_row(mapsy_row("test")),),
    # one pooled panel per dataset, headed by the dataset and its label (no row title)
    "all": (("", (
        ("mfass", "snv", "all", "MFASS SNVs\nSDV: ΔΨ ≤ −50"),
        ("mapsy_train", "consistent", "all", "MaPSy exonic SNVs (train)\nconsistent ESMs"),
    )),),
}
# one free cell is too narrow for the shared legend: as many columns as panels, legend below
LEGEND_BELOW: tuple[str, ...] = ("all",)
FIG_H_MM: dict[str, float] = {"mapsy": 100, "mapsy_test": 50,
                              "all": 65}  # all: spare height is cropped
# width 180 (double column); all: 2 of its former 3 panels, so 2/3 width keeps the panel size
FIG_W_MM: dict[str, float] = {"all": 120}

# --set -> {model id: (label, colour, linestyle)}; plotting / table order = dict order.
# main: NPG default order; ft_arms: the arm palette (base / mRNA-FT / lncRNA-FT), SpliceAI
# solid, Pangolin dashed; loris_pangolin: main + Pangolin-LORIS = Pangolin lncRNA-FT,
# each FT model before its backbone; spliceai2 (v2_4model-and-spliceai2/): main + SpliceAI2
# (NPG brown, as in fig1_ism_by_phase) right after SpliceAI. SpliceAI / Pangolin: ensembles (predictions.parquet
# ``model``); AlphaGenome / SpliceTransformer: the lab's own re-scores (csp027 / csp026 + csp030; MaPSy:
# the analysis repo's mapsy_benchmark SpT, csp031 AG); SpliceAI2: the official CLI
# (``_01`` + ``_02``, Illumina's exact-site rule; git-ignored, internal licence). joint
# (csp038, ``JOINT_DIR``): FRESP (= the SpliceAI lncRNA-FT, "SpliceAI-LORIS" in the other sets) vs
# joint-base (label joint(mRNA+lncRNA)) vs SpliceAI, LORIS red #F04B43 / salmon #FCA082 / base
# grey #B3B3B3 (user, figure2_draft.svg, 2026-11-04; was Reds_r(2)[0] / Blues_r(2), which
# lnconly keeps); its own labels / colours, the other sets keep theirs.
# joint-base (csp038): 5 from-scratch SpliceAI-10k seeds trained on mRNA + lncRNA, ensemble =
# member mean. Opt-in only: it is kept out of MODELS / ALL_MODELS, so the default compute
# neither reads its scores nor changes its tables; the compute scripts add it with
# ``--with-jointbase`` (``--outdir`` in JOINT_DIR) and the "joint" panels render into JOINT_DIR.
# lnconly (csp040, ``LNC_DIR``): joint with lncRNA-only (5 from-scratch SpliceAI-10k seeds
# trained on lncRNA only, member mean) in joint-base's place, opt-in the same way
# (``--with-lncbase``; the "lnconly" panels render into LNC_DIR).
JOINTBASE = "jointbase.ens"
JOINT_DIR = HERE.parent / "extended_fig_joint_base"
LNCBASE = "lncbase.ens"
LNC_DIR = HERE.parent / "extended_fig_lncRNA-only"
MRNAFT_DIR = HERE.parent / "extended_fig_mrna_ft"  # --set mrnaft (Extended Data)
SETS: dict[str, dict[str, tuple[str, str, str]]] = {
    "main": {
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E64B35", "-"),
        "spliceai.base.ens": ("SpliceAI", "#4DBBD5", "-"),
        "pangolin.base.ens12": ("Pangolin", "#00A087", "-"),
        "ag.base.S16384": ("AlphaGenome (AG)", "#3C5488", "-"),
        "spt.base": ("SpliceTransformer (SpT)", "#F39B7F", "-"),
    },
    "ft_arms": {
        "spliceai.base.ens": ("SpliceAI base", "#3C5488", "-"),
        "spliceai.mrna.ens": ("SpliceAI mRNA-FT", "#E64B35", "-"),
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#00A087", "-"),
        "pangolin.base.ens12": ("Pangolin base", "#3C5488", "--"),
        "pangolin.mrna.ens12": ("Pangolin mRNA-FT", "#E64B35", "--"),
        "pangolin.lncrna.ens12": ("Pangolin-LORIS", "#00A087", "--"),
    },
    "loris_pangolin": {
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E64B35", "-"),
        "spliceai.base.ens": ("SpliceAI", "#4DBBD5", "-"),
        "pangolin.lncrna.ens12": ("Pangolin-LORIS", "#8491B4", "-"),
        "pangolin.base.ens12": ("Pangolin", "#00A087", "-"),
        "ag.base.S16384": ("AlphaGenome (AG)", "#3C5488", "-"),
        "spt.base": ("SpliceTransformer (SpT)", "#F39B7F", "-"),
    },
    "spliceai2": {
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E64B35", "-"),
        "spliceai.base.ens": ("SpliceAI", "#4DBBD5", "-"),
        "spliceai2.base.ens": ("SpliceAI2", "#7E6148", "-"),
        "pangolin.base.ens12": ("Pangolin", "#00A087", "-"),
        "ag.base.S16384": ("AlphaGenome (AG)", "#3C5488", "-"),
        "spt.base": ("SpliceTransformer (SpT)", "#F39B7F", "-"),
    },
    "joint": {
        "spliceai.base.ens": ("SpliceAI", "#ABD0E6", "-"),
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#3787C0", "-"),
        JOINTBASE: ("joint training\n(mRNA+lncRNA)", "#959595", "-"),
    },
    "lnconly": {
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E32F27", "-"),
        LNCBASE: ("lncRNA-only", "#3787C0", "-"),
        "spliceai.base.ens": ("SpliceAI", "#ABD0E6", "-"),
    },
    # splicebert (supp_splicebert/): FRESP / SpliceAI + SpliceBERT base / lncRNA-FT
    # (mlm-mrna-lncrna-ft), the colours of Fig. 2b's 5-pair dot plot
    # (fig2_opensplice_performance lfa.spliceai* red, lfa.splicebert* orange)
    "splicebert": {
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E31A1C", "-"),
        "spliceai.base.ens": ("SpliceAI", "#FB9A99", "-"),
        "splicebert.base.ens": ("SpliceBERT", "#FDBF6F", "-"),
        "splicebert.lncrna.ens": ("SpliceBERT-LORIS", "#FF7F00", "-"),
    },
    # mrnaft (MRNAFT_DIR): joint with the SpliceAI mRNA-FT ensemble in joint-base's place,
    # SpliceAI -> LORIS -> mRNA-FT, the Blues pair + mid-grey Greys(3)[1] (user, 2026-11-06);
    # all 3 in MODELS, so the default compute tables have them
    "mrnaft": {
        "spliceai.base.ens": ("SpliceAI", "#ABD0E6", "-"),
        "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#3787C0", "-"),
        "spliceai.mrna.ens": ("SpliceAI-mRNA-FT", "#959595", "-"),
    },
}
# --set -> {model id: short name} for the per-panel auPRC tables (a 45 mm cell); a model
# not listed uses its SETS label. The legend labels above define the abbreviations.
TABLE_NAMES: dict[str, dict[str, str]] = {
    "main": {"ag.base.S16384": "AG", "spt.base": "SpT"},
    "ft_arms": {"spliceai.base.ens": "SA base", "spliceai.mrna.ens": "SA mRNA",
                "spliceai.lncrna.ens": "SA-LORIS", "pangolin.base.ens12": "Pg base",
                "pangolin.mrna.ens12": "Pg mRNA", "pangolin.lncrna.ens12": "Pg-LORIS"},
    "loris_pangolin": {"ag.base.S16384": "AG", "spt.base": "SpT"},
    "spliceai2": {"ag.base.S16384": "AG", "spt.base": "SpT"},
    "joint": {JOINTBASE: "joint training"},  # one line in the table
    "lnconly": {},
    "splicebert": {"splicebert.lncrna.ens": "SpliceBERT-LORIS"},
    "mrnaft": {},
}
# every model of SETS but JOINTBASE / LNCBASE (opt-in, see above), computed once
MODELS: tuple[str, ...] = tuple(dict.fromkeys(
    m for models in SETS.values() for m in models if m not in (JOINTBASE, LNCBASE)))
# Extended base vs lncRNA-FT pairs on MFASS / Vex-seq (panel_ft_pairs_*.py ->
# extended_ft_pairs/): backbone -> (base id, lncRNA-FT id), x order = dict order. AG FT =
# csp027 decoder LoCon at 16 kb, SpT FT = csp045 full FT, lr 1e-4 (SNVs: csp045's MPRA
# re-scores; Vex-seq deletions: csp036; until 2026-11-03, backup 8e855e9: csp026 frozen-trunk FT
# spt.frozenFT.lr3e-4). SpliceBERT: base = the 5 shipped GTEx (mRNA) models,
# FT = mlm-mrna-lncrna-ft, those 5 fine-tuned on lncRNA (splicebert_ft/
# csp040.mlm-mrna-lncrna-ft; MFASS: native 900/300 scorer, both arms; Vex-seq / MaPSy: the lab's
# 1024-nt scorer, base = csp037 / that folder's preds_lab; until 2026-10-26, backup 8634c72,
# FT = the 5 csp002 seeds). SpliceAI2 is out: it may not be fine-tuned.
FT_PAIRS: dict[str, tuple[str, str]] = {
    "SpliceAI": ("spliceai.base.ens", "spliceai.lncrna.ens"),
    "Pangolin": ("pangolin.base.ens12", "pangolin.lncrna.ens12"),
    "AlphaGenome": ("ag.base.S16384", "ag.decFT.lr5e-4.S16384"),
    "SpliceBERT": ("splicebert.base.ens", "splicebert.lncrna.ens"),
    "SpliceTransformer": ("spt.base", "spt.fullFT.lr1e-4"),
}
ARM_COLORS: dict[str, str] = {"base": "#3C5488", "lncrna": "#00A087"}  # the NPG arm palette
# extended_ft_pairs bars / MFASS PR / Vex-seq scatter titles: seaborn color_palette("Reds_r", 2),
# v2's CoreSplice / SpliceAI pair (lncRNA-FT dark, base light). The dumbbell keeps ARM_COLORS.
FT_PAIR_COLORS: dict[str, str] = {"base": "#FCA082", "lncrna": "#E32F27"}
# --v2 of the Vex-seq / FAS FT-pair scatters (user, 2026-11-20): points in the arm colour, black
# titles; tab:orange base / tab:blue LORIS (= panel_ft_pairs_pr.PR_COLORS_V2). Same key order.
FT_PAIR_COLORS_V2: dict[str, str] = {"base": "#FF7F0E", "lncrna": "#1F77B4"}
ARM_LABELS: dict[str, str] = {"base": "base", "lncrna": "LORIS (lncRNA-FT)"}
# compute_pr.py / compute_corr.py (MFASS / Vex-seq) and compute_mapsy.py (MaPSy auPRC; csp041)
# models: MODELS + the FT_PAIRS ids not in it. AG FT / SpT FT stay out of SETS / MODELS (the PR
# grids); their MaPSy scores: compute_mapsy.FT_PAIR_MAPSY. compute_corr.py keeps MODELS for
# MaPSy. SpliceBERT is in MODELS (SETS["splicebert"]; MaPSy: compute_mapsy.SPLICEBERT_MAPSY).
ALL_MODELS: tuple[str, ...] = tuple(dict.fromkeys(
    (*MODELS, *(m for pair in FT_PAIRS.values() for m in pair))))
FT_PAIRS_DIR = HERE / "extended_ft_pairs"  # outputs of the panel_ft_pairs_*.py figures
# every axes of those bars / PR / scatter figures (fit_axes): a square of ~0.18 x the 180 mm
# page (+ tick labels ~ 34 mm, 5 per row = the 1 x 5 / 2 x 5 grids at ~ 173 mm); 0.18 x 180 =
# 32.4 mm axes would push those grids to 184-200 mm (2026-10-26; was 27-30 mm, bars 49 x 28)
FT_PAIR_AX_MM = 30.0
# FAS exon-6 FT pairs (csp041): ../fig2_fas_sub-ins-del's compute_fas.py output (run its
# run_all.sh first; exact site for every model since 2026-11-20, the ±50-nt readout retired); FAS id of an FT_PAIRS model where they differ: the Pangolin base is the
# official Pangolin .v2 (the nets Pangolin-LORIS was fine-tuned from) through that folder's
# scorer, pangolin.published.ens there, pangolin.base.ens12 here (2026-11-19, backup 5519e4d;
# was paper.pangolin, the paper's first-release Pangolin column: a different model + rule)
FAS_DIR = HERE.parent / "fig2_fas_sub-ins-del"
FAS_COMPUTE = FAS_DIR / "data" / "compute"
FAS_IDS: dict[str, str] = {"pangolin.base.ens12": "pangolin.published.ens"}


def ft_pairs_frame(colors: dict[str, str] = ARM_COLORS) -> pl.DataFrame:
    """``FT_PAIRS`` as one row per model, in plotting order (backbone, then base / FT).

    Parameters
    ----------
    colors
        arm -> colour of the ``colour`` column (e.g. ``ARM_COLORS``, ``FT_PAIR_COLORS``); any
        key order (the arms follow ``ARM_LABELS``).

    Returns
    -------
    pl.DataFrame
        backbone, k (backbone index = x position), arm (base / lncrna), arm_label, colour,
        model.
    """

    rows = [(backbone, k, arm, ARM_LABELS[arm], colors[arm], model)
            for k, (backbone, pair) in enumerate(FT_PAIRS.items())
            for arm, model in zip(ARM_LABELS, pair)]
    return pl.DataFrame(rows, schema=["backbone", "k", "arm", "arm_label", "colour", "model"],
                        orient="row")

TEXT_COLOR = "#000000"
GUIDE_COLOR = "#9A9A9A"
# Vex-seq scatter: variant class -> (label, marker); colour = region (REGION_COLORS)
CLASS_STYLE: dict[str, tuple[str, str]] = {"snv": ("SNV / MNV", "o"), "del": ("deletion", "^")}
# csp043 full sets (compute_pr.FULL_SETS: every MFASS / Vex-seq variant, regions pooled): the
# pooled panels read these datasets by default (2026-10-31); ``--filtered`` reads the base ones
# (27,642 MFASS SNVs; 2,046 Vex-seq variants) and saves ``<stem>.filtered``. The Vex-seq full
# set adds the 9 insertions (their own marker in the FT-pair scatter)
FULL_DATASETS: dict[str, str] = {"mfass": "mfass_full", "vexseq": "vexseq_full"}
FILTERED_SUFFIX = ".filtered"
FULL_CLASS_STYLE: dict[str, tuple[str, str]] = {**CLASS_STYLE, "ins": ("insertion", "v")}
# Vex-seq pooled class (compute_corr.py) -> panel title
VEXSEQ_POOLED: dict[str, str] = {"snv+del": "Vex-seq SNVs / MNVs + deletions",
                                 "snv+del+ins": "Vex-seq SNVs / MNVs + indels"}
# Vex-seq scatter region colours: Okabe-Ito (colour-blind safe), away from the NPG model hues
REGION_COLORS: dict[str, str] = {"exonic": "#0072B2", "splice_site": "#D55E00",
                                 "intronic": "#CC79A7"}
MM = 1 / 25.4  # inches per mm (Nature sizes panels in mm: 89 single / 180 double column)
PAD_INCHES = 0.02  # save_fig's margin around the tight bbox (or fit_axes' crop)


def set_style() -> None:
    """Apply the shared rcParams at Nature final size (7 pt text, 0.5 pt lines)."""

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.5,
        "lines.linewidth": 0.75,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.edgecolor": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,  # editable TrueType text, not Type 3
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # keep text as text in the SVG
        "mathtext.default": "regular",
    })


# --------------------------------------------------------------------------- #
# CLI helpers
# --------------------------------------------------------------------------- #
def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    figsize: str = "7,5",
    outdir: str | Path = HERE,
    datadir: str | Path = HERE / "data",
) -> None:
    """Register the plotting CLI args mandated by the project guidelines.

    Parameters
    ----------
    parser
        The argument parser to extend.
    figsize
        Default ``"w,h"`` (inches) for this panel.
    outdir
        Default directory for the rendered panel files (figure-folder root).
    datadir
        Default parent directory for per-panel plot-data folders (``data/``).
    """

    parser.add_argument("--figsize", default=figsize,
                        help=f"figure size, 'w,h' inches (default {figsize})")
    parser.add_argument("--title", default=None, help="figure title override")
    parser.add_argument("--xlabel", default=None, help="x-axis label override")
    parser.add_argument("--ylabel", default=None, help="y-axis label override")
    parser.add_argument("--dpi", type=int, default=600, help="raster dpi (default 600)")
    parser.add_argument("--outdir", default=str(outdir), help="output directory for panel files")
    parser.add_argument("--datadir", default=str(datadir), help="parent dir for data/<stem>/")
    parser.add_argument(
        "--formats", default="pdf,svg,png", help="comma-separated output formats"
    )


def parse_figsize(spec: str) -> tuple[float, float]:
    """Parse a ``"w,h"`` string into a ``(width, height)`` float tuple."""

    w, h = (float(x) for x in spec.split(","))
    return w, h


def expand(p: str | Path) -> Path:
    """Expand ``~`` and ``$VARS`` in a path."""

    return Path(os.path.expandvars(os.path.expanduser(str(p))))


def save_fig(
    fig: Figure,
    outdir: str | Path,
    stem: str,
    *,
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 600,
    bbox_inches: str | Bbox = "tight",
) -> list[Path]:
    """Save ``fig`` as ``<outdir>/<stem>.<ext>`` for every requested format.

    Uses ``bbox_inches="tight"`` so legends placed outside the axes are not
    clipped, or a fixed crop in inches (:func:`fit_axes`). Returns the list of
    written paths.
    """

    outdir = expand(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, pad_inches=PAD_INCHES)
        written.append(path)
    return written


def fit_axes(fig: Figure, axes: Sequence[Axes], side_mm: float | tuple[float, float],
             dpi: int = 600, passes: int = 4) -> Bbox:
    """Size every axes in ``axes`` to ``side_mm`` (square, or w x h), growing ``fig`` around them.

    Copied from ``../fig1_1nt3nt_deletions/style.py``; here a box aspect set by ``draw()``
    is released first (the final axes are ``side_mm`` either way). Constrained layout gives
    the axes what the fixed-pt decorations leave, so growing the canvas by ``ncol`` x the
    smallest axes' width deficit (``nrow`` x its height deficit)
    converges in a pass or two; ``ncol`` / ``nrow`` = the most axes sharing one row / column
    (overlapping extents, so across subfigures too). Then the layout engine is switched off
    and every axes is set to exactly ``side_mm``, centred in its slot; insets,
    axes-fraction texts and titles follow their axes. The layout is laid out at ``dpi``:
    Agg hints text at a small dpi (7 pt at 100 dpi measures ~20 % taller), and the frozen
    layout no longer adapts at save time, as constrained layout does.

    Returns the crop for ``save_fig(..., bbox_inches=)``: ``bbox_inches="tight"`` counts an
    axis label as 1 px wide (``Axes.get_tightbbox`` takes axes "for layout only"), so a label
    wider than its 25 mm axes would be clipped at the figure edge.

    Parameters
    ----------
    fig
        The root figure (constrained layout), drawn and with its legends placed.
    axes
        The axes to size (not their insets), in any (sub)figures of ``fig``.
    side_mm
        Width = height of every axes (mm), or its ``(width, height)``.
    dpi
        Layout dpi: the PNG's (the vector formats' unhinted text measures about the same).
    passes
        Maximum canvas resizes.

    Returns
    -------
    Bbox
        The crop (inches): the tight bbox and every axis label, padded by ``PAD_INCHES``.
    """

    fig.dpi = dpi
    for ax in axes:  # a box aspect (square panels) caps w by h: slack beside every axes
        ax.set_box_aspect(None)
    side_w, side_h = side_mm if isinstance(side_mm, tuple) else (side_mm, side_mm)
    side_w, side_h = side_w * MM * fig.dpi, side_h * MM * fig.dpi  # display px
    fig.draw_without_rendering()
    boxes = [ax.bbox.frozen() for ax in axes]
    ncol = max(sum(b.y0 < o.y1 and o.y0 < b.y1 for o in boxes) for b in boxes)
    nrow = max(sum(b.x0 < o.x1 and o.x0 < b.x1 for o in boxes) for b in boxes)
    for i in range(passes + 1):
        if i:
            fig.draw_without_rendering()
        dw = side_w - min(ax.bbox.width for ax in axes)
        dh = side_h - min(ax.bbox.height for ax in axes)
        if max(abs(dw), abs(dh)) < 0.01 * MM * fig.dpi:  # 0.01 mm
            break
        if i == passes:
            LOGGER.warning("fit_axes: not converged after %d passes (%.2f, %.2f mm short)",
                           passes, dw / (MM * fig.dpi), dh / (MM * fig.dpi))
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + ncol * dw / fig.dpi, h + nrow * dh / fig.dpi)
    fig.set_layout_engine("none")
    for ax in axes:
        b = ax.bbox
        cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        box = Bbox.from_bounds(cx - side_w / 2, cy - side_h / 2, side_w, side_h)
        ax.set_position(box.transformed(ax.figure.transSubfigure.inverted()))
    fig.draw_without_rendering()
    size = sorted({(round(ax.bbox.width / (MM * fig.dpi), 2),
                    round(ax.bbox.height / (MM * fig.dpi), 2)) for ax in axes})
    labels = [TransformedBbox(lab.get_window_extent(), fig.dpi_scale_trans.inverted())
              for ax in axes for lab in (ax.xaxis.label, ax.yaxis.label)
              if lab.get_visible() and lab.get_text()]
    crop = Bbox.union([fig.get_tightbbox(), *labels]).padded(PAD_INCHES)
    LOGGER.info("fit_axes: %d axes (%d per row, %d per column) %s mm, canvas %.1f x %.1f mm "
                "after %d passes, saved %.1f x %.1f mm", len(axes), ncol, nrow,
                " | ".join(f"{w:.1f} x {h:.1f}" for w, h in size),
                *(fig.get_size_inches() / MM), i, crop.width / MM, crop.height / MM)
    return crop


def dump_data(data: dict[str, pl.DataFrame], datadir: str | Path) -> Path:
    """Write each table in ``data`` to ``<datadir>/<key>.csv`` (dir created)."""

    datadir = expand(datadir)
    datadir.mkdir(parents=True, exist_ok=True)
    for key, df in data.items():
        df.write_csv(datadir / f"{key}.csv")
    return datadir


def read_data(datadir: str | Path) -> dict[str, pl.DataFrame]:
    """Read every ``<datadir>/<key>.csv`` back into a dict keyed by file stem."""

    datadir = expand(datadir)
    csvs = sorted(datadir.glob("*.csv"))
    if not csvs:
        raise SystemExit(f"no plot-data CSVs in {datadir} (run the panel script first)")
    return {p.stem: pl.read_csv(p) for p in csvs}


def add_panel_label(sf: FigureBase, label: str | None) -> None:
    """Place a bold panel letter (a/b/c...) at the top-left of a (sub)figure."""

    if label:
        sf.text(0.005, 0.995, label, fontsize=8, fontweight="bold",
                va="top", ha="left", color=TEXT_COLOR)
