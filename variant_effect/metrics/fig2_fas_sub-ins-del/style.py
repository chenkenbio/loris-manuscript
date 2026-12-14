#!/usr/bin/env python3
"""Shared style + helpers for the Fig. 2 FAS exon-6 substitution / insertion / deletion panels.

Copied from ``fig2_mfass_vexseq_mapsy/style.py`` (so this folder stays self-contained);
the MPRA region / PR-row constants are replaced by the FAS library's classes and model set.
Panels follow the manuscript figure contract (see the manuscript-root ``CLAUDE.md``):

* ``load(...) -> dict[str, pl.DataFrame]`` reads plot-ready data and returns one
  tidy table per sub-plot.
* ``draw(subfig, data, ...)`` renders onto a ``Figure`` **or** ``SubFigure``.
* ``main()`` dumps the drawn tables into ``data/<stem>/`` via :func:`dump_data`;
  a composite can re-read them with :func:`read_data`.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.figure import Figure, FigureBase  # noqa: E402

HERE = Path(__file__).resolve().parent
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # analysis repo root
FT_ROOT = ANALYSIS / "analysis" / "spliceai-pangolin_FT"
# FAS exon-6 library (Baeza-Centurion et al. 2025, Fig. 5A): 7,918 names with minigene PSI,
# genome-anchored VCF alleles, and the paper's own SpliceAI / Pangolin scores (Source Data)
TABLE = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice-data/data/DANGO/fas_indel.GRCh38.tsv"))

CLASSES: tuple[str, ...] = ("substitution", "deletion", "insertion", "all")
CLASS_ABBR: dict[str, str] = {"substitution": "Sub", "deletion": "Del", "insertion": "Ins",
                              "all": "All"}
# insertions light grey, deletions tab:blue, substitutions near-black; otherwise the
# paper's Fig. 5A palette (its deletions are orange)
CLASS_COLOR: dict[str, str] = {"insertion": "#C8C8C8", "deletion": "#1F77B4",
                               "substitution": "#262626"}

# {model id: (label, colour)}; plotting / table order = dict order. Every model is scored at the
# exact annotated sites since 2026-11-20 (compute_fas.py, csp059 member files; ensemble =
# member-mean REF / ALT per site, Σ (ALT − REF)); the paper's ±50-nt rule and its Source Data
# scores (paper.*) are retired (archived/pm50_readout/). spliceai.base.ens = SpliceAI 1.3.1,
# pangolin.published.ens = official Pangolin .v2, the nets Pangolin-LORIS was fine-tuned from.
# splicebert.* = SpliceBERT mlm-mrna-ft (base) / mlm-mrna-lncrna-ft (lncRNA-FT), 5 seeds each
# (lab scorer, 1,024 nt); colours = fig2_opensplice_performance's lfa.splicebert /
# lfa.splicebert_ft (Fig. 2b 5-pair dot plot) orange pair, not lft's red pair, which would sit
# next to SpliceAI-LORIS's red.
MODELS: dict[str, tuple[str, str]] = {
    "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E64B35"),
    "spliceai.base.ens": ("SpliceAI", "#4DBBD5"),
    "pangolin.published.ens": ("Pangolin", "#00A087"),
    "pangolin.lncrna.ls0.05.ens": ("Pangolin-LORIS (LS)", "#8491B4"),
    "splicebert.base.ens": ("SpliceBERT", "#FDBF6F"),
    "splicebert.lncrna.ens": ("SpliceBERT-LORIS", "#FF7F00"),
}
LABELS: dict[str, str] = {m: lab for m, (lab, _) in MODELS.items()}

TEXT_COLOR = "#000000"
GUIDE_COLOR = "#9A9A9A"
MM = 1 / 25.4  # inches per mm (Nature sizes panels in mm: 89 single / 180 double column)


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
) -> list[Path]:
    """Save ``fig`` as ``<outdir>/<stem>.<ext>`` for every requested format.

    Uses ``bbox_inches="tight"`` so legends placed outside the axes are not
    clipped. Returns the list of written paths.
    """

    outdir = expand(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        written.append(path)
    return written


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
