#!/usr/bin/env python3
"""Shared style + helpers for the Fig. 2b OpenSplice performance-by-variant-type panels.

Copied from ``archived/extended_fig_opensplice_by_variant/style.py`` (so this folder stays
self-contained); the violin groups are replaced by the bar groups and model sets. Panels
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
import os
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.figure import Figure, FigureBase  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

HERE = Path(__file__).resolve().parent
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # analysis repo root

# MaxEntScan partition (loris_partition_variants, cutoffs.default.json), plotting order.
REGIONS: tuple[str, ...] = ("exonic", "splice_site", "intronic")
REGION_TITLES: dict[str, str] = {
    "exonic": "exonic", "splice_site": "splice site", "intronic": "intronic",
    "snv": "SNVs", "del": "deletions", "all": "SNVs + deletions",  # pooled: variant type
}
# x axis per --panel: (region, group) in plotting order (compute_performance.add_groups).
# snv: all SNVs of each region, plus the coding classes of the exonic region (ANNOVAR
# exonicfunc_refgene; "stop" = stop-gain + stop-loss). del: 1 / 3 / 6 / 21 nt per region.
# pooled (supplementary): all regions pooled, so "region" is the variant type: all SNVs,
# 1 / 3 / 6 / 21 nt deletions, and SNVs + those deletions merged (all 590,104 variants).
# del1_stop (supplementary, v2 only): the exonic 1 nt deletions, all, stop gain and
# stop-free (Fig. 1 --no-stop rule);
# the splice-site stop group (50 deletions in 10 exons) is too small to read. pooled_class
# (supplementary, panel_performance_dots.py): pooled's SNVs and deletions without the merged
# group, + the SNV coding classes of every region (snv's are exonic only). Coding classes
# hold only the SNVs inside the assayed exon: those outside it are never split by class
# (their ANNOVAR class is another RefSeq isoform's, mostly a longer version of the assayed
# exon). region_class (supplementary, panel_performance_dots.py --region): per MaxEntScan
# region, all SNVs and 1 / 3 / 6 / 21 nt deletions; the exonic SNVs also by coding class
# (missense / stop / synonymous), the intronic SNVs one group. The splice-site region has no
# coding classes (user rule, 2026-10-30): its variants jointly, then by nearest junction
# (compute_performance.load_variants ``site``), donor (5′ splice site) SNVs + deletions,
# then acceptor (3′) ones. The dots draw all / donor / acceptor SNVs and the joint deletions
# (REGION_TABLE_ONLY: the deletions by junction, table_dots_tex.py only).
SS_SITES: tuple[str, ...] = ("donor", "acceptor")  # 5′, 3′ splice site, in plotting order
DEL_GROUPS: tuple[str, ...] = ("1nt", "3nt", "6nt", "21nt")
REGION_GROUPS: dict[str, tuple[str, ...]] = {  # region_class groups per region, table order
    "exonic": ("all", "missense", "stop", "synonymous", *DEL_GROUPS),
    "splice_site": ("all", *DEL_GROUPS,
                    *(g for s in SS_SITES for g in (s, *(f"{s}_{d}" for d in DEL_GROUPS)))),
    "intronic": ("all", *DEL_GROUPS),
}
REGION_TABLE_ONLY: tuple[tuple[str, str], ...] = tuple(
    ("splice_site", f"{s}_{d}") for s in SS_SITES for d in DEL_GROUPS)
PANEL_GROUPS: dict[str, tuple[tuple[str, str], ...]] = {
    "snv": (("exonic", "all"), ("exonic", "missense"), ("exonic", "stop"),
            ("exonic", "synonymous"), ("splice_site", "all"), ("intronic", "all")),
    "del": tuple((r, f"{n}nt") for r in REGIONS for n in (1, 3, 6, 21)),
    "pooled": (("snv", "all"), ("del", "1nt"), ("del", "3nt"), ("del", "6nt"),
               ("del", "21nt"), ("all", "all")),
    "del1_stop": tuple(("exonic", g) for g in ("1nt_all", "1nt_stop", "1nt_nostop")),
    "pooled_class": (("snv", "all"), ("snv", "missense"), ("snv", "stop"),
                     ("snv", "synonymous"), ("del", "1nt"), ("del", "3nt"), ("del", "6nt"),
                     ("del", "21nt")),
    "region_class": tuple((r, g) for r in REGIONS for g in REGION_GROUPS[r]),
}
# groups computed into <panel>.metrics.tsv after PANEL_GROUPS but not drawn by the bars
# (panel_performance_gain_dots.py only). del1_stop "1nt_other": every exonic 1 nt deletion
# but the stop gains (= 1nt_nostop + the partial-CDS / ambiguous-phase ones), so stop +
# other = all before the per-exon filter (user 2026-11-11)
EXTRA_GROUPS: dict[str, tuple[tuple[str, str], ...]] = {"del1_stop": (("exonic", "1nt_other"),)}
GROUP_LABELS: dict[str, str] = {
    "all": "all", "missense": "missense", "stop": "stop codon", "synonymous": "synonymous",
    "donor": "5′ splice site", "acceptor": "3′ splice site",
    "1nt": "1 nt", "3nt": "3 nt", "6nt": "6 nt", "21nt": "21 nt",
    "1nt_all": "all", "1nt_stop": "stop-codon\ngain/loss",
    "1nt_nostop": "stop-codon\ngain/loss-free",
}
PANEL_TITLES: dict[str, str] = {"snv": "OpenSplice SNVs", "del": "OpenSplice deletions",
                                "pooled": "OpenSplice, all regions pooled",
                                "del1_stop": "OpenSplice 1 nt deletions, stop-codon gain",
                                "pooled_class": "OpenSplice, all regions pooled",
                                "region_class": "OpenSplice, per region"}

# Hue key -> (legend label, colour). Main: seaborn color_palette("Blues_r", 5), dark ->
# light in the SETS["main"] hue order (CoreSplice darkest); ft_arms: the first 2 colours of
# matplotlib tab20 (base / mRNA-FT) + tab:red (lncRNA-FT); v2 (SETS["spliceai2"]): seaborn
# Blues_r(2) for the SpliceAI pair (CoreSplice, labelled SpliceAI-LORIS, then its base
# SpliceAI), Oranges_r(3) for SpliceAI2 / Pangolin / AlphaGenome, dark -> light (user
# 2026-11-06; was LORIS red #F04B43 / base grey #B3B3B3 + indigo #332288 / blue #4477AA /
# black #000000 2026-11-05, NPG #3C5488 / #00A087 / #8491B4 from figure2_draft.svg
# 2026-11-04, and Reds_r(2) for the pair, Blues_r(3) for the other baselines before that). lncrna_ft / lncrna_ft_spt (``lft.*``): one
# matplotlib / ColorBrewer "Paired" pair per model, base light / lncRNA-FT dark, in plot
# order: Pangolin blue, AlphaGenome green, SpliceBERT red, SpliceTransformer orange (_spt
# only). lncrna_ft_all (``lfa.*``, dot panel): red for SpliceAI (FT = FRESP), the others in
# Paired order without red: Pangolin blue, AlphaGenome green, SpliceBERT orange,
# SpliceTransformer purple. joint (``joint.*``, csp038): mrnaft's Blues pair + mid-grey,
# SpliceAI #ABD0E6 | FRESP #3787C0 | joint-base #959595, in that order (user, 2026-11-06; was
# Blues_r(5) [3] | [2] | [1] earlier that day, joint-base #6CAED6; LORIS red #F04B43 / salmon
# #FCA082 / base grey #B3B3B3, FRESP first, since 2026-11-04, Reds_r(2)[0] / Blues_r(2)
# before), its own labels (FRESP = CoreSplice, joint-base = joint training (mRNA+lncRNA), 2
# lines). lnconly
# (``lnconly.*``, csp040): joint's
# old colours (Reds_r(2)[0] / Blues_r(2)), lncRNA-only in joint-base's place.
HUES: dict[str, tuple[str, str]] = {
    "coresplice": ("SpliceAI-LORIS", "#105BA4"), "spliceai": ("SpliceAI", "#3787C0"),
    "pangolin": ("Pangolin", "#6CAED6"), "alphagenome": ("AlphaGenome", "#ABD0E6"),
    "sptransformer": ("SpliceTransformer", "#D6E6F4"),
    "base": ("base", "#1F77B4"), "mrna": ("mRNA-FT", "#AEC7E8"),
    "lncrna": ("LORIS (lncRNA-FT)", "#D62728"),
    "v2.coresplice": ("SpliceAI-LORIS", "#3787C0"), "v2.spliceai": ("SpliceAI", "#ABD0E6"),
    "v2.spliceai2": ("SpliceAI2", "#D94801"), "v2.pangolin": ("Pangolin", "#FD8E3D"),
    "v2.alphagenome": ("AlphaGenome", "#FDD1A3"),
    # baseline6 (v3): the red pair Reds_r(2) (v2's until 2026-11-04), the other 5 Blues_r(5),
    # dark -> light in plot order (main's 5 values); short labels AG / SpT
    "b6.coresplice": ("SpliceAI-LORIS", "#E32F27"), "b6.spliceai": ("SpliceAI", "#FCA082"),
    "b6.spliceai2": ("SpliceAI2", "#105BA4"), "b6.pangolin": ("Pangolin", "#3787C0"),
    "b6.alphagenome": ("AG", "#6CAED6"), "b6.splicebert": ("SpliceBERT", "#ABD0E6"),
    "b6.sptransformer": ("SpT", "#D6E6F4"),
    "lft.pangolin": ("Pangolin", "#A6CEE3"),
    "lft.pangolin_ft": ("Pangolin-LORIS", "#1F78B4"),
    "lft.alphagenome": ("AlphaGenome (16k)", "#B2DF8A"),
    "lft.alphagenome_ft": ("AlphaGenome-LORIS (16k)", "#33A02C"),
    "lft.sptransformer": ("SpliceTransformer", "#FDBF6F"),
    "lft.sptransformer_ft": ("SpliceTransformer-LORIS", "#FF7F00"),
    "lft.splicebert": ("SpliceBERT", "#FB9A99"),
    "lft.splicebert_ft": ("SpliceBERT-LORIS", "#E31A1C"),
    "lfa.spliceai": ("SpliceAI", "#FB9A99"),
    "lfa.spliceai_ft": ("SpliceAI-LORIS", "#E31A1C"),
    "lfa.pangolin": ("Pangolin", "#A6CEE3"),
    "lfa.pangolin_ft": ("Pangolin-LORIS", "#1F78B4"),
    "lfa.alphagenome": ("AlphaGenome", "#B2DF8A"),
    "lfa.alphagenome_ft": ("AlphaGenome-LORIS", "#33A02C"),
    "lfa.splicebert": ("SpliceBERT", "#FDBF6F"),
    "lfa.splicebert_ft": ("SpliceBERT-LORIS", "#FF7F00"),
    "lfa.sptransformer": ("SpliceTransformer", "#CAB2D6"),
    "lfa.sptransformer_ft": ("SpliceTransformer-LORIS", "#6A3D9A"),
    "joint.fresp": ("SpliceAI-LORIS", "#3787C0"),
    "joint.jointbase": ("joint training\n(mRNA+lncRNA)", "#959595"),
    "joint.spliceai": ("SpliceAI", "#ABD0E6"),
    "lnconly.fresp": ("SpliceAI-LORIS", "#E32F27"),
    "lnconly.lncbase": ("lncRNA-only", "#3787C0"),
    "lnconly.spliceai": ("SpliceAI", "#ABD0E6"),
    # mrnaft (Extended Data, ``MRNAFT_DIR``): joint's Blues pair, SpliceAI-mRNA-FT (the SpliceAI
    # mRNA-FT ensemble) in joint-base's place in mid-grey Greys(3)[1] (user, 2026-11-06)
    "mrnaft.lncrna": ("SpliceAI-LORIS", "#3787C0"),
    "mrnaft.mrna": ("SpliceAI-mRNA-FT", "#959595"),
    "mrnaft.spliceai": ("SpliceAI", "#ABD0E6"),
}
# --set -> rows (one axes each) of (row title, {model id: hue key}); hue order = dict
# order. SpliceAI / Pangolin: ensembles (predictions.parquet ``model``); SpliceTransformer /
# AlphaGenome: OpenSplice's published genome-context scores (compute_performance.PUBLISHED);
# SpliceAI2 (spliceai2 set only): the official CLI scores (compute_performance.SPLICEAI2_TSV).
# lncrna_ft (supplementary, pooled only): base vs lncRNA-FT of Pangolin (ensembles), AlphaGenome
# 16k (csp027 single weights, the lab's scorer) and SpliceBERT (5-model ensembles, the GTEx
# models vs mlm-mrna-lncrna-ft, their lncRNA FT, native 900/300 scorer), the last two from
# compute_performance.LAB_TSV. lncrna_ft_spt: lncrna_ft + SpliceTransformer (csp045
# full FT, single weights, the lab's scorer) last, after SpliceBERT. joint (csp038,
# Extended Data, ``JOINT_DIR``): FRESP (= CoreSplice, the SpliceAI lncRNA-FT ensemble) vs
# joint-base (5 from-scratch SpliceAI-10k seeds trained on mRNA + lncRNA,
# member mean; compute_performance.LAB_TSV) vs SpliceAI. lnconly (csp040, Extended Data,
# ``LNC_DIR``): joint with lncRNA-only (5 from-scratch SpliceAI-10k seeds trained on lncRNA
# only, member mean; compute_performance.LAB_TSV) in joint-base's place. New sets come last,
# so MODELS keeps the earlier models' order.
JOINTBASE = "jointbase.ens"
JOINT_DIR = HERE.parent / "extended_fig_joint_base"
LNCBASE = "lncbase.ens"
LNC_DIR = HERE.parent / "extended_fig_lncRNA-only"
MRNAFT_DIR = HERE.parent / "extended_fig_mrna_ft"  # --set mrnaft (Extended Data)
SETS: dict[str, tuple[tuple[str | None, dict[str, str]], ...]] = {
    "main": ((None, {"spliceai.lncrna.ens": "coresplice", "spliceai.base.ens": "spliceai",
                     "pangolin.base.ens12": "pangolin",
                     "ag.published_genome": "alphagenome",
                     "spt.published_genome": "sptransformer"}),),
    "ft_arms": (("SpliceAI", {"spliceai.base.ens": "base", "spliceai.mrna.ens": "mrna",
                              "spliceai.lncrna.ens": "lncrna"}),
                ("Pangolin", {"pangolin.base.ens12": "base", "pangolin.mrna.ens12": "mrna",
                              "pangolin.lncrna.ens12": "lncrna"})),
    "spliceai2": ((None, {"spliceai.lncrna.ens": "v2.coresplice",
                          "spliceai.base.ens": "v2.spliceai",
                          "spliceai2.base.ens": "v2.spliceai2",
                          "pangolin.base.ens12": "v2.pangolin",
                          "ag.published_genome": "v2.alphagenome"}),),
    "lncrna_ft": ((None, {"pangolin.base.ens12": "lft.pangolin",
                          "pangolin.lncrna.ens12": "lft.pangolin_ft",
                          "ag.base.S16384": "lft.alphagenome",
                          "ag.decFT.lr5e-4.S16384": "lft.alphagenome_ft",
                          "splicebert.base.ens": "lft.splicebert",
                          "splicebert.lncrna.ens": "lft.splicebert_ft"}),),
    "lncrna_ft_spt": ((None, {"pangolin.base.ens12": "lft.pangolin",
                              "pangolin.lncrna.ens12": "lft.pangolin_ft",
                              "ag.base.S16384": "lft.alphagenome",
                              "ag.decFT.lr5e-4.S16384": "lft.alphagenome_ft",
                              "splicebert.base.ens": "lft.splicebert",
                              "splicebert.lncrna.ens": "lft.splicebert_ft",
                              "spt.base": "lft.sptransformer",
                              "spt.fullFT.lr1e-4": "lft.sptransformer_ft"}),),
    # lncrna_ft_all (panel_performance_dots.py only): SpliceAI base vs lncRNA-FT (= FRESP)
    # ensembles first, then the 4 pairs of lncrna_ft_spt; its own lfa.* colours
    "lncrna_ft_all": ((None, {"spliceai.base.ens": "lfa.spliceai",
                              "spliceai.lncrna.ens": "lfa.spliceai_ft",
                              "pangolin.base.ens12": "lfa.pangolin",
                              "pangolin.lncrna.ens12": "lfa.pangolin_ft",
                              "ag.base.S16384": "lfa.alphagenome",
                              "ag.decFT.lr5e-4.S16384": "lfa.alphagenome_ft",
                              "splicebert.base.ens": "lfa.splicebert",
                              "splicebert.lncrna.ens": "lfa.splicebert_ft",
                              "spt.base": "lfa.sptransformer",
                              "spt.fullFT.lr1e-4": "lfa.sptransformer_ft"}),),
    "joint": ((None, {"spliceai.base.ens": "joint.spliceai", "spliceai.lncrna.ens": "joint.fresp",
                      JOINTBASE: "joint.jointbase"}),),
    "lnconly": ((None, {"spliceai.lncrna.ens": "lnconly.fresp", LNCBASE: "lnconly.lncbase",
                        "spliceai.base.ens": "lnconly.spliceai"}),),
    # baseline6 (v3, panel_performance_bars.B6_DIR): FRESP + 6 baselines, SpliceAI,
    # SpliceAI2 (official CLI), Pangolin, AG / SpT (OpenSplice's published scores, as v2 /
    # main), SpliceBERT (base ensemble)
    "baseline6": ((None, {"spliceai.lncrna.ens": "b6.coresplice",
                          "spliceai.base.ens": "b6.spliceai",
                          "spliceai2.base.ens": "b6.spliceai2",
                          "pangolin.base.ens12": "b6.pangolin",
                          "ag.published_genome": "b6.alphagenome",
                          "splicebert.base.ens": "b6.splicebert",
                          "spt.published_genome": "b6.sptransformer"}),),
    # mrnaft (Extended Data, MRNAFT_DIR): joint with the SpliceAI mRNA-FT ensemble in
    # joint-base's place, SpliceAI -> LORIS -> mRNA-FT; all 3 already in MODELS (the default
    # compute tables)
    "mrnaft": ((None, {"spliceai.base.ens": "mrnaft.spliceai",
                       "spliceai.lncrna.ens": "mrnaft.lncrna",
                       "spliceai.mrna.ens": "mrnaft.mrna"}),),
}
# every model of SETS but JOINTBASE / LNCBASE, computed once. JOINTBASE is opt-in
# (compute_performance.py --with-jointbase, outdir in JOINT_DIR), LNCBASE too
# (--with-lncbase, outdir in LNC_DIR), so the default compute neither reads their scores nor
# changes its tables
MODELS: tuple[str, ...] = tuple(dict.fromkeys(
    m for rows in SETS.values() for _, hues in rows for m in hues
    if m not in (JOINTBASE, LNCBASE)))
METRIC_LABELS: dict[str, str] = {  # compute_group_metrics.METRICS
    "median_exon_spearman": "median per-exon Spearman $\\rho$",
    "pooled_spearman": "pooled Spearman $\\rho$",
    "auprc": "auPRC (SDV: $\\Delta\\Psi \\leq -50$)",
}
GROUP_W_MM: dict[str, float] = {"snv": 12, "del": 9, "pooled": 14,  # axes width per x group
                                "del1_stop": 24,  # Fig. 2e: FIG2_FIGSIZE_MM instead
                                "pooled_class": 14, "region_class": 9}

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
    bbox_inches: str | Bbox = "tight",
) -> list[Path]:
    """Save ``fig`` as ``<outdir>/<stem>.<ext>`` for every requested format.

    Uses ``bbox_inches="tight"`` so legends placed outside the axes are not
    clipped, or a fixed crop in inches (``panel_del1v3_ecdf.fit_axes``).
    Returns the list of written paths.
    """

    outdir = expand(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, pad_inches=0.02)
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
