"""Arm sets of the csp060 rigorous-test figures (``panel_bias_perf_bars.py``,
``panel_datasets_dots.py``) and the shared bits of their CLIs.

``SETS``: set -> arms left to right, ``(model id, key, legend label, colour)``; one line per
arm (e.g. LORIS into ``v2_mrna_vs_lnc``: copy the ``spliceai.lncrna.ens`` line of
``v1_replace_mrnaft``, with a colour of its own). ``original`` = the manuscript's
``extended_fig_training_arms`` arms (keys / labels / colours of its ``panel_bias_bars_arms.MODELS``);
it is the code-path check and is never rendered into ``figures/``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import socket
import sys
import time
from pathlib import Path

import polars as pl

R = Path(__file__).resolve().parents[1]  # rigorous_test/
TABLES = R / "tables"
FIGURES = R / "figures"
ORIGINAL = "original"
SETS: dict[str, list[tuple[str, str, str, str]]] = {
    ORIGINAL: [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#D94801"),
        ("spliceai.mrna.ens", "mrnaft", "SpliceAI(mRNA-FT)", "#FD8E3D"),
        ("jointbase.ens", "joint", "joint training (mRNA+lncRNA)", "#FDD1A3"),
        ("spliceai.lncrna.ens", "loris", "SpliceAI-LORIS", "#3787C0"),
    ],
    "v1_replace_mrnaft": [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#D94801"),
        ("spliceai.novmrnaFT.ens", "novmrnaft", "SpliceAI(novel mRNA-FT)", "#FD8E3D"),
        ("jointbase.ens", "joint", "joint training (mRNA+lncRNA)", "#FDD1A3"),
        ("spliceai.lncrna.ens", "loris", "SpliceAI-LORIS", "#3787C0"),
    ],
    "v2_mrna_vs_lnc": [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#D94801"),
        ("spliceai.novmrnaFT.ens", "novmrnaft", "SpliceAI(novel mRNA-FT)", "#FD8E3D"),
        ("spliceai.novlncFT.ens", "novlncft", "SpliceAI(novel lncRNA-FT)", "#3787C0"),
    ],
    # oranges = seaborn Oranges_r(4), as the manuscript's Oranges_r(3); LORIS = Blues(2)[1]
    "v3_controls": [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#C54102"),
        ("spliceai.novmrnaFT.ens", "novmrnaft", "mRNA control", "#F3701B"),
        ("spliceai.novlncFT.ens", "novlncft", "lncRNA control", "#FDA762"),
        ("jointbase.ens", "joint", "joint control", "#FDD9B4"),
        ("spliceai.lncrna.ens", "loris", "SpliceAI-LORIS", "#3787C0"),
    ],
    # orange -> blue: Oranges_r(4)[:3], then Blues(4)[1] (L* 77 = joint's 76) and Blues(2)[1]
    "v4_controls": [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#C54102"),
        ("spliceai.novmrnaFT.ens", "novmrnaft", "mRNA control", "#F3701B"),
        ("jointbase.ens", "joint", "joint control", "#FDA762"),
        ("spliceai.novlncFT.ens", "novlncft", "lncRNA control", "#94C4DF"),
        ("spliceai.lncrna.ens", "loris", "SpliceAI-LORIS", "#3787C0"),
    ],
    # = v4_controls, recipe labels
    "v5_matched": [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#C54102"),
        ("spliceai.novmrnaFT.ens", "novmrnaft", "mRNA-FT (matched)", "#F3701B"),
        ("jointbase.ens", "joint", "joint mRNA+lncRNA", "#FDA762"),
        ("spliceai.novlncFT.ens", "novlncft", "lncRNA-FT (matched)", "#94C4DF"),
        ("spliceai.lncrna.ens", "loris", "SpliceAI-LORIS", "#3787C0"),
    ],
    # = v4_controls, "<recipe> (control)" labels
    "v6_controls": [
        ("spliceai.base.ens", "spliceai", "SpliceAI", "#C54102"),
        ("spliceai.novmrnaFT.ens", "novmrnaft", "mRNA-FT (control)", "#F3701B"),
        ("jointbase.ens", "joint", "joint-train (control)", "#FDA762"),
        ("spliceai.novlncFT.ens", "novlncft", "lncRNA-FT (control)", "#94C4DF"),
        ("spliceai.lncrna.ens", "loris", "SpliceAI-LORIS", "#3787C0"),
    ],
}
# bar-figure legend in 2 rows: set -> arms in the first row (v6: oranges | blues, user);
# sets not listed keep the 2-column legend
LEGEND_ROW1: dict[str, int] = {"v6_controls": 3}


def arms_table(name: str) -> pl.DataFrame:
    """The arms of set ``name``: model, key, k (position, left to right), label, color."""
    return pl.DataFrame([(m, key, k, lab, c) for k, (m, key, lab, c) in enumerate(SETS[name])],
                        schema=["model", "key", "k", "label", "color"], orient="row")


def add_args(parser: argparse.ArgumentParser, figsize: str) -> None:
    """``--set``, ``--tables-dir``, ``--out-dir`` and the plotting args of the global rules."""
    parser.add_argument("--set", required=True, choices=list(SETS), dest="arm_set",
                        help=f"arm set ({ORIGINAL!r} = the manuscript's, a check: needs a "
                             "scratch --out-dir)")
    parser.add_argument("--tables-dir", default=str(TABLES), help=f"input tables ({TABLES})")
    parser.add_argument("--out-dir", default=str(FIGURES),
                        help=f"figures here, plot data + log in <out-dir>/data/<stem>/ ({FIGURES})")
    parser.add_argument("--figsize", default=figsize, help=f"canvas 'w,h' inches ({figsize}; "
                        "the save crops it tight)")
    parser.add_argument("--title", default=None, help="figure title (default: none)")
    parser.add_argument("--xlabel", default=None, help="x label override")
    parser.add_argument("--ylabel", default=None, help="y label override")
    parser.add_argument("--dpi", type=int, default=600, help="raster dpi (default 600)")
    parser.add_argument("--formats", default="pdf,svg,png", help="comma-separated formats")


def setup(args: argparse.Namespace, stem: str, logger: logging.Logger) -> tuple[Path, Path]:
    """Refuse ``original`` into ``figures/``, start the run log in ``<out>/data/<stem>/``.

    Returns
    -------
    tuple of Path
        Expanded tables dir and the plot-data dir.
    """
    out = Path(os.path.expandvars(os.path.expanduser(args.out_dir))).resolve()
    if args.arm_set == ORIGINAL and out == FIGURES.resolve():
        raise SystemExit(f"--set {ORIGINAL} is the manuscript check: pass a scratch --out-dir")
    datadir = out / "data" / stem
    datadir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(datadir / f"{stem}.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logger.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    logger.info("cwd: %s  host: %s", os.getcwd(), socket.gethostname())
    tables = Path(os.path.expandvars(os.path.expanduser(args.tables_dir)))
    logger.info("set %s: %s", args.arm_set, [m for m, *_ in SETS[args.arm_set]])
    logger.info("tables: %s", tables)
    return tables, datadir
