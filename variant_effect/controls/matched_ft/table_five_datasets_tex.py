#!/usr/bin/env python3
"""csp060 rigorous test: one arm set on the 5 MPRA benchmarks, as a LaTeX table.

Rows = the set's arms (``arm_sets.SETS`` order and labels), columns = OpenSplice, Vex-seq,
FAS exon 6 (ρ_all), MaPSy, MFASS (AP); header rows benchmark | metric | n. Values at 4 decimals,
the best per benchmark (raw values; ties at 4 decimals printed to the decimal that separates
them, ``supp_tables_xlsx.rank`` of the manuscript, inlined below as :func:`rank`) in bold.

Input (``--tables-dir``): ``five_datasets.tsv`` (dataset, metric, model, value, n), the n per
benchmark asserted (release: written by ``compute_controls.py``). Writes ``<out>/five_datasets.<set>.tex`` (booktabs ``table`` for
``\\input``; no Excel sheet spec) and ``<out>/data/<stem>/table.csv`` (raw values, wide) + a
timestamped run log there.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in the read-only manuscript folders
ROOT = Path(__file__).resolve().parents[3]  # release: the repository root
RUNS = ROOT / "runs/matched_ft"  # release: compute_controls.py's default output
sys.path.insert(0, str(ROOT / "finetune/control_matched_ft/rigorous_test"))  # release: arm_sets copy
import arm_sets  # noqa: E402

import polars as pl  # noqa: E402

LOGGER = logging.getLogger("table_five_datasets_tex")
STEM = "five_datasets"
DECIMALS = 4
RHO = r"$\rho_{\text{all}}$"
# five_datasets.tsv dataset -> (column title, tsv metric, tex metric, n)
DATASETS: dict[str, tuple[str, str, str, int]] = {
    "OpenSplice": ("OpenSplice", "rho_all", RHO, 590_104),
    "Vex-seq": ("Vex-seq", "rho_all", RHO, 2_055),
    "FAS": ("FAS exon 6", "rho_all", RHO, 7_918),
    "MaPSy": ("MaPSy", "AP", "AP", 4_951),
    "MFASS": ("MFASS", "AP", "AP", 27_733),
}
# metric / dataset phrases from Supplementary Table 1 (table_ft_pairs_heatmap_tex.CAPTION)
CAPTION = (
    r"Performance of SpliceAI, three control training recipes and SpliceAI-LORIS on five "
    r"splicing MPRA benchmarks. mRNA-FT (control) and lncRNA-FT (control): SpliceAI fine-tuned "
    r"on GTEx mRNA genes or GENCODE lncRNA genes from chromosomes SpliceAI did not train on "
    r"(chr3, 5, 7 and 9), with matched window counts (47,465 and 46,369). joint-train "
    r"(control): SpliceAI-10k trained from scratch on mRNA and lncRNA genes together. Each "
    r"model is a five-member ensemble scored at the exact splice site. OpenSplice: "
    r"$\rho_{\text{all}}$, the pooled Spearman's $\rho$ between the predicted $\Delta$ and the "
    r"measured $\Delta\Psi$ over all 590,104 variants (SNVs and 1, 3, 6 and 21~nt deletions, "
    r"599 exons). Vex-seq: $\rho_{\text{all}}$ versus the measured $\Delta\Psi$ over all 2,055 "
    r"variants. FAS exon 6: $\rho_{\text{all}}$ between the predicted $\Delta$ and the measured "
    r"PSI over all 7,918 variants (substitutions, insertions and deletions). MaPSy: average "
    r"precision (AP) for the 440 consistent exonic splicing mutations (ESMs) among the 4,951 "
    r"CAGI5 training SNVs. MFASS: AP for the 1,050 splice-disrupting variants (SDVs; "
    r"$\Delta\Psi \le -50$~pp) among 27,733 SNVs. The best model per benchmark is in bold."
)
TIE_NOTE = " Values tied at four decimals are shown to the decimal that separates them."
MAX_DECIMALS = 6  # supp_tables_xlsx.MAX_DECIMALS: a tie still there is an error


def rank(values: list[float], decimals: int, *, label: str | None = None,
         names: list[str] | None = None) -> tuple[list[bool], list[int]]:
    """``supp_tables_xlsx.rank`` (inlined for the release): the best of ``values`` (higher is
    better) on the raw values, and the decimals to print (the values tied with the best at
    ``decimals`` decimals, and the best, at the fewest decimals that separate them)."""
    vals = [float(v) for v in values]
    best = max(range(len(vals)), key=vals.__getitem__)

    def tied(i: int, d: int) -> bool:
        return f"{vals[i]:.{d}f}" == f"{vals[best]:.{d}f}"

    ties = [i for i in range(len(vals)) if i != best and tied(i, decimals)]
    n_decimals = [decimals] * len(vals)
    if ties:
        d = decimals
        while any(tied(i, d) for i in ties):
            assert d < MAX_DECIMALS, f"{label}: tie at {MAX_DECIMALS} decimals: {vals}"
            d += 1
        for i in (best, *ties):
            n_decimals[i] = d
        if label is not None:
            name = list(names) if names is not None else [str(i) for i in range(len(vals))]
            LOGGER.info("tie at %d decimals, %s: best %s %.6f vs %s -> %d decimals", decimals,
                        label, name[best], vals[best],
                        ", ".join(f"{name[i]} {vals[i]:.6f}" for i in ties), d)
    return [i == best for i in range(len(vals))], n_decimals


def load(tables: Path, models: list[str]) -> dict[tuple[str, str], float]:
    """The set's (model, dataset) values from ``five_datasets.tsv``, checked."""
    df = (pl.read_csv(tables / "five_datasets.tsv", separator="\t")
          .filter(pl.col("model").is_in(models)))
    assert df.height == len(models) * len(DATASETS), df.height
    assert df.select("dataset", "model").is_unique().all()
    assert df["dataset"].unique(maintain_order=True).to_list() == list(DATASETS)
    for d, metric, n in df.select("dataset", "metric", "n").unique().iter_rows():
        assert (metric, n) == DATASETS[d][1::2], (d, metric, n)
    return {(m, d): v for d, m, v in df.select("dataset", "model", "value").iter_rows()}


def to_latex(cell: dict[tuple[str, str], float], arms: list[tuple[str, str]],
             source: str) -> str:
    """The ``table`` environment: one row per arm ``(model, label)``, best per column bold."""
    fmt: dict[tuple[str, str], str] = {}
    tie = False
    for d in DATASETS:
        vals = [cell[(m, d)] for m, _ in arms]
        top, dec = rank(vals, DECIMALS, label=d, names=[lab for _, lab in arms])
        tie |= max(dec) > DECIMALS
        for (m, lab), v, b, n in zip(arms, vals, top, dec):
            fmt[(m, d)] = rf"\textbf{{{v:.{n}f}}}" if b else f"{v:.{n}f}"
            if b:
                LOGGER.info("best %s: %s %.6f", d, lab, v)
    head = [[t for t, *_ in DATASETS.values()], [x for _, _, x, _ in DATASETS.values()],
            [f"$n$ = {n:,}" for *_, n in DATASETS.values()]]
    lines = [
        f"% generated by {Path(__file__).resolve().relative_to(ROOT)} "
        f"from {source}; edit the script, not this file",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + CAPTION + (TIE_NOTE if tie else "") + "}",
        r"\label{tab:training-arms-five-datasets}",
        rf"\begin{{tabular}}{{@{{}}l*{{{len(DATASETS)}}}{{c}}@{{}}}}",
        r"\toprule",
        *(" & ".join([first, *h]) + r" \\" for first, h in zip(["", "", "Model"], head)),
        r"\midrule",
        *(" & ".join([lab, *(fmt[(m, d)] for d in DATASETS)]) + r" \\" for m, lab in arms),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point: load -> to_latex -> write the tex and the wide csv."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, choices=list(arm_sets.SETS), dest="arm_set",
                        help="arm set (rows, labels)")
    parser.add_argument("--tables-dir", default=str(RUNS),
                        help=f"input tables ({RUNS})")
    parser.add_argument("--out-dir", default=str(RUNS),
                        help=f"tex here, table.csv + log in <out-dir>/data/<stem>/ "
                             f"({RUNS})")
    args = parser.parse_args()
    t0 = time.time()
    stem = f"{STEM}.{args.arm_set}"
    tables, datadir = arm_sets.setup(args, stem, LOGGER)
    arms = [(m, lab) for m, _, lab, _ in arm_sets.SETS[args.arm_set]]

    cell = load(tables, [m for m, _ in arms])
    tsv = tables / "five_datasets.tsv"
    LOGGER.info("read %s (%d values)", tsv, len(cell))
    out = datadir.parent.parent / f"{stem}.tex"
    out.write_text(to_latex(cell, arms, os.path.relpath(tsv, ROOT)))
    LOGGER.info("wrote %s", out)
    wide = pl.DataFrame([{"model": m, "label": lab, **{d: cell[(m, d)] for d in DATASETS}}
                         for m, lab in arms])
    wide.write_csv(datadir / "table.csv")
    LOGGER.info("wrote %s", datadir / "table.csv")
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
