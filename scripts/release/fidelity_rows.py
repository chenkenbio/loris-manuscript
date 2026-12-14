#!/usr/bin/env python3
r"""Fidelity rows (schema of ``data/predictions/fidelity.tsv``) for the collect / check steps that are not
benchmark tables: ``collect_accuracy.py``, ``collect_lcl.py``, ``check_compute_accuracy.py``,
``check_compute_lcl.py``.

One row per comparison (ours vs the value the figure drew / the text states); :meth:`Fidelity.write` writes
``<fidelity-dir>/<step>.tsv`` and raises if any gated row is beyond its tolerance.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from release_io import SOURCE_ROOTS, rel_source, reread_equal, write_tsv

LOGGER = logging.getLogger("fidelity")
COLUMNS = ["benchmark", "check", "arm", "column", "action", "metric", "n", "ours", "figure", "abs_diff",
           "tolerance", "gated", "metric_before", "metric_after", "source_csv"]


def source_label(path: Path) -> str:
    """``<repo>/<relative path>`` of a source; paths behind a symlinked folder (the manuscript's
    ``manuscripts/`` folder) are labelled by their unresolved path below the source root."""
    try:
        return rel_source(path)
    except ValueError:
        for name, root in SOURCE_ROOTS.items():
            if Path(path).is_relative_to(root):
                return f"{name}/{Path(path).relative_to(root)}"
        raise


class Fidelity:
    """Collects the comparison rows of one step (``benchmark`` column = the step name)."""

    def __init__(self, step: str) -> None:
        self.step, self.rows = step, []

    def add(self, check: str, arm: str, column: str, metric: str, n: int, ours: float, figure: float,
            tol: float, source: Path | str | None, action: str = "copied", gated: bool = True) -> None:
        """One comparison row (logged; a gated row beyond ``tol`` fails :meth:`write`).

        ``source``: the reference file (a source path, labelled ``<repo>/<path>``) or a ready label (``str``,
        e.g. a deposit file ``data/...``)."""
        d = abs(ours - figure)
        self.rows.append({"benchmark": self.step, "check": check, "arm": arm, "column": column, "action": action,
                          "metric": metric, "n": str(n), "ours": repr(float(ours)), "figure": repr(float(figure)),
                          "abs_diff": repr(float(d)), "tolerance": repr(float(tol)), "gated": str(gated).lower(),
                          "metric_before": None, "metric_after": None,
                          "source_csv": (source if isinstance(source, str) else source_label(source)) if source
                          else "-"})
        LOGGER.info("fidelity %-14s %-22s %-24s %-30s n %9d ours %.9g figure %.9g |d| %.2e%s", check, arm, column,
                    metric, n, ours, figure, d, "" if d <= tol else "  FAIL" if gated else "  (not gated)")

    def write(self, fid_dir: Path) -> pl.DataFrame:
        """Write ``<fid_dir>/<step>.tsv`` (re-read checked); raise if a gated row exceeds its tolerance."""
        df = pl.DataFrame(self.rows, schema={c: pl.String for c in COLUMNS})
        path = fid_dir / f"{self.step}.tsv"
        write_tsv(df, path)
        reread_equal(path, df)
        over = pl.col("abs_diff").cast(pl.Float64) > pl.col("tolerance").cast(pl.Float64)
        bad = df.filter(over & (pl.col("gated") == "true"))
        assert bad.is_empty(), f"fidelity FAIL ({bad.height} rows):\n{bad}"
        summ = (df.filter(pl.col("gated") == "true").with_columns(pl.col("abs_diff").cast(pl.Float64))
                .group_by("check", maintain_order=True).agg(pl.len().alias("rows"),
                                                            pl.col("abs_diff").max().alias("max_abs_diff"))
                .with_columns(pl.col("max_abs_diff").map_elements(lambda v: f"{v:.2e}", return_dtype=pl.String)))
        with pl.Config(tbl_rows=40):
            LOGGER.info("fidelity %s: %d rows PASS; max |d| per check:\n%s", self.step, df.height, summ)
        return df
