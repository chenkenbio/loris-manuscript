#!/usr/bin/env python
"""csp052: exact ``opensplice.mpra.partitioned.parquet`` = stored table, GNAO1_e2 rows patched.

The live partition skill changed its deletion rule on 2026-11-05 (deleted-base footprint),
so a full replay relabels 24,414 non-GNAO1_e2 deletions in the ``partition`` column
(build_exact_labels.sh log). Per the csp052 plan we patch only GNAO1_e2: its rows come from
the replay on the fixed table (``--replay``), with ``partition`` recomputed by the rule the
stored table was built with (``../vendor/legacy_partition_a3d3``, which reproduces all
590,104 stored labels; cutoffs = the skill's unchanged ``cutoffs.mpra.json``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

import polars as pl

LOGGER = logging.getLogger("patch_exact_partitioned")
HERE = Path(__file__).resolve().parent
FT = HERE.parent.parent
STORED = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
LEGACY = (HERE.parent  # release copy: bundled snapshot (was <csp049>/vendor/legacy_partition_a3d3)
          / "metrics/partition/legacy_partition_a3d3/scripts/partition_variants.py")
CUTOFFS = (HERE.parent  # release copy: bundled skill copy (was the analysis repo's partition skill)
           / "metrics/partition/loris_partition_variants/cutoffs.mpra.json")
GNAO1 = pl.col("variant_id").str.starts_with("GNAO1_e2_")


def legacy_expr() -> pl.Expr:
    """The stored table's ``partition`` rule (legacy skill, mpra cutoffs)."""
    spec = importlib.util.spec_from_file_location("legacy_partition", LEGACY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cut = json.loads(CUTOFFS.read_text())
    assert cut["mode"] == "mpra" and (cut["a_ex"], cut["a_in"], cut["d_ex"], cut["d_in"]) == (0, 12, 2, 6)
    return mod.partition_expr("dist_to_acceptor", "dist_to_donor", cut, "del_len")


def main() -> None:
    """Write the patched table."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", required=True, help="partition skill output on the fixed table")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    LOGGER.info("CLI: %s", " ".join(sys.argv))
    stored = pl.read_parquet(STORED)
    expr = legacy_expr()
    assert stored.select((expr == pl.col("partition")).all()).item(), "legacy rule != stored"
    replay = pl.read_parquet(args.replay)
    assert replay.columns == stored.columns
    g = replay.filter(GNAO1).with_columns(expr.alias("partition"))
    LOGGER.info("GNAO1_e2: %d rows; partition relabels (stored -> patched):\n%s", g.height,
                stored.filter(GNAO1).select("variant_id", pl.col("partition").alias("old"))
                .join(g.select("variant_id", pl.col("partition").alias("new")), on="variant_id")
                .filter(pl.col("old") != pl.col("new")).group_by("old", "new").len())
    out = pl.concat([stored.filter(~GNAO1), g]).sort("variant_id")
    order = stored.select("variant_id").with_row_index("i")
    out = out.join(order, on="variant_id").sort("i").drop("i")
    assert out.height == stored.height and (out["variant_id"] == stored["variant_id"]).all()
    assert out.filter(~GNAO1).equals(stored.filter(~GNAO1))
    out.write_parquet(args.out)
    LOGGER.info("wrote %s (%d rows; stored row order)", args.out, out.height)


if __name__ == "__main__":
    main()
