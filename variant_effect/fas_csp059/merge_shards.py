#!/usr/bin/env python3
"""csp059: merge the OpenSplice shard outputs into one file per member.

``scores/<set>/preds/shards/<family>.s<i>of<n>/<member>.tsv`` (``build_tasks.py``) ->
``scores/<set>/preds/<member>.tsv``, the shards concatenated in shard order. Checks: every
shard of a member present, the merged keys unique and equal to the set's rows
(``build_tasks.table_rows``), the columns identical across shards. Never overwrites a merged
file (an existing one must equal the new merge, else exit 1).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shlex
import sys
import time
from collections import defaultdict
from pathlib import Path

import polars as pl

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W))
from build_tasks import SETS, table_rows  # noqa: E402

LOGGER = logging.getLogger("merge_shards")
SHARD = re.compile(r"^(?P<family>.+)\.s(?P<i>\d+)of(?P<n>\d+)$")


def merge_set(ds: str) -> int:
    """Merge every member of ``ds``; returns the number of merged members."""

    shard_root = W / "scores" / ds / "preds" / "shards"
    groups: dict[tuple[str, int], dict[int, Path]] = defaultdict(dict)
    for d in sorted(shard_root.iterdir()):
        if d.name == "logs":   # scorer logs, not a shard
            continue
        m = SHARD.match(d.name)
        assert m, d
        for f in d.glob("*.tsv"):
            groups[(f.name, int(m["n"]))][int(m["i"])] = f
    key = SETS[ds][2]
    want = set(table_rows(ds)[key].cast(pl.String))
    n_done = 0
    for (name, n), parts in sorted(groups.items()):
        assert sorted(parts) == list(range(n)), f"{ds} {name}: shards {sorted(parts)} of {n}"
        frames = [pl.read_csv(parts[i], separator="\t", infer_schema_length=0) for i in range(n)]
        assert len({tuple(f.columns) for f in frames}) == 1, f"{ds} {name}: columns differ"
        df = pl.concat(frames)
        k = df.columns[0]
        assert df[k].is_unique().all() and set(df[k]) == want, f"{ds} {name}: keys != the set"
        out = W / "scores" / ds / "preds" / name
        if out.exists():
            old = pl.read_csv(out, separator="\t", infer_schema_length=0)
            assert old.equals(df), f"{out} exists and differs from the new merge"
            LOGGER.info("%s %s: merged file exists, identical", ds, name)
        else:
            df.write_csv(out, separator="\t")   # all-string read: values written back verbatim
            LOGGER.info("%s %s: %d shards -> %s (%d rows)", ds, name, n, out, df.height)
        n_done += 1
    return n_done


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=["opensplice_snv", "opensplice_del"])
    args = parser.parse_args()
    log = W / "logs" / f"merge_shards.{time.strftime('%Y%m%d_%H%M%S')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    for ds in args.sets:
        LOGGER.info("%s: %d members merged", ds, merge_set(ds))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
