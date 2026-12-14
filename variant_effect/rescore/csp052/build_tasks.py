#!/usr/bin/env python3
"""csp052: GPU task list for the OpenSplice exact re-score, from rescore/manifest.tsv.

One task = one Slurm array element = one SMV call:

* SpliceAI base + LORIS (10 members) and Pangolin LORIS (12 members): the members of a family
  set share every argument except --ckpt / --out-tsv (asserted), so they run as one
  multi-checkpoint SMV call (as the stored 39-model runs did), split into ``--num-shards 4``;
  outputs ``<arm>/preds/shards/<member>.<sub>.<i>of4.tsv``.
* AlphaGenome / SpliceTransformer: the manifest rows are already shards (one task each).

Paths are mapped lab0 -> randi (``/data1/Documents/`` -> ``/home/kenchen/Documents/``).
Columns: task, order, group, set, env, n_expected, outs (comma list), args (shell-quoted).
``order`` = queue order (1 SpliceAI, 2 Pangolin LORIS, 3 SpT, 4 AG).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
NSHARD = 4
N_EXPECTED = {"opensplice_snv": 306_343, "opensplice_del": 283_761}
ORDER = {"spliceai": 1, "pangolin": 2, "spt": 3, "ag": 4}
SUB = {"opensplice_snv": "snv", "opensplice_del": "indel"}


def to_randi(s: str) -> str:
    return s.replace("/data1/Documents/", "/home/kenchen/Documents/")


def split_opts(args: str) -> list[tuple[str, list[str]]]:
    tok = shlex.split(args)
    out, cur = [], None
    for t in tok:
        if t.startswith("--"):
            out.append((t, [])); cur = out[-1]
        else:
            cur[1].append(t)
    return out


def join_opts(opts: list[tuple[str, list[str]]]) -> str:
    return shlex.join([x for f, v in opts for x in (f, *v)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=HERE / "manifest.tsv")
    ap.add_argument("--out", type=Path, default=HERE / "tasks.opensplice.tsv")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    m = pl.read_csv(a.manifest, separator="\t", infer_schema_length=0).filter(
        pl.col("set").is_in(list(N_EXPECTED)))
    assert m.height == 76, m.height
    tasks = []
    for (group, ds), g in sorted(m.group_by(["group", "set"]), key=lambda x: x[0]):
        fam = group.split(".")[0]
        if fam in ("spliceai", "pangolin"):
            continue  # handled per family below
        for r in g.sort("member").iter_rows(named=True):
            opts = split_opts(r["new_args"])
            d = dict(opts)
            assert d["--num-shards"] == [str(NSHARD)], r["member"]
            tasks.append({"order": ORDER[fam], "group": group, "set": ds, "env": r["env"],
                          "n_expected": N_EXPECTED[ds] // NSHARD + 1,  # upper bound per shard
                          "outs": to_randi(d["--out-tsv"][0]), "args": to_randi(join_opts(opts))})
    # multi-checkpoint families: spliceai (base + lncrnaFT together), pangolin.lncrnaFT
    for fam, groups in (("spliceai", ("spliceai.base", "spliceai.lncrnaFT")), ("pangolin", ("pangolin.lncrnaFT",))):
        for ds in N_EXPECTED:
            g = m.filter(pl.col("group").is_in(groups) & (pl.col("set") == ds)).sort("group", "member")
            rest, ckpts, names = None, [], []
            for r in g.iter_rows(named=True):
                opts = split_opts(r["new_args"])
                d = dict(opts)
                ckpts += d["--ckpt"]; names.append(r["member"])
                other = [(f, v) for f, v in opts if f not in ("--ckpt", "--out-tsv")]
                assert rest is None or other == rest, f"{fam} {ds}: members disagree on args"
                rest = other
                arm_dir = Path(d["--out-tsv"][0]).parent
            assert "--num-shards" not in dict(rest)
            for i in range(NSHARD):
                outs = [str(arm_dir / "shards" / f"{n}.{SUB[ds]}.{i}of{NSHARD}.tsv") for n in names]
                opts = [("--ckpt", ckpts), ("--out-tsv", outs)] + rest + [
                    ("--num-shards", [str(NSHARD)]), ("--shard-index", [str(i)])]
                tasks.append({"order": ORDER[fam], "group": "+".join(groups), "set": ds, "env": "torch",
                              "n_expected": N_EXPECTED[ds] // NSHARD + 1,
                              "outs": to_randi(",".join(outs)), "args": to_randi(join_opts(opts))})
    df = pl.DataFrame(tasks).sort("order", "group", "set", "outs").with_row_index("task")
    df.write_csv(a.out, separator="\t")
    print(df.group_by("order", "group", "set").len().sort("order", "group", "set"))
    print(f"wrote {a.out}: {df.height} tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
