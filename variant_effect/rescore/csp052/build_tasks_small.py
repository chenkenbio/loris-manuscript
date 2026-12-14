#!/usr/bin/env python3
"""csp052: GPU task list for the small-set exact re-score (MFASS, MFASS g37, Vex-seq snv/del/g2,
MaPSy), from rescore/manifest.tsv.

One task (Slurm array element) = one (set, group) bundle; csp052.small.sbatch runs the bundle's
member rows one after another, each with its own logged CLI (``new_args``: the stored ±3 run's
CLI with --site-halfwidth 0 and --out-tsv under $W/scores/<set>/exact/). Bundling keeps the
number of queued jobs low (38 instead of 140) on a busy partition.

Path fixes, randi side:
* ``/data1/Documents/`` -> ``/home/kenchen/Documents/``.
* The csp030 Vex-seq inputs (base AG / SpT vexseq_del rows) no longer exist on any host; their
  copies in ``$M/fig2_mfass_vexseq_mapsy/data/scores/vexseq_del/inputs/`` are md5-identical
  to the csp036 inputs (3dcc8686... deletions, 6e806e11... snv50), so these rows read the csp036
  files.

Output: ``tasks.small.tsv`` with columns task, set, group, member, env, cwd, n_expected, out,
scorer, args. Bundles are ordered by expected cost (MFASS AG first).

Release copy: ``scorer`` = the repository copy of the logged scorer, repo-relative
(``RELEASE_SCORER``; ``csp052.small.sbatch`` resolves it against the repository root).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
CSP030 = "/cisplice-manuscript/csp030.vexseq_del_ag_spt/inputs/"
CSP036 = "/cisplice-manuscript/csp036.vexseq_del_ft/inputs/"
COST = {"ag": 0, "spt": 1, "pangolin": 2, "splicebert": 3}   # within a set
_H = "/home/kenchen/Documents/cisplice"
#: release copy: logged scorer (randi path) -> its repository copy
RELEASE_SCORER = {
    f"{_H}/cisplice/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py":
        "variant_effect/scorer/score_mpra_variants.py",
    f"{_H}/cisplice/analysis/spliceai-pangolin_FT/performance-by-variant-type/../../../.claude/skills/"
    "cisplice_spliceai_series/scripts/score_variants.py":
        "variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py",
    f"{_H}/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/lab/score_mpra_variants.py":
        "variant_effect/splicebert/score_mpra_variants.py",
    f"{_H}/cisplice/analysis/splicebert_ft/pipeline/score_mpra_variants.py":
        "variant_effect/splicebert/score_mpra_variants.py",
    f"{_H}/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py":
        "variant_effect/scorer/score_mpra_insertions.py",
    "/ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice-manuscript/csp043.full_set/"
    "score_mpra_insertions.py": "variant_effect/scorer/score_mpra_insertions.py",
}
SET_COST = {"mfass": 0, "mapsy": 1, "vexseq_snv": 2, "vexseq_g2": 3, "vexseq_del": 4, "mfass_g37": 5}


def to_randi(s: str) -> str:
    return s.replace("/data1/Documents/", "/home/kenchen/Documents/").replace(CSP030, CSP036)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=HERE / "manifest.tsv")
    ap.add_argument("--out", type=Path, default=HERE / "tasks.small.tsv")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    m = pl.read_csv(a.manifest, separator="\t", infer_schema_length=0).filter(
        ~pl.col("set").is_in(["opensplice_snv", "opensplice_del"]))
    assert m.height == 140, m.height
    assert m["new_out"].n_unique() == m.height, "duplicate outputs"
    bundles = sorted(m.select("set", "group").unique().rows(),
                     key=lambda x: (COST[x[1].split(".")[0]], SET_COST[x[0]], x[1]))
    bid = {b: i for i, b in enumerate(bundles)}
    rows = []
    for r in m.sort("set", "group", "member").iter_rows(named=True):
        rows.append({"task": bid[(r["set"], r["group"])], "set": r["set"], "group": r["group"],
                     "member": r["member"], "env": r["env"],
                     "cwd": to_randi(r["cwd"]) if r["cwd"] not in (None, "-") else "-",
                     "n_expected": int(r["stored_rows"]), "out": to_randi(r["new_out"]),
                     "scorer": RELEASE_SCORER[to_randi(r["scorer"])], "args": to_randi(r["new_args"])})
    df = pl.DataFrame(rows).sort("task", "member")
    df.write_csv(a.out, separator="\t")
    print(df.group_by("task", "set", "group").agg(pl.len(), pl.col("n_expected").first()).sort("task"))
    print(f"wrote {a.out}: {df.height} rows in {len(bundles)} tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
