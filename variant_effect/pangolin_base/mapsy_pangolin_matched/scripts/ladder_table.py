#!/usr/bin/env python3
r"""Protocol-ladder table (model x protocol) of pooled Pearson r from ``eval_mapsy.py`` output.

Writes ``<out-prefix>.tsv`` and ``<out-prefix>.md``: train in vivo / in vitro Pearson r
[95% exon-bootstrap CI] of ``score`` for every model under ``ours`` / ``exact`` /
``paper``, next to the Pangolin paper's reported in vivo values (Zeng & Li 2022).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse

import polars as pl

#: paper in vivo r by handle prefix (the paper scored published SpliceAI, not our FT)
PAPER_VIVO = {"pangolin": "0.61", "spliceai.base": "0.50"}


def main() -> None:
    """CLI entrypoint."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", required=True, help="eval/metrics.tsv")
    p.add_argument("--set", default="train", help="MaPSy set (paper used train)")
    p.add_argument("--out-prefix", required=True)
    args = p.parse_args()

    m = (pl.read_csv(args.metrics, separator="\t")
         .filter((pl.col("set") == args.set) & (pl.col("score_col") == "score")
                 & (pl.col("metric") == "pearson"))
         .with_columns(pl.col("model").str.extract(r"^(.*)\.(\w+)$", 1).alias("handle"),
                       pl.col("model").str.extract(r"\.(\w+)$", 1).alias("protocol")))
    tsv = m.select("handle", "protocol", "assay", "n", "value", "ci_lo", "ci_hi")
    tsv.write_csv(f"{args.out_prefix}.tsv", separator="\t")

    protos = ["ours", "exact", "paper"]
    lines = [f"| model | paper (vivo) | " + " | ".join(f"{a} r: {pr}" for a in ("vivo", "vitro")
                                                     for pr in protos) + " |",
             "|---" * (2 + 2 * len(protos)) + "|"]
    for h in m["handle"].unique(maintain_order=True):
        ref = next((v for k, v in PAPER_VIVO.items() if h.startswith(k)), "—")
        cells = ["{:.3f} [{:.2f}, {:.2f}]".format(*m.filter(
                     (pl.col("handle") == h) & (pl.col("assay") == a) & (pl.col("protocol") == pr))
                     .select("value", "ci_lo", "ci_hi").row(0))
                 for a in ("vivo", "vitro") for pr in protos]
        lines.append(f"| {h} | {ref} | " + " | ".join(cells) + " |")
    n = m.filter(pl.col("assay") == "vivo")["n"][0]
    lines.append(f"\n{args.set}, n(vivo) = {n}; pooled Pearson r of `score` "
                 "[95% CI, exon-clustered bootstrap].")
    with open(f"{args.out_prefix}.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
