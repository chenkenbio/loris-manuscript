#!/usr/bin/env python3
"""COMPUTE (extract of ``fig1_shuffling_test/panel_shuffle_codon_pwm.py``): pooled codon-position PWM.

Sequence only (no model scores). Every base of the plain margin-3 exon span (591 mRNA exons, 10
replicates per k; the ``span mod k`` leftover held in place) is pooled by codon position (1 / 2 / 3
on the CDS grid): ``F`` = the base's frequency at that codon position, ``F_span`` = its frequency
over the whole span (the same for every k and row, asserted), ``log2_ratio = log2(F / F_span)``
(ED Fig. 2a). Rows: ``stop-free`` (the saved stop-codon-free orders, the shuffling test) and
``unconstrained`` (plain seeded shuffles that may gain in-frame stops); k = 0 = the reference span.
k in {3, 6, 9} keeps every base at its codon position (counts = 10 x the reference span, asserted).

Reads ``<src>/codon_pwm[.unconstrained].k<K>.tsv`` (``compute_shuffle_codon_pwm.py``). ``load`` is
the figure's; the logo drawing is not copied. Writes ``<outdir>/pwm.csv`` (the figure's
``data/shuffle_codon_pwm.p3nt/pwm.csv``); ``--stop-free-only``: the stop-free rows only (the
figure's ``data/shuffle_codon_pwm_stopfree.p3nt/pwm.csv``, ED Fig. 2a).

Usage: ``python codon_pwm_table.py --src <codon_pwm dir> --outdir <dir> [--stop-free-only]``

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shuffle_data import OUT, dump_data  # noqa: E402  (release copy: style.dump_data)

K_FRAME = (3, 6, 9)  # panel_k_ladder.K_FRAME
LOGGER = logging.getLogger("panel_shuffle_codon_pwm")
SRC = OUT / "codon_pwm"  # compute_shuffle_codon_pwm.py outputs
KS = tuple(range(10))  # 0 = no shuffle (reference span), 1-9 = block size
N_REP = 10  # csh017 replicates per k
SHUFFLES = {"stop-free": "", "unconstrained": ".unconstrained"}  # row (top first) -> file infix



def load(src: str | Path = SRC) -> dict[str, pl.DataFrame]:
    """Per-k codon-position frequencies and their log2 ratio to the span composition.

    Parameters
    ----------
    src
        Directory holding ``codon_pwm.k{0..9}.tsv`` and ``codon_pwm.unconstrained.k{1..9}.tsv``.

    Returns
    -------
    dict[str, pl.DataFrame]
        ``"pwm"``: ``shuffle, k, codon_pos, base, count, freq, span_freq, log2_ratio``
        (k = 0 = no shuffle, 1-9); ``freq`` = ``F`` (per shuffle x k x codon position), ``span_freq`` = ``F_span``.
    """

    def read(infix: str, k: int) -> pl.DataFrame:
        return pl.read_csv(Path(src) / f"codon_pwm{infix}.k{k}.tsv", separator="\t")

    ref = read("", 0).select("codon_pos", "base", ref="count")
    counts = pl.concat([read(infix if k else "", k).with_columns(shuffle=pl.lit(sh))
                        for sh, infix in SHUFFLES.items() for k in KS])
    span = (counts.group_by("shuffle", "k", "base").agg(pl.col("count").sum())
            .with_columns(span_freq=pl.col("count")
                          / pl.col("count").sum().over("shuffle", "k")))
    spread = span.group_by("base").agg(d=pl.col("span_freq").max() - pl.col("span_freq").min())
    assert spread["d"].max() < 1e-12, f"F_span differs across k / rows:\n{span}"
    frame = counts.filter(pl.col("k").is_in(K_FRAME)).join(ref, on=["codon_pos", "base"])
    assert (frame["count"] == N_REP * frame["ref"]).all(), "k in {3, 6, 9} moved codon positions"
    pwm = (
        counts.with_columns(freq=pl.col("count")
                            / pl.col("count").sum().over("shuffle", "k", "codon_pos"))
        .join(span.select("shuffle", "k", "base", "span_freq"), on=["shuffle", "k", "base"])
        .with_columns(log2_ratio=(pl.col("freq") / pl.col("span_freq")).log(2))
        .select("shuffle", pl.exclude("shuffle"))
        .sort("shuffle", "k", "codon_pos", "base")
    )
    return {"pwm": pwm}


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default=str(SRC),
                        help="codon_pwm[.unconstrained].k<K>.tsv folder (default runs/shuffle_metrics/codon_pwm)")
    parser.add_argument("--stop-free-only", action="store_true", help="stop-codon-free rows only")
    parser.add_argument("--outdir", required=True, help="output folder of pwm.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    data = load(os.path.expanduser(args.src))
    if args.stop_free_only:
        data = {"pwm": data["pwm"].filter(pl.col("shuffle") == "stop-free")}
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        LOGGER.info("pwm:\n%s", data["pwm"])
    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
