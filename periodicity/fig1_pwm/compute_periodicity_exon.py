#!/usr/bin/env python3
"""COMPUTE: whole-exon 3-nt periodicity score S_3nt, normalized for exon length.

One biotype per run (``--biotype``). Exons: the internal exons (not the first or last
of their transcript) of the Ensembl_canonical transcripts kept by
``compute_site_pwm.read_annotation`` (no readthrough, ``remap_status = full_contig``),
deduplicated on coordinates, exon >= ``--min-exon`` nt (default 36). mRNA: only exons
that are entirely CDS (exon start / end equal a CDS row of the same transcript).

Window per exon (transcript sense): exon offsets [3, len - 3), i.e. without the 3 nt at
each exon end (splice consensus), cut to a multiple of 3 at its 3' end. Windows with N
are dropped. Per exon:

* ``score`` = S_3nt of the window (``compute_periodicity.s3nt``);
* ``expected`` = its exact mean when the window's positions are permuted,
  ``6 sum_b pi_b (1 - pi_b) / (L - 1)`` (pi = the window's own composition);
* ``excess`` = score - expected: the length-normalized score (0 on average for a
  shuffled sequence at any length; the codon signal does not depend on L);
* ``ratio`` = score / expected; ``score_shuf`` = S_3nt of one seeded permutation.

Outputs (``--outdir``, default ``data/compute/``): ``<biotype>.periodicity.exon.parquet``
(one row per exon: coordinates, ``exon_len, gene_id, transcript_id, win_len, gc`` and
the scores above) and ``<biotype>.periodicity.exon.log``. Length matching of mRNA vs
lncRNA: ``compute_periodicity_exon_match.py``.

``--whole``: the window is the whole exon (transcript sense, every base, no 3' cut; N check
over the whole exon), any length L. Frame classes r = i mod 3 hold m_r positions (sizes differ
by <= 1); the score is centred on the exon composition, S = sum_b sum_r (p_{b,r} - pi_b)^2
(``s3nt_whole``), and its exact permutation mean is
``(L sum_r 1/m_r - 3) / (L - 1) * sum_b pi_b (1 - pi_b)`` (``shuffle_expectation_whole``;
= the factor 6 above when L % 3 = 0, where both helpers agree). Same seed; outputs
``<biotype>.periodicity.exon.whole.{parquet,log}``.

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

import h5py
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_periodicity import s3nt, setup_logging  # noqa: E402
from compute_site_pwm import CHROMS, COMPLEMENT, pct, read_annotation  # noqa: E402
import compute_site_pwm  # noqa: E402  release copy: GENOME / RUNS / add_ref_args / set_refs

LOGGER = logging.getLogger("compute_periodicity")  # setup_logging configures this logger
SRC = compute_site_pwm.RUNS / "compute"
TRIM = 3  # nt left out at each exon end, as the .e3 site windows


def internal_exons(feats: pl.DataFrame, biotype: str) -> pl.DataFrame:
    """Internal exons (not first / last of their transcript), deduplicated on coordinates.

    mRNA: only exons whose start / end equal a CDS row of the same transcript.
    """

    exons = (feats.filter(pl.col("feature") == "exon")
             .with_columns(rank=pl.col("start").rank("ordinal").over("transcript_id"),
                           n=pl.len().over("transcript_id")))
    out = exons.filter((pl.col("rank") > 1) & (pl.col("rank") < pl.col("n")))
    LOGGER.info("exons %d, internal %s", exons.height, pct(out.height, exons.height))
    if biotype == "mrna":
        cds = feats.filter(pl.col("feature") == "CDS").select("transcript_id", "start", "end")
        n0 = out.height
        out = out.join(cds, on=["transcript_id", "start", "end"], how="semi")
        LOGGER.info("internal and entirely CDS: %s", pct(out.height, n0))
    out = (out.with_columns(exon_len=pl.col("end") - pl.col("start") + 1)
           .sort("chrom", "start", "end", "strand", "transcript_id")
           .unique(["chrom", "strand", "start", "end"], keep="first", maintain_order=True)
           .select("chrom", "strand", "start", "end", "exon_len", "gene_id", "transcript_id"))
    LOGGER.info("after dedup on (chrom, strand, start, end): %d", out.height)
    return out


def shuffle_expectation(codes: np.ndarray) -> float:
    """Exact mean S_3nt of ``codes`` (0..3, length L a multiple of 3) over permutations.

    Each frame class holds m = L / 3 positions drawn without replacement, so
    ``Var(p_{b,r}) = pi_b (1 - pi_b) / m * (L - m) / (L - 1)`` and
    ``E[S] = 3 sum_b Var(p_{b,r}) = 6 sum_b pi_b (1 - pi_b) / (L - 1)``.
    """

    pi = np.bincount(codes, minlength=4) / len(codes)
    return float(6 * (pi * (1 - pi)).sum() / (len(codes) - 1))


def s3nt_whole(codes: np.ndarray) -> np.ndarray:
    """Per-window S_3nt for any length: ``sum_b sum_r (p_{b,r} - pi_b)^2`` (``(n,)``).

    ``codes``: ``(n, L)`` codes 0..3. ``p_{b,r}`` = fraction of the positions ``i % 3 == r``
    that are ``b`` (class sizes differ by <= 1 when L % 3 != 0); ``pi_b`` = the window's
    composition. Equals ``s3nt`` when L % 3 = 0 (then ``pbar_b = pi_b``).
    """

    onehot = codes[..., None] == np.arange(4, dtype=codes.dtype)
    pi = onehot.mean(1)
    return sum(((onehot[:, r::3].mean(1) - pi) ** 2).sum(1) for r in range(3))


def shuffle_expectation_whole(codes: np.ndarray) -> float:
    """Exact mean ``s3nt_whole`` of ``codes`` (0..3, any length L >= 3) over permutations.

    Class r holds ``m_r`` positions drawn without replacement, so
    ``Var(p_{b,r}) = pi_b (1 - pi_b) / m_r * (L - m_r) / (L - 1)`` and
    ``E[S] = (L sum_r 1/m_r - 3) / (L - 1) * sum_b pi_b (1 - pi_b)``.
    """

    L = len(codes)
    m = np.array([len(range(r, L, 3)) for r in range(3)])
    pi = np.bincount(codes, minlength=4) / L
    return float((L * (1 / m).sum() - 3) / (L - 1) * (pi * (1 - pi)).sum())


def exon_window_whole(raw: np.ndarray, strand: str) -> np.ndarray:
    """Genome codes of one exon (+ strand) -> the whole exon in transcript sense (``--whole``)."""

    return COMPLEMENT[raw[::-1]] if strand == "-" else raw


def exon_window(raw: np.ndarray, strand: str) -> np.ndarray:
    """Genome codes (N/A/C/G/T = 0..4, + strand) of one exon -> its score window.

    Transcript sense, without ``TRIM`` nt at each end, cut to a multiple of 3 at the 3'
    end.
    """

    if strand == "-":
        raw = COMPLEMENT[raw[::-1]]
    win = raw[TRIM:len(raw) - TRIM]
    return win[:len(win) // 3 * 3]


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--biotype", required=True, choices=("mrna", "lncrna"))
    parser.add_argument("--min-exon", type=int, default=36,
                        help="minimum exon length (default 36: a >= 30-nt window)")
    parser.add_argument("--seed", type=int, default=0, help="seed of score_shuf")
    parser.add_argument("--outdir", default=str(SRC))
    parser.add_argument("--whole", action="store_true",
                        help="score the whole exon (no trim, no 3' cut; s3nt_whole / "
                        "shuffle_expectation_whole); outputs <biotype>.periodicity.exon.whole.*")
    compute_site_pwm.add_ref_args(parser)
    args = parser.parse_args()
    compute_site_pwm.set_refs(args)
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    name = f"{args.biotype}.periodicity.exon" + (".whole" if args.whole else "")
    setup_logging(outdir / f"{name}.log")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    exons = internal_exons(read_annotation(args.biotype, CHROMS), args.biotype)
    n0 = exons.height
    exons = exons.filter(pl.col("exon_len") >= args.min_exon)
    LOGGER.info("exon_len >= %d: %s", args.min_exon, pct(exons.height, n0))

    window, score_fn, expect_fn = ((exon_window_whole, s3nt_whole, shuffle_expectation_whole)
                                   if args.whole else (exon_window, s3nt, shuffle_expectation))
    LOGGER.info("window: %s", "whole exon (--whole)" if args.whole
                else f"exon offsets [{TRIM}, len - {TRIM}), cut to a multiple of 3")
    rng = np.random.default_rng(args.seed)
    rows, n_n = [], 0
    with h5py.File(compute_site_pwm.GENOME, "r") as f:
        for (chrom,), sub in exons.group_by(["chrom"], maintain_order=True):
            ds = f[chrom]
            assert isinstance(ds, h5py.Dataset)
            seq = ds[:]
            for r in sub.iter_rows(named=True):
                win = window(seq[r["start"] - 1:r["end"]], r["strand"])
                if (win == 0).any():
                    n_n += 1
                    continue
                codes = win.astype(np.int8) - 1
                score = float(score_fn(codes[None])[0])
                expected = expect_fn(codes)
                rows.append({**r, "win_len": len(codes),
                             "gc": float(np.isin(codes, (1, 2)).mean()),
                             "score": score,
                             "score_shuf": float(score_fn(rng.permutation(codes)[None])[0]),
                             "expected": expected, "excess": score - expected,
                             "ratio": score / expected})
    LOGGER.info("windows with N, dropped: %s", pct(n_n, exons.height))
    df = pl.DataFrame(rows)
    LOGGER.info("n %d, exon_len quantiles 10/50/90 %s; mean score %.4f, score_shuf %.4f, "
                "expected %.4f, excess %.4f", df.height,
                [int(df["exon_len"].quantile(q)) for q in (0.1, 0.5, 0.9)], df["score"].mean(),
                df["score_shuf"].mean(), df["expected"].mean(), df["excess"].mean())
    path = outdir / f"{name}.parquet"
    df.write_parquet(path)
    LOGGER.info("wrote %s", path)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
