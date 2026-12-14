#!/usr/bin/env python3
"""COMPUTE: per-window 3-nt periodicity score S_3nt in exonic windows near splice sites.

One biotype per run (``--biotype``). Sites come from ``<biotype>.sites.parquet``
(``compute_site_pwm.py``): the same sites as ``pwm_splice_site`` (exon and intron >= 30
nt, deduplicated, N dropped; mRNA exon-side 30 nt inside a CDS).

Windows (transcript sense, no position 0), ``--length`` L nt starting ``GAP`` = 10 nt
into the exon: donor -(L+9)..-10, acceptor +10..+(L+9). Default L = 21 (-30..-10,
+10..+30); ``--length 60`` gives -69..-10 / +10..+69. Bases are read from the genome
HDF5 by site coordinates (the stored 60-nt ``seq`` only reaches +-30); where a window
overlaps it, the two must agree (asserted). Filters on top of the sites:

* exon length >= ``--min-exon`` (default L + 19), so every window base is >= 10 nt from
  both splice sites of its exon;
* mRNA, if the window reaches past the 30 nt already checked: it must lie inside a CDS
  row of the same transcript (GTF; drops windows reaching into a UTR);
* windows with N are dropped.

``--offsets START END`` (instead of ``--length``) gives the window as half-open 0-based
offsets from the exon end (0 = donor -1 / acceptor +1): ``--offsets 3 90`` is donor
-90..-4, acceptor +4..+90 (L = END - START = 87 nt). It maps onto the same windows with
L = END - START and gap START + 1; ``--min-exon`` defaults to END + START (the window
stays >= START nt from the exon's other splice site too).

Score per window (frame class r = window index mod 3, L/3 positions per class):

    S_3nt = sum_b sum_{r=0..2} (p_{b,r} - mean_r p_{b,r})^2

with ``p_{b,r}`` the fraction of class-r positions that are base b. It is invariant to
relabelling the classes (so to intron phase and to the mod-3 anchor), equals the DFT
period-3 power up to a constant (``sum_b |X_b(L/3)|^2 = 1.5 (L/3)^2 S_3nt``), and has
the chance floor ``E[S] = (2 / m) sum_b pi_b (1 - pi_b)`` (m = L / 3) for i.i.d. bases.
``score_shuf`` = the same window with its positions permuted (seeded), the null.

Outputs (``--outdir``, default ``data/compute/``), ``<name>`` = ``periodicity`` for
L = 21, ``periodicity.w<L>`` for other lengths and ``periodicity.e<START>-<END>`` for
``--offsets``:

* ``<biotype>.<name>.parquet``: one row per window: site keys, ``exon_len``,
  ``intron_len``, ``phase``, L-nt ``seq``, ``score``, ``score_shuf``;
* ``<biotype>.<name>_pwm.tsv``: per-position base counts, freq, Wilson 95% CI of the
  same windows (``mode = "periodicity"``);
* ``<biotype>.<name>_pwm_exon.tsv``: the same table for the same sites, but over the
  exon-side 30 nt next to the splice site (donor -30..-1, acceptor +1..+30; from the
  stored ``seq``, ``mode = "exon"``), drawn by the compact ``panel_periodicity.py``;
* ``<biotype>.<name>_pwm_site.tsv``: the same table again, over all stored ``seq``
  labels, exon + intron (-30..-1, +1..+30; ``mode = "site"``; its exon-side rows equal
  ``_pwm_exon.tsv``, asserted), drawn by ``panel_periodicity.py --overlay``;
* ``<biotype>.<name>.tsv``: per site ``n, mean, ci_lo, ci_hi`` (bootstrap 95% CI of the
  mean, ``--n-boot`` resamples) and ``shuffle_mean``;
* ``<biotype>.<name>.log``, which also logs two checks: the per-phase means (mRNA) and
  a control, the intron window mirrored across the splice site (donor +10..+(L+9),
  acceptor -(L+9)..-10; sites whose intron holds it; no codons).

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

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_site_pwm import (  # noqa: E402
    CHROMS, fetch_windows, pct, read_annotation, to_long, to_strings,
)
from compute_site_pwm import BASE_ORDER, PHASES, RUNS, add_ref_args, set_refs  # noqa: E402  release copy

LOGGER = logging.getLogger("compute_periodicity")
SRC = RUNS / "compute"  # written by compute_site_pwm.py
SITES = ("donor", "acceptor")
GAP = 10  # nt between the splice site and the nearest window base (label +-10)
DEFAULT_LENGTH = 21  # the untagged output name
KEYS = ["chrom", "strand", "pos", "site"]
CODE = np.full(256, -1, dtype=np.int8)  # DNA byte -> 0..3 (A/C/G/T), -1 otherwise
for _i, _b in enumerate(b"ACGT"):
    CODE[_b] = _i


def setup_logging(log_path: Path) -> None:
    """Log to stderr and ``log_path`` with timestamps."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    LOGGER.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, mode="w")):
        handler.setFormatter(fmt)
        LOGGER.addHandler(handler)


def output_name(length: int, offsets: tuple[int, int] | None = None) -> str:
    """Output stem.

    ``periodicity.e<START>-<END>`` with ``offsets``; otherwise ``periodicity`` for the
    default length and ``periodicity.w<L>`` for other lengths.
    """

    if offsets is not None:
        return f"periodicity.e{offsets[0]}-{offsets[1]}"
    return "periodicity" if length == DEFAULT_LENGTH else f"periodicity.w{length}"


def exon_window(site: str, length: int, gap: int = GAP) -> tuple[int, int]:
    """Inclusive exon-side window labels: donor -(L+gap-1)..-gap, acceptor gap..L+gap-1."""

    if site == "donor":
        return -(length + gap - 1), -gap
    return gap, length + gap - 1


def offset(site: str, label: int) -> int:
    """Transcript-sense offset of a window label from the exonic site base.

    Labels skip 0: donor -1 / acceptor +1 is the site base itself (offset 0); the
    intron-side labels (donor > 0, acceptor < 0) are already offsets.
    """

    if site == "donor":
        return label + 1 if label < 0 else label
    return label - 1 if label > 0 else label


def add_window(sites: pl.DataFrame, site: str, lo: int, hi: int) -> pl.DataFrame:
    """Add ``win_lo`` (1-based genomic start) of window labels ``lo..hi`` to each site."""

    plus = pl.col("strand") == "+"
    return sites.with_columns(
        win_lo=pl.when(plus).then(pl.col("pos") + offset(site, lo))
        .otherwise(pl.col("pos") - offset(site, hi)))


def seq_index(labels: np.ndarray, flank: int) -> np.ndarray:
    """Column of each window label in the stored ``2*flank``-nt site ``seq``."""

    return np.where(labels < 0, labels + flank, flank + labels - 1)


def encode(seqs: list[str]) -> np.ndarray:
    """Equal-length DNA strings -> ``(n, L)`` int8 codes 0..3 (A/C/G/T)."""

    L = len(seqs[0])
    codes = CODE[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(-1, L)
    if (codes < 0).any():
        raise ValueError("non-ACGT base in window")
    return codes


def fetch(sites: pl.DataFrame, site: str, lo: int, hi: int,
          flank: int) -> tuple[pl.DataFrame, np.ndarray]:
    """Genome codes 0..3 of window ``lo..hi`` per site; rows with N dropped.

    Where the window overlaps the stored ``seq`` (|label| <= ``flank``), the fetched
    bases must equal it; raises otherwise.
    """

    L = hi - lo + 1
    raw = fetch_windows(add_window(sites, site, lo, hi), 0, width=L)  # N/A/C/G/T = 0..4
    ok = (raw > 0).all(1)
    LOGGER.info("[%s] window %+d..%+d with N, dropped: %s", site, lo, hi,
                pct(int((~ok).sum()), len(raw)))
    sites, codes = sites.filter(ok), raw[ok].astype(np.int8) - 1
    labels = np.arange(lo, hi + 1)
    inside = np.abs(labels) <= flank
    if inside.any():
        ref = encode(sites["seq"].to_list())[:, seq_index(labels[inside], flank)]
        if not (ref == codes[:, inside]).all():
            raise AssertionError(f"{site} {lo}..{hi}: genome fetch != sites.parquet seq")
        LOGGER.info("[%s] window %+d..%+d matches the stored seq on its %d overlapping nt",
                    site, lo, hi, int(inside.sum()))
    return sites, codes


def in_cds(sites: pl.DataFrame, cds: pl.DataFrame, length: int) -> pl.Series:
    """Per site (``win_lo`` set): does ``win_lo..win_lo+L-1`` lie inside one of its CDS rows?"""

    idx = sites.with_row_index("row")
    ok = (idx.join(cds, on="transcript_id")
          .filter((pl.col("cstart") <= pl.col("win_lo"))
                  & (pl.col("cend") >= pl.col("win_lo") + length - 1))["row"].unique())
    return idx["row"].is_in(ok)


def class_freq(codes: np.ndarray) -> np.ndarray:
    """Per-window base fractions of each frame class.

    Parameters
    ----------
    codes
        ``(n, L)`` codes 0..3, ``L`` a multiple of 3.

    Returns
    -------
    np.ndarray
        ``(n, 3, 4)``: ``[window, r, base]`` = fraction of positions ``i % 3 == r`` that
        are ``base``.
    """

    n, L = codes.shape
    if L % 3:
        raise ValueError(f"window length {L} is not a multiple of 3")
    onehot = codes[..., None] == np.arange(4, dtype=codes.dtype)
    return onehot.reshape(n, L // 3, 3, 4).mean(1)


def s3nt(codes: np.ndarray) -> np.ndarray:
    """Per-window period-3 score ``sum_b sum_r (p_{b,r} - pbar_b)^2`` (``(n,)``)."""

    p = class_freq(codes)
    return ((p - p.mean(1, keepdims=True)) ** 2).sum((1, 2))


def chance_floor(codes: np.ndarray) -> float:
    """Expected S for i.i.d. bases at the pooled composition: ``(2/m) sum pi (1 - pi)``."""

    pi = np.bincount(codes.ravel(), minlength=4) / codes.size
    return float(2 / (codes.shape[1] // 3) * (pi * (1 - pi)).sum())


def boot_ci(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of ``x``."""

    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--biotype", required=True, choices=("mrna", "lncrna"))
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--length", type=int, default=None,
                        help="window length L (nt, multiple of 3; default 21), starting "
                             "10 nt into the exon")
    window.add_argument("--offsets", type=int, nargs=2, metavar=("START", "END"),
                        default=None,
                        help="window = half-open 0-based offsets [START, END) from the exon "
                             "end (0 = donor -1 / acceptor +1)")
    parser.add_argument("--min-exon", type=int, default=None,
                        help="minimum exon length (default L + 19; END + START with "
                             "--offsets)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="seed (shuffle + bootstrap)")
    parser.add_argument("--src", default=str(SRC), help="dir with <biotype>.sites.parquet")
    parser.add_argument("--outdir", default=str(SRC))
    add_ref_args(parser)
    args = parser.parse_args()
    set_refs(args)
    if args.offsets is not None:
        start, end = args.offsets
        L, gap = end - start, start + 1
        if start < 0 or L % 3 or L <= 0:
            parser.error(f"--offsets {start} {end}: need START >= 0 and END - START a "
                         "positive multiple of 3")
        min_exon = args.min_exon or end + start
    else:
        L, gap = args.length or DEFAULT_LENGTH, GAP
        if L % 3 or L <= 0:
            parser.error(f"--length {L} must be a positive multiple of 3")
        min_exon = args.min_exon or L + 2 * GAP - 1

    name = output_name(L, args.offsets)
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    setup_logging(outdir / f"{args.biotype}.{name}.log")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("biotype=%s L=%d (%d codons) gap=%d windows donor %s acceptor %s "
                "min_exon=%d n_boot=%d seed=%d", args.biotype, L, L // 3, gap,
                exon_window("donor", L, gap), exon_window("acceptor", L, gap), min_exon,
                args.n_boot, args.seed)

    spath = Path(os.path.expandvars(os.path.expanduser(args.src))) / f"{args.biotype}.sites.parquet"
    sites = pl.read_parquet(spath)
    cols = sites.columns
    flank = sites["seq"].str.len_chars().unique().item() // 2
    LOGGER.info("read %s: %d sites, flank %d, exon_len >= %d, intron_len >= %d", spath,
                sites.height, flank, sites["exon_len"].min(), sites["intron_len"].min())
    cds = None
    if args.biotype == "mrna" and L + gap - 1 > flank:  # window leaves the checked 30 nt
        cds = (read_annotation("mrna", CHROMS).filter(pl.col("feature") == "CDS")
               .select("transcript_id", cstart="start", cend="end"))

    rng = np.random.default_rng(args.seed)
    ctrl_rng = np.random.default_rng([args.seed, 1])  # intron control only
    rows, pwms, exon_pwms, site_pwms, summary = [], [], [], [], []
    for site in SITES:
        lo, hi = exon_window(site, L, gap)
        labels = np.arange(lo, hi + 1)
        sub = sites.filter(pl.col("site") == site)
        keep = sub.filter(pl.col("exon_len") >= min_exon)
        LOGGER.info("[%s] window %+d..%+d (L = %d, %d codons); exon_len < %d dropped: %s",
                    site, lo, hi, L, L // 3, min_exon, pct(sub.height - keep.height, sub.height))
        if cds is not None:
            ok = in_cds(add_window(keep, site, lo, hi), cds, L)
            LOGGER.info("[%s] window not inside a CDS of the transcript, dropped: %s", site,
                        pct(int((~ok).sum()), keep.height))
            keep = keep.filter(ok)

        # Log-only control: the intron window mirrored across the splice site (same sites,
        # no codons) shows what local sequence structure alone gives. Own RNG stream, so
        # the outputs do not depend on it.
        ctrl_sites, ctrl = fetch(keep.filter(pl.col("intron_len") >= hi - lo + gap),
                                 site, -hi, -lo, flank)
        LOGGER.info("[%s] control, intron window %+d..%+d (n=%d): S_3nt mean %.4f, "
                    "shuffled %.4f", site, -hi, -lo, ctrl_sites.height, s3nt(ctrl).mean(),
                    s3nt(ctrl_rng.permuted(ctrl, axis=1)).mean())

        keep, codes = fetch(keep, site, lo, hi, flank)
        score = s3nt(codes)
        score_shuf = s3nt(rng.permuted(codes, axis=1))
        rows.append(keep.select(cols).with_columns(seq=pl.Series(to_strings(codes + 1)),
                                                   score=score, score_shuf=score_shuf))

        counts = np.stack([(codes == k).sum(0) for k in range(4)], axis=1)
        pwms.append(to_long(counts, labels, biotype=args.biotype, site=site,
                            mode="periodicity"))
        # Same sites, the exon-side flank nt next to the splice site (stored seq).
        ex = np.arange(-flank, 0) if site == "donor" else np.arange(1, flank + 1)
        ex_codes = encode(keep["seq"].to_list())[:, seq_index(ex, flank)]
        ex_counts = np.stack([(ex_codes == k).sum(0) for k in range(4)], axis=1)
        exon_pwms.append(to_long(ex_counts, ex, biotype=args.biotype, site=site,
                                 mode="exon"))
        # Same sites, all stored-seq labels -flank..-1, +1..+flank (exon + intron).
        st = np.r_[-flank:0, 1:flank + 1]
        st_codes = encode(keep["seq"].to_list())[:, seq_index(st, flank)]
        st_counts = np.stack([(st_codes == k).sum(0) for k in range(4)], axis=1)
        if not (st_counts[np.isin(st, ex)] == ex_counts).all():
            raise AssertionError(f"{site}: site PWM exon side != exon PWM")
        site_pwms.append(to_long(st_counts, st, biotype=args.biotype, site=site,
                                 mode="site"))
        ci_lo, ci_hi = boot_ci(score, args.n_boot, rng)
        summary.append({"site": site, "n": len(score), "mean": float(score.mean()),
                        "ci_lo": ci_lo, "ci_hi": ci_hi,
                        "shuffle_mean": float(score_shuf.mean())})
        LOGGER.info("[%s] S_3nt mean %.4f [%.4f, %.4f], shuffled %.4f, chance floor "
                    "(2/%d) sum pi(1-pi) = %.4f; composition %s", site, score.mean(), ci_lo,
                    ci_hi, score_shuf.mean(), L // 3, chance_floor(codes),
                    ", ".join(f"{b} {c / counts.sum():.3f}"
                              for b, c in zip(BASE_ORDER, counts.sum(0))))
        if args.biotype == "mrna":  # S is phase-blind: per-phase means should agree
            phase = keep["phase"].to_numpy()
            LOGGER.info("[%s] per-phase mean S_3nt: %s", site, ", ".join(
                f"p{p} {score[phase == p].mean():.4f} (n={(phase == p).sum():,})"
                for p in PHASES))

    ppath = outdir / f"{args.biotype}.{name}.parquet"
    wpath = outdir / f"{args.biotype}.{name}_pwm.tsv"
    tpath = outdir / f"{args.biotype}.{name}.tsv"
    epath = outdir / f"{args.biotype}.{name}_pwm_exon.tsv"
    spath = outdir / f"{args.biotype}.{name}_pwm_site.tsv"
    pl.concat(rows).write_parquet(ppath)
    pl.concat(pwms).write_csv(wpath, separator="\t")
    pl.DataFrame(summary).write_csv(tpath, separator="\t")
    pl.concat(exon_pwms).write_csv(epath, separator="\t")
    pl.concat(site_pwms).write_csv(spath, separator="\t")
    LOGGER.info("wrote %s, %s, %s, %s, %s", ppath, wpath, tpath, epath, spath)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
