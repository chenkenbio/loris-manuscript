#!/usr/bin/env python3
"""COMPUTE: 3-nt periodicity score of each OpenSplice exon (Fig. 1's exon recipe).

Exons: the 599 OpenSplice exons (``exon_id`` = ``exon_key``, GRCh38) of the partitioned MPRA
table; exon = [min(acceptor_pos, donor_pos), max(...)] (1-based, inclusive), exon_len >=
``--min-exon`` (default 36, as Fig. 1). Score window and scores are Fig. 1's
(``fig1_pwm/compute_periodicity_exon.py``), unchanged:

* window: transcript sense, exon offsets [3, len - 3) (no splice consensus), cut to a
  multiple of 3 at its 3' end; windows with N are dropped;
* ``score`` = S_3nt = sum_b sum_r (p_{b,r} - pbar_b)^2 over the 3 frame classes r;
* ``expected`` = its exact mean over permutations of the window, 6 sum_b pi_b (1 - pi_b) / (L - 1);
* ``excess`` = score - expected: the "normalized 3nt periodicity score" (0 on average for a
  shuffled sequence at any length).

``class_freq`` / ``s3nt`` / ``shuffle_expectation`` / ``exon_window`` are copied from
``fig1_pwm`` (figure folders copy helpers, and fig1's ``style`` would collide with this
folder's). Self-checks (asserted): every acceptor dinucleotide is AG (donor dinucleotides are
logged), and the copied functions re-score the first 500 rows of fig1's
``mrna.periodicity.exon.parquet`` (GRCh37) to 1e-12.

Writes ``<outdir>/opensplice.periodicity.exon.tsv`` (exon_key, chrom, strand, start, end,
exon_len, win_len, gc, score, expected, excess) and ``opensplice.periodicity.exon.<ts>.log``.

``--exact`` (csp052): exons from ``exact_inputs.MPRA`` (the GNAO1_e2 donor fixed; only that
exon's coordinates differ), default outdir ``data/compute.exact``.

``--whole``: the window is the whole exon (transcript sense, every base, no 3' cut; N check
over the whole exon) scored with ``s3nt_whole`` / ``shuffle_expectation_whole`` (any length;
copied from ``fig1_pwm/compute_periodicity_exon.py``, equal to the helpers above when
L % 3 = 0); fidelity against fig1's ``mrna.periodicity.exon.whole.parquet``; default outdir
gains ``.whole`` (``data/compute.exact.whole``).

Release copy: ``--genome`` (GRCh38 HDF5) is required; ``--exact`` takes the exons from the
frames ``exact_inputs.use_release_data(--data-dir)`` derives; the fidelity check re-scores the
release run's ``fig1_pwm/compute_periodicity_exon.py`` output (``runs/periodicity/fig1_pwm/``)
when ``--genome37`` is given and that output exists, otherwise it is skipped (logged); default
outdir ``<repo>/runs/periodicity/fig2_exon_gain_and_bias/compute.exact[.whole]``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # release copy: repo root
FT = Path(os.path.expanduser("~/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT"))
EXONS = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
GENOME = Path("GRCh38.primary_assembly.genome.fa.h5")  # release copy: --genome
FIG1 = ROOT / "runs" / "periodicity" / "fig1_pwm"  # release copy: the fig1_pwm/ outputs
FIG1_EXONS = FIG1 / "compute/mrna.periodicity.exon.parquet"  # fidelity check only
FIG1_EXONS_WHOLE = FIG1 / "compute/mrna.periodicity.exon.whole.parquet"  # --whole
FIG1_GENOME: Path | None = None  # release copy: --genome37 (fidelity check only)
N_FIDELITY = 500

LOGGER = logging.getLogger("compute_periodicity_exon")
TRIM = 3  # nt left out at each exon end (fig1_pwm.compute_periodicity_exon.TRIM)
COMPLEMENT = np.array([0, 4, 3, 2, 1], dtype=np.uint8)  # genome codes N/A/C/G/T = 0..4
DNA = np.frombuffer(b"NACGT", dtype=np.uint8)


# --------------------------------------------------------------------------- #
# copied from fig1_pwm (compute_periodicity.py / compute_periodicity_exon.py)
# --------------------------------------------------------------------------- #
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


def shuffle_expectation(codes: np.ndarray) -> float:
    """Exact mean S_3nt of ``codes`` (0..3, length L a multiple of 3) over permutations.

    Each frame class holds m = L / 3 positions drawn without replacement, so
    ``Var(p_{b,r}) = pi_b (1 - pi_b) / m * (L - m) / (L - 1)`` and
    ``E[S] = 3 sum_b Var(p_{b,r}) = 6 sum_b pi_b (1 - pi_b) / (L - 1)``.
    """

    pi = np.bincount(codes, minlength=4) / len(codes)
    return float(6 * (pi * (1 - pi)).sum() / (len(codes) - 1))


def exon_window(raw: np.ndarray, strand: str) -> np.ndarray:
    """Genome codes (N/A/C/G/T = 0..4, + strand) of one exon -> its score window.

    Transcript sense, without ``TRIM`` nt at each end, cut to a multiple of 3 at the 3'
    end.
    """

    if strand == "-":
        raw = COMPLEMENT[raw[::-1]]
    win = raw[TRIM:len(raw) - TRIM]
    return win[:len(win) // 3 * 3]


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


# --------------------------------------------------------------------------- #
def fetch(f: h5py.File, chrom: str, lo: int, hi: int) -> np.ndarray:
    """Genome codes of ``chrom[lo:hi]`` (0-based, half-open, + strand)."""

    ds = f[chrom]
    assert isinstance(ds, h5py.Dataset)
    return ds[lo:hi]


def score_window(win: np.ndarray, whole: bool = False) -> dict[str, float]:
    """Fig. 1's per-exon scores of one N-free window (genome codes 1..4).

    ``whole``: ``s3nt_whole`` / ``shuffle_expectation_whole`` (any window length).
    """

    codes = win.astype(np.int8) - 1
    if whole:
        score, expected = float(s3nt_whole(codes[None])[0]), shuffle_expectation_whole(codes)
    else:
        score, expected = float(s3nt(codes[None])[0]), shuffle_expectation(codes)
    return {"gc": float(np.isin(codes, (1, 2)).mean()), "score": score,
            "expected": expected, "excess": score - expected}


def check_fidelity(whole: bool = False) -> None:
    """Re-score fig1's first ``N_FIDELITY`` mRNA exons on GRCh37; assert ``excess`` to 1e-12.

    ``whole``: against fig1's whole-exon table, with the whole-exon window and helpers.
    """

    src = FIG1_EXONS_WHOLE if whole else FIG1_EXONS
    if FIG1_GENOME is None or not src.exists():  # release copy
        LOGGER.info("fidelity check skipped (--genome37 %s, reference %s exists: %s)",
                    FIG1_GENOME, src, src.exists())
        return
    ref = pl.read_parquet(src).head(N_FIDELITY)
    window = exon_window_whole if whole else exon_window
    worst, n_cut = 0.0, 0
    with h5py.File(FIG1_GENOME, "r") as f:
        for r in ref.iter_rows(named=True):
            win = window(fetch(f, r["chrom"], r["start"] - 1, r["end"]), r["strand"])
            assert len(win) == r["win_len"] and not (win == 0).any(), r
            n_cut += len(win) % 3 > 0
            worst = max(worst, abs(score_window(win, whole)["excess"] - r["excess"]))
    assert worst < 1e-12, f"fidelity check failed: max |excess diff| {worst:.3g}"
    LOGGER.info("fidelity: %d fig1 mRNA exons re-scored (%s; %d with L %% 3 != 0), max |excess "
                "diff| %.2g", ref.height, FIG1_EXONS_WHOLE if whole else FIG1_EXONS, n_cut,
                worst)


def read_exons() -> pl.DataFrame:
    """One row per OpenSplice exon: exon_key, chrom, strand, start, end (1-based), exon_len."""

    raw = pl.read_parquet(EXONS, columns=["exon_id", "chrom", "strand", "acceptor_pos",
                                          "donor_pos"]).unique(maintain_order=True)
    dup = raw.filter(pl.col("exon_id").is_duplicated())
    assert dup.height == 0, f"exon_id with >1 coordinate rows:\n{dup}"
    out = (raw.select(pl.col("exon_id").alias("exon_key"), "chrom", "strand",
                      start=pl.min_horizontal("acceptor_pos", "donor_pos"),
                      end=pl.max_horizontal("acceptor_pos", "donor_pos"))
           .with_columns(exon_len=pl.col("end") - pl.col("start") + 1)
           .sort("exon_key"))
    LOGGER.info("exons %d; exon_len min / median / max %d / %d / %d", out.height,
                out["exon_len"].min(), int(out["exon_len"].median()), out["exon_len"].max())
    return out


def use_exact(data_dir: Path) -> None:
    """Swap ``EXONS`` for the exact-site MPRA table (``exact_inputs.MPRA``; release: derived
    from ``data_dir`` by ``exact_inputs.use_release_data``)."""

    global EXONS
    sys.path.insert(0, str(ROOT / "variant_effect" / "metrics"))
    import exact_inputs  # noqa: E402  (only under --exact)

    exact_inputs.use_release_data(data_dir)
    exact_inputs.check()
    EXONS = exact_inputs.MPRA
    LOGGER.info("--exact: exons from %s", EXONS)


def setup_logging(log_path: Path) -> None:
    """Log to stderr and ``log_path`` with timestamps."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--min-exon", type=int, default=36,
                        help="minimum exon length (default 36, as Fig. 1: a >= 30-nt window)")
    parser.add_argument("--outdir", default=str(ROOT / "runs" / "periodicity" / HERE.name / "compute"))
    parser.add_argument("--genome", required=True,
                        help="GRCh38 primary assembly as HDF5 (one uint8 array per chrom, "
                        "N/A/C/G/T = 0..4; periodicity/fasta_to_h5.py)")
    parser.add_argument("--genome37", default=None,
                        help="GRCh37 genome HDF5 for the fig1 fidelity check (skipped without)")
    parser.add_argument("--fig1-dir", default=str(FIG1 / "compute"),
                        help="fig1_pwm/compute_periodicity_exon.py outdir (fidelity reference)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="release data/ (predictions/opensplice.tsv.gz)")
    parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                        help="on by default (2026-11-19; --no-exact: the retired ±3 readout); "
                        "csp052 exact-site inputs (exact_inputs.MPRA); default outdir "
                        "data/compute.exact")
    parser.add_argument("--whole", action="store_true",
                        help="score the whole exon (no trim, no 3' cut); default outdir gains "
                        ".whole (data/compute.exact.whole)")
    args = parser.parse_args()
    global GENOME, FIG1_GENOME, FIG1_EXONS, FIG1_EXONS_WHOLE
    GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome)))
    fig1_dir = Path(os.path.expandvars(os.path.expanduser(args.fig1_dir)))
    FIG1_EXONS, FIG1_EXONS_WHOLE = (fig1_dir / FIG1_EXONS.name, fig1_dir / FIG1_EXONS_WHOLE.name)
    if args.genome37:
        FIG1_GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome37)))
    if args.outdir == parser.get_default("outdir"):
        args.outdir += (".exact" if args.exact else "") + (".whole" if args.whole else "")
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    log = outdir / f"opensplice.periodicity.exon.{time.strftime('%Y%m%d_%H%M%S')}.log"
    setup_logging(log)
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    if args.exact:
        use_exact(Path(os.path.expandvars(os.path.expanduser(args.data_dir))))
    LOGGER.info("exons: %s", EXONS)
    LOGGER.info("genome: %s", GENOME)

    LOGGER.info("window: %s", "whole exon (--whole)" if args.whole
                else f"exon offsets [{TRIM}, len - {TRIM}), cut to a multiple of 3")
    check_fidelity(args.whole)
    window = exon_window_whole if args.whole else exon_window
    exons = read_exons()
    rows, donors, n_short, n_n = [], Counter(), 0, 0
    with h5py.File(GENOME, "r") as f:
        for r in exons.iter_rows(named=True):
            # exon +/- 2 nt, transcript sense: [acceptor AG][exon][donor GT]
            ext = fetch(f, r["chrom"], r["start"] - 3, r["end"] + 2)
            if r["strand"] == "-":
                ext = COMPLEMENT[ext[::-1]]
            acc, don = DNA[ext[:2]].tobytes().decode(), DNA[ext[-2:]].tobytes().decode()
            assert acc == "AG", f"{r['exon_key']}: acceptor dinucleotide {acc}"
            donors[don] += 1
            if r["exon_len"] < args.min_exon:
                n_short += 1
                continue
            win = window(fetch(f, r["chrom"], r["start"] - 1, r["end"]), r["strand"])
            if (win == 0).any():
                n_n += 1
                continue
            rows.append({**r, "win_len": len(win), **score_window(win, args.whole)})
    LOGGER.info("acceptor AG: %d / %d; donor dinucleotides %s", exons.height, exons.height,
                dict(donors.most_common()))
    LOGGER.info("exon_len < %d, dropped: %d; windows with N, dropped: %d", args.min_exon,
                n_short, n_n)
    df = pl.DataFrame(rows).select("exon_key", "chrom", "strand", "start", "end", "exon_len",
                                   "win_len", "gc", "score", "expected", "excess")
    LOGGER.info("kept %d / %d exons; excess min / median / max %.4f / %.4f / %.4f "
                "(mean %.4f); win_len min / median %d / %d", df.height, exons.height,
                df["excess"].min(), df["excess"].median(), df["excess"].max(),
                df["excess"].mean(), df["win_len"].min(), int(df["win_len"].median()))
    path = outdir / "opensplice.periodicity.exon.tsv"
    df.write_csv(path, separator="\t")
    LOGGER.info("wrote %s", path)
    LOGGER.info("log: %s", log)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
