#!/usr/bin/env python3
"""COMPUTE: per-position base frequencies around donor / acceptor splice sites.

One biotype per run (``--biotype``), GENCODE v50lift37 on GRCh37 (chr1-22/X/Y):

* ``mrna``: ``transcript_type "protein_coding"``; a site is kept only if its exon-side
  window lies inside a CDS of the same transcript (fully coding).
* ``lncrna``: ``transcript_type "lncRNA"``.

Both use Ensembl_canonical transcripts only, readthrough excluded, and
``remap_status "full_contig"`` (same filters as ``fig1_codon_phase``). Adjacent exons
of a transcript give one donor and one acceptor; both the exon and the intron must be
at least ``--flank`` nt. Sites are deduplicated on ``(chrom, strand, pos, site)``;
sites whose window contains N (the hard-masked chrY PARs) are dropped.

Windows (transcript sense, ``--flank`` F = 30; no position 0):

* donor:    exon -F..-1 | intron +1..+F   (-1 = last exonic base)
* acceptor: intron -F..-1 | exon +1..+F   (+1 = first exonic base)

Phase (mRNA) comes from the codon position ``cp0`` (0-based) of the site base: donor
phase = (cp0 + 1) % 3, acceptor phase = cp0 (0 = ABC|abc, 1 = ABCa|bc, 2 = ABCab|c).
The per-phase mode (``mode="phase"``, mRNA) counts the exon-side window (donor -F..-1,
acceptor +1..+F) of each phase ``p`` separately. Within one phase the window labels are
already codon-aligned, so no shift is needed: the 1-based codon position of label
``pos`` is donor ``(pos + p) % 3 + 1``, acceptor ``(pos + p - 1) % 3 + 1``.

Spliced junctions (mature-RNA view, ``site="junction"``, ``mode="spliced"``): the same
adjacent exon pairs with the intron removed, window 5' exon -F..-1 | 3' exon +1..+F.
Both exons must be at least F nt; the intron length is not filtered. For mRNA both
exon windows must lie inside a CDS of the same transcript (fully coding), and
``phase`` is the donor-side phase. Deduplicated on ``(chrom, strand, left, right)``.

CDS codon counts (mRNA, pooled codon PWM): A/C/G/U counts by codon position over every
CDS base of the kept transcripts (transcript sense, N ignored), leaving out the
``SPLICE_SKIP`` = 3 exonic nt next to each splice site. The codon position comes from
the GTF ``frame`` (as in ``cds_phase()``). CDS codon usage (mRNA): in-frame codon counts
over each transcript's spliced CDS (the +-1 offset-shuffle schematic).

Release copy: the GTF and the GRCh37 genome HDF5 are CLI args (``--gtf``, ``--genome``;
:func:`add_ref_args` / :func:`set_refs`, also used by the other ``compute_*`` scripts here);
default outputs under ``<repo>/runs/periodicity/fig1_pwm/compute/``.

Outputs (``--outdir``, default ``data/compute/``): ``<biotype>.sites.parquet`` (one
row per site with its window sequence), ``<biotype>.junctions.parquet`` (one row per
spliced junction with its 2F-nt mature window), ``<biotype>.pwm.tsv`` (long format,
Wilson 95% CI), ``mrna.cds_codon.tsv`` and ``mrna.cds_codon_usage.tsv`` (mRNA only) and
``<biotype>.compute.log``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import io
import itertools
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from statsmodels.stats.proportion import proportion_confint

# release copy: fig1 style constants inlined; GTF / GENOME are set from --gtf / --genome
HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs" / "periodicity" / HERE.name  # default outputs (git-ignored)
BASE_ORDER: tuple[str, ...] = ("A", "C", "G", "U")
PHASES: tuple[int, ...] = (0, 1, 2)
# GRCh37 genome as HDF5: one uint8 array per chrom, N/A/C/G/T = 0/1/2/3/4 (set_refs)
GENOME = Path("GRCh37.primary_assembly.genome.fa.h5")

LOGGER = logging.getLogger("compute_site_pwm")

GTF = Path("gencode.v50lift37.annotation.gtf.gz")  # set_refs (--gtf)
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
TX_TYPE = {"mrna": "protein_coding", "lncrna": "lncRNA"}
SITES = ("donor", "acceptor")
SPLICE_SKIP = 3  # exonic nt next to a splice site left out of the CDS codon counts
GZIP = shutil.which("pigz") or "gzip"
GTF_SCHEMA = {
    "chrom": pl.Utf8, "feature": pl.Utf8, "start": pl.Int64, "end": pl.Int64,
    "strand": pl.Utf8, "frame": pl.Utf8, "attr": pl.Utf8,
}
# Genome codes N/A/C/G/T = 0/1/2/3/4; BASE_ORDER (A/C/G/U) = codes 1..4.
COMPLEMENT = np.array([0, 4, 3, 2, 1], dtype=np.uint8)
DNA = np.frombuffer(b"NACGT", dtype=np.uint8)
A, C, G, T = 1, 2, 3, 4


def add_ref_args(parser: argparse.ArgumentParser) -> None:
    """Release copy: add the ``--gtf`` / ``--genome`` arguments (public inputs)."""

    parser.add_argument("--gtf", required=True,
                        help="GENCODE v50lift37 annotation GTF (gencode.v50lift37.annotation.gtf.gz)")
    parser.add_argument("--genome", required=True,
                        help="GRCh37 primary assembly as HDF5 (one uint8 array per chrom, "
                        "N/A/C/G/T = 0..4; periodicity/fasta_to_h5.py)")


def set_refs(args: argparse.Namespace) -> None:
    """Release copy: point the module's ``GTF`` / ``GENOME`` at the files given on the CLI."""

    global GTF, GENOME
    GTF = Path(os.path.expandvars(os.path.expanduser(args.gtf)))
    GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome)))


def setup_logging(log_path: Path) -> None:
    """Log to stderr and ``log_path`` with timestamps."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    LOGGER.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, mode="w")):
        handler.setFormatter(fmt)
        LOGGER.addHandler(handler)


def pct(a: int, b: int) -> str:
    """Format ``a / b`` as ``'a / b (x.xx%)'``."""

    return f"{a:,} / {b:,} ({100 * a / max(b, 1):.2f}%)"


# --------------------------------------------------------------------------- #
# Annotation -> sites
# --------------------------------------------------------------------------- #
def read_annotation(biotype: str, chroms: list[str]) -> pl.DataFrame:
    """Stream the GTF and return exon/CDS rows of kept Ensembl_canonical transcripts.

    Follows ``read_annotation()`` in ``fig1_codon_phase/compute_junction_phase.py``.

    Parameters
    ----------
    biotype
        ``"mrna"`` or ``"lncrna"`` (selects ``transcript_type``).
    chroms
        Chromosomes to keep.

    Returns
    -------
    pl.DataFrame
        Columns ``chrom, feature, start, end, strand, frame, gene_id, transcript_id``
        (``frame`` is null for exons).
    """

    awk_prog = (
        r'($3=="transcript" || $3=="exon" || $3=="CDS") '
        r'&& index($9, "transcript_type \"' + TX_TYPE[biotype] + r'\"") '
        r'&& index($9, "tag \"Ensembl_canonical\"") '
        r'{print $1,$3,$4,$5,$7,$8,$9}'
    )
    gz = subprocess.Popen([GZIP, "-dc", str(GTF)], stdout=subprocess.PIPE)
    awk = subprocess.Popen(["awk", "-F", "\t", "-v", "OFS=\t", awk_prog],
                           stdin=gz.stdout, stdout=subprocess.PIPE)
    gz.stdout.close()  # type: ignore[union-attr]
    out = awk.communicate()[0]
    if gz.wait() or awk.returncode:
        raise RuntimeError(f"failed to stream {GTF}")
    df = pl.read_csv(io.BytesIO(out), separator="\t", has_header=False,
                     quote_char=None, schema=GTF_SCHEMA)
    df = df.filter(pl.col("chrom").is_in(chroms)).with_columns(
        gene_id=pl.col("attr").str.extract(r'gene_id "([^"]+)"'),
        transcript_id=pl.col("attr").str.extract(r'transcript_id "([^"]+)"'),
    )

    # remap_status is per feature in the lift37 GTF: take the transcript line's.
    tx = df.filter(pl.col("feature") == "transcript").select(
        "transcript_id",
        readthrough=pl.col("attr").str.contains('tag "readthrough_transcript"', literal=True),
        remap=pl.col("attr").str.extract(r'remap_status "([^"]+)"'),
    )
    kept = tx.filter(~pl.col("readthrough") & (pl.col("remap") == "full_contig"))
    LOGGER.info("%s: Ensembl_canonical %s transcripts kept %s (readthrough %d, "
                "remap_status counts %s)", GTF.name, TX_TYPE[biotype],
                pct(kept.height, tx.height), tx["readthrough"].sum(),
                dict(tx["remap"].value_counts().sort("remap").iter_rows()))

    feats = (
        df.filter(pl.col("feature") != "transcript")
        .join(kept.select("transcript_id"), on="transcript_id", how="semi")
        .with_columns(pl.col("frame").cast(pl.Int64, strict=False))  # "." -> null
        .drop("attr")
    )
    LOGGER.info("exon rows %d, CDS rows %d",
                feats.filter(pl.col("feature") == "exon").height,
                feats.filter(pl.col("feature") == "CDS").height)
    return feats


def exon_pairs(exons: pl.DataFrame) -> pl.DataFrame:
    """Pair each exon with the next one (genomic order) of the same transcript.

    Returns
    -------
    pl.DataFrame
        The left exon's rows plus ``nstart, nend`` (right exon) and ``intron_len,
        left_len, right_len``.
    """

    return (
        exons.sort("transcript_id", "start")
        .with_columns(
            nstart=pl.col("start").shift(-1).over("transcript_id"),
            nend=pl.col("end").shift(-1).over("transcript_id"),
        )
        .filter(pl.col("nstart").is_not_null())
        .with_columns(
            intron_len=pl.col("nstart") - pl.col("end") - 1,
            left_len=pl.col("end") - pl.col("start") + 1,
            right_len=pl.col("nend") - pl.col("nstart") + 1,
        )
    )


def junction_sites(exons: pl.DataFrame, flank: int) -> pl.DataFrame:
    """One donor and one acceptor row per pair of adjacent exons in a transcript.

    Parameters
    ----------
    exons
        Exon rows (``chrom, start, end, strand, gene_id, transcript_id``).
    flank
        Window half-width; used here for the exon-side window ``ex_lo..ex_hi``
        and the full window start ``win_lo`` (1-based, genomic, inclusive).

    Returns
    -------
    pl.DataFrame
        ``chrom, strand, pos, site, gene_id, transcript_id, exon_len, intron_len,
        ex_lo, ex_hi, win_lo``; ``pos`` = the exonic site base (1-based).
    """

    plus = pl.col("strand") == "+"
    pairs = exon_pairs(exons)
    cols = ["chrom", "strand", "gene_id", "transcript_id", "intron_len"]
    donor = pairs.select(
        cols, site=pl.lit("donor"),
        pos=pl.when(plus).then("end").otherwise("nstart"),
        exon_len=pl.when(plus).then("left_len").otherwise("right_len"),
    )
    acceptor = pairs.select(
        cols, site=pl.lit("acceptor"),
        pos=pl.when(plus).then("nstart").otherwise("end"),
        exon_len=pl.when(plus).then("right_len").otherwise("left_len"),
    )
    # Exon side lies at lower genomic coords for donor on + and acceptor on -.
    ex_down = (pl.col("site") == "donor") == plus
    return pl.concat([donor, acceptor]).with_columns(
        ex_lo=pl.when(ex_down).then(pl.col("pos") - flank + 1).otherwise("pos"),
        ex_hi=pl.when(ex_down).then("pos").otherwise(pl.col("pos") + flank - 1),
        win_lo=pl.when(ex_down).then(pl.col("pos") - flank + 1)
        .otherwise(pl.col("pos") - flank),
    ).select("chrom", "strand", "pos", "site", "gene_id", "transcript_id",
             "exon_len", "intron_len", "ex_lo", "ex_hi", "win_lo")


def cds_phase(sites: pl.DataFrame, cds: pl.DataFrame) -> pl.DataFrame:
    """Keep sites whose exon-side window lies in a CDS of the same transcript; add phase.

    ``cp0`` (0-based codon position of the site base) uses the ``base_phase()``
    formula of ``fig1_codon_phase``: ``pos - start - frame`` on +,
    ``end - frame - pos`` on -.
    """

    plus = pl.col("strand") == "+"
    return (
        sites.join(cds.select("transcript_id", cstart="start", cend="end", cframe="frame"),
                   on="transcript_id")
        .filter((pl.col("cstart") <= pl.col("ex_lo")) & (pl.col("cend") >= pl.col("ex_hi")))
        .with_columns(cp0=pl.when(plus)
                      .then(pl.col("pos") - pl.col("cstart") - pl.col("cframe") + 3)
                      .otherwise(pl.col("cend") - pl.col("cframe") - pl.col("pos") + 3) % 3)
        .with_columns(phase=pl.when(pl.col("site") == "donor")
                      .then((pl.col("cp0") + 1) % 3).otherwise("cp0").cast(pl.Int8))
        .drop("cstart", "cend", "cframe", "cp0")
    )


def spliced_junctions(exons: pl.DataFrame, flank: int) -> pl.DataFrame:
    """One row per pair of adjacent exons, both >= ``flank`` nt (intron length free).

    The 5' exon window is stored in donor form (``site``, ``pos``, ``ex_lo``,
    ``ex_hi``) so that :func:`cds_phase` applies unchanged; ``acc_lo..acc_hi`` is
    the 3' exon window (1-based, genomic, inclusive).

    Returns
    -------
    pl.DataFrame
        ``chrom, strand, gene_id, transcript_id, left, right, intron_len, site, pos,
        ex_lo, ex_hi, acc_lo, acc_hi``; ``left`` = last base of the left exon,
        ``right`` = first base of the right exon (genomic order).
    """

    plus = pl.col("strand") == "+"
    left_win = (pl.col("left") - flank + 1, pl.col("left"))
    right_win = (pl.col("right"), pl.col("right") + flank - 1)
    return (
        exon_pairs(exons)
        .filter((pl.col("left_len") >= flank) & (pl.col("right_len") >= flank))
        .select("chrom", "strand", "gene_id", "transcript_id",
                left=pl.col("end"), right=pl.col("nstart"), intron_len="intron_len")
        .with_columns(
            site=pl.lit("donor"),
            pos=pl.when(plus).then("left").otherwise("right"),
            ex_lo=pl.when(plus).then(left_win[0]).otherwise(right_win[0]),
            ex_hi=pl.when(plus).then(left_win[1]).otherwise(right_win[1]),
            acc_lo=pl.when(plus).then(right_win[0]).otherwise(left_win[0]),
            acc_hi=pl.when(plus).then(right_win[1]).otherwise(left_win[1]),
        )
    )


# --------------------------------------------------------------------------- #
# Sequence
# --------------------------------------------------------------------------- #
def fetch_windows(sites: pl.DataFrame, flank: int, width: int | None = None) -> np.ndarray:
    """Gather ``width`` (default ``2 * flank``) genome codes per site, in transcript sense.

    Reads the GRCh37 HDF5 one chromosome slice at a time from each row's ``win_lo``;
    ``-`` strand windows are reversed and complemented.

    Returns
    -------
    np.ndarray
        ``uint8 (n_sites, width)`` codes N/A/C/G/T = 0..4, row order of ``sites``.
    """

    width = width or 2 * flank
    out = np.zeros((sites.height, width), dtype=np.uint8)
    idx = sites.with_row_index("row")
    with h5py.File(GENOME, "r") as f:
        for (chrom,), sub in idx.group_by(["chrom"], maintain_order=True):
            lo0 = sub["win_lo"].to_numpy() - 1  # 0-based window start
            first, last = int(lo0.min()), int(lo0.max()) + width
            ds = f[chrom]
            assert isinstance(ds, h5py.Dataset)
            if first < 0 or last > ds.shape[0]:
                raise ValueError(f"{chrom}: window outside chromosome")
            seg = ds[first:last]
            mat = seg[(lo0 - first)[:, None] + np.arange(width)]
            minus = (sub["strand"] == "-").to_numpy()
            mat[minus] = COMPLEMENT[mat[minus, ::-1]]
            out[sub["row"].to_numpy()] = mat
    return out


def junction_windows(junc: pl.DataFrame, flank: int) -> np.ndarray:
    """Mature-RNA window per junction: 5' exon tail | 3' exon head, ``flank`` nt each.

    The left-exon tail and right-exon head are fetched separately (both already
    reverse-complemented on ``-``) and joined in transcript sense: ``+`` -> L | R,
    ``-`` -> R | L.

    Returns
    -------
    np.ndarray
        ``uint8 (n_junctions, 2 * flank)`` genome codes, row order of ``junc``.
    """

    lmat = fetch_windows(junc.with_columns(win_lo=pl.col("left") - flank + 1), flank, flank)
    rmat = fetch_windows(junc.with_columns(win_lo=pl.col("right")), flank, flank)
    minus = (junc["strand"] == "-").to_numpy()[:, None]
    return np.where(minus, np.hstack([rmat, lmat]), np.hstack([lmat, rmat]))


def cds_codon_counts(feats: pl.DataFrame, skip: int) -> tuple[np.ndarray, np.ndarray]:
    """Codon position x base counts over all CDS bases, minus those next to splice sites.

    The codon position of a CDS base follows :func:`cds_phase`: ``cp0 = (pos - start -
    frame) % 3`` on +, ``(end - frame - pos) % 3`` on -. A base is left out when it lies
    within ``skip`` nt of a splice site: the first ``skip`` nt of an exon that has an
    upstream exon (genomic order) or the last ``skip`` nt of one with a downstream exon.
    Each CDS row is counted once (CDS shared by overlapping canonical transcripts would
    count twice; canonical = one transcript per gene, so this is rare).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``int64 (3, 4)`` counts (codon position 1..3 x ``BASE_ORDER``) after the skip,
        and ``int64 (4,)`` base counts over all CDS bases (no skip, for reference).
    """

    exons = (
        feats.filter(pl.col("feature") == "exon").sort("transcript_id", "start")
        .select("transcript_id", estart="start", eend="end",
                up=pl.col("start").shift(1).over("transcript_id").is_not_null(),
                down=pl.col("start").shift(-1).over("transcript_id").is_not_null())
    )
    cds = feats.filter(pl.col("feature") == "CDS")
    n_cds = cds.height
    cds = cds.join(exons, on="transcript_id").filter(
        (pl.col("estart") <= pl.col("start")) & (pl.col("end") <= pl.col("eend")))
    LOGGER.info("CDS rows matched to their exon: %s", pct(cds.height, n_cds))

    counts, total = np.zeros(15, dtype=np.int64), np.zeros(5, dtype=np.int64)
    with h5py.File(GENOME, "r") as f:
        for (chrom,), sub in cds.group_by(["chrom"], maintain_order=True):
            start, end = sub["start"].to_numpy(), sub["end"].to_numpy()
            length = end - start + 1
            row = np.repeat(np.arange(sub.height), length)  # CDS row of every base
            pos = start[row] + np.arange(length.sum()) - np.repeat(np.cumsum(length) - length,
                                                                    length)
            lo = int(start.min()) - 1  # 0-based offset of the chromosome slice
            ds = f[chrom]
            assert isinstance(ds, h5py.Dataset)
            base = ds[lo:int(end.max())][pos - 1 - lo]
            minus = (sub["strand"] == "-").to_numpy()[row]
            base = np.where(minus, COMPLEMENT[base], base)  # X on - = complement(X) on +
            frame = sub["frame"].to_numpy()[row]
            cp0 = np.where(minus, end[row] - frame - pos, pos - start[row] - frame) % 3
            near = ((sub["up"].to_numpy()[row] & (pos < sub["estart"].to_numpy()[row] + skip))
                    | (sub["down"].to_numpy()[row] & (pos > sub["eend"].to_numpy()[row] - skip)))
            keep = ~near & (base > 0)
            counts += np.bincount(cp0[keep] * 5 + base[keep], minlength=15)
            total += np.bincount(base, minlength=5)
    return counts.reshape(3, 5)[:, 1:], total[1:]


def cds_codon_usage(feats: pl.DataFrame) -> np.ndarray:
    """In-frame codon counts over the spliced CDS of every kept transcript.

    The CDS rows of a transcript are joined 5' -> 3' (transcript sense); the first
    row's ``frame`` bases are skipped and a trailing partial codon is dropped. Codons
    containing N are skipped. GENCODE CDS rows exclude the stop codon, so in-frame stops
    should be ~0 (a check of the frame).

    Returns
    -------
    np.ndarray
        ``int64 (64,)`` counts indexed ``16 * b1 + 4 * b2 + b3`` (``BASE_ORDER`` index).
    """

    cds = feats.filter(pl.col("feature") == "CDS")
    counts = np.zeros(64, dtype=np.int64)
    with h5py.File(GENOME, "r") as f:
        for (chrom,), sub in cds.group_by(["chrom"], maintain_order=True):
            ds = f[chrom]
            assert isinstance(ds, h5py.Dataset)
            seq = ds[:]
            for (_,), tx in sub.group_by(["transcript_id"]):
                minus = tx["strand"][0] == "-"
                tx = tx.sort("start", descending=minus)  # transcript 5' -> 3'
                parts = [seq[s - 1:e] for s, e in zip(tx["start"], tx["end"])]
                orf = np.concatenate([COMPLEMENT[p[::-1]] for p in parts] if minus else parts)
                orf = orf[int(tx["frame"].to_numpy()[0]):]
                codons = orf[:len(orf) // 3 * 3].reshape(-1, 3)
                codons = codons[(codons > 0).all(1)].astype(np.int64) - 1
                counts += np.bincount(codons @ np.array([16, 4, 1]), minlength=64)
    return counts


def to_strings(mat: np.ndarray) -> list[str]:
    """Decode a genome-code matrix into one DNA string per row."""

    return [s.decode() for s in DNA[mat].view(f"S{mat.shape[1]}").ravel()]


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #
def base_counts(mat: np.ndarray) -> np.ndarray:
    """Return ``(n_columns, 4)`` counts of A/C/G/T per column (N ignored)."""

    return np.stack([(mat == code).sum(0) for code in (A, C, G, T)], axis=1)


def codon_pos(pos: np.ndarray, site: str, phase: int) -> np.ndarray:
    """1-based codon position of exon window labels ``pos`` at one ``phase``.

    Donor ``(pos + p) % 3 + 1`` (-1 -> 3 / 1 / 2 for p0 / p1 / p2, e.g. p0 ``ABC|``);
    acceptor ``(pos + p - 1) % 3 + 1`` (+1 -> 1 / 2 / 3, e.g. p0 ``|abc``).
    """

    shift = phase if site == "donor" else phase - 1
    return (pos + shift) % 3 + 1


def period3_amplitude(counts: np.ndarray, idx: np.ndarray) -> tuple[str, float]:
    """Period-3 amplitude: for the most periodic base, max - min of the mean frequency
    over the three ``idx % 3`` column groups.

    Parameters
    ----------
    counts
        ``(n_columns, 4)`` A/C/G/T counts.
    idx
        Contiguous column index (one step per nt) of each row of ``counts``.
    """

    freq = counts / counts.sum(1, keepdims=True)
    means = np.stack([freq[idx % 3 == k].mean(0) for k in range(3)])
    amp = means.max(0) - means.min(0)
    return BASE_ORDER[int(amp.argmax())], float(amp.max())


def to_long(
    counts: np.ndarray, pos: np.ndarray, *, biotype: str, site: str, mode: str,
    phase: int | None = None, cpos: np.ndarray | None = None,
) -> pl.DataFrame:
    """Long table of per-position base counts, frequencies and Wilson 95% CIs."""

    n = np.repeat(counts.sum(1), 4)
    count = counts.ravel()
    safe_n = np.maximum(n, 1)
    lo, hi = proportion_confint(count, safe_n, alpha=0.05, method="wilson")
    empty = n == 0
    return pl.DataFrame({
        "biotype": biotype, "site": site, "mode": mode,
        "pos": np.repeat(pos, 4), "base": np.tile(BASE_ORDER, len(pos)),
        "count": count, "n": n,
        "freq": np.where(empty, np.nan, count / safe_n),
        "ci_lo": np.where(empty, np.nan, lo), "ci_hi": np.where(empty, np.nan, hi),
        "phase": phase, "codon_pos": np.repeat(cpos, 4) if cpos is not None else None,
    }, schema_overrides={"phase": pl.Int64, "codon_pos": pl.Int64})


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_sites(feats: pl.DataFrame, biotype: str, flank: int) -> pl.DataFrame:
    """Annotation -> filtered, deduplicated sites (with ``phase`` for mRNA)."""

    sites = junction_sites(feats.filter(pl.col("feature") == "exon"), flank)
    count = lambda df: dict(df["site"].value_counts().sort("site").iter_rows())  # noqa: E731
    LOGGER.info("junction sites: %s", count(sites))
    sites = sites.filter((pl.col("exon_len") >= flank) & (pl.col("intron_len") >= flank))
    LOGGER.info("after exon_len >= %d & intron_len >= %d: %s", flank, flank, count(sites))

    keys = ["chrom", "strand", "pos", "site"]
    if biotype == "mrna":
        sites = cds_phase(sites, feats.filter(pl.col("feature") == "CDS"))
        LOGGER.info("after exon-side window inside CDS: %s", count(sites))
        n_conf = sites.group_by(keys).agg(pl.col("phase").n_unique()).filter(
            pl.col("phase") > 1).height
        LOGGER.info("sites with conflicting phase across transcripts: %d (first transcript kept)",
                    n_conf)
    else:
        sites = sites.with_columns(phase=pl.lit(None, dtype=pl.Int8))
    sites = sites.sort(keys + ["transcript_id"]).unique(keys, keep="first", maintain_order=True)
    LOGGER.info("after dedup on (chrom, strand, pos, site): %s", count(sites))
    return sites


def build_junctions(feats: pl.DataFrame, biotype: str, flank: int) -> pl.DataFrame:
    """Annotation -> filtered, deduplicated spliced junctions (with ``phase`` for mRNA).

    mRNA junctions are fully coding: both the 5' and the 3' exon window lie inside a
    CDS of the same transcript.
    """

    exons = feats.filter(pl.col("feature") == "exon")
    LOGGER.info("[junction] adjacent exon pairs: %d", exon_pairs(exons).height)
    junc = spliced_junctions(exons, flank)
    LOGGER.info("[junction] after both exons >= %d (no intron filter): %d", flank, junc.height)

    keys = ["chrom", "strand", "left", "right"]
    if biotype == "mrna":
        cds = feats.filter(pl.col("feature") == "CDS")
        junc = cds_phase(junc, cds)
        LOGGER.info("[junction] after 5' exon window inside CDS: %d", junc.height)
        junc = (
            junc.join(cds.select("transcript_id", cstart="start", cend="end"), on="transcript_id")
            .filter((pl.col("cstart") <= pl.col("acc_lo")) & (pl.col("cend") >= pl.col("acc_hi")))
            .drop("cstart", "cend")
        )
        LOGGER.info("[junction] after 3' exon window inside CDS: %d", junc.height)
        n_conf = junc.group_by(keys).agg(pl.col("phase").n_unique()).filter(
            pl.col("phase") > 1).height
        LOGGER.info("[junction] conflicting phase across transcripts: %d (first transcript kept)",
                    n_conf)
    else:
        junc = junc.with_columns(phase=pl.lit(None, dtype=pl.Int8))
    junc = junc.sort(keys + ["transcript_id"]).unique(keys, keep="first", maintain_order=True)
    LOGGER.info("[junction] after dedup on (chrom, strand, left, right): %d", junc.height)
    return junc.sort("chrom", "left", "right")


def log_junction_sanity(junc: pl.DataFrame, jmat: np.ndarray, flank: int) -> None:
    """Log G at -1 / +1, the phase mix (mRNA) and the period-3 amplitude."""

    F = flank
    LOGGER.info("[junction] G at -1 %.2f%%, G at +1 %.2f%%",
                100 * (jmat[:, F - 1] == G).mean(), 100 * (jmat[:, F] == G).mean())
    if not junc["phase"].is_null().all():
        LOGGER.info("[junction] phase mix: %s", ", ".join(
            f"p{p} {pct(int((junc['phase'] == p).sum()), junc.height)}" for p in PHASES))
    # One contiguous 0..2F-1 index across -1|+1 (labels skip 0); |pos| <= 5 left out.
    idx = np.arange(2 * F)
    keep = np.abs(np.concatenate([np.arange(-F, 0), np.arange(1, F + 1)])) >= 6
    base, amp = period3_amplitude(base_counts(jmat)[keep], idx[keep])
    LOGGER.info("[junction] period-3 amplitude (|pos| >= 6, contiguous index): %.3f (%s)",
                amp, base)


def log_sanity(sites: pl.DataFrame, mats: dict[str, np.ndarray], flank: int) -> None:
    """Log consensus dinucleotides, phase mix (mRNA) and the exonic period-3 amplitude."""

    d, a = mats["donor"], mats["acceptor"]
    F = flank
    LOGGER.info("donor +1/+2 = GT: %s; G at +1 %.2f%%, T at +2 %.2f%%, G at -1 %.2f%%",
                pct(int(((d[:, F] == G) & (d[:, F + 1] == T)).sum()), len(d)),
                100 * (d[:, F] == G).mean(), 100 * (d[:, F + 1] == T).mean(),
                100 * (d[:, F - 1] == G).mean())
    LOGGER.info("acceptor -2/-1 = AG: %s; A at -2 %.2f%%, G at -1 %.2f%%",
                pct(int(((a[:, F - 2] == A) & (a[:, F - 1] == G)).sum()), len(a)),
                100 * (a[:, F - 2] == A).mean(), 100 * (a[:, F - 1] == G).mean())

    labels = np.concatenate([np.arange(-F, 0), np.arange(1, F + 1)])
    has_phase = not sites["phase"].is_null().all()
    for site in SITES:
        keep = labels <= -6 if site == "donor" else labels >= 6  # exon, away from consensus
        amps = {"genomic": period3_amplitude(base_counts(mats[site][:, keep]), labels[keep])}
        if has_phase:
            ph = sites.filter(pl.col("site") == site)["phase"].to_numpy()
            LOGGER.info("%s phase mix: %s", site, ", ".join(
                f"p{p} {pct(int((ph == p).sum()), len(ph))}" for p in PHASES))
            for p in PHASES:
                amps[f"p{p}"] = period3_amplitude(base_counts(mats[site][ph == p][:, keep]),
                                                  labels[keep])
        LOGGER.info("%s period-3 amplitude (exon |pos| >= 6): %s", site,
                    ", ".join(f"{k} {amp:.3f} ({base})" for k, (base, amp) in amps.items()))


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--biotype", required=True, choices=sorted(TX_TYPE))
    parser.add_argument("--flank", type=int, default=30, help="window half-width (nt)")
    parser.add_argument("--chroms", default=None,
                        help="comma-separated chromosome subset (smoke tests)")
    parser.add_argument("--outdir", default=str(RUNS / "compute"))
    add_ref_args(parser)
    args = parser.parse_args()
    set_refs(args)

    chroms = CHROMS
    if args.chroms:
        chroms = [c for c in CHROMS if c in set(args.chroms.split(","))]
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    setup_logging(outdir / f"{args.biotype}.compute.log")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("biotype=%s flank=%d gtf=%s genome=%s chroms=%s",
                args.biotype, args.flank, GTF, GENOME, ",".join(chroms))

    F = args.flank
    feats = read_annotation(args.biotype, chroms)
    sites = build_sites(feats, args.biotype, F).sort("site", "chrom", "pos")
    LOGGER.info("sites ready (%.0fs)", time.time() - t0)
    mat = fetch_windows(sites, F)
    LOGGER.info("windows fetched (%.0fs)", time.time() - t0)
    # Windows with N are dropped (in practice the N-masked chrY PARs, copies of chrX).
    has_n = (mat == 0).any(1)
    LOGGER.info("sites with N in window, dropped: %s by chrom %s", pct(int(has_n.sum()), len(mat)),
                dict(sites.filter(has_n)["chrom"].value_counts().sort("chrom").iter_rows()))
    sites, mat = sites.filter(~has_n), mat[~has_n]

    labels = np.concatenate([np.arange(-F, 0), np.arange(1, F + 1)])
    mats, tables = {}, []
    for site in SITES:
        rows = (sites["site"] == site).to_numpy()
        mats[site] = mat[rows]
        tables.append(to_long(base_counts(mats[site]), labels,
                              biotype=args.biotype, site=site, mode="genomic"))
        if args.biotype == "mrna":
            exon = labels < 0 if site == "donor" else labels > 0
            phase = sites.filter(pl.col("site") == site)["phase"].to_numpy()
            for p in PHASES:
                tables.append(to_long(base_counts(mats[site][phase == p][:, exon]), labels[exon],
                                      biotype=args.biotype, site=site, mode="phase", phase=p,
                                      cpos=codon_pos(labels[exon], site, p)))
    pwm = pl.concat(tables)
    log_sanity(sites, mats, F)

    # Spliced (mature-RNA) junctions: 5' exon -F..-1 | 3' exon +1..+F, intron removed.
    junc = build_junctions(feats, args.biotype, F)
    jmat = junction_windows(junc, F)
    has_n = (jmat == 0).any(1)
    LOGGER.info("[junction] with N in window, dropped: %s", pct(int(has_n.sum()), len(jmat)))
    junc, jmat = junc.filter(~has_n), jmat[~has_n]
    log_junction_sanity(junc, jmat, F)
    pwm = pl.concat([pwm, to_long(base_counts(jmat), labels, biotype=args.biotype,
                                  site="junction", mode="spliced")])

    spath = outdir / f"{args.biotype}.sites.parquet"
    jpath = outdir / f"{args.biotype}.junctions.parquet"
    ppath = outdir / f"{args.biotype}.pwm.tsv"
    sites.drop("ex_lo", "ex_hi", "win_lo").with_columns(seq=pl.Series(to_strings(mat))) \
        .write_parquet(spath)
    junc.select("chrom", "strand", "left", "right", "gene_id", "transcript_id", "intron_len",
                "phase", seq=pl.Series(to_strings(jmat))).write_parquet(jpath)
    pwm.write_csv(ppath, separator="\t")
    LOGGER.info("wrote %s (%d sites), %s (%d junctions) and %s (%d rows)", spath, sites.height,
                jpath, junc.height, ppath, pwm.height)

    if args.biotype == "mrna":  # pooled codon PWM: whole CDS minus SPLICE_SKIP nt per site
        codon, total = cds_codon_counts(feats, SPLICE_SKIP)
        kept = codon.sum(0)
        comp = lambda c: ", ".join(f"{b} {x / c.sum():.4f}" for b, x in zip(BASE_ORDER, c))  # noqa: E731
        LOGGER.info("CDS composition: all %s bases %s; %s kept after skipping %d nt at splice "
                    "sites %s", f"{total.sum():,}", comp(total), pct(int(kept.sum()), int(total.sum())),
                    SPLICE_SKIP, comp(kept))
        gc = (codon[:, 1] + codon[:, 2]) / codon.sum(1)  # C + G
        LOGGER.info("CDS GC by codon position: GC1 %.3f, GC2 %.3f, GC3 %.3f", *gc)
        cpath = outdir / "mrna.cds_codon.tsv"
        pl.DataFrame({"codon_pos": np.repeat([1, 2, 3], 4), "base": list(BASE_ORDER) * 3,
                      "count": codon.ravel(), "skip": SPLICE_SKIP}).write_csv(cpath, separator="\t")
        LOGGER.info("wrote %s", cpath)

        # In-frame codon usage (the +-1 offset-shuffle schematic); stops check the frame.
        usage = cds_codon_usage(feats)
        names = ["".join(c) for c in itertools.product(BASE_ORDER, repeat=3)]
        n_stop = sum(int(n) for c, n in zip(names, usage) if c in ("UAA", "UAG", "UGA"))
        LOGGER.info("CDS codon usage: %s codons; in-frame stops %s", f"{usage.sum():,}",
                    pct(n_stop, int(usage.sum())))
        upath = outdir / "mrna.cds_codon_usage.tsv"
        pl.DataFrame({"codon": names, "count": usage}).write_csv(upath, separator="\t")
        LOGGER.info("wrote %s", upath)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
