#!/usr/bin/env python3
"""Stop-codon gain of the clean-CDS OpenSplice deletions (compute step of ``--no-stop``).

For every deletion whose ``frame_class`` (``deletion_frame.parquet`` in ``deletions.SRC``) is
clean CDS (aligned / straddling / frameshift, all lengths), read the exon in transcript
orientation (GRCh38, reverse complement on -; the exon is 0-based **closed**
``[exon_start, exon_end]``, i.e. ``[exon_start, exon_end + 1)``), delete the 0-based span
``[del_start, del_start + del_len)`` and read the alt codons from ``c``, the start of the
codon holding the 5′ deleted base (``c = t0 - (first_phase - 1)``, ``t0`` = that base's
exon index), to the exon end:

* frameshift (1 nt): stop gain = a TAA / TAG / TGA anywhere in the shifted frame before the
  exon end (a premature stop codon: the reporter frame past the exon is unknown);
* straddling (3 nt codon-offset): stop gain = the junction codon is a stop;
* aligned (3 nt codon-aligned): False (whole codons removed, no new codon).

Undetermined (``stop_gain`` null): ``c < 0`` (the junction codon starts upstream of the
exon), the junction codon is not complete in the exon, or the deletion is not inside the
exon (CDS of another isoform; none of the exonic 1 nt / 3 nt deletions). Asserts that
``ref[1:]`` (VCF anchor dropped) is the genome at the deleted span and that the ORF track
(GENCODE v46, ``pipeline/assign_deletion_frame.py``'s; nibble ``byte >> 4`` on +,
``byte & 15`` on -) puts the 5′ deleted base at codon position ``first_phase``. Checks the
exon convention: the 2 intron nt next to each end of ``[exon_start, exon_end]`` should be the
AG acceptor / GT donor (in transcript orientation) of almost every OpenSplice exon.

Writes ``data/stop_gain/stop_gain.tsv`` (``deletions.STOP_GAIN``): variant_id, frame_class,
stop_gain, stop_codon_idx (first stop among the scanned codons, 0 = junction codon),
n_codons (alt codons scanned: frameshift c -> exon end, straddling 1, aligned 0).

``--exact`` (csp052): ``--src`` / ``--out`` default to ``../exact_inputs.py``'s ``SRC`` /
``STOP_GAIN`` (GNAO1_e2 donor fixed), the table ``deletions.use_exact`` reads.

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
import pyfaidx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deletion_bias"))  # release copy: deletions.py
from deletions import SRC, STOP_GAIN, partition_expr  # noqa: E402

LOGGER = logging.getLogger("stop_gain")
GENOME = "~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa"
ORF_H5 = "/data1/Documents/cisplice/cisplice-data/data/ORF/gencode.v46.ORF.GRCh38.h5"
CLEAN_CDS = ("aligned", "straddling", "frameshift")
STOPS = frozenset({"TAA", "TAG", "TGA"})
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def exon_track(fa: pyfaidx.Fasta, orf: h5py.File, chrom: str, start: int, end: int,
               strand: str) -> tuple[str, str, np.ndarray]:
    """Genomic and transcript-oriented sequence of exon ``[start, end)`` and its ORF nibble.

    Returns
    -------
    tuple
        Plus-strand sequence, transcript-oriented sequence and the ``strand`` ORF nibble in
        transcript order (bit0..2 = codon position 1..3, bit3 = stop codon).
    """

    seq = str(fa[chrom][start:end]).upper()
    byte = np.asarray(orf[chrom][start:end])
    if strand == "+":
        return seq, seq, byte >> 4
    return seq, seq.translate(COMPLEMENT)[::-1], (byte & 15)[::-1]


def site_dinucleotides(fa: pyfaidx.Fasta, chrom: str, start: int, end: int,
                       strand: str) -> tuple[str, str]:
    """Acceptor and donor dinucleotides of exon ``[start, end)`` (intron nt, transcript order).

    Returns
    -------
    tuple
        ``(acceptor, donor)``: the 2 intron nt 5′ and 3′ of the exon (AG / GT if canonical).
    """

    left = str(fa[chrom][start - 2:start]).upper()
    right = str(fa[chrom][end:end + 2]).upper()
    if strand == "+":
        return left, right
    return right.translate(COMPLEMENT)[::-1], left.translate(COMPLEMENT)[::-1]


def scan_stop(seq: str, t0: int, length: int, first_phase: int,
              frame_class: str) -> tuple[bool | None, int | None, int]:
    """Stop-codon gain of one deletion, in transcript orientation.

    Parameters
    ----------
    seq
        Exon sequence, 5′ -> 3′.
    t0, length
        Exon index of the 5′ deleted base and the deletion length.
    first_phase
        Codon position (1-based) of the 5′ deleted base.
    frame_class
        ``"aligned"``, ``"straddling"`` or ``"frameshift"``.

    Returns
    -------
    tuple
        ``(stop_gain, stop_codon_idx, n_codons)``; ``stop_gain`` is None if undetermined.
    """

    if frame_class == "aligned":  # whole codons removed: no new codon
        return False, None, 0
    c = t0 - (first_phase - 1)  # start of the junction codon
    alt = seq[:t0] + seq[t0 + length:]
    if c < 0 or c + 3 > len(alt):  # junction codon not complete in the exon
        return None, None, 0
    codons = [alt[i:i + 3] for i in range(c, len(alt) - 2, 3)]
    if frame_class == "straddling":  # in frame: only the junction codon is new
        codons = codons[:1]
    idx = next((i for i, codon in enumerate(codons) if codon in STOPS), None)
    return idx is not None, idx, len(codons)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", default=None,
                        help=f"eval_opensplice_del/inputs dir of the analysis repo (default "
                             f"{SRC}; --exact: exact_inputs.SRC)")
    parser.add_argument("--genome", default=GENOME, help="GRCh38 FASTA (+ .fai)")
    parser.add_argument("--orf-h5", default=ORF_H5, help="GENCODE ORF / codon-phase track")
    parser.add_argument("--out", default=None,
                        help=f"output TSV (default {STOP_GAIN}; --exact: exact_inputs.STOP_GAIN)")
    parser.add_argument("--exact", action="store_true",
                        help="csp052 exact-site labels: --src / --out default to "
                             "../exact_inputs.py SRC / STOP_GAIN")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t_start = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    if args.exact:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))  # release copy
        import exact_inputs
        exact_inputs.check()
        defaults = (exact_inputs.SRC, exact_inputs.STOP_GAIN)
    else:
        defaults = (SRC, STOP_GAIN)
    args.src = str(defaults[0]) if args.src is None else args.src
    args.out = str(defaults[1]) if args.out is None else args.out
    LOGGER.info("src: %s; out: %s", args.src, args.out)

    src = Path(os.path.expanduser(args.src))
    frame = pl.read_parquet(src / "deletion_frame.parquet",
                            columns=["variant_key", "frame_class", "first_phase"])
    table = pl.read_parquet(src / "opensplice.mpra.partitioned.parquet",
                            columns=["variant_id", "chrom", "strand", "ref", "del_start",
                                     "del_len", "exon_start", "exon_end", "dist_to_acceptor",
                                     "dist_to_donor"])
    fa = pyfaidx.Fasta(os.path.expanduser(args.genome))
    # exon convention: [exon_start, exon_end] closed, so the AG / GT sit just outside it
    exon_keys = table.select("chrom", "exon_start", "exon_end", "strand").unique()
    sites = [site_dinucleotides(fa, c, s, e + 1, st) for c, s, e, st in exon_keys.iter_rows()]
    n_ag, n_gt = sum(a == "AG" for a, _ in sites), sum(d == "GT" for _, d in sites)
    LOGGER.info("exon [exon_start, exon_end] (0-based, closed): AG acceptor %d, GT donor %d "
                "of %d exons", n_ag, n_gt, len(sites))
    assert min(n_ag, n_gt) >= 0.95 * len(sites), "exon coordinates: unexpected convention"
    dels = (
        table.filter(pl.col("del_len") > 0)
        .join(frame, left_on="variant_id", right_on="variant_key", how="inner",
              validate="1:1")
        .filter(pl.col("frame_class").is_in(CLEAN_CDS))
    )
    LOGGER.info("clean-CDS deletions: %s", f"{dels.height:,}")

    exons: dict[tuple[str, int, int, str], tuple[str, str, np.ndarray]] = {}
    rows = []
    n_off = 0
    with h5py.File(os.path.expanduser(args.orf_h5), "r") as orf:
        for r in dels.iter_rows(named=True):
            key = (r["chrom"], r["exon_start"], r["exon_end"] + 1, r["strand"])  # half-open
            if key not in exons:
                exons[key] = exon_track(fa, orf, *key)
            gseq, seq, nib = exons[key]
            g0, length = r["del_start"] - r["exon_start"], r["del_len"]
            if g0 < 0 or g0 + length > len(gseq):  # CDS of another isoform, off this exon
                rows.append((r["variant_id"], r["frame_class"], None, None, 0))
                n_off += 1
                continue
            assert gseq[g0:g0 + length] == r["ref"][1:].upper(), f"{r['variant_id']}: ref"
            t0 = g0 if r["strand"] == "+" else len(gseq) - g0 - length
            assert nib[t0] & 7 == 1 << (r["first_phase"] - 1), f"{r['variant_id']}: phase"
            rows.append((r["variant_id"], r["frame_class"],
                         *scan_stop(seq, t0, length, r["first_phase"], r["frame_class"])))
    LOGGER.info("%s exons read; %s deletions not inside their exon (undetermined)",
                f"{len(exons):,}", f"{n_off:,}")
    out = pl.DataFrame(rows, schema={"variant_id": pl.String, "frame_class": pl.String,
                                     "stop_gain": pl.Boolean, "stop_codon_idx": pl.Int32,
                                     "n_codons": pl.Int32}, orient="row")

    log = out.join(dels.select("variant_id", "del_len", partition_expr().alias("region")),
                   on="variant_id")
    with pl.Config(tbl_rows=60):
        LOGGER.info("del_len x frame_class x stop_gain (null = undetermined):\n%s",
                    log.group_by("del_len", "frame_class", "stop_gain").len()
                    .sort("del_len", "frame_class", "stop_gain", nulls_last=True))
        LOGGER.info("stop-gain rate per MaxEntScan region (determined deletions):\n%s",
                    log.group_by("region", "del_len", "frame_class")
                    .agg(pl.len().alias("n"), pl.col("stop_gain").null_count().alias("n_null"),
                         pl.col("stop_gain").mean().alias("frac_stop"),
                         pl.col("stop_codon_idx").median().alias("median_stop_idx"),
                         pl.col("n_codons").median().alias("median_n_codons"))
                    .sort("region", "del_len", "frame_class"))
    path = Path(os.path.expanduser(args.out))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort("variant_id").write_csv(path, separator="\t")
    LOGGER.info("wrote %s (%s rows); done in %.1fs", path, f"{out.height:,}",
                time.time() - t_start)


if __name__ == "__main__":
    main()
