#!/usr/bin/env python3
r"""Encode a FASTA genome into the integer-code HDF5 read by :class:`GenomeH5`.

The loris_core datasets read sequence from a genome ``*.fa.h5`` that stores **one
``uint8`` dataset per chromosome** (dataset name == chromosome name), with integer
codes ``N/A/C/G/T = 0/1/2/3/4`` (see :mod:`loris_core._io._genome`). The repo ships
only the *reader*; this module is the matching *encoder*, added so mouse (and any
other) genomes can be built with the same on-disk contract as the pre-existing
``GRCh37``/``GRCh38`` H5s.

Contract (must match the reader exactly)
----------------------------------------
* Codes: ``N->0, A->1, C->2, G->3, T->4``. Case-insensitive (soft-masked lowercase
  ``acgt`` map to the same codes). **Every** other symbol -- IUPAC ambiguity codes
  (``R``, ``Y``, ...), gaps, etc. -- maps to ``0`` (``N``). This is required, not
  cosmetic: the reader's reverse-complement table
  (:data:`loris_core._io._genome._RC`) has only 5 entries, so any code ``> 4`` would
  index out of bounds on a ``-``-strand fetch.
* One ``uint8`` dataset per contig, **lzf**-compressed (per project I/O convention),
  chunked for random-window reads.

Usage
-----
``python -m loris_core.datasets.encode_genome --fasta genome.fa -o genome.fa.h5``
optionally ``--chroms chr1 chr2 ...`` to restrict, and ``--verify N`` to compare
``N`` random windows (both strands) against pysam before declaring success.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pysam

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

#: 256-entry ASCII -> code lookup (default 0 == N); only A/C/G/T (both cases) differ.
_CODE_LUT = np.zeros(256, dtype=np.uint8)
for _base, _code in {"A": 1, "C": 2, "G": 3, "T": 4}.items():
    _CODE_LUT[ord(_base)] = _code
    _CODE_LUT[ord(_base.lower())] = _code


def expand_path(path: str | Path) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def encode_sequence(seq: str) -> np.ndarray:
    """Map a nucleotide string to ``uint8`` codes ``N/A/C/G/T = 0/1/2/3/4``.

    Case-insensitive; any non-``ACGT`` symbol (IUPAC ambiguity, ``N``, gaps) maps
    to ``0`` (``N``), keeping every code in ``{0, 1, 2, 3, 4}`` as the reader requires.
    """
    raw = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
    return _CODE_LUT[raw]


def encode_genome(
    fasta: str,
    output: str,
    chroms: list[str] | None = None,
    compression: str = "lzf",
) -> None:
    """Encode a FASTA into a per-chromosome ``uint8`` HDF5 matching :class:`GenomeH5`.

    Parameters
    ----------
    fasta : str
        Input FASTA (``.fai`` index is created by pysam if missing).
    output : str
        Destination ``*.fa.h5`` path (overwritten if present).
    chroms : list of str, optional
        Restrict to these contigs (in this order). ``None`` (default) encodes every
        contig in the FASTA index, in FASTA order.
    compression : str, default "lzf"
        h5py dataset compression (project convention: ``lzf``).
    """
    fasta = expand_path(fasta)
    output = expand_path(output)
    fa = pysam.FastaFile(fasta)
    names = list(fa.references)
    if chroms is not None:
        missing = [c for c in chroms if c not in set(names)]
        if missing:
            raise ValueError(f"requested contigs absent from {fasta}: {missing}")
        names = list(chroms)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    logger.info("encoding %d contigs from %s -> %s (compression=%s)",
                len(names), fasta, output, compression)
    with h5py.File(output, "w") as h5:
        for i, chrom in enumerate(names, start=1):
            t0 = time.time()
            codes = encode_sequence(fa.fetch(chrom))
            # chunk ~1 Mb so random windows read one/few chunks, not the whole contig.
            chunk = (min(codes.shape[0], 1_000_000),) if codes.shape[0] else None
            h5.create_dataset(
                chrom, data=codes, dtype="uint8",
                compression=compression, chunks=chunk,
            )
            logger.info("  [%d/%d] %-16s len=%d  %.1fs", i, len(names), chrom,
                        codes.shape[0], time.time() - t0)
    fa.close()
    logger.info("wrote %s", output)


def verify(fasta: str, output: str, n_windows: int, seed: int = 0) -> None:
    """Compare ``n_windows`` random windows (both strands) against pysam.

    Fails loudly (``AssertionError``) on any mismatch. Reuses the production reader
    :class:`loris_core._io._genome.GenomeH5` so the check exercises the exact fetch path
    the datasets use, including the reverse-complement branch.
    """
    from loris_core._io._genome import GenomeH5

    fasta = expand_path(fasta)
    output = expand_path(output)
    fa = pysam.FastaFile(fasta)
    reader = GenomeH5(output)
    rng = np.random.default_rng(seed)
    # code -> base for the plus strand; RC handled by comparing to pysam's own RC.
    code_to_base = np.array(list("NACGT"))
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}

    checked = 0
    for chrom in reader.chroms:
        if chrom not in set(fa.references):
            continue
        size = reader.chromsizes[chrom]
        if size < 200:
            continue
        for _ in range(max(1, n_windows // max(1, len(reader.chroms)))):
            length = int(rng.integers(50, min(2000, size)))
            start = int(rng.integers(0, size - length))
            end = start + length
            ref = fa.fetch(chrom, start, end).upper()
            # normalise pysam ref to the same {N,A,C,G,T} alphabet the encoder uses.
            ref = "".join(b if b in "ACGT" else "N" for b in ref)

            plus = "".join(code_to_base[reader.fetch(chrom, start, end)])
            assert plus == ref, f"{chrom}:{start}-{end} + mismatch\n  h5 ={plus}\n  fa ={ref}"

            minus = "".join(code_to_base[reader.fetch(chrom, start, end, reverse=True)])
            ref_rc = "".join(comp[b] for b in reversed(ref))
            assert minus == ref_rc, f"{chrom}:{start}-{end} - mismatch\n  h5 ={minus}\n  fa ={ref_rc}"
            checked += 1
    fa.close()
    logger.info("verify OK: %d random windows match pysam on both strands", checked)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Encode a FASTA into the integer-code HDF5 read by GenomeH5.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--fasta", required=True, type=expand_path, help="input genome FASTA")
    p.add_argument("-o", "--output", required=True, type=expand_path, help="output *.fa.h5")
    p.add_argument("--chroms", nargs="+", default=None,
                   help="restrict to these contigs (default: all contigs in the FASTA)")
    p.add_argument("--compression", default="lzf", help="h5py compression (default: lzf)")
    p.add_argument("--verify", type=int, default=0, metavar="N",
                   help="after building, compare N random windows vs pysam (both strands)")
    p.add_argument("--verify-only", action="store_true",
                   help="skip building; only run --verify against an existing H5")
    return p.parse_args()


def main() -> None:
    """CLI entry point: encode a genome FASTA (and optionally verify)."""
    args = parse_args()
    t0 = time.time()
    logger.info("cwd: %s", os.getcwd())
    logger.info("cmd: %s", " ".join(sys.argv))
    if not args.verify_only:
        encode_genome(args.fasta, args.output, chroms=args.chroms, compression=args.compression)
    if args.verify or args.verify_only:
        verify(args.fasta, args.output, n_windows=max(args.verify, 100))
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
