#!/usr/bin/env python3
"""Genome FASTA -> the integer-encoded HDF5 the periodicity scripts read (``--genome``).

One uint8 dataset per sequence (name = the FASTA header up to the first space), bases
N/A/C/G/T = 0/1/2/3/4, case-insensitive; any other character (IUPAC codes) -> 0, as N.
lzf compression. Plain or gzipped FASTA. Used for the GENCODE primary assemblies
(``GRCh37.primary_assembly.genome.fa.gz`` of release 19 / v50lift37 and
``GRCh38.primary_assembly.genome.fa.gz`` of v50).

Usage::

    python fasta_to_h5.py GRCh38.primary_assembly.genome.fa.gz GRCh38.primary_assembly.genome.fa.h5

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from typing import IO, Iterator

import h5py
import numpy as np

LOGGER = logging.getLogger("fasta_to_h5")
LUT = np.zeros(256, dtype=np.uint8)  # byte -> code; anything else = 0 (N)
for i, b in enumerate(b"ACGT", start=1):
    LUT[b] = LUT[b + 32] = i  # upper and lower case


def read_fasta(handle: IO[bytes]) -> Iterator[tuple[str, bytes]]:
    """Yield ``(name, sequence)`` per FASTA record (name = header up to the first space)."""

    name, chunks = None, []
    for line in handle:
        if line.startswith(b">"):
            if name is not None:
                yield name, b"".join(chunks)
            name, chunks = line[1:].split()[0].decode(), []
        else:
            chunks.append(line.rstrip())
    if name is not None:
        yield name, b"".join(chunks)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fasta", help="genome FASTA (.fa or .fa.gz)")
    parser.add_argument("out", help="output HDF5")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s | cwd: %s", " ".join(map(shlex.quote, sys.argv)), os.getcwd())
    fasta = Path(os.path.expandvars(os.path.expanduser(args.fasta)))
    out = Path(os.path.expandvars(os.path.expanduser(args.out)))
    opener = gzip.open if fasta.suffix == ".gz" else open
    with opener(fasta, "rb") as fh, h5py.File(out, "w") as f:
        for name, seq in read_fasta(fh):
            f.create_dataset(name, data=LUT[np.frombuffer(seq, dtype=np.uint8)],
                             compression="lzf")
            LOGGER.info("%s: %d nt", name, len(seq))
    LOGGER.info("wrote %s in %.0fs", out, time.time() - t0)


if __name__ == "__main__":
    main()
