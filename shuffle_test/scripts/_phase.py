#!/usr/bin/env python3
r"""Vendored sense-oriented codon-phase decoder for the GENCODE ORF track.

A byte-for-byte copy of ``fetch_phase`` from
``analysis/bias_of_mRNA_based_models/embedding_phase_probe/orf_reader.py`` (itself the
clean decoder over the ORF HDF5 built by ``cisplice-data``'s ``build_orf_track.py``).
It is vendored here so the skill is self-contained: both ``build_exon_set.py`` and
``run_shuffle_test.py`` import a single, stable phase decoder rather than reaching into
a sibling analysis directory that may move.

The ORF HDF5 (``gencode.v46.ORF.GRCh38.h5``) stores one ``uint8`` dataset per
chromosome, 0-based half-open, packed ``(plus_nibble << 4) | minus_nibble``. Each
4-bit strand nibble OR-accumulates codon-position bits over every transcript::

    bit 1 (0b0001) -> 1st base in codon   (phase 0)
    bit 2 (0b0010) -> 2nd base in codon   (phase 1)
    bit 4 (0b0100) -> 3rd base in codon   (phase 2)
    bit 8 (0b1000) -> stop codon
    0                -> non-coding on that strand

Because bits are OR-accumulated across isoforms, a base can carry two position bits
(isoform disagreement) -- genuinely phase-ambiguous. Only **single-bit, non-stop**
bases get a phase in ``{0, 1, 2}``; everything else is ``-1``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np

#: 3-bit position patterns with more than one bit set (multi-transcript disagreement).
_MULTI_BIT = np.array([3, 5, 6, 7], dtype=np.uint8)


@dataclass(frozen=True)
class PhaseTrack:
    """Sense-oriented per-base codon-phase decode over one interval.

    Attributes
    ----------
    phase : numpy.ndarray of int8
        ``{0, 1, 2}`` for unambiguous single-bit non-stop coding bases, else ``-1``.
    ambiguous : numpy.ndarray of bool
        ``True`` where more than one codon-position bit is set (isoform disagreement).
    stop : numpy.ndarray of bool
        ``True`` where the stop-codon bit (8) is set.
    """

    phase: np.ndarray
    ambiguous: np.ndarray
    stop: np.ndarray


def fetch_phase(orf: h5py.File, chrom: str, start0: int, end0: int, strand: str) -> PhaseTrack:
    """Decode codon phase over ``[start0, end0)`` in **sense** (5'->3') orientation.

    Parameters
    ----------
    orf : h5py.File
        Open handle to the ORF track HDF5.
    chrom : str
        Chromosome / contig name (a dataset key in ``orf``).
    start0, end0 : int
        0-based half-open interval on the forward strand.
    strand : {"+", "-"}
        Coding strand. ``+`` reads the high nibble in forward order; ``-`` reads the
        low nibble and then reverses (a plain flip -- no complement, the nibble already
        encodes strand-specific codon position).

    Returns
    -------
    PhaseTrack
        Arrays of length ``end0 - start0`` in sense orientation.
    """
    if strand not in ("+", "-"):
        raise ValueError(f"invalid strand: {strand!r}")
    raw = np.asarray(orf[chrom][start0:end0], dtype=np.uint8)   # forward order
    nibble = (raw >> 4) if strand == "+" else (raw & 0x0F)
    if strand == "-":
        nibble = nibble[::-1]                                   # sense = plain flip
    posbits = nibble & 0x07
    stop = (nibble & 0x08) != 0
    ambiguous = np.isin(posbits, _MULTI_BIT)
    phase = np.full(nibble.shape, -1, dtype=np.int8)
    phase[posbits == 1] = 0
    phase[posbits == 2] = 1
    phase[posbits == 4] = 2
    phase[stop | ambiguous] = -1                                # keep single-bit non-stop only
    return PhaseTrack(
        phase=np.ascontiguousarray(phase),
        ambiguous=np.ascontiguousarray(ambiguous),
        stop=np.ascontiguousarray(stop),
    )
