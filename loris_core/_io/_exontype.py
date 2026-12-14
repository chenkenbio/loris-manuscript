#!/usr/bin/env python3
"""Fork-safe reader for the packed exon-type track (M1 coding-vs-noncoding adversary).

Near-copy of :class:`loris_core._io._orf.ORFTrackH5` for the coarser exon-type track
built by ``dev/adversarial_pangolin/pipeline/build_exontype_track.py``. Each strand's
nibble stores a plain value in ``{0, 1, 2}`` (``0`` non-exon, ``1`` non-coding exon,
``2`` CDS) rather than the ORF track's OR-accumulated codon-position bitmask, so the
decode is a single nibble select (no per-bit unpacking).

Packed byte = ``(plus_nibble << 4) | minus_nibble``. Same fork-safe per-PID handle
reopen and clamp/pad slice logic as ``ORFTrackH5`` (usable inside DataLoader workers).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from loris_core._io._orf import _clamp_pad, _expand_path

#: Nibble value meanings (documented here + as the built track's ``value_layout`` attr).
NON_EXON = 0
NONCODING_EXON = 1
CDS = 2


class ExonTypeTrackH5:
    """Fork-safe reader for the packed exon-type track.

    Parameters
    ----------
    h5_file : str or Path
        HDF5 file produced by ``build_exontype_track.py``. Each chromosome dataset is
        a ``uint8`` array of packed nibbles ``(plus_nibble << 4) | minus_nibble``,
        each nibble in ``{0, 1, 2}``.
    """

    def __init__(self, h5_file: str | Path):
        self.path = _expand_path(h5_file)
        self._fp: h5py.File | None = None
        self._pid: int | None = None
        with h5py.File(self.path, "r") as handle:
            self.chrom_sizes = {c: handle[c].shape[0] for c in handle.keys()}
            self.encoding = handle.attrs.get("encoding", "")

    def close(self) -> None:
        """Close the open HDF5 handle, if any."""
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    @property
    def fp(self) -> h5py.File:
        """Return an HDF5 handle valid for the current process (fork-safe)."""
        if self._fp is None or self._pid != os.getpid():
            self.close()
            self._fp = h5py.File(self.path, "r")
            self._pid = os.getpid()
        return self._fp

    def resolve_chrom(self, chrom: str) -> str:
        """Resolve ``chr`` and non-``chr`` chromosome aliases."""
        chrom = str(chrom)
        if chrom in self.chrom_sizes:
            return chrom
        if chrom.startswith("chr") and chrom[3:] in self.chrom_sizes:
            return chrom[3:]
        prefixed = f"chr{chrom}"
        if prefixed in self.chrom_sizes:
            return prefixed
        raise KeyError(chrom)

    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        strand: str = "+",
        *,
        reverse: bool = False,
    ) -> np.ndarray:
        """Return per-base exon-type labels for one strand.

        Coordinates are 0-based half-open. Out-of-bounds positions are padded with
        ``0`` (non-exon).

        Parameters
        ----------
        chrom : str
            Chromosome name (``chr``/non-``chr`` aliases resolved).
        start, end : int
            0-based half-open interval.
        strand : {"+", "-"}
            Which strand's nibble to decode (``"+"`` = high nibble, ``"-"`` = low).
        reverse : bool
            If True, flip the output with a plain ``[::-1]`` (to return a ``-`` gene
            in 5'->3' orientation). Never base-complements (there is nothing to
            complement -- these are exon-type codes, not bases).

        Returns
        -------
        numpy.ndarray, shape ``(seq_len,)``, uint8
            Exon-type value per base in ``{0, 1, 2}`` for ``strand``.
        """
        if strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {strand!r}")
        if end <= start:
            raise ValueError(f"empty or negative interval: {chrom}:{start}-{end}")
        chrom = self.resolve_chrom(chrom)
        chrom_size = self.chrom_sizes[chrom]
        s, e, left_pad, right_pad = _clamp_pad(int(start), int(end), 0, chrom_size)
        packed = (
            np.asarray(self.fp[chrom][s:e], dtype=np.uint8)
            if e > s
            else np.empty(0, dtype=np.uint8)
        )
        if left_pad or right_pad:
            packed = np.pad(packed, (left_pad, right_pad), constant_values=0)

        # Strand select: '+' lives in the high nibble, '-' in the low nibble.
        label = ((packed >> np.uint8(4)) & np.uint8(0xF)) if strand == "+" else (
            packed & np.uint8(0xF)
        )
        if reverse:
            label = label[::-1]
        return np.ascontiguousarray(label)
