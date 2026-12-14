#!/usr/bin/env python3
"""Fork-safe reader for dense per-base signal HDF5 tracks (e.g. ChIP-seq fold change).

The file layout is the one written by ``seedat bw2h5 -r 1``: one 1-D float dataset per
chromosome at the file root, index = 0-based genomic position (bigWig no-data bases
are already ``NaN`` in the file). Unlike the ORF / exon-type readers (which pad with a
real class value), positions outside ``[0, chrom_size)`` or on a chromosome absent
from the file also come back as ``NaN`` so downstream losses can mask them.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from loris_core._io._orf import _clamp_pad, _expand_path


class SignalTrackH5:
    """Fork-safe reader for a per-base signal HDF5 (one 1-D dataset per chrom).

    Parameters
    ----------
    h5_file : str or Path
        HDF5 file with one 1-D numeric dataset per chromosome at the root.
    """

    def __init__(self, h5_file: str | Path):
        self.path = _expand_path(h5_file)
        self._fp: h5py.File | None = None
        self._pid: int | None = None
        with h5py.File(self.path, "r") as handle:
            self.chrom_sizes = {c: handle[c].shape[0] for c in handle.keys()}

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

    def fetch(self, chrom: str, start: int, end: int, *, reverse: bool = False) -> np.ndarray:
        """Return the float32 signal over ``[start, end)`` (0-based half-open).

        Parameters
        ----------
        chrom : str
            Chromosome name; a name absent from the file yields all-``NaN``.
        start, end : int
            0-based half-open interval; positions outside ``[0, chrom_size)`` are ``NaN``.
        reverse : bool
            If True, flip the output (``[::-1]``) to return a ``-`` gene 5'->3'.

        Returns
        -------
        numpy.ndarray, shape ``(end - start,)``, float32
        """
        if end <= start:
            raise ValueError(f"empty or negative interval: {chrom}:{start}-{end}")
        out = np.full(int(end) - int(start), np.nan, dtype=np.float32)
        if chrom in self.chrom_sizes:
            s, e, left_pad, _ = _clamp_pad(int(start), int(end), 0, self.chrom_sizes[chrom])
            if e > s:
                out[left_pad:left_pad + e - s] = self.fp[chrom][s:e]
        return out[::-1].copy() if reverse else out
