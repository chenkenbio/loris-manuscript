#!/usr/bin/env python3
"""Fork-safe reader for the packed ORF / codon-phase marker track.

Vendored from the predecessor ``tsplice`` project (``tsplice.data.orf_track``);
``import tsplice`` is unavailable in this environment, so the reader is re-homed
here with no ``tsplice`` dependency (it never had one -- the copy is verbatim apart
from this docstring). Decodes the ``uint8`` track built by ``data/ORF/build_orf_track.py``
on the fly with bit operations, selecting the requested strand's 4-bit nibble.
Mirrors :class:`loris_core._io._genome.GenomeH5` for clamp/pad slice logic and its
fork-safe per-PID handle reopen (so it is usable inside DataLoader workers).

Packed byte = ``(plus_nibble << 4) | minus_nibble``; each nibble::

    bit0 (1)  1st position in codon
    bit1 (2)  2nd position in codon
    bit2 (4)  3rd position in codon
    bit3 (8)  stop codon (in addition to its codon-position bit)

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, overload

import h5py
import numpy as np


def _expand_path(path: str | Path) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def _clamp_pad(start: int, end: int, lo: int, hi: int) -> tuple[int, int, int, int]:
    """Clamp ``[start, end)`` to ``[lo, hi)`` and return left/right pad widths.

    Positions outside ``[lo, hi)`` become zero-padding (non-coding), matching the
    N-padding convention of :class:`loris_core._io._genome.GenomeH5`.
    """
    target = end - start
    left_pad = right_pad = 0
    if end <= lo:
        right_pad = target
        start = end = lo
    elif start >= hi:
        left_pad = target
        start = end = hi
    else:
        if start < lo:
            left_pad = lo - start
            start = lo
        if end > hi:
            right_pad = end - hi
            end = hi
    assert (end - start) + left_pad + right_pad == target
    return start, end, left_pad, right_pad


class ORFTrackH5:
    """Fork-safe reader for the packed ORF codon-phase marker track.

    Parameters
    ----------
    h5_file : str or Path
        HDF5 file produced by ``build_orf_track.py``. Each chromosome dataset is a
        ``uint8`` array of packed nibbles ``(plus_nibble << 4) | minus_nibble``.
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

    @overload
    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        strand: str = ...,
        *,
        ignore_stop_codon: bool = ...,
        return_stop_codon: Literal[False] = ...,
        reverse: bool = ...,
    ) -> np.ndarray: ...

    @overload
    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        strand: str = ...,
        *,
        ignore_stop_codon: bool = ...,
        return_stop_codon: Literal[True],
        reverse: bool = ...,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        strand: str = "+",
        *,
        ignore_stop_codon: bool = False,
        return_stop_codon: bool = False,
        reverse: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return per-base ORF codon-position labels for one strand.

        Coordinates are 0-based half-open. Out-of-bounds positions are padded with
        ``0`` (non-coding). Decoding is fully vectorized over the sliced window.

        Parameters
        ----------
        chrom : str
            Chromosome name (``chr``/non-``chr`` aliases resolved).
        start, end : int
            0-based half-open interval.
        strand : {"+", "-"}
            Which strand's nibble to decode (``"+"`` = high nibble, ``"-"`` = low).
        ignore_stop_codon : bool
            If True, bases with the stop-flag bit set are zeroed (treated as
            non-coding). Caveat: a base that is a stop for one transcript **and** a
            normal CDS position for another overlapping transcript is fully zeroed
            -- OR-accumulated storage cannot subtract a single transcript's
            contribution (rare).
        return_stop_codon : bool
            If True, also return the per-base stop-codon flag array.
        reverse : bool
            If True, flip the output with a plain ``[::-1]`` (to return a ``-``
            gene in 5'->3' orientation). Never base-complements.

        Returns
        -------
        orf_label : numpy.ndarray, shape ``(seq_len, 3)``, uint8
            Multi-hot codon position ``[1st, 2nd, 3rd]`` for ``strand``.
        stop_codon_label : numpy.ndarray, shape ``(seq_len, 1)``, uint8
            Returned only if ``return_stop_codon``; ``1`` where the base is a stop
            codon on ``strand``.
        """
        if strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {strand!r}")
        if end <= start:
            raise ValueError(f"empty or negative interval: {chrom}:{start}-{end}")
        seq_len = int(end) - int(start)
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

        # Bit-op strand select: '+' lives in the high nibble, '-' in the low nibble.
        nib = ((packed >> np.uint8(4)) & np.uint8(0xF)) if strand == "+" else (
            packed & np.uint8(0xF)
        )
        orf_label = np.empty((seq_len, 3), dtype=np.uint8)
        for j in range(3):
            orf_label[:, j] = (nib >> np.uint8(j)) & np.uint8(1)
        stop = (nib >> np.uint8(3)) & np.uint8(1)

        if ignore_stop_codon:
            orf_label[stop == 1] = 0

        if reverse:
            orf_label = orf_label[::-1]
            stop = stop[::-1]

        orf_label = np.ascontiguousarray(orf_label)
        if return_stop_codon:
            return orf_label, np.ascontiguousarray(stop.reshape(seq_len, 1))
        return orf_label
