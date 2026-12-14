"""Standalone HDF5 genome sequence reader.

Reimplements the subset of the predecessor project's ``GenomeH5`` that the
loris_core datasets rely on. The on-disk format (``~/db/gencode/*.fa.h5``) is one ``uint8`` dataset
per chromosome (dataset name == chromosome name), storing integer codes
``N/A/C/G/T = 0/1/2/3/4``; there are no auxiliary / underscore datasets, so the
reader is deliberately thin.

``fetch`` is 0-based half-open on the plus strand; out-of-bounds positions are
padded with ``0`` (``N``). The reader is fork-safe and pickle-safe (the
``h5py.File`` handle is reopened whenever the owning PID changes or after an
unpickle), so it is usable with ``torch.utils.data.DataLoader(num_workers > 0)``.

Author: Ken Chen (https://github.com/chenkenbio)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

# N/A/C/G/T = 0/1/2/3/4 -> one-hot rows (row 0 == N == all-zero).
_ONEHOT_NP = np.concatenate([
    np.zeros((1, 4), dtype=np.int8),
    np.eye(4, dtype=np.int8),
])
# Reverse-complement lookup on the int codes (A<->T, C<->G; N stays N).
_RC = np.asarray([0, 4, 3, 2, 1], dtype=np.int64)


def get_padding(
    region: Tuple[int, int], limit: Tuple[int, int]
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    Calculate the padding for a genomic region based on the given limits.

    Args:
        region (Tuple[int, int]): The genomic region as (start, end).
        limit (Tuple[int, int]): The limits as (min_limit, max_limit).

    Returns:
        (left, right): The adjusted genomic region.
        (left_pad, right_pad): The padding for the left and right sides.

    """

    left, right = int(region[0]), int(region[1])
    left_limit, right_limit = int(limit[0]), int(limit[1])

    assert isinstance(left, int) and isinstance(right, int), f"Region must be a tuple of integers, got {type(left)} and {type(right)}"
    assert isinstance(left_limit, int) and isinstance(right_limit, int), f"Limit must be a tuple of integers, got {type(left_limit)} and {type(right_limit)}"

    target_len = right - left

    left_pad, right_pad = 0, 0

    # out of bounds
    if right <= left_limit:
        right_pad = right - left
        left, right = left_limit, left_limit
    elif left >= right_limit:
        left_pad = right - left
        left, right = right_limit, right_limit
    else:
        # left padding
        if left < left_limit:
            left_pad = left_limit - left
            left = left_limit
        # right padding
        if right > right_limit:
            right_pad = right - right_limit
            right = right_limit
    assert (right - left) + left_pad + right_pad == target_len
    return (left, right), (left_pad, right_pad)


class GenomeH5:
    r"""HDF5-based genome sequence reader (fork/pickle-safe).

    Parameters
    ----------
    h5_file : str
        Path to a genome ``.fa.h5`` file (one ``uint8`` dataset per chromosome).
        ``~`` is expanded.
    onehot : bool, default=False
        If ``True``, ``fetch`` returns one-hot arrays (shape ``(L, 4)``) instead
        of the integer code array of shape ``(L,)``.
    pad_value : int, default=0
        Value used to pad out-of-bounds positions (``0`` == ``N``).
    """

    def __init__(
        self,
        h5_file: str,
        onehot: bool = False,
        pad_value: int = 0,
        **kwargs,
    ):
        h5_file = os.path.expanduser(h5_file)
        if not os.path.exists(h5_file):
            raise FileNotFoundError(f"H5 file {h5_file} not found.")
        self._h5_path = h5_file
        self._pid = os.getpid()
        try:
            self.fp = h5py.File(h5_file, "r")
        except OSError as e:
            raise OSError(
                f"Failed to open HDF5 file {h5_file}. Please check if the file "
                "exists and is a valid HDF5 file."
            ) from e
        self.onehot = onehot
        self.pad_value = pad_value
        # chromosome name -> length (skip auxiliary/underscore datasets, if any)
        self._chrom_sizes = {
            chrom: self.fp[chrom].shape[0]
            for chrom in self.fp.keys()
            if not chrom.startswith("_")
        }

    def _ensure_open(self) -> None:
        """Reopen the HDF5 file if running in a forked/spawned worker process."""
        if self._pid != os.getpid():
            self.fp = h5py.File(self._h5_path, "r")
            self._pid = os.getpid()

    def __getstate__(self) -> dict:
        """Strip the unpicklable ``h5py.File`` handle for pickling."""
        state = self.__dict__.copy()
        state.pop("fp", None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Reopen the HDF5 file after unpickling."""
        self.__dict__.update(state)
        self.fp = h5py.File(self._h5_path, "r")
        self._pid = os.getpid()

    @property
    def chroms(self) -> List[str]:
        """Chromosome names available in the file."""
        return list(self._chrom_sizes.keys())

    @property
    def chromsizes(self) -> Dict[str, int]:
        """Mapping from chromosome name to length."""
        return self._chrom_sizes

    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        reverse: bool = False,
        limit: Optional[Tuple[int, int]] = None,
        flanking: int = 0,
        onehot: bool = False,
    ) -> np.ndarray:
        """Fetch the genomic sequence for ``chrom:start-end`` (0-based, half-open).

        Coordinates are on the plus strand. Out-of-bounds positions are padded
        with ``self.pad_value``. Integer codes are ``N/A/C/G/T = 0/1/2/3/4``.

        Parameters
        ----------
        chrom : str
            Chromosome name.
        start, end : int
            0-based half-open region on the plus strand.
        reverse : bool, default=False
            If ``True``, return the reverse complement.
        limit : tuple[int, int], optional
            Clipping bounds; defaults to ``(0, chrom_size)``.
        flanking : int, default=0
            Extra bp added symmetrically on each side before fetching.
        onehot : bool, default=False
            One-hot the result (overrides / OR-ed with ``self.onehot``).

        Returns
        -------
        np.ndarray
            Integer codes of shape ``(L,)`` (``L = end - start + 2*flanking``),
            or one-hot ``(L, 4)`` when one-hot is requested.
        """
        self._ensure_open()
        start, end = start - flanking, end + flanking
        if limit is None:
            limit = (0, self._chrom_sizes[chrom])

        (start, end), (pad_start, pad_end) = get_padding((start, end), limit=limit)

        s = self.fp[chrom][start:end]
        if pad_start > 0 or pad_end > 0:
            s = np.pad(s, (pad_start, pad_end), constant_values=self.pad_value)

        if reverse:
            s = _RC[s[::-1]]

        if self.onehot or onehot:
            s = _ONEHOT_NP[s].astype(np.int32)
        return s
