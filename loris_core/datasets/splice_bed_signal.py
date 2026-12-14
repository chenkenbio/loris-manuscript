#!/usr/bin/env python3
r"""Splice-site dataset + per-base signal tracks as auxiliary regression targets.

:class:`SpliceSiteBedSignalDataset` is a thin subclass of
:class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset` (same pattern as
:class:`loris_core.datasets.splice_bed_aux.SpliceSiteBedAuxDataset`) that adds one
channel per dense signal track (e.g. H3K36me3 fold change, one per cell line). Each
item becomes a **4-tuple** ``(seq, label, signal, index)``; ``seq`` and ``label`` are
exactly the base dataset's outputs.

Signal
------
Each track is fetched over the **output window** ``[target_start, target_start + W)``
with ``reverse=(strand == "-")`` -- the same bounds and orientation as ``label`` -- so
``signal[:, i]`` is index-aligned 1:1 with ``label[i]`` (5'->3'). Per channel the
value is ``log1p(clip(x, 0))``, then (if ``signal_bin > 1``) mean-pooled over
non-overlapping bins with NaN ignored. ``NaN`` = no data (no bigWig interval, outside
the chromosome, or the chromosome is absent from a track; an all-NaN bin stays NaN;
tx mode: outside the transcript, where the label is ``-100``) -- mask it in the loss.
No other normalization is applied.

Fork-safety: the track handles open lazily per-PID (reusing the base class's
``_ensure_pid``) and are dropped on pickle, matching the genome/tabix handles.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from loris_core._io._signal import SignalTrackH5
from loris_core.datasets.splice_bed import SpliceSiteBedDataset, expand_path


class SpliceSiteBedSignalDataset(SpliceSiteBedDataset):
    """Splice-site dataset augmented with per-base signal-track targets.

    Parameters
    ----------
    signal_tracks : list of str or Path
        Per-base signal HDF5 files (:class:`~loris_core._io._signal.SignalTrackH5`
        layout), one output channel each, in the given order. Must share the genome
        build / chrom names of ``genome_h5`` and the BED.
    signal_bin : int, default 1
        Mean-pooling bin size; must divide ``window_size``. Output length is
        ``window_size // signal_bin``.
    **kwargs
        Forwarded verbatim to :class:`SpliceSiteBedDataset` (``bed_path``,
        ``genome_h5``, ``split``, ``window_size``, ``flanking_size``, ...).
    """

    def __init__(self, *, signal_tracks: list[str | Path], signal_bin: int = 1, **kwargs: Any):
        super().__init__(**kwargs)
        if not signal_tracks:
            raise ValueError("signal_tracks is empty")
        if signal_bin < 1 or self.window_size % signal_bin:
            raise ValueError(f"signal_bin={signal_bin} must divide window_size={self.window_size}")
        self.signal_tracks = [expand_path(p) for p in signal_tracks]
        self.signal_bin = int(signal_bin)
        self._signal: list[SignalTrackH5] | None = None

    @property
    def n_signal_channels(self) -> int:
        """Number of signal channels (= number of tracks)."""
        return len(self.signal_tracks)

    def __getstate__(self) -> dict[str, Any]:
        """Drop the signal-track handles too before DataLoader worker pickling."""
        state = super().__getstate__()
        state["_signal"] = None
        return state

    def close(self) -> None:
        """Close the signal-track handles in addition to the genome/tabix handles."""
        super().close()
        for track in self._signal or ():
            track.close()
        self._signal = None

    def _signal_files(self) -> list[SignalTrackH5]:
        """Return lazy, fork-safe readers for all signal tracks."""
        self._ensure_pid()
        if self._signal is None:
            self._signal = [SignalTrackH5(p) for p in self.signal_tracks]
        return self._signal

    def _build_signal(self, chrom: str, start: int, end: int, strand: str,
                      tx: tuple[int, int, int] | None = None) -> np.ndarray:
        """Build the ``(C, W // signal_bin)`` float32 target over ``[start, end)``, 5'->3'.

        ``tx`` (tx mode): positions outside the transcript ``[tx[0], tx[1])`` are NaN,
        mirroring the ``-100`` labels there (their sequence is ``N``).
        """
        rev = strand == "-"
        x = np.stack([t.fetch(chrom, start, end, reverse=rev) for t in self._signal_files()])
        if tx is not None:
            pos = np.arange(start, end)
            outside = (pos < tx[0]) | (pos >= tx[1])
            x[:, outside[::-1] if rev else outside] = np.nan
        x = np.log1p(np.clip(x, 0, None))          # NaN passes through clip/log1p
        if self.signal_bin > 1:
            x = x.reshape(x.shape[0], -1, self.signal_bin)
            n = (~np.isnan(x)).sum(axis=-1)
            with np.errstate(invalid="ignore"):    # all-NaN bin: 0/0 -> NaN
                x = np.nansum(x, axis=-1) / n
        return x.astype(np.float32)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        seq, label, _ = super().__getitem__(index)
        sample = self.samples[index]
        group = self.groups[sample.gene_idx]
        target_start = int(sample.start)
        tx = self._tx[sample.gene_idx] if self._tx is not None else None
        signal = self._build_signal(group.chrom, target_start, target_start + self.window_size,
                                    group.strand, tx)
        return seq, label, torch.from_numpy(signal), index
