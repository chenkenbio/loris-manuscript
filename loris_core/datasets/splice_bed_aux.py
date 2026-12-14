#!/usr/bin/env python3
r"""Adversarial aux-label dataset: splice sites + a per-base coding label.

:class:`SpliceSiteBedAuxDataset` is a thin subclass of
:class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset` that adds a per-position
**auxiliary label** for the domain-adversarial trainer (:mod:`loris_core.train.finetune_adv`)
without touching the (working, csp001-validated) base dataset. Each item becomes a
**4-tuple** ``(seq, label, aux_label, index)``; ``seq`` and ``label`` are exactly the
base dataset's outputs.

Aux label
---------
The aux track is fetched over the **output window** ``[target_start, target_end)``
(the ``W`` window, *excluding* the +/- flank) with ``reverse=(strand == "-")`` -- the
same window bounds the base dataset uses for ``label`` -- so the returned ``aux_label``
is already 5'->3' and index-aligned 1:1 with ``label`` (no per-site mirroring; the aux
track is a per-base signal, not a set of point sites).

* ``aux_mode="phase"`` (ORF track): per base take the set codon-position bit ->
  ``0 / 1 / 2``; **0 bits (non-CDS) -> -100**; **>1 bit (overlapping-frame ambiguity)
  -> -100**. ``n_aux_classes = 3``.
* ``aux_mode="coding"`` (exon-type track): ``2 (CDS) -> 1``, ``1 (non-coding exon)
  -> 0``, ``0 (non-exon) -> -100``. ``n_aux_classes = 2``.
* ``aux_mode="cds_vs_lnc"`` (**cds_vs_lnc** exon-type track): ``2 (CDS) -> 1``,
  ``1 (lncRNA exon) -> 0``, ``0 -> -100``. Numerically the same mapping as ``coding``,
  but the underlying track excludes all mRNA UTR (only lncRNA-exon bases carry value 1),
  so class 0 means "lncRNA exon" (not "any UTR/lncRNA"). ``n_aux_classes = 2``. This is
  the ``jft`` (joint fine-tune) v1 adversary target: CDS vs lncRNA-exon, UTR ignored.
* ``aux_mode="lnc_vs_mrna"`` (**genetype_region** track, adv002): ``{1,2} (lncRNA exon
  or intron) -> 0``, ``{3,4} (mRNA exon or intron) -> 1``, ``0 -> -100``. A 2-class
  lncRNA-vs-protein_coding call over **every base of a gene** (intron-inclusive), unlike
  ``coding`` / ``cds_vs_lnc`` which only touch exons. ``n_aux_classes = 2``.
* ``aux_mode="genetype_region4"`` (**genetype_region** track, adv002): ``1 -> 0`` (lncRNA
  exon), ``2 -> 1`` (lncRNA intron), ``3 -> 2`` (mRNA exon), ``4 -> 3`` (mRNA intron),
  ``0 -> -100``. The 4-class {lncRNA, mRNA} x {exon, intron} refinement of ``lnc_vs_mrna``.
  ``n_aux_classes = 4``.

``-100`` positions are ignored by the adversary's cross-entropy (``ignore_index``).

Fork-safety: the aux-track handle is opened lazily per-PID (reusing the base class's
``_ensure_pid``) and dropped on pickle, matching the genome/tabix handles.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from loris_core._io._exontype import ExonTypeTrackH5
from loris_core._io._orf import ORFTrackH5
from loris_core.datasets.splice_bed import SpliceSiteBedDataset, expand_path

#: Ignore index shared with the splice head / cross-entropy loss.
AUX_IGNORE = -100

#: aux_mode -> number of auxiliary classes.
AUX_MODE_N_CLASSES = {
    "phase": 3, "coding": 2, "cds_vs_lnc": 2,
    "lnc_vs_mrna": 2, "genetype_region4": 4,
}


class SpliceSiteBedAuxDataset(SpliceSiteBedDataset):
    """Splice-site dataset augmented with a per-base coding aux label.

    Parameters
    ----------
    aux_mode : {"phase", "coding", "cds_vs_lnc", "lnc_vs_mrna", "genetype_region4"}
        ``phase`` -> codon frame 0/1/2 within CDS (from the ORF track);
        ``coding`` -> CDS vs non-coding exon (UTR+lncRNA) (from the exon-type track);
        ``cds_vs_lnc`` -> CDS vs lncRNA-exon, UTR ignored (from the cds_vs_lnc track);
        ``lnc_vs_mrna`` -> lncRNA vs protein_coding over every gene base (2-class, from
        the genetype_region track); ``genetype_region4`` -> {lncRNA, mRNA} x {exon,
        intron} (4-class, same track).
    aux_track : str or Path
        Path to the aux HDF5 track: an :class:`~loris_core._io._orf.ORFTrackH5` file for
        ``phase``, an :class:`~loris_core._io._exontype.ExonTypeTrackH5` file for every
        other mode (``coding`` / ``cds_vs_lnc`` read the packed {0,1,2} exon-type byte;
        ``lnc_vs_mrna`` / ``genetype_region4`` read the {0,1,2,3,4} genetype_region byte
        -- the reader returns the raw nibble either way). Must be the track aligned with
        the genome / BEDs (GRCh37/v50lift37 here).
    **kwargs
        Forwarded verbatim to :class:`SpliceSiteBedDataset` (``bed_path``,
        ``genome_h5``, ``split``, ``window_size``, ``flanking_size``, ``seed``,
        ``num_val_genes``).
    """

    def __init__(self, *, aux_mode: str, aux_track: str, **kwargs: Any):
        super().__init__(**kwargs)
        if aux_mode not in AUX_MODE_N_CLASSES:
            raise ValueError(
                f"unknown aux_mode {aux_mode!r} (want one of {sorted(AUX_MODE_N_CLASSES)})"
            )
        self.aux_mode = aux_mode
        self.aux_track = expand_path(aux_track)
        self._track: ORFTrackH5 | ExonTypeTrackH5 | None = None

    @property
    def n_aux_classes(self) -> int:
        """Number of auxiliary classes for this ``aux_mode`` (3 phase / 2 coding)."""
        return AUX_MODE_N_CLASSES[self.aux_mode]

    def __getstate__(self) -> dict[str, Any]:
        """Drop the aux-track handle too before DataLoader worker pickling."""
        state = super().__getstate__()
        state["_track"] = None
        return state

    def close(self) -> None:
        """Close the aux-track handle in addition to the genome/tabix handles."""
        super().close()
        close_track = getattr(self._track, "close", None)
        if close_track is not None:
            close_track()
        self._track = None

    def _track_file(self) -> ORFTrackH5 | ExonTypeTrackH5:
        """Return a lazy, fork-safe aux-track reader for this ``aux_mode``.

        ``phase`` reads an :class:`ORFTrackH5`; every other mode (``coding`` /
        ``cds_vs_lnc`` / ``lnc_vs_mrna`` / ``genetype_region4``) reads an
        :class:`ExonTypeTrackH5` (value-agnostic packed-nibble reader; the track's build
        determines the nibble values, not the reader).
        """
        self._ensure_pid()
        if self._track is None:
            if self.aux_mode == "phase":
                self._track = ORFTrackH5(self.aux_track)
            else:  # coding / cds_vs_lnc / lnc_vs_mrna / genetype_region4
                self._track = ExonTypeTrackH5(self.aux_track)
        return self._track

    def _build_aux_label(self, chrom: str, start: int, end: int, strand: str) -> np.ndarray:
        """Build the ``(W,)`` long aux label over ``[start, end)`` in 5'->3' order."""
        rev = strand == "-"
        aux = np.full(end - start, AUX_IGNORE, dtype=np.int64)
        if self.aux_mode == "phase":
            orf = self._track_file().fetch(chrom, start, end, strand=strand, reverse=rev)  # (W,3)
            mult = orf.sum(axis=1)                 # set codon-position bits per base
            single = mult == 1                     # exactly one frame -> a clean phase
            aux[single] = np.argmax(orf[single], axis=1)   # bit index 0/1/2
            # mult == 0 (non-CDS) and mult > 1 (overlapping frames) stay -100.
        elif self.aux_mode == "cds_vs_lnc":
            # cds_vs_lnc track: value 1 = lncRNA exon (mRNA UTR never written -> 0),
            # value 2 = CDS. Same 0/1 label mapping as "coding" numerically, but the
            # value-1 population is lncRNA-exon only, so class 0 == "lncRNA exon".
            et = self._track_file().fetch(chrom, start, end, strand=strand, reverse=rev)  # (W,)
            aux[et == 1] = 0                       # lncRNA exon
            aux[et == 2] = 1                       # CDS
            # et == 0 (non-exon OR mRNA UTR) stays -100.
        elif self.aux_mode == "lnc_vs_mrna":
            # genetype_region track: {1 lncRNA exon, 2 lncRNA intron} -> 0 (lncRNA),
            # {3 mRNA exon, 4 mRNA intron} -> 1 (mRNA); 0 (ignore/conflict) stays -100.
            et = self._track_file().fetch(chrom, start, end, strand=strand, reverse=rev)  # (W,)
            aux[(et == 1) | (et == 2)] = 0         # lncRNA (exon or intron)
            aux[(et == 3) | (et == 4)] = 1         # protein_coding (exon or intron)
            # et == 0 (intergenic / other gene_type / lncRNA-mRNA conflict) stays -100.
        elif self.aux_mode == "genetype_region4":
            # genetype_region track: 1->0 (lncRNA exon), 2->1 (lncRNA intron),
            # 3->2 (mRNA exon), 4->3 (mRNA intron); 0 (ignore/conflict) stays -100.
            et = self._track_file().fetch(chrom, start, end, strand=strand, reverse=rev)  # (W,)
            aux[et == 1] = 0                       # lncRNA exon
            aux[et == 2] = 1                       # lncRNA intron
            aux[et == 3] = 2                       # mRNA exon
            aux[et == 4] = 3                       # mRNA intron
            # et == 0 stays -100.
        else:  # coding
            et = self._track_file().fetch(chrom, start, end, strand=strand, reverse=rev)  # (W,)
            aux[et == 1] = 0                       # non-coding exon
            aux[et == 2] = 1                       # CDS
            # et == 0 (non-exon) stays -100.
        return aux

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        seq, label, _ = super().__getitem__(index)
        sample = self.samples[index]
        group = self.groups[sample.gene_idx]
        target_start = int(sample.start)
        target_end = target_start + self.window_size
        aux = self._build_aux_label(group.chrom, target_start, target_end, group.strand)
        return seq, label, torch.from_numpy(aux).long(), index
