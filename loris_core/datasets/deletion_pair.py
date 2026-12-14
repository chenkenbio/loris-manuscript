#!/usr/bin/env python3
r"""Deletion-pair splice dataset: real seq + a short / long exon-body deletion of one exon (con004).

:class:`DeletionPairSpliceDataset` extends
:class:`loris_core.datasets.contrast_splice.ContrastiveSpliceDataset` (reusing its CDS-exon table,
alternative-site resolution, input-span mapping and fork-safe handles) for the con004
**deletion-order constraint**: at one exon-body position, a shorter deletion must not have more
splicing impact than a longer one.

Each item is an **8-tuple** (fixed shapes -> default collate works)::

    (seq_real (4, L), label (W,), seq_short (4, L), seq_long (4, L),
     site_idx_ref (2,), site_idx_short (2,), site_idx_long (2,), valid (bool scalar))

* ``seq_real`` / ``label`` are the base :class:`SpliceSiteBedDataset` outputs (alternative-site
  resolution applied to ``label``).
* Per window, one deletion pair ``(k_short, k_long)`` is drawn from ``(1, 3) : (2, 3) : (1, 2)``
  with probabilities ``pair_weights`` (default ``2 : 2 : 1``).
* An exon is **eligible** if it is a CDS internal exon that lies fully in the input, both its
  acceptor and donor are in the output window and carried by ``label``, its length is
  ``n >= 2 * margin + 3`` (9 for ``margin = 3``), and it has at least one start ``p`` (below)
  whose long-deletion span holds no other labelled position. One eligible exon is picked at
  random.
* The start ``p`` is uniform over the clean positions in sense exon-local ``[margin,
  n - margin - k_long]`` (``>= margin`` nt from both sites); both deletions start at ``p``.
* ``seq_short`` / ``seq_long`` = the window fetched with ``k_max = 3`` extra bases at the sense
  3' end, with input ``[j, j + k)`` removed and the first ``L`` bases kept (``j`` = input index
  of exon-local ``p``). The prefix of the extended fetch is asserted equal to ``seq_real``.
* Site indices are ``(acceptor, donor)`` output-window indices: REF ``(a, d)``, ALT
  ``(a, d - k)`` (the acceptor is upstream of the deletion, the donor shifts by ``k``).
* ``valid`` is ``False`` when no exon is eligible: the views are copies of ``seq_real``, the
  indices are 0, and the trainer applies the splice CE only.

Exon-local coordinates are sense-oriented (0 = first exonic base = acceptor, ``n - 1`` = donor),
matching the model orientation of the input on both strands.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from loris_core.datasets import _shuffle
from loris_core.datasets._encoding import ONEHOT_NP
from loris_core.datasets.contrast_splice import ContrastiveSpliceDataset
from loris_core.datasets.splice_bed import (
    LABEL_ACCEPTOR,
    LABEL_DONOR,
    LABEL_NONE,
    SpliceSiteBedDataset,
    target_index,
)

#: Deletion pairs ``(k_short, k_long)``, indexed like ``pair_weights``.
PAIRS: tuple[tuple[int, int], ...] = ((1, 3), (2, 3), (1, 2))
#: Longest deletion -> number of extra bases fetched at the sense 3' end.
K_MAX = 3


@dataclass(frozen=True)
class DeletionPlan:
    """One window's deletion: exon, start and the two lengths (output-window site indices)."""

    exon_start: int        #: genomic 0-based exon start
    exon_end: int          #: genomic 0-based exon end (exclusive)
    acc_idx: int           #: acceptor output index ``a`` (REF and ALT)
    don_idx: int           #: donor output index ``d`` (REF)
    p: int                 #: sense exon-local deletion start
    k_short: int
    k_long: int


class DeletionPairSpliceDataset(ContrastiveSpliceDataset):
    """Splice-site dataset with a short / long exon-body deletion pair per window.

    Parameters
    ----------
    pair_weights : sequence of 3 floats, default (2, 2, 1)
        Relative sampling weights of the pairs ``(1, 3), (2, 3), (1, 2)``.
    margin : int, default 3
        Minimum exonic nt kept intact between each site and the deletion; also sets the
        minimum exon length ``2 * margin + 3``.
    **kwargs
        Forwarded to :class:`ContrastiveSpliceDataset` (``aux_track``, ``structure_exons``,
        ``structure_competition``, ``resolve_alt_sites``, ``deterministic_seed``, and the
        :class:`SpliceSiteBedDataset` args). ``contrast`` / ``shuffle_scheme`` / ``margin_range``
        are unused.
    """

    def __init__(self, *, pair_weights: Sequence[float] = (2.0, 2.0, 1.0), margin: int = 3,
                 **kwargs: Any):
        super().__init__(margin=margin, **kwargs)
        w = np.asarray(pair_weights, dtype=np.float64)
        if w.shape != (len(PAIRS),) or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"pair_weights must be {len(PAIRS)} non-negative weights, got {pair_weights}")
        if self.margin < 1:
            raise ValueError(f"margin must be >= 1, got {self.margin}")
        self.pair_weights = tuple(float(x) for x in w)
        self.pair_probs = w / w.sum()
        self.min_exon_len = 2 * self.margin + K_MAX
        self.contrast = "deletion_pair"

    # ------------------------------------------------------------------ per-item helpers
    def _draw_pair(self, rng: np.random.Generator) -> tuple[int, int]:
        """Draw ``(k_short, k_long)`` with probabilities :attr:`pair_probs`."""
        return PAIRS[int(rng.choice(len(PAIRS), p=self.pair_probs))]

    def _plan(self, index: int) -> tuple[torch.Tensor, np.ndarray, DeletionPlan | None]:
        """Return ``(seq_real, resolved label, plan)``; ``plan`` is ``None`` if no exon is eligible.

        Deterministic per ``index`` when ``deterministic_seed`` is set (tests re-derive the
        plan of an item this way).
        """
        seq_real, label, _ = SpliceSiteBedDataset.__getitem__(self, index)
        sample = self.samples[index]
        group = self.groups[sample.gene_idx]
        ts = int(sample.start)
        te = ts + self.window_size
        fs = ts - self.flanking_size
        length = self.window_size + 2 * self.flanking_size
        strand = group.strand
        gene_key = (group.gene, group.chrom, strand)
        rng = (np.random.default_rng(_shuffle.derive_seed(self.deterministic_seed, index, 0, 0))
               if self.deterministic_seed is not None else np.random.default_rng())

        label_np = label.numpy().copy()
        if self.resolve_alt_sites:
            self._resolve_alt(gene_key, label_np, ts, te, strand, rng)

        k_s, k_l = self._draw_pair(rng)
        cands: list[tuple[int, int, int, int, np.ndarray]] = []
        for es, ee, donor_pos, acc_pos in self._exons.get(gene_key, ()):
            n = ee - es
            if n < self.min_exon_len or es < fs or ee > fs + length:
                continue
            if not (ts <= acc_pos < te and ts <= donor_pos < te):
                continue
            a = target_index(acc_pos, ts, strand, self.window_size)
            d = target_index(donor_pos, ts, strand, self.window_size)
            assert d - a == n - 1, (gene_key, es, ee, a, d)
            if label_np[a] != LABEL_ACCEPTOR or label_np[d] != LABEL_DONOR:
                continue
            # clean starts: no labelled position (site / ignore) in the long span [p, p + k_l)
            other = np.r_[0, np.cumsum(label_np[a:a + n] != LABEL_NONE)]
            starts = np.arange(self.margin, n - self.margin - k_l + 1)
            clean = starts[other[starts + k_l] - other[starts] == 0]
            if clean.size:
                cands.append((es, ee, a, d, clean))
        if not cands:
            return seq_real, label_np, None
        es, ee, a, d, clean = cands[int(rng.integers(len(cands)))]
        p = int(clean[int(rng.integers(clean.size))])
        return seq_real, label_np, DeletionPlan(es, ee, a, d, p, k_s, k_l)

    def _fetch_ext(self, index: int) -> np.ndarray:
        """Model-orientation codes of the input window plus ``K_MAX`` bases at the sense 3' end."""
        sample = self.samples[index]
        group = self.groups[sample.gene_idx]
        fs = int(sample.start) - self.flanking_size
        length = self.window_size + 2 * self.flanking_size
        if group.strand == "+":
            return self._genome_file().fetch(group.chrom, fs, fs + length + K_MAX)
        return self._genome_file().fetch(group.chrom, fs - K_MAX, fs + length, reverse=True)

    @staticmethod
    def _onehot(codes: np.ndarray) -> torch.Tensor:
        """``(L,)`` int codes -> ``(4, L)`` float one-hot."""
        return torch.from_numpy(ONEHOT_NP[codes.astype(np.int64)].T.copy()).float()

    # ------------------------------------------------------------------ __getitem__
    def __getitem__(self, index: int):
        seq_real, label_np, plan = self._plan(index)
        zeros = torch.zeros(2, dtype=torch.long)
        if plan is None:
            return (seq_real, torch.from_numpy(label_np).long(), seq_real, seq_real,
                    zeros, zeros, zeros, torch.tensor(False))
        length = seq_real.shape[1]
        ext = self._fetch_ext(index)
        if ext.shape[0] != length + K_MAX or not torch.equal(self._onehot(ext[:length]), seq_real):
            raise AssertionError(f"extended fetch does not match the real input (index {index})")
        j = self.flanking_size + plan.acc_idx + plan.p
        alt = {k: self._onehot(np.delete(ext, np.s_[j:j + k])[:length])
               for k in (plan.k_short, plan.k_long)}
        a, d = plan.acc_idx, plan.don_idx
        return (
            seq_real,
            torch.from_numpy(label_np).long(),
            alt[plan.k_short],
            alt[plan.k_long],
            torch.tensor([a, d], dtype=torch.long),
            torch.tensor([a, d - plan.k_short], dtype=torch.long),
            torch.tensor([a, d - plan.k_long], dtype=torch.long),
            torch.tensor(True),
        )
