#!/usr/bin/env python3
r"""On-the-fly splice-site dataset: tabix ``bed.gz`` + genome HDF5, no HDF5 build.

Splice sites are *sparse*, so materializing multi-GB per-split HDF5s wastes disk and
I/O. :class:`SpliceSiteBedDataset` instead queries a tiny (~MB) tabix-indexed
``bed.gz`` per window and fetches the sequence from the shared genome HDF5 -- the
same on-the-fly pattern as ``tsplice.data.bed_dataset.SpliceAIBedDataset``, re-homed
onto loris_core's own :class:`loris_core._io._genome.GenomeH5` (``.fetch`` -> int codes)
and :data:`loris_core.datasets._encoding.ONEHOT_NP`.

BED contract (7 tab-separated columns, ``#``-comment header allowed)::

    chrom  start  end  gene_name  {donor|acceptor}  {+|-}  paralog

Splits are **gene-disjoint** and derived once from a single deterministic scan:

* **test**  -- gene groups on :data:`TEST_CHROMS` with ``paralog == 0`` (the SpliceAI
  held-out chromosomes; ``paralog != 0`` copies of a held-out gene are dropped from
  test to avoid train/test leakage through paralogous sequence).
* **val**   -- ``num_val_genes`` groups sampled (seed ``seed``) from the non-test pool.
* **train** -- the rest of the non-test pool.

Each item is ``(seq, label, index)``:

* ``seq``   float32 ``(4, L)`` one-hot ACGT, ``L = window_size + 2 * flanking_size``,
  reverse-complemented for ``-``-strand genes so the model always sees 5'->3'.
* ``label`` long ``(W,)`` in ``{0, 1, 2, -100}`` over the central window
  ``W = window_size``; class order ``{0: none, 1: donor, 2: acceptor}``. Positions
  where a donor and an acceptor collide are set to ``-100`` (ignore).

Fork-safety (**required**): the tabix and genome handles are ``None`` in
``__init__``, opened lazily per-PID in :meth:`__getitem__`, and dropped in
:meth:`__getstate__` -- ``pytabix`` is not fork-safe, so opening it in ``__init__``
corrupts reads under ``DataLoader(num_workers > 1)``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import gzip
import os
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from loris_core._io._genome import GenomeH5
from loris_core.datasets._encoding import ONEHOT_NP

#: Class indices in the vanilla SpliceAI 3-class head (loris_core / tsplice order).
LABEL_NONE = 0
LABEL_DONOR = 1
LABEL_ACCEPTOR = 2
LABEL_IGNORE = -100

#: SpliceAI's held-out chromosomes; gene groups here (paralog 0) form the test split.
TEST_CHROMS: tuple[str, ...] = ("chr1", "chr3", "chr5", "chr7", "chr9")

#: BED ``site_type`` string -> label index.
SITE_TYPE_TO_LABEL = {"donor": LABEL_DONOR, "acceptor": LABEL_ACCEPTOR}


@dataclass(frozen=True)
class _GeneGroup:
    """One BED gene group used for split assignment and window generation."""

    gene: str
    chrom: str
    strand: str
    paralog: int
    start: int
    end: int


@dataclass(frozen=True)
class _Window:
    """One target window over a gene group's observed splice-site span."""

    gene_idx: int
    start: int


def expand_path(path: str | Path) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def target_index(site_start: int, target_start: int, strand: str, window_size: int) -> int:
    """Map a BED site coordinate to the model-oriented target-window index.

    For ``-``-strand genes the sequence is reverse-complemented, so the window index
    is mirrored (``window_size - 1 - offset``).
    """
    offset = int(site_start) - int(target_start)
    if offset < 0 or offset >= window_size:
        raise ValueError(
            f"site_start={site_start} outside target "
            f"[{target_start}, {target_start + window_size})"
        )
    if strand == "+":
        return offset
    if strand == "-":
        return window_size - 1 - offset
    raise ValueError(f"unknown strand {strand!r}")


class SpliceSiteBedDataset(Dataset):
    """Fetch SpliceAI training examples lazily from a genome HDF5 + tabix BED.

    Parameters
    ----------
    bed_path : str or Path
        Tabix-indexed ``bed.gz`` with columns ``chrom, start, end, gene_name,
        {donor|acceptor}, strand, paralog`` (a ``.tbi`` sibling is required for the
        ``test``/``train``/``val`` per-window queries).
    genome_h5 : str or Path
        Integer-encoded genome HDF5 readable by
        :class:`loris_core._io._genome.GenomeH5` (codes ``N/A/C/G/T = 0/1/2/3/4``).
    split : {"train", "val", "test"}
        Which gene-disjoint split to expose.
    window_size : int, default 5000
        Model output-window length ``W``.
    flanking_size : int, default 5000
        Sequence context added on each side of the output window.
    seed : int, default 0
        Validation-gene sampling seed (fixes the train/val partition).
    num_val_genes : int, default 1000
        Number of non-test gene groups assigned to validation.
    ignore_bed_path : str or Path, optional
        A splice BED (same columns) of sites to **mask** as ``-100`` (ignore) in the label
        vector. When set, after the main labeling each in-window site of a matching
        ``(gene, chrom, strand)`` group is set to :data:`LABEL_IGNORE`, so the position is
        neither a positive nor a negative. Used by csp012's union-leak eval to exclude
        liftOver-flagged train-leak sites without deleting them (a deleted site would become
        a spurious negative). The BED is scanned once into an in-memory dict at construction
        (no tabix handle -> fork-safe). ``None`` (default) reproduces the vanilla behavior
        exactly.
    tx_table : str or Path, optional
        SpliceAI-format transcript table (tab-separated ``gene, paralog, chrom, strand,
        tx_start, tx_end, ...``; 1-based closed coordinates, e.g.
        ``gtex_dataset.GRCh37.txt``), joined to the BED groups on ``(gene, chrom, strand,
        paralog)``. When set, windows tile the **whole transcript** from its 5' end
        (``tx_start`` on ``+``, ``tx_end`` on ``-``) instead of the observed site span, the
        sequence outside the transcript is ``N`` and labels outside it are ``-100`` -- the
        original SpliceAI training-set construction (``create_datapoints``). Enables
        :meth:`gene_shards`. Raises on duplicate table keys, BED groups missing from the
        table, and sites outside their transcript. ``None`` (default) keeps the site-span
        behavior exactly.
    mask_bed_path : str or Path, optional
        Stranded intervals (tab-separated ``chrom, start, end, strand``; 0-based half-open,
        extra columns ignored, plain or gzip) whose positions are set to ``-100`` (ignore)
        in the label vector after the main labeling, for every group on the same
        ``(chrom, strand)`` -- e.g. low-coverage stretches of RNA-seq-derived labels, so
        they are neither positive nor negative. Windows left with no valid position
        (inside the window -- and the transcript in tx mode -- and not masked) are dropped,
        since an all-ignore batch gives a NaN loss; their count is
        :attr:`n_mask_dropped`. Preloaded once into merged, sorted per-``(chrom, strand)``
        numpy arrays (no file handle -> fork-safe). ``None`` (default) reproduces the
        vanilla behavior exactly.
    label_tile : int, optional
        Make the labelled set independent of ``window_size``: positions at offset
        ``>= ceil(span / label_tile) * label_tile`` from the group start (the extent a
        ``window_size = label_tile`` tiling would label) are set to ``-100``, and the windows
        tile that extent. With ``label_tile = 1000`` a ``W = 8192`` dataset labels exactly
        the ``(position, label)`` set of the ``W = 1000`` one (csp027 vs csp026); ``W`` then
        only controls packing. Site-span mode only (not with ``tx_table``). ``None``
        (default) reproduces the vanilla behavior exactly.
    """

    def __init__(
        self,
        bed_path: str | Path,
        genome_h5: str | Path,
        split: str = "train",
        window_size: int = 5000,
        flanking_size: int = 5000,
        seed: int = 0,
        num_val_genes: int = 1000,
        ignore_bed_path: str | Path | None = None,
        tx_table: str | Path | None = None,
        mask_bed_path: str | Path | None = None,
        label_tile: int | None = None,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown split {split!r}")
        if label_tile is not None and (tx_table is not None or int(label_tile) <= 0):
            raise ValueError("label_tile must be > 0 and cannot be combined with tx_table")
        self.label_tile = int(label_tile) if label_tile is not None else None
        self.bed_path = expand_path(bed_path)
        self.genome_h5 = expand_path(genome_h5)
        self.split = split
        self.window_size = int(window_size)
        self.flanking_size = int(flanking_size)
        self.dataset = Path(self.bed_path).name
        self.genome = Path(self.genome_h5).name
        self.seed = int(seed)
        self.num_val_genes = int(num_val_genes)

        # Optional ignore-mask: (gene, chrom, strand) -> {start, ...}. Preloaded plain dict
        # (picklable, no file handle) so it survives DataLoader worker forks unchanged.
        self.ignore_bed_path = expand_path(ignore_bed_path) if ignore_bed_path is not None else None
        self._ignore: dict[tuple[str, str, str], set[int]] | None = (
            self._parse_ignore(self.ignore_bed_path) if self.ignore_bed_path is not None else None
        )

        self.groups = self._parse_groups()
        # Optional tx mode: (tx0, tx1, table_row) per group (index-aligned with self.groups),
        # 0-based half-open transcript bounds + transcript-table line order (for gene_shards).
        self.tx_table = expand_path(tx_table) if tx_table is not None else None
        self._tx: list[tuple[int, int, int]] | None = (
            self._parse_tx_table(self.tx_table) if self.tx_table is not None else None
        )
        # Optional label mask: (chrom, strand) -> merged sorted (starts, ends) int64 arrays.
        self.mask_bed_path = expand_path(mask_bed_path) if mask_bed_path is not None else None
        self._mask: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = (
            self._parse_mask(self.mask_bed_path) if self.mask_bed_path is not None else None
        )
        self.n_mask_dropped = 0
        self.samples = self._build_split_samples(split)
        self.n = len(self.samples)
        # Lazy, per-PID handles (opened in __getitem__, dropped on pickle) -- see
        # the module docstring's fork-safety note. pytabix is NOT fork-safe.
        self._pid: int | None = None
        self._genome: GenomeH5 | None = None
        self._tabix: Any | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop open file handles before DataLoader worker pickling."""
        state = self.__dict__.copy()
        state["_pid"] = None
        state["_genome"] = None
        state["_tabix"] = None
        return state

    def close(self) -> None:
        """Close lazy genome and tabix handles (best-effort; both may lack ``close``)."""
        close_genome = getattr(self._genome, "close", None)
        if close_genome is not None:
            close_genome()
        close_tabix = getattr(self._tabix, "close", None)
        if close_tabix is not None:
            close_tabix()
        self._genome = None
        self._tabix = None

    def _ensure_pid(self) -> None:
        """Reopen lazy handles after a process fork (drop stale, foreign-PID ones)."""
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid

    @staticmethod
    def _open_text(path: str):
        """Open plain or gzip-compressed BED text for the one-time group scan."""
        if path.endswith(".gz"):
            return gzip.open(path, "rt")
        return open(path)

    def _parse_groups(self) -> list[_GeneGroup]:
        """Scan the BED once into ``(gene, chrom, strand, paralog)`` splice-site spans."""
        grouped: dict[tuple[str, str, str, int], list[int]] = {}
        with self._open_text(self.bed_path) as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 7:
                    raise ValueError(f"{self.bed_path}:{line_no}: expected at least 7 BED columns")
                chrom, start_s, end_s, gene, site_type, strand, paralog_s = fields[:7]
                start, end = int(start_s), int(end_s)
                if end <= start:
                    raise ValueError(f"{self.bed_path}:{line_no}: BED interval must be non-empty")
                if site_type not in SITE_TYPE_TO_LABEL:
                    raise ValueError(f"{self.bed_path}:{line_no}: unknown site type {site_type!r}")
                if strand not in {"+", "-"}:
                    raise ValueError(f"{self.bed_path}:{line_no}: unknown strand {strand!r}")
                key = (gene, chrom, strand, int(paralog_s))
                grouped.setdefault(key, []).extend((start, end))

        groups: list[_GeneGroup] = []
        for (gene, chrom, strand, paralog), coords in grouped.items():
            groups.append(
                _GeneGroup(
                    gene=gene,
                    chrom=chrom,
                    strand=strand,
                    paralog=paralog,
                    start=min(coords),
                    end=max(coords),
                )
            )
        return groups

    def _parse_ignore(self, path: str) -> dict[tuple[str, str, str], set[int]]:
        """Scan the ignore BED once into ``(gene, chrom, strand) -> {site_start, ...}``.

        Only the site key columns are read (``chrom, start, gene, strand``); the result is a
        plain dict (no open handle) so it pickles cleanly to DataLoader workers.
        """
        ignore: dict[tuple[str, str, str], set[int]] = {}
        with self._open_text(path) as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 6:
                    raise ValueError(f"{path}:{line_no}: expected at least 6 BED columns")
                chrom, start_s, _end, gene, _site_type, strand = fields[:6]
                ignore.setdefault((gene, chrom, strand), set()).add(int(start_s))
        return ignore

    def _parse_tx_table(self, path: str) -> list[tuple[int, int, int]]:
        """Join the SpliceAI transcript table onto :attr:`groups` -> ``[(tx0, tx1, row), ...]``.

        ``tx_start``/``tx_end`` are 1-based closed, so the 0-based half-open transcript is
        ``[tx_start - 1, tx_end)``; ``row`` is the table's data-line order.
        """
        table: dict[tuple[str, str, str, int], tuple[int, int, int]] = {}
        with self._open_text(path) as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 6:
                    raise ValueError(f"{path}:{line_no}: expected at least 6 columns")
                gene, paralog_s, chrom, strand, tx_start, tx_end = fields[:6]
                key = (gene, chrom, strand, int(paralog_s))
                if key in table:
                    raise ValueError(f"{path}:{line_no}: duplicate transcript {key}")
                table[key] = (int(tx_start) - 1, int(tx_end), len(table))
        tx: list[tuple[int, int, int]] = []
        for g in self.groups:
            key = (g.gene, g.chrom, g.strand, g.paralog)
            if key not in table:
                raise ValueError(f"{path}: no transcript for BED group {key}")
            tx0, tx1, row = table[key]
            if g.start < tx0 or g.end > tx1:
                raise ValueError(f"{path}: sites [{g.start}, {g.end}) of {key} outside "
                                 f"transcript [{tx0}, {tx1})")
            tx.append((tx0, tx1, row))
        return tx

    def _parse_mask(self, path: str) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
        """Scan the mask BED once into ``(chrom, strand) -> (starts, ends)``.

        Intervals are sorted and overlapping/adjacent ones merged, so per key the arrays
        are disjoint and increasing (binary-searchable); plain arrays pickle cleanly.
        """
        raw: dict[tuple[str, str], list[tuple[int, int]]] = {}
        with self._open_text(path) as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 4:
                    raise ValueError(f"{path}:{line_no}: expected at least 4 columns "
                                     "(chrom, start, end, strand)")
                chrom, start_s, end_s, strand = fields[:4]
                start, end = int(start_s), int(end_s)
                if end <= start:
                    raise ValueError(f"{path}:{line_no}: mask interval must be non-empty")
                if strand not in {"+", "-"}:
                    raise ValueError(f"{path}:{line_no}: unknown strand {strand!r}")
                raw.setdefault((chrom, strand), []).append((start, end))

        mask: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for key, ivs in raw.items():
            ivs.sort()
            merged = [list(ivs[0])]
            for start, end in ivs[1:]:
                if start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            arr = np.asarray(merged, dtype=np.int64)
            mask[key] = (arr[:, 0].copy(), arr[:, 1].copy())
        return mask

    def _mask_overlaps(self, chrom: str, strand: str, start: int, end: int
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Return the merged mask intervals of ``(chrom, strand)`` clipped to ``[start, end)``."""
        ivs = self._mask.get((chrom, strand)) if self._mask is not None else None
        if ivs is None or end <= start:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        starts, ends = ivs
        lo = np.searchsorted(ends, start, side="right")    # first interval ending after start
        hi = np.searchsorted(starts, end, side="left")     # intervals starting before end
        return np.maximum(starts[lo:hi], start), np.minimum(ends[lo:hi], end)

    def _build_split_samples(self, split: str) -> list[_Window]:
        """Build gene-disjoint split windows using SpliceAI's held-out chromosomes."""
        gene_ids = np.arange(len(self.groups), dtype=np.int64)
        chrom = np.asarray([g.chrom for g in self.groups])
        paralog = np.asarray([g.paralog for g in self.groups], dtype=np.int64)
        is_test = np.isin(chrom, list(TEST_CHROMS)) & (paralog == 0)

        pool = gene_ids[~np.isin(chrom, list(TEST_CHROMS))]
        rng = np.random.default_rng(self.seed)
        n_val = min(self.num_val_genes, len(pool))
        val_gene_ids = set(rng.choice(pool, size=n_val, replace=False).tolist()) if n_val else set()
        test_gene_ids = set(gene_ids[is_test].tolist())
        if split == "test":
            keep = test_gene_ids
        elif split == "val":
            keep = val_gene_ids
        else:
            keep = set(pool.tolist()) - val_gene_ids

        samples: list[_Window] = []
        for gi in sorted(keep):
            group = self.groups[gi]
            if self._tx is not None:  # tx mode: tile the whole transcript from its 5' end
                tx0, tx1, _row = self._tx[gi]
                for w in range(ceil((tx1 - tx0) / self.window_size)):
                    start = (tx0 + w * self.window_size if group.strand == "+"
                             else tx1 - (w + 1) * self.window_size)
                    samples.append(_Window(gene_idx=gi, start=start))
                continue
            n_win = max(1, ceil(self._label_extent(group) / self.window_size))
            for w in range(n_win):
                samples.append(_Window(gene_idx=gi, start=group.start + w * self.window_size))
        if self._mask is not None:  # drop windows with no valid (unmasked, in-tx) position
            kept = [s for s in samples if self._n_valid(s) > 0]
            self.n_mask_dropped = len(samples) - len(kept)
            samples = kept
        return samples

    def _label_extent(self, group: _GeneGroup) -> int:
        """Site-span length to tile: the span, or its ``label_tile`` round-up."""
        span = group.end - group.start
        return span if self.label_tile is None else ceil(span / self.label_tile) * self.label_tile

    def _n_valid(self, sample: _Window) -> int:
        """Count a window's label positions that are inside the transcript and not masked."""
        group = self.groups[sample.gene_idx]
        start, end = sample.start, sample.start + self.window_size
        if self._tx is not None:
            tx0, tx1, _row = self._tx[sample.gene_idx]
            start, end = max(start, tx0), min(end, tx1)
        if self.label_tile is not None:
            end = min(end, group.start + self._label_extent(group))
        m0, m1 = self._mask_overlaps(group.chrom, group.strand, start, end)
        return max(0, end - start) - int((m1 - m0).sum())

    def gene_shards(self, n_genes: int) -> list[list[int]]:
        """Group this split's sample indices into shards of ``n_genes`` consecutive genes.

        Mirrors the original SpliceAI HDF5 chunks (``create_dataset.py``, CHUNK_SIZE 100):
        genes in transcript-table order, ``len(genes) // n_genes`` shards, the last one
        taking the remainder; each shard lists its genes' windows in order (5' -> 3').
        Needs ``tx_table``.
        """
        if self._tx is None:
            raise ValueError("gene_shards needs tx_table (shards follow the table order)")
        by_gene: dict[int, list[int]] = {}
        for i, sample in enumerate(self.samples):
            by_gene.setdefault(sample.gene_idx, []).append(i)
        genes = sorted(by_gene, key=lambda gi: self._tx[gi][2])
        n_shards = len(genes) // n_genes
        if n_shards == 0:
            raise ValueError(f"{len(genes)} genes < n_genes={n_genes}: no shard")
        bounds = [k * n_genes for k in range(n_shards)] + [len(genes)]
        return [[i for gi in genes[a:b] for i in by_gene[gi]]
                for a, b in zip(bounds[:-1], bounds[1:])]

    def _genome_file(self) -> GenomeH5:
        """Return a lazy, fork-safe :class:`GenomeH5` reader."""
        self._ensure_pid()
        if self._genome is None:
            self._genome = GenomeH5(self.genome_h5)
        return self._genome

    def _tabix_file(self) -> Any:
        """Return a lazy, fork-safe tabix reader."""
        import tabix  # lazy: only the label-query path needs pytabix (AG-env precompute doesn't)
        self._ensure_pid()
        if self._tabix is None:
            self._tabix = tabix.open(self.bed_path)
        return self._tabix

    def _query_sites(self, group: _GeneGroup, target_start: int, target_end: int) -> list[list[str]]:
        """Query BED rows overlapping ``[target_start, target_end)`` for one group."""
        import tabix  # lazy (see _tabix_file); needed here for tabix.TabixError below
        try:
            rows = self._tabix_file().query(group.chrom, target_start, target_end)
        except tabix.TabixError:
            return []
        keep = []
        for fields in rows:
            if (
                len(fields) >= 7
                and fields[3] == group.gene
                and fields[5] == group.strand
                and int(fields[6]) == group.paralog
            ):
                keep.append(fields)
        return keep

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        sample = self.samples[index]
        group = self.groups[sample.gene_idx]
        target_start = int(sample.start)
        target_end = target_start + self.window_size
        fetch_start = target_start - self.flanking_size
        fetch_end = target_end + self.flanking_size

        tx = self._tx[sample.gene_idx] if self._tx is not None else None

        # GenomeH5.fetch returns int codes (N/A/C/G/T = 0/1/2/3/4) on the requested
        # strand; out-of-bounds positions (chrom ends only) are N-padded. tx mode: also
        # everything outside the transcript (limit = its bounds), as in SpliceAI.
        codes = self._genome_file().fetch(
            group.chrom, fetch_start, fetch_end, reverse=(group.strand == "-"),
            limit=None if tx is None else (tx[0], tx[1]),
        )
        if codes.shape[0] != self.window_size + 2 * self.flanking_size:
            raise ValueError(f"sequence length {codes.shape[0]} does not match dataset input length")
        onehot = ONEHOT_NP[codes.astype(np.int64)]          # (L, 4) int8
        seq = torch.from_numpy(onehot.T.copy()).float()     # (4, L)

        label = np.full(self.window_size, LABEL_NONE, dtype=np.int64)
        seen: dict[int, int] = {}
        # tx mode: a '-' strand 3'-end window may start before 0 -> clamp the query
        for fields in self._query_sites(group, max(0, target_start), target_end):
            site_start = int(fields[1])
            idx = target_index(site_start, target_start, group.strand, self.window_size)
            value = SITE_TYPE_TO_LABEL[fields[4]]
            prev = seen.get(idx)
            if prev is not None and prev != value:
                label[idx] = LABEL_IGNORE                    # donor/acceptor collision
            elif label[idx] != LABEL_IGNORE:
                label[idx] = value
                seen[idx] = value

        # Optional ignore-mask: after main labeling, blank out flagged sites (e.g. csp012
        # liftOver train-leaks) so they count as neither positive nor negative.
        if self._ignore is not None:
            for site_start in self._ignore.get((group.gene, group.chrom, group.strand), ()):
                if target_start <= site_start < target_end:
                    label[target_index(site_start, target_start, group.strand, self.window_size)] = LABEL_IGNORE

        # tx mode: positions outside the transcript are neither positive nor negative
        if tx is not None:
            pos = np.arange(target_start, target_end)
            outside = (pos < tx[0]) | (pos >= tx[1])
            label[outside[::-1] if group.strand == "-" else outside] = LABEL_IGNORE

        # label_tile: positions beyond the label_tile-rounded site span are not labelled
        if self.label_tile is not None:
            beyond = np.arange(target_start, target_end) >= group.start + self._label_extent(group)
            label[beyond[::-1] if group.strand == "-" else beyond] = LABEL_IGNORE

        # Optional label mask: stranded intervals (e.g. low RNA-seq coverage) -> ignore
        if self._mask is not None:
            m0, m1 = self._mask_overlaps(group.chrom, group.strand, target_start, target_end)
            masked = np.zeros(self.window_size, dtype=bool)
            for a, b in zip(m0 - target_start, m1 - target_start):
                masked[a:b] = True
            label[masked[::-1] if group.strand == "-" else masked] = LABEL_IGNORE

        return seq, torch.from_numpy(label).long(), index
