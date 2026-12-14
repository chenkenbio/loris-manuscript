#!/usr/bin/env python3
r"""Codon-aware exon-body block-shuffle core (residual-safe views for the contrast dataset).

The permutation primitives that build the in-frame / off-frame training views for
:class:`loris_core.datasets.contrast_splice.ContrastiveSpliceDataset`. Pure numpy -- no
model, no genome/ORF I/O -- so it is importable everywhere and fully unit-testable.

Lifted primitives (with attribution)
------------------------------------
:func:`is_frame_preserving`, :class:`ShuffleRegion`, :func:`codon_starts`,
:func:`shuffleable_region`, :func:`block_shuffle`, and :func:`derive_seed` are lifted
**verbatim** (apart from docstring trimming) from the ``loris_codon_shuffle_probe``
skill's ``scripts/shuffle_sequence.py`` (author: Ken Chen). They are the validated core
of the shuffle probe; re-homing them here keeps the training views byte-identical to the
probe's construction and lets the probe verify the trained model on the same geometry.

New residual-safe helpers
-------------------------
The probe's ``frame_offset_region`` shifts the block grid but leaves an asymmetric
``δ``-nt head and a ragged trailing remainder **unshuffled** -- a boundary artifact the
adversary would exploit. It is deliberately **not** reused. Instead:

* :func:`framed_block_shuffle` -- a **circular** block grid at offset ``k``. Because a
  codon-aligned region's length is a multiple of 3, chunking it circularly into 3-mers
  starting ``k`` nt in tiles the whole region with no head/tail remainder; permuting the
  chunk order moves **every** base (position-matched across ``k``) while preserving each
  base's register (``pos % 3``) for any ``k``. ``k = 0`` chunks are true codons (codon
  identity preserved = *in-frame*); ``k in {1, 2}`` chunks straddle codon boundaries
  (codon identity destroyed = *off-frame*).
* :func:`register_class_shuffle` -- permutes bases independently within each register
  class (``pos % 3``). Byte-identical positions / composition / register to the in-frame
  codon-block shuffle; only codon coherence differs (a codon's three bases scatter). The
  position-matched off-frame counterpart used by ``--shuffle-scheme register_perm``.
* :func:`codon_within_shuffle` -- permutes codon order, then the 3 bases inside each codon.
  Breaks register (per-phase composition) -- the periodicity-disrupting view of the
  ``phase_random`` contrast, paired with :func:`register_class_shuffle`.

All new helpers keep everything outside ``[region_start, region_end)`` byte-identical,
so the protected junction margins (exonic consensus) and intronic flanks are never touched.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Default exonic margin (bp) protected at each junction (skip the codon within 3 nt of
#: the junction, start from the next codon).
DEFAULT_MARGIN = 3
#: Default minimum number of shuffleable codons for an exon to be usable.
DEFAULT_MIN_SHUFFLE_CODONS = 2


def is_frame_preserving(k: int) -> bool:
    """Return True if a block size ``k`` preserves reading-frame register (``k % 3 == 0``).

    On a codon-aligned region (start at ``phase == 0``, length a multiple of 3), block
    shuffling with a multiple-of-3 ``k`` moves whole codons, so every base keeps its
    ``position % 3`` register and the frame is preserved; any other ``k`` breaks it.
    """
    return k % 3 == 0


@dataclass(frozen=True)
class ShuffleRegion:
    """Codon/region geometry for one exon (all indices exon-local, sense-oriented).

    Attributes
    ----------
    exon_len : int
        Exon length ``L`` in bp.
    first_codon_start : int
        Exon-local start of the first in-frame codon (``phase == 0``); ``-1`` if none.
    region_start, region_end : int
        Half-open span ``[region_start, region_end)`` that gets shuffled; both ``0`` when
        ``status != "kept"``. ``region_end - region_start`` is a multiple of 3.
    n_shuffle_codons : int
        Number of codons inside the region.
    status : str
        ``"kept"`` if usable, else a reject reason (``"no_codon"`` /
        ``"no_shuffleable_codon"`` / ``"frame_break"`` / ``"too_few_codons"``).
    """

    exon_len: int
    first_codon_start: int
    region_start: int
    region_end: int
    n_shuffle_codons: int
    status: str

    @property
    def region_len(self) -> int:
        """Length of the shuffleable region in bp (``0`` when not kept)."""
        return self.region_end - self.region_start


def codon_starts(phase: np.ndarray) -> list[int]:
    """Return exon-local start indices of in-frame codons.

    A codon starts at every ``c`` with ``phase[c] == 0`` and ``c + 3 <= len(phase)``.

    Parameters
    ----------
    phase : numpy.ndarray
        Sense-oriented per-base codon phase in ``{0, 1, 2}`` (``-1`` elsewhere).
    """
    phase = np.asarray(phase)
    length = phase.shape[0]
    return [int(c) for c in np.flatnonzero(phase == 0) if c + 3 <= length]


def shuffleable_region(
    phase: np.ndarray,
    margin: int = DEFAULT_MARGIN,
    min_shuffle_codons: int = DEFAULT_MIN_SHUFFLE_CODONS,
) -> ShuffleRegion:
    """Compute the shuffleable exon-body region from a sense-oriented phase array.

    Parameters
    ----------
    phase : numpy.ndarray
        Sense-oriented per-base codon phase (``{0, 1, 2}``; ``-1`` = non-coding /
        ambiguous / stop), length ``L = exon_len``.
    margin : int, default 3
        Exonic bp protected at each junction. A codon ``[c, c+3)`` is shuffleable only if
        ``c >= margin`` and ``L - (c + 3) >= margin``.
    min_shuffle_codons : int, default 2
        Minimum number of codons the region must contain to be ``"kept"``.

    Returns
    -------
    ShuffleRegion
        Region geometry and a ``status``. On any reject reason the span is empty.
    """
    phase = np.asarray(phase)
    length = int(phase.shape[0])
    starts = codon_starts(phase)
    first = starts[0] if starts else -1

    def reject(reason: str) -> ShuffleRegion:
        return ShuffleRegion(length, first, 0, 0, 0, reason)

    if not starts:
        return reject("no_codon")

    shuffleable = [c for c in starts if c >= margin and length - (c + 3) >= margin]
    if not shuffleable:
        return reject("no_shuffleable_codon")

    region_start = shuffleable[0]
    region_end = shuffleable[-1] + 3
    span = phase[region_start:region_end]
    # Clean single-frame check: the region must tile exactly as 0,1,2,0,1,2,...
    if span.shape[0] % 3 != 0 or not np.array_equal(
        span.reshape(-1, 3), np.tile(np.array([0, 1, 2], dtype=span.dtype), (span.shape[0] // 3, 1))
    ):
        return reject("frame_break")

    n_codons = span.shape[0] // 3
    if n_codons < min_shuffle_codons:
        return reject("too_few_codons")

    return ShuffleRegion(length, first, region_start, region_end, n_codons, "kept")


def block_shuffle(
    codes: np.ndarray,
    region_start: int,
    region_end: int,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a copy of ``codes`` with ``[region_start, region_end)`` block-shuffled.

    The region is chunked into consecutive ``k``-mers from ``region_start`` (a final
    partial chunk of ``< k`` bases is kept when the span is not a multiple of ``k``), the
    chunk order is permuted with ``rng``, and the chunks are rejoined in place. A
    permutation preserves the region's mononucleotide multiset for every ``k``. Used by
    the ``frame_register`` contrast (in-frame ``k in {3,6,9}`` vs off-frame
    ``k in {1,2,4,5}``), where register is the intended discriminant.

    Parameters
    ----------
    codes : numpy.ndarray
        1-D sequence array (int codes); not modified in place.
    region_start, region_end : int
        Half-open span to shuffle.
    k : int
        Block size.
    rng : numpy.random.Generator
        Seeded RNG driving the chunk-order permutation.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    out = np.asarray(codes).copy()
    region = out[region_start:region_end]
    n = region.shape[0]
    bounds = list(range(0, n, k)) + [n]
    chunks = [region[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    perm = rng.permutation(len(chunks))
    out[region_start:region_end] = np.concatenate([chunks[p] for p in perm]) if chunks else region
    return out


def framed_block_shuffle(
    codes: np.ndarray,
    region_start: int,
    region_end: int,
    k: int,
    rng: np.random.Generator,
    block_size: int = 3,
) -> np.ndarray:
    """Circular block-shuffle of ``[region_start, region_end)`` at grid offset ``k``.

    Chunks the region into ``block_size``-mers on a **circular** grid starting ``k`` nt in,
    permutes the chunk order, and writes the chunks back to the same position slots. The
    region length must be a multiple of ``block_size`` (guaranteed for a codon-aligned
    :func:`shuffleable_region` with ``block_size == 3``), so the circular grid tiles the
    region with no ragged head/tail -- **every** base moves for **every** ``k``
    (position-matched across ``k``). For ``block_size == 3`` each base keeps its register
    (``pos % 3``) for any ``k`` (chunk starts are all ``≡ k mod 3`` and within-chunk offset
    is preserved), so ``k`` selects codon *coherence* only:

    * ``k == 0`` -- chunks are true codons -> codon identity preserved (*in-frame*).
    * ``k in {1, 2}`` -- chunks straddle codon boundaries -> identity destroyed (*off-frame*).

    Parameters
    ----------
    codes : numpy.ndarray
        1-D sequence array (int codes); not modified in place.
    region_start, region_end : int
        Half-open codon-aligned span (``(region_end - region_start) % block_size == 0``).
    k : int
        Grid offset in nt (taken ``mod block_size``); ``0`` = in-frame, ``1``/``2`` = off-frame.
    rng : numpy.random.Generator
        Seeded RNG driving the chunk-order permutation.
    block_size : int, default 3
        Chunk size (3 = codon).

    Returns
    -------
    numpy.ndarray
        A shuffled copy of ``codes`` (same dtype / length).
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    out = np.asarray(codes).copy()
    m = int(region_end - region_start)
    if m < block_size * 2:
        return out                                     # too short to permute meaningfully
    if m % block_size != 0:
        raise ValueError(
            f"framed_block_shuffle needs region length ({m}) divisible by block_size "
            f"({block_size}); use block_shuffle for register-breaking sizes"
        )
    nb = m // block_size
    k = int(k) % block_size
    region = out[region_start:region_end]              # view of `out` (original content)
    # region-local position lists per block slot (circular), in block order
    slots = [((k + block_size * b + np.arange(block_size)) % m) for b in range(nb)]
    perm = rng.permutation(nb)
    new = region.copy()
    for b in range(nb):
        new[slots[b]] = region[slots[perm[b]]]         # slot b receives block perm[b]'s content
    out[region_start:region_end] = new
    return out


def register_class_shuffle(
    codes: np.ndarray,
    region_start: int,
    region_end: int,
    rng: np.random.Generator,
    n_registers: int = 3,
) -> np.ndarray:
    """Permute bases within each register class (``pos % n_registers``) of the region.

    A base at region-offset ``j`` is permuted only among positions sharing ``j %
    n_registers``, so per-position register is **exactly** preserved and the shuffled
    positions / composition are byte-identical to any other register-preserving view;
    only codon coherence is destroyed (a codon's three bases scatter to three codons).
    The position-matched off-frame counterpart to the in-frame codon-block shuffle
    (``framed_block_shuffle(..., k=0)``), used by ``--shuffle-scheme register_perm``.

    Parameters
    ----------
    codes : numpy.ndarray
        1-D sequence array (int codes); not modified in place.
    region_start, region_end : int
        Half-open span to shuffle.
    rng : numpy.random.Generator
        Seeded RNG driving the within-class permutations.
    n_registers : int, default 3
        Number of register classes (3 = codon frame).
    """
    out = np.asarray(codes).copy()
    region = out[region_start:region_end]
    m = region.shape[0]
    for r in range(n_registers):
        idx = np.arange(r, m, n_registers)
        if idx.shape[0] > 1:
            region[idx] = region[idx][rng.permutation(idx.shape[0])]
    out[region_start:region_end] = region
    return out


def codon_within_shuffle(
    codes: np.ndarray,
    region_start: int,
    region_end: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute codon order, then the 3 bases inside each codon (periodicity-disrupting view).

    The codon-aligned region (length a multiple of 3) is chunked on the in-frame grid, the
    codon order is permuted, and each codon's 3 bases are then permuted independently
    (``rng.permuted(..., axis=1)``). Per-codon base multisets are kept but a base's register
    (``pos % 3``) is randomized, so per-phase composition is destroyed -- ~ a mononucleotide
    shuffle, displacement-matched to :func:`register_class_shuffle` (the
    periodicity-preserving counterpart of the ``phase_random`` contrast).

    Parameters
    ----------
    codes : numpy.ndarray
        1-D sequence array (int codes); not modified in place.
    region_start, region_end : int
        Half-open codon-aligned span (``(region_end - region_start) % 3 == 0``).
    rng : numpy.random.Generator
        Seeded RNG driving both permutations.
    """
    out = np.asarray(codes).copy()
    m = int(region_end - region_start)
    if m % 3 != 0:
        raise ValueError(f"codon_within_shuffle needs region length ({m}) divisible by 3")
    codons = out[region_start:region_end].reshape(-1, 3)
    codons = rng.permuted(codons[rng.permutation(codons.shape[0])], axis=1)
    out[region_start:region_end] = codons.reshape(-1)
    return out


def derive_seed(base_seed: int, exon_index: int, k: int, replicate: int, codon_offset: int = 0) -> int:
    """Derive a reproducible 32-bit seed for one ``(exon, k, replicate[, offset])`` shuffle.

    Uses :class:`numpy.random.SeedSequence` so the returned integer is a stable function
    of the run-level ``base_seed`` and the shuffle identity. Lifted from the shuffle probe;
    kept for deterministic (reproducible) shuffles in tests and optional deterministic
    dataset modes.
    """
    entropy = [int(base_seed), int(exon_index), int(k), int(replicate)]
    if codon_offset:
        entropy.append(int(codon_offset))
    ss = np.random.SeedSequence(entropy)
    return int(ss.generate_state(1, dtype=np.uint32)[0])
