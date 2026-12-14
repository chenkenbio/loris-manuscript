#!/usr/bin/env python3
r"""Contrastive splice dataset: real seq + in-frame / off-frame exon-body shuffle views.

:class:`ContrastiveSpliceDataset` composes
:class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset` (reusing its genome fetch,
gene-disjoint splits, fork-safety, and ``target_index``) and adds, per window, the two
codon-shuffle views the site-level adversary (:mod:`loris_core.models.contrastive`)
discriminates, plus stochastic alternative-splice-site resolution.

Each item is a **6-tuple** (fixed shapes -> default collate works)::

    (seq_real (4, L), label (W,), seq_inframe (4, L), seq_offframe (4, L),
     site_mask (W,) bool, dom_ignore (bool scalar))

With ``emit_body_mask=True`` a 7th element ``body_mask (W,) bool`` is appended (marking the
shuffled exon-body output-window positions -- used by the exon-body-pooled probe); the
default keeps the 6-tuple so the trainer / existing tests are untouched.

* ``seq_real`` / ``label`` are exactly the base dataset's outputs (with alternative-site
  resolution applied to ``label``, below).
* ``seq_inframe`` / ``seq_offframe`` copy ``seq_real`` and, for each shuffleable exon whose
  splice site lands in the output window, permute **only** that exon's codon-tiled body
  (the protected :func:`loris_core.datasets._shuffle.shuffleable_region`) so the two views
  differ *only* by codon coherence -- byte-identical positions, composition and per-base
  register (see :mod:`loris_core.datasets._shuffle`). Junction consensus + intronic flanks
  are never touched.
* ``site_mask`` marks the output indices of the shuffled exons' sites (only where ``label``
  actually carries that donor/acceptor class), so the adversary reads embeddings at genuine
  training sites.
* ``dom_ignore`` is ``True`` when no exon was shuffled (lncRNA / no-CDS / no-shuffleable
  window) -- the adversary skips the window, the splice CE still applies.

Contrast axis (``contrast``)
----------------------------
* ``codon_identity`` (default) -- both views are register-preserving; in-frame = true
  codons (identity kept), off-frame = codon-straddling (identity destroyed). Isolates codon
  usage with register held constant.
* ``frame_register`` -- in-frame = block size in ``{3,6,9}`` (register preserved), off-frame
  = ``{1,2,4,5}`` (register broken). Isolates reading-frame register.
* ``phase_random`` -- ``seq_inframe`` slot = within-register permutation (per-phase
  composition / 3-nt periodicity preserved), ``seq_offframe`` slot = codon-order + within-codon
  permutation (periodicity destroyed, ~ mononucleotide shuffle). Isolates 3-nt periodicity.
* ``both`` -- reserved (two heads / two view pairs); raises ``NotImplementedError``.

Shuffle scheme (``shuffle_scheme``, ``codon_identity`` only)
-----------------------------------------------------------
* ``framed`` (default) -- circular block grid at offset 0 (in-frame) vs 1/2 (off-frame).
* ``register_perm`` -- in-frame codon-block shuffle vs within-register permutation
  (byte-identical positions/composition/register; only codon coherence differs).

Alternative-site resolution
---------------------------
For each A3SS / A5SS competition group (from the structure table) with >=2 competing sites
in the window, one form is picked at random and the other competing sites are set to
``-100`` (ignore) in ``label`` -- reseeded per ``__getitem__`` so resolution varies across
steps.

Fork-safety: the ORF-track handle is opened lazily per-PID (reusing the base class's
``_ensure_pid``); the structure tables are preloaded into plain dicts (no file handle).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import torch

from loris_core._io._orf import ORFTrackH5
from loris_core.datasets import _shuffle
from loris_core.datasets.splice_bed import (
    LABEL_ACCEPTOR,
    LABEL_DONOR,
    LABEL_IGNORE,
    SpliceSiteBedDataset,
    expand_path,
    target_index,
)

#: Block sizes for the ``frame_register`` contrast (register-preserving vs register-breaking).
_FRAME_KEEP = (3, 6, 9)
_FRAME_BREAK = (1, 2, 4, 5)
#: Off-frame grid offsets for the ``codon_identity`` ``framed`` scheme.
_FRAMED_OFFSETS = (1, 2)


class ContrastiveSpliceDataset(SpliceSiteBedDataset):
    """Splice-site dataset augmented with codon-shuffle views + alt-site resolution.

    Parameters
    ----------
    aux_track : str
        ORF codon-phase track HDF5 (:class:`loris_core._io._orf.ORFTrackH5`), GRCh37-aligned
        with the genome / BEDs.
    structure_exons : str
        ``*.exons.parquet`` from :mod:`loris_core.datasets.build_contrast_structure`
        (internal exons + strand-aware donor/acceptor site coords + ``is_cds``).
    structure_competition : str
        ``*.competition.parquet`` (A3SS / A5SS competing edges) from the same builder.
    contrast : {"codon_identity", "frame_register", "phase_random", "both"}, default "codon_identity"
        Which shortcut the two views isolate. ``both`` is a reserved stub.
    shuffle_scheme : {"framed", "register_perm"}, default "framed"
        View construction for ``codon_identity`` (ignored for ``frame_register``).
    margin : int, default 3
        Exonic bp protected at each junction (the exonic consensus).
    margin_range : tuple of (int, int) or None, default None
        If set, the protected margin is drawn per exon per item from ``U{lo..hi}`` (item rng;
        shared by both views) instead of the fixed ``margin``. ``None`` = fixed ``margin``.
    resolve_alt_sites : bool, default True
        Apply stochastic A3SS/A5SS resolution to ``label``.
    deterministic_seed : int or None, default None
        If set, per-item RNG is seeded by ``(deterministic_seed, index)`` (reproducible);
        else fresh OS entropy per call (epoch-varying, the training default).
    emit_body_mask : bool, default False
        If True, append a 7th item ``body_mask (W,)`` marking the shuffled exon-body positions
        that fall inside the output window (for the exon-body-pooled probe). Default keeps the
        6-tuple so the trainer / existing tests are unaffected.
    **kwargs
        Forwarded to :class:`SpliceSiteBedDataset` (``bed_path``, ``genome_h5``, ``split``,
        ``window_size``, ``flanking_size``, ``seed``, ``num_val_genes``, ...).
    """

    def __init__(
        self,
        *,
        aux_track: str,
        structure_exons: str,
        structure_competition: str,
        contrast: str = "codon_identity",
        shuffle_scheme: str = "framed",
        margin: int = 3,
        margin_range: tuple[int, int] | None = None,
        resolve_alt_sites: bool = True,
        deterministic_seed: int | None = None,
        emit_body_mask: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if contrast == "both":
            raise NotImplementedError(
                "contrast='both' (two heads / two view pairs) is a reserved extension "
                "point; use 'codon_identity' or 'frame_register'."
            )
        if contrast not in ("codon_identity", "frame_register", "phase_random"):
            raise ValueError(f"unknown contrast {contrast!r}")
        if margin_range is not None and not 0 <= margin_range[0] <= margin_range[1]:
            raise ValueError(f"margin_range must be 0 <= lo <= hi, got {margin_range}")
        if shuffle_scheme not in ("framed", "register_perm"):
            raise ValueError(f"unknown shuffle_scheme {shuffle_scheme!r}")
        self.aux_track = expand_path(aux_track)
        self.contrast = contrast
        self.shuffle_scheme = shuffle_scheme
        self.margin = int(margin)
        self.margin_range = None if margin_range is None else (int(margin_range[0]), int(margin_range[1]))
        self.resolve_alt_sites = bool(resolve_alt_sites)
        self.deterministic_seed = deterministic_seed
        self.emit_body_mask = bool(emit_body_mask)
        self._track: ORFTrackH5 | None = None

        # Only structure for genes we actually train on (shrinks the in-memory dicts).
        train_genes = {(g.gene, g.chrom, g.strand) for g in self.groups}
        self._exons = self._load_exons(expand_path(structure_exons), train_genes)
        self._comp = self._load_competition(expand_path(structure_competition), train_genes)

    # ------------------------------------------------------------------ structure load
    @staticmethod
    def _load_exons(
        path: str, keep: set[tuple[str, str, str]]
    ) -> dict[tuple[str, str, str], list[tuple[int, int, int, int]]]:
        """Load CDS internal exons into ``(gene, chrom, strand) -> [(es, ee, donor, acc)]``."""
        df = pl.read_parquet(
            path, columns=["gene_name", "chrom", "strand", "exon_start", "exon_end",
                           "donor_pos", "acceptor_pos", "is_cds"]
        ).filter(pl.col("is_cds"))
        out: dict[tuple[str, str, str], list[tuple[int, int, int, int]]] = {}
        for r in df.iter_rows(named=True):
            key = (r["gene_name"], r["chrom"], r["strand"])
            if key not in keep:
                continue
            out.setdefault(key, []).append(
                (r["exon_start"], r["exon_end"], r["donor_pos"], r["acceptor_pos"])
            )
        return out

    @staticmethod
    def _load_competition(
        path: str, keep: set[tuple[str, str, str]]
    ) -> dict[tuple[str, str, str], list[tuple[str, np.ndarray]]]:
        """Load competition groups into ``(gene, chrom, strand) -> [(comp_type, var_pos[])]``.

        ``var_pos`` is the array of *distinct competing* site coords for the group (acceptors
        for A3SS, donors for A5SS -- the sites that differ between forms).
        """
        df = pl.read_parquet(
            path, columns=["gene_name", "chrom", "strand", "comp_type", "group_id",
                           "donor_pos", "acceptor_pos"]
        )
        out: dict[tuple[str, str, str], list[tuple[str, np.ndarray]]] = {}
        for (gene, chrom, strand, comp_type, _gid), grp in df.group_by(
            ["gene_name", "chrom", "strand", "comp_type", "group_id"], maintain_order=True
        ):
            key = (gene, chrom, strand)
            if key not in keep:
                continue
            var_col = "acceptor_pos" if comp_type == "A3SS" else "donor_pos"
            var_pos = np.unique(grp[var_col].to_numpy())
            out.setdefault(key, []).append((comp_type, var_pos))
        return out

    # ------------------------------------------------------------------ fork-safe track
    def __getstate__(self) -> dict[str, Any]:
        """Drop the ORF-track handle before DataLoader worker pickling."""
        state = super().__getstate__()
        state["_track"] = None
        return state

    def close(self) -> None:
        """Close the ORF-track handle in addition to the genome/tabix handles."""
        super().close()
        close_track = getattr(self._track, "close", None)
        if close_track is not None:
            close_track()
        self._track = None

    def _track_file(self) -> ORFTrackH5:
        """Return a lazy, fork-safe ORF-track reader."""
        self._ensure_pid()
        if self._track is None:
            self._track = ORFTrackH5(self.aux_track)
        return self._track

    # ------------------------------------------------------------------ per-item helpers
    def _phase_for_exon(self, chrom: str, es: int, ee: int, strand: str) -> np.ndarray:
        """Sense-oriented per-base codon phase (``{0,1,2}``; ``-1`` else) over ``[es, ee)``."""
        orf = self._track_file().fetch(chrom, es, ee, strand=strand, reverse=(strand == "-"))  # (n,3)
        mult = orf.sum(axis=1)
        single = mult == 1
        phase = np.full(orf.shape[0], -1, dtype=np.int64)
        if single.any():
            phase[single] = np.argmax(orf[single], axis=1)
        return phase

    @staticmethod
    def _region_input_span(
        es: int, ee: int, rs: int, re: int, fetch_start: int, strand: str, length: int
    ) -> tuple[int, int]:
        """Map an exon-local shuffleable region ``[rs, re)`` to input-window indices.

        For both strands the mapping is contiguous and increasing in exon-local offset, so
        a permutation computed in exon-local (sense) order applies directly to the input
        columns. ``+``: ``in_lo = es - fetch_start + rs``. ``-`` (input reverse-complemented):
        ``in_lo = (L-1) - (ee-1 - fetch_start) + rs`` (exon-local 0 == genomic ``ee-1``).
        """
        if strand == "+":
            in_lo = es - fetch_start + rs
        else:
            base = (length - 1) - (ee - 1 - fetch_start)
            in_lo = base + rs
        return in_lo, in_lo + (re - rs)

    def _shuffle_perm(self, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(perm_inframe, perm_offframe)`` position permutations of ``arange(m)``."""
        idx = np.arange(m)
        if self.contrast == "phase_random":
            perm_in = _shuffle.register_class_shuffle(idx, 0, m, rng, n_registers=3)
            perm_off = _shuffle.codon_within_shuffle(idx, 0, m, rng)
        elif self.contrast == "frame_register":
            k_in = int(rng.choice(_FRAME_KEEP))
            k_off = int(rng.choice(_FRAME_BREAK))
            perm_in = _shuffle.block_shuffle(idx, 0, m, k_in, rng)
            perm_off = _shuffle.block_shuffle(idx, 0, m, k_off, rng)
        elif self.shuffle_scheme == "register_perm":
            perm_in = _shuffle.framed_block_shuffle(idx, 0, m, 0, rng, block_size=3)
            perm_off = _shuffle.register_class_shuffle(idx, 0, m, rng, n_registers=3)
        else:  # framed
            delta = int(rng.choice(_FRAMED_OFFSETS))
            perm_in = _shuffle.framed_block_shuffle(idx, 0, m, 0, rng, block_size=3)
            perm_off = _shuffle.framed_block_shuffle(idx, 0, m, delta, rng, block_size=3)
        return perm_in, perm_off

    def _resolve_alt(self, gene_key, label, target_start, target_end, strand, rng) -> None:
        """Randomly keep one competing form per in-window A3SS/A5SS group; ``-100`` the rest."""
        for _comp_type, var_pos in self._comp.get(gene_key, ()):
            in_win = var_pos[(var_pos >= target_start) & (var_pos < target_end)]
            if in_win.shape[0] < 2:
                continue
            keep = int(rng.choice(in_win))
            for p in in_win:
                if int(p) != keep:
                    label[target_index(int(p), target_start, strand, self.window_size)] = LABEL_IGNORE

    # ------------------------------------------------------------------ __getitem__
    def __getitem__(self, index: int):
        seq_real, label, _ = super().__getitem__(index)
        sample = self.samples[index]
        group = self.groups[sample.gene_idx]
        target_start = int(sample.start)
        target_end = target_start + self.window_size
        fetch_start = target_start - self.flanking_size
        length = self.window_size + 2 * self.flanking_size
        strand = group.strand
        gene_key = (group.gene, group.chrom, strand)

        rng = (
            np.random.default_rng(_shuffle.derive_seed(self.deterministic_seed, index, 0, 0))
            if self.deterministic_seed is not None
            else np.random.default_rng()
        )

        label_np = label.numpy().copy()
        if self.resolve_alt_sites:
            self._resolve_alt(gene_key, label_np, target_start, target_end, strand, rng)

        seq_inframe = seq_real.clone()
        seq_offframe = seq_real.clone()
        site_mask = np.zeros(self.window_size, dtype=bool)
        touched = np.zeros(length, dtype=bool)

        for es, ee, donor_pos, acceptor_pos in self._exons.get(gene_key, ()):
            # only exons fully inside the input window with a site in the output window
            if es < fetch_start or ee > fetch_start + length:
                continue
            sites = [(donor_pos, LABEL_DONOR), (acceptor_pos, LABEL_ACCEPTOR)]
            in_win = [(p, cls) for p, cls in sites if target_start <= p < target_end]
            if not in_win:
                continue
            phase = self._phase_for_exon(group.chrom, es, ee, strand)
            margin = (self.margin if self.margin_range is None
                      else int(rng.integers(self.margin_range[0], self.margin_range[1] + 1)))
            reg = _shuffle.shuffleable_region(phase, margin=margin)
            if reg.status != "kept":
                continue
            in_lo, in_hi = self._region_input_span(es, ee, reg.region_start, reg.region_end,
                                                   fetch_start, strand, length)
            if in_lo < 0 or in_hi > length or touched[in_lo:in_hi].any():
                continue
            m = in_hi - in_lo
            perm_in, perm_off = self._shuffle_perm(m, rng)
            seq_inframe[:, in_lo:in_hi] = seq_real[:, in_lo:in_hi][:, perm_in]
            seq_offframe[:, in_lo:in_hi] = seq_real[:, in_lo:in_hi][:, perm_off]
            touched[in_lo:in_hi] = True
            # mark the exon's site(s) only where the (resolved) label still carries that class
            for p, cls in in_win:
                oi = target_index(p, target_start, strand, self.window_size)
                if label_np[oi] == cls:
                    site_mask[oi] = True

        dom_ignore = not site_mask.any()
        item = (
            seq_real,
            torch.from_numpy(label_np).long(),
            seq_inframe,
            seq_offframe,
            torch.from_numpy(site_mask),
            torch.tensor(dom_ignore),
        )
        if not self.emit_body_mask:
            return item
        # shuffled exon-body positions inside the OUTPUT window (input cols [flank, flank+W)),
        # aligned 1:1 with the (W,) site_mask / logits / hidden-state window.
        body_mask = touched[self.flanking_size:self.flanking_size + self.window_size].copy()
        return (*item, torch.from_numpy(body_mask))
