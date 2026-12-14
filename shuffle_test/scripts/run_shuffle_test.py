#!/usr/bin/env python3
r"""Score exon-body block shuffles through the frozen SpliceAI-series models (torch env).

For every kept exon in the manifest this builds the sense-oriented input window, holds
the splice consensus fixed, and permutes only the exon body across a sweep of block sizes
(default k=1..9), ``--n-shuffles`` replicates each. It also emits a **codon-disrupting**
off-frame variant at the register-preserving ``k in {3, 6}``: the aligned span is
**translated** by ``δ = +1`` and ``δ = −1`` nt -- a same-length shift of the block grid -- which
keeps every base's reading-frame register but destroys codon identity, so ``Δ(disrupted) −
Δ(aligned)`` at a fixed ``k`` isolates codon-*usage* with the block-size/length trend matched.
Every exon gets **both** shifts: the manifest region is trimmed by whole codons to the
codon-test span (:func:`shuffle_sequence.codon_test_span`) so ``[a ± 1, b ± 1)`` keep the
``--margin`` at both junctions, every ``k`` shuffles that span, and each replicate's one
permutation is shared by ``δ = 0, +1, −1``. Rows per exon: ``1 + |k| n + 2 · 2 n``
(``n = --n-shuffles``, default 20; ``|k| = 9``).
``--perm-table`` (opt-in, csh013) replaces the seeded permutations with saved chunk orders
from ``stopfree_perms.py`` (no in-frame stop gained); everything else is unchanged. A table
``cds_grid0`` column (csh015: a ``--no-frame`` plain span off the codon grid) gives the CDS
grid of the replay stop check. A table row whose span is a **sub-span** of the manifest span
(csh017 ``--anchor-split``: length a multiple of ``k``, the leftover bases held in place)
shuffles only that sub-span; the stop check stays on the whole manifest span. The replay
stop check reads the exon bases only, as the perms scripts do (2026-11-22, csh021 0 nt margin).
``--anchor-split`` (opt-in, csh018) does the same for the seeded shuffles: replicates
``r < n // 2`` shuffle ``[s, e - rem)``, the rest ``[s + rem, e)`` (``rem = (e - s) % k``).
Every variant + the original share one length, so a single batched forward per model
member per exon yields all their donor (5'SS) and acceptor (3'SS) probabilities, read
at the exact site: P of the annotated base (``_window_max(..., 0)``). The +/-3 window-max
readout (``--site-halfwidth``) was removed 2026-11-19; reproduce it at backup 2f189c3.

Window geometry (``flank = member.flanking_size`` = 5000, ``pad = --site-pad``):

    L = exon_len + 2 * (flank + pad)          # fetched sense window
    W = L - 2 * flank = exon_len + 2 * pad     # model output window
    exon occupies output indices [pad, pad + exon_len)
    acceptor read at output idx  pad           (exon's first sense base)
    donor    read at output idx  pad+exon_len-1 (exon's last sense base)

The ``pad`` keeps both sites >= ``pad`` bp off the output-window edge. Output = one tidy Parquet, one row per (exon x handle x mode x replicate);
``--per-member`` additionally writes each ensemble member's own row.

Models come from ``--handle`` (frozen loris_spliceai_series release), ``--ckpt
NAME=PATH[,PATH...]`` (raw vanilla ``SpliceAI`` ``best.pt`` checkpoints, e.g. the hyp001
from-scratch arms -- rebuilt from the checkpoint's own ``config``; adversarial ``*.adv.pt``
wrappers are rejected), and/or ``--pangolin-orig NAME`` (the **genuine published Pangolin**
as one 12-member arm -- see :mod:`pangolin_orig`; reads a merged per-tissue ``P(splice)``
track, so its donor/acceptor numbers are positional reads of the *same* head). Any source
fills the ``handle`` output column with its name; all sources can be combined in one run.
``--ag-ckpt NAME=PATH`` adds a loris_core ``AlphaGenomeForSpliceSite`` checkpoint (csp027 base
or lncRNA fine-tune; :class:`alphagenome_adapter.AlphaGenomeCkptMember`).
``--splicebert-ckpt NAME=PATH`` adds a loris_core ``SpliceBERTForSpliceSite`` checkpoint (1,024-nt
token classifier; each site read from its own site-centred crop, ±512 nt of context;
:class:`splicebert_adapter.SplicebertCkptMember`).

Env: ``$HOME/opt/miniforge3/envs/torch/bin/python`` (needs torch). The repo root is put first
on ``sys.path`` (below), so ``import loris_core._io._genome`` resolves to the vendored
``loris_core/``; ``loris.shuffle`` comes from the loris-splicing package. Third-party clones
come from ``--pangolin-root`` / ``--sptransformer-root`` / ``--alphagenome-root`` /
``--spliceai2-root`` or ``$PANGOLIN_ROOT`` / ``$SPT_ROOT`` / ``$AG_ROOT`` / ``$SPLICEAI2_ROOT``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
# The frozen SpliceAI-series release (loader + inference + window-max idiom).
sys.path.insert(0, str(SKILL_ROOT / "loris_spliceai_series"))
sys.path.insert(0, str(SKILL_ROOT.parent))  # release repo root: loris.shuffle + vendored loris_core

from _phase import fetch_phase  # noqa: E402
from loris.shuffle import (  # noqa: E402
    DEFAULT_BLOCK_SIZES,
    DEFAULT_MARGIN,
    block_shuffle,
    codon_test_span,
    derive_seed,
    frame_offset_region,
    inframe_stops,
    shuffleable_region,
)
from model.inference import ACCEPTOR, DONOR, _window_max  # noqa: E402
from model.loader import load  # noqa: E402
from model.spliceai import SpliceAI  # noqa: E402  (frozen arch, for the raw --ckpt path)

logger = logging.getLogger("run_shuffle_test")

#: code -> one-hot row (row 0 == N == all-zero), channel order A/C/G/T (N/A/C/G/T=0..4).
_ONEHOT = np.concatenate([np.zeros((1, 4), dtype=np.float32), np.eye(4, dtype=np.float32)])
#: sentinel member label for the ensemble-mean rows when --per-member is set.
_MEAN_LABEL = "ensemble_mean"
#: largest register-preserving block size that gets the codon-disrupting off-frame variant
#: (matches analyze_shuffle.CODON_DISRUPT_MAX_K). k >= 9 is skipped -- a >=9 nt block likely
#: keeps an exonic splicing enhancer/silencer intact regardless of the grid offset -- so
#: generating its off-frame rows would only waste compute (they are dropped downstream).
CODON_DISRUPT_MAX_K = 6
#: the only off-frame set the codon test accepts: both shifts, never one direction alone.
CODON_DISRUPT_OFFSETS = (1, -1)
#: default minimum codons in the codon-test span (an exon below it is skipped).
MIN_SHUFFLE_CODONS = 10


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def onehot_batch(windows: np.ndarray) -> torch.Tensor:
    """One-hot a ``(B, L)`` int-code batch to a ``(B, 4, L)`` float32 tensor."""
    oh = _ONEHOT[windows]                       # (B, L, 4)
    return torch.from_numpy(np.ascontiguousarray(oh.transpose(0, 2, 1)))


def load_perm_table(
    path: str,
) -> dict[tuple[str, int, int], tuple[int, int, np.ndarray, int | None]]:
    """Read a ``stopfree_perms.py`` table into ``{(exon_id, k, replicate): (a, b, order, grid0)}``.

    ``[a, b)`` is the aligned (``δ = 0``) codon-test span, recovered from every row as
    ``span - codon_offset``; the ``δ`` rows of one ``(exon, k, replicate)`` must share it and
    the chunk order, and every row must report 0 in-frame stops (raises otherwise).
    ``grid0`` is the optional ``cds_grid0`` column (exon-local CDS codon-start residue, for a
    span off the codon grid, csh015); ``None`` when the table has no such column (csh013).
    """
    src = gzip.open(path).read() if path.endswith(".gz") else path
    has_grid = "cds_grid0" in pl.read_csv(src, separator="\t", n_rows=0).columns
    tab = pl.read_csv(src, separator="\t", columns=[
        "exon_id", "k", "replicate", "codon_offset", "span_start", "span_end",
        "chunk_order", "inframe_stops", *(["cds_grid0"] if has_grid else [])])
    if not has_grid:
        tab = tab.with_columns(pl.lit(None, dtype=pl.Int64).alias("cds_grid0"))
    if (tab["inframe_stops"] != 0).any():
        raise SystemExit(f"--perm-table {path}: rows with in-frame stops")
    keys = ["exon_id", "k", "replicate"]
    per = (tab.with_columns((pl.col("span_start") - pl.col("codon_offset")).alias("a"),
                            (pl.col("span_end") - pl.col("codon_offset")).alias("b"))
           .group_by(keys).agg(pl.col("a", "b", "chunk_order", "cds_grid0").first(),
                               pl.struct("a", "b", "chunk_order", "cds_grid0").n_unique()
                               .alias("n_var")))
    if (per["n_var"] != 1).any():
        raise SystemExit(f"--perm-table {path}: δ rows disagree on span, chunk order or grid")
    return {(e, k, r): (a, b, np.array(o.split(","), dtype=np.int64), g)
            for e, k, r, a, b, o, g in per.select([*keys, "a", "b", "chunk_order", "cds_grid0"])
            .iter_rows()}


def build_variants(
    codes: np.ndarray,
    region_start: int,
    region_end: int,
    exon_len: int,
    window_offset: int,
    block_sizes: Sequence[int],
    n_shuffles: int,
    base_seed: int,
    exon_index: int,
    codon_disrupt_offsets: Sequence[int] = (),
    margin: int = DEFAULT_MARGIN,
    chunk_orders: dict[tuple[int, int], np.ndarray] | None = None,
    stop_grid: int | None = None,
    chunk_spans: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Assemble the original + all block-shuffle variants for one exon window.

    Emits, in order: the original, the aligned block shuffle for every ``k``
    (``codon_offset = 0``), then -- for each register-preserving ``k in {3, 6}`` (``k = 9`` is
    excluded, see :data:`CODON_DISRUPT_MAX_K`) -- the codon-disrupting off-frame variant at
    every ``δ`` in ``codon_disrupt_offsets``. The off-frame variant **translates** the aligned
    span by ``δ`` (a same-length shift; :func:`frame_offset_region`) and block-shuffles that
    translated span with the **same** seed as the ``δ = 0`` replicate, so all three ``δ`` share
    one chunk order. The span must already fit both shifts (:func:`codon_test_span`); a shift
    that breaks the ``margin`` nt junction guard is an error, never a silent skip.

    Parameters
    ----------
    codes : numpy.ndarray
        The sense-oriented int-code window (length ``L``).
    region_start, region_end : int
        **Exon-local** half-open span to shuffle (``region_end - region_start`` a multiple of
        3; the codon-test span when offsets are on); the absolute span inside ``codes`` is
        ``window_offset + region_{start,end}``.
    exon_len : int
        Exon length in bp (for :func:`frame_offset_region`'s junction check).
    window_offset : int
        ``flank + pad`` -- the offset of exon base 0 inside ``codes``.
    block_sizes : sequence of int
        Block sizes ``k`` to shuffle at (e.g. ``1..9``).
    n_shuffles : int
        Replicates per block size ``k`` (and per ``(k, δ)`` disrupting variant).
    base_seed : int
        Run-level seed (``--seed``).
    exon_index : int
        Stable per-exon index (manifest row order) for reproducible seeding.
    codon_disrupt_offsets : sequence of int, default ``()``
        Off-frame translations ``δ`` (nt, e.g. ``+1``/``-1``) for the codon-disrupting variant;
        only applied to ``k in {3, 6}`` (empty disables the variant entirely).
    margin : int, default ``DEFAULT_MARGIN`` (3)
        Junction margin passed to :func:`frame_offset_region` (``>= margin`` un-shuffled bases
        kept at both ends after the shift).
    chunk_orders : dict, optional
        Saved chunk order per ``(k, replicate)`` (``--perm-table``), used as ``perm=`` for
        ``δ = 0`` and every ``δ`` instead of the seeded permutation; ``None`` (default) keeps
        the seeded path.
    stop_grid : int, optional
        Exon-local CDS codon-start residue (``cds_grid0`` of the perm table) for the replay
        stop check, when the span is off the codon grid (csh015); ``None`` (default) takes the
        grid from the span start (``region_start`` on the codon grid, csh013).
    chunk_spans : dict, optional
        Exon-local sub-span ``[a, b)`` of ``[region_start, region_end)`` per ``(k, replicate)``
        (``--perm-table`` rows with a held leftover, csh017, or ``--anchor-split``, csh018);
        that replicate shuffles only
        ``[a, b)``, while its replay stop check still covers the whole region. A key absent
        from the dict (or ``None``, the default) shuffles the whole region. Only for the
        aligned rows (no codon-disrupting offsets).

    Returns
    -------
    tuple
        ``(batch, meta)`` where ``batch`` is ``(B, L)`` int codes (row 0 = original)
        and ``meta`` is the per-row list of ``{mode, replicate, seed, codon_offset}``
        dicts (``codon_offset = 0`` for the original + aligned rows, ``δ`` for disrupted;
        a disrupted row's ``seed`` equals its ``δ = 0`` replicate's).
    """
    aligned_len = region_end - region_start
    # replay stop check on the exon bases only, exon-local CDS grid (as stopfree_*perms.py):
    # on the whole window a span within 2 nt of an exon end also reads triplets with intron
    # bases (e.g. exon -2, -1 + the donor's +1 G: TA|G), which are not mRNA codons (csh021 0 nt)
    grid = region_start % 3 if stop_grid is None else stop_grid % 3
    chunk_spans = chunk_spans or {}
    assert not (chunk_spans and codon_disrupt_offsets), "sub-span replay has no δ rows"
    rows = [codes]
    meta: list[dict] = [{"mode": "original", "replicate": -1, "seed": -1, "codon_offset": 0}]
    for k in block_sizes:
        for r in range(n_shuffles):
            seed = derive_seed(base_seed, exon_index, k, r)
            rng = np.random.default_rng(seed)
            perm = None if chunk_orders is None else chunk_orders[(k, r)]
            a, b = chunk_spans.get((k, r), (region_start, region_end))      # held leftover (csh017)
            rows.append(block_shuffle(codes, window_offset + a, window_offset + b, k, rng, perm=perm))
            # a replayed stop-free order must stay stop-free on the exon (CDS grid)
            assert perm is None or inframe_stops(
                rows[-1][window_offset:window_offset + exon_len], grid, region_start, region_end) == 0, \
                f"exon_index={exon_index} k={k} r={r}: replayed order gains an in-frame stop"
            meta.append({"mode": f"k{k}", "replicate": r, "seed": seed, "codon_offset": 0})
    # codon-disrupting off-frame variants: register-preserving k in {3, 6} only (k=9 excluded).
    # Each δ TRANSLATES the aligned span (same length -> block-size/length trend matched) and
    # reuses the δ = 0 seed (same chunk order). The caller's span fits both shifts by design.
    for k in block_sizes:
        if k % 3 != 0 or k > CODON_DISRUPT_MAX_K:
            continue
        for delta in codon_disrupt_offsets:
            sub = frame_offset_region(region_start, region_end, delta, exon_len, keep=margin)
            assert sub is not None, \
                f"exon_index={exon_index}: δ={delta:+d} breaks the {margin} nt margin (use codon_test_span)"
            s, e = window_offset + sub[0], window_offset + sub[1]
            assert e - s == aligned_len, "off-frame span must match the aligned length"
            for r in range(n_shuffles):
                seed = derive_seed(base_seed, exon_index, k, r)
                rng = np.random.default_rng(seed)
                perm = None if chunk_orders is None else chunk_orders[(k, r)]
                rows.append(block_shuffle(codes, s, e, k, rng, perm=perm))
                assert perm is None or inframe_stops(
                    rows[-1][window_offset:window_offset + exon_len], grid, *sub) == 0, \
                    f"exon_index={exon_index} k={k} r={r} δ={delta:+d}: replayed order gains an in-frame stop"
                meta.append({"mode": f"k{k}", "replicate": r, "seed": seed, "codon_offset": delta})
    return np.stack(rows, axis=0), meta


@torch.no_grad()
def score_window_batch(
    member: torch.nn.Module,
    batch: torch.Tensor,
    donor_idx: int,
    acceptor_idx: int,
    device: str,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-variant donor & acceptor probabilities at the exact site, one member.

    Parameters
    ----------
    member : torch.nn.Module
        A frozen ``SpliceAI`` member.
    batch : torch.Tensor
        ``(B, 4, L)`` one-hot input (original + shuffles for one exon).
    donor_idx, acceptor_idx : int
        Output-window indices of the donor / acceptor sites (same for every row); P is
        read at these bases only.
    device : str
        Torch device.
    use_amp : bool
        Enable fp16 autocast on CUDA.

    Returns
    -------
    tuple of numpy.ndarray
        ``(donor, acceptor)`` each shape ``(B,)``.
    """
    x = batch.to(device, non_blocking=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        out = member(x)                                  # (B, W, 3): logits, or probs if already_prob
    # genuine-Pangolin members return a merged P(splice) track already (already_prob=True) --
    # a 3-way softmax cannot carry the same >0.5 prob in two channels, so skip it for them;
    # SpliceAI/recast arms keep the byte-identical softmax path.
    prob = out.logits.float() if getattr(member, "already_prob", False) \
        else torch.softmax(out.logits.float(), dim=-1)
    b = prob.shape[0]
    d_idx = torch.full((b,), donor_idx, dtype=torch.long, device=device)
    a_idx = torch.full((b,), acceptor_idx, dtype=torch.long, device=device)
    donor = _window_max(prob, d_idx, 0, DONOR).cpu().numpy()  # halfwidth 0 = the site itself
    acceptor = _window_max(prob, a_idx, 0, ACCEPTOR).cpu().numpy()
    return donor, acceptor


def process_exon(
    exon: dict,
    exon_index: int,
    members: list[torch.nn.Module],
    member_handles: list[str],
    handle: str,
    genome,
    orf,
    args: argparse.Namespace,
    flank: int,
    device: str,
    use_amp: bool,
    perms: dict[tuple[str, int, int], tuple[int, int, np.ndarray, int | None]] | None = None,
) -> list[dict]:
    """Fetch, shuffle and score one exon; return its tidy output rows (all modes).

    With an ORF track (``orf`` open) re-derives the shuffleable region from the codon
    phase and asserts it matches the manifest (a guard against GTF/ORF drift). With the
    codon-disrupting offsets on, the region is then trimmed to the codon-test span
    (:func:`shuffle_sequence.codon_test_span`) so every exon gets both ``δ = ±1``; an exon
    whose span holds fewer than ``--min-shuffle-codons`` codons, or whose shifted spans would
    touch a non-coding base, is skipped with a warning. With offsets off the manifest region
    is shuffled as is. In frame-free mode (``orf is None``, i.e. ``--no-frame`` for non-coding
    exons) the region geometry is read straight from the manifest -- only its length being a
    multiple of 3 matters for the period-3 test (warned if violated). Then batches original +
    shuffles through every member. Emits ensemble-mean rows always, and per-member rows when
    ``--per-member`` is set. With ``perms`` (``--perm-table``) the saved chunk orders replace
    the seeded permutations; the table's span must equal the span derived here, and a
    missing ``(exon, k, replicate)`` is an error. A table ``cds_grid0`` (one per exon) sets
    the CDS grid of the replay stop check (span off the codon grid, csh015). A table span
    that is a sub-span of this span, of length a multiple of ``k`` (csh017 ``--anchor-split``),
    is replayed on that sub-span only (``build_variants(chunk_spans=)``). ``--anchor-split``
    (no table) gives the seeded shuffles the same held-leftover sub-spans (csh018).
    """
    chrom, strand = exon["chrom"], exon["strand"]
    exon_start, exon_end = int(exon["exon_start"]), int(exon["exon_end"])
    exon_len = exon_end - exon_start
    pad = args.site_pad

    # sense-oriented input window: exon flanked by flank+pad on each side
    codes = genome.fetch(chrom, exon_start, exon_end, reverse=(strand == "-"),
                         flanking=flank + pad, onehot=False).astype(np.int64)
    assert codes.shape[0] == exon_len + 2 * (flank + pad), \
        f"{exon['exon_id']}: window {codes.shape[0]} != {exon_len + 2 * (flank + pad)}"

    if orf is None:
        # frame-free (--no-frame, e.g. lncRNA): trust the manifest's region geometry.
        region_start = int(exon["region_start"])
        region_len = int(exon["region_len"])
        n_shuffle_codons = int(exon["n_shuffle_codons"])
        if region_len % 3 != 0:
            logger.warning("%s: manifest region_len=%d is not a multiple of 3 -- the period-3 "
                           "test is invalid for this exon", exon["exon_id"], region_len)
        region_end = region_start + region_len
    else:
        # re-derive the region from phase and check it matches the manifest (drift guard)
        track = fetch_phase(orf, chrom, exon_start, exon_end, strand)
        reg = shuffleable_region(track.phase, margin=args.margin,
                                 min_shuffle_codons=args.min_shuffle_codons)
        if reg.status != "kept":
            logger.warning("%s: manifest kept but re-derive status=%s -- skipping",
                           exon["exon_id"], reg.status)
            return []
        if reg.region_start != int(exon["region_start"]) or reg.region_len != int(exon["region_len"]):
            logger.warning("%s: region drift (manifest %d/%d vs re-derived %d/%d) -- skipping",
                           exon["exon_id"], exon["region_start"], exon["region_len"],
                           reg.region_start, reg.region_len)
            return []
        region_start, region_len = reg.region_start, reg.region_len
        n_shuffle_codons = reg.n_shuffle_codons
        region_end = reg.region_end
        if args.codon_disrupt_offsets:
            # codon test: trim to the span that fits BOTH ±1 shifts (every exon gets δ = 0, ±1)
            region_start, region_end = codon_test_span(region_start, region_end, exon_len, args.margin)
            region_len = region_end - region_start
            n_shuffle_codons = max(0, region_len // 3)
            if n_shuffle_codons < args.min_shuffle_codons:
                logger.warning("%s: codon-test span holds %d codons < %d -- skipping",
                               exon["exon_id"], n_shuffle_codons, args.min_shuffle_codons)
                return []
            phase = track.phase
            if phase[region_start - 1] != 2 or phase[region_end] != 0:
                logger.warning("%s: ±1 spans touch a non-coding base (phase %d | %d) -- skipping",
                               exon["exon_id"], phase[region_start - 1], phase[region_end])
                return []

    window_offset = flank + pad             # offset of exon base 0 inside `codes`
    donor_idx = pad + exon_len - 1          # exon's last sense base, output frame
    acceptor_idx = pad                       # exon's first sense base, output frame

    chunk_orders = None
    chunk_spans: dict[tuple[int, int], tuple[int, int]] = {}
    grids: set[int | None] = {None}
    if perms is not None:
        # --perm-table: replay the saved stop-free orders on this span, or on a sub-span of it
        # whose length is a multiple of k (csh017: the leftover bases held in place)
        chunk_orders, grids = {}, set()
        for k in args.block_sizes:
            for r in range(args.n_shuffles):
                key = (exon["exon_id"], k, r)
                if key not in perms:
                    raise SystemExit(f"--perm-table lacks (exon_id, k, replicate) = {key}")
                a, b, order, grid0 = perms[key]
                if (a, b) != (region_start, region_end):
                    assert region_start <= a < b <= region_end and (b - a) % k == 0, \
                        f"{key}: perm-table span [{a}, {b}) is not a k-multiple sub-span of " \
                        f"scorer span [{region_start}, {region_end})"
                    chunk_spans[(k, r)] = (a, b)
                chunk_orders[(k, r)] = order
                grids.add(grid0)
        assert len(grids) == 1, f"{exon['exon_id']}: perm-table cds_grid0 differs across rows {grids}"
    elif args.anchor_split:
        # seeded shuffles with the (span mod k) leftover held in place (csh018): the first half
        # of the replicates shuffle [s, e - rem), the rest [s + rem, e)
        for k in args.block_sizes:
            rem = (region_end - region_start) % k
            for r in range(args.n_shuffles if rem else 0):
                chunk_spans[(k, r)] = ((region_start + rem, region_end) if r >= args.n_shuffles // 2
                                       else (region_start, region_end - rem))

    windows, meta = build_variants(codes, region_start, region_end, exon_len, window_offset,
                                   args.block_sizes, args.n_shuffles, args.seed, exon_index,
                                   args.codon_disrupt_offsets, margin=args.margin,
                                   chunk_orders=chunk_orders, stop_grid=grids.pop(),
                                   chunk_spans=chunk_spans)
    batch = onehot_batch(windows)

    # (M, B) donor / acceptor probabilities
    donor_mat = np.empty((len(members), batch.shape[0]), dtype=np.float64)
    acc_mat = np.empty_like(donor_mat)
    for mi, member in enumerate(members):
        donor_mat[mi], acc_mat[mi] = score_window_batch(
            member, batch, donor_idx, acceptor_idx, device, use_amp
        )

    donor_mean = donor_mat.mean(axis=0)
    acc_mean = acc_mat.mean(axis=0)
    orig_donor_mean = float(donor_mean[0])
    orig_acc_mean = float(acc_mean[0])

    base = {
        "exon_id": exon["exon_id"], "gene_name": exon["gene_name"], "gene_type": exon["gene_type"],
        "chrom": chrom, "strand": strand, "exon_len": exon_len,
        "region_start": region_start, "region_len": region_len,
        "n_shuffle_codons": n_shuffle_codons, "handle": handle,
        "donor_out_idx": donor_idx, "acceptor_out_idx": acceptor_idx,
    }

    rows: list[dict] = []
    for vi, m in enumerate(meta):
        common = {**base, **m}
        # ensemble-mean row
        row = {**common, "donor_score": float(donor_mean[vi]), "acceptor_score": float(acc_mean[vi]),
               "orig_donor_score": orig_donor_mean, "orig_acceptor_score": orig_acc_mean}
        if args.per_member:
            row["member"] = _MEAN_LABEL
        rows.append(row)
        if args.per_member:
            for mi, mh in enumerate(member_handles):
                rows.append({**common, "member": mh,
                             "donor_score": float(donor_mat[mi, vi]),
                             "acceptor_score": float(acc_mat[mi, vi]),
                             "orig_donor_score": float(donor_mat[mi, 0]),
                             "orig_acceptor_score": float(acc_mat[mi, 0])})
    return rows


def parse_ckpt_spec(spec: str) -> tuple[str, list[str]]:
    """Split a ``--ckpt`` value ``NAME=PATH[,PATH...]`` into ``(name, [paths])``.

    Multiple comma-joined paths make an ensemble arm; a single path is a lone model.
    """
    name, sep, paths_str = spec.partition("=")
    name = name.strip()
    paths = [p.strip() for p in paths_str.split(",") if p.strip()]
    if not sep or not name or not paths:
        raise SystemExit(f"--ckpt must be NAME=PATH[,PATH...], got {spec!r}")
    return name, paths


def load_ckpt_arm(
    name: str,
    paths: Sequence[str],
    device: str,
) -> tuple[list[SpliceAI], list[str]]:
    """Load raw ``SpliceAI`` checkpoint(s) as one arm (single model or ensemble).

    Rebuilds the frozen :class:`model.spliceai.SpliceAI` from each checkpoint's own
    ``config`` and loads its ``state_dict`` -- the same three lines the frozen ``load()``
    uses, so any vanilla SpliceAI ``best.pt`` (e.g. the hyp001 from-scratch arms) loads
    directly. The stored ``model_class`` string is only inspected to *reject* adversarial
    wrappers, never imported.

    Parameters
    ----------
    name : str
        Arm label; becomes the output ``handle`` column value.
    paths : sequence of str
        One or more checkpoint paths (comma-joined on the CLI); >1 -> an ensemble arm.
    device : str
        Torch device to map + move each member onto.

    Returns
    -------
    tuple
        ``(members, member_handles)`` -- ``member_handles`` is ``[name]`` for a single
        checkpoint, else ``[f"{name}::m{i}", ...]`` (mirrors the frozen ensemble shape).

    Raises
    ------
    SystemExit
        If a payload is an adversarial wrapper (``model_class`` contains
        ``"Adversarial"``) or lacks ``config``/``state_dict`` -- point ``--ckpt`` at the
        plain ``best.pt`` (the de-confounded backbone), not the ``*.adv.pt``.
    """
    members: list[SpliceAI] = []
    for path in paths:
        rp = expand_path(path)
        if not os.path.exists(rp):
            raise SystemExit(f"--ckpt {name}: checkpoint not found: {rp}")
        payload = torch.load(rp, map_location=device, weights_only=False)
        model_class = str(payload.get("model_class", "")) if isinstance(payload, dict) else ""
        if "Adversarial" in model_class:
            raise SystemExit(
                f"--ckpt {name}: {rp} is an adversarial wrapper (model_class={model_class!r}); "
                f"point --ckpt at the plain 'best.pt' (the de-confounded backbone), not '*.adv.pt'."
            )
        if not isinstance(payload, dict) or "config" not in payload or "state_dict" not in payload:
            got = list(payload) if isinstance(payload, dict) else type(payload).__name__
            raise SystemExit(
                f"--ckpt {name}: {rp} lacks 'config'/'state_dict' (got {got}); "
                f"expected a plain SpliceAI 'best.pt' payload."
            )
        model = SpliceAI.from_config(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        members.append(model.to(device).eval())
    member_handles = [name] if len(members) == 1 else [f"{name}::m{i}" for i in range(len(members))]
    return members, member_handles


def load_pangolin_orig_arm(
    pangolin_root: str,
    device: str,
) -> tuple[list, list[str]]:
    """Load the **genuine published Pangolin** as one 12-member single-track arm.

    Delegates to :func:`pangolin_orig.load_pangolin_orig_members` (isolated file-path
    import of the 12 v2 splice nets). Each member reads its own tissue channel as a merged
    ``P(splice)`` track and reports ``already_prob=True`` -- the scorer then reads it
    without a softmax. Unlike the recast ``pangolin.{mrna,lncrna}`` handles, this is the
    real Pangolin model (no donor/acceptor split); its donor/acceptor numbers are the same
    head read at the two positions. The arm label (output ``handle`` column) is set by the
    caller; member handles are ``pangolin.base::t{t}r{r}``.

    Parameters
    ----------
    pangolin_root : str
        Root holding ``pangolin/model.py`` and ``pangolin/models/final.*.v2``.
    device : str
        Torch device to load the models onto.

    Returns
    -------
    tuple
        ``(members, member_handles)`` -- 12 single-track members and their
        ``pangolin.base::t{t}r{r}`` labels.
    """
    from pangolin_orig import load_pangolin_orig_members       # sibling script (scripts/ on sys.path)
    return load_pangolin_orig_members(expand_path(pangolin_root), device)


def load_sptransformer_arm(
    name: str,
    spec: dict,
    device: str,
) -> tuple[list, list[str]]:
    """Load **SpliceTransformer** as one single-member arm (see :mod:`sptransformer_adapter`).

    Delegates to :func:`sptransformer_adapter.load_sptransformer_members` (isolated file-path
    import of the ``SpTransformer`` class + its checkpoint). The member reads the 3-class
    splice head (softmaxed, ``already_prob=True``) remapped to the probe's ``{none, donor,
    acceptor}``; ``flanking_size = 4000``. ``spec`` carries ``root`` (the cloned repo) and
    ``ckpt`` (``SpTransformer_pytorch.ckpt``); member handles are ``[name]``.
    """
    from sptransformer_adapter import load_sptransformer_members  # sibling script (scripts/ on sys.path)
    return load_sptransformer_members(name, spec["root"], spec["ckpt"], device)


def load_alphagenome_arm(
    name: str,
    spec: dict,
    site_pad: int,
    device: str,
) -> tuple[list, list[str]]:
    """Load **AlphaGenome** as one single-member arm at one context ``S`` (see :mod:`alphagenome_adapter`).

    Delegates to :func:`alphagenome_adapter.load_alphagenome_members`. The member reads the
    softmaxed ``splice_sites`` head at ``Donor+`` / ``Acceptor+`` remapped to the probe's
    ``{none, donor, acceptor}`` (``already_prob=True``); ``flanking_size = S//2 - site_pad``
    so the probe fetches ``L = exon_len + S``. ``spec`` carries ``root``, ``weights`` (the
    ``model_all_folds.safetensors`` single-model file), ``length`` (``S``) and
    ``mixed_precision``; member handles are ``[name]``.
    """
    from alphagenome_adapter import load_alphagenome_members    # sibling script (scripts/ on sys.path)
    return load_alphagenome_members(
        name, spec["root"], spec["weights"], spec["length"], site_pad, device,
        mixed_precision=spec["mixed_precision"], micro_batch=spec.get("micro_batch", 8),
    )


def load_ag_ckpt_arm(
    name: str,
    spec: dict,
    site_pad: int,
    device: str,
) -> tuple[list, list[str]]:
    """Load a loris_core **AlphaGenome checkpoint** as one single-member arm (``--ag-ckpt``).

    Delegates to :func:`alphagenome_adapter.load_alphagenome_ckpt_members`. ``spec`` carries
    ``path`` (the ``AlphaGenomeForSpliceSite`` checkpoint) and ``micro_batch``; the member
    reads its softmaxed 3-way head (``already_prob=True``) with ``flanking_size = S//2 -
    site_pad``; member handles are ``[name]``.
    """
    from alphagenome_adapter import load_alphagenome_ckpt_members   # sibling script (scripts/ on sys.path)
    return load_alphagenome_ckpt_members(name, spec["path"], site_pad, device,
                                         micro_batch=spec["micro_batch"])


def load_splicebert_arm(
    name: str,
    spec: dict,
    site_pad: int,
    device: str,
) -> tuple[list, list[str]]:
    """Load a loris_core **SpliceBERT checkpoint** as one single-member arm (``--splicebert-ckpt``).

    Delegates to :func:`splicebert_adapter.load_splicebert_ckpt_members`. ``spec`` carries
    ``path`` (the ``SpliceBERTForSpliceSite`` checkpoint) and ``micro_batch``; the member reads
    two site-centred 1,024-nt crops (softmaxed, ``already_prob=True``) with ``flanking_size =
    512 - site_pad``; member handles are ``[name]``.
    """
    from splicebert_adapter import load_splicebert_ckpt_members   # sibling script (scripts/ on sys.path)
    return load_splicebert_ckpt_members(name, spec["path"], site_pad, device,
                                        micro_batch=spec["micro_batch"])


def load_spliceai2_arm(
    name: str,
    spec: dict,
    site_pad: int,
    device: str,
) -> tuple[list, list[str]]:
    """Load **SpliceAI2** as one arm, one member per checkpoint (see :mod:`spliceai2_adapter`).

    Delegates to :func:`spliceai2_adapter.load_spliceai2_members`. Each member reads the
    site-shifted donor / acceptor sigmoids (``already_prob=True``) at the fixed training input
    ``S = 196,608`` (``flanking_size = S//2 - site_pad``), strict fp32 with TF32 off. ``spec``
    carries ``root`` (upstream clone), ``ckpts`` (Illumina ``model.ckpt`` or loris_core FT
    ``best*.pt``, member order) and ``micro_batch``; member labels are ``<arm>.m01``, ``.m02``.
    """
    from spliceai2_adapter import load_spliceai2_members      # sibling script (scripts/ on sys.path)
    return load_spliceai2_members(name, spec["root"], spec["ckpts"], site_pad, device,
                                  micro_batch=spec["micro_batch"])


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--handle", default=None,
                   help="comma-separated loris_spliceai_series handle(s), e.g. "
                        "'spliceai.base.ens,spliceai.lncrna.ens'. Optional if --ckpt is given.")
    p.add_argument("--ckpt", action="append", default=None, metavar="NAME=PATH[,PATH...]",
                   help="raw SpliceAI checkpoint arm as NAME=PATH (repeatable); comma-join "
                        "paths for an ensemble arm. NAME becomes the output 'handle'. Point at "
                        "the plain 'best.pt' (not '*.adv.pt'). Optional if --handle is given.")
    p.add_argument("--pangolin-orig", default=None, metavar="NAME",
                   help="add the GENUINE published Pangolin as one 12-member arm labelled NAME "
                        "(e.g. 'pangolin.base.ens'). Reads the merged per-tissue P(splice) track "
                        "(channels [1,4,7,10] x 3 reps); donor/acceptor are positional reads of "
                        "the same head. Optional; combine with --handle/--ckpt in one run.")
    p.add_argument("--pangolin-root", type=expand_path,
                   default=os.environ.get("PANGOLIN_ROOT"),
                   help="root holding pangolin/model.py + pangolin/models/final.*.v2 "
                        "(default: $PANGOLIN_ROOT; only used with --pangolin-orig).")
    p.add_argument("--sptransformer", default=None, metavar="NAME",
                   help="add SpliceTransformer (SpTransformer) as one single-member arm "
                        "labelled NAME (e.g. 'sptransformer'). Reads its 3-class splice head "
                        "(softmaxed) remapped to {none, donor, acceptor}. Optional; combine "
                        "with other sources in one run.")
    p.add_argument("--sptransformer-root", type=expand_path,
                   default=os.environ.get("SPT_ROOT"),
                   help="root of the cloned SpliceTransformer repo (holds model/model.py; "
                        "default: $SPT_ROOT; only used with --sptransformer).")
    p.add_argument("--sptransformer-ckpt", type=expand_path,
                   default=None,
                   help="path to SpTransformer_pytorch.ckpt (default: "
                        "<--sptransformer-root>/model/weights/SpTransformer_pytorch.ckpt).")
    p.add_argument("--alphagenome", default=None, metavar="NAME",
                   help="add AlphaGenome (PyTorch reimpl) as one single-member arm labelled "
                        "NAME (e.g. 'alphagenome.S2048'). Reads its softmaxed splice_sites head "
                        "(Donor+/Acceptor+) remapped to {none, donor, acceptor}. Run once per "
                        "context length via --alphagenome-length. Optional; combine in one run.")
    p.add_argument("--alphagenome-root", type=expand_path,
                   default=os.environ.get("AG_ROOT"),
                   help="root of the AlphaGenome-PyTorch repo (for a <root>/src import "
                        "fallback; default: $AG_ROOT; only used with --alphagenome).")
    p.add_argument("--alphagenome-weights", type=expand_path,
                   default=None,
                   help="path to the AlphaGenome weights safetensors (default: "
                        "<--alphagenome-root>/weights/model_all_folds.safetensors; loads as a "
                        "single model -- no fold index to select).")
    p.add_argument("--alphagenome-length", type=int, default=131072, metavar="S",
                   help="AlphaGenome input context S (must be even / S %% 2048 == 0; the sweep "
                        "S in {2048, 16384, 131072, 524288, 1048576}). One run per length.")
    p.add_argument("--alphagenome-mixed-precision", action="store_true",
                   help="use AlphaGenome DtypePolicy.mixed_precision() (bf16 compute, lower "
                        "VRAM) -- recommended for the longest S.")
    p.add_argument("--alphagenome-micro-batch", type=int, default=8, metavar="N",
                   help="max AlphaGenome forward chunk size (the probe batches one exon's whole "
                        "variant set; drop to 1-2 for the longest S to bound VRAM; default 8).")
    p.add_argument("--ag-ckpt", action="append", default=None, metavar="NAME=PATH",
                   help="loris_core AlphaGenomeForSpliceSite checkpoint arm as NAME=PATH "
                        "(repeatable; e.g. csp027 base init/ag.head.S16384.F4096.fp32.init.pt or "
                        "a fine-tune best.lncrna.fp32.pt). The base is reloaded from "
                        "$ALPHAGENOME_WEIGHTS (or the config path). Uses "
                        "--alphagenome-micro-batch. Optional; combine in one run.")
    p.add_argument("--splicebert-ckpt", action="append", default=None, metavar="NAME=PATH",
                   help="loris_core SpliceBERTForSpliceSite checkpoint arm as NAME=PATH "
                        "(repeatable; e.g. splicebert_ft/splicebert/gtex_wrapped/"
                        "SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt or a csp002 best.pt). Each site is "
                        "read from its own site-centred 1,024-nt crop (±512 nt context). "
                        "Optional; combine in one run.")
    p.add_argument("--splicebert-micro-batch", type=int, default=64, metavar="N",
                   help="max SpliceBERT forward chunk size over the stacked crops (default 64).")
    p.add_argument("--spliceai2", default=None, metavar="NAME",
                   help="add SpliceAI2 (Illumina) as one arm labelled NAME (e.g. "
                        "'spliceai2.base.ens'), one member per --spliceai2-ckpt. Reads its "
                        "site-shifted donor/acceptor sigmoids at S=196,608, strict fp32 (TF32 "
                        "off). Internal use only (license). Optional; combine in one run.")
    p.add_argument("--spliceai2-root", type=expand_path,
                   default=os.environ.get("SPLICEAI2_ROOT"),
                   help="upstream SpliceAI2 clone (default: $SPLICEAI2_ROOT; "
                        "only used with --spliceai2).")
    p.add_argument("--spliceai2-ckpt", default=None, metavar="PATH[,PATH...]",
                   help="comma-joined SpliceAI2 checkpoints in member order (Illumina model.ckpt "
                        "or loris_core FT best*.pt; default: the two released "
                        "~/db/SpliceAI2_models/spliceai2_multispecies_13M_0{1,2}/model.ckpt).")
    p.add_argument("--spliceai2-micro-batch", type=int, default=8, metavar="N",
                   help="max SpliceAI2 forward chunk size (default 8).")
    p.add_argument("--manifest", type=expand_path, default="results/exons.manifest.tsv",
                   help="exon manifest TSV from build_exon_set.py.")
    p.add_argument("--genome-h5", type=expand_path,
                   default=f"{home}/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5",
                   help="integer-encoded GRCh38 GenomeH5.")
    p.add_argument("--orf-h5", type=expand_path,
                   default=f"{home}/Documents/cisplice/cisplice-data/data/ORF/gencode.v46.ORF.GRCh38.h5",
                   help="GENCODE ORF codon-phase HDF5 (region re-derive guard).")
    p.add_argument("-o", "--out", type=expand_path, default="results/tracks/shuffle_scores.parquet",
                   help="output tidy Parquet of raw scores.")
    p.add_argument("--block-sizes", type=int, nargs="+", default=list(DEFAULT_BLOCK_SIZES),
                   help="block sizes k to shuffle at (default 1..9; multiples of 3 preserve "
                        "reading-frame register, the rest break it). k in {3,6} also get the "
                        "codon-disrupting off-frame variant (see --codon-disrupt-offsets; k=9 "
                        "is excluded from the contrast).")
    p.add_argument("--codon-disrupt-offsets", type=int, nargs="*", default=list(CODON_DISRUPT_OFFSETS),
                   metavar="DELTA",
                   help="off-frame translations δ (nt) for the codon-disrupting variant at "
                        "k in {3,6}: exactly '1 -1' (default) or no values to disable. Each δ "
                        "translates the aligned span by δ (same length -> block-size/length "
                        "trend matched), preserving each base's register but destroying codon "
                        "identity. When on, every k shuffles the codon-test span (the manifest "
                        "region trimmed by whole codons so both shifts keep --margin), and each "
                        "replicate's permutation is shared by δ = 0, +1, -1. When off, the "
                        "manifest region is shuffled as is.")
    p.add_argument("--n-shuffles", type=int, default=20,
                   help="replicates per block size k (and per (k, δ) disrupting variant; default 20).")
    p.add_argument("--site-pad", type=int, default=10,
                   help="bp the sites are kept off the output-window edge (default 10).")
    p.add_argument("--margin", type=int, default=DEFAULT_MARGIN, help="exonic junction margin (bp).")
    p.add_argument("--min-shuffle-codons", type=int, default=MIN_SHUFFLE_CODONS,
                   help="minimum shuffleable codons per exon (in the codon-test span when "
                        f"offsets are on; default {MIN_SHUFFLE_CODONS}).")
    p.add_argument("--no-frame", action="store_true",
                   help="frame-free mode for non-coding (e.g. lncRNA) manifests: trust the "
                        "manifest's region geometry instead of re-deriving it from the ORF "
                        "track (--orf-h5 is then unused). Only the region length being a "
                        "multiple of 3 matters for the period-3 test. Also disables the "
                        "codon-disrupting off-frame arm (no codon identity to destroy).")
    p.add_argument("--seed", type=int, default=0, help="run-level seed for the shuffles.")
    p.add_argument("--perm-table", type=expand_path, default=None, metavar="PATH",
                   help="stopfree_perms.py table (.tsv[.gz]): replay its saved chunk orders "
                        "(no in-frame stop gained, csh013) instead of the seeded permutations. "
                        "An optional cds_grid0 column sets the replay stop-check grid (csh015). "
                        "Its spans must match the scorer's; a missing (exon, k, replicate) is "
                        "an error. Default: off.")
    p.add_argument("--anchor-split", action="store_true",
                   help="seeded shuffles only (csh018 p3nt): hold the (span mod k) leftover in "
                        "place, replicates < n_shuffles // 2 shuffle [s, e - rem), the rest "
                        "[s + rem, e), so every moved block is exactly k nt. Not with "
                        "--perm-table (its spans set this) or the codon test. Default: off.")
    p.add_argument("--per-member", action="store_true",
                   help="also write each ensemble member's own predictions (repo rule for ensembles).")
    p.add_argument("--device", default="cuda", help="'cuda' or 'cpu'.")
    p.add_argument("--no-verify-sha256", action="store_true", help="skip weight checksum verification.")
    args = p.parse_args()
    if not (args.handle or args.ckpt or args.pangolin_orig or args.sptransformer
            or args.alphagenome or args.ag_ckpt or args.splicebert_ckpt or args.spliceai2):
        p.error("provide at least one of --handle, --ckpt, --pangolin-orig, "
                "--sptransformer, --alphagenome, --ag-ckpt, --splicebert-ckpt or --spliceai2")
    if args.codon_disrupt_offsets and sorted(args.codon_disrupt_offsets) != sorted(CODON_DISRUPT_OFFSETS):
        p.error(f"--codon-disrupt-offsets must be '1 -1' or empty (got {args.codon_disrupt_offsets}); "
                "the codon test always uses both shifts")
    if args.no_frame:
        args.codon_disrupt_offsets = []      # no codons to disrupt in a frame-free run
    if args.anchor_split and (args.perm_table or args.codon_disrupt_offsets):
        p.error("--anchor-split is for seeded shuffles without the codon test (use --no-frame "
                "or --codon-disrupt-offsets with no values, and no --perm-table)")
    # third-party clones: the flag or its environment variable (no default path)
    if args.pangolin_orig and not args.pangolin_root:
        p.error("--pangolin-orig needs --pangolin-root or $PANGOLIN_ROOT")
    if args.sptransformer and not args.sptransformer_root:
        p.error("--sptransformer needs --sptransformer-root or $SPT_ROOT")
    if args.alphagenome and not (args.alphagenome_root or args.alphagenome_weights):
        p.error("--alphagenome needs --alphagenome-weights or --alphagenome-root / $AG_ROOT")
    if args.spliceai2 and not args.spliceai2_root:
        p.error("--spliceai2 needs --spliceai2-root or $SPLICEAI2_ROOT")
    # derive default weight paths from the model roots (kept out of the argparse defaults so
    # they track a user-supplied --*-root).
    if args.sptransformer and not args.sptransformer_ckpt:
        args.sptransformer_ckpt = os.path.join(
            args.sptransformer_root, "model", "weights", "SpTransformer_pytorch.ckpt")
    if args.alphagenome and not args.alphagenome_weights:
        args.alphagenome_weights = os.path.join(
            args.alphagenome_root, "weights", "model_all_folds.safetensors")
    if args.spliceai2 and not args.spliceai2_ckpt:
        args.spliceai2_ckpt = ",".join(
            f"{home}/db/SpliceAI2_models/spliceai2_multispecies_13M_0{i}/model.ckpt" for i in (1, 2))
    return args


def main() -> None:
    """CLI entry point: score the shuffle grid for every handle over the manifest."""
    args = parse_args()
    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".log")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")], force=True,
    )
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("cwd: %s", os.getcwd())

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("cuda requested but unavailable -> cpu")
        device = "cpu"
    use_amp = device.startswith("cuda")
    if use_amp:
        torch.backends.cudnn.benchmark = True
        logger.info("device=%s gpu=%s torch=%s", device, torch.cuda.get_device_name(0), torch.__version__)
    else:
        logger.info("device=%s torch=%s", device, torch.__version__)

    from loris_core._io._genome import GenomeH5  # vendored loris_core (repo root on sys.path)
    import h5py

    manifest = pl.read_csv(args.manifest, separator="\t")
    kept = manifest.filter(pl.col("status") == "kept")
    exons = kept.to_dicts()
    logger.info("manifest %s: %d kept exons (of %d rows)", args.manifest, len(exons), manifest.height)
    if not exons:
        raise SystemExit("no kept exons in the manifest")

    # Unified arm list: (name, kind, spec) from --handle (frozen release) + --ckpt (raw).
    arm_specs: list[tuple[str, str, str | list[str] | dict]] = []
    if args.handle:
        arm_specs += [(h.strip(), "handle", h.strip())
                      for h in args.handle.split(",") if h.strip()]
    for spec in args.ckpt or []:
        name, paths = parse_ckpt_spec(spec)
        arm_specs.append((name, "ckpt", paths))
    if args.pangolin_orig:                       # genuine published Pangolin (12-member arm)
        arm_specs.append((args.pangolin_orig, "pangolin_orig", args.pangolin_root))
    if args.sptransformer:                       # SpliceTransformer (single-member arm)
        arm_specs.append((args.sptransformer, "sptransformer",
                          {"root": args.sptransformer_root, "ckpt": args.sptransformer_ckpt}))
    if args.alphagenome:                         # AlphaGenome at one context S (single-member arm)
        arm_specs.append((args.alphagenome, "alphagenome",
                          {"root": args.alphagenome_root, "weights": args.alphagenome_weights,
                           "length": args.alphagenome_length,
                           "mixed_precision": args.alphagenome_mixed_precision,
                           "micro_batch": args.alphagenome_micro_batch}))
    for spec in args.ag_ckpt or []:              # loris_core AlphaGenome checkpoint (single member)
        name, paths = parse_ckpt_spec(spec)
        if len(paths) != 1:
            raise SystemExit(f"--ag-ckpt takes one checkpoint per arm, got {spec!r}")
        arm_specs.append((name, "ag_ckpt", {"path": paths[0],
                                            "micro_batch": args.alphagenome_micro_batch}))
    for spec in args.splicebert_ckpt or []:      # loris_core SpliceBERT checkpoint (single member)
        name, paths = parse_ckpt_spec(spec)
        if len(paths) != 1:
            raise SystemExit(f"--splicebert-ckpt takes one checkpoint per arm, got {spec!r}")
        arm_specs.append((name, "splicebert", {"path": paths[0],
                                               "micro_batch": args.splicebert_micro_batch}))
    if args.spliceai2:                           # SpliceAI2 (one member per checkpoint)
        arm_specs.append((args.spliceai2, "spliceai2",
                          {"root": args.spliceai2_root,
                           "ckpts": [c.strip() for c in args.spliceai2_ckpt.split(",") if c.strip()],
                           "micro_batch": args.spliceai2_micro_batch}))
    logger.info("arms=%s block_sizes=%s codon_disrupt_offsets=%s n_shuffles=%d site_pad=%d "
                "readout=exact per_member=%s",
                [a[0] for a in arm_specs], args.block_sizes, args.codon_disrupt_offsets,
                args.n_shuffles, args.site_pad, args.per_member)

    perms = None
    if args.perm_table:
        perms = load_perm_table(args.perm_table)
        logger.info("perm table %s: %d (exon, k, replicate) orders", args.perm_table, len(perms))

    genome = GenomeH5(args.genome_h5, onehot=False)
    # frame-free (--no-frame, e.g. lncRNA): no ORF track -- trust the manifest geometry.
    orf = None if args.no_frame else h5py.File(args.orf_h5, "r")

    all_rows: list[dict] = []
    try:
        for name, kind, spec in arm_specs:
            if kind == "handle":
                model = load(spec, device=device, verify_sha256=not args.no_verify_sha256)
                if hasattr(model, "members"):        # Ensemble
                    members, member_handles = model.members, model.handles
                else:
                    members, member_handles = [model], [name]
            elif kind == "pangolin_orig":            # genuine published Pangolin arm
                assert isinstance(spec, str)         # pangolin root path (invariant)
                members, member_handles = load_pangolin_orig_arm(spec, device)
            elif kind == "sptransformer":            # SpliceTransformer arm
                assert isinstance(spec, dict)
                members, member_handles = load_sptransformer_arm(name, spec, device)
            elif kind == "alphagenome":              # AlphaGenome arm (one context S)
                assert isinstance(spec, dict)
                members, member_handles = load_alphagenome_arm(name, spec, args.site_pad, device)
            elif kind == "ag_ckpt":                  # loris_core AlphaGenome checkpoint arm
                assert isinstance(spec, dict)
                members, member_handles = load_ag_ckpt_arm(name, spec, args.site_pad, device)
            elif kind == "splicebert":               # loris_core SpliceBERT checkpoint arm
                assert isinstance(spec, dict)
                members, member_handles = load_splicebert_arm(name, spec, args.site_pad, device)
            elif kind == "spliceai2":                # SpliceAI2 arm (fixed S = 196,608)
                assert isinstance(spec, dict)
                members, member_handles = load_spliceai2_arm(name, spec, args.site_pad, device)
            else:                                    # raw .pt checkpoint arm
                assert isinstance(spec, list)        # ckpt paths (invariant)
                members, member_handles = load_ckpt_arm(name, spec, device)
            flank = int(members[0].flanking_size)
            logger.info("arm=%s (%s): %d member(s) flank=%d", name, kind, len(members), flank)

            hi_rows: list[dict] = []
            for ei, exon in enumerate(exons):
                hi_rows.extend(process_exon(
                    exon, ei, members, member_handles, name, genome, orf, args, flank, device, use_amp,
                    perms=perms,
                ))
            all_rows.extend(hi_rows)
            # placement sanity: median original donor/acceptor over the ensemble-mean rows
            orig = [r for r in hi_rows if r["mode"] == "original"
                    and r.get("member", _MEAN_LABEL) == _MEAN_LABEL]
            med_d = float(np.median([r["donor_score"] for r in orig]))
            med_a = float(np.median([r["acceptor_score"] for r in orig]))
            flag = "" if (med_d > 0.5 and med_a > 0.5) else "  <-- LOW: check site geometry!"
            logger.info("arm=%s placement check: median original donor=%.3f acceptor=%.3f%s",
                        name, med_d, med_a, flag)
            n_with_n = [getattr(getattr(m, "model", None), "n_windows_with_n", None) for m in members]
            if any(n is not None for n in n_with_n):    # SpliceAI2 maps N -> A (as upstream)
                logger.info("arm=%s windows containing N (encoded as A): %s of %s per member",
                            name, n_with_n, [m.model.n_windows_seen for m in members])
    finally:
        if orf is not None:
            orf.close()

    frame = pl.DataFrame(all_rows)
    frame.write_parquet(out_path)
    logger.info("wrote %s (%d rows) in %.1fs", out_path, frame.height, time.time() - t0)


if __name__ == "__main__":
    main()
