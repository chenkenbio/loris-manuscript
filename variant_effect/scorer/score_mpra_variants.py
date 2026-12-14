#!/usr/bin/env python3
r"""Score csp001 SpliceAI-arch checkpoints on an MPRA variant benchmark (OpenSplice/MFASS).

The csp001 models (published-SpliceAI baselines + every SpliceAI/Pangolin
fine-tune) are per-position **donor/acceptor classifiers** sharing one unified
``loris_core.models.spliceai.SpliceAI`` architecture. These MPRA benchmarks instead
measure **ΔPSI of exon inclusion** per variant. The bridge is a SpliceAI-style
**ref-vs-alt delta read at the exon's two annotated splice sites**::

    score = (P_donor_alt@donor - P_donor_ref@donor)
          + (P_acceptor_alt@acceptor - P_acceptor_ref@acceptor)

i.e. the summed *signed* alt-minus-ref change of the donor and acceptor
probabilities at the exon boundaries. The score is **inclusion-oriented** (positive
= stronger native sites in the alt = more inclusion), so downstream eval uses
``--score-sign inclusion``. Scoring at the *annotated* site (not a genome-wide
max-delta) is the methodological point: the assay measures one exon's inclusion, so
the signal is the change at *that* exon's donor/acceptor.

Crop-aware geometry (the crux vs the csp002/SpliceBERT scorer)
-------------------------------------------------------------
``SpliceAI.forward`` crops ``flanking_size`` (=5000) positions from each end before
the classifier, so ``logits`` are ``(B, W, 3)`` with ``W = L - 2*flank`` and output
index ``j`` corresponds to **input index ``j + flank``**. We therefore:

* build a variant-centered **input** window of length ``L = 2*flank + W`` (W = the
  training window, 5000) with the variant at input index ``flank + W//2`` (so it
  lands at the output-window center);
* place each site in the **input** frame from the transcript-oriented
  ``dist_to_donor`` / ``dist_to_acceptor`` (``dist = variant - site``; index =
  ``v_idx - dist``);
* map every site index to the **output** frame by **subtracting ``flank``**, then
  clamp to ``[0, W)`` and count/log sites that fall outside the output window.

At ``flank == 0`` this reduces exactly to the csp002 behavior (output frame ==
input frame), so it is a strict generalization. The geometry is model-independent
(all csp001 checkpoints share ``flank=5000``, ``W=5000``), which lets us fetch each
variant window **once** and forward it through **every** loaded checkpoint in the
same DataLoader pass -- a big I/O saving over re-fetching the genome ~39x for the
306k-SNV OpenSplice run.

Site indices (⚠ the ``acceptor_pos``/``donor_pos`` columns are label-swapped)
----------------------------------------------------------------------------
Site positions come from the *transcript-oriented* ``dist_to_donor`` /
``dist_to_acceptor`` columns, **not** the mislabeled ``*_pos`` columns. The site
probability is read as the **max within ±``site_halfwidth`` (release copy: fixed at 0, the exact site)** of the
placed index to absorb any off-by-one (e.g. the +/- strand center parity).

Subset / column names: when ``--snv-filter-col`` is set (default ``mut_type``) the
``--subset`` selector chooses which rows to score -- ``snv`` (``<col> == "sub"``,
default, the original SNV-only behavior), ``indel`` (``<col> != "sub"``, pure deletions
in OpenSplice), or ``all`` (no filter); pass ``--snv-filter-col ""`` for an
already-SNV-only table (e.g. MFASS), where ``--subset`` is ignored. Deletions are scored
via a 5'-anchored alt window with the ALT read index realigned around the cut (SNV
scores stay bit-identical to the SNV-only path).
The key and 1-based position columns are configurable (``--key-col`` / ``--pos-col``)
so the same scorer serves OpenSplice (``variant_id`` / ``position``) and MFASS
(``id`` / ``pos_hg38``); ``chrom/ref/alt/strand/dist_to_donor/dist_to_acceptor`` are
shared across both tables. Pass ``--ckpt`` / ``--out-tsv`` as parallel lists to score
many checkpoints in one pass (single-ckpt is just N=1).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from loris_core._io._genome import GenomeH5
from loris_core.train.checkpoint import load_model

logger = logging.getLogger("score_mpra")

#: Softmax channel indices (loris_core convention): {0: none, 1: donor, 2: acceptor}.
DONOR = 1
ACCEPTOR = 2

#: int codes N/A/C/G/T = 0/1/2/3/4 (matches GenomeH5).
_BASE2CODE = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}
#: reverse-complement on the int codes (A<->T, C<->G; N stays N).
_RC = np.asarray([0, 4, 3, 2, 1], dtype=np.int64)


def _encode(allele: str) -> np.ndarray:
    """Encode a (possibly multi-base) allele into int codes (N/A/C/G/T = 0..4).

    Parameters
    ----------
    allele : str
        DNA allele string (one or more bases; case-insensitive).

    Returns
    -------
    numpy.ndarray
        ``int64`` array of per-base codes, length ``len(allele)``.
    """
    return np.asarray([_BASE2CODE[b] for b in allele.upper()], dtype=np.int64)


#: code -> one-hot row (row 0 == N == all-zero), channel order A/C/G/T.
_ONEHOT = np.concatenate([np.zeros((1, 4), dtype=np.float32), np.eye(4, dtype=np.float32)])

#: Default model output window W (the csp001 training window); L = 2*flank + W.
DEFAULT_WINDOW = 5000


def compute_geometry(
    pos_1based: int, strand: str, dist_to_donor: int, dist_to_acceptor: int,
    flank: int, window: int,
) -> dict:
    """Place the variant + its two splice sites in the input and output frames.

    Pure geometry (no genome / model), so it is the single source of truth shared by
    the scoring :class:`MpraVariantDataset` and the standalone site-placement verifier.

    Parameters
    ----------
    pos_1based : int
        1-based variant position on the plus strand.
    strand : str
        ``"+"`` or ``"-"`` (transcript orientation).
    dist_to_donor, dist_to_acceptor : int
        Transcript-oriented ``dist = variant - site`` offsets (negative = variant
        upstream of the site).
    flank : int
        Model ``flanking_size`` (positions cropped per side; 5000 for csp001).
    window : int
        Model output-window length ``W`` (``L = 2*flank + window``).

    Returns
    -------
    dict
        ``start`` (0-based plus-strand fetch start), ``length`` ``L``, ``plus_idx``
        (variant index in the plus-strand window == ``pos - 1 - start``), ``v_idx``
        (variant index in the strand-oriented input window), ``donor_in`` /
        ``acceptor_in`` (site indices in the strand-oriented **input** frame),
        ``donor_out`` / ``acceptor_out`` (same in the **output** frame, ``= in -
        flank``, unclamped), and boolean ``donor_oow`` / ``acceptor_oow`` (site falls
        outside ``[0, window)``).
    """
    length = 2 * flank + window
    p0 = pos_1based - 1                      # 0-based variant on the plus strand
    v_in_plus = flank + window // 2          # target variant index in the input window
    start = p0 - v_in_plus                   # plus-strand fetch start
    plus_idx = v_in_plus                     # == p0 - start
    # After reverse-complement of a length-L array, plus index i -> (L-1) - i.
    v_idx = (length - 1) - plus_idx if strand == "-" else plus_idx
    # transcript-oriented input frame: site index = variant index - dist
    donor_in = v_idx - int(dist_to_donor)
    acceptor_in = v_idx - int(dist_to_acceptor)
    # map input frame -> output frame (the classifier crops `flank` from each side)
    donor_out = donor_in - flank
    acceptor_out = acceptor_in - flank
    return {
        "start": start,
        "length": length,
        "plus_idx": plus_idx,
        "v_idx": v_idx,
        "donor_in": donor_in,
        "acceptor_in": acceptor_in,
        "donor_out": donor_out,
        "acceptor_out": acceptor_out,
        "donor_oow": donor_out < 0 or donor_out >= window,
        "acceptor_oow": acceptor_out < 0 or acceptor_out >= window,
    }


class MpraVariantDataset(Dataset):
    """Yield strand-oriented ref/alt one-hot windows + output-frame site indices per variant.

    Each item builds a variant-centered length-``L`` window (``L = 2*flank + window``)
    from ``genome`` (plus strand). The **alt** window is 5'-anchored: the ref-allele
    block is replaced by the alt allele in place (a scalar substitution for a SNV;
    3'-padded with real downstream genome for a deletion so the length stays exactly
    ``L``). Both windows are reverse-complemented on the ``-`` strand. The genome I/O
    (not the tiny SpliceAI forward) is the bottleneck, so this runs in DataLoader
    workers; because the geometry is model-independent, one pass feeds every checkpoint.

    Indel realignment (deletions only)
    ----------------------------------
    OpenSplice indels are pure deletions (``alt`` = single anchor base == ``ref[0]``,
    ``del_len = len(ref) - len(alt)`` in {1,3,6,21}). Because the alt window is
    5'-anchored, a native site downstream of the cut shifts 5' by ``del_len`` in the alt
    track and a site inside the deleted span is destroyed. The **REF** read index is the
    output-frame index from :func:`compute_geometry`; the **ALT** read index is that
    site's input-frame index passed through :meth:`_alt_index` (shift in the plus frame),
    then mapped to the output frame (``- flank``) and clamped. A destroyed site is flagged
    so :func:`score` forces its ALT probability to 0. ``del_len == 0`` reduces to the
    in-place scalar substitution, so SNV scores are bit-identical to the SNV-only path.
    Insertions (``del_len < 0``) are unsupported and raise (these benchmarks have none).

    Parameters
    ----------
    table : pl.DataFrame
        SNV/deletion rows with columns ``<key_col>, chrom, <pos_col>, ref, alt,
        strand, dist_to_donor, dist_to_acceptor``.
    genome_h5 : str
        Path to the GRCh38 integer-encoded ``GenomeH5``.
    flank : int
        Model ``flanking_size`` (positions cropped per side).
    window : int
        Model output-window length ``W``.
    key_col, pos_col : str
        Per-variant key column (emitted as itself) and 1-based position column.
    """

    def __init__(self, table: pl.DataFrame, genome_h5: str, flank: int, window: int,
                 key_col: str, pos_col: str):
        self.rows = table.to_dicts()
        self.genome_h5 = os.path.expanduser(genome_h5)
        self.flank = int(flank)
        self.window = int(window)
        self.key_col = key_col
        self.pos_col = pos_col
        self._genome: GenomeH5 | None = None  # opened lazily, per worker (fork-safe)

    def __len__(self) -> int:
        return len(self.rows)

    def _genome_handle(self) -> GenomeH5:
        if self._genome is None:
            self._genome = GenomeH5(self.genome_h5, onehot=False)
        return self._genome

    @staticmethod
    def _alt_index(site_in: int, reverse: bool, d0: int, del_len: int,
                   length: int) -> tuple[int, bool]:
        """Map an input-frame site index to its ALT-track input index + deleted flag.

        The alt window is 5'-anchored, so a deletion is a simple shift *in the plus
        input frame*: sites before the cut (``d0``) are unchanged, sites in the deleted
        span ``[d0, d0+del_len)`` are destroyed, and sites past the cut move 5' by
        ``del_len``. The strand-oriented input index is reflected to the plus frame,
        lifted, then reflected back. Reduces to the identity (``alt_in == site_in``,
        ``deleted == False``) when ``del_len == 0`` (SNV). The caller maps the returned
        input index to the output frame (``- flank``) and clamps.

        Parameters
        ----------
        site_in : int
            Native-site index in the strand-oriented **input** frame.
        reverse : bool
            ``True`` on the ``-`` strand (both tracks reverse-complemented).
        d0 : int
            Plus-input-frame index of the first deleted base (``plus_idx + len(alt)``).
        del_len : int
            Number of deleted bases (0 for a SNV).
        length : int
            Input-window length ``L`` (for the strand reflection).

        Returns
        -------
        tuple[int, bool]
            ``(alt_in, deleted)`` -- the ALT-track input-frame read index and whether
            the site falls inside the deleted span.
        """
        site_plus = site_in if not reverse else (length - 1) - site_in
        deleted = False
        if del_len > 0 and d0 <= site_plus < d0 + del_len:
            deleted = True
            alt_plus = site_plus                          # value overridden by the flag
        elif site_plus >= d0 + del_len:
            alt_plus = site_plus - del_len                # past the cut: shift 5'
        else:
            alt_plus = site_plus                          # before the cut: unchanged
        alt_in = alt_plus if not reverse else (length - 1) - alt_plus
        return int(alt_in), deleted

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        geo = compute_geometry(
            int(r[self.pos_col]), r["strand"],
            int(r["dist_to_donor"]), int(r["dist_to_acceptor"]),
            self.flank, self.window,
        )
        genome = self._genome_handle()
        start, length, plus_idx = geo["start"], geo["length"], geo["plus_idx"]

        ref, alt = r["ref"], r["alt"]
        del_len = len(ref) - len(alt)                     # >0 deletion, 0 SNV
        if del_len < 0:
            raise ValueError(
                f"insertion allele unsupported (variant {r[self.key_col]}: "
                f"ref={ref!r} alt={alt!r}); OpenSplice/MFASS have only SNVs/deletions"
            )
        reverse = r["strand"] == "-"

        # output-frame REF site indices, clamped into [0, W) for a safe gather
        donor_idx = int(np.clip(geo["donor_out"], 0, self.window - 1))
        acceptor_idx = int(np.clip(geo["acceptor_out"], 0, self.window - 1))

        if del_len == 0:
            # ---- SNV: in-place scalar substitution (bit-identical to the SNV-only path) ----
            codes = genome.fetch(r["chrom"], start, start + length,
                                 reverse=False, onehot=False).astype(np.int64)
            assert codes.shape[0] == length, f"window {codes.shape[0]} != {length}"
            genome_ref_code = int(codes[plus_idx])        # genome truth at the variant
            ref_match = int(genome_ref_code == _BASE2CODE.get(ref, -1))
            ref_codes = codes.copy()
            alt_codes = codes.copy()
            alt_codes[plus_idx] = _BASE2CODE[alt]         # substitute alt on the plus strand
            donor_alt_idx, acceptor_alt_idx = donor_idx, acceptor_idx
            donor_deleted = acceptor_deleted = 0
        else:
            # ---- deletion: 5'-anchored alt window; realign the ALT read index only ----
            codes_ext = genome.fetch(r["chrom"], start, start + length + del_len,
                                     reverse=False, onehot=False).astype(np.int64)
            assert codes_ext.shape[0] == length + del_len, \
                f"window {codes_ext.shape[0]} != {length + del_len}"
            ref_codes = codes_ext[:length].copy()
            # ref-match on the full ref block (anchor + deleted bases), not one base
            ref_block = codes_ext[plus_idx:plus_idx + len(ref)]
            ref_match = int(np.array_equal(ref_block, _encode(ref)))
            # 5'-anchored alt window, length exactly L (3' padded with real genome)
            alt_codes = np.concatenate([
                codes_ext[:plus_idx], _encode(alt), codes_ext[plus_idx + len(ref):]
            ])
            assert alt_codes.shape[0] == length, f"alt window {alt_codes.shape[0]} != {length}"
            # realign the ALT read indices in the input frame, then map to output frame
            d0 = plus_idx + len(alt)                      # first deleted base, plus input frame
            donor_alt_in, d_del = self._alt_index(geo["donor_in"], reverse, d0, del_len, length)
            acc_alt_in, a_del = self._alt_index(geo["acceptor_in"], reverse, d0, del_len, length)
            donor_alt_idx = int(np.clip(donor_alt_in - self.flank, 0, self.window - 1))
            acceptor_alt_idx = int(np.clip(acc_alt_in - self.flank, 0, self.window - 1))
            donor_deleted, acceptor_deleted = int(d_del), int(a_del)

        if reverse:
            ref_codes = _RC[ref_codes[::-1]]
            alt_codes = _RC[alt_codes[::-1]]

        ref_oh = _ONEHOT[ref_codes].T                     # (4, L)
        alt_oh = _ONEHOT[alt_codes].T
        return {
            "ref": torch.from_numpy(np.ascontiguousarray(ref_oh)),
            "alt": torch.from_numpy(np.ascontiguousarray(alt_oh)),
            "donor_idx": donor_idx,
            "acceptor_idx": acceptor_idx,
            "donor_alt_idx": donor_alt_idx,
            "acceptor_alt_idx": acceptor_alt_idx,
            "donor_deleted": donor_deleted,
            "acceptor_deleted": acceptor_deleted,
            "key": str(r[self.key_col]),
            "ref_match": ref_match,
            "donor_oow": int(geo["donor_oow"]),
            "acceptor_oow": int(geo["acceptor_oow"]),
        }


def _window_max(prob: torch.Tensor, idx: torch.Tensor, halfwidth: int, channel: int) -> torch.Tensor:
    """Max probability of ``channel`` within ±``halfwidth`` of ``idx``, per item.

    Parameters
    ----------
    prob : torch.Tensor
        ``(B, W, 3)`` softmax probabilities.
    idx : torch.Tensor
        ``(B,)`` long site indices in the output frame.
    halfwidth : int
        Half-width of the read window.
    channel : int
        Class channel to read (DONOR / ACCEPTOR).

    Returns
    -------
    torch.Tensor
        ``(B,)`` per-item max probability.
    """
    length = prob.shape[1]
    offsets = torch.arange(-halfwidth, halfwidth + 1, device=prob.device)     # (2h+1,)
    pos = idx[:, None] + offsets[None, :]                                     # (B, 2h+1)
    pos = pos.clamp_(0, length - 1)
    chan = prob[:, :, channel]                                                # (B, W)
    gathered = torch.gather(chan, 1, pos)                                     # (B, 2h+1)
    return gathered.max(dim=1).values                                         # (B,)


@torch.no_grad()
def score(args: argparse.Namespace) -> None:
    """Score every SNV through every checkpoint in one pass; write one TSV per model."""
    t0 = time.time()
    if len(args.out_tsv) != len(args.ckpt):
        raise ValueError(f"--ckpt ({len(args.ckpt)}) and --out-tsv ({len(args.out_tsv)}) "
                         "must be parallel lists of equal length")
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("cuda requested but unavailable; falling back to cpu")
        device = "cpu"
    use_amp = device == "cuda" and not args.no_amp
    if device == "cuda":
        # The conv input shape is fixed (B x 4 x L) across variants, so let cuDNN
        # autotune the fastest convolution algorithm -- this workload is compute-bound
        # on the 15000-nt dilated convs, so the algorithm choice is the main free lever.
        torch.backends.cudnn.benchmark = True

    logger.info("cwd=%s device=%s n_ckpt=%d amp_fp16=%s", os.getcwd(), device, len(args.ckpt), use_amp)

    need = [args.key_col, "chrom", args.pos_col, "ref", "alt", "strand",
            "dist_to_donor", "dist_to_acceptor"]
    if args.snv_filter_col:
        need.append(args.snv_filter_col)
    need = list(dict.fromkeys(need))
    table = pl.read_csv(args.refined, separator="\t", infer_schema_length=50_000, columns=need)
    if args.snv_filter_col:
        # --subset selects the rows to score; ignored when the table is already SNV-only.
        if args.subset == "snv":
            table = table.filter(pl.col(args.snv_filter_col) == "sub")
        elif args.subset == "indel":
            table = table.filter(pl.col(args.snv_filter_col) != "sub")
        # "all": no filter
    if args.limit is not None:
        table = table.head(args.limit)
    if args.num_shards > 1:
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError(f"--shard-index {args.shard_index} not in [0, {args.num_shards})")
        table = table.gather_every(args.num_shards, offset=args.shard_index)  # rows I::N
    logger.info("scoring %d %s rows (refined=%s, shard %d/%d)", table.height, args.subset,
                args.refined, args.shard_index, args.num_shards)

    models = []
    for ckpt in args.ckpt:
        m = load_model(ckpt, map_location=device)
        m.eval()
        models.append(m)
    # lazy fallback: SpliceTransformer's config has context_len, not flanking_size
    flanks = {int(getattr(m, "flanking_size", None) or m.config.flanking_size) for m in models}
    if len(flanks) != 1:
        raise ValueError(f"checkpoints have differing flanking_size: {flanks}")
    flank = flanks.pop()
    window = args.window
    n_params = sum(p.numel() for p in models[0].parameters())
    logger.info("loaded %d %s models (%d params each) flank=%d window=%d",
                len(models), type(models[0]).__name__, n_params, flank, window)

    ds = MpraVariantDataset(table, args.genome_h5, flank, window, args.key_col, args.pos_col)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device == "cuda"))

    h = args.site_halfwidth
    variant_ids: list[str] = []
    # per-model accumulators: each a list of (B, 4) GPU tensors -- columns are
    # [donor_ref, donor_alt, acceptor_ref, acceptor_alt]. Kept on-device and moved to
    # host ONCE per model after the loop, so the inner loop never blocks the GPU on a
    # device->host copy (39 syncs total, not 4 x n_models per batch).
    per_model: list[list[torch.Tensor]] = [[] for _ in models]
    n_ref_mismatch = n_donor_oow = n_acc_oow = n_done = 0
    n_deleted_donor = n_deleted_acc = 0
    zero = torch.zeros((), device=device)
    for batch in loader:
        ref = batch["ref"].to(device, non_blocking=True)          # (B, 4, L)
        alt = batch["alt"].to(device, non_blocking=True)
        d_idx = batch["donor_idx"].to(device)                     # (B,) REF read index
        a_idx = batch["acceptor_idx"].to(device)
        d_alt_idx = batch["donor_alt_idx"].to(device)             # (B,) realigned ALT index
        a_alt_idx = batch["acceptor_alt_idx"].to(device)
        d_del = batch["donor_deleted"].to(device).bool()          # (B,) site destroyed by deletion
        a_del = batch["acceptor_deleted"].to(device).bool()
        n_ref_mismatch += int((batch["ref_match"] == 0).sum())
        n_donor_oow += int(batch["donor_oow"].sum())
        n_acc_oow += int(batch["acceptor_oow"].sum())
        n_deleted_donor += int(d_del.sum())
        n_deleted_acc += int(a_del.sum())
        variant_ids.extend(batch["key"])

        x = torch.cat([ref, alt], dim=0)                          # (2B, 4, L)
        b = ref.shape[0]
        for mi, model in enumerate(models):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x).logits                          # (2B, W, 3)
            prob = torch.softmax(logits.float(), dim=-1)
            ref_prob, alt_prob = prob[:b], prob[b:]
            # ref read at the native site; alt read at the realigned index. A native
            # site inside the deleted span is destroyed -> alt prob forced to 0. For a
            # SNV d_alt_idx==d_idx and d_del is all-False, so this is bit-identical.
            per_model[mi].append(torch.stack([
                _window_max(ref_prob, d_idx, h, DONOR),
                torch.where(d_del, zero, _window_max(alt_prob, d_alt_idx, h, DONOR)),
                _window_max(ref_prob, a_idx, h, ACCEPTOR),
                torch.where(a_del, zero, _window_max(alt_prob, a_alt_idx, h, ACCEPTOR)),
            ], dim=1))                                            # (B, 4), stays on device
        n_done += b
        if n_done % (args.batch_size * 50) < args.batch_size:
            logger.info("scored %d/%d (%.0f var/s)", n_done, table.height,
                        n_done / (time.time() - t0))

    # ---- model-independent QC (computed once, applies to every output) --------
    mismatch_frac = n_ref_mismatch / table.height if table.height else 0.0
    if mismatch_frac > 0.01:
        logger.warning("REF MISMATCH %.2f%% (%d/%d) -- check coordinates/build/pos-col",
                       100 * mismatch_frac, n_ref_mismatch, table.height)
    else:
        logger.info("ref matches genome for %.2f%% of variants (%d mismatches)",
                    100 * (1 - mismatch_frac), n_ref_mismatch)
    if n_donor_oow or n_acc_oow:
        logger.warning("out-of-output-window sites: donor=%d (%.3f%%) acceptor=%d (%.3f%%) "
                       "-- clamped to window edge",
                       n_donor_oow, 100 * n_donor_oow / table.height,
                       n_acc_oow, 100 * n_acc_oow / table.height)
    else:
        logger.info("all sites within the output window")
    if n_deleted_donor or n_deleted_acc:
        logger.info("native sites destroyed by a deletion: donor=%d acceptor=%d "
                    "(alt prob forced to 0)", n_deleted_donor, n_deleted_acc)

    # ---- write one per-variant TSV per checkpoint -----------------------------
    for mi, (ckpt, out_tsv) in enumerate(zip(args.ckpt, args.out_tsv)):
        mat = torch.cat(per_model[mi], dim=0).cpu().numpy()   # (N, 4), one sync/model
        donor_ref, donor_alt, acc_ref, acc_alt = mat[:, 0], mat[:, 1], mat[:, 2], mat[:, 3]
        donor_delta = donor_alt - donor_ref
        acceptor_delta = acc_alt - acc_ref
        score_arr = donor_delta + acceptor_delta

        out = pl.DataFrame({
            args.key_col: variant_ids,
            "score": score_arr,
            "donor_delta": donor_delta,
            "acceptor_delta": acceptor_delta,
            "donor_ref": donor_ref,
            "donor_alt": donor_alt,
            "acceptor_ref": acc_ref,
            "acceptor_alt": acc_alt,
        })
        assert out.height == table.height, f"row count {out.height} != n {table.height}"
        assert np.isfinite(score_arr).all(), f"non-finite scores for {ckpt}"

        # No '#' header: the MPRA eval skill's load_predictions uses a plain read_csv.
        out_path = Path(os.path.expanduser(out_tsv))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.write_csv(out_path, separator="\t")
        logger.info("wrote %s (ckpt=%s, %d rows, mean_score=%.5f mean_donor_ref=%.3f "
                    "mean_acc_ref=%.3f)", out_path, ckpt, out.height,
                    float(score_arr.mean()), float(donor_ref.mean()), float(acc_ref.mean()))

    logger.info("provenance: subset=%s window=%d flank=%d site_halfwidth=%d ref_mismatch=%d "
                "donor_oow=%d acc_oow=%d n_deleted_donor=%d n_deleted_acc=%d n_models=%d (%.1fs)",
                args.subset, window, flank, h, n_ref_mismatch, n_donor_oow, n_acc_oow,
                n_deleted_donor, n_deleted_acc, len(models), time.time() - t0)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True,
                   help="one or more .pt checkpoints (parallel to --out-tsv)")
    p.add_argument("--out-tsv", nargs="+", required=True,
                   help="output per-variant score TSVs (parallel to --ckpt)")
    p.add_argument("--refined", required=True,
                   help="refined MPRA table (opensplice/mfass .refined.GRCh38.tsv, abs path)")
    p.add_argument("--genome-h5", required=True, help="GRCh38 integer-encoded GenomeH5")
    p.add_argument("--key-col", default="variant_id", help="per-variant key column (read + output)")
    p.add_argument("--pos-col", default="position", help="1-based variant position column")
    p.add_argument("--snv-filter-col", default="mut_type",
                   help='column that flags SNVs (value "sub"); pass "" to skip (SNV-only tables)')
    p.add_argument("--subset", choices=["all", "snv", "indel"], default="snv",
                   help="rows to score when --snv-filter-col is set: snv (==sub, default, "
                        "the original SNV-only behavior), indel (!=sub), or all (no filter); "
                        "ignored for SNV-only tables")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                   help="model output window W (L = 2*flank + W); default 5000")
    p.add_argument("--site-halfwidth", type=int, default=0,
                   help="exact site only: must be 0 (release copy; no ±N max-read)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="score only the first N SNVs (smoke test)")
    p.add_argument("--num-shards", type=int, default=1,
                   help="split the (subset-filtered) rows into N interleaved shards (default 1)")
    p.add_argument("--shard-index", type=int, default=0,
                   help="score only shard I = rows I::N (0-based; default 0)")
    p.add_argument("--device", default="cuda", help="cuda|cpu")
    p.add_argument("--no-amp", action="store_true",
                   help="fp32 forward (default: fp16 autocast on cuda); out-of-reach variants of "
                        "small-flank models then score ~0 instead of fp16 noise")
    args = p.parse_args()
    if args.site_halfwidth != 0:  # release copy: exact-site readout only
        p.error("--site-halfwidth: only the exact-site readout (0) is released")
    return args


def main() -> None:
    """CLI entrypoint: configure logging next to the outputs, then score."""
    args = parse_args()
    out_path = Path(os.path.expanduser(args.out_tsv[0]))
    log_dir = out_path.parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"score_{len(args.ckpt)}models_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")],
    )
    logger.info("CLI: %s", " ".join(sys.argv))
    score(args)


if __name__ == "__main__":
    main()
