#!/usr/bin/env python3
r"""Inference primitives for the frozen csp001 SpliceAI-series release.

Two entry points, both operating on the frozen :class:`model.spliceai.SpliceAI`
architecture (channel order ``{0: none, 1: donor, 2: acceptor}``):

* :func:`predict_probs` -- ``seq`` (or one-hot) -> ``(W, 3)`` softmax probabilities
  over the central output window. Self-contained (carries its own one-hot table),
  so the pure sequence->probs path needs **no** ``loris_core`` import.
* :func:`score_variants` -- the crop-aware ΔPSI core (variant windowing +
  ``compute_geometry`` + ``_window_max``), ensemble-aware. Imports
  :class:`loris_core._io._genome.GenomeH5` **live** (stable data-access infra, not
  frozen) for the coordinate/variant path.

The geometry / scoring logic is lifted verbatim from
``analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py`` (the validated
csp001 MPRA scorer): a SpliceAI-style ref-vs-alt delta read at the exon's two
annotated splice sites, ``score = donor_delta + acceptor_delta`` (inclusion-oriented).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

#: Softmax channel indices (loris_core convention): {0: none, 1: donor, 2: acceptor}.
DONOR = 1
ACCEPTOR = 2

#: int codes N/A/C/G/T = 0/1/2/3/4 (matches GenomeH5).
_BASE2CODE = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}
#: reverse-complement on the int codes (A<->T, C<->G; N stays N).
_RC = np.asarray([0, 4, 3, 2, 1], dtype=np.int64)
#: code -> one-hot row (row 0 == N == all-zero), channel order A/C/G/T.
_ONEHOT = np.concatenate([np.zeros((1, 4), dtype=np.float32), np.eye(4, dtype=np.float32)])

#: Default model output window W (the csp001 training window); L = 2*flank + W.
DEFAULT_WINDOW = 5000


# --------------------------------------------------------------------------- #
# sequence -> probabilities (self-contained; no loris_core import)
# --------------------------------------------------------------------------- #
def encode_onehot(seq: str) -> np.ndarray:
    """One-hot encode a DNA string to a ``(4, L)`` float32 array (A/C/G/T rows).

    Parameters
    ----------
    seq : str
        DNA sequence; any character outside ``ACGT`` (case-insensitive) maps to
        ``N`` (an all-zero column).

    Returns
    -------
    np.ndarray
        ``(4, L)`` one-hot array, channel order A/C/G/T.
    """
    codes = np.fromiter((_BASE2CODE.get(b, 0) for b in seq.upper()), dtype=np.int64,
                        count=len(seq))
    return np.ascontiguousarray(_ONEHOT[codes].T)


def _as_onehot(seq_or_onehot: str | np.ndarray | torch.Tensor) -> np.ndarray:
    """Coerce a DNA string / ``(L,4)`` / ``(4,L)`` array to a ``(4, L)`` one-hot array."""
    if isinstance(seq_or_onehot, str):
        return encode_onehot(seq_or_onehot)
    arr = seq_or_onehot.detach().cpu().numpy() if isinstance(seq_or_onehot, torch.Tensor) \
        else np.asarray(seq_or_onehot)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D one-hot array, got shape {arr.shape}")
    if arr.shape[0] == 4:          # (4, L)
        return arr.astype(np.float32)
    if arr.shape[1] == 4:          # (L, 4) -> (4, L)
        return np.ascontiguousarray(arr.T).astype(np.float32)
    raise ValueError(f"cannot interpret array of shape {arr.shape} as one-hot (need a size-4 axis)")


@torch.no_grad()
def predict_probs(model: torch.nn.Module, seq_or_onehot: str | np.ndarray | torch.Tensor,
                  device: str = "cpu") -> np.ndarray:
    """Per-base donor/acceptor/none probabilities over the model's central window.

    The model crops ``flanking_size`` positions from each end before its classifier,
    so for an input of length ``L`` the output covers positions ``[flank, L - flank)``
    -- i.e. output index ``j`` corresponds to input index ``j + flank``.

    Parameters
    ----------
    model : torch.nn.Module
        A frozen :class:`model.spliceai.SpliceAI` (or ensemble member).
    seq_or_onehot : str or np.ndarray or torch.Tensor
        A DNA string of length ``L``, or a ``(4, L)`` / ``(L, 4)`` one-hot array.
    device : str, default "cpu"
        Device to run the forward pass on.

    Returns
    -------
    np.ndarray
        ``(W, 3)`` softmax probabilities, ``W = L - 2 * flanking_size``, channel
        order ``{0: none, 1: donor, 2: acceptor}``.
    """
    oh = _as_onehot(seq_or_onehot)                       # (4, L)
    x = torch.from_numpy(oh[None]).to(device)            # (1, 4, L)
    logits = model.to(device).eval()(x).logits           # (1, W, 3)
    return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()


def predict_probs_mean(models: Sequence[torch.nn.Module],
                       seq_or_onehot: str | np.ndarray | torch.Tensor,
                       device: str = "cpu") -> np.ndarray:
    """Softmax-mean of :func:`predict_probs` over an ensemble of models -> ``(W, 3)``."""
    acc = None
    for m in models:
        p = predict_probs(m, seq_or_onehot, device=device)
        acc = p if acc is None else acc + p
    assert acc is not None, "no models supplied"
    return acc / len(models)


# --------------------------------------------------------------------------- #
# variant scoring (crop-aware ΔPSI; GenomeH5 imported live)
# --------------------------------------------------------------------------- #
def compute_geometry(
    pos_1based: int, strand: str, dist_to_donor: int, dist_to_acceptor: int,
    flank: int, window: int,
) -> dict:
    """Place the variant + its two splice sites in the input and output frames.

    Pure geometry (no genome / model). Lifted verbatim from the csp001 MPRA scorer
    so the site placement stays the single validated source of truth.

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


class _VariantDataset(Dataset):
    """Yield strand-oriented ref/alt one-hot windows + output-frame site indices per SNV.

    Each item builds a variant-centered length-``L`` window (``L = 2*flank + window``)
    from ``genome`` (plus strand), substitutes the alt allele for the alt window, then
    reverse-complements both on ``-`` strand. The genome I/O (not the tiny SpliceAI
    forward) is the bottleneck, so this runs in DataLoader workers; because the geometry
    is model-independent, one pass feeds every checkpoint.

    Parameters
    ----------
    rows : list of dict
        Filtered SNV rows carrying ``<key_col>, chrom, <pos_col>, ref, alt, strand,
        dist_to_donor, dist_to_acceptor``.
    genome_h5 : str
        Path to the GRCh38 integer-encoded ``GenomeH5``.
    flank, window : int
        Model ``flanking_size`` and output-window length ``W``.
    key_col, pos_col : str
        Per-variant key column (emitted as itself) and 1-based position column.
    """

    def __init__(self, rows: list[dict], genome_h5: str, flank: int, window: int,
                 key_col: str, pos_col: str):
        self.rows = rows
        self.genome_h5 = os.path.expanduser(genome_h5)
        self.flank = int(flank)
        self.window = int(window)
        self.key_col = key_col
        self.pos_col = pos_col
        self._genome: Any = None  # opened lazily, per worker (fork-safe)

    def __len__(self) -> int:
        return len(self.rows)

    def _genome_handle(self):
        # GenomeH5 imported LIVE (stable data-access infra, deliberately not frozen).
        if self._genome is None:
            from loris_core._io._genome import GenomeH5
            self._genome = GenomeH5(self.genome_h5, onehot=False)
        return self._genome

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        geo = compute_geometry(
            int(r[self.pos_col]), r["strand"],
            int(r["dist_to_donor"]), int(r["dist_to_acceptor"]),
            self.flank, self.window,
        )
        genome = self._genome_handle()
        start, length, plus_idx = geo["start"], geo["length"], geo["plus_idx"]

        codes = genome.fetch(r["chrom"], start, start + length,
                             reverse=False, onehot=False).astype(np.int64)
        assert codes.shape[0] == length, f"window {codes.shape[0]} != {length}"

        genome_ref_code = int(codes[plus_idx])            # genome truth at the variant
        ref_match = int(genome_ref_code == _BASE2CODE.get(r["ref"], -1))

        ref_codes = codes.copy()
        alt_codes = codes.copy()
        alt_codes[plus_idx] = _BASE2CODE[r["alt"]]        # substitute alt on the plus strand

        if r["strand"] == "-":
            ref_codes = _RC[ref_codes[::-1]]
            alt_codes = _RC[alt_codes[::-1]]

        # output-frame site indices, clamped into [0, W) for a safe gather
        donor_idx = int(np.clip(geo["donor_out"], 0, self.window - 1))
        acceptor_idx = int(np.clip(geo["acceptor_out"], 0, self.window - 1))

        ref_oh = _ONEHOT[ref_codes].T                     # (4, L)
        alt_oh = _ONEHOT[alt_codes].T
        return {
            "ref": torch.from_numpy(np.ascontiguousarray(ref_oh)),
            "alt": torch.from_numpy(np.ascontiguousarray(alt_oh)),
            "donor_idx": donor_idx,
            "acceptor_idx": acceptor_idx,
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
def score_variants(
    models: Sequence[torch.nn.Module],
    rows: list[dict],
    genome_h5: str,
    *,
    key_col: str = "variant_id",
    pos_col: str = "position",
    window: int = DEFAULT_WINDOW,
    site_halfwidth: int = 0,
    batch_size: int = 64,
    num_workers: int = 8,
    device: str = "cpu",
) -> dict[str, Any]:
    """Score SNVs through one model or an ensemble; return ΔPSI (mean over models).

    For every variant the score is a SpliceAI-style ref-vs-alt delta read at the exon's
    annotated donor and acceptor::

        score = (P_donor_alt@donor  - P_donor_ref@donor)
              + (P_acceptor_alt@acc - P_acceptor_ref@acc)

    (inclusion-oriented: positive = stronger native sites in the alt). With more than
    one model the four site-probabilities are **averaged over members** before the delta
    -- identical to averaging the per-member scores (the winning ``*.ens`` rows).

    Parameters
    ----------
    models : sequence of torch.nn.Module
        One or more frozen ``SpliceAI`` models sharing ``flanking_size`` / ``window``.
    rows : list of dict
        SNV rows (already filtered) with the columns named by ``key_col`` / ``pos_col``
        plus ``chrom, ref, alt, strand, dist_to_donor, dist_to_acceptor``.
    genome_h5 : str
        Path to the integer-encoded ``GenomeH5`` (``~`` expanded).
    key_col, pos_col : str
        Per-variant key column and 1-based position column.
    window : int, default 5000
        Model output-window length ``W`` (``L = 2*flank + W``).
    site_halfwidth : int, default 0
        Must be 0: P is read at the placed site index only (exact-site readout).
    batch_size, num_workers : int
        DataLoader knobs.
    device : str, default "cpu"
        ``"cpu"`` or ``"cuda"``.

    Returns
    -------
    dict
        ``keys`` (list of variant keys, in order) and per-variant arrays ``score``,
        ``donor_delta``, ``acceptor_delta``, ``donor_ref``, ``donor_alt``,
        ``acceptor_ref``, ``acceptor_alt`` (all mean-over-models), plus QC counts
        ``n``, ``n_ref_mismatch``, ``n_donor_oow``, ``n_acc_oow`` and ``flank``.
    """
    t0 = time.time()
    if not models:
        raise ValueError("no models supplied")
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("cuda requested but unavailable; falling back to cpu")
        device = "cpu"
    use_amp = device == "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    for m in models:
        m.to(device).eval()
    flanks = {int(getattr(m, "flanking_size")) for m in models}  # every frozen SpliceAI sets this
    if len(flanks) != 1:
        raise ValueError(f"models have differing flanking_size: {flanks}")
    flank = flanks.pop()
    logger.info("scoring %d SNVs through %d model(s) (flank=%d window=%d device=%s)",
                len(rows), len(models), flank, window, device)

    ds = _VariantDataset(rows, genome_h5, flank, window, key_col, pos_col)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=(device == "cuda"))

    h = site_halfwidth
    if h != 0:
        raise ValueError(f"site_halfwidth must be 0 (exact-site readout only), got {h}")
    keys: list[str] = []
    # per-model accumulators: list of (B, 4) tensors -> [donor_ref, donor_alt, acc_ref, acc_alt]
    per_model: list[list[torch.Tensor]] = [[] for _ in models]
    n_ref_mismatch = n_donor_oow = n_acc_oow = n_done = 0
    for batch in loader:
        ref = batch["ref"].to(device, non_blocking=True)          # (B, 4, L)
        alt = batch["alt"].to(device, non_blocking=True)
        d_idx = batch["donor_idx"].to(device)                     # (B,)
        a_idx = batch["acceptor_idx"].to(device)
        n_ref_mismatch += int((batch["ref_match"] == 0).sum())
        n_donor_oow += int(batch["donor_oow"].sum())
        n_acc_oow += int(batch["acceptor_oow"].sum())
        keys.extend(batch["key"])

        x = torch.cat([ref, alt], dim=0)                          # (2B, 4, L)
        b = ref.shape[0]
        for mi, model in enumerate(models):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x).logits                          # (2B, W, 3)
            prob = torch.softmax(logits.float(), dim=-1)
            ref_prob, alt_prob = prob[:b], prob[b:]
            per_model[mi].append(torch.stack([
                _window_max(ref_prob, d_idx, h, DONOR),
                _window_max(alt_prob, d_idx, h, DONOR),
                _window_max(ref_prob, a_idx, h, ACCEPTOR),
                _window_max(alt_prob, a_idx, h, ACCEPTOR),
            ], dim=1))                                            # (B, 4), stays on device
        n_done += b
        if n_done % (batch_size * 50) < batch_size:
            logger.info("scored %d/%d (%.0f var/s)", n_done, len(rows),
                        n_done / (time.time() - t0))

    # mean the four site-probabilities over members, then derive deltas + score.
    stacked = torch.stack([torch.cat(acc, dim=0) for acc in per_model], dim=0)  # (M, N, 4)
    mat = stacked.mean(dim=0).cpu().numpy()                                     # (N, 4)
    donor_ref, donor_alt, acc_ref, acc_alt = mat[:, 0], mat[:, 1], mat[:, 2], mat[:, 3]
    donor_delta = donor_alt - donor_ref
    acceptor_delta = acc_alt - acc_ref
    score_arr = donor_delta + acceptor_delta

    n = len(rows)
    mismatch_frac = n_ref_mismatch / n if n else 0.0
    if mismatch_frac > 0.01:
        logger.warning("REF MISMATCH %.2f%% (%d/%d) -- check coordinates/build/pos-col",
                       100 * mismatch_frac, n_ref_mismatch, n)
    else:
        logger.info("ref matches genome for %.2f%% of variants (%d mismatches)",
                    100 * (1 - mismatch_frac), n_ref_mismatch)
    if n_donor_oow or n_acc_oow:
        logger.warning("out-of-output-window sites: donor=%d (%.3f%%) acceptor=%d (%.3f%%) "
                       "-- clamped to window edge", n_donor_oow, 100 * n_donor_oow / n,
                       n_acc_oow, 100 * n_acc_oow / n)
    logger.info("scored %d SNVs through %d model(s) in %.1fs", n, len(models), time.time() - t0)

    return {
        "keys": keys,
        "score": score_arr,
        "donor_delta": donor_delta,
        "acceptor_delta": acceptor_delta,
        "donor_ref": donor_ref,
        "donor_alt": donor_alt,
        "acceptor_ref": acc_ref,
        "acceptor_alt": acc_alt,
        "n": n,
        "n_ref_mismatch": n_ref_mismatch,
        "n_donor_oow": n_donor_oow,
        "n_acc_oow": n_acc_oow,
        "flank": flank,
    }
