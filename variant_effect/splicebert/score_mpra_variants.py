#!/usr/bin/env python3
r"""Score ONE SpliceBERT checkpoint on an MPRA variant benchmark (OpenSplice/MFASS; csp002).

The SpliceBERT models (both the lncRNA fine-tunes and the shipped mRNA
``SpliceBERT.SpliceAI-GTEx`` base) are per-position **donor/acceptor classifiers**,
but these MPRA benchmarks measure **ΔPSI of exon inclusion** per variant. The bridge
is a SpliceAI-style **ref-vs-alt delta read at the exon's two splice sites**:

    score = (P_donor_alt@donor - P_donor_ref@donor)
          + (P_acceptor_alt@acceptor - P_acceptor_ref@acceptor)

i.e. the summed *signed* alt-minus-ref change of the donor and acceptor
probabilities at the exon boundaries. The score is **inclusion-oriented**
(positive = stronger native sites in the alt = more inclusion), so downstream eval
uses ``--score-sign inclusion``.

Sequence input (matches the models' 1024-nt fine-tuning length)
--------------------------------------------------------------
* A **variant-centered 1024-nt window** is genome-extracted from the GRCh38
  ``GenomeH5`` (flank 0). The reference window is genome truth; the **alt** window
  is built 5'-anchored -- the ref allele block is replaced by the alt allele and
  (for a deletion) the 3' side is padded with real downstream genome to keep length
  1024 (SpliceAI/VexSeq style). For a SNV this is exactly an in-place substitution.
  Both windows are strand-oriented (reverse complemented on ``-`` strand) so the
  model sees the transcript orientation it was trained on.

Indel realignment (deletions only)
-----------------------------------
OpenSplice indels are all pure deletions (``alt`` = single anchor base = ``ref[0]``,
``del_len = len(ref) - len(alt)`` in {1,3,6,21}). Because the alt window is 5'-anchored,
a native site downstream of the cut shifts 5' by ``del_len`` in the alt track, and a
site that falls *inside* the deleted span is destroyed. The alt read index is computed
in the plus genomic frame (where the deletion is a simple shift at ``512 + len(alt)``)
then reflected to the strand frame; a destroyed site contributes probability 0. This
reduces to the identity for SNVs (``del_len == 0``), so SNV scores are bit-identical to
the SNV-only path. Insertions (``del_len < 0``) are unsupported and raise (OpenSplice
has none).

Site indices (⚠ the ``acceptor_pos``/``donor_pos`` columns are label-swapped)
----------------------------------------------------------------------------
Site positions come from the *transcript-oriented* ``dist_to_donor`` /
``dist_to_acceptor`` columns (``dist = variant - site``; negative = variant
upstream), **not** the mislabeled ``*_pos`` columns. In the strand-oriented window
the variant sits at index ``v_idx`` (512 on ``+`` strand; 511 on ``-`` strand,
because reversing a length-1024 array maps plus-index 512 -> 1023-512), and a site
at transcript distance ``dist`` is at ``site_idx = v_idx - dist``. The site
probability is read as the **max within ±``site_halfwidth`` (release copy: fixed at 0, the exact site)** of that
index to absorb any off-by-one.

Subset / column names: when ``--snv-filter-col`` is set (default ``mut_type``) the
``--subset`` selector chooses which rows to score -- ``snv`` (``<col> == "sub"``,
default), ``indel`` (``<col> != "sub"``), or ``all`` (no filter); pass
``--snv-filter-col ""`` for an already-SNV-only table (e.g. MFASS), where ``--subset``
is ignored (all rows scored).
The key and 1-based position columns are configurable (``--key-col`` / ``--pos-col``)
so the same scorer serves OpenSplice (``variant_id`` / ``position``) and MFASS
(``id`` / ``pos_hg38``); ``chrom/ref/alt/strand/dist_to_donor/dist_to_acceptor`` are
shared across both tables. Score one checkpoint per invocation (reusable,
re-runnable per model); the caller averages per-arm.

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

WINDOW = 1024  # fixed: SpliceBERT.1024nt (window 1024 == max_position_embeddings headroom)


class MpraVariantDataset(Dataset):
    """Yield strand-oriented ref/alt one-hot windows + site indices per variant.

    Each item builds a variant-centered 1024-nt window from ``genome`` (plus
    strand), builds the 5'-anchored alt window (in-place substitution for a SNV;
    3'-padded with real downstream genome for a deletion so length stays 1024),
    then reverse-complements both on ``-`` strand. For deletions the native
    donor/acceptor read index in the alt track is realigned (:meth:`_alt_index`)
    and a destroyed site is flagged. The genome I/O (not the small BERT forward)
    is the bottleneck, so this runs in DataLoader workers.

    Parameters
    ----------
    table : pl.DataFrame
        SNV/deletion rows with columns ``<key_col>, chrom, <pos_col>, ref, alt,
        strand, dist_to_donor, dist_to_acceptor``.
    genome_h5 : str
        Path to the GRCh38 integer-encoded ``GenomeH5``.
    site_halfwidth : int
        Kept only for provenance/clamping context (the max-over-window read happens
        on the batched probs in :func:`score`, not here).
    key_col : str
        Per-variant key column (read from ``table``, emitted as ``"key"``).
    pos_col : str
        1-based variant position column.
    """

    def __init__(self, table: pl.DataFrame, genome_h5: str, site_halfwidth: int,
                 key_col: str, pos_col: str):
        self.rows = table.to_dicts()
        self.genome_h5 = os.path.expanduser(genome_h5)
        self.site_halfwidth = int(site_halfwidth)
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
    def _alt_index(site_idx: int, reverse: bool, d0_fwd: int, del_len: int) -> tuple[int, bool]:
        """Map a ref-frame site read index to its alt-track read index + deleted flag.

        The alt window is 5'-anchored, so a deletion is a simple shift *in the plus
        genomic frame*: sites before the cut (``d0_fwd``) are unchanged, sites in the
        deleted span ``[d0_fwd, d0_fwd+del_len)`` are destroyed, and sites past the
        cut move 5' by ``del_len``. The ref read index is reflected to the plus frame,
        lifted, then reflected back to the strand frame. Reduces to the identity
        (``alt_idx == site_idx``, ``deleted == False``) when ``del_len == 0`` (SNV).

        Parameters
        ----------
        site_idx : int
            Native-site read index in the strand-oriented ref track.
        reverse : bool
            ``True`` on the ``-`` strand (both tracks reverse-complemented).
        d0_fwd : int
            Plus-frame index of the first deleted base (``512 + len(alt)``).
        del_len : int
            Number of deleted bases (0 for a SNV).

        Returns
        -------
        tuple[int, bool]
            ``(alt_idx, deleted)`` -- the alt-track read index (clamped to the
            window) and whether the site falls inside the deleted span.
        """
        site_plus = site_idx if not reverse else (WINDOW - 1) - site_idx
        deleted = False
        if del_len > 0 and d0_fwd <= site_plus < d0_fwd + del_len:
            deleted = True
            alt_plus = site_plus                          # value overridden by the flag
        elif site_plus >= d0_fwd + del_len:
            alt_plus = site_plus - del_len                # past the cut: shift 5'
        else:
            alt_plus = site_plus                          # before the cut: unchanged
        alt_idx = alt_plus if not reverse else (WINDOW - 1) - alt_plus
        return int(np.clip(alt_idx, 0, WINDOW - 1)), deleted

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        genome = self._genome_handle()
        ref, alt = r["ref"], r["alt"]
        len_ref, len_alt = len(ref), len(alt)
        del_len = len_ref - len_alt                       # >0 deletion, 0 SNV
        if del_len < 0:
            raise ValueError(
                f"insertion allele unsupported (variant {r[self.key_col]}: "
                f"ref={ref!r} alt={alt!r}); OpenSplice/MFASS have only SNVs/deletions"
            )

        p0 = int(r[self.pos_col]) - 1                     # 0-based variant anchor
        start = p0 - WINDOW // 2                           # [p0-512, p0+512) core
        end = p0 + WINDOW // 2
        plus_idx = p0 - start                             # anchor index on plus strand (512)

        # fetch 1024 + del_len so the 3' pad after realignment is real genome.
        codes_ext = genome.fetch(r["chrom"], start, end + del_len,
                                 reverse=False, onehot=False).astype(np.int64)
        assert codes_ext.shape[0] == WINDOW + del_len, \
            f"window {codes_ext.shape[0]} != {WINDOW + del_len}"

        ref_codes = codes_ext[:WINDOW].copy()
        # ref-match on the full ref block (anchor + any deleted bases).
        ref_block = codes_ext[plus_idx:plus_idx + len_ref]
        ref_match = int(np.array_equal(ref_block, _encode(ref)))

        # 5'-anchored alt window, length exactly 1024 (3' padded with real genome).
        alt_codes = np.concatenate([
            codes_ext[:plus_idx], _encode(alt), codes_ext[plus_idx + len_ref:]
        ])
        assert alt_codes.shape[0] == WINDOW, f"alt window {alt_codes.shape[0]} != {WINDOW}"

        reverse = r["strand"] == "-"
        if reverse:
            ref_codes = _RC[ref_codes[::-1]]
            alt_codes = _RC[alt_codes[::-1]]
            v_idx = (WINDOW - 1) - plus_idx               # 1023 - 512 = 511
        else:
            v_idx = plus_idx                              # 512

        # transcript-oriented: site = variant - dist  ->  ref index = v_idx - dist
        donor_idx = int(np.clip(v_idx - int(r["dist_to_donor"]), 0, WINDOW - 1))
        acceptor_idx = int(np.clip(v_idx - int(r["dist_to_acceptor"]), 0, WINDOW - 1))

        # realigned alt read indices + deleted flags (identity when del_len == 0).
        d0_fwd = plus_idx + len_alt                       # first deleted base, plus frame
        donor_alt_idx, donor_deleted = self._alt_index(donor_idx, reverse, d0_fwd, del_len)
        acceptor_alt_idx, acceptor_deleted = self._alt_index(acceptor_idx, reverse, d0_fwd, del_len)

        ref_oh = _ONEHOT[ref_codes].T                     # (4, 1024)
        alt_oh = _ONEHOT[alt_codes].T
        return {
            "ref": torch.from_numpy(np.ascontiguousarray(ref_oh)),
            "alt": torch.from_numpy(np.ascontiguousarray(alt_oh)),
            "donor_idx": donor_idx,
            "acceptor_idx": acceptor_idx,
            "donor_alt_idx": donor_alt_idx,
            "acceptor_alt_idx": acceptor_alt_idx,
            "donor_deleted": int(donor_deleted),
            "acceptor_deleted": int(acceptor_deleted),
            "key": str(r[self.key_col]),
            "ref_match": ref_match,
        }


def _window_max(prob: torch.Tensor, idx: torch.Tensor, halfwidth: int, channel: int) -> torch.Tensor:
    """Max probability of ``channel`` within ±``halfwidth`` of ``idx``, per item.

    Parameters
    ----------
    prob : torch.Tensor
        ``(B, L, 3)`` softmax probabilities.
    idx : torch.Tensor
        ``(B,)`` long site indices.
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
    chan = prob[:, :, channel]                                                # (B, L)
    gathered = torch.gather(chan, 1, pos)                                     # (B, 2h+1)
    return gathered.max(dim=1).values                                         # (B,)


@torch.no_grad()
def score(args: argparse.Namespace) -> None:
    """Score every SNV with one checkpoint and write the per-variant TSV."""
    t0 = time.time()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("cuda requested but unavailable; falling back to cpu")
        device = "cpu"
    use_amp = device == "cuda"

    logger.info("cwd=%s device=%s ckpt=%s", os.getcwd(), device, args.ckpt)

    need = [args.key_col, "chrom", args.pos_col, "ref", "alt", "strand",
            "dist_to_donor", "dist_to_acceptor"]
    if args.snv_filter_col:
        need.append(args.snv_filter_col)
    table = pl.read_csv(args.refined, separator="\t", infer_schema_length=50_000, columns=need)
    if args.snv_filter_col:
        # subset selects the rows to score; ignored when the table is already SNV-only.
        if args.subset == "snv":
            table = table.filter(pl.col(args.snv_filter_col) == "sub")
        elif args.subset == "indel":
            table = table.filter(pl.col(args.snv_filter_col) != "sub")
        # "all": no filter
    if args.limit is not None:
        table = table.head(args.limit)
    logger.info("scoring %d %s rows (refined=%s)", table.height, args.subset, args.refined)

    model = load_model(args.ckpt, map_location=device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("loaded %s (%d params)", type(model).__name__, n_params)

    ds = MpraVariantDataset(table, args.genome_h5, args.site_halfwidth,
                            args.key_col, args.pos_col)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device == "cuda"))

    h = args.site_halfwidth
    variant_ids: list[str] = []
    donor_ref_l, donor_alt_l, acc_ref_l, acc_alt_l = [], [], [], []
    n_ref_mismatch = 0
    n_deleted_donor = 0
    n_deleted_acc = 0
    n_done = 0
    for batch in loader:
        ref = batch["ref"].to(device, non_blocking=True)          # (B, 4, 1024)
        alt = batch["alt"].to(device, non_blocking=True)
        d_idx = batch["donor_idx"].to(device)                     # (B,) ref read index
        a_idx = batch["acceptor_idx"].to(device)
        d_alt_idx = batch["donor_alt_idx"].to(device)             # (B,) realigned alt index
        a_alt_idx = batch["acceptor_alt_idx"].to(device)
        d_del = batch["donor_deleted"].to(device).bool()          # (B,) site destroyed by deletion
        a_del = batch["acceptor_deleted"].to(device).bool()
        n_ref_mismatch += int((batch["ref_match"] == 0).sum())
        n_deleted_donor += int(d_del.sum())
        n_deleted_acc += int(a_del.sum())

        x = torch.cat([ref, alt], dim=0)                          # (2B, 4, 1024)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x).logits                              # (2B, 1024, 3)
        prob = torch.softmax(logits.float(), dim=-1)
        b = ref.shape[0]
        ref_prob, alt_prob = prob[:b], prob[b:]

        # ref read at the native site; alt read at the realigned index. A native
        # site inside the deleted span is destroyed -> alt prob forced to 0 (full loss).
        zero = torch.zeros((), device=device)
        donor_ref = _window_max(ref_prob, d_idx, h, DONOR)
        donor_alt = torch.where(d_del, zero, _window_max(alt_prob, d_alt_idx, h, DONOR))
        acc_ref = _window_max(ref_prob, a_idx, h, ACCEPTOR)
        acc_alt = torch.where(a_del, zero, _window_max(alt_prob, a_alt_idx, h, ACCEPTOR))

        donor_ref_l.append(donor_ref.cpu().numpy())
        donor_alt_l.append(donor_alt.cpu().numpy())
        acc_ref_l.append(acc_ref.cpu().numpy())
        acc_alt_l.append(acc_alt.cpu().numpy())
        variant_ids.extend(batch["key"])
        n_done += b
        if n_done % (args.batch_size * 50) < args.batch_size:
            logger.info("scored %d/%d (%.0f var/s)", n_done, table.height, n_done / (time.time() - t0))

    donor_ref = np.concatenate(donor_ref_l)
    donor_alt = np.concatenate(donor_alt_l)
    acc_ref = np.concatenate(acc_ref_l)
    acc_alt = np.concatenate(acc_alt_l)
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

    # Sanity gates: fail loud rather than write a silently-wrong table.
    assert out.height == table.height, f"row count {out.height} != n {table.height}"
    assert np.isfinite(score_arr).all(), "non-finite scores"
    mismatch_frac = n_ref_mismatch / table.height if table.height else 0.0
    if mismatch_frac > 0.01:
        logger.warning("REF MISMATCH %.2f%% (%d/%d) — check coordinates/build",
                       100 * mismatch_frac, n_ref_mismatch, table.height)
    else:
        logger.info("ref matches genome for %.2f%% of variants (%d mismatches)",
                    100 * (1 - mismatch_frac), n_ref_mismatch)

    # No '#' header: the MPRA eval skill's load_predictions reads with a plain
    # pl.read_csv (no comment handling). Provenance lives in the timestamped log.
    out_path = Path(os.path.expanduser(args.out_tsv))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(out_path, separator="\t")
    logger.info("provenance: ckpt=%s window=%d site_halfwidth=%d subset=%s ref_mismatch=%d "
                "n_deleted_donor=%d n_deleted_acceptor=%d mean_score=%.5f",
                args.ckpt, WINDOW, h, args.subset, n_ref_mismatch,
                n_deleted_donor, n_deleted_acc, float(score_arr.mean()))

    logger.info("wrote %s (%d rows, mean_donor_ref=%.3f mean_acc_ref=%.3f, %.1fs)",
                out_path, out.height, float(donor_ref.mean()), float(acc_ref.mean()),
                time.time() - t0)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="path to the .pt checkpoint")
    p.add_argument("--refined", required=True,
                   help="refined MPRA table (opensplice/mfass .refined.GRCh38.tsv, abs path)")
    p.add_argument("--genome-h5", required=True, help="GRCh38 integer-encoded GenomeH5")
    p.add_argument("--out-tsv", required=True, help="output per-variant score TSV")
    p.add_argument("--key-col", default="variant_id", help="per-variant key column (read + output)")
    p.add_argument("--pos-col", default="position", help="1-based variant position column")
    p.add_argument("--snv-filter-col", default="mut_type",
                   help='column that flags SNVs (value "sub"); pass "" to skip (SNV-only tables)')
    p.add_argument("--subset", choices=["all", "snv", "indel"], default="snv",
                   help="rows to score when --snv-filter-col is set: snv (==sub, default), "
                        "indel (!=sub), or all (no filter); ignored for SNV-only tables")
    p.add_argument("--site-halfwidth", type=int, default=0,
                   help="exact site only: must be 0 (release copy; no ±N max-read)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="score only the first N SNVs (smoke test)")
    p.add_argument("--device", default="cuda", help="cuda|cpu")
    args = p.parse_args()
    if args.site_halfwidth != 0:  # release copy: exact-site readout only
        p.error("--site-halfwidth: only the exact-site readout (0) is released")
    return args


def main() -> None:
    """CLI entrypoint: configure logging next to the output, then score."""
    args = parse_args()
    out_path = Path(os.path.expanduser(args.out_tsv))
    log_dir = out_path.parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"score_{out_path.stem}_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")],
    )
    logger.info("CLI: %s", " ".join(sys.argv))
    score(args)


if __name__ == "__main__":
    main()
