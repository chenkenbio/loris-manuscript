#!/usr/bin/env python3
"""VexSeq splicing variant dataset.

VexSeq (Adamson et al., 2018; used as the CAGI5 exon-skipping challenge) is an
hg19 exon-inclusion MPRA that measures the effect of ~2,055 single variants
(SNVs and short indels) across ~110 exons on exon inclusion (delta-PSI) in
HepG2. This module exposes the assay as a :class:`torch.utils.data.Dataset`
returning the reference/alternative genomic context around each variant,
mirroring :class:`loris_core.datasets.mfass.mfass_data.MfassData`.

Unlike MFASS (single-nucleotide only), VexSeq contains short indels, so the
reference/alternative windows are built to a fixed length ``L = window +
2 * flanking`` with an indel-capable, strand-aware alignment (see
:meth:`VexSeqData.__getitem__`).

Author: Ken Chen (https://github.com/chenkenbio)
"""

from __future__ import annotations

import os
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from typing import Tuple, TYPE_CHECKING

try:
    from torch.utils.data import Dataset
    import torch.nn as nn
    import torch
except ImportError:  # torch is an optional dependency; keep `import loris_core.datasets` light
    Dataset = object  # type: ignore
    if TYPE_CHECKING:
        import torch.nn as nn
        import torch

from loris_core._io import GenomeH5
from loris_core.datasets import DATA_ROOT
from loris_core.datasets._encoding import ONEHOT_NP
from loris_core.datasets._encoding import reverse_complement

NT2INT = {
    'N': 0,
    'A': 1,
    'C': 2,
    'G': 3,
    'T': 4,
}
INT2NT = np.asarray(['N', 'A', 'C', 'G', 'T'])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#: VexSeq CAGI5 source files (shipped alongside this module; gitignored).
TRAIN_CSV = str(DATA_ROOT / "vexseq" / "HepG2_delta_PSI_CAGI_training.csv")
TEST_CSV = str(DATA_ROOT / "vexseq" / "HepG2_delta_PSI_CAGI_testing.csv")
TEST_TRUTH_TSV = str(DATA_ROOT / "vexseq" / "Vexseq_HepG2_delta_PSI_CAGI_test_true.tsv")
# The VexSeq primary coordinates (start/end/hg19_variant_position) are hg19/GRCh37.
GENOME_HG19_H5 = "~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"


def _encode(allele: str) -> np.ndarray:
    """Encode a (possibly multi-base) allele string into int codes 0..4.

    Parameters
    ----------
    allele : str
        DNA allele (upper-case ``A/C/G/T/N``), one or more bases.

    Returns
    -------
    numpy.ndarray
        int64 array of codes (``N/A/C/G/T = 0/1/2/3/4``), one per base.
    """
    return np.asarray([NT2INT[b] for b in allele.upper()], dtype=np.int64)


class VexSeqData(Dataset):
    r"""VexSeq exon-inclusion variant dataset (SNVs + short indels).

    Each item is a fixed-length genomic window centred on the assayed exon, in
    both its reference and alternative (variant) forms, together with the
    variant anchor position and the measured splicing readouts (percentage PSI).

    Parameters
    ----------
    window : int
        Size of the core window; the returned sequence has length
        ``L = window + 2 * flanking``.
    flanking : int
        Extra context added symmetrically on each side of the core window.
    split : {"all", "train", "test"}, default="all"
        Which CAGI5 split to load. ``"train"`` uses the training CSV;
        ``"test"`` uses the testing feature CSV left-joined to the truth TSV
        (which supplies ``HepG2_delta_psi``); ``"all"`` concatenates both.
    onehot : bool, default=False
        If ``True``, sequences are returned one-hot encoded as channel-first
        float32 arrays of shape ``(4, L)`` (ready for :class:`torch.nn.Conv1d`).
        If ``False``, integer arrays of shape ``(L,)`` (dtype int64;
        ``N/A/C/G/T = 0/1/2/3/4``; ready for :class:`torch.nn.Embedding`).
    train_csv, test_csv, test_truth_tsv : str
        Paths to the three shipped VexSeq source files.
    genome : str, default=GENOME_HG19_H5
        Path to the GRCh37/hg19 genome HDF5 file (see :class:`GenomeH5`). ``~``
        is expanded. The coordinates are hg19, so this must be a GRCh37 genome.
    output_dict : bool, default=False
        If ``True``, ``__getitem__`` returns a dict with extra metadata.

    Notes
    -----
    Returned tuple (14 elements) from ``__getitem__`` -- the harmonized schema
    shared with :class:`loris_core.datasets.mfass.mfass_data.MfassData`::

        seq_ref, seq_alt, pos, acceptor, donor,
        del_pos, del_len, acc_deleted, don_deleted,
        ref_psi, alt_psi, dpsi, significant, index

    where ``pos`` (variant anchor = first reference base), ``acceptor`` (exon 5'
    end) and ``donor`` (exon 3' end) are 0-based offsets into the core window.
    ``del_pos`` is the reference-frame index of the first deleted base and
    ``del_len = max(0, len(ref)-len(alt))`` (0 for SNVs/insertions);
    ``acc_deleted``/``don_deleted`` flag whether the deletion span covers the
    acceptor/donor site. VexSeq ships no LoF call, so ``significant == -1``
    ("unknown"). All offsets are already strand-corrected, so the returned
    window is always 5'->3'. Indexing the
    full length-``L`` array requires adding ``flanking`` (e.g. the reference
    allele occupies ``seq_ref[pos + flanking : pos + flanking + len(ref)]``,
    where ``ref`` is strand-adjusted). PSI values are **raw percentages** in
    ``[0, 100]`` and ``alt_psi = ref_psi + dpsi``.

    For indels the alt allele is 5'-anchored: its 3' exon edge shifts by
    ``len(alt) - len(ref)`` relative to the reference, so the reported
    ``exon_start/exon_end`` offsets are always in the **reference** frame.
    """

    def __init__(
            self,
            window: int,
            flanking: int,
            split: str = "all",
            onehot: bool = False,
            train_csv: str = TRAIN_CSV,
            test_csv: str = TEST_CSV,
            test_truth_tsv: str = TEST_TRUTH_TSV,
            genome: str = GENOME_HG19_H5,
            output_dict: bool = False,
            **kwargs):
        super().__init__()
        if split not in ("all", "train", "test"):
            raise ValueError(f"split must be one of 'all'/'train'/'test', got {split!r}")
        self.split = split
        self.output_dict = output_dict
        self.onehot = onehot
        self.window = window
        self.flanking = flanking
        self.seq_len = window + 2 * flanking
        # GenomeH5 is fork/pickle-safe (lazy file open), so it is usable with
        # DataLoader(num_workers>0). Sequences are fetched as integers here;
        # one-hot encoding (if requested) is applied in __getitem__.
        self._genome = GenomeH5(os.path.expanduser(genome), onehot=False)

        # pandas is an optional dependency; import lazily so it is only required
        # when a VexSeqData instance is actually constructed (not on module import).
        import pandas as pd

        frames = []
        if split in ("all", "train"):
            tr = pd.read_csv(train_csv)
            tr = tr[["ID", "seqnames", "start", "end", "strand",
                     "hg19_variant_position", "reference", "variant",
                     "HepG2_ref_psi", "HepG2_delta_psi"]].copy()
            tr["split"] = "train"
            frames.append(tr)
        if split in ("all", "test"):
            te = pd.read_csv(test_csv)
            truth = pd.read_csv(test_truth_tsv, sep="\t")[["ID", "HepG2_delta_psi"]]
            te = te.merge(truth, on="ID", how="left")
            n_missing = te["HepG2_delta_psi"].isna().sum()
            assert n_missing == 0, f"{n_missing} test variants missing truth delta-psi"
            te = te[["ID", "seqnames", "start", "end", "strand",
                     "hg19_variant_position", "reference", "variant",
                     "HepG2_ref_psi", "HepG2_delta_psi"]].copy()
            te["split"] = "test"
            frames.append(te)
        df = pd.concat(frames, ignore_index=True)

        self.ids = df["ID"].values
        self.splits = df["split"].values
        self.chroms = df["seqnames"].values
        # exon start/end are 1-based inclusive; convert to 0-based closed.
        self.exon_starts = df["start"].values.astype(np.int64) - 1
        self.exon_ends = df["end"].values.astype(np.int64) - 1
        self.strands = df["strand"].values
        # 1-based forward-strand variant position -> 0-based.
        self.positions_0based = df["hg19_variant_position"].values.astype(np.int64) - 1
        # ref/alt are forward-strand VCF-style alleles; keep as strings (indels).
        self.ref = np.asarray([str(a).upper() for a in df["reference"].values])
        self.alt = np.asarray([str(a).upper() for a in df["variant"].values])
        # PSI readouts are raw percentages (0-100); dpsi can be negative.
        self.ref_psi = df["HepG2_ref_psi"].values.astype(np.float32)
        self.dpsi = df["HepG2_delta_psi"].values.astype(np.float32)
        self.alt_psi = self.ref_psi + self.dpsi
        # VexSeq ships no loss-of-function call and its PSI is on a different
        # (raw-percentage) scale than MFASS, so deriving one from a dpsi cutoff
        # would not be comparable. Emit the sentinel -1 ("unknown"), matching the
        # OpenSplice convention, to keep the harmonized schema populated.
        self.significant = np.full(len(self.chroms), -1, dtype=np.int8)

    def __len__(self) -> int:
        return len(self.chroms)

    def __getitem__(self, index: int) -> Tuple:
        r"""Fetch the reference/alternative window and readouts for one variant.

        The reference and alternative sequences are both length ``L = window +
        2 * flanking``. The alternative is built on the plus strand
        (5'-anchored: reference allele replaced by the alt allele, then the
        array truncated on the 3' side for insertions or extended with
        downstream genomic bases for deletions to keep length ``L``), and only
        then reverse-complemented for ``-`` strand genes -- this avoids
        per-allele indel reverse-complement bookkeeping.

        Parameters
        ----------
        index : int
            0-based sample index (``0 <= index < len(self)``).

        Returns
        -------
        tuple
            The 9-element tuple described in the class docstring::

                seq_ref, seq_alt, pos, exon_start, exon_end,
                ref_psi, alt_psi, dpsi, index
        """
        chrom = self.chroms[index]
        vpos = int(self.positions_0based[index])
        strand = self.strands[index]
        exon_start = int(self.exon_starts[index])
        exon_end = int(self.exon_ends[index])
        ref = self.ref[index]
        alt = self.alt[index]
        ref_psi, alt_psi, dpsi = self.ref_psi[index], self.alt_psi[index], self.dpsi[index]

        L = self.seq_len
        fl = self.flanking
        mid = (exon_start + exon_end) // 2
        left = mid - L // 2
        right = left + L
        start, end = left + fl, right - fl
        assert end - start == self.window, \
            f"check the {index}-th sample, {end} - {start} != {self.window}"

        seq_ref = self._genome.fetch(chrom, left, right).astype(np.int64)
        ref_enc = _encode(ref)
        alt_enc = _encode(alt)
        len_ref = len(ref_enc)

        local = vpos - left  # 0-based index of the first reference base (plus strand)
        assert 0 <= local and local + len_ref <= L, \
            f"variant {self.ids[index]} falls outside the fetched window; enlarge window/flanking"
        assert np.array_equal(seq_ref[local:local + len_ref], ref_enc), \
            f"check the {index}-th sample ({self.ids[index]}): ref allele mismatch on + strand"

        # Build the plus-strand alt allele, keeping the total length == L.
        alt_full = np.concatenate([seq_ref[:local], alt_enc, seq_ref[local + len_ref:]])
        if len(alt_full) > L:            # insertion: truncate on the 3' side
            alt_full = alt_full[:L]
        elif len(alt_full) < L:          # deletion: pad with downstream genomic bases
            deficit = L - len(alt_full)
            extra = self._genome.fetch(chrom, right, right + deficit).astype(np.int64)
            alt_full = np.concatenate([alt_full, extra])

        # window-frame offsets (subtract left + flanking), plus-strand frame.
        exon_start -= (left + fl)
        exon_end -= (left + fl)
        pos = vpos - (left + fl)  # anchor = first reference base (forward frame)

        # Deletion bookkeeping. The alt is 5'-anchored, so the ``del_len`` deleted
        # bases begin ``len_alt`` bases past the anchor. ``del_pos`` is the
        # reference-frame index of the first deleted base where zeros are inserted
        # to realign the alt track (see :func:`..._variant_align.realign_deletion_scores`).
        len_alt = len(alt_enc)
        del_len = max(0, len_ref - len_alt)
        d0_fwd = pos + len_alt  # first deleted base, forward window frame

        if strand == '-':
            seq_ref = reverse_complement(seq_ref)
            alt_full = reverse_complement(alt_full)
            exon_start, exon_end = self.window - 1 - exon_end, self.window - 1 - exon_start
            # window-1-pos lands on the LAST base of the (RC'd) ref block; step
            # back by len_ref-1 to the block start (== MFASS's formula for SNVs).
            pos = self.window - 1 - pos - (len_ref - 1)
            # reflect the forward deleted interval [d0_fwd, d0_fwd+del_len-1];
            # its 5'-most base in the RC frame is window-1-(d0_fwd+del_len-1).
            del_pos = self.window - 1 - (d0_fwd + del_len - 1) if del_len > 0 else pos
        else:
            del_pos = d0_fwd if del_len > 0 else pos

        # A site is "deleted" iff it falls in the inserted-zero interval — exactly
        # the condition under which the realigned alt score at that site reads 0.
        if del_len > 0:
            acc_deleted = bool(del_pos <= exon_start < del_pos + del_len)
            don_deleted = bool(del_pos <= exon_end < del_pos + del_len)
        else:
            acc_deleted = don_deleted = False

        seq_alt = alt_full
        significant = int(self.significant[index])

        if self.onehot:
            # channel-first (4, L) for nn.Conv1d; drop the .T for (L, 4)
            seq_ref = ONEHOT_NP[seq_ref].T.astype(np.float32)
            seq_alt = ONEHOT_NP[seq_alt].T.astype(np.float32)

        if self.output_dict:
            return {
                "seq_ref": seq_ref, "seq_alt": seq_alt, "pos": pos,
                "acceptor": exon_start, "donor": exon_end,
                "del_pos": del_pos, "del_len": del_len,
                "acc_deleted": acc_deleted, "don_deleted": don_deleted,
                "ref_psi": ref_psi, "alt_psi": alt_psi, "dpsi": dpsi,
                "significant": significant, "index": index,
                "chrom": chrom, "strand": strand, "start": start, "end": end,
                "variant_id": self.ids[index],
                "ref": ref, "alt": alt,
            }
        return (seq_ref, seq_alt, pos, exon_start, exon_end,
                del_pos, del_len, acc_deleted, don_deleted,
                ref_psi, alt_psi, dpsi, significant, index)

    def get_predictions(
            self,
            model: "nn.Module",
            seq_ref: "torch.Tensor",
            seq_alt: "torch.Tensor",
            exon_start: "torch.Tensor",
            exon_end: "torch.Tensor",
            del_pos: "torch.Tensor | None" = None,
            del_len: "torch.Tensor | None" = None,
            fetch_scores=lambda x: (x[:, 0], x[:, 1]),  # default donor/acceptor scores
        ) -> dict:
        r"""Get donor/acceptor scores at the exon ends for a batch of samples.

        Mirrors :meth:`MfassData.get_predictions`: runs the model on the
        reference and alternative windows and reads the donor score at
        ``exon_end`` and the acceptor score at ``exon_start``.

        For deletions the alt sequence is shorter, so the alt output track is
        **realigned to the reference frame** before the sites are read: this is
        the single-index form of
        the deletion-score realignment helper (see :meth:`_read_alt_realigned`) -- a site that
        falls inside the ``del_len`` deleted bases reads a hard 0 (destroyed),
        and a site downstream of the cut is read from ``alt[site - del_len]``.
        Passing ``del_pos``/``del_len`` is required to score deletions correctly;
        omit them (or pass ``del_len == 0``) for the SNV-only path.
        """
        import torch
        from torch import autocast
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                pred_ref = model(seq_ref)
                pred_alt = model(seq_alt)
                donor_ref, acceptor_ref = fetch_scores(pred_ref)
                donor_alt, acceptor_alt = fetch_scores(pred_alt)
                assert donor_ref.shape[1] == self.window
                bs = torch.arange(pred_ref.shape[0], device=device)
                exon_start = exon_start.to(device=device, dtype=torch.long)
                exon_end = exon_end.to(device=device, dtype=torch.long)
                a_ref = acceptor_ref[bs, exon_start]
                d_ref = donor_ref[bs, exon_end]
                a_alt = self._read_alt_realigned(acceptor_alt, bs, exon_start, del_pos, del_len, device)
                d_alt = self._read_alt_realigned(donor_alt, bs, exon_end, del_pos, del_len, device)
        finally:
            if was_training:
                model.train()
        return {
            "donor_ref": d_ref, "donor_alt": d_alt,
            "acceptor_ref": a_ref, "acceptor_alt": a_alt,
        }

    @staticmethod
    def _read_alt_realigned(track, bs, site, del_pos, del_len, device):
        r"""Read ``track[bs, site]`` in the reference frame, realigning deletions.

        Single-index equivalent of inserting ``del_len`` zeros at ``del_pos``:
        ``site`` in ``[del_pos, del_pos+del_len)`` -> 0 (deleted); ``site >=
        del_pos+del_len`` -> ``track[site-del_len]``; otherwise ``track[site]``.
        """
        import torch
        if del_pos is None or del_len is None:
            return track[bs, site]
        del_pos = del_pos.to(device=device, dtype=torch.long)
        del_len = del_len.to(device=device, dtype=torch.long)
        past = site >= (del_pos + del_len)
        deleted = (site >= del_pos) & (site < del_pos + del_len)
        src = torch.where(past, site - del_len, site).clamp_(0, track.shape[1] - 1)
        val = track[bs, src]
        return torch.where(deleted, torch.zeros_like(val), val)

    def check(self) -> Tuple[defaultdict, defaultdict]:
        r"""Validate every sample and tally donor/acceptor dinucleotides.

        For each variant this asserts that the (strand-adjusted) reference
        allele lands at the anchor ``seq_ref[pos + flanking : pos + flanking +
        len(ref)]``, that for SNVs exactly the anchor base differs between
        ``seq_ref`` and ``seq_alt``, and that ``alt_psi - ref_psi - dpsi ~= 0``.
        Returns the donor and acceptor dinucleotide counts as a sanity check
        (the assayed exons are real, so expect mostly ``GT`` / ``AG``).

        The integer-coded sequences are required for the slicing/allele
        assertions, so ``self.onehot`` is temporarily forced off.
        """
        donor_counts, acceptor_counts = defaultdict(int), defaultdict(int)

        saved_onehot = self.onehot
        self.onehot = False
        try:
            for i in tqdm(range(len(self)), desc="check"):
                (seq_ref, seq_alt, pos, exon_start, exon_end,
                 _del_pos, _del_len, _acc_del, _don_del,
                 ref_psi, alt_psi, dpsi, _sig, index) = self[i]
                ref_enc = _encode(self.ref[i])
                alt_enc = _encode(self.alt[i])
                len_ref = len(ref_enc)
                # strand-adjusted expected reference allele in the returned frame
                exp_ref = ref_enc if self.strands[i] == '+' else reverse_complement(ref_enc)
                block = seq_ref[pos + self.flanking: pos + self.flanking + len_ref]
                assert np.array_equal(block, exp_ref), \
                    f"check the {index}-th sample ({self.ids[i]}): ref allele placement"
                # SNVs: exactly the anchor base differs, holding the alt allele
                if len_ref == 1 and len(alt_enc) == 1:
                    diff = np.flatnonzero(seq_ref != seq_alt)
                    assert diff.tolist() == [pos + self.flanking], \
                        f"check the {index}-th sample ({self.ids[i]}): SNV should differ at one base"
                    exp_alt = alt_enc if self.strands[i] == '+' else reverse_complement(alt_enc)
                    assert seq_alt[pos + self.flanking] == exp_alt[0]
                assert abs(alt_psi - ref_psi - dpsi) < 1e-4, \
                    f"check the {index}-th sample, {alt_psi} - {ref_psi} - {dpsi} != 0"
                d = ''.join(INT2NT[seq_ref[exon_end + self.flanking + 1: exon_end + self.flanking + 3]])
                a = ''.join(INT2NT[seq_ref[exon_start + self.flanking - 2: exon_start + self.flanking]])
                donor_counts[d] += 1
                acceptor_counts[a] += 1
        finally:
            self.onehot = saved_onehot

        return (donor_counts, acceptor_counts)
