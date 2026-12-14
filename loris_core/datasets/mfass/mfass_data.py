#!/usr/bin/env python3
"""MFASS splicing variant dataset.

MFASS (Multiplexed Functional Assay of Splicing using Sort-seq; Cheung et al.,
2019) is a benchmark of ~27.7k single-nucleotide exonic/intronic variants scored
for their effect on exon inclusion (delta-psi). This module exposes the assay as a
``torch.utils.data.Dataset`` that returns the reference/alternative genomic context
around each variant.

Author: Ken Chen (https://github.com/chenkenbio)
"""

from __future__ import annotations

import os
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from typing import Tuple, TYPE_CHECKING, Callable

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
from loris_core.datasets._encoding import reverse_complement, RC_ONEHOT


NT2INT = {
    'N': 0,
    'A': 1,
    'C': 2,
    'G': 3,
    'T': 4,
}
INT2NT = np.asarray(['N', 'A', 'C', 'G', 'T'])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MFASS_FILE = str(DATA_ROOT / "mfass" / "MFASS_mmsplice.tsv")
# The TSV primary coordinates (start/end/snp_position) are hg19/GRCh37.
GENOME_HG19_H5 = "~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"


r"""
         ||        ||
012345678901234567890123456789

The two-pipe markers above are kept from the original biock2 source as a reminder
of the window layout: the central exon (between the donor/acceptor sites) sits in
the middle of the fetched ``seq_len`` window.
"""


class MfassData(Dataset):
    r"""MFASS exon-skipping variant dataset.

    Each item is a fixed-length genomic window centred on the assayed exon, in both
    its reference and single-nucleotide-variant (alternative) forms, together with
    the variant position and the measured splicing readouts.

    Parameters
    ----------
    onehot : bool, default=False
        If ``True``, sequences are returned one-hot encoded as channel-first
        float32 arrays of shape ``(4, seq_len)`` (ready for :class:`torch.nn.Conv1d`).
        If ``False``, sequences are returned as integer arrays of shape
        ``(seq_len,)`` with dtype int64 (``N/A/C/G/T = 0/1/2/3/4``; ready for
        :class:`torch.nn.Embedding`).
    mfass_file : str, default=MFASS_FILE
        Path to the MFASS TSV table shipped with the package.
    genome : str, default=GENOME_HG19_H5
        Path to the GRCh37/hg19 genome HDF5 file (see :class:`GenomeH5`). ``~`` is
        expanded. The TSV coordinates are hg19, so this must be a GRCh37 genome.
    seq_len : int, default=600
        Length of the genomic window fetched around each exon.

    Notes
    -----
    Returned tuple (14 elements) from ``__getitem__`` -- the harmonized schema
    shared with :class:`loris_core.datasets.vexseq.vexseq_data.VexSeqData`::

        seq_ref, seq_alt, pos, acceptor, donor,
        del_pos, del_len, acc_deleted, don_deleted,
        ref_psi, alt_psi, dpsi, significant, index

    where ``pos``, ``acceptor`` (exon 5' end) and ``donor`` (exon 3' end) are
    0-based offsets into the returned window (already strand-corrected, so the
    window is always 5'->3'). MFASS is single-nucleotide only, so every row has
    ``del_len == 0`` and ``acc_deleted == don_deleted == False`` (``del_pos ==
    pos``). ``significant`` is the MFASS ``strong_lof`` flag.
    """

    def __init__(
            self,
            window: int, 
            flanking: int,
            # seq_len: int=None, # deprecated, use window and flanking instead, just for backward compatibility
            onehot: bool = False,
            mfass_file: str = MFASS_FILE,
            genome: str = GENOME_HG19_H5,
            output_dict: bool = False,
            **kwargs):
        super().__init__()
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
        # when a MfassData instance is actually constructed (not on module import).
        import pandas as pd

        df = pd.read_csv(mfass_file, delimiter='\t')
        self.chroms = df['chr'].values
        self.variant_ids = df['id'].values
        # to 0-based, closed exon coordinates
        self.exon_starts = df['start'].values + df['intron1_len'].values - 1
        self.exon_ends = self.exon_starts + df['exon_len'].values - 1
        self.strands = df['strand'].values
        # convert 1-based SNP position to 0-based
        self.positions_0based = df["snp_position"].values.astype(np.int32) - 1
        # forward-strand allele letters (metadata); int codes drive the placement checks
        self.ref_allele = np.asarray([str(n) for n in df["ref_allele"].values])
        self.alt_allele = np.asarray([str(n) for n in df["alt_allele"].values])
        self.ref = np.asarray([NT2INT[n] for n in df["ref_allele"].values])
        self.alt = np.asarray([NT2INT[n] for n in df["alt_allele"].values])
        self.ref_psi = df["nat_v2_index"].values.astype(np.float32)
        self.alt_psi = df["v2_index"].values.astype(np.float32)
        self.dpsi = df["v2_dpsi"].values.astype(np.float32)
        self.significant = df["strong_lof"].values.astype(np.int8)
        assert np.abs(self.alt_psi - self.ref_psi - self.dpsi).max() < 1e-5, "check the dpsi"

    def __len__(self) -> int:
        return len(self.chroms)

    def __getitem__(self, index: int) -> Tuple:
        r"""Fetch the reference/alternative window and readouts for one variant.

        Parameters
        ----------
        index : int
            0-based sample index (``0 <= index < len(self)``).

        Returns
        -------
        tuple
            The 14-element harmonized tuple described in the class docstring::

                seq_ref, seq_alt, pos, acceptor, donor,
                del_pos, del_len, acc_deleted, don_deleted,
                ref_psi, alt_psi, dpsi, significant, index

            ``seq_ref``/``seq_alt`` are channel-first one-hot float32 arrays of
            shape ``(4, seq_len)`` when ``self.onehot`` is ``True``, otherwise
            integer arrays of shape ``(seq_len,)`` (dtype int64; ``N/A/C/G/T =
            0/1/2/3/4``). All coordinate offsets (``pos``, ``acceptor``,
            ``donor``) are relative to the returned window and strand-corrected
            (always 5'->3').
        """
        chrom = self.chroms[index]
        pos = int(self.positions_0based[index])
        strand = self.strands[index]
        exon_start = int(self.exon_starts[index])
        exon_end = int(self.exon_ends[index])
        ref, alt = int(self.ref[index]), int(self.alt[index])
        ref_psi, alt_psi, dpsi = self.ref_psi[index], self.alt_psi[index], self.dpsi[index]

        mid = (exon_start + exon_end) // 2
        left = mid - self.seq_len // 2
        right = left + self.seq_len
        start, end = left + self.flanking, right - self.flanking
        assert end - start == self.window, f"check the {index}-th sample, {end} - {start} != {self.window}"

        seq_ref = self._genome.fetch(chrom, left, right).astype(np.int64)

        # shift exon/variant coordinates into the window frame
        exon_start -= (left + self.flanking)
        exon_end -= (left + self.flanking)
        pos -= (left + self.flanking)

        assert seq_ref[pos + self.flanking] == ref, f"check the {index}-th sample, {seq_ref[pos + self.flanking]} != {ref}"

        if strand == '-':
            seq_ref = reverse_complement(seq_ref)
            ref = RC_ONEHOT[ref]
            alt = RC_ONEHOT[alt]
            exon_start, exon_end = self.window - 1 - exon_end, self.window - 1 - exon_start
            pos = self.window - 1 - pos
            assert seq_ref[pos + self.flanking] == ref, f"check the {index}-th sample, {seq_ref[pos + self.flanking]} != {ref}"

        seq_alt = seq_ref.copy()
        seq_alt[pos + self.flanking] = alt

        significant = int(self.significant[index])

        if self.onehot:
            # channel-first (4, seq_len) for nn.Conv1d; drop the .T for (seq_len, 4)
            seq_ref = ONEHOT_NP[seq_ref].T.astype(np.float32)
            seq_alt = ONEHOT_NP[seq_alt].T.astype(np.float32)

        # harmonized schema (shared with VexSeqData). MFASS is SNV-only, so
        # del_len == 0 (no deletion), acc_deleted == don_deleted == False, and the
        # acceptor/donor sites are the exon 5'/3' ends in the window frame.
        if self.output_dict:
            return {
                "seq_ref": seq_ref, "seq_alt": seq_alt, "pos": pos,
                "acceptor": exon_start, "donor": exon_end,
                "del_pos": pos, "del_len": 0,
                "acc_deleted": False, "don_deleted": False,
                "ref_psi": ref_psi, "alt_psi": alt_psi, "dpsi": dpsi,
                "significant": significant, "index": index,
                "chrom": chrom, "strand": strand, "start": start, "end": end,
                "variant_id": self.variant_ids[index],
                "ref": self.ref_allele[index], "alt": self.alt_allele[index],
            }
        return (seq_ref, seq_alt, pos, exon_start, exon_end,
                pos, 0, False, False,
                ref_psi, alt_psi, dpsi, significant, index)
    
    def get_predictions(
            self, 
            model: nn.Module, 
            seq_ref: torch.Tensor, 
            seq_alt: torch.Tensor, 
            exon_start: torch.Tensor,
            exon_end: torch.Tensor,
            fetch_scores: Callable=lambda x: (x[:, 0], x[:, 1]), # default fetch donor/acceptor scores from model output
        ) -> Tuple:
        r"""
        Get predictions from the model for a batch of samples.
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
                donor_ref, acceptor_ref = fetch_scores(pred_ref) # (bs, window)
                donor_alt, acceptor_alt = fetch_scores(pred_alt)
                assert donor_ref.shape[1] == self.window
                bs = torch.arange(pred_ref.shape[0], device=device)
                exon_start = exon_start.to(device=device, dtype=torch.long)
                exon_end = exon_end.to(device=device, dtype=torch.long)
                a_ref, a_alt = acceptor_ref[bs, exon_start], acceptor_alt[bs, exon_start]
                d_ref, d_alt = donor_ref[bs, exon_end], donor_alt[bs, exon_end]
        finally:
            if was_training:
                model.train()
        return {
            "donor_ref": d_ref, "donor_alt": d_alt,
            "acceptor_ref": a_ref, "acceptor_alt": a_alt,
        }


    def check(self) -> Tuple[defaultdict, defaultdict]:
        r"""Validate every sample and tally donor/acceptor dinucleotides.

        Asserts that the reference/alternative alleles land at ``pos`` (with strand
        handling), that ``alt_psi - ref_psi == dpsi``, and that the ``strong_lof``
        flag is consistent with ``dpsi < -0.5``. Returns the donor and acceptor
        dinucleotide counts as a sanity check (expect mostly ``GT`` / ``AG``).

        The integer-coded sequences are required for the dinucleotide slicing and
        allele assertions, so ``self.onehot`` is temporarily forced off for the
        duration of the scan and restored afterwards.
        """
        donor_counts, acceptor_counts = defaultdict(int), defaultdict(int)

        saved_onehot = self.onehot
        self.onehot = False
        try:
            for i in tqdm(range(len(self)), desc="check"):
                (seq_ref, seq_alt, pos, exon_start, exon_end,
                 _del_pos, _del_len, _acc_del, _don_del,
                 ref_psi, alt_psi, dpsi, lof, index) = self[i]
                d = ''.join(INT2NT[seq_ref[exon_end + self.flanking + 1 : exon_end + self.flanking + 3]])
                a = ''.join(INT2NT[seq_ref[exon_start + self.flanking - 2 : exon_start + self.flanking]])
                if self.strands[i] == '+':
                    assert seq_ref[pos + self.flanking] == self.ref[i], f"check the {index}-th sample, {seq_ref[pos + self.flanking]} != {self.ref[i]}"
                    assert seq_alt[pos + self.flanking] == self.alt[i], f"check the {index}-th sample, {seq_alt[pos + self.flanking]} != {self.alt[i]}"
                else:
                    assert seq_ref[pos + self.flanking] == RC_ONEHOT[self.ref[i]], f"check the {index}-th sample, {seq_ref[pos + self.flanking]} != {self.ref[i]}"
                    assert seq_alt[pos + self.flanking] == RC_ONEHOT[self.alt[i]], f"check the {index}-th sample, {seq_alt[pos + self.flanking]} != {self.alt[i]}"
                assert abs(alt_psi - ref_psi - dpsi) < 1e-5, f"check the {index}-th sample, {alt_psi} - {ref_psi} - {dpsi} != 0"
                if lof == 1:
                    assert dpsi < -0.5
                else:
                    assert dpsi >= -0.5, "{}".format(dpsi)
                donor_counts[d] += 1
                acceptor_counts[a] += 1
        finally:
            self.onehot = saved_onehot

        return (donor_counts, acceptor_counts)
