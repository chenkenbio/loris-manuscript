"""Nucleotide encoding constants shared by the dataset modules.

Copied verbatim from the predecessor project's encoding utilities (``ONEHOT_NP``,
``RC_ONEHOT`` and ``reverse_complement``) so that the datasets carry no external
dependency on it. Kept torch-free: ``reverse_complement`` here only handles the
int-``ndarray`` case the datasets actually use.
"""

import numpy as np

# N/A/C/G/T = 0/1/2/3/4 -> one-hot rows; row 0 (N) is all-zero. Shape (5, 4).
ONEHOT_NP = np.concatenate([
    np.zeros((1, 4), dtype=np.int8),
    np.eye(4, dtype=np.int8),
])

# Reverse-complement lookup on int codes (extended to IUPAC slots 5..14 as in
# the source). For the plain N/A/C/G/T codes: N->N, A<->T, C<->G.
# Convert               0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
RC_ONEHOT = np.asarray([0, 4, 3, 2, 1, 6, 5, 7, 8, 10, 9, 14, 13, 12, 11])


def reverse_complement(seq: np.ndarray) -> np.ndarray:
    """Reverse-complement a 1D int-code array (``N/A/C/G/T = 0/1/2/3/4``).

    The datasets only ever pass integer ``ndarray``s, so unlike the
    original this drops the str / torch.Tensor branches.
    """
    if isinstance(seq, np.ndarray):
        assert seq.ndim == 1, "seq must be 1D array, but got {}D".format(seq.ndim)
        return RC_ONEHOT[seq[::-1]]
    raise TypeError("reverse_complement: expected np.ndarray of int codes")
