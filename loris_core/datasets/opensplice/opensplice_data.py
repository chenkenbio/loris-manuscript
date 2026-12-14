#!/usr/bin/env python3
"""OpenSplice saturation-mutagenesis splicing variant dataset.

OpenSplice (Sanger HGI; ENA PRJEB111846) is a saturation-mutagenesis *minigene*
assay of exon inclusion. Each assayed exon (plus short flanks) is cloned into a
splicing reporter, mutagenised, and read out as percent-spliced-in (PSI). Unlike
MFASS, the assay therefore ships its own sequence per variant (``nt_seq``), so we
use that directly instead of fetching a genomic window.

This module exposes the assay as a :class:`torch.utils.data.Dataset` returning the
reference (wild-type) and variant minigene sequences together with the measured
splicing readouts. The current implementation supports **SNV mode**
(``snp_only=True``): only single-nucleotide substitutions (``mut_type == "sub"``),
for which the wild-type and variant sequences are length-aligned and the variant
position is well-defined. Deletions (``mut_type`` ``wt``/``∆1nt``/``∆3nt``/...) are
not yet supported.

Author: Ken Chen (https://github.com/chenkenbio)
"""

from __future__ import annotations

import os
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from typing import Tuple

try:
    from torch.utils.data import Dataset
except ImportError:  # torch is an optional dependency; keep `import loris_core.datasets` light
    Dataset = object  # type: ignore

from loris_core.datasets._encoding import ONEHOT_NP


NT2INT = {
    'N': 0,
    'A': 1,
    'C': 2,
    'G': 3,
    'T': 4,
}
INT2NT = np.asarray(['N', 'A', 'C', 'G', 'T'])

# ASCII -> integer lookup so sequences can be encoded with a single fancy-index
# (np.frombuffer(seq) -> _ASCII2INT). Unknown bytes map to 0 (== 'N').
_ASCII2INT = np.zeros(256, dtype=np.int64)
for _nt, _i in NT2INT.items():
    _ASCII2INT[ord(_nt)] = _i
    _ASCII2INT[ord(_nt.lower())] = _i
# The assay reports alleles in RNA (U); nt_seq itself is DNA (T). Treat U as T.
_ASCII2INT[ord('U')] = NT2INT['T']
_ASCII2INT[ord('u')] = NT2INT['T']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OPENSPLICE_DIR = os.path.expanduser("~/datasets/OpenSplice")
# Supplementary Table 4: full experimental PSI table (the ground-truth labels).
PSI_TABLE = os.path.join(OPENSPLICE_DIR, "Supplementary_Table_4.tsv")
# Supplementary Table 12: curated subset with competing-model prediction scores.
PRED_TABLE = os.path.join(OPENSPLICE_DIR, "Supplementary_Table_12.tsv")

# Raw Table-12 prediction columns -> short, decoupled names exposed to callers.
PREDICTION_COLUMNS = {
    "spliceai_minigene__spliceai_minigene_delta_mean": "spliceai_minigene",
    "spliceai_genome__spliceai_genome_delta_mean": "spliceai_genome",
    "pangolin_minigene__pangolin_minigene_mean_delta_signed": "pangolin_minigene",
    "pangolin_genome__pangolin_genome_mean_delta_signed": "pangolin_genome",
    "splicetransformer_minigene__splice_transformer_minigene_delta_mean": "splicetransformer_minigene",
    "splicetransformer_genome__splice_transformer_genomic_delta_mean": "splicetransformer_genome",
    "alphagenome_genome__mean_delta_splice": "alphagenome_genome",
    "alphagenome_minigene__alphagenome_minigene_delta_mean": "alphagenome_minigene",
}


def _encode(seq: str, seq_len: int) -> np.ndarray:
    r"""Encode a DNA string to an int64 array of fixed length ``seq_len``.

    ``N/A/C/G/T`` map to ``0/1/2/3/4`` (``U`` is treated as ``T``). Sequences are
    left-aligned: shorter ones are right-padded with ``0`` (``N``) and longer ones
    are truncated from the 3' end.
    """
    arr = _ASCII2INT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    out = np.zeros(seq_len, dtype=np.int64)
    n = min(arr.shape[0], seq_len)
    out[:n] = arr[:n]
    return out


class OpenSpliceData(Dataset):
    r"""OpenSplice minigene splicing-variant dataset (SNV mode).

    Each item is a wild-type / variant pair of minigene sequences for one exonic
    or intronic single-nucleotide substitution, together with the measured PSI
    readouts. Sequences come straight from the assay (``nt_seq``); the wild-type
    mate is the exon's ``wt`` minigene sequence, which is length-aligned to the
    variant for substitutions.

    Parameters
    ----------
    seq_len : int, default=250
        Sequences are encoded to this fixed length (left-aligned: right-padded
        with ``N``, 3'-truncated if longer). The default covers the longest SNV
        ``nt_seq`` (250 bp), so no truncation occurs by default.
    onehot : bool, default=False
        If ``True``, sequences are returned one-hot encoded as channel-first
        float32 arrays of shape ``(4, seq_len)`` (ready for
        :class:`torch.nn.Conv1d`). If ``False``, integer arrays of shape
        ``(seq_len,)`` with dtype int64 (``N/A/C/G/T = 0/1/2/3/4``; ready for
        :class:`torch.nn.Embedding`).
    snp_only : bool, default=True
        Keep only single-nucleotide substitutions (``mut_type == "sub"``). The
        non-SNV (deletion) path is not implemented; ``snp_only=False`` raises.
    fetch_predictions : bool, default=False
        If ``True``, attach competing-model prediction scores from
        Supplementary Table 12 (left-joined on ``variant_id``; ``NaN`` where a
        variant is absent from Table 12). See :attr:`prediction_names`.
    drop_na : bool, default=True
        Drop variants whose measured ``psi``/``delta_psi`` is missing.
    psi_file : str, default=PSI_TABLE
        Path to Supplementary Table 4 (the PSI table). ``~`` is expanded.
    pred_file : str, default=PRED_TABLE
        Path to Supplementary Table 12 (used only when ``fetch_predictions``).
    output_dict : bool, default=False
        If ``True``, ``__getitem__`` returns a dict with extra metadata.

    Attributes
    ----------
    prediction_names : list[str] or None
        Order of the prediction columns in the returned vector when
        ``fetch_predictions=True`` (otherwise ``None``).
    chroms, positions, ref_alleles, alt_alleles, strands : np.ndarray
        Per-variant genomic coordinates (GRCh38): chromosome, 1-based ``POS``,
        and ``REF``/``ALT`` alleles on the genomic ``+`` strand. ``strands``
        ('+'/'-') is the transcript strand (the strand ``nt_seq`` is on),
        derived from the sense ``wt`` allele vs the genomic ``REF``. These are
        also returned (as ``chrom``/``position``/``ref``/``alt``/``strand``)
        when ``output_dict=True``.

    Notes
    -----
    Returned tuple (8 elements) from ``__getitem__``::

        seq_ref, seq_alt, pos, wt_psi, psi, dpsi, significant, index

    where ``pos`` is the 0-based variant offset into the returned sequence. When
    ``fetch_predictions=True`` a 9th element ``predictions`` (float32, shape
    ``(len(prediction_names),)``) is appended.
    """

    def __init__(
            self,
            seq_len: int = 250,
            onehot: bool = False,
            snp_only: bool = True,
            fetch_predictions: bool = False,
            drop_na: bool = True,
            psi_file: str = PSI_TABLE,
            pred_file: str = PRED_TABLE,
            output_dict: bool = False,
            **kwargs):
        super().__init__()
        if not snp_only:
            raise NotImplementedError(
                "Only SNV mode (snp_only=True) is currently supported; deletion "
                "variants are not yet handled."
            )

        self.seq_len = seq_len
        self.onehot = onehot
        self.snp_only = snp_only
        self.output_dict = output_dict
        self.prediction_names = None

        # polars handles the 454 MB TSV efficiently; read everything as str
        # (infer_schema_length=0) so the '∆'/empty fields never trip type
        # inference, then cast the numeric columns explicitly.
        import polars as pl

        cols = ["CHROM", "POS", "REF", "ALT",
                "exon_id", "variant_id", "nt_seq", "start", "wt", "mut",
                "mut_type", "region", "wt_psi", "psi", "delta_psi", "se_psi",
                "padj", "significant"]
        df = pl.read_csv(os.path.expanduser(psi_file), separator="\t",
                         columns=cols, infer_schema_length=0)

        # exon_id -> wild-type minigene sequence (one per exon).
        wt = df.filter(pl.col("mut_type") == "wt").select(["exon_id", "nt_seq"]).unique()
        wt_map = dict(zip(wt["exon_id"].to_list(), wt["nt_seq"].to_list()))

        sub = df.filter(pl.col("mut_type") == "sub")
        # numeric casts (empty strings -> null -> NaN for floats)
        sub = sub.with_columns([
            pl.col("start").cast(pl.Int64),
            pl.col("POS").cast(pl.Int64, strict=False),
            pl.col("wt_psi").cast(pl.Float32, strict=False),
            pl.col("psi").cast(pl.Float32, strict=False),
            pl.col("delta_psi").cast(pl.Float32, strict=False),
            pl.col("se_psi").cast(pl.Float32, strict=False),
            pl.col("padj").cast(pl.Float32, strict=False),
        ])
        if drop_na:
            sub = sub.filter(pl.col("psi").is_not_null() & pl.col("delta_psi").is_not_null())

        self.variant_ids = sub["variant_id"].to_numpy()
        self.exon_ids = sub["exon_id"].to_numpy()
        self.regions = sub["region"].to_numpy()
        self.alt_seqs = sub["nt_seq"].to_list()
        self.ref_seqs = [wt_map[e] for e in self.exon_ids]
        # 1-based assay position -> 0-based offset into the sequence
        self.positions_0based = (sub["start"].to_numpy() - 1).astype(np.int64)
        # alleles encoded to ints (U treated as T) for the placement assertion
        wt_list = sub["wt"].to_list()
        self.wt_int = np.asarray([_ASCII2INT[ord(b[0])] for b in wt_list])
        self.mut_int = np.asarray([_ASCII2INT[ord(b[0])] for b in sub["mut"].to_list()])

        # genomic coordinates (GRCh38, 1-based POS; REF/ALT on the + strand).
        # The transcript strand is derived from the sense `wt` allele vs the
        # genomic `REF`: equal -> '+', complementary -> '-'. nt_seq is on this
        # (sense) strand. Validated allele-for-allele against GRCh38.
        self.chroms = sub["CHROM"].to_numpy()
        self.positions = sub["POS"].to_numpy()             # 1-based genomic
        self.ref_alleles = sub["REF"].to_numpy()           # genomic + strand
        self.alt_alleles = sub["ALT"].to_numpy()           # genomic + strand
        _comp = {"A": "T", "C": "G", "G": "C", "T": "A", "U": "A", "N": "N"}
        ref_list = sub["REF"].to_list()
        self.strands = np.asarray([
            "+" if w.replace("U", "T") == r else
            ("-" if _comp.get(w.replace("U", "T")[0], "?") == r else "?")
            for w, r in zip(wt_list, ref_list)
        ])

        self.wt_psi = sub["wt_psi"].to_numpy()
        self.psi = sub["psi"].to_numpy()
        self.dpsi = sub["delta_psi"].to_numpy()
        self.se_psi = sub["se_psi"].to_numpy()
        self.padj = sub["padj"].to_numpy()
        # significant: "yes"/"no" -> 1/0 (anything else -> -1)
        self.significant = np.asarray(
            [1 if s == "yes" else (0 if s == "no" else -1) for s in sub["significant"].to_list()],
            dtype=np.int8,
        )

        if fetch_predictions:
            self._load_predictions(os.path.expanduser(pred_file))

    def _load_predictions(self, pred_file: str) -> None:
        r"""Left-join Table-12 prediction columns onto the cached variants."""
        import polars as pl
        raw = list(PREDICTION_COLUMNS.keys())
        names = list(PREDICTION_COLUMNS.values())
        pred = pl.read_csv(pred_file, separator="\t",
                           columns=["variant_id"] + raw, infer_schema_length=0)
        pred = pred.with_columns([pl.col(c).cast(pl.Float32, strict=False) for c in raw])
        pred_map = {vid: row for vid, *row in zip(
            pred["variant_id"].to_list(), *[pred[c].to_list() for c in raw])}
        nan_row = [np.nan] * len(raw)
        self.predictions = np.asarray(
            [pred_map.get(vid, nan_row) for vid in self.variant_ids], dtype=np.float32)
        self.prediction_names = names

    def __len__(self) -> int:
        return len(self.variant_ids)

    def __getitem__(self, index: int) -> Tuple:
        r"""Fetch the wild-type/variant sequences and readouts for one SNV.

        Parameters
        ----------
        index : int
            0-based sample index (``0 <= index < len(self)``).

        Returns
        -------
        tuple
            ``seq_ref, seq_alt, pos, wt_psi, psi, dpsi, significant, index``
            (plus ``predictions`` when ``fetch_predictions=True``). ``seq_ref``/
            ``seq_alt`` are channel-first one-hot float32 arrays of shape
            ``(4, seq_len)`` when ``self.onehot`` else integer arrays of shape
            ``(seq_len,)``. ``pos`` is the 0-based variant offset.
        """
        pos = int(self.positions_0based[index])
        seq_ref = _encode(self.ref_seqs[index], self.seq_len)
        seq_alt = _encode(self.alt_seqs[index], self.seq_len)

        assert pos < self.seq_len, \
            f"variant pos {pos} >= seq_len {self.seq_len} for sample {index}"
        assert seq_ref[pos] == self.wt_int[index], \
            f"check sample {index}: ref[{pos}]={seq_ref[pos]} != wt={self.wt_int[index]}"
        assert seq_alt[pos] == self.mut_int[index], \
            f"check sample {index}: alt[{pos}]={seq_alt[pos]} != mut={self.mut_int[index]}"

        wt_psi = self.wt_psi[index]
        psi = self.psi[index]
        dpsi = self.dpsi[index]
        significant = int(self.significant[index])

        if self.onehot:
            # channel-first (4, seq_len) for nn.Conv1d; drop the .T for (seq_len, 4)
            seq_ref = ONEHOT_NP[seq_ref].T.astype(np.float32)
            seq_alt = ONEHOT_NP[seq_alt].T.astype(np.float32)

        if self.output_dict:
            out = {
                "seq_ref": seq_ref, "seq_alt": seq_alt, "pos": pos,
                "wt_psi": wt_psi, "psi": psi, "dpsi": dpsi,
                "significant": significant, "index": index,
                "variant_id": self.variant_ids[index],
                "exon_id": self.exon_ids[index], "region": self.regions[index],
                "padj": self.padj[index],
                # genomic coordinates (GRCh38, 1-based POS; REF/ALT on + strand)
                "chrom": self.chroms[index], "position": self.positions[index],
                "ref": self.ref_alleles[index], "alt": self.alt_alleles[index],
                "strand": self.strands[index],
            }
            if self.prediction_names is not None:
                out["predictions"] = self.predictions[index]
            return out

        if self.prediction_names is not None:
            return (seq_ref, seq_alt, pos, wt_psi, psi, dpsi, significant, index,
                    self.predictions[index])
        return seq_ref, seq_alt, pos, wt_psi, psi, dpsi, significant, index

    def check(self) -> Tuple[defaultdict, defaultdict]:
        r"""Validate every sample and tally region / significance counts.

        Asserts the wild-type/variant alleles land at ``pos`` and that
        ``psi - wt_psi == dpsi`` (within tolerance). Returns ``(region_counts,
        significant_counts)`` as a sanity summary. ``self.onehot`` is temporarily
        forced off so the integer-coded assertions hold.
        """
        region_counts, significant_counts = defaultdict(int), defaultdict(int)
        saved_onehot = self.onehot
        self.onehot = False
        try:
            for i in tqdm(range(len(self)), desc="check"):
                seq_ref, seq_alt, pos, wt_psi, psi, dpsi, significant, index = self[i][:8]
                assert seq_ref[pos] == self.wt_int[i]
                assert seq_alt[pos] == self.mut_int[i]
                if not (np.isnan(psi) or np.isnan(wt_psi) or np.isnan(dpsi)):
                    assert abs(psi - wt_psi - dpsi) < 1e-2, \
                        f"sample {index}: {psi} - {wt_psi} - {dpsi} != 0"
                region_counts[self.regions[i]] += 1
                significant_counts[significant] += 1
        finally:
            self.onehot = saved_onehot
        return (region_counts, significant_counts)
