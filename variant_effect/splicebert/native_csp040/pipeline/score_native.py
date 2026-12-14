#!/usr/bin/env python3
r"""Score OpenSplice variants with the 5 SpliceBERT-analysis GTEx models, native geometry (csp033).

The shipped ``SpliceBERT.SpliceAI-GTEx.<year>.pt`` models were fine-tuned by
``SpliceBERT-analysis/benchmark_spliceai-gtex/train_splicebert.py`` on **900-nt** inputs
(300 flank + 300 window + 300 flank, wrapped as ``[CLS] seq+5 [SEP]`` = 902 tokens) and
supervised **only on the central 300** (``logits[:, 301:601]``). The v0/v1 OpenSplice
scorer (``../pipeline/score_mpra_variants.py``) used 1024-nt variant-centered windows, so
the splice site often fell outside the fine-tuned read-out. This scorer uses the repo's
own geometry, model class and encoding:

* **Model:** ``splicebert_model.BertForTokenClassification`` (staged in ``models/``),
  ``from_pretrained(SpliceBERT.1024nt, num_labels=3)`` + ``load_state_dict(raw .pt,
  strict=True)``; fp16 autocast + FlashAttention (as in ``test_model()``).
* **Site-centered windows:** one 900-nt window per (variant, site) with the site at seq
  index 450 (token 451, the middle of the read-out 300). ``|dist| <= 220 < 449`` keeps
  the variant inside every window.
* **Ref** windows depend only on the site, so they are computed once per (exon, site).
* **Alt** window = the 900 nt of the *alt haplotype* around the site's alt coordinate
  (SNV substituted / deletion removed in the plus frame, filled with real genome), then
  RC on ``-``. The site stays at 450, so no read-index realignment is needed. A deletion
  covering the site base destroys it: alt prob = 0, forward skipped (same rule as v1).

Score (inclusion-oriented, ``--score-sign inclusion``)::

    score = (donor_alt - donor_ref) + (acceptor_alt - acceptor_ref)

with each prob read as the **max within +-3** of index 450 (same rule as v0/v1/csp001).
``score_exact`` reads index 450 only.

Site coordinates (0-based plus frame; ``dist = variant - site`` in transcript direction,
``p0 = position - 1``): ``site = p0 - dist`` on ``+`` and ``p0 + dist`` on ``-``. These are
the last exon base (donor) and first exon base (acceptor), the same convention as the
SpliceAI-GTEx labels the models were trained on.

csp040 copy of ``csp033.gtex_native_opensplice/pipeline/score_native.py``; scoring logic
unchanged. Additions: ``--member-pattern`` / ``--out-prefix`` (score the csp040 exports
``csp040.<year>.pt`` as well as the GTEx weights), ``--adapter-pattern`` (gate-4 parity
against flank-0 *or* flank-300 loris_core ckpts), ``--table mfass`` (MFASS: ``id`` ->
variant_id, ``pos_hg38`` -> position, ``ensembl_id`` -> exon_id, all ``sub``, no deleted
flags) and a donor-GT / acceptor-AG motif gate in the CPU checks.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("score_native")

EXP_DIR = Path(__file__).resolve().parent.parent
YEARS = (2020, 2021, 2022, 2023, 2024)

FLANK = 300                    # train_splicebert.py: window_size=300, flanking_size=300
SEQ_LEN = 3 * FLANK            # 900 nt  (+ CLS/SEP = 902 tokens)
CENTER = SEQ_LEN // 2          # 450: site index; token 451 = middle of logits[:, 301:601]
HALFWIDTH = 0                  # release copy: exact site only (score == score_exact)
SEG_MARGIN = 512               # genome cached per exon: [min site - 512, max site + 512)
DONOR, ACCEPTOR = 1, 2         # class channels {0: none, 1: donor, 2: acceptor}
CLS_ID, SEP_ID, TOKEN_OFFSET = 2, 3, 5   # dna-10 vocab: N/A/C/G/T codes 0..4 -> ids 5..9

_BASE2CODE = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}   # GenomeH5 integer codes
_RC = np.asarray([0, 4, 3, 2, 1], dtype=np.int8)


def encode(allele: str) -> np.ndarray:
    """Encode an allele string into int codes (N/A/C/G/T = 0..4).

    Parameters
    ----------
    allele : str
        DNA allele (case-insensitive).

    Returns
    -------
    numpy.ndarray
        ``int8`` codes, length ``len(allele)``.
    """
    return np.asarray([_BASE2CODE[b] for b in allele.upper()], dtype=np.int8)


def plus_left(strand: str) -> int:
    """Bases left of the site in the plus-frame window, so the site lands at 450 after RC.

    Parameters
    ----------
    strand : str
        ``"+"`` or ``"-"``.

    Returns
    -------
    int
        450 on ``+``; 449 on ``-`` (RC maps plus index ``i`` to ``899 - i``).
    """
    return CENTER if strand == "+" else SEQ_LEN - 1 - CENTER


def orient(codes: np.ndarray, strand: str) -> np.ndarray:
    """Strand-orient a plus-frame code array (reverse complement on ``-``).

    Parameters
    ----------
    codes : numpy.ndarray
        Plus-frame int codes.
    strand : str
        ``"+"`` or ``"-"``.

    Returns
    -------
    numpy.ndarray
        Transcript-oriented codes.
    """
    return codes if strand == "+" else _RC[codes[::-1]]


def ref_window(seg: np.ndarray, seg_start: int, site: int, strand: str) -> np.ndarray:
    """Build the strand-oriented 900-nt reference window with the site at index 450.

    Parameters
    ----------
    seg : numpy.ndarray
        Plus-frame genome codes starting at ``seg_start``.
    seg_start : int
        0-based genome coordinate of ``seg[0]``.
    site : int
        0-based site coordinate.
    strand : str
        ``"+"`` or ``"-"``.

    Returns
    -------
    numpy.ndarray
        ``(900,)`` int codes.
    """
    ws = site - plus_left(strand) - seg_start
    assert 0 <= ws and ws + SEQ_LEN <= seg.shape[0], "window outside cached segment"
    return orient(seg[ws:ws + SEQ_LEN], strand)


def alt_site(site: int, p0: int, len_ref: int, len_alt: int) -> int | None:
    """Map a ref-frame site coordinate onto the alt haplotype (``None`` if deleted).

    The alt haplotype is ``genome[:p0] + alt + genome[p0 + len_ref:]``. The variant
    block is replaced as a whole, so only positions past it shift (by ``len_ref -
    len_alt``). A site inside the replaced block but beyond the alt allele is deleted.

    Parameters
    ----------
    site : int
        0-based ref-frame site coordinate.
    p0 : int
        0-based variant anchor.
    len_ref, len_alt : int
        Allele lengths (``len_ref >= len_alt``).

    Returns
    -------
    int or None
        Alt-haplotype coordinate, or ``None`` when the site base is deleted.
    """
    if site < p0 + len_alt:
        return site
    if site < p0 + len_ref:
        return None
    return site - (len_ref - len_alt)


def alt_window(seg: np.ndarray, seg_start: int, site: int, strand: str, p0: int,
               ref_codes: np.ndarray, alt_codes: np.ndarray) -> np.ndarray | None:
    """Build the strand-oriented 900-nt alt-haplotype window with the site at index 450.

    Parameters
    ----------
    seg : numpy.ndarray
        Plus-frame genome codes starting at ``seg_start``.
    seg_start : int
        0-based genome coordinate of ``seg[0]``.
    site : int
        0-based ref-frame site coordinate.
    strand : str
        ``"+"`` or ``"-"``.
    p0 : int
        0-based variant anchor (first base of the ref allele).
    ref_codes, alt_codes : numpy.ndarray
        Encoded ref / alt alleles (``len(ref) >= len(alt)``; SNV or deletion).

    Returns
    -------
    numpy.ndarray or None
        ``(900,)`` int codes, or ``None`` when the deletion covers the site base.
    """
    len_ref, len_alt = len(ref_codes), len(alt_codes)
    assert len_ref >= len_alt, "insertions unsupported (OpenSplice has none)"
    s_alt = alt_site(site, p0, len_ref, len_alt)
    if s_alt is None:
        return None
    xs = np.arange(SEQ_LEN) + (s_alt - plus_left(strand))        # alt-haplotype coordinates
    src = np.where(xs < p0 + len_alt, xs, xs + (len_ref - len_alt)) - seg_start
    assert src.min() >= 0 and src.max() < seg.shape[0], "window outside cached segment"
    out = seg[src]
    in_alt = (xs >= p0) & (xs < p0 + len_alt)
    out[in_alt] = alt_codes[xs[in_alt] - p0]
    return orient(out, strand)


def to_tokens(codes: np.ndarray) -> np.ndarray:
    """Wrap 900 int codes as SpliceBERT ids ``[CLS] codes+5 [SEP]`` (spliceai_data.py).

    Parameters
    ----------
    codes : numpy.ndarray
        ``(900,)`` int codes.

    Returns
    -------
    numpy.ndarray
        ``(902,)`` int64 token ids.
    """
    return np.concatenate([[CLS_ID], codes.astype(np.int64) + TOKEN_OFFSET, [SEP_ID]])


# --------------------------------------------------------------------------- data

def load_table(refined: str, subset: str, table: str = "opensplice") -> pl.DataFrame:
    """Read a refined MPRA table, select a subset, and derive site coordinates.

    Parameters
    ----------
    refined : str
        Path to ``{opensplice,mfass}.refined.GRCh38.tsv``.
    subset : str
        ``snv`` (``mut_type == "sub"``) or ``indel`` (the rest; all deletions).
    table : str
        ``opensplice`` or ``mfass``. MFASS columns are mapped onto the OpenSplice names
        (``id`` -> variant_id, ``pos_hg38`` -> position, ``ensembl_id`` -> exon_id); every
        MFASS variant is a ``sub`` with no deleted site.

    Returns
    -------
    polars.DataFrame
        Rows with ``don_g`` / ``acc_g`` site coordinates and the table's deleted flags.
    """
    cols = ["variant_id", "chrom", "position", "ref", "alt", "strand", "exon_id",
            "mut_type", "dist_to_donor", "dist_to_acceptor", "don_deleted", "acc_deleted",
            "delta_psi_pct"]
    if table == "mfass":
        src = ["id", "chrom", "pos_hg38", "ref", "alt", "strand", "ensembl_id",
               "dist_to_donor", "dist_to_acceptor", "delta_psi_pct"]
        df = (pl.read_csv(os.path.expanduser(refined), separator="\t",
                          infer_schema_length=50_000, columns=src)
              .rename({"id": "variant_id", "pos_hg38": "position", "ensembl_id": "exon_id"})
              .with_columns(pl.lit("sub").alias("mut_type"), pl.lit(False).alias("don_deleted"),
                            pl.lit(False).alias("acc_deleted"))
              .select(cols))
    else:
        df = pl.read_csv(os.path.expanduser(refined), separator="\t",
                         infer_schema_length=50_000, columns=cols)
    is_snv = pl.col("mut_type") == "sub"
    df = df.filter(is_snv if subset == "snv" else ~is_snv)
    p0 = pl.col("position") - 1
    plus = pl.col("strand") == "+"
    return df.with_columns(
        pl.when(plus).then(p0 - pl.col("dist_to_donor"))
          .otherwise(p0 + pl.col("dist_to_donor")).alias("don_g"),
        pl.when(plus).then(p0 - pl.col("dist_to_acceptor"))
          .otherwise(p0 + pl.col("dist_to_acceptor")).alias("acc_g"),
    )


def check_sites(df: pl.DataFrame) -> pl.DataFrame:
    """Gate 2a: each exon must map to one donor and one acceptor coordinate.

    Parameters
    ----------
    df : polars.DataFrame
        Output of :func:`load_table`.

    Returns
    -------
    polars.DataFrame
        One row per exon: ``exon_id, chrom, strand, don_g, acc_g``.
    """
    ex = df.group_by("exon_id").agg(
        pl.col("chrom").n_unique().alias("n_chrom"), pl.col("strand").n_unique().alias("n_strand"),
        pl.col("don_g").n_unique().alias("n_don"), pl.col("acc_g").n_unique().alias("n_acc"),
        pl.col("chrom").first(), pl.col("strand").first(),
        pl.col("don_g").first(), pl.col("acc_g").first(),
    )
    bad = ex.filter((pl.col("n_chrom") > 1) | (pl.col("n_strand") > 1)
                    | (pl.col("n_don") > 1) | (pl.col("n_acc") > 1))
    logger.info("GATE site-consistency: %d exons, %d inconsistent -> %s",
                ex.height, bad.height, "PASS" if bad.height == 0 else "FAIL")
    assert bad.height == 0, f"inconsistent site coordinates:\n{bad}"
    return ex.select("exon_id", "chrom", "strand", "don_g", "acc_g").sort("exon_id")


def check_motifs(exons: pl.DataFrame, segs: dict[str, tuple[int, np.ndarray]]) -> float:
    """Gate 2c: donor sites are followed by ``GT``, acceptor sites preceded by ``AG``.

    In the transcript-oriented ref window the donor (last exon base) sits at 450, so the
    intron starts ``GT`` at 451-452; the acceptor (first exon base) sits at 450, so the
    intron ends ``AG`` at 448-449.

    Parameters
    ----------
    exons : polars.DataFrame
        Output of :func:`check_sites`.
    segs : dict
        Output of :func:`cache_segments`.

    Returns
    -------
    float
        Fraction of (exon, site) pairs with the canonical dinucleotide.
    """
    gt, ag = encode("GT"), encode("AG")
    ok = {"donor": [], "acceptor": []}
    for r in exons.iter_rows(named=True):
        seg_start, seg = segs[r["exon_id"]]
        don = ref_window(seg, seg_start, r["don_g"], r["strand"])
        acc = ref_window(seg, seg_start, r["acc_g"], r["strand"])
        ok["donor"].append(np.array_equal(don[CENTER + 1:CENTER + 3], gt))
        ok["acceptor"].append(np.array_equal(acc[CENTER - 2:CENTER], ag))
    frac = {k: float(np.mean(v)) for k, v in ok.items()}
    both = min(frac.values())
    logger.info("GATE motif: donor GT %.1f%%, acceptor AG %.1f%% of %d exons -> %s",
                100 * frac["donor"], 100 * frac["acceptor"], exons.height,
                "PASS" if both >= 0.95 else "FAIL")
    assert both >= 0.95, "canonical-motif rate < 95% -- check site convention"
    return both


def cache_segments(exons: pl.DataFrame, genome_h5: str) -> dict[str, tuple[int, np.ndarray]]:
    """Fetch one plus-frame genome segment per exon covering every window it needs.

    Parameters
    ----------
    exons : polars.DataFrame
        Output of :func:`check_sites`.
    genome_h5 : str
        GRCh38 integer-encoded ``GenomeH5``.

    Returns
    -------
    dict[str, tuple[int, numpy.ndarray]]
        ``exon_id -> (seg_start, codes)``.
    """
    from loris_core._io._genome import GenomeH5

    genome = GenomeH5(os.path.expanduser(genome_h5), onehot=False)
    segs = {}
    for r in exons.iter_rows(named=True):
        lo = min(r["don_g"], r["acc_g"]) - SEG_MARGIN
        hi = max(r["don_g"], r["acc_g"]) + SEG_MARGIN
        segs[r["exon_id"]] = (lo, genome.fetch(r["chrom"], lo, hi).astype(np.int8))
    return segs


def check_alleles(df: pl.DataFrame, segs: dict[str, tuple[int, np.ndarray]]) -> pl.DataFrame:
    """Gate 2b: REF vs genome match + deleted-site flags vs the table's columns.

    Parameters
    ----------
    df : polars.DataFrame
        Output of :func:`load_table`.
    segs : dict
        Output of :func:`cache_segments`.

    Returns
    -------
    polars.DataFrame
        ``df`` plus boolean ``don_del`` / ``acc_del`` (site base deleted by the variant).
    """
    ref_ok, don_del, acc_del = [], [], []
    for r in df.select("exon_id", "position", "ref", "alt", "don_g", "acc_g").iter_rows():
        exon_id, pos, ref, alt, don_g, acc_g = r
        seg_start, seg = segs[exon_id]
        p0 = pos - 1
        ref_ok.append(np.array_equal(seg[p0 - seg_start:p0 - seg_start + len(ref)], encode(ref)))
        don_del.append(alt_site(don_g, p0, len(ref), len(alt)) is None)
        acc_del.append(alt_site(acc_g, p0, len(ref), len(alt)) is None)
    df = df.with_columns(pl.Series("don_del", don_del), pl.Series("acc_del", acc_del))
    frac = float(np.mean(ref_ok)) if ref_ok else 1.0
    logger.info("GATE ref-match: %.3f%% (%d / %d mismatches) -> %s", 100 * frac,
                len(ref_ok) - int(np.sum(ref_ok)), len(ref_ok), "PASS" if frac >= 0.99 else "FAIL")
    assert frac >= 0.99, "REF mismatch > 1% -- check coordinates/build"
    tab_don = df["don_deleted"].cast(pl.Utf8).str.to_lowercase() == "true"
    tab_acc = df["acc_deleted"].cast(pl.Utf8).str.to_lowercase() == "true"
    n_dis = int((tab_don != df["don_del"]).sum() + (tab_acc != df["acc_del"]).sum())
    logger.info("GATE deleted-site flags: donor %d / acceptor %d deleted; %d disagree with "
                "table don_deleted/acc_deleted -> %s", int(df["don_del"].sum()),
                int(df["acc_del"].sum()), n_dis, "PASS" if n_dis == 0 else "WARN")
    return df


class AltWindows(Dataset):
    """Token windows for the alt forwards: one item per (variant, non-deleted site).

    Parameters
    ----------
    jobs : list[tuple]
        ``(row, kind, exon_id, strand, site, p0, ref, alt)`` with ``kind`` 0 = donor,
        1 = acceptor.
    segs : dict
        Output of :func:`cache_segments`.
    """

    def __init__(self, jobs: list[tuple], segs: dict[str, tuple[int, np.ndarray]]):
        self.jobs = jobs
        self.segs = segs

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row, kind, exon_id, strand, site, p0, ref, alt = self.jobs[i]
        seg_start, seg = self.segs[exon_id]
        codes = alt_window(seg, seg_start, site, strand, p0, encode(ref), encode(alt))
        return torch.from_numpy(to_tokens(codes)), row, kind


# --------------------------------------------------------------------------- models

def load_members(model_dir: Path, base_model: str, device: str,
                 years: tuple[int, ...] = YEARS,
                 pattern: str = "SpliceBERT.SpliceAI-GTEx.{y}.pt") -> list[torch.nn.Module]:
    """Load the members exactly as train_splicebert.py builds them.

    Parameters
    ----------
    model_dir : pathlib.Path
        Folder with ``splicebert_model.py`` + the raw HF state dicts (``pattern``).
    base_model : str
        Pretrained ``SpliceBERT.1024nt`` dir (config + base weights).
    device : str
        Torch device.
    years : tuple[int, ...]
        Member seeds.
    pattern : str
        Weight file name per member, ``{y}`` = seed (GTEx weights or csp040 exports).

    Returns
    -------
    list[torch.nn.Module]
        Members in eval mode.
    """
    sys.path.insert(0, str(model_dir))
    import splicebert_model
    from splicebert_model import BertForTokenClassification

    logger.info("GATE import: splicebert_model from %s (flash_attn_func=%s) -> PASS",
                splicebert_model.__file__, splicebert_model.flash_attn_func is not None)
    members = []
    for y in years:
        m = BertForTokenClassification.from_pretrained(os.path.expanduser(base_model), num_labels=3)
        w = torch.load(model_dir / pattern.format(y=y), map_location="cpu")
        m.load_state_dict(w, strict=True)
        members.append(m.to(device).eval())
    logger.info("loaded %d members (%d params each): %s", len(members),
                sum(p.numel() for p in members[0].parameters()),
                [pattern.format(y=y) for y in years])
    return members


@torch.no_grad()
def forward_probs(model: torch.nn.Module, tokens: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """Softmax probs over seq indices ``[lo, hi)`` (token ``t`` = seq index ``t - 1``).

    Parameters
    ----------
    model : torch.nn.Module
        A member.
    tokens : torch.Tensor
        ``(B, 902)`` token ids on the model's device.
    lo, hi : int
        Seq-index range to keep.

    Returns
    -------
    torch.Tensor
        ``(B, hi - lo, 3)`` float32 probs.
    """
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=tokens.is_cuda):
        logits = model(tokens).logits[:, 1 + lo:1 + hi]
    return torch.softmax(logits.float(), dim=-1)


def site_prob(prob: torch.Tensor, channel: torch.Tensor) -> torch.Tensor:
    """Select each item's class channel from ``(B, W, 3)`` probs.

    Parameters
    ----------
    prob : torch.Tensor
        ``(B, W, 3)`` probs.
    channel : torch.Tensor
        ``(B,)`` class channel per item (DONOR / ACCEPTOR).

    Returns
    -------
    torch.Tensor
        ``(B, W)`` probs of the selected channel.
    """
    return prob.gather(2, channel.view(-1, 1, 1).expand(-1, prob.shape[1], 1))[..., 0]


def read_site(p: torch.Tensor, offset: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the site prob as max within +-3 of index 450 and exactly at 450.

    Parameters
    ----------
    p : torch.Tensor
        ``(B, W)`` channel probs over seq indices ``[offset, offset + W)``.
    offset : int
        Seq index of ``p[:, 0]``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(max_pm3, exact)`` per item.
    """
    c = CENTER - offset
    return (p[:, c - HALFWIDTH:c + HALFWIDTH + 1].max(dim=1).values.cpu().numpy(),
            p[:, c].cpu().numpy())


# --------------------------------------------------------------------------- scoring

def score_refs(members: list[torch.nn.Module], exons: pl.DataFrame,
               segs: dict[str, tuple[int, np.ndarray]], device: str) -> dict:
    """Ref forwards, once per (exon, site); also logs gate 5 (native ref peak).

    Parameters
    ----------
    members : list[torch.nn.Module]
        GTEx members.
    exons : polars.DataFrame
        Exons present in this shard (output of :func:`check_sites`).
    segs : dict
        Output of :func:`cache_segments`.
    device : str
        Torch device.

    Returns
    -------
    dict
        ``(exon_id, kind) -> (max_pm3[M], exact[M])`` with ``M`` members.
    """
    keys, toks, chans = [], [], []
    for r in exons.iter_rows(named=True):
        seg_start, seg = segs[r["exon_id"]]
        for kind, site, ch in ((0, r["don_g"], DONOR), (1, r["acc_g"], ACCEPTOR)):
            keys.append((r["exon_id"], kind))
            toks.append(to_tokens(ref_window(seg, seg_start, site, r["strand"])))
            chans.append(ch)
    tokens = torch.from_numpy(np.stack(toks)).to(device)
    channel = torch.tensor(chans, device=device)
    mx, ex, peak = [], [], []
    for m in members:
        a, b, k = [], [], []
        for i in range(0, len(keys), 128):
            p = site_prob(forward_probs(m, tokens[i:i + 128], FLANK, 2 * FLANK),  # read-out 300
                          channel[i:i + 128])
            r_max, r_exact = read_site(p, FLANK)
            a.append(r_max)
            b.append(r_exact)
            k.append(p.argmax(dim=1).cpu().numpy() + FLANK - CENTER)
        mx.append(np.concatenate(a))
        ex.append(np.concatenate(b))
        peak.append(np.concatenate(k))
    mx, ex, peak = np.stack(mx), np.stack(ex), np.stack(peak)              # (M, n_ref)
    is_don = np.asarray(chans) == DONOR
    for name, sel in (("donor", is_don), ("acceptor", ~is_don)):
        off = peak[:, sel]
        logger.info("GATE ref-peak %s: n=%d argmax offset==0 %.1f%% |off|<=1 %.1f%%; "
                    "mean prob max+-3 %.3f exact %.3f", name, sel.sum(),
                    100 * np.mean(off == 0), 100 * np.mean(np.abs(off) <= 1),
                    mx[:, sel].mean(), ex[:, sel].mean())
    return {k: (mx[:, i], ex[:, i]) for i, k in enumerate(keys)}


def score(args: argparse.Namespace) -> None:
    """Score one (subset, shard) with all 5 members and write per-member TSVs."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("host=%s cwd=%s device=%s torch=%s", socket.gethostname(), os.getcwd(),
                device, torch.__version__)

    df = load_table(args.refined, args.subset, args.table)
    exons_all = check_sites(df)                       # gate 2a on the whole subset
    segs = cache_segments(exons_all, args.genome_h5)
    check_motifs(exons_all, segs)                     # gate 2c
    df = df.with_row_index("i").filter(pl.col("i") % args.n_shards == args.shard).drop("i")
    if args.limit is not None:                        # representative slice across exons
        df = df.sample(n=min(args.limit, df.height), seed=0)
    df = check_alleles(df, segs)                      # gate 2b
    logger.info("subset=%s shard=%d/%d: %d variants, %d exons", args.subset, args.shard,
                args.n_shards, df.height, df["exon_id"].n_unique())
    if args.check_only:
        return

    model_dir = Path(os.path.expanduser(args.model_dir))
    members = load_members(model_dir, args.base_model, device, pattern=args.member_pattern)
    n_mem = len(members)

    exons = exons_all.filter(pl.col("exon_id").is_in(df["exon_id"].unique().to_list()))
    refs = score_refs(members, exons, segs, device)
    logger.info("ref forwards: %d windows x %d members (%.0fs)", len(refs), n_mem, time.time() - t0)

    # alt jobs: (row, kind, exon, strand, site, p0, ref, alt), deleted sites skipped
    n = df.height
    jobs = []
    for row, r in enumerate(df.iter_rows(named=True)):
        for kind, site, deleted in ((0, r["don_g"], r["don_del"]), (1, r["acc_g"], r["acc_del"])):
            if not deleted:
                jobs.append((row, kind, r["exon_id"], r["strand"], site,
                             r["position"] - 1, r["ref"], r["alt"]))
    logger.info("alt forwards: %d windows x %d members", len(jobs), n_mem)

    alt_max = np.zeros((n_mem, n, 2), dtype=np.float32)   # deleted site -> alt prob 0
    alt_ex = np.zeros((n_mem, n, 2), dtype=np.float32)
    loader = DataLoader(AltWindows(jobs, segs), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device == "cuda"))
    t1, done = time.time(), 0
    for it, (tokens, rows, kinds) in enumerate(loader):
        tokens = tokens.to(device, non_blocking=True)
        channel = torch.where(kinds == 0, DONOR, ACCEPTOR).to(device)
        rows, kinds = rows.numpy(), kinds.numpy()
        lo = CENTER - HALFWIDTH
        for j, m in enumerate(members):
            p = site_prob(forward_probs(m, tokens, lo, CENTER + HALFWIDTH + 1), channel)
            alt_max[j, rows, kinds], alt_ex[j, rows, kinds] = read_site(p, lo)
        done += tokens.shape[0]
        if it % 200 == 0:
            rate = done / (time.time() - t1)
            logger.info("alt %d/%d windows (%.0f win/s x %d members; ETA %.1f min)",
                        done, len(jobs), rate, n_mem, (len(jobs) - done) / max(rate, 1e-9) / 60)
    rate = len(jobs) / max(time.time() - t1, 1e-9)
    logger.info("alt done: %.0f windows/s (= %.0f forwards/s)", rate, rate * n_mem)

    ref_max = np.zeros((n_mem, n, 2), dtype=np.float32)
    ref_ex = np.zeros((n_mem, n, 2), dtype=np.float32)
    for row, exon_id in enumerate(df["exon_id"]):
        for kind in (0, 1):
            ref_max[:, row, kind], ref_ex[:, row, kind] = refs[(exon_id, kind)]

    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    dpsi = df["delta_psi_pct"].to_numpy()
    ens = np.zeros(n)
    for j, y in enumerate(YEARS):
        s = (alt_max[j] - ref_max[j]).sum(axis=1)
        s_exact = (alt_ex[j] - ref_ex[j]).sum(axis=1)
        assert np.isfinite(s).all() and np.isfinite(s_exact).all(), "non-finite scores"
        ens += s / n_mem
        out = pl.DataFrame({
            "variant_id": df["variant_id"], "score": s, "score_exact": s_exact,
            "donor_ref": ref_max[j, :, 0], "donor_alt": alt_max[j, :, 0],
            "acceptor_ref": ref_max[j, :, 1], "acceptor_alt": alt_max[j, :, 1],
        })
        out.write_csv(out_dir / f"{args.out_prefix}.{y}.tsv", separator="\t")
    ok = np.isfinite(dpsi)
    rho = pl.DataFrame({"a": ens[ok], "b": dpsi[ok]}).select(
        pl.corr("a", "b", method="spearman")).item()
    logger.info("GATE probe: all scores finite; pooled Spearman(ens score, dPSI) = %.3f -> %s",
                rho, "PASS" if rho > 0 else "FAIL")
    logger.info("wrote %d member TSVs (%d rows) to %s; runtime %.1f min",
                n_mem, n, out_dir, (time.time() - t0) / 60)
    if args.gate:
        parity(members, segs, jobs, device, args.adapter_pattern)


def parity(members: list[torch.nn.Module], segs: dict[str, tuple[int, np.ndarray]],
           jobs: list[tuple], device: str, adapter_pattern: str) -> None:
    """Gate 4: official class vs the loris_core HF adapter ckpts.

    Parameters
    ----------
    members : list[torch.nn.Module]
        Official-class members.
    segs : dict
        Output of :func:`cache_segments`.
    jobs : list[tuple]
        Alt jobs; the first 256 windows are compared.
    device : str
        Torch device.
    adapter_pattern : str
        Adapter ckpt path per member relative to the experiment folder, ``{y}`` = seed;
        ``flanking_size`` 0 (all 900 positions out) or 300 (the read-out 300 only).
    """
    from loris_core.train.checkpoint import load_model

    tokens = torch.stack([AltWindows(jobs, segs)[i][0] for i in range(min(256, len(jobs)))])
    codes = tokens[:, 1:-1] - TOKEN_OFFSET                                    # (B, 900) 0..4
    onehot = torch.cat([torch.zeros(1, 4), torch.eye(4)])[codes].permute(0, 2, 1)   # (B, 4, 900)
    tokens, onehot = tokens.to(device), onehot.to(device)
    worst = 0.0
    for j, y in enumerate(YEARS):
        ckpt = EXP_DIR / adapter_pattern.format(y=y)
        adapter = load_model(str(ckpt), map_location=device).eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                             enabled=tokens.is_cuda):
            p_ad = torch.softmax(adapter(onehot).logits.float(), dim=-1)     # (B, 900|300, 3)
        if adapter.flanking_size == 0:
            p_ad = p_ad[:, FLANK:2 * FLANK]
        assert adapter.flanking_size in (0, FLANK) and p_ad.shape[1] == FLANK, ckpt
        p_off = forward_probs(members[j], tokens, FLANK, 2 * FLANK)          # read-out 300
        d = (p_ad - p_off).abs().max().item()
        worst = max(worst, d)
        logger.info("parity gtex.%d: max|dprob| over read-out 300 = %.2e", y, d)
    logger.info("GATE parity (official vs loris_core adapter, %d windows): max %.2e -> %s",
                tokens.shape[0], worst, "PASS" if worst < 1e-2 else "FAIL")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", choices=["opensplice", "mfass"], default="opensplice")
    p.add_argument("--subset", choices=["snv", "indel"], required=True,
                   help="mfass: snv only (SNV-only table)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=2)
    p.add_argument("--limit", type=int, default=None,
                   help="score a random N-row slice of the shard (seed 0; gate/probe)")
    p.add_argument("--gate", action="store_true",
                   help="also run gate 4 (parity vs the loris_core adapter); writes to preds/gate/")
    p.add_argument("--check-only", action="store_true",
                   help="run the CPU table/genome gates only (no model)")
    p.add_argument("--refined", default=None,
                   help="default: ~/Documents/cisplice/cisplice-data/data/benchmark-MPRA/"
                        "<table>.refined.GRCh38.tsv")
    p.add_argument("--genome-h5", default="~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5")
    p.add_argument("--base-model", default=str(EXP_DIR / "models" / "SpliceBERT.1024nt"),
                   help="pretrained SpliceBERT.1024nt dir (staged copy)")
    p.add_argument("--model-dir", default=str(EXP_DIR / "models"))
    p.add_argument("--member-pattern", default="SpliceBERT.SpliceAI-GTEx.{y}.pt",
                   help="raw HF state dict per member in --model-dir, {y} = seed "
                        "(csp040 exports: csp040.{y}.pt)")
    p.add_argument("--adapter-pattern", default="init/SpliceBERT.SpliceAI-GTEx.{y}.ckpt.pt",
                   help="gate-4 loris_core ckpt per member, relative to the experiment folder "
                        "(csp040: runs/seed{y}/best.pt)")
    p.add_argument("--out-prefix", default="splicebert.mlm-mrna-ft",
                   help="member TSVs are <out-prefix>.<year>.tsv")
    p.add_argument("--out-dir", default=None,
                   help="default: preds/<table>/<subset>/shard<i>/ "
                        "(preds/gate/<table>/<subset>/ with --gate)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()
    if args.table == "mfass" and args.subset != "snv":
        p.error("MFASS is SNV-only: use --subset snv")
    if args.refined is None:
        args.refined = (f"~/Documents/cisplice/cisplice-data/data/benchmark-MPRA/"
                        f"{args.table}.refined.GRCh38.tsv")
    if args.out_dir is None:
        args.out_dir = str(EXP_DIR / "preds" / ("gate" if args.gate else "") / args.table
                           / args.subset / ("" if args.gate else f"shard{args.shard}"))
    return args


def main() -> None:
    """CLI entrypoint: log to logs/ next to the outputs, then score."""
    args = parse_args()
    log_dir = EXP_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = "check" if args.check_only else ("gate" if args.gate else "score")
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(log_dir / f"{tag}.{args.out_prefix}.{args.table}."
                                                f"{args.subset}.shard{args.shard}.{ts}.log")],
    )
    logger.info("CLI: %s", " ".join(sys.argv))
    score(args)


if __name__ == "__main__":
    main()
