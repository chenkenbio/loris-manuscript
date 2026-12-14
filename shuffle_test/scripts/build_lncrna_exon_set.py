#!/usr/bin/env python3
r"""Build a frame-free internal-lncRNA exon manifest from a GENCODE GTF (base env).

The frame-free (``--no-frame``) counterpart of :mod:`build_exon_set`. Where that script
selects internal, fully-CDS **protein-coding** exons (a clean reading frame), this one
selects **internal lncRNA exons** -- which carry *no* codons / reading frame -- so the
period-3 shuffle sawtooth can be tested on sequence with zero coding structure (the clean
negative control). Because there is no ORF phase to inspect, the region geometry comes
from :func:`shuffle_sequence.plain_region` (length trimmed to a multiple of 3; that is the
*whole* requirement of the period-3 test -- see the module docstring of
``shuffle_sequence``).

Selection (mirrors the exon-exchange builder's constitutive-internal rule):

1. Parse the v50 lncRNA-only GTF, collecting per ``tag "basic"`` transcript its ``exon``
   spans (no CDS -- lncRNA is non-coding) and gene metadata, restricted to ``--chroms``.
2. An exon is a **candidate** if in some transcript it is *internal* (neither the
   transcript's first nor last exon; requires >= 3 exons) **and** its gene keeps it under
   the **ASS-exclusion** rule: its acceptor maps to exactly one donor **and** its donor to
   exactly one acceptor across the gene's distinct internal exons (drops A3SS/A5SS
   alternative-splice-site exons; cassette exons are kept). De-duplicate by
   ``(chrom, start, end, strand)``.
3. Length window ``[--min-exon-len, --max-exon-len]``.
4. Seeded shuffle, then validate each candidate: :func:`plain_region` (reject
   ``"too_short"``) + an ``N``-content check via ``GenomeH5.fetch`` (reject ``"has_N"``).
   Stop once ``--n`` kept exons are found (``--n <= 0`` validates the whole pool).
5. **CPC2 coding-potential label** (per gene, version-stripped ``gene_id`` join): exons of
   a CPC2-flagged gene are ``coding_like`` (carry its ``max_coding_prob``), else
   ``noncoding``. This lets one run stratify likely-coding vs genuinely non-coding lncRNA.

The manifest lists **every examined exon** (kept + rejected) for reproducibility. Its
schema is the coding builder's ``MANIFEST_COLUMNS`` (drop-in for ``run_shuffle_test.py
--no-frame``) plus three extra columns the scorer ignores: ``gene_id``,
``coding_potential`` and ``max_coding_prob``.

Env: base ``$HOME/opt/miniforge3/bin/python`` (needs ``numpy`` + ``GenomeH5``; no torch).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from build_exon_set import MANIFEST_COLUMNS, get_attr, has_tag, open_text  # noqa: E402
from loris.shuffle import DEFAULT_MARGIN, DEFAULT_MIN_SHUFFLE_CODONS, plain_region  # noqa: E402

# repo root on sys.path so `import loris_core._io._genome` resolves even without PYTHONPATH
sys.path.insert(0, str(SCRIPTS_DIR.parents[1]))
from loris_core._io._genome import GenomeH5  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

#: three extra columns beyond the coding builder's MANIFEST_COLUMNS (scorer ignores them).
EXTRA_COLUMNS = ["gene_id", "coding_potential", "max_coding_prob"]
LNCRNA_MANIFEST_COLUMNS = list(MANIFEST_COLUMNS) + EXTRA_COLUMNS


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def parse_gtf(
    gtf: str,
    gene_types: set[str],
    chroms: set[str],
) -> tuple[dict, dict, Counter]:
    """Collect per-``basic``-transcript exon spans + gene metadata + internal-exon counts.

    Parameters
    ----------
    gtf : str
        Path to a GENCODE lncRNA GTF (optionally gzipped); ``exon`` features only.
    gene_types : set of str
        ``gene_type`` values to keep (e.g. ``{"lncRNA"}``); empty = keep all.
    chroms : set of str
        Keep only these chromosomes (held-out test set).

    Returns
    -------
    tuple
        ``(gene_exons, gene_meta, exon_tx_count)``:

        * ``gene_exons`` -- ``gene_id -> set[(start1, end1)]`` of *distinct internal* exons
          (1-based inclusive GTF coords);
        * ``gene_meta`` -- ``gene_id -> (chrom, strand, gene_name, gene_type)``;
        * ``exon_tx_count`` -- ``Counter[(chrom, start1, end1, strand)]`` = number of
          transcripts in which the exon is internal (its ``n_transcripts``).
    """
    # transcript_id -> (chrom, strand, gene_id, gene_name, gene_type, [(start1, end1), ...])
    # exon_number is unquoted in GENCODE GTF (``exon_number 1``), so -- like the sibling
    # build_exon_set -- we sort exon spans by genomic coordinate instead (transcript exons
    # are colinear with the genome, so internal = drop the genomically first & last).
    tx: dict[str, tuple[str, str, str, str, str, list[tuple[int, int]]]] = {}
    n_exon_lines = 0
    with open_text(gtf) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            chrom, strand, raw = fields[0], fields[6], fields[8]
            if chrom not in chroms:
                continue
            if gene_types and get_attr(raw, "gene_type") not in gene_types:
                continue
            if not has_tag(raw, "basic"):
                continue
            tid = get_attr(raw, "transcript_id")
            if not tid:
                continue
            entry = tx.setdefault(
                tid,
                (chrom, strand, get_attr(raw, "gene_id"),
                 get_attr(raw, "gene_name"), get_attr(raw, "gene_type"), []),
            )
            entry[5].append((int(fields[3]), int(fields[4])))
            n_exon_lines += 1

    gene_exons: dict[str, set[tuple[int, int]]] = defaultdict(set)
    gene_meta: dict[str, tuple[str, str, str, str]] = {}
    exon_tx_count: Counter[tuple[str, int, int, str]] = Counter()
    for chrom, strand, gid, gname, gtype, exons in tx.values():
        if len(exons) < 3 or strand not in ("+", "-"):
            continue                              # need >= 1 exon on each side to be internal
        exons_sorted = sorted(set(exons))         # by genomic coordinate
        gene_meta[gid] = (chrom, strand, gname, gtype)
        for start1, end1 in exons_sorted[1:-1]:   # internal = drop genomic first & last
            if end1 <= start1:
                continue
            gene_exons[gid].add((start1, end1))
            exon_tx_count[(chrom, start1, end1, strand)] += 1

    logger.info("parsed GTF: %d basic exon lines -> %d transcripts, %d genes with internal exons",
                n_exon_lines, len(tx), len(gene_exons))
    return gene_exons, gene_meta, exon_tx_count


def collect_candidates(
    gene_exons: dict,
    gene_meta: dict,
    exon_tx_count: Counter,
) -> list[dict]:
    """Apply per-gene ASS-exclusion and flatten to unique constitutive internal exons.

    An internal exon's two boundaries are its acceptor (intron->exon) and donor
    (exon->intron), assigned by strand. It is **excluded** if, within its gene, its
    acceptor pairs with more than one donor (A5SS) or its donor with more than one
    acceptor (A3SS). Survivors are de-duplicated globally by ``(chrom, start, end,
    strand)`` (0-based half-open), carrying ``n_transcripts`` from ``exon_tx_count``.

    Returns
    -------
    list of dict
        One row per unique constitutive internal exon with the geometry + gene columns.
    """
    seen: dict[tuple, dict] = {}
    for gid, exset in gene_exons.items():
        chrom, strand, gname, gtype = gene_meta[gid]
        acc_to_don: dict[int, set[int]] = defaultdict(set)
        don_to_acc: dict[int, set[int]] = defaultdict(set)
        for start1, end1 in exset:
            acc, don = (start1, end1) if strand == "+" else (end1, start1)
            acc_to_don[acc].add(don)
            don_to_acc[don].add(acc)
        for start1, end1 in exset:
            acc, don = (start1, end1) if strand == "+" else (end1, start1)
            if len(acc_to_don[acc]) != 1 or len(don_to_acc[don]) != 1:
                continue                          # A3SS / A5SS -> exclude
            key = (chrom, start1 - 1, end1, strand)
            if key in seen:
                continue                          # already recorded from another gene
            seen[key] = {
                "exon_id": f"{chrom}:{start1 - 1}-{end1}({strand})",
                "gene_name": gname,
                "gene_type": gtype,
                "gene_id": gid,
                "chrom": chrom,
                "strand": strand,
                "exon_start": start1 - 1,          # 0-based half-open
                "exon_end": end1,
                "exon_len": end1 - start1 + 1,
                "n_transcripts": exon_tx_count[(chrom, start1, end1, strand)],
            }
    logger.info("collected %d unique constitutive internal lncRNA exons (ASS-excluded)", len(seen))
    return list(seen.values())


def load_cpc2(path: str) -> dict[str, float]:
    """Load the CPC2-flagged (coding-like) genes as version-stripped ``gene_id -> prob``.

    The ``cpc2_removed_genes.tsv`` lists lncRNA genes CPC2 judged coding-like (removed to
    build the coding-free set). Keyed on the version-stripped ``gene_id`` so it joins the
    GTF's versioned ids robustly.
    """
    flagged: dict[str, float] = {}
    with open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            gid = row["gene_id"].split(".")[0]
            try:
                flagged[gid] = float(row["max_coding_prob"])
            except (KeyError, ValueError):
                flagged[gid] = float("nan")
    logger.info("CPC2: %d coding-like (flagged) genes loaded from %s", len(flagged), path)
    return flagged


def label_coding_potential(gene_id: str, cpc2: dict[str, float]) -> tuple[str, str]:
    """Return ``(coding_potential, max_coding_prob_str)`` for one gene via the CPC2 set.

    ``coding_like`` (carrying the gene's ``max_coding_prob``) if its version-stripped
    ``gene_id`` is CPC2-flagged, else ``noncoding`` (``max_coding_prob = "NA"``).
    """
    prob = cpc2.get(gene_id.split(".")[0])
    if prob is None:
        return "noncoding", "NA"
    return "coding_like", f"{prob:.6g}"


def validate_candidates(
    candidates: list[dict],
    genome: GenomeH5,
    cpc2: dict[str, float],
    margin: int,
    min_len: int,
    n_keep: int,
    seed: int,
) -> list[dict]:
    """Frame-free validate candidates (shuffled by ``seed``) until ``n_keep`` are kept.

    Each candidate gets :func:`plain_region` geometry (reject ``"too_short"``) and, if
    kept there, an ``N``-content check on the fetched sense exon (reject ``"has_N"``).
    Every examined candidate is also CPC2-labelled and returned (kept + rejected), like
    the coding builder, so the selection is fully reproducible.

    Returns
    -------
    list of dict
        The examined-candidate prefix (up to the ``n_keep``-th kept, in shuffled order),
        each augmented with ``first_codon_start, region_start, region_len,
        n_shuffle_codons, status, coding_potential, max_coding_prob``.
    """
    order = np.random.default_rng(seed).permutation(len(candidates))
    examined: list[dict] = []
    n_kept = 0
    reasons: Counter[str] = Counter()
    for idx in order:
        row = dict(candidates[idx])
        reg = plain_region(int(row["exon_len"]), margin=margin, min_len=min_len)
        status = reg.status
        if status == "kept":
            codes = genome.fetch(row["chrom"], int(row["exon_start"]), int(row["exon_end"]),
                                 reverse=(row["strand"] == "-"), onehot=False)
            if int((codes == 0).sum()) > 0:       # 0 == N in the GenomeH5 encoding
                status = "has_N"
        coding_potential, max_coding_prob = label_coding_potential(row["gene_id"], cpc2)
        row.update(
            first_codon_start=reg.first_codon_start,
            region_start=reg.region_start,
            region_len=reg.region_len,
            n_shuffle_codons=reg.n_shuffle_codons,
            status=status,
            coding_potential=coding_potential,
            max_coding_prob=max_coding_prob,
        )
        examined.append(row)
        reasons[status] += 1
        if status == "kept":
            n_kept += 1
            if 0 < n_keep <= n_kept:
                break
    logger.info("examined %d candidates -> %d kept; status breakdown: %s",
                len(examined), n_kept, dict(reasons))
    n_coding_like = sum(1 for r in examined if r["status"] == "kept"
                        and r["coding_potential"] == "coding_like")
    logger.info("of %d kept: %d coding_like, %d noncoding (CPC2 stratification)",
                n_kept, n_coding_like, n_kept - n_coding_like)
    return examined


def write_manifest(rows: list[dict], out_path: str) -> None:
    """Write the lncRNA exon manifest TSV (one row per examined candidate)."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LNCRNA_MANIFEST_COLUMNS, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row[c] for c in LNCRNA_MANIFEST_COLUMNS})
    logger.info("wrote manifest %s (%d rows, %d columns)", out_path, len(rows),
                len(LNCRNA_MANIFEST_COLUMNS))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gtf", type=expand_path,
                   default=f"{home}/db/gencode/annotations/GRCh38/gencode.v50.long_noncoding_RNAs.gtf.gz",
                   help="GENCODE lncRNA-only GTF (optionally gzipped).")
    p.add_argument("--genome-h5", type=expand_path,
                   default=f"{home}/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5",
                   help="integer-encoded GRCh38 GenomeH5 (for the N-content check).")
    p.add_argument("--cpc2", type=expand_path,
                   default=f"{home}/Documents/cisplice/cisplice-data/data/lncRNA-review/"
                           "cpc2_codingfree/cpc2_removed_genes.tsv",
                   help="CPC2 coding-like (removed) gene table; join by version-stripped gene_id.")
    p.add_argument("-o", "--out", type=expand_path, default="results/lncrna_exons.manifest.tsv",
                   help="output lncRNA exon manifest TSV.")
    p.add_argument("--gene-type", nargs="+", default=["lncRNA"],
                   help="gene_type(s) to keep (default: lncRNA).")
    p.add_argument("--chroms", default="chr1,chr3,chr5,chr7,chr9",
                   help="held-out chromosomes to select from (default: SpliceAI test set).")
    p.add_argument("--min-exon-len", type=int, default=60,
                   help="minimum exon length in bp (default 60; leaves a comfortable k=9 sweep).")
    p.add_argument("--max-exon-len", type=int, default=500,
                   help="maximum exon length in bp (default 500).")
    p.add_argument("-n", "--n", type=int, default=300,
                   help="number of KEPT exons to select (<=0 = validate the whole pool).")
    p.add_argument("--margin", type=int, default=DEFAULT_MARGIN,
                   help=f"exonic bp protected at each junction (default {DEFAULT_MARGIN}).")
    p.add_argument("--min-region-len", type=int, default=3 * DEFAULT_MIN_SHUFFLE_CODONS,
                   help=f"minimum shuffleable region length in bp (default {3 * DEFAULT_MIN_SHUFFLE_CODONS}).")
    p.add_argument("--seed", type=int, default=0, help="seed for the candidate-order shuffle.")
    return p.parse_args()


def main() -> None:
    """CLI entry point: build one internal-lncRNA (frame-free) exon manifest."""
    args = parse_args()
    t0 = time.time()
    logger.info("cwd: %s", os.getcwd())
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("gtf=%s chroms=%s len=[%d,%d] n=%d margin=%d min_region=%d seed=%d",
                args.gtf, args.chroms, args.min_exon_len, args.max_exon_len,
                args.n, args.margin, args.min_region_len, args.seed)

    chroms = set(args.chroms.split(","))
    gene_exons, gene_meta, exon_tx_count = parse_gtf(args.gtf, set(args.gene_type), chroms)
    candidates = collect_candidates(gene_exons, gene_meta, exon_tx_count)
    if not candidates:
        raise SystemExit("no constitutive internal lncRNA exons found -- check GTF / filters")

    # length window
    before = len(candidates)
    candidates = [c for c in candidates
                  if args.min_exon_len <= c["exon_len"] <= args.max_exon_len]
    logger.info("length window [%d, %d]: %d -> %d candidates",
                args.min_exon_len, args.max_exon_len, before, len(candidates))
    if not candidates:
        raise SystemExit("no candidates in the length window -- loosen --min/--max-exon-len")

    cpc2 = load_cpc2(args.cpc2)
    genome = GenomeH5(args.genome_h5, onehot=False)
    rows = validate_candidates(candidates, genome, cpc2, args.margin,
                               args.min_region_len, args.n, args.seed)
    write_manifest(rows, args.out)

    n_kept = sum(1 for r in rows if r["status"] == "kept")
    logger.info("done in %.2f s: %d kept / %d examined", time.time() - t0, n_kept, len(rows))


if __name__ == "__main__":
    main()
