#!/usr/bin/env python3
"""LiftOver a SpliceAI 8-column splice-site table from GRCh37 (hg19) to GRCh38.

The ``{gtex,canonical}_dataset.GRCh37.txt`` tables are pre-existing SpliceAI
reference inputs ported from an external ``csplice`` project; nothing in this
repo regenerates them natively. A GRCh38 version is therefore produced by
**coordinate liftOver**, not re-annotation.

Approach (single-target, args-driven; iterate datasets with a bash loop):

1. Lift each gene's transcript bounds ``[tx_start, tx_end)``. The gene is dropped
   only if the bounds cannot be placed cleanly (unmapped, cross-chromosome,
   strand-inconsistent, or multi-mapping to disagreeing targets).
2. Decode each splice site to a 0-based genomic point using the **original**
   strand and the canonical parser filter (mirrors ``splice_table.py:90-97`` and
   ``spliceai_dataset_to_bed.py``), keeping donor/acceptor as two role sets.
3. Lift each site point; keep it only if it maps to the same target chromosome
   and liftover strand as the bounds and lands inside the new bounds. Unmappable
   sites are recorded in a QC report rather than silently lost ("missing splice
   sites", the explicit ask).
4. Re-encode surviving sites into cols 7/8 using the **new** (possibly flipped)
   strand, back to 1-based with a trailing comma, matching the original style.

Optionally validate every lifted site against the GRCh38 genome: donor sites
must be followed by ``GT`` and acceptor sites preceded by ``AG`` on the
transcribed strand. Non-canonical sites are reported, **not** dropped (minor
U12 / GC-AG splice sites are biologically real). A GT/AG pass rate materially
below the hg19 ~99% baseline (``splice_table.py:10``) signals a coordinate bug.

Coordinate conventions (respected exactly):

- ``TX_START``/``TX_END``: 0-based half-open ``[ts, te)``.
- ``JN_START``/``JN_END`` (cols 7/8): **1-based**; 0-based site = ``jn - 1``;
  keep only ``ts <= jn-1 < te``.
- ``+`` strand: JN_START = donor, JN_END = acceptor; ``-`` strand: swapped.
- ``pyliftover.convert_coordinate(chrom, pos0)`` is **0-based**; returns a list of
  ``(chrom, pos0, strand, chain_id)``; ``[]`` / ``None`` means unmapped.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections import Counter
from typing import Optional

import pysam
from pyliftover import LiftOver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Reasons a site or a gene can fail to lift, used both as QC labels and summary keys.
SITE_REASONS = ("unmapped", "cross_chrom", "strand_inconsistent", "out_of_bounds", "multi_mapped")
GENE_REASONS = ("unmapped", "cross_chrom", "strand_inconsistent", "multi_mapped")


def revcomp(seq: str) -> str:
    """Return the reverse complement of a DNA string.

    Parameters
    ----------
    seq : str
        DNA sequence (any case; ``N`` preserved).

    Returns
    -------
    str
        Reverse-complemented sequence, same case handling as input.
    """
    return seq.translate(_COMP)[::-1]


def resolve_bound(results: list) -> tuple[Optional[tuple[str, int, str]], Optional[str]]:
    """Resolve a lifted transcript-bound point to a single unambiguous target.

    Parameters
    ----------
    results : list
        Raw output of :meth:`pyliftover.LiftOver.convert_coordinate` (possibly
        empty / ``None``): tuples ``(chrom, pos0, strand, chain_id)``.

    Returns
    -------
    tuple
        ``(target, reason)``. ``target`` is ``(chrom, pos0, strand)`` when a
        single consistent mapping exists (``reason`` is ``None``); otherwise
        ``target`` is ``None`` and ``reason`` is one of :data:`GENE_REASONS`.
    """
    if not results:
        return None, "unmapped"
    uniq = {(r[0], r[1], r[2]) for r in results}
    if len(uniq) == 1:
        chrom, pos0, strand = next(iter(uniq))
        return (chrom, pos0, strand), None
    # Disagreeing multi-map: classify by the strongest disagreement.
    if len({r[0] for r in results}) > 1:
        return None, "cross_chrom"
    if len({r[2] for r in results}) > 1:
        return None, "strand_inconsistent"
    return None, "multi_mapped"  # same chrom+strand, different positions


def lift_site(
    lo: LiftOver,
    chrom: str,
    pos0: int,
    target_chrom: str,
    lift_strand: str,
    new_ts: int,
    new_te: int,
) -> tuple[Optional[int], Optional[str], str]:
    """Lift a single splice-site point and validate it against the gene's target.

    Parameters
    ----------
    lo : LiftOver
        Chain wrapper (hg19 -> hg38).
    chrom : str
        Source (hg19) chromosome.
    pos0 : int
        Source 0-based site coordinate.
    target_chrom : str
        Target chromosome the gene's bounds mapped to.
    lift_strand : str
        Liftover strand (``+``/``-``) the bounds mapped with; sites must agree.
    new_ts, new_te : int
        Target 0-based half-open gene bounds ``[new_ts, new_te)``.

    Returns
    -------
    tuple
        ``(new_pos0, reason, detail)``. On success ``new_pos0`` is the kept
        target coordinate and ``reason`` is ``None``. On failure ``new_pos0`` is
        ``None`` and ``reason`` is one of :data:`SITE_REASONS`. ``detail`` is a
        short human-readable trace of the candidate(s).
    """
    results = lo.convert_coordinate(chrom, pos0) or []
    passing = [
        (c, p, s)
        for (c, p, s, *_) in results
        if c == target_chrom and s == lift_strand and new_ts <= p < new_te
    ]
    if len(passing) == 1:
        return passing[0][1], None, f"{passing[0][0]}:{passing[0][1]}:{passing[0][2]}"
    if len(passing) >= 2:
        return None, "multi_mapped", ";".join(f"{c}:{p}:{s}" for c, p, s in passing)
    if not results:
        return None, "unmapped", ""
    # Have candidate(s) but none pass: classify by the first candidate.
    detail = ";".join(f"{c}:{p}:{s}" for c, p, s, *_ in results)
    if results[0][0] != target_chrom:
        return None, "cross_chrom", detail
    if results[0][2] != lift_strand:
        return None, "strand_inconsistent", detail
    return None, "out_of_bounds", detail


def validate_gtag(
    fasta: pysam.FastaFile, chrom: str, pos0: int, site_type: str, strand: str
) -> Optional[bool]:
    """Check whether a lifted site carries the canonical GT (donor) / AG (acceptor).

    Uses the **new** strand and 0-based coordinate. Sequence is upper-cased;
    fetches that fall off a contig return ``None`` (unknown, not a failure).

    Parameters
    ----------
    fasta : pysam.FastaFile
        GRCh38 genome.
    chrom : str
        Target chromosome.
    pos0 : int
        Target 0-based site coordinate.
    site_type : {"donor", "acceptor"}
        Splice-site role.
    strand : {"+", "-"}
        New (post-liftover) gene strand.

    Returns
    -------
    bool or None
        ``True`` if canonical, ``False`` if non-canonical, ``None`` if the
        flanking dinucleotide could not be fetched.
    """
    try:
        if strand == "+":
            if site_type == "donor":       # intron GT follows the donor base
                di = fasta.fetch(chrom, pos0 + 1, pos0 + 3).upper()
                expected = "GT"
            else:                          # intron AG precedes the acceptor base
                di = fasta.fetch(chrom, pos0 - 2, pos0).upper()
                expected = "AG"
        else:
            if site_type == "donor":
                di = revcomp(fasta.fetch(chrom, pos0 - 2, pos0).upper())
                expected = "GT"
            else:
                di = revcomp(fasta.fetch(chrom, pos0 + 1, pos0 + 3).upper())
                expected = "AG"
    except (KeyError, ValueError):
        return None
    if len(di) != 2:
        return None
    return di == expected


def decode_sites(
    strand: str, ts: int, te: int, jns: str, jne: str
) -> tuple[set[int], set[int]]:
    """Decode cols 7/8 into 0-based donor and acceptor point sets (original strand).

    Mirrors the canonical parser (``splice_table.py:90-97``): 1-based junction
    coords become 0-based ``jn - 1``, filtered to ``ts <= jn-1 < te``. A coord
    that is both donor and acceptor across different introns stays in both sets.

    Parameters
    ----------
    strand : {"+", "-"}
        Original (hg19) gene strand.
    ts, te : int
        0-based half-open transcript bounds.
    jns, jne : str
        Comma-separated col-7 (JN_START) and col-8 (JN_END) values.

    Returns
    -------
    tuple of set
        ``(donor_pts0, acceptor_pts0)`` as 0-based coordinate sets.
    """
    jn_start = [int(x) for x in jns.split(",") if x]
    jn_end = [int(x) for x in jne.split(",") if x]
    if strand == "+":
        donor_src, acceptor_src = jn_start, jn_end
    else:
        donor_src, acceptor_src = jn_end, jn_start
    donor_pts0 = {c - 1 for c in donor_src if ts <= c - 1 < te}
    acceptor_pts0 = {c - 1 for c in acceptor_src if ts <= c - 1 < te}
    return donor_pts0, acceptor_pts0


def encode_cols(donor_new: set[int], acceptor_new: set[int], new_strand: str) -> tuple[str, str]:
    """Encode 0-based donor/acceptor point sets back into 1-based cols 7/8.

    Inverse of :func:`decode_sites` under the **new** strand: for ``+``,
    col7 = donor / col8 = acceptor; for ``-`` the two columns swap. Values are
    sorted, deduplicated, converted to 1-based, and given a trailing comma to
    match the original table style.

    Parameters
    ----------
    donor_new, acceptor_new : set of int
        Lifted 0-based donor / acceptor coordinates.
    new_strand : {"+", "-"}
        New (post-liftover) gene strand.

    Returns
    -------
    tuple of str
        ``(col7_str, col8_str)`` ready to write.
    """
    if new_strand == "+":
        col7, col8 = donor_new, acceptor_new
    else:
        col7, col8 = acceptor_new, donor_new

    def fmt(pts: set[int]) -> str:
        if not pts:
            return ""
        return ",".join(str(p + 1) for p in sorted(pts)) + ","

    return fmt(col7), fmt(col8)


def main() -> None:
    """CLI entry point: liftOver one GRCh37 table to GRCh38 + write QC reports."""
    parser = argparse.ArgumentParser(
        description="LiftOver a SpliceAI 8-column table GRCh37 -> GRCh38.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="8-column *_dataset.GRCh37.txt table")
    parser.add_argument("--chain", required=True, help="hg19ToHg38.over.chain[.gz]")
    parser.add_argument("--genome", required=True, help="GRCh38 FASTA (indexed) for GT/AG validation")
    parser.add_argument("--out", required=True, help="output GRCh38 .txt table")
    parser.add_argument("--qc-dir", required=True, help="directory for the missing-site QC reports")
    parser.add_argument(
        "--validate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="validate lifted sites against the GRCh38 genome (GT/AG)",
    )
    args = parser.parse_args()

    inp = os.path.expanduser(args.input)
    chain = os.path.expanduser(args.chain)
    genome = os.path.expanduser(args.genome)
    out = os.path.expanduser(args.out)
    qc_dir = os.path.expanduser(args.qc_dir)
    os.makedirs(qc_dir, exist_ok=True)

    t0 = time.time()
    logger.info("cmd: liftover_dataset.py --input %s --out %s --validate %s", inp, out, args.validate)
    logger.info("cwd: %s", os.getcwd())
    logger.info("loading chain: %s", chain)
    lo = LiftOver(chain)
    fasta = pysam.FastaFile(genome) if args.validate else None

    # QC accumulators.
    dropped_sites: list[tuple] = []   # gene, chrom, strand, site_type, coord1, reason, detail
    dropped_genes: list[tuple] = []   # gene, chrom, strand, ts, te, reason
    gene_drop_reasons: Counter = Counter()
    site_drop_reasons: Counter = Counter()
    n_genes_in = n_genes_out = 0
    n_sites_in = n_sites_out = 0
    n_strand_flipped = 0
    # GT/AG tallies: site_type -> [n_canonical, n_checked]
    gtag = {"donor": [0, 0], "acceptor": [0, 0]}

    stem = os.path.basename(inp)
    for suffix in (".GRCh37.txt", ".txt"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    out_lines: list[str] = []
    with open(inp) as fh:
        for line in fh:
            name, paralog, chrom, strand, ts_s, te_s, jns, jne = line.rstrip("\n").split("\t")
            n_genes_in += 1
            ts, te = int(ts_s), int(te_s)

            # --- 1. lift transcript bounds (ts point + last real base te-1) ---
            tgt_a, reason_a = resolve_bound(lo.convert_coordinate(chrom, ts))
            tgt_b, reason_b = resolve_bound(lo.convert_coordinate(chrom, te - 1))
            if tgt_a is None or tgt_b is None:
                reason = reason_a or reason_b
                dropped_genes.append((name, chrom, strand, ts, te, reason))
                gene_drop_reasons[reason] += 1
                continue
            chrom_a, pos_a, str_a = tgt_a
            chrom_b, pos_b, str_b = tgt_b
            if chrom_a != chrom_b:
                dropped_genes.append((name, chrom, strand, ts, te, "cross_chrom"))
                gene_drop_reasons["cross_chrom"] += 1
                continue
            if str_a != str_b:
                dropped_genes.append((name, chrom, strand, ts, te, "strand_inconsistent"))
                gene_drop_reasons["strand_inconsistent"] += 1
                continue
            target_chrom = chrom_a
            lift_strand = str_a  # chain-relative strand ("+" = same orientation)
            new_ts = min(pos_a, pos_b)
            new_te = max(pos_a, pos_b) + 1
            new_strand = strand if lift_strand == "+" else ("-" if strand == "+" else "+")
            if new_strand != strand:
                n_strand_flipped += 1

            # --- 2. decode sites on the ORIGINAL strand ---
            donor_pts0, acceptor_pts0 = decode_sites(strand, ts, te, jns, jne)
            n_sites_in += len(donor_pts0) + len(acceptor_pts0)

            # --- 3. lift each site; keep or record a QC drop ---
            donor_new: set[int] = set()
            acceptor_new: set[int] = set()
            for site_type, pts in (("donor", donor_pts0), ("acceptor", acceptor_pts0)):
                keep_set = donor_new if site_type == "donor" else acceptor_new
                for pos0 in pts:
                    new_pos0, reason, detail = lift_site(
                        lo, chrom, pos0, target_chrom, lift_strand, new_ts, new_te
                    )
                    if new_pos0 is None:
                        dropped_sites.append(
                            (name, chrom, strand, site_type, pos0 + 1, reason, detail)
                        )
                        site_drop_reasons[reason] += 1
                        continue
                    keep_set.add(new_pos0)

            # --- validate (GT/AG) on the NEW strand ---
            if fasta is not None:
                for site_type, kept in (("donor", donor_new), ("acceptor", acceptor_new)):
                    for pos0 in kept:
                        ok = validate_gtag(fasta, target_chrom, pos0, site_type, new_strand)
                        if ok is not None:
                            gtag[site_type][1] += 1
                            gtag[site_type][0] += int(ok)

            n_sites_out += len(donor_new) + len(acceptor_new)

            # --- 4. re-encode on the NEW strand ---
            col7, col8 = encode_cols(donor_new, acceptor_new, new_strand)
            out_lines.append(
                "\t".join((name, paralog, target_chrom, new_strand, str(new_ts), str(new_te), col7, col8))
            )
            n_genes_out += 1

    with open(out, "w") as ofh:
        ofh.write("\n".join(out_lines) + "\n")
    logger.info("wrote %s: %d / %d genes", out, n_genes_out, n_genes_in)

    # --- QC reports ---
    ds_prefix = os.path.join(qc_dir, stem)
    with open(f"{ds_prefix}.liftover_dropped_sites.tsv", "w") as f:
        f.write("gene\tchrom_hg19\tstrand_hg19\tsite_type\tcoord_hg19_1based\treason\tdetail\n")
        for row in dropped_sites:
            f.write("\t".join(str(x) for x in row) + "\n")
    with open(f"{ds_prefix}.liftover_dropped_genes.tsv", "w") as f:
        f.write("gene\tchrom_hg19\tstrand_hg19\ttx_start\ttx_end\treason\n")
        for row in dropped_genes:
            f.write("\t".join(str(x) for x in row) + "\n")

    def pct(n: int, d: int) -> str:
        return f"{100.0 * n / d:.3f}%" if d else "n/a"

    with open(f"{ds_prefix}.liftover_summary.txt", "w") as f:
        f.write(f"# liftover summary: {stem} (GRCh37 -> GRCh38)\n")
        f.write(f"input:  {inp}\n")
        f.write(f"output: {out}\n\n")
        f.write("== genes ==\n")
        f.write(f"in:           {n_genes_in}\n")
        f.write(f"out:          {n_genes_out}\n")
        f.write(f"dropped:      {n_genes_in - n_genes_out}\n")
        for r in GENE_REASONS:
            if gene_drop_reasons.get(r):
                f.write(f"  {r:20s} {gene_drop_reasons[r]}\n")
        f.write(f"strand-flipped genes: {n_strand_flipped}\n\n")
        n_sites_dropped = sum(site_drop_reasons.values())
        # Distinct hg19 sites that lifted onto an already-used hg38 coord (or a
        # coord that was both donor & acceptor in hg19) collapse on write; report
        # them separately so in = written + dropped + merged reconciles exactly.
        n_sites_merged = n_sites_in - n_sites_dropped - n_sites_out
        f.write("== sites (over lifted genes) ==\n")
        f.write(f"in:      {n_sites_in}\n")
        f.write(f"written: {n_sites_out} ({pct(n_sites_out, n_sites_in)})  (unique hg38 coords)\n")
        f.write(f"merged:  {n_sites_merged} (lifted but deduped onto another coord)\n")
        f.write(f"dropped: {n_sites_dropped} ({pct(n_sites_dropped, n_sites_in)})\n")
        for r in SITE_REASONS:
            if site_drop_reasons.get(r):
                f.write(f"  {r:20s} {site_drop_reasons[r]} ({pct(site_drop_reasons[r], n_sites_in)})\n")
        f.write("\n== GT/AG validation (GRCh38, new strand) ==\n")
        if fasta is None:
            f.write("(validation disabled)\n")
        else:
            for st in ("donor", "acceptor"):
                n_ok, n_chk = gtag[st]
                motif = "GT" if st == "donor" else "AG"
                f.write(f"{st:8s} {motif}: {n_ok}/{n_chk} canonical ({pct(n_ok, n_chk)})\n")

    if fasta is not None:
        fasta.close()
    logger.info("QC reports written to %s", qc_dir)
    logger.info("done in %.2f s", time.time() - t0)


if __name__ == "__main__":
    main()
