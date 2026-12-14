#!/usr/bin/env python3
r"""Build a per-gene *splice-structure* table from a GENCODE GTF (pairing-preserving).

The in-repo :mod:`loris_core.datasets.build_splice_bed` builder **set-pools** a gene's
junction boundaries (``jn_start`` / ``jn_end`` become two disjoint sets), which is exactly
right for the sparse per-site training BED but *loses the (donor, acceptor) pairing*: once
the boundaries are pooled you can no longer tell which acceptor a donor was spliced to, so
competing alternative splice sites (A3SS / A5SS) and internal-exon interiors are
unrecoverable. This builder keeps the per-transcript edges and emits, per gene:

* **internal exons** -- every exon that is neither first nor last in *some* transcript,
  with its 0-based donor / acceptor site coordinates (matching the training BED's
  ``jn - 1`` convention) and an ``is_cds`` flag (overlaps a CDS feature in any transcript).
  These are the exons whose bodies :class:`loris_core.datasets.contrast_splice.ContrastiveSpliceDataset`
  codon-shuffles.
* **competition groups** -- a donor spliced to >=2 distinct acceptors (**A3SS**) or an
  acceptor spliced from >=2 distinct donors (**A5SS**); each group lists its competing
  ``(donor_pos, acceptor_pos)`` edges. The dataset randomly resolves one competing form per
  step and ignores the rest.

Coordinate convention (identical to :mod:`loris_core.datasets.build_splice_bed`)
-----------------------------------------------------------------------------
GENCODE exons are 1-based inclusive ``[es, ee]``. An exon's 0-based half-open span is
``[es - 1, ee)``. Splice sites (0-based, ``= boundary - 1``), strand-aware:

* ``+`` strand -- ``acceptor_pos = es - 1`` (exon start), ``donor_pos = ee - 1`` (exon end).
* ``-`` strand -- ``donor_pos = es - 1``, ``acceptor_pos = ee - 1`` (labels swap).

An intron between genomic-adjacent exons ``(left, right)`` pairs ``left.end`` with
``right.start``; the donor/acceptor of that pair follow the same strand rule.

Outputs (into the frame's ``data/``)
------------------------------------
* ``<stem>.exons.parquet``       -- one row per (gene, internal exon).
* ``<stem>.competition.parquet`` -- one row per competing edge (grouped by ``group_id``).
* ``<stem>.prep_manifest.json``  -- GTF path, gene-type filter, counts, build timestamp.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import polars as pl

# Reuse the validated GTF-parsing helpers (attribute parsing, tag checks, path/open) so the
# structure table stays byte-consistent with the training BED builder.
from loris_core.datasets.build_splice_bed import (
    PRIMARY_CHROMS,
    expand_path,
    get_attr,
    has_tag,
    open_text,
    parse_attrs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _sites_for_exon(es_1based: int, ee_1based: int, strand: str) -> tuple[int, int]:
    """Return ``(donor_pos, acceptor_pos)`` 0-based site coords for one exon.

    Parameters
    ----------
    es_1based, ee_1based : int
        1-based inclusive GENCODE exon start / end.
    strand : {"+", "-"}
        Gene strand (drives the donor/acceptor assignment).

    Returns
    -------
    tuple[int, int]
        ``(donor_pos, acceptor_pos)`` 0-based, matching the training BED's ``jn - 1``.
    """
    start0 = es_1based - 1        # exon start, 0-based (also the + acceptor / - donor)
    end0 = ee_1based - 1          # exon end,   0-based (also the + donor / - acceptor)
    if strand == "+":
        return end0, start0
    return start0, end0


def _sites_for_intron(left_end_1based: int, right_start_1based: int, strand: str) -> tuple[int, int]:
    """Return ``(donor_pos, acceptor_pos)`` 0-based site coords for one intron.

    The intron pairs the upstream exon's end (``left_end``) with the downstream exon's
    start (``right_start``); the 5'/3' assignment follows :func:`_sites_for_exon`.
    """
    left0 = left_end_1based - 1
    right0 = right_start_1based - 1
    if strand == "+":
        return left0, right0        # donor = left.end, acceptor = right.start
    return right0, left0            # - strand: labels swap


def iter_gene_structure(
    gtf: str,
    gene_types: set[str] | None = None,
    require_basic: bool = False,
    primary_only: bool = True,
    primary_chroms: set[str] | None = None,
    gene_type_attr: str = "gene_type",
) -> dict[str, dict]:
    """Parse a GENCODE GTF into per-gene internal exons + competition groups.

    Exons and CDS features are collected per transcript (order preserved); adjacent exon
    pairs give introns, non-terminal exons give internal exons. Everything is pooled per
    gene (deduped by coordinate) so a table row is unique per (gene, feature).

    Parameters
    ----------
    gtf : str
        Path to a GENCODE GTF (optionally gzipped).
    gene_types : set of str, optional
        ``gene_type`` values to keep (``None`` keeps all).
    require_basic : bool, default False
        Keep only transcripts tagged ``basic``.
    primary_only : bool, default True
        Drop features outside ``primary_chroms``.
    primary_chroms : set of str, optional
        Contig whitelist (defaults to human :data:`PRIMARY_CHROMS`).
    gene_type_attr : str, default "gene_type"
        GTF attribute naming the biotype (``gene_type`` GENCODE / ``gene_biotype`` Ensembl).

    Returns
    -------
    dict of str to dict
        Keyed by unversioned ``gene_id``; each value has ``meta`` (gene_name, chrom,
        strand, gene_type), ``exons`` (dict ``(start0, end0) -> is_cds``), and ``introns``
        (set of ``(donor_pos, acceptor_pos)``).
    """
    primary_set = PRIMARY_CHROMS if primary_chroms is None else primary_chroms
    tx_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    tx_cds: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    meta: dict[str, tuple[str, str, str, str]] = {}
    n_lines = 0

    with open_text(gtf) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, _source, feature, start_s, end_s, _score, strand, _frame, raw_attrs = fields
            if feature != "exon" and feature != "CDS":
                continue
            if primary_only and chrom not in primary_set:
                continue
            attrs = parse_attrs(raw_attrs)
            gene_type = get_attr(attrs, gene_type_attr)
            if gene_types is not None and gene_type not in gene_types:
                continue
            if require_basic and not has_tag(attrs, "basic"):
                continue
            tid = get_attr(attrs, "transcript_id")
            if not tid:
                continue
            gid = get_attr(attrs, "gene_id").split(".")[0]
            gene_name = get_attr(attrs, "gene_name", gid)
            meta.setdefault(gid, (chrom, strand, gene_name, gene_type))
            span = (int(start_s), int(end_s))          # 1-based inclusive
            if feature == "exon":
                tx_exons[(gid, tid)].append(span)
            else:
                tx_cds[(gid, tid)].append(span)
            n_lines += 1
    logger.info("parsed %d exon/CDS records over %d transcripts", n_lines, len(tx_exons))

    genes: dict[str, dict] = {}

    def _blank(gid: str) -> dict:
        chrom, strand, gene_name, gene_type = meta[gid]
        return {
            "meta": {"gene_name": gene_name, "chrom": chrom, "strand": strand,
                     "gene_type": gene_type},
            "exons": {},                                # (start0, end0) -> is_cds
            "introns": set(),                           # {(donor_pos, acceptor_pos)}
        }

    for (gid, tid), exons in tx_exons.items():
        exons_sorted = sorted(set(exons))               # genomic order, deduped
        if len(exons_sorted) < 2:
            continue
        g = genes.setdefault(gid, _blank(gid))
        strand = g["meta"]["strand"]

        # CDS intervals (1-based inclusive) for this transcript -> is_cds via overlap.
        cds = sorted(set(tx_cds.get((gid, tid), [])))

        def _is_cds(es: int, ee: int) -> bool:
            return any(cs <= ee and es <= ce for cs, ce in cds)

        # internal exons: every exon except the first and last in genomic order.
        for es, ee in exons_sorted[1:-1]:
            start0, end0 = es - 1, ee
            key = (start0, end0)
            g["exons"][key] = g["exons"].get(key, False) or _is_cds(es, ee)

        # introns: adjacent exon pairs.
        for (l_es, l_ee), (r_es, r_ee) in zip(exons_sorted, exons_sorted[1:]):
            g["introns"].add(_sites_for_intron(l_ee, r_es, strand))

    logger.info("assembled structure for %d genes with >=2 exons", len(genes))
    return genes


def structure_to_frames(genes: dict[str, dict]) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Flatten the per-gene structure dict into the exons + competition DataFrames.

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame, dict]
        ``(exons_df, competition_df, counts)``.
    """
    exon_rows: list[dict] = []
    comp_rows: list[dict] = []
    n_a3ss = n_a5ss = 0
    group_id = 0

    for gid, g in genes.items():
        m = g["meta"]
        gene_name, chrom, strand, gene_type = (
            m["gene_name"], m["chrom"], m["strand"], m["gene_type"]
        )
        # --- internal exons ---
        for (start0, end0), is_cds in sorted(g["exons"].items()):
            donor_pos, acceptor_pos = _sites_for_exon(start0 + 1, end0, strand)
            exon_rows.append({
                "gene_id": gid, "gene_name": gene_name, "chrom": chrom, "strand": strand,
                "gene_type": gene_type, "exon_start": start0, "exon_end": end0,
                "donor_pos": donor_pos, "acceptor_pos": acceptor_pos, "is_cds": bool(is_cds),
            })

        # --- competition groups from the pooled introns ---
        introns = sorted(g["introns"])
        by_donor: dict[int, set[int]] = defaultdict(set)
        by_acceptor: dict[int, set[int]] = defaultdict(set)
        for donor_pos, acceptor_pos in introns:
            by_donor[donor_pos].add(acceptor_pos)
            by_acceptor[acceptor_pos].add(donor_pos)

        for donor_pos, acceptors in sorted(by_donor.items()):
            if len(acceptors) < 2:                      # A3SS: shared donor, alt acceptors
                continue
            n_a3ss += 1
            for acceptor_pos in sorted(acceptors):
                comp_rows.append({
                    "gene_id": gid, "gene_name": gene_name, "chrom": chrom, "strand": strand,
                    "comp_type": "A3SS", "group_id": group_id,
                    "donor_pos": donor_pos, "acceptor_pos": acceptor_pos,
                })
            group_id += 1
        for acceptor_pos, donors in sorted(by_acceptor.items()):
            if len(donors) < 2:                         # A5SS: shared acceptor, alt donors
                continue
            n_a5ss += 1
            for donor_pos in sorted(donors):
                comp_rows.append({
                    "gene_id": gid, "gene_name": gene_name, "chrom": chrom, "strand": strand,
                    "comp_type": "A5SS", "group_id": group_id,
                    "donor_pos": donor_pos, "acceptor_pos": acceptor_pos,
                })
            group_id += 1

    exons_df = pl.DataFrame(exon_rows) if exon_rows else pl.DataFrame()
    comp_df = pl.DataFrame(comp_rows) if comp_rows else pl.DataFrame()
    counts = {
        "n_genes": len(genes),
        "n_internal_exons": len(exon_rows),
        "n_cds_internal_exons": int(sum(r["is_cds"] for r in exon_rows)),
        "n_competition_groups": group_id,
        "n_a3ss_groups": n_a3ss,
        "n_a5ss_groups": n_a5ss,
        "n_competition_edges": len(comp_rows),
    }
    return exons_df, comp_df, counts


def parse_args() -> argparse.Namespace:
    """Parse the CLI."""
    p = argparse.ArgumentParser(
        description="Build a per-gene splice-structure table (internal exons + A3SS/A5SS "
                    "competition) from a GENCODE GTF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--gtf", required=True, type=expand_path, help="GENCODE GTF (optionally gzipped).")
    p.add_argument("-o", "--out-prefix", required=True, type=expand_path,
                   help="Output stem; writes <stem>.exons.parquet, <stem>.competition.parquet, "
                        "<stem>.prep_manifest.json.")
    p.add_argument("--gene-type", nargs="+", default=None,
                   help="gene biotype(s) to keep (e.g. protein_coding lncRNA). Default: ALL.")
    p.add_argument("--gene-type-attr", default="gene_type",
                   help="GTF attribute naming the biotype ('gene_type' GENCODE / 'gene_biotype' Ensembl).")
    p.add_argument("--require-basic", action="store_true", help="Keep only transcripts tagged 'basic'.")
    p.add_argument("--include-non-primary", action="store_true",
                   help="Include non-primary contigs instead of the primary-chroms whitelist.")
    return p.parse_args()


def main() -> None:
    """CLI: parse the GTF, flatten to frames, write parquet + manifest."""
    args = parse_args()
    t0 = time.time()
    logger.info("cmd: build_contrast_structure --gtf %s -o %s", args.gtf, args.out_prefix)
    gene_types = set(args.gene_type) if args.gene_type else None

    genes = iter_gene_structure(
        args.gtf, gene_types=gene_types, require_basic=args.require_basic,
        primary_only=not args.include_non_primary, gene_type_attr=args.gene_type_attr,
    )
    exons_df, comp_df, counts = structure_to_frames(genes)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # NOTE: plain string-append (not Path.with_suffix, which would strip a dotted stem
    # such as ".GRCh37" from the prefix).
    exons_path = Path(f"{out_prefix}.exons.parquet")
    comp_path = Path(f"{out_prefix}.competition.parquet")
    manifest_path = Path(f"{out_prefix}.prep_manifest.json")
    exons_df.write_parquet(exons_path)
    comp_df.write_parquet(comp_path)

    manifest = {
        "gtf": str(args.gtf),
        "gene_type_filter": sorted(gene_types) if gene_types else "ALL",
        "gene_type_attr": args.gene_type_attr,
        "require_basic": args.require_basic,
        "primary_only": not args.include_non_primary,
        "exons_parquet": str(exons_path),
        "competition_parquet": str(comp_path),
        "counts": counts,
        "build_seconds": round(time.time() - t0, 1),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("counts: %s", json.dumps(counts))
    logger.info("wrote %s (%d rows), %s (%d rows), %s in %.1fs",
                exons_path.name, exons_df.height, comp_path.name, comp_df.height,
                manifest_path.name, time.time() - t0)


if __name__ == "__main__":
    main()
