#!/usr/bin/env python3
"""Convert GENCODE lncRNA exon junctions to SpliceAI-style training tables."""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import polars as pl

logger = logging.getLogger("convert_gencode_lncRNA_to_spliceai")

ATTR_RE = re.compile(r'(\S+) "([^"]*)"')
PRIMARY_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY", "chrM"}
CHROM_ORDER = {
    chrom: idx
    for idx, chrom in enumerate([f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"])
}
COLS = ["gene", "paralog", "chrom", "strand", "start", "end", "jn_start", "jn_end"]


def expand_path(path: str | Path) -> Path:
    """Expand ``~`` and environment variables in a filesystem path."""
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def parse_attrs(raw: str) -> dict[str, str | list[str]]:
    """Parse a GTF attribute field, keeping repeated ``tag`` values as a list."""
    attrs: dict[str, str | list[str]] = {}
    tags: list[str] = []
    for key, value in ATTR_RE.findall(raw):
        if key == "tag":
            tags.append(value)
        else:
            attrs[key] = value
    if tags:
        attrs["tag"] = tags
    return attrs


def get_attr(attrs: dict[str, str | list[str]], key: str, default: str = "") -> str:
    """Return one scalar GTF attribute value."""
    value = attrs.get(key, default)
    if isinstance(value, list):
        return ",".join(value)
    return value


def has_tag(attrs: dict[str, str | list[str]], tag: str) -> bool:
    """Return True if a GTF record contains the requested repeated ``tag``."""
    value = attrs.get("tag", [])
    if isinstance(value, str):
        return value == tag
    return tag in value


def chrom_sort_key(chrom: str) -> tuple[int, str]:
    """Return a human-natural chromosome sort key."""
    return (CHROM_ORDER.get(chrom, len(CHROM_ORDER)), chrom)


def open_text(path: Path):
    """Open plain or gzip-compressed text."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def read_base_genes(path: Path | None) -> set[str]:
    """Return gene names already present in a base SpliceAI table."""
    if path is None:
        return set()
    df = pl.read_csv(path, separator="\t", has_header=False, columns=[0], new_columns=["gene"])
    return set(df["gene"].to_list())


def load_paralog_symbols(path: Path) -> tuple[set[str], set[str]]:
    """Load a BioMart paralog export and build the symbol-join lookup sets.

    Parameters
    ----------
    path : Path
        BioMart TSV (optionally gzipped) with columns ``"Gene name"`` and
        ``"Human paralogue gene stable ID"``. One row per (gene, paralogue)
        pair; the paralogue column is empty for genes without a paralogue.

    Returns
    -------
    universe_symbols : set of str
        Every non-empty ``Gene name`` in the export (the "in Ensembl" universe).
    has_paralog_symbols : set of str
        Gene names with at least one non-empty ``Human paralogue gene stable ID``.
    """
    gene_col = "Gene name"
    par_col = "Human paralogue gene stable ID"
    df = pl.read_csv(path, separator="\t", infer_schema_length=0, columns=[gene_col, par_col])
    universe = {s for s in df[gene_col].to_list() if s}
    with_par = df.filter(pl.col(par_col).is_not_null() & (pl.col(par_col) != ""))
    has_paralog = {s for s in with_par[gene_col].to_list() if s}
    return universe, has_paralog


def transcript_passes(
    attrs: dict[str, str | list[str]],
    gene_type: str,
    require_basic: bool,
    canonical_only: bool,
) -> bool:
    """Return True if a transcript/exon row belongs to the selected gene type."""
    if get_attr(attrs, "gene_type") != gene_type:
        return False
    if require_basic and not has_tag(attrs, "basic"):
        return False
    if canonical_only and not has_tag(attrs, "Ensembl_canonical"):
        return False
    return True


def parse_gencode_with_gene_ids(
    gtf_path: Path,
    gene_type: str,
    require_basic: bool,
    canonical_only: bool,
    primary_only: bool,
) -> tuple[
    dict[str, dict[str, object]],
    dict[str, tuple[set[int], set[int]]],
    dict[str, tuple[int, int]],
    Counter[str],
]:
    """Parse GENCODE and return gene metadata, per-gene junction boundary sets, and
    the Ensembl_canonical transcript span (start, end) per gene."""
    genes: dict[str, dict[str, object]] = {}
    tx_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    canonical_tx: dict[str, tuple[int, int]] = {}
    counts: Counter[str] = Counter()

    with open_text(gtf_path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, _source, feature, start_s, end_s, _score, strand, _frame, raw_attrs = fields
            attrs = parse_attrs(raw_attrs)
            if primary_only and chrom not in PRIMARY_CHROMS:
                counts["non_primary_feature"] += 1
                continue
            if get_attr(attrs, "gene_type") != gene_type:
                continue

            gid = get_attr(attrs, "gene_id").split(".")[0]
            gene_name = get_attr(attrs, "gene_name", gid)
            start, end = int(start_s), int(end_s)
            if feature == "gene":
                genes[gid] = {
                    "gene_id": gid,
                    "gene_name": gene_name,
                    "gene_type": get_attr(attrs, "gene_type"),
                    "chrom": chrom,
                    "strand": strand,
                    "start": start,
                    "end": end,
                }
                counts["candidate_genes"] += 1
                continue

            if feature == "transcript":
                # Ensembl_canonical span seeds --tx-boundary canonical; capture it
                # regardless of require_basic/canonical_only (those gate exon reads).
                if has_tag(attrs, "Ensembl_canonical"):
                    canonical_tx[gid] = (start, end)
                    counts["canonical_transcripts"] += 1
                continue

            if feature != "exon" or not transcript_passes(
                attrs,
                gene_type=gene_type,
                require_basic=require_basic,
                canonical_only=canonical_only,
            ):
                continue
            tid = get_attr(attrs, "transcript_id")
            if not tid:
                counts["exon_without_transcript_id"] += 1
                continue
            tx_exons[(gid, tid)].append((start, end))
            counts["selected_exons"] += 1

    gene_sites: dict[str, tuple[set[int], set[int]]] = defaultdict(lambda: (set(), set()))
    for (gid, _tid), exons in tx_exons.items():
        exons_sorted = sorted(set(exons))
        if len(exons_sorted) < 2:
            counts["single_exon_transcripts"] += 1
            continue
        starts, ends = gene_sites[gid]
        for left, right in zip(exons_sorted, exons_sorted[1:]):
            starts.add(left[1])
            ends.add(right[0])
            counts["junctions"] += 1
        counts["spliced_transcripts"] += 1

    counts["selected_transcripts"] = len(tx_exons)
    return genes, gene_sites, canonical_tx, counts


def build_rows(
    genes: dict[str, dict[str, object]],
    gene_sites: dict[str, tuple[set[int], set[int]]],
    base_genes: set[str],
    canonical_tx: dict[str, tuple[int, int]] | None = None,
    tx_boundary: str = "gene",
    universe_symbols: set[str] | None = None,
    has_paralog_symbols: set[str] | None = None,
) -> tuple[list[tuple[object, ...]], list[dict[str, object]], Counter[str], Counter[str]]:
    """Build 8-column table rows and a per-gene audit table.

    Parameters
    ----------
    genes, gene_sites, base_genes
        Gene metadata, pooled per-gene junction boundary sets, and gene names
        to skip as base-table duplicates (as before).
    canonical_tx : dict, optional
        ``gene_id -> (start, end)`` Ensembl_canonical transcript span, used only
        when ``tx_boundary == "canonical"``.
    tx_boundary : {"gene", "canonical"}, default "gene"
        Seed for ``tx_start``/``tx_end``. ``"gene"`` reproduces the original
        gene-feature span; ``"canonical"`` seeds from the canonical transcript
        span (falling back to the gene span when a gene has no canonical tag).
        Either seed is then expanded over the pooled junctions so no site is
        lost.
    universe_symbols, has_paralog_symbols : set, optional
        Symbol-join lookups from :func:`load_paralog_symbols`. When
        ``has_paralog_symbols`` is given, ``paralog = 1`` iff the gene symbol
        has a paralogue (else ``0``, the legacy default when ``None``).

    Returns
    -------
    rows, audit, status_counts, metrics
        ``metrics`` collects paralog / boundary counts over *selected* rows.
    """
    canonical_tx = canonical_tx or {}
    rows: list[tuple[object, ...]] = []
    audit: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()
    metrics: Counter[str] = Counter()

    for gid, meta in genes.items():
        starts, ends = gene_sites.get(gid, (set(), set()))
        gene_name = str(meta["gene_name"])
        status = "selected"
        if not starts or not ends:
            status = "no_splice_sites"
        elif gene_name in base_genes:
            status = "base_gene_duplicate"

        # --- seed the tx window from the requested boundary source ---
        gene_start, gene_end = int(meta["start"]), int(meta["end"])
        if tx_boundary == "canonical":
            span = canonical_tx.get(gid)
            if span is not None:
                seed_start, seed_end = span
                boundary_source = "canonical"
            else:
                seed_start, seed_end = gene_start, gene_end
                boundary_source = "gene_fallback"
        else:
            seed_start, seed_end = gene_start, gene_end
            boundary_source = "gene"

        tx_start, tx_end = seed_start, seed_end
        if starts and ends:
            min_site = min(min(starts), min(ends))
            max_site = max(max(starts), max(ends))
            if tx_boundary == "canonical":
                # A canonical seed can sit downstream of a pooled minor-isoform
                # junction; guard the lower bound by one base so the outermost
                # site stays inside the keep filter ``ts <= jn-1``. (The upper
                # bound needs no guard: ``jn-1 < te`` holds once te >= max_site.)
                tx_start = min(seed_start, min_site - 1)
            else:
                # byte-identical to the GRCh38/v46 gene-span tables.
                tx_start = min(seed_start, min_site)
            tx_end = max(seed_end, max_site)

        # --- paralog flag by gene symbol (BioMart join) ---
        paralog = 1 if (has_paralog_symbols is not None and gene_name in has_paralog_symbols) else 0

        if status == "selected":
            jn_start = ",".join(str(x) for x in sorted(starts)) + ","
            jn_end = ",".join(str(x) for x in sorted(ends)) + ","
            rows.append(
                (
                    gene_name,
                    paralog,
                    meta["chrom"],
                    meta["strand"],
                    tx_start,
                    tx_end,
                    jn_start,
                    jn_end,
                )
            )
            metrics[f"n_paralog{paralog}"] += 1
            if universe_symbols is not None and gene_name not in universe_symbols:
                metrics["n_not_in_ensembl"] += 1
            if tx_boundary == "canonical":
                metrics[
                    "canonical_used" if boundary_source == "canonical"
                    else "canonical_fallback_gene_span"
                ] += 1
                if tx_start < seed_start or tx_end > seed_end:
                    metrics["expanded_beyond_canonical"] += 1

        status_counts[status] += 1
        audit.append(
            {
                "gene_id": gid,
                "gene_name": gene_name,
                "gene_type": meta["gene_type"],
                "chrom": meta["chrom"],
                "strand": meta["strand"],
                "tx_start": tx_start,
                "tx_end": tx_end,
                "n_jn_start": len(starts),
                "n_jn_end": len(ends),
                "paralog": paralog,
                "boundary_source": boundary_source,
                "status": status,
            }
        )

    rows.sort(key=lambda row: (chrom_sort_key(str(row[2])), int(row[4]), int(row[5]), str(row[0])))
    return rows, audit, status_counts, metrics


def write_splice_table(rows: Iterable[tuple[object, ...]], path: Path) -> None:
    """Write headerless 8-column SpliceAI rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for row in rows:
            handle.write("\t".join(str(value) for value in row) + "\n")


def write_combined_table(base_table: Path, add_table: Path, out: Path) -> None:
    """Write ``base_table`` followed by ``add_table`` into ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as dest, open(base_table) as base, open(add_table) as add:
        dest.writelines(base)
        dest.writelines(add)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtf", required=True, type=expand_path, help="GENCODE GTF (optionally gzipped).")
    parser.add_argument("--out", required=True, type=expand_path, help="Output lncRNA table.")
    parser.add_argument("--annotation-out", required=True, type=expand_path, help="Audit TSV.")
    parser.add_argument("--summary-out", required=True, type=expand_path, help="Summary TSV.")
    parser.add_argument("--base-table", type=expand_path, default=None, help="Base table to exclude.")
    parser.add_argument("--combined-out", type=expand_path, default=None, help="Base + lncRNA table.")
    parser.add_argument("--gene-type", default="lncRNA", help="GENCODE gene_type to keep.")
    parser.add_argument("--require-basic", action="store_true", help="Keep only basic transcripts.")
    parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="Keep only Ensembl_canonical transcripts.",
    )
    parser.add_argument(
        "--include-non-primary",
        action="store_true",
        help="Include non-primary contigs instead of chr1-22/X/Y/M only.",
    )
    parser.add_argument(
        "--tx-boundary",
        choices=["gene", "canonical"],
        default="gene",
        help="Seed tx_start/tx_end from the gene-feature span (default) or the "
        "Ensembl_canonical transcript span, then expand over pooled junctions "
        "to keep every site.",
    )
    parser.add_argument(
        "--paralog-table",
        type=expand_path,
        default=None,
        help="BioMart paralog TSV (symbol join). paralog=1 for symbols with a "
        "paralogue; default (unset) keeps paralog=0 for all genes.",
    )
    return parser.parse_args()


def main() -> None:
    """Convert GENCODE lncRNA splice sites to table outputs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    t0 = time.time()
    logger.info("cwd=%s", os.getcwd())
    logger.info("gtf=%s gene_type=%s require_basic=%s canonical_only=%s tx_boundary=%s paralog_table=%s",
                args.gtf, args.gene_type, args.require_basic, args.canonical_only,
                args.tx_boundary, args.paralog_table)

    universe_symbols: set[str] | None = None
    has_paralog_symbols: set[str] | None = None
    if args.paralog_table is not None:
        universe_symbols, has_paralog_symbols = load_paralog_symbols(args.paralog_table)
        logger.info("paralog table: %d universe symbols, %d with >=1 paralog",
                    len(universe_symbols), len(has_paralog_symbols))

    base_genes = read_base_genes(args.base_table)
    logger.info("loaded %d base genes", len(base_genes))
    genes, gene_sites, canonical_tx, parse_counts = parse_gencode_with_gene_ids(
        args.gtf,
        gene_type=args.gene_type,
        require_basic=args.require_basic,
        canonical_only=args.canonical_only,
        primary_only=not args.include_non_primary,
    )
    logger.info("loaded %d candidate genes, %d spliced-gene entries, %d canonical transcripts",
                len(genes), len(gene_sites), len(canonical_tx))

    rows, audit, status_counts, metrics = build_rows(
        genes,
        gene_sites,
        base_genes,
        canonical_tx=canonical_tx,
        tx_boundary=args.tx_boundary,
        universe_symbols=universe_symbols,
        has_paralog_symbols=has_paralog_symbols,
    )
    write_splice_table(rows, args.out)
    pl.DataFrame(audit).write_csv(args.annotation_out, separator="\t")

    if args.combined_out is not None:
        if args.base_table is None:
            raise ValueError("--combined-out requires --base-table")
        write_combined_table(args.base_table, args.out, args.combined_out)

    summary_rows = [
        {"section": "input", "label": "base_genes", "count": len(base_genes)},
        {"section": "output", "label": "selected_rows", "count": len(rows)},
    ]
    if args.combined_out is not None:
        summary_rows.append(
            {"section": "output", "label": "combined_rows", "count": len(base_genes) + len(rows)}
        )
    for key, value in sorted(parse_counts.items()):
        summary_rows.append({"section": "parse", "label": key, "count": value})
    for key, value in sorted(status_counts.items()):
        summary_rows.append({"section": "status", "label": key, "count": value})
    for key, value in sorted(metrics.items()):
        summary_rows.append({"section": "metrics", "label": key, "count": value})
    pl.DataFrame(summary_rows).write_csv(args.summary_out, separator="\t")

    if args.paralog_table is not None:
        logger.info("paralog: n_paralog0=%d n_paralog1=%d n_not_in_ensembl=%d",
                    metrics.get("n_paralog0", 0), metrics.get("n_paralog1", 0),
                    metrics.get("n_not_in_ensembl", 0))
    if args.tx_boundary == "canonical":
        logger.info("tx_boundary=canonical: canonical_used=%d fallback_gene_span=%d expanded_beyond_canonical=%d",
                    metrics.get("canonical_used", 0),
                    metrics.get("canonical_fallback_gene_span", 0),
                    metrics.get("expanded_beyond_canonical", 0))
    logger.info("wrote lncRNA table: %s (%d rows)", args.out, len(rows))
    if args.combined_out is not None:
        logger.info("wrote combined table: %s", args.combined_out)
    logger.info("wrote audit: %s", args.annotation_out)
    logger.info("wrote summary: %s", args.summary_out)
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
