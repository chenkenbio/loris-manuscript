#!/usr/bin/env python3
r"""Build a per-site splice BED directly from a GENCODE GTF.

This is the in-repo, self-contained ``GTF -> bed.gz`` builder that produces the
training input consumed by :class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset`.
It replaces a two-stage, cross-repo chain (``GTF -> 8-col SpliceAI table`` in
``cisplice-data`` then ``table -> bed.gz`` via ``tsplice``); the intermediate
8-column table is unnecessary because junctions derived from a gene's *own*
pooled exons already lie inside the gene span, so the old ``ts <= jn-1 < te``
keep-filter is a no-op.

Output BED (8 tab-separated columns, ``#``-comment header, bgzip'd + tabix'd,
sorted by ``(chrom, start, end)``, ``end - start == 1``)::

    #chrom  start  end  gene_name  donor/acceptor  strand  paralog  gene_type

The first 7 columns are exactly the contract the consumer requires (it reads
``fields[:7]`` and only checks ``len(fields) >= 7``); the trailing ``gene_type``
column is extra metadata that tabix and the consumer both ignore.

Coordinate / strand convention (ported verbatim from the validated
``tsplice/scripts/spliceai_dataset_to_bed.py`` and
``convert_gencode_lncRNA_to_spliceai.py``):

- Per gene, pool every selected transcript's exons; for each adjacent exon pair
  ``(left, right)`` in genomic order the junction boundaries are ``left.end``
  (a ``jn_start``) and ``right.start`` (a ``jn_end``), both GENCODE **1-based**.
- The 0-based site coordinate is ``jn - 1`` and the BED interval is
  ``(coord, coord + 1)``.
- ``+`` strand: ``jn_start`` = **donor**, ``jn_end`` = **acceptor**;
  ``-`` strand: swapped. A coordinate that is both donor and acceptor (across
  different introns) emits **both** rows -- type information is never collapsed.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pysam

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

#: GTF attribute ``key "value"`` matcher (ported from convert_gencode...).
ATTR_RE = re.compile(r'(\S+) "([^"]*)"')

#: Primary assembly contigs; non-primary contigs are dropped unless requested.
PRIMARY_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY", "chrM"}

#: BED column-header line (8 columns; ``#`` makes tabix treat it as metadata).
HEADER = "#chrom\tstart\tend\tgene_name\tdonor/acceptor\tstrand\tparalog\tgene_type"

#: 9-column header used when an ``--ortholog-table`` adds the trailing ``ortholog`` flag.
HEADER_ORTHOLOG = HEADER + "\tortholog"


@dataclass
class GeneJunctions:
    """Pooled splice-junction boundaries for one gene.

    Attributes
    ----------
    gene_name : str
        GENCODE ``gene_name`` (emitted as the BED ``gene_name`` column).
    chrom : str
        Contig the gene sits on.
    strand : {"+", "-"}
        Gene strand; drives the donor/acceptor assignment.
    gene_type : str
        GENCODE ``gene_type`` (emitted as the trailing BED column).
    jn_start : set of int
        1-based ``left.exon_end`` boundaries pooled over all selected transcripts.
    jn_end : set of int
        1-based ``right.exon_start`` boundaries pooled over all selected transcripts.
    """

    gene_name: str
    chrom: str
    strand: str
    gene_type: str
    jn_start: set[int] = field(default_factory=set)
    jn_end: set[int] = field(default_factory=set)


def expand_path(path: str | Path) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def open_text(path: str):
    """Open plain or gzip-compressed text for reading."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def parse_attrs(raw: str) -> dict[str, str | list[str]]:
    """Parse a GTF attribute field, keeping repeated ``tag`` values as a list.

    Parameters
    ----------
    raw : str
        The raw 9th GTF column (``key "value"; ...``).

    Returns
    -------
    dict
        Attribute mapping; repeated ``tag`` keys collapse into a list under
        ``"tag"``.
    """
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
    """Return one scalar GTF attribute value (joining a repeated key with commas)."""
    value = attrs.get(key, default)
    if isinstance(value, list):
        return ",".join(value)
    return value


def has_tag(attrs: dict[str, str | list[str]], tag: str) -> bool:
    """Return True if a GTF record carries the requested repeated ``tag``."""
    value = attrs.get("tag", [])
    if isinstance(value, str):
        return value == tag
    return tag in value


def load_paralog_symbols(path: str) -> set[str]:
    """Load a BioMart paralog export and return symbols with >=1 paralogue.

    Parameters
    ----------
    path : str
        BioMart TSV (optionally gzipped) with columns ``"Gene name"`` and
        ``"Human paralogue gene stable ID"`` (one row per (gene, paralogue)
        pair; the paralogue column is empty for genes without a paralogue).

    Returns
    -------
    set of str
        Gene names having at least one non-empty paralogue stable ID. A gene
        symbol in this set gets ``paralog = 1`` in the output BED.
    """
    gene_col = "Gene name"
    par_col = "Human paralogue gene stable ID"
    has_paralog: set[str] = set()
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or gene_col not in reader.fieldnames or par_col not in reader.fieldnames:
            raise ValueError(
                f"{path}: expected columns {gene_col!r} and {par_col!r}, got {reader.fieldnames!r}"
            )
        for row in reader:
            gene = (row.get(gene_col) or "").strip()
            paralogue = (row.get(par_col) or "").strip()
            if gene and paralogue:
                has_paralog.add(gene)
    return has_paralog


#: Candidate header names for the query-species gene-symbol column in an ortholog TSV.
_ORTHO_GENE_COLS = ("external_gene_name", "Gene name", "gene_name")
#: Candidate header names for the human-ortholog gene-ID column.
_ORTHO_HUMAN_COLS = (
    "hsapiens_homolog_ensembl_gene",
    "Human gene stable ID",
    "hsapiens_homolog_ensembl_gene_id",
)


def _resolve_col(fieldnames: Sequence[str] | None, candidates: tuple[str, ...], path: str) -> str:
    """Return the first header in ``fieldnames`` matching a candidate (case-insensitive)."""
    if not fieldnames:
        raise ValueError(f"{path}: no header row found")
    lut = {f.lower(): f for f in fieldnames}
    for cand in candidates:
        if cand.lower() in lut:
            return lut[cand.lower()]
    raise ValueError(f"{path}: none of {candidates!r} present in columns {fieldnames!r}")


def load_ortholog_symbols(path: str) -> set[str]:
    """Load a BioMart ortholog export and return symbols with >=1 human ortholog.

    Mirrors :func:`load_paralog_symbols` but for a cross-species ortholog table. The
    query-species gene-symbol column and the human-ortholog gene-ID column are
    resolved by header alias (BioMart may emit either internal attribute names such
    as ``external_gene_name`` / ``hsapiens_homolog_ensembl_gene`` or human-readable
    display names such as ``Gene name`` / ``Human gene stable ID``).

    Parameters
    ----------
    path : str
        Ortholog TSV (optionally gzipped); one row per (gene, ortholog) pair, the
        ortholog column empty for genes without a human ortholog.

    Returns
    -------
    set of str
        Query-species gene symbols with at least one non-empty human ortholog gene
        ID. A gene symbol in this set gets ``ortholog = 1`` in the output BED.
    """
    has_ortholog: set[str] = set()
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        gene_col = _resolve_col(reader.fieldnames, _ORTHO_GENE_COLS, path)
        human_col = _resolve_col(reader.fieldnames, _ORTHO_HUMAN_COLS, path)
        for row in reader:
            gene = (row.get(gene_col) or "").strip()
            homolog = (row.get(human_col) or "").strip()
            if gene and homolog:
                has_ortholog.add(gene)
    return has_ortholog


def iter_gene_junctions(
    gtf: str,
    gene_types: set[str] | None = None,
    require_basic: bool = False,
    canonical_only: bool = False,
    primary_only: bool = True,
    primary_chroms: set[str] | None = None,
    gene_type_attr: str = "gene_type",
) -> dict[str, GeneJunctions]:
    """Parse a GENCODE GTF into pooled per-gene splice-junction boundaries.

    Exons of every selected transcript of a gene are pooled; adjacent exon pairs
    (in genomic order) contribute a ``left.end`` (``jn_start``) and a
    ``right.start`` (``jn_end``) boundary. Single-exon transcripts contribute
    nothing. Gene metadata (``chrom``, ``strand``, ``gene_name``, ``gene_type``)
    is taken from the exon records themselves, so no ``gene`` feature line is
    required.

    Parameters
    ----------
    gtf : str
        Path to a GENCODE GTF (optionally gzipped).
    gene_types : set of str, optional
        GENCODE ``gene_type`` values to keep. ``None`` (default) keeps **all**
        gene types.
    require_basic : bool, default False
        Keep only transcripts tagged ``basic``.
    canonical_only : bool, default False
        Keep only transcripts tagged ``Ensembl_canonical``.
    primary_only : bool, default True
        Drop features on non-primary contigs (anything outside ``primary_chroms``).
    primary_chroms : set of str, optional
        Contig whitelist used when ``primary_only`` is True. ``None`` (default) uses
        the human :data:`PRIMARY_CHROMS` (``chr1..22, X, Y, M``); pass e.g. the mouse
        set ``chr1..19, X, Y, M`` for other species.
    gene_type_attr : str, default "gene_type"
        GTF attribute key naming the gene biotype. GENCODE uses ``gene_type``
        (default, keeps human/mouse runs byte-identical); Ensembl primate GTFs use
        ``gene_biotype``. Drives both the ``gene_types`` keep-filter and the value
        stored in each :class:`GeneJunctions`.

    Returns
    -------
    dict of str to GeneJunctions
        Keyed by unversioned ``gene_id``; only genes with >=1 pooled junction
        are included.
    """
    primary_set = PRIMARY_CHROMS if primary_chroms is None else primary_chroms
    tx_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    meta: dict[str, tuple[str, str, str, str]] = {}
    counts: Counter[str] = Counter()

    with open_text(gtf) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, _source, feature, start_s, end_s, _score, strand, _frame, raw_attrs = fields
            if feature != "exon":
                continue
            if primary_only and chrom not in primary_set:
                counts["non_primary_exon"] += 1
                continue
            attrs = parse_attrs(raw_attrs)
            gene_type = get_attr(attrs, gene_type_attr)
            if gene_types is not None and gene_type not in gene_types:
                continue
            if require_basic and not has_tag(attrs, "basic"):
                continue
            if canonical_only and not has_tag(attrs, "Ensembl_canonical"):
                continue
            tid = get_attr(attrs, "transcript_id")
            if not tid:
                counts["exon_without_transcript_id"] += 1
                continue
            gid = get_attr(attrs, "gene_id").split(".")[0]
            gene_name = get_attr(attrs, "gene_name", gid)
            meta.setdefault(gid, (chrom, strand, gene_name, gene_type))
            tx_exons[(gid, tid)].append((int(start_s), int(end_s)))
            counts["selected_exons"] += 1

    genes: dict[str, GeneJunctions] = {}
    for (gid, _tid), exons in tx_exons.items():
        exons_sorted = sorted(set(exons))
        if len(exons_sorted) < 2:
            counts["single_exon_transcripts"] += 1
            continue
        chrom, strand, gene_name, gene_type = meta[gid]
        gj = genes.get(gid)
        if gj is None:
            gj = GeneJunctions(gene_name=gene_name, chrom=chrom, strand=strand, gene_type=gene_type)
            genes[gid] = gj
        for left, right in zip(exons_sorted, exons_sorted[1:]):
            gj.jn_start.add(left[1])
            gj.jn_end.add(right[0])
            counts["junctions"] += 1
        counts["spliced_transcripts"] += 1

    counts["genes_with_sites"] = len(genes)
    counts["selected_transcripts"] = len(tx_exons)
    logger.info(
        "parsed GTF: %d selected exons, %d selected transcripts (%d spliced, %d single-exon), "
        "%d junctions over %d genes",
        counts["selected_exons"], counts["selected_transcripts"], counts["spliced_transcripts"],
        counts["single_exon_transcripts"], counts["junctions"], counts["genes_with_sites"],
    )
    return genes


def sites_from_junctions(
    genes: dict[str, GeneJunctions],
    paralog_lookup: set[str] | None = None,
    ortholog_lookup: set[str] | None = None,
) -> list[tuple[str, int, int, str, str, str, int, str, int]]:
    """Flatten pooled junctions into per-site BED rows.

    Parameters
    ----------
    genes : dict of str to GeneJunctions
        Output of :func:`iter_gene_junctions`.
    paralog_lookup : set of str, optional
        Gene symbols with a paralogue (from :func:`load_paralog_symbols`). A
        gene whose ``gene_name`` is in this set gets ``paralog = 1``; the default
        (``None``) assigns ``paralog = 0`` to every gene.
    ortholog_lookup : set of str, optional
        Gene symbols with a human ortholog (from :func:`load_ortholog_symbols`). A
        gene whose ``gene_name`` is in this set gets ``ortholog = 1``; the default
        (``None``) assigns ``ortholog = 0`` to every gene. The trailing ``ortholog``
        element is only written to the BED when an ortholog table is supplied (see
        :func:`write_bed`).

    Returns
    -------
    list of tuple
        One ``(chrom, start, end, gene_name, site_type, strand, paralog,
        gene_type, ortholog)`` row per splice site, where ``start = jn - 1``,
        ``end = jn`` and ``site_type`` is ``"donor"`` or ``"acceptor"``.
    """
    rows: list[tuple[str, int, int, str, str, str, int, str, int]] = []
    for gj in genes.values():
        if gj.strand == "+":
            donor_coords, acceptor_coords = gj.jn_start, gj.jn_end
        elif gj.strand == "-":
            donor_coords, acceptor_coords = gj.jn_end, gj.jn_start
        else:
            raise ValueError(f"gene {gj.gene_name!r}: unknown strand {gj.strand!r}")
        paralog = 1 if (paralog_lookup is not None and gj.gene_name in paralog_lookup) else 0
        ortholog = 1 if (ortholog_lookup is not None and gj.gene_name in ortholog_lookup) else 0
        for jn in donor_coords:
            coord = jn - 1
            rows.append((gj.chrom, coord, coord + 1, gj.gene_name, "donor", gj.strand, paralog, gj.gene_type, ortholog))
        for jn in acceptor_coords:
            coord = jn - 1
            rows.append((gj.chrom, coord, coord + 1, gj.gene_name, "acceptor", gj.strand, paralog, gj.gene_type, ortholog))
    return rows


def write_bed(
    rows: list[tuple[str, int, int, str, str, str, int, str, int]],
    output: str,
    header: bool = True,
    with_ortholog: bool = False,
) -> None:
    """Sort rows and write a bgzip-compressed, tabix-indexed 8- (or 9-) column BED.

    Parameters
    ----------
    rows : list of tuple
        Per-site rows from :func:`sites_from_junctions`.
    output : str
        Destination ``.bed.gz`` path; a ``.tbi`` index is written alongside.
    header : bool, default True
        If True, prepend the ``#``-prefixed column-header line (tabix skips it).
    with_ortholog : bool, default False
        If True, write the trailing 9th ``ortholog`` column (and the 9-column
        header). Default keeps the original 8-column layout byte-for-byte, so runs
        without an ortholog table are unchanged.
    """
    rows = sorted(rows, key=lambda r: (r[0], r[1], r[2]))

    plain = output[:-3] if output.endswith(".gz") else output + ".bed"
    with open(plain, "w") as fh:
        if header:
            fh.write((HEADER_ORTHOLOG if with_ortholog else HEADER) + "\n")
        for chrom, start, end, gene, site_type, strand, par, gene_type, ortholog in rows:
            base = f"{chrom}\t{start}\t{end}\t{gene}\t{site_type}\t{strand}\t{par}\t{gene_type}"
            fh.write(f"{base}\t{ortholog}\n" if with_ortholog else f"{base}\n")

    # bgzip + tabix (BED preset), mirroring tsplice's spliceai_dataset_to_bed.write_bed.
    pysam.tabix_compress(plain, output, force=True)
    os.remove(plain)
    pysam.tabix_index(output, preset="bed", force=True, keep_original=True)
    logger.info("wrote %s (+ .tbi), %d rows", output, len(rows))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Build a per-site splice BED directly from a GENCODE GTF.")
    parser.add_argument("--gtf", required=True, type=expand_path, help="GENCODE GTF (optionally gzipped).")
    parser.add_argument("-o", "--output", required=True, type=expand_path, help="Output .bed.gz path.")
    parser.add_argument(
        "--gene-type",
        nargs="+",
        default=None,
        help="gene biotype(s) to keep (e.g. protein_coding lncRNA). Default: ALL types.",
    )
    parser.add_argument(
        "--gene-type-attr",
        default="gene_type",
        help="GTF attribute naming the gene biotype: 'gene_type' (GENCODE, default) or "
        "'gene_biotype' (Ensembl primate GTFs). Default keeps human/mouse runs byte-identical.",
    )
    parser.add_argument("--require-basic", action="store_true", help="Keep only transcripts tagged 'basic'.")
    parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="Keep only Ensembl_canonical transcripts.",
    )
    parser.add_argument(
        "--include-non-primary",
        action="store_true",
        help="Include non-primary contigs instead of the primary-chroms whitelist.",
    )
    parser.add_argument(
        "--primary-chroms",
        nargs="+",
        default=None,
        help="Primary-contig whitelist (space-separated). Default: human "
        "chr1-22/X/Y/M. For mouse pass chr1..19 chrX chrY chrM.",
    )
    parser.add_argument(
        "--paralog-table",
        type=expand_path,
        default=None,
        help="BioMart paralog TSV (symbol join). paralog=1 for symbols with a "
        "paralogue; default (unset) keeps paralog=0 for all genes.",
    )
    parser.add_argument(
        "--ortholog-table",
        type=expand_path,
        default=None,
        help="BioMart ortholog TSV (symbol join). Adds a 9th 'ortholog' column: "
        "ortholog=1 for symbols with >=1 human ortholog. Default (unset) keeps the "
        "8-column layout.",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Suppress the leading #-prefixed column-header line.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point: build one splice BED from a GENCODE GTF."""
    args = parse_args()
    t0 = time.time()
    logger.info("cwd: %s", os.getcwd())
    logger.info("cmd: %s", " ".join(sys.argv))
    gene_types = set(args.gene_type) if args.gene_type is not None else None
    primary_chroms = set(args.primary_chroms) if args.primary_chroms is not None else None
    logger.info(
        "gtf=%s gene_type=%s gene_type_attr=%s require_basic=%s canonical_only=%s primary_only=%s "
        "primary_chroms=%s paralog_table=%s ortholog_table=%s",
        args.gtf, "ALL" if gene_types is None else sorted(gene_types), args.gene_type_attr,
        args.require_basic, args.canonical_only, not args.include_non_primary,
        "human-default" if primary_chroms is None else sorted(primary_chroms),
        args.paralog_table, args.ortholog_table,
    )

    paralog_lookup: set[str] | None = None
    if args.paralog_table is not None:
        paralog_lookup = load_paralog_symbols(args.paralog_table)
        logger.info("paralog table: %d symbols with >=1 paralogue", len(paralog_lookup))

    ortholog_lookup: set[str] | None = None
    if args.ortholog_table is not None:
        ortholog_lookup = load_ortholog_symbols(args.ortholog_table)
        logger.info("ortholog table: %d symbols with >=1 human ortholog", len(ortholog_lookup))

    genes = iter_gene_junctions(
        args.gtf,
        gene_types=gene_types,
        require_basic=args.require_basic,
        canonical_only=args.canonical_only,
        primary_only=not args.include_non_primary,
        primary_chroms=primary_chroms,
        gene_type_attr=args.gene_type_attr,
    )
    rows = sites_from_junctions(genes, paralog_lookup=paralog_lookup, ortholog_lookup=ortholog_lookup)
    logger.info("built %d splice-site rows over %d genes", len(rows), len(genes))

    type_counts = Counter(r[7] for r in rows)
    for gene_type, n in sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        logger.info("  gene_type %-24s %d sites", gene_type, n)
    if ortholog_lookup is not None:
        n_ortho = sum(1 for r in rows if r[8] == 1)
        logger.info("  ortholog=1 sites: %d / %d", n_ortho, len(rows))

    write_bed(rows, args.output, header=not args.no_header, with_ortholog=ortholog_lookup is not None)
    logger.info("done in %.2f s", time.time() - t0)


if __name__ == "__main__":
    main()
