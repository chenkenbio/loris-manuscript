#!/usr/bin/env python3
r"""Build an internal, fully-CDS exon manifest from a GENCODE GTF (base env).

The probe needs exons that (a) are flanked by introns on *both* sides -- so they carry
a real donor **and** acceptor -- and (b) are entirely coding, so a single clean reading
frame runs across the body. This script finds them and validates the frame:

1. Parse the GTF (reusing ``build_splice_bed.py``'s attribute idioms) collecting, per
   protein-coding transcript, its exon spans and CDS spans.
2. An exon is a **candidate** if, in at least one transcript, it is *internal* (neither
   the genomically-first nor -last exon of that transcript) **and** *fully CDS* (a CDS
   record's span equals the exon span exactly -- which excludes UTR-bearing and
   start/stop-codon exons, whose CDS is partial or absent).
3. De-duplicate candidates by ``(chrom, start, end, strand)``.
4. Shuffle the candidate pool with ``--seed`` and validate each against the ORF
   codon-phase track (:func:`_phase.fetch_phase` + :func:`shuffle_sequence.shuffleable_region`),
   recording region geometry and a ``status`` (``kept`` or a reject reason). An exon is
   ``kept`` only if its codon-test span (:func:`shuffle_sequence.codon_test_span`, the region
   trimmed so both ``±1`` shifts keep the margin) still holds ``--min-shuffle-codons``
   codons -- else ``too_few_codons`` -- so the scorer never skips a kept exon. Stop once
   ``--n`` kept exons are found (``--n <= 0`` validates the whole pool).

The manifest lists **every examined exon** (kept and rejected) so the selection is fully
reproducible; ``run_shuffle_test.py`` scores the ``status == "kept"`` rows.

Env: base ``$HOME/opt/miniforge3/bin/python`` (needs ``h5py`` + ``numpy``; no torch).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # release repo root (loris)
from _phase import fetch_phase  # noqa: E402
from loris.shuffle import (  # noqa: E402
    DEFAULT_MARGIN,
    ShuffleRegion,
    codon_test_span,
    shuffleable_region,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

#: Primary assembly contigs (human); features elsewhere are dropped.
PRIMARY_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY", "chrM"}

#: default minimum codons in the codon-test span (matches run_shuffle_test.py).
MIN_SHUFFLE_CODONS = 10

MANIFEST_COLUMNS = [
    "exon_id", "gene_name", "gene_type", "chrom", "strand",
    "exon_start", "exon_end", "exon_len", "n_transcripts",
    "first_codon_start", "region_start", "region_len", "n_shuffle_codons", "status",
]


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def open_text(path: str):
    """Open plain or gzip-compressed text for reading."""
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def get_attr(raw: str, key: str) -> str:
    """Return one scalar GTF attribute value (empty string if absent).

    A minimal single-key extractor (the GTF ``key "value"`` grammar); the shuffle
    probe never needs the repeated-``tag`` handling of ``build_splice_bed.parse_attrs``.
    """
    marker = key + ' "'
    i = raw.find(marker)
    if i < 0:
        return ""
    i += len(marker)
    j = raw.find('"', i)
    return raw[i:j] if j >= 0 else ""


def has_tag(raw: str, tag: str) -> bool:
    """Return True if the raw attribute field carries ``tag "<tag>"``."""
    return f'tag "{tag}"' in raw


def parse_gtf(
    gtf: str,
    gene_types: set[str],
    require_basic: bool,
    canonical_only: bool,
    primary_only: bool,
) -> tuple[dict, dict, dict]:
    """Collect per-transcript exon spans, CDS spans and metadata from a GENCODE GTF.

    Parameters
    ----------
    gtf : str
        Path to a GENCODE GTF (optionally gzipped).
    gene_types : set of str
        ``gene_type`` values to keep (e.g. ``{"protein_coding"}``).
    require_basic, canonical_only : bool
        Keep only transcripts tagged ``basic`` / ``Ensembl_canonical``, respectively.
    primary_only : bool
        Drop features on non-primary contigs.

    Returns
    -------
    tuple of dict
        ``(tx_exons, tx_cds, tx_meta)`` keyed by ``transcript_id``: exon spans (list of
        1-based ``(start, end)``), CDS spans (set of 1-based ``(start, end)``), and
        ``(chrom, strand, gene_name, gene_type)`` metadata.
    """
    tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tx_cds: dict[str, set[tuple[int, int]]] = defaultdict(set)
    tx_meta: dict[str, tuple[str, str, str, str]] = {}
    counts: Counter[str] = Counter()

    with open_text(gtf) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, _src, feature, start_s, end_s, _score, strand, _frame, raw = fields
            if feature not in ("exon", "CDS"):
                continue
            if primary_only and chrom not in PRIMARY_CHROMS:
                continue
            if gene_types and get_attr(raw, "gene_type") not in gene_types:
                continue
            if require_basic and not has_tag(raw, "basic"):
                continue
            if canonical_only and not has_tag(raw, "Ensembl_canonical"):
                continue
            tid = get_attr(raw, "transcript_id")
            if not tid:
                continue
            span = (int(start_s), int(end_s))
            if feature == "exon":
                tx_exons[tid].append(span)
                tx_meta.setdefault(
                    tid, (chrom, strand, get_attr(raw, "gene_name"), get_attr(raw, "gene_type"))
                )
                counts["exon_lines"] += 1
            else:
                tx_cds[tid].add(span)
                counts["cds_lines"] += 1

    logger.info("parsed GTF: %d exon lines, %d CDS lines over %d transcripts",
                counts["exon_lines"], counts["cds_lines"], len(tx_exons))
    return tx_exons, tx_cds, tx_meta


def collect_candidates(tx_exons: dict, tx_cds: dict, tx_meta: dict) -> list[dict]:
    """Flatten transcripts into unique internal, fully-CDS candidate exons.

    Parameters
    ----------
    tx_exons, tx_cds, tx_meta : dict
        Output of :func:`parse_gtf`.

    Returns
    -------
    list of dict
        One row per unique exon (0-based half-open ``exon_start`` / ``exon_end``) with
        ``chrom, strand, gene_name, gene_type`` and ``n_transcripts`` (in how many
        transcripts it is internal + fully CDS).
    """
    seen: dict[tuple, dict] = {}
    for tid, exons in tx_exons.items():
        if len(exons) < 3:                       # need >=1 exon on each side to be internal
            continue
        chrom, strand, gene_name, gene_type = tx_meta[tid]
        cds = tx_cds.get(tid, set())
        exons_sorted = sorted(set(exons))
        for start1, end1 in exons_sorted[1:-1]:  # internal = drop genomic first & last
            if (start1, end1) not in cds:        # fully CDS = a CDS span equals the exon
                continue
            key = (chrom, start1 - 1, end1, strand)
            row = seen.get(key)
            if row is None:
                seen[key] = {
                    "exon_id": f"{chrom}:{start1 - 1}-{end1}({strand})",
                    "gene_name": gene_name,
                    "gene_type": gene_type,
                    "chrom": chrom,
                    "strand": strand,
                    "exon_start": start1 - 1,     # 0-based half-open
                    "exon_end": end1,
                    "exon_len": end1 - start1 + 1,
                    "n_transcripts": 1,
                }
            else:
                row["n_transcripts"] += 1
    logger.info("collected %d unique internal fully-CDS candidate exons", len(seen))
    return list(seen.values())


def validate_candidates(
    candidates: list[dict],
    orf: h5py.File,
    margin: int,
    min_shuffle_codons: int,
    n_keep: int,
    seed: int,
) -> list[dict]:
    """Phase-validate candidates (shuffled by ``seed``) until ``n_keep`` are kept.

    Parameters
    ----------
    candidates : list of dict
        Candidate exon rows from :func:`collect_candidates`.
    orf : h5py.File
        Open ORF codon-phase track.
    margin, min_shuffle_codons : int
        Passed to :func:`shuffle_sequence.shuffleable_region`; ``min_shuffle_codons`` must
        also hold inside the codon-test span (:func:`shuffle_sequence.codon_test_span`).
    n_keep : int
        Stop after this many kept exons (``<= 0`` validates the whole pool).
    seed : int
        Seed for the candidate-order shuffle (reproducible selection).

    Returns
    -------
    list of dict
        Every *examined* candidate, augmented with ``first_codon_start``,
        ``region_start``, ``region_len``, ``n_shuffle_codons`` and ``status``. The
        prefix up to the ``n_keep``-th kept exon (in shuffled order).
    """
    order = np.random.default_rng(seed).permutation(len(candidates))
    examined: list[dict] = []
    n_kept = 0
    reasons: Counter[str] = Counter()
    for idx in order:
        row = dict(candidates[idx])
        track = fetch_phase(orf, row["chrom"], row["exon_start"], row["exon_end"], row["strand"])
        reg = shuffleable_region(track.phase, margin=margin, min_shuffle_codons=min_shuffle_codons)
        if reg.status == "kept":
            a, b = codon_test_span(reg.region_start, reg.region_end, reg.exon_len, margin)
            if (b - a) // 3 < min_shuffle_codons:
                reg = ShuffleRegion(reg.exon_len, reg.first_codon_start, 0, 0, 0, "too_few_codons")
        row.update(
            first_codon_start=reg.first_codon_start,
            region_start=reg.region_start,
            region_len=reg.region_len,
            n_shuffle_codons=reg.n_shuffle_codons,
            status=reg.status,
        )
        examined.append(row)
        reasons[reg.status] += 1
        if reg.status == "kept":
            n_kept += 1
            if 0 < n_keep <= n_kept:
                break
    logger.info("examined %d candidates -> %d kept; status breakdown: %s",
                len(examined), n_kept, dict(reasons))
    return examined


def write_manifest(rows: list[dict], out_path: str) -> None:
    """Write the exon manifest TSV (one row per examined candidate)."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row[c] for c in MANIFEST_COLUMNS})
    logger.info("wrote manifest %s (%d rows)", out_path, len(rows))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gtf", type=expand_path,
                   default=f"{home}/db/gencode/GRCh38/v46/gencode.v46.annotation.gtf.gz",
                   help="GENCODE GTF (optionally gzipped).")
    p.add_argument("--orf-h5", type=expand_path,
                   default=f"{home}/Documents/cisplice/cisplice-data/data/ORF/gencode.v46.ORF.GRCh38.h5",
                   help="GENCODE ORF codon-phase HDF5.")
    p.add_argument("-o", "--out", type=expand_path, default="results/exons.manifest.tsv",
                   help="output exon manifest TSV.")
    p.add_argument("--gene-type", nargs="+", default=["protein_coding"],
                   help="gene_type(s) to keep (default: protein_coding).")
    p.add_argument("--require-basic", action="store_true", help="keep only 'basic'-tagged transcripts.")
    p.add_argument("--canonical-only", action="store_true", help="keep only Ensembl_canonical transcripts.")
    p.add_argument("--include-non-primary", action="store_true", help="keep non-primary contigs too.")
    p.add_argument("-n", "--n", type=int, default=20,
                   help="number of KEPT exons to select (<=0 = validate the whole pool).")
    p.add_argument("--margin", type=int, default=DEFAULT_MARGIN,
                   help=f"exonic bp protected at each junction (default {DEFAULT_MARGIN}).")
    p.add_argument("--min-shuffle-codons", type=int, default=MIN_SHUFFLE_CODONS,
                   help="minimum codons in the codon-test span to keep an exon "
                        f"(default {MIN_SHUFFLE_CODONS}).")
    p.add_argument("--seed", type=int, default=0, help="seed for the candidate-order shuffle.")
    return p.parse_args()


def main() -> None:
    """CLI entry point: build one internal fully-CDS exon manifest."""
    args = parse_args()
    t0 = time.time()
    logger.info("cwd: %s", os.getcwd())
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("gtf=%s orf=%s n=%d margin=%d min_codons=%d seed=%d",
                args.gtf, args.orf_h5, args.n, args.margin, args.min_shuffle_codons, args.seed)

    tx_exons, tx_cds, tx_meta = parse_gtf(
        args.gtf, set(args.gene_type), args.require_basic, args.canonical_only,
        primary_only=not args.include_non_primary,
    )
    candidates = collect_candidates(tx_exons, tx_cds, tx_meta)
    if not candidates:
        raise SystemExit("no internal fully-CDS candidate exons found -- check GTF / filters")

    with h5py.File(args.orf_h5, "r") as orf:
        rows = validate_candidates(
            candidates, orf, args.margin, args.min_shuffle_codons, args.n, args.seed
        )
    write_manifest(rows, args.out)

    n_kept = sum(1 for r in rows if r["status"] == "kept")
    logger.info("done in %.2f s: %d kept / %d examined", time.time() - t0, n_kept, len(rows))


if __name__ == "__main__":
    main()
