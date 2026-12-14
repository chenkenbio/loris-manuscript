#!/usr/bin/env python3
"""Convert an 8-column SpliceAI dataset table to a per-site splice BED.

The training dataset stores splice labels as per-base tokens, discarding each
site's explicit genomic coordinate and donor/acceptor identity. This script
flattens an 8-column ``*_dataset.{build}.txt`` table into a sorted, bgzip'd,
tabix-indexed BED where every row is a single 1-bp splice site::

    chrom  start  end  gene_name  donor/acceptor  strand  paralog

with ``end - start == 1``.

Coordinate / strand convention (replicated verbatim from the canonical parser
:meth:`tsplice.data.splice_table.SpliceTable._parse`, ``splice_table.py:90-97``):

- Input columns: ``gene, paralog, chrom, strand, tx_start, tx_end, jn_starts,
  jn_ends``.
- Junction lists (cols 7/8) are **1-based**; the 0-based splice-site coord is
  ``jn - 1``. ``tx_start``/``tx_end`` are **0-based half-open** ``[ts, te)``.
- Strand-dependent type: ``+`` -> col7 (``jn_start``) = donor, col8
  (``jn_end``) = acceptor; ``-`` -> swapped.
- Keep only sites with ``ts <= jn-1 < te``.

We do **not** import :class:`SpliceTable`: it collapses donor/acceptor conflicts
to IGNORE (lossy). Here a coord that is both donor and acceptor across different
introns emits **both** rows, so no type information is lost.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import time

import pysam

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

HEADER = "#chrom\tstart\tend\tgene_name\tdonor/acceptor\tstrand\tparalog"


def parse_sites(path: str) -> list[tuple[str, int, int, str, str, str, int]]:
    """Parse an 8-column SpliceAI table into per-site BED rows.

    Parameters
    ----------
    path : str
        Path to an 8-column ``*_dataset.txt`` table (gene, paralog, chrom,
        strand, tx_start, tx_end, jn_starts, jn_ends).

    Returns
    -------
    list of tuple
        One ``(chrom, start, end, gene_name, site_type, strand, paralog)`` tuple
        per splice site, where ``start = jn - 1``, ``end = jn`` and ``site_type``
        is ``"donor"`` or ``"acceptor"``. Deduplicated per ``(gene, type)``;
        donor/acceptor conflicts emit both a donor and an acceptor row.
    """
    rows: list[tuple[str, int, int, str, str, str, int]] = []
    n_genes = 0
    with open(path) as fh:
        for line in fh:
            g, par, chrom, strand, ts, te, jns, jne = line.rstrip("\n").split("\t")
            n_genes += 1
            ts, te = int(ts), int(te)
            par = int(par)

            # --- canonical convention, mirrors SpliceTable._parse (splice_table.py:90-97) ---
            jn_start = [int(x) for x in jns.split(",") if x]
            jn_end = [int(x) for x in jne.split(",") if x]
            if strand == "+":
                donor_coords, acceptor_coords = jn_start, jn_end
            else:
                donor_coords, acceptor_coords = jn_end, jn_start
            donor = {c - 1 for c in donor_coords if ts <= c - 1 < te}
            acceptor = {c - 1 for c in acceptor_coords if ts <= c - 1 < te}
            # --- end replicated block (conflicts kept as both, not collapsed) ---

            for coord in donor:
                rows.append((chrom, coord, coord + 1, g, "donor", strand, par))
            for coord in acceptor:
                rows.append((chrom, coord, coord + 1, g, "acceptor", strand, par))

    logger.info("parsed %d genes -> %d splice-site rows", n_genes, len(rows))
    return rows


def write_bed(
    rows: list[tuple[str, int, int, str, str, str, int]],
    output: str,
    header: bool = True,
) -> None:
    """Sort rows and write a bgzip-compressed, tabix-indexed BED.

    Parameters
    ----------
    rows : list of tuple
        Per-site rows from :func:`parse_sites`.
    output : str
        Destination ``.bed.gz`` path; a ``.tbi`` index is written alongside.
    header : bool, default True
        If True, prepend a single ``#``-prefixed column-header line (tabix skips
        ``#`` lines as metadata).
    """
    rows = sorted(rows, key=lambda r: (r[0], r[1], r[2]))

    plain = output[:-3] if output.endswith(".gz") else output + ".bed"
    with open(plain, "w") as fh:
        if header:
            fh.write(HEADER + "\n")
        for chrom, start, end, gene, site_type, strand, par in rows:
            fh.write(f"{chrom}\t{start}\t{end}\t{gene}\t{site_type}\t{strand}\t{par}\n")

    # bgzip + tabix (BED preset); reuse pysam, as splicemap.py does for its BEDs.
    pysam.tabix_compress(plain, output, force=True)
    os.remove(plain)
    pysam.tabix_index(output, preset="bed", force=True, keep_original=True)
    logger.info("wrote %s (+ .tbi), %d rows", output, len(rows))


def main() -> None:
    """CLI entry point: convert one table to a BED."""
    parser = argparse.ArgumentParser(description="Convert a SpliceAI table to a per-site splice BED.")
    parser.add_argument("input", help="8-column *_dataset.{build}.txt table")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output .bed.gz (default: input with .txt -> .bed.gz)",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="suppress the leading #-prefixed column-header line",
    )
    args = parser.parse_args()

    inp = os.path.expanduser(args.input)
    if args.output is not None:
        out = os.path.expanduser(args.output)
    elif inp.endswith(".txt"):
        out = inp[:-4] + ".bed.gz"
    else:
        out = inp + ".bed.gz"

    t0 = time.time()
    logger.info("cwd: %s", os.getcwd())
    logger.info("input:  %s", inp)
    logger.info("output: %s", out)

    rows = parse_sites(inp)
    write_bed(rows, out, header=not args.no_header)

    logger.info("done in %.2f s", time.time() - t0)


if __name__ == "__main__":
    main()
