#!/usr/bin/env python3
"""COMPUTE: codon phase of splice junctions, split into constitutive vs alternative.

One dataset per run (``--dataset``):

* ``spliceai_gtex`` (hg19, chr1-22): SpliceAI ``canonical_dataset.txt`` intron chain
  union raw GTEx junctions (``gtex_junctions/chr*.csv.gz``). A raw junction is kept
  when both endpoints are in that gene's site sets in ``gtex_dataset.txt`` and it lies
  within tx_start..tx_end. Reading frames come from GENCODE v50lift37 (protein-coding,
  ``remap_status "full_contig"``).
* ``gencode_v50`` (GRCh38, chr1-22/X/Y): every exon-exon junction of GENCODE v50
  protein-coding transcripts; reading frames from the same GTF.

Readthrough transcripts are excluded from both annotations. Coordinates: ``left`` =
last base of the left exon, ``right`` = first base of the right exon (1-based).

A junction is **alternative** if another junction of the same gene overlaps its
intron interval (shared donor/acceptor, exon skipping, mutually exclusive exons),
otherwise **constitutive**. Phase (0 = ABC|abc, 1 = ABCa|bc, 2 = ABCab|c) is set by
the first rule that applies:

1. ``cds_pair``: the junction joins two adjacent CDS of a protein-coding transcript;
   phase = (3 - downstream_CDS.frame) % 3.
2. ``donor_cds`` / ``acceptor_cds``: the donor (else acceptor) base lies in a CDS on
   the same chrom/strand; phase = 1-based codon position % 3 (donor) or codon
   position - 1 (acceptor).
3. ``noncoding``: neither; the junction is excluded from the phase fractions.

Ensembl_canonical transcripts win ties, then the most common phase.

``canonical`` flags junctions that are CDS-CDS introns of an Ensembl_canonical
transcript; they form a fourth count group (``canonical``, main-figure set) next to
all / constitutive / alternative (supplementary, all sites).

Release copy: the GTF is a CLI arg (``--gtf``: v50lift37 for ``spliceai_gtex``, v50
primary assembly for ``gencode_v50``), the SpliceAI / GTEx junction folder too
(``--junc-dir``, ``spliceai_gtex`` only); default outputs under
``<repo>/runs/periodicity/fig1_codon_phase/compute/``.

Outputs (``--outdir``, default ``data/compute/``): ``<dataset>.junctions.parquet``,
``<dataset>.phase_counts.tsv`` (Wilson 95% CIs) and ``<dataset>.compute.log``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from statsmodels.stats.proportion import proportion_confint

# release copy: fig1 style constants inlined; the GTF / junction folder come from the CLI
HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs" / "periodicity" / HERE.name  # default outputs (git-ignored)
PHASES: tuple[int, ...] = (0, 1, 2)

LOGGER = logging.getLogger("compute_junction_phase")

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
DATASETS: dict[str, dict] = {
    "spliceai_gtex": {
        "gtf": "gencode.v50lift37.annotation.gtf.gz",  # --gtf
        "lift37": True,
        "chroms": AUTOSOMES,  # raw GTEx junctions cover chr1-22 only
    },
    "gencode_v50": {
        "gtf": "gencode.v50.primary_assembly.annotation.gtf.gz",  # --gtf
        "lift37": False,
        "chroms": AUTOSOMES + ["chrX", "chrY"],
    },
}
JUNC_DIR = Path("junctions")  # --junc-dir (spliceai_gtex)
GZIP = shutil.which("pigz") or "gzip"
KEYS = ["chrom", "strand", "left", "right"]
GTF_SCHEMA = {
    "chrom": pl.Utf8, "feature": pl.Utf8, "start": pl.Int64, "end": pl.Int64,
    "strand": pl.Utf8, "frame": pl.Utf8, "attr": pl.Utf8,
}
# Keep protein-coding transcript/exon/CDS lines only (columns 1,3,4,5,7,8,9).
AWK_PROG = (
    r'($3=="transcript" || $3=="exon" || $3=="CDS") '
    r'&& index($9, "transcript_type \"protein_coding\"") '
    r'{print $1,$3,$4,$5,$7,$8,$9}'
)
CDS_BIN = 1000  # bin size for the position-in-CDS join


def setup_logging(log_path: Path) -> None:
    """Log to stderr and ``log_path`` with timestamps."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    LOGGER.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, mode="w")):
        handler.setFormatter(fmt)
        LOGGER.addHandler(handler)


def pct(a: int, b: int) -> str:
    """Format ``a / b`` as ``'a / b (x.xx%)'``."""

    return f"{a:,} / {b:,} ({100 * a / max(b, 1):.2f}%)"


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #
def read_annotation(gtf: Path, chroms: list[str], lift37: bool) -> pl.DataFrame:
    """Stream a GENCODE GTF and return exon/CDS rows of kept protein-coding transcripts.

    Parameters
    ----------
    gtf
        GENCODE ``*.gtf.gz``.
    chroms
        Chromosomes to keep.
    lift37
        If True, keep only transcripts with ``remap_status "full_contig"``.

    Returns
    -------
    pl.DataFrame
        Columns ``chrom, feature, start, end, strand, frame, gene_id,
        transcript_id, canonical`` (``frame`` is null for exons).
    """

    gz = subprocess.Popen([GZIP, "-dc", str(gtf)], stdout=subprocess.PIPE)
    awk = subprocess.Popen(["awk", "-F", "\t", "-v", "OFS=\t", AWK_PROG],
                           stdin=gz.stdout, stdout=subprocess.PIPE)
    gz.stdout.close()  # type: ignore[union-attr]
    out = awk.communicate()[0]
    if gz.wait() or awk.returncode:
        raise RuntimeError(f"failed to stream {gtf}")
    df = pl.read_csv(io.BytesIO(out), separator="\t", has_header=False,
                     quote_char=None, schema=GTF_SCHEMA)
    df = df.filter(pl.col("chrom").is_in(chroms)).with_columns(
        gene_id=pl.col("attr").str.extract(r'gene_id "([^"]+)"'),
        transcript_id=pl.col("attr").str.extract(r'transcript_id "([^"]+)"'),
    )

    tx = df.filter(pl.col("feature") == "transcript").select(
        "transcript_id",
        canonical=pl.col("attr").str.contains('tag "Ensembl_canonical"', literal=True),
        readthrough=pl.col("attr").str.contains('tag "readthrough_transcript"', literal=True),
        remap=pl.col("attr").str.extract(r'remap_status "([^"]+)"'),
    )
    keep = ~pl.col("readthrough")
    if lift37:
        keep &= pl.col("remap") == "full_contig"
    kept = tx.filter(keep)
    LOGGER.info("%s: protein-coding transcripts kept %s (readthrough %d%s)",
                gtf.name, pct(kept.height, tx.height), tx["readthrough"].sum(),
                f", remap_status counts {dict(tx['remap'].value_counts().iter_rows())}"
                if lift37 else "")

    feats = (
        df.filter(pl.col("feature") != "transcript")
        .join(kept.select("transcript_id", "canonical"), on="transcript_id")
        .with_columns(pl.col("frame").cast(pl.Int64, strict=False))  # "." -> null
        .drop("attr")
    )
    LOGGER.info("exon rows %d, CDS rows %d",
                feats.filter(pl.col("feature") == "exon").height,
                feats.filter(pl.col("feature") == "CDS").height)
    return feats


def adjacent_pairs(feats: pl.DataFrame) -> pl.DataFrame:
    """Pair each feature with the next one of the same transcript (genomic order).

    Adds ``left`` (= feature end), ``right`` (= next start), ``next_end`` and
    ``next_frame``.
    """

    return (
        feats.sort("transcript_id", "start")
        .with_columns(
            right=pl.col("start").shift(-1).over("transcript_id"),
            next_end=pl.col("end").shift(-1).over("transcript_id"),
            next_frame=pl.col("frame").shift(-1).over("transcript_id"),
        )
        .filter(pl.col("right").is_not_null())
        .with_columns(left=pl.col("end"))
    )


def pick_phase(cand: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Pick one phase per ``keys``: canonical first, then the most common phase.

    Returns ``keys + [phase, n_phases]`` where ``n_phases`` counts distinct
    candidate phases (``> 1`` = ambiguous, resolved by the priority).
    """

    n_phases = cand.group_by(keys).agg(n_phases=pl.col("phase").n_unique())
    best = (
        cand.group_by(keys + ["canonical", "phase"]).len()
        .sort(keys + ["canonical", "len", "phase"],
              descending=[False] * len(keys) + [True, True, False])
        .unique(keys, keep="first", maintain_order=True)
        .select(keys + ["phase"])
    )
    return best.join(n_phases, on=keys)


def coding_intron_phase(feats: pl.DataFrame) -> pl.DataFrame:
    """Rule 1: phase of every adjacent CDS-CDS pair, one row per intron.

    Also logs a same-transcript check of the rule-2 formula: the donor base's codon
    position in the upstream CDS must give the same phase (expect 0 mismatches).
    """

    plus = pl.col("strand") == "+"
    pairs = adjacent_pairs(feats.filter(pl.col("feature") == "CDS")).with_columns(
        # downstream CDS in translation sense: right one on +, left one on -
        phase=(3 - pl.when(plus).then("next_frame").otherwise("frame")) % 3,
        # donor = last base of the upstream CDS: left CDS end on +, right CDS start on -
        donor_cp0=pl.when(plus)
        .then(pl.col("end") - pl.col("start") - pl.col("frame") + 3)
        .otherwise(pl.col("next_end") - pl.col("next_frame") - pl.col("right") + 3) % 3,
    )
    n_bad = pairs.filter(pl.col("phase") != (pl.col("donor_cp0") + 1) % 3).height
    LOGGER.info("phase formula check, same transcript (frame vs donor codon position) "
                "mismatches: %s", pct(n_bad, pairs.height))
    return pick_phase(pairs, KEYS)


def base_phase(junc: pl.DataFrame, cds: pl.DataFrame, side: str) -> pl.DataFrame:
    """Rule 2: phase implied by the codon position of the donor or acceptor base.

    Parameters
    ----------
    junc
        Unique junctions (``KEYS``).
    cds
        CDS rows (``chrom, strand, start, end, frame, canonical``).
    side
        ``"donor"`` (last exonic base of the upstream exon) or ``"acceptor"``
        (first exonic base of the downstream exon).

    Returns
    -------
    pl.DataFrame
        ``KEYS + [phase, n_phases]`` for junctions whose base lies in a CDS.
    """

    plus = pl.col("strand") == "+"
    pos = (pl.when(plus).then("left").otherwise("right") if side == "donor"
           else pl.when(plus).then("right").otherwise("left"))
    q = junc.select(KEYS).with_columns(pos=pos).with_columns(bin=pl.col("pos") // CDS_BIN)
    binned = (
        cds.select("chrom", "strand", "start", "end", "frame", "canonical").unique()
        .with_columns(bin=pl.int_ranges(pl.col("start") // CDS_BIN,
                                        pl.col("end") // CDS_BIN + 1))
        .explode("bin")
    )
    hit = (
        q.join(binned, on=["chrom", "strand", "bin"])
        .filter(pl.col("pos").is_between(pl.col("start"), pl.col("end")))
        # 0-based codon position in translation sense (+3 keeps the modulo positive)
        .with_columns(cp0=pl.when(plus)
                      .then(pl.col("pos") - pl.col("start") - pl.col("frame") + 3)
                      .otherwise(pl.col("end") - pl.col("frame") - pl.col("pos") + 3) % 3)
        .with_columns(phase=(pl.col("cp0") + 1) % 3 if side == "donor" else pl.col("cp0"))
    )
    return pick_phase(hit, KEYS)


# --------------------------------------------------------------------------- #
# Junction sets
# --------------------------------------------------------------------------- #
def read_spliceai_table(path: Path, chroms: list[str]) -> pl.DataFrame:
    """Read a SpliceAI ``*_dataset.txt`` with exon-end/start lists as Int64 lists."""

    cols = ["gene", "paralog", "chrom", "strand", "tx_start", "tx_end", "jn_start", "jn_end"]
    to_list = lambda c: pl.col(c).str.strip_chars_end(",").str.split(",").cast(pl.List(pl.Int64))  # noqa: E731
    return (
        pl.read_csv(path, separator="\t", has_header=False, new_columns=cols)
        .filter(pl.col("chrom").is_in(chroms))
        .with_columns(to_list("jn_start"), to_list("jn_end"))
    )


def read_raw_gtex(chrom: str) -> pl.DataFrame:
    """Read ``left,right,gene,strand`` of one raw GTEx junction file (or empty)."""

    path = JUNC_DIR / "gtex_junctions" / f"{chrom}.csv.gz"
    schema = {"left": pl.Int64, "right": pl.Int64, "gene": pl.Utf8, "strand": pl.Int64}
    if not path.exists():
        return pl.DataFrame(schema=schema | {"chrom": pl.Utf8})
    cmd = f"{GZIP} -dc {shlex.quote(str(path))} | cut -d, -f1-4"
    out = subprocess.run(cmd, shell=True, capture_output=True, check=True).stdout
    return pl.read_csv(io.BytesIO(out), schema=schema).with_columns(chrom=pl.lit(chrom))


def spliceai_junctions(chroms: list[str], annotated: pl.DataFrame) -> pl.DataFrame:
    """Canonical intron chain union site-consistent raw GTEx junctions.

    Parameters
    ----------
    chroms
        Chromosomes to use.
    annotated
        v50lift37 annotated introns (``KEYS``), used only for a sanity log.

    Returns
    -------
    pl.DataFrame
        ``KEYS + [gene, source]`` with ``source`` in {canonical, gtex}.
    """

    can = read_spliceai_table(JUNC_DIR / "canonical_dataset.txt", chroms)
    gtex = read_spliceai_table(JUNC_DIR / "gtex_dataset.txt", chroms)
    can_j = (
        can.select("gene", "chrom", "strand", left="jn_start", right="jn_end")
        .explode("left", "right").unique().with_columns(source=pl.lit("canonical"))
    )
    LOGGER.info("canonical: %d genes, %d introns", can.height, can_j.height)

    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = pl.concat(list(pool.map(read_raw_gtex, chroms)))
    LOGGER.info("raw GTEx junction rows: %d (%d genes)", raw.height, raw["gene"].n_unique())

    genes = gtex.select("gene", "chrom", gstrand="strand", tx_start="tx_start", tx_end="tx_end")
    left_sites = gtex.select("gene", "chrom", left="jn_start").explode("left").unique()
    right_sites = gtex.select("gene", "chrom", right="jn_end").explode("right").unique()
    m = raw.join(genes, on=["gene", "chrom"])
    LOGGER.info("raw rows whose gene is in gtex_dataset: %s; gtex_dataset genes without raw rows: %d",
                pct(m.height, raw.height),
                genes.join(raw.select("gene", "chrom").unique(), on=["gene", "chrom"],
                           how="anti").height)
    strand_ok = (pl.col("strand") == 1) == (pl.col("gstrand") == "+")
    LOGGER.info("raw strand mismatches vs gene: %d", m.filter(~strand_ok).height)
    kept = (
        m.filter(strand_ok
                 & (pl.col("left") >= pl.col("tx_start")) & (pl.col("right") <= pl.col("tx_end")))
        .join(left_sites, on=["gene", "chrom", "left"], how="semi")
        .join(right_sites, on=["gene", "chrom", "right"], how="semi")
        .select("gene", "chrom", "left", "right", strand="gstrand")
    )
    LOGGER.info("raw junctions with both endpoints in gene site sets: %d", kept.height)

    # --- sanity: coordinates of canonical introns vs raw GTEx and v50lift37 --------
    n_raw = can_j.join(raw, on=["chrom", "left", "right"], how="semi").height
    LOGGER.info("canonical introns found as raw GTEx (left,right): %s", pct(n_raw, can_j.height))
    n_ann = can_j.join(annotated, on=KEYS, how="semi").height
    LOGGER.info("canonical introns that are v50lift37 annotated introns: %s",
                pct(n_ann, can_j.height))

    junc = pl.concat([
        can_j.select(KEYS + ["gene", "source"]),
        kept.join(can_j, on=["gene"] + KEYS, how="anti")
        .select(KEYS + ["gene"]).with_columns(source=pl.lit("gtex")),
    ])
    # --- pairing coverage: gtex_dataset sites used by >=1 junction ----------------
    for name, sites, col in (("left", left_sites, "left"), ("right", right_sites, "right")):
        used = sites.join(junc.select("gene", "chrom", col), on=["gene", "chrom", col],
                          how="semi").height
        LOGGER.info("gtex_dataset %s sites used by >=1 junction: %s", name, pct(used, sites.height))
    return junc


def gencode_junctions(introns: pl.DataFrame) -> pl.DataFrame:
    """All annotated exon-exon junctions of protein-coding transcripts, per gene."""

    return (
        introns.select(KEYS + [pl.col("gene_id").alias("gene")]).unique()
        .with_columns(source=pl.lit("annotated"))
    )


# --------------------------------------------------------------------------- #
# AS class, phase, counts
# --------------------------------------------------------------------------- #
def classify_as(junc: pl.DataFrame) -> pl.DataFrame:
    """Flag junctions whose intron overlaps another junction of the same gene.

    Intron interval = ``[left + 1, right - 1]``. After sorting by start within a
    gene, interval *i* overlaps another iff an earlier interval ends at/after its
    start or the next interval starts at/before its end.
    """

    g = ["chrom", "gene"]
    return (
        junc.with_columns(istart=pl.col("left") + 1, iend=pl.col("right") - 1)
        .sort(g + ["istart", "iend"])
        .with_columns(
            prev_end=pl.col("iend").cum_max().shift(1).over(g),
            next_start=pl.col("istart").shift(-1).over(g),
        )
        .with_columns(
            as_class=pl.when(((pl.col("prev_end") >= pl.col("istart"))
                              | (pl.col("next_start") <= pl.col("iend"))).fill_null(False))
            .then(pl.lit("alternative")).otherwise(pl.lit("constitutive"))
        )
        .drop("istart", "iend", "prev_end", "next_start")
    )


def assign_phase(junc: pl.DataFrame, coding: pl.DataFrame, cds: pl.DataFrame) -> pl.DataFrame:
    """Apply the phase rules to unique junctions; logs rule counts and a consistency check."""

    j = junc.select(KEYS).unique()
    r1 = j.join(coding.select(KEYS + ["phase"]), on=KEYS, how="inner")
    donor = base_phase(j, cds, "donor")
    acceptor = base_phase(j, cds, "acceptor")
    LOGGER.info("rule-1 intron ambiguities (>1 phase among transcripts): %d",
                coding.join(j, on=KEYS, how="semi").filter(pl.col("n_phases") > 1).height)
    LOGGER.info("donor-base ambiguities: %d; acceptor-base ambiguities: %d",
                donor.filter(pl.col("n_phases") > 1).height,
                acceptor.filter(pl.col("n_phases") > 1).height)

    chk = r1.join(donor.select(KEYS + [pl.col("phase").alias("p_donor")]), on=KEYS)
    # Differs from the same-transcript check only where isoforms read the donor
    # base in different frames (rule 2 then prefers the canonical frame).
    LOGGER.info("rule-1 vs rule-2 donor phase, across transcripts, disagreements: %s",
                pct(chk.filter(pl.col("phase") != pl.col("p_donor")).height, chk.height))

    out = (
        j.join(r1.rename({"phase": "p1"}), on=KEYS, how="left")
        .join(donor.select(KEYS + [pl.col("phase").alias("p2d")]), on=KEYS, how="left")
        .join(acceptor.select(KEYS + [pl.col("phase").alias("p2a")]), on=KEYS, how="left")
        .with_columns(
            phase=pl.coalesce("p1", "p2d", "p2a").cast(pl.Int8),
            phase_rule=pl.when(pl.col("p1").is_not_null()).then(pl.lit("cds_pair"))
            .when(pl.col("p2d").is_not_null()).then(pl.lit("donor_cds"))
            .when(pl.col("p2a").is_not_null()).then(pl.lit("acceptor_cds"))
            .otherwise(pl.lit("noncoding")),
        )
        .select(KEYS + ["phase", "phase_rule"])
    )
    return junc.join(out, on=KEYS)


def phase_counts(junc: pl.DataFrame) -> pl.DataFrame:
    """Phase counts/fractions (Wilson 95% CI) for all / constitutive / alternative
    and the Ensembl_canonical coding introns (``canonical``)."""

    rows = []
    for group in ("all", "constitutive", "alternative", "canonical"):
        if group == "all":
            sub = junc
        elif group == "canonical":
            sub = junc.filter(pl.col("canonical"))
        else:
            sub = junc.filter(pl.col("as_class") == group)
        coding = sub.filter(pl.col("phase").is_not_null())
        n = coding.height
        for p in PHASES:
            c = coding.filter(pl.col("phase") == p).height
            lo, hi = proportion_confint(c, n, alpha=0.05, method="wilson") if n else (None, None)
            rows.append({"group": group, "phase": p, "count": c,
                         "fraction": c / n if n else None, "ci_low": lo, "ci_high": hi,
                         "n_group": n, "n_noncoding": sub.height - n})
    return pl.DataFrame(rows)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--chroms", default=None,
                        help="comma-separated chromosome subset (smoke tests)")
    parser.add_argument("--outdir", default=str(RUNS / "compute"))
    parser.add_argument("--gtf", required=True,
                        help="GENCODE GTF of the dataset (DATASETS[...]['gtf'] names the file)")
    parser.add_argument("--junc-dir", default=None,
                        help="spliceai_gtex only: folder with canonical_dataset.txt, "
                        "gtex_dataset.txt and gtex_junctions/chr*.csv.gz")
    args = parser.parse_args()
    if args.dataset == "spliceai_gtex" and args.junc_dir is None:
        parser.error("--dataset spliceai_gtex needs --junc-dir")
    global JUNC_DIR
    if args.junc_dir:
        JUNC_DIR = Path(os.path.expandvars(os.path.expanduser(args.junc_dir)))

    cfg = DATASETS[args.dataset] | {"gtf": Path(os.path.expandvars(os.path.expanduser(args.gtf)))}
    chroms = cfg["chroms"]
    if args.chroms:
        chroms = [c for c in chroms if c in set(args.chroms.split(","))]
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    setup_logging(outdir / f"{args.dataset}.compute.log")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("dataset=%s gtf=%s chroms=%s", args.dataset, cfg["gtf"], ",".join(chroms))

    feats = read_annotation(cfg["gtf"], chroms, cfg["lift37"])
    introns = adjacent_pairs(feats.filter(pl.col("feature") == "exon"))
    annotated = introns.select(KEYS).unique()
    coding = coding_intron_phase(feats)
    cds = feats.filter(pl.col("feature") == "CDS")
    canon = adjacent_pairs(cds.filter(pl.col("canonical"))).select(KEYS).unique()
    LOGGER.info("annotated introns %d, coding (CDS-CDS) introns %d, "
                "Ensembl_canonical coding introns %d (%.0fs)",
                annotated.height, coding.height, canon.height, time.time() - t0)

    if args.dataset == "spliceai_gtex":
        junc = spliceai_junctions(chroms, annotated)
    else:
        junc = gencode_junctions(introns)
    junc = classify_as(junc)

    # One row per unique junction: alternative if alternative in any gene.
    n_multi = junc.group_by(KEYS).len().filter(pl.col("len") > 1).height
    LOGGER.info("junctions in >1 gene: %d (kept once; alternative if alternative in any)", n_multi)
    junc = (
        junc.sort(KEYS + ["as_class", "gene"])  # "alternative" < "constitutive"
        .unique(KEYS, keep="first", maintain_order=True)
    )
    junc = (
        assign_phase(junc, coding, cds)
        .join(canon.with_columns(canonical=pl.lit(True)), on=KEYS, how="left")
        .with_columns(pl.col("canonical").fill_null(False))
        .select(KEYS + ["gene", "source", "as_class", "canonical", "phase", "phase_rule"])
        .sort(KEYS)
    )
    LOGGER.info("Ensembl_canonical coding introns in the junction set: %s",
                pct(junc["canonical"].sum(), canon.height))

    LOGGER.info("unique junctions: %d", junc.height)
    for col in ("source", "as_class", "phase_rule"):
        LOGGER.info("%s counts: %s", col,
                    dict(junc[col].value_counts().sort(col).iter_rows()))
    LOGGER.info("phase by source x as_class:\n%s",
                junc.filter(pl.col("phase").is_not_null())
                .group_by("source", "as_class", "phase").len()
                .with_columns(frac=pl.col("len") / pl.col("len").sum().over("source", "as_class"))
                .sort("source", "as_class", "phase"))

    counts = phase_counts(junc)
    with pl.Config(tbl_rows=20, tbl_cols=10):
        LOGGER.info("phase counts:\n%s", counts)
    jpath = outdir / f"{args.dataset}.junctions.parquet"
    cpath = outdir / f"{args.dataset}.phase_counts.tsv"
    junc.write_parquet(jpath)
    counts.write_csv(cpath, separator="\t")
    LOGGER.info("wrote %s and %s", jpath, cpath)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
