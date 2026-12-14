#!/usr/bin/env python3
r"""Exact-site variant-effect scorer of the LORIS benchmarks: one table x one model per call.

Score of a variant (Methods, "Variant-impact prediction")::

    ΔP = (P_don^ALT − P_don^REF) + (P_acc^ALT − P_acc^REF)

with each P read at the exon's annotated site base (acceptor = first exonic base, donor = last
exonic base, transcript sense) on the reference and on the alternate sequence. ALT coordinates
are realigned across indels; a site removed by a deletion has P^ALT = 0. Ensembles: P^REF and
P^ALT are averaged over the members per site, so ``score`` = mean of the member scores.

Input: a benchmark table of the release (``data/predictions/<benchmark>.tsv.gz``). Only the key
(first column) and ``chrom, pos, ref, alt, strand, acceptor_pos, donor_pos`` are read (1-based,
forward-strand VCF alleles, on the genome passed with ``--genome``); the score columns already
in the table are ignored. REF must match the genome on every row.

Variant model (every class: SNV, padded MNV, deletion, insertion, delins). The alleles are
trimmed of their shared prefix, then their shared suffix, leaving the change ``ref' -> alt'`` at
``p'``. ALT haplotype = genome[:p'] + alt' + genome[p' + len(ref'):]. A site keeps its
coordinate before the change and on a substituted base, is deleted inside the removed part of
``ref'``, and shifts by ``len(alt') − len(ref')`` past the change. This is the rule of the
analysis scorers (deletions: ``scorer/score_mpra_variants.py``, insertions:
``scorer/score_mpra_insertions.py``, native SpliceBERT: ``alt_site``).

Window geometry (each model's own, as the manuscript's scores were made):

=================  =====================================================  =============
model              input window                                           precision
=================  =====================================================  =============
spliceai/pangolin  15,000 nt: flank 5,000 + output 5,000 + flank 5,000    fp16 autocast
pangolin_base      same; published Pangolin v2 P(splice) track, 12 nets   fp32
alphagenome        16,384 nt: flank 4,096 + output 8,192 + flank 4,096    fp32 (model)
sptransformer      9,000 nt: context 4,000 + output 1,000 + context 4,000 fp32 (model)
splicebert         ``variant``: 1,024 nt around the variant (lab scorer);  fp16 autocast
                   ``site``: 900 nt around each site (300 + 300 + 300,
                   native SpliceBERT-GTEx geometry)
=================  =====================================================  =============

``variant`` geometry: one window per variant, the variant at input index ``flank + W // 2`` of
the forward-strand window (reverse-complemented on '-'); the ALT window starts at the same
coordinate (5'-anchored in the forward frame, the 3' end filled with genome). A site whose REF
or ALT read falls outside the output window is scored in its own window centred on the site
(the analysis scorers clamped it to the window edge instead: 11 MaPSy rows of SpT and
SpliceBERT). ``site`` geometry (SpliceBERT only): one window per (variant, site), the site at
index 450 of the transcript-oriented window, REF and ALT each centred on their own site
coordinate.

Output (``--out``, tsv.gz; a log is written beside it): key, ``score``, ``dP_donor``,
``dP_acceptor``, ``donor_ref``, ``donor_alt``, ``acceptor_ref``, ``acceptor_alt`` (member means)
and ``score.<member>`` per member (``m1`` ... in ``--ckpt`` order; Pangolin base ``t<t>r<r>``).

Usage::

    python variant_effect/score_variants.py --table data/predictions/mapsy.tsv.gz \
        --genome ~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5 \
        --model spliceai --ckpt model_weights/spliceai-loris/spliceai-loris.m{1..5}.pt \
        --out runs/score_variants/mapsy/spliceai.loris.tsv.gz

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import logging
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # the vendored ``loris_core`` package at the repo root
from loris_core._io._genome import GenomeH5  # noqa: E402
from loris_core.train.checkpoint import load_model  # noqa: E402

LOGGER = logging.getLogger("score_variants")

SITES = ("donor", "acceptor")
#: softmax channels (loris_core convention {0: none, 1: donor, 2: acceptor})
CHANNEL = {"donor": 1, "acceptor": 2}
BASE2CODE = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}
RC = np.array([0, 4, 3, 2, 1], dtype=np.int64)
ONEHOT = np.concatenate([np.zeros((1, 4), np.float32), np.eye(4, dtype=np.float32)])
INPUT_COLS = ["chrom", "pos", "ref", "alt", "strand", "acceptor_pos", "donor_pos"]
#: SpliceBERT ``site`` geometry (SpliceBERT-analysis train_splicebert.py: 300 + 300 + 300)
SITE_LEN = 900
SITE_CENTER = 450


@dataclass(frozen=True)
class Spec:
    """Per-model constants.

    Attributes
    ----------
    window : int
        Output window ``W`` of the ``variant`` geometry (input = ``2 * flank + W``).
    fp16 : bool
        fp16 autocast on CUDA (AlphaGenome / SpliceTransformer set their own precision).
    batch_size : int
        Default windows per batch (lab0, 16 GB GPU).
    model_class : str
        Expected ``model_class`` module of the checkpoints ('' = not a loris_core checkpoint).
    """

    window: int
    fp16: bool
    batch_size: int
    model_class: str


SPECS = {
    "spliceai": Spec(5000, True, 16, "loris_core.models.spliceai"),
    "pangolin": Spec(5000, True, 16, "loris_core.models.spliceai"),
    "pangolin_base": Spec(5000, False, 8, ""),
    "alphagenome": Spec(8192, False, 2, "loris_core.models.alphagenome"),
    "sptransformer": Spec(1000, False, 8, "loris_core.models.sptransformer"),
    "splicebert": Spec(1024, True, 64, "loris_core.models.splicebert"),
}


# --------------------------------------------------------------------------- variant model

@dataclass(frozen=True)
class Change:
    """A variant reduced to its changed bases.

    Attributes
    ----------
    p : int
        0-based forward-strand coordinate of the first changed base (insertion: the base after
        the insertion point).
    ref, alt : str
        Changed bases (either may be empty; not both).
    """

    p: int
    ref: str
    alt: str


def normalize(pos: int, ref: str, alt: str) -> Change:
    """Trim the shared prefix, then the shared suffix, of a VCF-style variant.

    Parameters
    ----------
    pos : int
        1-based position of ``ref[0]``.
    ref, alt : str
        Forward-strand alleles.

    Returns
    -------
    Change
        The changed bases and their 0-based start.
    """
    ref, alt = ref.upper(), alt.upper()
    k = 0
    while k < min(len(ref), len(alt)) and ref[k] == alt[k]:
        k += 1
    r, a = ref[k:], alt[k:]
    while r and a and r[-1] == a[-1]:
        r, a = r[:-1], a[:-1]
    if not r and not a:
        raise ValueError(f"no change: {pos} {ref}>{alt}")
    return Change(pos - 1 + k, r, a)


def variant_class(c: Change) -> str:
    """``snv`` / ``mnv`` / ``deletion`` / ``insertion`` / ``delins`` of a trimmed change."""
    lr, la = len(c.ref), len(c.alt)
    if lr == la:
        return "snv" if lr == 1 else "mnv"
    if la == 0:
        return "deletion"
    return "insertion" if lr == 0 else "delins"


def alt_coord(site: int, c: Change) -> int | None:
    """ALT-haplotype coordinate of a 0-based reference coordinate (``None`` = deleted).

    Parameters
    ----------
    site : int
        0-based forward-strand reference coordinate.
    c : Change
        The trimmed variant.

    Returns
    -------
    int or None
        Unchanged before the change and on substituted bases, ``None`` inside the removed part
        of ``ref``, shifted by ``len(alt) − len(ref)`` past the change.
    """
    lr, la = len(c.ref), len(c.alt)
    if site < c.p + min(lr, la):
        return site
    if site < c.p + lr:
        return None
    return site + la - lr


def encode(seq: str) -> np.ndarray:
    """Integer codes N/A/C/G/T = 0..4 of a DNA string."""
    return np.array([BASE2CODE[b] for b in seq.upper()], dtype=np.int64)


def haplotype(fetch, chrom: str, start: int, length: int, c: Change) -> np.ndarray:
    """Forward-strand codes of the ALT haplotype at ALT coordinates ``[start, start + length)``.

    Parameters
    ----------
    fetch : callable
        ``fetch(chrom, start, end)`` -> forward-strand reference codes (N-padded off the ends).
    chrom : str
        Chromosome.
    start, length : int
        Window in ALT coordinates.
    c : Change
        The trimmed variant.

    Returns
    -------
    numpy.ndarray
        ``(length,)`` int64 codes.
    """
    la, lr = len(c.alt), len(c.ref)
    xs = np.arange(start, start + length)
    src = np.where(xs < c.p + la, xs, xs - la + lr)          # reference coordinate of each base
    lo = int(src.min())
    seg = fetch(chrom, lo, int(src.max()) + 1)
    out = seg[src - lo].copy()
    in_alt = (xs >= c.p) & (xs < c.p + la)
    if in_alt.any():
        out[in_alt] = encode(c.alt)[xs[in_alt] - c.p]
    return out


# --------------------------------------------------------------------------- window plan

@dataclass
class Job:
    """One REF / ALT window pair and the site reads it serves.

    Attributes
    ----------
    row : int
        Row of the table.
    start, start_alt : int
        0-based forward-strand start of the REF window (reference coordinates) and of the ALT
        window (ALT coordinates).
    length : int
        Input length.
    reads : dict
        site -> (REF read index, ALT read index or -1 when the site is deleted), in the model's
        output frame (transcript-oriented, after the model's own crop).
    recentred : bool
        A site-centred fall-back window of the ``variant`` geometry.
    """

    row: int
    start: int
    start_alt: int
    length: int
    reads: dict[str, tuple[int, int]] = field(default_factory=dict)
    recentred: bool = False


def plan_row(row: int, pos: int, strand: str, sites: dict[str, int], c: Change, geometry: str,
             flank: int, window: int) -> list[Job]:
    """Windows of one variant.

    Parameters
    ----------
    row : int
        Table row.
    pos : int
        1-based VCF position (the ``variant`` window is centred on ``pos``, as the analysis
        scorers did; for an anchored indel that is the anchor base).
    strand : str
        '+' or '-'.
    sites : dict
        site -> 0-based forward-strand coordinate.
    c : Change
        The trimmed variant.
    geometry : str
        ``variant`` or ``site``.
    flank, window : int
        Model crop per side and output window (``variant`` geometry).

    Returns
    -------
    list of Job
        One job (``variant``; + one per out-of-window site) or one per site (``site``).
    """
    alt_sites = {k: alt_coord(s, c) for k, s in sites.items()}
    jobs: list[Job] = []
    if geometry == "site":
        left = SITE_CENTER if strand == "+" else SITE_LEN - 1 - SITE_CENTER
        for k, s in sites.items():
            sa = alt_sites[k]
            jobs.append(Job(row, s - left, (s if sa is None else sa) - left, SITE_LEN,
                            {k: (SITE_CENTER, -1 if sa is None else SITE_CENTER)}))
        return jobs

    length = 2 * flank + window
    centre = flank + window // 2

    def out_index(plus_index: int) -> int:
        oriented = plus_index if strand == "+" else length - 1 - plus_index
        return oriented - flank

    def reads(start: int, start_alt: int, k: str) -> tuple[int, int] | None:
        ref_i = out_index(sites[k] - start)
        sa = alt_sites[k]
        alt_i = -1 if sa is None else out_index(sa - start_alt)
        inside = 0 <= ref_i < window and (alt_i == -1 or 0 <= alt_i < window)
        return (ref_i, alt_i) if inside else None

    start = (pos - 1) - centre
    main = Job(row, start, start, length)
    fallback = []
    for k in sites:
        r = reads(start, start, k)
        if r is None:
            fallback.append(k)
        else:
            main.reads[k] = r
    if main.reads:
        jobs.append(main)
    for k in fallback:                     # site-centred window for this site only
        s, sa = sites[k], alt_sites[k]
        st, sta = s - centre, (s if sa is None else sa) - centre
        r = reads(st, sta, k)
        assert r is not None, (row, k)
        jobs.append(Job(row, st, sta, length, {k: r}, recentred=True))
    return jobs


class WindowDataset(Dataset):
    """REF / ALT one-hot windows of the planned jobs (genome opened lazily per worker)."""

    def __init__(self, jobs: list[Job], table: pl.DataFrame, changes: list[Change], genome: str):
        self.jobs = jobs
        self.chrom = table["chrom"].to_list()
        self.strand = table["strand"].to_list()
        self.changes = changes
        self.genome_path = genome
        self._genome: GenomeH5 | None = None

    def __len__(self) -> int:
        return len(self.jobs)

    def fetch(self, chrom: str, start: int, end: int) -> np.ndarray:
        """Forward-strand reference codes of ``[start, end)``, N-padded off the chromosome."""
        if self._genome is None:
            self._genome = GenomeH5(self.genome_path, onehot=False)
        return self._genome.fetch(chrom, start, end, reverse=False, onehot=False).astype(np.int64)

    def __getitem__(self, j: int) -> dict:
        job = self.jobs[j]
        chrom, c = self.chrom[job.row], self.changes[job.row]
        ref = self.fetch(chrom, job.start, job.start + job.length)
        alt = haplotype(self.fetch, chrom, job.start_alt, job.length, c)
        if self.strand[job.row] == "-":
            ref, alt = RC[ref[::-1]], RC[alt[::-1]]
        item = {"ref": torch.from_numpy(np.ascontiguousarray(ONEHOT[ref].T)),
                "alt": torch.from_numpy(np.ascontiguousarray(ONEHOT[alt].T)), "job": j}
        for k in SITES:
            ref_i, alt_i = job.reads.get(k, (-1, -1))
            item[f"{k}_ref_i"], item[f"{k}_alt_i"] = ref_i, alt_i
        return item


# --------------------------------------------------------------------------- models

def import_file(name: str, path: Path):
    """Import a module from a file path."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_members(model: str, ckpts: list[str], device: str) -> tuple[list[torch.nn.Module], list[str], int]:
    """Load the members of one model arm.

    Parameters
    ----------
    model : str
        ``SPECS`` key.
    ckpts : list of str
        loris_core checkpoints (one per member); ``pangolin_base``: the upstream Pangolin repo
        root (``pangolin/model.py`` + ``pangolin/models/final.{r}.{t}.3.v2``).
    device : str
        Torch device.

    Returns
    -------
    tuple
        (members, member names, flank).
    """
    if model == "pangolin_base":
        if len(ckpts) != 1:
            raise ValueError("pangolin_base: pass the Pangolin repo root as the only --ckpt")
        po = import_file("pangolin_orig", REPO / "variant_effect/pangolin_base/pangolin_orig.py")
        members, handles = po.load_pangolin_orig_members(ckpts[0], device)
        return members, [h.split("::")[1] for h in handles], int(members[0].flanking_size)
    members, flanks = [], set()
    for path in ckpts:
        ckpt_class = torch.load(path, map_location="cpu", weights_only=False)["model_class"]
        if not ckpt_class.startswith(SPECS[model].model_class):
            raise ValueError(f"{path}: model_class {ckpt_class} is not a {model} checkpoint")
        m = load_model(path, map_location=device).eval()
        if model == "splicebert":
            m.flanking_size = 0            # read every input position; this script sets the window
        members.append(m)
        flanks.add(int(m.flanking_size if hasattr(m, "flanking_size") else m.config.flanking_size))
    if len(flanks) != 1:
        raise ValueError(f"members differ in flank: {flanks}")
    return members, [f"m{i + 1}" for i in range(len(members))], flanks.pop()


# --------------------------------------------------------------------------- scoring

def read_table(path: str, keys_file: str | None, limit: int | None) -> tuple[pl.DataFrame, str]:
    """Read the key + scorer columns of a release table (optionally a key subset)."""
    key = pl.read_csv(path, separator="\t", n_rows=0).columns[0]
    table = pl.read_csv(path, separator="\t", columns=[key, *INPUT_COLS], infer_schema_length=0)
    table = table.with_columns(pl.col("pos", "acceptor_pos", "donor_pos").cast(pl.Int64))
    if not table[key].is_unique().all():
        raise ValueError(f"key column {key} is not unique")
    if keys_file:
        keep = pl.read_csv(keys_file, separator="\t", has_header=False, new_columns=[key],
                           schema_overrides={key: pl.String})
        missing = keep.join(table, on=key, how="anti")
        if missing.height:
            raise ValueError(f"{missing.height} keys of {keys_file} not in the table")
        table = table.join(keep, on=key, how="semi")
    if limit is not None:
        table = table.head(limit)
    return table, key


def check_rows(table: pl.DataFrame, genome: str) -> None:
    """REF = genome on every row; site order consistent with the strand."""
    g = GenomeH5(genome, onehot=False)
    bad = []
    for r in table.iter_rows(named=True):
        codes = g.fetch(r["chrom"], r["pos"] - 1, r["pos"] - 1 + len(r["ref"]), reverse=False,
                        onehot=False).astype(np.int64)
        if not np.array_equal(codes, encode(r["ref"])):
            bad.append(r)
    if bad:
        raise ValueError(f"REF != genome on {len(bad)} rows, e.g. {bad[:3]}")
    plus = table["strand"] == "+"
    order = pl.when(plus).then(pl.col("acceptor_pos") <= pl.col("donor_pos")).otherwise(
        pl.col("acceptor_pos") >= pl.col("donor_pos"))
    n_bad = table.filter(~order).height
    if n_bad or not table["strand"].is_in(["+", "-"]).all():
        raise ValueError(f"{n_bad} rows with acceptor / donor order inconsistent with the strand")
    LOGGER.info("REF matches the genome on all %d rows; site order consistent", table.height)


@torch.no_grad()
def run(table: pl.DataFrame, key: str, model: str, members: list[torch.nn.Module], names: list[str],
        flank: int, geometry: str, genome: str, device: str, batch_size: int, workers: int) -> pl.DataFrame:
    """Score every row through every member; return the output table."""
    spec = SPECS[model]
    changes = [normalize(p, r, a) for p, r, a in table.select("pos", "ref", "alt").iter_rows()]
    classes = pl.Series([variant_class(c) for c in changes]).value_counts(sort=True)
    LOGGER.info("variant classes: %s", dict(classes.iter_rows()))
    jobs: list[Job] = []
    for i, (pos, strand, acc, don) in enumerate(
            table.select("pos", "strand", "acceptor_pos", "donor_pos").iter_rows()):
        jobs += plan_row(i, pos, strand, {"donor": don - 1, "acceptor": acc - 1}, changes[i],
                         geometry, flank, spec.window)
    n_recentred = sum(j.recentred for j in jobs)
    n_deleted = {k: sum(1 for j in jobs if k in j.reads and j.reads[k][1] == -1) for k in SITES}
    LOGGER.info("%d windows for %d rows (geometry=%s, input=%d nt, flank=%d); site-centred "
                "fall-back windows (site outside the variant window): %d; deleted sites: %s",
                len(jobs), table.height, geometry, jobs[0].length if jobs else 0, flank,
                n_recentred, n_deleted)
    if n_recentred:
        rows = sorted({j.row for j in jobs if j.recentred})
        LOGGER.info("re-centred rows: %s", table[rows, key].to_list()[:50])

    loader = DataLoader(WindowDataset(jobs, table, changes, genome), batch_size=batch_size,
                        num_workers=workers, pin_memory=device == "cuda")
    reads = np.full((len(members), len(jobs), 4), np.nan)    # donor ref/alt, acceptor ref/alt
    amp = spec.fp16 and device == "cuda"
    # fp32 models run in strict fp32: TF32 convolutions moved SpT scores by up to ~3e-2 between
    # runs / GPUs (fp16-autocast models are unaffected)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    t0, done = time.time(), 0
    for batch in loader:
        b = batch["ref"].shape[0]
        x = torch.cat([batch["ref"], batch["alt"]]).to(device, non_blocking=True)
        jidx = batch["job"].numpy()
        rows = torch.arange(b, device=device)
        for mi, m in enumerate(members):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                out = m(x).logits
            prob = out.float() if getattr(m, "already_prob", False) else torch.softmax(out.float(), -1)
            ref_p, alt_p = prob[:b], prob[b:]
            cols = []
            for k in SITES:
                ri = batch[f"{k}_ref_i"].to(device)
                ai = batch[f"{k}_alt_i"].to(device)
                pr = ref_p[rows, ri.clamp(min=0), CHANNEL[k]]
                pa = alt_p[rows, ai.clamp(min=0), CHANNEL[k]]
                pa = torch.where(ai < 0, torch.zeros_like(pa), pa)          # deleted site
                nan = torch.full_like(pr, float("nan"))
                cols += [torch.where(ri < 0, nan, pr), torch.where(ri < 0, nan, pa)]
            reads[mi, jidx] = torch.stack(cols, 1).double().cpu().numpy()
        done += b
        if done % (batch_size * 200) < batch_size:
            LOGGER.info("%d / %d windows (%.1f windows/s)", done, len(jobs), done / (time.time() - t0))

    # windows -> rows: every site read exactly once
    per_row = np.full((len(members), table.height, 4), np.nan)
    job_rows = np.array([j.row for j in jobs])
    for col in range(4):
        have = ~np.isnan(reads[0, :, col])
        assert np.bincount(job_rows[have], minlength=table.height).max() <= 1, "site read twice"
        per_row[:, job_rows[have], col] = reads[:, have, col]
    assert not np.isnan(per_row).any(), "unread sites"
    mean = per_row.mean(axis=0)
    d_don, d_acc = mean[:, 1] - mean[:, 0], mean[:, 3] - mean[:, 2]
    out = pl.DataFrame({key: table[key], "score": d_don + d_acc, "dP_donor": d_don,
                        "dP_acceptor": d_acc, "donor_ref": mean[:, 0], "donor_alt": mean[:, 1],
                        "acceptor_ref": mean[:, 2], "acceptor_alt": mean[:, 3]})
    member_scores = (per_row[:, :, 1] - per_row[:, :, 0]) + (per_row[:, :, 3] - per_row[:, :, 2])
    out = out.with_columns(pl.Series(f"score.{n}", member_scores[i]) for i, n in enumerate(names))
    LOGGER.info("scored %d rows x %d members in %.1f min; mean score %.5f, mean REF donor %.3f "
                "acceptor %.3f", table.height, len(members), (time.time() - t0) / 60,
                float(out["score"].mean()), float(out["donor_ref"].mean()),
                float(out["acceptor_ref"].mean()))
    return out


def write_tsv_gz(df: pl.DataFrame, path: Path) -> None:
    """Write a tsv.gz with gzip mtime 0, atomically (temporary file + rename)."""
    buf = io.BytesIO()
    df.write_csv(buf, separator="\t")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.GzipFile(tmp, "wb", mtime=0) as fh:
        fh.write(buf.getvalue())
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, help="release benchmark table (tsv / tsv.gz)")
    p.add_argument("--genome", required=True, help="integer-coded genome HDF5 of the table's build")
    p.add_argument("--model", required=True, choices=sorted(SPECS))
    p.add_argument("--ckpt", nargs="+", required=True,
                   help="member checkpoints (pangolin_base: the Pangolin repo root)")
    p.add_argument("--geometry", choices=["variant", "site"], default="variant",
                   help="SpliceBERT only: variant-centred 1,024 nt or site-centred 900 nt")
    p.add_argument("--out", required=True, help="output tsv.gz")
    p.add_argument("--keys", help="score only these keys (one per line, no header)")
    p.add_argument("--limit", type=int, help="score only the first N rows (smoke test)")
    p.add_argument("--batch-size", type=int, help="windows per batch (default per model)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.geometry == "site" and args.model != "splicebert":
        p.error("--geometry site is SpliceBERT's native geometry only")
    return args


def main() -> None:
    """Score one table with one model arm."""
    args = parse_args()
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_name(out.name.removesuffix(".gz").removesuffix(".tsv") + ".log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log, mode="w")])
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    LOGGER.info("CLI: %s", " ".join(sys.argv))
    LOGGER.info("cwd=%s host=%s repo commit=%s torch=%s", os.getcwd(), socket.gethostname(), commit,
                torch.__version__)
    t0 = time.time()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = True
        LOGGER.info("GPU: %s", torch.cuda.get_device_name())
    genome = os.path.expanduser(args.genome)
    table, key = read_table(os.path.expanduser(args.table), args.keys, args.limit)
    LOGGER.info("table %s: %d rows, key %s", args.table, table.height, key)
    check_rows(table, genome)
    members, names, flank = load_members(args.model, [os.path.expanduser(c) for c in args.ckpt],
                                         args.device)
    LOGGER.info("model %s: %d members %s, flank %d", args.model, len(members), names, flank)
    result = run(table, key, args.model, members, names, flank, args.geometry, genome, args.device,
                 args.batch_size or SPECS[args.model].batch_size, args.num_workers)
    assert result.height == table.height and result["score"].is_finite().all()
    write_tsv_gz(result, out)
    LOGGER.info("wrote %s (%d rows) in %.1f min", out, result.height, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
