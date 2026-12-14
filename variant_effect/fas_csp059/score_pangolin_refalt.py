#!/usr/bin/env python3
"""csp059: official Pangolin v2 nets (12), exact-site REF / ALT per net, any variant type.

Pangolin base = the 12 published ``final.{r}.{t}.3.v2`` probability nets (tissues 0 / 2 / 4
/ 6 x replicates 1-3), loaded by ``mapsy_benchmark/pangolin_matched/scripts/
score_site_probs.load_pangolin`` (read-only; each net = ``PangolinSingleTrackMember``, its
tissue's ``P(splice)`` read at both sites). ``score_site_probs`` itself is SNV-only, so the
rows and windows come from the lab scorer instead: ``score_mpra_variants.MpraVariantDataset``
(SNVs, deletions: ALT read index realigned, a deleted site's ALT = 0) with the csp043
insertion items (``fig2_mfass_vexseq_mapsy/score_mpra_insertions.import_scorer("loris_core")``),
both imported read-only. Table loading (``--snv-filter-col`` / ``--subset`` / ``--limit`` /
``--num-shards``) follows the lab scorer.

Per net, per variant (inclusion-positive, as every other model of the tables)::

    score = (donor_alt - donor_ref) + (acceptor_alt - acceptor_ref)      # exact site

``<out-dir>/<prefix>.t<t>r<r>.tsv``: ``<key-col>, score, donor_delta, acceptor_delta,
donor_ref, donor_alt, acceptor_ref, acceptor_alt``, every read at the exact site (the
annotated base; no +-3 read, user 2026-11-20: exact scorer only). fp32 with TF32 off by
default (``score_site_probs``' numerics); ``--precision fp16`` = the lab scorer's autocast.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType

import polars as pl
import torch
from torch.utils.data import DataLoader

#: release copy: bundled variant_effect/pangolin_base/... and scorer/ (was under the analysis /
#: manuscript repos)
SITE_PROBS = (Path(__file__).resolve().parents[1]
              / "pangolin_base/mapsy_pangolin_matched/scripts/score_site_probs.py")
LOGGER = logging.getLogger("score_pangolin_refalt")
#: output columns after the key (exact-site reads)
READS = [f"{s}_{a}" for s in ("donor", "acceptor") for a in ("ref", "alt")]
COLS = ["score", "donor_delta", "acceptor_delta", *READS]


def import_file(name: str, path: Path) -> ModuleType:
    """Import a script read-only as module ``name``."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_table(args: argparse.Namespace) -> pl.DataFrame:
    """The rows to score, selected as the lab scorer does (``score_mpra_variants.score``)."""

    need = [args.key_col, "chrom", args.pos_col, "ref", "alt", "strand",
            "dist_to_donor", "dist_to_acceptor"]
    if args.snv_filter_col:
        need.append(args.snv_filter_col)
    need = list(dict.fromkeys(need))
    table = pl.read_csv(os.path.expanduser(args.refined), separator="\t",
                        infer_schema_length=50_000, columns=need)
    if args.snv_filter_col:
        if args.subset == "snv":
            table = table.filter(pl.col(args.snv_filter_col) == "sub")
        elif args.subset == "indel":
            table = table.filter(pl.col(args.snv_filter_col) != "sub")
    if args.limit is not None:
        table = table.head(args.limit)
    if args.num_shards > 1:
        table = table.gather_every(args.num_shards, offset=args.shard_index)
    return table


@torch.no_grad()
def score(args: argparse.Namespace) -> None:
    """Score the table through the 12 nets; write one TSV per net."""

    t0 = time.time()
    device = args.device
    torch.backends.cudnn.benchmark = device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = args.precision == "tf32"
    torch.backends.cudnn.allow_tf32 = args.precision == "tf32"
    smv = import_file("score_mpra_insertions", Path(__file__).resolve().parents[1] / "scorer"
                      / "score_mpra_insertions.py").import_scorer("loris_core")
    ssp = import_file("score_site_probs", SITE_PROBS)
    members, names = ssp.load_pangolin(args.pangolin_root, "v2", args.prefix, device)
    flank = int(members[0].flanking_size)
    table = load_table(args)
    n_ins = int((table["alt"].str.len_chars() > table["ref"].str.len_chars()).sum())
    n_del = int((table["alt"].str.len_chars() < table["ref"].str.len_chars()).sum())
    LOGGER.info("%d nets %s flank=%d window=%d precision=%s device=%s", len(members), names,
                flank, args.window, args.precision, device)
    LOGGER.info("scoring %d rows (%d deletions, %d insertions; refined=%s, subset=%s, "
                "shard %d/%d)", table.height, n_del, n_ins, args.refined, args.subset,
                args.shard_index, args.num_shards)
    ds = smv.MpraVariantDataset(table, args.genome_h5, flank, args.window, args.key_col,
                                args.pos_col)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device == "cuda")

    keys: list[str] = []
    acc: list[list[torch.Tensor]] = [[] for _ in members]
    qc = dict(ref_mismatch=0, donor_oow=0, acceptor_oow=0, donor_deleted=0, acceptor_deleted=0)
    for batch in loader:
        b = batch["ref"].shape[0]
        x = torch.cat([batch["ref"], batch["alt"]]).to(device, non_blocking=True)
        d_idx, a_idx = batch["donor_idx"].to(device), batch["acceptor_idx"].to(device)
        d_alt, a_alt = batch["donor_alt_idx"].to(device), batch["acceptor_alt_idx"].to(device)
        d_del = batch["donor_deleted"].to(device).bool()
        a_del = batch["acceptor_deleted"].to(device).bool()
        qc["ref_mismatch"] += int((batch["ref_match"] == 0).sum())
        for k in ("donor_oow", "acceptor_oow", "donor_deleted", "acceptor_deleted"):
            qc[k] += int(batch[k].sum())
        keys.extend(batch["key"])
        rows = torch.arange(b, device=device)
        zero = torch.zeros((), device=device)
        for mi, m in enumerate(members):
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=args.precision == "fp16"):
                out = m(x).logits
            prob = out.float()                         # already P(splice): no softmax
            ref, alt = prob[:b], prob[b:]
            reads = []
            for ch, idx, aidx, dele in ((smv.DONOR, d_idx, d_alt, d_del),
                                        (smv.ACCEPTOR, a_idx, a_alt, a_del)):
                reads += [ref[rows, idx, ch], torch.where(dele, zero, alt[rows, aidx, ch])]
            acc[mi].append(torch.stack(reads, dim=1))   # donor ref/alt, acceptor ref/alt
        if len(keys) % (args.batch_size * 50) < args.batch_size:
            LOGGER.info("scored %d/%d (%.1f var/s)", len(keys), table.height,
                        len(keys) / (time.time() - t0))

    LOGGER.info("QC: %s of %d rows", qc, table.height)
    assert qc["ref_mismatch"] <= 0.01 * table.height, f"REF mismatch {qc['ref_mismatch']}"
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    for mi, name in enumerate(names):
        mat = torch.cat(acc[mi]).cpu().double().numpy()
        dr, da, ar, aa = mat[:, 0], mat[:, 1], mat[:, 2], mat[:, 3]
        cols = {"score": (da - dr) + (aa - ar), "donor_delta": da - dr,
                "acceptor_delta": aa - ar}
        cols |= {c: mat[:, j] for j, c in enumerate(COLS[3:])}
        df = pl.DataFrame({args.key_col: keys, **cols})
        assert df.height == table.height and df[args.key_col].is_unique().all()
        assert all(df[c].is_finite().all() for c in COLS)
        path = out_dir / f"{name}.tsv"
        assert not path.exists(), f"refusing to overwrite {path}"
        df.write_csv(path, separator="\t")
        LOGGER.info("wrote %s (%d rows, mean score %.5f, mean REF donor %.3f acceptor %.3f)",
                    path, df.height, df["score"].mean(), df["donor_ref"].mean(),
                    df["acceptor_ref"].mean())
    LOGGER.info("done: %d rows x %d nets in %.1f min", table.height, len(names),
                (time.time() - t0) / 60)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (the lab scorer's names where shared)."""

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refined", required=True, help="scorer table (lab-scorer columns)")
    p.add_argument("--genome-h5", required=True, help="integer-encoded GenomeH5")
    p.add_argument("--key-col", default="variant_id")
    p.add_argument("--pos-col", default="position")
    p.add_argument("--snv-filter-col", default="mut_type",
                   help="column with 'sub' for SNVs ('' = no filter)")
    p.add_argument("--subset", choices=["all", "snv", "indel"], default="all")
    p.add_argument("--pangolin-root", default=os.environ.get("PANGOLIN_ROOT"),  # release copy
                   help="Pangolin repo root (pangolin/model.py, pangolin/models/); "
                        "default $PANGOLIN_ROOT")
    p.add_argument("--prefix", default="pangolin.base", help="net-name prefix")
    p.add_argument("--window", type=int, default=5000, help="output window W (lab default)")
    p.add_argument("--precision", choices=["fp32", "tf32", "fp16"], default="fp32")
    p.add_argument("--out-dir", required=True, help="output dir for <prefix>.t<t>r<r>.tsv")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="first N rows only (pilot)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.pangolin_root:  # release copy: no private default
        p.error("--pangolin-root (or $PANGOLIN_ROOT): a Pangolin repository checkout is required")
    return args


def main() -> None:
    """CLI entry point: log beside the outputs (``<out-dir>/../logs/``), then score."""

    args = parse_args()
    log_dir = Path(os.path.expanduser(args.out_dir)).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / (f"score_pangolin_refalt.s{args.shard_index}of{args.num_shards}."
                     f"{datetime.now():%Y%m%d-%H%M%S}.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log)])
    LOGGER.info("CLI: %s", " ".join(sys.argv))
    LOGGER.info("cwd=%s torch=%s", os.getcwd(), torch.__version__)
    score(args)


if __name__ == "__main__":
    main()
