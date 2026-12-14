#!/usr/bin/env python3
r"""Write raw per-member splice-site probabilities on MaPSy (fp32) for protocol rebuilds.

One GPU pass per model family (SpliceAI checkpoints, or one Pangolin weight version).
Each member gets ``<out-dir>/<name>.tsv`` with ``variant_key`` plus 16 columns
``{site}_{allele}_{chan}_{read}``:

* ``site``   -- ``donor`` / ``acceptor`` (the exon's two annotated boundary bases)
* ``allele`` -- ``ref`` / ``alt``
* ``chan``   -- ``pdon`` / ``pacc`` (softmax channel; for Pangolin both hold P(splice))
* ``read``   -- ``exact`` (the site index itself) / ``w3`` (max within ±``--site-halfwidth``)

so ``aggregate_protocols.py`` can rebuild our protocol (±3, channel-specific) and the
Pangolin paper's (exact, max channel / max-|Δ| tissue) offline. Geometry, ref/alt windows
and strand handling come from ``MpraVariantDataset`` (``spliceai-pangolin_FT/pipeline/
score_mpra_variants.py``); Pangolin nets are wrapped as ``PangolinSingleTrackMember``
from the codon-shuffle-probe skill. Unlike the main benchmark scorers, the forward is fp32.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[4]          # .../pangolin_matched/scripts -> repo
# release copy: the bundled lab scorer (variant_effect/scorer/) and pangolin_orig.py
# (variant_effect/pangolin_base/)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scorer"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import score_mpra_variants as smv                    # noqa: E402  (geometry / dataset)
from loris_core.train.checkpoint import load_model     # noqa: E402
from pangolin_orig import PangolinSingleTrackMember, TISSUE_CH  # noqa: E402

logger = logging.getLogger("score_site_probs")
TISSUES = [0, 2, 4, 6]
#: v1 = 5 replicates (final.{r}.{t}.3, the paper's "5 models per tissue"); v2 = 3 (.v2, CLI default)
PANGOLIN_VERSIONS = {"v1": ([1, 2, 3, 4, 5], ""), "v2": ([1, 2, 3], ".v2")}
COLS = [f"{s}_{a}_{c}_{r}" for s in ("donor", "acceptor") for a in ("ref", "alt")
        for c in ("pdon", "pacc") for r in ("exact", "w3")]


def load_pangolin(root: str, version: str, prefix: str,
                  device: str) -> tuple[list[torch.nn.Module], list[str]]:
    """Load one Pangolin weight version as single-track members (tissue-major order).

    Parameters
    ----------
    root : str
        Pangolin repo root (holds ``pangolin/model.py`` and ``pangolin/models/``).
    version : str
        ``v1`` (``final.{1..5}.{t}.3``) or ``v2`` (``final.{1..3}.{t}.3.v2``).
    prefix : str
        Member-name prefix, e.g. ``pangolin.v1`` -> ``pangolin.v1.t0r1``.
    device : str
        Torch device.

    Returns
    -------
    tuple
        ``(members, names)``.
    """
    root = os.path.expanduser(root)
    sys.path.insert(0, root)
    from pangolin.model import Pangolin, L, W, AR    # noqa: E402 (file-path import)

    reps, suffix = PANGOLIN_VERSIONS[version]
    members, names = [], []
    for k, t in enumerate(TISSUES):
        for r in reps:
            m = Pangolin(L, W, AR)
            m.load_state_dict(torch.load(Path(root, "pangolin/models", f"final.{r}.{t}.3{suffix}"),
                                         map_location=device))
            members.append(PangolinSingleTrackMember(m, TISSUE_CH[k]).to(device).eval())
            names.append(f"{prefix}.t{t}r{r}")
    return members, names


def site_reads(prob: torch.Tensor, idx: torch.Tensor, h: int) -> list[torch.Tensor]:
    """``[pdon_exact, pdon_w3, pacc_exact, pacc_w3]`` at ``idx`` for ``(B, W, 3)`` probs."""
    rows = torch.arange(prob.shape[0], device=prob.device)
    out = []
    for ch in (smv.DONOR, smv.ACCEPTOR):
        out += [prob[rows, idx, ch], smv._window_max(prob, idx, h, ch)]
    return out


@torch.no_grad()
def score(args: argparse.Namespace) -> None:
    """Score every MaPSy SNV through every member; write one raw TSV per member."""
    t0 = time.time()
    device = args.device
    torch.backends.cudnn.benchmark = device == "cuda"
    # fp32 for real: no autocast, and no TF32 matmul/conv shortcuts on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.family == "spliceai":
        assert args.ckpt and len(args.ckpt) == len(args.name), "--ckpt / --name must be parallel"
        members = [load_model(c, map_location=device).eval() for c in args.ckpt]
        names = args.name
    else:
        members, names = load_pangolin(args.pangolin_root, args.pangolin_version,
                                       args.prefix, device)
    flank = int(getattr(members[0], "flanking_size", None) or members[0].config.flanking_size)
    logger.info("family=%s n_members=%d flank=%d window=%d device=%s fp32 names=%s",
                args.family, len(members), flank, args.window, device, names)

    need = [args.key_col, "chrom", args.pos_col, "ref", "alt", "strand",
            "dist_to_donor", "dist_to_acceptor"]
    table = pl.read_csv(os.path.expanduser(args.refined), separator="\t",
                        infer_schema_length=50_000, columns=need)
    if args.limit:
        table = table.head(args.limit)
    assert (table["ref"].str.len_chars() == 1).all() and (table["alt"].str.len_chars() == 1).all(), \
        "SNV-only scorer (alt read index == ref read index)"
    ds = smv.MpraVariantDataset(table, args.genome_h5, flank, args.window, args.key_col, args.pos_col)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device == "cuda")

    keys: list[str] = []
    acc: list[list[torch.Tensor]] = [[] for _ in members]
    n_mis = n_doow = n_aoow = 0
    for batch in loader:
        x = torch.cat([batch["ref"], batch["alt"]]).to(device, non_blocking=True)   # (2B, 4, L)
        b = batch["ref"].shape[0]
        d_idx = batch["donor_idx"].to(device)
        a_idx = batch["acceptor_idx"].to(device)
        n_mis += int((batch["ref_match"] == 0).sum())
        n_doow += int(batch["donor_oow"].sum())
        n_aoow += int(batch["acceptor_oow"].sum())
        keys.extend(batch["key"])
        for mi, m in enumerate(members):
            out = m(x).logits.float()
            prob = out if getattr(m, "already_prob", False) else torch.softmax(out, dim=-1)
            ref, alt = prob[:b], prob[b:]
            # column order == COLS: site -> allele -> channel -> read
            acc[mi].append(torch.stack(site_reads(ref, d_idx, args.site_halfwidth)
                                       + site_reads(alt, d_idx, args.site_halfwidth)
                                       + site_reads(ref, a_idx, args.site_halfwidth)
                                       + site_reads(alt, a_idx, args.site_halfwidth), dim=1))
        if len(keys) % (args.batch_size * 20) < args.batch_size:
            logger.info("scored %d/%d (%.1f var/s)", len(keys), table.height,
                        len(keys) / (time.time() - t0))

    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    for mi, name in enumerate(names):
        mat = torch.cat(acc[mi]).cpu().numpy()
        df = pl.DataFrame({args.key_col: keys, **{c: mat[:, j] for j, c in enumerate(COLS)}})
        assert df.height == table.height
        df.write_csv(out_dir / f"{name}.tsv", separator="\t")
        # site-alignment QC: share of REF reads where the ±h max sits on the exact index
        same_d = float((df["donor_ref_pdon_exact"] == df["donor_ref_pdon_w3"]).mean())
        same_a = float((df["acceptor_ref_pacc_exact"] == df["acceptor_ref_pacc_w3"]).mean())
        logger.info("wrote %s  ref max-at-exact: donor=%.3f acceptor=%.3f  "
                    "mean ref P exact/w3: donor=%.3f/%.3f acceptor=%.3f/%.3f",
                    out_dir / f"{name}.tsv", same_d, same_a,
                    df["donor_ref_pdon_exact"].mean(), df["donor_ref_pdon_w3"].mean(),
                    df["acceptor_ref_pacc_exact"].mean(), df["acceptor_ref_pacc_w3"].mean())
    logger.info("provenance: family=%s n=%d ref_mismatch=%d donor_oow=%d acc_oow=%d "
                "window=%d flank=%d site_halfwidth=%d (%.1fs)", args.family, table.height,
                n_mis, n_doow, n_aoow, args.window, flank, args.site_halfwidth, time.time() - t0)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["spliceai", "pangolin"], required=True)
    p.add_argument("--ckpt", nargs="+", help="SpliceAI checkpoints (parallel to --name)")
    p.add_argument("--name", nargs="+", help="member names for --ckpt (output stems)")
    p.add_argument("--pangolin-root", help="Pangolin repo root (related-works/Pangolin)")
    p.add_argument("--pangolin-version", choices=list(PANGOLIN_VERSIONS), default="v2")
    p.add_argument("--prefix", default="pangolin", help="Pangolin member-name prefix")
    p.add_argument("--refined", required=True, help="MaPSy table (mapsy.hg19.tsv)")
    p.add_argument("--genome-h5", required=True, help="GRCh37 integer-encoded GenomeH5")
    p.add_argument("--key-col", default="variant_key")
    p.add_argument("--pos-col", default="pos")
    p.add_argument("--window", type=int, default=smv.DEFAULT_WINDOW, help="output window W")
    p.add_argument("--site-halfwidth", type=int, default=0,
                   help="exact site only: must be 0 (release copy; *_w3 == *_exact)")
    p.add_argument("--out-dir", required=True, help="output dir for <name>.tsv")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="first N rows only (smoke)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.site_halfwidth != 0:  # release copy: exact-site readout only
        p.error("--site-halfwidth: only the exact-site readout (0) is released")
    return args


def main() -> None:
    """CLI entrypoint: log next to the outputs, then score."""
    args = parse_args()
    log_dir = Path(os.path.expanduser(args.out_dir)).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = args.family if args.family == "spliceai" else args.prefix
    log_path = log_dir / f"score_site_probs.{tag}.{datetime.now():%Y%m%d-%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)])
    logger.info("CLI: %s", " ".join(sys.argv))
    logger.info("cwd=%s torch=%s", os.getcwd(), torch.__version__)
    score(args)


if __name__ == "__main__":
    main()
