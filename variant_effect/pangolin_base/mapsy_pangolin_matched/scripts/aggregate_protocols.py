#!/usr/bin/env python3
r"""Rebuild MaPSy variant scores under three protocols from raw per-member site probabilities.

Reads ``<raw-dir>/<member>.tsv`` (``score_site_probs.py``) and writes
``<out-dir>/<model>.<protocol>.tsv`` with ``variant_key, score, donor_delta,
acceptor_delta`` (the ``../../scripts/eval_mapsy.py`` contract):

============  =========  ==========================  ===============================  ============
protocol      site read  SpliceAI per site           Pangolin aggregation             score
============  =========  ==========================  ===============================  ============
``ours``      ±3 max     channel-specific            mean of all nets                 Δdon + Δacc
``exact``     exact      channel-specific            mean of all nets                 Δdon + Δacc
``paper``     exact      Δ max(P_don, P_acc) on the  per-tissue replicate-mean Δ,     mean(Δ5′, Δ3′)
                         member-mean probabilities   signed max-|Δ| tissue
============  =========  ==========================  ===============================  ============

``paper`` follows Zeng & Li 2022 (Pangolin, Genome Biol) Methods + ``pangolin.py
--score_exons``: per tissue, ``compute_score`` averages alt−ref over the replicates, takes
``loss = min`` / ``gain = max`` over tissues, and reports ``[loss, gain][argmax |.|]``.
SpliceAI members under ``paper`` are also written (``<out-dir>/members/``) as replicates.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import polars as pl

logger = logging.getLogger("aggregate_protocols")
TISSUES = [0, 2, 4, 6]
MODELS = {
    "spliceai.lncrna.ens": [f"spliceai.lncrna.m{i}" for i in range(1, 6)],
    "spliceai.base.ens": [f"spliceai.base.m{i}" for i in range(1, 6)],
    "pangolin.v1.ens": [f"pangolin.v1.t{t}r{r}" for t in TISSUES for r in range(1, 6)],
    "pangolin.v2.ens": [f"pangolin.v2.t{t}r{r}" for t in TISSUES for r in range(1, 4)],
}
SITES = ("donor", "acceptor")
Probs = dict[str, np.ndarray]


def load_member(path: str, keys: list[str] | None) -> tuple[list[str], Probs]:
    """Read one raw member TSV; check its key order against ``keys`` (if given)."""
    df = pl.read_csv(path, separator="\t")
    k = df["variant_key"].to_list()
    assert keys is None or k == keys, f"{path}: variant order differs from the first member"
    return k, {c: df[c].to_numpy().astype(np.float64) for c in df.columns if c != "variant_key"}


def mean_probs(members: list[Probs]) -> Probs:
    """Element-wise mean over members of every probability column."""
    return {c: np.mean([m[c] for m in members], axis=0) for c in members[0]}


def channel_specific(p: Probs, read: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Our protocol: Δ P_don at the donor, Δ P_acc at the acceptor, score = sum."""
    dd = p[f"donor_alt_pdon_{read}"] - p[f"donor_ref_pdon_{read}"]
    da = p[f"acceptor_alt_pacc_{read}"] - p[f"acceptor_ref_pacc_{read}"]
    return dd, da, dd + da


def spliceai_paper(p: Probs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paper SpliceAI: Δ of max(P_don, P_acc) at the exact site; score = mean of sites."""
    def site_max(s: str, a: str) -> np.ndarray:
        return np.maximum(p[f"{s}_{a}_pdon_exact"], p[f"{s}_{a}_pacc_exact"])
    dd, da = (site_max(s, "alt") - site_max(s, "ref") for s in SITES)
    return dd, da, (dd + da) / 2


def pangolin_site(by_tissue: list[list[Probs]], site: str) -> np.ndarray:
    """Pangolin ``compute_score`` + ``--score_exons`` at one exact site (signed max-|Δ|)."""
    col = f"{site}_{{}}_pdon_exact"                  # pdon == pacc == P(splice) for Pangolin
    delta = np.stack([np.mean([m[col.format("alt")] - m[col.format("ref")] for m in reps], axis=0)
                      for reps in by_tissue])        # (4 tissues, n): replicate-mean Δ
    loss, gain = delta.min(axis=0), delta.max(axis=0)
    return np.where(np.abs(gain) > np.abs(loss), gain, loss)   # np.argmax tie -> loss


def write(path: str, keys: list[str], dd: np.ndarray, da: np.ndarray, score: np.ndarray) -> None:
    """Write one ``variant_key, score, donor_delta, acceptor_delta`` TSV."""
    assert np.isfinite(score).all(), path
    pl.DataFrame({"variant_key": keys, "score": score, "donor_delta": dd,
                  "acceptor_delta": da}).write_csv(path, separator="\t")
    logger.info("wrote %s (n=%d, mean score %.5f)", path, len(keys), float(score.mean()))


def main() -> None:
    """CLI entrypoint."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True, help="dir of raw per-member site-probability TSVs")
    p.add_argument("--out-dir", required=True, help="output dir for <model>.<protocol>.tsv")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    logger.info("CLI: %s  cwd=%s", " ".join(sys.argv), os.getcwd())
    raw, out = os.path.expanduser(args.raw_dir), os.path.expanduser(args.out_dir)
    os.makedirs(os.path.join(out, "members"), exist_ok=True)

    keys = None
    for model, names in MODELS.items():
        members = []
        for n in names:
            keys, m = load_member(os.path.join(raw, f"{n}.tsv"), keys)
            members.append(m)
        assert keys is not None
        ens = mean_probs(members)
        for proto, read in (("ours", "w3"), ("exact", "exact")):
            write(os.path.join(out, f"{model}.{proto}.tsv"), keys, *channel_specific(ens, read))
        if model.startswith("spliceai"):
            write(os.path.join(out, f"{model}.paper.tsv"), keys, *spliceai_paper(ens))
            for n, m in zip(names, members):          # spliceai.lncrna.m1 -> spliceai.lncrna.paper.m1
                fam, idx = n.rsplit(".", 1)
                write(os.path.join(out, "members", f"{fam}.paper.{idx}.tsv"), keys, *spliceai_paper(m))
        else:
            for m in members:                         # single merged head: both channels identical
                assert all(np.array_equal(m[f"{s}_{a}_pdon_{r}"], m[f"{s}_{a}_pacc_{r}"])
                           for s in SITES for a in ("ref", "alt") for r in ("exact", "w3"))
            reps = len(names) // len(TISSUES)
            by_tissue = [members[k * reps:(k + 1) * reps] for k in range(len(TISSUES))]
            assert all(names[k * reps].split(".")[-1].startswith(f"t{t}r") for k, t in enumerate(TISSUES))
            dd, da = (pangolin_site(by_tissue, s) for s in SITES)
            write(os.path.join(out, f"{model}.paper.tsv"), keys, dd, da, (dd + da) / 2)


if __name__ == "__main__":
    main()
