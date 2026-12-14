#!/usr/bin/env python3
"""COMPUTE: per-variant change of the exon's 3-nt periodicity score, one variant group (pilot).

For a sample of OpenSplice variants of one group (``GROUPS``) in the most periodic exons:

* **Δ periodicity** ``d_excess`` = excess(mutant exon window) − excess(WT exon window), with
  Fig. 1's exon recipe unchanged (``compute_periodicity_exon.exon_window`` + ``score_window``:
  transcript sense, 3 nt trimmed at each end, cut to a multiple of 3).
* **Mutant**: the VCF edit ``ref -> alt`` at ``position`` (1-based, + strand, deletions
  left-anchored: deleted bases ``position+1 .. position+del_len``) applied to the exon's
  + strand sequence, then ``exon_window`` (reverse-complements on −).
* **Eligible**: exon ``excess`` >= its ``1 - --top-frac`` quantile over the scored exons
  (``data/compute/opensplice.periodicity.exon.tsv``; 0.5 = the median, 272 exons), and every
  changed base inside the WT score window (transcript offsets [3, 3 + win_len)), and the
  mutant exon still >= ``MIN_EXON`` (36) nt, Fig. 1's exon rule (else its window is < 30 nt;
  e.g. a 21-nt deletion in a 42-nt exon left a 15-nt window with S_3nt = 0). Every eligible
  variant has ``region_label == exon`` (asserted).
* **Groups** (``GROUPS``): ``missense``, ``synonymous``, ``stop_snv``, ``del1_stop``,
  ``del1_fs``, ``del3_inframe``, ``pooled`` (any type) and ``del1`` (every 1-nt deletion, any
  frame class; run with n = every eligible variant, 16,299).
* **Sample**: eligible sorted by ``variant_id``, permuted with ``--seed``, first
  ``--n-per-group`` rows (nested: n = 100 is a prefix of n = 1000). Fails if n > eligible.
* **y**: measured ``delta_psi_pct``; ``spliceai`` = SpliceAI (``spliceai.base.ens``) and
  ``loris`` = SpliceAI-LORIS (``spliceai.lncrna.ens``), inclusion-oriented (< 0 = predicted
  skipping), via ``compute_per_exon.add_scores`` (full coverage asserted).

Self-checks (asserted): WT score / expected / excess / win_len recomputed per sampled exon
equal the TSV's (1e-12), WT S_3nt > 0 and mutant S_3nt >= 0 (the count of S_mut = 0 is
logged; those rows are kept and have no finite log2 ratio: 1 ``del1_fs`` / ``del1`` variant
with ``--top-frac 1.0``, none in the top 50 %), ``ref`` equals the genome, the mutant exon is
L − del_len long and N-free, n rows written.

Writes ``<outdir>/variants.<group>.n<N>.tsv`` (variant_id, exon_key, group, del_len, offset,
score_wt, score_mut (raw S_3nt), expected_wt, expected_mut (its shuffle mean), excess_wt,
excess_mut (= score − expected), d_excess, delta_psi_pct, spliceai, loris; sample order) and
``variants.<group>.n<N>.<ts>.log`` beside it.

``--exact`` (csp052): ``MPRA``, ``PRED`` / ``DEL_PRED``, ``FRAME`` and ``STOP_GAIN`` from
``exact_inputs`` and the exon scores from ``data/compute.exact`` (``compute_periodicity_exon.py
--exact``); default outdir ``periodicity_variants/data/compute.exact``.

``--whole`` (``use_whole``): WT and mutant scored on the whole exon (``exon_window_whole`` +
``score_window(..., whole=True)``: every base, no 3' cut), WT scores from
``data/compute.exact.whole`` (``compute_periodicity_exon.py --whole``), so the top-``--top-frac``
exon pick follows the whole-exon excess. Eligibility is unchanged: changed bases inside the
*old* window, offsets [3, 3 + 3 floor((L - 6) / 3)) computed from ``exon_len`` (no edge
deletions), mutant exon >= ``MIN_EXON``. Default outdir gains ``.whole``. ``--check-ids TSV``
asserts that the sampled variant_id column equals that TSV's, in order (all_exons: the
``--top-frac 1.0`` samples are the live ones).

Release copy: ``--genome`` (GRCh38 HDF5) is required; ``--exact`` reads the frames
``exact_inputs.use_release_data(--data-dir)`` derives from the release tables, where the
deletion frame class is a stand-in built from ``del_stop_status`` (exact for ``del1_stop``,
``del1`` and ``pooled``), so the groups that need the full frame class (``del1_fs``,
``del3_inframe``) or ANNOVAR (``missense``, ``synonymous``, ``stop_snv``; not released) are
rejected; ``--periodicity`` = the ``compute_periodicity_exon.py`` table (default: its release
outdir); default outdir ``<repo>/runs/periodicity/fig2_exon_gain_and_bias/variants.exact[.whole]``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_per_exon import (  # noqa: E402
    DEL_PRED, METRICS_SCRIPT, MPRA, PRED, add_scores, import_script,
)
from compute_periodicity_exon import (  # noqa: E402
    GENOME, exon_window, exon_window_whole, fetch, score_window,
)
from compute_per_exon import ANALYSIS, ROOT  # noqa: E402  release copy (fig2 style inlined there)

LOGGER = logging.getLogger("compute_periodicity_variant")
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "periodicity" / HERE.name  # release copy: default outputs (git-ignored)
PERIODICITY = RUNS / "compute/opensplice.periodicity.exon.tsv"
# copied from fig2_opensplice_performance/compute_performance.py (FRAME, STOP_GAIN, IMPACT)
FRAME = MPRA.parent / "deletion_frame.parquet"  # coding frame class of every deletion
STOP_GAIN = HERE.parent / "fig1_1nt3nt_deletions/data/stop_gain/stop_gain.tsv"
IMPACT = (ANALYSIS / "data/benchmark-MPRA/analysis/protein-level-change"
          / "opensplice.protein_impact.tsv")  # ANNOVAR refGeneWithVer, key = variant_id
TRIM = 3  # = compute_periodicity_exon.TRIM (window starts at transcript offset 3)
MIN_EXON = 36  # = compute_periodicity_exon --min-exon default, applied to the mutant exon too
DNA = "NACGT"  # genome codes 0..4
# group -> (del_len | None = any, ANNOVAR exonicfunc_refgene | None, frame_class | None,
#           stop_gain | None); None = no filter
GROUPS: dict[str, tuple[int | None, str | None, str | None, bool | None]] = {
    "missense": (0, "nonsynonymous SNV", None, None),
    "synonymous": (0, "synonymous SNV", None, None),  # control
    "stop_snv": (0, "stopgain", None, None),
    "del1_stop": (1, None, "frameshift", True),
    "del1_fs": (1, None, "frameshift", False),
    "del3_inframe": (3, None, "aligned", None),  # control
    "pooled": (None, None, None, None),  # every exon-window variant, any type
    "del1": (1, None, None, None),  # every 1-nt deletion, any frame class (used in full)
}
#: release copy: groups whose frame class / ANNOVAR inputs the release does not carry
NOT_RELEASED_GROUPS: tuple[str, ...] = ("missense", "synonymous", "stop_snv", "del1_fs",
                                        "del3_inframe")
TOL = 1e-12
WHOLE = False  # --whole (use_whole): whole-exon window and scores


def top_exons(top_frac: float) -> pl.DataFrame:
    """Scored exons with ``excess`` >= the ``1 - top_frac`` quantile (exon_key, strand, ...)."""

    per = pl.read_csv(PERIODICITY, separator="\t")
    cut = float(per["excess"].quantile(1 - top_frac, interpolation="linear"))
    top = per.filter(pl.col("excess") >= cut)
    LOGGER.info("periodicity: %d scored exons (%s); excess >= %.4f (top %.2f): %d exons",
                per.height, PERIODICITY, cut, top_frac, top.height)
    return top.select("exon_key", "chrom", "strand", "start", "end", "exon_len", "win_len",
                      pl.col("score").alias("score_wt"), pl.col("expected").alias("expected_wt"),
                      pl.col("excess").alias("excess_wt"))


def eligible(group: str, top: pl.DataFrame) -> pl.DataFrame:
    """Variants of ``group`` in the ``top`` exons with every changed base in the WT window.

    Returns
    -------
    pl.DataFrame
        variant_id, exon_key, chrom, strand, start, end, exon_len, win_len, excess_wt,
        position, ref, alt, del_len, offset (transcript offset of the first changed base),
        delta_psi_pct; sorted by variant_id.
    """

    del_len, func, frame_class, stop_gain = GROUPS[group]
    v = (pl.read_parquet(MPRA, columns=["variant_id", "exon_id", "del_len", "position", "ref",
                                        "alt", "region_label", "delta_psi_pct"])
         .filter(pl.lit(True) if del_len is None else pl.col("del_len") == del_len)
         .rename({"exon_id": "exon_key"})
         .join(top, on="exon_key", how="inner", validate="m:1"))
    n_type = v.height
    # changed bases, + strand: the SNV base, or position+1 .. position+del_len
    first = pl.col("position") + (pl.col("del_len") > 0).cast(pl.Int64)
    last = pl.col("position") + pl.col("del_len")
    plus = pl.col("strand") == "+"
    o_lo = pl.when(plus).then(first - pl.col("start")).otherwise(pl.col("end") - last)
    o_hi = pl.when(plus).then(last - pl.col("start")).otherwise(pl.col("end") - first)
    # --whole: the TSV's win_len is the exon; eligibility keeps the old window, from exon_len
    old_win = (pl.col("exon_len") - 2 * TRIM) // 3 * 3 if WHOLE else pl.col("win_len")
    v = (v.with_columns(offset=o_lo, o_hi=o_hi)
         .filter((pl.col("offset") >= TRIM) & (pl.col("o_hi") < TRIM + old_win))
         .drop("o_hi"))
    n_win = v.height
    v = v.filter(pl.col("exon_len") - pl.col("del_len") >= MIN_EXON)
    n_len = v.height
    if func is not None:
        impact = pl.read_csv(IMPACT, separator="\t", infer_schema_length=0,
                             columns=["key", "exonicfunc_refgene"])
        v = v.join(impact, left_on="variant_id", right_on="key", how="left", validate="1:1")
        assert v["exonicfunc_refgene"].null_count() == 0, "SNVs missing from IMPACT"
        v = v.filter(pl.col("exonicfunc_refgene") == func).drop("exonicfunc_refgene")
    elif frame_class is not None:
        frame = pl.read_parquet(FRAME, columns=["variant_key", "frame_class"])
        stop = pl.read_csv(STOP_GAIN, separator="\t", columns=["variant_id", "stop_gain"],
                           schema_overrides={"stop_gain": pl.Boolean})
        v = (v.join(frame, left_on="variant_id", right_on="variant_key", how="left",
                    validate="1:1")
             .join(stop, on="variant_id", how="left", validate="1:1"))
        assert v["frame_class"].null_count() == 0, f"deletions missing from {FRAME}"
        keep = pl.col("frame_class") == frame_class
        if stop_gain is not None:
            keep &= pl.col("stop_gain") == stop_gain  # null (undetermined) never matches
        v = v.filter(keep).drop("frame_class", "stop_gain")
    labels = v["region_label"].unique().to_list()
    assert labels == ["exon"], f"eligible {group} variants with region_label {labels}"
    LOGGER.info("eligible %s: del_len %s in top exons %s -> changed bases in the window %s "
                "-> mutant exon >= %d nt %s -> group rule %s (%d exons); by del_len %s", group,
                "any" if del_len is None else del_len, f"{n_type:,}", f"{n_win:,}", MIN_EXON,
                f"{n_len:,}", f"{v.height:,}", v["exon_key"].n_unique(),
                dict(sorted(v.group_by("del_len").len().iter_rows())))
    return v.drop("region_label").sort("variant_id")


def sample(v: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    """First ``n`` rows of a seeded permutation of ``v`` (sorted by variant_id): nested in n."""

    if n > v.height:
        raise SystemExit(f"--n-per-group {n} > {v.height} eligible variants")
    perm = np.random.default_rng(seed).permutation(v.height)[:n]
    return v[perm]


def score_variants(s: pl.DataFrame) -> pl.DataFrame:
    """Add score_mut, expected_mut, excess_mut and d_excess (mutant − WT), with the self-checks."""

    mut, wt_gap = [], 0.0
    wt_cache: dict[str, np.ndarray] = {}
    window = exon_window_whole if WHOLE else exon_window
    with h5py.File(GENOME, "r") as f:
        for r in s.iter_rows(named=True):
            raw = wt_cache.get(r["exon_key"])
            if raw is None:
                raw = fetch(f, r["chrom"], r["start"] - 1, r["end"])
                win = window(raw, r["strand"])
                assert len(win) == r["win_len"] and not (win == 0).any(), r["exon_key"]
                wt = score_window(win, WHOLE)
                wt_gap = max(wt_gap, *(abs(wt[k] - r[f"{k}_wt"])
                                       for k in ("score", "expected", "excess")))
                wt_cache[r["exon_key"]] = raw
            ref = "".join(DNA[c] for c in fetch(f, r["chrom"], r["position"] - 1,
                                                r["position"] - 1 + len(r["ref"])))
            assert ref == r["ref"], f"{r['variant_id']}: ref {r['ref']} != genome {ref}"
            i = r["position"] - r["start"]  # 0-based + strand index of the VCF position
            alt = np.array([DNA.index(b) for b in r["alt"]], dtype=raw.dtype)
            edited = np.concatenate([raw[:i], alt, raw[i + len(r["ref"]):]])
            assert len(edited) == r["exon_len"] - r["del_len"], r["variant_id"]
            win = window(edited, r["strand"])
            assert not (win == 0).any(), r["variant_id"]
            mut.append(score_window(win, WHOLE))
    assert wt_gap < TOL, f"WT scores differ from {PERIODICITY}: max |diff| {wt_gap:.3g}"
    LOGGER.info("check: WT score / expected / excess of %d exons = TSV (max |diff| %.2g); ref = "
                "genome for %d variants; mutant exon length = L - del_len", len(wt_cache),
                wt_gap, s.height)
    out = s.with_columns(**{f"{k}_mut": pl.Series([m[k] for m in mut])
                            for k in ("score", "expected", "excess")})
    assert (out["score_wt"] > 0).all() and (out["score_mut"] >= 0).all()
    # S_mut = 0 (no 3-nt signal left; log2 ratio -inf) is kept; the panels drop it
    LOGGER.info("mutant windows with S_3nt = 0 (kept): %d",
                int((out["score_mut"] == 0).sum()))
    return out.with_columns(d_excess=pl.col("excess_mut") - pl.col("excess_wt"))


def use_exact(data_dir: Path) -> None:
    """Swap the OpenSplice inputs for the csp052 exact-site ones (``exact_inputs``; release:
    derived from ``data_dir`` by ``exact_inputs.use_release_data``).

    ``MPRA``, ``FRAME``, ``STOP_GAIN``; ``PRED`` / ``DEL_PRED`` = ``exact_inputs.PRED`` snv /
    del; ``PERIODICITY`` = ``data/compute.exact`` (``compute_periodicity_exon.py --exact``).
    """

    global PRED, DEL_PRED, PERIODICITY
    sys.path.insert(0, str(ROOT / "variant_effect" / "metrics"))
    import exact_inputs  # noqa: E402  (only under --exact)

    exact_inputs.use_release_data(data_dir)
    exact_inputs.swap(sys.modules[__name__], ["MPRA", "FRAME", "STOP_GAIN"])
    PRED, DEL_PRED = exact_inputs.PRED["snv"], exact_inputs.PRED["del"]
    PERIODICITY = RUNS / "compute.exact/opensplice.periodicity.exon.tsv"
    LOGGER.info("--exact: MPRA %s, PRED %s, DEL_PRED %s, FRAME %s, STOP_GAIN %s, PERIODICITY %s",
                MPRA, PRED, DEL_PRED, FRAME, STOP_GAIN, PERIODICITY)


def use_whole() -> None:
    """``--whole``: whole-exon window and scores; WT exon scores from the ``.whole`` dir."""

    global WHOLE, PERIODICITY
    WHOLE = True
    PERIODICITY = PERIODICITY.parent.with_name(PERIODICITY.parent.name + ".whole") / PERIODICITY.name
    LOGGER.info("--whole: whole-exon window and scores; PERIODICITY %s", PERIODICITY)


def setup_logging(log_path: Path) -> None:
    """Log to stderr and ``log_path`` with timestamps."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--group", required=True, choices=list(GROUPS))
    parser.add_argument("--n-per-group", type=int, default=100,
                        help="variants sampled (default 100; nested across n)")
    parser.add_argument("--seed", type=int, default=0, help="permutation seed (default 0)")
    parser.add_argument("--top-frac", type=float, default=0.5,
                        help="keep exons with excess >= its 1 - top_frac quantile (default "
                        "0.5 = the median)")
    parser.add_argument("--outdir", default=str(RUNS / "variants"))
    parser.add_argument("--genome", required=True,
                        help="GRCh38 primary assembly as HDF5 (one uint8 array per chrom, "
                        "N/A/C/G/T = 0..4; periodicity/fasta_to_h5.py)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="release data/ (predictions/opensplice.tsv.gz)")
    parser.add_argument("--periodicity", default=None,
                        help="compute_periodicity_exon.py table (default: its default outdir "
                        "under runs/, .exact / .whole as the flags)")
    parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                        help="on by default (2026-11-19; --no-exact: the retired ±3 readout); "
                        "csp052 exact-site inputs (exact_inputs) and data/compute.exact "
                        "exon scores; default outdir periodicity_variants/data/compute.exact")
    parser.add_argument("--whole", action="store_true",
                        help="score WT and mutant on the whole exon (use_whole); default outdir "
                        "gains .whole")
    parser.add_argument("--check-ids", default=None,
                        help="TSV whose variant_id column the sample must equal (in order)")
    args = parser.parse_args()
    if args.group in NOT_RELEASED_GROUPS:
        parser.error(f"--group {args.group}: needs inputs the release does not carry")
    global GENOME
    GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome)))
    if args.outdir == parser.get_default("outdir"):
        args.outdir += (".exact" if args.exact else "") + (".whole" if args.whole else "")
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    stem = f"variants.{args.group}.n{args.n_per_group}"
    log = outdir / f"{stem}.{time.strftime('%Y%m%d_%H%M%S')}.log"
    setup_logging(log)
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    if args.exact:
        use_exact(Path(os.path.expandvars(os.path.expanduser(args.data_dir))))
    if args.whole:
        use_whole()  # after use_exact: PERIODICITY = data/compute.exact.whole
    if args.periodicity:  # release copy
        global PERIODICITY
        PERIODICITY = Path(os.path.expandvars(os.path.expanduser(args.periodicity)))
    LOGGER.info("variants: %s; genome: %s", MPRA, GENOME)

    v = eligible(args.group, top_exons(args.top_frac))
    s = score_variants(sample(v, args.n_per_group, args.seed))
    mod = import_script("compute_group_metrics", METRICS_SCRIPT)
    # SNVs and deletions are scored from different tables; "order" keeps the sample order
    s = s.with_row_index("order").with_columns(is_del=pl.col("del_len") > 0)
    s = (pl.concat([add_scores(part.drop("is_del"), "spliceai", mod, DEL_PRED if is_del else PRED)
                    for (is_del,), part in s.partition_by("is_del", as_dict=True).items()])
         .sort("order").rename({"base": "spliceai", "ft": "loris"}))
    out = s.with_columns(group=pl.lit(args.group)).select(
        "variant_id", "exon_key", "group", "del_len", "offset", "score_wt", "score_mut",
        "expected_wt", "expected_mut", "excess_wt", "excess_mut", "d_excess", "delta_psi_pct",
        "spliceai", "loris")
    assert out.height == args.n_per_group and out.null_count().sum_horizontal().item() == 0
    if args.check_ids:
        ref = pl.read_csv(args.check_ids, separator="\t", columns=["variant_id"])["variant_id"]
        assert out["variant_id"].equals(ref), f"variant_id differ from {args.check_ids}"
        LOGGER.info("check: variant_id = %s (%d, same order)", args.check_ids, ref.len())
    path = outdir / f"{stem}.tsv"
    out.write_csv(path, separator="\t")
    LOGGER.info("sample: %d of %s eligible (seed %d), %d exons; d_excess min / median / max "
                "%.5f / %.5f / %.5f", out.height, f"{v.height:,}", args.seed,
                out["exon_key"].n_unique(), out["d_excess"].min(), out["d_excess"].median(),
                out["d_excess"].max())
    LOGGER.info("wrote %s", path)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
