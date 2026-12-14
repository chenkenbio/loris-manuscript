#!/usr/bin/env python3
r"""COMPUTE: FAS exon-6 indel library at the exact annotated sites (ρ, CIs, paired Δρ + Holm).

Moved from the analysis repo's ``fas-indel-eval/scripts/evaluate_fas.py`` (ssu008, frozen
there). Since 2026-11-20 every arm is scored as on the other benchmarks (OpenSplice / Vex-seq /
MaPSy / MFASS, csp052): the probability read at the two annotated sites only (acceptor =
first exon base 89,010,753, donor = last exon base 89,010,815, hg38), score = Σ_sites
(ALT − REF), inclusion-positive. The paper's ±50-nt max-Δ rule (the first maximum of DS_AG /
AL / DG / DL, negated for losses), its 2-dp reproduction gate against the paper's Source Data
and the ``score_fas*.py`` Δ tracks are retired: ``archived/pm50_readout/`` (README there).

Scores: csp059 (``exact_inputs.FAS_PREDS`` / ``FAS_MEMBERS``, the only names for these files):
REF / ALT per site for every member; the ensemble = member-mean REF and ALT per site, then
Σ (ALT − REF) (the ``supp_logit_scale`` prob score). Every arm, the official Pangolin base
(``pangolin.published.ens``, 12 ``.v2`` nets) included, goes through the same rule.

Spearman ρ(PSI, score) per class with bootstrap 95% CIs, for two protocols:
``by_name`` (paper n = 189/1985/5744; equivalent names counted separately) and
``unique_seq`` (score averaged over the names of one exon sequence; n =
189/1451/4336). ``by_name`` uses a cluster bootstrap over ``seq_group`` (equivalent
names share one sequence and one PSI, so they are not independent); ``unique_seq``
resamples sequences i.i.d. (the same thing). Paired Δρ = ρ(a) − ρ(b) on the same
resamples; two-sided bootstrap p, Holm-adjusted within each protocol over
``HOLM_PAIRS`` × 4 classes = 20 tests (p = 0 floored at 1/B before adjusting).
``EXTRA_PAIRS`` are reported unadjusted. Members get point ρ only (``rho_by_member.tsv``),
not bootstrapped. The resample indices depend only on the RNG seed and the rows, not on
the predictor set, so adding an arm leaves the other predictors' CIs and p unchanged.

Asserts: every member file has the 7,918 table keys, no NaN; the ``by_name`` / ``all`` ρ of
the 10 FT-pair models equals ``supp_logit_scale``'s prob heatmap (``LOGIT_PROB_FAS``, its own
loader over the same files; <= 1e-9) and their member lists equal its ``sources``.

Writes ``<out-dir>/{scores.tsv.gz, rho_by_class.tsv, rho_by_member.tsv, delta_rho.tsv,
rho_by_length.tsv, summary.md}`` and ``compute.<ts>.log``.

Author: Ken Chen (chenkenbio@gmail.com)
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import logging
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import CLASSES, HERE, LABELS, MODELS, TABLE, expand  # noqa: E402

sys.path.insert(0, str(HERE.parent))
import exact_inputs  # noqa: E402

logger = logging.getLogger("compute_fas")

#: the extended base vs lncRNA-FT pairs' other arms (fig2_mfass_vexseq_mapsy/extended_ft_pairs,
#: csp041): one-hot Pangolin lncRNA-FT (its base = pangolin.published.ens) and AG / SpT base + FT,
#: one checkpoint each (SpT FT = csp045 full lr 1e-4)
FT_PAIR_EXTRAS = ["pangolin.lncrna.ens12", "ag.base.S16384", "ag.decFT.lr5e-4.S16384", "spt.base",
                  "spt.fullFT.lr1e-4"]
ARMS = list(MODELS) + FT_PAIR_EXTRAS
LEN_BINS = [(1, 3), (4, 10), (11, 20), (21, 40), (41, 60)]   # deletion length strata
N_ROWS = 7_918
SITE_COLS = ("donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt")
#: Holm family (predictor minus reference): the model comparisons of the figure
HOLM_PAIRS = [("pangolin.published.ens", "spliceai.base.ens"),
              ("spliceai.lncrna.ens", "pangolin.published.ens"),
              ("spliceai.lncrna.ens", "spliceai.base.ens"),
              ("pangolin.lncrna.ls0.05.ens", "pangolin.published.ens"),
              ("spliceai.lncrna.ens", "pangolin.lncrna.ls0.05.ens")]
#: reported unadjusted: SpliceBERT lncRNA-FT − its base; csp041: the one-hot Pangolin
#: lncRNA-FT − the .v2 Pangolin base, AG / SpT lncRNA-FT − base
EXTRA_PAIRS = [("splicebert.lncrna.ens", "splicebert.base.ens"),
               ("pangolin.lncrna.ens12", "pangolin.published.ens"),
               ("ag.decFT.lr5e-4.S16384", "ag.base.S16384"),
               ("spt.fullFT.lr1e-4", "spt.base")]
LOGIT = HERE.parent / "supp_logit_scale"
#: supp_logit_scale prob-space ST1 heatmap of FAS (compute_logit.py, the same csp059 files)
LOGIT_PROB_FAS = LOGIT / "data" / "prob" / "heatmap" / "fas.csv"
#: FT-pair model id (sources / style.FT_PAIRS) -> FAS arm id, where they differ
FAS_IDS = {"pangolin.base.ens12": "pangolin.published.ens"}


def arm_stem(arm: str) -> str:
    """Member-column prefix of an arm: ``spliceai.lncrna.ens`` -> ``spliceai.lncrna``."""
    return arm.removesuffix(".ens")


def member_label(stem: str) -> str:
    """Member name of a csp059 stem: the part after the family (``spliceai.base.m1`` -> ``m1``)."""
    return stem.split(".", 2)[-1]


def load_arm(arm: str, keys: pl.Series) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exact-site scores of one arm, in ``keys`` order.

    Parameters
    ----------
    arm : str
        ``exact_inputs.FAS_MEMBERS`` key.
    keys : pl.Series
        ``variant_id`` of the FAS table.

    Returns
    -------
    tuple
        Ensemble score (member-mean REF / ALT per site, Σ (ALT − REF)) and member stem ->
        the member's own Σ (ALT − REF).
    """
    frames, members = [], {}
    for stem in exact_inputs.FAS_MEMBERS[arm]:
        path = exact_inputs.FAS_PREDS / f"{stem}.tsv"
        f = pl.read_csv(path, separator="\t", columns=["variant_id", *SITE_COLS],
                        schema_overrides={c: pl.Float64 for c in SITE_COLS})
        assert f.height == N_ROWS and f["variant_id"].is_unique().all(), (path, f.height)
        f = pl.DataFrame({"variant_id": keys}).join(f, on="variant_id", how="left",
                                                    validate="1:1")
        assert f.select(pl.any_horizontal([pl.col(c).is_null() | pl.col(c).is_nan()
                                           for c in SITE_COLS]).sum()).item() == 0, path
        frames.append(f)
        members[stem] = ((f["donor_alt"] - f["donor_ref"])
                         + (f["acceptor_alt"] - f["acceptor_ref"])).to_numpy()
    mean = {c: np.mean([f[c].to_numpy() for f in frames], axis=0) for c in SITE_COLS}
    ens = (mean["donor_alt"] - mean["donor_ref"]) + (mean["acceptor_alt"] - mean["acceptor_ref"])
    return ens, members


def check_logit_reference(df: pl.DataFrame) -> None:
    """Assert the FT-pair members = ``sources.CSP059_MEMBERS`` and ρ_all = its prob heatmap.

    Parameters
    ----------
    df : pl.DataFrame
        The score table (``psi`` + one ensemble column per arm), every name counted
        (protocol ``by_name``, class ``all``).
    """
    spec = importlib.util.spec_from_file_location("logit_sources", LOGIT / "sources.py")
    assert spec is not None and spec.loader is not None
    src = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = src                  # dataclasses look their module up there
    spec.loader.exec_module(src)
    heat = pl.read_csv(LOGIT_PROB_FAS)
    for backbone, pair in src.FT_PAIRS.items():
        row = heat.filter(pl.col("backbone") == backbone).row(0, named=True)
        assert row["n"] == N_ROWS, row
        for model, ref in zip(pair, (row["base"], row["lncrna"])):
            arm = FAS_IDS.get(model, model)
            assert exact_inputs.FAS_MEMBERS[arm] == src.CSP059_MEMBERS[model], (arm, model)
            mine = spearman(df["psi"].to_numpy(), df[arm].to_numpy())
            assert abs(mine - ref) <= 1e-9, (arm, mine, ref)
            logger.info("logit prob heatmap check %-24s rho_all %.6f == %.6f (%s)", arm, mine,
                        ref, LOGIT_PROB_FAS.name)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman ρ (average ranks for ties)."""
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def boot_rho(psi: np.ndarray, scores: dict[str, np.ndarray], n_boot: int,
             seed: int = 0, groups: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Bootstrap Spearman ρ(psi, score) for several scores on shared resamples.

    Parameters
    ----------
    psi : np.ndarray
        Measured PSI.
    scores : dict[str, np.ndarray]
        Predictor name -> score (same rows as ``psi``).
    n_boot : int
        Number of resamples.
    seed : int
        RNG seed.
    groups : np.ndarray, optional
        Cluster label per row (e.g. ``seq_group``). If given, whole clusters are drawn
        with replacement and their member rows concatenated; otherwise rows are i.i.d.

    Returns
    -------
    dict[str, np.ndarray]
        Predictor name -> ``(n_boot,)`` bootstrap ρ.
    """
    rng = np.random.default_rng(seed)
    if groups is not None:
        _, gi = np.unique(groups, return_inverse=True)
        members = np.split(np.argsort(gi, kind="stable"), np.cumsum(np.bincount(gi))[:-1])
    out = {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        if groups is None:
            idx = rng.integers(0, len(psi), len(psi))
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        rp = rankdata(psi[idx])
        for k, s in scores.items():
            out[k][b] = np.corrcoef(rp, rankdata(s[idx]))[0, 1]
    return out


def compute(args: argparse.Namespace) -> None:
    """Run the full computation and write all outputs."""
    t0 = time.time()
    od = expand(args.out_dir)
    tbl = pl.read_csv(expand(args.table), separator="\t")
    assert tbl.height == N_ROWS and tbl["variant_id"].is_unique().all(), tbl.height
    df = tbl.select("id", "class", "seq_group", "variant_id", "psi")
    exact_inputs.check_fas(args.arms)

    member_cols: dict[str, list[tuple[str, str]]] = {}   # arm -> [(member, column)]
    for arm in args.arms:
        ens, members = load_arm(arm, df["variant_id"])
        cols = {arm: ens}
        member_cols[arm] = []
        for stem, score in members.items():
            m = member_label(stem)
            col = f"{arm_stem(arm)}.{m}"
            cols[col] = score
            member_cols[arm].append((m, col))
        df = df.with_columns(*[pl.Series(k, v) for k, v in cols.items()])
        logger.info("%s: scored %d variants, %d members (%s/{%s}.tsv)", arm, df.height,
                    len(members), exact_inputs.FAS_PREDS, ",".join(members))
    od.mkdir(parents=True, exist_ok=True)
    # polars write_csv never compresses (and corrupts a gzip handle): serialise, then gzip
    with gzip.open(od / "scores.tsv.gz", "wt") as fh:
        fh.write(df.write_csv(separator="\t"))
    if args.check_logit:
        check_logit_reference(df)

    # ---- rho by class, two protocols, bootstrap ---------------------------
    preds = list(args.arms)
    mcols = [col for arm in args.arms for _, col in member_cols[arm]]
    uniq = df.group_by("seq_group", maintain_order=True).agg(
        pl.col("class").first(), pl.col("psi").first(), *[pl.col(p).mean() for p in preds + mcols])
    pairs = [pr for pr in HOLM_PAIRS + EXTRA_PAIRS if pr[0] in preds and pr[1] in preds]
    rows, drows, mrows = [], [], []
    for proto, d, boot in (("by_name", df, "cluster_seq"), ("unique_seq", uniq, "iid_seq")):
        for c in CLASSES:
            sub = d if c == "all" else d.filter(pl.col("class") == c)
            psi = sub["psi"].to_numpy()
            sc = {p: sub[p].to_numpy() for p in preds}
            bs = boot_rho(psi, sc, args.n_boot, seed=args.seed,
                          groups=sub["seq_group"].to_numpy() if boot == "cluster_seq" else None)
            for p in preds:
                lo, hi = np.quantile(bs[p], [0.025, 0.975])
                rows.append({"protocol": proto, "class": c, "predictor": p, "bootstrap": boot,
                             "n": len(psi), "rho": spearman(psi, sc[p]), "ci_lo": lo, "ci_hi": hi})
            for a, b in pairs:
                dd = bs[a] - bs[b]
                p2 = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                drows.append({"protocol": proto, "class": c, "predictor": a, "reference": b,
                              "bootstrap": boot, "n": len(psi),
                              "delta_rho": spearman(psi, sc[a]) - spearman(psi, sc[b]),
                              "ci_lo": float(np.quantile(dd, 0.025)),
                              "ci_hi": float(np.quantile(dd, 0.975)), "p_boot": p2, "p_holm": None})
            for arm in args.arms:                     # point ρ per member (+ the ensemble)
                for m, col in member_cols[arm] + [("ensemble", arm)]:
                    mrows.append({"protocol": proto, "class": c, "arm": arm, "member": m,
                                  "predictor": col, "n": len(psi),
                                  "rho": spearman(psi, sub[col].to_numpy())})
            logger.info("%s / %s: bootstrap (%s, B=%d) done", proto, c, boot, args.n_boot)
        fam = [r for r in drows if r["protocol"] == proto and (r["predictor"], r["reference"]) in HOLM_PAIRS]
        if fam:
            adj = multipletests([max(r["p_boot"], 1 / args.n_boot) for r in fam], method="holm")[1]
            for r, q in zip(fam, adj):
                r["p_holm"] = float(q)
            logger.info("%s: Holm family of %d tests", proto, len(fam))
    rho = pl.DataFrame(rows)
    dr = pl.DataFrame(drows, infer_schema_length=None)
    rmem = pl.DataFrame(mrows)
    rho.write_csv(od / "rho_by_class.tsv", separator="\t")
    dr.write_csv(od / "delta_rho.tsv", separator="\t")
    rmem.write_csv(od / "rho_by_member.tsv", separator="\t")

    # ---- rho by indel length (by_name, point estimates) -------------------
    bins = [("deletion", lo, hi) for lo, hi in LEN_BINS] + [("insertion", k, k) for k in (1, 2, 3, 4)]
    kdf = df.with_columns(pl.col("id").str.extract(r"_k(\d+)_", 1).cast(pl.Int64).alias("k"))
    lrows = []
    for c, lo, hi in bins:
        sub = kdf.filter((pl.col("class") == c) & pl.col("k").is_between(lo, hi))
        lrows.append({"class": c, "k": f"{lo}-{hi}" if lo != hi else str(lo), "n": sub.height,
                      **{p: spearman(sub["psi"].to_numpy(), sub[p].to_numpy()) for p in preds}})
    rlen = pl.DataFrame(lrows)
    rlen.write_csv(od / "rho_by_length.tsv", separator="\t")
    write_summary(od, rho, dr, rmem, rlen, args)
    logger.info("done in %.1f s", time.time() - t0)


def fmt_p(r: dict, n_boot: int) -> tuple[str, str]:
    """Format ``p_boot`` and ``p_holm`` of a ``delta_rho`` row for markdown.

    Parameters
    ----------
    r : dict
        ``delta_rho`` row.
    n_boot : int
        Number of resamples (p = 0 is shown as ``<1/B``).

    Returns
    -------
    tuple[str, str]
        Formatted p and p_holm (``—`` if not in the Holm family, ``≤`` if floored).
    """
    p = f"<{1 / n_boot:.2g}" if r["p_boot"] == 0 else f"{r['p_boot']:.3g}"
    if r["p_holm"] is None:
        return p, "—"
    return p, ("≤" if r["p_boot"] == 0 else "") + f"{r['p_holm']:.3g}"


def write_summary(od: Path, rho: pl.DataFrame, dr: pl.DataFrame,
                  rmem: pl.DataFrame, rlen: pl.DataFrame, args: argparse.Namespace) -> None:
    """Write ``summary.md`` from the computed tables.

    Parameters
    ----------
    od : Path
        Output directory.
    rho, dr, rmem, rlen : pl.DataFrame
        ``rho_by_class``, ``delta_rho``, ``rho_by_member`` and ``rho_by_length`` tables.
    args : argparse.Namespace
        CLI args (for provenance).
    """
    L = ["# FAS exon-6 indel library — Fig. 2 FAS sub / ins / del (ssu009), exact site", "",
         f"Generated by `compute_fas.py` ({time.strftime('%Y-%m-%d %H:%M')}); "
         f"arms: {', '.join(args.arms)}; N_BOOT={args.n_boot}, seed {args.seed}. "
         "Score = Σ (ALT − REF) of the member-mean probability at the annotated acceptor "
         "(89,010,753) and donor (89,010,815), csp059 member files "
         f"(`{exact_inputs.FAS_PREDS}`); the paper's ±50-nt max-Δ readout is retired "
         "(`archived/pm50_readout/`).", "",
         "Labels: " + "; ".join(f"`{k}` = {v}" for k, v in LABELS.items()) + ".", ""]
    for proto in ("by_name", "unique_seq"):
        sub = rho.filter(pl.col("protocol") == proto)
        L += ["", f"## Spearman ρ(PSI, score) — {proto} ({sub['bootstrap'][0]} bootstrap CI)", "",
              "| predictor | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
        ns = {c: sub.filter(pl.col("class") == c)["n"][0] for c in CLASSES}
        L.append("| n | " + " | ".join(str(ns[c]) for c in CLASSES) + " |")
        for p in sub["predictor"].unique(maintain_order=True):
            cells = []
            for c in CLASSES:
                r = sub.filter((pl.col("predictor") == p) & (pl.col("class") == c)).row(0, named=True)
                cells.append(f"{r['rho']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
            L.append(f"| {p} | " + " | ".join(cells) + " |")
    L += ["", "## Pairwise significance (paired Δρ, Holm-adjusted)", "",
          "Separate per-model CIs are not used to compare models: every predictor scores the same "
          "variants against the same PSI, so their ρ co-vary across resamples and Δρ on shared "
          "resamples has a far smaller variance than the separate CIs imply. `by_name` resamples "
          "`seq_group` clusters (equivalent names share one sequence and one PSI); `unique_seq` "
          f"resamples sequences i.i.d. Holm over {len(HOLM_PAIRS)} comparisons × {len(CLASSES)} "
          "classes within each protocol; p = 0 is floored at 1/B before adjusting (shown as ≤). "
          "✓ = p_holm < 0.05."]
    fam = dr.filter(pl.col("p_holm").is_not_null())
    pairs = fam.select("predictor", "reference").unique(maintain_order=True).rows()
    for proto in ("by_name", "unique_seq"):
        sub = fam.filter(pl.col("protocol") == proto)
        if sub.height == 0:
            continue
        L += ["", f"### {proto} ({sub['bootstrap'][0]} bootstrap)", "",
              "| class (n) | " + " | ".join(f"{LABELS.get(a, a)} − {LABELS.get(b, b)}" for a, b in pairs)
              + " |", "|---" * (len(pairs) + 1) + "|"]
        for c in CLASSES:
            cells = []
            for a, b in pairs:
                r = sub.filter((pl.col("class") == c) & (pl.col("predictor") == a)
                               & (pl.col("reference") == b)).row(0, named=True)
                p, q = fmt_p(r, args.n_boot)
                cells.append(f"{r['delta_rho']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]; "
                             f"p {p}, p_holm {q}" + (" ✓" if r["p_holm"] < 0.05 else ""))
            L.append(f"| {c} ({sub.filter(pl.col('class') == c)['n'][0]}) | " + " | ".join(cells) + " |")
    L += ["", "## Paired Δρ, all pairs (bootstrap 95% CI, two-sided bootstrap p)", "",
          "| protocol | class | predictor − reference | Δρ | CI | p | p_holm |",
          "|---|---|---|---|---|---|---|"]
    for r in dr.iter_rows(named=True):
        p, q = fmt_p(r, args.n_boot)
        L.append(f"| {r['protocol']} | {r['class']} | {r['predictor']} − {r['reference']} | "
                 f"{r['delta_rho']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {p} | {q} |")
    L += ["", "## Per-member ρ (point estimates, not bootstrapped)", "",
          "Ensemble = Σ (ALT − REF) of the member-mean REF / ALT per site; members = each "
          "checkpoint alone.", "",
          "| protocol | arm | class | ensemble | member mean ± sd | member min – max | members < ensemble |",
          "|---|---|---|---|---|---|---|"]
    for proto, arm, c in ((p, a, c) for p in ("by_name", "unique_seq")
                          for a in args.arms for c in CLASSES):
        g = rmem.filter((pl.col("protocol") == proto) & (pl.col("arm") == arm) & (pl.col("class") == c))
        ens = g.filter(pl.col("member") == "ensemble")["rho"][0]
        m = g.filter(pl.col("member") != "ensemble")["rho"]
        sd = f"{m.std():.3f}" if m.len() > 1 else "—"   # AG / SpT: one checkpoint
        L.append(f"| {proto} | {arm} | {c} | {ens:.3f} | {m.mean():.3f} ± {sd} | "
                 f"{m.min():.3f} – {m.max():.3f} | {int((m < ens).sum())}/{m.len()} |")
    preds = [c for c in rlen.columns if c not in ("class", "k", "n")]
    L += ["", "## Spearman ρ by indel length k (by_name)", "",
          "| class | k | n | " + " | ".join(preds) + " |", "|---" * (len(preds) + 3) + "|"]
    for r in rlen.iter_rows(named=True):
        L.append(f"| {r['class']} | {r['k']} | {r['n']} | " + " | ".join(f"{r[p]:.3f}" for p in preds) + " |")
    (od / "summary.md").write_text("\n".join(L) + "\n")
    logger.info("wrote %s", od / "summary.md")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(HERE / "data" / "compute"))
    p.add_argument("--table", default=str(TABLE))
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    p.add_argument("--no-check-logit", dest="check_logit", action="store_false",
                   help="skip the supp_logit_scale prob-heatmap assert (e.g. a subset of --arms)")
    return p.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    od = expand(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    log = od / f"compute.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log)])
    logger.info("command: %s", " ".join(map(shlex.quote, sys.argv)))
    logger.info("cwd: %s", os.getcwd())
    logger.info("log: %s", log)
    compute(args)


if __name__ == "__main__":
    main()
