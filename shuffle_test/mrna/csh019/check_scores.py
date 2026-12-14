"""csh019 / csh020 / csp056 score checks (Phase 1b), before any figure reads the scores.

``shuffle --new <root> --old <root>``: every ``m3.<group>`` of the stored ±3 root (csh017 /
csh018) against the exact re-score: identical row keys (exon_id, handle, member, mode,
replicate, codon_offset, seed) -> same exon set, members and shuffled sequences; δ = 0 only;
no NaN P; exact original P <= ±3 original P on every (exon, member) row, up to the lab0 / randi
cross-GPU noise: per group, tolerance = max(``--tol``, 3 x the pre-flight's max |HW 3 − csh017|
over all 91 rows of exon 0, ``--noise`` = ``preflight/preflight.summary.tsv``; csh020 groups
use their csh017 twin's envelope). The excess quantiles and the count of real drops (exact
> 0.01 below ±3: a peak off the annotated base) are printed per site. With
``--arm-members``, every ``fig1_shuffling_test/style.ARM_MEMBERS`` weight must sit in exactly
one group.

``del --pred <tsv> [<tsv> ...] --ens <tsv> --n-rows N --log <scorer log>``: row count, unique
keys, no NaN score, ``ref_mismatch=0`` in the scorer's provenance line, ensemble = member mean.
``--ref <tsv>`` (a HW-3 smoke): the first ``--pred`` vs the stored ±3 file on the shared keys,
the "same model" gate of ``extended_fig_lncRNA-only/score_all.sh`` (r >= 0.9999, median |d| <=
1e-3, max |d| <= 1e-2; fp16 autocast + batch composition move a score by a few 1e-3).

Writes nothing; prints a table and exits non-zero on a failed check.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import polars as pl

LOGGER = logging.getLogger("check_scores")
KEYS = ["exon_id", "handle", "member", "mode", "replicate", "codon_offset", "seed"]
# release copy: the csh019 run folder of the analysis repo (data), was this script's own folder
NOISE = (Path.home() / "Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort"
         / "csh019.stopfree_plain_p3nt_exact/preflight/preflight.summary.tsv")
# csh020 run suffix -> the csh017 group whose pre-flight noise envelope it shares
NOISE_TWIN = {"spliceai_base": "spliceai_series", "pangolin_base": "spliceai_series"}
# release copy: inlined from the manuscript repo's figures/fig1_shuffling_test/style.py
# (ARM_MEMBERS, unchanged from backup c38a11d, 2026-11-11, through the csh019 run), which the
# analysis copy imported by file path
ARM_MEMBERS: dict[str, str] = {
    "spliceai.base": "spliceai.base.m1", "spliceai.mrna": "spliceai.mrna.m1",
    "spliceai.lncrna": "spliceai.lncrna.m1", "pangolin.base": "pangolin.base::t0r1",
    "pangolin.mrna": "pangolin.mrna.r1t0", "pangolin.lncrna": "pangolin.lncrna.r1t0",
    "sptransformer": "sptransformer", "alphagenome.S16384": "alphagenome.S16384",
    "sptransformer.lncrna": "sptransformer.lncrna.fullFT.lr1e-4",
    "alphagenome.base.S16384": "alphagenome.base.S16384",
    "alphagenome.lncrna.S16384": "alphagenome.lncrna.S16384",
    "spliceai2.base": "spliceai2.base.m01",
    "splicebert.base": "splicebert.base.gtex2020",
    "splicebert.lncrna": "splicebert.mlm-mrna-lncrna-ft.seed2020",
    "fresp": "spliceai.lncrna.m1", "jointbase": "joint-base.s0.ep09",
    "spliceai": "spliceai.base.m1", "lncbase": "lncbase.s0",
}


def arm_members() -> set[str]:
    """``ARM_MEMBERS`` weight names (``fig1_shuffling_test/style.ARM_MEMBERS``, inlined above)."""
    return set(ARM_MEMBERS.values())


def noise_envelope(path: Path) -> dict[str, float]:
    """group -> max |HW 3 − csh017| over its members' 91 exon-0 rows (pre-flight).

    SpliceTransformer groups also take the lab0 run-to-run spread between micro-batches 16 and 8
    (``preflight/hw3`` vs ``preflight/hw3_mb8``): its Sinkhorn bucket choice flips with float
    noise, so that, not the cross-GPU gap, is its noise scale.
    """
    t = pl.read_csv(path, separator="\t").filter(pl.col("member") != "ensemble_mean")
    env = dict(t.group_by("group").agg(pl.col("hw3_vs_src_all").max()).iter_rows())
    for f8 in sorted((path.parent / "hw3_mb8").glob("m3.*/tracks/shuffle_scores.parquet")):
        g = f8.parents[1].name.removeprefix("m3.")
        a = pl.read_parquet(path.parent / "hw3" / f"m3.{g}" / "tracks" / "shuffle_scores.parquet")
        j = a.join(pl.read_parquet(f8), on=KEYS[1:5], suffix="_8", nulls_equal=True)
        mb = j.select(pl.max_horizontal((pl.col("donor_score") - pl.col("donor_score_8")).abs(),
                                        (pl.col("acceptor_score") - pl.col("acceptor_score_8")).abs())
                      .max()).item()
        env[g] = max(env[g], float(mb))
    return env


def check_shuffle(new: Path, old: Path, tol: float, need_arms: bool, noise: Path) -> bool:
    """Compare every stored group's parquet with its exact re-score; True if all pass."""
    env = noise_envelope(noise)
    rows, ok, seen = [], True, {}
    for f_old in sorted(old.glob("m3.*/tracks/shuffle_scores.parquet")):
        g = f_old.parents[1].name
        f_new = new / g / "tracks" / "shuffle_scores.parquet"
        if not f_new.exists():
            LOGGER.warning("%s: no exact parquet yet", g); ok = False
            continue
        a, b = pl.read_parquet(f_new), pl.read_parquet(f_old)
        keys_equal = a.select(KEYS).sort(KEYS).equals(b.select(KEYS).sort(KEYS))
        j = a.join(b, on=KEYS, suffix="_pm3", how="inner", nulls_equal=True)
        o = j.filter((pl.col("mode") == "original") & (pl.col("member") != "ensemble_mean"))
        excess = pl.max_horizontal(pl.col("donor_score") - pl.col("donor_score_pm3"),
                                   pl.col("acceptor_score") - pl.col("acceptor_score_pm3"))
        for m in set(a["member"]) - {"ensemble_mean"}:
            seen.setdefault(m, []).append(g)
        name = g.removeprefix("m3.")
        g_tol = max(tol, 3 * env[NOISE_TWIN.get(name, name)])
        for site in ("donor", "acceptor"):
            d = o[f"{site}_score"] - o[f"{site}_score_pm3"]
            LOGGER.info("%s %s: exact - ±3 original P q50 %.1e q99 %.1e q999 %.1e max %.1e; "
                        "real drops (< -0.01) %d of %d, min %.3f", g, site, d.quantile(0.5),
                        d.quantile(0.99), d.quantile(0.999), d.max(), int((d < -0.01).sum()),
                        d.len(), d.min())
        r = {
            "group": g, "rows": a.height, "rows_pm3": b.height, "keys_equal": keys_equal,
            "exons": a["exon_id"].n_unique(), "exons_pm3": b["exon_id"].n_unique(),
            "members": len(set(a["member"])), "delta0_only": set(a["codon_offset"]) == {0},
            "nan": int(a.select(pl.col("donor_score").is_nan().sum()
                                + pl.col("acceptor_score").is_nan().sum()).item()),
            "orig_rows": o.height,
            "max_excess": float(o.select(excess.max()).item()), "tol": g_tol,
            "n_excess_strict": int(o.select((excess > 0).sum()).item()),
            "mean_orig_d": float(o["donor_score"].mean()), "mean_orig_d_pm3": float(o["donor_score_pm3"].mean()),
            "mean_orig_a": float(o["acceptor_score"].mean()), "mean_orig_a_pm3": float(o["acceptor_score_pm3"].mean()),
        }
        r["pass"] = (keys_equal and r["exons"] == r["exons_pm3"] and r["delta0_only"]
                     and r["nan"] == 0 and r["max_excess"] <= g_tol)
        ok &= r["pass"]
        rows.append(r)
    if rows:
        with pl.Config(tbl_rows=50, tbl_cols=30, tbl_width_chars=250):
            print(pl.DataFrame(rows))
    dup = {m: gs for m, gs in seen.items() if len(gs) > 1}
    if need_arms:
        missing = arm_members() - set(seen)
        LOGGER.info("ARM_MEMBERS missing from %s: %s; weights in two groups: %s", new, missing, dup)
        ok &= not missing and not dup
    return ok


def check_del(preds: list[Path], ens: Path | None, n_rows: int, log: Path | None,
              ref: Path | None) -> bool:
    """Row / key / NaN / provenance / ensemble checks of one deletion scoring run."""
    ok = True
    tabs = [pl.read_csv(p, separator="\t", columns=["variant_id", "score"]) for p in preds]
    for p, t in zip(preds, tabs):
        r = (t.height == n_rows, t["variant_id"].n_unique() == t.height,
             int(t["score"].is_nan().sum() + t["score"].is_null().sum()) == 0)
        LOGGER.info("%s: %d rows (want %d), unique keys %s, no NaN %s", p.name, t.height, n_rows,
                    r[1], r[2])
        ok &= all(r)
    if log is not None:
        prov = [x for x in log.read_text().splitlines() if "provenance" in x]
        mm = [int(re.search(r"ref_mismatch=(\d+)", x).group(1)) for x in prov]
        LOGGER.info("%s provenance: %s", log.name, prov[-1].split("provenance:")[-1] if prov else "MISSING")
        ok &= bool(mm) and max(mm) == 0
    if ens is not None:
        e = pl.read_csv(ens, separator="\t", columns=["variant_id", "score"])
        mean = pl.concat([t.rename({"score": f"s{i}"}) for i, t in enumerate(tabs)], how="align") \
            .select("variant_id", pl.mean_horizontal(pl.exclude("variant_id")).alias("mean"))
        d = e.join(mean, on="variant_id", how="inner")
        dmax = float((d["score"] - d["mean"]).abs().max())
        LOGGER.info("%s vs member mean: %d / %d rows, max |d| %.2e", ens.name, d.height, e.height, dmax)
        ok &= d.height == e.height == n_rows and dmax <= 1e-6
    if ref is not None:
        r = pl.read_csv(ref, separator="\t", columns=["variant_id", "score"])
        d = tabs[0].join(r, on="variant_id", suffix="_ref", how="inner")
        ad = (d["score"] - d["score_ref"]).abs()
        dmax, dmed = float(ad.max()), float(ad.median())
        rho = float(d.select(pl.corr("score", "score_ref")).item()) if d.height > 2 else float("nan")
        LOGGER.info("smoke vs stored %s: %d shared rows, max |d| %.2e, median |d| %.2e, r %.6f",
                    ref.name, d.height, dmax, dmed, rho)
        ok &= (d.height == tabs[0].height and dmax <= 1e-2 and dmed <= 1e-3
               and (rho >= 0.9999 or d.height <= 2))
    return ok


def main() -> None:
    """Dispatch the ``shuffle`` / ``del`` checks."""
    p = argparse.ArgumentParser(description="csh019 / csh020 / csp056 score checks")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shuffle")
    s.add_argument("--new", type=Path, required=True)
    s.add_argument("--old", type=Path, required=True)
    s.add_argument("--tol", type=float, default=2.5e-3, help="floor of the per-group tolerance")
    s.add_argument("--noise", type=Path, default=NOISE, help="pre-flight summary (noise envelope)")
    s.add_argument("--arm-members", action="store_true")
    d = sub.add_parser("del")
    d.add_argument("--pred", type=Path, nargs="+", required=True)
    d.add_argument("--ens", type=Path)
    d.add_argument("--n-rows", type=int, required=True)
    d.add_argument("--log", type=Path)
    d.add_argument("--ref", type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("cmd: %s", " ".join(sys.argv))
    ok = (check_shuffle(args.new, args.old, args.tol, args.arm_members, args.noise)
          if args.cmd == "shuffle"
          else check_del(args.pred, args.ens, args.n_rows, args.log, args.ref))
    LOGGER.info("checks %s", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
