#!/usr/bin/env python3
"""COMPUTE: test-chromosome splice-site accuracy of one arm on one test set (csp033 npz).

Reads ``<npz-dir>/<prefix>.<testset>.npz`` (``score_test.sh``: ``y_true`` ``(N,)``,
``y_prob`` ``(N, 5, 3)`` float16, ``members``; prefix ``spliceai.<arm>``, ``jointbase``
for the csp038 joint-base arm, scored by ``extended_fig_joint_base/score_all.sh``, or
``splicebert.{base,lncrna}`` for the csp039 SpliceBERT arms ``splicebert_{base,lncrna}``,
scored by ``score_splicebert.sh``, or ``lncbase`` for the csp040 lncRNA-only arm ``lnconly``,
scored by ``extended_fig_lncRNA-only/score_all.sh``; ``spliceai.mrna`` for the SpliceAI
mRNA-FT arm ``mrna``, ``ARMS=mrna score_test.sh``, for the mRNA-FT Extended Data only) and scores each member (m1..m5;
joint-base / lncRNA-only: seeds s0..s4; SpliceBERT: seeds 2020..2024 = m1..m5) and the
ensemble (float32 mean of the member softmax),
donor (class 1) and acceptor (class 2), over every labelled test position:

* ``auprc``: exact average precision, ``sklearn.metrics.average_precision_score`` (as the
  analysis repo's ``loris_core.train.finetune.validate``);
* ``top1L``: ``loris_core.utils.metrics.topk_accuracy`` at k = n sites.

The 12 scores (6 models x 2 classes) each sort all N positions (328 M on the lncRNA test set),
so they run in ``--workers`` forked processes that share the loaded arrays copy-on-write.

Writes ``<out-dir>/<prefix>.<testset>.metrics.tsv`` (model = ``<prefix>.<member>``, arm,
testset, member, class, metric, value, n_total, n_pos), ``<prefix>.<testset>.pr_curve.tsv``
(ensemble PR curve at the
recall-increase points, step-sampled to ~``N_RECALL`` recall points) and a timestamped log
beside them.

Reproduction check (asserted, ``TOL``; release copy: only with ``--reference-dir`` = the analysis
repository, which is not public; skipped otherwise): every member's AP and top-1L vs the analysis repo's
per-member ``test_metrics.tsv`` (float32 probabilities there, float16 here; joint-base: one
run per seed, at its gmean-selected ckpt), and the lncRNA ensemble top-1L vs
``dev/multi-species/splicesite-eval/topk_results.tsv`` (no joint-base row there: skipped).
lncRNA-only: seeds s0 / s1 vs ``dev/hypothesis-2/eval/summary/master_long.tsv`` (arm b0,
``best.lncrna.pt``; ``TOL_LNCONLY``), s2..s4 and the ensemble have no stored values (logged
as unchecked).
The SpliceBERT and mRNA-FT arms have no stored values: their N and site counts are asserted
equal to SpliceAI's (``spliceai.base.<testset>.metrics.tsv``, the same labelled positions).
``--smoke`` scores the ``LIMIT_WINDOWS`` npz instead and skips the check. ``--npz-dir`` /
``--out-dir`` override the default (release copy: ``runs/splice_site_accuracy/npz`` ->
``runs/splice_site_accuracy/compute``) folders.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import re
import shlex
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, precision_recall_curve

# release copy: the repository's vendored loris_core package; the analysis repository (reference
# values) is set by --reference-dir (default: none, check skipped)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from loris_core.utils.metrics import topk_accuracy  # noqa: E402

RUNS = REPO / "runs/splice_site_accuracy"
LOGGER = logging.getLogger("compute_accuracy")
ARMS = ("base", "lncrna", "joint", "splicebert_base", "splicebert_lncrna", "lnconly", "mrna")
# arm -> npz file / model id prefix (joint-base / lncRNA-only are not SpliceAI arms: never
# spliceai.*)
PREFIX: dict[str, str] = {"base": "spliceai.base", "lncrna": "spliceai.lncrna",
                          "joint": "jointbase", "splicebert_base": "splicebert.base",
                          "splicebert_lncrna": "splicebert.lncrna", "lnconly": "lncbase",
                          "mrna": "spliceai.mrna"}
TESTSETS = ("mrna", "lncrna")
CLASS_IDS: dict[str, int] = {"donor": 1, "acceptor": 2}
# per-member reference (arm -> test_metrics.tsv files, domain = testset; release copy: paths
# relative to --reference-dir, the analysis repository): base / lncrna one
# run, ckpt "<run>.m<k>.pt"; joint one run per seed, each at its gmean-selected ckpt
# "joint-base.s<k>.<epoch>.<val auPRCs>.pt" (= the npz member label + ".pt")
REF_MEMBERS: dict[str, list[Path]] = {
    "base": [Path("dev/cisplice-bases/runs/spliceai.published/test_metrics.tsv")],
    "lncrna": [Path("dev/cisplice-bases/runs/spliceai.lncrnaFT/test_metrics.tsv")],
    "joint": [Path(f"dev/cisplice-bases/runs/joint-base.s{k}/test_metrics.tsv")
              for k in range(5)],
}
REF_ENS_TOP1L = Path("dev/multi-species/splicesite-eval/topk_results.tsv")  # lncRNA test
# csp040 lncRNA-only = hypothesis-2 arm b0 (from scratch on lncRNA, best.lncrna.pt): long
# format, model "s<k>.b0.sel-lncrna", group "human_<testset>"; only s0 / s1 were evaluated
REF_LNCONLY = Path("dev/hypothesis-2/eval/summary/master_long.tsv")
REF_LNCONLY_SEEDS = ("s0", "s1")
TOL = 2e-3
TOL_LNCONLY = 1e-3  # same float16 predict_to_npz output on both sides
N_RECALL = 1000
_ARRAYS: dict[str, np.ndarray] = {}  # y_true / y_prob, loaded before forking the workers


def member_name(label: str) -> str:
    """``predict_to_npz`` member label -> ``m<k>`` (``spliceai_m1.init`` / ``m1`` -> ``m1``).

    joint-base labels are checkpoint stems -> the seed (``joint-base.s0.09.0.9098-0.6907``
    -> ``s0``), as are lncRNA-only's (``lncbase.s0`` -> ``s0``); SpliceBERT seeds
    2020..2024 -> ``m1``..``m5`` (``seed2020`` / ``SpliceBERT.SpliceAI-GTEx.2020.ckpt`` ->
    ``m1``).
    """

    seed = re.match(r"joint-base\.(s\d)\.", label) or re.fullmatch(r"lncbase\.(s\d)", label)
    if seed:
        return seed.group(1)
    year = re.search(r"(?:seed|GTEx\.)(20\d\d)", label)
    return f"m{int(year.group(1)) - 2019}" if year else "m" + re.search(r"m(\d)", label).group(1)


def pr_points(pos: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PR curve at the recall-increase points (ascending, from (0, 1)), ~N_RECALL of them.

    Keeps, for each of ``N_RECALL + 1`` evenly spaced recall values, the first
    recall-increase point at or above it, so a ``steps-pre`` line keeps its step shape.
    """

    precision, recall, _ = precision_recall_curve(pos, score)
    precision, recall = precision[::-1], recall[::-1]  # sklearn: recall descending
    keep = np.r_[True, np.diff(recall) > 0]
    precision, recall = precision[keep], recall[keep]
    idx = np.unique(np.minimum(np.searchsorted(recall, np.linspace(0, 1, N_RECALL + 1)),
                               recall.size - 1))
    return recall[idx], precision[idx]


def score_one(c: int, i: int | None) -> tuple[float, float, np.ndarray | None,
                                              np.ndarray | None]:
    """auPRC, top-1L (and, for the ensemble, the PR curve) of member ``i`` for class id ``c``.

    ``i = None`` is the ensemble: the float32 mean of the member softmax. Runs in a forked
    worker and reads the parent's ``_ARRAYS`` (copy-on-write, so never copied).
    """

    y_true, y_prob = _ARRAYS["y_true"], _ARRAYS["y_prob"]
    pos = (y_true == c).astype(np.int8)
    if i is None:
        score = np.zeros(y_true.size, dtype=np.float32)  # float32 member sum -> mean
        for k in range(y_prob.shape[1]):
            score += y_prob[:, k, c]
        score /= y_prob.shape[1]
    else:
        score = y_prob[:, i, c].astype(np.float32)
    auprc = float(average_precision_score(pos, score))
    top1l = float(topk_accuracy(pos, score)[1.0])
    recall, precision = pr_points(pos, score) if i is None else (None, None)
    return auprc, top1l, recall, precision


def compute(npz: Path, arm: str, testset: str,
            workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Metrics of every member + the ensemble, and the ensemble PR curves, for one npz.

    Returns
    -------
    tuple of DataFrame
        ``metrics`` (model, arm, testset, member, class, metric, value, n_total, n_pos) and
        ``curves`` (model, arm, testset, class, recall, precision).
    """

    t0 = time.time()
    with np.load(npz) as z:
        _ARRAYS.update(y_true=z["y_true"], y_prob=z["y_prob"])
        labels = [str(m) for m in z["members"]]
    members = [member_name(m) for m in labels]
    y_true, y_prob = _ARRAYS["y_true"], _ARRAYS["y_prob"]
    LOGGER.info("read %s: y_true%s y_prob%s %s members=%s (%.0fs)", npz, y_true.shape,
                y_prob.shape, y_prob.dtype, dict(zip(members, labels)), time.time() - t0)
    n_pos = {cls: int((y_true == c).sum()) for cls, c in CLASS_IDS.items()}
    tasks = [(cls, c, i, member) for cls, c in CLASS_IDS.items()
             for i, member in [*enumerate(members), (None, "ens")]]
    rows, curves = [], []
    # the workers use numpy / sklearn only, so Polars' fork-safety warning does not apply
    warnings.filterwarnings("ignore", message=".*fork.*Polars", category=RuntimeWarning)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        results = pool.map(score_one, [c for _, c, _, _ in tasks], [i for _, _, i, _ in tasks])
        for (cls, _, _, member), (auprc, top1l, recall, precision) in zip(tasks, results):
            for metric, v in (("auprc", auprc), ("top1L", top1l)):
                rows.append((f"{PREFIX[arm]}.{member}", arm, testset, member, cls, metric,
                             v, y_true.size, n_pos[cls]))
            LOGGER.info("%-9s %-3s auprc=%.4f top1L=%.4f (n_pos=%d)  %.0fs", cls, member,
                        auprc, top1l, n_pos[cls], time.time() - t0)
            if recall is not None:
                curves.append(pl.DataFrame({"model": f"{PREFIX[arm]}.ens", "arm": arm,
                                            "testset": testset, "class": cls,
                                            "recall": recall, "precision": precision}))
    metrics = pl.DataFrame(rows, orient="row", schema=[
        "model", "arm", "testset", "member", "class", "metric", "value", "n_total", "n_pos"])
    return metrics, pl.concat(curves)


def lnconly_reference(testset: str, ref_dir: Path) -> pl.DataFrame:
    """Stored per-seed values of the lncRNA-only arm (``REF_LNCONLY``, ``REF_LNCONLY_SEEDS``).

    Returns
    -------
    DataFrame
        member, class, metric, ref, ref_n_pos, ref_n_total (as in :func:`check_reference`).
    """

    models = [f"{s}.b0.sel-lncrna" for s in REF_LNCONLY_SEEDS]
    ref = pl.read_csv(ref_dir / REF_LNCONLY, separator="\t", infer_schema_length=None).filter(
        (pl.col("task") == "splice") & (pl.col("group") == f"human_{testset}")
        & pl.col("model").is_in(models) & pl.col("metric").is_in(["auprc", "top1L"]))
    return ref.select(pl.col("model").str.extract(r"^(s\d)\.").alias("member"), "class",
                      "metric", pl.col("value").alias("ref"), pl.col("n_pos").alias("ref_n_pos"),
                      pl.col("n").alias("ref_n_total"))


def check_reference(metrics: pl.DataFrame, arm: str, testset: str, ref_dir: Path) -> None:
    """Assert the members (and the lncRNA ensemble top-1L) reproduce the stored values."""

    if arm == "lnconly":  # csp040: one long table, seeds s0 / s1 only
        ref = lnconly_reference(testset, ref_dir)
        LOGGER.info("lncRNA-only: no stored values, unchecked: %s",
                    sorted(set(metrics["member"]) - set(ref["member"])))
    else:
        ref = (pl.concat([pl.read_csv(ref_dir / p, separator="\t") for p in REF_MEMBERS[arm]])
               .filter(pl.col("domain") == testset))
        if arm == "joint":  # every epoch of each seed is stored: keep the gmean-selected ckpt
            ref = ref.filter(pl.col("selected_by").str.contains("gmean"))
            LOGGER.info("joint-base reference ckpts: %s", ref["ckpt"].to_list())
        pattern = r"^joint-base\.(s\d)\." if arm == "joint" else r"\.(m\d)\.pt$"
        ref = ref.with_columns(pl.col("ckpt").str.extract(pattern).alias("member"))
        ref = pl.concat([
            ref.select("member", pl.lit(cls).alias("class"), pl.lit(metric).alias("metric"),
                       pl.col(f"{cls}_{col}").alias("ref"),
                       pl.col(f"n_{cls}").alias("ref_n_pos"),
                       pl.col("n_positions").alias("ref_n_total"))
            for cls in CLASS_IDS for metric, col in (("auprc", "ap"), ("top1L", "top1L"))])
    check_ens = testset == "lncrna" and arm not in ("joint", "lnconly")
    if testset == "lncrna" and not check_ens:
        LOGGER.info("no %s row in %s: lncRNA ensemble top-1L check skipped",
                    "lncRNA-only" if arm == "lnconly" else "joint-base", REF_ENS_TOP1L)
    if check_ens:  # ensemble top-1L (4 decimals); topk_results family = arm
        ens = pl.read_csv(ref_dir / REF_ENS_TOP1L, separator="\t").filter(
            (pl.col("species") == "human") & (pl.col("family") == arm))
        ref = pl.concat([ref, pl.DataFrame(
            [("ens", "donor", "top1L", ens["donor_top1L"][0], ens["n_pos_donor"][0], None),
             ("ens", "acceptor", "top1L", ens["acc_top1L"][0], ens["n_pos_acc"][0], None)],
            schema=ref.schema, orient="row")])
    cmp = (ref.join(metrics, on=["member", "class", "metric"], how="left")
           .with_columns((pl.col("value") - pl.col("ref")).alias("delta"))
           .sort("class", "metric", "member"))
    tol = TOL_LNCONLY if arm == "lnconly" else TOL
    n_ref = len(REF_LNCONLY_SEEDS) if arm == "lnconly" else 5  # reference members
    with pl.Config(tbl_rows=-1):
        LOGGER.info("reproduction check (|delta| <= %g):\n%s", tol,
                    cmp.select("member", "class", "metric", "ref", "value", "delta"))
    assert cmp.height == 2 * 2 * n_ref + (2 if check_ens else 0), cmp.height
    assert cmp["value"].null_count() == 0, "reference member / class not in the metrics"
    assert (cmp["n_pos"] == cmp["ref_n_pos"]).all(), "n sites differ from the reference"
    n_total = cmp["ref_n_total"].drop_nulls().unique().to_list()
    assert n_total == [metrics["n_total"][0]], (n_total, metrics["n_total"][0])
    worst = cmp["delta"].abs().max()
    assert worst <= tol, f"max |delta| {worst:.2e} > {tol}"
    LOGGER.info("reproduction check PASS (max |delta| = %.2e)", worst)


def check_splicebert(metrics: pl.DataFrame, testset: str, out_dir: Path) -> None:
    """Assert SpliceAI's N and site counts for the same test set (the same labelled positions).

    Used for every arm without stored reference values (SpliceBERT, mRNA-FT).
    """

    ref = pl.read_csv(out_dir / f"spliceai.base.{testset}.metrics.tsv", separator="\t")
    for col in ("n_total", "n_pos"):
        pairs = metrics.join(ref, on=["member", "class", "metric"]).select(col, f"{col}_right")
        assert pairs.height and (pairs[col] == pairs[f"{col}_right"]).all(), col
    LOGGER.info("same labelled set as SpliceAI: N = %d, n_pos %s", metrics["n_total"][0],
                dict(metrics.select("class", "n_pos").unique().iter_rows()))


def main() -> None:
    """CLI entry point: one arm x one test set."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=ARMS,
                        help="base: SpliceAI published x5; lncrna: FRESP (lncRNA-FT x5); "
                             "joint: joint-base x5 seeds (csp038, jointbase.<testset>.npz); "
                             "splicebert_base / splicebert_lncrna: SpliceBERT mlm-mRNA-ft "
                             "(published) / mlm-lncRNA-ft (csp002) x5 (csp039, "
                             "splicebert.{base,lncrna}.<testset>.npz); lnconly: lncRNA-only "
                             "x5 seeds (csp040, hypothesis-2 arm b0, lncbase.<testset>.npz); "
                             "mrna: SpliceAI mRNA-FT x5 (spliceai.mrna.<testset>.npz; "
                             "mRNA-FT Extended Data only)")
    parser.add_argument("--testset", required=True, choices=TESTSETS,
                        help="mrna: SpliceAI-GTEx; lncrna: GENCODE lncRNA")
    parser.add_argument("--smoke", action="store_true",
                        help="score runs/splice_site_accuracy/smoke/ (LIMIT_WINDOWS run) into "
                             "runs/splice_site_accuracy/smoke/compute/; no reproduction check")
    parser.add_argument("--npz-dir", default=None,
                        help="input npz dir (default runs/splice_site_accuracy/npz, --smoke "
                             "runs/splice_site_accuracy/smoke)")
    parser.add_argument("--out-dir", default=None,
                        help="output dir (default runs/splice_site_accuracy/compute, --smoke "
                             "runs/splice_site_accuracy/smoke/compute)")
    parser.add_argument("--reference-dir", default=None,
                        help="analysis repository root holding the stored reference values "
                             "(not public); default: none, reproduction check skipped")
    parser.add_argument("--workers", type=int, default=4,
                        help="forked scoring processes (default 4; ~8 GB RAM each on the "
                             "lncRNA test set, plus the shared ~10 GB npz)")
    args = parser.parse_args()
    npz_dir = (Path(os.path.expandvars(args.npz_dir)).expanduser() if args.npz_dir
               else RUNS / ("smoke" if args.smoke else "npz"))
    out_dir = (Path(os.path.expandvars(args.out_dir)).expanduser() if args.out_dir
               else RUNS / ("smoke/compute" if args.smoke else "compute"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{PREFIX[args.arm]}.{args.testset}"  # release copy: model handle, not arm key
    log = out_dir / f"{stem}.metrics.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s  log: %s", os.getcwd(), log)

    metrics, curves = compute(npz_dir / f"{PREFIX[args.arm]}.{args.testset}.npz", args.arm,
                              args.testset, args.workers)
    if not args.smoke:
        if args.arm.startswith("splicebert") or args.arm == "mrna":  # no stored reference
            check_splicebert(metrics, args.testset, out_dir)
        elif args.reference_dir is None:
            LOGGER.info("no --reference-dir: reproduction check skipped")
        else:
            check_reference(metrics, args.arm, args.testset,
                            Path(os.path.expandvars(args.reference_dir)).expanduser())
    metrics.write_csv(out_dir / f"{stem}.metrics.tsv", separator="\t")
    curves.write_csv(out_dir / f"{stem}.pr_curve.tsv", separator="\t")
    LOGGER.info("wrote %s/%s.{metrics,pr_curve}.tsv (%d curve points)", out_dir, stem,
                curves.height)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
