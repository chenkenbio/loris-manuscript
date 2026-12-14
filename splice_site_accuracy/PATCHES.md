# Patches in `splice_site_accuracy/`

Every other file listed in `MANIFEST.tsv` is a byte-identical copy of its source (sha256 re-checked). Diffs below: source (`---`, absolute path in the analysis repos) vs. the released copy (`+++`, repo-relative).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `splice_site_accuracy/compute_accuracy.py`

vendored loris_core import (repo root on sys.path); analysis repo path -> --reference-dir (stored reference values; check skipped without it); default npz / out dirs -> runs/splice_site_accuracy/; output stem <arm>.<testset> -> <model handle>.<testset> (spliceai.base / spliceai.lncrna); docstring / help lines updated

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_accuracy/compute_accuracy.py
+++ splice_site_accuracy/compute_accuracy.py
@@ -19,13 +19,14 @@
 The 12 scores (6 models x 2 classes) each sort all N positions (328 M on the lncRNA test set),
 so they run in ``--workers`` forked processes that share the loaded arrays copy-on-write.
 
-Writes ``<out-dir>/<arm>.<testset>.metrics.tsv`` (model = ``<prefix>.<member>``, arm,
-testset, member, class, metric, value, n_total, n_pos), ``<arm>.<testset>.pr_curve.tsv``
+Writes ``<out-dir>/<prefix>.<testset>.metrics.tsv`` (model = ``<prefix>.<member>``, arm,
+testset, member, class, metric, value, n_total, n_pos), ``<prefix>.<testset>.pr_curve.tsv``
 (ensemble PR curve at the
 recall-increase points, step-sampled to ~``N_RECALL`` recall points) and a timestamped log
 beside them.
 
-Reproduction check (asserted, ``TOL``): every member's AP and top-1L vs the analysis repo's
+Reproduction check (asserted, ``TOL``; release copy: only with ``--reference-dir`` = the analysis
+repository, which is not public; skipped otherwise): every member's AP and top-1L vs the analysis repo's
 per-member ``test_metrics.tsv`` (float32 probabilities there, float16 here; joint-base: one
 run per seed, at its gmean-selected ckpt), and the lncRNA ensemble top-1L vs
 ``dev/multi-species/splicesite-eval/topk_results.tsv`` (no joint-base row there: skipped).
@@ -33,9 +34,10 @@
 ``best.lncrna.pt``; ``TOL_LNCONLY``), s2..s4 and the ensemble have no stored values (logged
 as unchecked).
 The SpliceBERT and mRNA-FT arms have no stored values: their N and site counts are asserted
-equal to SpliceAI's (``base.<testset>.metrics.tsv``, the same labelled positions).
+equal to SpliceAI's (``spliceai.base.<testset>.metrics.tsv``, the same labelled positions).
 ``--smoke`` scores the ``LIMIT_WINDOWS`` npz instead and skips the check. ``--npz-dir`` /
-``--out-dir`` override the default (``data/scores/npz`` -> ``data/compute``) folders.
+``--out-dir`` override the default (release copy: ``runs/splice_site_accuracy/npz`` ->
+``runs/splice_site_accuracy/compute``) folders.
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -58,11 +60,13 @@
 import polars as pl
 from sklearn.metrics import average_precision_score, precision_recall_curve
 
-ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))
-sys.path.insert(0, str(ANALYSIS))
+# release copy: the repository's vendored loris_core package; the analysis repository (reference
+# values) is set by --reference-dir (default: none, check skipped)
+REPO = Path(__file__).resolve().parents[1]
+sys.path.insert(0, str(REPO))
 from loris_core.utils.metrics import topk_accuracy  # noqa: E402
 
-HERE = Path(__file__).resolve().parent
+RUNS = REPO / "runs/splice_site_accuracy"
 LOGGER = logging.getLogger("compute_accuracy")
 ARMS = ("base", "lncrna", "joint", "splicebert_base", "splicebert_lncrna", "lnconly", "mrna")
 # arm -> npz file / model id prefix (joint-base / lncRNA-only are not SpliceAI arms: never
@@ -73,19 +77,20 @@
                           "mrna": "spliceai.mrna"}
 TESTSETS = ("mrna", "lncrna")
 CLASS_IDS: dict[str, int] = {"donor": 1, "acceptor": 2}
-# per-member reference (arm -> test_metrics.tsv files, domain = testset): base / lncrna one
+# per-member reference (arm -> test_metrics.tsv files, domain = testset; release copy: paths
+# relative to --reference-dir, the analysis repository): base / lncrna one
 # run, ckpt "<run>.m<k>.pt"; joint one run per seed, each at its gmean-selected ckpt
 # "joint-base.s<k>.<epoch>.<val auPRCs>.pt" (= the npz member label + ".pt")
 REF_MEMBERS: dict[str, list[Path]] = {
-    "base": [ANALYSIS / "dev/cisplice-bases/runs/spliceai.published/test_metrics.tsv"],
-    "lncrna": [ANALYSIS / "dev/cisplice-bases/runs/spliceai.lncrnaFT/test_metrics.tsv"],
-    "joint": [ANALYSIS / f"dev/cisplice-bases/runs/joint-base.s{k}/test_metrics.tsv"
+    "base": [Path("dev/cisplice-bases/runs/spliceai.published/test_metrics.tsv")],
+    "lncrna": [Path("dev/cisplice-bases/runs/spliceai.lncrnaFT/test_metrics.tsv")],
+    "joint": [Path(f"dev/cisplice-bases/runs/joint-base.s{k}/test_metrics.tsv")
               for k in range(5)],
 }
-REF_ENS_TOP1L = ANALYSIS / "dev/multi-species/splicesite-eval/topk_results.tsv"  # lncRNA test
+REF_ENS_TOP1L = Path("dev/multi-species/splicesite-eval/topk_results.tsv")  # lncRNA test
 # csp040 lncRNA-only = hypothesis-2 arm b0 (from scratch on lncRNA, best.lncrna.pt): long
 # format, model "s<k>.b0.sel-lncrna", group "human_<testset>"; only s0 / s1 were evaluated
-REF_LNCONLY = ANALYSIS / "dev/hypothesis-2/eval/summary/master_long.tsv"
+REF_LNCONLY = Path("dev/hypothesis-2/eval/summary/master_long.tsv")
 REF_LNCONLY_SEEDS = ("s0", "s1")
 TOL = 2e-3
 TOL_LNCONLY = 1e-3  # same float16 predict_to_npz output on both sides
@@ -190,7 +195,7 @@
     return metrics, pl.concat(curves)
 
 
-def lnconly_reference(testset: str) -> pl.DataFrame:
+def lnconly_reference(testset: str, ref_dir: Path) -> pl.DataFrame:
     """Stored per-seed values of the lncRNA-only arm (``REF_LNCONLY``, ``REF_LNCONLY_SEEDS``).
 
     Returns
@@ -200,7 +205,7 @@
     """
 
     models = [f"{s}.b0.sel-lncrna" for s in REF_LNCONLY_SEEDS]
-    ref = pl.read_csv(REF_LNCONLY, separator="\t", infer_schema_length=None).filter(
+    ref = pl.read_csv(ref_dir / REF_LNCONLY, separator="\t", infer_schema_length=None).filter(
         (pl.col("task") == "splice") & (pl.col("group") == f"human_{testset}")
         & pl.col("model").is_in(models) & pl.col("metric").is_in(["auprc", "top1L"]))
     return ref.select(pl.col("model").str.extract(r"^(s\d)\.").alias("member"), "class",
@@ -208,15 +213,15 @@
                       pl.col("n").alias("ref_n_total"))
 
 
-def check_reference(metrics: pl.DataFrame, arm: str, testset: str) -> None:
+def check_reference(metrics: pl.DataFrame, arm: str, testset: str, ref_dir: Path) -> None:
     """Assert the members (and the lncRNA ensemble top-1L) reproduce the stored values."""
 
     if arm == "lnconly":  # csp040: one long table, seeds s0 / s1 only
-        ref = lnconly_reference(testset)
+        ref = lnconly_reference(testset, ref_dir)
         LOGGER.info("lncRNA-only: no stored values, unchecked: %s",
                     sorted(set(metrics["member"]) - set(ref["member"])))
     else:
-        ref = (pl.concat([pl.read_csv(p, separator="\t") for p in REF_MEMBERS[arm]])
+        ref = (pl.concat([pl.read_csv(ref_dir / p, separator="\t") for p in REF_MEMBERS[arm]])
                .filter(pl.col("domain") == testset))
         if arm == "joint":  # every epoch of each seed is stored: keep the gmean-selected ckpt
             ref = ref.filter(pl.col("selected_by").str.contains("gmean"))
@@ -234,7 +239,7 @@
         LOGGER.info("no %s row in %s: lncRNA ensemble top-1L check skipped",
                     "lncRNA-only" if arm == "lnconly" else "joint-base", REF_ENS_TOP1L)
     if check_ens:  # ensemble top-1L (4 decimals); topk_results family = arm
-        ens = pl.read_csv(REF_ENS_TOP1L, separator="\t").filter(
+        ens = pl.read_csv(ref_dir / REF_ENS_TOP1L, separator="\t").filter(
             (pl.col("species") == "human") & (pl.col("family") == arm))
         ref = pl.concat([ref, pl.DataFrame(
             [("ens", "donor", "top1L", ens["donor_top1L"][0], ens["n_pos_donor"][0], None),
@@ -264,7 +269,7 @@
     Used for every arm without stored reference values (SpliceBERT, mRNA-FT).
     """
 
-    ref = pl.read_csv(out_dir / f"base.{testset}.metrics.tsv", separator="\t")
+    ref = pl.read_csv(out_dir / f"spliceai.base.{testset}.metrics.tsv", separator="\t")
     for col in ("n_total", "n_pos"):
         pairs = metrics.join(ref, on=["member", "class", "metric"]).select(col, f"{col}_right")
         assert pairs.height and (pairs[col] == pairs[f"{col}_right"]).all(), col
@@ -289,23 +294,27 @@
     parser.add_argument("--testset", required=True, choices=TESTSETS,
                         help="mrna: SpliceAI-GTEx; lncrna: GENCODE lncRNA")
     parser.add_argument("--smoke", action="store_true",
-                        help="score data/scores/smoke/ (LIMIT_WINDOWS run) into "
-                             "data/scores/smoke/compute/; no reproduction check")
+                        help="score runs/splice_site_accuracy/smoke/ (LIMIT_WINDOWS run) into "
+                             "runs/splice_site_accuracy/smoke/compute/; no reproduction check")
     parser.add_argument("--npz-dir", default=None,
-                        help="input npz dir (default data/scores/npz, --smoke data/scores/smoke)")
+                        help="input npz dir (default runs/splice_site_accuracy/npz, --smoke "
+                             "runs/splice_site_accuracy/smoke)")
     parser.add_argument("--out-dir", default=None,
-                        help="output dir (default data/compute, --smoke "
-                             "data/scores/smoke/compute)")
+                        help="output dir (default runs/splice_site_accuracy/compute, --smoke "
+                             "runs/splice_site_accuracy/smoke/compute)")
+    parser.add_argument("--reference-dir", default=None,
+                        help="analysis repository root holding the stored reference values "
+                             "(not public); default: none, reproduction check skipped")
     parser.add_argument("--workers", type=int, default=4,
                         help="forked scoring processes (default 4; ~8 GB RAM each on the "
                              "lncRNA test set, plus the shared ~10 GB npz)")
     args = parser.parse_args()
     npz_dir = (Path(os.path.expandvars(args.npz_dir)).expanduser() if args.npz_dir
-               else HERE / "data/scores" / ("smoke" if args.smoke else "npz"))
+               else RUNS / ("smoke" if args.smoke else "npz"))
     out_dir = (Path(os.path.expandvars(args.out_dir)).expanduser() if args.out_dir
-               else HERE / ("data/scores/smoke/compute" if args.smoke else "data/compute"))
+               else RUNS / ("smoke/compute" if args.smoke else "compute"))
     out_dir.mkdir(parents=True, exist_ok=True)
-    stem = f"{args.arm}.{args.testset}"
+    stem = f"{PREFIX[args.arm]}.{args.testset}"  # release copy: model handle, not arm key
     log = out_dir / f"{stem}.metrics.{time.strftime('%Y%m%d_%H%M%S')}.log"
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                         handlers=[logging.StreamHandler(), logging.FileHandler(log)])
@@ -318,8 +327,11 @@
     if not args.smoke:
         if args.arm.startswith("splicebert") or args.arm == "mrna":  # no stored reference
             check_splicebert(metrics, args.testset, out_dir)
+        elif args.reference_dir is None:
+            LOGGER.info("no --reference-dir: reproduction check skipped")
         else:
-            check_reference(metrics, args.arm, args.testset)
+            check_reference(metrics, args.arm, args.testset,
+                            Path(os.path.expandvars(args.reference_dir)).expanduser())
     metrics.write_csv(out_dir / f"{stem}.metrics.tsv", separator="\t")
     curves.write_csv(out_dir / f"{stem}.pr_curve.tsv", separator="\t")
     LOGGER.info("wrote %s/%s.{metrics,pr_curve}.tsv (%d curve points)", out_dir, stem,
```

## `splice_site_accuracy/score_test.sh`

repo-relative paths: predictor = this folder's predict_to_npz.py, PYTHONPATH = the repo (vendored loris_core), outputs runs/splice_site_accuracy/{npz,logs,smoke}; inputs as env overrides (G37, BED_DIR, INIT_DIR, WEIGHTS, PY); SpliceAI-LORIS members from model_weights/spliceai-loris/; mRNA-FT arm dropped (not released); BED_DIR required, INIT_DIR required for the base arm (no analysis-repo defaults)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_accuracy/score_test.sh
+++ splice_site_accuracy/score_test.sh
@@ -3,20 +3,27 @@
 # paralog = 0; gene-disjoint split num_val_genes=1000, seed 0) for the Fig. 2 accuracy panels:
 #   arms     base   = SpliceAI published x5 (init/spliceai_m{1..5}.init.pt)
 #            lncrna = FRESP, csp001 SpliceAI lncRNA-FT x5 (spliceai.ss-class.FT/lncrna/m*/best.pt)
-#            mrna   = SpliceAI mRNA-FT x5 (spliceai.ss-class.FT/mrna/m*/best.pt; the mRNA-FT
-#                     Extended Data's test PR row, 2026-11-19; not in the Fig. 2 tables)
+#   (release copy: base = $INIT_DIR/spliceai_m<k>.init.pt, the published SpliceAI converted by
+#    finetune/spliceai/convert_spliceai_official.py; lncrna = SpliceAI-LORIS,
+#    model_weights/spliceai-loris/spliceai-loris.m<k>.pt; the mRNA-FT arm is not released)
 #   testsets mrna   = SpliceAI-GTEx (gtex_dataset.GRCh37.bed.gz)
 #            lncrna = GENCODE v50 lncRNA (gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz)
 # Same predictor as the analysis repo's csp001 run_eval.sh (lab0, env torch):
-# pipeline/predict_to_npz.py, read-only, with --per-member, so the 5 members share one
+# predict_to_npz.py (release copy: this folder's), with --per-member, so the 5 members share one
 # dataset pass and the ensemble is recovered downstream as the member mean.
-# Smoke gate: LIMIT_WINDOWS=200 bash score_test.sh  (writes data/scores/smoke/ instead).
-# Arms: ARMS="base lncrna" (default) / ARMS=mrna bash score_test.sh  (only these are checked,
+# Smoke gate: LIMIT_WINDOWS=200 bash score_test.sh  (writes runs/splice_site_accuracy/smoke/ instead).
+# Arms: ARMS="base lncrna" (default) / ARMS=lncrna bash score_test.sh  (only these are checked,
 # hashed and scored).
+# Inputs (env; README "Inputs" says how to build them): BED_DIR (required) = folder of the two test
+# BEDs (finetune/data_prep/), INIT_DIR (required for the base arm) = folder of the converted published
+# SpliceAI checkpoints (finetune/spliceai/convert_spliceai_official.py); overrides: G37 = GRCh37
+# genome HDF5 (loris_core/datasets/encode_genome.py), WEIGHTS = model_weights/ (SpliceAI-LORIS),
+# PY = python with CUDA torch.
 #
-# Usage (lab0 GPU, ~30-40 min, ~24 GB of npz):  bash score_test.sh
-# Out (data/scores/npz/): spliceai.<arm>.<testset>.npz = y_true (N,) int8, y_prob (N, 5, 3)
-#   float16, members (5,); logs/ (this driver's timestamped log + one log per run)
+# Usage (lab0 GPU, ~30-40 min, ~24 GB of npz):
+#   BED_DIR=<beds> INIT_DIR=<init> bash splice_site_accuracy/score_test.sh
+# Out (runs/splice_site_accuracy/npz/): spliceai.<arm>.<testset>.npz = y_true (N,) int8, y_prob
+#   (N, 5, 3) float16, members (5,); ../logs/ (this driver's timestamped log + one log per run)
 # Expect N = 79,949,996 (mrna) / 327,899,999 (lncrna) positions; donor / acceptor =
 #   22,003 / 22,345 (mrna), 37,035 / 37,885 (lncrna) -- as dev/cisplice-bases test_metrics.tsv.
 #
@@ -24,22 +31,24 @@
 set -euo pipefail
 
 HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
-PY="$HOME/opt/miniforge3/envs/torch/bin/python"
-F="$CODE_DIR/analysis/spliceai-pangolin_FT"
-PREDICT_PY="$F/pipeline/predict_to_npz.py"
-GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
-BED_DIR="$CODE_DIR/data/spliceai-data"
+CODE_DIR="$(cd "$HERE/.." && pwd)"  # release copy: the repository (vendored loris_core package)
+PY="${PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
+PREDICT_PY="$HERE/predict_to_npz.py"
+GENOME37="${G37:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
+BED_DIR="${BED_DIR:?set BED_DIR = folder of the two test BEDs (see README, Inputs)}"
+INIT_DIR="${INIT_DIR:-}"  # required for the base arm (checked below)
+W="${WEIGHTS:-$CODE_DIR/model_weights}"
+RUNS="$CODE_DIR/runs/splice_site_accuracy"
 declare -A TEST_BED=(
   [mrna]="$BED_DIR/gtex_dataset.GRCh37.bed.gz"
   [lncrna]="$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
 )
 
-LIMIT_ARG=(); OUT="$HERE/data/scores/npz"
+LIMIT_ARG=(); OUT="$RUNS/npz"
 if [[ -n "${LIMIT_WINDOWS:-}" ]]; then
-  LIMIT_ARG=(--limit-windows "$LIMIT_WINDOWS"); OUT="$HERE/data/scores/smoke"
+  LIMIT_ARG=(--limit-windows "$LIMIT_WINDOWS"); OUT="$RUNS/smoke"
 fi
-LOGS="$HERE/data/scores/logs"
+LOGS="$RUNS/logs"
 mkdir -p "$OUT" "$LOGS"
 TS=$(date +%Y%m%d_%H%M%S)
 exec > >(tee -a "$LOGS/score_test.$TS.log") 2>&1
@@ -51,12 +60,12 @@
 
 # arm -> 5 member checkpoints
 declare -A CKPTS
-CKPTS[base]="$(printf "$F/init/spliceai_m%d.init.pt " 1 2 3 4 5)"
-CKPTS[lncrna]="$(printf "$F/spliceai.ss-class.FT/lncrna/m%d/best.pt " 1 2 3 4 5)"
-CKPTS[mrna]="$(printf "$F/spliceai.ss-class.FT/mrna/m%d/best.pt " 1 2 3 4 5)"
+CKPTS[base]="$(printf "$INIT_DIR/spliceai_m%d.init.pt " 1 2 3 4 5)"
+CKPTS[lncrna]="$(printf "$W/spliceai-loris/spliceai-loris.m%d.pt " 1 2 3 4 5)"
 SEL=()  # the selected arms' checkpoints
 for arm in $ARMS; do
   [[ -n "${CKPTS[$arm]:-}" ]] || { echo "unknown arm: $arm" >&2; exit 2; }
+  [[ $arm != base || -n "$INIT_DIR" ]] || { echo "set INIT_DIR for the base arm (see README, Inputs)" >&2; exit 2; }
   # shellcheck disable=SC2206  # CKPTS[arm] is a space-separated path list
   SEL+=(${CKPTS[$arm]})
 done
```

## `splice_site_accuracy/predict_to_npz.py`

--per-member label of a release checkpoint <model>/<model>.<m>.pt = <m> (as for a training run's <m>/best.pt), so the SpliceAI-LORIS members stay m1..m5

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pipeline/predict_to_npz.py
+++ splice_site_accuracy/predict_to_npz.py
@@ -152,9 +152,11 @@
     out = Path(args.out_npz)
     out.parent.mkdir(parents=True, exist_ok=True)
     if args.per_member:
-        # per-member label: FT arms are <m>/best.pt, base is spliceai_<m>.init.pt
+        # per-member label: FT arms are <m>/best.pt (training run) or <model>/<model>.<m>.pt
+        # (release), base is spliceai_<m>.init.pt
         members = np.array([
-            (Path(c).parent.name if Path(c).name == "best.pt" else Path(c).stem)
+            (Path(c).parent.name if Path(c).name == "best.pt"
+             else Path(c).stem.removeprefix(Path(c).parent.name + "."))
             for c in args.ckpt
         ])
         np.savez(out, y_true=y_true, y_prob=y_prob, members=members)
```
