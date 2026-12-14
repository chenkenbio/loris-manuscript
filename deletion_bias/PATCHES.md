# Patches in `deletion_bias/`

Every other file listed in `MANIFEST.tsv` is new. Diffs below: source (`---`, absolute path in the manuscript repo) vs. the released copy (`+++`, repo-relative). For the compute-only extract (`rdel_bars.py`) the diff compares the copied functions only (plotting code not copied).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `deletion_bias/compute_del1v3_bias.py`

release inputs: --data-dir (default data/) -> exact_inputs.use_release_data; --exact default True; compute_performance from variant_effect/metrics; style constants inlined (BODY_MIN_NT, GROUPS, X_MAX); default outdir runs/deletion_bias/

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_opensplice_performance/compute_del1v3_bias.py
+++ deletion_bias/compute_del1v3_bias.py
@@ -26,7 +26,10 @@
   ``panel_del_distance.intron_deletions``, copied).
 * ``--exact`` (csp052): OpenSplice's exact-site readout, ``compute_performance``'s inputs
   swapped for ``../exact_inputs.py`` (GNAO1_e2 donor fixed); default outdir
-  ``data/compute_del1v3[.ties].exact``. The extra arms' exact deletions
+  ``data/compute_del1v3[.ties].exact``. Release copy: always on, the inputs derived from the
+  release tables (``exact_inputs.use_release_data(--data-dir)``); ``ARM_DEL`` = the Fig. 2c
+  control arms of ``controls.opensplice.tsv.gz``; default outdir
+  ``<repo>/runs/deletion_bias/compute_del1v3[.ties].exact``. The extra arms' exact deletions
   (``exact_inputs.ARM_DEL``, round 3: mRNA-FT / joint-base csp055, lncRNA-only, SpliceAI2
   m01 and SpliceBERT gtex.2020 csp056) are read like ``LAB_TSV`` models; any other model
   without an exact file fails (an ``ARM_DEL`` file not scored yet raises on read).
@@ -59,13 +62,16 @@
 import polars as pl
 from scipy.stats import mannwhitneyu
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
+METRICS = Path(__file__).resolve().parents[1] / "variant_effect" / "metrics"  # release copy
+sys.path.insert(0, str(METRICS / "fig2_opensplice_performance"))
 import compute_performance  # noqa: E402
 from compute_performance import (  # noqa: E402
     METRICS_SCRIPT, MPRA, SDV_PP, import_script, load_scores, load_variants, stop_status,
 )
-from panel_del1v3_ecdf import BODY_MIN_NT, GROUPS, X_MAX  # noqa: E402
-from style import HERE  # noqa: E402
+BODY_MIN_NT = 3  # release copy: panel_del1v3_ecdf constants inlined (exon body: >= 3 nt from
+GROUPS: tuple[str, ...] = ("1nt", "3nt")  # the nearest site, < X_MAX nt)
+X_MAX = 100
+HERE = Path(__file__).resolve().parent
 
 LOGGER = logging.getLogger("compute_del1v3_bias")
 REGIONS: tuple[str, ...] = ("exonbody", "intron")
@@ -281,14 +287,16 @@
                         help=f"bootstrap seed, shared by every model (default {SEED})")
     parser.add_argument("--outdir", default=None,
                         help="parent dir of <region>[_nostop]/<model>.tsv (default "
-                             "data/compute_del1v3[.ties][.exact])")
-    parser.add_argument("--exact", action="store_true",
+                             "<repo>/runs/deletion_bias/compute_del1v3[.ties].exact)")
+    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                         help="csp052 exact-site readout (../exact_inputs.py scores + labels)")
+    parser.add_argument("--data-dir", default=str(HERE.parent / "data"),
+                        help="release data/ folder (default: the repo's data/)")
     args = parser.parse_args()
     if args.keep_ties and args.region != "exonbody":
         parser.error("--keep-ties: exon body only")
     sub = args.region + ("_nostop" if args.no_stop else "")
-    parent = args.outdir or str(HERE / "data" / ("compute_del1v3"
+    parent = args.outdir or str(HERE.parent / "runs" / "deletion_bias" / ("compute_del1v3"
                                                  + (".ties" if args.keep_ties else "")
                                                  + (".exact" if args.exact else "")))
     outdir = Path(os.path.expandvars(os.path.expanduser(parent))) / sub
@@ -301,8 +309,9 @@
     LOGGER.info("cwd: %s", os.getcwd())
     LOGGER.info("log: %s", log)
     if args.exact:
-        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+        sys.path.insert(0, str(METRICS))
         import exact_inputs
+        exact_inputs.use_release_data(args.data_dir)
         exact_inputs.swap(compute_performance, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME",
                                                 "STOP_GAIN", "SPLICEAI2_TSV"])
         exact_inputs.swap(sys.modules[__name__], ["MPRA"])
```

## `deletion_bias/deletions.py`

fig1 style import replaced by inlined constants (FAMILY_MEMBERS subset, FRAME_SUFFIX, REGIONS, SPLITS); partition skill = variant_effect/metrics/partition copy; use_exact(data_dir) -> exact_inputs.use_release_data

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_1nt3nt_deletions/deletions.py
+++ deletion_bias/deletions.py
@@ -58,16 +58,32 @@
 import importlib.util
 import json
 import logging
+import os
 import sys
 from pathlib import Path
 
 import polars as pl
 
-from style import ANALYSIS, FAMILY_MEMBERS, FRAME_SUFFIX, REGIONS, SPLITS
+# release copy: fig1 style.py (matplotlib) constants inlined
+ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # source repo (unused after use_exact)
+FAMILY_MEMBERS: dict[str, str] = {
+    "spliceai_ens": "spliceai.base.ens", "spliceai2_ens": "spliceai2.base.ens",
+    "pangolin_ens": "pangolin.base.ens12", "splicebert_ens": "splicebert.base.ens",
+    "alphagenome_lab": "ag.base.S16384", "sptransformer_lab": "spt.base",
+}
+FRAME_SUFFIX: dict[str, str] = {"frameshift": "", "aligned": "_aligned", "straddling": "_offset"}
+REGIONS: tuple[str, ...] = ("exonic", "intronic", "splice_site")
+SPLITS: dict[str, tuple[str, ...]] = {
+    "length": ("1nt", "3nt"), "codon": ("1nt", "3nt_aligned", "3nt_offset"),
+    "frame": ("3nt_aligned", "3nt_offset", "6nt_aligned", "6nt_offset",
+              "21nt_aligned", "21nt_offset"),
+    "all_lengths": ("1nt", "3nt", "6nt", "21nt"),
+}
 
 LOGGER = logging.getLogger("deletions")
 SRC = ANALYSIS / "analysis/spliceai-pangolin_FT/mpra-eval/eval_opensplice_del/inputs"
-PARTITION_SKILL = ANALYSIS / ".claude/skills/cisplice_partition_variants"
+METRICS = Path(__file__).resolve().parents[1] / "variant_effect" / "metrics"  # release copy
+PARTITION_SKILL = METRICS / "partition" / "loris_partition_variants"
 HERE = Path(__file__).resolve().parent
 MASK_SCORES = HERE / "mask/data/scores/spliceai.base.m1.mask.tsv"  # mask/score_mask.py
 STOP_GAIN = HERE / "data/stop_gain/stop_gain.tsv"  # stop_gain.py
@@ -118,9 +134,12 @@
 SUBSETS: dict = {}
 
 
-def use_exact() -> None:
+def use_exact(data_dir: str | Path) -> None:
     """Swap this module's inputs for the csp052 exact-site files (``../exact_inputs.py``).
 
+    Release copy: the files are derived from the release ``data_dir``
+    (``exact_inputs.use_release_data``).
+
     ``SRC``, ``REFINED``, ``STOP_GAIN`` and ``EXTRA_PREDS`` become their ``exact_inputs``
     entries (``EXTRA_PREDS``: only the models with an exact file, + ``ARM_DEL``),
     ``MASK_SCORES`` None. The functions here read these globals at call time (no import-time
@@ -130,9 +149,10 @@
     """
 
     global EXACT, MASK_SCORES, EXTRA_PREDS, SUBSETS
-    sys.path.insert(0, str(HERE.parent))  # the manuscript's figures/ (exact_inputs.py)
+    sys.path.insert(0, str(METRICS))  # release copy: variant_effect/metrics/exact_inputs.py
     import exact_inputs
 
+    exact_inputs.use_release_data(data_dir)
     exact_inputs.swap(sys.modules[__name__], ["SRC", "REFINED", "STOP_GAIN", "EXTRA_PREDS"])
     EXTRA_PREDS = {**EXTRA_PREDS, **exact_inputs.ARM_DEL}  # round 3 (a copy of the map)
     SUBSETS = dict(exact_inputs.ARM_DEL_SUBSET)
```

## `deletion_bias/rdel_bars.py` (extract)

Compute-only extract (CLI `--table bars|rdel_models|model_bars`, writes the plot-data CSVs); module constants inlined from the source modules and fig1 style; the plotting code is not copied.

Functions pooled_bars, ratio_test, gap_sets, model_bars_ens, log2_models, load (load: by_distance branches removed (asserted off); SpliceAI2 rows skipped (not released)):

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_1nt3nt_deletions/panel_del_1v3_ybreak.py
+++ deletion_bias/rdel_bars.py
@@ -78,7 +78,7 @@
     return rows
 
 def gap_sets(no_stop: bool = False, k: int = EXON_END_K,
-             family: str = FAMILY) -> dict[str, pl.DataFrame]:
+             family: str = ENS_FAMILY) -> dict[str, pl.DataFrame]:
     """Strand-correct exonic / intronic 1 nt and 3 nt deletions, by intact nt to the exon ends.
 
     Exon 0-based closed ``[exon_start, exon_end]``, deletion ``[del_start, del_start +
@@ -165,6 +165,9 @@
     rows = []
     for row, fam in enumerate(ALL_NOSTOP_FAMILIES):
         model = ENS_MODELS[fam]
+        if fam in NOT_RELEASED:  # release extract: no SpliceAI2 scores
+            LOGGER.warning("%s (%s): not released, row skipped", fam, model)
+            continue
         r = pl.read_csv(ENS_SRC / sub / f"{model}.tsv", separator="\t").row(0, named=True)
         got = {c: r[c] for c in want}
         assert r["region"] == sub and got == want, f"{model}: {r['region']} {got}, gap_sets {want}"
@@ -230,7 +233,7 @@
 
 def load(by_distance: bool = False, no_stop: bool = False, n_boot: int = N_BOOT,
          stats: bool = False, k: int | None = None, models: bool = False,
-         pred_scale: float = 1.0, family: str = FAMILY,
+         pred_scale: float = 1.0, family: str = ENS_FAMILY,
          ens: bool = False) -> dict[str, pl.DataFrame]:
     """Pooled mean |impact| and exon-bootstrap CI per (region, kind[, distance bin], length).
 
@@ -273,33 +276,21 @@
         ``models``, ``models`` (:func:`model_bars`).
     """
 
-    if by_distance:
-        sets = {"exonic": in_exon_deletions(no_stop, x_max=X_MAX, family=family),
-                "intronic": intron_deletions(x_max=X_MAX, family=family,
-                                             min_nt={"acceptor": 0, "donor": 0})}
-    elif k is not None:
-        sets = gap_sets(no_stop, k, family=family)
-    else:
-        sets = {r: load_deletions(family, region=r, no_stop=no_stop and r == "exonic")
-                ["points"] for r in REGIONS}
+    assert not by_distance and k is not None and (ens or not models), (
+        "release extract: the strand-correct gap_sets (k) and the --ens models only")
+    sets = gap_sets(no_stop, k, family=family)
     keys = ["bin_lo"] if by_distance else []
     rows, tests = [], []
     for region, pts in sets.items():
         pts = pts.filter(pl.col("group").is_in(GROUPS))
         if pred_scale != 1.0:
             pts = pts.with_columns(pl.col(KINDS["pred"]) * pred_scale)
-        if by_distance:
-            pts = pts.with_columns((pl.col("dist") // BIN_NT * BIN_NT + 1).alias("bin_lo"))
         stop = "excluded" if no_stop and region == "exonic" else "all"
         rows += [{"stop": stop, "region": region, **r} for r in pooled_bars(pts, keys, n_boot)]
         if stats:
             tests += [{"stop": stop, "model": FAMILY_MEMBERS[family], "region": region, **t}
                       for t in ratio_test(pts, n_boot)]
     bars = pl.DataFrame(rows)
-    if by_distance:
-        bins = pl.format("{}–{}", "bin_lo", pl.col("bin_lo") + BIN_NT - 1).alias("bin")
-        bars = bars.select("stop", "region", "kind", bins, pl.all().exclude(
-            "stop", "region", "kind"))
     bars = bars.select("stop", pl.lit(FAMILY_MEMBERS[family]).alias("model"),
                        pl.all().exclude("stop"))
 
@@ -326,7 +317,6 @@
                         tests.select("region", "kind", "n_1nt", "n_3nt", "n_exon", "mean_1nt",
                                      "mean_3nt", "R_del", "ci_lo", "ci_hi", "U", "p", "stars"))
     if models:
-        assert k is not None and not by_distance, "models: the strand-correct gap_sets only"
-        out["models"] = model_bars_ens(no_stop, k) if ens else model_bars(no_stop, k, n_boot)
+        out["models"] = model_bars_ens(no_stop, k)
     return out
 
```

Functions load -> load_models:

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_1nt3nt_deletions/panel_del_1v3_ybreak_models.py
+++ deletion_bias/rdel_bars.py
@@ -1,4 +1,4 @@
-def load(n_boot: int = N_BOOT) -> dict[str, pl.DataFrame]:
+def load_models(n_boot: int = N_BOOT) -> dict[str, pl.DataFrame]:
     """1 nt / 3 nt bars and R_del tests per (panel, row) on the strand-correct sets.
 
     Parameters
```

Functions cluster_boot:

byte-identical function bodies

Functions p_stars:

byte-identical function bodies
