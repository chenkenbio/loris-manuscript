# Patches in `variant_effect/`

Every other file listed in `MANIFEST.tsv` is a byte-identical copy of its source (sha256 re-checked). Diffs below: source (`---`, absolute path in the analysis repos) vs. the released copy (`+++`, repo-relative).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `variant_effect/scorer/score_mpra_variants.py`

exact-only: --site-halfwidth default 3 -> 0, any other value rejected (p.error); docstring line updated

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py
+++ variant_effect/scorer/score_mpra_variants.py
@@ -43,7 +43,7 @@
 ----------------------------------------------------------------------------
 Site positions come from the *transcript-oriented* ``dist_to_donor`` /
 ``dist_to_acceptor`` columns, **not** the mislabeled ``*_pos`` columns. The site
-probability is read as the **max within ±``site_halfwidth`` (default 3)** of the
+probability is read as the **max within ±``site_halfwidth`` (release copy: fixed at 0, the exact site)** of the
 placed index to absorb any off-by-one (e.g. the +/- strand center parity).
 
 Subset / column names: when ``--snv-filter-col`` is set (default ``mut_type``) the
@@ -567,7 +567,8 @@
                         "ignored for SNV-only tables")
     p.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="model output window W (L = 2*flank + W); default 5000")
-    p.add_argument("--site-halfwidth", type=int, default=3, help="±bp max-read around each site index")
+    p.add_argument("--site-halfwidth", type=int, default=0,
+                   help="exact site only: must be 0 (release copy; no ±N max-read)")
     p.add_argument("--batch-size", type=int, default=64)
     p.add_argument("--num-workers", type=int, default=8)
     p.add_argument("--limit", type=int, default=None, help="score only the first N SNVs (smoke test)")
@@ -579,7 +580,10 @@
     p.add_argument("--no-amp", action="store_true",
                    help="fp32 forward (default: fp16 autocast on cuda); out-of-reach variants of "
                         "small-flank models then score ~0 instead of fp16 noise")
-    return p.parse_args()
+    args = p.parse_args()
+    if args.site_halfwidth != 0:  # release copy: exact-site readout only
+        p.error("--site-halfwidth: only the exact-site readout (0) is released")
+    return args
 
 
 def main() -> None:
```

## `variant_effect/scorer/score_mpra_insertions.py`

import path: SCORERS -> the bundled lab scorers (scorer/score_mpra_variants.py, splicebert/score_mpra_variants.py); dead ANALYSIS constant (and its os import) removed; usage line: PYTHONPATH = this repository's root

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py
+++ variant_effect/scorer/score_mpra_insertions.py
@@ -22,7 +22,7 @@
   plus frame and back on ``-``, then mapped to the output frame and clamped, as for deletions.
   No site is destroyed.
 
-Usage (``PYTHONPATH`` = the analysis repo, as for the scorers)::
+Usage (``PYTHONPATH`` = this repository's root, for ``import loris_core``, as for the scorers)::
 
     python score_mpra_insertions.py --scorer loris_core --ckpt ... --out-tsv ... \\
         --refined data/scores/full_set/inputs/vexseq.insertions.tsv --genome-h5 GRCh38.h5 \\
@@ -38,7 +38,6 @@
 
 import argparse
 import importlib.util
-import os
 import sys
 from pathlib import Path
 from types import ModuleType
@@ -46,10 +45,9 @@
 import numpy as np
 import torch
 
-ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))
-SCORERS: dict[str, Path] = {
-    "loris_core": ANALYSIS / "analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py",
-    "splicebert": ANALYSIS / "analysis/splicebert_ft/pipeline/score_mpra_variants.py",
+SCORERS: dict[str, Path] = {  # release copy: the bundled lab scorers
+    "loris_core": Path(__file__).resolve().parent / "score_mpra_variants.py",
+    "splicebert": Path(__file__).resolve().parents[1] / "splicebert/score_mpra_variants.py",
 }
 
 
```

## `variant_effect/scorer/loris_spliceai_series/model/inference.py`

exact-only: score_variants(site_halfwidth) default 3 -> 0, any other value raises ValueError (byte-identical to shuffle_test/loris_spliceai_series/model/inference.py)

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_spliceai_series/model/inference.py
+++ variant_effect/scorer/loris_spliceai_series/model/inference.py
@@ -313,7 +313,7 @@
     key_col: str = "variant_id",
     pos_col: str = "position",
     window: int = DEFAULT_WINDOW,
-    site_halfwidth: int = 3,
+    site_halfwidth: int = 0,
     batch_size: int = 64,
     num_workers: int = 8,
     device: str = "cpu",
@@ -343,8 +343,8 @@
         Per-variant key column and 1-based position column.
     window : int, default 5000
         Model output-window length ``W`` (``L = 2*flank + W``).
-    site_halfwidth : int, default 3
-        ±bp max-read around each placed site index.
+    site_halfwidth : int, default 0
+        Must be 0: P is read at the placed site index only (exact-site readout).
     batch_size, num_workers : int
         DataLoader knobs.
     device : str, default "cpu"
@@ -382,6 +382,8 @@
                         num_workers=num_workers, pin_memory=(device == "cuda"))
 
     h = site_halfwidth
+    if h != 0:
+        raise ValueError(f"site_halfwidth must be 0 (exact-site readout only), got {h}")
     keys: list[str] = []
     # per-model accumulators: list of (B, 4) tensors -> [donor_ref, donor_alt, acc_ref, acc_alt]
     per_model: list[list[torch.Tensor]] = [[] for _ in models]
```

## `variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py`

exact-only: --site-halfwidth default 3 -> 0, any other value rejected (p.error)

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_spliceai_series/scripts/score_variants.py
+++ variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py
@@ -57,13 +57,17 @@
                    help='keep rows where <col> == "sub"; pass "" for SNV-only tables (e.g. MFASS)')
     p.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="model output window W (L = 2*flank + W); default 5000")
-    p.add_argument("--site-halfwidth", type=int, default=3, help="±bp max-read around each site")
+    p.add_argument("--site-halfwidth", type=int, default=0,
+                   help="exact site only: must be 0 (release copy; no ±N max-read)")
     p.add_argument("--batch-size", type=int, default=64)
     p.add_argument("--num-workers", type=int, default=8)
     p.add_argument("--limit", type=int, default=None, help="score only the first N SNVs (smoke test)")
     p.add_argument("--device", default="cuda", help="cuda|cpu")
     p.add_argument("--no-verify-sha256", action="store_true", help="skip weight checksum check")
-    return p.parse_args()
+    args = p.parse_args()
+    if args.site_halfwidth != 0:  # release copy: exact-site readout only
+        p.error("--site-halfwidth: only the exact-site readout (0) is released")
+    return args
 
 
 def main() -> None:
```

## `variant_effect/splicebert/score_mpra_variants.py`

exact-only: --site-halfwidth default 3 -> 0, any other value rejected (p.error); docstring line updated

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/pipeline/score_mpra_variants.py
+++ variant_effect/splicebert/score_mpra_variants.py
@@ -44,7 +44,7 @@
 the variant sits at index ``v_idx`` (512 on ``+`` strand; 511 on ``-`` strand,
 because reversing a length-1024 array maps plus-index 512 -> 1023-512), and a site
 at transcript distance ``dist`` is at ``site_idx = v_idx - dist``. The site
-probability is read as the **max within ±``site_halfwidth`` (default 3)** of that
+probability is read as the **max within ±``site_halfwidth`` (release copy: fixed at 0, the exact site)** of that
 index to absorb any off-by-one.
 
 Subset / column names: when ``--snv-filter-col`` is set (default ``mut_type``) the
@@ -433,12 +433,16 @@
     p.add_argument("--subset", choices=["all", "snv", "indel"], default="snv",
                    help="rows to score when --snv-filter-col is set: snv (==sub, default), "
                         "indel (!=sub), or all (no filter); ignored for SNV-only tables")
-    p.add_argument("--site-halfwidth", type=int, default=3, help="±bp max-read around each site index")
+    p.add_argument("--site-halfwidth", type=int, default=0,
+                   help="exact site only: must be 0 (release copy; no ±N max-read)")
     p.add_argument("--batch-size", type=int, default=128)
     p.add_argument("--num-workers", type=int, default=8)
     p.add_argument("--limit", type=int, default=None, help="score only the first N SNVs (smoke test)")
     p.add_argument("--device", default="cuda", help="cuda|cpu")
-    return p.parse_args()
+    args = p.parse_args()
+    if args.site_halfwidth != 0:  # release copy: exact-site readout only
+        p.error("--site-halfwidth: only the exact-site readout (0) is released")
+    return args
 
 
 def main() -> None:
```

## `variant_effect/splicebert/native_csp033/pipeline/score_native.py`

exact-only: HALFWIDTH 3 -> 0 (the 'score' column then equals 'score_exact')

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/csp033.gtex_native_opensplice/pipeline/score_native.py
+++ variant_effect/splicebert/native_csp033/pipeline/score_native.py
@@ -60,7 +60,7 @@
 FLANK = 300                    # train_splicebert.py: window_size=300, flanking_size=300
 SEQ_LEN = 3 * FLANK            # 900 nt  (+ CLS/SEP = 902 tokens)
 CENTER = SEQ_LEN // 2          # 450: site index; token 451 = middle of logits[:, 301:601]
-HALFWIDTH = 3                  # max-read window, same as v0/v1/csp001
+HALFWIDTH = 0                  # release copy: exact site only (score == score_exact)
 SEG_MARGIN = 512               # genome cached per exon: [min site - 512, max site + 512)
 DONOR, ACCEPTOR = 1, 2         # class channels {0: none, 1: donor, 2: acceptor}
 CLS_ID, SEP_ID, TOKEN_OFFSET = 2, 3, 5   # dna-10 vocab: N/A/C/G/T codes 0..4 -> ids 5..9
```

## `variant_effect/splicebert/native_csp040/pipeline/score_native.py`

exact-only: HALFWIDTH 3 -> 0 (the 'score' column then equals 'score_exact')

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/score_native.py
+++ variant_effect/splicebert/native_csp040/pipeline/score_native.py
@@ -67,7 +67,7 @@
 FLANK = 300                    # train_splicebert.py: window_size=300, flanking_size=300
 SEQ_LEN = 3 * FLANK            # 900 nt  (+ CLS/SEP = 902 tokens)
 CENTER = SEQ_LEN // 2          # 450: site index; token 451 = middle of logits[:, 301:601]
-HALFWIDTH = 3                  # max-read window, same as v0/v1/csp001
+HALFWIDTH = 0                  # release copy: exact site only (score == score_exact)
 SEG_MARGIN = 512               # genome cached per exon: [min site - 512, max site + 512)
 DONOR, ACCEPTOR = 1, 2         # class channels {0: none, 1: donor, 2: acceptor}
 CLS_ID, SEP_ID, TOKEN_OFFSET = 2, 3, 5   # dna-10 vocab: N/A/C/G/T codes 0..4 -> ids 5..9
```

## `variant_effect/splicebert/csp056/score_exact.sh`

exact-only: HW fixed to 0 (the HW=3 smoke option and its usage line removed); code from this repository: CODE_DIR = repo root, SCORE_PY = variant_effect/splicebert/score_mpra_variants.py, PYTHONPATH = CODE_DIR

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/csp056.opensplice_exact/score_exact.sh
+++ variant_effect/splicebert/csp056/score_exact.sh
@@ -8,19 +8,20 @@
 #
 # Usage (lab0 GPU, torch env, from anywhere):
 #   bash score_exact.sh                    # full run (~22 min)
-#   LIMIT=500 HW=3 bash score_exact.sh     # smoke -> smoke_hw3/ (must reproduce the v1 file)
+#   LIMIT=500 bash score_exact.sh          # smoke -> smoke_hw0/ (release copy: no HW=3 smoke)
 #
 # Author: Ken Chen (chenkenbio@gmail.com)
 set -euo pipefail
 
 HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
-C="$HOME/Documents/cisplice/cisplice"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
+C="$HOME/Documents/cisplice/cisplice"  # analysis repo (data: checkpoint, table)
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
-SCORE_PY="$C/analysis/splicebert_ft/pipeline/score_mpra_variants.py"
+SCORE_PY="$CODE_DIR/variant_effect/splicebert/score_mpra_variants.py"
 CKPT="$C/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt"
 G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
 OS_REFINED="$C/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/inputs/opensplice.refined.GRCh38.csp052.tsv"
-HW="${HW:-0}"
+HW=0  # release copy: exact site only (no HW=3 smoke)
 OUT="$HERE/preds_indel"
 [[ -n "${LIMIT:-}" ]] && OUT="$HERE/smoke_hw$HW"
 [[ -z "${LIMIT:-}" && "$HW" != 0 ]] && { echo "full runs are exact only (HW=0)" >&2; exit 2; }
@@ -32,7 +33,7 @@
 echo "=== csp056 SpliceBERT gtex.2020 exact deletions: date=$(date -Is) host=$(hostname) cwd=$PWD"
 echo "cmd=$0 $* | LIMIT=${LIMIT:-all} HW=$HW out=$OUT"
 md5sum "$SCORE_PY" "$CKPT" "$OS_REFINED"
-export PYTHONPATH="$C${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore
+export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore
 cd "$C"
 "$PY" "$SCORE_PY" --ckpt "$CKPT" --refined "$OS_REFINED" --genome-h5 "$G38" --subset indel \
   --site-halfwidth "$HW" --out-tsv "$OUT/gtex.2020.tsv" ${LIMIT:+--limit "$LIMIT"}
```

## `variant_effect/pangolin_base/score_opensplice_pangolin_official.py`

genome reader loris_core._io._genome.GenomeH5 instead of tsplice.data.genome_h5 (fetch(...).astype(int8) for fetch_int, fp.close() for close(); identical windows); --pangolin-dir default $PANGOLIN_ROOT (was ~/Documents/splice-model/tools/Pangolin), required; run note updated

```diff
--- /data1/Documents/tsplice/scripts/score_opensplice_pangolin_official.py
+++ variant_effect/pangolin_base/score_opensplice_pangolin_official.py
@@ -34,8 +34,9 @@
 member in ``{t0_r1..t3_r3, ens12}`` x field in ``{delta_donor, delta_acceptor,
 exon_site_score, delta_max, signed_loss}``.
 
-Run (randi torch env) with
-``PYTHONPATH=$HOME/Documents/seedat:$HOME/Documents/splice-model/tools/Pangolin:.``.
+Run (randi torch env) with ``PYTHONPATH=<this repository's root>`` (genome reader
+``loris_core._io._genome.GenomeH5``) and ``--pangolin-dir`` / ``$PANGOLIN_ROOT`` = a Pangolin
+repository checkout.
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -55,10 +56,7 @@
 import polars as pl
 import torch
 
-try:  # normal in-repo import
-    from tsplice.data.genome_h5 import GenomeH5
-except Exception:  # staged run dir: genome_h5.py dropped in as a standalone module
-    from genome_h5 import GenomeH5  # type: ignore[no-redef]
+from loris_core._io._genome import GenomeH5  # release copy: the repository's genome reader
 
 logger = logging.getLogger("score_opensplice_pangolin_official")
 
@@ -104,7 +102,7 @@
     mid = (exon_start + exon_end) // 2
     left = mid - L // 2
     right = left + L
-    ref_fwd = genome.fetch_int(chrom, left, right, reverse=False)
+    ref_fwd = genome.fetch(chrom, left, right).astype(np.int8)
     off = left + flanking
     acc = exon_start - off
     don = exon_end - off
@@ -246,13 +244,13 @@
         gi0 = min(my_groups)
         (c0, s0, e0, st0), _ = groups[gi0]
         rf, ai, di, _l, _r = build_exon_window(str(c0), int(s0), int(e0), str(st0),
-                                               GenomeH5(_expand(args.genome), cache_chroms=False), W, EXPECTED_CROP)
+                                               GenomeH5(_expand(args.genome)), W, EXPECTED_CROP)
         rm = np.ascontiguousarray(_RC[rf[::-1]]) if str(st0) == "-" else rf
         tr = forward_channel(nets[0], rm[None, :], channels[0], device)[0]
         logger.info("frame-gate net0 P_ref donor@donor_site=%.4f acceptor@acceptor_site=%.4f",
                     float(tr[di]), float(tr[ai]))
 
-    genome = GenomeH5(_expand(args.genome), cache_chroms=False)
+    genome = GenomeH5(_expand(args.genome))
 
     n = df.height
     dd = {m: np.full(n, np.nan, np.float32) for m in member_names}   # delta_donor
@@ -325,7 +323,7 @@
                 alt_fwd = alt_fwd[:L]
             elif len(alt_fwd) < L:
                 deficit = L - len(alt_fwd)
-                extra = genome.fetch_int(chrom, right, right + deficit, reverse=False)
+                extra = genome.fetch(chrom, right, right + deficit).astype(np.int8)
                 alt_fwd = np.concatenate([alt_fwd, extra])
             alt_model = np.ascontiguousarray(_RC[alt_fwd[::-1]]) if strand == "-" else alt_fwd
 
@@ -345,7 +343,7 @@
         if n_exons % 50 == 0:
             logger.info("  %d exons, %d/%d variants (%.1fs)", n_exons, n_done, n_my, time.time() - t0)
     flush()
-    genome.close()
+    genome.fp.close()
 
     keep_rows.sort()
     idx = np.asarray(keep_rows, dtype=np.int64)
@@ -391,8 +389,9 @@
     p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
     p.add_argument("--prepped", required=True, help="variants.prepped(.deletions).tsv from opensplice_prep.py")
     p.add_argument("--genome", required=True, help="GRCh38 genome .fa.h5 (OpenSplice coords are GRCh38)")
-    p.add_argument("--pangolin-dir", default="~/Documents/splice-model/tools/Pangolin",
-                   help="Pangolin repo dir (holds pangolin/model.py and pangolin/models/*.v2)")
+    p.add_argument("--pangolin-dir", default=os.environ.get("PANGOLIN_ROOT"),  # release copy: no private default
+                   help="Pangolin repo dir (holds pangolin/model.py and pangolin/models/*.v2); "
+                        "default $PANGOLIN_ROOT")
     p.add_argument("--window", type=int, default=1024, help="scoring window W (must match the prep)")
     p.add_argument("--shard", type=int, default=0, help="exon-shard index (0-based)")
     p.add_argument("--num-shards", type=int, default=1, help="number of exon shards")
@@ -401,7 +400,10 @@
     p.add_argument("--limit", type=int, default=0, help="score only the first N prepped rows (smoke test)")
     p.add_argument("--check", action="store_true", help="log a frame-gate P_ref read before scoring")
     p.add_argument("--out", required=True, help="output wide scores TSV (one shard)")
-    return p.parse_args()
+    args = p.parse_args()
+    if not args.pangolin_dir:  # release copy
+        p.error("--pangolin-dir (or $PANGOLIN_ROOT): a Pangolin repository checkout is required")
+    return args
 
 
 def main() -> None:
```

## `variant_effect/pangolin_base/mapsy_pangolin_matched/run.sh`

code from this repository: CODE_DIR (PYTHONPATH), scripts/compare_smoke.py (copy here), variant_effect/metrics/helpers/eval_mapsy.py; PANGOLIN_ROOT from the environment (was $REPO/related-works/Pangolin)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/mapsy_benchmark/pangolin_matched/run.sh
+++ variant_effect/pangolin_base/mapsy_pangolin_matched/run.sh
@@ -8,6 +8,8 @@
 #   3. gate    'ours' (fp32) vs the main benchmark's fp16 preds (r >= 0.999, max|d| <= 0.01)
 #   4. check   paper Pangolin site scores vs the official compute_score (CPU, 3 variants)
 #   5. eval    ../scripts/eval_mapsy.py (1000 exon-bootstrap reps) -> eval/, eval/ladder.{md,tsv}
+# Release copy: code from this repository (CODE_DIR: scripts/ here, metrics/helpers/eval_mapsy.py),
+# Pangolin from $PANGOLIN_ROOT; REPO / MAIN stay the data paths of the analysis-repo run.
 # Usage: bash run.sh            (FORCE=1 to rescore existing raw/ outputs)
 # Run after the main AG scoring finishes (shared GPU).
 # =============================================================================
@@ -15,15 +17,16 @@
 HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
 MAIN="$(cd "$HERE/.." && pwd)"
 REPO="$(cd "$HERE/../../.." && pwd)"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
 cd "$HERE"
 PY_TORCH="$HOME/opt/miniforge3/envs/torch/bin/python"
 PY_BASE="$HOME/opt/miniforge3/bin/python"
-export PYTHONPATH="$REPO" PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
+export PYTHONPATH="$CODE_DIR" PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
 
 CSP001="$REPO/analysis/spliceai-pangolin_FT"
 LNC_CKPTS=("$CSP001"/spliceai.ss-class.FT/lncrna/m{1..5}/best.pt)
 BASE_CKPTS=("$CSP001"/init/spliceai_m{1..5}.init.pt)
-PANGOLIN_ROOT="$REPO/related-works/Pangolin"
+PANGOLIN_ROOT="${PANGOLIN_ROOT:?set PANGOLIN_ROOT=<Pangolin repository checkout>}"  # was $REPO/related-works/Pangolin
 MAPSY="$REPO/data/MaPSy/mapsy.hg19.tsv"
 GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa"
 
@@ -55,7 +58,7 @@
 "$PY_BASE" scripts/aggregate_protocols.py --raw-dir raw --out-dir preds
 
 echo; echo "### [3/5] consistency gate: ours (fp32) vs main benchmark (fp16)  $(date '+%T')"
-"$PY_BASE" "$MAIN/scripts/compare_smoke.py" --key-col variant_key --out qc/gate_ours_vs_main.tsv \
+"$PY_BASE" scripts/compare_smoke.py --key-col variant_key --out qc/gate_ours_vs_main.tsv \
   --pair "spliceai.lncrna.ens=preds/spliceai.lncrna.ens.ours.tsv,$MAIN/preds/spliceai.lncrna.ens.tsv" \
   --pair "spliceai.base.ens=preds/spliceai.base.ens.ours.tsv,$MAIN/preds/spliceai.base.ens.tsv" \
   --pair "pangolin.v2.ens=preds/pangolin.v2.ens.ours.tsv,$MAIN/preds/members/pangolin.published.ens.tsv"
@@ -76,7 +79,7 @@
     MEMBERS+=(--member "spliceai.$fam.paper.m$i=preds/members/spliceai.$fam.paper.m$i.tsv")
   done
 done
-"$PY_BASE" "$MAIN/scripts/eval_mapsy.py" --table "$MAPSY" "${PREDS[@]}" "${MEMBERS[@]}" \
+"$PY_BASE" "$CODE_DIR/variant_effect/metrics/helpers/eval_mapsy.py" --table "$MAPSY" "${PREDS[@]}" "${MEMBERS[@]}" \
   --ref-model spliceai.lncrna.ens.paper --n-boot 1000 --seed 0 --min-exon-n 5 --out eval
 "$PY_BASE" scripts/ladder_table.py --metrics eval/metrics.tsv --out-prefix eval/ladder
 echo "=== DONE elapsed=$((SECONDS - START))s ==="
```

## `variant_effect/pangolin_base/mapsy_pangolin_matched/scripts/score_site_probs.py`

exact-only: --site-halfwidth default 3 -> 0, other values rejected (the *_w3 columns then equal *_exact); import path: sys.path -> bundled scorer/ and pangolin_base/

```diff
--- /data1/Documents/cisplice/cisplice/analysis/mapsy_benchmark/pangolin_matched/scripts/score_site_probs.py
+++ variant_effect/pangolin_base/mapsy_pangolin_matched/scripts/score_site_probs.py
@@ -34,8 +34,10 @@
 from torch.utils.data import DataLoader
 
 _REPO = Path(__file__).resolve().parents[4]          # .../pangolin_matched/scripts -> repo
-sys.path.insert(0, str(_REPO / "analysis/spliceai-pangolin_FT/pipeline"))
-sys.path.insert(0, str(_REPO / ".claude/skills/cisplice_codon_shuffle_probe/scripts"))
+# release copy: the bundled lab scorer (variant_effect/scorer/) and pangolin_orig.py
+# (variant_effect/pangolin_base/)
+sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scorer"))
+sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
 
 import score_mpra_variants as smv                    # noqa: E402  (geometry / dataset)
 from loris_core.train.checkpoint import load_model     # noqa: E402
@@ -186,13 +188,17 @@
     p.add_argument("--key-col", default="variant_key")
     p.add_argument("--pos-col", default="pos")
     p.add_argument("--window", type=int, default=smv.DEFAULT_WINDOW, help="output window W")
-    p.add_argument("--site-halfwidth", type=int, default=3)
+    p.add_argument("--site-halfwidth", type=int, default=0,
+                   help="exact site only: must be 0 (release copy; *_w3 == *_exact)")
     p.add_argument("--out-dir", required=True, help="output dir for <name>.tsv")
     p.add_argument("--batch-size", type=int, default=16)
     p.add_argument("--num-workers", type=int, default=4)
     p.add_argument("--limit", type=int, default=None, help="first N rows only (smoke)")
     p.add_argument("--device", default="cuda")
-    return p.parse_args()
+    args = p.parse_args()
+    if args.site_halfwidth != 0:  # release copy: exact-site readout only
+        p.error("--site-halfwidth: only the exact-site readout (0) is released")
+    return args
 
 
 def main() -> None:
```

## `variant_effect/rescore/csp049/run_score.sh`

exact-only: only the 'exact' arm is accepted (pm3 = ±3 and exact.boundary arms and their usage lines removed); code from this repository: CODE_DIR = repo root, SCORE_PY / ENS_PY / INS_PY = variant_effect/scorer/, SKILL_PY = variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/run_score.sh
+++ variant_effect/rescore/csp049/run_score.sh
@@ -3,35 +3,31 @@
 # through the shared csp001 scorer, changing only the site read-out (--site-halfwidth).
 #
 # Usage (lab0 GPU, env torch):
-#   bash run_score.sh <dataset> <arm>        dataset: see the case block; arm: exact | pm3 |
-#                                            exact.boundary (after exact; deletion sets only)
-#   LIMIT=2000 TAG=gateA bash run_score.sh opensplice_snv pm3     # Gate A probe
+#   bash run_score.sh <dataset> exact        dataset: see the case block
 #   BATCH=16 bash run_score.sh opensplice_del exact
 # arm exact = --site-halfwidth 0 (OpenSplice's rule: the single canonical base, ALT = 0 when the
-#   deletion removes it); pm3 = --site-halfwidth 3 (the stored figures' rule; Gate A only);
-#   exact.boundary = score_boundary.py: the site-deleting deletions re-read at the new boundary
-#   base, merged into the exact arm's member files (other rows = exact).
+#   deletion removes it). Release copy: the only arm (the pm3 = ±3 and exact.boundary arms of the
+#   csp049 ablation are not shipped).
 # Every other flag = the run that produced the stored ±3 preds (its log's "CLI:" line).
 # Out: scores/<dataset>/<arm>[.<TAG>]/preds/<member>.tsv (+ .ens member means),
 #      scores/<dataset>/<arm>[.<TAG>]/logs/ (scorer log + this driver's log).
 #
 # Author: Ken Chen (chenkenbio@gmail.com)
 set -euo pipefail
-DS="${1:?dataset}"; ARM="${2:?arm (exact|pm3|exact.boundary)}"
+DS="${1:?dataset}"; ARM="${2:?arm (exact)}"
 HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
 F="$(cd "$HERE/.." && pwd)"                                   # spliceai-pangolin_FT
-CODE_DIR="$(cd "$F/../.." && pwd)"                            # loris_core repo root
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"         # release copy: this repository (code)
 DATA="$HOME/Documents/cisplice/cisplice-data/data"
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
-SCORE_PY="$F/pipeline/score_mpra_variants.py"
-ENS_PY="$F/pipeline/ensemble_predictions.py"
+SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
+ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
 G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
 G37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
 
 case "$ARM" in
-  exact|exact.boundary) HW=0 ;;
-  pm3) HW=3 ;;
+  exact) HW=0 ;;   # release copy: exact arm only (pm3 / exact.boundary removed)
   *) echo "unknown arm: $ARM" >&2; exit 2 ;;
 esac
 
@@ -46,8 +42,8 @@
 # shared scorer), ins (csp043's insertion wrapper around it) or skill (frozen-release scorer)
 MANU="$HOME/Documents/cisplice/cisplice-manuscript/figures"
 FIG="$MANU/fig2_mfass_vexseq_mapsy"
-INS_PY="$FIG/score_mpra_insertions.py"
-SKILL_PY="$CODE_DIR/.claude/skills/cisplice_spliceai_series/scripts/score_variants.py"
+INS_PY="$CODE_DIR/variant_effect/scorer/score_mpra_insertions.py"
+SKILL_PY="$CODE_DIR/variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py"
 KEY=variant_id; SCORER=mpra
 case "$DS" in
   opensplice_snv)
@@ -94,14 +90,7 @@
 
 OUTS=(); for n in "${NAMES[@]}"; do OUTS+=("$OUT/preds/$n.tsv"); done
 export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
-if [[ "$ARM" == exact.boundary ]]; then
-  [[ "$SCORER" == mpra ]] || { echo "exact.boundary: shared-scorer deletion sets only" >&2; exit 2; }
-  SCORER=boundary
-fi
 case "$SCORER" in
-  boundary) "$PY" "$HERE/score_boundary.py" --out-dir "$OUT" --members "${NAMES[@]}" \
-              --ckpt "${CKPTS[@]}" "${ARGS[@]}" --site-halfwidth "$HW" --batch-size "$BATCH" \
-              --num-workers "$WORKERS" --exact-dir "$HERE/scores/$DS/exact/preds" ;;
   mpra) "$PY" "$SCORE_PY" --ckpt "${CKPTS[@]}" --out-tsv "${OUTS[@]}" "${ARGS[@]}" \
           --site-halfwidth "$HW" --batch-size "$BATCH" --num-workers "$WORKERS" ;;
   ins) "$PY" "$INS_PY" --scorer loris_core --ckpt "${CKPTS[@]}" --out-tsv "${OUTS[@]}" "${ARGS[@]}" \
```

## `variant_effect/rescore/csp052/build_tasks_small.py`

scorer column -> the repository copy, repo-relative (RELEASE_SCORER)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/rescore/build_tasks_small.py
+++ variant_effect/rescore/csp052/build_tasks_small.py
@@ -17,6 +17,9 @@
 Output: ``tasks.small.tsv`` with columns task, set, group, member, env, cwd, n_expected, out,
 scorer, args. Bundles are ordered by expected cost (MFASS AG first).
 
+Release copy: ``scorer`` = the repository copy of the logged scorer, repo-relative
+(``RELEASE_SCORER``; ``csp052.small.sbatch`` resolves it against the repository root).
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -32,6 +35,23 @@
 CSP030 = "/cisplice-manuscript/csp030.vexseq_del_ag_spt/inputs/"
 CSP036 = "/cisplice-manuscript/csp036.vexseq_del_ft/inputs/"
 COST = {"ag": 0, "spt": 1, "pangolin": 2, "splicebert": 3}   # within a set
+_H = "/home/kenchen/Documents/cisplice"
+#: release copy: logged scorer (randi path) -> its repository copy
+RELEASE_SCORER = {
+    f"{_H}/cisplice/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py":
+        "variant_effect/scorer/score_mpra_variants.py",
+    f"{_H}/cisplice/analysis/spliceai-pangolin_FT/performance-by-variant-type/../../../.claude/skills/"
+    "cisplice_spliceai_series/scripts/score_variants.py":
+        "variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py",
+    f"{_H}/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/lab/score_mpra_variants.py":
+        "variant_effect/splicebert/score_mpra_variants.py",
+    f"{_H}/cisplice/analysis/splicebert_ft/pipeline/score_mpra_variants.py":
+        "variant_effect/splicebert/score_mpra_variants.py",
+    f"{_H}/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py":
+        "variant_effect/scorer/score_mpra_insertions.py",
+    "/ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice-manuscript/csp043.full_set/"
+    "score_mpra_insertions.py": "variant_effect/scorer/score_mpra_insertions.py",
+}
 SET_COST = {"mfass": 0, "mapsy": 1, "vexseq_snv": 2, "vexseq_g2": 3, "vexseq_del": 4, "mfass_g37": 5}
 
 
@@ -59,7 +79,7 @@
                      "member": r["member"], "env": r["env"],
                      "cwd": to_randi(r["cwd"]) if r["cwd"] not in (None, "-") else "-",
                      "n_expected": int(r["stored_rows"]), "out": to_randi(r["new_out"]),
-                     "scorer": to_randi(r["scorer"]), "args": to_randi(r["new_args"])})
+                     "scorer": RELEASE_SCORER[to_randi(r["scorer"])], "args": to_randi(r["new_args"])})
     df = pl.DataFrame(rows).sort("task", "member")
     df.write_csv(a.out, separator="\t")
     print(df.group_by("task", "set", "group").agg(pl.len(), pl.col("n_expected").first()).sort("task"))
```

## `variant_effect/rescore/csp052/tasks.small.tsv`

scorer column -> the repository copies, repo-relative (column map below); every other column unchanged

Column `scorer` only (140 rows; the sbatch resolves the new value against the repository root); every other byte is the source's, so applying this map to the source reproduces the copy (a full diff would repeat every row):

```text
  2  /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice-manuscript/csp043.full_set/score_mpra_insertions.py
     -> variant_effect/scorer/score_mpra_insertions.py
 24  /home/kenchen/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py
     -> variant_effect/scorer/score_mpra_insertions.py
 12  /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/performance-by-variant-type/../../../.claude/skills/cisplice_spliceai_series/scripts/score_variants.py
     -> variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py
 72  /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py
     -> variant_effect/scorer/score_mpra_variants.py
 20  /home/kenchen/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/lab/score_mpra_variants.py
     -> variant_effect/splicebert/score_mpra_variants.py
 10  /home/kenchen/Documents/cisplice/cisplice/analysis/splicebert_ft/pipeline/score_mpra_variants.py
     -> variant_effect/splicebert/score_mpra_variants.py
```

## `variant_effect/rescore/csp052/tasks.small.fix.tsv`

scorer column -> the repository copies, repo-relative (column map below); every other column unchanged

Column `scorer` only (38 rows; the sbatch resolves the new value against the repository root); every other byte is the source's, so applying this map to the source reproduces the copy (a full diff would repeat every row):

```text
  2  /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice-manuscript/csp043.full_set/score_mpra_insertions.py
     -> variant_effect/scorer/score_mpra_insertions.py
 24  /home/kenchen/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py
     -> variant_effect/scorer/score_mpra_insertions.py
 12  /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/vendor/cisplice_spliceai_series/scripts/score_variants.py
     -> variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py
```

## `variant_effect/rescore/csp052/csp052.sbatch`

code from this repository: CODE_DIR (script path from Slurm), SMV = variant_effect/scorer/score_mpra_variants.py, PYTHONPATH = CODE_DIR; TASKS default = the repository table

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/rescore/csp052.sbatch
+++ variant_effect/rescore/csp052/csp052.sbatch
@@ -20,16 +20,20 @@
 #SBATCH --output=logs/slurm-%x-%A_%a.out
 set -euo pipefail
 START=$SECONDS
+# release copy: code = this repository, three levels above this script (sbatch runs a spool
+# copy, so its path comes from Slurm); C (analysis repo) stays the cwd and the data root
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
 C=$HOME/Documents/cisplice/cisplice
-HERE=$C/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/rescore
-TASKS=${TASKS:-$HERE/tasks.opensplice.tsv}
-SMV=$C/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py
+TASKS=${TASKS:-$CODE_DIR/variant_effect/rescore/csp052/tasks.opensplice.tsv}
+SMV=$CODE_DIR/variant_effect/scorer/score_mpra_variants.py
 ID=${SLURM_ARRAY_TASK_ID:?array task id}
 declare -A PY=([torch]=$HOME/opt/miniforge3.202511/envs/torch/bin/python
                [alphagenome]=$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python
                [splicetransformer]=$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python)
 export ALPHAGENOME_WEIGHTS=/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors
-export PYTHONPATH=$C OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
+export PYTHONPATH=$CODE_DIR OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
 
 LINE=$(awk -F'\t' -v id="$ID" 'NR > 1 && $1 == id' "$TASKS")
 [[ -n $LINE ]] || { echo "task $ID not in $TASKS" >&2; exit 2; }
```

## `variant_effect/rescore/csp052/csp052.small.sbatch`

code from this repository: CODE_DIR (script path from Slurm), PYTHONPATH = CODE_DIR, repo-relative scorer resolved against CODE_DIR; TASKS default = the repository table

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/rescore/csp052.small.sbatch
+++ variant_effect/rescore/csp052/csp052.small.sbatch
@@ -19,15 +19,19 @@
 #SBATCH --output=logs/slurm-%x-%A_%a.out
 set -euo pipefail
 START=$SECONDS
+# release copy: code = this repository, three levels above this script (sbatch runs a spool
+# copy, so its path comes from Slurm); C (analysis repo) stays the cwd and the data root
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
 C=$HOME/Documents/cisplice/cisplice
-HERE=$C/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/rescore
-TASKS=${TASKS:-$HERE/tasks.small.tsv}
+TASKS=${TASKS:-$CODE_DIR/variant_effect/rescore/csp052/tasks.small.tsv}
 ID=${SLURM_ARRAY_TASK_ID:?array task id}
 declare -A PY=([torch]=$HOME/opt/miniforge3.202511/envs/torch/bin/python
                [alphagenome]=$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python
                [splicetransformer]=$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python)
 export ALPHAGENOME_WEIGHTS=/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors
-export PYTHONPATH=$C OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
+export PYTHONPATH=$CODE_DIR OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
 echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID tasks=$TASKS"
 nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
 
@@ -35,6 +39,7 @@
 while IFS=$'\t' read -r TASK SET GROUP MEMBER ENV CWD NEXP OUT SCORER ARGS; do
   [[ $TASK == "$ID" ]] || continue
   n=$((n + 1))
+  [[ $SCORER == /* ]] || SCORER="$CODE_DIR/$SCORER"   # release copy: repo-relative scorer
   if [[ -s $OUT ]]; then echo "skip $MEMBER: exists $OUT"; continue; fi
   [[ -e $OUT ]] && { echo "refusing: empty output exists $OUT" >&2; fail=1; continue; }
   mkdir -p "$(dirname "$OUT")"
```

## `variant_effect/rescore/csp052/rescore_gnao1/run_splicebert.sh`

code from this repository: the bundled native scorers (were $X/vendor/ copies), PYTHONPATH = CODE_DIR

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/figures_exact/rescore_gnao1/run_splicebert.sh
+++ variant_effect/rescore/csp052/rescore_gnao1/run_splicebert.sh
@@ -3,10 +3,16 @@
 # (csp033 base GTEx, csp040 mlm-mrna-lncrna-ft), replaying the logged CLIs with
 # --refined = the GNAO1_e2 subset (control = BRCA2_e5, identical in both tables: lab0 reproduces the stored randi scores; fixed = the new GNAO1_e2 rows). The old-table GNAO1_e2 rows cannot be replayed: the csp040 motif gate rejects the no-GT donor..
 # Vendored verbatim scorer copies (vendor/SOURCE.md) so their logs/ stay inside this folder.
+# Release copy: the bundled scorers variant_effect/splicebert/native_csp0{33,40}/pipeline/.
 set -euo pipefail
 START=$SECONDS
 X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-SB="$HOME/Documents/cisplice/cisplice/analysis/splicebert_ft"
+CODE_DIR="${CODE_DIR:-$(cd "$X/../../.." && pwd)}"  # release copy: this repository (scorers, loris_core)
+export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
+# SpliceBERT experiment folders: models/ holds the weights and the SpliceBERT authors' flash-attention
+# model file splicebert_model.py (imported by the native scorers); as run: the analysis repo's
+# analysis/splicebert_ft
+SB="${SPLICEBERT_FT_DIR:?set SPLICEBERT_FT_DIR to the splicebert_ft folder (csp033 / csp040 models/)}"
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
 LOG="$X/rescore_gnao1/logs/run_splicebert.$(date +%Y%m%d_%H%M%S).log"
 exec > >(tee -a "$LOG") 2>&1
@@ -15,11 +21,11 @@
   REF="$X/inputs/$([[ $tab == control ]] && echo control_BRCA2_e5 || echo gnao1_e2.fixed).tsv"
   for sub in snv indel; do
     OUT="$X/rescore_gnao1/splicebert_base/$tab/$sub"
-    "$PY" "$X/vendor/splicebert_csp033/pipeline/score_native.py" --subset "$sub" --shard 0 --n-shards 1 \
+    "$PY" "$CODE_DIR/variant_effect/splicebert/native_csp033/pipeline/score_native.py" --subset "$sub" --shard 0 --n-shards 1 \
       --refined "$REF" --model-dir "$SB/csp033.gtex_native_opensplice/models" \
       --base-model "$SB/csp033.gtex_native_opensplice/models/SpliceBERT.1024nt" --out-dir "$OUT"
     OUT="$X/rescore_gnao1/splicebert_lncrna/$tab/$sub"
-    "$PY" "$X/vendor/splicebert_csp040/pipeline/score_native.py" --table opensplice --subset "$sub" \
+    "$PY" "$CODE_DIR/variant_effect/splicebert/native_csp040/pipeline/score_native.py" --table opensplice --subset "$sub" \
       --shard 0 --n-shards 1 --member-pattern 'csp040.{y}.pt' --out-prefix splicebert.mlm-mrna-lncrna-ft \
       --adapter-pattern 'runs/seed{y}/best.pt' --refined "$REF" \
       --model-dir "$SB/csp040.mlm-mrna-lncrna-ft/models" \
```

## `variant_effect/rescore/csp052/rescore_gnao1/run_pangolin.sh`

code from this repository: the bundled official scorer (was the $X/vendor/ copy), PYTHONPATH = CODE_DIR (was tsplice + seedat + Pangolin); --pangolin-dir = $PANGOLIN_ROOT (required)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/figures_exact/rescore_gnao1/run_pangolin.sh
+++ variant_effect/rescore/csp052/rescore_gnao1/run_pangolin.sh
@@ -1,5 +1,6 @@
 #!/usr/bin/env bash
-# csp052: re-score GNAO1_e2 with the official Pangolin-v2 scorer (tsplice, vendored verbatim),
+# csp052: re-score GNAO1_e2 with the official Pangolin-v2 scorer (tsplice's; release copy:
+# variant_effect/pangolin_base/score_opensplice_pangolin_official.py, Pangolin from $PANGOLIN_ROOT),
 # replaying the logged deletion CLI (--window 1024 --batch-size 128 --check) on prepped subsets:
 #   gnao1_e2.fixed.deletions  the new rows (exon_end/donor_site = the fixed donor)
 #   control_BRCA2_e5.deletions reproduction check vs the stored deletion bundle
@@ -7,15 +8,17 @@
 set -euo pipefail
 START=$SECONDS
 X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
+CODE_DIR="${CODE_DIR:-$(cd "$X/../../.." && pwd)}"  # release copy: this repository (scorer, loris_core)
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
-export PYTHONPATH="$HOME/Documents/tsplice:$HOME/Documents/seedat:$HOME/Documents/splice-model/tools/Pangolin"
+PANGOLIN_ROOT="${PANGOLIN_ROOT:?set PANGOLIN_ROOT=<Pangolin repository checkout>}"
+export PYTHONPATH="$CODE_DIR"
 LOG="$X/rescore_gnao1/logs/run_pangolin.$(date +%Y%m%d_%H%M%S).log"
 exec > >(tee -a "$LOG") 2>&1
 echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD CLI: $0 $*"
 for t in gnao1_e2.fixed.deletions control_BRCA2_e5.deletions gnao1_e2.fixed.snv gnao1_e2.old.snv; do
-  "$PY" "$X/vendor/score_opensplice_pangolin_official.py" --prepped "$X/inputs/pangolin_prepped.$t.tsv" \
+  "$PY" "$CODE_DIR/variant_effect/pangolin_base/score_opensplice_pangolin_official.py" --prepped "$X/inputs/pangolin_prepped.$t.tsv" \
     --genome "$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5" \
-    --pangolin-dir "$HOME/Documents/splice-model/tools/Pangolin" --check --num-shards 1 --shard 0 \
+    --pangolin-dir "$PANGOLIN_ROOT" --check --num-shards 1 --shard 0 \
     --window 1024 --batch-size 128 --out "$X/rescore_gnao1/pangolin_base/$t.tsv"
 done
 echo "[$(date '+%F %T')] done; elapsed $((SECONDS - START)) s"
```

## `variant_effect/fas_csp059/csp059.sbatch`

code from this repository: CODE_DIR (script path from Slurm), PYTHONPATH = CODE_DIR, repo-relative script resolved against CODE_DIR; TASKS default = the repository table; PANGOLIN_ROOT note

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/csp059.sbatch
+++ variant_effect/fas_csp059/csp059.sbatch
@@ -7,6 +7,7 @@
 # Submit from this folder on randi, <= 4 GPUs in total (wave 0 = tasks 0-3, wave 1 = 4-26,
 # wave 2 = 27-29, FAS arms outside the FT pairs: sbatch --qos=priority --array=27-29%3 csp059.sbatch):
 #   sbatch --array=0-3%4 csp059.sbatch
+# Release copy: the Pangolin tasks need PANGOLIN_ROOT (a Pangolin checkout) in the submit env.
 #
 #SBATCH --job-name=csp059
 #SBATCH --partition=gpuq
@@ -20,15 +21,19 @@
 #SBATCH --output=logs/slurm-%x-%A_%a.out
 set -euo pipefail
 START=$SECONDS
+# release copy: code = this repository, two levels above this script (sbatch runs a spool copy,
+# so its path comes from Slurm); C (analysis repo) stays the cwd
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
 C=$HOME/Documents/cisplice/cisplice
-HERE=$HOME/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact
-TASKS=${TASKS:-$HERE/tasks.tsv}
+TASKS=${TASKS:-$CODE_DIR/variant_effect/fas_csp059/tasks.tsv}
 ID=${SLURM_ARRAY_TASK_ID:?array task id}
 declare -A PY=([torch]=$HOME/opt/miniforge3.202511/envs/torch/bin/python
                [alphagenome]=$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python
                [splicetransformer]=$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python)
 export ALPHAGENOME_WEIGHTS=/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors
-export PYTHONPATH=$C OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
+export PYTHONPATH=$CODE_DIR OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
 echo "date=$(date -Is) host=$(hostname) cwd=$PWD slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID tasks=$TASKS"
 nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
 
@@ -36,6 +41,7 @@
 while IFS=$'\t' read -r TASK WAVE SET GROUP ENV NEXP OUTS SCRIPT ARGS; do
   [[ $TASK == "$ID" ]] || continue
   n=$((n + 1))
+  [[ $SCRIPT == /* ]] || SCRIPT="$CODE_DIR/$SCRIPT"   # release copy: repo-relative script
   IFS=',' read -r -a OUTA <<< "$OUTS"
   have=0; for o in "${OUTA[@]}"; do [[ -s $o ]] && have=$((have + 1)); done
   if (( have == ${#OUTA[@]} )); then echo "skip $SET/$GROUP: all $have outputs exist"; continue; fi
```

## `variant_effect/fas_csp059/build_tasks.py`

script column -> the repository copies, repo-relative; the W == script-folder assert dropped (W stays the run folder)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/build_tasks.py
+++ variant_effect/fas_csp059/build_tasks.py
@@ -5,6 +5,8 @@
 (``csp059.sbatch``). Every call reads the exact site only (user 2026-11-20). Columns: task,
 wave, set, group, env, n_expected (rows of each output), outs (comma list; a call whose
 outputs all exist is skipped, a partial set is refused), script, args (``shlex.join``).
+Release copy: ``script`` = the repository copy, repo-relative (``csp059.sbatch`` resolves it
+against the repository root); ``W`` is only the run folder (inputs, outputs, logs).
 
 * wave 0 = pilots + gates (``scores/<set>/pilot/preds/``): Pangolin base on <= 2,000 rows of
   every set it re-scores, SpliceBERT native on the scorer's 2,000-row gate slice (seed 0) of
@@ -45,7 +47,6 @@
 HOME = Path(os.path.expanduser("~"))
 #: csp059 run folder, $HOME-relative (not resolve(): lab0 ~/Documents -> /data1, randi's differs)
 W = HOME / "Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact"
-assert W.resolve() == Path(__file__).resolve().parent, W
 C = HOME / "Documents/cisplice/cisplice"                   # analysis repo root
 AN = C / "analysis"
 F = AN / "spliceai-pangolin_FT"
@@ -55,9 +56,10 @@
 G38 = HOME / "db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
 G37 = HOME / "db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 
-PANGOLIN_PY = W / "score_pangolin_refalt.py"
-NATIVE_PY = W / "score_splicebert_native_refalt.py"
-INS_PY = MF / "fig2_mfass_vexseq_mapsy/score_mpra_insertions.py"
+#: release copy: the scorers, repo-relative (were W / ... and MF / fig2_mfass_vexseq_mapsy / ...)
+PANGOLIN_PY = Path("variant_effect/fas_csp059/score_pangolin_refalt.py")
+NATIVE_PY = Path("variant_effect/fas_csp059/score_splicebert_native_refalt.py")
+INS_PY = Path("variant_effect/scorer/score_mpra_insertions.py")
 
 #: set -> (table, genome, key, pos, snv-filter-col, subset) in the lab scorers' terms
 SETS: dict[str, tuple[Path, Path, str, str, str, str]] = {
```

## `variant_effect/fas_csp059/tasks.tsv`

script column -> the repository copies, repo-relative (rebuilt with the patched build_tasks.py; column map below); every other column unchanged

Column `script` only (59 rows; the sbatch resolves the new value against the repository root); every other byte is the source's, so applying this map to the source reproduces the copy (a full diff would repeat every row):

```text
 19  /home/kenchen/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py
     -> variant_effect/scorer/score_mpra_insertions.py
 22  /home/kenchen/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/score_pangolin_refalt.py
     -> variant_effect/fas_csp059/score_pangolin_refalt.py
 18  /home/kenchen/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/score_splicebert_native_refalt.py
     -> variant_effect/fas_csp059/score_splicebert_native_refalt.py
```

## `variant_effect/fas_csp059/make_fas_input.py`

make_inputs imported from this folder (copy) instead of ../../extended_fig_del1v3_fas

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/make_fas_input.py
+++ variant_effect/fas_csp059/make_fas_input.py
@@ -27,7 +27,7 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-sys.path.insert(0, str(HERE.parents[1] / "extended_fig_del1v3_fas"))
+sys.path.insert(0, str(HERE))  # release copy: make_inputs.py copied here (was ../../extended_fig_del1v3_fas)
 from make_inputs import ACCEPTOR, CHROM, COLS, DONOR, FAS_TABLE, fas_deletions  # noqa: E402
 
 LOGGER = logging.getLogger("make_fas_input")
```

## `variant_effect/fas_csp059/score_pangolin_refalt.py`

import path: SITE_PROBS and score_mpra_insertions.py -> bundled copies; dead ANALYSIS / FIGURES constants removed; --pangolin-root default $PANGOLIN_ROOT (was ~/Documents/splice-model/tools/Pangolin), required

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/score_pangolin_refalt.py
+++ variant_effect/fas_csp059/score_pangolin_refalt.py
@@ -39,9 +39,10 @@
 import torch
 from torch.utils.data import DataLoader
 
-ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice/analysis"))
-FIGURES = Path(__file__).resolve().parents[2]
-SITE_PROBS = ANALYSIS / "mapsy_benchmark/pangolin_matched/scripts/score_site_probs.py"
+#: release copy: bundled variant_effect/pangolin_base/... and scorer/ (was under the analysis /
+#: manuscript repos)
+SITE_PROBS = (Path(__file__).resolve().parents[1]
+              / "pangolin_base/mapsy_pangolin_matched/scripts/score_site_probs.py")
 LOGGER = logging.getLogger("score_pangolin_refalt")
 #: output columns after the key (exact-site reads)
 READS = [f"{s}_{a}" for s in ("donor", "acceptor") for a in ("ref", "alt")]
@@ -90,7 +91,7 @@
     torch.backends.cudnn.benchmark = device == "cuda"
     torch.backends.cuda.matmul.allow_tf32 = args.precision == "tf32"
     torch.backends.cudnn.allow_tf32 = args.precision == "tf32"
-    smv = import_file("score_mpra_insertions", FIGURES / "fig2_mfass_vexseq_mapsy"
+    smv = import_file("score_mpra_insertions", Path(__file__).resolve().parents[1] / "scorer"
                       / "score_mpra_insertions.py").import_scorer("loris_core")
     ssp = import_file("score_site_probs", SITE_PROBS)
     members, names = ssp.load_pangolin(args.pangolin_root, "v2", args.prefix, device)
@@ -174,8 +175,9 @@
     p.add_argument("--snv-filter-col", default="mut_type",
                    help="column with 'sub' for SNVs ('' = no filter)")
     p.add_argument("--subset", choices=["all", "snv", "indel"], default="all")
-    p.add_argument("--pangolin-root", default="~/Documents/splice-model/tools/Pangolin",
-                   help="Pangolin repo root (pangolin/model.py, pangolin/models/)")
+    p.add_argument("--pangolin-root", default=os.environ.get("PANGOLIN_ROOT"),  # release copy
+                   help="Pangolin repo root (pangolin/model.py, pangolin/models/); "
+                        "default $PANGOLIN_ROOT")
     p.add_argument("--prefix", default="pangolin.base", help="net-name prefix")
     p.add_argument("--window", type=int, default=5000, help="output window W (lab default)")
     p.add_argument("--precision", choices=["fp32", "tf32", "fp16"], default="fp32")
@@ -186,7 +188,10 @@
     p.add_argument("--num-shards", type=int, default=1)
     p.add_argument("--shard-index", type=int, default=0)
     p.add_argument("--device", default="cuda")
-    return p.parse_args()
+    args = p.parse_args()
+    if not args.pangolin_root:  # release copy: no private default
+        p.error("--pangolin-root (or $PANGOLIN_ROOT): a Pangolin repository checkout is required")
+    return args
 
 
 def main() -> None:
```

## `variant_effect/fas_csp059/score_splicebert_native_refalt.py`

import path: SCORER -> bundled splicebert/native_csp040/pipeline/score_native.py; usage line: PYTHONPATH = this repository's root

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/score_splicebert_native_refalt.py
+++ variant_effect/fas_csp059/score_splicebert_native_refalt.py
@@ -16,7 +16,7 @@
 parses the scorer's own CLI (``score_native.parse_args``) and logs to
 ``<out-dir>/../logs/``.
 
-Usage (randi, ``PYTHONPATH`` = the analysis repo)::
+Usage (randi, ``PYTHONPATH`` = this repository's root, for ``import loris_core``)::
 
     python score_splicebert_native_refalt.py --table opensplice --subset snv --shard 0 \\
         --n-shards 2 --refined <csp052 table> --member-pattern SpliceBERT.SpliceAI-GTEx.{y}.pt \\
@@ -38,9 +38,8 @@
 import numpy as np
 import torch
 
-SCORER = Path(os.path.expanduser(
-    "~/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/"
-    "score_native.py"))
+SCORER = (Path(__file__).resolve().parents[1]  # release copy: bundled csp040 native scorer
+          / "splicebert/native_csp040/pipeline/score_native.py")
 LOGGER = logging.getLogger("score_splicebert_native_refalt")
 
 
```

## `variant_effect/controls/joint_training/score_arms.sh`

csp055 mRNA-FT arm dropped (not in v10): spliceai.mrna.m1-5 members, checkpoints and ensemble removed; jointbase ensemble over all 5 outputs; code from this repository: CODE_DIR, SCORE_PY / ENS_PY = variant_effect/scorer/, PYTHONPATH = CODE_DIR

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms/score_arms.sh
+++ variant_effect/controls/joint_training/score_arms.sh
@@ -1,8 +1,9 @@
 #!/usr/bin/env bash
-# csp055: GPU scoring of the two SpliceAI arms that lack exact-site scores:
-#   spliceai.mrna   SpliceAI(mRNA-FT), spliceai.ss-class.FT/mrna/m1..5/best.pt
+# csp055: GPU scoring of the SpliceAI arm that lacks exact-site scores:
 #   jointbase       joint training (mRNA+lncRNA), the 5 gmean-selected seeds of
 #                   extended_fig_joint_base/score_all.sh (dev/cisplice-bases/runs/joint-base.s*)
+# (release copy: the csp055 mRNA-FT arm spliceai.mrna.m1-5 is dropped, not in the manuscript;
+#  its matched successor is ../matched_ft/, csp060)
 # SpliceAI base + LORIS already have them (csp049/csp052 exact.csp052). FAS: csp059 wave 2
 # (supp_logit_scale/csp059.refalt_exact, exact site; 2026-11-20). The former ``fas`` job (±50-nt
 # max-Δ tracks via score_fas_arms.py) is retired: archived/pm50_readout/.
@@ -11,7 +12,7 @@
 #   opensplice_snv   OpenSplice SNVs, exact site (--site-halfwidth 0)
 #   opensplice_del   OpenSplice 1/3/6/21 nt deletions, exact site
 #                    Both replay csp052's SpliceAI shard CLI (score_mpra_variants.py, the
-#                    GNAO1_e2-fixed refined table, --site-halfwidth 0), all 10 members in one pass
+#                    GNAO1_e2-fixed refined table, --site-halfwidth 0), all 5 members in one pass
 #                    -> data/scores/opensplice_exact/<sub>/preds/<member>.tsv + <arm>.ens.tsv
 #
 # Usage (lab0 GPU, torch env):
@@ -23,21 +24,21 @@
 set -euo pipefail
 
 HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
-C="$HOME/Documents/cisplice/cisplice"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
+C="$HOME/Documents/cisplice/cisplice"  # analysis repo (data: tables, checkpoints)
 F="$C/analysis/spliceai-pangolin_FT"
 W="$F/csp049.exact_site_readout"
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
-SCORE_PY="$F/pipeline/score_mpra_variants.py"
-ENS_PY="$F/pipeline/ensemble_predictions.py"
+SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
+ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
 G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
 OS_REFINED="$W/inputs/opensplice.refined.GRCh38.csp052.tsv"  # csp052: GNAO1_e2 donor fixed
 BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
 JOBS=("$@"); [[ ${#JOBS[@]} -gt 0 ]] || JOBS=(opensplice_snv opensplice_del)
 
-# members: spliceai.mrna.m1-5 + joint-base.<seed>.<epoch> (score_all.sh names)
+# members: joint-base.<seed>.<epoch> (score_all.sh names)
 BASES="$C/dev/cisplice-bases/runs"
 NAMES=(); CKPTS=()
-for m in 1 2 3 4 5; do NAMES+=(spliceai.mrna.m$m); CKPTS+=("$F/spliceai.ss-class.FT/mrna/m$m/best.pt"); done
 NAMES+=(joint-base.s0.ep09 joint-base.s1.ep07 joint-base.s2.ep11 joint-base.s3.ep07
         joint-base.s4.ep11)
 CKPTS+=("$BASES/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt"
@@ -54,7 +55,7 @@
 echo "cmd=$0 $* | JOBS=[${JOBS[*]}] LIMIT=${LIMIT:-all} BATCH=$BATCH WORKERS=$WORKERS"
 "$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
 md5sum "$SCORE_PY" "$OS_REFINED" "${CKPTS[@]}"
-export PYTHONPATH="$C${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
+export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
 
 for job in "${JOBS[@]}"; do
   t0=$SECONDS; echo; echo "### $job  $(date '+%F %T')"
@@ -69,9 +70,7 @@
         --subset "$sub" --site-halfwidth 0 --batch-size "$BATCH" --num-workers "$WORKERS" \
         ${LIMIT:+--limit "$LIMIT"} > "$OUT/logs/score.$TS.log" 2>&1
       grep -h "provenance" "$OUT/logs/score.$TS.log"
-      "$PY" "$ENS_PY" --in-tsv "$OUT"/preds/spliceai.mrna.m{1,2,3,4,5}.tsv \
-        --out-tsv "$OUT/preds/spliceai.mrna.ens.tsv" --key-col variant_id
-      "$PY" "$ENS_PY" --in-tsv "${O[@]:5:5}" --out-tsv "$OUT/preds/jointbase.ens.tsv" \
+      "$PY" "$ENS_PY" --in-tsv "${O[@]}" --out-tsv "$OUT/preds/jointbase.ens.tsv" \
         --key-col variant_id ;;
     *) echo "unknown job: $job" >&2; exit 2 ;;
   esac
```

## `variant_effect/controls/joint_training/score_arms_small.sh`

csp055 mRNA-FT arm dropped (not in v10): spliceai.mrna.m1-5 members, the skill scorer (vexseq_snv: joint-base via the default score_mpra_variants.py, as before) and the mRNA-FT ensemble removed; code from this repository: CODE_DIR, SCORE_PY / ENS_PY / INS_PY = variant_effect/scorer/, PYTHONPATH = CODE_DIR

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms/score_arms_small.sh
+++ variant_effect/controls/joint_training/score_arms_small.sh
@@ -1,19 +1,20 @@
 #!/usr/bin/env bash
-# csp055 Stage 2: exact-site (--site-halfwidth 0) scores of SpliceAI(mRNA-FT) + joint training on
+# csp055 Stage 2: exact-site (--site-halfwidth 0) scores of joint training on
 # the small MPRA sets, the csp049/csp052 small-set replay (csp049.exact_site_readout/run_score.sh
 # ARGS, copied from the stored runs' CLI lines). Members and checkpoints = score_arms.sh's.
+# (release copy: the csp055 mRNA-FT arm spliceai.mrna.m1-5 and its frozen-release skill scorer
+#  for the Vex-seq SNVs are dropped, not in the manuscript)
 #
 # Datasets (default: all, in this order):
 #   mfass        27,733 MFASS SNVs, GRCh38 (eval_mfass)
 #   mfass_g37    csp043 full set: the 91 GRCh38-excluded SNVs + 50 controls, GRCh37
-#   vexseq_snv   1,971 Vex-seq SNVs / MNVs; mRNA-FT through the frozen-release skill scorer
-#                (handles spliceai.mrna.m1-5, as the stored raw_csp001 files), joint-base through
-#                score_mpra_variants.py (as extended_fig_joint_base/score_all.sh)
+#   vexseq_snv   1,971 Vex-seq SNVs / MNVs; joint-base through score_mpra_variants.py
+#                (as extended_fig_joint_base/score_all.sh)
 #   vexseq_del   75 Vex-seq deletions (eval_vexseq_del)
 #   vexseq_g2    csp043 full set: 50 SNVs + 75 deletions + 9 insertions + 1 twin (insertion path)
 #   mapsy        5,698 MaPSy (CAGI5) rows, GRCh37
-# Out: data/scores/small_exact/<dataset>/preds/<member>.tsv + spliceai.mrna.ens.tsv /
-#      jointbase.ens.tsv; logs in .../logs/ + data/scores/logs/score_arms_small.<ts>.log
+# Out: data/scores/small_exact/<dataset>/preds/<member>.tsv + jointbase.ens.tsv;
+#      logs in .../logs/ + data/scores/logs/score_arms_small.<ts>.log
 #
 # Usage (lab0 GPU, torch env):  bash score_arms_small.sh [dataset ...]
 #
@@ -21,23 +22,21 @@
 set -euo pipefail
 
 HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
-C="$HOME/Documents/cisplice/cisplice"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
+C="$HOME/Documents/cisplice/cisplice"  # analysis repo (data: tables, checkpoints)
 F="$C/analysis/spliceai-pangolin_FT"
 DATA="$HOME/Documents/cisplice/cisplice-data/data"
 FIG="$HERE/../fig2_mfass_vexseq_mapsy"
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
-SCORE_PY="$F/pipeline/score_mpra_variants.py"
-ENS_PY="$F/pipeline/ensemble_predictions.py"
-INS_PY="$FIG/score_mpra_insertions.py"
-SKILL_PY="$C/.claude/skills/cisplice_spliceai_series/scripts/score_variants.py"
+SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
+ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
+INS_PY="$CODE_DIR/variant_effect/scorer/score_mpra_insertions.py"
 G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
 G37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
 DSETS=("$@"); [[ ${#DSETS[@]} -gt 0 ]] || DSETS=(mfass mfass_g37 vexseq_snv vexseq_del vexseq_g2 mapsy)
 
 BASES="$C/dev/cisplice-bases/runs"
-MRNA=(); MRNA_CK=()
-for m in 1 2 3 4 5; do MRNA+=(spliceai.mrna.m$m); MRNA_CK+=("$F/spliceai.ss-class.FT/mrna/m$m/best.pt"); done
 JOINT=(joint-base.s0.ep09 joint-base.s1.ep07 joint-base.s2.ep11 joint-base.s3.ep07 joint-base.s4.ep11)
 JOINT_CK=("$BASES/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt"
           "$BASES/joint-base.s1/joint-base.s1.07.0.9076-0.6857.pt"
@@ -52,8 +51,8 @@
 echo "date=$(date -Is) host=$(hostname) cwd=$PWD here=$HERE"
 echo "cmd=$0 $* | DSETS=[${DSETS[*]}] BATCH=$BATCH WORKERS=$WORKERS"
 "$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
-md5sum "$SCORE_PY" "$INS_PY" "$SKILL_PY" "${MRNA_CK[@]}" "${JOINT_CK[@]}"
-export PYTHONPATH="$C${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
+md5sum "$SCORE_PY" "$INS_PY" "${JOINT_CK[@]}"
+export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
 
 for ds in "${DSETS[@]}"; do
   t0=$SECONDS; echo; echo "### $ds  $(date '+%F %T')"
@@ -63,7 +62,7 @@
                               --genome-h5 "$G38" --key-col id --pos-col pos_hg38 --snv-filter-col "") ;;
     mfass_g37)  KEY=id; ARGS=(--refined "$FIG/data/scores/full_set/inputs/mfass.grch37.tsv"
                               --genome-h5 "$G37" --key-col id --pos-col pos_hg19 --snv-filter-col "") ;;
-    vexseq_snv) SCORER=skill; KEY=variant_key
+    vexseq_snv) KEY=variant_key
                 ARGS=(--refined "$F/performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv"
                       --genome-h5 "$G38" --key-col variant_key --pos-col pos_hg38 --snv-filter-col "") ;;
     vexseq_del) KEY=ID; ARGS=(--refined "$F/mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv"
@@ -77,26 +76,18 @@
   esac
   OUT="$HERE/data/scores/small_exact/$ds"; mkdir -p "$OUT/preds" "$OUT/logs"
   outs() { local n; for n in "$@"; do echo "$OUT/preds/$n.tsv"; done; }
-  mapfile -t O_MRNA < <(outs "${MRNA[@]}"); mapfile -t O_JOINT < <(outs "${JOINT[@]}")
+  mapfile -t O_JOINT < <(outs "${JOINT[@]}")
   HW=(--site-halfwidth 0 --batch-size "$BATCH" --num-workers "$WORKERS")
   case "$SCORER" in
-    mpra) "$PY" "$SCORE_PY" --ckpt "${MRNA_CK[@]}" "${JOINT_CK[@]}" --out-tsv "${O_MRNA[@]}" \
+    mpra) "$PY" "$SCORE_PY" --ckpt "${JOINT_CK[@]}" --out-tsv \
             "${O_JOINT[@]}" "${ARGS[@]}" "${HW[@]}" > "$OUT/logs/score.$TS.log" 2>&1 ;;
-    ins)  "$PY" "$INS_PY" --scorer loris_core --ckpt "${MRNA_CK[@]}" "${JOINT_CK[@]}" \
-            --out-tsv "${O_MRNA[@]}" "${O_JOINT[@]}" "${ARGS[@]}" "${HW[@]}" \
+    ins)  "$PY" "$INS_PY" --scorer loris_core --ckpt "${JOINT_CK[@]}" \
+            --out-tsv "${O_JOINT[@]}" "${ARGS[@]}" "${HW[@]}" \
             > "$OUT/logs/score.$TS.log" 2>&1 ;;
-    skill)  # mRNA-FT: one skill handle per member; joint-base: the shared scorer
-      for i in "${!MRNA[@]}"; do
-        "$PY" "$SKILL_PY" --handle "${MRNA[$i]}" --out-tsv "${O_MRNA[$i]}" "${ARGS[@]}" "${HW[@]}" \
-          --device cuda > "$OUT/logs/score.${MRNA[$i]}.$TS.log" 2>&1
-      done
-      "$PY" "$SCORE_PY" --ckpt "${JOINT_CK[@]}" --out-tsv "${O_JOINT[@]}" "${ARGS[@]}" "${HW[@]}" \
-        > "$OUT/logs/score.$TS.log" 2>&1 ;;
   esac
   grep -h "provenance" "$OUT"/logs/score.*$TS.log || true
-  "$PY" "$ENS_PY" --in-tsv "${O_MRNA[@]}" --out-tsv "$OUT/preds/spliceai.mrna.ens.tsv" --key-col "$KEY"
   "$PY" "$ENS_PY" --in-tsv "${O_JOINT[@]}" --out-tsv "$OUT/preds/jointbase.ens.tsv" --key-col "$KEY"
-  wc -l "$OUT/preds/spliceai.mrna.ens.tsv" "$OUT/preds/jointbase.ens.tsv"
+  wc -l "$OUT/preds/jointbase.ens.tsv"
   echo "    [$ds] done in $((SECONDS - t0))s"
 done
 echo "=== DONE csp055 score_arms_small elapsed=$((SECONDS - START))s ==="
```

## `variant_effect/controls/matched_ft/run_mpra_eval.sh`

code from this repository: CODE_DIR, models.sh = finetune/control_matched_ft/rigorous_test/models.sh, SCORE_PY / ENS_PY = variant_effect/scorer/, EVAL_PY = evaluate_mpra.py (copy here); RDIR / FT_DIR / MFASS table under WORK_DIR (analysis repo)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/run_mpra_eval.sh
+++ variant_effect/controls/matched_ft/run_mpra_eval.sh
@@ -22,15 +22,16 @@
 START=$SECONDS
 
 DS="${1:?usage: run_mpra_eval.sh <opensplice_snv|opensplice_del|mfass> [family...]}"; shift
-RDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-source "$RDIR/pipeline/models.sh"
-CODE_DIR="$(cd "$VDIR/../../.." && pwd)"
-FT_DIR="$CODE_DIR/analysis/spliceai-pangolin_FT"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # release copy: this repository (code)
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
+RDIR="${RDIR:-$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test}"
+source "$CODE_DIR/finetune/control_matched_ft/rigorous_test/models.sh"
+FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
 TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
 BASE_PY="${BASE_PY:-$HOME/opt/miniforge3/bin/python}"
-SCORE_PY="$FT_DIR/pipeline/score_mpra_variants.py"
-ENS_PY="$FT_DIR/pipeline/ensemble_predictions.py"
-EVAL_PY="$CODE_DIR/.claude/skills/cisplice_evaluate_variant_effects_mpra/scripts/evaluate_mpra.py"
+SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
+ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
+EVAL_PY="$CODE_DIR/variant_effect/controls/matched_ft/evaluate_mpra.py"  # copy of the skill's script
 G38="${G38:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}"
 OS_REFINED="$FT_DIR/csp049.exact_site_readout/inputs/opensplice.refined.GRCh38.csp052.tsv"
 BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
@@ -41,7 +42,7 @@
     SUB=snv; [[ "$DS" == opensplice_del ]] && SUB=indel
     SCORE_ARGS=(--key-col variant_id --pos-col position --snv-filter-col mut_type --subset "$SUB") ;;
   mfass)
-    KEY=id; REFINED="$CODE_DIR/data/benchmark-MPRA/mfass.refined.GRCh38.tsv"; EVAL_DS=mfass
+    KEY=id; REFINED="$WORK_DIR/data/benchmark-MPRA/mfass.refined.GRCh38.tsv"; EVAL_DS=mfass
     EVAL_ARGS=(--pos-label-col strong_lof); BATCH="${BATCH_MFASS:-16}"
     SCORE_ARGS=(--key-col id --pos-col pos_hg38 --snv-filter-col "") ;;
   *) echo "unknown dataset: $DS" >&2; exit 2 ;;
```

## `variant_effect/controls/matched_ft/eval_gpu.sbatch`

code from this repository: CODE_DIR (script path from Slurm), run_mpra_eval.sh copy (RDIR / WORK_DIR passed on); RDIR under WORK_DIR (analysis repo)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/eval_gpu.sbatch
+++ variant_effect/controls/matched_ft/eval_gpu.sbatch
@@ -29,8 +29,13 @@
 set -euo pipefail
 START=$SECONDS
 
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
-RDIR="$CODE_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test"
+# release copy: code = this repository, three levels above this script (sbatch runs a spool copy,
+# so its path comes from Slurm); the run folder RDIR stays in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
+RDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test"
 TASKS="${TASKS:?set TASKS=<task file>}"
 TID="${SLURM_ARRAY_TASK_ID:-0}"
 LINE="$(sed -n "$((TID + 1))p" "$TASKS")"
@@ -62,7 +67,7 @@
     export G38="$LOCAL/csp060.GRCh38.genome.fa.h5"
     cp "$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5" "$G38"
     echo "staged G38=$G38"; df -h "$LOCAL" | tail -1
-    bash "$RDIR/pipeline/run_mpra_eval.sh" "${TOK[@]:1}"
+    RDIR="$RDIR" WORK_DIR="$WORK_DIR" bash "$CODE_DIR/variant_effect/controls/matched_ft/run_mpra_eval.sh" "${TOK[@]:1}"
     ;;
   *) echo "unknown task kind: ${TOK[0]}" >&2; exit 2 ;;
 esac
```

## `variant_effect/controls/matched_ft/make_eval_tasks.sh`

models.sh = finetune/control_matched_ft/rigorous_test/models.sh (CODE_DIR); RDIR under WORK_DIR (analysis repo)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/make_eval_tasks.sh
+++ variant_effect/controls/matched_ft/make_eval_tasks.sh
@@ -5,8 +5,10 @@
 #
 # Author: Ken Chen (chenkenbio@gmail.com)
 set -euo pipefail
-RDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-source "$RDIR/pipeline/models.sh"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # release copy: this repository (code)
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
+RDIR="${RDIR:-$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test}"
+source "$CODE_DIR/finetune/control_matched_ft/rigorous_test/models.sh"
 mkdir -p "$RDIR/tasks"
 for ds in opensplice_del opensplice_snv mfass; do echo "mpra $ds ${FAMILIES[*]}"; done \
   > "$RDIR/tasks/eval_tasks.gpu.tsv"
```

## `variant_effect/controls/matched_ft/score_small.sh`

code from this repository: CODE_DIR, models.sh copy, SCORE_PY / ENS_PY / INS_PY = variant_effect/scorer/; RDIR / FT_DIR under WORK_DIR (analysis repo)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/score_small.sh
+++ variant_effect/controls/matched_ft/score_small.sh
@@ -26,18 +26,19 @@
 set -euo pipefail
 START=$SECONDS
 
-RDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-source "$RDIR/pipeline/models.sh"
-CODE_DIR="$(cd "$VDIR/../../.." && pwd)"
-FT_DIR="$CODE_DIR/analysis/spliceai-pangolin_FT"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # release copy: this repository (code)
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
+RDIR="${RDIR:-$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test}"
+source "$CODE_DIR/finetune/control_matched_ft/rigorous_test/models.sh"
+FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
 TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
 DATA="$HOME/Documents/cisplice/cisplice-data/data"
 MS="$HOME/Documents/cisplice/cisplice-manuscript/figures"
 FIG="$MS/fig2_mfass_vexseq_mapsy"
 FAS_IN="$MS/supp_logit_scale/csp059.refalt_exact/inputs/fas.refined.GRCh38.tsv"
-SCORE_PY="$FT_DIR/pipeline/score_mpra_variants.py"
-ENS_PY="$FT_DIR/pipeline/ensemble_predictions.py"
-INS_PY="$FIG/score_mpra_insertions.py"
+SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
+ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
+INS_PY="$CODE_DIR/variant_effect/scorer/score_mpra_insertions.py"
 G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
 G37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
```

## `variant_effect/controls/matched_ft/compute_rigorous.py`

compute_*_arms imported from this folder (was the manuscript's extended_fig_training_arms); the panel_bias_bars_arms.load bar values inlined (BIAS_BARS_LOG2RF)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/compute_rigorous.py
+++ variant_effect/controls/matched_ft/compute_rigorous.py
@@ -24,6 +24,8 @@
 
 Each metric part imports the manuscript's own ``extended_fig_training_arms/compute_*_arms.py``
 (and the Fig. 2 modules under them) read-only and only registers the novel models in memory.
+Release copy: the ``compute_*_arms.py`` copies in this folder (over ``variant_effect/metrics``
+and ``deletion_bias``); the manuscript bars are inlined (``BIAS_BARS_LOG2RF``).
 Gates (the part fails before writing):
 
 * comparators equal the manuscript tables exactly (TOL 0): ``extended_fig_training_arms/data/
@@ -59,10 +61,11 @@
 import numpy as np
 import polars as pl
 
+HERE = Path(__file__).resolve().parent  # release copy: compute_*_arms.py are in this folder
 RDIR = Path(__file__).resolve().parents[1]
 VDIR = RDIR.parent
 MS = Path(os.path.expanduser("~/Documents/cisplice/cisplice-manuscript/figures"))
-TA = MS / "extended_fig_training_arms"
+TA = MS / "extended_fig_training_arms"  # the gate tables (data)
 CSH019_RF = Path(os.path.expanduser(
     "~/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/"
     "csh019.stopfree_plain_p3nt_exact/m3.spliceai_series/metrics/rf_ratio.tsv"))
@@ -86,6 +89,11 @@
 TOL = 0.0
 SHUFFLE_TOL = 1e-3
 CSH019_BASE_M1_R = 1.555970221678368
+#: release copy: the manuscript's log2(R_PD/PP) bars, inlined instead of importing the panel
+#: script: ``extended_fig_training_arms/panel_bias_bars_arms.load("exonbody")["bars"]``, metric
+#: ``log2RF_ge4`` (= its dump ``data/bias_bars_arms.exact/bars.csv``), in its model order
+BIAS_BARS_LOG2RF = {"spliceai": 0.6378144501389906, "mrnaft": 0.6264190952089941,
+                    "joint": 0.41700129618089643, "loris": 0.08926537636066488}
 
 
 def novel_models(dry: bool) -> list[str]:
@@ -123,7 +131,7 @@
 
 def part_opensplice(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
     """OpenSplice ρ_all: ``compute_opensplice_arms`` (pooled panel) + the novel caches."""
-    sys.path.insert(0, str(TA))
+    sys.path.insert(0, str(HERE))
     import compute_opensplice_arms as coa  # noqa: E402  (read-only)
 
     cperf, exact_inputs = coa.cperf, coa.exact_inputs
@@ -160,7 +168,7 @@
 
 def part_small(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
     """MFASS AP, Vex-seq ρ_all, MaPSy AP: ``compute_small_arms`` + the novel member files."""
-    sys.path.insert(0, str(TA))
+    sys.path.insert(0, str(HERE))
     import compute_small_arms as csa  # noqa: E402  (read-only)
 
     cp, cm, cc = csa.cp, csa.cm, csa.cc
@@ -245,7 +253,7 @@
 
 def part_fas(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
     """FAS exon 6 ρ_all: ``compute_fas.load_arm`` on the csp059 files + the novel member files."""
-    sys.path.insert(0, str(TA))
+    sys.path.insert(0, str(HERE))
     import compute_fas_arms as cfa  # noqa: E402  (read-only)
 
     cf = cfa.cf
@@ -284,7 +292,7 @@
 
 def part_rdel(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
     """R_del: ``compute_rdel_arms.run_model`` on the exon-body (ties) set + the novel caches."""
-    sys.path.insert(0, str(TA))
+    sys.path.insert(0, str(HERE))
     import compute_rdel_arms as cra  # noqa: E402  (read-only)
 
     cdb, cperf, exact_inputs = cra.cdb, cra.cperf, cra.exact_inputs
@@ -317,15 +325,11 @@
 
 def part_shuffle(dry: bool) -> tuple[pl.DataFrame, list[dict]]:
     """log2(R_PD/PP): novel m1 rows of ``shuffle/metrics/rf_ratio.tsv`` + the manuscript bars."""
-    sys.path.insert(0, str(TA))
-    import panel_bias_bars_arms as pbba  # noqa: E402  (read-only; the manuscript bar values)
-
-    bars = pbba.load("exonbody")["bars"].filter(pl.col("metric") == "log2RF_ge4")
     key = {"spliceai": "spliceai.base.ens", "mrnaft": "spliceai.mrna.ens",
            "joint": "jointbase.ens", "loris": "spliceai.lncrna.ens"}
     rows = [{"model": key[k], "value": v, "R": 2.0 ** v, "source": "manuscript "
              "panel_bias_bars_arms.load (csh019 exact p3nt, m1 / single weights)"}
-            for k, v in bars.select("model", "value").iter_rows()]
+            for k, v in BIAS_BARS_LOG2RF.items()]
     stored = pl.read_csv(CSH019_RF, separator="\t").filter(
         (pl.col("site") == "both") & (pl.col("handle") == "spliceai.base.m1::spliceai.base.m1"))
     assert stored["R"].item() == CSH019_BASE_M1_R, stored
```

## `variant_effect/controls/matched_ft/compute_opensplice_arms.py`

code from variant_effect/metrics (compute_performance, exact_inputs); data paths unchanged

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms/compute_opensplice_arms.py
+++ variant_effect/controls/matched_ft/compute_opensplice_arms.py
@@ -38,9 +38,10 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FIGS = HERE.parent
-sys.path.insert(0, str(FIGS / "fig2_opensplice_performance"))
-sys.path.insert(0, str(FIGS))
+FIGS = HERE.parent  # data (the manuscript's figures folder)
+METRICS = Path(__file__).resolve().parents[2] / "metrics"  # release copy: code from variant_effect/metrics
+sys.path.insert(0, str(METRICS / "fig2_opensplice_performance"))
+sys.path.insert(0, str(METRICS))
 import compute_performance as cperf  # noqa: E402  (read-only)
 import exact_inputs  # noqa: E402  (read-only)
 
```

## `variant_effect/controls/matched_ft/compute_small_arms.py`

code from variant_effect/metrics/fig2_mfass_vexseq_mapsy; data paths unchanged

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms/compute_small_arms.py
+++ variant_effect/controls/matched_ft/compute_small_arms.py
@@ -50,8 +50,8 @@
 
 HERE = Path(__file__).resolve().parent
 FIGS = HERE.parent
-M = FIGS / "fig2_mfass_vexseq_mapsy"
-sys.path.insert(0, str(M))
+M = FIGS / "fig2_mfass_vexseq_mapsy"  # data (the manuscript's figure folder)
+sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "metrics" / "fig2_mfass_vexseq_mapsy"))  # release copy: code from variant_effect/metrics
 import compute_corr as cc  # noqa: E402  (read-only; imports compute_pr / compute_mapsy)
 import compute_mapsy as cm  # noqa: E402
 import compute_pr as cp  # noqa: E402
```

## `variant_effect/controls/matched_ft/compute_fas_arms.py`

code from variant_effect/metrics/fig2_fas_sub-ins-del; data paths unchanged

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms/compute_fas_arms.py
+++ variant_effect/controls/matched_ft/compute_fas_arms.py
@@ -30,8 +30,9 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FAS = HERE.parent / "fig2_fas_sub-ins-del"
-sys.path.insert(0, str(FAS))
+FAS = HERE.parent / "fig2_fas_sub-ins-del"  # data (the manuscript's figure folder)
+METRICS = Path(__file__).resolve().parents[2] / "metrics"  # release copy: code from variant_effect/metrics
+sys.path.insert(0, str(METRICS / "fig2_fas_sub-ins-del"))
 import compute_fas as cf  # noqa: E402  (read-only; puts FAS's style.py on the path)
 
 LOGGER = logging.getLogger("compute_fas_arms")
```

## `variant_effect/controls/matched_ft/compute_rdel_arms.py`

code from variant_effect/metrics and deletion_bias (compute_del1v3_bias); data paths unchanged

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms/compute_rdel_arms.py
+++ variant_effect/controls/matched_ft/compute_rdel_arms.py
@@ -42,10 +42,12 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FIGS = HERE.parent
+FIGS = HERE.parent  # data (the manuscript's figures folder)
 OS_DIR = FIGS / "fig2_opensplice_performance"
-sys.path.insert(0, str(OS_DIR))
-sys.path.insert(0, str(FIGS))
+METRICS = Path(__file__).resolve().parents[2] / "metrics"  # release copy: code from variant_effect/metrics and deletion_bias
+sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "deletion_bias"))
+sys.path.insert(0, str(METRICS / "fig2_opensplice_performance"))
+sys.path.insert(0, str(METRICS))
 import compute_del1v3_bias as cdb  # noqa: E402  (read-only)
 import compute_performance as cperf  # noqa: E402  (read-only)
 import exact_inputs  # noqa: E402  (read-only)
```

## `variant_effect/controls/matched_ft/table_five_datasets_tex.py`

arm_sets from finetune/control_matched_ft/rigorous_test/; supp_tables_xlsx.rank inlined; --tables-dir / --out-dir default runs/matched_ft; tex comment path relative to the repo root

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/table_five_datasets_tex.py
+++ variant_effect/controls/matched_ft/table_five_datasets_tex.py
@@ -4,10 +4,10 @@
 Rows = the set's arms (``arm_sets.SETS`` order and labels), columns = OpenSplice, Vex-seq,
 FAS exon 6 (ρ_all), MaPSy, MFASS (AP); header rows benchmark | metric | n. Values at 4 decimals,
 the best per benchmark (raw values; ties at 4 decimals printed to the decimal that separates
-them, ``supp_tables_xlsx.rank`` of the manuscript, imported read-only) in bold.
+them, ``supp_tables_xlsx.rank`` of the manuscript, inlined below as :func:`rank`) in bold.
 
 Input (``--tables-dir``): ``five_datasets.tsv`` (dataset, metric, model, value, n), the n per
-benchmark asserted. Writes ``<out>/five_datasets.<set>.tex`` (booktabs ``table`` for
+benchmark asserted (release: written by ``compute_controls.py``). Writes ``<out>/five_datasets.<set>.tex`` (booktabs ``table`` for
 ``\\input``; no Excel sheet spec) and ``<out>/data/<stem>/table.csv`` (raw values, wide) + a
 timestamped run log there.
 
@@ -24,12 +24,12 @@
 from pathlib import Path
 
 sys.dont_write_bytecode = True  # no __pycache__ in the read-only manuscript folders
-sys.path.insert(0, str(Path(__file__).resolve().parent))
+ROOT = Path(__file__).resolve().parents[3]  # release: the repository root
+RUNS = ROOT / "runs/matched_ft"  # release: compute_controls.py's default output
+sys.path.insert(0, str(ROOT / "finetune/control_matched_ft/rigorous_test"))  # release: arm_sets copy
 import arm_sets  # noqa: E402
 
-sys.path.insert(0, str(arm_sets.MANUSCRIPT.parent))
 import polars as pl  # noqa: E402
-import supp_tables_xlsx  # noqa: E402
 
 LOGGER = logging.getLogger("table_five_datasets_tex")
 STEM = "five_datasets"
@@ -61,6 +61,35 @@
     r"$\Delta\Psi \le -50$~pp) among 27,733 SNVs. The best model per benchmark is in bold."
 )
 TIE_NOTE = " Values tied at four decimals are shown to the decimal that separates them."
+MAX_DECIMALS = 6  # supp_tables_xlsx.MAX_DECIMALS: a tie still there is an error
+
+
+def rank(values: list[float], decimals: int, *, label: str | None = None,
+         names: list[str] | None = None) -> tuple[list[bool], list[int]]:
+    """``supp_tables_xlsx.rank`` (inlined for the release): the best of ``values`` (higher is
+    better) on the raw values, and the decimals to print (the values tied with the best at
+    ``decimals`` decimals, and the best, at the fewest decimals that separate them)."""
+    vals = [float(v) for v in values]
+    best = max(range(len(vals)), key=vals.__getitem__)
+
+    def tied(i: int, d: int) -> bool:
+        return f"{vals[i]:.{d}f}" == f"{vals[best]:.{d}f}"
+
+    ties = [i for i in range(len(vals)) if i != best and tied(i, decimals)]
+    n_decimals = [decimals] * len(vals)
+    if ties:
+        d = decimals
+        while any(tied(i, d) for i in ties):
+            assert d < MAX_DECIMALS, f"{label}: tie at {MAX_DECIMALS} decimals: {vals}"
+            d += 1
+        for i in (best, *ties):
+            n_decimals[i] = d
+        if label is not None:
+            name = list(names) if names is not None else [str(i) for i in range(len(vals))]
+            LOGGER.info("tie at %d decimals, %s: best %s %.6f vs %s -> %d decimals", decimals,
+                        label, name[best], vals[best],
+                        ", ".join(f"{name[i]} {vals[i]:.6f}" for i in ties), d)
+    return [i == best for i in range(len(vals))], n_decimals
 
 
 def load(tables: Path, models: list[str]) -> dict[tuple[str, str], float]:
@@ -82,7 +111,7 @@
     tie = False
     for d in DATASETS:
         vals = [cell[(m, d)] for m, _ in arms]
-        top, dec = supp_tables_xlsx.rank(vals, DECIMALS, label=d, names=[lab for _, lab in arms])
+        top, dec = rank(vals, DECIMALS, label=d, names=[lab for _, lab in arms])
         tie |= max(dec) > DECIMALS
         for (m, lab), v, b, n in zip(arms, vals, top, dec):
             fmt[(m, d)] = rf"\textbf{{{v:.{n}f}}}" if b else f"{v:.{n}f}"
@@ -91,7 +120,7 @@
     head = [[t for t, *_ in DATASETS.values()], [x for _, _, x, _ in DATASETS.values()],
             [f"$n$ = {n:,}" for *_, n in DATASETS.values()]]
     lines = [
-        f"% generated by {Path(__file__).resolve().relative_to(arm_sets.R.parents[4])} "
+        f"% generated by {Path(__file__).resolve().relative_to(ROOT)} "
         f"from {source}; edit the script, not this file",
         r"\begin{table}[htbp]",
         r"\centering",
@@ -115,11 +144,11 @@
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
     parser.add_argument("--set", required=True, choices=list(arm_sets.SETS), dest="arm_set",
                         help="arm set (rows, labels)")
-    parser.add_argument("--tables-dir", default=str(arm_sets.TABLES),
-                        help=f"input tables ({arm_sets.TABLES})")
-    parser.add_argument("--out-dir", default=str(arm_sets.FIGURES),
+    parser.add_argument("--tables-dir", default=str(RUNS),
+                        help=f"input tables ({RUNS})")
+    parser.add_argument("--out-dir", default=str(RUNS),
                         help=f"tex here, table.csv + log in <out-dir>/data/<stem>/ "
-                             f"({arm_sets.FIGURES})")
+                             f"({RUNS})")
     args = parser.parse_args()
     t0 = time.time()
     stem = f"{STEM}.{args.arm_set}"
@@ -130,7 +159,7 @@
     tsv = tables / "five_datasets.tsv"
     LOGGER.info("read %s (%d values)", tsv, len(cell))
     out = datadir.parent.parent / f"{stem}.tex"
-    out.write_text(to_latex(cell, arms, os.path.relpath(tsv.resolve(), arm_sets.R)))
+    out.write_text(to_latex(cell, arms, os.path.relpath(tsv, ROOT)))
     LOGGER.info("wrote %s", out)
     wide = pl.DataFrame([{"model": m, "label": lab, **{d: cell[(m, d)] for d in DATASETS}}
                          for m, lab in arms])
```

## `variant_effect/caches/build_exact_labels.sh`

code from this repository: the bundled partition skill, the assign_deletion_frame.py / stop_gain.py copies here, PYTHONPATH = CODE_DIR

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/figures_exact/build_exact_labels.sh
+++ variant_effect/caches/build_exact_labels.sh
@@ -5,6 +5,8 @@
 #   caches/del_inputs/opensplice.mpra.partitioned.parquet  partition skill, --mode mpra
 #   caches/del_inputs/deletion_frame.parquet              pipeline/assign_deletion_frame.py
 #   caches/stop_gain/stop_gain.tsv                         fig1_1nt3nt_deletions/stop_gain.py
+# (release copy: the code is this repository's: metrics/partition/loris_partition_variants/ and
+#  the copies assign_deletion_frame.py, stop_gain.py in this folder)
 # The live skill's deletion rule changed on 2026-11-05, so the partition replay goes to
 # caches/labels_replay/ and patch_exact_partitioned.py keeps the stored table with only the
 # GNAO1_e2 rows patched (legacy rule for their `partition` label).
@@ -12,8 +14,8 @@
 set -euo pipefail
 START=$SECONDS
 X="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
+CODE_DIR="${CODE_DIR:-$(cd "$X/../.." && pwd)}"  # release copy: this repository (code)
 C="$HOME/Documents/cisplice/cisplice"
-FIG="$HOME/Documents/cisplice/cisplice-manuscript/figures"
 BASE_PY="$HOME/opt/miniforge3/bin/python"
 TORCH_PY="$HOME/opt/miniforge3/envs/torch/bin/python"
 FIXED="$X/../inputs/opensplice.refined.GRCh38.csp052.tsv"
@@ -22,15 +24,15 @@
 LOG="$X/logs/build_exact_labels.$(date +%Y%m%d_%H%M%S).log"
 exec > >(tee -a "$LOG") 2>&1
 echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD CLI: $0 $*"
+export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"  # loris_core (assign_deletion_frame.py)
 cd "$C"   # the stored runs' cwd
-"$BASE_PY" .claude/skills/cisplice_partition_variants/scripts/partition_variants.py \
+"$BASE_PY" "$CODE_DIR/variant_effect/metrics/partition/loris_partition_variants/scripts/partition_variants.py" \
   --table "$FIXED" --mode mpra --var-len-col del_len \
   --out "$X/caches/labels_replay/opensplice.mpra.partitioned.parquet"
 "$BASE_PY" "$X/patch_exact_partitioned.py" --replay "$X/caches/labels_replay/opensplice.mpra.partitioned.parquet" \
   --out "$OUT/opensplice.mpra.partitioned.parquet"
-"$TORCH_PY" analysis/spliceai-pangolin_FT/pipeline/assign_deletion_frame.py \
+"$TORCH_PY" "$X/assign_deletion_frame.py" \
   --partitioned "$OUT/opensplice.mpra.partitioned.parquet" --out "$OUT/deletion_frame.parquet"
-cd "$FIG/fig1_1nt3nt_deletions"
-"$BASE_PY" stop_gain.py --src "$OUT" --out "$X/caches/stop_gain/stop_gain.tsv"
+"$BASE_PY" "$X/stop_gain.py" --src "$OUT" --out "$X/caches/stop_gain/stop_gain.tsv"
 "$BASE_PY" "$X/check_exact_labels.py"
 echo "[$(date '+%F %T')] done; elapsed $((SECONDS - START)) s"
```

## `variant_effect/caches/patch_exact_partitioned.py`

import path: LEGACY -> bundled metrics/partition/legacy_partition_a3d3; CUTOFFS = the bundled metrics/partition/loris_partition_variants/cutoffs.mpra.json (identical to the skill's)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/figures_exact/patch_exact_partitioned.py
+++ variant_effect/caches/patch_exact_partitioned.py
@@ -26,8 +26,10 @@
 HERE = Path(__file__).resolve().parent
 FT = HERE.parent.parent
 STORED = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
-LEGACY = HERE.parent / "vendor/legacy_partition_a3d3/scripts/partition_variants.py"
-CUTOFFS = Path.home() / "Documents/cisplice/cisplice/.claude/skills/cisplice_partition_variants/cutoffs.mpra.json"
+LEGACY = (HERE.parent  # release copy: bundled snapshot (was <csp049>/vendor/legacy_partition_a3d3)
+          / "metrics/partition/legacy_partition_a3d3/scripts/partition_variants.py")
+CUTOFFS = (HERE.parent  # release copy: bundled skill copy (was the analysis repo's partition skill)
+           / "metrics/partition/loris_partition_variants/cutoffs.mpra.json")
 GNAO1 = pl.col("variant_id").str.starts_with("GNAO1_e2_")
 
 
```

## `variant_effect/caches/stop_gain.py`

imports: deletions from deletion_bias/ (was its own folder), exact_inputs (--exact) from variant_effect/metrics

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_1nt3nt_deletions/stop_gain.py
+++ variant_effect/caches/stop_gain.py
@@ -48,7 +48,7 @@
 import polars as pl
 import pyfaidx
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
+sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deletion_bias"))  # release copy: deletions.py
 from deletions import SRC, STOP_GAIN, partition_expr  # noqa: E402
 
 LOGGER = logging.getLogger("stop_gain")
@@ -150,7 +150,7 @@
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
     if args.exact:
-        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))  # release copy
         import exact_inputs
         exact_inputs.check()
         defaults = (exact_inputs.SRC, exact_inputs.STOP_GAIN)
```

## `variant_effect/metrics/exact_inputs.py`

import path: LEGACY_PARTITION -> bundled metrics/partition/legacy_partition_a3d3; use_release_data(data_dir) (+ __main__ --data-dir/--cache-dir) derives the OpenSplice frames (MPRA, PRED, LAB, FRAME/STOP_GAIN stand-ins, control arms) from the release data/predictions/ tables into runs/exact_inputs_release and re-points the module paths at them

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/exact_inputs.py
+++ variant_effect/metrics/exact_inputs.py
@@ -24,6 +24,10 @@
 asks for one fails with a missing-model error by design, unless it reads the model's round-3
 ``ARM_DEL`` file (OpenSplice deletions only).
 
+Release copy: ``use_release_data(data_dir)`` (scripts given ``--data-dir``) re-points the
+OpenSplice entries at frames derived from the release ``data/predictions/`` tables instead of
+the csp049 caches (see its docstring).
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -146,7 +150,7 @@
 #: partition skill snapshot with a_ex = d_ex = 3 (compute_pr.PARTITION_SKILL under --exact):
 #: the cut-offs the stored small-set tables were made with ($F README, 2026-11-03 wrapper) and
 #: csp049 evaluate.py used; the live skill's cutoffs.default.json is now 2 / 2
-LEGACY_PARTITION = EXACT_ROOT / "vendor" / "legacy_partition_a3d3"
+LEGACY_PARTITION = Path(__file__).resolve().parent / "partition" / "legacy_partition_a3d3"  # release copy
 #: round-1 OpenSplice exact pooled metrics (panel_ft_pairs_heatmap.OPENSPLICE_METRICS,
 #: panel_ft_pairs_dumbbell.OPENSPLICE_SRC)
 OPENSPLICE_POOLED = (MANUSCRIPT / "figures" / "fig2_opensplice_performance" / "data"
@@ -318,10 +322,155 @@
         FAS_DEL_PREDS / "spliceai.base.ens.tsv", VEXSEQ_DEL_PREDS / "spliceai.base.ens.tsv"]
 
 
+# ---- release data (loris-manuscript): the OpenSplice entries from data/predictions/ -----------
+#: set by use_release_data(): PRED / SRC / MPRA / FRAME / STOP_GAIN / LAB_TSV / EXTRA_PREDS /
+#: ARM_DEL are frames derived from the release tables, not the csp049 caches
+RELEASE: Path | None = None
+#: release score column -> exact model id (csp049 cache name): PRED (SpliceAI / Pangolin arm
+#: ensembles, SpliceAI members) and LAB_TSV (one file per model)
+RELEASE_PRED: dict[str, str] = {
+    "spliceai.base": "spliceai.base.ens", "spliceai.loris": "spliceai.lncrna.ens",
+    "pangolin.base": "pangolin.base.ens12", "pangolin.loris": "pangolin.lncrna.ens12",
+    **{f"spliceai.{a}.m{i}": f"spliceai.{b}.m{i}" for a, b in (("base", "base"), ("loris", "lncrna"))
+       for i in range(1, 6)}}
+RELEASE_LAB: dict[str, str] = {
+    "alphagenome.base": "ag.base.S16384", "alphagenome.loris": "ag.decFT.lr5e-4.S16384",
+    "sptransformer.base": "spt.base", "sptransformer.loris": "spt.fullFT.lr1e-4",
+    "splicebert.base": "splicebert.base.ens", "splicebert.loris": "splicebert.lncrna.ens"}
+#: cache models stored loss-positive (ΔP REF − ALT); the release stores every score ALT − REF
+RELEASE_LOSS_POSITIVE = ("pangolin.base.ens12",)
+#: controls.opensplice.tsv.gz column -> ARM_DEL handle (Fig. 2c control arms, csp055 / csp060)
+RELEASE_CONTROLS: dict[str, str] = {"spliceai.mrna_ft": "spliceai.novmrnaFT.ens",
+                                    "spliceai.lncrna_ft": "spliceai.novlncFT.ens",
+                                    "spliceai.joint": "jointbase.ens"}
+_RELEASE_INT = ("pos", "acceptor_pos", "donor_pos", "exon_start", "exon_end", "del_len", "del_start",
+                "del_end", "dist_to_acceptor", "dist_to_donor")
+
+
+def use_release_data(data_dir: str | Path, cache_dir: str | Path | None = None) -> Path:
+    """Point the OpenSplice entries at frames derived from the release ``data/`` (no csp049 cache).
+
+    Builds, once per release table (stamp = size + mtime of the tables read), the csp049 layout
+    the figure scripts read under ``cache_dir`` (default ``<repo>/runs/exact_inputs_release``):
+    ``del_inputs/{opensplice.mpra.partitioned.parquet, predictions.parquet,
+    deletion_frame.parquet}``, ``snv/predictions.parquet``, ``stop_gain/stop_gain.tsv``,
+    ``lab/<model>.tsv`` and, if ``predictions/controls.opensplice.tsv.gz`` exists,
+    ``arm_del/<handle>.tsv``. Then rebinds ``CACHE``, ``PRED``, ``SRC``, ``MPRA``, ``FRAME``,
+    ``STOP_GAIN``, ``LAB_TSV``, ``EXTRA_PREDS`` (no SpliceAI2: not released) and ``ARM_DEL`` (the
+    control arms only). ``REFINED``, ``SPLICEAI2_TSV``, ``WT_P`` and the small-set / shuffle / FAS
+    entries are not released and keep their source paths (a script reading one fails on open).
+
+    Scores keep the release text (parquet: parsed to float64); Pangolin base is negated back to
+    the caches' loss-positive orientation. The release has no ``frame_class``, only
+    ``del_stop_status`` (the ``stop_status`` reason), so ``FRAME`` / ``STOP_GAIN`` are stand-ins
+    that give back that reason for every deletion: kept -> noncoding, other -> other,
+    undetermined / stop_gain -> frameshift (del_len % 3 > 0) or aligned with stop_gain null /
+    true. Frame-class groups (codon splits, ``del1_fs``) are therefore out of scope.
+
+    Parameters
+    ----------
+    data_dir : str or Path
+        The release ``data/`` folder.
+    cache_dir : str or Path, optional
+        Where the derived frames are written.
+
+    Returns
+    -------
+    Path
+        The cache dir.
+    """
+    import logging
+
+    import polars as pl
+
+    global RELEASE, CACHE, PRED, SRC, MPRA, FRAME, STOP_GAIN, LAB_TSV, EXTRA_PREDS, ARM_DEL
+    log = logging.getLogger("exact_inputs")
+    data_dir = Path(os.path.expandvars(os.path.expanduser(str(data_dir)))).resolve()
+    table = data_dir / "predictions" / "opensplice.tsv.gz"
+    controls = data_dir / "predictions" / "controls.opensplice.tsv.gz"
+    cache = (Path(os.path.expanduser(str(cache_dir))) if cache_dir
+             else Path(__file__).resolve().parents[2] / "runs" / "exact_inputs_release")
+    sources = [p for p in (table, controls) if p.exists()]
+    assert table in sources, f"release table missing: {table}"
+    stamp = "\n".join(f"{p} {p.stat().st_size} {p.stat().st_mtime_ns}" for p in sources) + "\n"
+    lab = {m: cache / "lab" / f"{m}.tsv" for m in RELEASE_LAB.values()}
+    arm = {h: cache / "arm_del" / f"{h}.tsv" for h in RELEASE_CONTROLS.values()} if controls in sources else {}
+
+    def put(path: Path, write) -> None:  # atomic: concurrent jobs never read a partial file
+        path.parent.mkdir(parents=True, exist_ok=True)
+        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
+        write(tmp)
+        os.replace(tmp, path)
+
+    if not (cache / "STAMP").exists() or (cache / "STAMP").read_text() != stamp:
+        log.info("building release frames from %s -> %s", sources, cache)
+        t = pl.read_csv(table, separator="\t", infer_schema=False)
+        scores = {*RELEASE_PRED, *RELEASE_LAB}
+        # metadata; not the release's own labels region / snv_class (the caches' "region" is
+        # OpenSplice's, the scripts recompute the partition)
+        meta = [c for c in t.columns if c not in scores and ".dP_" not in c and c not in ("region", "snv_class")]
+        mpra = t.select(meta).with_columns(*[pl.col(c).cast(pl.Int64) for c in _RELEASE_INT],
+                                           pl.col("delta_psi_pct").cast(pl.Float64)).rename({"pos": "position"})
+        put(cache / "del_inputs" / "opensplice.mpra.partitioned.parquet", mpra.write_parquet)
+        is_snv = pl.col("mut_type") == "sub"
+        for kind, sel in (("snv", is_snv), ("del_inputs", ~is_snv)):
+            long = (t.filter(sel).select("variant_id", *RELEASE_PRED)
+                    .unpivot(index="variant_id", variable_name="model", value_name="score")
+                    .with_columns(pl.col("model").replace_strict(RELEASE_PRED), pl.col("score").cast(pl.Float64)))
+            flip = pl.col("model").is_in(RELEASE_LOSS_POSITIVE)
+            part = pl.col("model").str.split(".")
+            pred = long.select(
+                pl.col("variant_id").alias("variant_key"),
+                pl.when(flip).then(-pl.col("score")).otherwise("score").alias("score"), "model",
+                part.list.get(0).alias("family"), part.list.get(1).alias("arm"),
+                part.list.get(2).alias("member"), part.list.get(2).str.starts_with("ens").alias("is_ensemble"),
+                pl.when(flip).then(pl.lit("loss_positive")).otherwise(pl.lit("inclusion_positive"))
+                .alias("score_direction"))
+            put(cache / kind / "predictions.parquet", pred.write_parquet)
+        for col, m in RELEASE_LAB.items():  # release text as is
+            put(lab[m], lambda p, col=col: t.select("variant_id", pl.col(col).alias("score"))
+                .write_csv(p, separator="\t"))
+        dels = t.filter(~is_snv).select("variant_id", pl.col("del_len").cast(pl.Int64), "del_stop_status")
+        status = pl.col("del_stop_status")
+        assert dels.filter(~status.is_in(["kept", "other", "undetermined", "stop_gain"])).is_empty()
+        cls = pl.when(pl.col("del_len") % 3 != 0).then(pl.lit("frameshift")).otherwise(pl.lit("aligned"))
+        frame = dels.select(pl.col("variant_id").alias("variant_key"),
+                            pl.when(status == "kept").then(pl.lit("noncoding"))
+                            .when(status == "other").then(pl.lit("other")).otherwise(cls).alias("frame_class"))
+        put(cache / "del_inputs" / "deletion_frame.parquet", frame.write_parquet)
+        stop = dels.filter(status.is_in(["undetermined", "stop_gain"])).select(
+            "variant_id", cls.alias("frame_class"),
+            pl.when(status == "stop_gain").then(pl.lit(True)).otherwise(pl.lit(None, pl.Boolean)).alias("stop_gain"))
+        put(cache / "stop_gain" / "stop_gain.tsv", lambda p: stop.write_csv(p, separator="\t"))
+        if arm:
+            c = pl.read_csv(controls, separator="\t", infer_schema=False)
+            key = c.columns[0]
+            c = c.join(dels.select(pl.col("variant_id").alias(key)), on=key, how="semi", maintain_order="left")
+            assert c.height == dels.height, (c.height, dels.height)
+            for col, h in RELEASE_CONTROLS.items():
+                put(arm[h], lambda p, col=col: c.select(pl.col(key).alias("variant_id"), pl.col(col).alias("score"))
+                    .write_csv(p, separator="\t"))
+        put(cache / "STAMP", lambda p: p.write_text(stamp))
+    RELEASE, CACHE = data_dir, cache
+    PRED = {"snv": cache / "snv" / "predictions.parquet", "del": cache / "del_inputs" / "predictions.parquet"}
+    SRC = cache / "del_inputs"
+    MPRA, FRAME = SRC / "opensplice.mpra.partitioned.parquet", SRC / "deletion_frame.parquet"
+    STOP_GAIN = cache / "stop_gain" / "stop_gain.tsv"
+    LAB_TSV = lab
+    EXTRA_PREDS = {m: lab[m] for m in ("splicebert.base.ens", "ag.base.S16384", "spt.base")}
+    ARM_DEL = arm
+    log.info("release frames (%s): %s; ARM_DEL %s", data_dir, cache,
+             sorted(arm) or f"none ({controls.name} absent)")
+    return cache
+
+
 def check() -> None:
-    """Assert every mapped file exists."""
-    paths = [REFINED, *PRED.values(), MPRA, FRAME, STOP_GAIN, WT_P, *LAB_TSV.values(),
-             *EXTRA_PREDS.values(), *small_paths()]
+    """Assert every mapped file exists (after ``use_release_data``: the derived frames)."""
+    if RELEASE is not None:
+        paths = [*PRED.values(), MPRA, FRAME, STOP_GAIN, *LAB_TSV.values(), *ARM_DEL.values()]
+    else:
+        paths = [REFINED, *PRED.values(), MPRA, FRAME, STOP_GAIN, WT_P, *LAB_TSV.values(),
+                 *EXTRA_PREDS.values(), *small_paths()]
     missing = [str(p) for p in paths if not p.exists()]
     assert not missing, f"exact inputs missing: {missing}"
 
@@ -342,6 +491,20 @@
 
 
 if __name__ == "__main__":
+    import argparse
+    import logging
+    import sys
+
+    p = argparse.ArgumentParser(description="Check the exact inputs; --data-dir: build the release frames.")
+    p.add_argument("--data-dir", default=None, help="release data/ folder (use_release_data)")
+    p.add_argument("--cache-dir", default=None, help="derived frames (default <repo>/runs/exact_inputs_release)")
+    a = p.parse_args()
+    if a.data_dir:
+        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
+        use_release_data(a.data_dir, a.cache_dir)
+        check()
+        print("release frames OK:", CACHE)
+        sys.exit(0)
     check()
     print("exact inputs OK:", EXACT_ROOT)
     missing = [str(p) for p in bias_paths() if not p.exists()]
```

## `variant_effect/metrics/fig2_opensplice_performance/compute_performance.py`

exact-only: --exact always on (default=True); import path: METRICS_SCRIPT, PARTITION_SKILL -> bundled copies

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_opensplice_performance/compute_performance.py
+++ variant_effect/metrics/fig2_opensplice_performance/compute_performance.py
@@ -106,11 +106,11 @@
     "snv": FT / "performance-by-variant-type/results/opensplice/predictions/predictions.parquet",
     "del": FT / "mpra-eval/eval_opensplice_del/inputs/predictions.parquet",
 }
-METRICS_SCRIPT = FT / "performance-by-variant-type/scripts/compute_group_metrics.py"
+METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "helpers/compute_group_metrics.py"  # release copy
 REFINED = ANALYSIS / "data/benchmark-MPRA/opensplice.refined.GRCh38.tsv"  # OpenSplice table
 IMPACT = (ANALYSIS / "data/benchmark-MPRA/analysis/protein-level-change"
           / "opensplice.protein_impact.tsv")  # ANNOVAR refGeneWithVer, key = variant_id
-PARTITION_SKILL = ANALYSIS / ".claude/skills/cisplice_partition_variants"
+PARTITION_SKILL = Path(__file__).resolve().parents[1] / "partition/loris_partition_variants"  # release
 N_SNV = 306_343  # mut_type == "sub"
 N_DEL: dict[int, int] = {1: 71_810, 3: 72_638, 6: 71_340, 21: 67_973}  # per del_len
 SDV_PP = -50.0  # SDV: measured ΔΨ <= -50 pp (as grouped_variants.parquet ``sdv``)
@@ -527,7 +527,7 @@
     parser.add_argument("--with-lncbase", action="store_true",
                         help=f"also {LNCBASE} (csp040; opt-in, needs an --outdir outside "
                              f"{COMPUTE_DIR}, e.g. {LNC_DIR / 'data/compute/opensplice'})")
-    parser.add_argument("--exact", action="store_true",
+    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                         help="csp052 exact-site readout: ../exact_inputs.py scores + labels, "
                              "in-scope models only, default --outdir data/compute.exact")
     args = parser.parse_args()
```

## `variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_pr.py`

exact-only: --exact always on (default=True); import path: METRICS_SCRIPT, PARTITION_SKILL -> bundled copies

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/compute_pr.py
+++ variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_pr.py
@@ -113,8 +113,8 @@
 LOGGER = logging.getLogger("compute_pr")
 FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
 PBV = FT / "performance-by-variant-type"
-METRICS_SCRIPT = PBV / "scripts/compute_group_metrics.py"
-PARTITION_SKILL = ANALYSIS / ".claude/skills/cisplice_partition_variants"
+METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "helpers/compute_group_metrics.py"  # release copy
+PARTITION_SKILL = Path(__file__).resolve().parents[1] / "partition/loris_partition_variants"  # release
 RESCORED: dict[str, str] = {  # model -> lab re-score of the SNVs (dataset filled in)
     "ag.base.S16384": "analysis/alphagenome_ft/mpra-eval/eval_{ds}/preds/ag.base.S16384.tsv",
     "spt.base": "analysis/sptransformer_ft/mpra-eval/eval_{ds}/preds/spt.base.tsv",
@@ -852,7 +852,7 @@
                         help=f"also {JOINTBASE} (csp038; opt-in, needs another --outdir)")
     parser.add_argument("--with-lncbase", action="store_true",
                         help=f"also {LNCBASE} (csp040; opt-in, needs another --outdir)")
-    parser.add_argument("--exact", action="store_true",
+    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                         help="csp052 exact-site readout (use_exact(): ../exact_inputs.py twins, "
                              f"without {', '.join(NO_EXACT)}); default --outdir "
                              "data/compute.exact")
```

## `variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_mapsy.py`

exact-only: --exact always on (default=True); import path: EVAL_SCRIPT -> bundled copy

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/compute_mapsy.py
+++ variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_mapsy.py
@@ -99,7 +99,7 @@
 LOGGER = logging.getLogger("compute_mapsy")
 MAPSY = ANALYSIS / "data/MaPSy/mapsy.hg19.tsv"
 BENCH = ANALYSIS / "analysis/mapsy_benchmark"
-EVAL_SCRIPT = BENCH / "scripts/eval_mapsy.py"
+EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "helpers/eval_mapsy.py"  # release copy
 REF_METRICS = BENCH / "eval/metrics.tsv"
 CSP031 = HERE / "data/scores/mapsy/members"
 MAX_SITE_DIST = 499  # = eval_mapsy.py --max-site-dist (SpliceTransformer reach)
@@ -294,7 +294,7 @@
                         help=f"also {JOINTBASE} (csp038; opt-in, needs another --outdir)")
     parser.add_argument("--with-lncbase", action="store_true",
                         help=f"also {LNCBASE} (csp040; opt-in, needs another --outdir)")
-    parser.add_argument("--exact", action="store_true",
+    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                         help="csp052 exact-site readout (compute_pr.use_exact(): "
                              "../exact_inputs.py twins); default --outdir data/compute.exact")
     args = parser.parse_args()
```

## `variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_corr.py`

exact-only: --exact always on (default=True)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/compute_corr.py
+++ variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_corr.py
@@ -298,7 +298,7 @@
                         help=f"also {JOINTBASE} (csp038; opt-in, needs another --outdir)")
     parser.add_argument("--with-lncbase", action="store_true",
                         help=f"also {LNCBASE} (csp040; opt-in, needs another --outdir)")
-    parser.add_argument("--exact", action="store_true",
+    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                         help="csp052 exact-site readout (compute_pr.use_exact(): "
                              "../exact_inputs.py twins); default --outdir data/compute.exact")
     args = parser.parse_args()
```

## `variant_effect/metrics/supp_logit_scale/compute_logit.py`

--data-dir: REF / ALT from predictions/<dataset>.refalt.tsv.gz (load_refalt), Vex-seq / MFASS / MaPSy / FAS variant sets + labels from predictions/<dataset>.tsv.gz (bench_release), OpenSplice via exact_inputs.use_release_data; figure-cache / ST1 checks removed; heatmap metric / n inlined; --out-root default runs/supp_logit_scale

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_logit_scale/compute_logit.py
+++ variant_effect/metrics/supp_logit_scale/compute_logit.py
@@ -39,19 +39,31 @@
   retired), gated as the others. Missing member files fail the run
   unless ``--allow-missing`` (logged, skipped).
 
-Outputs in ``--out-root``/<space>[.eps<ε>] (default ``data/``): ``heatmap/<dataset>.csv`` (ST1
-schema: backbone, dataset, metric, n, base, lncrna, pct_change; a missing arm is empty),
+Outputs in ``--out-root``/<space>[.eps<ε>] (release default ``runs/supp_logit_scale``):
+``heatmap/<dataset>.csv`` (ST1 schema: backbone, dataset, metric, n, base, lncrna, pct_change; a missing arm is empty),
 ``saturation/<dataset>.tsv`` (per model and site: median member-mean REF, % REF > 0.99, ...),
 OpenSplice ``opensplice/{pooled,pooled_class,region_class}.metrics.tsv`` (the
 ``compute.exact`` schema) and ``compute.<dataset>.<ts>.log``. ``run_logit.sh`` stacks the
 heatmaps.
 
+**Release copy** (loris-manuscript ``variant_effect/metrics/supp_logit_scale/``): reads the release
+``data/`` (``--data-dir``) only. REF / ALT = ``predictions/<dataset>.refalt.tsv.gz`` (the member-mean
+REF / ALT of the 10 release arms; :func:`load_refalt` replaces ``load_sites`` on ``sources.SOURCES``).
+Vex-seq / MFASS / MaPSy / FAS: variant set and labels from ``predictions/<dataset>.tsv.gz``, metric
+as the figure code (:func:`bench_release`: scipy Spearman ρ, sklearn average precision); OpenSplice:
+the figure code above on ``exact_inputs.use_release_data`` (the release frames). The checks against
+the figure's own caches / ST1 (a)-(c) are not run (``scripts/release/check_compute_logit.py``
+compares the outputs with the stored ones instead); ``heatmap`` rows take their metric / n from
+:data:`METRIC_N`. Supplementary Tables 4 (heatmap) and 5 (OpenSplice region x class) of v10 are
+the ``logit.eps1e-04`` outputs.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
 from __future__ import annotations
 
 import argparse
+import functools
 import importlib.util
 import logging
 import os
@@ -59,7 +71,7 @@
 import socket
 import sys
 import time
-from dataclasses import dataclass, field
+from dataclasses import dataclass
 from pathlib import Path
 from typing import Callable
 
@@ -68,30 +80,30 @@
 
 HERE = Path(__file__).resolve().parent
 sys.path.insert(0, str(HERE))
-from sources import (DATASETS, FT_PAIRS, KNOWN_ST1_DEFECTS, MODELS, SITE_COLS,  # noqa: E402
-                     SOURCES, Source)
+from sources import DATASETS, FT_PAIRS, MODELS, SITE_COLS  # noqa: E402
 
 LOGGER = logging.getLogger("compute_logit")
 FIGS = HERE.parent
 FIG_OS = FIGS / "fig2_opensplice_performance"
 FIG_MVM = FIGS / "fig2_mfass_vexseq_mapsy"
-FIG_FAS = FIGS / "fig2_fas_sub-ins-del"
-ST1 = FIG_MVM / "extended_ft_pairs/data/ft_pairs_heatmap.5dataset.exact/heatmap.csv"
-ST2_DIR = FIG_OS / "data/compute.exact"  # <panel>.metrics.tsv
+ROOT = HERE.parents[2]  # release: the repository root
+#: release: the --data-dir folder (set by main)
+DATA: Path = ROOT / "data"
+#: release: model id -> release column (``data/predictions/<dataset>.refalt.tsv.gz`` prefix)
+RELEASE_ARM: dict[str, str] = {
+    "spliceai.base.ens": "spliceai.base", "spliceai.lncrna.ens": "spliceai.loris",
+    "pangolin.base.ens12": "pangolin.base", "pangolin.lncrna.ens12": "pangolin.loris",
+    "ag.base.S16384": "alphagenome.base", "ag.decFT.lr5e-4.S16384": "alphagenome.loris",
+    "splicebert.base.ens": "splicebert.base", "splicebert.lncrna.ens": "splicebert.loris",
+    "spt.base": "sptransformer.base", "spt.fullFT.lr1e-4": "sptransformer.loris"}
+#: release: ST1 heatmap metric label and n per dataset (``ft_pairs_heatmap.5dataset.exact/heatmap.csv``)
+METRIC_N: dict[str, tuple[str, int]] = {
+    "opensplice": (r"$\rho_{\text{all}}$", 590_104), "vexseq": (r"$\rho_{\text{all}}$", 2_055),
+    "fas": (r"$\rho_{\text{all}}$", 7_918), "mapsy": ("AP", 4_951), "mfass": ("AP", 27_733)}
 OS_PANELS = ("pooled", "pooled_class", "region_class")
 SITES = ("donor", "acceptor")
 DIRECTION = "inclusion_positive"
 MIN_EXON, MIN_CLASS = 5, 20  # compute_performance defaults (the figure's)
-#: TOL: the figure's own scores through this metric code, and member-mean vs figure score per
-#: variant; TOL_ROUND: member-mean metric vs ST1 (REF / ALT are float32 text, so a score moves
-#: <= ~1.5e-7 and a few near-tied variants swap one rank: Vex-seq ρ moves ~1e-6 per swap);
-#: TOL_RESCORED: csp059 re-scores of a model ST1 read from another file
-TOL, TOL_ROUND, TOL_RESCORED = 1e-6, 1e-5, 2e-3
-COUNT_COLS = ["n", "n_pos", "n_exons_total", "n_eligible", "n_exons_eligible"]
-#: (c) gates ST2's metric only: the stored float32 AG / SpT deltas tie where Σ (ALT − REF) of the
-#: text probabilities does not (AG: 442k vs 558k distinct of 590k), which moves the median
-#: per-exon ρ of small-exon groups by up to ~1e-4 (logged; (a) checks every metric at TOL)
-ST2_GATED = ("pooled_spearman",)
 
 
 @dataclass
@@ -105,16 +117,10 @@
     evaluate : callable
         model -> (key, score) frames => (model, value, n) rows of the ST1 metric + extra tables
         (OpenSplice: panel -> ``compute.exact``-schema metrics).
-    figure_score : callable or None
-        model -> the figure's own per-variant score (key, score; inclusion-positive).
-    new_keys : set of str
-        The full set's csp043 rows (``sources.Part.rows``); MFASS / Vex-seq only.
     """
 
     keys: pl.DataFrame
     evaluate: Callable[[dict[str, pl.DataFrame]], tuple[pl.DataFrame, dict[str, pl.DataFrame]]]
-    figure_score: Callable[[str], pl.DataFrame] | None
-    new_keys: set[str] = field(default_factory=set)
 
 
 def import_file(name: str, path: Path) -> object:
@@ -128,14 +134,6 @@
     return mod
 
 
-def inclusion_frame(key: pl.Series, score: np.ndarray, direction: str, mod: object
-                    ) -> pl.DataFrame:
-    """(key, score) with ``score`` oriented inclusion-positive by ``mod.orient_scores``."""
-
-    inclusion, _ = mod.orient_scores(np.asarray(score, dtype=np.float64), direction)
-    return pl.DataFrame({"key": key.cast(pl.String), "score": inclusion})
-
-
 def bench_opensplice() -> Bench:
     """OpenSplice: ``pooled`` (ST1) + ``pooled_class`` / ``region_class`` (ST2) groups."""
 
@@ -144,6 +142,7 @@
     sys.path.insert(0, str(FIGS))
     import exact_inputs
 
+    exact_inputs.use_release_data(DATA)  # release: the OpenSplice frames from data/predictions/
     exact_inputs.swap(cp, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME", "STOP_GAIN",
                            "SPLICEAI2_TSV"])
     LOGGER.info("exact inputs: %s (MPRA %s)", exact_inputs.EXACT_ROOT, cp.MPRA)
@@ -174,149 +173,83 @@
                .select("model", "value", pl.col("n_eligible").alias("n")))
         return st1, tables
 
-    def figure_score(model: str) -> pl.DataFrame:
-        pred, direction = cp.load_scores("pooled", model)
-        return inclusion_frame(pred["variant_key"], pred["score"].to_numpy(), direction, mod)
-
-    return Bench(keys, evaluate, figure_score)
-
-
-def mvm_modules() -> tuple[object, object]:
-    """``compute_pr`` (after ``use_exact``) and ``compute_group_metrics`` of fig2_mfass_vexseq_mapsy."""
-
-    sys.path.insert(0, str(FIG_MVM))
-    import compute_pr
-
-    compute_pr.use_exact()
-    mod = compute_pr.import_script("compute_group_metrics", compute_pr.METRICS_SCRIPT)
-    LOGGER.info("metrics from %s", compute_pr.METRICS_SCRIPT)
-    return compute_pr, mod
-
-
-def bench_vexseq() -> Bench:
-    """Vex-seq full set (2,055): pooled Spearman ρ vs ΔΨ (``compute_corr.corr_values``)."""
-
-    compute_pr, mod = mvm_modules()
-    import compute_corr
-
-    variants = compute_pr.load_full_variants("vexseq_full")
-    new = set(compute_pr.full_new("vexseq")["variant_key"])
+    return Bench(keys, evaluate)
 
-    def evaluate(scores: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
-        rows = []
-        for model, s in scores.items():
-            frame = variants.join(s.rename({"key": "variant_key"}), on="variant_key", how="left",
-                                  validate="1:1")
-            assert frame["score"].null_count() == 0, model
-            inclusion, loss = mod.orient_scores(frame["score"].to_numpy(), DIRECTION)
-            frame = frame.with_columns(pl.Series("inclusion", inclusion), pl.Series("loss", loss))
-            values = compute_corr.corr_values(frame, mod)
-            rows.append({"model": model, "value": values["spearman"], "n": values["n"]})
-        return pl.DataFrame(rows), {}
 
-    def figure_score(model: str) -> pl.DataFrame:
-        pred, direction, _ = compute_pr.load_scores("vexseq_full", "snv+del+ins", model)
-        return inclusion_frame(pred["variant_key"], pred["score"].to_numpy(), direction, mod)
-
-    return Bench(variants.select(pl.col("variant_key").alias("key")), evaluate, figure_score, new)
+def bench_release(dataset: str) -> Bench:
+    """Release: variant set and labels of ``dataset`` from ``data/predictions/<dataset>.tsv.gz``.
 
+    Metrics = the figure code's on the same variants: Vex-seq (2,055) Spearman ρ vs ΔΨ
+    (``compute_corr.corr_values``), FAS exon 6 (7,918) Spearman ρ vs PSI (``compute_fas.spearman``),
+    MFASS (27,733) SDV AP of −score (``compute_pr.pr_auprc``), MaPSy (the 4,951 CAGI5 train SNVs)
+    consistent-ESM AP of |score| (``compute_mapsy.compute``).
+    """
 
-def bench_mfass() -> Bench:
-    """MFASS full set (27,733, 1,050 SDVs): SDV AP (``compute_pr.pr_auprc``)."""
+    from scipy.stats import spearmanr
+    from sklearn.metrics import average_precision_score
 
-    compute_pr, mod = mvm_modules()
-    variants = compute_pr.load_full_variants("mfass_full")
-    new = set(compute_pr.full_new("mfass")["variant_key"])
-    expected = compute_pr.EXPECTED[("mfass_full", "snv", "all")]
+    labels = {"vexseq": ["delta_psi_pct"], "fas": ["variant_id", "psi"], "mfass": ["sdv"],
+              "mapsy": ["fig2d_ed7_set", "esm_consistent"]}[dataset]
+    path = DATA / "predictions" / f"{dataset}.tsv.gz"
+    head = pl.read_csv(path, separator="\t", n_rows=0).columns
+    table = pl.read_csv(path, separator="\t", columns=list(dict.fromkeys([head[0], *labels])),
+                        infer_schema=False)
+    if dataset == "mapsy":
+        table = table.filter(pl.col("fig2d_ed7_set") == "true")
+    keys = table.select(pl.col("variant_id" if dataset == "fas" else head[0]).alias("key"))
+    LOGGER.info("%s: %s variants from %s", dataset, f"{table.height:,}", path)
 
     def evaluate(scores: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
         rows = []
         for model, s in scores.items():
-            frame = variants.join(s.rename({"key": "variant_key"}), on="variant_key", how="left",
-                                  validate="1:1")
-            assert frame["score"].null_count() == 0, model
-            auprc, _, _ = compute_pr.pr_auprc(frame, DIRECTION, mod)
-            assert (frame.height, int(frame["sdv"].sum())) == expected, model
-            rows.append({"model": model, "value": auprc, "n": frame.height})
+            x = keys.join(s, on="key", how="left", validate="1:1", maintain_order="left")["score"]
+            assert x.null_count() == 0, model
+            x = x.to_numpy()
+            if dataset in ("vexseq", "fas"):
+                y = table["psi" if dataset == "fas" else "delta_psi_pct"].cast(pl.Float64).to_numpy()
+                value = spearmanr(x, y).statistic
+            elif dataset == "mfass":
+                value = average_precision_score((table["sdv"] == "true").to_numpy(), -x)
+            else:
+                value = average_precision_score((table["esm_consistent"] == "true").to_numpy(), np.abs(x))
+            rows.append({"model": model, "value": float(value), "n": len(x)})
         return pl.DataFrame(rows), {}
 
-    def figure_score(model: str) -> pl.DataFrame:
-        pred, direction, _ = compute_pr.load_scores("mfass_full", "snv", model)
-        return inclusion_frame(pred["variant_key"], pred["score"].to_numpy(), direction, mod)
+    return Bench(keys, evaluate)
 
-    return Bench(variants.select(pl.col("variant_key").alias("key")), evaluate, figure_score, new)
-
-
-def bench_mapsy() -> Bench:
-    """MaPSy CAGI5 train (4,951, 440 ESMs): consistent-ESM AP of |score| (``compute_mapsy.compute``)."""
-
-    sys.path.insert(0, str(FIG_MVM))
-    import compute_mapsy
-    import compute_pr
-
-    compute_pr.use_exact(compute_mapsy)
-    variants = compute_mapsy.load_variants("train")
-
-    def evaluate(scores: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
-        original = compute_mapsy.load_scores
-        compute_mapsy.load_scores = lambda model: (  # runtime swap only: these scores
-            scores[model].rename({"key": "variant_key"}), "compute_logit member mean")
-        try:
-            out = compute_mapsy.compute(variants, "train", tuple(scores))
-        finally:
-            compute_mapsy.load_scores = original
-        auprc = pl.DataFrame(out["auprc"]).filter((pl.col("class") == "consistent")
-                                                  & (pl.col("region") == "all"))
-        return auprc.select("model", pl.col("auprc").alias("value"), "n"), {}
-
-    def figure_score(model: str) -> pl.DataFrame:
-        pred, _ = compute_mapsy.load_scores(model)  # every MaPSy source is inclusion-positive
-        return pl.DataFrame({"key": pred["variant_key"].cast(pl.String),
-                             "score": pred["score"].cast(pl.Float64)})
-
-    return Bench(variants.select(pl.col("variant_key").alias("key")), evaluate, figure_score)
-
-
-def bench_fas() -> Bench:
-    """FAS exon 6 (7,918): Spearman ρ vs measured PSI (``compute_fas.spearman``, by_name, all)."""
-
-    sys.path.insert(0, str(FIG_FAS))
-    import compute_fas
-
-    table = pl.read_csv(compute_fas.TABLE, separator="\t", columns=["variant_id", "class", "psi"])
-    assert table["variant_id"].is_unique().all() and table.height == 7_918, table.height
-    LOGGER.info("FAS: %s variants from %s", f"{table.height:,}", compute_fas.TABLE)
 
-    def evaluate(scores: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
-        rows = []
-        for model, s in scores.items():
-            frame = table.join(s.rename({"key": "variant_id"}), on="variant_id", how="left",
-                               validate="1:1")
-            assert frame["score"].null_count() == 0, model
-            rows.append({"model": model, "n": frame.height,
-                         "value": compute_fas.spearman(frame["psi"].to_numpy(),
-                                                       frame["score"].to_numpy())})
-        return pl.DataFrame(rows), {}
-
-    return Bench(table.select(pl.col("variant_id").alias("key")), evaluate, None)
+BENCHES: dict[str, Callable[[], Bench]] = {
+    "opensplice": bench_opensplice, **{d: functools.partial(bench_release, d)
+                                       for d in ("vexseq", "mfass", "mapsy", "fas")}}
 
 
-BENCHES: dict[str, Callable[[], Bench]] = {
-    "opensplice": bench_opensplice, "vexseq": bench_vexseq, "mfass": bench_mfass,
-    "mapsy": bench_mapsy, "fas": bench_fas}
+@functools.cache
+def refalt_table(dataset: str) -> pl.DataFrame:
+    """Release: ``data/predictions/<dataset>.refalt.tsv.gz`` (``key`` + the 40 REF / ALT columns)."""
+
+    path = DATA / "predictions" / f"{dataset}.refalt.tsv.gz"
+    head = pl.read_csv(path, separator="\t", n_rows=0).columns
+    table = pl.read_csv(path, separator="\t", schema_overrides={
+        head[0]: pl.String, **{c: pl.Float64 for c in head[1:]}})
+    if dataset == "fas":  # keyed by the release id; the FAS variant set by variant_id
+        ids = pl.read_csv(DATA / "predictions/fas.tsv.gz", separator="\t", columns=["id", "variant_id"],
+                          infer_schema=False)
+        table = ids.join(table, on="id", how="left", validate="1:1", maintain_order="left").drop("id")
+    LOGGER.info("REF / ALT of %s: %s rows from %s", dataset, f"{table.height:,}", path)
+    return table.rename({table.columns[0]: "key"})
 
 
-def load_sites(source: Source, keys: pl.DataFrame, new_keys: set[str]) -> pl.DataFrame:
-    """Member-mean donor / acceptor REF and ALT of every evaluated variant.
+def load_refalt(dataset: str, model: str, keys: pl.DataFrame) -> pl.DataFrame:
+    """Release ``load_sites``: member-mean donor / acceptor REF and ALT of every evaluated variant.
 
     Parameters
     ----------
-    source
-        ``sources.SOURCES`` entry.
+    dataset
+        ST1 benchmark.
+    model
+        Model id (``sources.MODELS``; column prefix :data:`RELEASE_ARM`).
     keys
         ``key`` of the evaluated variants (full coverage asserted; extra rows dropped).
-    new_keys
-        The csp043 rows, for ``Part.rows`` ``new`` / ``old``.
 
     Returns
     -------
@@ -324,26 +257,9 @@
         key, donor_ref, donor_alt, acceptor_ref, acceptor_alt (one row per ``keys`` row).
     """
 
-    frames = []
-    for part in source.parts:
-        rename = {part.key: "key", **dict(zip(part.columns, SITE_COLS))}
-        long = pl.concat([
-            pl.read_csv(p, separator="\t", columns=[part.key, *part.columns],
-                        schema_overrides={part.key: pl.String,
-                                          **{c: pl.Float64 for c in part.columns}})
-            .rename(rename) for p in part.paths])
-        mean = long.group_by("key").agg(pl.len().alias("k"),
-                                        *(pl.col(c).mean() for c in SITE_COLS))
-        assert (mean["k"] == len(part.paths)).all(), f"{part.set}: members cover different rows"
-        if part.rows != "all":
-            is_new = pl.col("key").is_in(list(new_keys))
-            mean = mean.filter(is_new if part.rows == "new" else ~is_new)
-        LOGGER.info("  %s: %s rows (%s), member mean of %d files: %s", part.set,
-                    f"{mean.height:,}", part.rows, len(part.paths), [str(p) for p in part.paths])
-        frames.append(mean.drop("k"))
-    sites = pl.concat(frames)
-    assert sites["key"].is_unique().all(), "parts overlap"
-    out = keys.join(sites, on="key", how="left", validate="1:1")
+    cols = [f"{RELEASE_ARM[model]}.{c}" for c in SITE_COLS]
+    sites = refalt_table(dataset).select("key", *cols).rename(dict(zip(cols, SITE_COLS)))
+    out = keys.join(sites, on="key", how="left", validate="1:1", maintain_order="left")
     n_missing = out["donor_ref"].null_count()
     assert n_missing == 0, f"{n_missing} of {keys.height} variants have no REF / ALT"
     assert out.select(pl.all().exclude("key").is_between(0, 1).all()).row(0) \
@@ -400,150 +316,10 @@
     return pl.DataFrame(rows)
 
 
-def tolerance(dataset: str, model: str) -> float:
-    """Member-mean prob metric vs ST1: ``TOL_RESCORED`` for a csp059 re-score, else ``TOL_ROUND``."""
-    return TOL_RESCORED if SOURCES[(dataset, model)].rescored else TOL_ROUND
-
-
-def check_figure_scores(dataset: str, scores: dict[str, pl.DataFrame],
-                        figure: dict[str, pl.DataFrame]) -> list[str]:
-    """Member-mean prob score vs the figure's own per-variant score (re-scored: log only)."""
-
-    fails = []
-    for model, mine in scores.items():
-        j = mine.join(figure[model], on="key", how="left", validate="1:1", suffix="_fig")
-        n_missing = j["score_fig"].null_count()
-        d = (j["score"] - j["score_fig"]).abs()
-        rho = j.select(pl.corr("score", "score_fig", method="spearman")).item()
-        rescored = SOURCES[(dataset, model)].rescored
-        LOGGER.info("check score %s: %s variants, %d without a figure score, max |mine − figure| "
-                    "= %.2e, median %.2e, Spearman %.6f%s", model, f"{j.height:,}", n_missing,
-                    d.max(), d.median(), rho, " (re-scored: log only)" if rescored else "")
-        if not rescored and (n_missing or not d.max() <= TOL):
-            fails.append(f"score {model}: {n_missing} missing, max |diff| {d.max():.2e} > {TOL}")
-    return fails
-
-
-def st1_reference(dataset: str) -> pl.DataFrame:
-    """ST1 ``heatmap.csv`` rows of ``dataset``, one per model (model, metric, n, st1)."""
-
-    heat = pl.read_csv(ST1).filter(pl.col("dataset") == dataset)
-    ids = pl.DataFrame([(bb, arm, m) for bb, pair in FT_PAIRS.items()
-                        for arm, m in zip(("base", "lncrna"), pair)],
-                       schema=["backbone", "arm", "model"], orient="row")
-    return (heat.unpivot(["base", "lncrna"], index=["backbone", "metric", "n"],
-                         variable_name="arm", value_name="st1")
-            .join(ids, on=["backbone", "arm"], how="inner", validate="1:1")
-            .select("model", "metric", "n", "st1"))
-
-
-def check_st1(dataset: str, st1: pl.DataFrame, what: str,
-              tol_of: Callable[[str], float] | None, known_defects: bool = False) -> list[str]:
-    """ST1 metric per model vs ``heatmap.csv``; fail beyond ``tol_of(model)`` (None: log only).
-
-    ``known_defects``: cells of ``sources.KNOWN_ST1_DEFECTS`` beyond tolerance are logged
-    (warning), not failed.
-    """
-
-    j = (st1.join(st1_reference(dataset).rename({"n": "n_st1"}), on="model", how="left",
-                  validate="1:1")
-         .with_columns((pl.col("value") - pl.col("st1")).alias("diff"),
-                       pl.col("model").map_elements(tol_of or (lambda m: float("nan")),
-                                                    return_dtype=pl.Float64).alias("tol")))
-    label = "ST1 heatmap.csv"
-    with pl.Config(tbl_rows=20, tbl_width_chars=200, float_precision=6):
-        LOGGER.info("%s, %s vs %s (%s):\n%s", dataset, what, label, ST1,
-                    j.select("model", "n", "n_st1", "value", "st1",
-                             pl.col("diff").map_elements(lambda x: f"{x:+.2e}",
-                                                         return_dtype=pl.String), "tol"))
-    if tol_of is None:
-        return []
-    bad = j.filter((pl.col("n") != pl.col("n_st1")) | ~(pl.col("diff").abs() <= pl.col("tol")))
-    if known_defects:
-        exempt = [m for d, m in KNOWN_ST1_DEFECTS if d == dataset]
-        for r in bad.filter(pl.col("model").is_in(exempt)
-                            & (pl.col("n") == pl.col("n_st1"))).iter_rows(named=True):
-            LOGGER.warning("KNOWN ST1 DEFECT, logged not failed: %s %s %s %.6f vs ST1 %.6f "
-                           "(diff %+.4f, tol %s): %s", dataset, what, r["model"], r["value"],
-                           r["st1"], r["diff"], r["tol"],
-                           KNOWN_ST1_DEFECTS[(dataset, r["model"])])
-        bad = bad.filter(~pl.col("model").is_in(exempt) | (pl.col("n") != pl.col("n_st1")))
-    return [f"ST1 {what} {r['model']}: {r['value']} vs {r['st1']} (n {r['n']} vs {r['n_st1']}), "
-            f"tol {r['tol']}" for r in bad.iter_rows(named=True)]
-
-
-def check_st2(tables: dict[str, pl.DataFrame], what: str, tol_of: Callable[[str], float],
-              gated: tuple[str, ...] | None, log_rows: bool) -> list[str]:
-    """OpenSplice panel tables vs ``compute.exact`` (models of this run; NaN == NaN).
-
-    Parameters
-    ----------
-    tables
-        panel -> this run's ``compute.exact``-schema metrics.
-    what
-        Label of the scores (log).
-    tol_of
-        model -> tolerance.
-    gated
-        Metrics that fail beyond the tolerance (``None``: all); the others are logged only.
-    log_rows
-        Log every row of the re-scored models.
-
-    Returns
-    -------
-    list of str
-        Failure messages (empty if the check passes).
-    """
-
-    fails = []
-    for panel, mine in tables.items():
-        models = mine["model"].unique().to_list()
-        ref = pl.read_csv(ST2_DIR / f"{panel}.metrics.tsv", separator="\t").filter(
-            pl.col("model").is_in(models))
-        key = ["region", "group", "model", "metric"]
-        j = ref.join(mine, on=key, how="full", suffix="_mine", coalesce=True, validate="1:1")
-        n_unmatched = j["value"].null_count() + j["value_mine"].null_count()
-        both_nan = j["value"].is_nan() & j["value_mine"].is_nan()
-        j = j.with_columns((pl.col("value_mine") - pl.col("value")).alias("diff"),
-                           pl.col("model").map_elements(tol_of, return_dtype=pl.Float64)
-                           .alias("tol"),
-                           both_nan.alias("both_nan"))
-        ok = pl.col("both_nan") | (pl.col("diff").abs() <= pl.col("tol"))
-        if gated is not None:  # the other metrics: logged only
-            ok = ok | ~pl.col("metric").is_in(list(gated))
-        counts = pl.any_horizontal([pl.col(c) != pl.col(f"{c}_mine") for c in COUNT_COLS])
-        n_count = int(j.select(counts.sum()).item())
-        n_bad = int(j.select((~ok).sum()).item())
-        per_model = (j.group_by("model", "metric", maintain_order=True)
-                     .agg(pl.len().alias("rows"), pl.col("diff").abs().max().alias("max_abs_diff"),
-                          pl.col("tol").first(), (~ok).sum().alias("n_over_tol"))
-                     .with_columns(pl.col("metric").is_in(list(gated or [])).or_(gated is None)
-                                   .alias("gated"),
-                                   pl.col("max_abs_diff").map_elements(lambda x: f"{x:.2e}",
-                                                                       return_dtype=pl.String)))
-        with pl.Config(tbl_rows=-1, tbl_width_chars=200):
-            LOGGER.info("check %s %s vs compute.exact/%s.metrics.tsv: %d rows, %d unmatched, %d "
-                        "count mismatches (%s), %d over tolerance (gated: %s); per model and "
-                        "metric:\n%s", what, panel, panel, j.height, n_unmatched, n_count,
-                        COUNT_COLS, n_bad, gated or "all", per_model)
-        rescored = [m for m in models if SOURCES[("opensplice", m)].rescored]
-        if rescored and log_rows:  # every difference of the re-scored models
-            with pl.Config(tbl_rows=-1, tbl_width_chars=200, float_precision=5):
-                LOGGER.info("%s, re-scored models, every row:\n%s", panel, j.filter(
-                    pl.col("model").is_in(rescored)).select(*key, "value", "value_mine", "diff",
-                                                            "n", "n_exons_metric",
-                                                            "n_exons_metric_mine"))
-        if n_unmatched or n_count or n_bad:
-            fails.append(f"{what} {panel}: {n_unmatched} unmatched, {n_count} count mismatches, "
-                         f"{n_bad} over tolerance")
-    return fails
-
-
 def heatmap_rows(dataset: str, st1: pl.DataFrame) -> pl.DataFrame:
     """ST1-schema rows (backbone, dataset, metric, n, base, lncrna, pct_change); arms may be null."""
 
-    ref = st1_reference(dataset)
-    metric, n_st1 = ref["metric"][0], ref["n"][0]
+    metric, n_st1 = METRIC_N[dataset]  # release: ST1's heatmap.csv values
     value = dict(st1.select("model", "value").iter_rows())
     assert (st1["n"] == n_st1).all(), (st1, n_st1)
     rows = [{"backbone": bb, "dataset": dataset, "metric": metric, "n": n_st1,
@@ -567,12 +343,15 @@
                         help="prob: Σ (ALT − REF), the ST1 score; logit: Σ logit ALT − logit REF")
     parser.add_argument("--eps", type=float, default=1e-4,
                         help="logit clip bound [eps, 1 − eps] (default 1e-4; ignored for prob)")
-    parser.add_argument("--allow-missing", action="store_true",
-                        help="log and skip models whose member files are absent (default: fail)")
-    parser.add_argument("--out-root", default=str(HERE / "data"),
+    parser.add_argument("--data-dir", default=str(ROOT / "data"),
+                        help="release data/ folder: predictions/<dataset>{,.refalt}.tsv.gz "
+                             "(default: %(default)s)")
+    parser.add_argument("--out-root", default=str(ROOT / "runs/supp_logit_scale"),
                         help="output root; the run writes <out-root>/<space>[.eps<ε>]/ "
-                             "(default data/ beside this script)")
+                             "(default: %(default)s)")
     args = parser.parse_args()
+    global DATA
+    DATA = Path(os.path.expandvars(os.path.expanduser(args.data_dir)))
     prob = args.space == "prob"
     eps = float("nan") if prob else args.eps
     tag = "prob" if prob else f"logit.eps{args.eps:.0e}"
@@ -591,7 +370,7 @@
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s, host: %s", os.getcwd(), socket.gethostname())
     LOGGER.info("log: %s", log)
-    LOGGER.info("dataset %s, space %s, eps %g", args.dataset, args.space, eps)
+    LOGGER.info("dataset %s, space %s, eps %g, data %s", args.dataset, args.space, eps, DATA)
     style = import_file("ft_pairs_style", FIG_MVM / "style.py")
     assert style.FT_PAIRS == FT_PAIRS, "sources.FT_PAIRS != fig2_mfass_vexseq_mapsy style.FT_PAIRS"
 
@@ -599,27 +378,11 @@
     LOGGER.info("%s: %s evaluated variants", args.dataset, f"{bench.keys.height:,}")
     fails: list[str] = []
     sites: dict[str, pl.DataFrame] = {}
-    skipped: dict[str, list[str]] = {}
     for model in MODELS:
-        source = SOURCES[(args.dataset, model)]
-        missing = source.missing()
-        if missing:
-            skipped[model] = [str(p) for p in missing]
-            msg = (f"{model}: {len(missing)} of {len(source.paths())} member files missing "
-                   f"({source.origin}), e.g. {missing[0]}")
-            if args.allow_missing:
-                LOGGER.warning("--allow-missing, skipped %s", msg)
-            else:
-                fails.append(msg)
-            continue
         t1 = time.time()
-        LOGGER.info("%s (%s%s):", model, source.origin, ", re-scored" if source.rescored else "")
-        sites[model] = load_sites(source, bench.keys, bench.new_keys)
+        LOGGER.info("%s (release %s):", model, RELEASE_ARM[model])
+        sites[model] = load_refalt(args.dataset, model, bench.keys)
         LOGGER.info("  %s loaded in %.1fs", model, time.time() - t1)
-    if fails:
-        for f in fails:
-            LOGGER.error("CHECK FAILED: %s", f)
-        sys.exit(1)
 
     scores: dict[str, pl.DataFrame] = {}
     for model, frame in sites.items():
@@ -634,31 +397,12 @@
     with pl.Config(tbl_rows=-1, tbl_width_chars=200, float_precision=3):
         LOGGER.info("saturation (member-mean REF over the evaluated variants):\n%s", sat)
 
-    if not scores:
-        LOGGER.warning("no model available for %s: nothing computed or written (skipped: %s)",
-                       args.dataset, list(skipped))
-        LOGGER.info("done in %.1fs", time.time() - t0)
-        return
-    if prob and bench.figure_score is not None:  # (a) metric code + (b) loaders, at TOL
-        figure = {m: bench.figure_score(m).join(s.select("key"), on="key", how="semi")
-                  for m, s in scores.items()}
-        fails += check_figure_scores(args.dataset, scores, figure)
-        st1_fig, tables_fig = bench.evaluate(figure)
-        fails += check_st1(args.dataset, st1_fig, "figure scores", lambda m: TOL)
-        if tables_fig:
-            fails += check_st2(tables_fig, "figure scores", lambda m: TOL, None, log_rows=False)
-    st1, tables = bench.evaluate(scores)  # (c) member-mean metric vs ST1 (prob only)
-    fails += check_st1(args.dataset, st1, f"member-mean {args.space}",
-                       (lambda m: tolerance(args.dataset, m)) if prob else None,
-                       known_defects=True)
-    if prob and tables:
-        fails += check_st2(tables, "member-mean prob", lambda m: tolerance("opensplice", m),
-                           ST2_GATED, log_rows=True)
+    st1, tables = bench.evaluate(scores)
     if fails:
         for f in fails:
             LOGGER.error("CHECK FAILED: %s", f)
         sys.exit(1)
-    LOGGER.info("all checks passed%s", "" if prob else " (logit: finite scores)")
+    LOGGER.info("all checks passed (finite scores)")
 
     heat = heatmap_rows(args.dataset, st1)
     heat.write_csv(outputs["heatmap"])
@@ -667,7 +411,6 @@
         table.write_csv(outputs[panel], separator="\t")
     with pl.Config(tbl_rows=20, tbl_width_chars=200, float_precision=4):
         LOGGER.info("%s heatmap rows (%s):\n%s", args.dataset, tag, heat)
-    LOGGER.info("skipped (missing): %s", list(skipped) or "none")
     LOGGER.info("wrote %s", [str(p) for p in outputs.values() if p.exists()])
     LOGGER.info("done in %.1fs", time.time() - t0)
 
```

## `variant_effect/metrics/fig2_mfass_vexseq_mapsy/style.py`

comment only: the old model name in the colour notes -> SpliceAI-LORIS / Pangolin-LORIS

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/style.py
+++ variant_effect/metrics/fig2_mfass_vexseq_mapsy/style.py
@@ -110,13 +110,13 @@
 
 # --set -> {model id: (label, colour, linestyle)}; plotting / table order = dict order.
 # main: NPG default order; ft_arms: the arm palette (base / mRNA-FT / lncRNA-FT), SpliceAI
-# solid, Pangolin dashed; loris_pangolin: main + CiSplice (Pangolin) = Pangolin lncRNA-FT,
+# solid, Pangolin dashed; loris_pangolin: main + Pangolin-LORIS = Pangolin lncRNA-FT,
 # each FT model before its backbone; spliceai2 (v2_4model-and-spliceai2/): main + SpliceAI2
 # (NPG brown, as in fig1_ism_by_phase) right after SpliceAI. SpliceAI / Pangolin: ensembles (predictions.parquet
 # ``model``); AlphaGenome / SpliceTransformer: the lab's own re-scores (csp027 / csp026 + csp030; MaPSy:
 # the analysis repo's mapsy_benchmark SpT, csp031 AG); SpliceAI2: the official CLI
 # (``_01`` + ``_02``, Illumina's exact-site rule; git-ignored, internal licence). joint
-# (csp038, ``JOINT_DIR``): FRESP (= the SpliceAI lncRNA-FT, "CiSplice" in the other sets) vs
+# (csp038, ``JOINT_DIR``): FRESP (= the SpliceAI lncRNA-FT, "SpliceAI-LORIS" in the other sets) vs
 # joint-base (label joint(mRNA+lncRNA)) vs SpliceAI, LORIS red #F04B43 / salmon #FCA082 / base
 # grey #B3B3B3 (user, figure2_draft.svg, 2026-11-04; was Reds_r(2)[0] / Blues_r(2), which
 # lnconly keeps); its own labels / colours, the other sets keep theirs.
```

## `variant_effect/metrics/fig2_fas_sub-ins-del/style.py`

comment only: the old model name in the colour notes -> SpliceAI-LORIS / Pangolin-LORIS

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_fas_sub-ins-del/style.py
+++ variant_effect/metrics/fig2_fas_sub-ins-del/style.py
@@ -52,7 +52,7 @@
 # splicebert.* = SpliceBERT mlm-mrna-ft (base) / mlm-mrna-lncrna-ft (lncRNA-FT), 5 seeds each
 # (lab scorer, 1,024 nt); colours = fig2_opensplice_performance's lfa.splicebert /
 # lfa.splicebert_ft (Fig. 2b 5-pair dot plot) orange pair, not lft's red pair, which would sit
-# next to CiSplice's red.
+# next to SpliceAI-LORIS's red.
 MODELS: dict[str, tuple[str, str]] = {
     "spliceai.lncrna.ens": ("SpliceAI-LORIS", "#E64B35"),
     "spliceai.base.ens": ("SpliceAI", "#4DBBD5"),
```

## `variant_effect/splicebert/native_csp033/pipeline/csp033.sbatch`

scorer path from the script's own location (scontrol / BASH_SOURCE), not $PWD

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/csp033.gtex_native_opensplice/pipeline/csp033.sbatch
+++ variant_effect/splicebert/native_csp033/pipeline/csp033.sbatch
@@ -15,7 +15,9 @@
 
 set -euo pipefail
 PY="$HOME/opt/miniforge3.202511/envs/torch/bin/python"
-SCORER="$PWD/pipeline/score_native.py"
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+SCORER="$(cd "$(dirname "$SELF")" && pwd)/score_native.py"  # release copy: the scorer next to this script (was $PWD/pipeline/)
 
 echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-gate}"
 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## `variant_effect/splicebert/native_csp040/pipeline/score_mpra.sbatch`

scorer path from the script's own location (scontrol / BASH_SOURCE), not $PWD

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/score_mpra.sbatch
+++ variant_effect/splicebert/native_csp040/pipeline/score_mpra.sbatch
@@ -24,7 +24,9 @@
 
 set -euo pipefail
 PY="$HOME/opt/miniforge3.202511/envs/torch/bin/python"
-SCORER="$PWD/pipeline/score_native.py"
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+SCORER="$(cd "$(dirname "$SELF")" && pwd)/score_native.py"  # release copy: the scorer next to this script (was $PWD/pipeline/)
 
 arm_args() {   # arm_args <base|ft> -> scorer flags of that arm
   case "$1" in
```
