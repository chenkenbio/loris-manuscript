# Patches in `lcl/`

Every other file listed in `MANIFEST.tsv` is a byte-identical copy of its source (sha256 re-checked). Diffs below: source (`---`, absolute path in the analysis repos) vs. the released copy (`+++`, repo-relative).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `lcl/compute_pr.py`

reads data/lcl/lcl427_benchmark.tsv.gz (no rare_headline column / filter); style.py constants inlined (SpliceAI2 dropped) + expand(); --inputs -> --n-var (default 396,627); --headline optional (default none); --exclude default ''; --rows ascertainable only; default --out-dir runs/lcl/compute_pr; 2-model bootstrap keys (unsuffixed, no Holm p); release note at the top of the docstring

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_lcl_variants/compute_pr.py
+++ lcl/compute_pr.py
@@ -1,6 +1,14 @@
 #!/usr/bin/env python3
 """COMPUTE: site-level PR curves, auPRC (paired variant bootstrap) and counts of the LCL427 rare-variant test.
 
+Release copy: reads ``data/lcl/lcl427_benchmark.tsv.gz`` (the task rows of the rare headline, without the
+``ambiguous`` rows; SpliceAI-LORIS ``loris_*`` and SpliceAI ``spliceai_*``; SpliceAI2 is not released), so only
+``--rows ascertainable`` and ``--exclude ""`` apply; the number of bootstrap units (396,627 testable variant rows of
+the scoring input, not a column of the table) is ``--n-var``. With two models there is one comparison per task:
+``p_boot`` is reported and ``p_holm`` is empty (the manuscript's Holm correction was over LORIS vs SpliceAI and vs
+SpliceAI2). The ``headline.tsv`` check runs only with ``--headline`` (analysis file, not released).
+The text below is the source's.
+
 Rows = ``collect_dataset.py``'s site table, rare headline (tier private / rare, <= 4 carriers; SNVs + indels)
 without the ``ambiguous`` rows (default ``--exclude ambiguous``, see below).
 Tasks (score = Δ at the row's site in its site-type channel; gains rank +Δ, losses -Δ; negatives = the testable
@@ -19,7 +27,8 @@
 ``--rows`` (2026-11-20; default ``all`` = unchanged): ``ascertainable`` keeps, per task, the rows at sites meeting
 SpliceAI's ascertainability criteria for its direction (gain tasks ``ascertainable_gain``, loss tasks
 ``ascertainable_loss``), positives and nulls alike (= ``audit_logit/audit_logit_pr.py --rows ascertainable``;
-main Fig. 2h since 2026-11-20, ``data/compute_ascertainable/``). Same bootstrap units and resamples.
+the manuscript's rows since 2026-11-20 (Extended Data Fig. 9a), ``data/compute_ascertainable/``). Same bootstrap units
+and resamples.
 
 Checks (log; any failure exits 1): with ``--exclude ""``, split auPRC, CIs, differences and Holm p = ``headline.tsv``
 (rare_headline, all kinds; within its 4-decimal rounding); the drawn curve (points where recall increases)
@@ -45,12 +54,26 @@
 import numpy as np
 import polars as pl
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
-sys.path.insert(0, str(Path(__file__).resolve().parent / "pipeline"))
+sys.path.insert(0, str(Path(__file__).resolve().parent))  # release copy: metrics.py beside this file
 from metrics import RankTask, paired_bootstrap  # noqa: E402
-from style import DATA, MODELS, PREFIX, REF_MODEL, expand  # noqa: E402
 
 LOGGER = logging.getLogger("compute_pr")
+# release copy: constants of fig2_lcl_variants/style.py (MODELS = {key: (label, colour)}, colour unused here;
+# SpliceAI2 not released), DATA = the repository's data/, RUNS = its runs/
+REPO = Path(__file__).resolve().parents[1]
+DATA = REPO / "data"
+RUNS = REPO / "runs"
+MODELS: dict[str, tuple[str, str]] = {"loris": ("SpliceAI-LORIS", "#F04B43"), "base": ("SpliceAI", "#B3B3B3")}
+PREFIX: dict[str, str] = {"loris": "loris", "base": "spliceai"}
+REF_MODEL = "loris"  # LORIS - each other model
+N_VAR = 396627  # testable variant rows (in_p2) of the scoring input = bootstrap units
+
+
+def expand(p: str | Path) -> Path:
+    """Expand ``~`` and ``$VARS`` in a path."""
+
+    return Path(os.path.expandvars(os.path.expanduser(str(p))))
+
 # (layout, direction, site_type): "all" = both site types pooled
 TASKS: list[tuple[str, str, str]] = (
     [("pooled", d, "all") for d in ("gain", "loss")]
@@ -103,16 +126,17 @@
     """CLI entry point."""
 
     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    ap.add_argument("--dataset", default=str(DATA / "dataset" / "lcl427_rare.sites.tsv.gz"))
-    ap.add_argument("--inputs", default=str(DATA / "inputs" / "variants.tsv.gz"),
-                    help="scoring inputs (n bootstrap units = the in_p2 rows)")
-    ap.add_argument("--headline", default=str(DATA / "results" / "phase2_3models" / "headline.tsv"))
-    ap.add_argument("--exclude", default="ambiguous",
-                    help='comma list of boolean dataset columns: drop flagged rows ("" = keep all release labels)')
-    ap.add_argument("--rows", choices=["all", "ascertainable"], default="all",
-                    help="row set (ascertainable = ascertainable_<direction> sites per task)")
+    ap.add_argument("--dataset", default=str(DATA / "lcl" / "lcl427_benchmark.tsv.gz"))
+    ap.add_argument("--n-var", type=int, default=N_VAR,
+                    help="bootstrap units: testable variant rows of the scoring input (rid < n-var)")
+    ap.add_argument("--headline", default=None, help="analysis headline.tsv (not released; default: no check)")
+    ap.add_argument("--exclude", default="",
+                    help='comma list of boolean dataset columns: drop flagged rows (release table: none left)')
+    ap.add_argument("--rows", choices=["ascertainable"], default="ascertainable",
+                    help="row set (ascertainable = ascertainable_<direction> sites per task; the release table "
+                         "holds only these rows)")
     ap.add_argument("--n-boot", type=int, default=2000)
-    ap.add_argument("--out-dir", default=str(DATA / "compute"))
+    ap.add_argument("--out-dir", default=str(RUNS / "lcl" / "compute_pr"))
     args = ap.parse_args()
     out = expand(args.out_dir)
     out.mkdir(parents=True, exist_ok=True)
@@ -126,8 +150,8 @@
     exclude = [c for c in args.exclude.split(",") if c]
     asc = ["ascertainable_gain", "ascertainable_loss"] if args.rows == "ascertainable" else []
     x = pl.read_csv(expand(args.dataset), separator="\t", null_values=["NA"],
-                    columns=["rid", "variant_id", "strand", "site_type", "label", "testable", "rare_headline",
-                             *score_cols, *exclude, *asc]).filter(pl.col("rare_headline"))
+                    columns=["rid", "variant_id", "strand", "site_type", "label", "testable",
+                             *score_cols, *exclude, *asc])  # release table: rare-headline rows only
     if asc and x.select(pl.col(asc).null_count()).sum_horizontal()[0]:
         raise ValueError(f"--rows ascertainable: NA in {asc} on rare-headline rows")
     if exclude:
@@ -138,7 +162,9 @@
             LOGGER.info("exclude %s: %s %d of %d rows (%.2f%%)", "|".join(exclude), r["label"], r["n_excl"], r["n"],
                         100 * r["n_excl"] / r["n"])
         x = x.filter(~flag)
-    n_var = pl.read_csv(expand(args.inputs), separator="\t", columns=["in_p2"])["in_p2"].sum()
+    n_var = args.n_var
+    if x["rid"].max() >= n_var:
+        raise ValueError(f"rid {x['rid'].max()} >= --n-var {n_var}")
     LOGGER.info("%d rare-headline site rows; rows %s; bootstrap over %d testable variant rows", x.height, args.rows,
                 n_var)
 
@@ -178,7 +204,7 @@
                     r["n_neg_variant_ids"], r["prevalence"])
 
     rows = paired_bootstrap(fns, list(TASKS), n_var, args.n_boot, seed=0, ref=REF_MODEL)
-    if exclude:
+    if exclude or args.headline is None:
         LOGGER.info("check split vs %s: skipped (--exclude %s)", args.headline, args.exclude)
     else:
         worst, ok = check_headline(rows, expand(args.headline))
@@ -188,7 +214,9 @@
     for r in rows:
         layout, direction, site_type = r["key"]
         for m, (label, _) in MODELS.items():
-            d = {} if m == REF_MODEL else {k: r[f"{k}_{m}"] for k in ("diff", "ci_lo", "ci_hi", "p_boot", "p_holm")}
+            # release copy: with 2 models paired_bootstrap returns unsuffixed keys and no Holm p
+            d = {} if m == REF_MODEL else {k: r.get(f"{k}_{m}", r.get(k)) for k in
+                                           ("diff", "ci_lo", "ci_hi", "p_boot", "p_holm")}
             tab.append(dict(layout=layout, direction=direction, site_type=site_type, model=m, label=label,
                             auprc=r[m], ci_lo=r[f"{m}_ci_lo"], ci_hi=r[f"{m}_ci_hi"],
                             fresp_minus=d.get("diff"), diff_ci_lo=d.get("ci_lo"), diff_ci_hi=d.get("ci_hi"),
@@ -198,7 +226,7 @@
         LOGGER.info("auPRC %s %s %s %s: %.4f [%.4f, %.4f]%s", r["layout"], r["site_type"], r["direction"], r["label"],
                     r["auprc"], r["ci_lo"], r["ci_hi"], "" if r["fresp_minus"] is None else
                     f"; FRESP - {r['label']} {r['fresp_minus']:+.4f} [{r['diff_ci_lo']:+.4f}, {r['diff_ci_hi']:+.4f}]"
-                    f" p {r['p_boot']:.4f} (Holm {r['p_holm']:.4f})")
+                    f" p {r['p_boot']:.4f}" + ("" if r["p_holm"] is None else f" (Holm {r['p_holm']:.4f})"))
     tab.write_csv(out / "auprc.tsv", separator="\t", float_precision=6)
     counts.write_csv(out / "counts.tsv", separator="\t", float_precision=6)
     pl.concat(curves).write_csv(out / "pr_curves.tsv", separator="\t", float_precision=6)
```

## `lcl/null_ranks.py`

reduced to the rank code: logit_ranks kept for the null set the release table holds (the task's nulls of the site type = the source's ascu set; ranks against the wider sets and the case.json checks dropped), site_score / logit copied from audit_logit/audit_logit_pr.py; periodicity, genome and case-folder code removed; new main() over case ids on data/lcl/lcl427_benchmark.tsv.gz (+ the bar length -log10(max(rank, 1/n)))

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_lcl_variants/case_checks.py
+++ lcl/null_ranks.py
@@ -1,47 +1,28 @@
 #!/usr/bin/env python3
-"""CHECK: per LCL427 case, the case exon's Δ 3-nt periodicity (REF -> ALT) and the logit-scale site change.
+"""COMPUTE: null ranks of LCL427 case variants against the model's own unchanged variant-site pairs.
 
-Diagnostic table for the case studies (no figure reads it). One set of cases per run (``--cases`` =
-``selected`` or ``far`` ``cases.tsv``; case dirs = its ``case_dir`` column, relative to ``data/``).
+Release copy of ``fig2_lcl_variants/case_checks.py`` reduced to its rank code (``logit_ranks``; ``site_score`` and
+``logit`` copied from ``audit_logit/audit_logit_pr.py``). The periodicity block, the genome / ``case.json`` /
+``transcripts.tsv`` reads and checks of the source are dropped (case folders built from non-public RNA-seq
+intermediates), and so are the ranks against the wider null sets of the source (all testable rare-headline nulls of
+the site type, and their ascertainable subset with co-carried neighbours): the release table only holds the task
+rows, so the null set is the source's ``ascu`` set = the task's null rows of the case's site type.
+
+Per case (``--cases``: ``<gene>.<chrom>-<pos>-<ref>-<alt>.<site_type>_<direction>``, default the four Extended Data
+cases) and model (SpliceAI-LORIS ``loris``, SpliceAI ``spliceai``), from ``data/lcl/lcl427_benchmark.tsv.gz``:
+
+* ``<m>_ref``, ``<m>_alt``: site probability (REF / ALT), ``<m>_rel_pct`` = 100 (ALT - REF) / REF;
+* ``<m>_rank_prob_ascu_pct``: null rank "top x%" = % of the null pairs (``in_<direction>_task``, ``label`` null,
+  same site type; ``n_null_ascu``) whose direction-signed ΔP = ALT - REF is >= the case's (losses rank -ΔP);
+* ``<m>_dlogit``, ``<m>_rank_logit_ascu_pct``: the same on the logit scale, logit(clip ALT) - logit(clip REF),
+  clip [eps, 1 - eps] (``--eps``; Methods: 1e-3 and 1e-4);
+* ``<m>_neglog10_rank``: -log10(max(rank_prob / 100, 1 / n_null_ascu)), the bar length of the rank panels.
 
-**Case exon** = the rank-0 (MANE) exon of the case dir's ``transcripts.tsv`` next to the lost site: ``sj_col``
-start -> exon end = ``sj_coord`` - 1; end -> exon start = ``sj_coord`` + 1 (exactly one, else exit 1). A variant
-lies in it iff its release ``region`` is ``exonic`` (checked).
-
-**Δ periodicity** (Fig. 1's exon recipe, helpers copied from ``fig2_exon_gain_and_bias/compute_periodicity_exon.py``
-+ a ``trim`` argument): window = transcript sense, ``trim`` nt left out at each end, cut to a multiple of 3 at
-its 3' end; S_3nt = ``score``, its shuffle mean = ``expected``, ``excess`` = score - expected. Mutant = the SNV
-applied to the exon's + strand bases (an intronic variant leaves the exon unchanged). Columns, trimmed
-(``trim`` 3, = Fig. 1): ``in_window``, ``{score,expected,excess}_{wt,mut}``, ``d_excess`` = excess_mut - excess_wt,
-``sat_pct`` = % of all 3 x W SNVs of the trimmed window whose Δ excess is <= the case's (scale context; NaN outside
-the window); the same with suffix ``_full`` for the untrimmed whole exon (``trim`` 0; ``sat_pct_full`` over the
-whole exon's SNVs).
-
-**Logit scale** per model (SpliceAI-LORIS ``loris_*``, SpliceAI ``spliceai_*``) at the case site, from the
-dataset row (``data/dataset/lcl427_rare.sites.tsv.gz``): ``ref``, ``alt``, ``rel_pct`` = 100 (ALT - REF) / REF,
-``dlogit`` = logit(clip ALT) - logit(clip REF), clip [eps, 1 - eps] (``--eps``, = ``audit_logit_pr.site_score``),
-and the null rank "top x%" (% of nulls scoring >= the case, direction-signed): ``rank_prob_pct`` on ALT - REF
-against 08's set (the site type's testable rare-headline nulls, ambiguous ones included), ``rank_logit_pct`` on
-Δlogit against that set and ``rank_logit_asc_pct`` against its ``ascertainable_<direction>`` nulls;
-``rank_prob_asc_pct`` (2026-11-20, last column of each model) on ALT - REF against those ascertainable nulls.
-``ascu`` columns (2026-11-20, appended after all the above): ``n_null_ascu`` + per model ``rank_prob_ascu_pct`` (ΔP)
-and ``rank_logit_ascu_pct`` (Δlogit) against the ascertainable nulls without a co-carried neighbour (``ambiguous``
-dropped) = Fig. 2h's loss-task negatives of the site type (``compute_pr.py --rows ascertainable``).
-
-Checks (log PASS / FAIL; any FAIL exits 1 after writing): the copied helpers re-score the first ``N_FIDELITY``
-exons of ``fig2_exon_gain_and_bias/data/compute.exact/opensplice.periodicity.exon.tsv`` (score, expected, excess to
-1e-12); per case: REF allele = genome; region exonic <=> in the case exon; Δ = 0 exactly for a variant outside the
-window (trimmed and full); dataset ALT - REF = ``case.json`` Δ (1e-3); prob null ranks = ``case.json`` (1e-12).
-
-Writes ``data/case_checks/<set>.tsv`` + ``<set>.<ts>.log`` (``--out-dir``).
-
-``--whole`` (2026-11-21): one periodicity block on the whole exon instead of the trimmed + ``_full`` pair: every
-base in transcript sense, no 3' cut (``exon_window_whole``), any length, scored with ``s3nt_whole`` /
-``shuffle_expectation_whole`` (copied from ``fig2_exon_gain_and_bias/compute_periodicity_exon.py``; = the old
-helpers when L % 3 = 0); columns keep the unsuffixed names (``in_window``, ``win_len``, ``{score,expected,excess}_
-{wt,mut}``, ``d_excess``, ``sat_pct`` over the whole exon's 3 x L SNVs). Fidelity against
-``fig2_exon_gain_and_bias/data/compute.exact.whole/opensplice.periodicity.exon.tsv``; default ``--out-dir``
-``data/case_checks.whole/``. The live ``data/case_checks/`` tables (incl. ``_full``) are not touched.
+Writes ``--out`` (TSV) + a log beside it.
+
+Usage::
+
+    python lcl/null_ranks.py --eps 1e-4 --out runs/lcl/null_ranks/ranks.eps1e-4.tsv
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -49,8 +30,6 @@
 from __future__ import annotations
 
 import argparse
-import fnmatch
-import json
 import logging
 import os
 import shlex
@@ -58,383 +37,149 @@
 import time
 from pathlib import Path
 
-import h5py
 import numpy as np
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
 sys.path.insert(0, str(HERE))
-sys.path.insert(0, str(HERE / "pipeline"))
-sys.path.insert(0, str(HERE / "audit_logit"))
-from audit_logit_pr import site_score  # noqa: E402
-from compute_pr import SIGN  # noqa: E402
+from compute_pr import MODELS, PREFIX, SIGN, expand  # noqa: E402
 from metrics import null_percentile  # noqa: E402
-from style import DATA, MODELS, PREFIX, expand  # noqa: E402
 
-LOGGER = logging.getLogger("case_checks")
-GENOME = Path(os.path.expanduser("~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"))
-FIDELITY = HERE.parent / "fig2_exon_gain_and_bias/data/compute.exact/opensplice.periodicity.exon.tsv"
-FIDELITY_WHOLE = FIDELITY.parent.with_name("compute.exact.whole") / FIDELITY.name  # --whole
-N_FIDELITY = 50
-TRIM = 3  # nt left out at each exon end (Fig. 1)
-COMPLEMENT = np.array([0, 4, 3, 2, 1], dtype=np.uint8)  # genome codes N/A/C/G/T = 0..4
-BASES = "NACGT"
-CASE_MODELS = {"cisplice": "loris", "base": "spliceai"}  # internal key -> output column prefix
+LOGGER = logging.getLogger("null_ranks")
+REPO = HERE.parent
+CASE_MODELS = {"loris": "loris", "base": "spliceai"}  # internal key -> output column prefix
+#: the four example cases of the rank panels
+CASES = ["MX1.chr21-41449295-G-A.donor_loss", "GMPR2.chr14-24236143-A-G.donor_loss",
+         "TRAPPC6A.chr19-45165188-T-C.acceptor_loss", "CDK10.chr16-89691436-T-A.acceptor_loss"]
 
 
 # --------------------------------------------------------------------------- #
-# copied from fig2_exon_gain_and_bias/compute_periodicity_exon.py (exon_window: + trim)
+# copied from audit_logit/audit_logit_pr.py
 # --------------------------------------------------------------------------- #
-def class_freq(codes: np.ndarray) -> np.ndarray:
-    """Per-window base fractions of each frame class.
+def logit(p: np.ndarray) -> np.ndarray:
+    """Log-odds of probabilities already clipped to (0, 1)."""
+
+    return np.log(p) - np.log1p(-p)
+
+
+def site_score(x: pl.DataFrame, prefix: str, score: str, eps: float) -> np.ndarray:
+    """Per-row change at the site (ALT vs REF) on the requested scale.
 
     Parameters
     ----------
-    codes
-        ``(n, L)`` codes 0..3, ``L`` a multiple of 3.
+    x : pl.DataFrame
+        Site rows with ``<prefix>_{ref,alt,delta}``.
+    prefix : str
+        Dataset column prefix of the model.
+    score : str
+        ``prob`` (ALT - REF) or ``logit`` (logit ALT - logit REF after clipping).
+    eps : float
+        Clip bound of the logit, [eps, 1 - eps].
 
     Returns
     -------
     np.ndarray
-        ``(n, 3, 4)``: ``[window, r, base]`` = fraction of positions ``i % 3 == r`` that
-        are ``base``.
-    """
-
-    n, L = codes.shape
-    if L % 3:
-        raise ValueError(f"window length {L} is not a multiple of 3")
-    onehot = codes[..., None] == np.arange(4, dtype=codes.dtype)
-    return onehot.reshape(n, L // 3, 3, 4).mean(1)
-
-
-def s3nt(codes: np.ndarray) -> np.ndarray:
-    """Per-window period-3 score ``sum_b sum_r (p_{b,r} - pbar_b)^2`` (``(n,)``)."""
-
-    p = class_freq(codes)
-    return ((p - p.mean(1, keepdims=True)) ** 2).sum((1, 2))
-
-
-def shuffle_expectation(codes: np.ndarray) -> float:
-    """Exact mean S_3nt of ``codes`` (0..3, length L a multiple of 3) over permutations.
-
-    Each frame class holds m = L / 3 positions drawn without replacement, so
-    ``Var(p_{b,r}) = pi_b (1 - pi_b) / m * (L - m) / (L - 1)`` and
-    ``E[S] = 3 sum_b Var(p_{b,r}) = 6 sum_b pi_b (1 - pi_b) / (L - 1)``.
-    """
-
-    pi = np.bincount(codes, minlength=4) / len(codes)
-    return float(6 * (pi * (1 - pi)).sum() / (len(codes) - 1))
-
-
-def exon_window(raw: np.ndarray, strand: str, trim: int = TRIM) -> np.ndarray:
-    """Genome codes (N/A/C/G/T = 0..4, + strand) of one exon -> its score window.
-
-    Transcript sense, without ``trim`` nt at each end (Fig. 1: 3), cut to a multiple of 3 at the 3' end.
-    """
-
-    if strand == "-":
-        raw = COMPLEMENT[raw[::-1]]
-    win = raw[trim:len(raw) - trim]
-    return win[:len(win) // 3 * 3]
-
-
-def s3nt_whole(codes: np.ndarray) -> np.ndarray:
-    """Per-window S_3nt for any length: ``sum_b sum_r (p_{b,r} - pi_b)^2`` (``(n,)``).
-
-    ``codes``: ``(n, L)`` codes 0..3. ``p_{b,r}`` = fraction of the positions ``i % 3 == r``
-    that are ``b`` (class sizes differ by <= 1 when L % 3 != 0); ``pi_b`` = the window's
-    composition. Equals ``s3nt`` when L % 3 = 0 (then ``pbar_b = pi_b``).
+        float64 change per row (higher = more gain).
     """
 
-    onehot = codes[..., None] == np.arange(4, dtype=codes.dtype)
-    pi = onehot.mean(1)
-    return sum(((onehot[:, r::3].mean(1) - pi) ** 2).sum(1) for r in range(3))
-
-
-def shuffle_expectation_whole(codes: np.ndarray) -> float:
-    """Exact mean ``s3nt_whole`` of ``codes`` (0..3, any length L >= 3) over permutations.
-
-    Class r holds ``m_r`` positions drawn without replacement, so
-    ``Var(p_{b,r}) = pi_b (1 - pi_b) / m_r * (L - m_r) / (L - 1)`` and
-    ``E[S] = (L sum_r 1/m_r - 3) / (L - 1) * sum_b pi_b (1 - pi_b)``.
-    """
-
-    L = len(codes)
-    m = np.array([len(range(r, L, 3)) for r in range(3)])
-    pi = np.bincount(codes, minlength=4) / L
-    return float((L * (1 / m).sum() - 3) / (L - 1) * (pi * (1 - pi)).sum())
-
-
-def exon_window_whole(raw: np.ndarray, strand: str) -> np.ndarray:
-    """Genome codes of one exon (+ strand) -> the whole exon in transcript sense (``--whole``)."""
-
-    return COMPLEMENT[raw[::-1]] if strand == "-" else raw
-
-
-def fetch(f: h5py.File, chrom: str, lo: int, hi: int) -> np.ndarray:
-    """Genome codes of ``chrom[lo:hi]`` (0-based, half-open, + strand)."""
-
-    ds = f[chrom]
-    assert isinstance(ds, h5py.Dataset)
-    return ds[lo:hi]
-
-
-def score_window(win: np.ndarray, whole: bool = False) -> dict[str, float]:
-    """Fig. 1's per-exon scores of one N-free window (genome codes 1..4).
-
-    ``whole``: ``s3nt_whole`` / ``shuffle_expectation_whole`` (any window length).
-    """
-
-    codes = win.astype(np.int8) - 1
-    if whole:
-        score, expected = float(s3nt_whole(codes[None])[0]), shuffle_expectation_whole(codes)
-    else:
-        score, expected = float(s3nt(codes[None])[0]), shuffle_expectation(codes)
-    return {"gc": float(np.isin(codes, (1, 2)).mean()), "score": score,
-            "expected": expected, "excess": score - expected}
+    if score == "prob":
+        return x[f"{prefix}_delta"].to_numpy().astype(np.float64)
+    ref = np.clip(x[f"{prefix}_ref"].to_numpy().astype(np.float64), eps, 1 - eps)
+    alt = np.clip(x[f"{prefix}_alt"].to_numpy().astype(np.float64), eps, 1 - eps)
+    return logit(alt) - logit(ref)
 
 
 # --------------------------------------------------------------------------- #
-def check_fidelity(f: h5py.File, whole: bool = False) -> bool:
-    """Re-score the first ``N_FIDELITY`` exons of the OpenSplice periodicity table (GRCh38) with the copies.
-
-    ``whole``: against ``FIDELITY_WHOLE`` with the whole-exon window and helpers.
-    """
-
-    path = FIDELITY_WHOLE if whole else FIDELITY
-    ref = pl.read_csv(path, separator="\t").head(N_FIDELITY)
-    worst, n_cut = 0.0, 0
-    for r in ref.iter_rows(named=True):
-        raw = fetch(f, r["chrom"], r["start"] - 1, r["end"])
-        win = exon_window_whole(raw, r["strand"]) if whole else exon_window(raw, r["strand"])
-        if len(win) != r["win_len"] or (win == 0).any():
-            LOGGER.info("check fidelity %s: window %d nt vs %d -> FAIL", r["exon_key"], len(win), r["win_len"])
-            return False
-        n_cut += len(win) % 3 > 0
-        s = score_window(win, whole)
-        worst = max(worst, *(abs(s[k] - r[k]) for k in ("score", "expected", "excess")))
-    ok = worst <= 1e-12
-    LOGGER.info("check fidelity: %d exons of %s (%s; %d with L %% 3 != 0) re-scored, max |diff| %.2g -> %s",
-                ref.height, path.name, path.parent.name, n_cut, worst, "PASS" if ok else "FAIL")
-    return ok
-
-
-def case_exon(case_dir: Path, rel: dict) -> dict:
-    """The rank-0 transcript's exon next to the lost site (``sj_col`` start: exon end = ``sj_coord`` - 1; end:
-    exon start = ``sj_coord`` + 1)."""
-
-    tx = pl.read_csv(case_dir / "transcripts.tsv", separator="\t")
-    ex = tx.filter((pl.col("rank") == 0) & (pl.col("feature") == "exon"))
-    hit = (ex.filter(pl.col("end") == rel["sj_coord"] - 1) if rel["sj_col"] == "start"
-           else ex.filter(pl.col("start") == rel["sj_coord"] + 1))
-    if hit.height != 1:
-        raise ValueError(f"{case_dir.name}: {hit.height} rank-0 exons next to {rel['sj_col']} {rel['sj_coord']}")
-    return hit.row(0, named=True)
-
-
-def saturation(win: np.ndarray, excess_wt: float, whole: bool = False) -> np.ndarray:
-    """Δ excess of every SNV of the window (3 x W; window codes 1..4, transcript sense; ``whole``: whole helpers)."""
-
-    out = []
-    for i in range(len(win)):
-        for b in range(1, 5):
-            if b != win[i]:
-                w = win.copy()
-                w[i] = b
-                out.append(score_window(w, whole)["excess"] - excess_wt)
-    return np.array(out)
-
-
-def periodicity(raw: np.ndarray, mut: np.ndarray, strand: str, offset: int | None,
-                trim: int, whole: bool = False) -> tuple[dict, bool]:
-    """WT / mutant window scores at one ``trim``; Δ must be 0 exactly when the variant is outside the window.
-
-    ``whole``: the whole exon (``exon_window_whole``, whole helpers; ``trim`` must be 0), unsuffixed columns.
-    Returns the columns (suffix ``_full`` for trim 0 without ``whole``) and the check result.
-    """
-
-    if whole:
-        assert trim == 0, "--whole has no trim"
-        w_wt, w_mut = exon_window_whole(raw, strand), exon_window_whole(mut, strand)
-    else:
-        w_wt, w_mut = exon_window(raw, strand, trim), exon_window(mut, strand, trim)
-    if (w_wt == 0).any() or (w_mut == 0).any():
-        raise ValueError("N in the exon window")
-    s_wt, s_mut = score_window(w_wt, whole), score_window(w_mut, whole)
-    in_win = offset is not None and trim <= offset < trim + len(w_wt)
-    d = s_mut["excess"] - s_wt["excess"]
-    ok = in_win or d == 0.0
-    sfx = "" if whole or trim == TRIM else "_full"
-    out = {f"in_window{sfx}": in_win, f"win_len{sfx}": len(w_wt)}
-    for k in ("score", "expected", "excess"):
-        out[f"{k}_wt{sfx}"], out[f"{k}_mut{sfx}"] = s_wt[k], s_mut[k]
-    out[f"d_excess{sfx}"] = d
-    out[f"sat_pct{sfx}"] = (float(100 * (saturation(w_wt, s_wt["excess"], whole) <= d).mean()) if in_win
-                            else float("nan"))
-    return out, ok
-
-
-def logit_ranks(row: pl.DataFrame, nulls: pl.DataFrame, direction: str, eps: float, c: dict,
-                models: dict[str, str] | None = None) -> tuple[dict, int]:
-    """REF / ALT / relative / logit change and the four null ranks per model; checks vs ``case.json``.
+# from case_checks.py (logit_ranks: the ascu ranks only, no case.json checks)
+# --------------------------------------------------------------------------- #
+def logit_ranks(row: pl.DataFrame, nulls: pl.DataFrame, direction: str, eps: float,
+                models: dict[str, str] | None = None) -> dict:
+    """REF / ALT / relative / logit change and the two null ranks per model.
 
     Parameters
     ----------
     row : pl.DataFrame
-        The case's dataset row (one row, ``<prefix>_{ref,alt,delta}`` of every model in ``models``).
+        The case's table row (one row, ``<prefix>_{ref,alt,delta}`` of every model in ``models``).
     nulls : pl.DataFrame
-        The site type's testable rare-headline nulls (08's set), with ``ascertainable_<direction>`` and
-        ``ambiguous``.
+        The task's null rows of the case's site type (= the source's ascertainable nulls without co-carried
+        neighbours, ``ascu``).
     direction : str
         ``gain`` or ``loss`` (sign of the ranks).
     eps : float
         Logit clip bound [eps, 1 - eps].
-    c : dict
-        The case's ``case.json`` (Δ and ΔP null rank per model, checked).
     models : dict, optional
         {internal model key: output column prefix}; default ``CASE_MODELS`` (LORIS, SpliceAI).
 
     Returns
     -------
-    tuple
-        The columns (``n_null``, ``n_null_asc`` + per model ``ref``, ``alt``, ``rel_pct``, ``dlogit``,
-        ``rank_prob_pct``, ``rank_logit_pct``, ``rank_logit_asc_pct``, ``rank_prob_asc_pct``; then ``n_null_ascu``
-        + per model ``rank_prob_ascu_pct``, ``rank_logit_ascu_pct``: the ascertainable nulls without ``ambiguous``
-        ones = Fig. 2h's negatives) and the number of failed checks.
+    dict
+        Per model ``ref``, ``alt``, ``rel_pct``, ``dlogit``; then ``n_null_ascu`` + per model
+        ``rank_prob_ascu_pct``, ``rank_logit_ascu_pct``.
     """
 
-    out, new, n_fail = {}, {}, 0
-    asc = nulls.filter(pl.col(f"ascertainable_{direction}"))
-    ascu = asc.filter(~pl.col("ambiguous"))
-    out |= {"n_null": nulls.height, "n_null_asc": asc.height}
+    out, new = {}, {}
+    ascu = nulls
     sign = SIGN[direction]
     for m, col in (models or CASE_MODELS).items():
         p = PREFIX[m]
         ref, alt = float(row[f"{p}_ref"][0]), float(row[f"{p}_alt"][0])
         d_case = sign * row[f"{p}_delta"].cast(pl.Float64).to_numpy()
-        prob = sign * nulls[f"{p}_delta"].cast(pl.Float64).drop_nans().to_numpy()
-        q_prob = null_percentile(d_case, prob)[0]
-        q_prob_asc = null_percentile(d_case, sign * asc[f"{p}_delta"].cast(pl.Float64).drop_nans().to_numpy())[0]
         q_prob_ascu = null_percentile(d_case, sign * ascu[f"{p}_delta"].cast(pl.Float64).drop_nans().to_numpy())[0]
         dl = site_score(row, p, "logit", eps)
-        qs = []
-        for nl in (nulls, asc, ascu):
-            s = site_score(nl, p, "logit", eps)
-            qs.append(null_percentile(sign * dl, sign * s[np.isfinite(s)])[0])
-        d_ok = abs(alt - ref - c["ranks"][m]["delta"]) < 1e-3
-        q_ok = abs(q_prob - c["ranks"][m]["null_percentile"]) <= 1e-12
-        n_fail += (not d_ok) + (not q_ok)
-        LOGGER.info("check %s ALT - REF %.4f vs case.json %.4f -> %s; prob null rank %.6g vs case.json %.6g -> %s",
-                    MODELS[m][0], alt - ref, c["ranks"][m]["delta"], "PASS" if d_ok else "FAIL", q_prob,
-                    c["ranks"][m]["null_percentile"], "PASS" if q_ok else "FAIL")
+        s = site_score(ascu, p, "logit", eps)
+        q_logit_ascu = null_percentile(sign * dl, sign * s[np.isfinite(s)])[0]
         out |= {f"{col}_ref": ref, f"{col}_alt": alt, f"{col}_rel_pct": 100 * (alt - ref) / ref,
-                f"{col}_dlogit": float(dl[0]), f"{col}_rank_prob_pct": 100 * q_prob,
-                f"{col}_rank_logit_pct": 100 * qs[0], f"{col}_rank_logit_asc_pct": 100 * qs[1],
-                f"{col}_rank_prob_asc_pct": 100 * q_prob_asc}
-        new |= {f"{col}_rank_prob_ascu_pct": 100 * q_prob_ascu, f"{col}_rank_logit_ascu_pct": 100 * qs[2]}
-    return out | {"n_null_ascu": ascu.height} | new, n_fail
+                f"{col}_dlogit": float(dl[0])}
+        new |= {f"{col}_rank_prob_ascu_pct": 100 * q_prob_ascu, f"{col}_rank_logit_ascu_pct": 100 * q_logit_ascu}
+    return out | {"n_null_ascu": ascu.height} | new
 
 
 def main() -> None:
     """CLI entry point."""
 
     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    ap.add_argument("--cases", required=True, help="cases.tsv (case_id, gene, case_dir relative to data/)")
-    ap.add_argument("--set", required=True, help="set name: output stem")
-    ap.add_argument("--dropped", default="", help="comma list of case_id globs flagged dropped (still computed)")
-    ap.add_argument("--dataset", default=str(DATA / "dataset" / "lcl427_rare.sites.tsv.gz"))
+    ap.add_argument("--cases", nargs="+", default=CASES,
+                    help="case ids <gene>.<chrom>-<pos>-<ref>-<alt>.<site_type>_<direction> (default: the 4 examples)")
+    ap.add_argument("--dataset", default=str(REPO / "data" / "lcl" / "lcl427_benchmark.tsv.gz"))
     ap.add_argument("--eps", type=float, default=1e-4, help="logit clip bound [eps, 1 - eps]")
-    ap.add_argument("--out-dir", default=None, help="default data/case_checks (--whole: data/case_checks.whole)")
-    ap.add_argument("--whole", action="store_true",
-                    help="one whole-exon periodicity block (no trim, no 3' cut; whole helpers) instead of trimmed + "
-                    "_full; fidelity vs compute.exact.whole; default --out-dir data/case_checks.whole")
+    ap.add_argument("--out", default=str(REPO / "runs" / "lcl" / "null_ranks" / "ranks.tsv"))
     args = ap.parse_args()
-    if args.out_dir is None:
-        args.out_dir = str(DATA / ("case_checks.whole" if args.whole else "case_checks"))
-    out = expand(args.out_dir)
-    out.mkdir(parents=True, exist_ok=True)
+    out = expand(args.out)
+    out.parent.mkdir(parents=True, exist_ok=True)
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
         logging.StreamHandler(sys.stdout),
-        logging.FileHandler(out / f"{args.set}.{time.strftime('%Y%m%d_%H%M%S')}.log")])
+        logging.FileHandler(out.with_name(f"{out.stem}.{time.strftime('%Y%m%d_%H%M%S')}.log"))])
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s | host: %s", os.getcwd(), os.uname().nodename)
 
-    cases = pl.read_csv(expand(args.cases), separator="\t")
     cols = [f"{PREFIX[m]}_{s}" for m in CASE_MODELS for s in ("ref", "alt", "delta")]
     x = pl.read_csv(expand(args.dataset), separator="\t", null_values=["NA"], columns=[
-        "variant_id", "strand", "site_type", "effect_pos", "label", "testable", "rare_headline",
-        "ascertainable_gain", "ascertainable_loss", "ambiguous", *cols]).filter(
-            pl.col("rare_headline") & pl.col("testable"))
-    LOGGER.info("%d cases (%s); %d testable rare-headline site rows; eps %g", cases.height, args.cases, x.height,
-                args.eps)
-    dropped = [g for g in args.dropped.split(",") if g]
-    rows, n_fail = [], 0
-    with h5py.File(GENOME, "r") as f:
-        n_fail += not check_fidelity(f, args.whole)
-        for r in cases.iter_rows(named=True):
-            case_dir = DATA / r["case_dir"]
-            with open(case_dir / "case.json") as fh:
-                c = json.load(fh)
-            rel, direction = c["release"], c["direction"]
-            if rel["kind"] != "snv":
-                raise NotImplementedError(f"{r['case_id']}: kind {rel['kind']} (SNVs only)")
-            g = BASES[fetch(f, rel["chrom"], rel["pos"] - 1, rel["pos"])[0]]
-            e = case_exon(case_dir, rel)
-            raw = fetch(f, rel["chrom"], e["start"] - 1, e["end"])
-            in_exon = e["start"] <= rel["pos"] <= e["end"]
-            offset = ((rel["pos"] - e["start"]) if e["strand"] == "+" else (e["end"] - rel["pos"])) if in_exon else None
-            mut = raw.copy()
-            if in_exon:
-                mut[rel["pos"] - e["start"]] = BASES.index(rel["alt"])
-            ok_ref, ok_region = g == rel["ref"], (rel["region"] == "exonic") == in_exon
-            LOGGER.info("== %s: %s %s, exon %s:%d-%d (%s, %d nt, %s), offset %s", r["case_id"], rel["region"],
-                        rel["site_type"], rel["chrom"], e["start"], e["end"], e["strand"], e["end"] - e["start"] + 1,
-                        e["transcript_id"], offset)
-            LOGGER.info("check REF %s = genome %s -> %s; region %s <=> in exon %s -> %s", rel["ref"], g,
-                        "PASS" if ok_ref else "FAIL", rel["region"], in_exon, "PASS" if ok_region else "FAIL")
-            n_fail += (not ok_ref) + (not ok_region)
-            per = {}
-            for trim in ((0,) if args.whole else (TRIM, 0)):
-                p, ok = periodicity(raw, mut, e["strand"], offset, trim, args.whole)
-                n_fail += not ok
-                sfx = "" if args.whole or trim == TRIM else "_full"
-                LOGGER.info("periodicity %s: in window %s (%d nt), excess WT %.5f -> mut %.5f, Δ %+.5f, sat "
-                            "pct %.1f%s", "whole exon" if args.whole else f"trim {trim}", p[f"in_window{sfx}"],
-                            p[f"win_len{sfx}"], p[f"excess_wt{sfx}"],
-                            p[f"excess_mut{sfx}"], p[f"d_excess{sfx}"], p[f"sat_pct{sfx}"],
-                            "" if p[f"in_window{sfx}"] else f"; check Δ = 0 outside -> {'PASS' if ok else 'FAIL'}")
-                per |= p
-            row = x.filter((pl.col("variant_id") == rel["variant_id"]) & (pl.col("strand") == rel["strand"])
-                           & (pl.col("site_type") == rel["site_type"]) & (pl.col("effect_pos") == rel["effect_pos"]))
-            if row.height != 1 or row["label"][0] != direction:
-                raise ValueError(f"{r['case_id']}: {row.height} dataset rows, label {row['label'].to_list()}")
-            nulls = x.filter((pl.col("label") == "null") & (pl.col("site_type") == rel["site_type"]))
-            lg, nf = logit_ranks(row, nulls, direction, args.eps, c)
-            n_fail += nf
-            LOGGER.info("logit (eps %g): %s", args.eps, " | ".join(
-                f"{MODELS[m][0]} {lg[f'{k}_ref']:.4f} -> {lg[f'{k}_alt']:.4f} ({lg[f'{k}_rel_pct']:+.1f}%), "
-                f"Δlogit {lg[f'{k}_dlogit']:+.3f}, top {lg[f'{k}_rank_prob_pct']:.3g}% prob / "
-                f"{lg[f'{k}_rank_logit_pct']:.3g}% logit / {lg[f'{k}_rank_logit_asc_pct']:.3g}% logit asc. / "
-                f"{lg[f'{k}_rank_prob_asc_pct']:.3g}% prob asc. / {lg[f'{k}_rank_prob_ascu_pct']:.3g}% prob asc. "
-                f"no neighbour (n {lg['n_null_ascu']})"
-                for m, k in CASE_MODELS.items()))
-            rows.append({"set": args.set, "case_id": r["case_id"], "gene": r["gene"],
-                         "dropped": any(fnmatch.fnmatch(r["case_id"], d) for d in dropped),
-                         "site_type": rel["site_type"], "direction": direction, "region": rel["region"],
-                         "kind": rel["kind"], "chrom": rel["chrom"], "pos": rel["pos"], "ref": rel["ref"],
-                         "alt": rel["alt"], "strand": e["strand"], "transcript_id": e["transcript_id"],
-                         "exon_start": e["start"], "exon_end": e["end"], "exon_len": e["end"] - e["start"] + 1,
-                         "in_exon": in_exon, "offset": offset, **per,
-                         f"ascertainable_{direction}_site": bool(row[f"ascertainable_{direction}"][0]), **lg})
+        "variant_id", "gene_name", "site_type", "label", "in_gain_task", "in_loss_task", *cols])
+    LOGGER.info("%d task rows (%s); eps %g", x.height, args.dataset, args.eps)
+    rows = []
+    for case_id in args.cases:
+        gene, var, case = case_id.split(".")
+        site_type, direction = case.split("_")
+        variant_id = var.replace("-", ":")
+        row = x.filter((pl.col("variant_id") == variant_id) & (pl.col("gene_name") == gene)
+                       & (pl.col("site_type") == site_type) & (pl.col("label") == direction))
+        if row.height != 1:
+            raise ValueError(f"{case_id}: {row.height} table rows")
+        nulls = x.filter(pl.col(f"in_{direction}_task") & (pl.col("label") == "null")
+                         & (pl.col("site_type") == site_type))
+        lg = logit_ranks(row, nulls, direction, args.eps)
+        for m, k in CASE_MODELS.items():
+            lg[f"{k}_neglog10_rank"] = -np.log10(max(lg[f"{k}_rank_prob_ascu_pct"] / 100, 1 / lg["n_null_ascu"]))
+        LOGGER.info("%s (n null %d, eps %g): %s", case_id, lg["n_null_ascu"], args.eps, " | ".join(
+            f"{MODELS[m][0]} {lg[f'{k}_ref']:.3f} -> {lg[f'{k}_alt']:.3f} ({lg[f'{k}_rel_pct']:+.1f}%), top "
+            f"{lg[f'{k}_rank_prob_ascu_pct']:.3g}% ΔP / {lg[f'{k}_rank_logit_ascu_pct']:.3g}% Δlogit "
+            f"{lg[f'{k}_dlogit']:+.3f}" for m, k in CASE_MODELS.items()))
+        rows.append({"case_id": case_id, "gene": gene, "variant_id": variant_id, "site_type": site_type,
+                     "direction": direction, "eps": args.eps, **lg})
     tab = pl.DataFrame(rows, infer_schema_length=None)
-    path = out / f"{args.set}.tsv"
-    tab.write_csv(path, separator="\t")
-    LOGGER.info("wrote %s (%d cases) in %.1f s", path, tab.height, time.time() - t0)
-    if n_fail:
-        LOGGER.error("%d check(s) FAILED", n_fail)
-        sys.exit(1)
-    LOGGER.info("all checks PASS")
+    tab.write_csv(out, separator="\t")
+    LOGGER.info("wrote %s (%d cases) in %.1f s", out, tab.height, time.time() - t0)
 
 
 if __name__ == "__main__":
```
