# `lcl/`: rare-variant evaluation in 427 lymphoblastoid cell lines (Extended Data Fig. 9a-e)

Precision-recall of SpliceAI-LORIS and SpliceAI for RNA-seq-called splice-site gains and losses of rare variants,
and the null ranks of the example variants, computed from the deposit table `data/lcl/lcl427_benchmark.tsv.gz`
(variant-site pairs of the two tasks, with the scores, labels and the bootstrap unit `rid`).

| file | what |
|---|---|
| `compute_pr.py` | per task (gain / loss; pooled and per site type): AP with ties (= sklearn average precision), the step PR curve, positive / negative site, variant-record and variant-id counts, and 2,000 paired bootstrap resamples (seed 0) of the variant records (`rid`) for each model's 95% CI and LORIS - SpliceAI (difference, 95% CI, two-sided bootstrap p) → `auprc.tsv`, `counts.tsv`, `pr_curves.tsv` + log in `--out-dir` (default `runs/lcl/compute_pr/`; ~2 min). Scores: gains rank ΔP = ALT - REF, losses -ΔP, at the candidate site |
| `metrics.py` | `RankTask` (weighted AP / curve, sorted once), `paired_bootstrap`, `null_percentile`, `holm` (verbatim copy of the analysis pipeline module) |
| `null_ranks.py` | per case variant and model: REF / ALT site probability, the null rank "top x%" = % of the task's unchanged pairs of the same site type (loss task: 28,502 acceptor / 29,315 donor pairs) with a direction-signed change at least as large, on ΔP and on the logit scale (`--eps`, Methods 1e-3 and 1e-4), and the bar length -log10(max(rank, 1/n)) → `--out` TSV + log (default: the four example cases MX1, GMPR2, TRAPPC6A, CDK10) |

Copied code: `MANIFEST.tsv` (source path + sha256), `PATCHES.md` (every change).

```bash
python lcl/compute_pr.py --rows ascertainable --out-dir runs/lcl/compute_pr
python lcl/null_ranks.py --eps 1e-4 --out runs/lcl/null_ranks/ranks.eps1e-4.tsv
python scripts/release/check_compute_lcl.py --data-dir data --work-dir runs/check_compute_lcl --fidelity-dir <dir>
```

## Bootstrap units

`rid` identifies a (variant, gene strand) record of the scoring input; rows sharing a `rid` are resampled
together. Each resample draws 396,627 records with replacement: all testable variant records of the scoring
input (`rid` 0-396,626), also the records without a row in the table (no candidate site in a task). That number is
not a column of the table; `compute_pr.py --n-var` defaults to it, and the CIs and p values reproduce only with it.

## Limits

- **Holm correction.** The manuscript applied Holm over two comparisons per task: SpliceAI-LORIS vs SpliceAI and
  vs SpliceAI2. SpliceAI2 is not released, so `compute_pr.py` reports the raw bootstrap p (`p_boot`) and leaves
  `p_holm` empty. In every row, the figure's Holm-adjusted p for SpliceAI equals its raw p: the SpliceAI2
  comparison has the smaller p (0.000) in each task, so Holm leaves the larger p unchanged (e.g. gains, P = 0.419).
- **Wider null sets.** The analysis also ranked the cases against all testable null pairs of the site type and
  against the ascertainable ones with co-carried neighbours; the deposit holds only the task rows, so
  `null_ranks.py` ranks against the task's null set (the one the figure uses).
- **Coverage and junction panels** (Extended Data Fig. 9b-e tracks, arcs, carrier / non-carrier usage) are drawn
  from per-case RNA-seq intermediates (alignments, junction counts) that are not public; out of scope here. The
  RNA-seq accessions are in `data/lcl/lcl427_rnaseq_accessions.csv` (Supplementary Data 1).
- The labels (gain / loss / unchanged) come from the RNA-seq calling pipeline of the analysis repository (Methods
  "Construction of the rare-variant dataset"), not included; the table carries the labels.

## Verification

`scripts/release/check_compute_lcl.py` runs both scripts on `data/` and compares with the analysis outputs and the
plot data: APs, CIs, differences, raw p, counts and every PR-curve point equal the analysis `compute_ascertainable/`
tables and the Extended Data Fig. 9a plot data at their 6 decimals (max |Δ| 0); the null ranks, set sizes, REF /
ALT and bar lengths equal the rank panels' `ranks.csv` / `bars.csv`, and the logit-scale ranks at both eps equal
the analysis rank table (max |Δ| 4.7e-7, the 6-decimal rounding of the sources).
