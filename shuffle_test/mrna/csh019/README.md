# csh019 — csh017 "p3nt" shuffles re-scored at the exact site (lab0)

**Why (2026-11-18).** The paper uses OpenSplice's exact-site readout: each site P is read at the
single annotated base (acceptor = first exon base, donor = last exon base), the lab scorer's
`--site-halfwidth 0`. csp052 / csp055 moved the OpenSplice R_del and benchmark panels to it,
but every shuffle score (R_shuffle = R_FS/FP) still came from csh017, which read the max within
±3 nt (`site_halfwidth=3` in its scorer logs). csh019 re-scores csh017 with the readout as the
only change, so every bias panel can show both halves under one rule (`.exact` / `.exact.v2`
figures; `cisplice-manuscript/figures/exact_inputs.SHUFFLE_P3NT`). Its lncRNA twin is csh020
(csh018 re-scored, `cisplice-manuscript/figures/supp_lncRNA-shuffle-control/data/scores/
csh020.shuffle_p3nt_exact/`); the extra arms' exact deletions are csp056.

**Design (identical to csh017 except the readout).** Same 591 exons, manifest, chunk orders
(`perms.tsv.gz`), seeds, 10 replicates, δ = 0, 9 `m3.*` groups and member names
(`fig1_shuffling_test/style.ARM_MEMBERS`); `manifest.margin3.plain.tsv` and `perms.tsv.gz`
here are symlinks to csh017's files (read-only). Scorer = the codon-shuffle skill's
`run_shuffle_test.py` and the csh010 driver `scripts/run_csh010_randi.sh`, both unchanged,
called with `SCORE_EXTRA += --site-halfwidth 0`.

**lab0 deviations from csh017 (randi A100 40 GB → lab0 RTX 5070 Ti 16 GB).**
- Every model runs in `~/opt/miniforge3/envs/torch` (torch 2.7.1+cu128, sm_120): lab0's
  `alphagenome` env is the JAX API client and its `splicetransformer` env a CPU torch 1.10.
- SpliceAI2 micro-batch 4 (`SAI2_MB`; 8 OOMs).
- SpliceTransformer through `spt_python.sh` → `spt_microbatch.py`, which chunks its 91-row fp32
  forward into `SPT_MB` = 8 rows (the full batch OOMs) and then runs the unchanged scorer.

## Layout

```
csh019.stopfree_plain_p3nt_exact/
 |- run_lane.sh                   # csh017's lanes 1-4, + --site-halfwidth $HW (0), lab0 paths
 |- queue_exact.sh                # lab0 GPU queue: csh019 / csp056 / csh020, SpliceAI2 last
 |- queue_exact.<ts>.log
 |- check_scores.py               # Phase-1b checks (shuffle: vs csh017 / csh018; del: csp056)
 |- spt_python.sh, spt_microbatch.py
 |- manifest.margin3.plain.tsv, perms.tsv.gz -> ../csh017.stopfree_plain_p3nt/
 |- m3.<group>/{tracks/shuffle_scores.parquet(+.log), metrics/*.tsv, run.<ts>.log}
 |- preflight/                    # exon 0, every lane, HW 3 and HW 0 (below)
 |- random_orders/                # check 2026-11-19: SpliceAI x3, random (stop-included) orders; own README
```

`m3.spliceai2_base/sai2.base.m02.fp32.pt` is a weight file uploaded there at 22:30 on
2026-11-18 (a copy of `analysis/spliceai2_ft/init/sai2.base.m02.fp32.pt`). The scorer never
reads it (lane 1 uses m01's `model.ckpt`); it was left in place.

## Commands (lab0, from `canonical-cohort/`)

```bash
R=csh019.stopfree_plain_p3nt_exact
bash $R/preflight/run_preflight.sh [lane ...]          # exon 0, HW 3 + HW 0, + checks
setsid nohup bash $R/queue_exact.sh > /dev/null 2>&1 &  # the whole queue (resumable)
STEPS="4 5" bash $R/queue_exact.sh                      # a subset of its steps
~/opt/miniforge3/bin/python $R/check_scores.py shuffle --new $R --old csh017.stopfree_plain_p3nt --arm-members
```

## Pre-flight (2026-11-18, `preflight/`, summary `preflight.summary.tsv`)

Every lane on exon 0 (191 nt; 91 rows per member), at HW 3 against csh017's stored randi rows of
that exon, and at HW 0 against HW 3. Max over the group's members (ensemble rows excluded):

| lane | group | members | HW 3 − csh017, original | all 91 rows | HW 0 − HW 3, original | 1-exon s | × 591 (h) | peak GB |
|---|---|---|---|---|---|---|---|---|
| 1 | spliceai2_base | 1 | 0 | 0 | 0 | 56.1 | 9.2 | 13.0 (mb 4) |
| 2 | alphagenome_ft_S16384 | 2 | 3.4e-5 | 4.0e-4 | 0 | 15.5 | 2.5 | 9.1 |
| 2 | alphagenome_S16384 | 1 | 3.7e-5 | 5.3e-4 | 0 | 10.5 | 1.7 | 9.1 |
| 3 | sptransformer | 1 | **1.6e-3** | 6.1e-3 | 0 | 3.5 | 0.6 | 15.5 (mb 16) |
| 3 | sptransformer_fullft | 1 | **1.1e-3** | 3.5e-3 | 2e-6 | 3.2 | 0.5 | 15.5 (mb 16) |
| 4 | spliceai_series | 17 | **1.08e-3** (Pangolin t4r1; others ≤ 7.8e-4) | 2.4e-3 | 0 | 1.8 | 0.3 | 2.3 |
| 4 | splicebert | 2 | 1.8e-4 | 1.2e-3 | 0 | 0.7 | 0.1 | 2.3 |
| 4 | joint_base | 1 | 8.7e-4 | 1.3e-3 | 0 | 0.6 | 0.1 | 2.3 |
| 4 | lncbase | 1 | 3.8e-5 | 2.3e-3 | 2.6e-5 | 0.5 | 0.1 | 2.3 |

- **HW 0 ≤ HW 3 on every member** (the exact base sits inside the ±3 window; ≤ 2.6e-5 is fp16
  run-to-run noise). **The lab0 envs and weights equal the randi runs**: SpliceAI2 (strict fp32,
  TF32 off) reproduces csh017 bit-for-bit; AlphaGenome to 4e-5; the SpliceAI series, Pangolin,
  SpliceBERT, joint and lncbase to ≤ 1.1e-3 (fp16 autocast across GPUs).
- **SpliceTransformer is not bit-stable.** The 1.1–1.6e-3 original-row gap is not a weight or
  env error: on lab0 itself, SPT_MB 8 vs 16 moves exon-0 P by up to 0.018. The model's Sinkhorn
  sort-net picks key buckets by a hard top-1 (`differentiable_topk`, `non_permutative=True`), so
  float noise from another batch size or GPU flips a bucket. Forcing cuBLAS TF32 on lab0
  (randi's torch 1.10 default) made the gap larger (2.9e-3 / 1.7e-2), so it is not TF32 either.
  The SpT ±3 → exact change below therefore mixes the readout with this per-row noise (mean
  |ΔP| 5.7e-4 / 1.2e-3 on exon 0); R_shuffle averages ~10^5 rows, so the statistic is stable.
- Micro-batches: AG 8 fits (9.1 GB); SpliceAI2 8 OOMs → 4 (13.0 GB); SpT full batch OOMs → 8
  (16 peaked at 15.5 GB on the shortest-window exon; SpT input = exon + 8,020 nt, up to 12,988).
- Estimated lab0 time (1-exon interval × 591): lane 4 ≈ 0.6 h, lane 3 ≈ 1.1 h, lane 2 ≈ 4.3 h,
  lane 1 (SpliceAI2) ≈ 9.2 h (≈ 3.6× the A100's 2.6 h).

## Runs

One lab0 GPU (RTX 5070 Ti 16 GB), `queue_exact.sh`, log `queue_exact.20261118_224911.log`
(started 2026-11-18 22:49), one step after another:

| step | groups / members | wall time | pre-flight estimate |
|---|---|---|---|
| csh019 lane 4 | `m3.spliceai_series`, `m3.splicebert`, `m3.joint_base`, `m3.lncbase` | 1606 s | 0.6 h |
| csh019 lane 3 | `m3.sptransformer`, `m3.sptransformer_fullft` | 5181 s | 1.1 h |
| csh019 lane 2 | `m3.alphagenome_ft_S16384`, `m3.alphagenome_S16384` | 7422 s | 4.3 h |
| csh019 lane 1 | `m3.spliceai2_base` | 9635 s | 9.2 h |
| csh020 (`run_control_exact.sh`) | spliceai, splicebert, pangolin, sptransformer, alphagenome | 92 + 124 + 438 + 1307 + 2253 s | |
| csh020 spliceai2 | 3 shards + merge | 3148 + 3148 + 3122 s | |
| csp056 SpliceBERT gtex2020 | 283,761 OpenSplice rows (`splicebert_ft/csp056.opensplice_exact/`) | 1221 s | |
| csp056 lncRNA-only s0–s4 + ens | 283,761 rows (`figures/extended_fig_lncRNA-only/data/scores/opensplice_exact/del/`) | 4822 s (run by hand from 23:17, beside lanes 3 / SpliceBERT: the queue's smoke gate failed, see below) | |
| csp056 SpliceAI2 m01 | 70,613 exon-body 1 / 3 nt rows (`spliceai2_ft/mpra-eval/csp056.opensplice_exact/`, `build_subset.py`), 8 shards | 19445 s (3.6 var/s; queue done 2026-11-19 14:59) | |

The lane estimates were the 1-exon interval × 591: lanes 1 and 2 ran 3.4× / 2.1× faster than
that (cause not checked), lane 3 30 % slower (SpT input = exon + 8,020 nt, and exon 0 is 191 nt).

**Score checks (`check_scores.py`, all PASS).** csh019 vs csh017, all 9 groups (`--arm-members`:
every `ARM_MEMBERS` weight in exactly one group): identical row keys, 591 exons, δ = 0 only, no
NaN, exact original P ≤ ±3 original P up to the noise envelope; SpliceAI2 max excess 0
(bit-identical). csh020 vs csh018, all 6 groups: the same (571 exons; SpliceAI2 again 0). The
queue's three expected FAILs (`csh019 check (lanes 2-4)`, `csh020 check (5 models)`: no
SpliceAI2 group yet; `csp056 lncbase smoke check`: the first gate asked max |d| ≤ 1e-3, and fp16
autocast + batch composition give 2.1e-3 at r 0.999999) were re-run by hand after the gate became
r ≥ 0.9999 / median |d| ≤ 1e-3 / max |d| ≤ 1e-2 (lncbase smoke: median 4.3e-4, max 2.1e-3, PASS).
Deletions: 283,761 rows per member (SpliceAI2: 70,613), unique keys, no NaN,
`ref_mismatch=0`, `site_halfwidth=0` (SpliceAI2: all 8 shard provenance lines), ensemble = member mean (lncbase: max |d| 0); HW-3 smokes vs
the stored ±3 files: SpliceBERT max |d| 0, SpliceAI2 3.9e-4 (8 rows, r 1.000000).

**Where the readout moves P.** Exact original P falls more than 0.01 below the ±3 value (the
model's peak sits off the annotated base, e.g. NAGNAG acceptors) on ≤ 1 % of (exon, member) rows,
acceptors only: SpliceAI series 51 / 10,047, every other group 0–5 (min −0.37); donors 0 (one
SpliceTransformer fullFT row at −0.012). Every other row keeps its ±3 value (the window max is
the annotated base), so R_FS/FP barely moves.

## Results: R_FS/FP ±3 (csh017) → exact (csh019)

R_FS/FP = mean m(4, 5, 7, 8) / mean m(3, 6) [95 % exon-bootstrap CI], from the figure dumps
(`trend_report.py` → `trend_report/`; fig1 6-model ladders, fig2 FT-pair ladders, joint /
lncRNA-only ladders).

| model | donor ±3 | donor exact | acceptor ±3 | acceptor exact |
|---|---|---|---|---|
| SpliceAI | 1.617 [1.54, 1.70] | 1.617 [1.54, 1.70] | 1.491 [1.43, 1.56] | 1.493 [1.43, 1.57] |
| SpliceAI2 | 1.662 [1.59, 1.74] | 1.662 [1.59, 1.74] | 1.751 [1.68, 1.83] | 1.749 [1.68, 1.83] |
| Pangolin | 1.606 [1.55, 1.67] | 1.604 [1.55, 1.67] | 1.649 [1.58, 1.72] | 1.645 [1.58, 1.71] |
| AlphaGenome | 1.304 [1.25, 1.36] | 1.304 [1.25, 1.36] | 1.381 [1.32, 1.45] | 1.380 [1.32, 1.45] |
| SpliceBERT | 2.295 [2.15, 2.45] | 2.294 [2.15, 2.45] | 3.124 [2.85, 3.46] | 3.123 [2.85, 3.46] |
| SpliceTransformer | 1.684 [1.60, 1.78] | 1.683 [1.60, 1.78] | 2.090 [1.94, 2.26] | 2.086 [1.94, 2.25] |
| SpliceAI-LORIS (FRESP) | 1.058 [1.03, 1.09] | 1.058 [1.03, 1.09] | 1.069 [1.04, 1.09] | 1.069 [1.04, 1.09] |
| Pangolin-LORIS | 1.053 [1.02, 1.09] | 1.053 [1.02, 1.09] | 1.112 [1.09, 1.14] | 1.112 [1.09, 1.14] |
| AlphaGenome base (local) | 1.304 [1.25, 1.36] | 1.304 [1.25, 1.36] | 1.381 [1.32, 1.45] | 1.380 [1.32, 1.45] |
| AlphaGenome-LORIS | 1.273 [1.22, 1.33] | 1.273 [1.22, 1.33] | 1.309 [1.25, 1.38] | 1.308 [1.25, 1.38] |
| SpliceBERT-LORIS | 1.091 [1.06, 1.12] | 1.091 [1.06, 1.12] | 1.176 [1.14, 1.21] | 1.175 [1.14, 1.21] |
| SpliceTransformer-LORIS (fullFT) | 1.469 [1.42, 1.52] | 1.469 [1.42, 1.52] | 1.554 [1.49, 1.62] | 1.550 [1.49, 1.62] |
| joint base (csp038 s0) | 1.282 [1.23, 1.33] | 1.281 [1.23, 1.33] | 1.390 [1.33, 1.46] | 1.391 [1.33, 1.46] |
| lncRNA-only (csp040 s0) | 0.986 [0.96, 1.01] | 0.986 [0.96, 1.01] | 1.026 [1.00, 1.05] | 1.025 [1.00, 1.05] |

Max |ΔR| over all 28 arm × site cells: 0.004 (SpliceTransformer acceptor, Pangolin acceptor).

Paired ΔR (LORIS − base) per site, ±3 → exact (donor / acceptor): SpliceAI −0.559 → −0.559 /
−0.421 → −0.423, Pangolin −0.552 → −0.551 / −0.537 → −0.534, AlphaGenome −0.031 → −0.031
(p = 0.008 both) / −0.072 → −0.071, SpliceBERT −1.204 → −1.203 / −1.948 → −1.948,
SpliceTransformer −0.215 → −0.215 / −0.536 → −0.536 (all others p < 0.001 both). Pooled over
sites (`fig2_shuffle_bias/data/summary.p3nt[.exact]`): SpliceAI −0.491 → −0.492, Pangolin −0.541 →
−0.538, AlphaGenome −0.048 → −0.048, SpliceBERT −1.448 → −1.448, SpliceTransformer −0.340 →
−0.341 (p < 0.001 both); mRNA-FT control −0.012 → −0.012 (p = 0.454 → 0.438).

lncRNA control (csh018 → csh020, pooled sites, 6 base models): mRNA cohort 1.338–2.583 →
1.338–2.582, lncRNA 1.021–1.216 → 1.021–1.216, CPC2-free 0.948–1.052 → 0.948–1.052 (CI ∋ 1 in
5 / 6 both); max |ΔR| 0.002.

**Every conclusion holds; nothing flips.** Base R > 1 (CI lower bound) for all six models at
both sites; LORIS lowers R in every pair (same significance); mRNA-FT does not; joint in between;
lncRNA-only ≈ 1; lncRNA cohorts ≈ 1 vs coding > 1. 0 flips of "CI > 1" or of the pooled ΔR sign /
significance between readouts (`trend_report/trend.md`). The paired ΔR moves ≤ 0.004, because the
few shifted-peak rows (above) sit in both arms of a pair.
