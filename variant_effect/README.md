# variant_effect/ — exact-site variant-effect prediction on the MPRA benchmarks

Code that produced every variant score the manuscript's benchmark figures read (OpenSplice,
MFASS, Vex-seq, MaPSy, FAS exon 6), for the five base / LORIS (lncRNA fine-tuned) pairs:
SpliceAI, Pangolin, AlphaGenome-16k, SpliceTransformer, SpliceBERT (+ the SpliceAI control arms of
Fig. 2c: mRNA-FT and lncRNA-FT (matched), joint training). Code only: no predictions, no weights.

**Readout (the only one shipped).** Per variant and model,
`score = (P_donor(ALT) − P_donor(REF)) + (P_acceptor(ALT) − P_acceptor(REF))`, inclusion-positive,
with each P read at the single annotated base of the assayed exon (acceptor = first exon base,
donor = last exon base). When a deletion removes that base, ALT = 0. This is OpenSplice's own
rule and the lab scorers' `--site-halfwidth 0`. The ±3 window-max readout (the scorers' former
default) and the FAS ±50 max-Δ screen are not in this release: every shipped scorer defaults to
0 and rejects any other value (`PATCHES.md`). Ensembles = float64 mean of the member scores.

Every file below `scorer/`, `splicebert/`, `pangolin_base/`, `rescore/`, `fas_csp059/`,
`controls/` and `caches/` is a copy of the analysis code that ran (`MANIFEST.tsv`: source path +
sha256 of source and copy; unpatched copies are byte-identical). Patched files and their diffs:
`PATCHES.md`. All `.py` files byte-compile under the torch env (Python 3.11). The four files at
the top of `variant_effect/` (next section), `controls/matched_ft/compute_controls.py` and the
folder READMEs are new, written for the release (`MANIFEST.tsv` `patched` = `new`).

## Re-scoring a table: `score_variants.py`

One scorer for every benchmark and model. It re-computes the score of any release table
(`data/predictions/<benchmark>.tsv.gz`) for one model arm per call. It reads only the key (first
column) and the scorer columns `chrom, pos, ref, alt, strand, acceptor_pos, donor_pos` (1-based,
forward-strand VCF alleles on the table's genome build). The output goes to its own file: key,
`score`, `dP_donor`, `dP_acceptor`, `donor_ref`, `donor_alt`, `acceptor_ref`, `acceptor_alt`
(member means) and `score.<member>`, with a log beside it.

```
bash variant_effect/run_scores.sh mapsy all                    # every arm -> runs/score_variants/mapsy/<arm>.tsv.gz
bash variant_effect/run_scores.sh opensplice spliceai.loris --keys keys.txt    # a subset of rows
bash variant_effect/run_equivalence.sh vexseq                  # sample re-score vs the stored columns
python variant_effect/score_variants.py --help                 # one call, all options
```

| file | role |
| --- | --- |
| `score_variants.py` | the scorer: one table x one arm (`--model`, `--ckpt` members, `--geometry` for SpliceBERT) |
| `run_scores.sh` | the calls per benchmark x arm: genome (OpenSplice / Vex-seq / FAS GRCh38, MaPSy / MFASS GRCh37), SpliceBERT geometry (site-centred 900 nt for OpenSplice / MFASS, variant-centred 1,024 nt for Vex-seq / MaPSy / FAS), weights |
| `check_equivalence.py` | `sample` (fixed sample keys per table) and `compare` (new vs stored score and per-site ΔP) |
| `run_equivalence.sh` | sample, score, compare for the arms whose stored scores are kept |

**Variant model.** The alleles are trimmed of their shared prefix and suffix (this also turns the
padded Vex-seq MNVs, e.g. CT>GT, into SNVs). A site keeps its coordinate before the change and on
a substituted base, is deleted inside a removed block (P^ALT = 0) and shifts by
len(alt) − len(ref) after the change. Windows and site indices are those of the scorers that made
the manuscript's scores: the lab scorer (`scorer/score_mpra_variants.py`, deletions), its
insertion items (`scorer/score_mpra_insertions.py`) and the native SpliceBERT scorer
(`splicebert/native_csp040/pipeline/score_native.py`). `tests/test_score_variants.py` checks them
against those scorers' own functions, window by window.

**Two differences from the analysis scorers.**

* A site outside the variant-centred output window is scored in a window centred on the site.
  The analysis scorers clamped its index to the window edge, which read P at the wrong base (11
  MaPSy rows, SpliceTransformer and SpliceBERT: |dist| up to 2,378 nt).
* fp32 models (Pangolin base, AlphaGenome, SpliceTransformer) run in strict fp32. The analysis
  scorers ran with TF32 convolutions (PyTorch's default on Ampere and newer GPUs), which moved
  the stored SpliceTransformer scores by up to 0.1 per variant from a strict-fp32 re-score
  (4-27 % of the OpenSplice, Vex-seq, FAS and MaPSy rows by more than 2e-3, depending on
  benchmark and arm). Strict fp32 on the GPU
  matches CPU fp32 to about 3e-4 and is stable from run to run.

**Checked against the stored scores** (`run_equivalence.sh`; samples: OpenSplice 3,975 rows
stratified by mutation type × strand × region, plus every GNAO1_e2 row and 200 site-deleting
deletions; Vex-seq all 2,055; FAS 1,500; MaPSy 1,000). Every SpliceAI, Pangolin, AlphaGenome and
SpliceBERT cell matches its stored score and per-site ΔP on every sampled row: |Δ| ≤ 1.8e-3, and
Spearman ρ ≥ 0.9999 per site. SpliceTransformer fails the check on every benchmark, only through
the TF32 noise above: on MFASS rows whose GRCh37 and GRCh38 windows are identical, the other
arms differ by ≤ 1.8e-3 and SpliceTransformer by up to 0.075. The cells that ship
`score_variants.py` output instead of the stored scores are listed in `data/README.md`
("Copied, replaced, versioned").

**Weights.** LORIS arms: `model_weights/`. Base arms (`run_scores.sh` stops if their variable is
unset): the upstream Pangolin repository (`PANGOLIN_ROOT=<checkout>`, v2 nets) and the published
weights of the other four converted to loris_core checkpoints, all in one folder
`BASE_WEIGHTS=<dir>` (run from the repo root, `PYTHONPATH=.`; `score_variants.py` checks each
checkpoint's `model_class`):

| file in `$BASE_WEIGHTS` | built with |
| --- | --- |
| `spliceai_m{1..5}.init.pt` | `finetune/spliceai/convert_spliceai_official.py --official-repo <dir with pytorch_model.py + models/spliceai{1..5}.h5> --out-dir $BASE_WEIGHTS` |
| `ag.head.S16384.F4096.fp32.init.pt` | `finetune/alphagenome/build_init.py --modes head --sequence-length 16384 --flank 4096 --compute fp32 --out-dir $BASE_WEIGHTS` |
| `SpliceBERT.SpliceAI-GTEx.{2020..2024}.ckpt.pt` | `finetune/splicebert/convert_gtex_splicebert.py --base-model <SpliceBERT.1024nt> --src-dir <SpliceBERT.SpliceAI-GTEx.<year>.pt dir> --out-dir $BASE_WEIGHTS` |
| `sptransformer.frozen.init.pt` | `finetune/sptransformer/convert_sptransformer.py --base-ckpt <SpTransformer_pytorch.ckpt> --arms frozen --out-dir $BASE_WEIGHTS` |

AlphaGenome (base and LORIS) also needs the AlphaGenome-PyTorch weights (`$ALPHAGENOME_WEIGHTS`).

## Which code scored what

| backbone (base / LORIS) | OpenSplice SNV + del | MFASS, Vex-seq, MaPSy | FAS exon 6 (7,918 variants) |
| --- | --- | --- | --- |
| SpliceAI (`spliceai.base.m1-5` / `spliceai.lncrnaFT.m1-5`) | `scorer/score_mpra_variants.py` via csp052 `tasks.opensplice.tsv` 0–7 | `rescore/csp049/run_score.sh` (lab scorer; Vex-seq SNVs: frozen `score_variants.py`; Vex-seq g2: `score_mpra_insertions.py`) | csp059 task 3 (`score_mpra_insertions.py`) |
| Pangolin-LORIS (`pangolin.lncrnaFT.r{1-3}t{0,2,4,6}`) | lab scorer, csp052 tasks 8–15 | csp052 `tasks.small.tsv` (+ `tasks.small.fix.tsv`) | csp059 task 24 |
| Pangolin base (published v2, 12 nets) | stored official-v2 bundle (see "Pangolin base" below); GNAO1_e2 rows: `rescore_gnao1/run_pangolin.sh` | MFASS / Vex-seq: stored official bundles; MaPSy: `pangolin_base/mapsy_pangolin_matched/` | csp059 task 21 (`score_pangolin_refalt.py`) |
| AlphaGenome-16k (`ag.base.S16384` / `ag.decFT.lr5e-4.S16384`) | lab scorer (`--window 8192`), csp052 tasks 32–47 | csp052 small tasks | csp059 task 25 |
| SpliceTransformer (`spt.base` / `spt.fullFT.lr1e-4`) | lab scorer (`--window 1000`), csp052 tasks 16–31 | csp052 small tasks | csp059 task 26 |
| SpliceBERT (`splicebert.base.{2020..2024}` / `splicebert.lncrna` = csp040 `mlm-mrna-lncrna-ft.{2020..2024}`) | native 900/300 scorer (`splicebert/native_csp0{33,40}`), column `score_exact`; GNAO1_e2 rows: `rescore_gnao1/run_splicebert.sh` | MFASS: native `score_exact`; Vex-seq / MaPSy: SpliceBERT lab scorer via csp052 small tasks | csp059 task 24 (`score_mpra_insertions.py --scorer splicebert`) |
| controls: SpliceAI mRNA-FT / lncRNA-FT (matched, `spliceai.novmrnaFT.m1-5` / `spliceai.novlncFT.m1-5`) | `controls/matched_ft/run_mpra_eval.sh` (csp060, randi) | `controls/matched_ft/score_small.sh` (MFASS GRCh38: `run_mpra_eval.sh`) | `controls/matched_ft/score_small.sh` (`fas`) |
| controls: joint training (`joint-base.s0-s4`) | `controls/joint_training/score_arms.sh` (csp055) | `controls/joint_training/score_arms_small.sh` | csp059 task 29 |

AlphaGenome and SpliceTransformer have no scorer of their own: `scorer/score_mpra_variants.py`
loads their loris_core checkpoints through `loris_core.train.checkpoint.load_model` (the vendored
`loris_core/` package at the repo root), with the window geometry of each model (`--window`).

## Layout

```
variant_effect/
 |- scorer/                         shared scorers
 |   |- score_mpra_variants.py      lab scorer ("SMV"): SpliceAI / Pangolin / AG / SpT checkpoints, SNVs + deletions
 |   |- score_mpra_insertions.py    SMV or the SpliceBERT lab scorer + insertion items (Vex-seq g2, FAS)
 |   |- ensemble_predictions.py     <arm>.ens.tsv = member mean
 |   `- loris_spliceai_series/   frozen SpliceAI-series release (model/ + manifest.json + scripts/score_variants.py)
 |- splicebert/
 |   |- score_mpra_variants.py      SpliceBERT lab scorer (1,024-nt variant-centred window)
 |   |- native_csp033/pipeline/     native 900/300 scorer + randi sbatch, base GTEx x5 on OpenSplice
 |   |- native_csp040/pipeline/     native 900/300 scorer + randi sbatch, LORIS x5 on OpenSplice + both arms on MFASS
 |   `- csp056/score_exact.sh       exact OpenSplice deletions of the SpliceBERT GTEx 2020 single net (bias R_del)
 |- pangolin_base/
 |   |- score_opensplice_pangolin_official.py  official-v2 OpenSplice scorer (from tsplice; deletion half + GNAO1_e2 fix)
 |   |- pangolin_orig.py            published Pangolin nets as single-track members
 |   `- mapsy_pangolin_matched/     MaPSy Pangolin v2 exact scores (run.sh, scripts/score_site_probs.py, aggregate_protocols.py)
 |- rescore/
 |   |- csp049/run_score.sh         SpliceAI base + LORIS, every small set (exact arm)
 |   `- csp052/                     exact re-score of every FT pair (randi): manifest/task builders, task tables, sbatch,
 |                                  shard merge, GNAO1_e2-fixed OpenSplice table (inputs/), GNAO1_e2 re-scores (rescore_gnao1/)
 |- fas_csp059/                     FAS (all models) + exact REF / ALT of Pangolin base and SpliceBERT native (randi)
 |- controls/
 |   |- matched_ft/                 matched mRNA-FT / lncRNA-FT controls (csp060): scorers, metric code, Supp. Table 1
 |   `- joint_training/             joint-training control (csp055 exact scores)
 |- caches/                         build the exact-site caches the --exact figure code reads
 `- metrics/                        figure metric code (mirror of cisplice-manuscript/figures/, subset) + exact_inputs.py path map
```

## Paths, environments, weights

The launchers (`*.sh`, `*.sbatch`, task tables, cache builders) keep the data paths they ran with
(variant tables, checkpoints, run folders in the analysis repos); their code paths point at this
repository's copies: `CODE_DIR` (default: the repository root, from the script's location; the
`*.sbatch` files read their own path from Slurm), and the `scorer` / `script` columns of the task
tables are repo-relative paths that the sbatch resolves against it. Pangolin comes from
`$PANGOLIN_ROOT`. Every such change is a `PATCHES.md` entry. Abbreviations below: `$C` = `~/Documents/cisplice/cisplice`
(analysis repo; lab0 `/data1/Documents/cisplice/cisplice`), `$M` =
`~/Documents/cisplice/cisplice-manuscript`, `$W` =
`$C/analysis/spliceai-pangolin_FT/csp049.exact_site_readout`. Where they live in the analysis repos:

| release | original location |
| --- | --- |
| `scorer/score_mpra_variants.py`, `ensemble_predictions.py` | `$C/analysis/spliceai-pangolin_FT/pipeline/` |
| `scorer/score_mpra_insertions.py` | `$M/figures/fig2_mfass_vexseq_mapsy/` |
| `scorer/loris_spliceai_series/` | `$C/.claude/skills/cisplice_spliceai_series/` (csp052 used the identical copy `$W/vendor/loris_spliceai_series/`) |
| `splicebert/score_mpra_variants.py` | `$C/analysis/splicebert_ft/pipeline/` (= `csp040.mlm-mrna-lncrna-ft/pipeline/lab/score_mpra_variants.py`, same md5 957b5b01) |
| `splicebert/native_csp033/`, `native_csp040/`, `csp056/` | `$C/analysis/splicebert_ft/{csp033.gtex_native_opensplice,csp040.mlm-mrna-lncrna-ft,csp056.opensplice_exact}/` |
| `pangolin_base/mapsy_pangolin_matched/` | `$C/analysis/mapsy_benchmark/pangolin_matched/` (`scripts/compare_smoke.py`: `$C/analysis/mapsy_benchmark/scripts/`) |
| `pangolin_base/score_opensplice_pangolin_official.py` | `/data1/Documents/tsplice/scripts/` (= `$W/figures_exact/vendor/`) |
| `rescore/csp049/run_score.sh` | `$W/` |
| `rescore/csp052/` | `$W/rescore/`, `$W/inputs/make_fixed_refined.py`, `$W/figures_exact/rescore_gnao1/` |
| `fas_csp059/` | `$M/figures/supp_logit_scale/csp059.refalt_exact/` (`make_inputs.py`: `$M/figures/extended_fig_del1v3_fas/`) |
| `controls/joint_training/`, `controls/matched_ft/compute_*_arms.py` | `$M/figures/extended_fig_training_arms/` |
| `controls/matched_ft/` (other files) | `$C/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/` (`evaluate_mpra.py`: `$C/.claude/skills/cisplice_evaluate_variant_effects_mpra/scripts/`) |
| `caches/` | `$W/figures_exact/` (`assign_deletion_frame.py`: `$C/analysis/spliceai-pangolin_FT/pipeline/`; `stop_gain.py`: `$M/figures/fig1_1nt3nt_deletions/`) |
| `metrics/` | `$M/figures/` (`exact_inputs.py`, `fig2_*`, `supp_logit_scale/{sources,compute_logit}.py`); `helpers/` = `$C/analysis/{spliceai-pangolin_FT/performance-by-variant-type,mapsy_benchmark}/scripts/`; `partition/` = `$C/.claude/skills/cisplice_partition_variants/` and `$W/vendor/legacy_partition_a3d3/` |

Python imports between the bundled files were re-pointed at the bundled copies (`PATCHES.md`), so
the scorers run from this tree with `PYTHONPATH=<repo root>` (for `import loris_core`). Data paths
(variant tables, checkpoints, stored scores) are unchanged.

Environments: lab0 `~/opt/miniforge3/envs/torch` (torch 2.7.1+cu128; SpliceAI, Pangolin,
SpliceBERT, joint / matched controls) and `~/opt/miniforge3/bin/python` (polars, CPU steps);
randi `~/opt/miniforge3.202511/envs/{torch,alphagenome,splicetransformer}` (`csp052.sbatch` /
`csp059.sbatch` pick one per task, column `env`), with
`ALPHAGENOME_WEIGHTS=<alphagenome-pytorch>/weights/model_all_folds.safetensors`.

Weights (not included):
- SpliceAI-LORIS `$C/analysis/spliceai-pangolin_FT/spliceai.ss-class.FT/lncrna/m{1-5}/best.pt` (=
  the release's `model_weights/`, `/data0/models/spliceai-loris/v0.1`); SpliceAI base
  `.../init/spliceai_m{1-5}.init.pt`, converted from the published SpliceAI `spliceai{1-5}.h5`.
  The frozen release resolves handles through `scorer/loris_spliceai_series/manifest.json`
  (`rel_path`, sha256; see its `weights/README.md`).
- Pangolin-LORIS `.../pangolin.ss-class.FT/lncrna/r{1-3}t{0,2,4,6}/best.pt`; Pangolin base = the
  published `pangolin/models/final.{1-3}.{0,2,4,6}.3.v2` of the upstream Pangolin repo.
- AlphaGenome base head `$C/analysis/alphagenome_ft/init/ag.head.S16384.F4096.fp32.init.pt` (+ the
  AlphaGenome-PyTorch weights above), LORIS `.../csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384/best.lncrna.fp32.pt`.
- SpliceTransformer base `$C/analysis/sptransformer_ft/init/sptransformer.frozen.init.pt`, LORIS
  `.../csp045.sptransformer_lncRNA_LoRA-full/runs/full.lr1e-4/best.lncrna.pt`.
- SpliceBERT base = SpliceBERT-analysis GTEx nets `SpliceBERT.SpliceAI-GTEx.{2020..2024}`
  (native: `.pt` in `models/`, next to the SpliceBERT authors' flash-attention model file
  `splicebert_model.py` that the native scorer imports from `--model-dir`; lab scorer:
  `splicebert/gtex_wrapped/*.ckpt.pt`), LORIS = csp040
  `csp040.{y}.pt` (native) / `ckpt_flank0/csp040.seed{y}.flank0.ckpt.pt` (lab scorer).

## Variant tables (inputs)

| set | table | rows | genome |
| --- | --- | --- | --- |
| OpenSplice | `$W/inputs/opensplice.refined.GRCh38.csp052.tsv` = `cisplice-data/.../opensplice.refined.GRCh38.tsv` with the GNAO1_e2 donor fixed (`rescore/csp052/inputs/make_fixed_refined.py`; only that exon's 777 rows differ) | 306,343 SNVs (`--subset snv`) + 283,761 deletions of 1 / 3 / 6 / 21 nt (`--subset indel`), 599 exons | GRCh38 |
| MFASS | `cisplice-data/data/benchmark-MPRA/mfass.refined.GRCh38.tsv` (`mfass`) + `$M/figures/fig2_mfass_vexseq_mapsy/data/scores/full_set/inputs/mfass.grch37.tsv` (`mfass_g37`, 141 rows) | 27,733 + 141 | GRCh38 / GRCh37 |
| Vex-seq | SNVs/MNVs `performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv`; deletions `mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv`; g2 (`full_set/inputs/vexseq.g2.tsv`: 50 SNVs + 75 deletions + 9 insertions + 1 twin) | 1,971 / 75 / 135 | GRCh38 |
| MaPSy (CAGI5) | `$C/data/MaPSy/mapsy.hg19.tsv` | 5,698 | GRCh37 |
| FAS exon 6 | `fas_csp059/make_fas_input.py` -> `csp059.refalt_exact/inputs/fas.refined.GRCh38.tsv` (189 substitutions, 1,985 deletions, 5,744 insertions); 1 / 3 nt subset `extended_fig_del1v3_fas/data/scores/inputs/fas_del1v3.tsv` (124) | 7,918 | GRCh38 |

Output of every scorer: one TSV per member, `<key>, score, donor_delta, acceptor_delta,
donor_ref, donor_alt, acceptor_ref, acceptor_alt` (native SpliceBERT: `variant_id, score,
score_exact, ...`; official Pangolin: wide `<net>__exon_site_score` etc.), + `<arm>.ens.tsv`.

## Manuscript runs (command lines recovered from the run logs)

**1. SpliceAI base + LORIS, small sets — csp049** (lab0, 2026-11-12; `$W/logs/queue_small.sh`,
per-set `scores/<set>/exact/logs/run_score.<ts>.log`, `cmd=run_score.sh <set> exact LIMIT= BATCH=16 WORKERS=8`):
```bash
cd $W
for ds in vexseq_snv vexseq_del vexseq_g2 fas_del mapsy mfass_g37 mfass; do BATCH=16 bash run_score.sh "$ds" exact; done
```
Outputs `$W/scores/<set>/exact/preds/spliceai.{base,lncrnaFT}.m{1-5}.tsv` + `.ens.tsv`. (csp049's own
OpenSplice exact run, `BATCH=64 bash run_score.sh opensplice_{snv,del} exact`, was superseded for the
figures by csp052 below, which uses the GNAO1_e2-fixed table.)

**2. Every FT pair at the exact site — csp052** (randi gpuq A100-40GB, `--qos=nonpreemptible`,
≤ 4 GPUs; from `$W/rescore`). Task tables were built on lab0 2026-11-15 by
`python build_rescore_manifest.py` (the stored ±3 runs' logged `CLI:` lines → `--site-halfwidth 0`,
`--out-tsv` redirected; log `rescore/logs/build_manifest.20261115_184444.log`), then
`build_tasks.py` (OpenSplice, 4 interleaved shards per subset) and `build_tasks_small.py`. Jobs (array
indices from the `logs/slurm-csp052-<job>_<task>.out` files):
```bash
sbatch --array=0-7%4   csp052.sbatch   # 18042493, 2026-11-15 20:46  SpliceAI base + LORIS (10 ckpts / call)
sbatch --array=8-15%4  csp052.sbatch   # 18042531, 2026-11-16 00:07  Pangolin-LORIS (12 ckpts / call)
sbatch --array=16-31%4 csp052.sbatch   # 18042532, 2026-11-16 01:19  SpliceTransformer base + LORIS
sbatch --array=32-47%4 csp052.sbatch   # 18042533, 2026-11-16 05:57  AlphaGenome-16k base + LORIS
sbatch --array=0-37%4  csp052.small.sbatch                                    # 18054948, 2026-11-16 14:32
TASKS=$W/rescore/tasks.small.fix.tsv sbatch --array=6,7,18,19,26,27,34,35 csp052.small.sbatch   # 18057050, 16:45
```
(The `%4` throttle is the sbatch header's rule. The fix run re-did the 8 bundles that failed in
18054948: the Vex-seq g2 rows, whose insertion-wrapper calls lacked the required `--scorer`
(`tasks.small.fix.tsv` adds `--scorer loris_core|splicebert`), and the Pangolin-LORIS Vex-seq SNVs,
re-pointed at `$W/vendor/loris_spliceai_series` because randi's skill copy held only 1 of the
12 Pangolin-LORIS weights.)
Each task's call, as logged (`CLI:` line; one shard shown per group):
```bash
# SpliceAI base + LORIS (torch env), task 0 of 0-7
python $C/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py \
  --ckpt $C/analysis/spliceai-pangolin_FT/init/spliceai_m{1..5}.init.pt $C/analysis/spliceai-pangolin_FT/spliceai.ss-class.FT/lncrna/m{1..5}/best.pt \
  --out-tsv $W/scores/opensplice_del/exact.csp052/preds/shards/spliceai.{base,lncrnaFT}.m{1..5}.indel.0of4.tsv \
  --refined $W/inputs/opensplice.refined.GRCh38.csp052.tsv --genome-h5 ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 \
  --key-col variant_id --pos-col position --snv-filter-col mut_type --subset indel --site-halfwidth 0 --num-shards 4 --shard-index 0
# Pangolin-LORIS: same, --ckpt .../pangolin.ss-class.FT/lncrna/r{1,2,3}t{0,2,4,6}/best.pt (12)
# SpliceTransformer (splicetransformer env): --ckpt $C/analysis/sptransformer_ft/init/sptransformer.frozen.init.pt
#   (LORIS: .../csp045.sptransformer_lncRNA_LoRA-full/runs/full.lr1e-4/best.lncrna.pt) ... --window 1000 --batch-size 8 --num-workers 4
# AlphaGenome-16k (alphagenome env): --ckpt $C/analysis/alphagenome_ft/init/ag.head.S16384.F4096.fp32.init.pt
#   (LORIS: .../csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384/best.lncrna.fp32.pt) ... --window 8192 --batch-size 4 --num-workers 4
# small sets, e.g. (tasks.small.tsv / tasks.small.fix.tsv rows):
python $C/analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py --ckpt $C/analysis/sptransformer_ft/init/sptransformer.frozen.init.pt \
  --out-tsv $W/scores/mapsy/exact/preds/spt.base.tsv --refined $C/data/MaPSy/mapsy.hg19.tsv \
  --genome-h5 ~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5 --key-col variant_key --pos-col pos --snv-filter-col '' \
  --window 1000 --batch-size 8 --num-workers 4 --site-halfwidth 0
python $C/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/lab/score_mpra_variants.py \
  --ckpt $C/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/ckpt_flank0/csp040.seed2020.flank0.ckpt.pt \
  --refined $C/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/inputs/vexseq.snv.tsv --genome-h5 ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 \
  --key-col variant_key --pos-col pos_hg38 --snv-filter-col '' --out-tsv $W/scores/vexseq_snv/exact/preds/splicebert.mlm-mrna-lncrna-ft.2020.tsv \
  --batch-size 128 --num-workers 4 --site-halfwidth 0
python $W/vendor/loris_spliceai_series/scripts/score_variants.py --handle pangolin.lncrna.r1t0 \
  --refined $C/analysis/spliceai-pangolin_FT/performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv \
  --genome-h5 ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --key-col variant_key --pos-col pos_hg38 --snv-filter-col '' \
  --out-tsv $W/scores/vexseq_snv/exact/preds/pangolin.lncrnaFT.r1t0.tsv --batch-size 64 --num-workers 4 --device cuda --site-halfwidth 0
```
Every lab-scorer row of the three task tables carries `--site-halfwidth 0` (48 / 140 / 38 of 48 / 140 / 38).
Shard merge + ensembles (lab0, `scores/opensplice_{snv,del}/exact.csp052/logs/merge.*.log`):
```bash
python rescore/merge_shards.py --arm-dir $W/scores/opensplice_snv/exact.csp052 --sub snv --n-expected 306343 \
  --members spliceai.base.m{1..5} spliceai.lncrnaFT.m{1..5}          # 2026-11-15 22:16; indel: --sub indel --n-expected 283761
python rescore/merge_shards.py ... --members pangolin.lncrnaFT.r{1,2,3}t{0,2,4,6}               # 2026-11-16 01:25
python rescore/merge_shards.py ... --members spt.base spt.fullFT.lr1e-4 --out-template {member}.{sub}.tsv            # 06:03
python rescore/merge_shards.py ... --members ag.base.S16384 ag.decFT.lr5e-4.S16384 --out-template {member}.{sub}.tsv # 13:09
python rescore/merge_shards.py --arm-dir scores/mfass/exact --sub snv --n-expected 27733 --num-shards 1 --key-col id \
  --members ag.base.S16384 ag.decFT.lr5e-4.S16384 spt.base spt.fullFT.lr1e-4 --out-template {member}.{sub}.tsv   # 2026-11-16 16:32
python $C/analysis/spliceai-pangolin_FT/pipeline/ensemble_predictions.py --in-tsv <preds>/<arm>.m{1..5}.tsv \
  --out-tsv <preds>/<arm>.ens.tsv --key-col <key>       # logs ens.<arm>.<ts>.log (they record the output line only)
```

**3. GNAO1_e2 re-scores** (lab0, 2026-11-16 13:54–13:58; logs `$W/figures_exact/rescore_gnao1/logs/`):
`bash rescore_gnao1/run_splicebert.sh` (native csp033 base + csp040 LORIS on the 777 fixed rows +
control exon BRCA2_e5) and `bash rescore_gnao1/run_pangolin.sh`, i.e.
`score_opensplice_pangolin_official.py --prepped <subset> --genome ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --pangolin-dir ~/Documents/splice-model/tools/Pangolin --check --num-shards 1 --shard 0 --window 1024 --batch-size 128 --out <...>.tsv`.

**4. SpliceBERT native 900/300** (randi gpuq A100; the stored member files already hold the
exact read as `score_exact`, which the caches use):
```bash
# base GTEx x5, OpenSplice (csp033, 2026-10-18; from csp033.gtex_native_opensplice/; sbatch --array=0-3%2 pipeline/csp033.sbatch = job 16690227)
pipeline/score_native.py --subset snv --shard {0,1} --n-shards 2 ;  pipeline/score_native.py --subset indel --shard {0,1} --n-shards 2
# LORIS x5 OpenSplice + both arms MFASS (csp040, 2026-10-26; pipeline/score_mpra.sbatch array tasks 0-4 = job 17087303, 5 = job 17079729)
pipeline/score_native.py --table opensplice --subset {snv,indel} --shard {0,1} --n-shards 2 \
  --member-pattern 'csp040.{y}.pt' --out-prefix splicebert.mlm-mrna-lncrna-ft --adapter-pattern 'runs/seed{y}/best.pt'
pipeline/score_native.py --table mfass --subset snv --shard 0 --n-shards 1 \
  --member-pattern 'csp040.{y}.pt' --out-prefix splicebert.mlm-mrna-lncrna-ft --adapter-pattern 'runs/seed{y}/best.pt'
pipeline/score_native.py --table mfass --subset snv --shard 0 --n-shards 1 \
  --member-pattern 'SpliceBERT.SpliceAI-GTEx.{y}.pt' --out-prefix splicebert.mlm-mrna-ft --adapter-pattern 'init/SpliceBERT.SpliceAI-GTEx.{y}.ckpt.pt'
```
csp056 (lab0, 2026-11-18 23:16): `bash $C/analysis/splicebert_ft/csp056.opensplice_exact/score_exact.sh`
(the v1 lab scorer on all 283,761 OpenSplice deletions, GTEx 2020 single net, `--site-halfwidth 0`).

**5. FAS + exact REF / ALT — csp059** (randi, from `csp059.refalt_exact/`; table built on lab0 by
`python make_fas_input.py` 2026-11-20 00:59 and `python build_tasks.py`):
```bash
sbatch --array=0-3%4 csp059.sbatch                     # 18174610, 2026-11-20 02:08  wave 0: pilots / gates, FAS SpliceAI
sbatch --array=4-26%4 csp059.sbatch                    # 18175030, 05:13  wave 1: full runs, FAS for the 9 other FT-pair models
sbatch --qos=priority --array=27-29%3 csp059.sbatch    # 18191452, 13:50  wave 2: FAS Pangolin-LORIS (LS), mRNA-FT, joint
python merge_shards.py                                 # lab0 2026-11-20 10:45 (OpenSplice shards)
# e.g. task 21 (Pangolin base, FAS) and 25 (AlphaGenome, FAS):
python $M/figures/supp_logit_scale/csp059.refalt_exact/score_pangolin_refalt.py --refined <csp059>/inputs/fas.refined.GRCh38.tsv \
  --genome-h5 ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --key-col variant_id --pos-col pos_hg38 --snv-filter-col '' \
  --subset all --batch-size 16 --num-workers 4 --num-shards 1 --shard-index 0 --out-dir <csp059>/scores/fas/preds
python $M/figures/fig2_mfass_vexseq_mapsy/score_mpra_insertions.py --scorer loris_core \
  --ckpt $C/analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384/best.lncrna.fp32.pt \
  --out-tsv <csp059>/scores/fas/preds/ag.decFT.lr5e-4.S16384.tsv --refined <csp059>/inputs/fas.refined.GRCh38.tsv \
  --genome-h5 ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --key-col variant_id --pos-col pos_hg38 --snv-filter-col '' \
  --subset all --window 8192 --batch-size 4 --num-workers 4 --site-halfwidth 0
```
FAS figure: `metrics/fig2_fas_sub-ins-del/compute_fas.py --n-boot 10000` (lab0 2026-11-20 14:04)
reads `<csp059>/scores/fas/preds/<member>.tsv` (`exact_inputs.FAS_PREDS` / `FAS_MEMBERS`).

**6. Pangolin base.** The published v2 nets were already read at the exact site by the official-tool
scorers, so their stored scores were kept:
- OpenSplice SNVs: `tsplice/benchmarks/opensplice/predictions/pangolin_v2_prob.12single_ens12.wide.tsv.gz`
  (randi job 12293504, 2026-06-25; `splice-model/benchmarks/opensplice/score_opensplice_pangolin.py`,
  not bundled: it needs the `seedat` / `csplice` packages); deletions: `score_opensplice_pangolin_official.py`
  (2026-07-22, `--prepped analysis/benchmark/opensplice-snv/variants.prepped.deletions.tsv --genome ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --pangolin-dir ~/Documents/splice-model/tools/Pangolin --check --num-shards 1 --shard 0 --window 1024 --batch-size 128`;
  the run read the genome with `tsplice.data.genome_h5`, the release copy with
  `loris_core._io._genome.GenomeH5`, which returns the same windows), merged into
  `...snv_del.wide.tsv.gz`; GNAO1_e2 rows from step 3.
- MaPSy (lab0, 2026-10-15): `bash mapsy_pangolin_matched/run.sh`, whose step 1 ran
  `scripts/score_site_probs.py --family pangolin --pangolin-root $C/related-works/Pangolin --pangolin-version v2 --prefix pangolin.v2 --refined $C/data/MaPSy/mapsy.hg19.tsv --genome-h5 ~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5 --key-col variant_key --pos-col pos --out-dir raw --num-workers 4 --batch-size 24`
  and step 2 `scripts/aggregate_protocols.py --raw-dir raw --out-dir preds` -> `preds/pangolin.v2.ens.exact.tsv`
  (the figures' `pangolin.published.ens`). Steps 3–5 (QC / eval): `scripts/compare_smoke.py`,
  `scripts/check_pangolin_official.py`, `metrics/helpers/eval_mapsy.py`, `scripts/ladder_table.py`.
- MFASS / Vex-seq: stored official-v2 bundles (`fig2_mfass_vexseq_mapsy` `compute_pr.load_bundle`,
  scored on hg19 in the tsplice repo; scorer `tsplice/scripts/score_vexseq_pangolin_official.py`, not bundled).
- csp059 re-scored Pangolin base on every set at the exact site (`score_pangolin_refalt.py`, REF / ALT
  kept); its pilot gate compares the net mean with the stored `ens12` scores (`gate_pilot.py`, not
  bundled). The FAS figure and the logit-scale supplement read these files.

**7. Control arms** (lab0): `bash score_arms.sh fas opensplice_snv opensplice_del` (2026-11-17 22:55;
the `fas` job of that day is retired, csp059 wave 2 replaced it) and `bash score_arms_small.sh`
(23:03; rerun `mfass_g37 vexseq_snv vexseq_del vexseq_g2 mapsy` at 23:20) in
`extended_fig_training_arms/` (= `controls/joint_training/`; the release copies drop the csp055
SpliceAI mRNA-FT members `spliceai.mrna.m1-5`, which v10 does not use, `PATCHES.md`). The matched
mRNA-FT / lncRNA-FT controls (csp060, 2026-11-21): `controls/matched_ft/README.md`. The lncRNA-only
arm (csp056 `extended_fig_lncRNA-only/`) is not in v10 and not shipped.

**8. Caches** (lab0, `$W/figures_exact/`, logs `logs/` and `caches/small/`):
```bash
python build_exact_caches.py          # 2026-11-16 14:01  OpenSplice PRED parquets + lab/<model>.tsv (AG, SpT, SpliceBERT score := score_exact)
bash build_exact_labels.sh            # 14:06  partition / deletion frame / stop-gain labels on the fixed table
                                      #        (patch_exact_partitioned.py + check_exact_labels.py)
python build_exact_wt_p.py            # 14:17  per-exon WT P (exon_refP.exact.tsv)
python build_exact_small_caches.py    # 19:11  MFASS / Vex-seq / MaPSy / FAS-deletion twins
```

**9. Metrics** (lab0; the `--exact` blocks at the end of each folder's `run_all.sh`; outputs
`data/compute.exact/`). `metrics/exact_inputs.py` is the one path map of exact-site files.
```bash
cd figures/fig2_opensplice_performance                     # 2026-11-16 14:16
for panel in snv del pooled del1_stop pooled_class region_class; do python compute_performance.py --panel "$panel" --exact; done
cd ../fig2_mfass_vexseq_mapsy                               # 2026-11-16 19:22-19:27
for ds in mfass vexseq; do python compute_pr.py --dataset "$ds" --exact; done
for split in train test; do python compute_mapsy.py --set "$split" --exact; done
python compute_corr.py --dataset vexseq --exact
for ds in mfass_full vexseq_full; do python compute_pr.py --dataset "$ds" --exact; done
python compute_corr.py --dataset vexseq_full --exact
cd ../fig2_fas_sub-ins-del && python compute_fas.py --n-boot 10000   # 2026-11-20 14:04
```
In this copy `--exact` is always on. `metrics/` mirrors `cisplice-manuscript/figures/`: its data
paths (`exact_inputs.MANUSCRIPT = parents[1]`, the folders' `HERE.parent / ...`) resolve to the
manuscript repo only when the tree sits at `<cisplice-manuscript>/figures/`; `EXACT_ROOT` and
`ANALYSIS` are home-relative. Region labels: live partition skill (OpenSplice) and the
a_ex = d_ex = 3 snapshot `legacy_partition_a3d3` (MFASS / Vex-seq under `--exact`).

`metrics/supp_logit_scale/compute_logit.py` (Supplementary Tables 4–5: the FT-pair table and the
OpenSplice region × class table on the logit scale, ε = 1e-4) is patched to read only the release
`data/`: REF / ALT from `predictions/<dataset>.refalt.tsv.gz`, variant sets and labels from
`predictions/<dataset>.tsv.gz`, the OpenSplice groups through `exact_inputs.use_release_data`.
Per dataset: `python compute_logit.py --dataset <d> --space logit --data-dir data --out-root
runs/supp_logit_scale` (and `--space prob`); checked by `scripts/release/check_compute_logit.py`.

## Not included

- ±3 / ±50 paths: csp049's `pm3` / `exact.boundary` arms and `score_boundary.py`; the stored ±3
  launchers (`mpra.sbatch`, `score_lab.sbatch`, `eval_*` drivers); FAS `archived/pm50_readout/`.
- SpliceAI2 (licence) and its official CLI reference rows.
- QC / ablation scripts that do not write figure inputs: `gates.py`, `rescore/gates_csp052.py`,
  `gate_small.py`, `diagnose_gate_small.py`, `csp059/gate_pilot.py`, `gate_fas_tracks.py`,
  `published_check*.py`, `evaluate.py`, `summarize*.py`, `build_manifest*.py`.
- `rescore/manifest.tsv` (1.4 MB, the output of `build_rescore_manifest.py`; the task tables
  derived from it are included).
- The July 2026 Pangolin base OpenSplice SNV scorer and the MFASS / Vex-seq official-tool scorers
  (other repos, `seedat` / `csplice` / `tsplice` dependencies; paths above).
