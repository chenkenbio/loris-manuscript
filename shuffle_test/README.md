# Shuffle test (reading-frame bias)

Code for the exon-body block-shuffle test of the manuscript (Fig. 1, Fig. 2 shuffle panels,
lncRNA control): hold the splice-site consensus fixed, permute the exon body in k-nt blocks
(k = 1–9) and read the change in donor / acceptor probability. A model that reads the codon
frame loses more P when the block size breaks the frame (k = 4, 5, 7, 8) than when it keeps it
(k = 3, 6); R_PD/PP is the ratio of the two (`loris/bias.py`).

This is the **"p3nt exact"** version, the only one the figures use:

| item | setting |
|---|---|
| shuffle span | `loris.shuffle.plain_region(L, 3)` = exon bases `[3, 3 + 3⌊(L − 6)/3⌋)`; 3 nt kept at each exon end |
| leftover | the `(span mod k)` bases stay in place (anchor split): replicates 0–4 shuffle `[s, e − rem)`, 5–9 shuffle `[s + rem, e)`, so every moved block is exactly k nt |
| mRNA orders | stop-free: no in-frame stop gained on the exon's CDS grid (`loris.shuffle.stopfree_chunk_order`), sampled once and replayed for every model (`--perm-table`) |
| lncRNA orders | unconstrained, seeded `derive_seed(0, exon_index, k, r)` (`--anchor-split`) |
| readout | exact site: P at the annotated base (acceptor = first exon base, donor = last exon base). The scorer has no other readout |
| grid | k = 1–9, 10 replicates, δ = 0 only (`--no-frame` turns the ±1 codon-offset rows off) |
| weights | one per model (below) |

Run IDs: **csh019** = mRNA cohort (591 exons), **csh020** = lncRNA cohort (571 exons, 232
CPC2-free). They are csh017 / csh018 re-scored with the exact-site readout as the only change.

## Layout

```
shuffle_test/
 |- scripts/                      # scorer + helpers (the analysis repo's codon-shuffle skill, scripts/)
 |   |- run_shuffle_test.py       # the scorer (patched imports)
 |   |- analyze_shuffle.py        # per-run metrics/ tables; to_long_deltas() is what the figures use
 |   |- _phase.py                 # codon phase of an exon from the GENCODE ORF HDF5
 |   |- build_exon_set.py         # exon manifest columns + GTF candidate collection (patched imports)
 |   |- build_lncrna_exon_set.py  # lncRNA exon pool (patched imports)
 |   |- pangolin_orig.py, sptransformer_adapter.py, alphagenome_adapter.py,
 |   |  splicebert_adapter.py, spliceai2_adapter.py      # model adapters (one member per weight)
 |- loris_spliceai_series/     # frozen SpliceAI / Pangolin release the scorer loads by handle
 |   |- manifest.json             # handle -> rel_path, sha256, config (weights not included)
 |   |- model/{__init__,inference,loader,spliceai}.py, environment.txt  # inference.py: exact-site patch
 |- mrna/                         # mRNA cohort, stop-free orders, csh019 drivers
 |   |- build_length_uniform_manifest.py, make_margin_manifests.py, build_manifests.sh
 |   |- stopfree_plain_perms.py, run_csh015_perms.sh   # stop-free chunk orders (csh017 perms.tsv.gz)
 |   |- convert_spt_ckpt.py       # SpliceTransformer-LORIS checkpoint -> upstream layout
 |   |- run_csh010_randi.sh       # per-model scorer driver (called by csh019/run_lane.sh)
 |   |- csh019/                   # run_lane.sh, queue_exact.sh, spt_python.sh, spt_microbatch.py,
 |   |                            # check_scores.py, README.md (the run's own notes)
 |   |- csh017.README.md          # notes of the run that built the plain manifest + perms
 |- lncrna/                       # lncRNA cohort + csh020 driver
 |   |- flag_pool.py, select_cohort.py, run_control.sh  # csh016 pool / screen / select
 |   |- make_plain_manifest.py    # NEW: rebuilds manifest.margin3.plain.tsv (byte-identical)
 |   |- run_control_exact.sh      # csh020 scoring driver
 |- metrics/                     # compute code of the shuffle panels on the release score tables (own README)
 |- MANIFEST.tsv, PATCHES.md
```

Every file except `README.md`, `lncrna/make_plain_manifest.py`, `MANIFEST.tsv`,
`PATCHES.md` and `metrics/` (its own `MANIFEST.tsv` / `PATCHES.md`) is a copy of an analysis-repo file. `MANIFEST.tsv` lists source path and sha256 of
both copies; `PATCHES.md` has the diff of the 18 patched files: import / code paths and their
docstrings in 10 Python files (the scorer, adapters and builders call only this repo's code;
`csh019/check_scores.py` has the figure arm list inlined), the 7 shell drivers pointed at this
repo's code (below), and in `model/inference.py` the frozen variant scorer `score_variants()` made
exact-site only (`site_halfwidth` default 3 → 0, any other value raises; the shuffle scorer does
not call it). The shell drivers are otherwise kept **as run**: the skill's scripts are
`shuffle_test/scripts/`, `shuffle_sequence` is `loris.shuffle`, the csh019 / csh020 drivers and
helpers are their copies here, and third-party clones come from the environment (below). They are
run from their run folder (`canonical-cohort/` of the analysis repo for the mRNA drivers, the lncRNA
control folder for `lncrna/run_control*.sh`), and their data paths (cohort tables, checkpoints) still
point into the analysis repos. `csh019/queue_exact.sh` drops the lncRNA-only and SpliceAI2 deletion
steps (arms not released) and the HW-3 smoke gates. Use the release commands below to re-run from
this repo.

## Environment

- Scorer: python 3.11, torch 2.7.1+cu128, numpy, polars, h5py (`$HOME/opt/miniforge3/envs/torch`);
  SpliceBERT also needs `transformers`, AlphaGenome the `alphagenome_pytorch` package.
- Cohort / orders / analysis: base python with polars ≥ 1 and h5py.
- The Python scripts put the repo root first on `sys.path`, so the vendored `loris_core/` (genome
  reader `loris_core._io._genome.GenomeH5`, checkpoint loaders) is used, not an installed
  `loris_core`. `loris` (`loris.shuffle`) is the loris-splicing package: install it (top-level
  README) or put its `src/` on `PYTHONPATH`.
- Third-party model code comes from the environment (or the matching scorer flag), with no default
  path: `$PANGOLIN_ROOT` (published Pangolin clone), `$SPT_ROOT` (SpliceTransformer clone),
  `$AG_ROOT` (alphagenome-pytorch clone; only needed if `alphagenome_pytorch` is not installed or
  `--alphagenome-weights` is not given), `$SPLICEAI2_ROOT` (SpliceAI2 clone). The AlphaGenome
  checkpoint arms read the base weights from `$ALPHAGENOME_WEIGHTS`.

## Inputs (not in this repo)

| input | used by |
|---|---|
| GRCh37 primary assembly as a loris_core `GenomeH5` (`GRCh37.primary_assembly.genome.fa.h5`, integer-encoded) | everything that reads sequence |
| GENCODE v50lift37 annotation GTF + its ORF codon-phase HDF5 (`gencode.v50lift37.ORF.GRCh37.h5`) | mRNA cohort (`--orf-h5` is unused by the scorer with `--no-frame`) |
| GENCODE v50lift37 lncRNA GTF, CPC2 coding-gene list (`cpc2_removed_genes.tsv`) | lncRNA pool |
| cohort tables: `manifest.margin3.plain.tsv` (mRNA, 591 rows; lncRNA, 571 rows), `perms.tsv.gz` (mRNA stop-free orders, 53,190 rows) | scorer (shipped with the release data, see `../data/`) |

## Weights (one per model)

| figure label | member read | scorer source | where the weight comes from |
|---|---|---|---|
| SpliceAI | `spliceai.base.m1` | `--handle` | published SpliceAI-10k `spliceai1.h5`, converted (Zenodo `weights/base/spliceai_base.m1.pt`) |
| SpliceAI-LORIS | `spliceai.lncrna.m1` | `--handle` | Zenodo `weights/loris/spliceai_loris.m1.pt` (same sha256 as the manifest entry) |
| SpliceAI mRNA-FT (control) | `spliceai.mrna.m1` | `--handle` | not released |
| Pangolin / Pangolin-LORIS | `pangolin.base::t0r1` / `pangolin.lncrna.r1t0` (+ `pangolin.mrna.r1t0`) | `--pangolin-orig` / `--handle` | published Pangolin repo (`pangolin/model.py`, `models/final.*.v2`) / not released |
| AlphaGenome / AlphaGenome-LORIS | `alphagenome.S16384` (API weights, Fig. 1); `alphagenome.base.S16384` / `alphagenome.lncrna.S16384` (FT pair) | `--alphagenome` / `--ag-ckpt` | `model_all_folds.safetensors` of alphagenome-pytorch (`$ALPHAGENOME_WEIGHTS`); csp027 head init + `dec.lr5e-4.S16384/best.lncrna.fp32.pt` |
| SpliceTransformer / -LORIS | `sptransformer` / `sptransformer.lncrna.fullFT.lr1e-4` | `--sptransformer` (+ `--sptransformer-ckpt`) | upstream `SpTransformer_pytorch.ckpt`; csp045 `full.lr1e-4/best.lncrna.pt` converted by `mrna/convert_spt_ckpt.py` |
| SpliceBERT / -LORIS | `splicebert.base.gtex2020` / `splicebert.mlm-mrna-lncrna-ft.seed2020` | `--splicebert-ckpt` | SpliceBERT SpliceAI-GTEx seed 2020 wrapper; csp040 `csp040.seed2020.flank0.ckpt.pt` |
| SpliceAI2 | `spliceai2.base.m01` | `--spliceai2` | Illumina `spliceai2_multispecies_13M_01/model.ckpt` (licence: internal use; adapter code only here) |
| joint (mRNA+lncRNA) / lncRNA-only | `joint-base.s0.ep09` / `lncbase.s0` | `--ckpt` | csp038 s0 / csp040 lncRNA-only s0 (extended figures) |

`--handle` weights load through `loris_spliceai_series/model/loader.py`: put each file at
`loris_spliceai_series/<rel_path>` from `manifest.json` (e.g. `weights/init/spliceai_m1.init.pt`,
`weights/spliceai/lncrna/m1/best.pt`); the loader checks its sha256. The figures read only the
members above from each run (`member` column; runs are scored `--per-member`).

## Manuscript runs (recorded commands)

`$A` = the analysis repo (`~/Documents/cisplice/cisplice`), `$M` = the manuscript repo
(`~/Documents/cisplice/cisplice-manuscript`), `$G37` = `~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5`,
`$ORF` = `~/Documents/cisplice/cisplice-data/data/ORF/gencode.v50lift37.ORF.GRCh37.h5`. Commands are
copied from the `cmd:` lines of the logs, paths shortened with these names.

### 1. mRNA cohort (csh010 manifests; lab0, 2026-10-13, `manifests/build.20261013_214117.log`)

`bash scripts/build_manifests.sh` from `$A/analysis/shuffle-test/canonical-cohort`, which ran:

```bash
python scripts/build_length_uniform_manifest.py --gtf ~/db/gencode/GRCh37/v50lift37/gencode.v50lift37.annotation.gtf \
  --orf-h5 $ORF --out-dir manifests --margins 3 5 10 20 30 --min-shuffle-codons 10 --seed 0
python ../margin-sweep/scripts/make_margin_manifests.py --master manifests/manifest.master.tsv --orf-h5 $ORF \
  --out-dir manifests --margins 3 5 10 20 30 --min-shuffle-codons 10
```

591 exons: Ensembl-canonical protein-coding transcripts, internal, fully CDS, primary contigs,
100 ≤ L < 5000 nt, ≤ 20 per 100-nt bin, seed 0 (`manifest.master.tsv` md5 `c33f7641…`). The shuffle
test reads `manifests/manifest.margin3.tsv` (md5 `5d67ce7a…`).

### 2. Plain-span manifest + stop-free orders (csh017; randi tier1q, 24 CPUs, job 17820657, 2026-11-09, 733 s)

```bash
sbatch -J csh017 -p tier1q --qos=priority -c 24 --mem=32G -t 02:00:00 -o $R/csh017.%j.slurm.out \
  --wrap 'MARGIN=3 ANCHOR_SPLIT=1 OUT=csh017.stopfree_plain_p3nt NPROC=$SLURM_CPUS_PER_TASK PY_BASE=$HOME/opt/miniforge3.202511/bin/python bash scripts/run_csh015_perms.sh'
```

`run_csh015_perms.sh` writes `manifest.margin3.plain.tsv` (its step 1; `lncrna/make_plain_manifest.py
--cds-region-start` gives the same bytes) and runs per exon i = 0..590:

```bash
python scripts/stopfree_plain_perms.py --manifest csh017.stopfree_plain_p3nt/manifest.margin3.plain.tsv \
  --exon-index $i --genome-h5 $G37 --n-shuffles 10 --seed 0 --anchor-split -o csh017.stopfree_plain_p3nt/perms/$i.tsv
```

then concatenates the 591 tables in exon order into `perms.tsv.gz` (53,190 rows, 0 in-frame stops).

### 3. mRNA scoring, csh019 (lab0 RTX 5070 Ti 16 GB, 2026-11-18 22:49 → 2026-11-19 06:57)

`setsid nohup bash csh019.stopfree_plain_p3nt_exact/queue_exact.sh` (log
`queue_exact.20261118_224911.log`; its steps 1, 4 and the first half of 6 are the shuffle lanes,
steps 2, 3 and the end of 6 are exact-site deletion scoring, see `../variant_effect/`; before each
full deletion run the queue first re-scored a small subset at `HW=3` and checked it against the
stored ±3 file, a gate the exact-only release scorers no longer run). Each lane
is `run_lane.sh <lane>` → `scripts/run_csh010_randi.sh` → the scorer, run from
`$A/analysis/shuffle-test/canonical-cohort` with the torch env (SpliceTransformer through
`csh019/spt_python.sh`, which chunks its forward into 8 rows; `SPT_MB`). Shared arguments:

```bash
COMMON="--manifest csh017.stopfree_plain_p3nt/manifest.margin3.plain.tsv --margin 3 --genome-h5 $G37 --orf-h5 $ORF \
  --codon-disrupt-offsets 1 -1 --n-shuffles 10 --seed 0 --per-member --device cuda \
  -o csh019.stopfree_plain_p3nt_exact/m3.<group>/tracks/shuffle_scores.parquet \
  --no-frame --perm-table csh017.stopfree_plain_p3nt/perms.tsv.gz --site-halfwidth 0"
```

(`--no-frame` empties the codon offsets, so only δ = 0 rows are made.) Per group:

| group (lane) | model arguments | rows | scorer time |
|---|---|---|---|
| `m3.spliceai_series` (4) | `--handle spliceai.base.m1,spliceai.mrna.m1,spliceai.lncrna.m1,pangolin.mrna.r1t0,pangolin.lncrna.r1t0 --pangolin-orig pangolin.base.ens --pangolin-root $A/related-works/Pangolin` | 1,236,963 | 966 s |
| `m3.splicebert` (4) | `--splicebert-ckpt splicebert.base.gtex2020=$A/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt --splicebert-ckpt splicebert.mlm-mrna-lncrna-ft.seed2020=$A/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/ckpt_flank0/csp040.seed2020.flank0.ckpt.pt --splicebert-micro-batch 64` | 215,124 | 309 s |
| `m3.joint_base` (4) | `--ckpt joint-base.s0.ep09=$A/dev/cisplice-bases/runs/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt` | 107,562 | 158 s |
| `m3.lncbase` (4) | `--ckpt lncbase.s0=$A/dev/hypothesis-2/runs/s0/b0/best.lncrna.pt` | 107,562 | 152 s |
| `m3.sptransformer` (3) | `--sptransformer sptransformer --sptransformer-root ~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer` | 107,562 | 3,641 s |
| `m3.sptransformer_fullft` (3) | `--sptransformer sptransformer.lncrna.fullFT.lr1e-4 --sptransformer-root <same> --sptransformer-ckpt $A/analysis/shuffle-test/canonical-cohort/csh015.stopfree_plain/m20.sptransformer_fullft/ckpt/spt.fullFT.lr1e-4.upstream.pt` | 107,562 | 1,533 s |
| `m3.alphagenome_ft_S16384` (2) | `--ag-ckpt alphagenome.base.S16384=$A/analysis/alphagenome_ft/init/ag.head.S16384.F4096.fp32.init.pt --ag-ckpt alphagenome.lncrna.S16384=$A/analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384/best.lncrna.fp32.pt --alphagenome-micro-batch 8` | 215,124 | 5,063 s |
| `m3.alphagenome_S16384` (2) | `--alphagenome alphagenome.S16384 --alphagenome-root /data1/Documents/from_github/alphagenome-pytorch --alphagenome-weights <root>/weights/model_all_folds.safetensors --alphagenome-length 16384 --alphagenome-micro-batch 8` | 107,562 | 2,353 s |
| `m3.spliceai2_base` (1) | `--spliceai2 spliceai2.base.ens --spliceai2-root /data1/Documents/from_github/SpliceAI2 --spliceai2-ckpt /data0/db/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt --spliceai2-micro-batch 4` | 107,562 | 9,631 s |

The SpliceTransformer-LORIS checkpoint was converted once (randi, 2026-11-03):
`python scripts/convert_spt_ckpt.py ../../sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/runs/full.lr1e-4/best.lncrna.pt -o csh015.stopfree_plain/m20.sptransformer_fullft/ckpt/spt.fullFT.lr1e-4.upstream.pt`.
The AlphaGenome checkpoint arms reload the base AlphaGenome weights from `$ALPHAGENOME_WEIGHTS`.

### 4. lncRNA cohort, csh016 (lab0, 2026-10-23, `data/logs/run_control.20261023_181253.log`, `..._214434.log`)

`bash run_control.sh` (steps `pool screen`), then `STEPS="select shuffle check" bash run_control.sh`
with `PER_BIN=200` (its m20 `shuffle` / `check` steps are the retired 20-nt-margin run):

```bash
python $A/.claude/skills/cisplice_codon_shuffle_probe/scripts/build_lncrna_exon_set.py \
  --gtf ~/db/gencode/annotations/GRCh37/gencode.v50lift37.long_noncoding_RNAs.gtf.gz --genome-h5 $G37 \
  --cpc2 ~/Documents/cisplice/cisplice-data/data/lncRNA-review/cpc2_codingfree/cpc2_removed_genes.tsv \
  --chroms chr1,...,chr22,chrX,chrY --min-exon-len 100 --max-exon-len 4999 -n 0 --margin 20 --min-region-len 30 --seed 0 \
  -o data/cohort/pool.manifest.tsv
python flag_pool.py --manifest data/cohort/pool.manifest.tsv --gtf ~/db/gencode/annotations/GRCh37/gencode.v50lift37.annotation.gtf.gz \
  --out data/cohort/pool.tsv
python run_shuffle_test.py --handle spliceai.base.m1 --manifest data/cohort/pool.tsv --margin 20 --genome-h5 $G37 \
  --no-frame --n-shuffles 0 --seed 0 --per-member --device cuda -o data/scores/screen/tracks/shuffle_scores.parquet
python select_cohort.py --pool data/cohort/pool.tsv --screen data/scores/screen/tracks/shuffle_scores.parquet \
  --coding $A/analysis/shuffle-test/canonical-cohort/csh015.stopfree_plain/m20.spliceai_series/tracks/shuffle_scores.parquet \
  --member spliceai.base.m1 --per-bin 200 --seed 0 --outdir data/cohort
```

Pool = internal, constitutive, `basic` lncRNA exons, 100 ≤ L < 5000, no N, no CDS overlap on
either strand (32,139). Screen = reference donor P > 0.449 and acceptor P > 0.648 (q10 of the mRNA
cohort under the same weight). Sample = ≤ 200 per 100-nt bin, seed 0 → 571 exons; CPC2-free
subset = 232 (`cpc2free.exons.tsv`). **Note:** the screen (2026-10-23) and its thresholds were read
with the scorer of that time (max P within ±3 nt). The released scorer reads the exact site only,
so re-running `screen` can move exons that sit at a threshold; use the shipped `manifest.tsv`
(or the stored screen parquet, with which `select_cohort.py` gives the same bytes).

The scoring manifest `manifest.margin3.plain.tsv` (sha256 `40a916ef…`) was made ad hoc from
`manifest.tsv` with `plain_region(L, 3)`; `lncrna/make_plain_manifest.py` rebuilds it:

```bash
python shuffle_test/lncrna/make_plain_manifest.py data/cohort/manifest.tsv -o <out>/manifest.margin3.plain.tsv \
  --expect data/cohort/manifest.margin3.plain.tsv
```

### 5. lncRNA scoring, csh020 (lab0, 2026-11-19 03:06 → 09:34, steps 5–6 of `queue_exact.sh`)

`bash run_control_exact.sh <model>` for `spliceai splicebert pangolin sptransformer alphagenome`,
then SpliceAI2 as 3 row shards (`NSHARD=3 SHARD=0|1|2 bash run_control_exact.sh spliceai2`) and
`NSHARD=3 bash run_control_exact.sh spliceai2 merge`. Run from `$A` with the torch env:

```bash
python run_shuffle_test.py <model arguments> --manifest $M/figures/supp_lncRNA-shuffle-control/data/cohort/manifest.margin3.plain.tsv \
  --margin 3 --anchor-split --site-halfwidth 0 --genome-h5 $G37 --no-frame --n-shuffles 10 --seed 0 --per-member \
  --device cuda -o $M/figures/supp_lncRNA-shuffle-control/data/scores/csh020.shuffle_p3nt_exact/m3.<suffix>/tracks/shuffle_scores.parquet
```

| `m3.<suffix>` | model arguments | rows |
|---|---|---|
| `spliceai_base` | `--handle spliceai.base.m1` | 103,922 |
| `splicebert` | `--splicebert-ckpt splicebert.base.gtex2020=<GTEx 2020 wrapper> --splicebert-micro-batch 64` | 103,922 |
| `pangolin_base` | `--pangolin-orig pangolin.base.ens --pangolin-root $A/related-works/Pangolin` | 675,493 |
| `sptransformer` | `--sptransformer sptransformer --sptransformer-root <SpliceTransformer clone>` (via `spt_python.sh`) | 103,922 |
| `alphagenome_S16384` | as `m3.alphagenome_S16384` above | 103,922 |
| `spliceai2_base` | as `m3.spliceai2_base` above, `--manifest <shard>/manifest.tsv`; shards merged | 103,922 |

SpliceAI2 must keep the 3 shards: the scorer's exon index (and so the shuffle seed) restarts per
shard, and the shards are what reproduce csh018's SpliceAI2 sequences.

### Scorer version of the manuscript runs

csh019 and csh020 were scored with the analysis-repo scorer at backup commit **2f189c3**
(sha256 `694a89dd…`, logged by `run_control_exact.sh`) and `--site-halfwidth 0`. Two later
edits give the released file:

1. 2026-11-19 (committed as 247e180): `--site-halfwidth` removed; `score_window_batch` reads
   `_window_max(prob, idx, 0, ...)`, i.e. P at the site itself. With `--site-halfwidth 0` the old
   code made the same call, so scores are unchanged.
2. 2026-11-22 (working copy, uncommitted): the replay stop check (an `assert` on `--perm-table`
   orders) reads the exon bases only, on the exon-local CDS grid, as the perms scripts do. It can
   only differ for a span within 2 nt of an exon end (margin < 3); it does not change any score.

Checked here (mRNA exon 0, csh019 arguments, lab0 GPU): the released scorer and the 2f189c3
scorer with `--site-halfwidth 0` made the same 182 rows and, run back to back, bit-identical P;
two runs of the released scorer differed by ≤ 1.1e-3 and the stored csh019 rows by ≤ 2e-3 from
either scorer (fp16 autocast with cuDNN autotuning; csh019/README.md). lncRNA exon 0 with the
csh020 arguments equals the stored csh020 rows exactly.

## Re-running from this repo

From the repo root (torch env for the scorer, base env otherwise):

```bash
ST=shuffle_test
# mRNA cohort + plain manifest + one exon's stop-free orders
python $ST/mrna/build_length_uniform_manifest.py --gtf <v50lift37 GTF> --orf-h5 <ORF h5> --out-dir <out>/manifests \
  --margins 3 5 10 20 30 --min-shuffle-codons 10 --seed 0
python $ST/mrna/make_margin_manifests.py --master <out>/manifests/manifest.master.tsv --orf-h5 <ORF h5> \
  --out-dir <out>/manifests --margins 3 5 10 20 30 --min-shuffle-codons 10
python $ST/lncrna/make_plain_manifest.py <out>/manifests/manifest.margin3.tsv --cds-region-start -o <out>/manifest.margin3.plain.tsv
python $ST/mrna/stopfree_plain_perms.py --manifest <out>/manifest.margin3.plain.tsv --exon-index 0 \
  --genome-h5 <GRCh37 h5> --n-shuffles 10 --seed 0 --anchor-split -o <out>/perms/0.tsv
# mRNA scoring (SpliceAI + SpliceAI-LORIS; weights placed under loris_spliceai_series/, see above)
python $ST/scripts/run_shuffle_test.py --handle spliceai.base.m1,spliceai.lncrna.m1 \
  --manifest <mRNA manifest.margin3.plain.tsv> --margin 3 --genome-h5 <GRCh37 h5> --no-frame \
  --perm-table <perms.tsv.gz> --n-shuffles 10 --seed 0 --per-member --device cuda -o <out>/m3.spliceai/tracks/shuffle_scores.parquet
# lncRNA scoring
python $ST/scripts/run_shuffle_test.py --handle spliceai.base.m1,spliceai.lncrna.m1 \
  --manifest <lncRNA manifest.margin3.plain.tsv> --margin 3 --anchor-split --genome-h5 <GRCh37 h5> --no-frame \
  --n-shuffles 10 --seed 0 --per-member --device cuda -o <out>/lnc.spliceai/tracks/shuffle_scores.parquet
python $ST/scripts/analyze_shuffle.py --scores <parquet> --out-dir <run>/metrics --level member
```

Other models: add the model arguments of the tables above (one model per run is fine; the
figures read single members by name). Pangolin, SpliceTransformer, AlphaGenome and SpliceAI2 need
their clones: `--pangolin-root`, `--sptransformer-root`, `--alphagenome-root`, `--spliceai2-root`, or
the environment variables above.

## Output

`<run>/tracks/shuffle_scores.parquet`, one row per exon × arm (`handle`) × member × variant
(`mode` = `original` or `k1`..`k9`, `replicate`, `seed`, `codon_offset` = 0): `donor_score`,
`acceptor_score` (exact-site P of the variant), `orig_donor_score`, `orig_acceptor_score`, plus the
manifest columns and the site output indices; `member = ensemble_mean` rows average an arm's members
and are not read by the figures. The scorer log is written beside it (`shuffle_scores.log`, with
the `cmd:` line). `analyze_shuffle.py` writes `metrics/*.tsv` (per-k deltas and contrasts).

## Checks of the released copies (lab0, 2026-11-23)

Run from a scratch copy of this repo with `python -I` (no `PYTHONPATH`), outputs compared to the
stored analysis files:

| step | result |
|---|---|
| mRNA cohort (`build_length_uniform_manifest.py` + `make_margin_manifests.py`, recorded args) | `manifest.master.tsv`, `manifest.margin{3,5,10,20,30}.tsv`, `bins.tsv`: md5 identical |
| plain manifests (`make_plain_manifest.py`) | mRNA (`--cds-region-start`) and lncRNA `manifest.margin3.plain.tsv`: byte-identical |
| stop-free orders (`stopfree_plain_perms.py --anchor-split`, exons 0, 17, 590) | `perms/<i>.tsv` byte-identical |
| lncRNA cohort (`build_lncrna_exon_set.py`, `flag_pool.py`, `select_cohort.py` on the stored screen) | `pool.manifest.tsv`, `pool.tsv`, `manifest.tsv`, `cpc2free.exons.tsv`, `bins.tsv`, `thresholds.tsv` byte-identical |
| scorer, lncRNA exon 0, `spliceai.base.m1`, csh020 arguments | 91 rows, P identical to csh020 |
| scorer, mRNA exon 0, `spliceai.base.m1` + `spliceai.lncrna.m1`, csh019 arguments | same 182 row keys (sequences) as csh019; P bit-identical to the 2f189c3 scorer run after it, ≤ 2e-3 from the stored run (GPU fp16 run-to-run noise) |
| `analyze_shuffle.py` on the lncRNA smoke | runs, writes the 5 `metrics/` tables |

Re-checked on lab0, 2026-12-12, after the drivers and adapters were pointed at this repo's code
(`loris` from `PYTHONPATH=<loris-splicing>/src`): lncRNA exon 0, csh020 arguments, `spliceai.base.m1`
plus genuine Pangolin from `$PANGOLIN_ROOT` → 91 rows per member, SpliceAI P identical to the
deposited csh020 rows, Pangolin `t0r1` ≤ 1e-3 (fp16 noise; same clone files); the
`run_csh015_perms.sh` plain-manifest step (`loris.shuffle.plain_region`) gives csh017's
`manifest.margin3.plain.tsv` byte for byte; `csh019/check_scores.py shuffle --arm-members` on the
stored csh019 / csh017 runs passes.

## Not included

- `shuffle_sequence.py` (= `loris/shuffle.py`), the skill's `stopfree_perms.py` (csh013 codon-test
  orders), `plot_shuffle.py`, `run.sh`, `SKILL.md`, `tests/`: superseded or not used by the figures.
- ±3 nt readout code: csh019 `preflight/run_preflight.sh` (HW 3 vs HW 0 comparison), csh017
  `run_lane.sh` and the lncRNA `run_control_randi.sh` (csh017 / csh018, ±3 runs), `run_local.sh`.
- Results, cohort tables, orders and weights (see `../data/`, `../model_weights/`, Zenodo).
