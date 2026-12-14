# Fine-tuning code (LORIS)

This folder holds the code and run records used to train the eight fine-tuned or retrained models in the manuscript. Five are the LORIS models (lncRNA fine-tunes of SpliceAI, Pangolin, AlphaGenome, SpliceBERT and SpliceTransformer). Three are the SpliceAI control recipes of Fig. 2c. It contains code and small configs only. Weights, checkpoints, BEDs, genomes and prediction tables are not included; the released LORIS weights are in the Zenodo deposit.

**Every file here is a copy of what was run, with the package renamed to `loris_core` (identifiers only).** Launchers are kept as run, code paths repointed to this repository: `CODE_DIR` defaults to this repository's root and every script a launcher calls is its copy in this folder. Their data paths (inits, BEDs, genomes, run directories) keep the original absolute cluster paths (randi `/home/kenchen/...`, `/ess/scratch/...`, `/gpfs/...`) as a record, and the ones in the analysis tree sit under `WORK_DIR`; see Environment for the variables that override them. `MANIFEST.tsv` lists the source path and sha256 of every copied file, and `PATCHES.md` the diff of every copy changed beyond the rename. In the tables, `A/` is the analysis repo (`~/Documents/cisplice/cisplice`) and `M/` the manuscript repo (`~/Documents/cisplice/cisplice-manuscript`); neither is public, so these paths are provenance only. `CODE_VERSIONS.md` records which code version trained each arm and whether the vendored package reproduces it.

## Layout

```
loris_core/                     # vendored trainer package (analysis-repo working tree, unmodified)
finetune/
 |- README.md                 # this file
 |- CODE_VERSIONS.md          # training-time code version per arm + reproducibility check
 |- MANIFEST.tsv              # dest path, source path, sha256 for every copied file; `distributed` = no for run records
 |- PATCHES.md                # diff of every copy changed beyond the rename (launcher code paths, ...)
 |- loris_core.pyproject.toml   # the analysis repo's pyproject (dependency list of loris_core/)
 |- data_prep/                # splice-site BED builders + recovered build commands
 |- spliceai/  pangolin/  alphagenome/  splicebert/  sptransformer/     # the 5 LORIS arms
 |- control_matched_ft/       # Fig. 2c: matched mRNA-FT and lncRNA-FT controls (csp060)
 |- control_joint_training/   # Fig. 2c: joint mRNA+lncRNA training from scratch (csp038)
```

Each arm folder has its launcher(s), init converter(s), run-list TSVs and `run_configs/<run>.config.json`. The trainer's other run records (`*.summary.json`, `*.epoch_checkpoints.tsv`, `split_counts.tsv`, `data_prep/logs/`) are listed in `MANIFEST.tsv` with source path and sha256 (`distributed` = no) but are not distributed, neither in git nor in the Zenodo deposit; the values this README quotes from them (best epochs, selected checkpoints, split counts) are given in the text.

## Environment

`loris_core/` is the analysis repo's in-house package, vendored unmodified (see `CODE_VERSIONS.md`). Put the repo root on `PYTHONPATH`, or `pip install -e .` with `finetune/loris_core.pyproject.toml`. Its declared dependencies are numpy, h5py, polars, pandas, tqdm and torch. The trainer also needs `pytabix` (module `tabix`) and scikit-learn (`--objective auprc`). The arms add `transformers` (SpliceBERT), `alphagenome_pytorch` (AlphaGenome) and `sinkhorn_transformer` + `axial_positional_embedding` (SpliceTransformer). The training environments were a PyTorch conda env on randi (A100 GPUs, Slurm partition `gpuq`); arm sections give versions where they were logged.

Environment variables read by the launchers and converters:

| Variable | Used by | Meaning |
|---|---|---|
| `CODE_DIR` | all launchers | this repository (default: computed from the script's location; under `sbatch`, which runs a spool copy, the script path comes from `scontrol show job`) |
| `WORK_DIR` | all launchers | the analysis tree holding the inits, BEDs, run matrices and run directories as run (default `~/Documents/cisplice/cisplice`, not public; data only, no code is run from it) |
| `TORCH_BIN`, `PY_BIN`, `PYT`, `TORCH_PY` | launchers | Python environment (bin dir or interpreter) |
| `BED_DIR`, `BED`, `MRNA_BED`, `MASK_BED`, `GENOME`, `INIT_CKPT`, `RUN_ROOT`, `RUNS_TSV` | arm launchers | individual inputs / outputs (defaults under `WORK_DIR` or `~/db/`) |
| `ALPHAGENOME_WEIGHTS` | AlphaGenome launcher, `loris_core` | base `model_all_folds.safetensors` |
| `SPT_ROOT` | `sptransformer/convert_sptransformer.py`, `test_sptransformer.py` | upstream SpliceTransformer clone (published checkpoint at `model/weights/SpTransformer_pytorch.ckpt`) |
| `SPLICEAI_ROOT` | `spliceai/convert_spliceai_official.py` | local Illumina/SpliceAI clone; `--official-repo` defaults to `$SPLICEAI_ROOT/spliceai` |
| `REMOTE`, `R_CODE` | `control_joint_training/submit.sh` | ssh host and the remote checkout of this repository |

## Shared trainer

All eight arms train with `python -m loris_core.train.finetune` (`loris_core/train/finetune.py`). The csp060 controls call it through `control_matched_ft/finetune_chr1test.py`, which only narrows the test hold-out to chr1 before calling `main()`. It rebuilds the model from a self-describing `*.init.pt`, whose `model_class` field selects the SpliceAI, AlphaGenome, SpliceBERT or SpliceTransformer wrapper in `loris_core/models/`. It reads splice sites on the fly from a tabix-indexed BED plus an integer-encoded genome HDF5 (`loris_core.datasets.splice_bed.SpliceSiteBedDataset`). Labels are none = 0, donor = 1, acceptor = 2, with donors on the last and acceptors on the first exonic base.

The split is gene-disjoint: SpliceAI's test chromosomes 1, 3, 5, 7 and 9 are held out, and `--num-val-genes` random genes of the rest (seed `--split-seed`) form the validation set. Training uses AdamW with cosine annealing to 0 per optimizer step and no warm-up. Micro-batches are accumulated to `--effective-batch`, and the loss is cross-entropy with ignore index −100. After every epoch the model is validated and the best epoch is kept, with early stopping after `--patience` epochs. Each run writes `config.json`, `summary.json`, `epoch_checkpoints.tsv`, `train.log` (with the exact command) and the checkpoint(s). All newer options are opt-in and off by default.

## Arms at a glance

| Model (manuscript) | Handle | Folder | Exp. | Start weights | Training data | Final checkpoint per member | Members |
|---|---|---|---|---|---|---|---|
| SpliceAI-LORIS | `spliceai.lncrna.ens` | `spliceai/` | csp001 | published SpliceAI-10k m1–m5 | GENCODE v50lift37 lncRNA, GRCh37 | `best.pt` (val top-1L) | 5 |
| Pangolin-LORIS | `pangolin.lncrna.ens12` | `pangolin/` | csp001 | published Pangolin v2 trunks + new 3-class head | same | `best.pt` (val top-1L) | 12 |
| AlphaGenome-LORIS | `ag.decFT.lr5e-4.S16384` | `alphagenome/` | csp027 | AlphaGenome all-folds (frozen) + decoder LoCon adapters + splice head | GENCODE v50 lncRNA, GRCh38 | `best.lncrna.pt` (lncRNA val AP), shipped as `best.lncrna.fp32.pt` | 1 |
| SpliceBERT-LORIS | `splicebert.lncrna.ens` | `splicebert/` | csp040 | SpliceBERT fine-tuned on SpliceAI GTEx (seeds 2020–2024) | GENCODE v50lift37 lncRNA, GRCh37 | `best.pt` (val top-1L) | 5 |
| SpliceTransformer-LORIS | `spt.fullFT.lr1e-4` | `sptransformer/` | csp045 | published SpliceTransformer | GENCODE v50 lncRNA, GRCh38 | `best.lncrna.pt` (lncRNA val AP) | 1 |
| mRNA-FT (control) | `spliceai.novmrnaFT.ens` | `control_matched_ft/` | csp060 | published SpliceAI-10k m1–m5 | GTEx mRNA genes, chr3/5/7/9 | `best.mrna.pt` (mRNA val top-1L) | 5 |
| lncRNA-FT (control) | `spliceai.novlncFT.ens` | `control_matched_ft/` | csp060 | published SpliceAI-10k m1–m5 | GENCODE v50lift37 lncRNA genes, chr3/5/7/9 | `best.lncrna.pt` (lncRNA val top-1L) | 5 |
| joint-train (control) | `jointbase.ens` | `control_joint_training/` | csp038 | random init, seeds 0–4 | GTEx mRNA + GENCODE v50lift37 lncRNA, GRCh37 | per-epoch file at the best gmean of mRNA/lncRNA val approx. AP | 5 |

The settings of the five LORIS models are summarized in Supplementary Table 6; the per-arm
tables below are the full record, with the recorded command of each run.

## SpliceAI-LORIS (`finetune/spliceai/`)

| Item | Value |
|---|---|
| Manuscript handle | `spliceai.lncrna.ens` = SpliceAI-LORIS (members `spliceai.lncrna.m1` … `m5`; the `loris` arm of the Zenodo deposit; earlier internal names CoreSplice / FRESP) |
| Experiment ID | csp001, lncRNA arm (array tasks 0–4 of the 34-task csp001 array; tasks 17–33 are the abandoned csp001 mRNA arm and are not part of the paper) |
| Backbone | SpliceAI-10k, re-implemented in PyTorch as `loris_core.models.spliceai.SpliceAI` (`mode="vanilla"`, 696,739 parameters, BN ε = 10⁻³ as in the published Keras model). Three-class output: none / donor / acceptor |
| Init source | The five published SpliceAI-10k models `spliceai1.h5` … `spliceai5.h5` (Illumina/SpliceAI, `spliceai/models/`). `convert_spliceai_official.py` loads each through `pytorch_model.py`, remaps it to the vanilla class (classifier channels permuted to none/donor/acceptor) and asserts the copy reproduces the published probabilities to < 10⁻⁴. Command: `python convert_spliceai_official.py --official-repo <dir with pytorch_model.py + models/spliceai{1..5}.h5> --out-dir init/` (default `--official-repo` = `$SPLICEAI_ROOT/spliceai`) → `init/spliceai_m<k>.init.pt`. One LORIS member per published model |
| Training data | `gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz` (GENCODE v50lift37 multi-exon lncRNA, GRCh37; see `data_prep/`) + GRCh37 genome HDF5 (`GRCh37.primary_assembly.genome.fa.h5`), read on the fly (`loris_core.datasets.splice_bed.SpliceSiteBedDataset`). Gene-disjoint split: chr1, 3, 5, 7, 9 held out (test); 1,000 random genes of the rest = validation (`--split-seed 0`). 143,764 train windows, 7,528 val windows (4,365 donor / 4,427 acceptor val sites). Output window 5,000 nt + 5,000 nt flank per side (15 kb input) |
| Recipe | Full fine-tuning (all 0.70 M parameters). AdamW (lr 10⁻⁴, weight decay 10⁻⁴, default β/ε); cosine annealing to 0 over 20 epochs × 2,247 steps = 44,940 optimizer steps, per step, no warm-up. Effective batch 64 = micro-batch 8 × 8 accumulation steps. AMP float16. Cross-entropy (ignore index −100, no label smoothing). Max 20 epochs, patience 5, min-delta 0, seed 0 |
| Selection | After every epoch: mean of donor and acceptor top-1L accuracy (K = number of annotated sites) on the 1,000 validation genes; `best.pt` = best epoch. Best epochs m1–m5: 10, 17, 19, 19, 6 (`run_configs/m<k>.summary.json`, `.epoch_checkpoints.tsv`; run records, not distributed) |
| Launcher | `train.sbatch` (randi, partition gpuq, 1 GPU, 12 h). `sbatch --array=0-4 pipeline/train.sbatch` (task k−1 → member m<k>) |
| Final checkpoint | `A/analysis/spliceai-pangolin_FT/spliceai.ss-class.FT/lncrna/m<k>/best.pt` (not bundled; the released weights are in the Zenodo deposit) |
| Code version | commit `1cbcc38`; see `CODE_VERSIONS.md` |

Exact command (m1, from `train.log`; m2–m5 differ only in `m1` → `m<k>` and the node-local genome path):

```bash
/home/kenchen/opt/miniforge3.202511/envs/torch/bin/python /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py \
  --init-ckpt /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/init/spliceai_m1.init.pt \
  --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz \
  --genome-h5 /tmp/kenchen-13951154/genome.fa.h5 --window 5000 --flank 5000 --num-val-genes 1000 --split-seed 0 \
  --max-epochs 20 --patience 5 --lr 1e-4 --weight-decay 1e-4 --effective-batch 64 --micro-batch 8 \
  --num-workers 4 --seed 0 \
  --out-dir /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/spliceai.ss-class.FT/lncrna/m1
```

(`train.sbatch` runs this as `python -m loris_core.train.finetune …` after copying the genome HDF5 to node-local disk.)

Files:
- `train.sbatch`: the csp001 Slurm array (SpliceAI tasks 0–4, Pangolin tasks 5–16; identical to `finetune/pangolin/train.sbatch`).
- `convert_spliceai_official.py`: published SpliceAI `.h5` → `init/spliceai_m<k>.init.pt` (+ equivalence assert).
- `pytorch_model.py`: PyTorch port of the published SpliceAI Keras model that the converter imports from `--official-repo`. Origin: an untracked file we added to a local clone of Illumina/SpliceAI (commit `2f4bbb7`); not part of the upstream repo. See the licence note under External inputs.
- `run_configs/m<k>.config.json`: the trainer's recorded recipe (`summary.json`, `epoch_checkpoints.tsv`: run records, not distributed).

## Pangolin-LORIS (`finetune/pangolin/`)

| Item | Value |
|---|---|
| Manuscript handle | `pangolin.lncrna.ens12` = Pangolin-LORIS (members `pangolin.lncrna.r{1,2,3}t{0,2,4,6}`) |
| Experiment ID | csp001, lncRNA arm (array tasks 5–16) |
| Backbone | Pangolin trunk (SpliceAI-10k architecture) in the same `loris_core.models.spliceai.SpliceAI` class (BN ε = 10⁻⁵, PyTorch default); Pangolin's eight tissue output layers are replaced by one randomly initialized three-class (none / donor / acceptor) layer. 696,739 parameters |
| Init source | The 12 published Pangolin v2 networks `final.{r}.{t}.3.v2` (r = 1, 2, 3; t = 0, 2, 4, 6; tkzeng/Pangolin, `pangolin/models/`, commit `5cf94b8`). `convert_pangolin.py` transfers the 236 trunk tensors via `loris_core.models.warmstart.load_pangolin_backbone` and asserts that only `classifier.*` is missing. Command: `python convert_pangolin.py --pangolin-dir <Pangolin>/pangolin/models --out-dir init/` → `init/pangolin_r<r>_t<t>.init.pt`. **The new head is drawn from the unseeded torch RNG**, so a re-run gives a different head (checked: trunk bit-identical, head differs); exact reproduction needs the original `init/pangolin_*.init.pt` files (not bundled) |
| Training data | As SpliceAI-LORIS (same BED, genome, split, windows) |
| Recipe | As SpliceAI-LORIS (full fine-tuning incl. the new head; lr 10⁻⁴, wd 10⁻⁴, cosine, batch 64 = 8 × 8, AMP fp16, 20 epochs, patience 5, seed 0) |
| Selection | As SpliceAI-LORIS (val mean top-1L; `best.pt`). Best epochs r1t0, r1t2, r1t4, r1t6, r2t0, r2t2, r2t4, r2t6, r3t0, r3t2, r3t4, r3t6: 12, 9, 14, 7, 14, 18, 16, 12, 13, 15, 12, 17. Ensemble = mean of the 12 members |
| Launcher | `train.sbatch`, `sbatch --array=5-16 pipeline/train.sbatch` (task 5 + 4(r−1) + t/2 → member r<r>t<t>) |
| Final checkpoint | `A/analysis/spliceai-pangolin_FT/pangolin.ss-class.FT/lncrna/r<r>t<t>/best.pt` (not bundled) |
| Code version | commit `1cbcc38`; see `CODE_VERSIONS.md` |

Exact command (r1t0, from `train.log`; the others differ only in the member name and the node-local genome path):

```bash
/home/kenchen/opt/miniforge3.202511/envs/torch/bin/python /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py \
  --init-ckpt /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/init/pangolin_r1_t0.init.pt \
  --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz \
  --genome-h5 /tmp/kenchen-13969246/genome.fa.h5 --window 5000 --flank 5000 --num-val-genes 1000 --split-seed 0 \
  --max-epochs 20 --patience 5 --lr 1e-4 --weight-decay 1e-4 --effective-batch 64 --micro-batch 8 \
  --num-workers 4 --seed 0 \
  --out-dir /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pangolin.ss-class.FT/lncrna/r1t0
```

Files:
- `train.sbatch`: identical copy of `finetune/spliceai/train.sbatch`.
- `convert_pangolin.py`: published Pangolin networks → `init/pangolin_r<r>_t<t>.init.pt`.
- `run_configs/r<r>t<t>.config.json`: the trainer's recorded recipe (`summary.json`, `epoch_checkpoints.tsv`: run records, not distributed).

## AlphaGenome-LORIS (`finetune/alphagenome/`)

| Item | Value |
|---|---|
| Manuscript handle | `ag.decFT.lr5e-4.S16384` (AlphaGenome-LORIS; base comparator `ag.base.S16384`). Single model, no ensemble |
| Experiment ID | csp027 (`A/analysis/alphagenome_ft/`), 16 kb arm, run dir `csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384` |
| Backbone | AlphaGenome all-folds model in the PyTorch port `alphagenome_pytorch` (training env 0.3.0 on randi; init built on lab0 with 0.3.1.dev12+g0f1bd2e78), 450.5 M parameters, frozen. Wrapper `loris_core.models.alphagenome.AlphaGenomeForSpliceSite`: own fp32 `Conv1d(1536, 5, 1)` splice head on the 1-bp embedding, initialised from AG's human splice-site head; 3 classes `{none, donor, acceptor}` with `none = logsumexp(Not, Donor-, Acceptor-)` |
| Init source | Published weights `model_all_folds.safetensors` (sha256 `8c1cde573ba9f462e8aa91fd9c6e13ea6bd004857c429932d6c64db386e13595`), from https://huggingface.co/gtca/alphagenome_pytorch (not redistributed, licence). Delta init (adapters + head; LoCon up-projections zero, so the init reproduces the base logits; adapter seed 0) built with `python analysis/alphagenome_ft/pipeline/build_init.py --sequence-length 16384 --flank 4096` (cwd = analysis repo root; defaults `--modes head dec tower --rank 8 --alpha 16 --compute bf16 --seed 0`), giving `init/ag.dec.S16384.F4096.init.pt`. The init pins the base by sha256; `$ALPHAGENOME_WEIGHTS` overrides the path |
| Training data | GRCh38 GENCODE v50 lncRNA BED `gencode_v50_lncrna_dataset.GRCh38.bed.gz` (256,654 sites) + genome `GRCh38.primary_assembly.genome.fa.h5`. Geometry S = 16,384 input = W 8,192 output + 2 x 4,096 flank; `--label-tile 1000` (labels only where a W = 1,000 tiling would label). Train-only off-target mask `offtarget_mask.v50_allgene_minus_lncrna.GRCh38.bed.gz` (619,959 non-lncRNA GENCODE v50 sites set to ignore), built by `build_offtarget_mask.py --all-bed data/spliceai-data/hg38/gencode_v50_allgene_dataset.GRCh38.bed.gz --lncrna-bed data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz --out analysis/alphagenome_ft/data/offtarget_mask.v50_allgene_minus_lncrna.GRCh38.bed.gz`. Split: test = chr1, 3, 5, 7, 9; 1,000 val genes (split seed 0). Logged: 94,927 train windows; validation-only arms lncRNA 4,625 windows (3,870 donors / 3,967 acceptors, 33.2 M positions) and GTEx-primary mRNA `gtex_primary_dataset.GRCh38.bed.gz` 6,991 windows (14,812 / 15,353, 53.0 M positions; forgetting guard, not used for selection) |
| Recipe | Trainable: rank-8, alpha-16 LoCon (`SameLoCon`) on the 21 decoder convs + `embedder_1bp.project_in`, + head = 960,005 of 451,412,618 params. AdamW lr 5e-4, wd 1e-4; cosine annealing to 0 per optimizer step over 15 x 563 = 8,445 steps, no warm-up; effective batch 16 = micro 16 x grad-accum 1; precision: bf16 compute inside the wrapper (AG mixed policy), trainer AMP off (`--no-amp`); max 15 epochs, 9,000 windows per epoch (random sample of the 94,927); patience 4 on lncRNA val; plain cross-entropy (ignore -100), no label smoothing, no gradient clipping; seed 0 |
| Selection | Per-epoch exact average precision (sklearn), mean of donor and acceptor, on each validation arm (`--objective auprc --select-per-arm --patience-on lncrna`). Final = `best.lncrna.pt`, epoch 14 of 15 (lncRNA val AP 0.6784; mRNA val AP 0.8729). Arm (dec vs head/tower, lr 5e-4) chosen in csp027 by val AP plus an MPRA gate (only dec improved bridge and MFASS on both metrics) |
| Launcher | `finetune/alphagenome/train.sbatch`, array task 1 of `runs.S16384.tsv` (`1 dec 5e-4`); randi `gpuq`, A100-PCIe-40GB, job 16317438_1 (2026-10-09, 2.4 h, peak 19.6 GB, torch 2.11.0+cu129) |
| Final checkpoint | `A/analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384/best.lncrna.pt` (delta only; not bundled). Scored and shipped as its fp32-compute twin `best.lncrna.fp32.pt` (sha256 `18e42a658f039067e73dc2929e8929bbdad5d382d005a8175fe5b3db6da47fdf`, = `M/supplementary_materials/alphagenome-ft/finetuning/weights/ag.decFT.lr5e-4.S16384.pt`), made by `python analysis/alphagenome_ft/pipeline/set_compute.py <run>/best.lncrna.pt <run>/best.lncrna.fp32.pt --compute fp32` (same delta tensors, only `config["compute"]` changed). Loading needs the base weights above |

Submission (randi, from `analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/`; the 16 kb matrix was submitted as `--array=0-2`, this run is task 1):

```bash
sbatch --array=1 --export=ALL,RUNS_TSV=$PWD/../config/runs.S16384.tsv,S=16384,F=4096,EFFECTIVE_BATCH=16,MICRO_BATCH=16,SAMPLES_PER_EPOCH=9000,RUN_SUFFIX=.S16384 ../pipeline/train.sbatch
```

Recorded command (`train.log`, absolute paths kept as a record):

```bash
/home/kenchen/opt/miniforge3.202511/envs/alphagenome/bin/python /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py --init-ckpt /home/kenchen/Documents/cisplice/cisplice/analysis/alphagenome_ft/init/ag.dec.S16384.F4096.init.pt --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz --genome-h5 /home/kenchen/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --val-bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz --val-genome-h5 /home/kenchen/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --val-bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/hg38/gtex_primary_dataset.GRCh38.bed.gz --val-genome-h5 /home/kenchen/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 --val-name lncrna mrna --select-per-arm --patience-on lncrna --window 8192 --flank 4096 --label-tile 1000 --mask-bed /home/kenchen/Documents/cisplice/cisplice/analysis/alphagenome_ft/data/offtarget_mask.v50_allgene_minus_lncrna.GRCh38.bed.gz --num-val-genes 1000 --split-seed 0 --objective auprc --patience 4 --samples-per-epoch 9000 --max-epochs 15 --lr 5e-4 --weight-decay 1e-4 --effective-batch 16 --micro-batch 16 --val-batch 8 --num-workers 4 --seed 0 --no-amp --out-dir /home/kenchen/Documents/cisplice/cisplice/analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384
```

(`train.sbatch` runs it as `python -m loris_core.train.finetune` with `ALPHAGENOME_WEIGHTS` exported; the log shows the module's file path.)

Files:
- `train.sbatch`: randi Slurm launcher (copied from the current analysis tree; its later edits only add the csp044 `RUN_ROOT` / 4th-column `micro` overrides, which default to the values this run used).
- `runs.S16384.tsv`: 16 kb run matrix (task -> arm, lr).
- `build_init.py`: builds the delta warm-start `init/ag.<mode>.S<S>.F<F>.init.pt` from the published weights.
- `build_offtarget_mask.py`: builds the train-only off-target label mask from the all-gene and lncRNA GRCh38 BEDs.
- `set_compute.py`: writes the fp32-compute twin of a delta checkpoint (used for the scored/shipped weight).
- `run_configs/dec.lr5e-4.S16384.config.json`: the run's recorded recipe (its `.summary.json` and `.epoch_checkpoints.tsv`, the final summary and per-epoch validation ledger, are run records, not distributed).
- `provenance/finetune_py.post_training.patch`, `provenance/CODE_MD5.tsv`: training-code provenance from the AlphaGenome supplementary package (see CODE_VERSIONS.md; the patch maps the training-time finetune.py to the 2026-10-16 working-tree file, not to the vendored one).

External inputs:
- AlphaGenome PyTorch port `alphagenome_pytorch` (0.3.0 used for training) and the all-folds weights `model_all_folds.safetensors` (https://huggingface.co/gtca/alphagenome_pytorch; AlphaGenome model terms apply, not redistributed; sha256 above). Cite Avsec et al. (AlphaGenome) and the port.
- GENCODE v50 (GRCh38) comprehensive GTF, for the lncRNA and all-gene BEDs (see `finetune/data_prep/`).
- GTEx-primary GRCh38 splice BED for the mRNA validation arm (see `finetune/data_prep/`).
- GRCh38 primary-assembly genome FASTA (GENCODE), encoded to `GRCh38.primary_assembly.genome.fa.h5` with `loris_core/datasets/encode_genome.py`.

Cross-check with Supplementary Table 6 (`supp_ft_settings.tex`): strategy, 0.96 M of 451 M trainable, GRCh38 v50, lr 5e-4, AdamW wd 1e-4, cosine per step without warm-up, effective batch 16, 15 epochs, patience 4, AP, 1 member, 9,000 of 94,927 windows per epoch all match. One wording mismatch: the caption calls the head "a new splice-site head", but the head is initialised from AlphaGenome's own human splice-site head (weights copied), not randomly.

## SpliceBERT-LORIS (`finetune/splicebert/`)

| Item | Value |
|---|---|
| Manuscript handle | `splicebert.lncrna.ens` (members `splicebert.lncrna.2020` … `.2024`); analysis-repo label `splicebert.mlm-mrna-lncrna-ft.ens` (lineage MLM → SpliceAI-GTEx mRNA → lncRNA) |
| Experiment ID | csp040 (`A/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/`) |
| Backbone | SpliceBERT.1024nt (BERT, 6 layers, hidden 512) with its 3-class token head (none / donor / acceptor), wrapped by `loris_core.models.splicebert.SpliceBERTForSpliceSite` at `flanking_size` 300; 19,448,323 parameters |
| Init source | The five published SpliceBERT models fine-tuned on SpliceAI's GTEx data (`SpliceBERT.SpliceAI-GTEx.<2020..2024>.pt`, raw `BertForTokenClassification` state dicts with their trained head; SpliceBERT-analysis release `SpliceBERT_on_SpliceAI-GTEx.model_weights.tgz`, md5 `b3147311…`). Seed `s` starts from GTEx member `s`. Chain: (1) `convert_gtex_splicebert.py` wraps each state dict into a loris_core checkpoint at `flanking_size` 0 (strict load + round-trip check), (2) `rewrap_splicebert.py` copies it with `flanking_size` 300 (same tensors; asserts the 300-nt logits equal the flank-0 model's central 300, max \|Δ\| 0). Init md5: 2020 `4574ebc2`, 2021 `9eea1287`, 2022 `ff9952f9`, 2023 `9c2cf3a2`, 2024 `a5dbfc6e` |
| Training data | `gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz` (GENCODE v50lift37 lncRNA, md5 `8fe528ae…`) + GRCh37 primary-assembly genome HDF5, read on the fly (`loris_core.datasets.splice_bed`). Window 300 / flank 300 (900-nt input, central 300 nt scored). Chr 1, 3, 5, 7, 9 held out; 1,000 val genes (split seed 0). 2,207,028 train windows; 116,546 val windows (4,365 donor / 4,427 acceptor sites) |
| Recipe | Full fine-tuning (all 19.4 M parameters). AdamW lr 1e-4, weight decay 1e-4 (β and ε at PyTorch defaults), cosine annealing to 0 per optimizer step over 20 × 10,224 = 204,480 steps, no warm-up, no gradient clipping. Effective batch 64 = micro-batch 32 × 2 accumulation. AMP fp16 (GradScaler). ≤ 20 epochs, patience 5. 654,284 windows per epoch (random draw without replacement; = csp002's epoch size, 0.30 of a full pass). Cross-entropy (ignore index -100), no label smoothing. Training seed = member year (2020 … 2024) |
| Selection | After every epoch: mean donor/acceptor top-1L (top-K, K = number of annotated sites) on the lncRNA val genes; `best.pt` = best epoch. Best epochs: 2020 ep 8, 2021 ep 6, 2022 ep 11, 2023 ep 6, 2024 ep 12 (all stopped early by patience, epochs 11–17). Ensemble = mean of the five members |
| Launcher | `train.sbatch` (array 0-4, task i → seed 2020 + i), submitted from the csp040 folder: `sbatch --array=0-4%4 pipeline/train.sbatch` (randi array 17052476, A100 40 GB, 2026-10-25/26) |
| Runtime env | randi `miniforge3.202511/envs/torch`: torch 2.8.0, transformers 4.57.1, pytabix |
| Final checkpoint | `A/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/runs/seed<Y>/best.pt` (md5 2020 `07506973`, 2021 `ba9d8555`, 2022 `cdf59ce7`, 2023 `04055b87`, 2024 `2a832ba5`); not bundled |

Init chain (step 1 has no log; the command is the script defaults, which match its outputs in
`splicebert/gtex_wrapped/`; step 2 is the recorded command from `logs/rewrap_init.20261025-192537.log`):

```bash
cd ~/Documents/cisplice/cisplice
python analysis/splicebert_ft/pipeline/convert_gtex_splicebert.py   # defaults: --base-model ~/bigdata/models/SpliceBERT/models/SpliceBERT.1024nt (config only) --src-dir analysis/splicebert_ft/splicebert/SpliceBERT_on_SpliceAI-GTEx.model_weights --out-dir analysis/splicebert_ft/splicebert/gtex_wrapped --flank 0
cd analysis/splicebert_ft
python /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_accuracy/rewrap_splicebert.py --out-dir csp040.mlm-mrna-lncrna-ft/init
```

Recorded training command (seed 2020, `runs/seed2020/train.log`; the other seeds differ only in
`--seed`, the init year, the out dir and the job's `/tmp` genome path):

```bash
/home/kenchen/opt/miniforge3.202511/envs/torch/bin/python /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py --init-ckpt /home/kenchen/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/init/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz --genome-h5 /tmp/kenchen-17052477/genome.fa.h5 --window 300 --flank 300 --samples-per-epoch 654284 --num-val-genes 1000 --split-seed 0 --max-epochs 20 --patience 5 --lr 1e-4 --weight-decay 1e-4 --effective-batch 64 --micro-batch 32 --num-workers 4 --seed 2020 --out-dir /home/kenchen/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/runs/seed2020
```

Supplementary Table 6 cross-check: strategy (full), trainable parameters (19.4 M), build
(GRCh37 v50lift37), lr 1e-4, AdamW wd 1e-4, cosine no warm-up, batch 64, 20 epochs, patience 5,
top-K, 5 members, 654,284 of 2,207,028 windows per epoch: all match. Precision (AMP fp16) is not
in the table.

Files:
- `train.sbatch`: csp040 Slurm array launcher (as run, code paths repointed to this repository; absolute randi data paths kept as a record). Runs `python -m loris_core.train.finetune` from the vendored package; no other script.
- `convert_gtex_splicebert.py`: step 1 of the init chain (raw GTEx state dict → loris_core checkpoint, flank 0).
- `rewrap_splicebert.py`: step 2 of the init chain (flank 0 → 300). From the manuscript repo (`figures/fig2_accuracy/`); imports `loris_core` from this repository (repo root on `PYTHONPATH`; the source put the analysis repo on `sys.path`). Rerun here, it rebuilds the five csp040 inits with identical configs and tensors.
- `run_configs/seed<Y>.config.json` (Y = 2020 … 2024): the trainer's recorded recipe per seed (`seed<Y>.summary.json`: run record, not distributed).

External inputs (cite, not bundled):
- SpliceBERT.1024nt pretrained model (Chen et al., SpliceBERT; https://github.com/biomed-AI/SpliceBERT). Only its HF config is read, by `convert_gtex_splicebert.py`.
- SpliceBERT models fine-tuned on SpliceAI's GTEx data, `SpliceBERT_on_SpliceAI-GTEx.model_weights.tgz` (https://github.com/chenkenbio/SpliceBERT-analysis, Google Drive link in its README).
- GENCODE v50lift37 lncRNA BED and the GRCh37 primary-assembly genome HDF5 (see `finetune/data_prep/`).

## SpliceTransformer-LORIS (`finetune/sptransformer/`)

| Item | Value |
|---|---|
| Manuscript handle | `spt.fullFT.lr1e-4` (figures); `sptransformer.lncrna.fullFT.lr1e-4` (Supplementary Table 6). Single model, no ensemble |
| Experiment ID | csp045 (`A/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/`, run `runs/full.lr1e-4`, task 5 of `runs.csp045.tsv`). The other five csp045 runs (LoRA 1e-4 / 5e-4 / 1e-3, full 1e-5 / 3e-5) are the screen it was picked from |
| Backbone | Published SpliceTransformer (SpT; conv encoders + Sinkhorn transformer + splice head), wrapped by `loris_core.models.sptransformer.SpliceTransformerForSpliceSite`: input W + 2 × 4,000 nt, 3-class output (none / donor / acceptor) over the central W; 17,076,388 parameters |
| Init source | `SpTransformer_pytorch.ckpt` from https://github.com/ShenLab-Genomics/SpliceTransformer (local checkout at commit `b67a51da`, 2024-11-22; md5 `f9f9c491…`). `convert_sptransformer.py` renames keys, strict-loads it into the adapter with the encoders trainable (`full` arm) and checks a bit-identical round trip. The init used, `A/analysis/sptransformer_ft/init/sptransformer.full.init.pt` (md5 `c698de2c`), was built on 2026-10-08 for csp026 (`init/convert.20261008-031424.log`): `python analysis/sptransformer_ft/pipeline/convert_sptransformer.py` (default `--arms frozen full`), run from `A/` (the copy here reads the published checkpoint from `$SPT_ROOT`). The converter was edited on 2026-11-02 to add the `lora` arm and the 2026-10-08 version is not preserved, but the `full` arm is a strict load of the published weights with no random parameters, so `convert_sptransformer.py --arms full` rebuilds the same weights (the saved config only gains the default `lora_rank` 0 / `lora_alpha` 16) |
| Training data | `hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz` (GENCODE v50 lncRNA) + GRCh38 primary-assembly genome HDF5, read on the fly. Window 1,000 / flank 4,000 (native SpT geometry). Chr 1, 3, 5, 7, 9 held out; 1,000 lncRNA val genes (split seed 0). 678,663 train windows; 33,229 lncRNA val windows (3,870 donor / 3,967 acceptor sites). Monitor only: GTEx mRNA val arm `hg38/gtex_primary_dataset.GRCh38.bed.gz` (52,994 windows, 14,812 / 15,353 sites) |
| Recipe | Full fine-tuning (all 17.1 M parameters; encoder BatchNorm layers kept in eval mode by the adapter's `train()`). AdamW lr 1e-4, weight decay 1e-4 (β and ε at PyTorch defaults), cosine annealing to 0 per optimizer step over 15 × 1,000 = 15,000 steps, no warm-up, no gradient clipping. Effective batch 64 = micro-batch 8 × 8 accumulation. fp32 (`--no-amp`; SpT's Sinkhorn attention breaks under autocast). ≤ 15 epochs, patience 4. 64,000 windows per epoch (random draw without replacement). Cross-entropy, no label smoothing. Seed 0 |
| Selection | After every epoch: exact mean donor/acceptor average precision (`--objective auprc`, scikit-learn) on the lncRNA val genes; `--select-per-arm --patience-on lncrna` writes `best.lncrna.pt` / `best.mrna.pt` / `best.gmean.pt`, early stopping counts on lncRNA only. **Final = `best.lncrna.pt`**, epoch 2 (lncRNA val AP 0.4806; stopped at epoch 6). Arm and lr (full, 1e-4) were chosen among the six csp045 runs with variant-effect benchmarks also considered (Methods: "selected with additional consideration of variant-effect benchmark performance"); the weights were never optimized on them |
| Launcher | `train.sbatch` with `runs.csp045.tsv` (task 5 = `full`, lr 1e-4); `preflight.sbatch` ran first (pytest, LoRA init, micro-batch profile). Submission (randi array 17504461, A100 40 GB, 2026-11-03; `pilot/submit.jobs.log`): see below |
| Runtime env | randi `miniforge3.202511/envs/splicetransformer`: torch 2.4.1+cu121, sinkhorn-transformer 0.11.4, axial-positional-embedding 0.3.12, pytabix, pysam, scikit-learn |
| Final checkpoint | `A/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/runs/full.lr1e-4/best.lncrna.pt` (md5 `86dddbe2`); not bundled |

Submission (from the csp045 folder; the `#SBATCH` header in `train.sbatch` still carries csp026's
defaults, overridden on the command line):

```bash
cd ~/Documents/cisplice/cisplice/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full
sbatch --job-name=csp045 --qos=priority --array=0-5%3 --time=12:00:00 \
    --export=ALL,RUN_ROOT=$PWD,RUNS_TSV=$PWD/../config/runs.csp045.tsv,MRNA_BED=$HOME/Documents/cisplice/cisplice/data/spliceai-data/hg38/gtex_primary_dataset.GRCh38.bed.gz \
    ../pipeline/train.sbatch
```

Recorded training command (`runs/full.lr1e-4/train.log`):

```bash
/home/kenchen/opt/miniforge3.202511/envs/splicetransformer/bin/python /ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py --init-ckpt /home/kenchen/Documents/cisplice/cisplice/analysis/sptransformer_ft/init/sptransformer.full.init.pt --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz --genome-h5 /tmp/kenchen-17504461/genome.fa.h5 --window 1000 --flank 4000 --num-val-genes 1000 --split-seed 0 --objective auprc --patience 4 --samples-per-epoch 64000 --max-epochs 15 --lr 1e-4 --weight-decay 1e-4 --effective-batch 64 --micro-batch 8 --val-batch 16 --num-workers 4 --seed 0 --no-amp --val-bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz --val-genome-h5 /tmp/kenchen-17504461/genome.fa.h5 --val-bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/hg38/gtex_primary_dataset.GRCh38.bed.gz --val-genome-h5 /tmp/kenchen-17504461/genome.fa.h5 --val-name lncrna mrna --select-per-arm --patience-on lncrna --out-dir /home/kenchen/Documents/cisplice/cisplice/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/runs/full.lr1e-4
```

The first `--val-bed` is the training BED itself, so the lncRNA val genes are the same 1,000 genes
the train arm holds out (`--train-num-val-genes` unset → 1,000).

Supplementary Table 6 cross-check: strategy (full), trainable parameters (17.1 M), build (GRCh38
v50), lr 1e-4, AdamW wd 1e-4, cosine no warm-up, batch 64, 15 epochs, patience 4, AP, 1 member,
64,000 of 678,663 windows per epoch: all match. Not stated in the table: fp32 training and the
mRNA val arm (a monitor that affects neither selection nor stopping).

Files:
- `train.sbatch`: shared csp026/csp045 Slurm array launcher (as run, code paths repointed to this repository; absolute data paths kept as a record). Runs `python -m loris_core.train.finetune` from the vendored package; no other script.
- `preflight.sbatch`: csp045 pre-flight (pytest `test_sptransformer.py`, `convert_sptransformer.py --arms lora`, `profile_microbatch.py`, all in this folder). None of its steps builds or changes the `full` init.
- `test_sptransformer.py`: pytest unit tests of the SpT adapter (from the analysis repo's `tests/`); the real-weight checks run only with `$SPT_ROOT` set and compare against `shuffle_test/scripts/sptransformer_adapter.py`.
- `profile_microbatch.py`: times one training micro-step per (init, micro-batch) on random input (from the analysis repo's `analysis/sptransformer_ft/pipeline/`).
- `runs.csp045.tsv`: task → (arm, lr) matrix; task 5 = `full`, 1e-4.
- `convert_sptransformer.py`: published SpT weights (`$SPT_ROOT`) → `sptransformer.{frozen,full,lora}.init.pt`.
- `run_configs/full.lr1e-4.config.json`: recorded recipe (`full.lr1e-4.summary.json`: run record, not distributed).

External inputs (cite, not bundled):
- SpliceTransformer published weights `model/weights/SpTransformer_pytorch.ckpt` (You et al., Nat. Commun. 2024; https://github.com/ShenLab-Genomics/SpliceTransformer).
- GENCODE v50 (GRCh38) lncRNA BED, GTEx mRNA GRCh38 BED (val monitor) and the GRCh38 primary-assembly genome HDF5 (see `finetune/data_prep/`).

## Control: matched mRNA-FT / lncRNA-FT (`finetune/control_matched_ft/`)

Both arms share one recipe and one launcher. Only the training BED and the selector used for the
final checkpoint differ.

| Item | mRNA-FT (control) | lncRNA-FT (control) |
|---|---|---|
| Manuscript handle | `spliceai.novmrnaFT.ens` (members `spliceai.novmrnaFT.m1..m5`) | `spliceai.novlncFT.ens` (members `spliceai.novlncFT.m1..m5`) |
| Label (Fig. 2c, Supp. Table 1) | "mRNA-FT (control)" | "lncRNA-FT (control)" |
| Experiment ID | csp060 (m1) + csp060 `rigorous_test` (m2–m5) | same |
| Backbone | SpliceAI-10k (`loris_core.models.spliceai.SpliceAI`, 3-class head, 696,739 parameters, all trainable), window 5,000 + 5,000 nt flank per side | same |
| Init source | Published SpliceAI-10k model k (`spliceai1.h5` … `spliceai5.h5`), converted by the csp001 converter (`finetune/spliceai/`) to `spliceai-pangolin_FT/init/spliceai_m<k>.init.pt`. Member k starts from model k. md5 at training: m1 `4f6d07ba`, m2 `5893d8c3`, m3 `b4e4fb54`, m4 `07397803`, m5 `565ae053` | same |
| Training data | GTEx (SpliceAI) genes on chr3/5/7/9 (`make_beds.sh` → `gtex.chr3579.GRCh37.bed.gz`, md5 `4b703d21`): 3,411 genes, of which 400 are validation genes (split seed 0). Train = **3,011 genes, 47,465 windows, 95,905 sites** | GENCODE v50lift37 lncRNA genes on chr3/5/7/9 (`lncrna.chr3579.GRCh37.bed.gz`, md5 `fed602ad`): 6,039 genes, 400 of them validation. Train = **5,639 genes, 46,369 windows, 50,229 sites** |
| Validation | Both arms score both reserved sets every epoch: mRNA 400 genes (5,332 windows) and lncRNA 400 genes (3,221 windows). Test = chr1 only (`finetune_chr1test.py` sets `splice_bed.TEST_CHROMS = ("chr1",)`). All counts are in `split_counts.tsv` (`count_splits.py`) | same |
| Recipe | AdamW (lr 1e-4, weight decay 1e-4), cosine decay to 0 per optimizer step over 20 epochs (no warm-up); effective batch 64 (micro-batch 8 × 8 accumulation steps); AMP fp16; ≤ 20 epochs; patience 5; one-hot cross-entropy (`ignore_index=-100`); seed 0; 742 steps/epoch | same; 725 steps/epoch |
| Selection | `--select-per-arm` saves `best.{mrna,lncrna,gmean}.pt`. Patience resets when **any** of the three selectors improves (no `--patience-on`). Final = `best.mrna.pt` (max mRNA val mean donor/acceptor top-K, K = n sites). Selected epochs m1–m5: 10, 7, 9, 7, 9 | Final = `best.lncrna.pt` (max lncRNA val top-K). Selected epochs m1–m5: 10, 12, 9, 15, 18. For m1, `best.lncrna` == `best.gmean` (same epoch) |
| Launcher | m1: `train.m1.sbatch` (array 0 = novmrna, 1 = novlnc; randi job 18199811 after smoke 18199810). m2–m5: `rigorous_test/train.sbatch` (array 0–7%2; task i → branch i / 4, member m(2 + i % 4); job 18211425). Both run `finetune_chr1test.py`, a wrapper around `loris_core.train.finetune.main()`. The member → checkpoint map is in `rigorous_test/models.sh`. The arm set of the figure and table is `v6_controls` in `rigorous_test/arm_sets.py` | same |
| Final checkpoint (not bundled) | `A/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/results/novmrna/best.mrna.pt` (m1); `…/rigorous_test/results/novmrna/m<k>/best.mrna.pt` (m2–m5) | `…/results/novlnc/best.lncrna.pt` (m1); `…/rigorous_test/results/novlnc/m<k>/best.lncrna.pt` (m2–m5) |

Exact command, novmrna m1 (the `command:` line of its `train.log`, absolute paths kept):

```bash
/home/kenchen/opt/miniforge3.202511/envs/torch/bin/python /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/pipeline/finetune_chr1test.py --init-ckpt /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/init/spliceai_m1.init.pt --bed /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/data/gtex.chr3579.GRCh37.bed.gz --genome-h5 /tmp/kenchen-18200924/genome.fa.h5 --val-bed /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/data/gtex.chr3579.GRCh37.bed.gz --val-genome-h5 /tmp/kenchen-18200924/genome.fa.h5 --val-bed /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/data/lncrna.chr3579.GRCh37.bed.gz --val-genome-h5 /tmp/kenchen-18200924/genome.fa.h5 --val-name mrna lncrna --select-per-arm --window 5000 --flank 5000 --num-val-genes 400 --split-seed 0 --max-epochs 20 --patience 5 --lr 1e-4 --weight-decay 1e-4 --effective-batch 64 --micro-batch 8 --num-workers 4 --seed 0 --out-dir /home/kenchen/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/results/novmrna
```

The other 9 members run the same command (checked by normalized string comparison of all 10
`train.log` lines). Only these parts differ: `--init-ckpt …/spliceai_m<k>.init.pt`,
`--out-dir`, the node-local genome path `/tmp/kenchen-<jobid>/genome.fa.h5` and, for novlnc,
`--bed …/data/lncrna.chr3579.GRCh37.bed.gz`. The validation BEDs are the same for both arms.
Training dates: m1 2026-11-20 15:25–16:19; m2–m5 2026-11-21 01:35–04:18 (randi; H200 or
A100 GPUs).

**Methods check ("Comparison of finetuning and training strategies"):** the windows, genes,
seed-0 400-gene validation sets, chr1 test and top-K selection all match. One thing differs from
the shared sentence "early stopping after five consecutive epochs without improvement in the
corresponding validation metric": the patience counter resets when any selector improves (mRNA,
lncRNA or their geometric mean), not only the arm's own metric. The checkpoint is still the best
epoch on the arm's own metric. novlnc m4 and m5 ran all 20 epochs.

Files:
- `train.m1.sbatch`: Slurm launcher for m1 of both arms (csp060 `pipeline/train.sbatch`; as run, code paths repointed to this repository).
- `rigorous_test/train.sbatch`: Slurm launcher for m2–m5 of both arms (same).
- `finetune_chr1test.py`: sets `TEST_CHROMS = ("chr1",)`, then calls `loris_core.train.finetune.main()`.
- `make_beds.sh`: builds the chr3/5/7/9 train/val BEDs and the chr1 test BEDs from the standard GRCh37 BEDs.
- `count_splits.py`: counts genes, windows and sites per BED × split with the real dataset rule.
- `split_counts.tsv`: output of `count_splits.py`, 647 B (run record, not distributed; rerun `count_splits.py` to regenerate).
- `rigorous_test/models.sh`: member → final checkpoint map (`best.mrna` / `best.lncrna`).
- `rigorous_test/arm_sets.py`: arm sets of the training-arms figure and table (`v6_controls` = Fig. 2c and Supp. Table 1).
- `run_configs/{novmrnaFT,novlncFT}.m<k>.config.json`: the recorded `config.json` of each of the 10 members (their `summary.json`, with `per_selector` epochs and objectives, are run records, not distributed).

External inputs (cite, don't bundle):
- Published SpliceAI-10k weights `spliceai1.h5`–`spliceai5.h5` (Jaganathan et al., 2019; Illumina SpliceAI repository).
- Source BEDs `gtex_dataset.GRCh37.bed.gz` (md5 `87f7222a`) and `gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz` (md5 `8fe528ae`), built in `finetune/data_prep/` from the SpliceAI GTEx training annotation and GENCODE v50lift37.
- GRCh37 primary assembly (GENCODE), integer-encoded to `GRCh37.primary_assembly.genome.fa.h5` (`loris_core/datasets/encode_genome.py`).

## Control: joint training from scratch (`finetune/control_joint_training/`)

| Item | Value |
|---|---|
| Manuscript handle | `jointbase.ens` (members `jointbase.s0.ep09`, `s1.ep07`, `s2.ep11`, `s3.ep07`, `s4.ep11`; source run tag `joint-base.s0..s4`) |
| Label (Fig. 2c, Supp. Table 1) | "joint-train (control)" |
| Experiment ID | csp038 (`A/dev/cisplice-bases`, run tag `joint-base`) |
| Backbone | SpliceAI-10k (same class and size as above), trained from scratch |
| Init source | Random init. `make_scratch_init.py --seed S` builds a default `SpliceAIConfig()` after seeding the Python, NumPy and torch RNGs. Seed 0 is the hypothesis-1 init (`dev/hopothesis-1/data/spliceai.scratch.init.pt`), which `make_seed_inits.sh` copies verbatim. Seeds 1–4 are minted by `make_seed_inits.sh`. Files are `dev/cisplice-bases/data/spliceai.scratch.init.s<S>.pt` (md5 s0 `530b5b87`, s1 `4110c827`, s2 `e15f922f`, s3 `5369496f`, s4 `7491be6a`). hypothesis-1's `make_scratch_init.py` is byte-identical to the bundled copy (same sha256), so it is not duplicated. Re-minting with the vendored `loris_core/` gives bit-identical weights for all 5 seeds |
| Training data | Two train arms, concatenated: GTEx mRNA `gtex_dataset.GRCh37.bed.gz` and GENCODE v50lift37 lncRNA `gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz`. Each BED keeps its own gene-disjoint split: test = chr1/3/5/7/9 (paralog 0), 1,000 validation genes (split seed 0). Train = 145,782 mRNA windows (12,385 genes) + 143,764 lncRNA windows (20,835 genes) = 289,546. Validation = 12,112 mRNA and 7,528 lncRNA windows |
| Recipe | AdamW (lr **1e-3**, weight decay 1e-4), cosine decay to 0 per step over 20 epochs (90,500 steps, no warm-up); effective batch 64 (micro-batch **32** × 2 accumulation steps); AMP **bf16**; ≤ 20 epochs; patience 5; one-hot cross-entropy; seed = S (0–4); 4,525 steps/epoch |
| Selection | `--objective approx_ap --select-per-arm --ckpt-prefix joint-base.sS`. Per-domain score = mean donor/acceptor approximate AP (`loris_core.utils.metrics.approximate_ap`: mean precision at the top 0.1L, 0.5L and L). The run writes one checkpoint per epoch in which the mRNA, lncRNA or gmean score improves (`joint-base.sS.<EE>.<mrna>-<lncrna>.pt`). Patience resets when any selector improves. **Final = the `gmean` selector**, `sqrt(mRNA × lncRNA)`. It is the same epoch as the `lncrna` selector in all 5 seeds. Early stop at epochs 14, 14, 16, 12 and 17 |
| Launcher | `submit.sh`: records the commit and diff stat, rsyncs to randi, runs a preflight check, then `sbatch --array=0-4%3` (job 15399869). `train.sbatch` (task i = seed i) stages the genome, runs `python -m loris_core.train.finetune …`, then runs `eval_test.py` (from `dev/cisplice-bases/scripts/`), which only scores the test split and plays no part in training or selection. `run_local.sh` is the lab0 runner without Slurm. It was added later for repro2 and was not used for joint-base |
| Final checkpoint (not bundled) | `A/dev/cisplice-bases/runs/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt`, `…s1/joint-base.s1.07.0.9076-0.6857.pt`, `…s2/joint-base.s2.11.0.9069-0.6935.pt`, `…s3/joint-base.s3.07.0.9101-0.6940.pt`, `…s4/joint-base.s4.11.0.9099-0.6880.pt` |

Exact command, seed 0 (the `command:` line of `runs/joint-base.s0/train.log`, absolute paths kept):

```bash
/home/kenchen/opt/miniforge3.202511/envs/torch/bin/python /home/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py --init-ckpt /home/kenchen/Documents/cisplice/cisplice/dev/cisplice-bases/data/spliceai.scratch.init.s0.pt --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/gtex_dataset.GRCh37.bed.gz --genome-h5 /tmp/kenchen-15399875/genome.fa.h5 --bed /home/kenchen/Documents/cisplice/cisplice/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz --genome-h5 /tmp/kenchen-15399875/genome.fa.h5 --val-name mrna lncrna --select-per-arm --objective approx_ap --ckpt-prefix joint-base.s0 --window 5000 --flank 5000 --num-val-genes 1000 --split-seed 0 --max-epochs 20 --patience 5 --lr 1e-3 --weight-decay 1e-4 --effective-batch 64 --micro-batch 32 --amp-dtype bfloat16 --num-workers 4 --seed 0 --out-dir /home/kenchen/Documents/cisplice/cisplice/dev/cisplice-bases/runs/joint-base.s0
```

Seeds 1–4 differ only in `--init-ckpt …s<S>.pt`, `--ckpt-prefix joint-base.s<S>`, `--seed <S>`,
`--out-dir` and the `/tmp` genome path (checked across all 5 logs). Training dates:
2026-09-25 18:23 to 2026-09-26 03:40 (randi, A100-PCIE-40GB). The bundled `train.sbatch`
(edited 2026-09-29) expands, with its default environment, to exactly this command.

**Methods check:** the random init, 1,000 validation genes per RNA type, chr1/3/5/7/9 hold-out,
lr 1e-3, gmean of the approximate-AP scores (top 0.1L, 0.5L, L) and ≤ 20 epochs all match. Two
details differ:
- "otherwise the same optimization settings as fine-tuning": the optimizer, weight decay,
  cosine schedule and effective batch 64 are the same, but joint training used micro-batch 32
  × 2 (BatchNorm statistics over 32 windows) and bf16, while fine-tuning used 8 × 8 and fp16.
- The patience counter resets when any selector improves, as in csp060 above.

Files:
- `submit.sh`: randi submission script (training-time version, mtime 2026-09-25 18:21, before the 18:23 submit; code paths repointed: it now rsyncs this repository's `loris_core/` and this folder, and only `dev/cisplice-bases/data/` and the BEDs of the analysis tree).
- `train.sbatch`: Slurm array script (task = seed): trains, then scores the test split with `eval_test.py`.
- `eval_test.py`: scores every saved checkpoint of a run on each domain's test split (exact AP, approximate AP, top-1L) with `loris_core.train.finetune.validate`.
- `run_local.sh`: local sequential runner. It was not used for joint-base.
- `make_scratch_init.py`: mints one random-init SpliceAI-10k checkpoint (from `dev/hypothesis-2/pipeline/`; byte-identical to the `dev/hopothesis-1/pipeline/` copy used for s0).
- `make_seed_inits.sh`: s0 = copy of the hypothesis-1 init; s1–s4 = `make_scratch_init.py --seed S`.
- `run_configs/joint-base.s<S>.config.json`: the recorded `config.json` of the 5 seeds (their `summary.json`, whose `per_selector.gmean.best_ckpt` names the final file, are run records, not distributed).

External inputs (cite, don't bundle):
- The two source BEDs above (`finetune/data_prep/`) and the GRCh37 genome HDF5. No pretrained weights are needed.

## Data preparation

`data_prep/README.md` lists the builders and the recovered command for every training BED and genome HDF5. It also gives the BED md5s, re-checked by rebuilding each one, and says which arm uses which BED.

## External inputs (cite, not bundled)

Published weights:
- **SpliceAI-10k** `spliceai1.h5` … `spliceai5.h5` (Jaganathan et al., *Cell* 2019; https://github.com/Illumina/SpliceAI, `spliceai/models/`). The models are under CC BY-NC 4.0, the code under PolyForm Strict 1.0.0. Used by SpliceAI-LORIS and both matched controls. The converter finds the clone through `$SPLICEAI_ROOT`.
- **Pangolin** v2 networks `final.{1,2,3}.{0,2,4,6}.3.v2` (Zeng & Li, *Genome Biol.* 2022; https://github.com/tkzeng/Pangolin, `pangolin/models/`, commit `5cf94b8`, GPL-3.0).
- **AlphaGenome**, PyTorch port `alphagenome_pytorch` 0.3.0 and all-folds weights `model_all_folds.safetensors` (https://huggingface.co/gtca/alphagenome_pytorch; sha256 in `alphagenome/`). Avsec et al.; the AlphaGenome model terms apply.
- **SpliceBERT** `SpliceBERT.1024nt` (Chen et al.; https://github.com/biomed-AI/SpliceBERT), plus the five SpliceAI-GTEx fine-tunes `SpliceBERT_on_SpliceAI-GTEx.model_weights.tgz` (https://github.com/chenkenbio/SpliceBERT-analysis).
- **SpliceTransformer** `SpTransformer_pytorch.ckpt` (You et al., *Nat. Commun.* 2024; https://github.com/ShenLab-Genomics/SpliceTransformer), found through `$SPT_ROOT`.

Annotations and genomes (details in `data_prep/README.md`):
- GENCODE release 50 comprehensive GTF, GRCh38 (`gencode.v50.annotation.gtf.gz`) and its GRCh37 lift (`gencode.v50lift37.annotation.gtf.gz`), from https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/.
- GENCODE `GRCh37.primary_assembly.genome.fa` and `GRCh38.primary_assembly.genome.fa`, encoded to `*.genome.fa.h5` with `loris_core/datasets/encode_genome.py`.
- SpliceAI's GTEx-supported training annotation `gtex_dataset.GRCh37.txt` (Jaganathan et al. 2019). The original download record was not found.
- Ensembl 112 BioMart human paralogue export, used only for the `paralog` flag that excludes genes from evaluation.
- UCSC `hg19ToHg38.over.chain.gz`, used only for the GRCh38 GTEx validation-only arm of AlphaGenome and SpliceTransformer.

Licence note: `spliceai/pytorch_model.py` is our own PyTorch re-implementation of the published SpliceAI Keras model. It was written in a local clone of Illumina/SpliceAI and is not part of upstream. Because SpliceAI's code licence (PolyForm Strict 1.0.0) forbids distributing changes or new works based on it, decide before publication whether this file may be shipped. The converter only needs it to read the `.h5` weights.

## Not reproducible from this folder alone

- **Pangolin init heads:** `convert_pangolin.py` draws the new 3-class head from the unseeded torch RNG, so exact Pangolin-LORIS reproduction needs the original `init/pangolin_r*_t*.init.pt` (not bundled). The SpliceAI and joint-training inits were rebuilt and are bit-identical. The SpliceTransformer `full` init is a strict load of the published weights with no random parameters.
- **GPU nondeterminism:** none of the GPU runs is bitwise deterministic (AMP, cuDNN, DataLoader workers). Re-runs reproduce the recipe and the data and sampling streams, not the exact weights.
- Training-time files that were not preserved byte-exact are listed in `CODE_VERSIONS.md`.
