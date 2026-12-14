# Code versions of the fine-tuning runs

`loris_core/` in this repo is a copy of the analysis repo's package working tree as of 2026-11-23, with the package renamed to `loris_core` (identifiers only; reversing the rename reproduces the source bytes, so the md5 values below, taken on the source files, still identify the code). Three package files carry small release patches that do not change training (`train/checkpoint.py`, `train/finetune.py`: checkpoint classes always imported from `loris_core`; `models/spliceai2.py`: no default SpliceAI2 clone path); see `PATCHES.md`. `loris_core/train/finetune.py` there has md5 `a4a2cb749bcfc6963fec170c9eed3088` and mtime 2026-10-27. Much of that working tree was never committed: the only commit touching `loris_core/train/finetune.py` is `1cbcc38` (2026-08-07). Every run trained on randi from an rsync'd copy without `.git`, so `summary.json` always records `git_commit: "uninitialized"`. For each arm, the section below gives the training dates, how the training-time code was established, the diff against the vendored package along the code paths the run's recorded flags use, and a verdict.

| Arm | Trained | Training-time code | Vendored package reproduces it? | `training_time_*.py` saved |
|---|---|---|---|---|
| SpliceAI-LORIS, Pangolin-LORIS (csp001) | 2026-08-07/08 | commit `1cbcc38`, `finetune.py` md5 `6fb9a0aa` (archived as `git archive 1cbcc38` in the SpliceAI supplementary package) | **Yes.** A 3-step CPU run gives bitwise-identical weights under `1cbcc38` and the vendored package. Split and window counts are identical. | no (not needed) |
| AlphaGenome-LORIS (csp027) | 2026-10-09 | working tree, `finetune.py` md5 `c80e63c7` (archived in the AlphaGenome supplementary package, verified via `CODE_MD5.tsv`). The `alphagenome.py` that ran (md5 `3fef9757`) is not preserved. | **Yes.** Only differences: default-off flags, and AdamW receives only the trainable parameters, which is numerically the same. | no (not needed) |
| SpliceBERT-LORIS (csp040) | 2026-10-25/26 | working tree between the 2026-10-15 snapshot (md5 `5b997977`) and the 2026-10-27 vendored file. Not preserved byte-exact. | **Yes**, given the two dated copies that bracket it: default-off flags, an equal-value loss refactor, and the same AdamW list (all parameters trainable). | no (not recoverable, not needed) |
| SpliceTransformer-LORIS (csp045) | 2026-11-03 | working tree = the vendored files (`finetune.py` `a4a2cb74`; randi copies md5-identical) | **Yes**, same code | no |
| mRNA-FT / lncRNA-FT controls (csp060) | 2026-11-20/21 | working tree = the vendored files, plus `finetune_chr1test.py` (md5 logged at training, equal to the bundled copy) | **Yes**, same code. Split counts recomputed and identical. | no |
| joint-train control (csp038) | 2026-09-25/26 | HEAD `4199c95` plus an uncommitted `finetune.py` (+602/−109). Not recoverable. | **No change found.** Config keys, step counts, splits, bit-identical random inits, metric code, re-validation of s0 epoch 9 and the early-stop epochs all match. | no (not recoverable) |

None of the GPU runs is bitwise deterministic (AMP/bf16, cuDNN, DataLoader workers). "Reproduces" means the same recipe, data, sampling and selection, not bit-identical weights.

## SpliceAI-LORIS and Pangolin-LORIS (csp001)

- **Trained:** 2026-08-07 19:42 to 2026-08-08 about 05:20 (CDT) on randi (Slurm jobs 13951154–13978739), with `loris_core` run from an rsync'd copy of the analysis repo (`summary.json` `git_commit = "uninitialized"`, because the copy had no `.git`).
- **Code version:** commit `1cbcc38` (2026-08-07 03:41, "Add SpliceAI/Pangolin fine-tuning stack (csp001)"). `loris_core/train/finetune.py` md5 `6fb9a0aa8084d84c3b18707093bf4f24` (416 lines). How this was established:
  1. No commit after `1cbcc38` touches `loris_core/`, and every later working-tree change to a module this path imports has a later mtime (`spliceai.py` 2026-09-27, `splice_bed.py` 2026-10-08, `finetune.py` 2026-10-27, `metrics.py` 2026-11-16).
  2. The run records carry the `1cbcc38` signature. `config.json` has exactly the 23 keys of the `1cbcc38` config dict, without the later `objective`, `model_class`, `num_params` and `num_trainable` keys. `train.log` prints `params=… steps/epoch=…` without `trainable=`, and `objective=` instead of the later `objective(top1l)=`.
  3. The archived training code in `cisplice-manuscript/supplementary_materials/spliceai-ft/finetuning/code/cisplice/` is `git archive 1cbcc38`. Checked file by file against `git show 1cbcc38:<file>`: 0 differences.
  4. `train.sbatch`, `convert_spliceai_official.py` and `convert_pangolin.py` are unchanged since `1cbcc38`.
- **Vendored package vs `1cbcc38`:**
  - `finetune.py` (416 → 1,347 lines): every added flag is off by default and is not used by the csp001 command. These flags are `--val-bed`, `--objective` (default `top1l`), `--select-per-arm`, `--ckpt-prefix`, `--samples-per-epoch`, `--tx-table`, `--mask-bed`, `--label-tile`, `--shard-genes`, `--schedule` (default `cosine`), `--label-smoothing` (default 0), `--signal-track`, `--prefix-loss` and `--periodic-ckpt`. The 16 options the csp001 command sets keep their meaning, and the options it leaves at their defaults keep the same defaults (`--val-batch 16`, `--min-delta 0`, `--amp-dtype float16`, AMP on, `--max-steps None`). `--bed` and `--genome-h5` now accept repeats; a single pair takes the original single-arm path. The code-path changes that remain have no numerical effect. AdamW now receives `[p for p in params if p.requires_grad]`, which is the same list for SpliceAI because all parameters are trainable. `validate()` now also computes approximate AP, which is reported only and uses no RNG. `config.json` and `summary.json` gain extra keys.
  - `models/spliceai.py`: adds `bn_momentum` (default 0.1, the PyTorch default the csp001 models trained with) and optional block-tap outputs (off by default). The default forward pass is unchanged.
  - `datasets/splice_bed.py`: adds `ignore_bed_path`, `tx_table`, `mask_bed_path` and `label_tile` (all default `None`), and makes the `tabix` import lazy. The default windowing and labelling are unchanged.
  - `utils/metrics.py`: new functions only. `topk_accuracy` and `approximate_ap` are unchanged. `train/checkpoint.py`, `models/warmstart.py` and `_io/_genome.py` are unchanged.
- **Empirical checks (lab0, 2026-11-23, torch 2.7.1):**
  - Split: with the vendored package the csp001 split gives 143,764 train and 7,528 val windows, the numbers in the training logs. The sample lists hash identically under `1cbcc38` and the vendored package.
  - Training: I ran the recorded csp001 command for 3 optimizer steps (24 micro-batches; CPU, `--num-workers 0`, 20 val genes) with `1cbcc38` and with the vendored package, for `spliceai_m1` and `pangolin_r1_t0`. The resulting weights are **bitwise identical** between the two versions, as are the validation metrics. The weights moved away from init, so the step really changed them.
  - Init converters: `convert_spliceai_official.py` with the vendored package and the bundled `pytorch_model.py` rebuilds `init/spliceai_m1..5.init.pt` with bitwise-identical state dicts. The only difference is the extra `bn_momentum: 0.1` config key, which is the value used in training. `convert_pangolin.py` rebuilds the 236 Pangolin trunk tensors bit-identically, but the new 3-class head comes from the unseeded torch RNG, so it differs on every run. This was checked by running it twice. Exact Pangolin reproduction therefore needs the original `init/pangolin_r*_t*.init.pt` files.
- **Verdict:** running the recorded csp001 commands with the vendored package reproduces the same training behaviour. Bitwise equality holds only on CPU with a fixed worker count. The GPU runs used AMP fp16 and 4 DataLoader workers and are not bitwise deterministic either way. No `training_time_finetune.py` is needed for these two arms.

## AlphaGenome (csp027)

- **Training dates:** off-target mask 2026-10-08 17:33 and delta init 2026-10-08 17:41 (lab0, `build_*.log`); training 2026-10-09 15:29-17:54 CDT on randi (job 16317438_1); fp32 twin `best.lncrna.fp32.pt` written 2026-10-09 17:54.
- **Code version:** no git commit. `loris_core/models/alphagenome.py` was never committed and randi ran an rsync of the working tree (`summary.json` `git_commit` = `uninitialized`). Training-time `loris_core/train/finetune.py` = md5 `c80e63c79ca5abd4fa567383639cb813` (66,206 bytes, mtime 2026-10-08 17:35:09). This was established in the AlphaGenome supplementary package (`M/supplementary_materials/alphagenome-ft/README.md`, section Code): randi's bytecode caches `finetune.cpython-312.pyc` record that source size and mtime, and their code objects are byte-identical to this file compiled with the same interpreter. Rechecked here: the frozen copy `M/supplementary_materials/alphagenome-ft/finetuning/code/cisplice/train/finetune.py` has md5 `c80e63c7...` (= `CODE_MD5.tsv` "shipped"), and applying `finetune_py.post_training.patch` forward to it gives md5 `5b997977ee6af135cb259a8dd8ba0e4a` (= the randi and lab0 files at the 2026-10-16 fetch). The patch adds `--label-smoothing` and per-arm `--tx-table`. Its base is that 2026-10-16 file, not the vendored file: `patch -R` on the vendored `finetune.py` (md5 `a4a2cb74...`, 2026-10-27) fails 1 of 12 hunks. The training-time file itself is archived in the supplementary package.
- **Other modules on the AG path (frozen package vs vendored, md5):** `models/alphagenome.py`, `datasets/splice_bed.py`, `datasets/splice_bed_signal.py`, `train/checkpoint.py`, `_io/_genome.py`, `models/spliceai.py`, all `__init__.py` are identical. `utils/metrics.py` differs only in training-loss helpers that this path does not use (`site_consistency_loss` edited, 3 functions added); `topk_accuracy` and `approximate_ap` are byte-identical (AST check). Also different but not used by this path: `contrast_splice.py`, `_shuffle.py`, `sptransformer.py`, and the vendored-only `models/additive.py`, `datasets/deletion_pair.py` (import-time only). Caveat: the frozen and vendored `alphagenome.py` are both the 2026-10-10 version (md5 `46f7b7f9...`). The PEFT run used its predecessor (md5 `3fef9757...`, not found on lab0). Per the supplementary README, the change only adds the `full` mode branch and leaves the `head`/`dec` code unchanged. This could not be re-verified byte for byte.
- **Diff, training-time vs vendored `finetune.py`, checked against the recorded flags** (`--val-bed x2 --val-name lncrna mrna --select-per-arm --patience-on lncrna --window 8192 --flank 4096 --label-tile 1000 --mask-bed --objective auprc --samples-per-epoch 9000 --max-epochs 15 --patience 4 --lr 5e-4 --weight-decay 1e-4 --effective-batch 16 --micro-batch 16 --val-batch 8 --seed 0 --no-amp`):
  - New flags `--label-smoothing` (default 0 -> same `nn.CrossEntropyLoss(ignore_index=-100)`) and `--prefix-loss` / `--periodic-ckpt` (default off -> no `AdditiveSpliceAI` wrapper, `total = loss`, same as before). `--tx-table` changed to `nargs="+"` but this run does not use it.
  - Optimizer: the training-time code passed `model.parameters()` (all 451 M, the frozen base included). The vendored code passes only the `requires_grad` ones. The frozen base has `requires_grad=False` and so `grad is None`, and PyTorch AdamW skips such parameters entirely (no update, no weight decay, no state). The trainable parameters are the same in the same order, so the updates are numerically the same. The only effect is a smaller param list.
  - Unchanged: data/split/mask/label-tile construction, `RandomSampler(num_samples=9000)`, cosine schedule over 8,445 steps, the `validate()` exact-AP objective, `PerArmSelector` and patience on `lncrna`, checkpoint/summary writing. `config.json` gets the same keys (the new keys are only written when their flag is set). No new RNG draws before or during training on this path.
- **Verdict:** running the recorded command with the vendored package reproduces the same training behaviour: same recipe, sampling stream, loss, optimizer updates and selection. It is not bit-exact on GPU (no deterministic mode; bf16 autocast), the same as the original run. External versions still matter: torch 2.11.0+cu129 and `alphagenome_pytorch` 0.3.0 on randi; the init was built on lab0 with port 0.3.1.dev12+g0f1bd2e78, and csp027 gate G5 checked the lab0 vs randi logits.
- **training_time files saved:** no. No behaviour-relevant change was found. The provenance patch and `CODE_MD5.tsv` are copied under `finetune/alphagenome/provenance/`.

## SpliceBERT (csp040)

- **Trained:** 2026-10-25 19:32 to 2026-10-26 ~04:45 (CDT), randi array 17052476 (seeds 2020-2023 as jobs 17052477 / 17052850 / 17053614 / 17055440, seed 2024 as 17052476). Executed file: `/ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py` (an rsync of the analysis working tree; `summary.json` `git_commit` = "uninitialized", no `.git` on randi).
- **Code version:** uncommitted working tree as of 2026-10-25. `loris_core/train/finetune.py` was not frozen at training time and is not recoverable byte-exact: the current file (md5 `a4a2cb74`, the vendored one) was last modified 2026-10-27 04:03, after training, and randi's copy is now that same file (md5 and mtime checked 2026-11-23). The training-time file lies between two dated copies: the 2026-10-15 snapshot in `M/supplementary_materials/pangolin-ft.ls/finetuning/code/` (md5 `5b997977`) and the 2026-10-27 working tree. The train.log line formats (`params=… trainable=…`, `val arm val val windows=`, `samples/epoch=`, `objective(top1l)=`) match both.
- **Diff 2026-10-15 → vendored (all of it):** (1) new `--prefix-loss` / `--periodic-ckpt` flags (additive model), both default off and unused here; (2) the loss sum was refactored (`total = loss`, then `+ w * aux` only with a signal head), which gives the same value; (3) AdamW now gets `[p for p in model.parameters() if p.requires_grad]` instead of `model.parameters()`. All 19,448,323 parameters are trainable (`num_trainable` = `num_params` in config.json), so the list and its order are the same.
- **Other modules on the path, vendored vs training time:** `models/splicebert.py` (mtime 2026-08-10), `datasets/splice_bed.py` (2026-10-08), `train/checkpoint.py` (2026-08-07), `_io/_genome.py`, `models/__init__.py`, `datasets/__init__.py` were all last modified before training, and randi's copies have the same md5 as the vendored ones. `utils/metrics.py` changed after training (2026-11-16), but only by adding new loss functions: `topk_accuracy` and `approximate_ap`, the two functions `validate()` calls, are byte-identical to the 2026-10-15 snapshot.
- **Flags of the recorded command, checked against the vendored argparse and code paths:** `--window 300 --flank 300` (dataset geometry, adapter `flanking_size` 300 comes from the init checkpoint), `--samples-per-epoch 654284` (`RandomSampler(replacement=False, num_samples=…)`), `--num-val-genes 1000 --split-seed 0`, `--max-epochs 20 --patience 5`, `--lr 1e-4 --weight-decay 1e-4`, `--effective-batch 64 --micro-batch 32`, `--num-workers 4`, `--seed <Y>`. Defaults it relied on, unchanged: `--objective top1l`, `--schedule cosine`, `--label-smoothing 0`, AMP fp16 on (no `--no-amp`), `--amp-dtype float16`, `--val-batch 16`, `--min-delta 0`. None of the later default-off knobs (`--val-bed`, `--tx-table`, `--mask-bed`, `--label-tile`, `--signal-track`, `--shard-genes`, `--prefix-loss`, `--periodic-ckpt`) is triggered. The vendored package writes the same config.json keys as the recorded one.
- **Init chain:** `convert_gtex_splicebert.py` (mtime 2026-08-10 03:06; outputs 03:07, unchanged since; no run log). `rewrap_splicebert.py` ran 2026-10-25 19:25 (log in `logs/`), but its mtime is 20:55 the same day and its only git commit (manuscript `8634c72`) is from 2026-10-26, so the exact file that ran is not preserved. Its recorded log lines match the current code, and it only changes `config.flanking_size` (asserted to be lossless).
- **Verdict:** the recorded arguments run with the vendored package reproduce the training behaviour: same data, model, optimizer, schedule, loss, selection and RNG consumption (CUDA nondeterminism aside). Caveat: this rests on the bracketing copies and mtimes, not on a frozen copy of the training-time `finetune.py`. Training env: torch 2.8.0, transformers 4.57.1.
- **training_time files saved:** none (no behaviour change found, and no recoverable training-time copy).

## SpliceTransformer (csp045)

- **Trained:** 2026-11-03 05:13 to 14:17 (CST), randi array 17504461 task 5 (`full`, lr 1e-4). Executed file: `/ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/cisplice/train/finetune.py` (an rsync of the analysis working tree; `summary.json` `git_commit` = "uninitialized").
- **Code version:** uncommitted working tree with `finetune.py` md5 `a4a2cb74` (the vendored file). Its last modification (2026-10-27 04:03) is before training, and randi's copy today has the same md5 and mtime. The model module `models/sptransformer.py` (md5 `ec993905`, mtime 2026-11-02 00:58, also before training) and `datasets/splice_bed.py`, `train/checkpoint.py`, `_io/_genome.py`, `models/__init__.py`, `datasets/__init__.py` are likewise identical on randi and in the vendored package, all modified before training. `utils/metrics.py` changed after training (2026-11-16), but only by adding loss functions. `topk_accuracy` / `approximate_ap` are byte-identical to the 2026-10-15 snapshot, and the selection metric here (`--objective auprc`) is scikit-learn's `average_precision_score`, not loris_core code.
- **Flags checked against the vendored argparse and code paths:** `--window 1000 --flank 4000`, `--num-val-genes 1000 --split-seed 0`, `--objective auprc`, `--patience 4`, `--samples-per-epoch 64000`, `--max-epochs 15`, `--lr 1e-4 --weight-decay 1e-4`, `--effective-batch 64 --micro-batch 8 --val-batch 16`, `--num-workers 4 --seed 0`, `--no-amp`, `--val-bed`/`--val-genome-h5` ×2 (validation-only arms; the train arm still holds out its own 1,000 val genes because `--train-num-val-genes` defaults to `--num-val-genes`), `--val-name lncrna mrna`, `--select-per-arm`, `--patience-on lncrna`. All are present with the same semantics. The vendored code writes exactly the recorded config.json keys.
- **Model-side check:** the 2026-10-08 → 2026-11-02 change to `sptransformer.py` only adds the LoRA arm (`lora_rank` default 0 = off; new `LoRALinear`, `_apply_lora`), so the `full` path is unchanged. The init `sptransformer.full.init.pt` (2026-10-08, md5 `c698de2c`) has no LoRA fields and loads with the defaults. `convert_sptransformer.py` was also edited after the init was built (2026-11-02, LoRA arm), and the 2026-10-08 file is not preserved. Its `full` arm is a strict load of the published weights with no random parameters, so a rebuild with the vendored converter gives the same weights.
- **Verdict:** the vendored package is the training-time code for this arm, so the recorded arguments reproduce the training (fp32, CUDA nondeterminism aside). Training env: torch 2.4.1+cu121, sinkhorn-transformer 0.11.4, axial-positional-embedding 0.3.12.
- **training_time files saved:** none needed.

## Control matched FT (csp060)

- **Trained:** m1 (both arms) on 2026-11-20, 15:25–16:19 (randi job 18199811). m2–m5 on
  2026-11-21, 01:35–04:18 (randi job 18211425, H200/A100).
- **Code:** the uncommitted working tree of the analysis repo, i.e. the vendored `loris_core/`
  (`train/finetune.py` md5 `a4a2cb74`) plus `finetune_chr1test.py` (md5
  `398538580e07130b68c709a37dd0e968`). `summary.json` has `git_commit: "uninitialized"` and the
  sbatch echo has `commit=NA`, because the randi copy has no `.git`. Evidence:
  1. Every `A/cisplice/**/*.py` was last modified on or before 2026-11-16 (`finetune.py`
     2026-10-27, `utils/metrics.py` 2026-11-16), before training. No package commits came after
     1cbcc38. The vendored copy is `diff -rq`-identical to the working tree.
  2. The csp060 README records an empty lab0 → randi drift gate (`rsync -ani --checksum`) at
     2026-11-20 15:13.
  3. The `finetune_chr1test.py` md5 logged in all 9 slurm outputs equals the bundled copy. The
     init md5s logged at training equal the current csp001 `init/spliceai_m<k>.init.pt`.
  4. `config.json` and `train.log` have the vendored output format: `model_class`,
     `num_params`, `num_trainable` and `objective` keys, the `params=… trainable=…` line, and
     "validation-only arm" lines.
- **Flags and code paths checked:** `--val-bed`/`--val-genome-h5` (validation-only arms),
  `--val-name mrna lncrna`, `--select-per-arm` (`PerArmSelector`, `patience_on=None` so any
  selector resets patience), `--objective` at its default `top1l`, `train_num_val_genes` at its
  default (= `--num-val-genes 400`), and `splice_bed.TEST_CHROMS`. `TEST_CHROMS` is still a
  module global read at call time in `_build_split_samples` (lines 401/403), so the wrapper's
  monkeypatch works on the vendored package. A recount with the vendored `SpliceSiteBedDataset`
  reproduces train 47,465 / 46,369 windows (3,011 / 5,639 genes) and val 5,332 / 3,221 windows
  (400 genes each).
- **Verdict:** same code. Running the recorded arguments with the vendored package reproduces
  the training procedure. Results will not be bit-identical, because of GPU and AMP
  nondeterminism. No default or behaviour change was found. No `training_time_*.py` was saved.
- **Caveat:** the m2–m5 logs contain no package md5. That the randi copy was the same on
  2026-11-21 is inferred from lab0 mtimes (no package edit after 2026-11-16) and the drift gate
  of 2026-11-20.

## Control joint training (csp038)

- **Trained:** 2026-09-25 18:23 to 2026-09-26 03:40 (randi job 15399869, A100-PCIE-40GB). The
  smoke run was 15399754.
- **Code:** HEAD `4199c95` (its `loris_core/` content equals 1cbcc38) plus an **uncommitted
  working-tree diff**, as recorded in `runs/submit.log`: `finetune.py` +602/−109 vs HEAD (≈ 909
  lines), `splice_bed.py` +45, `spliceai.py` +35, `metrics.py` +146, `models/__init__.py` +40,
  `_io/__init__.py` +12, plus several untracked modules. `git_commit` is `"uninitialized"` and
  no trainer md5 was recorded.
- **Training-time `finetune.py` is not recoverable.** It is not in git, and no copy of matching
  length exists on lab0: searching `/data1`, `/home/kenchen` and `/data0` found only 416-,
  625-, 1254-, 1304- and 1347-line versions. The vendored `finetune.py` (1347 lines, 2026-10-27)
  was extended after this run. All later flags are default-off and gated by their own
  arguments: `--samples-per-epoch`, `--schedule constant_halvings`, `--tx-table`/`--shard-genes`,
  `--save-every-epoch`, `--patience-on`, `--mask-bed`, `--label-tile`, `--signal-track`/aux,
  `--label-smoothing`, `--prefix-loss`/`--periodic-ckpt`, `--train-num-val-genes`. The bundled
  `train.sbatch` was edited 2026-09-29: it gained the `TRAIN_ARMS`, `INIT_PREFIX`,
  `RECIPE_ARGS`, `TEST_ARGS`, `SPLIT_SEED` and `PY_BIN` env knobs, and the training-time
  `job.log` echo lines lack them. With its defaults it expands to exactly the recorded
  `command:` line. `submit.sh` predates the submit (mtime 2026-09-25 18:21).
- **Behavioural checks, vendored package against the recorded run:**
  1. Recipe knobs: every key of the recorded `config.json` matches what the vendored code writes
     for the recorded arguments. The vendored code also writes `model_class`, `num_params` and
     `num_trainable` (output format only). steps/epoch `ceil(ceil(289,546 / 32) / 2) = 4,525`
     and total steps 90,500 match the log.
  2. Data: the vendored dataset reproduces train 145,782 / 143,764 and val 12,112 / 7,528
     windows.
  3. Init: re-minting the 5 random inits with the vendored `SpliceAI(SpliceAIConfig())` after
     `set_seed(S)` gives state_dicts **bit-identical** to the stored `.init.pt` files. The newer
     `bn_momentum` field defaults to 0.1, the PyTorch default, so it is unchanged.
  4. Metric: the AST bodies of `approximate_ap` and `topk_accuracy` are identical at 1cbcc38 and
     in the vendored tree.
  5. Validation: running the vendored `finetune.validate(objective="approx_ap")` with bf16 on
     the `joint-base.s0` epoch-9 checkpoint (lab0 RTX 5070 Ti) reproduces the recorded values.
     mRNA objective 0.909798 vs 0.909798; lncRNA 0.689906 vs 0.690702 (|Δ| ≤ 8e-4, bf16 on a
     different GPU). Val position counts are identical (60,560,000 / 37,640,000).
  6. Selection and stopping: the checkpoint names (`epoch_ckpt_name`) and the early-stop epochs
     (14, 14, 16, 12, 17 = last epoch any selector improved + 5) match `PerArmSelector` with
     `patience_on=None`.
- **Verdict:** the exact training-time trainer cannot be restored. For every flag the run used,
  the vendored code takes paths whose behaviour matches the recorded run on every check above.
  No concrete default or behaviour change was found. No `training_time_*.py` was saved, because
  none is recoverable.
