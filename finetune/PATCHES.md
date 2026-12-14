# Patches in `finetune/`

Every other copied file listed in `MANIFEST.tsv` is a byte-identical copy of its source after the rename below (sha256 re-checked). Diffs below: source (`---`, absolute path in the analysis repos) vs. the released copy (`+++`, repo-relative).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

The launchers are kept as run, with their code paths repointed to this repository: `CODE_DIR` defaults to this repository's root (under `sbatch` the script's path is taken from `scontrol show job`, since Slurm runs a spool copy), and the data, inits and run directories they read and write stay under the analysis tree `WORK_DIR` (default `~/Documents/cisplice/cisplice`, not public). Their recipes are unchanged.

## `finetune/spliceai/train.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; PREREQUISITES comment updated

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pipeline/train.sbatch
+++ finetune/spliceai/train.sbatch
@@ -11,8 +11,8 @@
 # bed.gz + genome HDF5 (no HDF5 build) -- see loris_core.datasets.splice_bed.
 #
 # PREREQUISITES on the cluster (sync + env):
-#   rsync the loris_core/ AND cisplice-data/ checkouts to $CODE_DIR / its sibling
-#   $TORCH_BIN/pip install -e "$CODE_DIR" && $TORCH_BIN/pip install pytabix
+#   rsync this repository to $CODE_DIR and the analysis data tree (BEDs, init/) to $WORK_DIR
+#   $TORCH_BIN/pip install pytabix   (loris_core is imported from $CODE_DIR via PYTHONPATH)
 #   init/*.init.pt built once locally (pipeline/convert_{spliceai_official,pangolin}.py)
 #   and synced, OR rebuilt on the cluster.
 #
@@ -62,13 +62,18 @@
 INIT_NAME="${FAM}_${MEM//t/_t}.init.pt"
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
-EXP_DIR="$CODE_DIR/analysis/spliceai-pangolin_FT"
+EXP_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
 INIT_CKPT="${INIT_CKPT:-$EXP_DIR/init/$INIT_NAME}"
 OUT_DIR="$EXP_DIR/${FAM}.ss-class.FT/${ARM}/${MEM}"
 
-BED_DIR="${BED_DIR:-$CODE_DIR/data/spliceai-data}"
+BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data}"
 declare -A ARM_BED=(
   [lncrna]="$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
   [mrna]="$BED_DIR/gtex_dataset.GRCh37.bed.gz"
```

## `finetune/pangolin/train.sbatch`

identical to `finetune/spliceai/train.sbatch` (same patch)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pipeline/train.sbatch
+++ finetune/pangolin/train.sbatch
@@ -11,8 +11,8 @@
 # bed.gz + genome HDF5 (no HDF5 build) -- see loris_core.datasets.splice_bed.
 #
 # PREREQUISITES on the cluster (sync + env):
-#   rsync the loris_core/ AND cisplice-data/ checkouts to $CODE_DIR / its sibling
-#   $TORCH_BIN/pip install -e "$CODE_DIR" && $TORCH_BIN/pip install pytabix
+#   rsync this repository to $CODE_DIR and the analysis data tree (BEDs, init/) to $WORK_DIR
+#   $TORCH_BIN/pip install pytabix   (loris_core is imported from $CODE_DIR via PYTHONPATH)
 #   init/*.init.pt built once locally (pipeline/convert_{spliceai_official,pangolin}.py)
 #   and synced, OR rebuilt on the cluster.
 #
@@ -62,13 +62,18 @@
 INIT_NAME="${FAM}_${MEM//t/_t}.init.pt"
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
-EXP_DIR="$CODE_DIR/analysis/spliceai-pangolin_FT"
+EXP_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
 INIT_CKPT="${INIT_CKPT:-$EXP_DIR/init/$INIT_NAME}"
 OUT_DIR="$EXP_DIR/${FAM}.ss-class.FT/${ARM}/${MEM}"
 
-BED_DIR="${BED_DIR:-$CODE_DIR/data/spliceai-data}"
+BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data}"
 declare -A ARM_BED=(
   [lncrna]="$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
   [mrna]="$BED_DIR/gtex_dataset.GRCh37.bed.gz"
```

## `finetune/spliceai/convert_spliceai_official.py`

`--official-repo` default `~/Documents/from_github/SpliceAI/spliceai` -> `$SPLICEAI_ROOT/spliceai` (expandvars)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/pipeline/convert_spliceai_official.py
+++ finetune/spliceai/convert_spliceai_official.py
@@ -2,7 +2,7 @@
 r"""Warm-start init checkpoints from the **official Illumina SpliceAI** weights.
 
 For each of the five published models (``spliceai{1..5}.h5``, the Keras-port under
-``~/Documents/from_github/SpliceAI/spliceai``) this:
+``$SPLICEAI_ROOT/spliceai``, ``SPLICEAI_ROOT`` = a local Illumina/SpliceAI clone) this:
 
 1. loads it into the external :class:`SpliceAIModel` (``load_h5_weights``);
 2. remaps its state dict to vanilla ``SpliceAI`` keys via
@@ -24,6 +24,7 @@
 
 import argparse
 import logging
+import os
 import shlex
 import sys
 import time
@@ -37,15 +38,15 @@
 
 logger = logging.getLogger("convert_spliceai_official")
 
-DEFAULT_REPO = Path.home() / "Documents" / "from_github" / "SpliceAI" / "spliceai"
+DEFAULT_REPO = "$SPLICEAI_ROOT/spliceai"  # SPLICEAI_ROOT = local Illumina/SpliceAI clone
 #: BN epsilon that makes the vanilla copy match the published model (see module doc).
 OFFICIAL_BN_EPS = 1e-3
 
 
 def parse_args() -> argparse.Namespace:
     p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    p.add_argument("--official-repo", default=str(DEFAULT_REPO),
-                   help="dir with pytorch_model.py + models/spliceai{1..5}.h5")
+    p.add_argument("--official-repo", default=DEFAULT_REPO,
+                   help="dir with pytorch_model.py + models/spliceai{1..5}.h5 (default: %(default)s)")
     p.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "init"),
                    help="output dir for spliceai_m{m}.init.pt")
     p.add_argument("--members", type=int, nargs="+", default=[1, 2, 3, 4, 5])
@@ -69,7 +70,7 @@
     logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
     logger.info("cwd: %s", Path.cwd())
 
-    repo = Path(args.official_repo).expanduser()
+    repo = Path(os.path.expandvars(args.official_repo)).expanduser()
     out_dir = Path(args.out_dir)
     out_dir.mkdir(parents=True, exist_ok=True)
     sys.path.insert(0, str(repo))
```

## `finetune/alphagenome/train.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; PREREQUISITES comment updated

```diff
--- /data1/Documents/cisplice/cisplice/analysis/alphagenome_ft/pipeline/train.sbatch
+++ finetune/alphagenome/train.sbatch
@@ -24,8 +24,8 @@
 # (pipeline/summarize_val.py).
 #
 # PREREQUISITES on randi:
-#   rsync loris_core/ (package + analysis/alphagenome_ft/{init,data,config,pipeline}) and the two
-#   hg38 BEDs + .tbi; GRCh38 genome H5 under ~/db/gencode/GRCh38/ (read directly from GPFS:
+#   rsync this repository ($CODE_DIR), the analysis tree's analysis/alphagenome_ft/{init,data,config}
+#   and the two hg38 BEDs + .tbi ($WORK_DIR); GRCh38 genome H5 under ~/db/gencode/GRCh38/ (read directly from GPFS:
 #   randi has no node-local disk). $TORCH_BIN = randi `alphagenome` env (torch 2.11+cu129,
 #   alphagenome_pytorch 0.3.0; + pytabix/pysam/scikit-learn pip-added 2026-10-08).
 #   Gates G0-G5 passed (README); MICRO_BATCH from the G3 profile.
@@ -68,11 +68,16 @@
 START=$SECONDS
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs, run matrices and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/alphagenome/bin}"  # torch 2.11 + alphagenome_pytorch 0.3.0
 export ALPHAGENOME_WEIGHTS="${ALPHAGENOME_WEIGHTS:-/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors}"
-EXP_DIR="$CODE_DIR/analysis/alphagenome_ft"
-BED_DIR="${BED_DIR:-$CODE_DIR/data/spliceai-data/hg38}"
+EXP_DIR="$WORK_DIR/analysis/alphagenome_ft"
+BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data/hg38}"
 BED="${BED:-$BED_DIR/gencode_v50_lncrna_dataset.GRCh38.bed.gz}"
 MRNA_BED="${MRNA_BED:-$BED_DIR/gtex_primary_dataset.GRCh38.bed.gz}"
 MASK_BED="${MASK_BED:-$EXP_DIR/data/offtarget_mask.v50_allgene_minus_lncrna.GRCh38.bed.gz}"
```

## `finetune/splicebert/train.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; header names the in-repo rewrap_splicebert.py

```diff
--- /data1/Documents/cisplice/cisplice/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/train.sbatch
+++ finetune/splicebert/train.sbatch
@@ -5,7 +5,7 @@
 # Copy of ../pipeline/train.sbatch (csp002) with only init + geometry changed:
 #   * task i -> seed s = 2020+i, warm-started from init/SpliceBERT.SpliceAI-GTEx.<s>.ckpt.pt
 #     (GTEx member s with its TRAINED head; re-wrapped at flanking_size 300 by
-#     cisplice-manuscript/figures/fig2_accuracy/rewrap_splicebert.py);
+#     finetune/splicebert/rewrap_splicebert.py, from cisplice-manuscript/figures/fig2_accuracy/);
 #   * --window 300 --flank 300: 900-nt input, central 300 read out (train_splicebert.py
 #     logits[:, 301:601]);
 #   * --samples-per-epoch 654284 = csp002's real train windows/epoch (1024/0, 1000 val genes;
@@ -40,12 +40,17 @@
 SEED=$(( 2020 + TID ))
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
-EXP_DIR="$CODE_DIR/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
+EXP_DIR="$WORK_DIR/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
 INIT_CKPT="${INIT_CKPT:-$EXP_DIR/init/SpliceBERT.SpliceAI-GTEx.${SEED}.ckpt.pt}"
 
-BED_DIR="${BED_DIR:-$CODE_DIR/data/spliceai-data}"
+BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data}"
 BED="${BED:-$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz}"
 GENOME="${GENOME:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
 
```

## `finetune/splicebert/rewrap_splicebert.py`

no `sys.path` insert of the analysis repo: `loris_core` imported from this repository (repo root on PYTHONPATH); `--src-dir` default (data) unchanged

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_accuracy/rewrap_splicebert.py
+++ finetune/splicebert/rewrap_splicebert.py
@@ -26,13 +26,12 @@
 
 import torch
 
-ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))
-sys.path.insert(0, str(ANALYSIS))
-from loris_core.train.checkpoint import load_model  # noqa: E402
+from loris_core.train.checkpoint import load_model  # this repository (repo root on PYTHONPATH)
 
 HERE = Path(__file__).resolve().parent
 LOGGER = logging.getLogger("rewrap_splicebert")
-SRC = ANALYSIS / "analysis/splicebert_ft/splicebert/gtex_wrapped"
+#: input checkpoints (step 1 of the init chain) in the analysis tree; data only
+SRC = Path(os.path.expanduser("~/Documents/cisplice/cisplice/analysis/splicebert_ft/splicebert/gtex_wrapped"))
 YEARS = (2020, 2021, 2022, 2023, 2024)
 FLANK = 300  # 300 + 300 + 300 = 900 nt input, central 300 read out
 TOL = 1e-5
```

## `finetune/sptransformer/train.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; PREREQUISITES comment updated

```diff
--- /data1/Documents/cisplice/cisplice/analysis/sptransformer_ft/pipeline/train.sbatch
+++ finetune/sptransformer/train.sbatch
@@ -11,8 +11,8 @@
 # <= 15 epochs, early stop on exact mean donor/acceptor AP on lncRNA val (patience 4).
 #
 # PREREQUISITES on randi (plan Verification 5):
-#   rsync loris_core/ (code + analysis/sptransformer_ft/init/*.init.pt) and the v50 lncRNA
-#   BED + .tbi; GRCh38 genome H5 under ~/db/gencode/GRCh38/
+#   rsync this repository ($CODE_DIR), analysis/sptransformer_ft/init/*.init.pt and the v50 lncRNA
+#   BED + .tbi ($WORK_DIR); GRCh38 genome H5 under ~/db/gencode/GRCh38/
 #   $TORCH_BIN = randi splicetransformer env (torch 2.4.1+cu121, sinkhorn-transformer 0.11.4,
 #   axial-positional-embedding 0.3.12 = lab0's versions; + pytabix/pysam/scikit-learn pip-added
 #   2026-10-08). The default randi torch env lacks the attention libraries.
@@ -51,10 +51,15 @@
 START=$SECONDS
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs, run matrices and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/splicetransformer/bin}"  # torch 2.4.1 + sinkhorn 0.11.4
-EXP_DIR="$CODE_DIR/analysis/sptransformer_ft"
-BED="${BED:-$CODE_DIR/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz}"
+EXP_DIR="$WORK_DIR/analysis/sptransformer_ft"
+BED="${BED:-$WORK_DIR/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz}"
 GENOME="${GENOME:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}"
 MRNA_BED="${MRNA_BED:-}"                  # set -> + GTEx mRNA val arm (monitor only; csp045)
 
```

## `finetune/sptransformer/preflight.sbatch`

`CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; runs the in-repo test_sptransformer.py, convert_sptransformer.py (`--out-dir $EXP_DIR/init`, the source's default location) and profile_microbatch.py; notes `$SPT_ROOT`

```diff
--- /data1/Documents/cisplice/cisplice/analysis/sptransformer_ft/pipeline/preflight.sbatch
+++ finetune/sptransformer/preflight.sbatch
@@ -1,11 +1,12 @@
 #!/usr/bin/env bash
 # csp045 -- setup + pre-flight on one randi A100, before the training array:
-#   1. pytest tests/test_sptransformer.py (splicetransformer env; LoRA tests included)
+#   1. pytest finetune/sptransformer/test_sptransformer.py (splicetransformer env; LoRA tests included)
 #   2. convert_sptransformer.py --arms lora -> init/sptransformer.lora.init.pt (skipped if
 #      present; round trip + logits == published model)
 #   3. profile_microbatch.py (fp32) -> pilot/profile.tsv: lora @ 8, full @ 8
-# Stops at the first failing step. The two 20-step smokes (trainable counts, real-data peak
-# VRAM, speed with the mRNA val arm) then go through train.sbatch:
+# $SPT_ROOT (upstream SpliceTransformer clone) gives the published weights to step 2 and to the
+# real-weight tests of step 1. Stops at the first failing step. The two 20-step smokes
+# (trainable counts, real-data peak VRAM, speed with the mRNA val arm) then go through train.sbatch:
 #   cd ~/Documents/cisplice/cisplice/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full
 #   jid=$(sbatch --parsable ../pipeline/preflight.sbatch)
 #   sbatch --dependency=afterok:$jid --job-name=csp045 --array=0,3 --time=01:00:00 \
@@ -25,9 +26,14 @@
 
 set -euo pipefail
 START=$SECONDS
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 PY="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/splicetransformer/bin}/python"
-EXP_DIR="$CODE_DIR/analysis/sptransformer_ft"
+EXP_DIR="$WORK_DIR/analysis/sptransformer_ft"
 RUN_ROOT="${RUN_ROOT:-$EXP_DIR/csp045.sptransformer_lncRNA_LoRA-full}"
 OUT="$RUN_ROOT/pilot"
 export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore
@@ -40,20 +46,20 @@
 "$PY" -c "import torch, sinkhorn_transformer, pytest, loris_core; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'pytest', pytest.__version__)"
 
 echo "=== [1 pytest] $(date '+%F %T') ==="
-"$PY" -m pytest -q tests/test_sptransformer.py
+"$PY" -m pytest -q finetune/sptransformer/test_sptransformer.py
 
 echo "=== [2 lora init] $(date '+%F %T') ==="
 LORA_INIT="$EXP_DIR/init/sptransformer.lora.init.pt"
 if [[ -s "$LORA_INIT" ]]; then
   echo "skip: $LORA_INIT exists"
 else
-  "$PY" "$EXP_DIR/pipeline/convert_sptransformer.py" --arms lora \
+  "$PY" "$CODE_DIR/finetune/sptransformer/convert_sptransformer.py" --arms lora --out-dir "$EXP_DIR/init" \
       2>&1 | tee "$EXP_DIR/init/convert.lora.$(date '+%Y%m%d-%H%M%S').log"
 fi
 
 echo "=== [3 profile] $(date '+%F %T') ==="
 for arm in lora full; do
-  "$PY" "$EXP_DIR/pipeline/profile_microbatch.py" --init-ckpt "$EXP_DIR/init/sptransformer.$arm.init.pt" \
+  "$PY" "$CODE_DIR/finetune/sptransformer/profile_microbatch.py" --init-ckpt "$EXP_DIR/init/sptransformer.$arm.init.pt" \
       --arm "$arm" --micro-batch 8 --out-tsv "$OUT/profile.tsv"
 done
 column -t "$OUT/profile.tsv"
```

## `finetune/sptransformer/convert_sptransformer.py`

`--base-ckpt` default (a clone under the analysis tree's `misc/`) -> `$SPT_ROOT/model/weights/SpTransformer_pytorch.ckpt`

```diff
--- /data1/Documents/cisplice/cisplice/analysis/sptransformer_ft/pipeline/convert_sptransformer.py
+++ finetune/sptransformer/convert_sptransformer.py
@@ -39,8 +39,7 @@
 logger = logging.getLogger("convert_sptransformer")
 
 EXP_DIR = Path(__file__).resolve().parents[1]
-DEFAULT_CKPT = ("~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer/"
-                "model/weights/SpTransformer_pytorch.ckpt")
+DEFAULT_CKPT = "$SPT_ROOT/model/weights/SpTransformer_pytorch.ckpt"  # SPT_ROOT = upstream clone
 #: arm -> from_pretrained_base kwargs
 ARMS = {"frozen": dict(freeze_encoder=True), "full": dict(freeze_encoder=False),
         "lora": dict(freeze_encoder=True, lora_rank=8, lora_alpha=16.0)}
@@ -48,7 +47,7 @@
 
 def parse_args() -> argparse.Namespace:
     p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    p.add_argument("--base-ckpt", default=DEFAULT_CKPT, help="published SpTransformer_pytorch.ckpt")
+    p.add_argument("--base-ckpt", default=DEFAULT_CKPT, help="published SpTransformer_pytorch.ckpt (default: %(default)s)")
     p.add_argument("--out-dir", default=str(EXP_DIR / "init"), help="where the init checkpoints go")
     p.add_argument("--window", type=int, default=1000, help="round-trip check window length")
     p.add_argument("--arms", nargs="+", default=["frozen", "full"], choices=list(ARMS))
```

## `finetune/sptransformer/test_sptransformer.py`

REPO = repo root (`parents[2]`); `$SPT_ROOT` without a private default (real-weight tests skip when unset); probe adapter = in-repo `shuffle_test/scripts/sptransformer_adapter.py`

```diff
--- /data1/Documents/cisplice/cisplice/tests/test_sptransformer.py
+++ finetune/sptransformer/test_sptransformer.py
@@ -13,10 +13,10 @@
   only (40 wrapped Linears, 279,299 params at rank 8 on the default architecture); only
   those get gradients; round trip with non-zero adapters.
 
-Real-weight checks (skipped when the published checkpoint is absent; root overridable
-with ``$SPT_ROOT``): native-geometry shape ``(B, 4, 9000) -> (B, 1000, 3)``, logits
-equal to the probe adapter
-(``.claude/skills/cisplice_codon_shuffle_probe/scripts/sptransformer_adapter.py``),
+Real-weight checks (skipped unless ``$SPT_ROOT`` points to an upstream SpliceTransformer
+clone with the published checkpoint): native-geometry shape ``(B, 4, 9000) -> (B, 1000, 3)``,
+logits equal to the probe adapter
+(``shuffle_test/scripts/sptransformer_adapter.py``),
 which runs the unmodified upstream ``model/model.py`` (fp32, TF32 off, max abs diff
 <= 1e-5), and the published model with LoRA added gives the published logits.
 """
@@ -41,12 +41,13 @@
 )
 from loris_core.train.checkpoint import load_model, save_checkpoint
 
-REPO = Path(__file__).resolve().parents[1]
-SPT_ROOT = Path(os.path.expandvars(os.path.expanduser(
-    os.environ.get("SPT_ROOT", "~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer"))))
-SPT_CKPT = SPT_ROOT / "model" / "weights" / "SpTransformer_pytorch.ckpt"
-ADAPTER = REPO / ".claude" / "skills" / "loris_codon_shuffle_probe" / "scripts" / "sptransformer_adapter.py"
-needs_weights = pytest.mark.skipif(not SPT_CKPT.exists(), reason=f"no SpT weights at {SPT_CKPT}")
+REPO = Path(__file__).resolve().parents[2]
+_SPT = os.environ.get("SPT_ROOT")                         # upstream SpliceTransformer clone
+SPT_ROOT = Path(os.path.expandvars(os.path.expanduser(_SPT))) if _SPT else None
+SPT_CKPT = SPT_ROOT / "model" / "weights" / "SpTransformer_pytorch.ckpt" if SPT_ROOT else None
+ADAPTER = REPO / "shuffle_test" / "scripts" / "sptransformer_adapter.py"
+needs_weights = pytest.mark.skipif(SPT_CKPT is None or not SPT_CKPT.exists(),
+                                   reason=f"no SpT weights (SPT_ROOT={SPT_ROOT})")
 
 TINY = dict(dim=16, context_len=100, max_seq_len=256, attn_depth=1)
 TINY_W = 100
```

## `finetune/control_matched_ft/train.m1.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; runs the in-repo finetune_chr1test.py

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/pipeline/train.sbatch
+++ finetune/control_matched_ft/train.m1.sbatch
@@ -15,7 +15,7 @@
 # Recipe == csp001 / csp057: init spliceai_m1.init.pt, max_epochs 20, patience 5, lr 1e-4, wd 1e-4,
 # cosine, eff-batch 64 (micro 8 x accum 8), AMP fp16, window/flank 5000, seed 0.
 #
-# PREREQUISITES on randi: rsync loris_core/ (package, drift gate) + this run folder (incl. data/);
+# PREREQUISITES on randi: rsync this repository ($CODE_DIR) + the run folder (incl. data/; $WORK_DIR);
 # spliceai-pangolin_FT/init/spliceai_m1.init.pt present (git-ignored).
 #
 # Submit (from the repo root on randi; <= 2 GPUs):
@@ -45,10 +45,16 @@
 BR="${BRANCHES[$TID]}"
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
+CHR1TEST="$CODE_DIR/finetune/control_matched_ft/finetune_chr1test.py"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
-FT_DIR="$CODE_DIR/analysis/spliceai-pangolin_FT"            # csp001 dir: read init/ only
-VDIR="$CODE_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"
+FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"            # csp001 dir: read init/ only
+VDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"
 INIT_CKPT="${INIT_CKPT:-$FT_DIR/init/spliceai_m1.init.pt}"
 SMOKE="${SMOKE:-}"
 OUT_DIR="${OUT_DIR:-$VDIR/results${SMOKE:+/smoke}/$BR}"
@@ -96,7 +102,7 @@
   [[ -s "$f" ]] || { echo "missing input: $f" >&2; exit 2; }
 done
 [[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }
-md5sum "$INIT_CKPT" "$BED" "$MRNA_BED" "$LNC_BED" "$VDIR/pipeline/finetune_chr1test.py"
+md5sum "$INIT_CKPT" "$BED" "$MRNA_BED" "$LNC_BED" "$CHR1TEST"
 
 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
 python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
@@ -114,7 +120,7 @@
 [[ -n "$MAX_STEPS" ]] && EXTRA+=(--max-steps "$MAX_STEPS")
 
 echo "=== RUN start $(date '+%F %T') ==="
-python "$VDIR/pipeline/finetune_chr1test.py" \
+python "$CHR1TEST" \
     --init-ckpt "$INIT_CKPT" \
     --bed "$BED" --genome-h5 "$LOCAL/genome.fa.h5" \
     --val-bed "$MRNA_BED" --val-genome-h5 "$LOCAL/genome.fa.h5" \
```

## `finetune/control_matched_ft/rigorous_test/train.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; runs the in-repo finetune_chr1test.py

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/train.sbatch
+++ finetune/control_matched_ft/rigorous_test/train.sbatch
@@ -42,10 +42,16 @@
 MEM="m$((2 + TID % 4))"
 
 # --- paths (env-overridable) --------------------------------------------------
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+# code = this repository, three levels above this script (sbatch runs a spool copy of the script,
+# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
+CHR1TEST="$CODE_DIR/finetune/control_matched_ft/finetune_chr1test.py"
 TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
-FT_DIR="$CODE_DIR/analysis/spliceai-pangolin_FT"            # csp001 dir: read init/ only
-VDIR="$CODE_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"   # v1: read-only
+FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"            # csp001 dir: read init/ only
+VDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"   # v1: read-only
 RDIR="$VDIR/rigorous_test"
 INIT_CKPT="${INIT_CKPT:-$FT_DIR/init/spliceai_${MEM}.init.pt}"
 OUT_DIR="${OUT_DIR:-$RDIR/results/$BR/$MEM}"
@@ -92,7 +98,7 @@
   [[ -s "$f" ]] || { echo "missing input: $f" >&2; exit 2; }
 done
 [[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }
-md5sum "$INIT_CKPT" "$BED" "$MRNA_BED" "$LNC_BED" "$VDIR/pipeline/finetune_chr1test.py"
+md5sum "$INIT_CKPT" "$BED" "$MRNA_BED" "$LNC_BED" "$CHR1TEST"
 
 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
 python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
@@ -107,7 +113,7 @@
 df -h "$LOCAL" | tail -1
 
 echo "=== RUN start $(date '+%F %T') ==="
-python "$VDIR/pipeline/finetune_chr1test.py" \
+python "$CHR1TEST" \
     --init-ckpt "$INIT_CKPT" \
     --bed "$BED" --genome-h5 "$LOCAL/genome.fa.h5" \
     --val-bed "$MRNA_BED" --val-genome-h5 "$LOCAL/genome.fa.h5" \
```

## `finetune/control_matched_ft/make_beds.sh`

`CODE_DIR` = this repository; csp060 folder and source BEDs under `WORK_DIR`; runs the in-repo count_splits.py

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/pipeline/make_beds.sh
+++ finetune/control_matched_ft/make_beds.sh
@@ -8,14 +8,17 @@
 # Source BEDs (read-only): gtex_dataset.GRCh37 (SpliceAI's own) and gencode_v50lift37_lncrna_dataset.GRCh37.
 # All paralog flags are kept; header lines (`#...`) pass through.
 #
-# Usage: bash pipeline/make_beds.sh
+# Usage: bash finetune/control_matched_ft/make_beds.sh
 #
 # Author: Ken Chen (chenkenbio@gmail.com)
 set -euo pipefail
 START=$SECONDS
-VDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-CODE_DIR="$(cd "$VDIR/../../.." && pwd)"
-SD="$CODE_DIR/data/spliceai-data"
+# code = this repository; source BEDs and the csp060 run folder stay in the analysis tree WORK_DIR
+HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
+VDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"
+SD="$WORK_DIR/data/spliceai-data"
 OUT="$VDIR/data"
 TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
 mkdir -p "$OUT" "$VDIR/logs"
@@ -43,6 +46,6 @@
   done
 done
 
-PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" "$TORCH_PY" "$VDIR/pipeline/count_splits.py" \
+PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" "$TORCH_PY" "$HERE/count_splits.py" \
     --data-dir "$OUT" --out "$OUT/split_counts.tsv"
 echo "=== DONE make_beds elapsed=$((SECONDS - START))s ==="
```

## `finetune/control_matched_ft/rigorous_test/arm_sets.py`

dead `MANUSCRIPT` constant (manuscript-repo figure folder) removed. The source has changed since it was copied, so the diff is against the source as copied (the sha256 in `MANIFEST.tsv`)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/arm_sets.py
+++ finetune/control_matched_ft/rigorous_test/arm_sets.py
@@ -26,9 +26,6 @@
 R = Path(__file__).resolve().parents[1]  # rigorous_test/
 TABLES = R / "tables"
 FIGURES = R / "figures"
-# manuscript figure folder: helpers / style imported read-only, never its data files
-MANUSCRIPT = Path(os.path.expanduser(
-    "~/Documents/cisplice/cisplice-manuscript/figures/extended_fig_training_arms"))
 ORIGINAL = "original"
 SETS: dict[str, list[tuple[str, str, str, str]]] = {
     ORIGINAL: [
```

## `finetune/control_joint_training/train.sbatch`

code paths repointed: `CODE_DIR` = this repository (from the script's own path; Slurm's copy of it via `scontrol`); `WORK_DIR` (analysis tree) for the inits, BEDs and run dirs; runs the in-repo eval_test.py

```diff
--- /data1/Documents/cisplice/cisplice/dev/cisplice-bases/pipeline/train.sbatch
+++ finetune/control_joint_training/train.sbatch
@@ -11,6 +11,8 @@
 #   INIT_PREFIX  data/<INIT_PREFIX>.s<seed>.pt (default spliceai.scratch.init)
 #   RECIPE_ARGS  extra finetune flags, appended last (argparse last-wins overrides the defaults)
 #   TEST_ARGS    extra eval_test.py flags (e.g. --selected-only)
+#   CODE_DIR     this repository (default: two levels above this script, path from Slurm)
+#   WORK_DIR     analysis tree holding dev/cisplice-bases/{data,runs} and the BEDs (data only)
 #   SPLIT_SEED   train/val split seed (default 0); literal "seed" -> the array seed (per-seed split)
 # Local (no Slurm): pipeline/run_local.sh sets SLURM_ARRAY_TASK_ID per seed (see there).
 # Everything (stdout+stderr) is tee'd to runs/<RUN_TAG>.s<seed>/job.log.
@@ -26,8 +28,12 @@
 set -euo pipefail
 START=$SECONDS
 
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
-BASE_DIR="$CODE_DIR/dev/cisplice-bases"
+# sbatch runs a spool copy of the script, so its path comes from Slurm
+SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
+[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
+BASE_DIR="$WORK_DIR/dev/cisplice-bases"
 SEED="${SLURM_ARRAY_TASK_ID:-0}"
 RUN_TAG="${RUN_TAG:-joint-base}"
 RUN="$RUN_TAG.s$SEED"
@@ -36,8 +42,8 @@
 TRAIN_ARMS="${TRAIN_ARMS:-mrna lncrna}"
 read -r -a RECIPE <<< "${RECIPE_ARGS:-}"
 read -r -a TEST_EXTRA <<< "${TEST_ARGS:-}"
-MRNA_BED="$CODE_DIR/data/spliceai-data/gtex_dataset.GRCh37.bed.gz"
-LNC_BED="$CODE_DIR/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
+MRNA_BED="$WORK_DIR/data/spliceai-data/gtex_dataset.GRCh37.bed.gz"
+LNC_BED="$WORK_DIR/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
 GENOME="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 
 # smoke knobs (empty = full run)
@@ -94,7 +100,7 @@
     --out-dir "$RUN_DIR" "${RECIPE[@]}"
 
 echo "=== TEST start $(date '+%F %T') ==="
-python scripts/eval_test.py --run-dir "$RUN_DIR" \
+python "$CODE_DIR/finetune/control_joint_training/eval_test.py" --run-dir "$RUN_DIR" \
     --bed "$MRNA_BED" --bed "$LNC_BED" --name mrna lncrna \
     --genome-h5 "$LOCAL/genome.fa.h5" --num-val-genes "$NUM_VAL_GENES" --split-seed 0 \
     --micro-batch 32 --num-workers 4 "${EVAL_EXTRA[@]}" "${TEST_EXTRA[@]}"
```

## `finetune/control_joint_training/submit.sh`

rsyncs this repository's `loris_core/` + `finetune/control_joint_training/` (remote `R_CODE`) and only `dev/cisplice-bases/data/` + BEDs of the analysis tree; diff stat of this repository; remote preflight / sbatch use the in-repo eval_test.py and train.sbatch

```diff
--- /data1/Documents/cisplice/cisplice/dev/cisplice-bases/pipeline/submit.sh
+++ finetune/control_joint_training/submit.sh
@@ -1,18 +1,24 @@
 #!/usr/bin/env bash
 # Submit joint-base (5 seeds, array 0-4%3) to randi.
-#   bash pipeline/submit.sh             full run  -> runs/joint-base.s{0..4}/
-#   SMOKE=1 bash pipeline/submit.sh     smoke     -> runs/joint-base.smoke.s0/ (20 steps, 30 min)
-# 1. record git commit + diff stat (runs/submit.log)
-# 2. additive full-package rsync (loris_core/ + dev/cisplice-bases/ + BEDs/.tbi; randi /ess purge)
+#   bash finetune/control_joint_training/submit.sh             full run  -> runs/joint-base.s{0..4}/
+#   SMOKE=1 bash finetune/control_joint_training/submit.sh     smoke     -> runs/joint-base.smoke.s0/ (20 steps, 30 min)
+# 1. record git commit + diff stat of this repository (runs/submit.log)
+# 2. additive rsync (this repository's loris_core/ + finetune/control_joint_training/ -> R_CODE;
+#    dev/cisplice-bases/data/ + BEDs/.tbi -> the analysis tree R_WORK; randi /ess purge)
 # 3. preflight on the login node (imports, new finetune flags, data/init files)
 # 4. refuse existing run dirs (local or remote)
 # 5. sbatch --parsable; job id -> runs/submit.log
 set -euo pipefail
 REMOTE="${REMOTE:-randi}"
-BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-CODE_DIR="$(cd "$BASE_DIR/../.." && pwd)"
-R_CODE='~/Documents/cisplice/cisplice'
-R_BASE="$R_CODE/dev/cisplice-bases"
+# code = this repository; inits, BEDs and run dirs stay in the analysis tree (WORK_DIR / R_WORK)
+HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
+BASE_DIR="$WORK_DIR/dev/cisplice-bases"
+R_CODE="${R_CODE:-~/Documents/loris-manuscript}"   # remote checkout of this repository (~ expands on $REMOTE)
+R_WORK='~/Documents/cisplice/cisplice'
+R_BASE="$R_WORK/dev/cisplice-bases"
+R_HERE="$R_CODE/finetune/control_joint_training"
 BEDS=(gtex_dataset.GRCh37.bed.gz gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz)
 
 if [[ -n "${SMOKE:-}" ]]; then
@@ -35,18 +41,19 @@
 COMMIT=$(git -C "$CODE_DIR" rev-parse --short HEAD)
 {
     echo "=== $(date '+%F %T') submit run_tag=$RUN_TAG seeds=${SEEDS[*]} commit=$COMMIT smoke=${SMOKE:-0}"
-    echo "--- uncommitted diff stat (loris_core/ + dev/cisplice-bases/):"
-    git -C "$CODE_DIR" diff --stat HEAD -- loris_core dev/cisplice-bases || true
-    git -C "$CODE_DIR" status --porcelain -- loris_core dev/cisplice-bases | grep '^??' || true
+    echo "--- uncommitted diff stat (loris_core/ + finetune/control_joint_training/):"
+    git -C "$CODE_DIR" diff --stat HEAD -- loris_core finetune/control_joint_training || true
+    git -C "$CODE_DIR" status --porcelain -- loris_core finetune/control_joint_training | grep '^??' || true
 } >> runs/submit.log
 
 RS=(rsync -a --exclude __pycache__ --exclude '*.pyc')
-ssh "$REMOTE" "mkdir -p $R_CODE/loris_core $R_BASE/runs/slurm $R_CODE/data/spliceai-data"
+ssh "$REMOTE" "mkdir -p $R_CODE/loris_core $R_HERE $R_BASE/data $R_BASE/runs/slurm $R_WORK/data/spliceai-data"
 "${RS[@]}" "$CODE_DIR/loris_core/" "$REMOTE:$R_CODE/loris_core/"
-"${RS[@]}" --exclude runs --exclude smoke --exclude results "$BASE_DIR/" "$REMOTE:$R_BASE/"
+"${RS[@]}" "$HERE/" "$REMOTE:$R_HERE/"
+"${RS[@]}" "$BASE_DIR/data/" "$REMOTE:$R_BASE/data/"
 for f in "${BEDS[@]}"; do
-    "${RS[@]}" -L "$CODE_DIR/data/spliceai-data/$f" "$CODE_DIR/data/spliceai-data/$f.tbi" \
-        "$REMOTE:$R_CODE/data/spliceai-data/"
+    "${RS[@]}" -L "$WORK_DIR/data/spliceai-data/$f" "$WORK_DIR/data/spliceai-data/$f.tbi" \
+        "$REMOTE:$R_WORK/data/spliceai-data/"
 done
 "${RS[@]}" runs/submit.log "$REMOTE:$R_BASE/runs/"
 
@@ -54,15 +61,15 @@
   cd $R_BASE
   python -c 'import tabix, loris_core' >/dev/null
   python -m loris_core.train.finetune --help | grep -q -- --ckpt-prefix
-  python scripts/eval_test.py --help >/dev/null
+  python $R_HERE/eval_test.py --help >/dev/null
   for f in data/spliceai.scratch.init.s{0..4}.pt \$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5 \
-           $(printf "$R_CODE/data/spliceai-data/%s " "${BEDS[@]}" "${BEDS[@]/%/.tbi}"); do
+           $(printf "$R_WORK/data/spliceai-data/%s " "${BEDS[@]}" "${BEDS[@]/%/.tbi}"); do
       [[ -s \$f ]] || { echo \"missing on $REMOTE: \$f\" >&2; exit 3; }
   done
   echo preflight OK"
 
 # randi's sbatch can report "Socket timed out" yet still queue the job -> check squeue, don't resubmit
-JOB=$(ssh "$REMOTE" "cd $R_BASE && sbatch --parsable ${SB_ARGS[*]} pipeline/train.sbatch") || {
+JOB=$(ssh "$REMOTE" "cd $R_BASE && sbatch --parsable ${SB_ARGS[*]} $R_HERE/train.sbatch") || {
     echo "sbatch failed -- it may still have queued; check before re-running:" >&2
     ssh "$REMOTE" "squeue -u \$USER -n joint-base"; exit 4; }
 echo "$(date '+%F %T') submitted run_tag=$RUN_TAG job=$JOB (${SB_ARGS[*]})" | tee -a runs/submit.log
```

## `finetune/control_joint_training/run_local.sh`

`CODE_DIR` = this repository, run dirs under `WORK_DIR`; sbatch script path made absolute; diff stat of this repository

```diff
--- /data1/Documents/cisplice/cisplice/dev/cisplice-bases/pipeline/run_local.sh
+++ finetune/control_joint_training/run_local.sh
@@ -1,7 +1,7 @@
 #!/usr/bin/env bash
 # Run a Slurm array script locally (lab0, no Slurm): one seed after another on one GPU.
 #   RUN_TAG=<tag> SEEDS="0 1 2 3 4" [GPU=0] [LANE=a] [recipe env: see train.sbatch] \
-#       setsid nohup bash pipeline/run_local.sh pipeline/train.sbatch > /dev/null 2>&1 &
+#       setsid nohup bash finetune/control_joint_training/run_local.sh finetune/control_joint_training/train.sbatch > /dev/null 2>&1 &
 # 1. refuse existing runs/<RUN_TAG>.s<seed>/ dirs (all seeds checked before starting)
 # 2. record git commit + uncommitted diff stat + the recipe env in runs/submit.log
 # 3. per seed: SLURM_ARRAY_TASK_ID=<seed> CUDA_VISIBLE_DEVICES=$GPU bash <sbatch>
@@ -9,9 +9,10 @@
 # Runner log (timestamps, per-seed exit codes): runs/<RUN_TAG>.local[.<LANE>].<YYYYmmdd-HHMMSS>.log
 # (LANE: set a distinct one per concurrent runner sharing the GPU, e.g. seeds "0 2 4" / "1 3")
 set -euo pipefail
-SBATCH="${1:?usage: run_local.sh <array sbatch script>}"
-BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
-CODE_DIR="$(cd "$BASE_DIR/../.." && pwd)"
+SBATCH="$(realpath "${1:?usage: run_local.sh <array sbatch script>}")"
+# code = this repository; run dirs stay in the analysis tree WORK_DIR
+CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
+BASE_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}/dev/cisplice-bases"
 RUN_TAG="${RUN_TAG:?set RUN_TAG}"
 SEEDS=(${SEEDS:-0 1 2 3 4})
 GPU="${GPU:-0}"
@@ -28,9 +29,9 @@
 {
     echo "=== $(date '+%F %T') local run_tag=$RUN_TAG seeds=${SEEDS[*]} host=$(hostname) gpu=$GPU commit=$COMMIT sbatch=$SBATCH log=$LOG"
     echo "--- env: TRAIN_ARMS=${TRAIN_ARMS:-} INIT_PREFIX=${INIT_PREFIX:-} PY_BIN=${PY_BIN:-} RECIPE_ARGS=${RECIPE_ARGS:-} TEST_ARGS=${TEST_ARGS:-} MAX_STEPS=${MAX_STEPS:-} NUM_VAL_GENES=${NUM_VAL_GENES:-} SPLIT_SEED=${SPLIT_SEED:-} LIMIT_WINDOWS=${LIMIT_WINDOWS:-} LANE=${LANE:-}"
-    echo "--- uncommitted diff stat (loris_core/ + dev/cisplice-bases/):"
-    git -C "$CODE_DIR" diff --stat HEAD -- loris_core dev/cisplice-bases || true
-    git -C "$CODE_DIR" status --porcelain -- loris_core dev/cisplice-bases | grep '^??' || true
+    echo "--- uncommitted diff stat (loris_core/ + finetune/control_joint_training/):"
+    git -C "$CODE_DIR" diff --stat HEAD -- loris_core finetune/control_joint_training || true
+    git -C "$CODE_DIR" status --porcelain -- loris_core finetune/control_joint_training | grep '^??' || true
 } >> runs/submit.log
 echo "$(date '+%F %T') start run_tag=$RUN_TAG seeds=${SEEDS[*]} gpu=$GPU pid=$$ cwd=$PWD"
 
```

## `finetune/control_joint_training/make_seed_inits.sh`

`CODE_DIR` = this repository, inits under `WORK_DIR`; runs the in-repo make_scratch_init.py

```diff
--- /data1/Documents/cisplice/cisplice/dev/hypothesis-2/pipeline/make_seed_inits.sh
+++ finetune/control_joint_training/make_seed_inits.sh
@@ -7,17 +7,20 @@
 # and hyp001 share initialization); seeds 1-4 are minted here with make_scratch_init.py.
 #
 # Run locally in the torch env (needs loris_core + torch):
-#   bash dev/hypothesis-2/pipeline/make_seed_inits.sh
+#   bash finetune/control_joint_training/make_seed_inits.sh
 #
 # Writes: dev/hypothesis-2/data/spliceai.scratch.init.s{0..4}.pt
 set -euo pipefail
 
-CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
+# code = this repository; the inits stay in the analysis tree WORK_DIR
+HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
+CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
+WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
 PYT="${PYT:-$HOME/opt/miniforge3/envs/torch/bin/python}"
 export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
 
-DATA="$CODE_DIR/dev/hypothesis-2/data"
-HYP1_INIT="$CODE_DIR/dev/hopothesis-1/data/spliceai.scratch.init.pt"
+DATA="$WORK_DIR/dev/hypothesis-2/data"
+HYP1_INIT="$WORK_DIR/dev/hopothesis-1/data/spliceai.scratch.init.pt"
 mkdir -p "$DATA"
 
 # seed 0: reuse the hyp001 init verbatim
@@ -35,7 +38,7 @@
     OUT="$DATA/spliceai.scratch.init.s${s}.pt"
     if [[ -f "$OUT" ]]; then echo "seed $s: exists -> $OUT"; continue; fi
     echo "seed $s: minting -> $OUT"
-    "$PYT" "$CODE_DIR/dev/hypothesis-2/pipeline/make_scratch_init.py" --out "$OUT" --seed "$s"
+    "$PYT" "$HERE/make_scratch_init.py" --out "$OUT" --seed "$s"
 done
 
 echo "=== all seed inits ==="
```

## `loris_core/models/spliceai2.py`

no default SpliceAI2 clone path: $SPLICEAI2_ROOT (or an explicit root) required

```diff
--- /data1/Documents/cisplice/cisplice/cisplice/models/spliceai2.py
+++ loris_core/models/spliceai2.py
@@ -101,8 +101,8 @@
 
 logger = logging.getLogger(__name__)
 
-#: Default upstream clone (lab0); ``$SPLICEAI2_ROOT`` overrides it.
-DEFAULT_ROOT = "/data1/Documents/from_github/SpliceAI2"
+#: Upstream clone: no default; ``$SPLICEAI2_ROOT`` (or an explicit ``root``) names it.
+DEFAULT_ROOT = ""
 
 #: Upstream species channels 4..13 (``spliceai2/dataset.py::_one_hot_encode``).
 ASSEMBLIES = ("GRCh38", "NHGRI_mPanTro3-v2.0", "Panubis1.0", "T2T-MFA8v1.1", "Mmul_10",
@@ -119,6 +119,8 @@
 def resolve_root(root: str) -> Path:
     """Return the upstream clone: ``$SPLICEAI2_ROOT`` if set, else ``root`` (``~`` expanded)."""
     path = os.environ.get("SPLICEAI2_ROOT") or root
+    if not path:
+        raise ImportError("SpliceAI2 clone not given: set $SPLICEAI2_ROOT (or pass root)")
     return Path(os.path.expandvars(os.path.expanduser(path))).resolve()
 
 
```

## `loris_core/train/checkpoint.py`

new resolve_model_class(): model_class is always imported from loris_core (only the package part is replaced), used by load_model

```diff
--- /data1/Documents/cisplice/cisplice/cisplice/train/checkpoint.py
+++ loris_core/train/checkpoint.py
@@ -91,15 +91,28 @@
     return torch.load(Path(path), map_location=map_location, weights_only=False)
 
 
+def resolve_model_class(model_class: str) -> type:
+    """Import the class a checkpoint's ``model_class`` names, always from this package.
+
+    Only the package part is replaced: ``<package>.models.<module>.<Class>`` is imported as
+    ``loris_core.models.<module>.<Class>``, so checkpoints written before the package was renamed
+    load with this repository's code and nothing outside it is ever imported.
+    """
+    _, rest = model_class.split(".", 1)
+    if not rest.startswith("models."):
+        raise ValueError(f"unexpected model_class {model_class!r} (expected <package>.models.<module>.<Class>)")
+    module_name, cls_name = f"loris_core.{rest}".rsplit(".", 1)
+    return getattr(importlib.import_module(module_name), cls_name)
+
+
 def load_model(path: str | Path, map_location: str = "cpu") -> torch.nn.Module:
     """Reconstruct a model from a checkpoint (architecture-agnostic), in eval mode.
 
-    Imports ``model_class``, rebuilds via ``cls.from_config(**config)``, loads the
+    Imports ``model_class`` (:func:`resolve_model_class`), rebuilds via ``cls.from_config(**config)``, loads the
     weights (strict), and returns the model on ``map_location`` in ``eval`` mode.
     """
     ckpt = load_checkpoint(path, map_location=map_location)
-    module_name, cls_name = ckpt["model_class"].rsplit(".", 1)
-    cls = getattr(importlib.import_module(module_name), cls_name)
+    cls = resolve_model_class(ckpt["model_class"])
     model = cls.from_config(**ckpt["config"])
     model.load_state_dict(ckpt["state_dict"])
     return model.to(map_location).eval()
```

## `loris_core/train/finetune.py`

build_model_from_init uses checkpoint.resolve_model_class (unused importlib import removed)

```diff
--- /data1/Documents/cisplice/cisplice/cisplice/train/finetune.py
+++ loris_core/train/finetune.py
@@ -47,9 +47,6 @@
   ``--decay-start-frac`` of the optimizer steps, then ``--n-halvings`` equal segments each
   halving it again (:func:`constant_halvings`; the original "halve every epoch after
   epoch 6" of a 10-epoch run). Default ``cosine`` (unchanged).
-* **Final-epoch checkpoint** (``--save-last``): also write ``last.pt`` (the model after the
-  last epoch run, same format as ``best.pt``), e.g. to score a run whose selector is not
-  the quantity of interest (frd PoE: ``best.pt`` is selected on trunk + expert logits).
 * **Every-epoch checkpoints** (``--save-every-epoch``, needs ``--ckpt-prefix``): write the
   ``PREFIX.<EE>.<obj1>-<obj2>.pt`` file every epoch (not only improving ones) and add a
   ``last`` selector (final epoch) to ``summary.json`` ``per_selector``.
@@ -110,7 +107,6 @@
 from __future__ import annotations
 
 import argparse
-import importlib
 import json
 import logging
 import math
@@ -130,7 +126,7 @@
 from loris_core.datasets.splice_bed_signal import SpliceSiteBedSignalDataset
 from loris_core.models.additive import AdditiveSpliceAI
 from loris_core.models.signal_aux import SignalAuxSpliceAI
-from loris_core.train.checkpoint import load_checkpoint, save_checkpoint
+from loris_core.train.checkpoint import load_checkpoint, resolve_model_class, save_checkpoint
 from loris_core.utils.metrics import approximate_ap, topk_accuracy
 
 logger = logging.getLogger("loris_core.train.finetune")
@@ -156,8 +152,7 @@
     dict (init provenance -- family / member / source), threaded into ``summary``.
     """
     payload = load_checkpoint(init_ckpt, map_location="cpu")
-    module_name, cls_name = payload["model_class"].rsplit(".", 1)
-    cls = getattr(importlib.import_module(module_name), cls_name)
+    cls = resolve_model_class(payload["model_class"])
     model = cls.from_config(**payload["config"])
     model.load_state_dict(payload["state_dict"])
     return model.to(device).train(), dict(payload.get("meta", {}))
@@ -641,8 +636,6 @@
     p.add_argument("--ckpt-prefix", default=None, metavar="PREFIX",
                    help="(needs --select-per-arm) write one checkpoint per improving epoch, "
                         "PREFIX.<EE>.<arm1_obj>-<arm2_obj>.pt, instead of best.<selector>.pt")
-    p.add_argument("--save-last", action="store_true",
-                   help="also save the final-epoch model as last.pt")
     p.add_argument("--save-every-epoch", action="store_true",
                    help="(needs --ckpt-prefix) write the PREFIX.<EE>.*.pt checkpoint every "
                         "epoch and add selector 'last' (final epoch) to summary.json")
@@ -1006,8 +999,6 @@
         config["n_halvings"] = args.n_halvings
     if args.save_every_epoch:
         config["save_every_epoch"] = True
-    if args.save_last:
-        config["save_last"] = True
     if args.tx_table:
         config["tx_table"] = (str(args.tx_table[0]) if len(args.tx_table) == 1
                               else [str(t) for t in args.tx_table])
@@ -1259,13 +1250,6 @@
                                                 "note": "no improving epoch; final model saved",
                                                 "init": init_meta, "config": config})
 
-    if args.save_last:
-        save_run_checkpoint(out_dir / "last.pt", model, meta={
-            "selector": "last", "epoch": epoch, "opt_step": opt_step,
-            "init": init_meta, "config": config})
-        logger.info("final model (epoch %d, opt_step %d) -> %s", epoch, opt_step,
-                    out_dir / "last.pt")
-
     peak_vram_mb = (
         torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else 0.0
     )
```
