#!/usr/bin/env bash
# csp027 -- parameter-efficient fine-tuning of AlphaGenome (AG) on GENCODE v50 (GRCh38)
# lncRNA splice sites.
#
# 6-task array = 3 arms x 2 LRs (config/runs.tsv), single seed 0. The 450.5M-param base is
# frozen in every arm; trainable (rank 8, alpha 16):
#   head   own fp32 splice head only (1x1 conv 1536->5, human slice)        7,685
#   dec    LoCon on the 21 decoder convs + embedder_1bp.project_in + head  960,005
#   tower  LoRA on the 54 tower q/k/v/linear_embedding/fc1/fc2 + head     1,320,965
# lr: head {3e-4, 3e-3}; dec {1e-4, 5e-4}; tower {1e-4, 5e-4}.
#
# Precision is owned by the model config (compute=bf16: AG's mixed policy inside the
# wrapper's own autocast), so finetune always runs --no-amp (no GradScaler, no outer
# autocast). Checkpoints are DELTAS (adapters + head, KB-5 MB): load_model reloads the base
# from $ALPHAGENOME_WEIGHTS and checks its sha256 against the init's config.
#
# Recipe (loris_core.train.finetune): geometry S = W + 2F (default S=32768, F=4096, W=24576;
# fixed by gate G2), --label-tile 1000 (labelled set == csp026's W=1000 set), training-only
# off-target mask (GENCODE v50 all-gene sites - lncRNA sites), AdamW wd 1e-4 + cosine,
# effective batch 8 windows (~130k labelled positions at W=24576), 4,000 windows/epoch (~65M
# labelled = csp026's per-epoch budget), <= 15 epochs, exact AP on two
# validation-only arms (lncrna, mrna = GTEx primary), --select-per-arm (best.{lncrna,mrna,
# gmean}.pt) with patience 4 on lncrna. Winner per arm = best lncRNA val AP
# (pipeline/summarize_val.py).
#
# PREREQUISITES on randi:
#   rsync this repository ($CODE_DIR), the analysis tree's analysis/alphagenome_ft/{init,data,config}
#   and the two hg38 BEDs + .tbi ($WORK_DIR); GRCh38 genome H5 under ~/db/gencode/GRCh38/ (read directly from GPFS:
#   randi has no node-local disk). $TORCH_BIN = randi `alphagenome` env (torch 2.11+cu129,
#   alphagenome_pytorch 0.3.0; + pytabix/pysam/scikit-learn pip-added 2026-10-08).
#   Gates G0-G5 passed (README); MICRO_BATCH from the G3 profile.
#
# Submit FROM the run root so the Slurm stdout lands beside the runs:
#   cd ~/Documents/cisplice/cisplice/analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT
#   sbatch ../pipeline/train.sbatch                  # all 6
#   sbatch --array=3 ../pipeline/train.sbatch        # one run (dec, lr 5e-4)
# Pre-flight smoke (20 opt steps, tiny val):
#   sbatch --time=00:45:00 --array=0,2,4 --export=ALL,MAX_STEPS=20,NUM_VAL_GENES=40,RUN_SUFFIX=.smoke \
#          ../pipeline/train.sbatch
# Full fine-tune arm (randi ghq GH200, aarch64 env): driven by pipeline/full_ft.sbatch, which
# calls this script with RUNS_TSV=config/runs.full.tsv MAX_EPOCHS=3 and
# TRAIN_EXTRA="--ckpt-prefix ep --save-every-epoch" (extra finetune args, word-split).
# S = 16384 arm (OpenSplice's AG context; W = 8192, same label budget: eff. batch 16 x 9,000/epoch):
#   sbatch --array=0-2 --export=ALL,RUNS_TSV=$PWD/../config/runs.S16384.tsv,S=16384,F=4096,EFFECTIVE_BATCH=16,MICRO_BATCH=16,SAMPLES_PER_EPOCH=9000,RUN_SUFFIX=.S16384 \
#          ../pipeline/train.sbatch
# csp044 (plain LoRA = `tower` vs full FT, S = 16384 recipe above; RUN_ROOT = another experiment
# dir; the run matrix's optional 4th column `micro` overrides MICRO_BATCH per row). Submit from
# $RUN_ROOT so the Slurm stdout lands in its runs/:
#   cd ~/Documents/cisplice/cisplice/analysis/alphagenome_ft/csp044.alphagenome_lncRNA_LoRA-full
#   sbatch --job-name=csp044 --array=0-4%4 --time=12:00:00 \
#          --export=ALL,RUN_ROOT=$PWD,RUNS_TSV=$PWD/../config/runs.csp044.tsv,S=16384,F=4096,EFFECTIVE_BATCH=16,SAMPLES_PER_EPOCH=9000,RUN_SUFFIX=.S16384 \
#          ../pipeline/train.sbatch
#
#SBATCH --job-name=csp027
#SBATCH --array=0-5%4
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00               # ~2.5-3 h per run (G3: <= 4 min train + ~6-8 min val per epoch, <= 15 epochs)
#SBATCH --output=runs/slurm-%x-%A_%a.out
#SBATCH --mail-type=END,FAIL,REQUEUE

set -euo pipefail
START=$SECONDS

# --- paths (env-overridable) --------------------------------------------------
# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits, BEDs, run matrices and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/alphagenome/bin}"  # torch 2.11 + alphagenome_pytorch 0.3.0
export ALPHAGENOME_WEIGHTS="${ALPHAGENOME_WEIGHTS:-/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors}"
EXP_DIR="$WORK_DIR/analysis/alphagenome_ft"
BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data/hg38}"
BED="${BED:-$BED_DIR/gencode_v50_lncrna_dataset.GRCh38.bed.gz}"
MRNA_BED="${MRNA_BED:-$BED_DIR/gtex_primary_dataset.GRCh38.bed.gz}"
MASK_BED="${MASK_BED:-$EXP_DIR/data/offtarget_mask.v50_allgene_minus_lncrna.GRCh38.bed.gz}"
GENOME="${GENOME:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}"

# --- geometry (fixed by gate G2) ------------------------------------------------
S="${S:-32768}"
F="${F:-4096}"
W=$((S - 2 * F))

# --- run matrix: task -> (arm, lr) from $RUNS_TSV (default config/runs.tsv) ----
RUNS_TSV="${RUNS_TSV:-$EXP_DIR/config/runs.tsv}"
TID="${SLURM_ARRAY_TASK_ID:-0}"
read -r _ ARM LR ROW_MICRO < <(awk -F'\t' -v t="$TID" 'NR > 1 && $1 == t' "$RUNS_TSV")
[[ -n "${ARM:-}" ]] || { echo "task $TID not in $RUNS_TSV" >&2; exit 2; }
INIT_CKPT="$EXP_DIR/init/ag.$ARM.S$S.F$F.init.pt"
RUN_ROOT="${RUN_ROOT:-$EXP_DIR/csp027.alphagenome_lncRNA_PEFT}"
OUT_DIR="$RUN_ROOT/runs/${ARM}.lr${LR}${RUN_SUFFIX:-}"

# --- recipe (env-overridable; fixed across the 6 runs on purpose) -------------
MAX_EPOCHS="${MAX_EPOCHS:-15}"
MAX_STEPS="${MAX_STEPS:-}"                # set (e.g. 20) only for a smoke run
PATIENCE="${PATIENCE:-4}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-4000}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
MICRO_BATCH="${ROW_MICRO:-${MICRO_BATCH:-8}}"  # run-matrix `micro` column wins; G3 A100 @S=32768: head 30.2 / dec 17.2 / tower 18.7 w/s, <= 19.6 GB; 16 OOMs
VAL_BATCH="${VAL_BATCH:-8}"
NUM_VAL_GENES="${NUM_VAL_GENES:-1000}"
NUM_WORKERS="${NUM_WORKERS:-4}"           # randi A100 fair share: 4 CPUs per GPU

mkdir -p "$OUT_DIR"
if [[ -s "$OUT_DIR/summary.json" && "${FORCE:-0}" != 1 ]]; then
  echo "skip: $OUT_DIR/summary.json exists (FORCE=1 to rerun)"; exit 0
fi
LOG="$OUT_DIR/sbatch.${SLURM_ARRAY_JOB_ID:-local}_${TID}.$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$LOG") 2>&1

export PATH="$TORCH_BIN:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl-csp027-${SLURM_JOB_ID:-local}"

cd "$CODE_DIR"
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${SLURM_ARRAY_JOB_ID:-NA}_${TID}"
echo "task=$TID -> arm=$ARM lr=$LR init=$INIT_CKPT runs_tsv=$RUNS_TSV"
echo "geometry: S=$S F=$F W=$W label_tile=1000  weights=$ALPHAGENOME_WEIGHTS"
echo "bed=$BED mrna_val=$MRNA_BED mask=$MASK_BED genome=$GENOME out_dir=$OUT_DIR"
echo "recipe: max_epochs=$MAX_EPOCHS max_steps=${MAX_STEPS:-none} patience=$PATIENCE samples/epoch=$SAMPLES_PER_EPOCH eff_batch=$EFFECTIVE_BATCH micro=$MICRO_BATCH val_batch=$VAL_BATCH"

[[ -s "$INIT_CKPT" ]] || { echo "missing init ckpt: $INIT_CKPT (pipeline/build_init.py)" >&2; exit 2; }
for b in "$BED" "$MRNA_BED"; do
  [[ -s "$b" && -s "$b.tbi" ]] || { echo "missing bed/.tbi: $b" >&2; exit 2; }
done
[[ -s "$MASK_BED" ]] || { echo "missing off-target mask: $MASK_BED" >&2; exit 2; }
[[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }
[[ -s "$ALPHAGENOME_WEIGHTS" ]] || { echo "missing AG weights: $ALPHAGENOME_WEIGHTS" >&2; exit 2; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import alphagenome_pytorch, tabix, sklearn, loris_core; print('deps OK; alphagenome_pytorch', alphagenome_pytorch.__version__, '; loris_core', loris_core.__file__)"

EXTRA=()
[[ -n "$MAX_STEPS" ]] && EXTRA+=(--max-steps "$MAX_STEPS")
# shellcheck disable=SC2206  # TRAIN_EXTRA is word-split on purpose
[[ -n "${TRAIN_EXTRA:-}" ]] && EXTRA+=($TRAIN_EXTRA)
echo "extra finetune args: ${EXTRA[*]:-none}"

echo "=== RUN start $(date '+%F %T') ==="
python -m loris_core.train.finetune \
    --init-ckpt "$INIT_CKPT" \
    --bed "$BED" --genome-h5 "$GENOME" \
    --val-bed "$BED" --val-genome-h5 "$GENOME" \
    --val-bed "$MRNA_BED" --val-genome-h5 "$GENOME" \
    --val-name lncrna mrna --select-per-arm --patience-on lncrna \
    --window "$W" --flank "$F" --label-tile 1000 --mask-bed "$MASK_BED" \
    --num-val-genes "$NUM_VAL_GENES" --split-seed 0 \
    --objective auprc --patience "$PATIENCE" \
    --samples-per-epoch "$SAMPLES_PER_EPOCH" --max-epochs "$MAX_EPOCHS" \
    --lr "$LR" --weight-decay 1e-4 \
    --effective-batch "$EFFECTIVE_BATCH" --micro-batch "$MICRO_BATCH" --val-batch "$VAL_BATCH" \
    --num-workers "$NUM_WORKERS" --seed 0 --no-amp \
    "${EXTRA[@]}" \
    --out-dir "$OUT_DIR"

echo "=== DONE task=$TID arm=$ARM lr=$LR $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
ls -la "$OUT_DIR"/best.*.pt 2>/dev/null || true
